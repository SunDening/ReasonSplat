import typing
from pathlib import Path

import torch
import wandb
from diff_gaussian_rasterization import MAX_FEATURE_DIM
from tqdm import tqdm

from reasonsplat.cluster.hdbscan import hdbscan_clustering
from reasonsplat.data import load_scene_info
from reasonsplat.gaussian_model import create_from_pcd, create_from_ply, save_gaussians
from reasonsplat.gaussian_optimizer import GaussianOptimizer
from reasonsplat.gaussian_renderer import render
from reasonsplat.language.embed import embed
from reasonsplat.losses import instance_2d_loss, l1_loss, ssim
from reasonsplat.params import ModelParams, OptimizationParams, PipeParams
from reasonsplat.scene import Scene
from reasonsplat.utils.general_utils import seed_everything
from reasonsplat.utils.scene_utils import save_scene_info
from reasonsplat.utils.train_utils import setup_training, train_cameras, training_report


def training(
    model_params: ModelParams,
    opt_params: OptimizationParams,
    pipe_params: PipeParams,
    save_iterations: list[int],
    checkpoint_iterations: list[int],
    test_iterations: list[int],
    checkpoint_path: Path | None = None,
):
    # validate config, e.g. dimensions
    mask_dim = model_params.mask_dim
    assert mask_dim <= MAX_FEATURE_DIM, (
        f"Feature dimension exceeds limit of {MAX_FEATURE_DIM} for mask={mask_dim}"
    )
    if model_params.mask_subdir is not None:
        print(f"Using {mask_dim}/{MAX_FEATURE_DIM} dimensions, mask={mask_dim}")
        print(f"Using mask level: {model_params.mask_level}")

    model_path: Path = Path(model_params.model_path)
    scene_info = load_scene_info(model_params)
    save_scene_info(scene_info, model_path)

    assert model_params.data_device == "cuda", "Only cuda is supported"
    device = torch.device(model_params.data_device)

    scene = Scene(scene_info, model_params.resolution, device)
    assert scene_info.point_cloud is not None, "Point cloud is required"

    if opt_params.static_xyz:
        print(
            "Freezing XYZ coordinates: parameters will receive no gradients and are additionally removed from the optimizer"
        )

    only_features = False
    ply_init_path: Path | None = (
        Path(model_params.init_ply) if model_params.init_ply is not None else None
    )
    if ply_init_path is not None:
        print(f"Initializing from {ply_init_path}")
        only_features = opt_params.only_features
        if only_features:
            print("Freezing all parameters except for the features.")
        gaussians = create_from_ply(
            ply_init_path,
            model_params.sh_degree,
            device,
            only_features,
            mask_dim,
        )
    else:
        gaussians = create_from_pcd(
            scene_info.point_cloud,
            model_params.sh_degree,
            device,
            model_params.mask_subdir is not None,
            mask_dim,
            opt_params.feature_init,
            opt_params.static_xyz,
        )

    first_iter = 0
    optimizer = GaussianOptimizer(
        gaussians,
        opt_params,
        model_params.sh_degree,
        scene.cameras_extent,
        opt_params.static_xyz,
        device,
    )

    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path)
        first_iter = checkpoint["iteration"]
        gaussians.load_state_dict(checkpoint["gaussians"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        print(f"Resuming training from iteration {first_iter}")

    bg_color = [1, 1, 1] if model_params.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    loss_inst2d_start = torch.cuda.Event(enable_timing=True)
    loss_inst2d_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0
    progress_bar = tqdm(
        range(first_iter, opt_params.iterations), desc="Training progress"
    )
    first_iter += 1
    viewpoint_cams = train_cameras(scene)

    for iteration in range(first_iter, opt_params.iterations + 1):
        iter_start.record()  # type: ignore

        optimizer.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            optimizer.oneup_sh_degree()

        viewpoint_cam = next(viewpoint_cams)

        render_color = opt_params.photo_lambda > 0
        render_features = gaussians.get_features is not None and mask_dim > 0
        render_var = render_features and opt_params.var_lambda > 0

        bg = (
            torch.rand((3), device=device)
            if opt_params.random_background
            else background
        )
        bg_features = (
            torch.rand((mask_dim), device=device)
            if opt_params.random_background_features
            else None
        )

        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe_params,
            bg,
            model_params.sh_degree,
            optimizer.active_sh_degree,
            bg_features=bg_features,
            render_color=render_color,
            render_features=render_features,
            render_var=render_var,
        )

        rendered_features = render_pkg.features
        rendered_variance = render_pkg.variance

        # Loss
        loss = torch.tensor(0.0, device=device)

        Ll1: torch.Tensor | None = None
        photometric_loss: torch.Tensor | None = None
        if not only_features:
            if render_pkg.render is not None:
                gt_image = viewpoint_cam.original_image.to(device)
                Ll1 = l1_loss(render_pkg.render, gt_image)
                photometric_loss = (
                    1.0 - opt_params.lambda_dssim
                ) * Ll1 + opt_params.lambda_dssim * (
                    1.0 - ssim(render_pkg.render, gt_image)
                )
                loss += opt_params.photo_lambda * photometric_loss
        else:
            assert rendered_features is not None, (
                "Features are required if optimizing features only"
            )

        # Variance loss
        var_loss: torch.Tensor | None = None
        if render_var:
            assert rendered_variance is not None, (
                "Variance is required for variance loss"
            )
            var_loss = rendered_variance[:mask_dim].pow(2).mean()
            loss += opt_params.var_lambda * var_loss

        # Instance 2D loss
        inst2d_loss: dict[str, torch.Tensor] | None = None
        if (
            viewpoint_cam.masks is not None
            and rendered_features is not None
            and (
                opt_params.inst2d_interval > 0
                and iteration > opt_params.inst2d_from_iter
                and iteration % opt_params.inst2d_interval == 0
            )
        ):
            gt_masks = viewpoint_cam.masks.to(device)
            loss_inst2d_start.record()  # type: ignore
            inst2d_loss = instance_2d_loss(
                rendered_features[:mask_dim],
                gt_masks,
                model_params.mask_dim,
                opt_params.inst2d_sample_size,
                opt_params.inst2d_gamma,
                opt_params.inst2d_weights,
                opt_params.inst2d_normalize,
            )
            loss_inst2d_end.record()  # type: ignore
            loss += opt_params.inst2d_lambda * inst2d_loss["total"]

        loss.backward()

        iter_end.record()  # type: ignore

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss + 0.6 * ema_loss_for_log
            timings = {}
            if iteration % 10 == 0:
                postfix = {
                    "loss": f"{ema_loss_for_log:.7f}",
                }
                if inst2d_loss is not None:
                    postfix["inst2d"] = f"{inst2d_loss['total']:.4e}"
                    if photometric_loss is not None:
                        postfix["photo"] = f"{photometric_loss:.7f}"
                if var_loss is not None:
                    postfix["var"] = f"{var_loss:.4e}"
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)

                timings = {
                    "iter": iter_start.elapsed_time(iter_end),
                }

                losses = {
                    "total_loss": {"value": loss, "log": True},
                    "photometric_loss": {
                        "value": photometric_loss,
                        "log": True,
                    },
                    "variance_loss": {"value": var_loss, "log": True},
                }
                if inst2d_loss is not None:
                    for k, v in inst2d_loss.items():
                        losses[f"instance2d_loss/{k}"] = {
                            "value": v,
                            "log": True,
                            "timing": loss_inst2d_start.elapsed_time(loss_inst2d_end)
                            if k == "total"
                            else None,
                        }

                # Log and save
                training_report(
                    iteration,
                    timings.get("iter", None),
                    Ll1,
                    losses,
                    test_iterations,
                    gaussians,
                    scene,
                    pipe_params,
                    background,
                    model_params.sh_degree,
                    optimizer.active_sh_degree,
                )

            if iteration == opt_params.iterations:
                progress_bar.close()

            if iteration in save_iterations or iteration == opt_params.iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians ({gaussians.num_points})")
                save_gaussians(gaussians, model_path, iteration)

            # Densification
            if iteration < opt_params.densify_until_iter:
                optimizer.add_stats(
                    render_pkg.viewspace_points,
                    render_pkg.visibility_filter,
                    render_pkg.radii,
                )

                if (
                    iteration > opt_params.densify_from_iter
                    and iteration % opt_params.densification_interval == 0
                ):
                    size_threshold = (
                        20 if iteration > opt_params.opacity_reset_interval else None
                    )
                    if (
                        opt_params.num_points_limit > 0
                        and opt_params.num_points_limit < gaussians.num_points
                    ):
                        with torch.no_grad():
                            max_opacity = gaussians.get_opacity.max()
                            to_prune = max(
                                gaussians.num_points - opt_params.num_points_limit,
                                0,
                            )
                            thresholds = torch.linspace(
                                0.005, 0.9 * max_opacity, 100, device=device
                            )
                            threshold_index = (
                                (
                                    (gaussians.get_opacity < thresholds).sum(dim=0)
                                    - to_prune
                                )
                                .abs()
                                .argmin()
                            )
                            opacity_threshold = typing.cast(
                                float, thresholds[threshold_index].item()
                            )
                    else:
                        opacity_threshold = 0.005

                    optimizer.densify_and_prune(
                        opt_params.densify_grad_threshold,
                        opacity_threshold,
                        scene.cameras_extent,
                        size_threshold,
                    )

                if iteration % opt_params.opacity_reset_interval == 0 or (
                    model_params.white_background
                    and iteration == opt_params.densify_from_iter
                ):
                    optimizer.reset_opacity()

            # Optimizer step
            if iteration < opt_params.iterations:
                optimizer.optimizer.step()
                optimizer.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving checkpoint")
                ckpt = {
                    "iteration": iteration,
                    "gaussians": gaussians.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                ckpt_dir = model_path / "ckpts"
                ckpt_dir.mkdir(exist_ok=True, parents=True)
                torch.save(ckpt, ckpt_dir / f"{iteration}.pth")

    print(f"\nModel can be found at: {model_path}")
    return gaussians


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Training of an ReasonSplat model")
    parser.add_argument("--config", type=str, help="Path to a config yaml file")
    parser.add_argument(
        "--detect_anomaly", action="store_true", help="Detect anomaly in autograd"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--wandb", type=str, help="Use wandb for logging")
    parser.add_argument("--checkpoint", type=str, help="Checkpoint to resume from")
    parser.add_argument(
        "--save_iterations",
        type=int,
        nargs="+",
        default=[7000, 30_000],
        help="Save iterations",
    )
    parser.add_argument(
        "--test_iterations",
        type=int,
        nargs="+",
        default=[7000, 30_000],
        help="Test iterations",
    )
    parser.add_argument(
        "--checkpoint_iterations",
        type=int,
        nargs="+",
        default=[],
        help="Checkpoint iterations",
    )
    parser.add_argument("overrides", nargs="*", help="Overrides for the config")
    args = parser.parse_args()

    config = setup_training(args)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)  # type: ignore

    seed_everything(args.seed)

    save_iterations: list[int] = args.save_iterations
    checkpoint_iterations: list[int] = args.checkpoint_iterations
    test_iterations: list[int] = args.test_iterations
    checkpoint_path = Path(args.checkpoint) if args.checkpoint is not None else None

    gaussians = training(
        config.model,
        config.opt,
        config.pipe,
        save_iterations,
        checkpoint_iterations,
        test_iterations,
        checkpoint_path,
    )

    if config.cluster.enabled:
        model_path: Path = Path(config.model.model_path)
        output_dir = (
            Path(config.cluster.output_dir)
            if config.cluster.output_dir is not None
            else model_path / "clustering"
        )
        print("\n\n")
        print("Clustering")
        hdbscan_clustering(
            model_path,
            output_dir,
            config.cluster.position,
            config.cluster.color,
            config.cluster.min_size,
            config.cluster.min_samples,
            config.cluster.eps,
        )

        # language is based on clustering
        if config.lang.enabled:
            print("\n\n")
            print("Language Embeddings")
            embed(
                model_path,
                config.lang.model,
                config.lang.topk,
                config.lang.levels,
                config.lang.masked,
                config.lang.ratio,
                config.lang.dynamic_ratio,
                config.lang.alpha_blend,
                config.lang.rendering,
                config.lang.pred_thresh,
            )
            print("\n\n")

    if wandb.run is not None:
        wandb.finish()
