"""
Evaluation for 3D-OVS dataset (open-vocabulary semantic segmentation).
Uses language-embedding queries to predict instance masks (like LERF-OVS)
and compares against binary PNG ground-truth masks (like LERF-Mask).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from omegaconf import OmegaConf
from PIL import Image
from skimage.transform import resize as sk_resize

from reasonsplat.config import Config
from reasonsplat.eval.eval_lerf_ovs import (
    compute_masks_inst_3d,
    save_lerf_ovs_results,
)
from reasonsplat.eval.metrics import calculate_iou
from reasonsplat.eval.utils import (
    generate_eval_output_name,
    get_scene_model_configs,
)
from reasonsplat.language import LanguageModel
from reasonsplat.utils.setup_utils import get_latest_model, setup_from_config


@dataclass
class EvalFrameGT:
    """Ground-truth masks for one evaluation view."""
    view_id: str
    masks: dict[str, npt.NDArray[np.bool_]]  # category -> binary mask


def read_gt_masks(seg_path: Path, target_size: tuple[int, int] | None = None
                  ) -> tuple[list[EvalFrameGT], list[str]]:
    """Read 3D-OVS ground-truth segmentation masks.

    Args:
        seg_path: Path to segmentations/ directory.
        target_size: Optional (H, W) to resize masks to.

    Returns:
        gt_frames: List of EvalFrameGT, one per view.
        all_categories: Sorted list of unique category names across all views.
    """
    view_dirs = sorted(
        d for d in seg_path.iterdir() if d.is_dir()
    )
    if not view_dirs:
        raise FileNotFoundError(f"No segmentation views found in {seg_path}")

    all_categories: set[str] = set()
    gt_frames: list[EvalFrameGT] = []

    for view_dir in view_dirs:
        view_id = view_dir.name
        frame_masks: dict[str, npt.NDArray[np.bool_]] = {}
        for png_file in sorted(view_dir.glob("*.png")):
            cat = png_file.stem
            mask = np.array(Image.open(png_file).convert("L")) > 0
            if target_size is not None and mask.shape != target_size:
                mask = sk_resize(mask.astype(float), target_size, order=0,
                                 preserve_range=True).astype(bool)
            frame_masks[cat] = mask
            all_categories.add(cat)
        gt_frames.append(EvalFrameGT(view_id=view_id, masks=frame_masks))

    return gt_frames, sorted(all_categories)


def compute_3d_ovs_metrics(
    gt_frames: list[EvalFrameGT],
    predictions: dict[str, dict[str, npt.NDArray[np.bool_]]],
) -> dict[str, Any]:
    """Compute per-class and aggregate mIoU / Acc metrics.

    Args:
        gt_frames: Ground-truth masks per view.
        predictions: predictions[view_id][category] -> binary mask.

    Returns:
        metrics dict with 'classes' and 'all' keys (compatible with save_lerf_ovs_results).
    """
    ious: list[float] = []
    class_iou: dict[str, list[float]] = {}

    for gt_frame in gt_frames:
        view_id = gt_frame.view_id
        frame_preds = predictions.get(view_id, {})
        for cat, mask_gt in gt_frame.masks.items():
            mask_pred = frame_preds.get(cat)
            if mask_pred is None:
                continue
            iou = calculate_iou(mask_gt, mask_pred)
            if cat not in class_iou:
                class_iou[cat] = []
            class_iou[cat].append(iou)
            ious.append(iou)

    if not ious:
        return {
            "classes": {"average_iou": {}, "acc_025": {}, "acc_05": {}},
            "all": {"average_iou": 0.0, "average_loc": 0.0, "acc_025": 0.0, "acc_05": 0.0},
        }

    total_count = len(ious)
    class_iou_avg = {cat: float(np.mean(v)) for cat, v in class_iou.items()}
    class_acc_025 = {
        cat: float((np.array(v) > 0.25).sum() / len(v))
        for cat, v in class_iou.items()
    }
    class_acc_05 = {
        cat: float((np.array(v) > 0.5).sum() / len(v))
        for cat, v in class_iou.items()
    }
    class_loc_avg = {cat: 0.0 for cat in class_iou}

    return {
        "classes": {
            "average_iou": class_iou_avg,
            "average_loc": class_loc_avg,
            "acc_025": class_acc_025,
            "acc_05": class_acc_05,
        },
        "all": {
            "average_iou": float(np.mean(ious)),
            "average_loc": 0.0,
            "acc_025": float((np.array(ious) > 0.25).sum() / total_count),
            "acc_05": float((np.array(ious) > 0.5).sum() / total_count),
        },
    }


@torch.no_grad()
def eval_3d_ovs_inst_3d(
    model_paths: list[Path],
    lang_model_type: str,
    pred_threshold: float,
    mask_threshold: float = 0.2,
    pred_type: str = "max",
    render_mode: str | None = None,
):
    """Evaluate 3D-OVS scenes using language-embedding instance queries."""
    scene_model_configs = get_scene_model_configs(model_paths)
    lang_model = LanguageModel(lang_model_type)

    for scene_name, configs in scene_model_configs.items():
        # Get the source path from the first config
        first_config = configs[0][1]
        source_path = Path(first_config.model.source_path)
        seg_path = source_path / "segmentations"

        if not seg_path.exists():
            print(f"[3D-OVS] No segmentations found at {seg_path}, skipping '{scene_name}'")
            continue

        # Read ground-truth masks (at original resolution for now)
        gt_frames, query_prompts = read_gt_masks(seg_path)
        seg_view_ids = [f.view_id for f in gt_frames]
        print(f"[3D-OVS] {scene_name}: {len(seg_view_ids)} eval views, "
              f"{len(query_prompts)} categories")

        # Embed text queries
        text_embeddings = lang_model.embed_text(
            [lang_model.prompt_template.format(x) for x in query_prompts],
            normalize=True,
        )

        for model_path, config in configs:
            model_params = config.model
            model_params.eval = True  # Ensure all cameras loaded
            model_params.mask_subdir = None  # No mask loading needed

            setup_params = setup_from_config(config, model_path)

            # Collect all cameras (train + test) and filter by segmentation views
            all_cameras = (
                setup_params.scene.get_test_cameras()
                + setup_params.scene.get_train_cameras()
            )
            eval_cameras = [c for c in all_cameras if c.name in seg_view_ids]
            eval_cameras = sorted(eval_cameras, key=lambda c: c.name)

            if not eval_cameras:
                print(f"[3D-OVS] No cameras found for views {seg_view_ids} in '{scene_name}'")
                continue

            # Load language embeddings
            valid_labels = torch.from_numpy(
                np.load(model_path / "clustering" / "labels.npy")
            )
            embeds_path = model_path / f"{lang_model_type}_embeddings.pth"
            embeds_data = torch.load(embeds_path, weights_only=False)
            embeds_data.pop("config", None)

            valid_clusters = embeds_data["valid"]
            lang_embeddings = torch.from_numpy(
                embeds_data["embeddings"][valid_clusters]
            ).cuda()
            lang_embeddings = lang_embeddings / lang_embeddings.norm(
                dim=-1, keepdim=True
            )

            unique_labels = torch.unique(valid_labels)
            unique_labels = unique_labels[unique_labels != -1]
            for label, valid in zip(unique_labels, valid_clusters):
                if not valid:
                    valid_labels[valid_labels == label] = -1

            # Render predicted masks at camera resolution
            pred_masks: npt.NDArray = compute_masks_inst_3d(
                text_embeddings,
                lang_embeddings,
                lang_model,
                eval_cameras,
                setup_params.gaussians,
                model_params,
                valid_labels.cuda(),
                pred_threshold,
                mask_threshold,
                setup_params.device,
                pred_type,
                render_mode,
            ).numpy()

            # Resize GT masks to match rendered resolution and build predictions dict
            predictions: dict[str, dict[str, npt.NDArray[np.bool_]]] = {}
            for i, cam in enumerate(eval_cameras):
                _, H, W = cam.original_image.shape  # CHW
                cam_preds: dict[str, npt.NDArray[np.bool_]] = {}
                for j, prompt in enumerate(query_prompts):
                    cam_preds[prompt] = pred_masks[i, j]  # (H, W)
                predictions[cam.name] = cam_preds

            # Resize GT masks to rendered resolution
            for gt_frame in gt_frames:
                # Find matching camera
                matching_cam = next(
                    (c for c in eval_cameras if c.name == gt_frame.view_id), None
                )
                if matching_cam is None:
                    continue
                _, H, W = matching_cam.original_image.shape
                for cat in list(gt_frame.masks.keys()):
                    mask = gt_frame.masks[cat]
                    if mask.shape != (H, W):
                        gt_frame.masks[cat] = sk_resize(
                            mask.astype(float), (H, W), order=0, preserve_range=True
                        ).astype(bool)

            metrics = compute_3d_ovs_metrics(gt_frames, predictions)
            yield (model_path, config, predictions, metrics)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate 3D-OVS dataset (open-vocabulary semantic segmentation)"
    )
    parser.add_argument(
        "model_dir", type=Path, help="Path to the model or eval directory"
    )
    parser.add_argument(
        "--lang-model",
        type=str,
        default="masqclip",
        choices=["clip", "siglip", "masqclip"],
        help="Language model",
    )
    parser.add_argument(
        "--pred-type",
        type=str,
        default="max",
        choices=["max", "output", "cosine"],
        help="Prediction type",
    )
    parser.add_argument(
        "--pred-threshold",
        type=float,
        default=0.85,
        help="Threshold for instance language query",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.3,
        help="Threshold for binarizing rendered masks",
    )
    parser.add_argument(
        "--render-mode",
        type=str,
        default=None,
        choices=["alpha", "isolated"],
        help="Render mode for masks. Default is with occlusion.",
    )
    parser.add_argument(
        "--per-scene",
        action="store_true",
        help="Evaluate also per scene if run directory",
    )

    args = parser.parse_args()

    exp_dir = Path(args.model_dir)
    if not exp_dir.exists():
        print(f"Provided directory {exp_dir} does not exist")
        exit(1)

    is_eval_dir = (exp_dir / "scenes").exists()

    if is_eval_dir:
        model_dirs = [
            get_latest_model(model_dir)
            for model_dir in sorted((exp_dir / "scenes").iterdir())
        ]
    else:
        if not (exp_dir / "config.yaml").exists():
            exp_dir = get_latest_model(exp_dir)
        model_dirs = [exp_dir]

    if len(model_dirs) == 0:
        print("\nNo models found")
        exit(1)

    print(f"\nFound {len(model_dirs)} models")

    eval_subdir = (
        f"eval_results/inst3d{f'_{args.render_mode}' if args.render_mode is not None else ''}"
    )
    output_name = generate_eval_output_name()

    eval_cfg = OmegaConf.create(
        {
            "lang_model": args.lang_model,
            "pred_type": args.pred_type,
            "pred_threshold": args.pred_threshold,
            "mask_threshold": args.mask_threshold,
            "render_mode": args.render_mode,
        }
    )

    results: list[tuple[Path, Config, dict[str, Any]]] = []

    for result in eval_3d_ovs_inst_3d(
        model_dirs,
        args.lang_model,
        args.pred_threshold,
        args.mask_threshold,
        args.pred_type,
        args.render_mode,
    ):
        if is_eval_dir:
            results.append((result[0], result[1], result[3]))
            if not args.per_scene:
                continue
        # Store results per model directory
        output_path = result[0] / eval_subdir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(eval_cfg, output_path / "eval_config.yaml")
        save_lerf_ovs_results([(result[0], result[1], result[3])], output_path)

    if is_eval_dir and len(results) > 0:
        run_output_path = exp_dir / eval_subdir / output_name
        run_output_path.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(eval_cfg, run_output_path / "eval_config.yaml")
        save_lerf_ovs_results(results, run_output_path)
