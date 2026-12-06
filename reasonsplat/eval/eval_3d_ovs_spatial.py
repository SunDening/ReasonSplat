"""Spatial baseline evaluation for 3D-OVS dataset.

Reuses SSG/VLM/LLM reasoning pipeline from the spatial module.
Reads refer_desc prompts from scene/label/ and GT masks from scene/segmentations/.

Supports:
  - LLM mode:     refer_desc -> SSG -> LLM reasoning -> predict mask -> mIoU
  - VLM catalog:  VLM generates categories -> SSG -> LLM -> predict -> mIoU
  - VLM fusion:   Kimi + Qwen -> merged catalog -> SSG -> LLM -> predict -> mIoU
"""

import json
import os
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from omegaconf import OmegaConf

from reasonsplat.config import Config
from reasonsplat.eval.eval_3d_ovs import compute_3d_ovs_metrics
from reasonsplat.eval.eval_lerf_ovs import (
    compute_masks_inst_3d,
    save_lerf_ovs_results,
)
from reasonsplat.eval.metrics import calculate_iou, calculate_loc
from reasonsplat.eval.utils import (
    generate_eval_output_name,
    get_scene_model_configs,
)
from reasonsplat.language import LanguageModel
from reasonsplat.reasoning.catalog import (
    selected_views,
    vlm_generate_catalog,
    merge_catalogs,
    verify_catalog,
)
from reasonsplat.reasoning.provider import load_api_keys
from reasonsplat.reasoning.spatial import llm_reason_multi
from reasonsplat.reasoning.ssg import build_ssg, ssg_to_text
from reasonsplat.utils.setup_utils import get_latest_model, setup_from_config


@dataclass
class EvalFrameGT:
    """Ground-truth masks for one evaluation view."""
    view_id: str
    masks: dict[str, npt.NDArray[np.bool_]]  # category -> binary mask


def read_gt_masks(seg_path: Path, target_size: tuple[int, int] | None = None
                  ) -> tuple[list[EvalFrameGT], list[str]]:
    """Read 3D-OVS ground-truth segmentation masks."""
    view_dirs = sorted(d for d in seg_path.iterdir() if d.is_dir())
    if not view_dirs:
        raise FileNotFoundError(f"No segmentation views found in {seg_path}")

    all_categories: set[str] = set()
    gt_frames: list[EvalFrameGT] = []

    from PIL import Image
    from skimage.transform import resize as sk_resize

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


def load_refer_prompts(label_scene_path: Path) -> list[dict[str, str]]:
    """Load refer_desc prompts from 3D-OVS label JSONs.

    Each frame_<view_id>.json has objects with:
        category: str      — matches segmentations/<view_id>/<category>.png
        refer_desc: str    — spatial description of the object

    Returns list of {"prompt": refer_desc, "target": category}
    """
    prompts: list[dict[str, str]] = []
    for fp in sorted(label_scene_path.glob("*.json")):
        with open(fp) as f:
            data = json.load(f)
        for obj in data.get("objects", []):
            rs = obj.get("refer_desc", "").strip()
            cat = obj.get("category", "").strip()
            if rs and cat:
                prompts.append({"prompt": rs, "target": cat})

    # Deduplicate: same refer_desc may appear across frames
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for p in prompts:
        key = p["prompt"]
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _mask_to_bbox(mask: npt.NDArray[np.bool_]) -> npt.NDArray:
    """Derive bounding box array from a binary mask, compatible with calculate_loc."""
    rows = np.argwhere(mask)
    if len(rows) == 0:
        return np.array([[0, 0, 1, 1]], dtype=np.int32)
    y_min, x_min = rows.min(axis=0)
    y_max, x_max = rows.max(axis=0)
    return np.array([[x_min, y_min, x_max + 1, y_max + 1]], dtype=np.int32)


def compute_spatial_metrics(
    gt_frames: list[EvalFrameGT],
    refer_prompts: list[dict[str, str]],
    predictions: dict[str, dict[str, npt.NDArray[np.bool_]]],
) -> dict[str, Any]:
    """Compute per-prompt mIoU for spatial baseline evaluation.

    Each prompt (refer_desc) maps to a target category; the GT mask is
    the segmentation PNG for that category in each view.

    Returns metrics dict compatible with save_lerf_ovs_results.
    """
    ious: list[float] = []
    locs: list[bool] = []
    class_iou: dict[str, list[float]] = {}
    class_loc: dict[str, list[bool]] = {}

    for gt_frame in gt_frames:
        view_id = gt_frame.view_id
        frame_preds = predictions.get(view_id, {})
        for sp in refer_prompts:
            prompt = sp["prompt"]
            target = sp["target"]
            if prompt not in frame_preds or target not in gt_frame.masks:
                continue
            mask_gt = gt_frame.masks[target]
            mask_pred = frame_preds[prompt]
            iou = calculate_iou(mask_gt, mask_pred)
            bbox_gt = _mask_to_bbox(mask_gt)
            loc = calculate_loc(bbox_gt, mask_pred)
            class_iou.setdefault(prompt, []).append(iou)
            class_loc.setdefault(prompt, []).append(loc)
            ious.append(iou)
            locs.append(loc)

    if not ious:
        return {
            "classes": {"average_iou": {}, "average_loc": {},
                        "acc_025": {}, "acc_05": {}},
            "all": {"average_iou": 0.0, "average_loc": 0.0,
                    "acc_025": 0.0, "acc_05": 0.0},
        }

    total = len(ious)
    class_iou_avg = {p: float(np.mean(v)) for p, v in class_iou.items()}
    class_acc_025 = {
        p: float((np.array(v) > 0.25).sum() / len(v))
        for p, v in class_iou.items()
    }
    class_acc_05 = {
        p: float((np.array(v) > 0.5).sum() / len(v))
        for p, v in class_iou.items()
    }
    class_loc_avg = {p: float(np.mean(v)) for p, v in class_loc.items()}

    return {
        "classes": {
            "average_iou": class_iou_avg,
            "average_loc": class_loc_avg,
            "acc_025": class_acc_025,
            "acc_05": class_acc_05,
        },
        "all": {
            "average_iou": float(np.mean(ious)),
            "average_loc": float(np.mean(locs)),
            "acc_025": float((np.array(ious) > 0.25).sum() / total),
            "acc_05": float((np.array(ious) > 0.5).sum() / total),
        },
    }


@torch.no_grad()
def eval_3d_ovs_spatial(
    model_paths: list[Path],
    lang_model_type: str,
    pred_threshold: float = 0.85,
    mask_threshold: float = 0.3,
    pred_type: str = "max",
    render_mode: str | None = None,
    use_llm: bool = False,
    ssg_min_gaussians: int = 200,
    vlm_catalog: bool = False,
    vlm_fusion: bool = False,
    vlm_timeout: int = 180,
    vlm_provider: str = "kimi",
    llm_provider: str = "deepseek-flash",
    vlm_verify_threshold: float = 0.15,
    llm_reasoning: bool = False,
    enable_spatial_relations: bool = False,
):
    """Evaluate 3D-OVS with refer_desc prompts + optional LLM/VLM reasoning.

    Baseline mode (use_llm=False):
        refer_desc full text → CLIP matching → compare with GT masks.

    LLM mode (use_llm=True):
        Build SSG → LLM reasons over spatial layout → outputs target category
        → render mask → compare with GT mask from segmentations/.

    VLM catalog (vlm_catalog=True, requires use_llm=True):
        VLM generates categories from images → SSG → LLM reasoning.
    """
    scene_model_configs = get_scene_model_configs(model_paths)
    lang_model = LanguageModel(lang_model_type)

    for scene_name, configs in scene_model_configs.items():
        first_config = configs[0][1]
        source_path = Path(first_config.model.source_path)
        label_path = source_path / "label"
        seg_path = source_path / "segmentations"

        if not label_path.exists() or not seg_path.exists():
            print(f"\n[3D-OVS-Spatial] Missing label/ or segmentations/ in '{scene_name}', skip")
            continue

        print(f"\n{'='*60}")
        print(f"Scene: {scene_name}")
        print(f"{'='*60}")

        # 1. Load refer_desc prompts
        refer_prompts = load_refer_prompts(label_path)
        if not refer_prompts:
            print(f"  ⚠ No refer_desc prompts found for {scene_name}, skipping.")
            continue

        query_prompts = [p["prompt"] for p in refer_prompts]
        target_categories = [p["target"] for p in refer_prompts]
        print(f"  refer_desc prompts: {len(query_prompts)}")

        # 2. Read GT masks
        gt_frames, seg_categories = read_gt_masks(seg_path)
        seg_view_ids = [f.view_id for f in gt_frames]
        print(f"  Eval views: {len(seg_view_ids)}")

        for model_path, config in configs:
            print(f"\n  Model: {model_path}")
            model_params = config.model
            model_params.eval = True
            model_params.mask_subdir = None

            setup_params = setup_from_config(config, model_path)

            # Collect cameras and filter to segmentation views
            all_cameras = (
                setup_params.scene.get_test_cameras()
                + setup_params.scene.get_train_cameras()
            )
            eval_cameras = sorted(
                [c for c in all_cameras if c.name in seg_view_ids],
                key=lambda c: c.name,
            )
            if not eval_cameras:
                print(f"  ⚠ No cameras match seg view IDs {seg_view_ids}")
                continue

            # Load instance embeddings and labels
            valid_labels = torch.from_numpy(
                np.load(model_path / "clustering" / "labels.npy")
            )
            embeds_path = model_path / f"{lang_model_type}_embeddings.pth"
            embeds_data: dict = torch.load(embeds_path, weights_only=False)
            embeds_data.pop("config", None)

            valid_clusters = embeds_data["valid"]
            lang_embeddings = torch.from_numpy(
                embeds_data["embeddings"][valid_clusters]
            ).cuda()
            lang_embeddings = lang_embeddings / lang_embeddings.norm(
                dim=-1, keepdim=True,
            )

            unique_labels = torch.unique(valid_labels)
            unique_labels = unique_labels[unique_labels != -1]
            for label, valid in zip(unique_labels, valid_clusters):
                if not valid:
                    valid_labels[valid_labels == label] = -1

            # 3. LLM / baseline text embedding
            if use_llm:
                # ── LLM mode: SSG -> LLM reasoning ──────────────────────
                xyz = setup_params.gaussians.get_xyz.detach().cpu()
                opacities = setup_params.gaussians.get_opacity.detach().cpu().squeeze(-1)
                cluster_ids = unique_labels[valid_clusters]

                if vlm_catalog:
                    # VLM catalog: select diverse views from training images
                    all_train = setup_params.scene.get_train_cameras()
                    train_cameras = all_train
                    train_labels = valid_labels.cuda()
                    train_xyz = setup_params.gaussians.get_xyz.detach().cuda()
                    unique_cid = train_labels.unique()
                    unique_cid = unique_cid[unique_cid != -1]
                    centroids = torch.stack([
                        train_xyz[train_labels == cid].mean(dim=0)
                        for cid in unique_cid
                    ])
                    view_idx = selected_views(
                        train_cameras, centroids=centroids,
                        image_dir=source_path / "images",
                    )
                    img_dir = source_path / "images"
                    img_paths = [img_dir / f"{train_cameras[i].name}.jpg"
                                 for i in view_idx]
                    api_keys = load_api_keys()

                    from PIL import Image
                    pil_images = [Image.open(p).convert("RGB") for p in img_paths]

                    if vlm_fusion:
                        print(f"\n  VLM fusion: {len(view_idx)} views, "
                              f"calling Kimi + Qwen...")
                        cat_kimi = vlm_generate_catalog(
                            img_paths, provider="kimi", keys=api_keys,
                        )
                        cat_qwen = vlm_generate_catalog(
                            img_paths, provider="qwen", keys=api_keys,
                        )
                        img_np = np.stack([np.array(img) for img in pil_images])
                        image_tensors = lang_model.preprocess_images(img_np)
                        if lang_model.model_type == "masqclip":
                            B = image_tensors.shape[0]
                            dummy_masks = torch.ones(
                                B, 1, image_tensors.shape[2], image_tensors.shape[3],
                                dtype=torch.float32, device="cuda",
                            )
                            image_embeddings = lang_model.embed_images(
                                image_tensors.cuda(), masks=dummy_masks, normalize=True,
                            ).squeeze(1)
                        else:
                            image_embeddings = lang_model.embed_images(
                                image_tensors.cuda(), normalize=True,
                            )
                        category_list = merge_catalogs(
                            [cat_kimi, cat_qwen], lang_model,
                            image_embeddings=image_embeddings,
                            verification_threshold=vlm_verify_threshold,
                        )
                    else:
                        print(f"\n  VLM: {len(view_idx)} views, "
                              f"generating catalog ({vlm_provider})...")
                        category_list = vlm_generate_catalog(
                            img_paths, provider=vlm_provider, keys=api_keys,
                            timeout=vlm_timeout,
                        )
                        print(f"    VLM categories ({len(category_list)}): "
                              f"{', '.join(category_list)}")
                else:
                    # Use GT categories from segmentations
                    category_list = seg_categories
                    api_keys = load_api_keys()

                # Build SSG
                ssg = build_ssg(
                    lang_embeddings=lang_embeddings,
                    cluster_ids=cluster_ids.cuda(),
                    all_labels=valid_labels.cuda(),
                    xyz=xyz.cuda(),
                    category_list=category_list,
                    lang_model=lang_model,
                    min_gaussians=ssg_min_gaussians,
                    opacities=opacities.cuda(),
                )
                ssg_text = ssg_to_text(ssg, scene_name=scene_name,
                                       enable_spatial_relations=enable_spatial_relations)
                print(f"\n{'─'*60}")
                print(ssg_text)
                print(f"{'─'*60}")

                valid_categories = set(
                    k for k, v in ssg.items()
                    if v.reliability in ("high", "medium")
                )

                if not valid_categories:
                    print(f"  \n  ⚠ No reliable SSG entries, falling back to "
                          f"baseline (query → CLIP matching)")
                    text_embeddings = lang_model.embed_text(
                        [lang_model.prompt_template.format(x) for x in query_prompts],
                        normalize=True,
                    )
                else:
                    print(f"\n  Running LLM reasoning for {len(query_prompts)} prompts "
                          f"({llm_provider})...")
                    llm_targets = llm_reason_multi(
                        ssg_text, query_prompts, valid_categories,
                        provider=llm_provider,
                        keys=api_keys,
                        enable_reasoning=llm_reasoning,
                    )
                    for pi, (prompt, target) in enumerate(zip(query_prompts, llm_targets)):
                        print(f"    [{pi}] {prompt[:50]}... → {target}")

                    text_embeddings = lang_model.embed_text(
                        [lang_model.prompt_template.format(t) for t in llm_targets],
                        normalize=True,
                    )
            else:
                # ── Baseline mode: refer_desc full text -> CLIP matching ──
                text_embeddings = lang_model.embed_text(
                    [lang_model.prompt_template.format(x) for x in query_prompts],
                    normalize=True,
                )

            # 4. Render predicted masks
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

            # 5. Build predictions dict keyed by refer_desc prompt
            predictions: dict[str, dict[str, npt.NDArray[np.bool_]]] = {}
            for cam_i, cam in enumerate(eval_cameras):
                frame_preds: dict[str, npt.NDArray[np.bool_]] = {}
                for prompt_i, prompt in enumerate(query_prompts):
                    frame_preds[prompt] = pred_masks[cam_i, prompt_i]
                predictions[cam.name] = frame_preds

            # 6. Resize GT masks to rendered resolution
            for gt_frame in gt_frames:
                matching_cam = next(
                    (c for c in eval_cameras if c.name == gt_frame.view_id), None
                )
                if matching_cam is None:
                    continue
                _, H, W = matching_cam.original_image.shape
                from skimage.transform import resize as sk_resize
                for cat in list(gt_frame.masks.keys()):
                    mask = gt_frame.masks[cat]
                    if mask.shape != (H, W):
                        gt_frame.masks[cat] = sk_resize(
                            mask.astype(float), (H, W), order=0,
                            preserve_range=True,
                        ).astype(bool)

            # 7. Evaluate (per-prompt IoU via refer_desc -> target category)
            metrics = compute_spatial_metrics(gt_frames, refer_prompts, predictions)

            # Print per-prompt results
            print("\n  Per-prompt results:")
            for prompt_id in metrics["classes"]["average_iou"]:
                iou = metrics["classes"]["average_iou"][prompt_id] * 100
                acc = metrics["classes"]["acc_025"][prompt_id] * 100
                print(f"    {prompt_id[:50]:50s} IoU={iou:.2f}%  Acc@0.25={acc:.2f}%")

            print(f"\n  Mean IoU: {metrics['all']['average_iou'] * 100:.2f}%")
            print(f"  Mean Acc@0.25: {metrics['all']['acc_025'] * 100:.2f}%")

            yield model_path, config, predictions, metrics


def print_summary_table(all_results: list[tuple]):
    """Print aggregate results across scenes."""
    print("\n" + "=" * 70)
    print("  3D-OVS Spatial — Summary")
    print("=" * 70)
    print(f"{'Scene':<20} {'Prompts':<10} {'mIoU':<10} {'mAcc@0.25':<10}")
    print("-" * 70)
    total_iou = 0.0
    total_acc = 0.0
    total_weight = 0
    for result in all_results:
        model_path, config, metrics = result
        scene_name = model_path.parent.parent.name
        n = len(metrics["classes"]["average_iou"])
        miou = metrics["all"]["average_iou"] * 100
        macc = metrics["all"]["acc_025"] * 100
        print(f"{scene_name:<20} {n:<10} {miou:<10.2f} {macc:<10.2f}")
        total_iou += miou * n
        total_acc += macc * n
        total_weight += n
    if total_weight > 0:
        print("-" * 70)
        print(f"{'Weighted Avg':<20} {total_weight:<10} "
              f"{total_iou / total_weight:<10.2f} {total_acc / total_weight:<10.2f}")
    print("=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="3D-OVS Spatial: evaluate with refer_desc + VLM/LLM reasoning"
    )
    parser.add_argument("exp_dir", type=Path, help="Path to model or eval directory")
    parser.add_argument("--lang-model", type=str, default="masqclip",
                        choices=["clip", "siglip", "masqclip"])
    parser.add_argument("--pred-type", type=str, default="max",
                        choices=["max", "output", "cosine"])
    parser.add_argument("--pred-threshold", type=float, default=0.85)
    parser.add_argument("--mask-threshold", type=float, default=0.3)
    parser.add_argument("--render-mode", type=str, default=None,
                        choices=["alpha", "isolated"])
    parser.add_argument("--use-llm", action="store_true",
                        help="Enable LLM spatial reasoning")
    parser.add_argument("--ssg-min-gaussians", type=int, default=100)
    parser.add_argument("--vlm-catalog", action="store_true",
                        help="Use VLM to generate categories instead of GT")
    parser.add_argument("--vlm-fusion", action="store_true",
                        help="Kimi + Qwen-VL fusion")
    parser.add_argument("--reasoning-model", type=str, default="deepseek-flash",
                        choices=["kimi", "qwen", "qwen3.8-flash",
                                 "deepseek", "deepseek-flash"])
    parser.add_argument("--vlm-provider", type=str, default="kimi",
                        choices=["qwen", "qwen3.8-flash", "kimi",
                                 "deepseek-flash"])
    parser.add_argument("--llm-provider", type=str, default=None,
                        choices=["kimi", "qwen", "qwen3.8-flash",
                                 "deepseek", "deepseek-flash"])
    parser.add_argument("--llm-reasoning", action="store_true",
                        help="Enable chain-of-thought in LLM")
    parser.add_argument("--enable-spatial-relations", action="store_true",
                        help="Enable pre-computed near/between relations in SSG output")
    parser.add_argument("--vlm-verify-threshold", type=float, default=0.15)
    parser.add_argument("--vlm-timeout", type=int, default=180,
                        help="VLM API request timeout in seconds")

    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    if not exp_dir.exists():
        print(f"Directory {exp_dir} does not exist")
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

    if not model_dirs:
        print("No models found")
        exit(1)

    print(f"Found {len(model_dirs)} model(s)")
    llm_provider = args.llm_provider or args.reasoning_model
    if args.use_llm:
        print(f"LLM spatial reasoning enabled ({llm_provider})")

    eval_subdir = "eval_results/spatial_baseline"
    output_name = generate_eval_output_name()
    results: list = []

    if args.use_llm and args.vlm_catalog:
        if args.vlm_fusion:
            print("VLM catalog enabled (Kimi + Qwen fusion)")
        else:
            print("VLM catalog enabled")

    for result in eval_3d_ovs_spatial(
        model_dirs,
        args.lang_model,
        args.pred_threshold,
        args.mask_threshold,
        args.pred_type,
        args.render_mode,
        use_llm=args.use_llm,
        ssg_min_gaussians=args.ssg_min_gaussians,
        vlm_catalog=args.vlm_catalog,
        vlm_fusion=args.vlm_fusion,
        vlm_timeout=args.vlm_timeout,
        vlm_provider=args.vlm_provider,
        llm_provider=llm_provider,
        vlm_verify_threshold=args.vlm_verify_threshold,
        llm_reasoning=args.llm_reasoning,
        enable_spatial_relations=args.enable_spatial_relations,
    ):
        model_path, config, predictions, metrics = result
        results.append((model_path, config, metrics))

        output_path = model_path / eval_subdir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            OmegaConf.create(vars(args)), output_path / "eval_config.yaml"
        )
        save_lerf_ovs_results([(model_path, config, metrics)], output_path)

    if results:
        print_summary_table(results)

        if is_eval_dir:
            run_output_path = exp_dir / eval_subdir / output_name
            run_output_path.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(
                OmegaConf.create(vars(args)), run_output_path / "eval_config.yaml"
            )
            save_lerf_ovs_results(results, run_output_path)

    print("\nDone.")
