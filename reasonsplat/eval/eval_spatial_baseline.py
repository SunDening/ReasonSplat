"""Baseline and LLM-augmented evaluation with refer_desc prompts.

Usage (baseline):
    python reasonsplat/eval/eval_spatial_baseline.py <exp_dir> --lang-model masqclip

Usage (LLM spatial reasoning):
    python reasonsplat/eval/eval_spatial_baseline.py <exp_dir> --lang-model masqclip --use-llm
"""

import json
import os
import typing
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from omegaconf import OmegaConf

from reasonsplat.eval.eval_lerf_ovs import (
    compute_masks_inst_3d,
    evaluate_lerf_ovs_metrics,
    save_lerf_ovs_results,
)
from reasonsplat.eval.utils import (
    generate_eval_output_name,
    get_scene_model_configs,
)
from reasonsplat.language import LanguageModel
from reasonsplat.reasoning.catalog import (
    selected_views,
    vlm_generate_catalog,
    VLM_CATALOG_PROMPT,
)
from reasonsplat.reasoning.provider import load_api_keys
from reasonsplat.reasoning.spatial import llm_reason, llm_reason_multi
from reasonsplat.reasoning.ssg import build_ssg, ssg_to_text
from reasonsplat.utils.setup_utils import get_latest_model, setup_from_config


def load_refer_prompts(label_scene_path: Path) -> list[dict[str, str]]:
    """Load (refer_prompt, target_category) from object refer_desc fields.

    Each frame.json has objects with:
        category: str           — e.g. "coffee mug"
        refer_desc: str         — e.g. "the object between the plate and the stuffed bear"

    Returns a list of dicts:
        [{"prompt": "...", "target": "..."}, ...]

    These prompts are referential descriptions where the target category
    does NOT appear in the prompt text.
    """
    prompts: list[dict[str, str]] = []
    frames = sorted(label_scene_path.glob("*.json"))
    if not frames:
        print(f"  ⚠ No JSON files found in {label_scene_path}")
        return prompts

    for fp in frames:
        with open(fp) as f:
            data = json.load(f)
        for obj in data.get("objects", []):
            rs = obj.get("refer_desc", "").strip()
            cat = obj.get("category", "").strip()
            if rs and cat:
                prompts.append({"prompt": rs, "target": cat})

    # Deduplicate: same prompt may appear in multiple frames
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for p in prompts:
        key = p["prompt"]
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


@torch.no_grad()
def eval_spatial_baseline(
    model_paths: list[Path],
    lang_model_type: str,
    pred_threshold: float = 0.85,
    mask_threshold: float = 0.3,
    pred_type: str = "max",
    render_mode: str | None = None,
    use_llm: bool = False,
    ssg_min_gaussians: int = 100,
    vlm_catalog: bool = False,
    reasoning_model: str = "kimi",
    vlm_provider: str = "kimi",
    vlm_timeout: int = 300,
    llm_provider: str = "deepseek-flash",
    llm_reasoning: bool = False,
    enable_spatial_relations: bool = True,
):
    """Evaluate using refer_desc descriptions as prompts.

    Baseline mode (use_llm=False):
        Cosine similarity between refer_desc FULL TEXT and instance embeddings.
    LLM mode (use_llm=True):
        Build SSG → LLM reasons over spatial layout → outputs target category
        → cosine similarity between CATEGORY NAME and instance embeddings.
    VLM catalog (vlm_catalog=True, requires use_llm=True):
        SSG is built from VLM-generated categories instead of GT annotations.

    Args:
        model_paths: List of model directories.
        lang_model_type: Language model type (clip, siglip, masqclip).
        pred_threshold: Threshold for instance selection.
        mask_threshold: Threshold for binarizing rendered masks.
        pred_type: Prediction type (max, output, cosine).
        render_mode: Render mode (None, isolated, alpha).

    Yields:
        (model_path, config, predictions, metrics)
    """
    lerf_ovs_label_path_env = os.environ.get("LERF_OVS_LABEL_PATH")
    assert lerf_ovs_label_path_env is not None, "LERF_OVS_LABEL_PATH is not set."
    label_base = Path(lerf_ovs_label_path_env)

    scene_model_configs = get_scene_model_configs(model_paths)
    lang_model = LanguageModel(lang_model_type)

    for scene_name, configs in scene_model_configs.items():
        scene_label_path = label_base / scene_name
        print(f"\n{'='*60}")
        print(f"Scene: {scene_name}")
        print(f"{'='*60}")

        # 1. Load refer prompts (refer_desc → target category)
        refer_prompts = load_refer_prompts(scene_label_path)
        if not refer_prompts:
            print(f"  ⚠ No refer prompts found for {scene_name}, skipping.")
            continue

        query_prompts = [p["prompt"] for p in refer_prompts]
        target_categories = [p["target"] for p in refer_prompts]

        print(f"  Refer prompts: {len(query_prompts)}")
        for i, (q, t) in enumerate(zip(query_prompts, target_categories)):
            print(f"    [{i}] prompt='{q[:60]}...' → target='{t}'")

        # 2. Load original annotations for GT masks
        from reasonsplat.eval.eval_lerf_ovs import get_annotations

        gt_annotations, _ = get_annotations(scene_label_path)
        test_frame_names = [x.frame.stem for x in gt_annotations]
        print(f"  Test frames: {len(test_frame_names)}")

        for model_path, config in configs:
            print(f"\n  Model: {model_path}")
            model_params = config.model
            model_params.eval = True
            model_params.mask_subdir = None

            setup_params = setup_from_config(config, model_path)

            # Align test cameras with frame names
            test_cameras = setup_params.scene.get_test_cameras()
            test_image_cameras = [
                next(c for c in test_cameras if c.name == test_name)
                for test_name in test_frame_names
            ]

            # 4. Load instance embeddings and labels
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
                dim=-1, keepdim=True
            )

            # Mark invalid clusters as noise in labels
            unique_labels = torch.unique(valid_labels)
            unique_labels = unique_labels[unique_labels != -1]
            assert unique_labels.shape[0] == valid_clusters.shape[0]
            for label, valid in zip(unique_labels, valid_clusters):
                if not valid:
                    valid_labels[valid_labels == label] = -1

            # 5. Build text embeddings for refer prompts
            if use_llm:
                # LLM mode: build SSG → LLM reasons → use category name for matching
                xyz = setup_params.gaussians.get_xyz.detach().cpu()
                opacities = setup_params.gaussians.get_opacity.detach().cpu().squeeze(-1)
                cluster_ids = unique_labels[valid_clusters]

                if vlm_catalog:
                    # VLM catalog: select diverse views
                    train_cameras = setup_params.scene.get_train_cameras()
                    # Compute cluster centroids for rarity-balanced view selection
                    train_labels = valid_labels.cuda()
                    train_xyz = setup_params.gaussians.get_xyz.detach().cuda()
                    unique_cid = train_labels.unique()
                    unique_cid = unique_cid[unique_cid != -1]
                    centroids = torch.stack(
                        [train_xyz[train_labels == cid].mean(dim=0) for cid in unique_cid]
                    )
                    view_idx = selected_views(
                        train_cameras, centroids=centroids, k=5,
                        image_dir=Path(model_params.source_path) / "images",
                    )
                    img_dir = Path(model_params.source_path) / "images"
                    img_paths = [img_dir / f"{train_cameras[i].name}.jpg"
                                 for i in view_idx]
                    # Load API keys once for all VLM/LLM calls
                    api_keys = load_api_keys()

                    print(f"\n  VLM: {len(view_idx)} views selected from "
                          f"{len(train_cameras)} training images, "
                          f"generating catalog ({vlm_provider})...")
                    category_list = vlm_generate_catalog(
                        img_paths, provider=vlm_provider, keys=api_keys,
                        timeout=vlm_timeout,
                    )
                    print(f"    VLM categories ({len(category_list)}): "
                          f"{', '.join(category_list)}")
                else:
                    _, category_list = get_annotations(scene_label_path)
                    # Load API keys for LLM calls (no VLM catalog needed)
                    api_keys = load_api_keys()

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
                # Only reliable categories are available as LLM answers.
                # Low-reliability entries (background, sub-parts without 3D instances)
                # are shown in SSG text but excluded from valid answer options.
                valid_categories = set(
                    k for k, v in ssg.items() if v.reliability in ("high", "medium")
                )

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
                # Baseline mode: use refer_desc full text directly
                text_embeddings = lang_model.embed_text(
                    [lang_model.prompt_template.format(x) for x in query_prompts],
                    normalize=True,
                )

            # 6. Predict masks
            pred_masks: npt.NDArray = compute_masks_inst_3d(
                text_embeddings,
                lang_embeddings,
                lang_model,
                test_image_cameras,
                setup_params.gaussians,
                model_params,
                valid_labels.cuda(),
                pred_threshold,
                mask_threshold,
                setup_params.device,
                pred_type,
                render_mode,
            ).numpy()

            # pred_masks shape: (B, P, H, W) where P = number of refer prompts
            assert pred_masks.ndim == 4, (
                f"Expected 4D (B, P, H, W), got {pred_masks.ndim}D"
            )

            # 6. Build predictions dict keyed by refer prompt
            predictions: dict[str, dict[str, npt.NDArray[np.bool_]]] = {}
            for cam_i, cam_name in enumerate(test_frame_names):
                frame_preds: dict[str, npt.NDArray[np.bool_]] = {}
                for prompt_i, prompt in enumerate(query_prompts):
                    frame_preds[prompt] = pred_masks[cam_i, prompt_i]
                predictions[cam_name] = frame_preds

            # 7. Build GT annotations with refer prompt entries (refer_desc → target mask)
            refer_gt = _build_refer_gt(
                gt_annotations, refer_prompts
            )

            # 8. Evaluate using original metrics
            metrics = evaluate_lerf_ovs_metrics(refer_gt, predictions)

            # Print per-prompt results
            print("\n  Per-prompt results:")
            for cat_id in metrics["classes"]["average_iou"]:
                iou = metrics["classes"]["average_iou"][cat_id] * 100
                acc = metrics["classes"]["acc_025"][cat_id] * 100
                print(f"    {cat_id[:50]:50s} IoU={iou:.2f}%  Acc@0.25={acc:.2f}%")

            print(f"\n  Mean IoU: {metrics['all']['average_iou'] * 100:.2f}%")
            print(f"  Mean Acc@0.25: {metrics['all']['acc_025'] * 100:.2f}%")

            yield model_path, config, predictions, metrics


def _build_refer_gt(
    gt_annotations: list,
    refer_prompts: list[dict[str, str]],
):
    """Build GT annotations with refer_desc entries only.

    For each refer_desc prompt, adds a new entry in each frame's annotations
    where the key is the prompt text and the GT mask is the target category's original mask.
    Original category entries are removed — they are not in the predictions dict.
    """
    from reasonsplat.eval.eval_lerf_ovs import FrameAnnotation

    refer_gt: list[FrameAnnotation] = []
    for frame_anno in gt_annotations:
        new_annos: dict[str, object] = {}
        for sp in refer_prompts:
            prompt = sp["prompt"]
            target = sp["target"]
            if target in frame_anno.annotations:
                new_annos[prompt] = frame_anno.annotations[target]
        refer_gt.append(
            FrameAnnotation(frame=frame_anno.frame, annotations=new_annos)
        )
    return refer_gt


# ── CLI ──────────────────────────────────────────────────────────────────

def print_summary_table(all_results: list[tuple]):
    """Print aggregate results across scenes."""
    print("\n" + "=" * 70)
    print("  Refer Baseline — Summary")
    print("=" * 70)
    print(f"{'Scene':<20} {'Prompts':<10} {'mIoU':<10} {'mAcc@0.25':<10}")
    print("-" * 70)
    total_iou = 0.0
    total_acc = 0.0
    total_weight = 0
    for result in all_results:
        model_path, config, metrics = result  # saved as (model_path, config, metrics)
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
        description="Refer Baseline: evaluate with refer_desc prompts"
    )
    parser.add_argument("exp_dir", type=Path, help="Path to model or eval directory")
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
        help="Threshold for instance selection",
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
        help="Render mode",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Enable LLM spatial reasoning (requires configured LLM API key)",
    )
    parser.add_argument(
        "--ssg-min-gaussians",
        type=int,
        default=100,
        help="Minimum cluster size for SSG matching (default: 100)",
    )
    parser.add_argument(
        "--vlm-catalog",
        action="store_true",
        help="Use VLM to generate category list instead of GT annotations",
    )
    parser.add_argument(
        "--reasoning-model",
        type=str,
        default="deepseek-flash",
        choices=["kimi", "qwen", "qwen3.8-flash", "deepseek", "deepseek-flash"],
        help="LLM for spatial reasoning (default: deepseek-flash). "
             "Use --llm-provider for fine-grained control.",
    )
    parser.add_argument(
        "--vlm-provider",
        type=str,
        default="kimi",
        choices=["qwen", "qwen3.8-flash", "kimi", "deepseek-flash"],
        help="VLM provider for catalog generation (default: kimi). "
             "qwen3.8-flash and deepseek-flash select their respective models.",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default=None,
        choices=["kimi", "qwen", "qwen3.8-flash", "deepseek", "deepseek-flash"],
        help="LLM provider for spatial reasoning (default: same as --reasoning-model)",
    )
    parser.add_argument(
        "--llm-reasoning",
        action="store_true",
        help="Enable chain-of-thought reasoning in LLM (default: closed). "
             "Note: Kimi uses extra_body['thinking'], DeepSeek uses reasoning_effort.",
    )
    parser.add_argument(
        "--disable-spatial-relations",
        action="store_true",
        help="Disable pre-computed near/between relations in SSG output",
    )
    parser.add_argument(
        "--vlm-timeout",
        type=int,
        default=300,
        help="VLM API timeout in seconds (default: 300, increase for thinking mode)",
    )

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
        print("VLM catalog enabled (GT annotations not used for SSG)")

    for result in eval_spatial_baseline(
        model_dirs,
        args.lang_model,
        args.pred_threshold,
        args.mask_threshold,
        args.pred_type,
        args.render_mode,
        use_llm=args.use_llm,
        ssg_min_gaussians=args.ssg_min_gaussians,
        vlm_catalog=args.vlm_catalog,
        reasoning_model=args.reasoning_model,
        vlm_provider=args.vlm_provider,
        vlm_timeout=args.vlm_timeout,
        llm_provider=llm_provider,
        llm_reasoning=args.llm_reasoning,
        enable_spatial_relations=not args.disable_spatial_relations,
    ):
        model_path, config, predictions, metrics = result
        results.append((model_path, config, metrics))

        # Save per-model results
        output_path = model_path / eval_subdir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            OmegaConf.create(vars(args)), output_path / "eval_config.yaml"
        )
        save_lerf_ovs_results(
            [(model_path, config, metrics)], output_path
        )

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
