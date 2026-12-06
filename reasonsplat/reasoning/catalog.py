"""VLM-based scene catalog generation for SSG.

Provides:
    - selected_views(): pick diverse test views for VLM input.
    - vlm_generate_catalog(): call VLM with images → object list.
    - vlm_catalog_to_ssg(): convenience: VLM catalog → SSG building.
"""

import base64
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reasonsplat.language import LanguageModel
from reasonsplat.reasoning.provider import get_vlm_provider, load_api_keys
from reasonsplat.reasoning.ssg import build_ssg, ssg_to_text


def _visible_from_camera(
    centroid: torch.Tensor,
    cam: Any,
    margin: int = 10,
    min_px: int = 1600,
    min_obj_size: float = 0.04,
) -> bool:
    """Check if a 3D point is visible from a camera and large enough to recognize.

    Args:
        centroid: 3D point to check.
        cam: Camera object.
        margin: Pixel margin for image boundary check.
        min_px: Minimum projected pixel area to be considered recognizable.
        min_obj_size: Assumed minimum object real-world size (meters).
    """
    p_homo = torch.cat([centroid, torch.tensor([1.0], device=centroid.device)])
    clip = cam.full_proj_transform @ p_homo
    if clip[3].abs() < 1e-8:
        return False
    ndc = clip[:3] / clip[3]

    if ndc[2] < 0:
        return False

    w, h = cam.image_width, cam.image_height
    px = (ndc[0] + 1) * 0.5 * w
    py = (1 - ndc[1]) * 0.5 * h

    if not ((-margin <= px < w + margin) and (-margin <= py < h + margin)):
        return False

    # Estimate pixel area: larger distance → smaller projection
    # focal_x = (w/2) / tan(fovX/2), pixel_extent ≈ focal_x * obj_size / distance
    dist = torch.norm(centroid - cam.camera_center).item()
    if dist < 0.01:
        return False
    focal_x = (w / 2) / __import__('math').tan(cam.fovX / 2)
    pixel_extent = focal_x * min_obj_size / dist
    return (pixel_extent * pixel_extent) >= min_px


def selected_views(
    cameras: list[Any],
    centroids: torch.Tensor | None = None,
    k: int = 5,
    beta: float = 0.3,
    gamma: float = 0.4,
    image_dir: Path | None = None,
) -> list[int]:
    """Select up to k diverse, informative views for VLM input.

    When total views <= k, returns all (no selection needed).

    When centroids is provided, uses a hybrid strategy:
      1. Only the first 80 % of cameras (by index) are considered.
      2. Within each segment, the least sharp 50 % of cameras are
         excluded by Laplacian-variance sharpness filtering (requires
         ``image_dir``).
      3. The trajectory is split into k equal-length segments.
      4. Within each segment, the camera that adds the most
         **rarity-weighted newly visible centroids** is chosen.
      5. If the best score in a segment is too weak, falls back to
         **spatial diversity** — pick the camera furthest from any
         already-selected camera (3D maximin).

    When centroids is None, falls back to position-diversity selection.

    Args:
        cameras: List of Camera objects.
        centroids: (M, 3) cluster centroid positions, or None.
        k: Number of views to select.
        beta: Kept for backward compat, unused.
        gamma: Kept for backward compat, unused.
        image_dir: Directory with ``{camera.name}.jpg`` for Laplacian
            sharpness filtering.  ``None`` to skip (default).

    Returns:
        Sorted list of selected camera indices.
    """
    n = len(cameras)
    if n <= k:
        return list(range(n))

    selected = (
        _select_by_rarity(cameras, centroids, k, image_dir=image_dir)
        if centroids is not None
        else _select_by_diversity(cameras, k)
    )

    names = [getattr(cameras[i], 'name', str(i)) for i in selected]
    print(f"  Selected {len(selected)} views: {names}")

    return sorted(selected)


def _select_by_diversity(cameras: list[Any], k: int) -> list[int]:
    """Fallback: greedy maximin camera position diversity."""
    centers = torch.stack([cam.camera_center for cam in cameras])
    n = len(cameras)
    selected = [0]
    selected_set = {0}
    for _ in range(k - 1):
        best_i = max(
            (i for i in range(n) if i not in selected_set),
            key=lambda i: torch.norm(centers[i] - centers[selected], dim=1).min().item(),
        )
        selected.append(best_i)
        selected_set.add(best_i)
    return selected


def _select_by_rarity(
    cameras: list[Any],
    centroids: torch.Tensor,
    k: int,
    image_dir: Path | None = None,
) -> list[int]:
    """Segmented rarity-weighted view selection with spatial diversity fallback.

    Strategy:
      - Only the first 80 % of cameras are considered; the last 20 % of
        frames from the capture trajectory are often lower quality.
      - The valid camera range is split into *k* equal-length segments.
      - Within each segment, every camera is scored by the **rarity-weighted
        sum of newly visible centroids** — centroids that no previously
        selected camera has seen.  This forces each selected view to bring
        genuinely new semantic content.
      - If the top score in a segment is too weak, falls back to
        **spatial diversity** — pick the camera whose 3D position
        maximises the minimum distance to all already-selected cameras.

    Rarity formula::

        rarity(j) = 1 / count(cameras_that_see_centroid_j)
        score(i)  = sum(rarity(j) for j in newly_visible_from_camera_i)

    A centroid seen by few cameras gets a high rarity weight, so the
    algorithm naturally prioritises rarely-visible objects even when
    they appear in a camera with few total visible centroids.

    Args:
        cameras: List of Camera objects.
        centroids: (M, 3) centroid positions.
        k: Number of views to select.

    Returns:
        List of selected camera indices (sorted).
    """
    n_cams = len(cameras)
    device = centroids.device

    # Only consider first 80% of cameras (later frames often lower quality)
    valid_n = int(n_cams * 0.8)
    if valid_n < k:
        valid_n = n_cams
    print(f"  View selection: {valid_n}/{n_cams} cameras (first 80%), k={k}")

    # Build visibility matrix: (valid_n, m) bool
    m = len(centroids)
    visible = torch.zeros(valid_n, m, dtype=torch.bool, device=device)
    for ci in range(valid_n):
        for cj in range(m):
            visible[ci, cj] = _visible_from_camera(centroids[cj], cameras[ci])

    # Pre-compute rarity per centroid (inverse of visibility count)
    vis_count = visible.sum(dim=0).clamp(min=1)
    rarity = 1.0 / vis_count.float()  # (m,)

    # Pre-compute camera 3D centers for spatial diversity fallback
    cam_centers = torch.stack(
        [cameras[i].camera_center.to(device) for i in range(valid_n)]
    )

    # Pre-compute Laplacian variance per camera (if image_dir provided)
    lap_vars: list[float] | None = None
    if image_dir is not None:
        try:
            import cv2
            lap_vars_list = []
            for i in range(valid_n):
                cam = cameras[i]
                img_path = image_dir / f"{cam.name}.jpg"
                if not img_path.exists():
                    lap_vars_list.append(0.0)
                else:
                    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    lap = cv2.Laplacian(gray, cv2.CV_64F)
                    lap_vars_list.append(lap.var())
            lap_vars = lap_vars_list
        except ImportError:
            print("  (cv2 not available, skipping Laplacian sharpness filter)")
            lap_vars = None

    # Segment-based selection
    selected: list[int] = []
    covered = torch.zeros(m, dtype=torch.bool, device=device)
    MIN_RARITY_SCORE = 1e-4  # below this → spatial diversity fallback

    for seg_idx in range(k):
        start = int(seg_idx * valid_n / k)
        end = int((seg_idx + 1) * valid_n / k)
        seg_indices = list(range(start, end))
        if not seg_indices:
            continue

        # Per-segment sharpness filtering: exclude bottom 50% by Laplacian variance
        if lap_vars is not None:
            seg_laps = [lap_vars[i] for i in seg_indices]
            sorted_laps = sorted(seg_laps)
            thr = sorted_laps[max(1, len(seg_indices) // 2)]  # median
            # Collect indices within the segment that pass the filter
            pass_indices = [i for i in seg_indices if lap_vars[i] > thr]
            if pass_indices:
                seg_indices = pass_indices
            # If all were filtered out, keep the original segment list

        # Score each camera in segment by rarity-weighted NEW coverage
        seg_visible = visible[seg_indices]  # (L, m)
        # Mask out already covered centroids
        new_visible = seg_visible & ~covered.unsqueeze(0)  # (L, m)
        scores = (new_visible.float() @ rarity).cpu()  # (L,)

        best_score = scores.max().item()
        if best_score > MIN_RARITY_SCORE:
            best_local = scores.argmax().item()
            best_global = seg_indices[best_local]
        else:
            # Fallback: spatial diversity — maximise min 3D distance
            # to any already-selected camera
            if not selected:
                best_global = seg_indices[len(seg_indices) // 2]
            else:
                sel_centers = cam_centers[selected]  # (S, 3)
                seg_centers = cam_centers[seg_indices]  # (L, 3)
                dists = torch.cdist(seg_centers, sel_centers)  # (L, S)
                min_dists = dists.min(dim=1).values
                best_global = seg_indices[min_dists.argmax().item()]

        selected.append(best_global)
        covered |= visible[best_global]

    return sorted(selected)


VLM_CATALOG_PROMPT = """You are an object detection assistant. I will give you {n} different views of the same indoor scene. Synthesize all views and list every semantically meaningful foreground object.

Generate one short English category per object, suitable for CLIP text matching.

Rules:
- Deduplicate: list each object once across all views.
- For multiple similar instances that look different, add enough detail to
  distinguish them (e.g. "rubber duck with red hat", "rubber duck with
  black shoes").
- For a solo instance of a kind, keep it minimal: core noun with optional
  color prefix (e.g. "white sheep", "red apple").
- Stacked/touching objects of different categories must be listed separately:
  a plate with cookies → "plate, cookies".
- Ignore large furniture and background surfaces that are not the target
  of referential queries: tables, sofas, shelves, walls, floors, windows,
  and any humans.
- Output ONLY a comma-separated list — no numbering, no other text.

Example:
  rubber duck with red hat, rubber duck with black shoes, green apple,
  wooden chair, ceramic mug, old camera

Objects:"""


def encode_image(image_path: Path) -> str:
    """Read image and return base64 data URI."""
    with open(image_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    return f"data:image/jpeg;base64,{b64}"


def vlm_generate_catalog(
    image_paths: list[Path],
    provider: str = "qwen",
    keys: dict[str, str] | None = None,
    model: str | None = None,
    timeout: int | None = None,
) -> list[str]:
    """Call VLM with multi-view images to list scene objects.

    Uses CLIP-friendly language in the prompt for better downstream matching.

    Args:
        image_paths: Path to test images (JPEG).
        provider: VLM provider name (``"qwen"``, ``"qwen3.8-flash"``,
            ``"kimi"``, or ``"deepseek-flash"``).
        keys: API keys dict. Loaded from environment variables if ``None``.
        model: Model name override. Uses provider default if ``None``.
        timeout: Request timeout. Uses provider default if ``None``.

    Returns:
        Sorted list of category names.
    """
    if not image_paths:
        return []

    if keys is None:
        keys = load_api_keys()

    encoded = [encode_image(p) for p in image_paths]
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": e}} for e in encoded
    ]
    prompt = VLM_CATALOG_PROMPT.format(n=len(image_paths))

    provider_fn = get_vlm_provider(provider)
    try:
        text = provider_fn(content, prompt, keys, model=model, timeout=timeout)
    except Exception as e:
        raise RuntimeError(f"{provider} VLM API failed: {e}") from e

    # Parse comma-separated list
    raw_items = [x.strip().rstrip(".") for x in text.split(",") if x.strip()]
    # Deduplicate while preserving order
    seen: set[str] = set()
    catalog: list[str] = []
    for item in raw_items:
        if item.lower() not in seen:
            seen.add(item.lower())
            catalog.append(item)

    return sorted(catalog)


def vlm_catalog_to_ssg_text(
    image_paths: list[Path],
    lang_model: LanguageModel,
    lang_embeddings: torch.Tensor,
    cluster_ids: torch.Tensor,
    all_labels: torch.Tensor,
    xyz: torch.Tensor,
    scene_name: str = "",
    min_gaussians: int = 200,
    provider: str = "qwen",
    keys: dict[str, str] | None = None,
) -> tuple[str, dict]:
    """Convenience: VLM catalog → SSG build → SSG text.

    Args:
        image_paths: Test image paths (for VLM).
        lang_model, lang_embeddings, cluster_ids, all_labels, xyz:
            Same as :func:`build_ssg`.
        scene_name: Scene name for SSG text.
        min_gaussians: Min cluster size for SSG.
        provider: VLM provider name.
        keys: API keys dict. Loaded from environment variables if ``None``.

    Returns:
        ``(ssg_text, ssg)`` — ssg_text ready for LLM reasoning.
    """
    catalog = vlm_generate_catalog(
        image_paths, provider=provider, keys=keys,
    )
    if not catalog:
        return ("No objects detected by VLM.", {})

    print(f"  VLM catalog ({len(catalog)} objects): {', '.join(catalog)}")

    ssg = build_ssg(
        lang_embeddings=lang_embeddings,
        cluster_ids=cluster_ids,
        all_labels=all_labels,
        xyz=xyz,
        category_list=catalog,
        lang_model=lang_model,
        min_gaussians=min_gaussians,
    )
    ssg_text = ssg_to_text(ssg, scene_name=scene_name)
    return ssg_text, ssg


def _select_best_name(
    candidate_names: list[str],
    lang_model: LanguageModel,
    image_embeddings: torch.Tensor,
) -> str:
    """From candidate synonyms, pick the name best matching scene images.

    Args:
        candidate_names: Multiple VLM outputs for (likely) the same object.
        lang_model: LanguageModel for encoding names.
        image_embeddings: ``(N_views, D)`` normalized CLIP image embeddings.

    Returns:
        The candidate name with highest average CLIP similarity to the images.
    """
    embeds = lang_model.embed_text(
        [lang_model.prompt_template.format(n) for n in candidate_names],
        normalize=True,
    )  # (N, D)
    # similarities: (N, N_views) → mean across views
    sims = embeds @ image_embeddings.T  # (N, N_views)
    mean_sims = sims.mean(dim=1)  # (N,)
    best_idx = mean_sims.argmax().item()
    return candidate_names[best_idx]


def verify_catalog(
    catalog: list[str],
    lang_model: LanguageModel,
    image_embeddings: torch.Tensor,
    threshold: float = 0.15,
) -> list[str]:
    """Remove categories whose visual match to the scene is too weak.

    For each category, computes the max CLIP cosine similarity between its
    text embedding and the image embeddings.  Items below *threshold* are
    likely VLM hallucinations and are dropped.

    Args:
        catalog: Category names (from VLM).
        lang_model: LanguageModel for encoding names.
        image_embeddings: ``(N_views, D)`` normalized CLIP image embeddings.
        threshold: Minimum text-image similarity to keep a category.

    Returns:
        Filtered catalog (sorted).
    """
    if not catalog:
        return []

    embeds = lang_model.embed_text(
        [lang_model.prompt_template.format(n) for n in catalog],
        normalize=True,
    )  # (N, D)
    sims = embeds @ image_embeddings.T  # (N, N_views)
    max_sims = sims.max(dim=1).values  # (N,)

    kept: list[str] = []
    for name, ms in zip(catalog, max_sims.tolist()):
        if ms >= threshold:
            kept.append(name)
        else:
            print(f"  ⚠ Hallucination filter removed '{name}' "
                  f"(max CLIP sim to images: {ms:.3f} < {threshold})")

    return sorted(kept)


def merge_catalogs(
    catalogs: list[list[str]],
    lang_model: LanguageModel,
    sim_threshold: float = 0.7,
    image_embeddings: torch.Tensor | None = None,
    verification_threshold: float = 0.15,
) -> list[str]:
    """Merge catalogs from multiple VLM sources using CLIP similarity.

    For each pair of items from different sources:
      - If CLIP cosine similarity > *sim_threshold* → they refer to the same
        object; the name best matching the scene images is kept.
      - Otherwise → both kept (one may be a hallucination).

    When *image_embeddings* is provided, each merged group's winning name
    is chosen by :func:`_select_best_name` instead of simply taking the
    longest string.  After merging, all kept items are passed through
    :func:`verify_catalog` to filter out likely hallucinations.

    Args:
        catalogs: List of catalogs, one per VLM source.
        lang_model: LanguageModel for encoding category names.
        sim_threshold: Threshold for considering two names the same object.
        image_embeddings: ``(N_views, D)`` normalized CLIP image embeddings.
            When ``None``, name selection falls back to "longest name wins"
            and no verification is performed.
        verification_threshold: Minimum text-image CLIP similarity to keep
            a category (only used when *image_embeddings* is provided).

    Returns:
        Merged, optionally verified, sorted catalog.
    """
    if len(catalogs) == 1:
        return verify_catalog(
            catalogs[0], lang_model, image_embeddings, verification_threshold,
        ) if image_embeddings is not None else catalogs[0]

    # Encode all catalog items
    all_items: list[tuple[str, int]] = []
    for src_idx, cat in enumerate(catalogs):
        for item in cat:
            all_items.append((item, src_idx))

    if not all_items:
        return []

    texts = [item for item, _ in all_items]
    text_embeds = lang_model.embed_text(
        [lang_model.prompt_template.format(t) for t in texts],
        normalize=True,
    )  # (N, D)

    n = len(texts)
    merged: list[str] = []
    used = [False] * n

    for i in range(n):
        if used[i]:
            continue
        candidates = [i]
        used[i] = True
        # Find all matching items from other sources
        for j in range(i + 1, n):
            if used[j]:
                continue
            if all_items[i][1] == all_items[j][1]:
                continue  # same source, skip
            sim = float((text_embeds[i] @ text_embeds[j]).item())
            if sim > sim_threshold:
                candidates.append(j)
                used[j] = True

        candidate_names = [texts[k] for k in candidates]

        if image_embeddings is not None and len(candidate_names) > 1:
            # Pick the name that best matches the actual scene images
            best_name = _select_best_name(
                candidate_names, lang_model, image_embeddings,
            )
        else:
            # Fallback: keep the longest name
            best_name = max(candidate_names, key=len)

        merged.append(best_name)

    # Optional: verify against images (filter hallucinations)
    if image_embeddings is not None:
        merged = verify_catalog(
            merged, lang_model, image_embeddings, verification_threshold,
        )

    return sorted(merged)
