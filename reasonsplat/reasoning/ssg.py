"""Semantic Spatial Graph (SSG) — builds a text-form 3D scene map for LLM reasoning.

SSG maps semantic category names to 3D instance centroids via cosine similarity
between CLIP text embeddings and per-cluster visual embeddings.

Pipeline:
    1. Pre-filter clusters: exclude tiny clusters (< 200 Gaussians) from matching.
       Tiny clusters are embedding noise and cause false matches.
    2. Match: for each category, find the best-matching cluster (cosine similarity).
    3. Centroid: centroid of the top-1 cluster (NOT multi-cluster average).
    4. Shape hint: classify object shape from bbox extents (long / flat / round / irregular).
    5. Outlier rejection: centroids > 3*MAD from the scene median are demoted
       to low reliability. This catches categories that matched to outlier clusters.
"""

from dataclasses import dataclass, field

import torch

from reasonsplat.language import LanguageModel

MIN_GAUSSIANS_FOR_MATCH = 200
MIN_GAUSSIANS_HIGH = 1000
MIN_GAUSSIANS_MEDIUM = 200
OUTLIER_MAD_THRESHOLD = 3.0


@dataclass
class SSGEntry:
    """One semantic category in the scene."""

    category: str
    clusters: list[int] = field(default_factory=list)
    centroid: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    )
    shape_hint: str = ""  # "long" / "flat" / "round" / "irregular"
    confidence: float = 0.0
    num_gaussians: int = 0
    reliability: str = "low"


def _cluster_stats(
    cluster_id: int,
    all_labels: torch.Tensor,
    xyz: torch.Tensor,
    opacities: torch.Tensor | None = None,
    bbox_percentile: float = 0.99,
) -> tuple[
    tuple[float, float, float],
    tuple[tuple[float, float, float], tuple[float, float, float]],
]:
    """Compute (centroid, (bbox_min, bbox_max)) for a single cluster.

    Centroid is opacity-weighted if *opacities* is provided.
    Bbox is trimmed to *bbox_percentile* to exclude outlier Gaussians
    that would inflate the reported extents.
    """
    mask = all_labels == cluster_id
    n = mask.sum().item()
    if n == 0:
        return (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    pts = xyz[mask]

    # Opacity-weighted centroid
    if opacities is not None:
        w = opacities[mask].float()
        w = w / w.sum()
        c = (pts * w.unsqueeze(-1)).sum(dim=0)
    else:
        c = pts.mean(dim=0)

    # Trim outliers for robust bbox
    dists = (pts - c).norm(dim=1)
    keep = dists <= dists.quantile(bbox_percentile)
    filtered = pts[keep]

    bmin = filtered.min(dim=0).values
    bmax = filtered.max(dim=0).values

    return (
        (c[0].item(), c[1].item(), c[2].item()),
        ((bmin[0].item(), bmin[1].item(), bmin[2].item()),
         (bmax[0].item(), bmax[1].item(), bmax[2].item())),
    )


def _shape_hint_from_bbox(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> str:
    """Classify shape from axis-aligned bounding box extents.

    Returns one of "long", "flat", "round", "irregular".
    """
    dx = max(bmax[0] - bmin[0], 1e-8)
    dy = max(bmax[1] - bmin[1], 1e-8)
    dz = max(bmax[2] - bmin[2], 1e-8)
    extents = sorted([dx, dy, dz])  # [short, medium, long]

    ratio_short_medium = extents[0] / max(extents[1], 1e-8)
    ratio_medium_long = extents[1] / max(extents[2], 1e-8)
    ratio_long_short = extents[2] / extents[0]

    # Flat: one dimension is much smaller, the other two are similar
    if ratio_short_medium < 0.3 and ratio_medium_long > 0.5:
        return "flat"
    # Long: one dimension is much larger than the other two
    if ratio_long_short > 2.5:
        return "long"
    # Round: all three dimensions are roughly similar
    if ratio_long_short < 1.5:
        return "round"
    return "irregular"


def _num_gaussians_in_cluster(cluster_id: int, all_labels: torch.Tensor) -> int:
    return int((all_labels == cluster_id).sum().item())


def _reject_outliers(
    ssg: dict[str, SSGEntry],
) -> dict[str, SSGEntry]:
    """Detect and demote centroid outliers via median absolute deviation.

    Categories that matched to far-out clusters (e.g. due to embedding noise)
    get their reliability downgraded to 'low' so the LLM ignores them.
    """
    centroids = torch.tensor(
        [entry.centroid for entry in ssg.values()],
    )
    if len(centroids) < 4:
        return ssg

    median = centroids.median(dim=0).values  # (3,)
    mad = (centroids - median).abs().median(dim=0).values  # (3,)
    mad = mad.clamp(min=0.1)  # avoid division by zero

    normalized_deviation = (centroids - median).abs() / mad  # (N, 3)
    is_outlier = normalized_deviation.max(dim=1).values > OUTLIER_MAD_THRESHOLD

    for idx, (name, entry) in enumerate(ssg.items()):
        if is_outlier[idx].item() and entry.reliability != "low":
            entry.reliability = "low"

    return ssg


def _cluster_centroid(
    cluster_id: int,
    all_labels: torch.Tensor,
    xyz: torch.Tensor,
    opacities: torch.Tensor | None = None,
) -> tuple[float, float, float]:
    """Quick centroid lookup for a single cluster.

    Uses opacity-weighted average if *opacities* is provided.
    """
    mask = all_labels == cluster_id
    n = mask.sum().item()
    if n == 0:
        return (0.0, 0.0, 0.0)
    pts = xyz[mask]
    if opacities is not None:
        w = opacities[mask].float()
        w = w / w.sum()
        c = (pts * w.unsqueeze(-1)).sum(dim=0)
    else:
        c = pts.mean(dim=0)
    return (c[0].item(), c[1].item(), c[2].item())


def build_ssg(
    lang_embeddings: torch.Tensor,
    cluster_ids: torch.Tensor,
    all_labels: torch.Tensor,
    xyz: torch.Tensor,
    category_list: list[str],
    lang_model: LanguageModel,
    pred_threshold: float = 0.85,
    min_gaussians: int = MIN_GAUSSIANS_FOR_MATCH,
    opacities: torch.Tensor | None = None,
) -> dict[str, SSGEntry]:
    """Build Semantic Spatial Graph.

    Args:
        lang_embeddings: (V, D) normalized instance embeddings for ALL clusters.
        cluster_ids: (V,) cluster ID for each embedding row.
        all_labels: (N,) per-Gaussian cluster labels; -1 for noise.
        xyz: (N, 3) Gaussian world coordinates.
        category_list: category names to match (from dataset annotations).
        lang_model: LanguageModel for text encoding.
        pred_threshold: matching threshold (same as original pipeline).
        min_gaussians: minimum cluster size to consider for matching.
        opacities: (N,) opacity values for weighted centroid computation.
            If None, uses arithmetic mean (original behaviour).

    Returns:
        Dict mapping category name -> SSGEntry.
    """
    device = xyz.device

    # 1. Pre-filter clusters: only large enough clusters participate in matching
    valid_cluster_ids_list = []
    for cid in cluster_ids.tolist():
        n = _num_gaussians_in_cluster(int(cid), all_labels)
        if n >= min_gaussians:
            valid_cluster_ids_list.append(int(cid))

    # Map: cluster_id -> index in original embeddings
    id_to_emb_idx = {int(cid): int(idx) for idx, cid in enumerate(cluster_ids.tolist())}

    valid_emb_indices = [
        id_to_emb_idx[cid]
        for cid in valid_cluster_ids_list
        if cid in id_to_emb_idx
    ]
    valid_emb_indices = torch.tensor(valid_emb_indices, device=device, dtype=torch.long)

    print(f"  SSG: {len(cluster_ids)} total clusters, "
          f"{len(valid_emb_indices)} with >= {min_gaussians} Gaussians")

    if len(valid_emb_indices) == 0:
        return {}

    # 2. Encode category names and compute cosine similarity on valid subset
    text_embeds = lang_model.embed_text(
        [lang_model.prompt_template.format(cat) for cat in category_list],
        normalize=True,
    )

    lang_subset = lang_embeddings[valid_emb_indices]
    sim = lang_subset @ text_embeds.T  # (V_valid, C)

    # 3. Match each category
    ssg: dict[str, SSGEntry] = {}

    for cat_idx, cat_name in enumerate(category_list):
        # Top-1 among valid clusters
        top1_idx_in_subset = sim[:, cat_idx].argmax().item()
        top1_emb_idx = int(valid_emb_indices[top1_idx_in_subset].item())
        top1_cluster_id = int(cluster_ids[top1_emb_idx].item())
        top1_sim = float(sim[top1_idx_in_subset, cat_idx].item())
        top1_n = _num_gaussians_in_cluster(top1_cluster_id, all_labels)

        # Collect all matched clusters (for later rendering)
        pred = sim[:, cat_idx] - sim[:, cat_idx].min()
        matched_mask = pred >= pred.max() * pred_threshold
        matched_emb = valid_emb_indices[matched_mask]
        all_matched = [int(cluster_ids[int(idx)].item()) for idx in matched_emb.tolist()]
        if top1_cluster_id not in all_matched:
            all_matched.append(top1_cluster_id)

        # Centroid + bbox from top-1 cluster
        centroid, bbox = _cluster_stats(
            top1_cluster_id, all_labels, xyz, opacities=opacities,
        )

        # Shape hint from bbox extents
        shape_hint = _shape_hint_from_bbox(bbox[0], bbox[1])

        # Total Gaussians across all matched (for rendering)
        total_mask = torch.zeros(xyz.shape[0], dtype=torch.bool, device=device)
        for cid in all_matched:
            total_mask |= all_labels == cid

        ssg[cat_name] = SSGEntry(
            category=cat_name,
            clusters=all_matched,
            centroid=centroid,
            bbox=bbox,
            shape_hint=shape_hint,
            confidence=round(top1_sim, 4),
            num_gaussians=int(total_mask.sum().item()),
            reliability=(
                "high" if top1_n >= MIN_GAUSSIANS_HIGH
                else "medium" if top1_n >= MIN_GAUSSIANS_MEDIUM
                else "low"
            ),
        )

    # 4. Multi-instance splitting: if a category has multiple distinct clusters
    #    with high similarity, split into separate entries.
    # ssg = _split_multi_instance(...)  # removed — not yet ready
    # 5. Reject spatial outliers
    ssg = _reject_outliers(ssg)

    # 6. Rendering verification: check spatial variance of each entry's cluster.
    #    Entries with highly scattered Gaussians are hallucinations
    #    (e.g., "spilled honey" matching a noise cluster).
    for name, entry in ssg.items():
        top_cid = entry.clusters[0]
        mask = all_labels == top_cid
        n = mask.sum().item()
        if n < 10:
            continue  # too few to compute variance
        pts = xyz[mask]
        var = pts.var(dim=0).sum().item()
        if var > 20.0:
            entry.reliability = "low"

    return ssg


def _check_between(
    c: tuple[float, float, float],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> bool:
    """Check if point C is spatially between points A and B.

    Uses projection onto the line segment AB: C is between A and B when its
    projection falls between them (with margin) and the perpendicular distance
    is small relative to the segment length.
    """
    ax, ay, az = a
    bx, by, bz = b
    cx, cy, cz = c

    v_ab = (bx - ax, by - ay, bz - az)
    v_ac = (cx - ax, cy - ay, cz - az)

    ab_len2 = v_ab[0]**2 + v_ab[1]**2 + v_ab[2]**2
    if ab_len2 < 1e-6:
        return False

    # t = (AC · AB) / |AB|²  — projection parameter
    dot = v_ac[0] * v_ab[0] + v_ac[1] * v_ab[1] + v_ac[2] * v_ab[2]
    t = dot / ab_len2

    # Closest point on line AB to C
    proj = (ax + t * v_ab[0], ay + t * v_ab[1], az + t * v_ab[2])

    # Perpendicular distance
    perp = (
        (cx - proj[0])**2 + (cy - proj[1])**2 + (cz - proj[2])**2
    ) ** 0.5

    ab_len = ab_len2 ** 0.5
    max_perp = max(0.3, ab_len * 0.3)

    # Must project between A and B (not too close to endpoints) and
    # not be too far from the line segment
    return 0.15 < t < 0.85 and perp < max_perp


def _spatial_relations(
    ssg: dict[str, SSGEntry],
    near_k: int = 3,
    near_max_dist: float = 3.0,
) -> dict[str, dict]:
    """Pre-compute spatial relationships for every SSG entry.

    Returns a dict mapping category name → {
        "near": [(other_name, distance_in_m), ...],   # top-k nearest
        "between": [(endpoint_A, endpoint_B), ...],    # spatial between
    }
    """
    names = list(ssg.keys())
    centroids = torch.tensor([ssg[n].centroid for n in names])  # (N, 3)
    n = len(names)

    if n < 2:
        return {}

    # Pairwise distance matrix (N, N)
    dists = torch.cdist(centroids, centroids)

    relations: dict[str, dict] = {}
    for i, name in enumerate(names):
        # Nearest neighbours (sorted, excluding self)
        sorted_idx = dists[i].argsort()
        near = []
        for j in sorted_idx.tolist():
            if j == i:
                continue
            d = dists[i, j].item()
            if d > near_max_dist:
                break
            near.append((names[j], round(d, 2)))
            if len(near) >= near_k:
                break

        # Between relationships — only when C is close to both A and B
        between = []
        for j in range(n):
            if j == i:
                continue
            for k in range(j + 1, n):
                if k == i:
                    continue
                # Only meaningful when C is near both endpoints
                if dists[i, j].item() > near_max_dist:
                    continue
                if dists[i, k].item() > near_max_dist:
                    continue
                if _check_between(centroids[i].tolist(),
                                  centroids[j].tolist(),
                                  centroids[k].tolist()):
                    between.append((names[j], names[k]))

        relations[name] = {
            "near": near,
            "between": between,
        }

    return relations


def ssg_to_text(
    ssg: dict[str, SSGEntry],
    scene_name: str = "",
    enable_spatial_relations: bool = True,
) -> str:
    """Serialize SSG to LLM-readable text.

    When *enable_spatial_relations* is ``True`` (default), each entry includes
    pre-computed "near" and "between" relationships so the LLM can answer
    referential queries directly without performing geometric calculations.
    Set to ``False`` for datasets where pre-computed relations are detrimental.
    """
    if not ssg:
        return ""

    sorted_all = sorted(ssg.items(), key=lambda x: x[1].confidence, reverse=True)

    # Pre-compute spatial relationships
    relations = _spatial_relations(ssg) if enable_spatial_relations else {}

    lines: list[str] = []
    if scene_name:
        lines.append(f"Scene: {scene_name}")
    lines.append("")
    lines.append(f"All objects ({len(sorted_all)}):\n")

    for idx, (name, entry) in enumerate(sorted_all):
        p = entry.centroid
        pos_str = f"pos=({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"

        b = entry.bbox
        bbox_str = (
            f"bbox=[{b[0][0]:.2f},{b[1][0]:.2f}, "
            f"{b[0][1]:.2f},{b[1][1]:.2f}, "
            f"{b[0][2]:.2f},{b[1][2]:.2f}]"
        )

        shape_str = f", shape={entry.shape_hint}" if entry.shape_hint else ""

        lines.append(
            f"{idx + 1:2d}. {name} — {pos_str}, {bbox_str}{shape_str}"
        )

        # Append pre-computed spatial relationships
        if enable_spatial_relations:
            rel = relations.get(name, {})
            near = rel.get("near", [])
            between = rel.get("between", [])

            if near:
                near_strs = [f"{n} ({d:.2f}m)" for n, d in near]
                lines.append(f"     near: {', '.join(near_strs)}")
            if between:
                between_strs = [f"{a} + {b}" for a, b in between]
                lines.append(f"     between: {', '.join(between_strs)}")

    lines.append("")
    lines.append("Coordinates in metres (world space).")

    return "\n".join(lines)


def format_llm_prompt(
    ssg_text: str,
    refer_prompt: str,
) -> list[dict[str, str]]:
    """Build the LLM conversation messages for spatial reasoning."""
    system_msg = (
        "You are a 3D spatial reasoning assistant.\n\n"
        "I will give you a list of objects in a 3D scene with their spatial data. "
        "Each entry shows:\n"
        "  - pos (x, y, z): centroid position in metres\n"
        "  - bbox [xmin,xmax, ymin,ymax, zmin,zmax]: axis-aligned extent\n"
        "  - shape: long / flat / round / irregular\n\n"
        "Your task: given a referential query (e.g. \"the object between the "
        "plate and the bear\"), determine which listed object is described.\n\n"
        "Use both the spatial data and your common-sense understanding of "
        "the physical world. The object list may use different wording than "
        "the query — connect by semantic similarity, not exact string match.\n\n"
        "If you cannot determine the answer, output UNCLEAR."
    )

    user_msg = f"{ssg_text}\n\nQuery: {refer_prompt}\n\nAnswer (exact category name only):"

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
