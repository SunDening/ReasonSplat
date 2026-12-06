#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-${REPO_ROOT}/.venv/bin/python}"
COLMAP_BIN="${COLMAP_BIN:-colmap}"
COLMAP_USE_GPU="${COLMAP_USE_GPU:-auto}"

: "${DATASET_ROOT:?Set DATASET_ROOT to the LERF-Mask dataset directory}"
OUT_BASE="${OUT_BASE:-outputs/lerf_mask}"
SCENES=(figurines ramen teatime)
ACTION="${1:-}"

usage() {
    cat <<EOF
Usage: bash scripts/run_lerf_mask_dataset.sh <sfm|masks|train|eval|all>
EOF
}

latest_run() {
    local exp_root="$1"
    ls -td "${exp_root}"/* 2>/dev/null | head -1
}

prepare_scene_layout() {
    local src="$1"
    test -d "${src}"
    test -d "${src}/segmentations"
    mkdir -p "${src}/test_mask"
    shopt -s nullglob
    for seg_dir in "${src}"/segmentations/test_*; do
        test -d "${seg_dir}"
        local idx="${seg_dir##*/test_}"
        local target_path="${src}/test_mask/${idx}"
        rm -rf "${target_path}"
        ln -s "../segmentations/$(basename "${seg_dir}")" "${target_path}"
    done
    shopt -u nullglob
    if [[ ! -d "${src}/input" ]]; then
        test -d "${src}/images"
        mv "${src}/images" "${src}/input"
    elif [[ ! -d "${src}/sparse/0" && -d "${src}/images" && ! -d "${src}/images_raw" ]]; then
        mv "${src}/images" "${src}/images_raw"
    fi
}

run_sfm() {
    local src="$1"
    prepare_scene_layout "${src}"
    if [[ -d "${src}/sparse/0" ]]; then return; fi
    command -v "${COLMAP_BIN}" >/dev/null
    local sfm_args=(--source-path "${src}" --colmap-executable "${COLMAP_BIN}")
    if [[ "${COLMAP_USE_GPU}" == "0" ]]; then
        sfm_args+=(--no-gpu)
    elif [[ "${COLMAP_USE_GPU}" == "auto" ]]; then
        if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
            sfm_args+=(--no-gpu)
        fi
    fi
    "${PY_BIN}" reasonsplat/data/preprocessing/sfm.py "${sfm_args[@]}"
}

run_masks() {
    local src="$1"
    run_sfm "${src}"
    test -f ckpts/sam_vit_h_4b8939.pth
    "${PY_BIN}" reasonsplat/masks/extract_sam_masks.py "${src}" --sort score
}

run_train() {
    local src="$1"
    local exp_root="$2"
    run_masks "${src}"
    test -f ckpts/MasQCLIP/base_novel.pth
    mkdir -p "${exp_root}"
    "${PY_BIN}" reasonsplat/train.py \
        --config configs/lerf.yaml \
        model.source_path="${src}" \
        model.model_path="${exp_root}"
}

run_eval() {
    local src="$1"
    local exp_root="$2"
    prepare_scene_layout "${src}"
    test -f ckpts/sam_vit_h_4b8939.pth
    local run_dir
    run_dir="$(latest_run "${exp_root}")"
    test -n "${run_dir}"
    "${PY_BIN}" reasonsplat/eval/eval_lerf_mask.py "${run_dir}"
}

cd "${REPO_ROOT}"
test -x "${PY_BIN}"
export WORKSPACE_PATH="${REPO_ROOT}"
export PYTHONWARNINGS="ignore::FutureWarning"
if [[ ! "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
    export OMP_NUM_THREADS=1
fi

case "${ACTION}" in
    sfm|masks|train|eval|all) ;;
    *) usage; exit 1 ;;
esac

for scene_name in "${SCENES[@]}"; do
    src="${DATASET_ROOT}/${scene_name}"
    exp_root="${OUT_BASE}/${scene_name}"
    echo "=== [lerf_mask] ${scene_name} :: ${ACTION} ==="
    case "${ACTION}" in
        sfm) run_sfm "${src}" ;;
        masks) run_masks "${src}" ;;
        train) run_train "${src}" "${exp_root}" ;;
        eval) run_eval "${src}" "${exp_root}" ;;
        all) run_train "${src}" "${exp_root}" && run_eval "${src}" "${exp_root}" ;;
    esac
done
