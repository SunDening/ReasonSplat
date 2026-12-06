#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-${REPO_ROOT}/.venv/bin/python}"
COLMAP_BIN="${COLMAP_BIN:-colmap}"
COLMAP_USE_GPU="${COLMAP_USE_GPU:-auto}"

: "${SRC:?Set SRC to a LERF-Mask scene directory}"
OUT_BASE="${OUT_BASE:-outputs/lerf_mask}"

SCENE_NAME="$(basename "${SRC}")"
EXP_ROOT="${OUT_BASE}/${SCENE_NAME}"
ACTION="${1:-}"

usage() {
    cat <<EOF
Usage: SRC=/path/to/lerf_mask/<scene> bash scripts/run_lerf_mask.sh <sfm|masks|train|eval|all>
EOF
}

latest_run() {
    ls -td "${EXP_ROOT}"/* 2>/dev/null | head -1
}

prepare_scene_layout() {
    test -d "${SRC}"
    test -d "${SRC}/segmentations"
    mkdir -p "${SRC}/test_mask"
    shopt -s nullglob
    for seg_dir in "${SRC}"/segmentations/test_*; do
        test -d "${seg_dir}"
        idx="${seg_dir##*/test_}"
        target_path="${SRC}/test_mask/${idx}"
        rm -rf "${target_path}"
        ln -s "../segmentations/$(basename "${seg_dir}")" "${target_path}"
    done
    shopt -u nullglob
    if [[ ! -d "${SRC}/input" ]]; then
        test -d "${SRC}/images"
        mv "${SRC}/images" "${SRC}/input"
    elif [[ ! -d "${SRC}/sparse/0" && -d "${SRC}/images" && ! -d "${SRC}/images_raw" ]]; then
        mv "${SRC}/images" "${SRC}/images_raw"
    fi
}

run_sfm() {
    prepare_scene_layout
    if [[ -d "${SRC}/sparse/0" ]]; then return; fi
    command -v "${COLMAP_BIN}" >/dev/null
    local sfm_args=(--source-path "${SRC}" --colmap-executable "${COLMAP_BIN}")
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
    run_sfm
    test -f ckpts/sam_vit_h_4b8939.pth
    "${PY_BIN}" reasonsplat/masks/extract_sam_masks.py "${SRC}" --sort score
}

run_train() {
    run_masks
    test -f ckpts/MasQCLIP/base_novel.pth
    mkdir -p "${EXP_ROOT}"
    "${PY_BIN}" reasonsplat/train.py \
        --config configs/lerf.yaml \
        model.source_path="${SRC}" \
        model.model_path="${EXP_ROOT}"
}

run_eval() {
    prepare_scene_layout
    test -f ckpts/sam_vit_h_4b8939.pth
    local RUN_DIR
    RUN_DIR="$(latest_run)"
    test -n "${RUN_DIR}"
    "${PY_BIN}" reasonsplat/eval/eval_lerf_mask.py "${RUN_DIR}"
}

cd "${REPO_ROOT}"
test -x "${PY_BIN}"
export WORKSPACE_PATH="${REPO_ROOT}"
export PYTHONWARNINGS="ignore::FutureWarning"
if [[ ! "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
    export OMP_NUM_THREADS=1
fi

case "${ACTION}" in
    sfm) run_sfm ;;
    masks) run_masks ;;
    train) run_train ;;
    eval) run_eval ;;
    all) run_train && run_eval ;;
    *) usage; exit 1 ;;
esac
