#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-${REPO_ROOT}/.venv/bin/python}"

: "${SRC:?Set SRC to a LERF-OVS scene directory}"
OUT_BASE="${OUT_BASE:-outputs/lerf_ovs}"

SCENE_NAME="$(basename "${SRC}")"
LABEL_ROOT="$(dirname "${SRC}")/label"
EXP_ROOT="${OUT_BASE}/${SCENE_NAME}"

ACTION="${1:-}"
EVAL_ARGS=(--lang-model masqclip)

usage() {
    cat <<EOF
Usage: bash scripts/run_lerf_ovs.sh <masks|train|eval|all>
EOF
}

latest_run() {
    ls -td "${EXP_ROOT}"/* 2>/dev/null | head -1
}

cd "${REPO_ROOT}"
test -x "${PY_BIN}"
export WORKSPACE_PATH="${REPO_ROOT}"
export PYTHONWARNINGS="ignore::FutureWarning"

case "${ACTION}" in
    masks)
        test -f ckpts/sam_vit_h_4b8939.pth
        "${PY_BIN}" reasonsplat/masks/extract_sam_masks.py "${SRC}" --sort score
        ;;
    train)
        test -f ckpts/sam_vit_h_4b8939.pth
        test -f ckpts/MasQCLIP/base_novel.pth
        mkdir -p "${EXP_ROOT}"
        "${PY_BIN}" reasonsplat/train.py \
            --config configs/lerf.yaml \
            model.source_path="${SRC}" \
            model.model_path="${EXP_ROOT}"
        ;;
    eval)
        RUN_DIR="$(latest_run)"
        test -n "${RUN_DIR}"
        export LERF_OVS_LABEL_PATH="${LABEL_ROOT}"
        "${PY_BIN}" reasonsplat/eval/eval_lerf_ovs.py "${RUN_DIR}" "${EVAL_ARGS[@]}"
        ;;
    all)
        test -f ckpts/sam_vit_h_4b8939.pth
        test -f ckpts/MasQCLIP/base_novel.pth
        mkdir -p "${EXP_ROOT}"
        "${PY_BIN}" reasonsplat/masks/extract_sam_masks.py "${SRC}" --sort score
        "${PY_BIN}" reasonsplat/train.py \
            --config configs/lerf.yaml \
            model.source_path="${SRC}" \
            model.model_path="${EXP_ROOT}"
        RUN_DIR="$(latest_run)"
        test -n "${RUN_DIR}"
        export LERF_OVS_LABEL_PATH="${LABEL_ROOT}"
        "${PY_BIN}" reasonsplat/eval/eval_lerf_ovs.py "${RUN_DIR}" "${EVAL_ARGS[@]}"
        ;;
    *)
        usage
        exit 1
        ;;
esac
