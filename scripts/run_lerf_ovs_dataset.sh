#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-${REPO_ROOT}/.venv/bin/python}"

: "${DATASET_ROOT:?Set DATASET_ROOT to the LERF-OVS dataset directory}"
OUT_BASE="${OUT_BASE:-outputs/lerf_ovs}"
LABEL_ROOT="${LABEL_ROOT:-${DATASET_ROOT}/label}"
SCENES=(figurines ramen teatime waldo_kitchen)
ACTION="${1:-}"
EVAL_ARGS=(--lang-model masqclip)

usage() {
    cat <<EOF
Usage: bash scripts/run_lerf_ovs_dataset.sh <masks|train|eval|all>
EOF
}

latest_run() {
    local exp_root="$1"
    ls -td "${exp_root}"/* 2>/dev/null | head -1
}

run_masks() {
    local src="$1"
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
    local exp_root="$1"
    local run_dir
    run_dir="$(latest_run "${exp_root}")"
    test -n "${run_dir}"
    export LERF_OVS_LABEL_PATH="${LABEL_ROOT}"
    "${PY_BIN}" reasonsplat/eval/eval_lerf_ovs.py "${run_dir}" "${EVAL_ARGS[@]}"
}

cd "${REPO_ROOT}"
test -x "${PY_BIN}"
export WORKSPACE_PATH="${REPO_ROOT}"
export PYTHONWARNINGS="ignore::FutureWarning"

case "${ACTION}" in
    masks|train|eval|all) ;;
    *) usage; exit 1 ;;
esac

for scene_name in "${SCENES[@]}"; do
    src="${DATASET_ROOT}/${scene_name}"
    exp_root="${OUT_BASE}/${scene_name}"
    echo "=== [lerf_ovs] ${scene_name} :: ${ACTION} ==="
    test -d "${src}"
    case "${ACTION}" in
        masks) run_masks "${src}" ;;
        train) run_train "${src}" "${exp_root}" ;;
        eval) run_eval "${exp_root}" ;;
        all) run_train "${src}" "${exp_root}" && run_eval "${exp_root}" ;;
    esac
done
