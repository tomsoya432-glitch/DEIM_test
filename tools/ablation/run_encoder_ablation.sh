#!/usr/bin/env bash
# Encoder ablation: BGF (low-level fusion) and CGF (high-level fusion).
# Full = bgf+cgf is reused by default and is not scheduled here.
# Variants: bgf_only (no CGF), cgf_only (no BGF), none (both removed).
set -u -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/torch2.0/bin/python}"
GPU="${GPU:-3}"
SEED="${SEED:-42}"
DATASETS="${DATASETS:-m3fd llvip flir}"
VARIANTS="${VARIANTS:-bgf_only cgf_only none}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/outputs/ablation/encoder_b0}"
LOG_ROOT="${LOG_ROOT:-$ROOT_DIR/logs/ablation/encoder_b0}"
DRY_RUN="${DRY_RUN:-0}"
PRESET="gmrdetr_ablation_hgnetv2_b0"

usage() {
    echo "Usage: GPU=3 $0"
    echo "Optional: DATASETS='m3fd llvip flir' VARIANTS='bgf_only cgf_only none'"
    echo "          PYTHON_BIN=/path/to/python OUTPUT_ROOT=... LOG_ROOT=... DRY_RUN=1"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

variant_fusions() {
    case "$1" in
        bgf_only) echo "bgf mean" ;;
        cgf_only) echo "mean cgf" ;;
        none)     echo "mean mean" ;;
        full)     echo "bgf cgf" ;;
        *) return 1 ;;
    esac
}

validate_variant() {
    variant_fusions "$1" >/dev/null 2>&1
}

if [[ ! -f "$ROOT_DIR/train.py" ]]; then
    echo "train.py not found under $ROOT_DIR" >&2
    exit 1
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python not found: $PYTHON_BIN" >&2
    exit 1
fi

if [[ "$DRY_RUN" != "1" ]]; then
    if pgrep -f "train.py --preset" >/dev/null 2>&1; then
        echo "A train.py process is already running; stop it before starting ablations." >&2
        exit 1
    fi
    busy_gpu="$(
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
        | awk -F, -v gpu="$GPU" '$1 == gpu && $2 > 1000 { print $1 }'
    )"
    if [[ -n "$busy_gpu" ]]; then
        echo "GPU $busy_gpu has more than 1 GiB in use." >&2
        echo "Free it first, or set GPU to an idle device." >&2
        exit 1
    fi
fi

read -r -a dataset_list <<< "$DATASETS"
read -r -a variant_list <<< "$VARIANTS"
mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"

for dataset in "${dataset_list[@]}"; do    case "$dataset" in
        m3fd|llvip|flir) ;;
        *) echo "Unknown dataset: $dataset" >&2; exit 1 ;;
    esac
    for variant in "${variant_list[@]}"; do
        if ! validate_variant "$variant"; then
            echo "Unknown variant: $variant" >&2
            exit 1
        fi
        read -r low_fusion high_fusion <<< "$(variant_fusions "$variant")"

        output_dir="$OUTPUT_ROOT/$dataset/$variant"
        log_file="$LOG_ROOT/${dataset}_${variant}_seed${SEED}.log"
        expected_epochs="$(
            cd "$ROOT_DIR" && GMR_ABLATION_DATASET="$dataset" \
            GMR_LOW_FUSION="$low_fusion" GMR_HIGH_FUSION="$high_fusion" \
            PYTHONPATH="$ROOT_DIR" "$PYTHON_BIN" -c \
            "from config import load_preset; print(load_preset('$PRESET').epoches)"
        )" || exit 1
        mkdir -p "$output_dir"

        resume_args=()
        if [[ -f "$output_dir/log.txt" ]]; then
            last_epoch="$(
                "$PYTHON_BIN" - "$output_dir/log.txt" <<'PY'
import json
import sys

epochs = []
with open(sys.argv[1]) as f:
    for line in f:
        try:
            epochs.append(int(json.loads(line)["epoch"]))
        except (ValueError, KeyError, TypeError):
            pass
print(max(epochs) if epochs else -1)
PY
            )"
            if (( last_epoch + 1 >= expected_epochs )); then
                echo "[skip] $dataset/$variant already finished ($((last_epoch + 1)) epochs)"
                continue
            fi
            latest_checkpoint="$(
                find "$output_dir" -maxdepth 1 -name 'checkpoint[0-9][0-9][0-9][0-9].pth' \
                | sort | tail -n 1
            )"
            if [[ -n "$latest_checkpoint" ]]; then
                resume_args=(--resume "$latest_checkpoint")
                echo "[resume] $dataset/$variant from $(basename "$latest_checkpoint")"
            fi
        fi

        cmd=(
            "$PYTHON_BIN" -u "$ROOT_DIR/train.py"
            --preset "$PRESET"
            --seed "$SEED"
            --use-amp
            --output-dir "$output_dir"
            "${resume_args[@]}"
        )
        echo "[run] dataset=$dataset variant=$variant low=$low_fusion high=$high_fusion"
        printf '      %s\n' "${cmd[*]}"
        if [[ "$DRY_RUN" == "1" ]]; then
            continue
        fi

        (
            cd "$ROOT_DIR"
            export GMR_ABLATION_DATASET="$dataset"
            export GMR_LOW_FUSION="$low_fusion"
            export GMR_HIGH_FUSION="$high_fusion"
            export CUDA_VISIBLE_DEVICES="$GPU"
            export PYTHONUNBUFFERED=1
            export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
            "${cmd[@]}" 2>&1 | tee -a "$log_file"
        )
        status=${PIPESTATUS[0]}
        if (( status != 0 )); then
            echo "[failed] $dataset/$variant, see $log_file" >&2
            exit "$status"
        fi
        echo "[done] $dataset/$variant -> $output_dir"
    done
done

if [[ "$DRY_RUN" == "1" ]]; then
    echo "Dry run complete; no training was started."
else
    echo "All requested ablation runs completed."
fi
echo "Full BGF+CGF results are reused from:"
for dataset in "${dataset_list[@]}"; do
    echo "  $ROOT_DIR/outputs/gmrdetr_hgnetv2_b0_${dataset}"
done
