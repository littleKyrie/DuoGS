#!/usr/bin/env bash
set -eE -o pipefail

usage() {
    cat <<'EOF'
Usage: bash run_actor4_bass_v1.sh <dense|ring8|ring4|arc4> <GPU index> [duogs|ftgspp|all]

duogs   Run shared Joints, DualGS Skins, and DualRep A (default).
        Also run A0 for dense.
ftgspp  Run FreeTimeGS++ and export its per-frame PLYs.
all     Run duogs followed by ftgspp on the same GPU.

Activate the DuoGS Conda environment before using duogs or all.
Optional environment variables: DATA_ROOT, OUTPUT_ROOT, DUOGS_PYTHON,
FTGS_REPO, FTGS_CUDA_DIR. OUTPUT_ROOT defaults to DuoGS/output.
EOF
}

die() { printf '%s\n' "$*" >&2; exit 1; }

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 || $# -gt 3 ]]; then
    usage >&2
    exit 2
fi
split=$1
gpu=$2
mode=${3:-duogs}
case "$split" in dense|ring8|ring4|arc4) ;; *) die "Unknown split: $split" ;; esac
case "$mode" in duogs|ftgspp|all) ;; *) die "Unknown mode: $mode" ;; esac
[[ $gpu =~ ^[0-9]+$ ]] || die "Expected one GPU index, got: $gpu"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$script_dir/../../../.." && pwd -P)
[[ -f "$repo/DualRep_Dual/train.py" ]] || die "DuoGS checkout not found at $repo"
tool="$script_dir/actor4_bass_v1.py"
experiment=actor4_bass_v1_074_115
data_root=${DATA_ROOT:-/mnt/data0/4DGS_Dataset/DualGS_Dataset/$experiment}
[[ -d "$data_root/$split" ]] || die "Dataset split not found: $data_root/$split"
data_root=$(cd -- "$data_root" && pwd -P)
output_root=$(realpath -m -- "${OUTPUT_ROOT:-$repo/output}")
rep_dir="$output_root/DualRep_Dual/$experiment/$split"
base_dir="$output_root/DualGS/$experiment/$split"
ftgs_dir="$output_root/FreeTimeGSPlusPlus/$experiment/$split"
status_python=$(command -v python3 || command -v python) || die 'Python is required for training-status checks.'
duogs_python=${DUOGS_PYTHON:-python}

export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONUNBUFFERED=1
trap 'printf "Actor4 %s (GPU %s) failed at line %s (exit %s)\n" "$split" "$gpu" "$LINENO" "$?" >&2' ERR

# One lock per split so independent layouts can share OUTPUT_ROOT.
lock_dir="$output_root/DualRep_Dual/$experiment"
mkdir -p -- "$lock_dir"
exec 9>"$lock_dir/.actor4-train-$split.lock"
flock -n 9 || die "A batch is already running for $split in $output_root"
printf 'Actor4 %s | GPU %s | %s | output %s\n' "$split" "$gpu" "$mode" "$output_root"

training_status() {
    "$status_python" "$tool" training-status --kind "$1" --run "$2" "${@:3}"
}

status_value() {
    "$status_python" -c '
import json, sys
value = json.load(sys.stdin).get(sys.argv[1])
print("true" if value is True else value or "")
' "$1"
}

preserve_partial() {
    local path=$1 backup
    if [[ -e "$path" || -L "$path" ]]; then
        backup=$(mktemp -d -- "$path.incomplete-XXXXXX")
        mv -- "$path" "$backup/"
        printf 'Preserved partial output in %s\n' "$backup"
    fi
}

train_duogs_step() {
    local kind=$1 run=$2 state resume
    shift 2
    local -a command=("$@")
    state=$(training_status "$kind" "$run")
    if [[ $(status_value complete <<< "$state") == true ]]; then
        printf 'Skipping completed %s at %s\n' "$kind" "$run"
        return
    fi
    resume=$(status_value resume <<< "$state")
    if [[ -n "$resume" ]]; then
        printf 'Resuming %s from %s\n' "$kind" "$resume"
        command+=(--resume "$resume")
    else
        preserve_partial "$run"
    fi
    printf 'Training %s at %s\n' "$kind" "$run"
    "$duogs_python" "${command[@]}"
    state=$(training_status "$kind" "$run")
    [[ $(status_value complete <<< "$state") == true ]] || die "Incomplete $kind output: $run"
}

train_duogs() (
    cd -- "$repo"
    local source="$data_root/$split" joints="$rep_dir/Joints"
    [[ -f "$data_root/A.yaml" ]] || die "Missing configuration: $data_root/A.yaml"
    "$duogs_python" -c 'import torch, yaml, diff_gaussian_rasterization, simple_knn._C; assert torch.cuda.is_available(), "CUDA is unavailable"'

    train_duogs_step joints "$joints" -m DualRep_Dual.train \
        --config "$data_root/A.yaml" -s "$source" -m "$joints" --stage stage1
    train_duogs_step duogs "$base_dir" train.py \
        -s "$source" -m "$base_dir" --training_mode 2 --motion_folder "$joints/stage1/track" \
        --frame_st 74 --frame_ed 116 --frame_step 1 --resolution 2 --data_device cpu --test_iterations -1
    train_duogs_step skins "$rep_dir/A" -m DualRep_Dual.train \
        --config "$data_root/A.yaml" -s "$source" -m "$rep_dir/A" --stage stage2 --joints "$joints/stage1/joints"
    if [[ $split == dense ]]; then
        train_duogs_step skins "$rep_dir/A0" -m DualRep_Dual.train \
            --config "$data_root/A0.yaml" -s "$source" -m "$rep_dir/A0" --stage stage2 --joints "$joints/stage1/joints"
    fi
)

train_ftgspp() (
    local input="$ftgs_dir/input" work="$ftgs_dir/work" ply="$ftgs_dir/ply"
    local scene=Actor4_Bass state phase last_camera
    local config="$work/$scene.toml" run="$work/$scene"
    local -a args=(ftgspp "$ply" --work "$work" --prepared "$input" --source "$data_root" --split "$split")
    state=$(training_status "${args[@]}")
    if [[ $(status_value complete <<< "$state") == true ]]; then
        printf 'Skipping completed FTGS++ at %s\n' "$ply"
        return
    fi

    local ftgs_repo=${FTGS_REPO:-"$repo/../FreeTimeGS++"}
    if [[ -z ${FTGS_REPO:-} && ! -d "$ftgs_repo" ]]; then
        ftgs_repo="$repo/../FreeTimeGSPlusPlus"
    fi
    [[ -f "$ftgs_repo/env.sh" && -f "$ftgs_repo/scripts/convert_dualgs.py" ]] || die "Set FTGS_REPO to the FreeTimeGS++ checkout: $ftgs_repo"
    cd -- "$ftgs_repo"
    unset VIRTUAL_ENV
    export CUDA_DIR="${FTGS_CUDA_DIR:-/usr/local/cuda-12.4}"
    export TORCH_CUDA_ARCH_LIST=8.6
    source ./env.sh
    local -a ftgs_python=(uv run --no-sync python)
    "${ftgs_python[@]}" -c 'import torch, gsplat, pycolmap, romatch; assert torch.cuda.is_available(), "CUDA is unavailable"'

    phase=$(status_value phase <<< "$state")
    if [[ $phase == prepare ]]; then
        preserve_partial "$work"
        if [[ $(status_value input_ready <<< "$state") != true ]]; then
            preserve_partial "$input"
            "${ftgs_python[@]}" "$tool" prepare-ftgspp --source "$data_root" --split "$split" --output "$input"
        fi
        last_camera=$("$status_python" -c 'import json, sys; print(len(json.load(sys.stdin)["camera_to_original"]) - 1)' < "$input/manifest.json")
        "${ftgs_python[@]}" scripts/convert_dualgs.py --dataset "$input" --scene "$scene" --out "$work" \
            --frame-start 74 --frame-end 116 --fps 30 --scale 1 --train-cameras "0-$last_camera" \
            --points-source roma --keyframe-stride 10 --iterations 30000 --num-gaussians 120000 --eval-every 0 --convert-only
        "$status_python" - "$config" <<'PY'
from pathlib import Path
import sys

config = Path(sys.argv[1])
text = config.read_text(encoding="utf-8")
for before, after in (
    ("max_duration = inf", "max_duration = 1"),
    ("marginal_gating = false", "marginal_gating = true"),
    ("eval_cameras = [0]", "eval_cameras = []"),
):
    if before not in text.splitlines():
        raise SystemExit(f"Missing expected V1 FTGS++ setting {before!r} in {config}")
    text = text.replace(before, after)
config.write_text(text, encoding="utf-8")
PY
        "${ftgs_python[@]}" -m ftgspp.data.prep "$config"
        "${ftgs_python[@]}" -m ftgspp.init.points "$config"
        "${ftgs_python[@]}" -m ftgspp.init "$config" "$run"
    fi
    if [[ $phase != export ]]; then
        if [[ $phase == train ]]; then
            preserve_partial "$run/train.log"
            preserve_partial "$run/gaussians.pt"
            printf 'Restarting FTGS++ training from %s\n' "$run/init.pt"
        fi
        "${ftgs_python[@]}" -m ftgspp.train "$config" "$run" --stages train --training-mode memory --seed 0
    fi
    preserve_partial "$ply"
    uv run --no-sync --with plyfile python "$script_dir/export_ftgspp_ply.py" --run "$run" --output "$ply"
    state=$(training_status "${args[@]}")
    [[ $(status_value complete <<< "$state") == true ]] || die "Incomplete FTGS++ PLY output: $ply"
)

case "$mode" in
    duogs) train_duogs ;;
    ftgspp) train_ftgspp ;;
    all) train_duogs; train_ftgspp ;;
esac
printf 'Finished Actor4 %s (%s) on GPU %s\n' "$split" "$mode" "$gpu"
