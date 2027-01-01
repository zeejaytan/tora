#!/bin/bash
#SBATCH --job-name=tora-testset
#SBATCH --partition=sapphire
#SBATCH --gres=none
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/data/gpfs/projects/punim2657/TORA/logs/testset_arm_%x_%j.out

# U21 ticket 15: TORA runner on the worn-pottery test sets. The top-level job
# submits one GPU array task per set; each task runs sample.py once per seed.
# Params in $RUN_DIR/run.json: inputs (absolute), sets (slash-joined; default all
# .hdf5 sets under inputs), seeds (1-10 or 1), draws (default 20), short=1,
# after (slash-joined job ids: the GPU tasks wait until these have ended),
# adapter (folder under TORA/output whose last.ckpt is run instead of released TORA, with the
# LoRA settings of u10_juglet_arm.slurm; default none).
set -euo pipefail
P=/data/gpfs/projects/punim2657
export PYTHONDONTWRITEBYTECODE=1
: "${RUN_DIR:?submit through new_run.sh}" "${SOURCE_COMMIT:?}" "${CANONICAL:?}"
param() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["params"].get(sys.argv[2], ""))' "$RUN_DIR/run.json" "$1"; }

INPUTS=$(param inputs)
SETS_RAW=$(param sets)
SEEDS_RAW=$(param seeds)
DRAWS=$(param draws)
SHORT=$(param short)
AFTER=$(param after)
ADAPTER=$(param adapter)
[ -z "$ADAPTER" ] || [ -s "$P/TORA/output/$ADAPTER/last.ckpt" ] || { echo "no adapter TORA/output/$ADAPTER/last.ckpt" >&2; exit 2; }
[ -n "$DRAWS" ] || DRAWS=20
[ -n "$SEEDS_RAW" ] || SEEDS_RAW=1
[ -n "$INPUTS" ] || { echo "inputs must be an absolute path" >&2; exit 2; }
case "$INPUTS" in /*|[A-Za-z]:/*) ;; *) echo "inputs must be an absolute path" >&2; exit 2 ;; esac
if [ -z "$SETS_RAW" ]; then
    SETS_RAW=$(cd "$INPUTS" && for f in *.hdf5; do [ -f "$f" ] || continue; printf '%s\n' "${f%.hdf5}"; done | sort | paste -sd/ -)
fi
[ -n "$SETS_RAW" ] || { echo "no sets under $INPUTS" >&2; exit 2; }
IFS='/' read -r -a SETS <<< "$SETS_RAW"

expand_seeds() {
    local s="$1"
    if [[ "$s" =~ ^([0-9]+)-([0-9]+)$ ]]; then
        seq "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
    else
        printf '%s\n' $s | tr ', ' '\n\n' | sed '/^$/d'
    fi
}
mapfile -t SEEDS < <(expand_seeds "$SEEDS_RAW")
[ "${#SEEDS[@]}" -gt 0 ] || { echo "no seeds" >&2; exit 2; }

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    case "$SHORT" in
        1) PART=gpu-a100-short; TL=03:00:00 ;;
        *) PART=gpu-a100; TL=12:00:00 ;;
    esac
    mkdir -p "$RUN_DIR/logs"
    # envs/tora has no numpy, yaml, pandas or networkx of its own: it borrowed them from
    # ~/.local, and yaml vanished from there in the middle of job 37675481 (2026-12-30).
    # The run carries its own copies, and the imports are proved here, before any GPU queue.
    PY=$P/TORA/envs/tora/bin/python
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    "$PY" -m pip install --quiet --no-deps --no-cache-dir --only-binary=:all: --target "$RUN_DIR/pydeps" \
        numpy==2.2.6 pyyaml==6.0.3 networkx==3.4.2 pandas==2.3.3 pytz==2025.2 tzdata==2025.2
    (
        source "$P/agent/pr-workspace/scripts/run_from_commit.sh" "$CANONICAL" "$SOURCE_COMMIT" "$RUN_DIR"
        cd "$SRC"
        PYTHONNOUSERSITE=1 PYTHONPATH="$RUN_DIR/pydeps" XDG_CACHE_HOME="$RUN_DIR/cache" "$PY" - <<'PY'
import runpy, sys
sys.path.insert(0, ".")
runpy.run_path("sample.py", run_name="import_check")
import h5py, numpy, pandas, yaml, tora.visualizer
borrowed = sorted(n for n, m in list(sys.modules.items()) if "/.local/lib/" in str(getattr(m, "__dict__", {}).get("__file__")))
assert not borrowed, borrowed[:10]
print("imports ok; numpy", numpy.__version__, numpy.__file__, "yaml", yaml.__version__)
PY
    )
    after_args=()
    [ -z "$AFTER" ] || after_args=("--dependency=afterany:${AFTER//\//:}")
    id=$($P/agent/pr-workspace/scripts/spartan-sbatch --parsable --export=ALL \
        --kill-on-invalid-dep=yes ${after_args[@]+"${after_args[@]}"} --job-name=tora-testset \
        --partition="$PART" --gres=gpu:1 --ntasks=1 --cpus-per-task=8 \
        --mem=64G --time="$TL" --array="0-$(( ${#SETS[@]} - 1 ))" \
        --output="$RUN_DIR/logs/testset-%A_%a.out" "$RUN_DIR/submit.sbatch")
    id=${id%%;*}
    printf '%s\t%s\n' "sets" "$id" >> "$RUN_DIR/logs/chain.tsv"
    echo "$id"
    exit 0
fi

ds="${SETS[${SLURM_ARRAY_TASK_ID:?}]}"
source "$P/agent/pr-workspace/scripts/run_from_commit.sh" "$CANONICAL" "$SOURCE_COMMIT" "$RUN_DIR"
cd "$SRC"

TORA_ROOT=$P/TORA
CKPT=$TORA_ROOT/checkpoints/bbad_everyday_cka.ckpt
module purge
module load Anaconda3/2024.02-1 CUDA/12.4.1 cuDNN/9.6.0.74-CUDA-12.4.1
eval "$(conda shell.bash hook)"
conda activate "$TORA_ROOT/envs/tora"
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
export HF_HOME="$TORA_ROOT/.hf-cache"
export XDG_CACHE_HOME="$RUN_DIR/cache"
export WANDB_MODE=offline
export PYTHONNOUSERSITE=1 PYTHONPATH="$RUN_DIR/pydeps"
mkdir -p "$XDG_CACHE_HOME"
LORA=(lora.enabled=false)
if [ -n "$ADAPTER" ]; then
    BASE=$CKPT
    CKPT=$TORA_ROOT/output/$ADAPTER/last.ckpt
    LORA=(lora.enabled=true lora.r=128 lora.alpha=256 lora.dropout=0.1 lora.last_n_blocks=6 lora.train_head=false lora.active=true)
    # nothing but the adapter may differ from released TORA
    python "$SRC/scripts/diff_adapter_checkpoint.py" --base "$BASE" --trained "$CKPT" --strict
fi
echo "adapter: ${ADAPTER:-none}"

for seed in "${SEEDS[@]}"; do
    outdir="$RUN_DIR/out/clouds/$ds/s$seed"
    if [ -e "$outdir/DONE" ]; then
        continue
    fi
    work="$RUN_DIR/work/${ds}_s${seed}"
    mkdir -p "$work" "$RUN_DIR/logs"
    log="$RUN_DIR/logs/model_${ds}_s${seed}.log"
    whole=()
    if [[ "$ds" == *_missing ]]; then
        whole=("++data.whole_pot_path=$INPUTS/${ds%_missing}.hdf5")
    fi
    start=$SECONDS
    if ! WANDB_DIR="$work" python "$SRC/sample.py" \
        ckpt_path="$CKPT" data_root="$INPUTS" \
        data=zeroshot/csc_whole \
        "data.dataset_names=[$ds]" \
        data.batch_size=4 \
        data.anchor_free=false \
        "${LORA[@]}" \
        "++data.presentation_seed=$seed" \
        ${whole[@]+"${whole[@]}"} \
        seed="$seed" \
        log_dir="$work" \
        model.n_generations="$DRAWS" \
        "+visualizer._target_=tora.visualizer.FlowVisualizationCallback" \
        "+visualizer.renderer=none" \
        "+visualizer.image_size=512" \
        "+visualizer.max_samples_per_batch=4" \
        "+visualizer.center_points=true" \
        "+visualizer.save_trajectory=false" \
        "+visualizer.save_procrustes_assembly=true" \
        "+visualizer.save_assembly_npz=true" \
        > "$log" 2>&1; then
        echo "$log" >&2
        exit 1
    fi
    secs=$((SECONDS - start))
    mapfile -t files < <(python - "$work" <<'PY'
import sys
from pathlib import Path
for p in sorted(Path(sys.argv[1]).rglob("*.npz")):
    if p.parent.name == "clouds":
        print(p)
PY
)
    [ "${#files[@]}" -gt 0 ] || { echo "no cloud files for $ds s$seed under $work" >&2; exit 1; }
    mkdir -p "$outdir"
    mv "${files[@]}" "$outdir/"
    expected=$(python - "$INPUTS/$ds.hdf5" "$ds" <<'PY'
import h5py, sys
with h5py.File(sys.argv[1], "r") as f:
    print(len(f["data_split"][sys.argv[2]]["val"][:]))
PY
)
    shopt -s nullglob
    got=("$outdir"/*.npz)
    shopt -u nullglob
    [ "${#got[@]}" -eq "$expected" ] || { echo "$ds s$seed: ${#got[@]} cloud files, expected $expected" >&2; exit 1; }
    touch "$outdir/DONE"
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)
    echo "GPU: $gpu"
    echo "$ds s$seed ${secs}s"
done
