#!/bin/bash
#SBATCH -N 1
#SBATCH -p <gpu-partition>
#SBATCH -t 48:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH -o logs/compact_gen_%j.out
#SBATCH -e logs/compact_gen_%j.err
#SBATCH -J compact_gen

# module load cuda   # site-specific: load your CUDA module here
export PYTHONUNBUFFERED=1

# Per-variant temp (.pt + intermediate graph) goes to NODE-LOCAL disk so it
# never fills a shared project quota. With bounded pins the temp graph is
# small and is deleted after each variant anyway.
if [ -n "$LOCAL" ] && [ -d "$LOCAL" ]; then
    export TMPDIR="$LOCAL/$SLURM_JOB_ID"
else
    export TMPDIR="${TMPDIR:-/tmp}/$SLURM_JOB_ID"
fi
mkdir -p "$TMPDIR"
echo "TMPDIR=$TMPDIR"

PYTHON=${PYTHON:-python3}
DGR_DIR=${DEEPDGR_ROOT:?set DEEPDGR_ROOT to the repo root}
COMPACT_DIR=${COMPACT_DIR:?set COMPACT_DIR to the compact-graph folder}

BENCH="${1:?Usage: sbatch submit_compact_gen.sh <benchmark> [n_variants] [rand_mode]}"
NVARIANTS="${2:-50}"
RAND_MODE="${3:-translate}"

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "Benchmark=$BENCH  variants=$NVARIANTS  rand_mode=$RAND_MODE"
echo "RAM: $(free -h | awk '/Mem:/{print $2}')"
$PYTHON -c "import numpy,torch;print(f'numpy={numpy.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}')" || exit 1

# ── Per-job PRIVATE working copy on node-local disk ──────────────────────
# Each job runs cu-gr-2 / the DGR teacher in its OWN directory, so fixed-name
# intermediates (step1.csv, capacity files) can never be clobbered by a
# concurrent job for a different benchmark. This is the fix for the
# "invalid for input of size 379447" cross-contamination crash.
RUNDIR="$TMPDIR/dgr_run"
mkdir -p "$RUNDIR"
cp -r "$DGR_DIR"/. "$RUNDIR"/
rm -rf "$RUNDIR/logs" "$RUNDIR/.git" "$RUNDIR/tmp"
cd "$RUNDIR"
echo "RUNDIR=$RUNDIR"
cp cu-gr-2/run/POWV9.dat . 2>/dev/null
cp cu-gr-2/run/POST9.dat . 2>/dev/null
mkdir -p "$COMPACT_DIR/$BENCH"

stdbuf -oL -eL $PYTHON -u generate_compact_graphs.py generate \
    --template "${BENCH}.pt" \
    --output_dir "$COMPACT_DIR/$BENCH" \
    --n_variants "$NVARIANTS" \
    --seed 0 \
    --device 0 \
    --dgr_iter 2000 \
    --rand_mode "$RAND_MODE"

echo "EXIT CODE: $?"
echo "FINISHED AT: $(date)"
