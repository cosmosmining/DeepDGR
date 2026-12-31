#!/bin/bash
#SBATCH -N 1
#SBATCH -p <gpu-partition>
#SBATCH -A <account>
#SBATCH -t 12:00:00
#SBATCH --gpus=1
#SBATCH -o logs/e2estream_%j.out
#SBATCH -e logs/e2estream_%j.err
#SBATCH -J e2estream
# ============================================================================
# submit_e2estream.sh — GENERALIZED streaming e2e training (e2e_stream.py) and
#                       the e2e-vs-supervised comparison (compare_e2e_vs_
#                       supervised.py) on the GPU.
#
#   STAGED ONLY — do NOT submit casually; uses H100 GPU hours.
#   sbatch submit_e2estream.sh                 # default: all metal5 benchmarks
#   sbatch submit_e2estream.sh '<glob>' <steps>
# ============================================================================
# module load cuda   # site-specific: load your CUDA module here
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

PYTHON=${PYTHON:-python3}
DGR_DIR=${DEEPDGR_ROOT:?set DEEPDGR_ROOT to the repo root}
cd "$DGR_DIR"
mkdir -p logs reports/figs

# Round-robin pool = the real ISPD metal5 benchmarks (last one is held out for
# the generalization eval inside each script).
INSTANCES="${1:-cu-gr-2/run/ispd1*_test*_metal5.pt}"
STEPS="${2:-6000}"

echo "[$(date)] streaming e2e training over: $INSTANCES  (steps=$STEPS)"
$PYTHON e2e_stream.py \
    --instances "$INSTANCES" \
    --steps "$STEPS" --lr 1e-2 --device 0 \
    --hidden 64 --layers 3 \
    --cache 3 --holdout 1 --eval_every 500 --log_every 50 \
    --save_gnn stream_gnn.pth

echo "[$(date)] e2e-vs-supervised comparison over: $INSTANCES"
$PYTHON compare_e2e_vs_supervised.py \
    --instances "$INSTANCES" \
    --steps "$STEPS" --lr 1e-2 --device 0 \
    --hidden 64 --layers 3 \
    --cache 3 --holdout 1 \
    --teacher_iters 400 --teacher_lr 0.8 \
    --out_csv compare.csv \
    --out_pdf reports/figs/e2e_vs_supervised.pdf

echo "[$(date)] done. Artifacts: stream_gnn.pth, compare.csv, "
echo "          reports/figs/e2e_vs_supervised.pdf"
