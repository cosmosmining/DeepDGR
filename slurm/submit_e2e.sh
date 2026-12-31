#!/bin/bash
#SBATCH -N 1
#SBATCH -p <gpu-partition>
#SBATCH -t 12:00:00
#SBATCH --gpus=1
#SBATCH -o logs/e2e_%j.out
#SBATCH -e logs/e2e_%j.err
#SBATCH -J deepdgr_e2e

# module load cuda   # site-specific: load your CUDA module here
export PYTHONUNBUFFERED=1

PYTHON=${PYTHON:-python3}
DGR_DIR=${DEEPDGR_ROOT:?set DEEPDGR_ROOT to the repo root}
COMPACT_DIR=${COMPACT_DIR:?set COMPACT_DIR to the compact-graph folder}

TARGET="${1:?Usage: sbatch submit_e2e.sh <target_benchmark> [model.pth]}"
SHORT=$(echo "$TARGET" | sed 's/ispd//;s/_metal5//')
# default model = the cross (leave-one-out) checkpoint written by slurm/submit_train.sh
MODEL="${2:-$DGR_DIR/experiments/dist_${SHORT}_cross/gnn_h64_l3_cross.pth}"
EXP_DIR="$(dirname "$MODEL")"

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "Python: $($PYTHON --version)"
$PYTHON -c "import numpy,torch; print(f'numpy={numpy.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}')" || exit 1
echo "Target: $TARGET"

cd "$DGR_DIR"
cp cu-gr-2/run/POWV9.dat . 2>/dev/null
cp cu-gr-2/run/POST9.dat . 2>/dev/null

if [ ! -f "$MODEL" ]; then
    echo "ERROR: model not found: $MODEL"
    echo "Run: sbatch slurm/submit_train.sh $TARGET cross"
    exit 1
fi

# ── Evaluate GNN metrics ──────────────────────────────────────────
echo ""
echo "=========================================="
echo "  Evaluating GNN metrics"
echo "=========================================="
stdbuf -oL -eL $PYTHON -u evaluate_pipeline.py eval \
    --model "$MODEL" \
    --data_root "$COMPACT_DIR" \
    --device cuda:0 \
    --output_dir "$EXP_DIR/eval"

# ── E2E fine-tuning ───────────────────────────────────────────────
echo ""
echo "=========================================="
echo "  E2E fine-tuning"
echo "=========================================="
GRAPH="${GRAPH:-$DGR_DIR/${TARGET}_graph.pt}"
DATA="${DATA:-$DGR_DIR/cu-gr-2/run/${TARGET}.pt}"   # written by data_process_CUGR2.py

if [ ! -f "$GRAPH" ]; then
    echo "Building graph: $GRAPH"
    stdbuf -oL -eL $PYTHON -u deepdgr_graph_from_dgr.py \
        --data_path "$DATA" \
        --dgr_dir "$DGR_DIR" \
        --output "$GRAPH" \
        --pattern_level 1
fi

stdbuf -oL -eL $PYTHON -u deepdgr_e2e.py \
    --data_path "$DATA" \
    --graph_path "$GRAPH" \
    --dgr_dir "$DGR_DIR" \
    --load_gnn "$MODEL" \
    --gnn_hidden 64 --gnn_layers 3 \
    --dgr_iter 5000 --lr 0.005 \
    --save_gnn "$EXP_DIR/e2e_gnn.pth" \
    --export_warmstart "$EXP_DIR/e2e_warmstart.npz" \
    --log_csv "$EXP_DIR/e2e_log.csv" \
    --log_every 10 \
    --device cuda:0 \
    2>&1 | stdbuf -oL tee "$EXP_DIR/e2e_${SLURM_JOB_ID}.txt"

echo "EXIT CODE: $?" >> "$EXP_DIR/e2e_${SLURM_JOB_ID}.txt"
echo "FINISHED AT: $(date)"
