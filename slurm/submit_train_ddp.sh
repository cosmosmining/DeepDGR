#!/bin/bash
#SBATCH -N 1
#SBATCH -p <gpu-partition>
#SBATCH -t 24:00:00
#SBATCH --gpus=4
#SBATCH --cpus-per-task=20
#SBATCH -o logs/train_ddp_%j.out
#SBATCH -e logs/train_ddp_%j.err
#SBATCH -J deepdgr_train_ddp
# ============================================================================
# submit_train_ddp.sh  —  4-GPU DDP training on compact data (GPU-shared max=4)
#   sbatch submit_train_ddp.sh <target_benchmark> [mode]
# Uses torchrun. train_distributed.py runs a dry-run forward before the DDP wrap,
# so the lazy SAGEConv((-1,-1)) weights are materialized and DDP is safe.
# ============================================================================
# module load cuda   # site-specific: load your CUDA module here
export PYTHONUNBUFFERED=1

PYTHON=${PYTHON:-python3}
TORCHRUN=${TORCHRUN:-torchrun}
DGR_DIR=${DEEPDGR_ROOT:?set DEEPDGR_ROOT to the repo root}
COMPACT_DIR=${COMPACT_DIR:?set COMPACT_DIR to the compact-graph folder}

TARGET="${1:?Usage: sbatch submit_train_ddp.sh <target_benchmark> [mode]}"
MODE="${2:-cross}"
SHORT=$(echo "$TARGET" | sed 's/ispd//;s/_metal5//')
OUT_DIR="$DGR_DIR/experiments/ddp_${SHORT}_${MODE}"

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "Target=$TARGET  Mode=$MODE  GPUs=4"
$PYTHON -c "import numpy,torch; print(f'numpy={numpy.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()} ngpu={torch.cuda.device_count()}')" || exit 1

cd "$DGR_DIR"
mkdir -p "$OUT_DIR" logs

# train_distributed.py (the old train_compact.py) has no --mode; the training set is --benchmarks:
case "$MODE" in
    single) BENCHES=("$TARGET") ;;                       # train on the target itself
    cross)  BENCHES=() ;;                                # leave-one-out: train_distributed.py default
    multi)  BENCHES=(ispd18_test5_metal5 ispd18_test8_metal5 ispd18_test10_metal5
                     ispd19_test7_metal5 ispd19_test8_metal5 ispd19_test9_metal5) ;;   # all six
    *) echo "unknown mode '$MODE' (single|cross|multi)"; exit 1 ;;
esac

stdbuf -oL -eL $TORCHRUN --standalone --nproc_per_node=4 train_distributed.py \
    --data_root "$COMPACT_DIR" \
    --target "$TARGET" \
    ${BENCHES[@]+--benchmarks "${BENCHES[@]}"} \
    --hidden 64 --layers 3 \
    --epochs 5000 --lr 3e-3 \
    --use_amp --grad_accum 4 \
    --num_workers 2 \
    --log_every 500 --val_every 100 --save_every 1000 \
    --output_dir "$OUT_DIR" \
    --export_warmstart "$OUT_DIR/DIST_${SHORT}_warmstart.npz" \
    --save_model "$OUT_DIR/gnn_h64_l3_${MODE}.pth" \
    2>&1 | stdbuf -oL tee "$OUT_DIR/train_${SLURM_JOB_ID}.txt"

echo "EXIT CODE: ${PIPESTATUS[0]}" >> "$OUT_DIR/train_${SLURM_JOB_ID}.txt"
echo "FINISHED AT: $(date)" >> "$OUT_DIR/train_${SLURM_JOB_ID}.txt"
