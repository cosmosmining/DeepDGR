#!/bin/bash
#SBATCH -p <cpu-partition>
#SBATCH -N 1
#SBATCH --ntasks-per-node=16
#SBATCH -t 03:00:00
#SBATCH -A <account>
#SBATCH -o logs/tcached_%j.out
#SBATCH -e logs/tcached_%j.err
#SBATCH -J tcached
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs RESULTS validation_out
PY=${PYTHON:-python3}
export PYTHONUNBUFFERED=1 TMPDIR=${LOCAL:-/tmp} OMP_NUM_THREADS=12
$PY train_cached.py --packs "${DEEPDGR_DATA:?set DEEPDGR_DATA to the synthetic-data folder}/cong10k/*.npz" \
   --sizes 50,200,800,3200 --steps 600 --cache 800 --device -1 \
   > validation_out/train_cached.log 2>&1
echo "rc=$?"; tail -12 validation_out/train_cached.log
