#!/bin/bash
#SBATCH -p <gpu-partition>
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH -t 04:00:00
#SBATCH -A <account>
#SBATCH -o logs/final_%j.out
#SBATCH -e logs/final_%j.err
#SBATCH -J final
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs RESULTS validation_out
# module load cuda   # site-specific: load your CUDA module here
export PYTHONUNBUFFERED=1
${PYTHON:-python3} \
  optimize_final.py --device 0 > validation_out/final_opt.log 2>&1
echo "rc=$?"; tail -20 validation_out/final_opt.log
