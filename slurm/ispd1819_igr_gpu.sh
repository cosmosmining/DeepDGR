#!/bin/bash
#SBATCH -N 1
#SBATCH -p <gpu-partition>
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH -t 01:30:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_igr_%j.out
#SBATCH -J i1819igr
# ISPD'18/19 new flow, GPU step: InstantGR (unmodified source cfce09f, built for your GPU, see EXTERNALS.md)
# on the 6 metal5 chips converted from CUGR2's model by ispd1819_to_igr.py.
# Any GPU with at least 32 GB. If the CPU prep job (slurm/ispd1819_prep.sh) has
# not prepared a chip yet, this job prepares it itself (same claim protocol), so it never waits on the CPU queue.
# Two overflow weights per chip: w5 = ISPD'24 default, w500 = ICCAD'19 / DGR weight (the post job keeps the better
# one under the DGR score). Resumable: routed (chip, weight) pairs are skipped.
#   sbatch slurm/ispd1819_igr_gpu.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
# module load cuda   # site-specific: load your CUDA module here
ROOT=$PWD; O=$ROOT/experiments/ispd1819
IGR=${INSTANTGR_DIR:?set INSTANTGR_DIR to the InstantGR checkout}; BIN=${INSTANTGR_BIN:-$IGR/run/InstantGR}
PY=${PYTHON:-python3}
CHIPS=${CHIPS:-"ispd18_test5_metal5 ispd18_test8_metal5 ispd18_test10_metal5 ispd19_test7_metal5 ispd19_test8_metal5 ispd19_test9_metal5"}
mkdir -p $O
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  host $(hostname)  $(date)"
n=0; bad=0
for C in $CHIPS; do
  $PY ispd1819_to_igr.py prep --chip $C --bench_dir ${BENCH_DIR:-cu-gr-2/benchmark/test} --route_bin ${CUGR2_DIR:-$ROOT/cu-gr-2}/run/route \
      --out $O > $O/.igr_prep_$C.$SLURM_JOB_ID.log 2>&1 || { echo "prep failed $C"; tail -3 $O/.igr_prep_$C.$SLURM_JOB_ID.log; continue; }
  I=$O/$C/model/igr_in
  for W in 5 500; do
    OUT=$O/$C/$C.igr_w$W.PR_output
    [ -s $OUT ] && { echo "$C w$W: already routed"; continue; }
    echo "================ InstantGR $C w$W $(date) ================"
    ( cd $IGR/run &&                      # POWV9.dat / POST9.dat are read from the cwd
      /usr/bin/time -f "wall %e s  maxrss %M KB" $BIN -cap $I/$C.w$W.cap -net $I/$C.net -out $OUT.tmp ) \
      > $O/$C/$C.igr_w$W.log 2>&1
    rc=$?
    if [ $rc -eq 0 ] && [ -s $OUT.tmp ]; then mv $OUT.tmp $OUT; n=$((n + 1)); else rm -f $OUT.tmp; bad=$((bad + 1)); fi
    echo "exit=$rc"; tail -4 $O/$C/$C.igr_w$W.log
  done
done
echo "=== routed $n, failed $bad  $(date) ==="
