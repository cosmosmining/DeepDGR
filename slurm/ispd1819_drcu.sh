#!/bin/bash
#SBATCH -N 1
#SBATCH -p <cpu-partition>
#SBATCH --ntasks-per-node=16
#SBATCH -t 24:00:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_drcu_%j.out
#SBATCH -J i1819dr
# Dr.CU 2.0 (ICCAD'19, cu-gr-2/run/drcu) on ONE arm's guide of ONE chip, in its own temp dir (FLUTE tables linked,
# nothing shared), the same command line as cu-gr-2/run/run.py (-tat 2000000000). Records Dr.CU's own report
# (wirelength, vias, DRVs: shorts, spacing, min-area, ...) in experiments/ispd1819/<chip>/drcu/<arm>.{log,json} and
# keeps the solution DEF gzipped for a later Innovus check. Innovus is not run here.
# 2026-10-18: Dr.CU segfaulted (exit 139) in 26 of the first 30 runs, mostly at the start of its rip-up and reroute and
# on CUGR2's own guides too, with the default 8 MB stack limit. Each run now raises the stack limit to STACK_KB
# (default 1 GB; worker threads get it as their default stack size) and makes up to TRIES attempts (default 3) with
# THREADS, THREADS/4 and 1 thread. A finished run (Dr.CU score block in the log) is never repeated; a crashed run of
# an earlier job is redone; each failed attempt's log is kept as <arm>.try<k>.log.
#   sbatch --export=ALL,CHIP=ispd18_test5_metal5,ARM=native,GUIDE=/abs/path.guide [-t 4:00:00] slurm/ispd1819_drcu.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT=$PWD; PY=${PYTHON:-python3}
C=${CHIP:?}; ARM=${ARM:?}; G=${GUIDE:?}; THR=${THREADS:-${SLURM_NTASKS_PER_NODE:-16}}; TRIES=${TRIES:-3}
STACK_KB=${STACK_KB:-1048576}
case $G in /*) ;; *) G=$ROOT/$G;; esac
B=${BENCH_DIR:-$ROOT/cu-gr-2/benchmark/test}/$C; OUT=$ROOT/experiments/ispd1819/$C/drcu; mkdir -p $OUT
echo "=== Dr.CU $C $ARM $(date) on $(hostname), $THR threads, guide $G ==="
[ -s $G ] || { echo "missing guide $G"; exit 1; }
if [ -s $OUT/$ARM.json ] && grep -q "total score" $OUT/$ARM.log 2>/dev/null; then echo "already done: $OUT/$ARM.json"; exit 0; fi
ulimit -s $STACK_KB 2>/dev/null || echo "could not raise the stack limit"
echo "stack limit $(ulimit -s) KB"
rc=1; k=0
while [ $k -lt $TRIES ]; do
  k=$((k + 1))
  T=$(mktemp -d ${LOCAL:-/tmp}/drcu_${C}_${ARM}_XXXXXX)
  ln -s ${CUGR2_DIR:-$ROOT/cu-gr-2}/run/POWV9.dat $T/; ln -s ${CUGR2_DIR:-$ROOT/cu-gr-2}/run/POST9.dat $T/
  cd $T
  /usr/bin/time -f "wall %e s  maxrss %M KB" ${DRCU_BIN:-${CUGR2_DIR:-$ROOT/cu-gr-2}/run/drcu} -lef $B/$C.input.lef -def $B/$C.input.def -guide $G \
      -threads $THR -tat 2000000000 -output $T/$C.$ARM.solution.def > $OUT/$ARM.log 2>&1
  rc=$?
  cd $ROOT
  if grep -q "total score" $OUT/$ARM.log; then
    [ -s $T/$C.$ARM.solution.def ] && gzip -c $T/$C.$ARM.solution.def > $OUT/$ARM.solution.def.gz
    rm -rf $T
    echo "attempt $k ($THR threads): finished, exit $rc"
    break
  fi
  rm -rf $T
  cp $OUT/$ARM.log $OUT/$ARM.try$k.log
  echo "attempt $k ($THR threads): no score block, exit $rc: $(tail -2 $OUT/$ARM.log | tr '\n' ' ')"
  if [ $k -eq 1 ]; then THR=$(( THR >= 4 ? THR / 4 : 1 )); else THR=1; fi
done
$PY ispd1819_summary.py drcu_parse --log $OUT/$ARM.log --rc $rc --json $OUT/$ARM.json --attempts $k
echo "exit=$rc"; tail -30 $OUT/$ARM.log
echo "=== done $(date) ==="
