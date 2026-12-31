#!/bin/bash
#SBATCH -N 1
#SBATCH -p <cpu-partition>
#SBATCH --ntasks-per-node=8
#SBATCH -t 08:00:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_prep_%j.out
#SBATCH -J i1819prep
# ISPD'18/19 new flow, CPU step 1 (RESULTS/ISPD1819_NEWFLOW.md). Per chip:
#  1. native CUGR2 at the base point of every stored result (-wsa 500 -via_cost 20 -sort 1, 1 thread) in an isolated
#     temp dir, ONLY to dump CUGR2's model; converted to ISPD'24 .cap/.net (ispd1819_to_igr.py prep). The GPU job
#     slurm/ispd1819_igr_gpu.sh calls the same prep; an atomic mkdir claim makes sure each chip is done once.
#  2. the old arms' stored CUGR2 guides (the old flow is NOT re-run) -> G-cell routes on that model, scored with the
#     CUGR2-exact metrics and the official ISPD'24 evaluator: experiments/ispd1819/<chip>/arms/<arm>.{route,json}.
#     Each arm's own CUGR2 log is copied next to it, so the summary can check the metric code against CUGR2.
#   sbatch [--export=ALL,CHIPS="ispd18_test5_metal5"] slurm/ispd1819_prep.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PYTHON:-python3}
B=${BENCH_DIR:-cu-gr-2/benchmark/test}; EV=${ISPD24_EVALUATOR:?set ISPD24_EVALUATOR to the ISPD 2024 evaluator binary}; O=experiments/ispd1819
CHIPS=${CHIPS:-"ispd18_test5_metal5 ispd18_test8_metal5 ispd18_test10_metal5 ispd19_test7_metal5 ispd19_test8_metal5 ispd19_test9_metal5"}
echo "=== ispd1819_prep $(date) on $(hostname) ==="
for C in $CHIPS; do
  echo "================ $C $(date) ================"
  $PY ispd1819_to_igr.py prep --chip $C --bench_dir $B --route_bin ${CUGR2_DIR:-$PWD/cu-gr-2}/run/route --out $O \
    || { echo "PREP FAILED $C"; continue; }
  M=$O/$C/model; A=$O/$C/arms; mkdir -p $A
  : > $A/empty.route
  $EV $M/$C.cap $M/$C.net $A/empty.route > $M/evaluator_empty_route.txt 2>&1
  echo "evaluator on the empty route: $(grep -E 'Num nets|Grid Graph' $M/evaluator_empty_route.txt | tr '\n' ' ')"
  S=${C#ispd}; S=${S%_metal5}                       # 18_test5
  # arm name : guide tag : CUGR2 log of that guide (experiments/gr_logs)
  for spec in "native:cugr2_baseline:" "dgr:S2_${S}:S2_${S}" "dgr_rerun:BASELINE_${S}:BASELINE_${S}" \
              "gnn_dgr:CROSS64_3_${S}_s0_e2e:CROSS64_3_${S}_s0_e2e"; do
    ARM=${spec%%:*}; rest=${spec#*:}; TAG=${rest%%:*}; LOGTAG=${rest#*:}
    G=$B/$C/$C.$TAG.guide
    [ -s $G ] || { echo "  $ARM: no guide $G"; continue; }
    [ -s $A/$ARM.json ] && { echo "  $ARM: done"; continue; }
    [ -n "$LOGTAG" ] && [ -f experiments/gr_logs/${LOGTAG}_cugr2.log ] && cp experiments/gr_logs/${LOGTAG}_cugr2.log $A/$ARM.cugr2.log
    echo "  $ARM <- $G"
    /usr/bin/time -f "  wall %e s  maxrss %M KB" $PY ispd1819_to_igr.py guide2route --model $M --guide $G \
      --out $A/$ARM.route --evaluator $EV --json $A/$ARM.json.part > $A/$ARM.stdout 2>&1 \
      && mv $A/$ARM.json.part $A/$ARM.json
    tail -2 $A/$ARM.stdout | cut -c1-600
  done
done
echo "=== done $(date) ==="
