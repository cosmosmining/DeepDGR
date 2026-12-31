#!/bin/bash
# ISPD'18/19 RRR stage: one-command submission (repo root, login node). Per chip:
#   ispd1819_rrr.sh   ARM=newflow_rrr and ARM=base_refined (no dependency: their bases already exist)
#   ispd1819_drcu.sh  Dr.CU on both new guides, afterok on the RRR job (as slurm/ispd1819_submit.sh launches it)
#   ispd1819_drcu.sh  re-run of every earlier arm whose Dr.CU run crashed (no score block in its log); the old arms'
#                     stored guides are only re-scored, the old flow is not re-run; instantgr / newflow at --nice
# and one final ispd1819_summary.sh after everything (afterany).
#   bash slurm/ispd1819_rrr_submit.sh
# Env: CHIPS (default: all six); DONE="chip:arm:jobid ..." = RRR jobs already submitted (only their Dr.CU is added);
#      WAIT="id:id" = more jobs the final summary waits for; REDO_OLD=0 skips the crashed-run re-runs.
set -euo pipefail
cd "$(dirname "$0")/.."
O=$PWD/experiments/ispd1819; R=${BENCH_DIR:-$PWD/cu-gr-2/benchmark/test}
CHIPS=${CHIPS:-"ispd18_test5_metal5 ispd18_test8_metal5 ispd18_test10_metal5 ispd19_test7_metal5 ispd19_test8_metal5 ispd19_test9_metal5"}
DONE=${DONE:-}; WAIT=${WAIT:-}; REDO_OLD=${REDO_OLD:-1}
# RRR negotiation / exact-pass budgets (s) and job limits; Dr.CU limits allow 3 attempts (threads, threads/4, 1)
declare -A BUD=( [ispd18_test5_metal5]=1800 [ispd18_test8_metal5]=3600 [ispd18_test10_metal5]=3600
                 [ispd19_test7_metal5]=5400 [ispd19_test8_metal5]=9000 [ispd19_test9_metal5]=9000 )
declare -A PBUD=( [ispd18_test5_metal5]=900 [ispd18_test8_metal5]=1800 [ispd18_test10_metal5]=1800
                  [ispd19_test7_metal5]=2700 [ispd19_test8_metal5]=3600 [ispd19_test9_metal5]=3600 )
declare -A RTL=( [ispd18_test5_metal5]=03:00:00 [ispd18_test8_metal5]=05:00:00 [ispd18_test10_metal5]=05:00:00
                 [ispd19_test7_metal5]=07:00:00 [ispd19_test8_metal5]=09:00:00 [ispd19_test9_metal5]=10:00:00 )
declare -A TL=( [ispd18_test5_metal5]=08:00:00 [ispd18_test8_metal5]=24:00:00 [ispd18_test10_metal5]=24:00:00
                [ispd19_test7_metal5]=36:00:00 [ispd19_test8_metal5]=48:00:00 [ispd19_test9_metal5]=48:00:00 )
declare -A NT=( [ispd18_test5_metal5]=16 [ispd18_test8_metal5]=16 [ispd18_test10_metal5]=16
                [ispd19_test7_metal5]=32 [ispd19_test8_metal5]=32 [ispd19_test9_metal5]=32 )
ALL=()
drcu() {  # chip arm guide tries [extra sbatch args]
  local c=$1 a=$2 g=$3 n=$4; shift 4
  sbatch --parsable -t ${TL[$c]} --ntasks-per-node=${NT[$c]} "$@" --export=ALL,CHIP=$c,ARM=$a,GUIDE=$g,TRIES=$n \
      slurm/ispd1819_drcu.sh
}
for C in $CHIPS; do
  S=${C#ispd}; S=${S%_metal5}
  for A in newflow_rrr base_refined; do
    r=""
    for x in $DONE; do [ "${x%:*}" = "$C:$A" ] && r=${x##*:}; done
    if [ -z "$r" ]; then
      r=$(sbatch --parsable -t ${RTL[$C]} --export=ALL,CHIP=$C,ARM=$A,BUDGET=${BUD[$C]},PBUDGET=${PBUD[$C]} slurm/ispd1819_rrr.sh)
      echo "rrr $C $A $r"
    else
      echo "rrr $C $A $r (already submitted)"
    fi
    d=$(drcu $C $A $O/$C/$A/$A.guide 3 --dependency=afterok:$r --kill-on-invalid-dep=yes)
    echo "drcu $C $A $d"
    ALL+=($r $d)
  done
  [ "$REDO_OLD" = 1 ] || continue
  for spec in native:$R/$C/$C.cugr2_baseline.guide dgr:$R/$C/$C.S2_${S}.guide gnn_dgr:$R/$C/$C.CROSS64_3_${S}_s0_e2e.guide \
              instantgr:$O/$C/newflow/instantgr.guide newflow:$O/$C/newflow/newflow.guide; do
    A=${spec%%:*}; G=${spec#*:}
    grep -q "total score" $O/$C/drcu/$A.log 2>/dev/null && continue        # finished earlier
    [ -s $G ] || { echo "no guide for $C $A"; continue; }
    # the InstantGR-only guides carry 25k-290k units of GR overflow: low priority, no single-thread attempt
    case $A in instantgr|newflow) NICE="--nice=200"; N=2;; *) NICE=""; N=3;; esac
    d=$(drcu $C $A $G $N $NICE)
    echo "drcu-redo $C $A $d"
    ALL+=($d)
  done
done
dep=$(IFS=:; echo "${ALL[*]}")
[ -n "$WAIT" ] && dep="$dep:$WAIT"
s=$(sbatch --parsable --dependency=afterany:$dep slurm/ispd1819_summary.sh)
echo "summary_final $s"
