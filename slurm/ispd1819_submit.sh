#!/bin/bash
# ISPD'18/19 new flow: submit the whole self-driving chain (run from the repo root on a login node).
#   bash slurm/ispd1819_submit.sh [GPU_JOB_ID] [PREP_JOB_ID]
# Without ids it submits slurm/ispd1819_prep.sh (CPU) and slurm/ispd1819_igr_gpu.sh (GPU) first. Then:
#   per chip  ispd1819_gr.sh            afterany:GPU      InstantGR routes -> GR-DTLA rounds -> guides
#   per chip  ispd1819_drcu.sh x3 old   (no dependency)    Dr.CU on the stored native / DGR / GNN+DGR guides
#   per chip  ispd1819_drcu.sh x2 new   afterany:GR(chip)  Dr.CU on the InstantGR and new-flow guides
#   ispd1819_summary.sh twice: after the GR stage (GR tables early) and after everything (final tables)
# Prints one line per job; append them to the project notes.
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-}; PREP=${2:-}
[ -n "$PREP" ] || PREP=$(sbatch --parsable slurm/ispd1819_prep.sh)
[ -n "$GPU" ] || GPU=$(sbatch --parsable slurm/ispd1819_igr_gpu.sh)
echo "prep $PREP  gpu $GPU"
R=${BENCH_DIR:-$PWD/cu-gr-2/benchmark/test}; O=$PWD/experiments/ispd1819
declare -A TL=( [ispd18_test5_metal5]=04:00:00 [ispd18_test8_metal5]=08:00:00 [ispd18_test10_metal5]=08:00:00
                [ispd19_test7_metal5]=16:00:00 [ispd19_test8_metal5]=24:00:00 [ispd19_test9_metal5]=40:00:00 )
declare -A NT=( [ispd18_test5_metal5]=16 [ispd18_test8_metal5]=16 [ispd18_test10_metal5]=16
                [ispd19_test7_metal5]=32 [ispd19_test8_metal5]=32 [ispd19_test9_metal5]=32 )
GRS=(); DRS=()
for C in ispd18_test5_metal5 ispd18_test8_metal5 ispd18_test10_metal5 ispd19_test7_metal5 ispd19_test8_metal5 ispd19_test9_metal5; do
  S=${C#ispd}; S=${S%_metal5}
  g=$(sbatch --parsable --dependency=afterany:$GPU --export=ALL,CHIP=$C slurm/ispd1819_gr.sh)
  GRS+=($g); echo "gr $C $g"
  for spec in native:$R/$C/$C.cugr2_baseline.guide dgr:$R/$C/$C.S2_${S}.guide gnn_dgr:$R/$C/$C.CROSS64_3_${S}_s0_e2e.guide; do
    A=${spec%%:*}; G=${spec#*:}
    d=$(sbatch --parsable -t ${TL[$C]} --ntasks-per-node=${NT[$C]} --export=ALL,CHIP=$C,ARM=$A,GUIDE=$G slurm/ispd1819_drcu.sh)
    DRS+=($d); echo "drcu $C $A $d"
  done
  for A in instantgr newflow; do
    d=$(sbatch --parsable -t ${TL[$C]} --ntasks-per-node=${NT[$C]} --dependency=afterany:$g \
        --export=ALL,CHIP=$C,ARM=$A,GUIDE=$O/$C/newflow/$A.guide slurm/ispd1819_drcu.sh)
    DRS+=($d); echo "drcu $C $A $d"
  done
done
dep_gr=$(IFS=:; echo "${GRS[*]}")
dep_all=$(IFS=:; echo "${GRS[*]}:${DRS[*]}")
s1=$(sbatch --parsable --dependency=afterany:$PREP:$GPU:$dep_gr slurm/ispd1819_summary.sh)
s2=$(sbatch --parsable --dependency=afterany:$PREP:$GPU:$dep_all slurm/ispd1819_summary.sh)
echo "summary_gr $s1"
echo "summary_final $s2"
