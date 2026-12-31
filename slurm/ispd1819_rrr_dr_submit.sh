#!/bin/bash
# DR-aware arms, one command (repo root, login node): 2 arms x 3 settings x 6 chips (slurm/ispd1819_rrr_dr.sh), Dr.CU on
# the small chips for every setting, then slurm/ispd1819_dr_pick.sh (Dr.CU of the picked setting on the other chips +
# final summary). Job map: experiments/ispd1819/dr_jobs.txt
set -euo pipefail
cd "$(dirname "$0")/.."
O=$PWD/experiments/ispd1819; MAP=$O/dr_jobs.txt; : > $MAP
declare -A BUD=( [ispd18_test5_metal5]=1800 [ispd18_test8_metal5]=3600 [ispd18_test10_metal5]=3600
                 [ispd19_test7_metal5]=5400 [ispd19_test8_metal5]=7200 [ispd19_test9_metal5]=7200 )
declare -A RTL=( [ispd18_test5_metal5]=04:00:00 [ispd18_test8_metal5]=06:00:00 [ispd18_test10_metal5]=06:00:00
                 [ispd19_test7_metal5]=09:00:00 [ispd19_test8_metal5]=12:00:00 [ispd19_test9_metal5]=14:00:00 )
DRS=()
for C in ispd18_test5_metal5 ispd18_test8_metal5 ispd18_test10_metal5 ispd19_test7_metal5 ispd19_test8_metal5 ispd19_test9_metal5; do
  for S in dv0 dm10 dm20; do for A in newflow_dr base_dr; do
    r=$(sbatch --parsable -t ${RTL[$C]} --export=ALL,CHIP=$C,ARM=$A,SET=$S,BUDGET=${BUD[$C]},PBUDGET=$((BUD[$C] / 2)) slurm/ispd1819_rrr_dr.sh)
    echo "$C $A $S $r" >> $MAP; echo "rrr $C ${A}_$S $r"
    case $C in ispd18_test5_metal5|ispd18_test8_metal5)
      d=$(sbatch --parsable -t 24:00:00 --ntasks-per-node=16 --dependency=afterok:$r --kill-on-invalid-dep=yes \
          --export=ALL,CHIP=$C,ARM=${A}_$S,GUIDE=$O/$C/${A}_$S/${A}_$S.guide,TRIES=3 slurm/ispd1819_drcu.sh)
      DRS+=($d); echo "drcu $C ${A}_$S $d" ;;
    esac
  done; done
done
p=$(sbatch --parsable --dependency=afterany:$(IFS=:; echo "${DRS[*]}") --export=ALL,JOBMAP=$MAP slurm/ispd1819_dr_pick.sh)
echo "pick $p"
