#!/bin/bash
#SBATCH -N 1
#SBATCH -p <cpu-partition>
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_dr_pick_%j.out
#SBATCH -J i1819pick
# Picks the DR-aware setting with the fewest Dr.CU DRVs (shorts + spacing, summed over both arms) on the small chips,
# then submits Dr.CU for that setting on the other chips (afterok on their RRR jobs) and the final summary.
#   sbatch --dependency=afterany:<small-chip Dr.CU jobs> --export=ALL,JOBMAP=experiments/ispd1819/dr_jobs.txt slurm/ispd1819_dr_pick.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PYTHON:-python3}; O=$PWD/experiments/ispd1819
SMALL=${SMALL:-"ispd18_test5_metal5 ispd18_test8_metal5"}
BEST=$($PY - $SMALL <<'PYEOF'
import json, sys, os
tot = {}
for s in ("dv0", "dm10", "dm20"):
    v, n = 0.0, 0
    for c in sys.argv[1:]:
        for a in ("newflow_dr", "base_dr"):
            try:
                d = json.load(open(f"experiments/ispd1819/{c}/drcu/{a}_{s}.json"))
            except Exception:
                continue
            if not d.get("finished"):
                continue
            p = d["parsed"]; v += p.get("short", [0])[0] + p.get("space", [0])[0]; n += 1
    if n:
        tot[s] = v / n
print(min(tot, key=tot.get) if tot else "dm10", file=sys.stdout)
print(json.dumps(tot), file=sys.stderr)
PYEOF
)
echo "picked $BEST $(date)"
echo "$BEST" > $O/dr_picked.txt
declare -A TL=( [ispd18_test10_metal5]=24:00:00 [ispd19_test7_metal5]=36:00:00 [ispd19_test8_metal5]=48:00:00 [ispd19_test9_metal5]=48:00:00 )
ALL=()
while read C A S J; do
  [ "$S" = "$BEST" ] || continue
  case " $SMALL " in *" $C "*) continue ;; esac
  d=$(sbatch --parsable -t ${TL[$C]:-24:00:00} --ntasks-per-node=32 --dependency=afterok:$J --kill-on-invalid-dep=yes \
      --export=ALL,CHIP=$C,ARM=${A}_$S,GUIDE=$O/$C/${A}_$S/${A}_$S.guide,TRIES=3 slurm/ispd1819_drcu.sh)
  echo "drcu $C ${A}_$S $d" | tee -a $O/dr_jobs_phase2.txt; ALL+=($d)
done < ${JOBMAP:?}
dep=$(IFS=:; echo "${ALL[*]}")
s=$(sbatch --parsable ${dep:+--dependency=afterany:$dep} slurm/ispd1819_summary.sh)
echo "summary $s" | tee -a $O/dr_jobs_phase2.txt
