#!/bin/bash
#SBATCH -N 1
#SBATCH -p <cpu-partition>
#SBATCH --ntasks-per-node=8
#SBATCH -t 12:00:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_gr_%j.out
#SBATCH -J i1819gr
# ISPD'18/19 new flow, CPU step after InstantGR, one chip (RESULTS/ISPD1819_NEWFLOW.md):
#  1. InstantGR's two routes (w5 / w500, padded 10-layer input) -> routes on the 5-layer CUGR2 model, scored with the
#     CUGR2-exact metrics + the official ISPD'24 evaluator; the base is the valid one with the lower DGR score.
#  2. GR-only differentiable layer assignment (ispd1819_gropt.py; timing and power terms do not exist here), up to
#     ITERS rounds, each kept only if the CUGR2-exact DGR score (500 overflow + 4 vias + 0.5 WL) improves and no net
#     opens. No GNN warm start (the D2 checkpoint needs STA/power features that ISPD'18/19 does not have).
#  3. CUGR2-style guides (getGuides rules; pin patches copied from the native CUGR2 guide) of the InstantGR base and
#     of the final route, for Dr.CU (slurm/ispd1819_drcu.sh).
#   sbatch --export=ALL,CHIP=ispd18_test5_metal5 [--dependency=afterany:<gpu job>] slurm/ispd1819_gr.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PYTHON:-python3}
EV=${ISPD24_EVALUATOR:?set ISPD24_EVALUATOR to the ISPD 2024 evaluator binary}; O=experiments/ispd1819; B=${BENCH_DIR:-cu-gr-2/benchmark/test}
C=${CHIP:?set CHIP}; FOLD=${FOLD-1}; ITERS=${ITERS:-3}; MAXNETS=${MAXNETS:-300000}; STEPS=${STEPS:-150}
D=$O/$C; M=$D/model; N=$D/newflow; mkdir -p $N
export OMP_NUM_THREADS=${SLURM_NTASKS_PER_NODE:-8}
echo "=== ispd1819_gr $C $(date) on $(hostname) ==="
$PY ispd1819_to_igr.py prep --chip $C --bench_dir $B --route_bin ${CUGR2_DIR:-$PWD/cu-gr-2}/run/route --out $O > /dev/null || exit 1
for W in 5 500; do
  P=$D/$C.igr_w$W.PR_output
  [ -s $P ] || { echo "no InstantGR route $P"; continue; }
  [ -s $N/igr_w$W.json ] || $PY ispd1819_to_igr.py igr2route --model $M --in $P --out $N/igr_w$W.route ${FOLD:+--fold_padding} \
      --evaluator $EV --json $N/igr_w$W.json > $N/igr_w$W.stdout 2>&1 || { echo "igr2route w$W failed"; tail -3 $N/igr_w$W.stdout; }
done
pick() {  # valid (no open / missing multi-pin net) route with the lowest DGR score among the json files given
  $PY - "$@" <<'EOF'
import json, sys
best = None
for f in sys.argv[1:]:
    try:
        d = json.load(open(f))
    except Exception:
        continue
    bad = d.get("open_nets", 1) + d.get("missing_multipin_nets", 1)
    key = (bad, d["score_dgr"])
    if best is None or key < best[0]:
        best = (key, f)
print(best[1] if best else "")
EOF
}
BJ=$(pick $N/igr_w5.json $N/igr_w500.json)
[ -n "$BJ" ] || { echo "no usable InstantGR route for $C"; exit 1; }
BASE=$(basename $BJ .json)
echo "InstantGR base: $BASE  $(cut -c1-300 $BJ | tr -d '\n ')"
cp $N/$BASE.route $N/r0.route; cp $N/$BASE.json $N/r0.json
cur=r0
for k in $(seq 1 $ITERS); do
  echo "---------------- round $k from $cur $(date) ----------------"
  /usr/bin/time -f "wall %e s  maxrss %M KB" $PY ispd1819_gropt.py --model $M --route $N/$cur.route --out $N/r$k.route \
      --max_nets $MAXNETS --steps $STEPS --json $N/r$k.opt.json > $N/r$k.log 2>&1 || { echo "gropt failed"; tail -5 $N/r$k.log; break; }
  tail -3 $N/r$k.log
  $PY ispd1819_to_igr.py score --model $M --route $N/r$k.route --evaluator $EV --json $N/r$k.json > /dev/null 2>&1
  keep=$($PY - $N/$cur.json $N/r$k.json <<'EOF'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
bad = lambda d: d.get("open_nets", 1) + d.get("missing_multipin_nets", 1)
print(1 if bad(b) <= bad(a) and b["score_dgr"] < a["score_dgr"] else 0)
EOF
)
  echo "round $k: $(cut -c1-200 $N/r$k.json | tr -d '\n ')  keep=$keep"
  if [ "$keep" = 1 ]; then cur=r$k; else rm -f $N/r$k.route; break; fi
done
cp $N/$cur.route $N/final.route; cp $N/$cur.json $N/final.json
echo "{\"base\": \"$BASE\", \"final_round\": \"$cur\"}" > $N/choice.json
echo "final: $cur  $(cut -c1-300 $N/final.json | tr -d '\n ')"
for X in instantgr:$BASE newflow:final; do
  ARM=${X%%:*}; R=${X#*:}
  [ -s $N/$ARM.guide ] && continue
  $PY ispd1819_to_igr.py route2guide --model $M --route $N/$R.route --out $N/$ARM.guide \
      --pin_patches_from $B/$C/$C.cugr2_baseline.guide --json $N/$ARM.guide.json > /dev/null 2>&1 \
      && echo "guide $ARM: $(cat $N/$ARM.guide.json | tr -d '\n ')" || echo "route2guide $ARM failed"
done
echo "=== done $(date) ==="
