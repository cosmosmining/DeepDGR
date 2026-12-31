#!/bin/bash
#SBATCH -N 1
#SBATCH -p <cpu-partition>
#SBATCH --ntasks-per-node=8
#SBATCH -t 12:00:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_rrr_%j.out
#SBATCH -J i1819rrr
# ISPD'18/19 new flow, overflow-removal stage (RESULTS/ISPD1819_NEWFLOW.md): ispd1819_rrr.py (negotiated-congestion
# rip-up and reroute on CUGR2's model under 500 OF + 4 vias + 0.5 WL, then the exact keep-if-better reroute pass),
# then up to ITERS GR-DTLA layer rounds (ispd1819_gropt.py). Every step is kept only if the CUGR2-exact DGR score
# improves and no net opens (official ISPD'24 evaluator), so an arm is never worse than its base. One chip, one arm:
#   ARM=newflow_rrr   base = the new flow's InstantGR + GR-DTLA route (newflow/final.route of slurm/ispd1819_gr.sh);
#                     as-routed pin convention (pins connected at their pin layer, as InstantGR and gropt do)
#   ARM=base_refined  base = the best stored CUGR2-family route (lowest DGR score among native / DGR / old GNN+DGR,
#                     arms/<arm>.route; the old flow is not re-run); CUGR2's pin rule (every pin's via stack reaches
#                     lo+2, as CUGR2 builds and counts it), so the arm is directly comparable with CUGR2's numbers
# Writes experiments/ispd1819/<chip>/<arm>/{s0,s1,s2..}.json, s1.rrr.json (iterations, polish), final.{route,json},
# final.pinrule.json, <arm>.guide (CUGR2 getGuides rules, pin patches copied from the native guide) for Dr.CU.
# The newflow_rrr job also scores the chip's other routes under CUGR2's pin rule (<route>.pinrule.json, tables only).
#   sbatch --export=ALL,CHIP=ispd18_test5_metal5,ARM=newflow_rrr[,BUDGET=3600,PBUDGET=1800] slurm/ispd1819_rrr.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PYTHON:-python3}
EV=${ISPD24_EVALUATOR:?set ISPD24_EVALUATOR to the ISPD 2024 evaluator binary}; O=experiments/ispd1819; B=${BENCH_DIR:-cu-gr-2/benchmark/test}
C=${CHIP:?set CHIP}; ARM=${ARM:?set ARM}; BUDGET=${BUDGET:-3600}; PBUDGET=${PBUDGET:-1800}; ITERS=${ITERS:-3}
MAXNETS=${MAXNETS:-300000}; STEPS=${STEPS:-150}; RIPUP=${RIPUP:-one}; HIST=${HIST:-1.0}; PMARGIN=${PMARGIN:-3}
MARGIN=${MARGIN:-10}; PATIENCE=${PATIENCE:-6}; PPASSES=${PPASSES:-2}
D=$O/$C; M=$D/model; A=$D/$ARM; mkdir -p $A
export OMP_NUM_THREADS=${SLURM_NTASKS_PER_NODE:-8}
echo "=== ispd1819_rrr $C $ARM $(date) on $(hostname) (budget $BUDGET s + polish $PBUDGET s) ==="
case $ARM in
  newflow_rrr) BASE=$D/newflow/final.route; PR=asrouted ;;
  base_refined)
    BJ=$($PY ispd1819_rrr.py pick $D/arms/native.json $D/arms/dgr.json $D/arms/gnn_dgr.json)
    BASE=${BJ%.json}.route; PR=cugr2 ;;
  *) echo "unknown ARM $ARM (newflow_rrr | base_refined)"; exit 1 ;;
esac
[ -s "$BASE" ] || { echo "missing base route $BASE"; exit 1; }
echo "base $BASE, pin rule $PR"
rm -f $A/s[0-9]*.* $A/final.* $A/choice.json $A/base.json $A/$ARM.guide $A/$ARM.guide.json   # a rerun starts clean
PRJ=""
if [ "$ARM" = newflow_rrr ]; then          # background, spare cores: CUGR2-pin-rule scores of the chip's other routes
  ( for R in $D/arms/native $D/arms/dgr $D/arms/dgr_rerun $D/arms/gnn_dgr $D/newflow/igr_w5 $D/newflow/igr_w500 \
             $D/newflow/final; do
      [ -s $R.route ] && [ ! -s $R.pinrule.json ] && \
        $PY ispd1819_rrr.py pinrule --model $M --route $R.route --json $R.pinrule.json > /dev/null 2>&1
    done ) &
  PRJ=$!
fi
score() { $PY ispd1819_to_igr.py score --model $M --route $1 --evaluator $EV --json $2 > /dev/null 2>&1; }
better() {  # 1 if the second json has no more open / missing nets and a lower DGR score than the first
  $PY - $1 $2 <<'EOF'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
bad = lambda d: d.get("open_nets", 1) + d.get("missing_multipin_nets", 1)
print(1 if bad(b) <= bad(a) and b["score_dgr"] < a["score_dgr"] else 0)
EOF
}
line() { cut -c1-330 $1 | tr -d '\n '; }
if [ "$PR" = cugr2 ]; then
  $PY ispd1819_rrr.py pinrule --model $M --route $BASE --out $A/s0.route --json $A/s0.pinrule.json > /dev/null || exit 1
else
  ln -sf $(readlink -f $BASE) $A/s0.route
fi
score $A/s0.route $A/s0.json
echo "{\"base\": \"$BASE\", \"pin_rule\": \"$PR\"}" > $A/base.json
echo "s0 (base): $(line $A/s0.json)"
cur=s0
echo "---------------- s1: RRR $(date) ----------------"
/usr/bin/time -f "wall %e s  maxrss %M KB" $PY ispd1819_rrr.py rrr --model $M --route $A/s0.route --out $A/s1.route \
    --pin_rule $PR --budget $BUDGET --margin $MARGIN --patience $PATIENCE --ripup $RIPUP --hist $HIST \
    --polish all --polish_budget $PBUDGET --polish_margin $PMARGIN --polish_passes $PPASSES --json $A/s1.rrr.json > $A/s1.log 2>&1 \
    || { echo "rrr failed"; tail -5 $A/s1.log; }
grep -E "negotiation start|it [0-9]+:|polish:|final:|time budget|no improvement|no net" $A/s1.log | cut -c1-300 | tail -60
tail -1 $A/s1.log
if [ -s $A/s1.route ]; then
  score $A/s1.route $A/s1.json
  keep=$(better $A/$cur.json $A/s1.json)
  echo "s1: $(line $A/s1.json)  keep=$keep"
  if [ "$keep" = 1 ]; then cur=s1; else rm -f $A/s1.route; fi
fi
k=1
while [ $k -le $ITERS ]; do
  n=s$((k + 1))
  echo "---------------- $n: GR-DTLA round $k from $cur $(date) ----------------"
  /usr/bin/time -f "wall %e s  maxrss %M KB" $PY ispd1819_gropt.py --model $M --route $A/$cur.route --out $A/$n.route \
      --max_nets $MAXNETS --steps $STEPS --json $A/$n.opt.json > $A/$n.log 2>&1 || { echo "gropt failed"; tail -5 $A/$n.log; break; }
  tail -2 $A/$n.log | cut -c1-300
  if [ "$PR" = cugr2 ]; then          # gropt rebuilds pin stacks from the pin layer only: put CUGR2's stacks back
    $PY ispd1819_rrr.py pinrule --model $M --route $A/$n.route --out $A/$n.route --json $A/$n.pinrule.json > /dev/null || break
  fi
  score $A/$n.route $A/$n.json
  keep=$(better $A/$cur.json $A/$n.json)
  echo "$n: $(line $A/$n.json)  keep=$keep"
  if [ "$keep" = 1 ]; then [ $cur != s0 ] && rm -f $A/$cur.route; cur=$n; else rm -f $A/$n.route; break; fi
  k=$((k + 1))
done
cp $A/$cur.json $A/final.json
if [ $cur = s0 ]; then cp $A/s0.route $A/final.route; else mv $A/$cur.route $A/final.route; fi
echo "{\"base\": \"$BASE\", \"pin_rule\": \"$PR\", \"final_step\": \"$cur\"}" > $A/choice.json
$PY ispd1819_rrr.py pinrule --model $M --route $A/final.route --json $A/final.pinrule.json > /dev/null 2>&1
echo "final: $cur  $(line $A/final.json)"
echo "final, CUGR2 pin rule: $(line $A/final.pinrule.json)"
$PY ispd1819_to_igr.py route2guide --model $M --route $A/final.route --out $A/$ARM.guide \
    --pin_patches_from $B/$C/$C.cugr2_baseline.guide --json $A/$ARM.guide.json > /dev/null 2>&1 \
    && echo "guide $ARM: $(tr -d '\n ' < $A/$ARM.guide.json)" || { echo "route2guide failed"; exit 1; }
[ -n "$PRJ" ] && wait $PRJ
echo "=== done $(date) ==="
