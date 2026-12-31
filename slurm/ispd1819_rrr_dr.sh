#!/bin/bash
#SBATCH -N 1
#SBATCH -p <cpu-partition>
#SBATCH --ntasks-per-node=8
#SBATCH -t 12:00:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_rrr_dr_%j.out
#SBATCH -J i1819rdr
# ISPD'18/19 DR-aware arms (RESULTS/ISPD1819_NEWFLOW.md section 11): like slurm/ispd1819_rrr.sh, but the RRR stage and
# the layer optimizer use the DR proxy (ispd1819_rrr.py --dr / ispd1819_gropt_dr.py: CUGR2 via demand, via-demand
# overflow, spare-capacity hinge) and every step is kept only if the DR proxy drops and no net opens; CUGR2 pin rule.
#   ARM=newflow_dr (base newflow/final.route = InstantGR + GR-DTLA) | base_dr (best stored CUGR2-family route)
#   SET=dv0 (via demand only) | dm10 (+ margin 0.10, weight 100) | dm20 (+ margin 0.20, weight 100)
# Output experiments/ispd1819/<chip>/<ARM>_<SET>/: s<k>.json (plain DGR metrics + DR terms + evaluator opens), final.*,
# <ARM>_<SET>.guide for Dr.CU.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PYTHON:-python3}
EV=${ISPD24_EVALUATOR:?set ISPD24_EVALUATOR to the ISPD 2024 evaluator binary}; O=experiments/ispd1819; B=${BENCH_DIR:-cu-gr-2/benchmark/test}
C=${CHIP:?}; ARM=${ARM:?}; SET=${SET:?}; BUDGET=${BUDGET:-3600}; PBUDGET=${PBUDGET:-1800}; ITERS=${ITERS:-2}
case $SET in
  dv0) DRA="--dr_margin 0 --dr_wm 0" ;; dm10) DRA="--dr_margin 0.1 --dr_wm 100" ;; dm20) DRA="--dr_margin 0.2 --dr_wm 100" ;;
  *) echo "unknown SET $SET"; exit 1 ;;
esac
D=$O/$C; M=$D/model; N=${ARM}_${SET}; A=$D/$N; mkdir -p $A
rm -f $A/s[0-9]*.* $A/final.* $A/choice.json $A/base.json $A/$N.guide $A/$N.guide.json
export OMP_NUM_THREADS=${SLURM_NTASKS_PER_NODE:-8}
echo "=== ispd1819_rrr_dr $C $N ($DRA) $(date) on $(hostname) ==="
case $ARM in
  newflow_dr) BASE=$D/newflow/final.route ;;
  base_dr) BJ=$($PY ispd1819_rrr.py pick $D/arms/native.json $D/arms/dgr.json $D/arms/gnn_dgr.json); BASE=${BJ%.json}.route ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
[ -s "$BASE" ] || { echo "missing base $BASE"; exit 1; }
sc() { $PY ispd1819_rrr.py drscore --model $M --route $1 $DRA --evaluator $EV --json $2 > /dev/null 2>&1; }
better() { $PY - $1 $2 <<'PYEOF'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
bad = lambda d: d.get("open_nets", 1) + d.get("missing_multipin_nets", 0)
print(1 if bad(b) <= bad(a) and b["score_proxy"] < a["score_proxy"] else 0)
PYEOF
}
line() { $PY -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d.get(k) for k in ('score_proxy','score_dgr','overflow','vias','wirelength','overflow_with_via_demand','margin_excess_weighted','open_nets')})" $1; }
$PY ispd1819_rrr.py pinrule --model $M --route $BASE --out $A/s0.route --json $A/s0.pinrule.json > /dev/null || exit 1
sc $A/s0.route $A/s0.json; echo "{\"base\": \"$BASE\", \"pin_rule\": \"cugr2\", \"set\": \"$SET\"}" > $A/base.json
echo "s0: $(line $A/s0.json)"; cur=s0
/usr/bin/time -f "wall %e s  maxrss %M KB" $PY ispd1819_rrr.py rrr --model $M --route $A/s0.route --out $A/s1.route \
    --pin_rule cugr2 --dr $DRA --budget $BUDGET --polish all --polish_budget $PBUDGET --json $A/s1.rrr.json > $A/s1.log 2>&1 \
    || { echo "rrr failed"; tail -5 $A/s1.log; }
grep -E "it [0-9]+:|polish:|final:" $A/s1.log | cut -c1-260 | tail -25; tail -1 $A/s1.log
if [ -s $A/s1.route ]; then sc $A/s1.route $A/s1.json; k=$(better $A/$cur.json $A/s1.json); echo "s1: $(line $A/s1.json) keep=$k"
  [ "$k" = 1 ] && cur=s1 || rm -f $A/s1.route; fi
for k in $(seq 1 $ITERS); do
  n=s$((k + 1))
  $PY ispd1819_gropt_dr.py --model $M --route $A/$cur.route --out $A/$n.route --pin_rule cugr2 $DRA --json $A/$n.opt.json \
      > $A/$n.log 2>&1 || { echo "gropt_dr failed"; tail -5 $A/$n.log; break; }
  $PY ispd1819_rrr.py pinrule --model $M --route $A/$n.route --out $A/$n.route --json $A/$n.pinrule.json > /dev/null || break
  sc $A/$n.route $A/$n.json; kp=$(better $A/$cur.json $A/$n.json); echo "$n: $(line $A/$n.json) keep=$kp"
  if [ "$kp" = 1 ]; then [ $cur != s0 ] && rm -f $A/$cur.route; cur=$n; else rm -f $A/$n.route; break; fi
done
cp $A/$cur.json $A/final.json
if [ $cur = s0 ]; then cp $A/s0.route $A/final.route; else mv $A/$cur.route $A/final.route; fi
cp $A/final.json $A/final.pinrule.json
echo "{\"base\": \"$BASE\", \"pin_rule\": \"cugr2\", \"set\": \"$SET\", \"final_step\": \"$cur\"}" > $A/choice.json
echo "final: $cur $(line $A/final.json)"
$PY ispd1819_to_igr.py route2guide --model $M --route $A/final.route --out $A/$N.guide \
    --pin_patches_from $B/$C/$C.cugr2_baseline.guide --json $A/$N.guide.json > /dev/null 2>&1 || { echo "route2guide failed"; exit 1; }
echo "=== done $(date) ==="
