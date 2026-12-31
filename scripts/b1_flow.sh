#!/bin/bash
# scripts/b1_flow.sh - the "B1" detailed-routing flow for ONE ISPD 2018/2019 metal5 design: a pin-aware capacity
# margin in the DR-aware rip-up and reroute, then a widened guide, then Dr.CU 2.0. The rule and its settings are the
# same on every design (README, "ISPD 2018/2019 detailed-routing flows").
#   1. base = the best stored CUGR2-family route (lowest DGR score among arms/native, arms/dgr, arms/gnn_dgr),
#      with CUGR2's pin stacks restored                                   (ispd1819_rrr_adm.py pick + pinrule)
#   2. margin map from that route: margin 0.2 everywhere; on Metal2 edges whose two G-cells hold >= 2 pins on
#      average, the hinge starts at min(0.8 x capacity, the first route's own demand)          (admmap, rule cap)
#   3. DR-aware rip-up and reroute with the map (hinge weight 100, two polish passes), kept only if the DR proxy
#      drops and no net opens (official ISPD 2024 evaluator)                                   (rrr --dr, drscore)
#   4. guide widened for Dr.CU: neighbour threshold 0.7, stack padding 1, at most 256 added cells per net, pin
#      patches copied from CUGR2's own guide                                                    (route2guide_patch.py)
#   5. optional: Dr.CU 2.0 (1 GB stack, -tat 2000000000), only when DRCU_BIN is set
#
# Prerequisite: experiments/ispd1819/<chip>/model and arms/<arm>.{route,json} from slurm/ispd1819_prep.sh
# (ispd1819_to_igr.py prep + guide2route on the stored CUGR2 / DGR / GNN+DGR guides).
# Required environment: CHIP (e.g. ispd18_test5_metal5), PYTHON, BENCH_DIR (folder with <chip>/<chip>.input.lef/.def
# and <chip>.cugr2_baseline.guide), ISPD24_EVALUATOR (the official ISPD 2024 evaluator binary).
# Optional: DEEPDGR_ROOT (default $PWD), ISPD1819_OUT (default $DEEPDGR_ROOT/experiments/ispd1819), BUDGET (3600 s),
#   PBUDGET (1800 s), STAGE (gr | guide | all, default all), DRCU_BIN, CUGR2_DIR (FLUTE tables for Dr.CU), THREADS (8).
# Outputs: $ISPD1819_OUT/<chip>/B1/ (s0/s1 routes and scores, final.route, B1.<chip>.guide, drcu.log).
# Plain bash: no loops, no background jobs, no self-call; every missing input stops the run.
set -u

: "${CHIP:?set CHIP, e.g. ispd18_test5_metal5}"
: "${PYTHON:?set PYTHON to the python3 of the DeepDGR environment}"
: "${BENCH_DIR:?set BENCH_DIR to the folder that holds <chip>/<chip>.input.lef/.def}"
: "${ISPD24_EVALUATOR:?set ISPD24_EVALUATOR to the official ISPD 2024 evaluator binary}"
[ -d "$BENCH_DIR" ] || { echo "b1: BENCH_DIR=$BENCH_DIR is not a folder"; exit 1; }
BENCH_DIR=$(cd "$BENCH_DIR" && pwd)
ROOT=$(cd "${DEEPDGR_ROOT:-$PWD}" && pwd)
OUT=$(mkdir -p "${ISPD1819_OUT:-$ROOT/experiments/ispd1819}" && cd "${ISPD1819_OUT:-$ROOT/experiments/ispd1819}" && pwd)
STAGE=${STAGE:-all}
BUDGET=${BUDGET:-3600}
PBUDGET=${PBUDGET:-1800}
E=$OUT/$CHIP
M=$E/model
A=$E/B1
N=B1.$CHIP
B=$BENCH_DIR/$CHIP
ADM="--adm_rule cap --adm_lo 0.2 --adm_hi 1.0 --adm_p_lo 1.999 --adm_p_hi 2.0 --adm_win 1 --adm_layers 1"
DRA="--dr_margin 0.2 --dr_wm 100"

[ -f "$ROOT/ispd1819_rrr_adm.py" ] || { echo "b1: run from the repo root or set DEEPDGR_ROOT"; exit 1; }
[ -d "$M" ] || { echo "b1: no model $M (run slurm/ispd1819_prep.sh for $CHIP first)"; exit 1; }
[ -x "$ISPD24_EVALUATOR" ] || { echo "b1: ISPD24_EVALUATOR=$ISPD24_EVALUATOR is not executable"; exit 1; }
[ -s "$B/$CHIP.cugr2_baseline.guide" ] || { echo "b1: no CUGR2 guide $B/$CHIP.cugr2_baseline.guide (pin patches)"; exit 1; }
command -v "$PYTHON" > /dev/null || { echo "b1: PYTHON=$PYTHON is not executable"; exit 1; }
mkdir -p "$A" || exit 1
export ISPD1819_RRR_BUILD=${ISPD1819_RRR_BUILD:-$OUT/.rrr_build}
RA="$PYTHON $ROOT/ispd1819_rrr_adm.py"

if [ ! -s "$A/final.route" ]; then
  BJ=$($RA pick "$E/arms/native.json" "$E/arms/dgr.json" "$E/arms/gnn_dgr.json")
  [ -n "$BJ" ] || { echo "b1: no scored arm in $E/arms (native/dgr/gnn_dgr .json)"; exit 1; }
  BASE=${BJ%.json}.route
  [ -s "$BASE" ] || { echo "b1: missing base route $BASE"; exit 1; }
  echo "b1 1/4: base $BASE, CUGR2 pin stacks restored"
  $RA pinrule --model "$M" --route "$BASE" --out "$A/s0.route" --json "$A/s0.pinrule.json" > "$A/s0.pinrule.log" 2>&1 \
    || { echo "b1: pinrule failed (log $A/s0.pinrule.log)"; exit 1; }
  echo "b1 2/4: margin map ($ADM)"
  $RA admmap --model "$M" --route "$A/s0.route" --out "$A/adm.npz" --json "$A/adm.json" $ADM > "$A/admmap.log" 2>&1 \
    || { echo "b1: admmap failed (log $A/admmap.log)"; exit 1; }
  $RA drscore --model "$M" --route "$A/s0.route" $DRA --adm_map "$A/adm.npz" --evaluator "$ISPD24_EVALUATOR" \
    --json "$A/s0.json" > "$A/s0.score.log" 2>&1 || { echo "b1: drscore s0 failed (log $A/s0.score.log)"; exit 1; }
  echo "b1 3/4: DR-aware rip-up and reroute (budget $BUDGET s, polish $PBUDGET s)"
  $RA rrr --model "$M" --route "$A/s0.route" --out "$A/s1.route" --pin_rule cugr2 --dr $DRA --adm_map "$A/adm.npz" \
    --budget "$BUDGET" --polish all --polish_budget "$PBUDGET" --json "$A/s1.rrr.json" > "$A/s1.log" 2>&1 \
    || echo "b1: rrr failed (log $A/s1.log); keeping the base route"
  CUR=s0
  if [ -s "$A/s1.route" ]; then
    $RA drscore --model "$M" --route "$A/s1.route" $DRA --adm_map "$A/adm.npz" --evaluator "$ISPD24_EVALUATOR" \
      --json "$A/s1.json" > "$A/s1.score.log" 2>&1 || echo "b1: drscore s1 failed (log $A/s1.score.log)"
    KEEP=$("$PYTHON" -c '
import json, sys
try:
    a, b = (json.load(open(f)) for f in sys.argv[1:3])
except Exception:
    print(0); raise SystemExit
bad = lambda d: d.get("open_nets", 1) + d.get("missing_multipin_nets", 0)
print(1 if bad(b) <= bad(a) and b["score_proxy"] < a["score_proxy"] else 0)' "$A/s0.json" "$A/s1.json")
    [ "$KEEP" = 1 ] && CUR=s1
  fi
  cp "$A/$CUR.json" "$A/final.json" || exit 1
  cp "$A/$CUR.route" "$A/final.route" || exit 1
  echo "{\"base\": \"$BASE\", \"pin_rule\": \"cugr2\", \"adm\": \"$ADM\", \"final_step\": \"$CUR\"}" > "$A/choice.json"
  "$PYTHON" -c 'import json, sys; d = json.load(open(sys.argv[1])); print("  final", sys.argv[2], {k: d.get(k) for k in ("score_proxy", "score_dgr", "overflow", "vias", "wirelength", "open_nets")})' "$A/final.json" "$CUR"
fi
[ "$STAGE" = gr ] && exit 0

if [ ! -s "$A/$N.guide" ]; then
  echo "b1 4/4: widened guide -> $A/$N.guide"
  "$PYTHON" "$ROOT/route2guide_patch.py" --base_script "$ROOT/ispd1819_to_igr.py" --model "$M" --route "$A/final.route" \
    --out "$A/$N.guide" --pin_patches_from "$B/$CHIP.cugr2_baseline.guide" --neighbor_threshold 0.7 --stack_padding 1 \
    --max_added_area 256 --json "$A/guide.json" > "$A/guide.log" 2>&1 \
    || { echo "b1: guide failed (log $A/guide.log)"; exit 1; }
fi
[ "$STAGE" = guide ] && exit 0

if [ -n "${DRCU_BIN:-}" ]; then
  : "${CUGR2_DIR:?set CUGR2_DIR (its run/ holds the FLUTE tables POWV9.dat / POST9.dat) for the Dr.CU step}"
  [ -d "$CUGR2_DIR" ] || { echo "b1: CUGR2_DIR=$CUGR2_DIR is not a folder"; exit 1; }
  CUGR2_DIR=$(cd "$CUGR2_DIR" && pwd)
  [ -x "$DRCU_BIN" ] || { echo "b1: DRCU_BIN=$DRCU_BIN is not executable"; exit 1; }
  grep -q "total score" "$A/drcu.log" 2> /dev/null && { echo "b1: Dr.CU already done: $(grep -h 'total score' "$A/drcu.log" | tail -1)"; exit 0; }
  echo "b1 5: Dr.CU 2.0 (${THREADS:-8} threads)"
  cd "$A" || exit 1
  ln -sf "$CUGR2_DIR/run/POWV9.dat" POWV9.dat || exit 1
  ln -sf "$CUGR2_DIR/run/POST9.dat" POST9.dat || exit 1
  ulimit -s 1048576 2> /dev/null || echo "  could not raise the stack limit (Dr.CU may crash with 8 MB)"
  "$DRCU_BIN" -lef "$B/$CHIP.input.lef" -def "$B/$CHIP.input.def" -guide "$A/$N.guide" -threads "${THREADS:-8}" \
    -tat 2000000000 -output "$A/$CHIP.$N.solution.def" > "$A/drcu.log" 2>&1 || echo "b1: Dr.CU exit code $?"
  grep -h "total score" "$A/drcu.log" | tail -1
  "$PYTHON" "$ROOT/drcu_terms.py" "$N=$A/drcu.log" | cut -f1-7
fi
echo "b1: done ($CHIP)"
