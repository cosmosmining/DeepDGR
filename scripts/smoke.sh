#!/bin/bash
# scripts/smoke.sh - host smoke run of the DGR loop on ONE benchmark (default ispd18_test1):
#   1. native CUGR2 + model dump -> <bench>.pt       (data_process_CUGR2.py)
#   2. DGR, a few iterations      -> CUGR2 guide     (main_stochastic.py)
#   3. CUGR2 routes with the DGR patterns (-dgr)     (cu-gr-2/run/route)
#   4. optional: Dr.CU 2.0 detailed routing of the step-3 guide (only when DRCU_BIN is set)
#
# Run from the repo root (or set DEEPDGR_ROOT). Required environment:
#   CUGR2_DIR   built cu-gr-2 checkout (patched, see EXTERNALS.md): $CUGR2_DIR/run/route, run/POWV9.dat, run/POST9.dat
#   BENCH_DIR   folder holding <bench>/<bench>.input.lef and <bench>.input.def (only read)
#   PYTHON      python3 of an environment with requirements.txt installed
# Optional: BENCH (default ispd18_test1), ITERS (20, at least 10), DEVICE (GPU index, 0; CPU is used when no GPU is visible),
#   WORK_DIR (default $DEEPDGR_ROOT/smoke_work), STEP_TIMEOUT seconds per step (3600), INSTANTGR_DIR (only checked
#   and reported; InstantGR is used by the ISPD 2018/2019 new flow in slurm/, not by this smoke run),
#   DRCU_BIN (Dr.CU 2.0 binary, e.g. $CUGR2_DIR/run/drcu) and THREADS (8) for step 4.
# Writes only under WORK_DIR, except step 1: data_process_CUGR2.py runs the router inside $CUGR2_DIR/run and saves
# <bench>.pt there (upstream DGR behaviour).
# Plain bash: no loops, no background jobs, no self-call; every missing input stops the run.
# Host rules 16 Dec 2026: no set -u (the three required variables are tested right below, each with its own message); nothing is
# deleted: data_process_CUGR2.py renames an old <bench>.output2 aside instead of removing it (see its header).

[ -n "${CUGR2_DIR:-}" ] || { echo "smoke: CUGR2_DIR is not set (the built cu-gr-2 checkout)"; exit 2; }
[ -n "${BENCH_DIR:-}" ] || { echo "smoke: BENCH_DIR is not set (the folder that holds <bench>/<bench>.input.lef/.def)"; exit 2; }
[ -n "${PYTHON:-}" ] || { echo "smoke: PYTHON is not set (the python3 of the DeepDGR environment)"; exit 2; }
[ -d "$CUGR2_DIR" ] || { echo "smoke: CUGR2_DIR=$CUGR2_DIR is not a folder"; exit 1; }
[ -d "$BENCH_DIR" ] || { echo "smoke: BENCH_DIR=$BENCH_DIR is not a folder"; exit 1; }
# absolute paths: data_process_CUGR2.py changes directory before it uses them
CUGR2_DIR=$(cd "$CUGR2_DIR" && pwd)
BENCH_DIR=$(cd "$BENCH_DIR" && pwd)
ROOT=$(cd "${DEEPDGR_ROOT:-$PWD}" && pwd)
BENCH=${BENCH:-ispd18_test1}
ITERS=${ITERS:-20}
DEVICE=${DEVICE:-0}
TMO=${STEP_TIMEOUT:-3600}
W=${WORK_DIR:-$ROOT/smoke_work}
ROUTE=$CUGR2_DIR/run/route
LEF=$BENCH_DIR/$BENCH/$BENCH.input.lef
DEF=$BENCH_DIR/$BENCH/$BENCH.input.def

[ -f "$ROOT/main_stochastic.py" ] || { echo "smoke: run from the repo root or set DEEPDGR_ROOT (no main_stochastic.py in $ROOT)"; exit 1; }
[ -x "$ROUTE" ] || { echo "smoke: no executable $ROUTE (build cu-gr-2, see scripts/setup_cugr2.sh)"; exit 1; }
[ -s "$CUGR2_DIR/run/POWV9.dat" ] || { echo "smoke: no FLUTE table $CUGR2_DIR/run/POWV9.dat"; exit 1; }
[ -s "$CUGR2_DIR/run/POST9.dat" ] || { echo "smoke: no FLUTE table $CUGR2_DIR/run/POST9.dat"; exit 1; }
[ -s "$LEF" ] || { echo "smoke: no $LEF"; exit 1; }
[ -s "$DEF" ] || { echo "smoke: no $DEF"; exit 1; }
command -v "$PYTHON" > /dev/null || { echo "smoke: PYTHON=$PYTHON is not executable"; exit 1; }
command -v timeout > /dev/null || { echo "smoke: needs the coreutils timeout command"; exit 1; }
[ "$ITERS" -ge 10 ] 2> /dev/null || { echo "smoke: ITERS must be a number >= 10 (main_stochastic.py takes iter % (iter // 10))"; exit 1; }
"$PYTHON" -c "import torch, numpy, torch_scatter" || { echo "smoke: $PYTHON lacks torch / numpy / torch_scatter"; exit 1; }
if [ -n "${INSTANTGR_DIR:-}" ]; then
  [ -d "$INSTANTGR_DIR" ] || { echo "smoke: INSTANTGR_DIR=$INSTANTGR_DIR is not a folder"; exit 1; }
  echo "smoke: INSTANTGR_DIR set ($INSTANTGR_DIR); not used by this smoke run"
fi
if [ -n "${DRCU_BIN:-}" ]; then
  [ -x "$DRCU_BIN" ] || { echo "smoke: DRCU_BIN=$DRCU_BIN is not executable"; exit 1; }
fi

# The .pt of step 1 holds pickled python objects (data.Net); torch >= 2.6 needs this to load it.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
mkdir -p "$W/bench/$BENCH" "$W/logs" "$W/route_dgr" || exit 1
# copies, not links (host rules 16 Dec 2026): no write of the flow can reach the benchmark kit
cp -p "$LEF" "$W/bench/$BENCH/$BENCH.input.lef" || exit 1
cp -p "$DEF" "$W/bench/$BENCH/$BENCH.input.def" || exit 1
echo "smoke: $BENCH, $ITERS DGR iterations, work dir $W"

echo "smoke 1/3: native CUGR2 + dump -> $CUGR2_DIR/run/$BENCH.pt"
timeout "$TMO" "$PYTHON" "$ROOT/data_process_CUGR2.py" "$CUGR2_DIR" "$W/bench" > "$W/logs/1_dump.log" 2>&1 \
  || { echo "smoke: step 1 failed (log $W/logs/1_dump.log)"; tail -5 "$W/logs/1_dump.log"; exit 1; }
PT=$CUGR2_DIR/run/$BENCH.pt
[ -s "$PT" ] || { echo "smoke: step 1 wrote no $PT"; exit 1; }
[ -s "$W/bench/$BENCH/$BENCH.output2" ] && echo "  native CUGR2 guide: $W/bench/$BENCH/$BENCH.output2"

echo "smoke 2/3: DGR ($ITERS iterations) -> guide"
cd "$W" || exit 1
timeout "$TMO" "$PYTHON" "$ROOT/main_stochastic.py" --data_path "$PT" --output_name SMOKE --iter "$ITERS" \
  --device "$DEVICE" --select_threshold 0.9 > "$W/logs/2_dgr.log" 2>&1 \
  || { echo "smoke: step 2 failed (log $W/logs/2_dgr.log)"; tail -5 "$W/logs/2_dgr.log"; exit 1; }
G=$W/CUGR2_guide/CUgr_${BENCH}_SMOKE.txt
[ -s "$G" ] || { echo "smoke: step 2 wrote no guide $G"; exit 1; }
grep -E "best cost" "$W/logs/2_dgr.log" | tail -1

echo "smoke 3/3: CUGR2 with the DGR patterns (-dgr)"
cd "$W/route_dgr" || exit 1
ln -sf "$CUGR2_DIR/run/POWV9.dat" POWV9.dat || exit 1
ln -sf "$CUGR2_DIR/run/POST9.dat" POST9.dat || exit 1
timeout "$TMO" "$ROUTE" -via_cost 20 -lef "$LEF" -def "$DEF" -sort 1 -output "$W/$BENCH.SMOKE.guide" -dgr "$G" \
  > "$W/logs/3_cugr2_dgr.log" 2>&1 \
  || { echo "smoke: step 3 failed (log $W/logs/3_cugr2_dgr.log)"; tail -5 "$W/logs/3_cugr2_dgr.log"; exit 1; }
[ -s "$W/$BENCH.SMOKE.guide" ] || { echo "smoke: step 3 wrote no $W/$BENCH.SMOKE.guide"; exit 1; }
grep -i -E "wire length|via count|overflow" "$W/logs/3_cugr2_dgr.log" | tail -6

if [ -n "${DRCU_BIN:-}" ]; then
  echo "smoke 4: Dr.CU 2.0 on the DGR-guided CUGR2 guide (${THREADS:-8} threads)"
  mkdir -p "$W/drcu" || exit 1
  cd "$W/drcu" || exit 1
  ln -sf "$CUGR2_DIR/run/POWV9.dat" POWV9.dat || exit 1
  ln -sf "$CUGR2_DIR/run/POST9.dat" POST9.dat || exit 1
  ulimit -s 1048576 2> /dev/null || echo "  could not raise the stack limit (Dr.CU may crash with 8 MB)"
  timeout "$TMO" "$DRCU_BIN" -lef "$LEF" -def "$DEF" -guide "$W/$BENCH.SMOKE.guide" -threads "${THREADS:-8}" \
    -tat 2000000000 -output "$W/drcu/$BENCH.SMOKE.solution.def" > "$W/logs/4_drcu.log" 2>&1 \
    || { echo "smoke: step 4 failed (log $W/logs/4_drcu.log)"; tail -5 "$W/logs/4_drcu.log"; exit 1; }
  grep -h "total score" "$W/logs/4_drcu.log" | tail -1
  "$PYTHON" "$ROOT/drcu_terms.py" "$BENCH=$W/logs/4_drcu.log" | cut -f1-7
fi
echo "smoke: PASS ($BENCH)"
