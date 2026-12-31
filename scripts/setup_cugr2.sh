#!/bin/bash
# scripts/setup_cugr2.sh - fetch, patch and build the CUGR2 fork this pipeline calls (see EXTERNALS.md).
#   CUGR2_DIR=/path/to/cu-gr-2 bash scripts/setup_cugr2.sh        (run from the repo root, or set DEEPDGR_ROOT)
# 1. clone github.com/wadmes/cu-gr-2 into $CUGR2_DIR (skipped when it is already a git checkout);
# 2. check out the commit used for every reported number (f7ec42d);
# 3. apply patches/cu-gr-2_deepdgr.diff (cost weights as flags such as -wsa, overflow-edge dump, heatmap as
#    demand - capacity, dynamic link of route); skipped when it is already applied;
# 4. build route with CMake (the same as the fork's scripts/build.py, without its fixed compiler paths) and copy it
#    into $CUGR2_DIR/run together with the fork's helper scripts, its eval and its drcu (Dr.CU 2.0) binaries.
# Needs git, cmake, a C++ compiler and Boost (set BOOST_ROOT if CMake cannot find it). Not run in this repository's
# tests; the build follows the fork's own build script.
set -euo pipefail
: "${CUGR2_DIR:?set CUGR2_DIR to the folder for the cu-gr-2 checkout}"
ROOT=${DEEPDGR_ROOT:-$PWD}
PIN=f7ec42df5c9f63d41c9899b91b03d5b2131d193c
PATCH=$ROOT/patches/cu-gr-2_deepdgr.diff
[ -s "$PATCH" ] || { echo "setup: no $PATCH (run from the repo root or set DEEPDGR_ROOT)"; exit 1; }
[ -d "$CUGR2_DIR/.git" ] || git clone https://github.com/wadmes/cu-gr-2.git "$CUGR2_DIR"
git -C "$CUGR2_DIR" checkout -q "$PIN"
if git -C "$CUGR2_DIR" apply --reverse --check "$PATCH" 2> /dev/null; then
  echo "setup: patch already applied"
else
  git -C "$CUGR2_DIR" apply "$PATCH"
fi
cmake -S "$CUGR2_DIR/src" -B "$CUGR2_DIR/build" -DCMAKE_BUILD_TYPE=Release ${BOOST_ROOT:+-DBOOST_ROOT=$BOOST_ROOT}
cmake --build "$CUGR2_DIR/build" -- -j"${JOBS:-8}"
mkdir -p "$CUGR2_DIR/run"
cp "$CUGR2_DIR/build/route" "$CUGR2_DIR/run/route"
cp "$CUGR2_DIR"/scripts/*.py "$CUGR2_DIR/run/" 2> /dev/null || true
[ -e "$CUGR2_DIR/eval" ] && cp -R "$CUGR2_DIR/eval" "$CUGR2_DIR/run/"
[ -e "$CUGR2_DIR/drcu" ] && cp "$CUGR2_DIR/drcu" "$CUGR2_DIR/run/drcu"
ls -la "$CUGR2_DIR/run/route" "$CUGR2_DIR/run/POWV9.dat" "$CUGR2_DIR/run/POST9.dat" 2> /dev/null \
  || echo "setup: check that run/route, run/POWV9.dat and run/POST9.dat exist (FLUTE tables ship with the fork)"
echo "setup: CUGR2 built at $CUGR2_DIR (commit $PIN + patches/cu-gr-2_deepdgr.diff)"
[ -e "$ROOT/cu-gr-2" ] || echo "setup: the warm-start scripts expect it at $ROOT/cu-gr-2: ln -s \"$CUGR2_DIR\" \"$ROOT/cu-gr-2\""
