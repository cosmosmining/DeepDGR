# External tools and data (not included)

The commits below are the ones the reported numbers were produced with.

| tool | used by | repository | commit | licence |
|---|---|---|---|---|
| CUGR2 fork with the `-dgr` guide input (global router `route`; ships the Dr.CU 2.0 binary `drcu` and the FLUTE tables `POWV9.dat` / `POST9.dat`) | every flow: dump of the routing model, native and DGR-guided routing | https://github.com/wadmes/cu-gr-2 | `f7ec42df5c9f63d41c9899b91b03d5b2131d193c`, plus `patches/cu-gr-2_deepdgr.diff` | CUGR 2.0 licence (CU-SD, BSD-style), reproduced at the end of `LICENSE` |
| Dr.CU 2.0 (detailed router, ICCAD'19) | detailed-routing evaluation (`slurm/ispd1819_drcu.sh`, `scripts/b1_flow.sh`, optional step 4 of `scripts/smoke.sh`) | binary `drcu` in the cu-gr-2 checkout (copied to `run/` by its build) | as in the checkout above | see the cu-gr-2 repository |
| InstantGR (GPU global router, ICCAD'24) | ISPD 2018/2019 new flow only (`slurm/ispd1819_igr_gpu.sh`) | https://github.com/cuhk-eda/InstantGR | `cfce09f` | see that repository |
| ISPD 2024 contest kit (official evaluator binary) | ISPD 2018/2019 new flow and B1 flow: connectivity check (open nets) of every route | https://github.com/liangrj2014/ISPD24_contest | `f3a8a0d` | see that repository |
| FLUTE lookup tables `POWV9.dat`, `POST9.dat` | CUGR2 and InstantGR read them from their working directory | shipped in `cu-gr-2/run/` (and `InstantGR/run/`) | as above | as above |
| ISPD 2018 / ISPD 2019 contest benchmarks (LEF/DEF; the six `*_metal5` designs and, for the smoke run, `ispd18_test1`) | everything that routes | ISPD contest pages (see `docs/BENCHMARKS.md`) | — | contest terms; not redistributed |

## Environment variables used by the scripts

| variable | meaning | default |
|---|---|---|
| `CUGR2_DIR` | built cu-gr-2 checkout (`run/route`, `run/drcu`, `run/POWV9.dat`, `run/POST9.dat`) | `cu-gr-2/` in the repo root (a symlink is fine) |
| `BENCH_DIR` | folder holding `<bench>/<bench>.input.lef` and `.input.def` (absolute path) | `cu-gr-2/benchmark/test` |
| `PYTHON` | python3 of the environment of `requirements.txt` | `python3` in the SLURM scripts; required by `scripts/*.sh` |
| `DRCU_BIN` | Dr.CU 2.0 binary | `$CUGR2_DIR/run/drcu` in `slurm/ispd1819_drcu.sh`; optional elsewhere |
| `INSTANTGR_DIR`, `INSTANTGR_BIN` | InstantGR checkout (its `run/` holds the FLUTE tables) and binary | `INSTANTGR_BIN=$INSTANTGR_DIR/run/InstantGR` |
| `ISPD24_EVALUATOR` | the official ISPD 2024 evaluator binary | required by the ISPD 2018/2019 SLURM scripts and `scripts/b1_flow.sh` |
| `DEEPDGR_ROOT` | this repository | the current directory |
| `DEEPDGR_DATA`, `COMPACT_DIR` | output folders of the synthetic-data and compact-graph generators | `./synthdata`; required by `slurm/submit_*` that use them |
| `ISPD1819_RRR_BUILD` | where `ispd1819_rrr*.py` compile their C core (needs `gcc`, `cc` or `clang`) | `experiments/ispd1819/.rrr_build` |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | lets torch >= 2.6 load the benchmark `.pt` files (they hold pickled `data.Net` objects); not needed with torch 2.5 | unset |

## The cu-gr-2 patch

`patches/cu-gr-2_deepdgr.diff` applies to commit `f7ec42d` (`git -C "$CUGR2_DIR" apply patches/cu-gr-2_deepdgr.diff`;
`scripts/setup_cugr2.sh` clones, checks out, patches and builds). With no new flag, CUGR2's behaviour is unchanged.

* `src/global.h`: the cost weights become command-line flags (`-wl -wsa -cls -mdr -tdc -vm -mls`), and
  `-overflow_mode 1` selects an overflow-priority preset (`weight_short_area` 1500, detour ratio 0.4, 30 detour
  candidates). All reported runs use the base point `-wsa 500 -via_cost 20 -sort 1`; `-wsa` needs this patch.
* `src/gr/GlobalRouter.cpp`: also writes every overflowing edge to `overflow_edges.txt` and logs `OVERFLOW_EDGE` lines.
* `src/gr/GridGraph.cpp`: the heatmap dump holds demand minus capacity instead of capacity, which is what the patched
  `scripts/visualize_heatmap.py` plots (`compare_heatmaps.py`, `step1_utils.generate_heatmap`).
* `src/CMakeLists.txt`: `route` is linked dynamically instead of statically.
* Not included: the fork's `scripts/build.py` sets fixed compiler and Boost paths of its authors' machine; build with
  your own compiler (CMake as in `scripts/setup_cugr2.sh`, or edit `build.py`).
