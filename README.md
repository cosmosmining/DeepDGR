# DeepDGR: learned warm starts and detailed-routing flows for differentiable global routing (ISPD 2018/2019)

DGR (NVlabs, "Differentiable Global Router", DAC 2024, https://github.com/NVlabs/Differentiable-Global-Router)
routes by gradient descent: every 2-pin subnet gets a probability distribution over candidate routing patterns,
the distributions are optimised against a differentiable cost (overflow + vias + wirelength), and the chosen
patterns are handed to the CUGR2 router as a guide (`-dgr`). This repository contains:

1. **the original DGR code** (Apache-2.0; four files carry modification notices, see "Licence");
2. **DeepDGR**: a heterogeneous GNN that predicts DGR's starting logits (a warm start), trained either against
   DGR's converged distributions (supervised) or end to end through the DGR objective (teacher-free), and
   **FastDGR**, an exact, faster re-implementation of the DGR optimisation with best-of-K rounding and discrete
   refinement;
3. **two later ISPD 2018/2019 flows judged after detailed routing with Dr.CU 2.0**: the "new flow" (CUGR2's routing
   model -> InstantGR -> negotiated rip-up and reroute -> GR-only layer assignment -> guides) with a DR-aware variant,
   and **B1**, one capacity-margin rule for all six designs (a pin-aware margin on Metal2, a widened guide).

Everything runs from the repo root; the modules import each other as plain top-level modules, as upstream.

## Results

Numbers below are copied from the result files of the research tree; the file is named next to each number.
`RESULTS/*.csv` are shipped here as well (`python3 verify_numbers.py` re-derives the warm-start numbers from them).
Lower is better everywhere. WL = CUGR2 wirelength, vias = CUGR2 via count, OF = CUGR2 wire overflow.

### GNN warm start + FastDGR, routed by CUGR2 (six ISPD 2018/2019 metal5 designs)

| design | native CUGR2 WL / vias / OF | DGR (2000 it) WL / vias / OF | warm start + FastDGR WL / vias / OF | WL, vias vs native |
|---|---|---|---|---|
| ispd18_test5 | 26,569,635 / 856,342 / 5 | 26,432,520 / 863,898 / 7 | 26,287,785 / 801,320 / 0 | -1.06 %, -6.43 % |
| ispd18_test8 | 61,307,179 / 2,122,848 / 0 | 61,187,719 / 2,138,206 / 0 | 60,435,124 / 1,951,017 / 0 | -1.42 %, -8.09 % |
| ispd18_test10 | 72,767,011 / 2,244,966 / 0 | 72,206,925 / 2,258,945 / 1 | 70,194,991 / 2,087,150 / 0 | -3.53 %, -7.03 % |
| ispd19_test7 | 104,651,440 / 3,813,121 / 0 | 104,553,115 / 3,826,077 / 0 | 103,968,670 / 3,700,939 / 0 | -0.65 %, -2.94 % |
| ispd19_test8 | 176,905,274 / 6,124,546 / 18 | 176,404,419 / 6,154,072 / 19 | 175,699,924 / 6,039,811 / 10 | -0.68 %, -1.38 % |
| ispd19_test9 | 262,160,756 / 10,187,117 / 30 | 261,647,831 / 10,243,129 / 37 | 261,336,992 / 9,676,653 / 28 | -0.31 %, -5.01 % |

Sources: native and DGR columns `RESULTS/all6_beats_native_and_dgr.csv`; warm-start column and the two percentages
`RESULTS/final_best.csv` (its `source` column: `all6_600it` = the six-design GNN + FastDGR 600 iterations, `ensemble`
= `optimize_final.py`). **Read with this caveat:** the native and DGR columns are CUGR2 at its base point
(`-wsa 500 -via_cost 20 -sort 1`); the warm-start column uses per-design CUGR2 knobs (`RESULTS/ISPD1819_NEWFLOW.md`,
section 1). When every method takes its best of the same set of CUGR2 knob settings (`RESULTS/fair_comparison.csv`),
DGR's own guide has the lowest WL + 4 x vias on 5 of the 6 designs, and an end-to-end-trained GNN warm-start arm
(`synth`, guides `CUgr_<bench>_SYNTHX.txt`) on ispd19_test8. The robust gains are speed and the warm start itself:

* whole flow (load + GNN + optimise + refine + route) 84.1 s to 419.9 s per design, against 351.2 s to 2030.9 s for
  the DGR flow (2000 iterations + route): 2.8x to 4.8x faster (`RESULTS/flow_runtime.csv`);
* optimisation alone: DGR 2000 iterations 342.8 s to 1932.9 s, FastDGR 3.52 s to 10.92 s (`RESULTS/summary_runtime.csv`);
* the warm start after 5 iterations is below the cold start after 250 iterations: 98,443.9 vs 102,599.2 overflow
  units on ispd18_test5 (`RESULTS/overflow_curve_18_t5.csv`), 377,285.1 vs 418,621.5 on ispd19_test8
  (`RESULTS/overflow_curve_19_t8.csv`).

### ISPD 2018/2019 new flow: global-routing score, then detailed routing

DGR score = 500 x OF + 4 x vias + 0.5 x WL on CUGR2's model, with CUGR2's pin stacks restored ("pin rule"), from
`RESULTS/ISPD1819_NEWFLOW.md`, section 5:

| design | DGR (stored guide, re-scored) | new flow + rip-up and reroute | change | OF |
|---|---|---|---|---|
| ispd18_test5 | 16,675,224.0 | 16,088,741.0 | -3.52 % | 0 |
| ispd18_test8 | 39,146,143.5 | 37,533,447.5 | -4.12 % | 0 |
| ispd18_test10 | 45,139,338.5 | 40,131,235.0 | -11.09 % | 3 |
| ispd19_test7 | 67,579,537.5 | 65,942,043.0 | -2.42 % | 0 |
| ispd19_test8 | 112,827,253.5 | 108,381,728.5 | -3.94 % | 0 |
| ispd19_test9 | 171,813,719.5 | 167,095,961.0 | -2.75 % | 28 |

The global-routing gain does not survive detailed routing. Dr.CU 2.0 total score (0.5 WL + 2 vias + 500 shorts +
500 spacing, Dr.CU's own estimate), `RESULTS/ISPD1819_NEWFLOW.md`, section 6:

| design | native CUGR2 | DGR | GNN + DGR (CROSS64_3) | new flow + rip-up and reroute |
|---|---|---|---|---|
| ispd18_test5 | 15,996,800 | 15,963,000 | 15,954,900 | 17,484,300 |
| ispd18_test8 | 37,253,300 | 37,227,900 | 37,184,900 | 40,330,800 |
| ispd18_test10 | 49,664,200 | 58,910,400 | 62,678,200 | 468,603,000 |
| ispd19_test7 | 69,017,400 | 69,399,400 | 69,149,000 | 363,287,000 |
| ispd19_test8 | 110,866,000 | 111,014,000 | 111,050,000 | 399,313,000 |
| ispd19_test9 | 171,875,000 | 172,314,000 | 172,451,000 | 763,644,000 |

The GR-only objective packs wires and vias to capacity; the excess after detailed routing is shorts and spacing
violations (same file, section 6). The DR-aware variant (CUGR2 via demand and a spare-capacity margin in the
rip-up-and-reroute cost, `ispd1819_rrr.py --dr`, `ispd1819_gropt_dr.py`) recovers the ISPD 2018 designs, while the
ISPD 2019 designs stay +1.0 % to +6.5 % (`RESULTS/REPORT_VERIFY_2026-11-09.md`, item 13). B1 (below) is the
follow-up rule for all six designs; its Dr.CU results are not in the result files this README quotes from, so none
are given here.

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate          # Python 3.10 to 3.12
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install torch-scatter torch-geometric -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
pip install -r requirements.txt
```

* `torch-scatter` must match your torch and CUDA build (PyG wheel index). The reported numbers used torch 2.5.1.
* **torch >= 2.6:** `torch.load` refuses the benchmark `.pt` files (pickled `data.Net` objects) under its new
  `weights_only` default. Set `export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (the tests and `scripts/smoke.sh` do), or
  use torch 2.5. The `.pt` files are written by your own `data_process_CUGR2.py` run.
* **Optional and required packages.** `torch_scatter` is required by `model.py`, `util.py`, `main_stochastic.py` and
  `deepdgr_e2e.py` (and so by everything that imports them); without it they raise an `ImportError` that says so
  (`fastdgr_core.py` has a pure-torch fallback and runs without it). `seaborn` is optional: it is imported only inside
  the plotting helper of `util.py` and in `make_pareto.py` / `plot_scatter12_pro.py`. Every script keeps its work under
  `if __name__ == "__main__":`, so importing a module never runs it.
* `main_stochastic.py --iter` must be at least 10 (the schedule and progress interval use `iter // 10`; smaller values
  are refused with a clear error instead of dividing by zero).
* External tools (CUGR2 fork + patch, Dr.CU 2.0, InstantGR, ISPD 2024 evaluator, FLUTE tables): `EXTERNALS.md`.
  Build CUGR2 with `CUGR2_DIR=$HOME/cu-gr-2 bash scripts/setup_cugr2.sh`, then `ln -s "$HOME/cu-gr-2" cu-gr-2`
  (the warm-start scripts expect it at `cu-gr-2/` in the repo root).
* A GPU is needed for real-size DGR optimisation and GNN training; data generation, routing and plotting use the CPU.
* `bash scripts/verify.sh` (no benchmarks, no GPU) checks the imports, byte-compiles everything, re-derives the
  warm-start numbers from `RESULTS/*.csv` and redraws the figures into `RESULTS/figs/`.

## Data layout and environment variables

* Benchmarks: `$BENCH_DIR/<bench>/<bench>.input.lef|def`, default `cu-gr-2/benchmark/test` (`docs/BENCHMARKS.md`).
* Preprocessed designs: `cu-gr-2/run/<bench>.pt` (written by `data_process_CUGR2.py`) or `<bench>.pt` in the repo root.
* Generated (git-ignored): `tmp/` (candidate-pool caches), `CUGR2_guide/` (DGR guides), `step1.csv` (one row of
  settings and metrics per DGR run), `experiments/` (run outputs), `RESULTS/figs/`.
* Variables: `CUGR2_DIR`, `BENCH_DIR`, `PYTHON`, `DRCU_BIN`, `INSTANTGR_DIR`, `ISPD24_EVALUATOR`, `DEEPDGR_ROOT`,
  `DEEPDGR_DATA`, `COMPACT_DIR`, `ISPD1819_RRR_BUILD` (meanings and defaults: `EXTERNALS.md`).

## The pipeline: CUGR2 -> .pt -> DGR -> guide -> CUGR2

1. `data_process_CUGR2.py <cugr2_dir> <benchmark_parent_dir>` (absolute paths) runs CUGR2 once per design, parses
   the model files it dumps (`layout.txt`, `capacity3D.txt`, `tree.txt`, `edge_length.txt`) and saves
   `<bench>.pt`: nets (`data.Net`, `data.Pin`), 2-D and 3-D capacities, FLUTE Steiner trees, layer data.
2. `main_stochastic.py --data_path <bench>.pt` builds the candidate pool of each 2-pin subnet (`util.py`; cached in
   `./tmp/`), subtracts pin and local-net demand from the capacity, and runs `--iter` (default 2000, at least 10)
   RMSprop steps (`--lr 0.8`) on `model.Net.p`, the logits over candidates. `forward()` applies a Gumbel softmax per
   subnet (`scatter_softmax` over `p_full_index`); the loss is `model.objective_function` = overflow cost + 0.5 x
   wirelength cost + 4 x via cost. It writes the guide `CUGR2_guide/CUgr_<bench>_<output_name>.txt` and a row of
   `step1.csv`.
   * `--save_target <file>.npz` saves the converged distribution (`probabilities`) as the supervised GNN's teacher.
   * `--warmstart_file <file>.npz` starts from GNN logits (`logits` or `probabilities`, centred per subnet, clamped
     to [-5, 5]); a file whose length differs from the candidate count is skipped with a warning.
   * `--read_new_tree True` rebuilds the `./tmp/` caches; without it a stale pool is loaded after a design changes.
3. CUGR2 routes with the guide: `route ... -via_cost 20 -sort 1 -dgr CUGR2_guide/CUgr_<bench>_<name>.txt`.

`scripts/smoke.sh` runs steps 1 to 3 (and optionally Dr.CU) on one design with checks; `DGR.sh` / `experiments.sh`
are the upstream drivers. FastDGR (`dgr_fast.py`) reads the same `.pt` and `./tmp/` caches and writes the same guide
format; `--verify` checks its objective against `model.objective_function` before it optimises.

## The GNN (DeepDGR_GNN)

* Graph: node types `grid` (one per G-cell) and `candidate` (one per routing candidate), 4 features each. Teacher-free
  path (`e2e_stream.derive_graph_from_full`): grid = horizontal and vertical capacity, horizontal and vertical pin
  demand; candidate = wirelength, via count, subnet width, rank in subnet (each column z-scored). Supervised path
  (`deepdgr_graph_from_dgr.py`, compact graphs): grid = normalised x, y, horizontal and vertical capacity;
  candidate = normalised wirelength and turning points, subnet size / 10, single-candidate flag.
* Edge types: `connects` (grid-grid, 4-neighbour lattice), `passes_through` (candidate -> the G-cells it uses),
  `influences` (G-cell -> candidate) and `competes` (candidates of the same subnet).
* Network: per-type input projection, 3 x `HeteroConv` of `SAGEConv` (hidden 64, sum aggregation, ReLU), linear head
  -> one logit per candidate (99,777 parameters). Defined identically in `deepdgr_e2e.py`, `train_distributed.py`
  and `deepdgr_gnn_multi.py` (as `HeteroGNN`); keep them in sync or checkpoints stop loading (`tests/test_gnn.py`
  loads the shipped checkpoint into all three).
* Training: supervised (`train_distributed.py`, per-subnet KL to the DGR teacher, on compact graphs from
  `generate_compact_graphs.py`), or teacher-free end to end (`deepdgr_e2e.py` replaces `model.Net.forward` by the
  GNN so the DGR objective trains the GNN; `e2e_stream.py`, `train_all6_robust.py` do this on FastDGR problems).
* Shipped model: `gnn_all6_robust.pth` (417,928 bytes, state dict of `DeepDGR_GNN(grid_in=4, cand_in=4, hidden=64,
  num_layers=3)`), trained teacher-free on the six designs with grid coarsening (`train_all6_robust.py`; teacher-free
  path features). Loaded by `test_gnn_all6.py --load_gnn`, `train_all6_robust.py --test_only` (path from
  `--save_gnn`, default this file) and `e2e_stream.py --load_gnn`.

## ISPD 2018/2019 detailed-routing flows

* **New flow** (`docs/REPRODUCE.md`, section H; SLURM chain in `slurm/ispd1819_*.sh`):
  `ispd1819_to_igr.py` turns CUGR2's model into ISPD 2024 `.cap/.net`, computes CUGR2-exact metrics and converts
  between guides and G-cell routes; InstantGR routes on the GPU; `ispd1819_rrr.py` removes overflow by negotiated
  rip-up and reroute (multi-pin A* in C, compiled on first use) plus an exact keep-if-better pass;
  `ispd1819_gropt.py` assigns layers by gradient descent (GR score only); guides go to Dr.CU 2.0;
  `ispd1819_summary.py` builds the tables. DR-aware variant: `ispd1819_rrr.py --dr`, `ispd1819_gropt_dr.py`.
* **B1** (`scripts/b1_flow.sh`, one design per call, the same settings on every design): base = the best stored
  CUGR2-family route; margin 0.2 everywhere, and on Metal2 edges whose two G-cells hold at least 2 pins on average
  the spare-capacity hinge starts at min(0.8 x capacity, the first route's own demand) (`ispd1819_rrr_adm.py admmap
  --adm_rule cap`); DR-aware rip-up and reroute with that map, kept only if the DR proxy drops and no net opens;
  guide widened by `route2guide_patch.py` (neighbour threshold 0.7, stack padding 1, at most 256 added cells per
  net); Dr.CU 2.0. `drcu_terms.py` splits Dr.CU's score into its terms and per-layer violations.

## Reproducing each result

| result | commands (`docs/REPRODUCE.md`) |
|---|---|
| warm-start table, ensemble finishing | section B: `test_gnn_all6.py`, `optimize_final.py`; retrain with `train_all6_robust.py` |
| runtime, overflow curves, 12-setting sweep, Pareto plots, heat maps | sections B and F: `make_figset.py`, `overflow_curve.py`, `route_scatter12.py`, `plot_scatter12_pro.py`, `make_pareto.py`, `compare_heatmaps.py` |
| supervised and leave-one-out (CROSS64_3) warm starts | section C: `generate_compact_graphs.py`, `train_distributed.py`, `run_step1_cross_e2e_64_3.py`, `evaluate_pipeline.py` |
| teacher-free training, data scaling | sections D and F: `deepdgr_e2e.py`, `e2e_stream.py`, `compare_e2e_vs_supervised.py`, `scaling_diverse.py`, `train_cached.py` |
| synthetic training data | section G: `gen_synth_batch.py`, `gen_synth_ispd.py`, `generate_scratch_benchmarks.py`, `generate_synthetic_v2.py` |
| new flow GR and Dr.CU tables | section H: `slurm/ispd1819_submit.sh`, `slurm/ispd1819_rrr_submit.sh`, `slurm/ispd1819_rrr_dr_submit.sh` |
| B1 | section I: `scripts/b1_flow.sh` |

## Tests

```bash
python3 tests/run_tests.py                    # every tests/test_*.py in its own process (about 20 s on a laptop CPU)
python3 tests/run_tests.py tests/test_gnn.py  # one file
bash scripts/smoke.sh                         # on a machine with CUGR2 and the benchmarks (see the script header)
```

No pytest, GPU, benchmark or external tool is needed: the tests build toy designs with
`generate_scratch_benchmarks.build_results` (the `.pt` format of step 1) and run the real code paths on them:
imports of every module; `model.Net` + `model.objective_function` steps and `main_stochastic.py` end to end
(guide, `step1.csv`, `--save_target`); `--warmstart_file`; FastDGR through its CLI with `--verify --audit`;
guide-writer parity with `util.write_CUGR_input`; a GNN forward/backward pass and the teacher-free gradient; the
shipped checkpoint in all three class copies; supervised KL training on a compact graph and its warm-start export;
`test_fastdgr.py`, `test_ispd24_adapter.py`, `verify_numbers.py`; the self-tests of `ispd1819_to_igr.py`,
`ispd1819_gropt.py`, `ispd1819_gropt_dr.py`, `ispd1819_rrr.py`, `ispd1819_rrr_adm.py` and helpers; the B1 guide
patcher and the Dr.CU log parsers. The test helpers put `tests/shims/` on the path **only for packages that are
missing**: a stand-in for `torch_scatter` written with torch's own scatter ops, and an empty `seaborn` (imported by
`util.py` for plotting only). The repository code never uses the shims. A test whose optional package (torch, torch_scatter,
seaborn) is absent is reported as skipped, not failed. Per-module status on the test machine:
`tests/MODULE_STATUS.tsv`.

## File map

| area | files |
|---|---|
| original DGR (NVlabs) | `data.py`, `util.py`, `model.py`, `data_process_CUGR2.py`, `main_stochastic.py`, `test.py` (Ray Tune), `DGR.sh`, `CUGR2.sh`, `experiments.sh`, `ray.sh` |
| FastDGR | `dgr_fast.py`, `fastdgr_core.py`, `discrete_refine.py`, `guide_writer.py`, `imf_pareto.py` (weight grid), `test_fastdgr.py` |
| GNN, teacher-free | `deepdgr_e2e.py`, `e2e_stream.py`, `train_all6_robust.py`, `train_scalable.py`, `train_cached.py`, `compare_e2e_vs_supervised.py`, `gnn_all6_robust.pth` |
| GNN, supervised | `train_distributed.py`, `deepdgr_gnn_multi.py`, `deepdgr_graph_from_dgr.py`, `generate_compact_graphs.py`, `evaluate_pipeline.py` (+ `deepdgr_gnn_optimized.py`, its network copy), `step1_utils.py`, `run_step1_cross_e2e_64_3.py`, `visualize_heatmap_v3.py` |
| synthetic data | `gen_synth_batch.py`, `gen_synth_ispd.py`, `generate_scratch_benchmarks.py`, `generate_e2e_graphs.py`, `generate_synthetic_v2.py`, `imf_core.py`, `imf_field.py` |
| routing, evaluation | `tune_cugr2.py`, `iso_compare.py`, `test_gnn_all6.py`, `optimize_final.py`, `warmstart_converge.py`, `overflow_curve.py`, `route_scatter12.py`, `compare_heatmaps.py`, `scaling_diverse.py`, `verify_numbers.py` |
| figures | `congestion_viz.py`, `render_overflow_maps.py`, `plot_scatter12_pro.py`, `make_figset.py`, `make_color_plots.py`, `make_pareto.py` |
| ISPD 2024 adapter | `ispd24_adapter.py`, `test_ispd24_adapter.py` |
| ISPD 2018/2019 new flow | `ispd1819_to_igr.py`, `ispd1819_rrr.py`, `ispd1819_gropt.py`, `ispd1819_gropt_dr.py`, `ispd1819_summary.py`; helpers `route_export.py`, `ispd25_adapter.py`, `tree_topology.py`, `timing_weights.py`, `congestion_breakdown.py` (also part of the ISPD 2025 work; only the parts named in the new flow are used here) |
| B1 | `ispd1819_rrr_adm.py`, `route2guide_patch.py`, `drcu_terms.py`, `scripts/b1_flow.sh` |
| drivers | `scripts/` (smoke, setup, B1, verify), `slurm/` (`slurm/README.md`) |
| data and docs | `RESULTS/*.csv` and `experiments/cugr2_tune/iso_clean.csv` (measured tables), `docs/`, `EXTERNALS.md`, `patches/` |
| tests | `tests/run_tests.py`, `tests/test_*.py`, `tests/_common.py`, `tests/shims/`, `tests/MODULE_STATUS.tsv` |

## Notes

* `RESULTS/ISPD1819_NEWFLOW.md` and `RESULTS/REPORT_VERIFY_2026-11-09.md`, named above as the source of several numbers, are run logs that are not part of this package. The CSV files in `RESULTS/` are.
* `main_stochastic.py --iter` must be at least 10 (the temperature schedule takes `iter % (iter // 10)`).
* `DGR.sh` is the upstream driver: it runs DGR on GPU 2 (`--device 2`) and needs `<cugr2>/GR_log/` (made by `CUGR2.sh`).
* `ispd1819_rrr*.py` compile their C core with `gcc`, `cc` or `clang` into `$ISPD1819_RRR_BUILD` on first use.
* `evaluate_pipeline.py` loads a checkpoint with `strict=False`; check its log for missing keys.
* Dr.CU 2.0 needs a large stack (`ulimit -s 1048576`); with the default 8 MB most runs crash
  (`RESULTS/ISPD1819_NEWFLOW.md`, section 6).

## Licence

* `LICENSE` is the upstream DGR licence file: Apache License 2.0, followed by the CUGR 2.0 licence (CU-SD) for the
  CUGR2-derived portions. The DGR files keep their NVIDIA copyright headers. Four upstream files are modified and say
  so at the top (Apache-2.0 section 4(b)): `main_stochastic.py` (tuned defaults, `--save_target`, `--warmstart_file`,
  no fixed paths), `experiments.sh` (six designs, paths from the environment), `util.py` and `test.py` (fixed
  absolute paths replaced by environment variables). `data.py`, `model.py`, `data_process_CUGR2.py`, `DGR.sh`,
  `CUGR2.sh` and `ray.sh` are unchanged.
* Everything else in this repository (the DeepDGR additions, the shipped checkpoint, the scripts, tests and docs) is
  released under the same Apache-2.0 terms.
* `patches/cu-gr-2_deepdgr.diff` contains CUGR 2.0 source lines (CU-SD licence, see `patches/README.md`).
* No OpenSTA-derived code is included. CUGR2, Dr.CU, InstantGR, the ISPD contest kits and the benchmarks are
  separate works under their own terms and are not redistributed here.
