# Reproduction commands

Run everything from the repo root, with the Python environment of `requirements.txt` active, CUGR2 built and
patched (`scripts/setup_cugr2.sh`), `cu-gr-2/` in the repo root pointing to it (`ln -s "$CUGR2_DIR" cu-gr-2`) and
the benchmarks in place (`docs/BENCHMARKS.md`). GPU indices are given with `--device 0`; the DGR scripts fall back to
the CPU when no GPU is visible, which is only practical for small designs. Every script has a docstring with its
own usage. The measured numbers behind sections B to F are in `RESULTS/*.csv`, so a run can be compared with them.
With torch >= 2.6 export `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` first (see README, "Install").

## 0. One-time preprocessing (per design)

```bash
python3 data_process_CUGR2.py "$PWD/cu-gr-2" "$PWD/cu-gr-2/benchmark/test"     # -> cu-gr-2/run/<bench>.pt
```

`./tmp/` caches the candidate pool of each design (`<bench>_candidate_pool.pt`, `<bench>_p_index.pt`); delete it, or
pass `--read_new_tree True` to `main_stochastic.py`, after you change a design or the candidate parameters.

## A. Original DGR (NVlabs, DAC'24)

```bash
python3 main_stochastic.py --data_path cu-gr-2/run/ispd18_test5_metal5.pt --output_name DGR --iter 2000 --device 0
#   -> CUGR2_guide/CUgr_ispd18_test5_metal5_DGR.txt, step1.csv
G=$PWD/CUGR2_guide/CUgr_ispd18_test5_metal5_DGR.txt          # absolute: cu-gr-2 may be a symlink
(cd cu-gr-2/run && ./route -via_cost 20 -sort 1 -lef <lef> -def <def> -output <out.guide> -dgr "$G")
```

`DGR.sh <bench> <benchmark_dir> <cugr2_dir> <repo_dir>` does both steps for one design (upstream script: it uses
`--device 2` and writes its log to `<cugr2_dir>/GR_log/`, which `CUGR2.sh` creates); `experiments.sh` runs it on the
six designs (set `DEEPDGR_ROOT`, `BENCH_DIR`, `CUGR2_DIR`). `scripts/smoke.sh` is the same loop with checks.
`--iter` must be at least 10.

## B. Warm-start GNN, deployed model (README table "GNN warm start")

```bash
# GNN warm start -> few-iteration FastDGR -> isolated CUGR2 route, per design
python3 test_gnn_all6.py --load_gnn gnn_all6_robust.pth --iter 50 --device 0          # -> RESULTS/all6_test.csv
# ensemble finishing: seeds x objective weightings, best kept (reads <bench>_ROBUST_ws.npz, see below)
python3 optimize_final.py --seeds 4 --iter 160 --rounding_k 32 --refine_passes 6 --refine_moves 12000 --device 0
#   -> RESULTS/final_optimized.csv ; reference: RESULTS/final_best.csv, RESULTS/all6_beats_native_and_dgr.csv
```

Retrain the GNN from scratch (teacher-free, on the six full-size designs) instead of using the shipped weights:

```bash
python3 train_all6_robust.py --steps 900 --max_grid 120000 --lr 1e-2 --amp False --save_gnn gnn_all6_robust.pth --device 0
# write the per-design warm starts <bench>_ROBUST_ws.npz that optimize_final.py reads (loads --save_gnn):
python3 train_all6_robust.py --test_only --save_gnn gnn_all6_robust.pth --device 0
```

## C. Supervised warm start (teacher targets -> compact graphs -> GNN)

```bash
# teacher: the converged DGR distribution as soft labels
python3 main_stochastic.py --data_path cu-gr-2/run/ispd18_test5_metal5.pt --output_name TEACH --iter 2000 \
    --save_target ispd18_test5_metal5_target.npz --device 0
# bounded pin-randomised variants of one design, each with its DGR teacher, as compact graphs (GPU for the teacher)
python3 generate_compact_graphs.py generate --template cu-gr-2/run/ispd18_test5_metal5.pt \
    --output_dir "$COMPACT_DIR/ispd18_test5_metal5" --n_variants 50 --dgr_iter 2000 --rand_mode translate --device 0
# train (single | cross = leave-one-out | multi), export the warm start, evaluate
sbatch slurm/submit_train.sh ispd18_test5_metal5 cross        # or: python3 train_distributed.py --help
python3 evaluate_pipeline.py eval --model <gnn.pth> --data_root "$COMPACT_DIR" --output_dir experiments/eval
# consume: DGR from the warm start
python3 main_stochastic.py --data_path cu-gr-2/run/ispd18_test5_metal5.pt --warmstart_file <warmstart.npz> \
    --output_name WS --iter 500 --device 0
```

A compact graph file holds `grid_x`, `candidate_x`, `edges` (the four edge types), `target` and `p_index`. The
leave-one-out "CROSS64_3" arm (GNN hidden 64 x 3 layers, supervised on the other designs, then end-to-end fine-tuned
through DGR, then a warm-started DGR run routed by CUGR2) is driven by
`python3 run_step1_cross_e2e_64_3.py --targets ispd18_test5_metal5 --seeds 1 --gnn_device cuda:0 --e2e_device cuda:0 --dgr_device 0`
(it calls `deepdgr_graph_from_dgr.py`, `deepdgr_gnn_multi.py`, `deepdgr_e2e.py` and `main_stochastic.py` through
`step1_utils.py`). `evaluate_pipeline.py` loads checkpoints with `strict=False` into its own copy of the network
(`deepdgr_gnn_optimized.py`); check its log for missing keys.

## D. Teacher-free end-to-end training

```bash
python3 deepdgr_e2e.py --data_path cu-gr-2/run/ispd18_test5_metal5.pt --graph_path ispd18_test5_metal5_graph.pt \
    --load_gnn <supervised.pth> --dgr_iter 5000 --lr 0.005 --save_gnn e2e_gnn.pth --export_warmstart e2e_ws.npz --device cuda:0
python3 e2e_stream.py --instances 'cu-gr-2/run/ispd1*_test*_metal5.pt' --steps 6000 --lr 1e-2 --device 0 \
    --hidden 64 --layers 3 --cache 3 --holdout 1 --save_gnn stream_gnn.pth
python3 compare_e2e_vs_supervised.py --instances '<pack_glob>' --steps 800 --lr 1e-2 --holdout 24 \
    --teacher_iters 2000 --device 0 --out_csv RESULTS/e2e_vs_sup.csv
```

`deepdgr_graph_from_dgr.py --data_path <bench>.pt --dgr_dir . --output <bench>_graph.pt` builds the graph file.

## E. FastDGR

```bash
python3 test_fastdgr.py                                     # CPU self-test, no data
python3 dgr_fast.py --data_path cu-gr-2/run/ispd18_test5_metal5.pt --warmstart_file <ws.npz> --iter 600 --verify --device 0
python3 dgr_fast.py --data_path ... --omega_grid 4 --iter 400   # dense (via, WL) weight sweep
```

`--verify` checks the fast objective against `model.objective_function` at iteration 0; `--audit` re-checks the
incremental bookkeeping of the discrete refinement.

## F. Figures, sweeps and the scaling study

```bash
python3 route_scatter12.py --workers 4                      # 3 methods x 12 CUGR2 settings x 6 designs -> RESULTS/scatter12.csv
python3 plot_scatter12_pro.py [--pareto]                    # -> RESULTS/figs/scatter12pro_*.png
python3 overflow_curve.py --bench ispd18_test5_metal5 --warmstart ispd18_test5_metal5_ROBUST_ws.npz \
    --budgets 5,15,30,60,120,250 --tol 0.02 --device 0     # -> RESULTS/overflow_curve_18_t5.csv
python3 make_figset.py ; python3 make_color_plots.py ; python3 make_pareto.py
python3 compare_heatmaps.py --workers 3 ; python3 render_overflow_maps.py
python3 scaling_diverse.py --packs '<synth_pack_glob>' --sizes 25,50,100,250,1000 --steps 600 --max_grid 120000 --device 0
python3 train_cached.py --packs '<congested_glob>' --sizes 50,200,800,3200 --steps 600 --holdout 24 --cache 64 --device -1
bash scripts/verify.sh                                      # no benchmarks, no GPU: imports, compile, numbers, figures
```

## G. Synthetic data (CPU)

```bash
python3 gen_synth_batch.py --run gen --out_root "$DEEPDGR_DATA" --n 1000 --workers 32 --util 0.7 --certify
python3 gen_synth_batch.py --run cong --out_root "$DEEPDGR_DATA" --n 1000 --workers 32 --util 0.95 --keep_uncertified
python3 gen_synth_ispd.py --per 100 --workers 12 --mode translate_jitter --window_frac 0.04 --run ispd --out_root "$DEEPDGR_DATA"
```

The SLURM versions are `slurm/submit_gen_big.sh`, `submit_gencong.sh`, `submit_gen_ispd.sh`; training on the packs:
`slurm/submit_train_fullsize.sh`, `submit_traincached.sh`; ensemble finishing: `slurm/submit_final.sh`.

## H. ISPD 2018/2019 new flow: InstantGR -> rip-up and reroute -> GR layer assignment -> Dr.CU 2.0

Needs `ISPD24_EVALUATOR`, `INSTANTGR_DIR` (GPU step) and, per design, CUGR2's own guide at the base point plus the
stored guides of the earlier arms in `$BENCH_DIR/<bench>/`:

| arm | guide file | how it is made |
|---|---|---|
| native | `<bench>.cugr2_baseline.guide` | `route -lef .. -def .. -wsa 500 -via_cost 20 -sort 1 -threads 1 -output <file>` in a folder with the FLUTE tables |
| DGR | `<bench>.S2_<18_test5>.guide` | section A with `--output_name S2_<18_test5>`, then CUGR2 `-dgr` with `-output <file>` |
| GNN + DGR | `<bench>.CROSS64_3_<18_test5>_s0_e2e.guide` | section C, CROSS64_3 runner |

Arms whose guide is missing are skipped. Submission (SLURM; fill in the account and partition placeholders of the batch headers first):

```bash
bash slurm/ispd1819_submit.sh            # model dump + old-arm scoring, InstantGR, GR rounds, Dr.CU, tables
bash slurm/ispd1819_rrr_submit.sh        # overflow-removal stage (negotiated rip-up and reroute + exact pass), Dr.CU
bash slurm/ispd1819_rrr_dr_submit.sh     # DR-aware variant: 2 arms x 3 margin settings, picks the setting on 18_t5/18_t8
python3 ispd1819_summary.py summary --root experiments/ispd1819 --results_dir RESULTS     # tables, any time
```

Self-tests (no data): `python3 ispd1819_to_igr.py --self_test`, `ispd1819_gropt.py --self_test`,
`ispd1819_gropt_dr.py --self_test`, `ispd1819_rrr.py --self_test`, `ispd1819_rrr_adm.py --self_test`.

## I. B1: one detailed-routing rule for all six designs

After section H's `slurm/ispd1819_prep.sh` for a design (model + scored arms in `experiments/ispd1819/<bench>/`):

```bash
CHIP=ispd19_test8_metal5 PYTHON=python3 BENCH_DIR=$PWD/cu-gr-2/benchmark/test ISPD24_EVALUATOR=<evaluator> \
CUGR2_DIR=$PWD/cu-gr-2 DRCU_BIN=$PWD/cu-gr-2/run/drcu THREADS=14 bash scripts/b1_flow.sh
```

The Dr.CU 2.0 total it prints (0.5 WL + 2 vias + 500 shorts + 500 spacing) is compared with CUGR2's own guide routed
by the same Dr.CU binary (`slurm/ispd1819_drcu.sh` with `ARM=native`). Dr.CU needs a large stack (the script sets
`ulimit -s 1048576`); the ISPD 2019 designs take hours and tens of GB of memory.
