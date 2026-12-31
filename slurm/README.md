# SLURM drivers

Batch scripts for a SLURM cluster. Before the first use, replace the placeholders in the `#SBATCH` headers
(`-A <account>`, `-p <cpu-partition>` / `-p <gpu-partition>`), load your CUDA module where a script says so, and set
the environment variables of `EXTERNALS.md` (`PYTHON`, `DEEPDGR_ROOT`, `CUGR2_DIR`, `BENCH_DIR`, `ISPD24_EVALUATOR`,
`INSTANTGR_DIR`, `DEEPDGR_DATA`, `COMPACT_DIR` as the script needs). Submit from the repo root
(`sbatch slurm/<script>.sh ...`); the scripts `cd "$SLURM_SUBMIT_DIR"` or to `$DEEPDGR_ROOT`.
The plain commands in `docs/REPRODUCE.md` do the same work without SLURM.

| script | stage |
|---|---|
| `submit_compact_gen.sh <bench> [n] [mode]` | bounded pin-randomised variants + DGR teacher -> compact graphs (`generate_compact_graphs.py`) |
| `submit_train.sh <target> [single\|cross\|multi]` | supervised GNN on compact graphs, one GPU (`train_distributed.py`) |
| `submit_train_ddp.sh <target> [mode]` | the same with 4-GPU DDP (`torchrun`) |
| `submit_e2e.sh <target> [model.pth]` | evaluate a supervised model, then end-to-end fine-tuning through DGR (`deepdgr_e2e.py`) |
| `submit_e2estream.sh [glob] [steps]` | streaming end-to-end training + e2e-vs-supervised comparison |
| `submit_gen_big.sh`, `submit_gencong.sh <seed> <n>`, `submit_gen_ispd.sh` | synthetic data (CPU) |
| `submit_train_fullsize.sh`, `submit_traincached.sh` | warm-start GNN training on the six designs / on packs |
| `submit_final.sh` | ensemble finishing (`optimize_final.py`) |
| `ispd1819_submit.sh` | ISPD 2018/2019 new flow, whole chain: `ispd1819_prep.sh` (model dump, old arms), `ispd1819_igr_gpu.sh` (InstantGR), `ispd1819_gr.sh` (GR layer rounds, guides), `ispd1819_drcu.sh` (Dr.CU 2.0), `ispd1819_summary.sh` (tables) |
| `ispd1819_rrr_submit.sh` | overflow-removal stage `ispd1819_rrr.sh` (rip-up and reroute + GR layer rounds) and its Dr.CU runs |
| `ispd1819_rrr_dr_submit.sh` | DR-aware variant `ispd1819_rrr_dr.sh`, then `ispd1819_dr_pick.sh` picks the margin setting on the two small designs |

`scripts/b1_flow.sh` (B1 detailed-routing rule) is plain bash and runs without SLURM.
