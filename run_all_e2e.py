#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR E2E Pipeline -- Run ALL benchmarks

For each benchmark, runs:
  Step 0: (skip if graph already exists)
  Step 1: (skip if teacher already exists)
  Step 2: Supervised GNN training with deepdgr_gnn_aligned.py
  Step 3: E2E fine-tuning with deepdgr_e2e.py (loads supervised GNN as starting point)
  Step 4: DGR with E2E warm-start
  Step 5: (optional comparison) DGR with supervised-only warm-start

GNN config per benchmark:
  Small (ispd18_test5, test8, test10, ispd19_test7): hidden=32, layers=2
  Large (ispd19_test8, test9):                       hidden=16, layers=3
                                                     fallback: hidden=16, layers=2

Usage:
    cd /home/chiungct/Differentiable-Global-Router

    # foreground:
    python3 run_all_e2e.py

    # background, keep all output:
    nohup python3 -u run_all_e2e.py > run_all_e2e.log 2>&1 &
    echo "PID: $!"
    tail -f run_all_e2e.log
"""
import os
import sys
import glob
import time


DGR_DIR  = "/home/chiungct/Differentiable-Global-Router"
DATA_DIR = f"{DGR_DIR}/cu-gr-2/run"

# ── Per-benchmark size groups ─────────────────────────────────────────────────
SMALL_BENCHMARKS = [
    "ispd18_test5_metal5",
    "ispd18_test8_metal5",
    "ispd18_test10_metal5",
    "ispd19_test7_metal5",
]
LARGE_BENCHMARKS = [
    "ispd19_test8_metal5",
    "ispd19_test9_metal5",
]

# ── Shared hyperparameters ────────────────────────────────────────────────────
GNN_EPOCHS   = 5000
GNN_LR       = 0.003
GNN_DEVICE   = "cuda:4"

E2E_ITER     = 5000
E2E_LR       = 0.005
E2E_DEVICE   = "cuda:5"

# ── Benchmarks to skip (e.g. already done, or known broken) ──────────────────
SKIP = []

# ── If non-empty, run ONLY these benchmarks (overrides SKIP) ─────────────────
ONLY = [
    "ispd18_test5_metal5",
    "ispd18_test8_metal5",
    "ispd18_test10_metal5",
    "ispd19_test7_metal5",
    "ispd19_test8_metal5",
    "ispd19_test9_metal5",
]


def get_gnn_config(bname):
    """Return (hidden, layers) for this benchmark."""
    if bname in SMALL_BENCHMARKS:
        return 32, 2
    else:
        return 16, 3  # large; fallback to 16,2 handled in run_benchmark


def run(cmd, name):
    print(f"\n{'='*70}")
    print(f"[Pipeline] {name}")
    print(f"CMD: {cmd}")
    print(f"{'='*70}\n")
    sys.stdout.flush()
    t = time.time()
    ret = os.system(cmd)
    dur = time.time() - t
    if ret != 0:
        print(f"\n[Pipeline] FAILED: {name}  (exit code {ret})")
        sys.stdout.flush()
        return False, dur
    print(f"[Pipeline] {name} done ({dur:.1f}s)")
    sys.stdout.flush()
    return True, dur


def run_benchmark(bname, data_path):
    print(f"\n{'#'*70}")
    print(f"  BENCHMARK: {bname}")
    print(f"  Data: {data_path}")
    print(f"{'#'*70}")

    hidden, layers = get_gnn_config(bname)
    print(f"  GNN config: hidden={hidden} layers={layers}")
    sys.stdout.flush()

    graph_file     = f"{bname}_graph.pt"
    teacher_file   = f"{bname}_teacher.npz"
    sup_warmstart  = f"{bname}_h{hidden}_l{layers}_warmstart.npz"
    sup_model      = f"{bname}_h{hidden}_l{layers}_model.pth"
    sup_dgr_result = f"{bname}_h{hidden}_l{layers}_warmstart_result.npz"
    e2e_gnn        = f"{bname}_e2e_gnn.pth"
    e2e_warmstart  = f"{bname}_e2e_warmstart.npz"
    e2e_dgr_result = f"{bname}_e2e_warmstart_result.npz"
    e2e_log        = f"{bname}_e2e_log.csv"

    results = {}
    t_total = time.time()

    # ── Step 0: Build graph ───────────────────────────────────────────────────
    if not os.path.exists(graph_file):
        ok, dur = run(
            f"python3 deepdgr_graph_from_dgr.py"
            f" --data_path {data_path}"
            f" --dgr_dir {DGR_DIR}"
            f" --output {graph_file}"
            f" --pattern_level 1",
            f"[{bname}] Step 0: Build Graph")
        if not ok: return None
        results['graph_time'] = dur
    else:
        print(f"  Graph already exists: {graph_file}")
        results['graph_time'] = 0

    # ── Step 1: DGR baseline → teacher ───────────────────────────────────────
    if not os.path.exists(teacher_file):
        ok, dur = run(
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file __nonexistent__"
            f" --save_target {teacher_file}"
            f" --output_name {bname}_baseline"
            f" --pattern_level 1",
            f"[{bname}] Step 1: DGR Baseline")
        if not ok: return None
        results['baseline_time'] = dur
    else:
        print(f"  Teacher already exists: {teacher_file}")
        results['baseline_time'] = 0

    # ── Step 2: Supervised GNN ────────────────────────────────────────────────
    if not os.path.exists(sup_model):
        ok, dur = run(
            f"python3 deepdgr_gnn_aligned.py"
            f" --graph_path {graph_file}"
            f" --target_path {teacher_file}"
            f" --mode supervised"
            f" --epochs {GNN_EPOCHS}"
            f" --lr {GNN_LR}"
            f" --hidden {hidden}"
            f" --layers {layers}"
            f" --export_dgr {sup_warmstart}"
            f" --save_model {sup_model}"
            f" --device {GNN_DEVICE}"
            f" --log_every 50",
            f"[{bname}] Step 2: Supervised GNN (h={hidden} l={layers} epochs={GNN_EPOCHS})")
        if not ok:
            # fallback for large benchmarks: try h=16 l=2
            if bname in LARGE_BENCHMARKS and layers == 3:
                print(f"\n  [FALLBACK] h=16 l=3 failed, retrying with h=16 l=2 ...")
                sys.stdout.flush()
                hidden, layers = 16, 2
                sup_warmstart  = f"{bname}_h{hidden}_l{layers}_warmstart.npz"
                sup_model      = f"{bname}_h{hidden}_l{layers}_model.pth"
                sup_dgr_result = f"{bname}_h{hidden}_l{layers}_warmstart_result.npz"
                if not os.path.exists(sup_model):
                    ok, dur = run(
                        f"python3 deepdgr_gnn_aligned.py"
                        f" --graph_path {graph_file}"
                        f" --target_path {teacher_file}"
                        f" --mode supervised"
                        f" --epochs {GNN_EPOCHS}"
                        f" --lr {GNN_LR}"
                        f" --hidden {hidden}"
                        f" --layers {layers}"
                        f" --export_dgr {sup_warmstart}"
                        f" --save_model {sup_model}"
                        f" --device {GNN_DEVICE}"
                        f" --log_every 50",
                        f"[{bname}] Step 2 FALLBACK: Supervised GNN (h=16 l=2 epochs={GNN_EPOCHS})")
                    if not ok: return None
                    results['sup_gnn_time'] = dur
                else:
                    print(f"  Fallback supervised model already exists: {sup_model}")
                    results['sup_gnn_time'] = 0
            else:
                return None
        else:
            results['sup_gnn_time'] = dur
    else:
        print(f"  Supervised model already exists: {sup_model}")
        results['sup_gnn_time'] = 0

    # ── Step 3: E2E fine-tuning ───────────────────────────────────────────────
    ok, dur = run(
        f"python3 deepdgr_e2e.py"
        f" --data_path {data_path}"
        f" --graph_path {graph_file}"
        f" --dgr_dir {DGR_DIR}"
        f" --load_gnn {sup_model}"
        f" --gnn_hidden {hidden}"
        f" --gnn_layers {layers}"
        f" --dgr_iter {E2E_ITER}"
        f" --lr {E2E_LR}"
        f" --save_gnn {e2e_gnn}"
        f" --export_warmstart {e2e_warmstart}"
        f" --log_csv {e2e_log}"
        f" --log_every 10"
        f" --device {E2E_DEVICE}"
        f" --pattern_level 1",
        f"[{bname}] Step 3: E2E Fine-tuning (h={hidden} l={layers} iters={E2E_ITER})")
    if not ok:
        # fallback for large benchmarks: try h=16 l=2
        if bname in LARGE_BENCHMARKS and layers == 3:
            print(f"\n  [FALLBACK] E2E h=16 l=3 failed, retrying with h=16 l=2 ...")
            sys.stdout.flush()
            hidden, layers = 16, 2
            sup_warmstart  = f"{bname}_h{hidden}_l{layers}_warmstart.npz"
            sup_model      = f"{bname}_h{hidden}_l{layers}_model.pth"
            sup_dgr_result = f"{bname}_h{hidden}_l{layers}_warmstart_result.npz"
            # run supervised with l=2 first if not already done
            if not os.path.exists(sup_model):
                ok2, dur2 = run(
                    f"python3 deepdgr_gnn_aligned.py"
                    f" --graph_path {graph_file}"
                    f" --target_path {teacher_file}"
                    f" --mode supervised"
                    f" --epochs {GNN_EPOCHS}"
                    f" --lr {GNN_LR}"
                    f" --hidden {hidden}"
                    f" --layers {layers}"
                    f" --export_dgr {sup_warmstart}"
                    f" --save_model {sup_model}"
                    f" --device {GNN_DEVICE}"
                    f" --log_every 50",
                    f"[{bname}] Step 2 FALLBACK: Supervised GNN (h=16 l=2 epochs={GNN_EPOCHS})")
                if not ok2: return None
                results['sup_gnn_time'] = dur2
            ok, dur = run(
                f"python3 deepdgr_e2e.py"
                f" --data_path {data_path}"
                f" --graph_path {graph_file}"
                f" --dgr_dir {DGR_DIR}"
                f" --load_gnn {sup_model}"
                f" --gnn_hidden {hidden}"
                f" --gnn_layers {layers}"
                f" --dgr_iter {E2E_ITER}"
                f" --lr {E2E_LR}"
                f" --save_gnn {e2e_gnn}"
                f" --export_warmstart {e2e_warmstart}"
                f" --log_csv {e2e_log}"
                f" --log_every 10"
                f" --device {E2E_DEVICE}"
                f" --pattern_level 1",
                f"[{bname}] Step 3 FALLBACK: E2E Fine-tuning (h=16 l=2 iters={E2E_ITER})")
            if not ok: return None
    results['e2e_time'] = dur

    # ── Step 4: DGR with E2E warm-start ──────────────────────────────────────
    ok, dur = run(
        f"python3 main_stochastic.py"
        f" --data_path {data_path}"
        f" --warmstart_file {e2e_warmstart}"
        f" --save_target {e2e_dgr_result}"
        f" --output_name {bname}_e2e_warmstart"
        f" --pattern_level 1",
        f"[{bname}] Step 4: DGR with E2E Warm-Start")
    if not ok: return None
    results['e2e_dgr_time'] = dur

    # ── Step 5 (optional): DGR with supervised-only warm-start for comparison ─
    if os.path.exists(sup_warmstart) and not os.path.exists(sup_dgr_result):
        ok, dur = run(
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file {sup_warmstart}"
            f" --save_target {sup_dgr_result}"
            f" --output_name {bname}_sup_warmstart"
            f" --pattern_level 1",
            f"[{bname}] Step 5: DGR with Supervised Warm-Start (comparison)")
        results['sup_dgr_time'] = dur if ok else float('nan')
    else:
        results['sup_dgr_time'] = 0

    results['total_time'] = time.time() - t_total
    return results


def main():
    os.chdir(DGR_DIR)

    pt_files = sorted(glob.glob(f"{DATA_DIR}/*_metal5.pt"))
    if not pt_files:
        pt_files = sorted(glob.glob(f"{DATA_DIR}/**/*_metal5.pt", recursive=True))

    if not pt_files:
        print(f"No *_metal5.pt files found in {DATA_DIR}")
        sys.exit(1)

    benchmarks = []
    for pt in pt_files:
        name = os.path.basename(pt).replace('.pt', '')
        if ONLY and name not in ONLY:
            continue
        if name in SKIP:
            print(f"  Skipping: {name}")
            continue
        benchmarks.append((name, pt))

    print(f"\n{'='*70}")
    print(f"  DeepDGR E2E Pipeline  —  {len(benchmarks)} benchmark(s)")
    print(f"{'='*70}")
    for i, (name, path) in enumerate(benchmarks):
        h, l = get_gnn_config(name)
        size = "LARGE (h=16 l=3, fallback h=16 l=2)" if name in LARGE_BENCHMARKS else "small (h=32 l=2)"
        print(f"  {i+1}. {name}  [{size}]")
    print(f"\n  epochs={GNN_EPOCHS}  e2e_iter={E2E_ITER}  lr_gnn={GNN_LR}  lr_e2e={E2E_LR}")
    print(f"  GNN device={GNN_DEVICE}  E2E device={E2E_DEVICE}")
    print(f"\n  Output files per benchmark:")
    print(f"    *_h<H>_l<L>_model.pth        <- supervised GNN weights")
    print(f"    *_h<H>_l<L>_warmstart.npz    <- supervised warm-start")
    print(f"    *_e2e_gnn.pth                <- e2e GNN weights")
    print(f"    *_e2e_warmstart.npz          <- e2e warm-start (feeds into DGR)")
    print(f"    *_e2e_warmstart_result.npz   <- DGR result after e2e warm-start")
    print(f"    *_e2e_log.csv                <- per-iteration e2e training log")
    print(f"{'='*70}\n")
    sys.stdout.flush()

    all_results = {}
    t_start = time.time()

    for i, (name, path) in enumerate(benchmarks):
        print(f"\n{'*'*70}")
        print(f"  [{i+1}/{len(benchmarks)}]  {name}")
        print(f"{'*'*70}")
        sys.stdout.flush()
        result = run_benchmark(name, path)
        if result:
            all_results[name] = result
            print(f"\n  [{name}] DONE in {result['total_time']:.1f}s")
        else:
            all_results[name] = {'status': 'FAILED'}
            print(f"\n  [{name}] FAILED")
        sys.stdout.flush()

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = time.time() - t_start
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Benchmark':<35s} {'SupGNN':>8s} {'E2E':>7s} {'E2E-DGR':>9s} {'Sup-DGR':>9s} {'Total':>8s}")
    print(f"  {'-'*35} {'-'*8} {'-'*7} {'-'*9} {'-'*9} {'-'*8}")
    for name, r in all_results.items():
        if r.get('status') == 'FAILED':
            print(f"  {name:<35s}  FAILED")
            continue
        sup  = r.get('sup_gnn_time', float('nan'))
        e2e  = r.get('e2e_time',     float('nan'))
        edgr = r.get('e2e_dgr_time', float('nan'))
        sdgr = r.get('sup_dgr_time', float('nan'))
        tot  = r.get('total_time',   float('nan'))
        print(f"  {name:<35s} {sup:>7.0f}s {e2e:>6.0f}s {edgr:>8.0f}s {sdgr:>8.0f}s {tot:>7.0f}s")

    print(f"\n  Total wall time: {total_time:.0f}s  ({total_time/60:.1f} min)")
    print(f"{'='*70}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()