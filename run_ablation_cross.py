#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Ablation Cross-Benchmark Transfer

Same as run_ablation_e2e.py but after each (sup_epochs, e2e_iter) combo,
also applies that trained E2E model to ALL other benchmarks (zero-shot).

For each benchmark x each combo:
  Step 0-1: Graph + teacher (shared)
  Step 2:   Supervised GNN with sup_epochs
  Step 3:   E2E fine-tuning with e2e_iter (DGR gradients)
  Step 4:   DGR same-benchmark result
  Step 5:   Zero-shot transfer to each other benchmark + DGR

Gives a (benchmarks x combos x benchmarks) result tensor.

Usage:
    cd /home/chiungct/Differentiable-Global-Router
    nohup python3 -u run_ablation_cross.py > run_ablation_cross.log 2>&1 &
    echo "PID: $!"
    tail -f run_ablation_cross.log
"""
import os
import sys
import glob
import time
import subprocess
import re

DGR_DIR  = "/home/chiungct/Differentiable-Global-Router"
DATA_DIR = f"{DGR_DIR}/cu-gr-2/run"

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

# ── Ablation combos: (sup_epochs, e2e_iter) ───────────────────────────────────
ABLATION_COMBOS = [
    (500,  500),
    (500,  2000),
    (500,  5000),
    (2000, 500),
    (2000, 2000),
    (2000, 5000),
    (5000, 500),
    (5000, 2000),
    (5000, 5000),
]

GNN_LR   = 0.003
E2E_LR   = 0.005
DGR_BASELINE_ITER = 2000

ONLY = [
    "ispd18_test5_metal5",
    "ispd18_test8_metal5",
    "ispd18_test10_metal5",
    "ispd19_test7_metal5",
    "ispd19_test8_metal5",
    "ispd19_test9_metal5",
]
SKIP = []

# ── GPU management ─────────────────────────────────────────────────────────────

AVAILABLE_GPUS = []

def get_available_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL).decode()
        gpus = sorted([int(x.strip()) for x in out.strip().split('\n') if x.strip()])
        print(f"[GPU] Available GPUs: {gpus}")
        sys.stdout.flush()
        return gpus
    except Exception as e:
        print(f"[GPU] nvidia-smi failed ({e}), defaulting to [0]")
        return [0]

def get_free_memory_mb(gpu_idx):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_idx}",
             "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL).decode()
        return int(out.strip().split('\n')[0].strip())
    except:
        return 0

def initial_devices():
    by_free = sorted(AVAILABLE_GPUS, key=get_free_memory_mb, reverse=True)
    gnn_dev = f"cuda:{by_free[0]}"
    e2e_dev = f"cuda:{by_free[1 if len(by_free) > 1 else 0]}"
    print(f"[GPU] GNN={gnn_dev}, E2E={e2e_dev}")
    sys.stdout.flush()
    return gnn_dev, e2e_dev

def cmd_replace_device(cmd, new_device):
    return re.sub(r'cuda:\d+', new_device, cmd)

def run(cmd, name):
    tried_gpus = set()
    current_cmd = cmd
    while True:
        print(f"\n{'='*70}")
        print(f"[Ablation] {name}")
        print(f"CMD: {current_cmd}")
        print(f"{'='*70}\n")
        sys.stdout.flush()
        t = time.time()
        ret = os.system(current_cmd)
        dur = time.time() - t
        if ret == 0:
            print(f"[Ablation] {name} done ({dur:.1f}s)")
            sys.stdout.flush()
            return True, dur, current_cmd
        m = re.search(r'cuda:(\d+)', current_cmd)
        current_gpu = int(m.group(1)) if m else None
        if current_gpu is not None:
            tried_gpus.add(current_gpu)
            remaining = [g for g in AVAILABLE_GPUS if g not in tried_gpus]
            if remaining:
                next_gpu = max(remaining, key=get_free_memory_mb)
                free_mb  = get_free_memory_mb(next_gpu)
                print(f"\n[GPU] Failed (exit {ret}) on cuda:{current_gpu}. Retrying on cuda:{next_gpu} ({free_mb} MB free)...")
                sys.stdout.flush()
                current_cmd = cmd_replace_device(current_cmd, f"cuda:{next_gpu}")
                time.sleep(3)
                continue
        print(f"\n[Ablation] FAILED: {name}  (exit {ret}, no more GPUs)")
        sys.stdout.flush()
        return False, dur, current_cmd


def get_gnn_config(bname):
    if bname in SMALL_BENCHMARKS:
        return 32, 2
    else:
        return 16, 3


def run_cross_transfer(train_bname, test_bname, test_data_path, e2e_model,
                       hidden, layers, gnn_dev, tag):
    """Zero-shot: apply E2E model from train_bname to test_bname."""
    pair_tag = f"{train_bname[:8]}->{test_bname[:8]}|{tag}"
    test_graph       = f"{test_bname}_graph.pt"
    test_teacher     = f"{test_bname}_teacher.npz"
    cross_warmstart  = f"ablcross_{train_bname[:10]}_{tag}_to_{test_bname}_h{hidden}_l{layers}_warmstart.npz"
    cross_model_out  = f"ablcross_{train_bname[:10]}_{tag}_to_{test_bname}_model.pth"
    cross_dgr_result = f"ablcross_{train_bname[:10]}_{tag}_to_{test_bname}_dgr_result.npz"

    results = {}
    t_total = time.time()

    if not os.path.exists(test_graph):
        ok, _, _ = run(
            f"python3 deepdgr_graph_from_dgr.py"
            f" --data_path {test_data_path}"
            f" --dgr_dir {DGR_DIR}"
            f" --output {test_graph}"
            f" --pattern_level 1",
            f"[{pair_tag}] Build test graph")
        if not ok: return None
    else:
        print(f"  Test graph exists: {test_graph}")

    if not os.path.exists(test_teacher):
        ok, _, _ = run(
            f"python3 main_stochastic.py"
            f" --data_path {test_data_path}"
            f" --warmstart_file __nonexistent__"
            f" --save_target {test_teacher}"
            f" --output_name {test_bname}_baseline"
            f" --iter {DGR_BASELINE_ITER}"
            f" --pattern_level 1",
            f"[{pair_tag}] DGR baseline for test")
        if not ok: return None
    else:
        print(f"  Test teacher exists: {test_teacher}")

    if not os.path.exists(cross_warmstart):
        ok, dur, _ = run(
            f"python3 deepdgr_gnn_aligned.py"
            f" --graph_path {test_graph}"
            f" --target_path {test_teacher}"
            f" --mode supervised"
            f" --epochs 1"
            f" --lr 0.0"
            f" --hidden {hidden}"
            f" --layers {layers}"
            f" --load_model {e2e_model}"
            f" --export_dgr {cross_warmstart}"
            f" --save_model {cross_model_out}"
            f" --device {gnn_dev}"
            f" --log_every 50",
            f"[{pair_tag}] Step A: Zero-shot transfer")
        if not ok: return None
        results['transfer_time'] = dur
    else:
        print(f"  Cross warmstart exists: {cross_warmstart}")
        results['transfer_time'] = 0

    if not os.path.exists(cross_dgr_result):
        ok, dur, _ = run(
            f"python3 main_stochastic.py"
            f" --data_path {test_data_path}"
            f" --warmstart_file {cross_warmstart}"
            f" --save_target {cross_dgr_result}"
            f" --output_name ablcross_{train_bname[:10]}_{tag}_to_{test_bname}"
            f" --iter {DGR_BASELINE_ITER}"
            f" --pattern_level 1",
            f"[{pair_tag}] Step B: DGR with cross warm-start")
        if not ok: return None
        results['dgr_time'] = dur
    else:
        print(f"  Cross DGR result exists: {cross_dgr_result}")
        results['dgr_time'] = 0

    results['total_time'] = time.time() - t_total
    print(f"  [{pair_tag}] DONE in {results['total_time']:.1f}s")
    sys.stdout.flush()
    return results


def run_combo(bname, data_path, sup_epochs, e2e_iter,
              graph_file, teacher_file, gnn_dev, e2e_dev, all_benchmarks):
    """Run one combo + cross-benchmark transfer."""
    hidden, layers = get_gnn_config(bname)
    tag = f"sup{sup_epochs}_e2e{e2e_iter}"

    sup_warmstart  = f"ablation_{bname}_h{hidden}_l{layers}_{tag}_warmstart.npz"
    sup_model      = f"ablation_{bname}_h{hidden}_l{layers}_{tag}_model.pth"
    e2e_gnn        = f"ablation_{bname}_{tag}_e2e_gnn.pth"
    e2e_warmstart  = f"ablation_{bname}_{tag}_e2e_warmstart.npz"
    e2e_dgr_result = f"ablation_{bname}_{tag}_e2e_dgr_result.npz"
    e2e_log        = f"ablation_{bname}_{tag}_e2e_log.csv"

    results = {'sup_epochs': sup_epochs, 'e2e_iter': e2e_iter}
    t_total = time.time()

    # Step 2: Supervised GNN
    if not os.path.exists(sup_model):
        ok, dur, last_cmd = run(
            f"python3 deepdgr_gnn_aligned.py"
            f" --graph_path {graph_file}"
            f" --target_path {teacher_file}"
            f" --mode supervised"
            f" --epochs {sup_epochs}"
            f" --lr {GNN_LR}"
            f" --hidden {hidden}"
            f" --layers {layers}"
            f" --export_dgr {sup_warmstart}"
            f" --save_model {sup_model}"
            f" --device {gnn_dev}"
            f" --log_every 50",
            f"[{bname}|{tag}] Step 2: Supervised GNN")
        if not ok:
            if bname in LARGE_BENCHMARKS and layers == 3:
                hidden, layers = 16, 2
                sup_warmstart  = f"ablation_{bname}_h{hidden}_l{layers}_{tag}_warmstart.npz"
                sup_model      = f"ablation_{bname}_h{hidden}_l{layers}_{tag}_model.pth"
                if not os.path.exists(sup_model):
                    ok, dur, last_cmd = run(
                        f"python3 deepdgr_gnn_aligned.py"
                        f" --graph_path {graph_file}"
                        f" --target_path {teacher_file}"
                        f" --mode supervised"
                        f" --epochs {sup_epochs}"
                        f" --lr {GNN_LR}"
                        f" --hidden {hidden}"
                        f" --layers {layers}"
                        f" --export_dgr {sup_warmstart}"
                        f" --save_model {sup_model}"
                        f" --device {gnn_dev}"
                        f" --log_every 50",
                        f"[{bname}|{tag}] Step 2 FALLBACK h=16 l=2")
                    if not ok: return None
                    results['sup_time'] = dur
                else:
                    results['sup_time'] = 0
            else:
                return None
        else:
            results['sup_time'] = dur
            m = re.search(r'cuda:\d+', last_cmd)
            if m: gnn_dev = m.group(0)
    else:
        print(f"  Supervised model exists: {sup_model}")
        results['sup_time'] = 0

    # Step 3: E2E fine-tuning
    if not os.path.exists(e2e_gnn):
        ok, dur, last_cmd = run(
            f"python3 deepdgr_e2e.py"
            f" --data_path {data_path}"
            f" --graph_path {graph_file}"
            f" --dgr_dir {DGR_DIR}"
            f" --load_gnn {sup_model}"
            f" --gnn_hidden {hidden}"
            f" --gnn_layers {layers}"
            f" --dgr_iter {e2e_iter}"
            f" --lr {E2E_LR}"
            f" --save_gnn {e2e_gnn}"
            f" --export_warmstart {e2e_warmstart}"
            f" --log_csv {e2e_log}"
            f" --log_every 10"
            f" --device {e2e_dev}"
            f" --pattern_level 1",
            f"[{bname}|{tag}] Step 3: E2E Fine-tuning")
        if not ok:
            if bname in LARGE_BENCHMARKS and layers == 3:
                hidden, layers = 16, 2
                sup_warmstart  = f"ablation_{bname}_h{hidden}_l{layers}_{tag}_warmstart.npz"
                sup_model      = f"ablation_{bname}_h{hidden}_l{layers}_{tag}_model.pth"
                ok, dur, last_cmd = run(
                    f"python3 deepdgr_e2e.py"
                    f" --data_path {data_path}"
                    f" --graph_path {graph_file}"
                    f" --dgr_dir {DGR_DIR}"
                    f" --load_gnn {sup_model}"
                    f" --gnn_hidden {hidden}"
                    f" --gnn_layers {layers}"
                    f" --dgr_iter {e2e_iter}"
                    f" --lr {E2E_LR}"
                    f" --save_gnn {e2e_gnn}"
                    f" --export_warmstart {e2e_warmstart}"
                    f" --log_csv {e2e_log}"
                    f" --log_every 10"
                    f" --device {e2e_dev}"
                    f" --pattern_level 1",
                    f"[{bname}|{tag}] Step 3 FALLBACK h=16 l=2")
                if not ok: return None
        results['e2e_time'] = dur
        m = re.search(r'cuda:\d+', last_cmd)
        if m: e2e_dev = m.group(0)
    else:
        print(f"  E2E model exists: {e2e_gnn}")
        results['e2e_time'] = 0

    # Step 4: DGR same-benchmark
    if not os.path.exists(e2e_dgr_result):
        ok, dur, _ = run(
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file {e2e_warmstart}"
            f" --save_target {e2e_dgr_result}"
            f" --output_name ablation_{bname}_{tag}"
            f" --pattern_level 1",
            f"[{bname}|{tag}] Step 4: DGR same-benchmark")
        if not ok: return None
        results['dgr_time'] = dur
    else:
        print(f"  DGR result exists: {e2e_dgr_result}")
        results['dgr_time'] = 0

    # Step 5: Cross-benchmark transfer
    print(f"\n  [{bname}|{tag}] Step 5: Cross-benchmark transfer")
    sys.stdout.flush()
    e2e_model_path = f"{DGR_DIR}/{e2e_gnn}"
    cross_results = {}
    if os.path.exists(e2e_model_path):
        for test_bname, test_data in all_benchmarks:
            if test_bname == bname:
                continue
            cross_r = run_cross_transfer(
                train_bname=bname,
                test_bname=test_bname,
                test_data_path=test_data,
                e2e_model=e2e_model_path,
                hidden=hidden,
                layers=layers,
                gnn_dev=gnn_dev,
                tag=tag,
            )
            cross_results[test_bname] = cross_r if cross_r else {'status': 'FAILED'}
    else:
        print(f"  WARNING: E2E model not found: {e2e_model_path}")

    results['cross'] = cross_results
    results['total_time'] = time.time() - t_total
    return results


def run_benchmark(bname, data_path, all_benchmarks):
    print(f"\n{'#'*70}")
    print(f"  BENCHMARK: {bname}")
    print(f"{'#'*70}")
    sys.stdout.flush()

    gnn_dev, e2e_dev = initial_devices()
    graph_file   = f"{bname}_graph.pt"
    teacher_file = f"{bname}_teacher.npz"

    # Step 0: Build graph (shared)
    if not os.path.exists(graph_file):
        ok, _, _ = run(
            f"python3 deepdgr_graph_from_dgr.py"
            f" --data_path {data_path}"
            f" --dgr_dir {DGR_DIR}"
            f" --output {graph_file}"
            f" --pattern_level 1",
            f"[{bname}] Step 0: Build Graph")
        if not ok: return None
    else:
        print(f"  Graph exists: {graph_file}")

    # Step 1: DGR baseline teacher (shared)
    if not os.path.exists(teacher_file):
        ok, _, _ = run(
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file __nonexistent__"
            f" --save_target {teacher_file}"
            f" --output_name {bname}_baseline"
            f" --iter {DGR_BASELINE_ITER}"
            f" --pattern_level 1",
            f"[{bname}] Step 1: DGR Baseline")
        if not ok: return None
    else:
        print(f"  Teacher exists: {teacher_file}")

    # Run all combos
    combo_results = {}
    for sup_epochs, e2e_iter in ABLATION_COMBOS:
        tag = f"sup{sup_epochs}_e2e{e2e_iter}"
        print(f"\n  {'─'*68}")
        print(f"  [{bname}] COMBO: sup_epochs={sup_epochs}  e2e_iter={e2e_iter}")
        print(f"  {'─'*68}")
        sys.stdout.flush()
        r = run_combo(bname, data_path, sup_epochs, e2e_iter,
                      graph_file, teacher_file, gnn_dev, e2e_dev, all_benchmarks)
        combo_results[tag] = r if r else {'status': 'FAILED', 'sup_epochs': sup_epochs, 'e2e_iter': e2e_iter}

    return combo_results


def main():
    global AVAILABLE_GPUS
    os.chdir(DGR_DIR)

    AVAILABLE_GPUS = get_available_gpus()

    pt_files = sorted(glob.glob(f"{DATA_DIR}/*_metal5.pt"))
    if not pt_files:
        pt_files = sorted(glob.glob(f"{DATA_DIR}/**/*_metal5.pt", recursive=True))
    if not pt_files:
        print(f"No *_metal5.pt files found in {DATA_DIR}")
        sys.exit(1)

    all_benchmarks = []
    for pt in pt_files:
        name = os.path.basename(pt).replace('.pt', '')
        if ONLY and name not in ONLY: continue
        if name in SKIP: continue
        all_benchmarks.append((name, pt))

    n = len(all_benchmarks)
    c = len(ABLATION_COMBOS)
    print(f"\n{'='*70}")
    print(f"  DeepDGR Ablation Cross-Benchmark Transfer")
    print(f"  GPUs: {AVAILABLE_GPUS}")
    print(f"{'='*70}")
    print(f"  Combos ({c}):")
    for sup, e2e in ABLATION_COMBOS:
        print(f"    sup={sup:5d}  e2e={e2e:5d}")
    print(f"\n  Benchmarks ({n}):")
    for name, _ in all_benchmarks:
        h, l = get_gnn_config(name)
        print(f"    {name}  [h={h} l={l}]")
    print(f"\n  Total runs: {n} benchmarks x {c} combos x {n} targets = {n*c*n} DGR runs")
    print(f"  Auto GPU selection + OOM retry enabled")
    print(f"{'='*70}\n")
    sys.stdout.flush()

    all_results = {}
    t_start = time.time()

    for i, (name, path) in enumerate(all_benchmarks):
        print(f"\n{'*'*70}")
        print(f"  [{i+1}/{n}]  {name}")
        print(f"{'*'*70}")
        sys.stdout.flush()
        result = run_benchmark(name, path, all_benchmarks)
        all_results[name] = result if result else {}
        sys.stdout.flush()

    # ── Summary ────────────────────────────────────────────────────────────────
    total_time = time.time() - t_start
    print(f"\n\n{'='*70}")
    print(f"  ABLATION CROSS-BENCHMARK SUMMARY")
    print(f"{'='*70}")

    bnames = [name for name, _ in all_benchmarks]
    short  = [n.replace('ispd18_','18_').replace('ispd19_','19_').replace('_metal5','') for n in bnames]

    for bname, combo_results in all_results.items():
        print(f"\n  Train benchmark: {bname}")
        print(f"  {'Combo':<22s} {'Same-bench DGR':>16s}  Cross transfers ->")
        print(f"  {'-'*22} {'-'*16}  " + "  ".join(f"{s:>8s}" for s in short if s != bname.replace('ispd18_','18_').replace('ispd19_','19_').replace('_metal5','')))
        for tag, r in combo_results.items():
            if r.get('status') == 'FAILED':
                print(f"  {tag:<22s}  FAILED")
                continue
            dgr_time = r.get('dgr_time', float('nan'))
            print(f"  {tag:<22s}  {dgr_time:>14.0f}s", end='')
            cross = r.get('cross', {})
            for test_bname in bnames:
                if test_bname == bname: continue
                cr = cross.get(test_bname)
                if cr is None or cr.get('status') == 'FAILED':
                    print(f"  {'FAIL':>8s}", end='')
                else:
                    t = cr.get('total_time', float('nan'))
                    print(f"  {t:>7.0f}s", end='')
            print()

    print(f"\n  Total wall time: {total_time:.0f}s  ({total_time/60:.1f} min)")
    print(f"  Output files tagged: ablation_<bench>_sup<N>_e2e<M>_*  and  ablcross_*")
    print(f"{'='*70}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
