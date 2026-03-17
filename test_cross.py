#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Cross-Benchmark Transfer Learning

Same as run_all_e2e.py + cross-benchmark transfer in Step 6.
Auto-detects available GPUs and retries on OOM by switching GPU.

Usage:
    cd /home/chiungct/Differentiable-Global-Router
    nohup python3 -u run_cross_benchmark.py > run_cross_benchmark.log 2>&1 &
    echo "PID: $!"
    tail -f run_cross_benchmark.log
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

GNN_EPOCHS        = 500
GNN_LR            = 0.003
E2E_ITER          = 500
E2E_LR            = 0.005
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
        sys.stdout.flush()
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

def pick_best_gpu(exclude=None):
    candidates = [g for g in AVAILABLE_GPUS if g != exclude] if exclude is not None else AVAILABLE_GPUS
    if not candidates:
        candidates = AVAILABLE_GPUS
    best = max(candidates, key=get_free_memory_mb)
    free = get_free_memory_mb(best)
    print(f"[GPU] Selected cuda:{best} ({free} MB free)")
    sys.stdout.flush()
    return best

def initial_devices():
    """Pick initial GNN and E2E devices (top 2 by free memory)."""
    by_free = sorted(AVAILABLE_GPUS, key=get_free_memory_mb, reverse=True)
    gnn_dev = f"cuda:{by_free[0]}"
    e2e_dev = f"cuda:{by_free[1 if len(by_free) > 1 else 0]}"
    print(f"[GPU] Initial GNN={gnn_dev}, E2E={e2e_dev}")
    sys.stdout.flush()
    return gnn_dev, e2e_dev

def cmd_replace_device(cmd, new_device):
    return re.sub(r'cuda:\d+', new_device, cmd)

def run(cmd, name):
    """
    Run cmd with automatic GPU retry on failure.
    Tries each available GPU once before giving up.
    Returns (success, duration, final_cmd_used).
    """
    tried_gpus = set()
    current_cmd = cmd

    while True:
        print(f"\n{'='*70}")
        print(f"[Pipeline] {name}")
        print(f"CMD: {current_cmd}")
        print(f"{'='*70}\n")
        sys.stdout.flush()

        t = time.time()
        ret = os.system(current_cmd)
        dur = time.time() - t

        if ret == 0:
            print(f"[Pipeline] {name} done ({dur:.1f}s)")
            sys.stdout.flush()
            return True, dur, current_cmd

        # Extract current GPU from cmd
        m = re.search(r'cuda:(\d+)', current_cmd)
        current_gpu = int(m.group(1)) if m else None

        if current_gpu is not None:
            tried_gpus.add(current_gpu)
            remaining = [g for g in AVAILABLE_GPUS if g not in tried_gpus]
            if remaining:
                next_gpu = max(remaining, key=get_free_memory_mb)
                free_mb  = get_free_memory_mb(next_gpu)
                print(f"\n[Pipeline] FAILED (exit {ret}) on cuda:{current_gpu}.")
                print(f"[GPU] Retrying on cuda:{next_gpu} ({free_mb} MB free)...")
                sys.stdout.flush()
                current_cmd = cmd_replace_device(current_cmd, f"cuda:{next_gpu}")
                time.sleep(3)
                continue

        print(f"\n[Pipeline] FAILED: {name}  (exit code {ret}, no more GPUs to try)")
        sys.stdout.flush()
        return False, dur, current_cmd


def get_gnn_config(bname):
    if bname in SMALL_BENCHMARKS:
        return 32, 2
    else:
        return 16, 3


def convert_model_for_gnn_aligned(src_path):
    """
    deepdgr_e2e.py saves with key 'gnn_state_dict'.
    deepdgr_gnn_aligned.py expects key 'model_state_dict'.
    Re-save with the correct key into a _compat.pth file.
    Returns the path to the compatible model file.
    """
    import torch
    compat_path = src_path.replace('.pth', '_compat.pth')
    if os.path.exists(compat_path):
        return compat_path
    ckpt = torch.load(src_path, map_location='cpu', weights_only=False)
    if 'model_state_dict' in ckpt:
        return src_path  # already correct format, no conversion needed
    if 'gnn_state_dict' in ckpt:
        new_ckpt = {'model_state_dict': ckpt['gnn_state_dict']}
        # carry over args if present
        if 'args' in ckpt:
            new_ckpt['args'] = ckpt['args']
        torch.save(new_ckpt, compat_path)
        print(f"[Compat] Converted {os.path.basename(src_path)} -> {os.path.basename(compat_path)}")
        return compat_path
    # raw state_dict (no wrapper)
    new_ckpt = {'model_state_dict': ckpt}
    torch.save(new_ckpt, compat_path)
    print(f"[Compat] Wrapped raw state_dict -> {os.path.basename(compat_path)}")
    return compat_path


def run_cross_transfer(train_bname, test_bname, test_data_path, e2e_model, hidden, layers, gnn_dev):
    """Zero-shot transfer: E2E model from train_bname applied to test_bname."""
    tag = f"{train_bname[:8]}->{test_bname[:8]}"
    test_graph       = f"{test_bname}_graph.pt"
    test_teacher     = f"{test_bname}_teacher.npz"
    cross_warmstart  = f"cross_{train_bname[:12]}_to_{test_bname}_h{hidden}_l{layers}_warmstart.npz"
    cross_model_out  = f"cross_{train_bname[:12]}_to_{test_bname}_h{hidden}_l{layers}_model.pth"
    cross_dgr_result = f"cross_{train_bname[:12]}_to_{test_bname}_dgr_result.npz"

    results = {}
    t_total = time.time()

    if not os.path.exists(test_graph):
        ok, _, _ = run(
            f"python3 deepdgr_graph_from_dgr.py"
            f" --data_path {test_data_path}"
            f" --dgr_dir {DGR_DIR}"
            f" --output {test_graph}"
            f" --pattern_level 1",
            f"[{tag}] Build test graph")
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
            f"[{tag}] DGR baseline for test benchmark")
        if not ok: return None
    else:
        print(f"  Test teacher exists: {test_teacher}")

    if not os.path.exists(cross_warmstart):
        # Convert E2E model to format expected by deepdgr_gnn_aligned.py
        compat_model = convert_model_for_gnn_aligned(e2e_model)
        ok, dur, _ = run(
            f"python3 deepdgr_gnn_aligned.py"
            f" --graph_path {test_graph}"
            f" --target_path {test_teacher}"
            f" --mode supervised"
            f" --epochs 1"
            f" --lr 0.0"
            f" --hidden {hidden}"
            f" --layers {layers}"
            f" --load_model {compat_model}"
            f" --export_dgr {cross_warmstart}"
            f" --save_model {cross_model_out}"
            f" --device {gnn_dev}"
            f" --log_every 50",
            f"[{tag}] Step A: Zero-shot transfer (E2E from {train_bname[:12]})")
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
            f" --output_name cross_{train_bname[:12]}_to_{test_bname}"
            f" --iter {DGR_BASELINE_ITER}"
            f" --pattern_level 1",
            f"[{tag}] Step B: DGR with cross warm-start")
        if not ok: return None
        results['dgr_time'] = dur
    else:
        print(f"  Cross DGR result exists: {cross_dgr_result}")
        results['dgr_time'] = 0

    results['total_time'] = time.time() - t_total
    print(f"  [{tag}] DONE in {results['total_time']:.1f}s")
    sys.stdout.flush()
    return results


def run_benchmark(bname, data_path, all_benchmarks):
    print(f"\n{'#'*70}")
    print(f"  BENCHMARK: {bname}")
    print(f"  Data: {data_path}")
    print(f"{'#'*70}")

    hidden, layers = get_gnn_config(bname)
    print(f"  GNN config: hidden={hidden} layers={layers}")
    sys.stdout.flush()

    gnn_dev, e2e_dev = initial_devices()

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

    # Step 0: Build graph
    if not os.path.exists(graph_file):
        ok, dur, _ = run(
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

    # Step 1: DGR baseline -> teacher
    if not os.path.exists(teacher_file):
        ok, dur, _ = run(
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file __nonexistent__"
            f" --save_target {teacher_file}"
            f" --output_name {bname}_baseline"
            f" --iter {DGR_BASELINE_ITER}"
            f" --pattern_level 1",
            f"[{bname}] Step 1: DGR Baseline ({DGR_BASELINE_ITER} iter)")
        if not ok: return None
        results['baseline_time'] = dur
    else:
        print(f"  Teacher already exists: {teacher_file}")
        results['baseline_time'] = 0

    # Step 2: Supervised GNN
    if not os.path.exists(sup_model):
        ok, dur, last_cmd = run(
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
            f" --device {gnn_dev}"
            f" --log_every 50",
            f"[{bname}] Step 2: Supervised GNN (h={hidden} l={layers} epochs={GNN_EPOCHS})")
        if not ok:
            if bname in LARGE_BENCHMARKS and layers == 3:
                print(f"\n  [FALLBACK] Retrying with h=16 l=2 ...")
                sys.stdout.flush()
                hidden, layers = 16, 2
                sup_warmstart  = f"{bname}_h{hidden}_l{layers}_warmstart.npz"
                sup_model      = f"{bname}_h{hidden}_l{layers}_model.pth"
                sup_dgr_result = f"{bname}_h{hidden}_l{layers}_warmstart_result.npz"
                if not os.path.exists(sup_model):
                    ok, dur, _ = run(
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
                        f" --device {gnn_dev}"
                        f" --log_every 50",
                        f"[{bname}] Step 2 FALLBACK: Supervised GNN (h=16 l=2)")
                    if not ok: return None
                    results['sup_gnn_time'] = dur
                else:
                    print(f"  Fallback model exists: {sup_model}")
                    results['sup_gnn_time'] = 0
            else:
                return None
        else:
            results['sup_gnn_time'] = dur
            m = re.search(r'cuda:\d+', last_cmd)
            if m: gnn_dev = m.group(0)
    else:
        print(f"  Supervised model already exists: {sup_model}")
        results['sup_gnn_time'] = 0

    # Step 3: E2E fine-tuning with DGR gradients
    ok, dur, last_cmd = run(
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
        f" --device {e2e_dev}"
        f" --pattern_level 1",
        f"[{bname}] Step 3: E2E Fine-tuning (h={hidden} l={layers} iters={E2E_ITER})")
    if not ok:
        if bname in LARGE_BENCHMARKS and layers == 3:
            print(f"\n  [FALLBACK] E2E h=16 l=3 failed, retrying h=16 l=2 ...")
            sys.stdout.flush()
            hidden, layers = 16, 2
            sup_warmstart  = f"{bname}_h{hidden}_l{layers}_warmstart.npz"
            sup_model      = f"{bname}_h{hidden}_l{layers}_model.pth"
            sup_dgr_result = f"{bname}_h{hidden}_l{layers}_warmstart_result.npz"
            if not os.path.exists(sup_model):
                ok2, dur2, _ = run(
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
                    f" --device {gnn_dev}"
                    f" --log_every 50",
                    f"[{bname}] Step 2 FALLBACK: Supervised GNN (h=16 l=2)")
                if not ok2: return None
                results['sup_gnn_time'] = dur2
            ok, dur, last_cmd = run(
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
                f" --device {e2e_dev}"
                f" --pattern_level 1",
                f"[{bname}] Step 3 FALLBACK: E2E Fine-tuning (h=16 l=2)")
            if not ok: return None
    results['e2e_time'] = dur
    # track which device actually succeeded for E2E
    m = re.search(r'cuda:\d+', last_cmd)
    if m: e2e_dev = m.group(0)

    # Step 4: DGR with E2E warm-start (same benchmark)
    ok, dur, _ = run(
        f"python3 main_stochastic.py"
        f" --data_path {data_path}"
        f" --warmstart_file {e2e_warmstart}"
        f" --save_target {e2e_dgr_result}"
        f" --output_name {bname}_e2e_warmstart"
        f" --pattern_level 1",
        f"[{bname}] Step 4: DGR with E2E Warm-Start (same benchmark)")
    if not ok: return None
    results['e2e_dgr_time'] = dur

    # Step 5: DGR with supervised warm-start (comparison)
    if os.path.exists(sup_warmstart) and not os.path.exists(sup_dgr_result):
        ok, dur, _ = run(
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

    # Step 6: Cross-benchmark transfer to ALL other benchmarks
    print(f"\n  {'─'*68}")
    print(f"  [{bname}] Step 6: Zero-shot cross transfer (using E2E model)")
    print(f"  E2E model: {e2e_gnn}")
    print(f"  {'─'*68}")
    sys.stdout.flush()

    cross_results = {}
    e2e_model_path = f"{DGR_DIR}/{e2e_gnn}"

    if not os.path.exists(e2e_model_path):
        print(f"  WARNING: E2E model not found, skipping cross transfer")
    else:
        for test_bname, test_data in all_benchmarks:
            if test_bname == bname:
                continue
            print(f"\n  -> {bname[:18]} -> {test_bname}")
            sys.stdout.flush()
            cross_r = run_cross_transfer(
                train_bname=bname,
                test_bname=test_bname,
                test_data_path=test_data,
                e2e_model=e2e_model_path,
                hidden=hidden,
                layers=layers,
                gnn_dev=gnn_dev,
            )
            cross_results[test_bname] = cross_r if cross_r else {'status': 'FAILED'}

    results['cross'] = cross_results
    results['total_time'] = time.time() - t_total
    return results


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
        if name in SKIP:
            print(f"  Skipping: {name}")
            continue
        all_benchmarks.append((name, pt))

    print(f"\n{'='*70}")
    print(f"  DeepDGR Cross-Benchmark Transfer  --  {len(all_benchmarks)} benchmarks")
    print(f"  GPUs: {AVAILABLE_GPUS}")
    print(f"{'='*70}")
    for i, (name, _) in enumerate(all_benchmarks):
        h, l = get_gnn_config(name)
        size = "LARGE" if name in LARGE_BENCHMARKS else "small"
        print(f"  {i+1}. {name}  [{size} h={h} l={l}]")
    n = len(all_benchmarks)
    print(f"\n  epochs={GNN_EPOCHS}  e2e_iter={E2E_ITER}  lr_gnn={GNN_LR}  lr_e2e={E2E_LR}")
    print(f"  Auto GPU selection + OOM retry enabled")
    print(f"  Total cross pairs: {n} x {n-1} = {n*(n-1)}")
    print(f"{'='*70}\n")
    sys.stdout.flush()

    all_results = {}
    t_start = time.time()

    for i, (name, path) in enumerate(all_benchmarks):
        print(f"\n{'*'*70}")
        print(f"  [{i+1}/{len(all_benchmarks)}]  {name}")
        print(f"{'*'*70}")
        sys.stdout.flush()
        result = run_benchmark(name, path, all_benchmarks)
        if result:
            all_results[name] = result
            print(f"\n  [{name}] DONE in {result['total_time']:.1f}s")
        else:
            all_results[name] = {'status': 'FAILED'}
            print(f"\n  [{name}] FAILED")
        sys.stdout.flush()

    total_time = time.time() - t_start
    print(f"\n\n{'='*70}")
    print(f"  SAME-BENCHMARK RESULTS")
    print(f"{'='*70}")
    print(f"  {'Benchmark':<35s} {'SupGNN':>8s} {'E2E':>7s} {'E2E-DGR':>9s} {'Total':>8s}")
    print(f"  {'-'*35} {'-'*8} {'-'*7} {'-'*9} {'-'*8}")
    for name, r in all_results.items():
        if r.get('status') == 'FAILED':
            print(f"  {name:<35s}  FAILED")
            continue
        sup  = r.get('sup_gnn_time', float('nan'))
        e2e  = r.get('e2e_time',     float('nan'))
        edgr = r.get('e2e_dgr_time', float('nan'))
        tot  = r.get('total_time',   float('nan'))
        print(f"  {name:<35s} {sup:>7.0f}s {e2e:>6.0f}s {edgr:>8.0f}s {tot:>7.0f}s")

    print(f"\n\n{'='*70}")
    print(f"  CROSS-BENCHMARK TRANSFER MATRIX")
    print(f"  rows=train (E2E model source), cols=test benchmark")
    print(f"{'='*70}")
    bnames = [name for name, _ in all_benchmarks]
    short  = [n.replace('ispd18_','18_').replace('ispd19_','19_').replace('_metal5','') for n in bnames]
    print(f"  {'':18s}", end='')
    for s in short:
        print(f"  {s:>10s}", end='')
    print()
    print(f"  {'─'*18}", end='')
    for _ in short:
        print(f"  {'─'*10}", end='')
    print()
    for train_name in bnames:
        r = all_results.get(train_name, {})
        s_train = train_name.replace('ispd18_','18_').replace('ispd19_','19_').replace('_metal5','')
        print(f"  {s_train:<18s}", end='')
        for test_name in bnames:
            if test_name == train_name:
                print(f"  {'[same]':>10s}", end='')
            else:
                cross = r.get('cross', {}).get(test_name)
                if cross is None or cross.get('status') == 'FAILED':
                    print(f"  {'FAIL':>10s}", end='')
                else:
                    t = cross.get('total_time', float('nan'))
                    print(f"  {t:>9.0f}s", end='')
        print()

    print(f"\n  Total wall time: {total_time:.0f}s  ({total_time/60:.1f} min)")
    print(f"{'='*70}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()