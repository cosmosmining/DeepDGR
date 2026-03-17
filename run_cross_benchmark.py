#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR E2E Pipeline -- Run ALL benchmarks

Auto-detects available GPUs and retries on OOM by switching to
the GPU with the most free memory.

Usage:
    cd /home/chiungct/Differentiable-Global-Router
    nohup python3 -u run_all_e2e.py > run_all_e2e.log 2>&1 &
    echo "PID: $!"
    tail -f run_all_e2e.log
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

GNN_EPOCHS   = 5000
GNN_LR       = 0.003
E2E_ITER     = 5000
E2E_LR       = 0.005
DGR_BASELINE_ITER = 2000

SKIP = []
ONLY = [
    "ispd18_test5_metal5",
    "ispd18_test8_metal5",
    "ispd18_test10_metal5",
    "ispd19_test7_metal5",
    "ispd19_test8_metal5",
    "ispd19_test9_metal5",
]

# ── GPU management ─────────────────────────────────────────────────────────────

def get_available_gpus():
    """Return sorted list of valid GPU indices on this machine."""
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
    """Return free memory in MB for a GPU index."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_idx}",
             "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL).decode()
        return int(out.strip().split('\n')[0].strip())
    except:
        return 0

def pick_best_gpu(gpus, exclude=None):
    """Return GPU index with most free memory, optionally excluding one."""
    candidates = [g for g in gpus if g != exclude] if exclude is not None else gpus
    if not candidates:
        candidates = gpus
    best = max(candidates, key=get_free_memory_mb)
    free = get_free_memory_mb(best)
    print(f"[GPU] Selected cuda:{best} ({free} MB free)")
    sys.stdout.flush()
    return best

def is_oom(exit_code):
    """Non-zero exit with OOM-related exit code."""
    # Python OOM → exit 1, CUDA OOM → various non-zero codes
    return exit_code != 0  # we check stderr in run_with_gpu_retry

OOM_KEYWORDS = [
    "OutOfMemoryError", "CUDA out of memory", "out_of_memory",
    "invalid device ordinal", "CUDA error",
]

def cmd_replace_device(cmd, old_device, new_device):
    """Replace cuda:X with cuda:Y in a command string."""
    return re.sub(r'cuda:\d+', new_device, cmd)

# ── Run with OOM retry ─────────────────────────────────────────────────────────

AVAILABLE_GPUS = []  # filled in main()

def run(cmd, name, device_arg=None):
    """
    Run cmd. If it fails with OOM, automatically retry on the GPU
    with the most free memory. Tries each GPU at most once.
    device_arg: the current device string in cmd (e.g. 'cuda:4'), used for replacement.
    """
    global AVAILABLE_GPUS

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

        # Failed — check if OOM by scanning recent output isn't possible
        # with os.system, so we check exit code and assume OOM for CUDA errors
        # Extract current device from cmd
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
                current_cmd = cmd_replace_device(current_cmd, f"cuda:{current_gpu}", f"cuda:{next_gpu}")
                time.sleep(3)  # brief pause before retry
                continue

        print(f"\n[Pipeline] FAILED: {name}  (exit code {ret}, no more GPUs to try)")
        sys.stdout.flush()
        return False, dur, current_cmd


def get_gnn_config(bname):
    if bname in SMALL_BENCHMARKS:
        return 32, 2
    else:
        return 16, 3


def initial_devices():
    """Pick initial GNN and E2E devices from available GPUs."""
    gpus = AVAILABLE_GPUS
    if len(gpus) >= 2:
        # pick top 2 by free memory
        by_free = sorted(gpus, key=get_free_memory_mb, reverse=True)
        gnn_dev = f"cuda:{by_free[0]}"
        e2e_dev = f"cuda:{by_free[1]}"
    elif len(gpus) == 1:
        gnn_dev = f"cuda:{gpus[0]}"
        e2e_dev = f"cuda:{gpus[0]}"
    else:
        gnn_dev = "cuda:0"
        e2e_dev = "cuda:0"
    print(f"[GPU] Initial GNN device: {gnn_dev},  E2E device: {e2e_dev}")
    sys.stdout.flush()
    return gnn_dev, e2e_dev


def run_benchmark(bname, data_path):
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

    # ── Step 0: Build graph ───────────────────────────────────────────────────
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

    # ── Step 1: DGR baseline → teacher ───────────────────────────────────────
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

    # ── Step 2: Supervised GNN ────────────────────────────────────────────────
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
            f"[{bname}] Step 2: Supervised GNN (h={hidden} l={layers} epochs={GNN_EPOCHS})",
            device_arg=gnn_dev)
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
                        f"[{bname}] Step 2 FALLBACK: Supervised GNN (h=16 l=2)",
                        device_arg=gnn_dev)
                    if not ok: return None
                    results['sup_gnn_time'] = dur
                else:
                    print(f"  Fallback model exists: {sup_model}")
                    results['sup_gnn_time'] = 0
            else:
                return None
        else:
            results['sup_gnn_time'] = dur
            # update gnn_dev to whatever device succeeded
            m = re.search(r'cuda:\d+', last_cmd)
            if m: gnn_dev = m.group(0)
    else:
        print(f"  Supervised model already exists: {sup_model}")
        results['sup_gnn_time'] = 0

    # ── Step 3: E2E fine-tuning ───────────────────────────────────────────────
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
        f"[{bname}] Step 3: E2E Fine-tuning (h={hidden} l={layers} iters={E2E_ITER})",
        device_arg=e2e_dev)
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
                    f"[{bname}] Step 2 FALLBACK: Supervised GNN (h=16 l=2)",
                    device_arg=gnn_dev)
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
                f"[{bname}] Step 3 FALLBACK: E2E Fine-tuning (h=16 l=2)",
                device_arg=e2e_dev)
            if not ok: return None
    results['e2e_time'] = dur

    # ── Step 4: DGR with E2E warm-start ──────────────────────────────────────
    ok, dur, _ = run(
        f"python3 main_stochastic.py"
        f" --data_path {data_path}"
        f" --warmstart_file {e2e_warmstart}"
        f" --save_target {e2e_dgr_result}"
        f" --output_name {bname}_e2e_warmstart"
        f" --pattern_level 1",
        f"[{bname}] Step 4: DGR with E2E Warm-Start")
    if not ok: return None
    results['e2e_dgr_time'] = dur

    # ── Step 5: DGR with supervised warm-start (comparison) ──────────────────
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

    benchmarks = []
    for pt in pt_files:
        name = os.path.basename(pt).replace('.pt', '')
        if ONLY and name not in ONLY: continue
        if name in SKIP:
            print(f"  Skipping: {name}")
            continue
        benchmarks.append((name, pt))

    print(f"\n{'='*70}")
    print(f"  DeepDGR E2E Pipeline  --  {len(benchmarks)} benchmark(s)")
    print(f"  GPUs: {AVAILABLE_GPUS}")
    print(f"{'='*70}")
    for i, (name, _) in enumerate(benchmarks):
        h, l = get_gnn_config(name)
        size = "LARGE" if name in LARGE_BENCHMARKS else "small"
        print(f"  {i+1}. {name}  [{size} h={h} l={l}]")
    print(f"\n  epochs={GNN_EPOCHS}  e2e_iter={E2E_ITER}  lr_gnn={GNN_LR}  lr_e2e={E2E_LR}")
    print(f"  Auto GPU selection + OOM retry enabled")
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