#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_multi_gnn_lite.py  —  Flexible 2–5 benchmark GNN training for DeepDGR

Drop-in replacement for run_multi_gnn.py with:
  - Flexible benchmark selection (2–5 benchmarks via --benchmarks)
  - Uses deepdgr_gnn_multi_lite.py (AMP + grad checkpoint) to avoid OOM on 10 GB GPUs
  - Same experiment modes: A (single), B (leave-one-out), C (all-inclusive)
  - Same directory structure, same output format
  - No subsampling or accuracy-compromising changes

USAGE
─────
# Leave-one-out with 3 benchmarks:
python3 run_multi_gnn_lite.py --benchmarks 18_test5 18_test8 18_test10 --exp B

# All three experiments with 5 benchmarks:
python3 run_multi_gnn_lite.py --benchmarks 18_test5 18_test8 18_test10 19_test7 19_test8 --exp A B C

# Leave-one-out with all 6, custom epochs:
python3 run_multi_gnn_lite.py --benchmarks 18_test5 18_test8 18_test10 19_test7 19_test8 19_test9 --exp B --epochs 300

# Background with logging:
nohup python3 -u run_multi_gnn_lite.py --benchmarks 18_test5 18_test8 19_test7 --exp B > lite.log 2>&1 &
tail -f lite.log

BENCHMARK SHORT NAMES
─────────────────────
  18_test1  → ispd18_test1_metal5
  18_test5  → ispd18_test5_metal5
  19_test7  → ispd19_test7_metal5
  ... etc. (auto-expanded)
"""

import os
import sys
import time
import subprocess
import re
import argparse

# ── Config ────────────────────────────────────────────────────────────────────
DGR_DIR = "/home/chiungct/Differentiable-Global-Router"
MULTI_SCRIPT = f"{DGR_DIR}/deepdgr_gnn_multi_lite.py"
MAIN_STOCH   = f"{DGR_DIR}/main_stochastic.py"

# Defaults (overridable via CLI)
DEFAULT_HIDDEN  = 32
DEFAULT_LAYERS  = 2
DEFAULT_EPOCHS  = 500
DEFAULT_LR      = 3e-3
DEFAULT_DGR_ITER      = 2000
DEFAULT_PATTERN_LEVEL = 1

MULTI_DIR = f"{DGR_DIR}/multi_gnn"

# GPU / OOM retry
MIN_FREE_MB = 4000
OOM_MAX_RETRIES = 3
OOM_RETRY_DELAY = 30

# ── Benchmark name expansion ─────────────────────────────────────────────────
def expand_benchmark(short):
    """
    Expand short name to full benchmark name.
      18_test5  → ispd18_test5_metal5
      19_test7  → ispd19_test7_metal5
      ispd18_test5_metal5 → ispd18_test5_metal5  (already full)
    """
    if short.startswith('ispd'):
        return short  # already full
    m = re.match(r'(\d+)_(test\d+)', short)
    if m:
        return f"ispd{m.group(1)}_{m.group(2)}_metal5"
    # Try bare test name
    m = re.match(r'(test\d+)', short)
    if m:
        # Assume ispd18 if no year prefix
        return f"ispd18_{m.group(1)}_metal5"
    return short


def bench_short(b):
    """ispd18_test5_metal5 → 18_test5"""
    m = re.search(r'ispd(\d+)_(test\d+)', b)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    m = re.search(r'(test\d+)', b)
    return m.group(1) if m else b


# ── Paths ─────────────────────────────────────────────────────────────────────
def graph_path(b):
    return f"{DGR_DIR}/{b}_graph.pt"

def teacher_path(b):
    return f"{DGR_DIR}/{b}_teacher.npz"

def data_path(b):
    return f"{DGR_DIR}/cu-gr-2/run/{b}.pt"


# ── GPU helpers ───────────────────────────────────────────────────────────────
def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def get_gpu_free_memory():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"], text=True)
        gpus = []
        for r in out.strip().split('\n'):
            if r.strip():
                parts = r.split(',')
                gpus.append((int(parts[0]), int(parts[1].strip())))
        gpus.sort(key=lambda x: x[1], reverse=True)
        return gpus
    except Exception as e:
        log(f"  [WARN] nvidia-smi failed: {e}")
        return [(0, 0)]


def get_free_gpu():
    gpus = get_gpu_free_memory()
    if not gpus:
        return "cuda:0"
    log(f"  GPU memory status:")
    for idx, free_mb in gpus:
        marker = " ✓" if free_mb >= MIN_FREE_MB else " ✗ (low)"
        log(f"    GPU {idx}: {free_mb} MB free{marker}")
    for idx, free_mb in gpus:
        if free_mb >= MIN_FREE_MB:
            log(f"  → Selected GPU {idx} ({free_mb} MB free)")
            return f"cuda:{idx}"
    best_idx, best_free = gpus[0]
    log(f"  [WARN] No GPU ≥ {MIN_FREE_MB} MB. Using GPU {best_idx} ({best_free} MB)")
    return f"cuda:{best_idx}"


def pick_another_gpu(exclude_device):
    exclude_idx = int(exclude_device.split(':')[-1]) if 'cuda' in exclude_device else -1
    gpus = get_gpu_free_memory()
    for idx, free_mb in gpus:
        if idx != exclude_idx and free_mb >= MIN_FREE_MB:
            log(f"  → Switching to GPU {idx} ({free_mb} MB free)")
            return f"cuda:{idx}"
    for idx, free_mb in gpus:
        if free_mb >= MIN_FREE_MB:
            return f"cuda:{idx}"
    if gpus:
        return f"cuda:{gpus[0][0]}"
    return exclude_device


def is_oom_error(text):
    if not isinstance(text, str):
        return False
    patterns = ["CUDA out of memory", "OutOfMemoryError",
                "CUDA error: out of memory", "torch.cuda.OutOfMemoryError"]
    for pat in patterns:
        if pat.lower() in text.lower():
            return True
    return False


# ── Command runner ────────────────────────────────────────────────────────────
def run_cmd(cmd, tag, skip_if_exists=None):
    if skip_if_exists and os.path.exists(skip_if_exists):
        log(f"  SKIP (exists): {tag}")
        return True, 0.0, ""

    log(f"\n{'='*65}")
    log(f"  {tag}")
    log(f"  CMD: {cmd[:150]}{'...' if len(cmd)>150 else ''}")
    log(f"{'='*65}")
    t0 = time.time()

    proc = subprocess.Popen(cmd, shell=True, stdout=sys.stdout,
                            stderr=subprocess.PIPE, text=True)
    _, stderr_text = proc.communicate()
    dur = time.time() - t0
    ok = (proc.returncode == 0)

    if ok:
        log(f"  ✓ done ({dur:.0f}s)")
    else:
        log(f"  ✗ FAILED (exit {proc.returncode})")
        if stderr_text:
            for line in stderr_text.strip().split('\n')[-10:]:
                log(f"    stderr: {line}")

    return ok, dur, stderr_text


def run_gnn_with_retry(train_benchmarks, test_benchmark, tag,
                       model_out, warmstart_out, device, args):
    """Run deepdgr_gnn_multi_lite.py with OOM retry."""
    current_device = device

    for attempt in range(1, OOM_MAX_RETRIES + 1):
        if attempt > 1:
            log(f"  [RETRY {attempt}/{OOM_MAX_RETRIES}] on {current_device}")

        train_graphs  = " ".join(graph_path(b)   for b in train_benchmarks)
        train_targets = " ".join(teacher_path(b) for b in train_benchmarks)

        cmd = (
            f"cd {DGR_DIR} && python3 {MULTI_SCRIPT}"
            f" --train_graphs  {train_graphs}"
            f" --train_targets {train_targets}"
            f" --test_graph    {graph_path(test_benchmark)}"
            f" --test_target   {teacher_path(test_benchmark)}"
            f" --hidden  {args.hidden}"
            f" --layers  {args.layers}"
            f" --epochs  {args.epochs}"
            f" --lr      {args.lr}"
            f" --export_dgr {warmstart_out}"
            f" --save_model {model_out}"
            f" --device  {current_device}"
            f" --log_every {args.log_every}"
            f" --normalize 1"
        )

        ok, dur, stderr_text = run_cmd(cmd, f"{tag} (attempt {attempt})",
                                       skip_if_exists=warmstart_out)
        if ok:
            return True, dur, current_device

        if is_oom_error(stderr_text):
            log(f"  [OOM] on {current_device}!")
            if attempt < OOM_MAX_RETRIES:
                for f in [model_out, warmstart_out]:
                    if os.path.exists(f):
                        os.remove(f)
                log(f"    Waiting {OOM_RETRY_DELAY}s...")
                time.sleep(OOM_RETRY_DELAY)
                new_dev = pick_another_gpu(current_device)
                if new_dev != current_device:
                    log(f"    Switching: {current_device} → {new_dev}")
                    current_device = new_dev
            else:
                log(f"  [OOM] All {OOM_MAX_RETRIES} attempts failed.")
                return False, dur, current_device
        else:
            log(f"  [ERROR] Non-OOM failure, not retrying.")
            return False, dur, current_device

    return False, 0.0, current_device


def run_dgr_with_retry(benchmark, warmstart, result_out, label, device, args):
    """Run DGR with OOM retry."""
    current_device = device

    for attempt in range(1, OOM_MAX_RETRIES + 1):
        if attempt > 1:
            log(f"  [RETRY {attempt}/{OOM_MAX_RETRIES}] DGR on {current_device}")

        gpu_id = current_device.split(':')[-1] if 'cuda' in current_device else '0'
        cmd = (
            f"cd {DGR_DIR} && python3 {MAIN_STOCH}"
            f" --data_path    {data_path(benchmark)}"
            f" --warmstart_file {warmstart}"
            f" --save_target  {result_out}"
            f" --output_name  {label}"
            f" --iter         {args.dgr_iter}"
            f" --pattern_level {args.pattern_level}"
            f" --device       {gpu_id}"
        )

        ok, dur, stderr_text = run_cmd(cmd, f"DGR [{label}] (attempt {attempt})",
                                       skip_if_exists=result_out)
        if ok:
            return True, dur, current_device

        if is_oom_error(stderr_text):
            if attempt < OOM_MAX_RETRIES:
                if os.path.exists(result_out):
                    os.remove(result_out)
                time.sleep(OOM_RETRY_DELAY)
                new_dev = pick_another_gpu(current_device)
                if new_dev != current_device:
                    current_device = new_dev
            else:
                return False, dur, current_device
        else:
            return False, dur, current_device

    return False, 0.0, current_device


# ── Experiments ───────────────────────────────────────────────────────────────
def exp_a_single(benchmarks, device, args):
    log("\n" + "█"*65)
    log("  EXP A: Single-benchmark (normalized baseline)")
    log("█"*65)

    results = {}
    for b in benchmarks:
        short = bench_short(b)
        prefix = f"{MULTI_DIR}/expA_{short}"
        model_out     = f"{prefix}_model.pth"
        warmstart_out = f"{prefix}_warmstart.npz"
        dgr_result    = f"{prefix}_dgr.npz"

        log(f"\n  [{short}] Train on {short} → eval on {short}")
        current_device = get_free_gpu()

        ok, t1, current_device = run_gnn_with_retry(
            [b], b, f"ExpA GNN [{short}→{short}]",
            model_out, warmstart_out, current_device, args)
        if not ok:
            results[short] = {'status': 'GNN_FAILED'}
            continue

        ok, t2, _ = run_dgr_with_retry(
            b, warmstart_out, dgr_result,
            f"multi_expA_{short}", current_device, args)
        results[short] = {
            'status': 'ok' if ok else 'DGR_FAILED',
            'gnn_time': t1, 'dgr_time': t2,
        }
    return results


def exp_b_leave_one_out(benchmarks, device, args):
    log("\n" + "█"*65)
    log("  EXP B: Leave-One-Out — multi-benchmark → zero-shot transfer")
    log("█"*65)

    results = {}
    for b in benchmarks:
        short = bench_short(b)
        train_set = [x for x in benchmarks if x != b]
        train_shorts = "+".join(bench_short(x) for x in train_set)

        prefix = f"{MULTI_DIR}/expB_train{len(train_set)}_test{short}"
        model_out     = f"{prefix}_model.pth"
        warmstart_out = f"{prefix}_warmstart.npz"
        dgr_result    = f"{prefix}_dgr.npz"

        log(f"\n  [{short}] Train on [{train_shorts}] → eval on {short}")
        current_device = get_free_gpu()

        ok, t1, current_device = run_gnn_with_retry(
            train_set, b, f"ExpB GNN [all-{short}→{short}]",
            model_out, warmstart_out, current_device, args)
        if not ok:
            results[short] = {'status': 'GNN_FAILED'}
            continue

        ok, t2, _ = run_dgr_with_retry(
            b, warmstart_out, dgr_result,
            f"multi_expB_{short}", current_device, args)
        results[short] = {
            'status': 'ok' if ok else 'DGR_FAILED',
            'gnn_time': t1, 'dgr_time': t2,
            'train_set': train_shorts,
        }
    return results


def exp_c_all_inclusive(benchmarks, device, args):
    log("\n" + "█"*65)
    log("  EXP C: All-inclusive — train on all → eval on each")
    log("█"*65)

    results = {}
    for b in benchmarks:
        short = bench_short(b)
        prefix = f"{MULTI_DIR}/expC_allN_test{short}"
        model_out     = f"{prefix}_model.pth"
        warmstart_out = f"{prefix}_warmstart.npz"
        dgr_result    = f"{prefix}_dgr.npz"

        log(f"\n  [{short}] Train on ALL → eval on {short}")
        current_device = get_free_gpu()

        ok, t1, current_device = run_gnn_with_retry(
            benchmarks, b, f"ExpC GNN [all→{short}]",
            model_out, warmstart_out, current_device, args)
        if not ok:
            results[short] = {'status': 'GNN_FAILED'}
            continue

        ok, t2, _ = run_dgr_with_retry(
            b, warmstart_out, dgr_result,
            f"multi_expC_{short}", current_device, args)
        results[short] = {
            'status': 'ok' if ok else 'DGR_FAILED',
            'gnn_time': t1, 'dgr_time': t2,
        }
    return results


# ── Summary ───────────────────────────────────────────────────────────────────
def print_summary(exp_results, exp_name):
    log(f"\n{'─'*65}")
    log(f"  SUMMARY: {exp_name}")
    log(f"{'─'*65}")
    log(f"  {'Benchmark':<20}  {'Status':<12}  {'GNN(s)':>7}  {'DGR(s)':>7}")
    log(f"  {'─'*20}  {'─'*12}  {'─'*7}  {'─'*7}")
    for short, r in exp_results.items():
        status = r.get('status', '?')
        gnn_t  = r.get('gnn_time', float('nan'))
        dgr_t  = r.get('dgr_time', float('nan'))
        log(f"  {short:<20}  {status:<12}  {gnn_t:>7.0f}  {dgr_t:>7.0f}")


# ── Main ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description='Flexible multi-benchmark GNN experiments (memory-safe)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:
  # LOO with 3 benchmarks:
  python3 run_multi_gnn_lite.py --benchmarks 18_test5 18_test8 18_test10 --exp B

  # All experiments with 5 benchmarks, 300 epochs:
  python3 run_multi_gnn_lite.py --benchmarks 18_test5 18_test8 18_test10 19_test7 19_test8 \\
    --exp A B C --epochs 300

  # Background:
  nohup python3 -u run_multi_gnn_lite.py --benchmarks 18_test5 18_test8 19_test7 \\
    --exp B > lite.log 2>&1 &
""")
    p.add_argument('--benchmarks', nargs='+', required=True,
                   help='2–6 benchmark short names, e.g. 18_test5 19_test7')
    p.add_argument('--exp', nargs='+', default=['B'],
                   choices=['A', 'B', 'C'],
                   help='Which experiments to run (default: B)')
    p.add_argument('--hidden',  type=int,   default=DEFAULT_HIDDEN)
    p.add_argument('--layers',  type=int,   default=DEFAULT_LAYERS)
    p.add_argument('--epochs',  type=int,   default=DEFAULT_EPOCHS)
    p.add_argument('--lr',      type=float, default=DEFAULT_LR)
    p.add_argument('--dgr_iter',      type=int, default=DEFAULT_DGR_ITER)
    p.add_argument('--pattern_level', type=int, default=DEFAULT_PATTERN_LEVEL)
    p.add_argument('--log_every', type=int, default=200)
    return p.parse_args()


def main():
    args = parse_args()

    # Expand benchmark names
    benchmarks = [expand_benchmark(b) for b in args.benchmarks]
    shorts = [bench_short(b) for b in benchmarks]

    if len(benchmarks) < 2:
        print("[ERROR] Need at least 2 benchmarks. Got:", args.benchmarks)
        sys.exit(1)

    os.makedirs(MULTI_DIR, exist_ok=True)

    log("=" * 65)
    log("  run_multi_gnn_lite.py  —  Memory-Safe Multi-Benchmark GNN")
    log("=" * 65)
    log(f"  Benchmarks ({len(benchmarks)}):  {shorts}")
    log(f"  Experiments: {args.exp}")
    log(f"  GNN config:  hidden={args.hidden}  layers={args.layers}  "
        f"epochs={args.epochs}  lr={args.lr}")
    log(f"  DGR config:  iter={args.dgr_iter}  pattern={args.pattern_level}")
    log(f"  Output dir:  {MULTI_DIR}")
    log(f"  OOM retry:   max={OOM_MAX_RETRIES}  delay={OOM_RETRY_DELAY}s  "
        f"min_free={MIN_FREE_MB}MB")
    log(f"  Memory:      AMP=True  grad_checkpoint=True  grad_accum=True")

    # Check prerequisites
    missing = []
    for b in benchmarks:
        if not os.path.exists(graph_path(b)):
            missing.append(f"  MISSING graph:   {graph_path(b)}")
        if not os.path.exists(teacher_path(b)):
            missing.append(f"  MISSING teacher: {teacher_path(b)}")
    if missing:
        log("[ERROR] Missing prerequisite files:")
        for m in missing:
            print(m)
        log("  → Run run_all_e2e.py Steps 0-1 first.")
        sys.exit(1)
    log(f"Prerequisites OK — {len(benchmarks)} benchmarks ready.")

    # Check lite script exists
    if not os.path.exists(MULTI_SCRIPT):
        log(f"[ERROR] {MULTI_SCRIPT} not found!")
        log(f"  → Copy deepdgr_gnn_multi_lite.py to {DGR_DIR}/")
        sys.exit(1)

    device = get_free_gpu()
    log(f"\n  Initial GPU: {device}")

    t_start = time.time()
    all_results = {}

    if 'A' in args.exp:
        r = exp_a_single(benchmarks, device, args)
        all_results['A_single'] = r
        print_summary(r, "Exp A: Single-benchmark")

    if 'B' in args.exp:
        r = exp_b_leave_one_out(benchmarks, device, args)
        all_results['B_loo'] = r
        print_summary(r, "Exp B: Leave-One-Out")

    if 'C' in args.exp:
        r = exp_c_all_inclusive(benchmarks, device, args)
        all_results['C_all'] = r
        print_summary(r, "Exp C: All-inclusive")

    total = time.time() - t_start
    log(f"\n  Total wall time: {total:.0f}s ({total/60:.1f} min)")

    # Final comparison
    log("\n" + "=" * 65)
    log("  FINAL COMPARISON TABLE")
    log("=" * 65)
    log(f"  {'Benchmark':<12}  {'ExpA:single':>12}  {'ExpB:LOO':>10}  {'ExpC:all':>10}")
    log(f"  {'─'*12}  {'─'*12}  {'─'*10}  {'─'*10}")
    for b in benchmarks:
        short = bench_short(b)
        a  = all_results.get('A_single', {}).get(short, {}).get('status', 'skip')
        b_ = all_results.get('B_loo',    {}).get(short, {}).get('status', 'skip')
        c  = all_results.get('C_all',    {}).get(short, {}).get('status', 'skip')
        log(f"  {short:<12}  {a:>12}  {b_:>10}  {c:>10}")

    log(f"\n  DGR results in: {MULTI_DIR}/exp[ABC]_*_dgr.npz")
    log("=" * 65)


if __name__ == '__main__':
    main()
