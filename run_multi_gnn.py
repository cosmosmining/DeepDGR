#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_multi_gnn.py  —  Multi-benchmark GNN training experiments for DeepDGR

EXPERIMENTS THIS RUNS
──────────────────────
For each benchmark B in {ispd18_test1, test2, ..., test10, ispd19_test8, test9}:

  Exp A — Single-benchmark (baseline, same as existing pipeline):
    Train on B only → apply to B
    → tells you the baseline per-benchmark GNN quality

  Exp B — Leave-one-out (cross-benchmark transfer WITH multi-training):
    Train on ALL benchmarks EXCEPT B → apply to B
    → this is the key experiment: can training on 5 teach the model to route B?

  Exp C — All-inclusive (upper bound):
    Train on ALL benchmarks INCLUDING B → apply to B
    → upper bound: how good can multi-training be when the target is included?

HOW THIS DIFFERS FROM run_cross_benchmark.py
─────────────────────────────────────────────
run_cross_benchmark.py:
  - Trains on ONE benchmark (e.g. test10) using gnn_aligned
  - Applies zero-shot to another (test5) WITHOUT feature normalization
  - Fails because feature scales are incompatible

run_multi_gnn.py (this script):
  - Uses deepdgr_gnn_multi.py which applies per-graph feature normalization
  - Trains on MULTIPLE benchmarks simultaneously
  - The GNN learns routing patterns that generalize across grids/scales
  - Much more likely to transfer successfully

PREREQUISITES
─────────────
1. run_all_e2e.py must have completed Steps 0-1 for all benchmarks
   (i.e., graph .pt files and teacher .npz files must exist)
2. deepdgr_gnn_multi.py must be in DGR_DIR

USAGE
─────
cd /home/chiungct/Differentiable-Global-Router
nohup python3 -u run_multi_gnn.py > run_multi_gnn.log 2>&1 &
tail -f run_multi_gnn.log
"""

import os
import sys
import time
import subprocess
import re

# ── Config ────────────────────────────────────────────────────────────────────
DGR_DIR = "/home/chiungct/Differentiable-Global-Router"
RUN_DIR = DGR_DIR  # all files in DGR_DIR root
GUIDE_DIR = f"{DGR_DIR}/CUGR2_guide"
BENCH_DIR = f"{DGR_DIR}/cu-gr-2/benchmark/test"

MULTI_SCRIPT = f"{DGR_DIR}/deepdgr_gnn_multi.py"
MAIN_STOCH   = f"{DGR_DIR}/main_stochastic.py"

# GNN settings
HIDDEN  = 32
LAYERS  = 2
EPOCHS  = 500
LR      = 3e-3

DGR_ITER      = 2000
PATTERN_LEVEL = 1

# Experiments to run: set to False to skip
RUN_EXP_A = False   # single-benchmark (baseline comparison)
RUN_EXP_B = True   # leave-one-out (main experiment)
RUN_EXP_C = False  # all-inclusive (optional upper bound, slow)

# Benchmarks
BENCHMARKS = [
    "ispd18_test5_metal5",
    "ispd18_test8_metal5",
    "ispd18_test10_metal5",
    "ispd19_test7_metal5",
    "ispd19_test8_metal5",
    "ispd19_test9_metal5",
]

# Output directory for multi-gnn files
MULTI_DIR = f"{DGR_DIR}/multi_gnn"

# GPU / OOM retry settings
MIN_FREE_MB = 4000       # minimum free GPU memory (MB) to consider a GPU usable
OOM_MAX_RETRIES = 3      # max retries per task on OOM
OOM_RETRY_DELAY = 30     # seconds to wait before retrying after OOM

# ── GPU selection (with memory threshold) ─────────────────────────────────────
def get_gpu_free_memory():
    """Return list of (gpu_index, free_memory_MB) sorted by free memory descending."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            text=True)
        gpus = []
        for r in out.strip().split('\n'):
            if r.strip():
                parts = r.split(',')
                idx = int(parts[0])
                free_mb = int(parts[1].strip())
                gpus.append((idx, free_mb))
        # Sort by free memory descending
        gpus.sort(key=lambda x: x[1], reverse=True)
        return gpus
    except Exception as e:
        log(f"  [WARN] nvidia-smi failed: {e}")
        return [(0, 0)]


def get_free_gpu(min_free_mb=MIN_FREE_MB):
    """Pick GPU with most free memory that meets the minimum threshold."""
    gpus = get_gpu_free_memory()
    if not gpus:
        log("  [WARN] No GPUs detected, defaulting to cuda:0")
        return "cuda:0"

    log(f"  GPU memory status:")
    for idx, free_mb in gpus:
        marker = " ✓" if free_mb >= min_free_mb else " ✗ (low)"
        log(f"    GPU {idx}: {free_mb} MB free{marker}")

    # Pick the GPU with the most free memory that meets threshold
    for idx, free_mb in gpus:
        if free_mb >= min_free_mb:
            log(f"  → Selected GPU {idx} ({free_mb} MB free)")
            return f"cuda:{idx}"

    # Fallback: pick the one with most free memory even if below threshold
    best_idx, best_free = gpus[0]
    log(f"  [WARN] No GPU has >= {min_free_mb} MB free. "
        f"Using GPU {best_idx} ({best_free} MB free) anyway.")
    return f"cuda:{best_idx}"


def pick_another_gpu(exclude_device):
    """Try to find a different GPU with enough memory, excluding the given device."""
    exclude_idx = int(exclude_device.split(':')[-1]) if 'cuda' in exclude_device else -1
    gpus = get_gpu_free_memory()

    for idx, free_mb in gpus:
        if idx != exclude_idx and free_mb >= MIN_FREE_MB:
            log(f"  → Switching to GPU {idx} ({free_mb} MB free)")
            return f"cuda:{idx}"

    # If no other GPU qualifies, re-check if the original one freed up memory
    for idx, free_mb in gpus:
        if free_mb >= MIN_FREE_MB:
            log(f"  → Re-using GPU {idx} ({free_mb} MB free) after cooldown")
            return f"cuda:{idx}"

    # Last resort: GPU with most free memory
    if gpus:
        best_idx, best_free = gpus[0]
        log(f"  [WARN] No GPU has >= {MIN_FREE_MB} MB free. "
            f"Best available: GPU {best_idx} ({best_free} MB free)")
        return f"cuda:{best_idx}"

    return exclude_device


def is_oom_error(cmd_output_or_exitcode, cmd_str=""):
    """
    Detect OOM from exit code or by checking for common OOM error patterns.
    We run commands via os.system which doesn't capture output, so we also
    check stderr by running via subprocess for better detection.
    """
    # Non-zero exit code is a prerequisite
    if isinstance(cmd_output_or_exitcode, int) and cmd_output_or_exitcode == 0:
        return False
    # If we have string output, check for OOM patterns
    if isinstance(cmd_output_or_exitcode, str):
        oom_patterns = [
            "CUDA out of memory",
            "OutOfMemoryError",
            "CUDA error: out of memory",
            "RuntimeError: CUDA",
            "torch.cuda.OutOfMemoryError",
            "allocate",  # partial match for allocation failure messages
        ]
        for pat in oom_patterns:
            if pat.lower() in cmd_output_or_exitcode.lower():
                return True
    return False


# ── Helpers ───────────────────────────────────────────────────────────────────
def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def bench_short(b):
    """ispd18_test1_metal5 → 18_test1,  ispd19_test9_metal5 → 19_test9"""
    m = re.search(r'ispd(\d+)_(test\d+)', b)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    m = re.search(r'(test\d+)', b)
    return m.group(1) if m else b


def graph_path(b):
    return f"{DGR_DIR}/{b}_graph.pt"

def teacher_path(b):
    return f"{DGR_DIR}/{b}_teacher.npz"

def data_path(b):
    return f"{DGR_DIR}/cu-gr-2/run/{b}.pt"


def check_prerequisites():
    """Check that graph and teacher files exist for all benchmarks."""
    missing = []
    for b in BENCHMARKS:
        if not os.path.exists(graph_path(b)):
            missing.append(f"  MISSING graph:   {graph_path(b)}")
        if not os.path.exists(teacher_path(b)):
            missing.append(f"  MISSING teacher: {teacher_path(b)}")
    if missing:
        log("[ERROR] Missing prerequisite files:")
        for m in missing:
            print(m)
        log("  → Please run run_all_e2e.py Steps 0-1 first.")
        return False
    log(f"Prerequisites OK — {len(BENCHMARKS)} benchmarks ready.")
    return True


def run_cmd(cmd, tag, skip_if_exists=None):
    """Run a shell command via subprocess, capturing output for OOM detection.
    Returns (ok, duration, stderr_text)."""
    if skip_if_exists and os.path.exists(skip_if_exists):
        log(f"  SKIP (exists): {tag}")
        return True, 0.0, ""

    log(f"\n{'='*65}")
    log(f"  {tag}")
    log(f"  CMD: {cmd[:120]}{'...' if len(cmd)>120 else ''}")
    log(f"{'='*65}")
    t0 = time.time()

    # Use subprocess to capture stderr for OOM detection
    proc = subprocess.Popen(
        cmd, shell=True,
        stdout=sys.stdout,  # stream stdout in real time
        stderr=subprocess.PIPE,
        text=True,
    )
    _, stderr_text = proc.communicate()
    ret = proc.returncode
    dur = time.time() - t0

    ok = (ret == 0)
    if ok:
        log(f"  ✓ done ({dur:.0f}s)")
    else:
        log(f"  ✗ FAILED (exit {ret})")
        if stderr_text:
            # Print last few lines of stderr for debugging
            stderr_lines = stderr_text.strip().split('\n')
            tail = stderr_lines[-10:]
            for line in tail:
                log(f"    stderr: {line}")

    return ok, dur, stderr_text


def run_gnn_multi_with_retry(train_benchmarks, test_benchmark, tag,
                             model_out, warmstart_out, device):
    """Run deepdgr_gnn_multi.py with OOM retry logic.
    On OOM, switches GPU and retries up to OOM_MAX_RETRIES times."""
    current_device = device

    for attempt in range(1, OOM_MAX_RETRIES + 1):
        if attempt > 1:
            log(f"  [RETRY {attempt}/{OOM_MAX_RETRIES}] "
                f"Retrying on {current_device} after OOM...")

        train_graphs  = " ".join(graph_path(b)   for b in train_benchmarks)
        train_targets = " ".join(teacher_path(b) for b in train_benchmarks)

        cmd = (
            f"cd {DGR_DIR} && python3 {MULTI_SCRIPT}"
            f" --train_graphs  {train_graphs}"
            f" --train_targets {train_targets}"
            f" --test_graph    {graph_path(test_benchmark)}"
            f" --test_target   {teacher_path(test_benchmark)}"
            f" --hidden  {HIDDEN}"
            f" --layers  {LAYERS}"
            f" --epochs  {EPOCHS}"
            f" --lr      {LR}"
            f" --export_dgr {warmstart_out}"
            f" --save_model {model_out}"
            f" --device  {current_device}"
            f" --log_every 200"
            f" --normalize 1"
        )

        ok, dur, stderr_text = run_cmd(cmd, f"{tag} (attempt {attempt})",
                                       skip_if_exists=warmstart_out)

        if ok:
            return True, dur, current_device

        # Check if it was an OOM error
        if is_oom_error(stderr_text):
            log(f"  [OOM] CUDA out of memory detected on {current_device}!")

            if attempt < OOM_MAX_RETRIES:
                # Remove any partial output files
                for f in [model_out, warmstart_out]:
                    if os.path.exists(f):
                        os.remove(f)
                        log(f"    Removed partial file: {f}")

                log(f"    Waiting {OOM_RETRY_DELAY}s before retry...")
                time.sleep(OOM_RETRY_DELAY)

                # Try to find a different/better GPU
                new_device = pick_another_gpu(current_device)
                if new_device != current_device:
                    log(f"    Switching GPU: {current_device} → {new_device}")
                    current_device = new_device
                else:
                    log(f"    No better GPU available, retrying on {current_device}")
            else:
                log(f"  [OOM] All {OOM_MAX_RETRIES} attempts failed due to OOM.")
                return False, dur, current_device
        else:
            # Non-OOM failure — don't retry
            log(f"  [ERROR] Non-OOM failure, not retrying.")
            return False, dur, current_device

    return False, 0.0, current_device


def run_dgr_with_retry(benchmark, warmstart, result_out, label, device):
    """Run DGR with OOM retry logic."""
    current_device = device

    for attempt in range(1, OOM_MAX_RETRIES + 1):
        if attempt > 1:
            log(f"  [RETRY {attempt}/{OOM_MAX_RETRIES}] "
                f"Retrying DGR on {current_device} after OOM...")

        gpu_id = current_device.split(':')[-1] if 'cuda' in current_device else '0'
        cmd = (
            f"cd {DGR_DIR} && python3 {MAIN_STOCH}"
            f" --data_path    {data_path(benchmark)}"
            f" --warmstart_file {warmstart}"
            f" --save_target  {result_out}"
            f" --output_name  {label}"
            f" --iter         {DGR_ITER}"
            f" --pattern_level {PATTERN_LEVEL}"
            f" --device       {gpu_id}"
        )

        ok, dur, stderr_text = run_cmd(cmd, f"DGR [{label}] (attempt {attempt})",
                                       skip_if_exists=result_out)

        if ok:
            return True, dur, current_device

        if is_oom_error(stderr_text):
            log(f"  [OOM] CUDA out of memory during DGR on {current_device}!")

            if attempt < OOM_MAX_RETRIES:
                if os.path.exists(result_out):
                    os.remove(result_out)
                    log(f"    Removed partial file: {result_out}")

                log(f"    Waiting {OOM_RETRY_DELAY}s before retry...")
                time.sleep(OOM_RETRY_DELAY)

                new_device = pick_another_gpu(current_device)
                if new_device != current_device:
                    log(f"    Switching GPU: {current_device} → {new_device}")
                    current_device = new_device
                else:
                    log(f"    No better GPU available, retrying on {current_device}")
            else:
                log(f"  [OOM] All {OOM_MAX_RETRIES} attempts failed due to OOM.")
                return False, dur, current_device
        else:
            log(f"  [ERROR] Non-OOM failure, not retrying.")
            return False, dur, current_device

    return False, 0.0, current_device


# ── Experiment A: single-benchmark baseline ───────────────────────────────────
def exp_a_single(device):
    """
    Train on ONE benchmark, apply to the SAME benchmark.
    This is essentially what run_all_e2e.py already does for the supervised step,
    but now using per-graph normalization (should give similar or better results).
    """
    log("\n" + "█"*65)
    log("  EXP A: Single-benchmark (normalized) — baseline comparison")
    log("█"*65)

    current_device = device
    results = {}
    for b in BENCHMARKS:
        short = bench_short(b)
        prefix = f"{MULTI_DIR}/expA_{short}"
        model_out     = f"{prefix}_model.pth"
        warmstart_out = f"{prefix}_warmstart.npz"
        dgr_result    = f"{prefix}_dgr.npz"

        log(f"\n  [{short}] Training on {short} → eval on {short}")

        # Re-check GPU before each benchmark
        current_device = get_free_gpu()

        ok, t1, current_device = run_gnn_multi_with_retry(
            train_benchmarks=[b],
            test_benchmark=b,
            tag=f"ExpA GNN [{short}→{short}]",
            model_out=model_out,
            warmstart_out=warmstart_out,
            device=current_device,
        )
        if not ok:
            results[short] = {'status': 'GNN_FAILED'}
            continue

        ok, t2, current_device = run_dgr_with_retry(
            b, warmstart_out, dgr_result,
            f"multi_expA_{short}", current_device)
        results[short] = {
            'status': 'ok' if ok else 'DGR_FAILED',
            'gnn_time': t1, 'dgr_time': t2,
            'dgr_result': dgr_result,
        }

    return results


# ── Experiment B: leave-one-out ────────────────────────────────────────────────
def exp_b_leave_one_out(device):
    """
    For each benchmark B:
      Train on ALL OTHER benchmarks → apply to B (zero-shot cross-benchmark transfer)

    This is the core experiment testing whether the multi-trained GNN
    generalizes to unseen benchmarks.
    """
    log("\n" + "█"*65)
    log("  EXP B: Leave-One-Out — multi-benchmark → zero-shot transfer")
    log("█"*65)

    current_device = device
    results = {}
    for b in BENCHMARKS:
        short = bench_short(b)
        train_set = [x for x in BENCHMARKS if x != b]
        train_shorts = "+".join(bench_short(x) for x in train_set)

        prefix = f"{MULTI_DIR}/expB_train{len(train_set)}_test{short}"
        model_out     = f"{prefix}_model.pth"
        warmstart_out = f"{prefix}_warmstart.npz"
        dgr_result    = f"{prefix}_dgr.npz"

        log(f"\n  [{short}] Train on [{train_shorts}] → eval on {short}")

        # Re-check GPU before each benchmark
        current_device = get_free_gpu()

        ok, t1, current_device = run_gnn_multi_with_retry(
            train_benchmarks=train_set,
            test_benchmark=b,
            tag=f"ExpB GNN [all-{short}→{short}]",
            model_out=model_out,
            warmstart_out=warmstart_out,
            device=current_device,
        )
        if not ok:
            results[short] = {'status': 'GNN_FAILED'}
            continue

        ok, t2, current_device = run_dgr_with_retry(
            b, warmstart_out, dgr_result,
            f"multi_expB_{short}", current_device)
        results[short] = {
            'status': 'ok' if ok else 'DGR_FAILED',
            'gnn_time': t1, 'dgr_time': t2,
            'dgr_result': dgr_result,
            'train_set': train_shorts,
        }

    return results


# ── Experiment C: all-inclusive ────────────────────────────────────────────────
def exp_c_all_inclusive(device):
    """
    Train on ALL benchmarks (including target) → apply to each.
    Upper bound: what if the model sees all benchmarks during training?
    """
    log("\n" + "█"*65)
    log("  EXP C: All-inclusive — train on all → eval on each")
    log("█"*65)

    # Train one shared model on ALL benchmarks
    # Export warm-start for each benchmark
    current_device = device
    results = {}
    for b in BENCHMARKS:
        short = bench_short(b)
        prefix = f"{MULTI_DIR}/expC_allN_test{short}"
        model_out     = f"{prefix}_model.pth"
        warmstart_out = f"{prefix}_warmstart.npz"
        dgr_result    = f"{prefix}_dgr.npz"

        log(f"\n  [{short}] Train on ALL → eval on {short}")

        # Re-check GPU before each benchmark
        current_device = get_free_gpu()

        ok, t1, current_device = run_gnn_multi_with_retry(
            train_benchmarks=BENCHMARKS,   # all including test
            test_benchmark=b,
            tag=f"ExpC GNN [all→{short}]",
            model_out=model_out,
            warmstart_out=warmstart_out,
            device=current_device,
        )
        if not ok:
            results[short] = {'status': 'GNN_FAILED'}
            continue

        ok, t2, current_device = run_dgr_with_retry(
            b, warmstart_out, dgr_result,
            f"multi_expC_{short}", current_device)
        results[short] = {
            'status': 'ok' if ok else 'DGR_FAILED',
            'gnn_time': t1, 'dgr_time': t2,
            'dgr_result': dgr_result,
        }

    return results


# ── Summary ────────────────────────────────────────────────────────────────────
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


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(MULTI_DIR, exist_ok=True)

    log("=" * 65)
    log("  run_multi_gnn.py  —  DeepDGR Multi-Benchmark GNN Training")
    log("=" * 65)
    log(f"  Benchmarks:  {[bench_short(b) for b in BENCHMARKS]}")
    log(f"  GNN config:  hidden={HIDDEN}  layers={LAYERS}  "
        f"epochs={EPOCHS}  lr={LR}")
    log(f"  DGR config:  iter={DGR_ITER}  pattern={PATTERN_LEVEL}")
    log(f"  Output dir:  {MULTI_DIR}")
    log(f"  Exp A (single):        {RUN_EXP_A}")
    log(f"  Exp B (leave-one-out): {RUN_EXP_B}")
    log(f"  Exp C (all-inclusive): {RUN_EXP_C}")
    log(f"  OOM retry:  max_retries={OOM_MAX_RETRIES}  "
        f"retry_delay={OOM_RETRY_DELAY}s  min_free_mb={MIN_FREE_MB}")

    if not check_prerequisites():
        sys.exit(1)

    # Copy multi script to DGR_DIR so it can be run from there
    src_script = os.path.join(os.path.dirname(__file__), 'deepdgr_gnn_multi.py')
    if not os.path.exists(src_script):
        src_script = MULTI_SCRIPT
    if not os.path.exists(MULTI_SCRIPT):
        log(f"[ERROR] deepdgr_gnn_multi.py not found at {MULTI_SCRIPT}")
        log("  → Copy deepdgr_gnn_multi.py to the DGR_DIR first.")
        sys.exit(1)

    device = get_free_gpu()
    log(f"\n  Initial GPU: {device}")

    t_start = time.time()
    all_results = {}

    if RUN_EXP_A:
        r = exp_a_single(device)
        all_results['A_single'] = r
        print_summary(r, "Exp A: Single-benchmark (normalized)")

    if RUN_EXP_B:
        r = exp_b_leave_one_out(device)
        all_results['B_loo'] = r
        print_summary(r, "Exp B: Leave-One-Out")

    if RUN_EXP_C:
        r = exp_c_all_inclusive(device)
        all_results['C_all'] = r
        print_summary(r, "Exp C: All-inclusive")

    total = time.time() - t_start
    log(f"\n  Total wall time: {total:.0f}s ({total/60:.1f} min)")

    # ── Final comparison table ───────────────────────────────────────────
    log("\n" + "=" * 65)
    log("  FINAL COMPARISON TABLE")
    log("  (Look at DGR results to see overflow/WL improvements)")
    log("=" * 65)
    log(f"  {'Benchmark':<12}  {'ExpA:single':>12}  {'ExpB:LOO':>10}  {'ExpC:all':>10}")
    log(f"  {'─'*12}  {'─'*12}  {'─'*10}  {'─'*10}")
    for b in BENCHMARKS:
        short = bench_short(b)
        a = all_results.get('A_single', {}).get(short, {}).get('status', 'skip')
        b_ = all_results.get('B_loo',   {}).get(short, {}).get('status', 'skip')
        c = all_results.get('C_all',   {}).get(short, {}).get('status', 'skip')
        log(f"  {short:<12}  {a:>12}  {b_:>10}  {c:>10}")

    log("\n  DGR result files are in:")
    log(f"    {MULTI_DIR}/expA_*_dgr.npz  (single-benchmark)")
    log(f"    {MULTI_DIR}/expB_*_dgr.npz  (leave-one-out)")
    if RUN_EXP_C:
        log(f"    {MULTI_DIR}/expC_*_dgr.npz  (all-inclusive)")
    log("\n  To run CUGR2 routing on these results:")
    log("    Pass --dgr <CUGR2_guide_file> to the CUGR2 route binary")
    log("    (see run_all_e2e.py Step 4 for the exact command)")
    log("=" * 65)


if __name__ == '__main__':
    main()