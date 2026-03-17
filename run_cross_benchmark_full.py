#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_cross_benchmark_full.py  —  DeepDGR Cross-Benchmark Full Pipeline
======================================================================
WHAT THIS DOES (3 stages):
  Stage 1: Cross-benchmark GNN training
           Train on --train benchmarks → warm-start for --test benchmarks
  Stage 2: DGR with warm-start → measure overflow/WL/via loss
           Reads step1.csv written by main_stochastic.py
  Stage 3: CUGR2 global routing → real routing quality (GR log)
           Parses GR log for overflow count

ALL AVAILABLE BENCHMARKS (use short names on CLI):
  18_test5   → ispd18_test5_metal5
  18_test8   → ispd18_test8_metal5
  18_test10  → ispd18_test10_metal5
  19_test7   → ispd19_test7_metal5
  19_test8   → ispd19_test8_metal5
  19_test9   → ispd19_test9_metal5

USAGE EXAMPLES:
  # Leave-one-out on all 6 (default, same as before):
  python3 run_cross_benchmark_full.py

  # Train on 3, test on 2 specific benchmarks:
  python3 run_cross_benchmark_full.py \\
      --train 18_test8 18_test10 19_test7 \\
      --test  18_test5 19_test8

  # Train on 2, test on 1, skip CUGR2:
  python3 run_cross_benchmark_full.py \\
      --train 18_test8 19_test7 \\
      --test  18_test5 \\
      --no_cugr2

  # Custom GNN + DGR settings:
  python3 run_cross_benchmark_full.py \\
      --train 18_test5 18_test8 18_test10 \\
      --test  19_test7 19_test8 \\
      --epochs 3000 --dgr_iter 1000 --hidden 64

  # Leave-one-out mode across a custom subset:
  python3 run_cross_benchmark_full.py \\
      --loo --benchmarks 18_test5 18_test8 19_test7 19_test8

  # No Exp A (skip single-benchmark baseline):
  python3 run_cross_benchmark_full.py --no_exp_a

  # With multi-teacher (solution space) training:
  python3 run_cross_benchmark_full.py \\
      --train 18_test8 18_test10 --test 18_test5 \\
      --multi_teacher --n_teachers 3

  # Background run with log:
  nohup python3 -u run_cross_benchmark_full.py \\
      --train 18_test5 18_test8 18_test10 19_test7 \\
      --test  19_test8 19_test9 \\
      2>&1 | tee cross_full.log &

OUTPUT FILES:
  cross_full/expA_{target}_warmstart.npz     single-bench warm-start
  cross_full/expB_{target}_warmstart.npz     cross-bench warm-start
  cross_full/dgr_results/*.npz               DGR routing results
  cross_full/cugr2_logs/*.log                CUGR2 GR logs
  cross_full/summary.csv                     full comparison table
  {DGR_DIR}/step1.csv                        DGR loss log (appended)
"""

import os
import sys
import re
import csv
import time
import glob
import argparse
import subprocess
import shutil
import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG — defaults (all overridable via CLI)
# ══════════════════════════════════════════════════════════════════════════════

DGR_DIR    = "/home/weili3/Differentiable-Global-Router"
BENCH_DIR  = f"{DGR_DIR}/cu-gr-2/benchmark/test"
CUGR2_BIN  = f"{DGR_DIR}/cu-gr-2/run/route"
GUIDE_DIR  = f"{DGR_DIR}/CUGR2_guide"

MULTI_SCRIPT = f"{DGR_DIR}/deepdgr_gnn_multi.py"
MAIN_STOCH   = f"{DGR_DIR}/main_stochastic.py"

# Short name → full benchmark name mapping
BENCHMARK_MAP = {
    "18_test5":  "ispd18_test5_metal5",
    "18_test8":  "ispd18_test8_metal5",
    "18_test10": "ispd18_test10_metal5",
    "19_test7":  "ispd19_test7_metal5",
    "19_test8":  "ispd19_test8_metal5",
    "19_test9":  "ispd19_test9_metal5",
}
ALL_BENCHMARKS = list(BENCHMARK_MAP.values())

# These are set by parse_args() and used globally after that
HIDDEN        = 32
LAYERS        = 2
EPOCHS        = 5000
LR            = 3e-3
DGR_ITER      = 2000
PATTERN_LEVEL = 1
SELECT_THRESH = 0.9

CUGR2_VIA_COST = 20
CUGR2_SORT     = 1

MULTI_TEACHER  = False
N_TEACHER_RUNS = 3

RUN_EXP_A       = True
RUN_EXP_B       = True
RUN_STAGE_DGR   = True
RUN_STAGE_CUGR2 = True

# Populated by main() after arg parsing
TRAIN_BENCHMARKS = []   # full names of benchmarks to train on
TEST_BENCHMARKS  = []   # full names of benchmarks to evaluate on
LOO_MODE         = False  # leave-one-out across a custom subset

OUT_DIR     = f"{DGR_DIR}/cross_full"
DGR_OUT_DIR = f"{OUT_DIR}/dgr_results"
GR_LOG_DIR  = f"{OUT_DIR}/cugr2_logs"

# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def sep(char="═", n=70):
    log(char * n)

def bench_short(b):
    """ispd18_test5_metal5 → 18_test5,  ispd19_test9_metal5 → 19_test9"""
    m = re.search(r'ispd(\d+)_(test\d+)', b)
    return f"{m.group(1)}_{m.group(2)}" if m else b

def graph_path(b):
    return f"{DGR_DIR}/{b}_graph.pt"

def teacher_path(b):
    return f"{DGR_DIR}/{b}_teacher.npz"

def data_path(b):
    return f"{DGR_DIR}/cu-gr-2/run/{b}.pt"

def benchmark_dir_name(b):
    """Directory under BENCH_DIR — keeps full name including _metal5.
    e.g. ispd18_test8_metal5 → ispd18_test8_metal5
    """
    return b

def benchmark_lef(b):
    """LEF path. Both directory and file use the full name with _metal5.
    e.g. .../ispd18_test8_metal5/ispd18_test8_metal5.input.lef
    """
    return f"{BENCH_DIR}/{b}/{b}.input.lef"

def benchmark_def(b):
    """DEF path. Same pattern as LEF."""
    return f"{BENCH_DIR}/{b}/{b}.input.def"

def benchmark_name(b):
    """Short name used for guide/output naming (no _metal5)."""
    return re.sub(r'_metal\d+$', '', b)


# GPUs to skip (0-3 reserved/broken on moura-rtx, GPU2 known bad)
SKIP_GPUS = set()  # CUDA_VISIBLE_DEVICES=3,4,5,6,7 handles exclusion; all visible indices are valid

def get_free_gpu():
    """Pick GPU with most free memory from GPUs 4-7 (skip 0-3 on moura-rtx)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            text=True)
        gpus = [(int(r.split(',')[0]), int(r.split(',')[1].strip()))
                for r in out.strip().split('\n') if r.strip()]
        gpus = [(i, m) for i, m in gpus if i not in SKIP_GPUS]
        if gpus:
            best = max(gpus, key=lambda x: x[1])
            return f"cuda:{best[0]}"
    except Exception:
        pass
    return "cuda:0"  # fallback: first visible GPU (physical 3 when CUDA_VISIBLE_DEVICES=3,4,5,6,7)


def run_cmd(cmd, tag, skip_if_exists=None, timeout=None):
    """Run shell command. Returns (ok, elapsed_seconds)."""
    if skip_if_exists and os.path.exists(skip_if_exists):
        log(f"  SKIP (exists): {tag}")
        return True, 0.0

    sep("─")
    log(f"  {tag}")
    log(f"  CMD: {cmd[:140]}{'...' if len(cmd) > 140 else ''}")
    sep("─")
    t0 = time.time()
    ret = os.system(cmd)
    dur = time.time() - t0
    if ret == 0:
        log(f"  ✓ done ({dur:.0f}s)")
    else:
        log(f"  ✗ FAILED (exit {ret})")
    return (ret == 0), dur


# ══════════════════════════════════════════════════════════════════════════════
#  PREREQUISITE CHECK
# ══════════════════════════════════════════════════════════════════════════════

def check_prerequisites():
    all_needed = list(dict.fromkeys(TRAIN_BENCHMARKS + TEST_BENCHMARKS))
    missing = []
    for b in all_needed:
        for p in [graph_path(b), teacher_path(b), data_path(b)]:
            if not os.path.exists(p):
                missing.append(p)
    for p in [MULTI_SCRIPT, MAIN_STOCH]:
        if not os.path.exists(p):
            missing.append(p)
    if missing:
        log("[ERROR] Missing files:")
        for m in missing:
            print(f"  {m}")
        return False
    log(f"Prerequisites OK — {len(all_needed)} benchmarks ready.")
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  SOLUTION SPACE: MULTI-TEACHER GENERATION
# ══════════════════════════════════════════════════════════════════════════════
#
# Why this matters:
#   DGR is a stochastic optimizer — different random seeds converge to
#   *different local optima* in the routing solution space. Each solution
#   is valid but emphasizes different trade-offs (overflow vs. WL vs. via).
#
#   Training the GNN on only ONE solution means it learns ONE routing style.
#   Training on MULTIPLE solutions (diverse teachers) forces the GNN to learn
#   the *underlying routing principles* rather than one specific trajectory.
#
#   Best training set = union of N DGR solutions → richer gradient signal
#   → the GNN warm-start improves DGR convergence on unseen benchmarks.
#
# Implementation: run DGR N times with different --lr seeds, collect npz files,
# then pass ALL of them as --train_targets to deepdgr_gnn_multi.py.

def generate_multi_teachers(benchmark, n_runs, device, out_dir):
    """
    Run DGR n_runs times on `benchmark` with different random seeds.
    Returns list of teacher npz paths.
    """
    teachers = []
    dgr_idx = device.split(":")[-1] if "cuda" in device else "0"

    for seed in range(n_runs):
        # We vary lr slightly to get different trajectories
        lr_val = 0.3 * (0.9 ** seed)
        out_npz  = f"{out_dir}/teacher_{bench_short(benchmark)}_seed{seed}.npz"
        out_name = f"multi_teacher_{bench_short(benchmark)}_s{seed}"

        cmd = (
            f"cd {DGR_DIR} && python3 {MAIN_STOCH}"
            f" --data_path    {data_path(benchmark)}"
            f" --save_target  {out_npz}"
            f" --output_name  {out_name}"
            f" --iter         {DGR_ITER}"
            f" --pattern_level {PATTERN_LEVEL}"
            f" --lr           {lr_val:.4f}"
            f" --device       {dgr_idx}"
        )
        ok, _ = run_cmd(cmd,
                        f"Teacher seed={seed} lr={lr_val:.3f} [{bench_short(benchmark)}]",
                        skip_if_exists=out_npz)
        if ok and os.path.exists(out_npz):
            teachers.append(out_npz)

    log(f"  Generated {len(teachers)}/{n_runs} teacher files for {bench_short(benchmark)}")
    return teachers


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 1: GNN TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def run_gnn_multi(train_benchmarks, train_teachers_override,
                  test_benchmark, tag, model_out, warmstart_out, device):
    """
    Call deepdgr_gnn_multi.py.
    train_teachers_override: if not None, list of npz paths to use instead
                             of the default single teacher per benchmark
                             (used for multi-teacher / solution-space training)
    """
    if train_teachers_override:
        # Multiple teacher files — repeat each graph for each of its teachers
        train_graphs  = []
        train_targets = []
        for b, teachers in zip(train_benchmarks, train_teachers_override):
            for t in teachers:
                train_graphs.append(graph_path(b))
                train_targets.append(t)
        train_graphs_str  = " ".join(train_graphs)
        train_targets_str = " ".join(train_targets)
    else:
        train_graphs_str  = " ".join(graph_path(b)   for b in train_benchmarks)
        train_targets_str = " ".join(teacher_path(b) for b in train_benchmarks)

    cmd = (
        f"cd {DGR_DIR} && python3 {MULTI_SCRIPT}"
        f" --train_graphs  {train_graphs_str}"
        f" --train_targets {train_targets_str}"
        f" --test_graph    {graph_path(test_benchmark)}"
        f" --test_target   {teacher_path(test_benchmark)}"
        f" --hidden  {HIDDEN}"
        f" --layers  {LAYERS}"
        f" --epochs  {EPOCHS}"
        f" --lr      {LR}"
        f" --export_dgr {warmstart_out}"
        f" --save_model {model_out}"
        f" --device  {device}"
        f" --log_every 200"
        f" --normalize 1"
    )
    return run_cmd(cmd, tag, skip_if_exists=warmstart_out)


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 2: DGR WITH WARM-START → LOSS METRICS
# ══════════════════════════════════════════════════════════════════════════════
#
# main_stochastic.py appends a row to ./step1.csv after every run.
# We parse that CSV to get: overflow_cost, via_cost, wire_length_cost, max_overflow.

def run_dgr_warmstart(benchmark, warmstart, result_npz, label, device):
    """
    Run DGR with warm-start. Returns (ok, elapsed).
    The output_name controls the CUGR2 guide file name written by util.write_CUGR_input.
    """
    dgr_idx = device.split(":")[-1] if "cuda" in device else "0"
    cmd = (
        f"cd {DGR_DIR} && python3 {MAIN_STOCH}"
        f" --data_path    {data_path(benchmark)}"
        f" --warmstart_file {warmstart}"
        f" --save_target  {result_npz}"
        f" --output_name  {label}"
        f" --iter         {DGR_ITER}"
        f" --pattern_level {PATTERN_LEVEL}"
        f" --select_threshold {SELECT_THRESH}"
        f" --device       {dgr_idx}"
    )
    return run_cmd(cmd, f"DGR [{label}]", skip_if_exists=result_npz)


def read_step1_csv_last_rows(n=1):
    """
    Read the last n rows from step1.csv written by main_stochastic.py.
    Returns list of dicts.
    """
    csv_path = f"{DGR_DIR}/step1.csv"
    if not os.path.exists(csv_path):
        return []
    try:
        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        return rows[-n:] if rows else []
    except Exception as e:
        log(f"  [WARN] Could not read step1.csv: {e}")
        return []


def extract_dgr_metrics(label):
    """
    Read step1.csv and find the row with output_name matching label.
    Returns dict with keys: overflow_cost, via_cost, wire_length_cost, max_overflow
    """
    csv_path = f"{DGR_DIR}/step1.csv"
    if not os.path.exists(csv_path):
        return {}
    try:
        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get('output_name', '').strip() == label:
                    return {
                        'overflow_cost':     float(row.get('overflow_cost', 'nan')),
                        'via_cost':          float(row.get('via_cost', 'nan')),
                        'wire_length_cost':  float(row.get('wire_length_cost', 'nan')),
                        'max_overflow':      float(row.get('max_overflow', 'nan')),
                        'best_cost':         float(row.get('best_cost', 'nan')),
                    }
    except Exception as e:
        log(f"  [WARN] step1.csv parse error: {e}")
    return {}


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 3: CUGR2 ROUTING → REAL ROUTING QUALITY
# ══════════════════════════════════════════════════════════════════════════════
#
# After DGR runs, it writes a guide file to CUGR2_guide/CUgr_{bench}_{label}.txt
# We then call CUGR2's `route` binary with --dgr pointing at that guide.
# The GR log contains overflow statistics we parse.

def run_cugr2(benchmark, dgr_label, gr_log_path, device):
    """
    Run CUGR2 global router using DGR guide.
    dgr_label: the --output_name passed to main_stochastic.py, used to find the guide file.
    """
    bname   = benchmark_name(benchmark)    # e.g. ispd18_test5
    lef     = benchmark_lef(benchmark)
    def_    = benchmark_def(benchmark)
    guide   = f"{BENCH_DIR}/{bname}/{bname}.{dgr_label}.guide"
    dgr_txt = f"{GUIDE_DIR}/CUgr_{benchmark}_{dgr_label}.txt"

    if not os.path.exists(CUGR2_BIN):
        log(f"  [WARN] CUGR2 binary not found: {CUGR2_BIN} — skipping CUGR2")
        return False, 0.0, {}

    if not os.path.exists(lef):
        log(f"  [WARN] LEF not found: {lef} — skipping CUGR2")
        return False, 0.0, {}

    cmd = (
        f"cd {DGR_DIR}/cu-gr-2/run && ./route"
        f" -via_cost {CUGR2_VIA_COST}"
        f" -lef {lef}"
        f" -def {def_}"
        f" -sort {CUGR2_SORT}"
        f" -output {guide}"
        f" -dgr {dgr_txt}"
        f" > {gr_log_path} 2>&1"
    )
    ok, dur = run_cmd(cmd, f"CUGR2 [{bench_short(benchmark)} / {dgr_label}]",
                      skip_if_exists=gr_log_path)
    metrics = parse_cugr2_log(gr_log_path) if ok else {}
    return ok, dur, metrics


def run_cugr2_baseline(benchmark, gr_log_path):
    """Run CUGR2 WITHOUT DGR guidance (pure CUGR2 baseline)."""
    bname  = benchmark_name(benchmark)
    lef    = benchmark_lef(benchmark)
    def_   = benchmark_def(benchmark)
    guide  = f"{BENCH_DIR}/{bname}/{bname}.output_cugr2_baseline"

    if not os.path.exists(CUGR2_BIN) or not os.path.exists(lef):
        log(f"  [WARN] Skipping CUGR2 baseline (binary or LEF missing)")
        return False, 0.0, {}

    cmd = (
        f"cd {DGR_DIR}/cu-gr-2/run && ./route"
        f" -lef {lef}"
        f" -def {def_}"
        f" -sort 0"
        f" -output {guide}"
        f" > {gr_log_path} 2>&1"
    )
    ok, dur = run_cmd(cmd, f"CUGR2 Baseline [{bench_short(benchmark)}]",
                      skip_if_exists=gr_log_path)
    metrics = parse_cugr2_log(gr_log_path) if ok else {}
    return ok, dur, metrics


def parse_cugr2_log(log_path):
    """
    Parse CUGR2 GR log for overflow metrics.
    Looks for lines like:
      "total wire length = 1234567"
      "total overflow = 42"
      "#overflow nets = 10"
    Returns dict.
    """
    metrics = {}
    if not os.path.exists(log_path):
        return metrics
    try:
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                # Total overflow count
                m = re.search(r'total overflow\s*=\s*(\d+)', line, re.I)
                if m:
                    metrics['total_overflow'] = int(m.group(1))
                # Overflow net count
                m = re.search(r'#?\s*overflow nets?\s*=\s*(\d+)', line, re.I)
                if m:
                    metrics['overflow_nets'] = int(m.group(1))
                # Wire length
                m = re.search(r'total wire length\s*=\s*(\d+)', line, re.I)
                if m:
                    metrics['total_wirelength'] = int(m.group(1))
                # Via count
                m = re.search(r'total vias?\s*=\s*(\d+)', line, re.I)
                if m:
                    metrics['total_vias'] = int(m.group(1))
    except Exception as e:
        log(f"  [WARN] parse_cugr2_log failed: {e}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  FULL PIPELINE PER BENCHMARK
# ══════════════════════════════════════════════════════════════════════════════

def run_full_pipeline(benchmark, train_benchmarks, exp_prefix,
                      device, multi_teachers=None):
    """
    Run all 3 stages for one (train_set → test_benchmark) combination.
    Returns result dict.
    """
    short     = bench_short(benchmark)
    model_out      = f"{OUT_DIR}/{exp_prefix}_{short}_model.pth"
    warmstart_out  = f"{OUT_DIR}/{exp_prefix}_{short}_warmstart.npz"
    dgr_result_npz = f"{DGR_OUT_DIR}/{exp_prefix}_{short}_dgr.npz"
    dgr_label      = f"{exp_prefix}_{short}"          # used in step1.csv & guide filename
    gr_log         = f"{GR_LOG_DIR}/{exp_prefix}_{short}_cugr2.log"
    result         = {'benchmark': short, 'exp': exp_prefix}

    # ── Stage 1: GNN Training ─────────────────────────────────────────────────
    sep("█")
    log(f"  Stage 1 — GNN Training  [{exp_prefix} → {short}]")
    sep("█")

    ok, t_gnn = run_gnn_multi(
        train_benchmarks=train_benchmarks,
        train_teachers_override=multi_teachers,
        test_benchmark=benchmark,
        tag=f"GNN [{exp_prefix} → {short}]",
        model_out=model_out,
        warmstart_out=warmstart_out,
        device=device,
    )
    result['gnn_ok'] = ok
    result['gnn_time'] = t_gnn
    if not ok:
        log(f"  [ERROR] GNN failed — skipping Stages 2 & 3")
        return result

    # ── Stage 2: DGR with Warm-Start ─────────────────────────────────────────
    if RUN_STAGE_DGR:
        sep("█")
        log(f"  Stage 2 — DGR with Warm-Start  [{short}]")
        sep("█")

        ok, t_dgr = run_dgr_warmstart(
            benchmark=benchmark,
            warmstart=warmstart_out,
            result_npz=dgr_result_npz,
            label=dgr_label,
            device=device,
        )
        result['dgr_ok'] = ok
        result['dgr_time'] = t_dgr

        # Parse DGR loss from step1.csv
        if ok:
            metrics = extract_dgr_metrics(dgr_label)
            result.update({f"dgr_{k}": v for k, v in metrics.items()})
            if metrics:
                log(f"  DGR metrics: overflow={metrics.get('overflow_cost','?'):.4f}  "
                    f"via={metrics.get('via_cost','?'):.4f}  "
                    f"wl={metrics.get('wire_length_cost','?'):.4f}  "
                    f"max_of={metrics.get('max_overflow','?'):.1f}")
    else:
        result['dgr_ok'] = False

    # ── Stage 3: CUGR2 Routing ────────────────────────────────────────────────
    if RUN_STAGE_CUGR2 and result.get('dgr_ok'):
        sep("█")
        log(f"  Stage 3 — CUGR2 Routing  [{short}]")
        sep("█")

        ok, t_cugr2, cugr2_metrics = run_cugr2(
            benchmark=benchmark,
            dgr_label=dgr_label,
            gr_log_path=gr_log,
            device=device,
        )
        result['cugr2_ok'] = ok
        result['cugr2_time'] = t_cugr2
        result.update({f"cugr2_{k}": v for k, v in cugr2_metrics.items()})
        if cugr2_metrics:
            log(f"  CUGR2 metrics: total_overflow={cugr2_metrics.get('total_overflow','?')}  "
                f"wl={cugr2_metrics.get('total_wirelength','?')}")

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  CUGR2 BASELINE (no DGR, for comparison)
# ══════════════════════════════════════════════════════════════════════════════

def run_cugr2_baselines():
    """Run pure CUGR2 (no DGR) on all TEST benchmarks for comparison."""
    results = {}
    if not RUN_STAGE_CUGR2:
        return results
    sep("═")
    log("  CUGR2 BASELINES (no DGR warm-start)")
    sep("═")
    for b in TEST_BENCHMARKS:
        short  = bench_short(b)
        gr_log = f"{GR_LOG_DIR}/baseline_{short}_cugr2.log"
        ok, dur, metrics = run_cugr2_baseline(b, gr_log)
        results[short] = {'ok': ok, 'time': dur, **{f"cugr2_{k}": v for k, v in metrics.items()}}
        if metrics:
            log(f"  [{short}] CUGR2 baseline overflow={metrics.get('total_overflow','?')}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def print_summary_table(all_results, baselines):
    sep("═")
    log("  FINAL SUMMARY TABLE")
    sep("═")

    # Print DGR loss comparison
    log("\n  ── DGR Loss Metrics (lower = better) ──")
    hdr = f"  {'Bench':<12}  {'Exp':>10}  {'OvfCost':>9}  {'MaxOf':>7}  {'WLCost':>8}  {'ViaCost':>8}"
    log(hdr)
    log(f"  {'─'*12}  {'─'*10}  {'─'*9}  {'─'*7}  {'─'*8}  {'─'*8}")
    for r in all_results:
        short = r['benchmark']
        exp   = r['exp']
        log(f"  {short:<12}  {exp:>10}"
            f"  {r.get('dgr_overflow_cost', float('nan')):>9.4f}"
            f"  {r.get('dgr_max_overflow',  float('nan')):>7.1f}"
            f"  {r.get('dgr_wire_length_cost', float('nan')):>8.4f}"
            f"  {r.get('dgr_via_cost', float('nan')):>8.4f}")

    # Print CUGR2 routing comparison
    log("\n  ── CUGR2 Global Routing Results (lower overflow = better) ──")
    hdr2 = f"  {'Bench':<12}  {'Exp':>10}  {'GR_Overflow':>12}  {'GR_WL':>12}"
    log(hdr2)
    log(f"  {'─'*12}  {'─'*10}  {'─'*12}  {'─'*12}")
    for r in all_results:
        short = r['benchmark']
        exp   = r['exp']
        log(f"  {short:<12}  {exp:>10}"
            f"  {r.get('cugr2_total_overflow', 'N/A'):>12}"
            f"  {r.get('cugr2_total_wirelength', 'N/A'):>12}")
    # Baselines
    for short, b in baselines.items():
        log(f"  {short:<12}  {'CUGR2_base':>10}"
            f"  {b.get('cugr2_total_overflow', 'N/A'):>12}"
            f"  {b.get('cugr2_total_wirelength', 'N/A'):>12}")

    sep("═")


def save_summary_csv(all_results, baselines, path):
    """Save full result table to CSV."""
    fields = [
        'benchmark', 'exp',
        'gnn_ok', 'gnn_time',
        'dgr_ok', 'dgr_time',
        'dgr_overflow_cost', 'dgr_max_overflow',
        'dgr_wire_length_cost', 'dgr_via_cost', 'dgr_best_cost',
        'cugr2_ok', 'cugr2_time',
        'cugr2_total_overflow', 'cugr2_overflow_nets',
        'cugr2_total_wirelength', 'cugr2_total_vias',
    ]
    rows = list(all_results)
    for short, b in baselines.items():
        rows.append({'benchmark': short, 'exp': 'CUGR2_baseline', **b})

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    log(f"  Summary saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def resolve_benchmarks(short_names):
    """
    Convert a list of short names (e.g. ['18_test5', '19_test8']) to full names.
    Also accepts full names directly (ispd18_test5_metal5).
    Exits with a helpful error if any name is unrecognised.
    """
    resolved = []
    for s in short_names:
        if s in BENCHMARK_MAP:
            resolved.append(BENCHMARK_MAP[s])
        elif s in BENCHMARK_MAP.values():
            resolved.append(s)
        else:
            print(f"[ERROR] Unknown benchmark: '{s}'")
            print(f"  Valid short names: {list(BENCHMARK_MAP.keys())}")
            sys.exit(1)
    return resolved


def parse_args():
    p = argparse.ArgumentParser(
        description="DeepDGR cross-benchmark GNN → DGR → CUGR2 pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
BENCHMARK SHORT NAMES:
  18_test5   18_test8   18_test10   19_test7   19_test8   19_test9

EXAMPLES:
  # Default: full leave-one-out across all 6
  python3 run_cross_benchmark_full.py

  # Train on 3, test on 2
  python3 run_cross_benchmark_full.py --train 18_test8 18_test10 19_test7 --test 18_test5 19_test8

  # LOO across a custom subset of 4
  python3 run_cross_benchmark_full.py --loo --benchmarks 18_test5 18_test8 19_test7 19_test8

  # Quick run, no CUGR2, fewer epochs
  python3 run_cross_benchmark_full.py --train 18_test8 19_test7 --test 18_test5 --no_cugr2 --epochs 1000

  # Multi-teacher (solution space) training
  python3 run_cross_benchmark_full.py --train 18_test8 18_test10 --test 18_test5 --multi_teacher
""")

    # ── Benchmark selection ───────────────────────────────────────────────────
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        '--train', nargs='+', metavar='BENCH',
        help='Benchmarks to TRAIN on (2-5). Requires --test.')
    mode.add_argument(
        '--loo', action='store_true',
        help='Leave-one-out mode: rotate held-out benchmark across --benchmarks subset.')

    p.add_argument(
        '--test', nargs='+', metavar='BENCH',
        help='Benchmarks to TEST on (1-4). Used with --train.')
    p.add_argument(
        '--benchmarks', nargs='+', metavar='BENCH',
        help='Benchmark pool for --loo mode (2-6). Default: all 6.')

    # ── What to run ───────────────────────────────────────────────────────────
    p.add_argument('--no_exp_a',  action='store_true',
                   help='Skip Exp A (single-benchmark baseline).')
    p.add_argument('--no_exp_b',  action='store_true',
                   help='Skip Exp B (cross-benchmark training).')
    p.add_argument('--no_dgr',    action='store_true',
                   help='Skip Stage 2 (DGR evaluation).')
    p.add_argument('--no_cugr2',  action='store_true',
                   help='Skip Stage 3 (CUGR2 routing).')

    # ── GNN hyper-parameters ─────────────────────────────────────────────────
    p.add_argument('--hidden',  type=int,   default=32,   help='GNN hidden dim (default 32)')
    p.add_argument('--layers',  type=int,   default=2,    help='GNN layers (default 2)')
    p.add_argument('--epochs',  type=int,   default=5000, help='GNN epochs (default 5000)')
    p.add_argument('--lr',      type=float, default=3e-3, help='GNN learning rate (default 3e-3)')

    # ── DGR hyper-parameters ─────────────────────────────────────────────────
    p.add_argument('--dgr_iter',    type=int,   default=2000, help='DGR iterations (default 2000)')
    p.add_argument('--dgr_thresh',  type=float, default=0.9,  help='DGR select threshold (default 0.9)')

    # ── Multi-teacher ─────────────────────────────────────────────────────────
    p.add_argument('--multi_teacher', action='store_true',
                   help='Generate multiple DGR solutions as teachers (solution space training).')
    p.add_argument('--n_teachers', type=int, default=3,
                   help='Number of DGR runs per benchmark for multi-teacher (default 3).')

    # ── Output ────────────────────────────────────────────────────────────────
    p.add_argument('--out_dir', type=str, default=None,
                   help='Output directory (default: {DGR_DIR}/cross_full).')

    return p.parse_args()


def main():
    global HIDDEN, LAYERS, EPOCHS, LR, DGR_ITER, SELECT_THRESH
    global MULTI_TEACHER, N_TEACHER_RUNS
    global RUN_EXP_A, RUN_EXP_B, RUN_STAGE_DGR, RUN_STAGE_CUGR2
    global TRAIN_BENCHMARKS, TEST_BENCHMARKS, LOO_MODE
    global OUT_DIR, DGR_OUT_DIR, GR_LOG_DIR

    args = parse_args()

    # ── Apply CLI overrides ───────────────────────────────────────────────────
    HIDDEN        = args.hidden
    LAYERS        = args.layers
    EPOCHS        = args.epochs
    LR            = args.lr
    DGR_ITER      = args.dgr_iter
    SELECT_THRESH = args.dgr_thresh
    MULTI_TEACHER  = args.multi_teacher
    N_TEACHER_RUNS = args.n_teachers
    RUN_EXP_A      = not args.no_exp_a
    RUN_EXP_B      = not args.no_exp_b
    RUN_STAGE_DGR   = not args.no_dgr
    RUN_STAGE_CUGR2 = not args.no_cugr2
    LOO_MODE = args.loo

    if args.out_dir:
        OUT_DIR     = args.out_dir
        DGR_OUT_DIR = f"{OUT_DIR}/dgr_results"
        GR_LOG_DIR  = f"{OUT_DIR}/cugr2_logs"

    # ── Resolve benchmark selection ───────────────────────────────────────────
    if args.loo:
        # LOO across a custom subset (or all 6 by default)
        pool_shorts = args.benchmarks or list(BENCHMARK_MAP.keys())
        if len(pool_shorts) < 2:
            print("[ERROR] --loo requires at least 2 benchmarks in --benchmarks")
            sys.exit(1)
        pool = resolve_benchmarks(pool_shorts)
        TRAIN_BENCHMARKS = pool   # all pool members may be train at some point
        TEST_BENCHMARKS  = pool   # all pool members are tested (each held out once)
        LOO_MODE = True

    elif args.train:
        if not args.test:
            print("[ERROR] --train requires --test")
            sys.exit(1)
        if len(args.train) < 1:
            print("[ERROR] --train needs at least 1 benchmark")
            sys.exit(1)
        TRAIN_BENCHMARKS = resolve_benchmarks(args.train)
        TEST_BENCHMARKS  = resolve_benchmarks(args.test)
        # Verify no overlap when running cross-benchmark (Exp B)
        overlap = set(TRAIN_BENCHMARKS) & set(TEST_BENCHMARKS)
        if overlap and not args.no_exp_b:
            shorts = [bench_short(b) for b in overlap]
            print(f"[WARN] Benchmarks in both --train and --test: {shorts}")
            print(f"       Exp B (cross-benchmark) will train on TRAIN and test on TEST as-is.")
            print(f"       Use --no_exp_b to suppress this.")

    else:
        # Default: full leave-one-out across all 6
        TRAIN_BENCHMARKS = ALL_BENCHMARKS
        TEST_BENCHMARKS  = ALL_BENCHMARKS
        LOO_MODE = True

    # ── Validate counts ───────────────────────────────────────────────────────
    if LOO_MODE:
        pool = list(dict.fromkeys(TRAIN_BENCHMARKS + TEST_BENCHMARKS))
        if not (2 <= len(pool) <= 6):
            print(f"[ERROR] LOO needs 2-6 unique benchmarks, got {len(pool)}")
            sys.exit(1)
    else:
        if not (1 <= len(TRAIN_BENCHMARKS) <= 5):
            print(f"[ERROR] --train needs 1-5 benchmarks, got {len(TRAIN_BENCHMARKS)}")
            sys.exit(1)
        if not (1 <= len(TEST_BENCHMARKS) <= 5):
            print(f"[ERROR] --test needs 1-5 benchmarks, got {len(TEST_BENCHMARKS)}")
            sys.exit(1)

    # ── Setup dirs ────────────────────────────────────────────────────────────
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(DGR_OUT_DIR, exist_ok=True)
    os.makedirs(GR_LOG_DIR,  exist_ok=True)
    os.makedirs(GUIDE_DIR,   exist_ok=True)

    sep("═")
    log("  run_cross_benchmark_full.py  —  DeepDGR Cross-Benchmark Pipeline")
    sep("═")
    if LOO_MODE:
        pool = list(dict.fromkeys(TRAIN_BENCHMARKS + TEST_BENCHMARKS))
        log(f"  Mode:        Leave-one-out across {[bench_short(b) for b in pool]}")
    else:
        log(f"  Train:       {[bench_short(b) for b in TRAIN_BENCHMARKS]}")
        log(f"  Test:        {[bench_short(b) for b in TEST_BENCHMARKS]}")
    log(f"  GNN:         hidden={HIDDEN}  layers={LAYERS}  epochs={EPOCHS}  lr={LR}")
    log(f"  DGR:         iter={DGR_ITER}  pattern={PATTERN_LEVEL}  thresh={SELECT_THRESH}")
    log(f"  Multi-teacher: {MULTI_TEACHER}  (N={N_TEACHER_RUNS if MULTI_TEACHER else 0})")
    log(f"  Exp A (single-bench):  {RUN_EXP_A}")
    log(f"  Exp B (cross-bench):   {RUN_EXP_B}")
    log(f"  Stage DGR:             {RUN_STAGE_DGR}")
    log(f"  Stage CUGR2:           {RUN_STAGE_CUGR2}")
    log(f"  Output:      {OUT_DIR}")

    os.chdir(DGR_DIR)

    if not check_prerequisites():
        sys.exit(1)

    device = get_free_gpu()
    log(f"\n  Selected GPU: {device}")

    all_results = []
    t_start = time.time()

    # ── CUGR2 baselines (on TEST benchmarks only) ─────────────────────────────
    baselines = run_cugr2_baselines()

    # ── Optional: generate diverse teachers per TRAIN benchmark ───────────────
    teacher_dir = f"{OUT_DIR}/multi_teachers"
    multi_teacher_map = {}
    if MULTI_TEACHER:
        os.makedirs(teacher_dir, exist_ok=True)
        sep("═")
        log(f"  SOLUTION SPACE: Generating {N_TEACHER_RUNS} diverse teachers per train benchmark")
        sep("═")
        for b in TRAIN_BENCHMARKS:
            teachers = generate_multi_teachers(b, N_TEACHER_RUNS, device, teacher_dir)
            multi_teacher_map[b] = teachers if teachers else [teacher_path(b)]

    # ── Exp A: Single-benchmark supervised baseline ───────────────────────────
    # For each TEST benchmark, train on just that one benchmark alone.
    if RUN_EXP_A:
        sep("═")
        log("  EXP A: Single-benchmark supervised baseline")
        log("  For each test benchmark: train on itself → evaluate on itself")
        sep("═")
        for b in TEST_BENCHMARKS:
            mt = [multi_teacher_map.get(b, [teacher_path(b)])] if MULTI_TEACHER else None
            r = run_full_pipeline(
                benchmark=b,
                train_benchmarks=[b],
                exp_prefix="expA",
                device=device,
                multi_teachers=mt,
            )
            all_results.append(r)

    # ── Exp B: Cross-benchmark training ───────────────────────────────────────
    if RUN_EXP_B:
        sep("═")
        if LOO_MODE:
            pool = list(dict.fromkeys(TRAIN_BENCHMARKS + TEST_BENCHMARKS))
            log("  EXP B: Leave-one-out cross-benchmark")
            log(f"  Pool: {[bench_short(b) for b in pool]}")
            log("  Each benchmark is held out once; trained on the rest.")
        else:
            log("  EXP B: Cross-benchmark training")
            log(f"  Train: {[bench_short(b) for b in TRAIN_BENCHMARKS]}")
            log(f"  Test:  {[bench_short(b) for b in TEST_BENCHMARKS]}")
        sep("═")

        if LOO_MODE:
            pool = list(dict.fromkeys(TRAIN_BENCHMARKS + TEST_BENCHMARKS))
            for b in pool:
                train_set = [x for x in pool if x != b]
                mt = [multi_teacher_map.get(x, [teacher_path(x)]) for x in train_set] \
                     if MULTI_TEACHER else None
                log(f"\n  [{bench_short(b)}]  train={[bench_short(x) for x in train_set]}")
                r = run_full_pipeline(
                    benchmark=b,
                    train_benchmarks=train_set,
                    exp_prefix="expB",
                    device=device,
                    multi_teachers=mt,
                )
                all_results.append(r)
        else:
            # Fixed train set → each test benchmark
            for b in TEST_BENCHMARKS:
                # Exclude the test benchmark from training if it's in TRAIN list
                train_set = [x for x in TRAIN_BENCHMARKS if x != b]
                if not train_set:
                    log(f"  [{bench_short(b)}] No training benchmarks left after excluding self — skipping ExpB")
                    continue
                mt = [multi_teacher_map.get(x, [teacher_path(x)]) for x in train_set] \
                     if MULTI_TEACHER else None
                log(f"\n  [{bench_short(b)}]  train={[bench_short(x) for x in train_set]}")
                r = run_full_pipeline(
                    benchmark=b,
                    train_benchmarks=train_set,
                    exp_prefix="expB",
                    device=device,
                    multi_teachers=mt,
                )
                all_results.append(r)

    # ── Summary ───────────────────────────────────────────────────────────────
    total = time.time() - t_start
    log(f"\n  Total wall time: {total:.0f}s ({total/3600:.1f}h)")

    print_summary_table(all_results, baselines)
    save_summary_csv(all_results, baselines, f"{OUT_DIR}/summary.csv")

    sep("═")
    log("  FILES WRITTEN:")
    log(f"    {OUT_DIR}/expA_*  ← single-bench warm-starts")
    log(f"    {OUT_DIR}/expB_*  ← cross-bench warm-starts")
    log(f"    {DGR_OUT_DIR}/    ← DGR result npz files")
    log(f"    {GR_LOG_DIR}/     ← CUGR2 GR log files")
    log(f"    {OUT_DIR}/summary.csv")
    log(f"    {DGR_DIR}/step1.csv  ← DGR loss log (appended)")
    sep("═")


if __name__ == '__main__':
    main()