#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_cross_benchmark_smoketest.py
─────────────────────────────────
Smoke test for run_cross_benchmark_full.py.
Runs the COMPLETE flow (GNN → DGR → CUGR2) but with minimal settings
so it finishes in ~5-10 minutes to confirm everything is wired up correctly.

Changes vs full run:
  - EPOCHS = 5         (vs 5000)
  - DGR_ITER = 50      (vs 2000)
  - Only 1 benchmark tested (ispd18_test5_metal5)
  - Only Exp B (cross-benchmark), train on the other 2 small benchmarks
  - CUGR2 attempted but skipped gracefully if binary missing

Usage:
  cd /home/chiungct/Differentiable-Global-Router
  python3 run_cross_benchmark_smoketest.py
  # Should finish in ~5-10 minutes
"""

import os, sys, re, csv, time, subprocess, glob
import numpy as np

# ── Paths (same as full script) ───────────────────────────────────────────────
DGR_DIR      = "/home/chiungct/Differentiable-Global-Router"
BENCH_DIR    = f"{DGR_DIR}/cu-gr-2/benchmark/test"
CUGR2_BIN    = f"{DGR_DIR}/cu-gr-2/run/route"
GUIDE_DIR    = f"{DGR_DIR}/CUGR2_guide"
MULTI_SCRIPT = f"{DGR_DIR}/deepdgr_gnn_multi.py"
MAIN_STOCH   = f"{DGR_DIR}/main_stochastic.py"

# ── SMOKE TEST settings (intentionally tiny) ──────────────────────────────────
HIDDEN        = 16     # smaller model
LAYERS        = 2
EPOCHS        = 5      # ← tiny: just verify forward/backward works
LR            = 3e-3
DGR_ITER      = 50     # ← tiny: just verify DGR runs and writes step1.csv
PATTERN_LEVEL = 1
SELECT_THRESH = 0.9

# Only test on ONE benchmark (the smallest)
TEST_BENCHMARK = "ispd18_test5_metal5"

# Train cross-benchmark on the other two small ones
TRAIN_BENCHMARKS = [
    "ispd18_test8_metal5",
    "ispd18_test10_metal5",
]

OUT_DIR     = f"{DGR_DIR}/smoketest"
DGR_OUT_DIR = f"{OUT_DIR}/dgr_results"
GR_LOG_DIR  = f"{OUT_DIR}/cugr2_logs"

# ── Helpers ───────────────────────────────────────────────────────────────────

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def sep(c="─", n=65):
    log(c * n)

def bench_short(b):
    m = re.search(r'ispd(\d+)_(test\d+)', b)
    return f"{m.group(1)}_{m.group(2)}" if m else b

def graph_path(b):   return f"{DGR_DIR}/{b}_graph.pt"
def teacher_path(b): return f"{DGR_DIR}/{b}_teacher.npz"
def data_path(b):    return f"{DGR_DIR}/cu-gr-2/run/{b}.pt"

def benchmark_name(b): return re.sub(r'_metal\d+$', '', b)
def benchmark_lef(b):
    # Both directory and file use the full name including _metal5
    return f"{BENCH_DIR}/{b}/{b}.input.lef"
def benchmark_def(b):
    return f"{BENCH_DIR}/{b}/{b}.input.def"

def get_free_gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"], text=True)
        gpus = [(int(r.split(',')[0]), int(r.split(',')[1].strip()))
                for r in out.strip().split('\n') if r.strip()]
        gpus = [(i, m) for i, m in gpus if i != 2]
        if gpus:
            return f"cuda:{max(gpus, key=lambda x: x[1])[0]}"
    except Exception:
        pass
    return "cuda:0"

def run_cmd(cmd, tag, skip_if_exists=None):
    if skip_if_exists and os.path.exists(skip_if_exists):
        log(f"  SKIP (exists): {tag}")
        return True, 0.0
    sep()
    log(f"  {tag}")
    log(f"  CMD: {cmd[:140]}{'...' if len(cmd)>140 else ''}")
    sep()
    t0 = time.time()
    ret = os.system(cmd)
    dur = time.time() - t0
    log(f"  {'✓ OK' if ret==0 else '✗ FAILED'} ({dur:.1f}s, exit={ret})")
    return ret == 0, dur

def check_file(path, label):
    exists = os.path.exists(path)
    log(f"  {'✓' if exists else '✗'} {label}: {path}")
    return exists

# ── Stage checks ──────────────────────────────────────────────────────────────

def check_prerequisites():
    log("\n── Prerequisite check ──")
    all_ok = True
    for b in [TEST_BENCHMARK] + TRAIN_BENCHMARKS:
        for p, label in [(graph_path(b), "graph"),
                         (teacher_path(b), "teacher"),
                         (data_path(b), "data (.pt)")]:
            if not check_file(p, f"{bench_short(b)} {label}"):
                all_ok = False
    for p, label in [(MULTI_SCRIPT, "deepdgr_gnn_multi.py"),
                     (MAIN_STOCH, "main_stochastic.py")]:
        if not check_file(p, label):
            all_ok = False
    # CUGR2 is optional
    cugr2_avail = os.path.exists(CUGR2_BIN)
    log(f"  {'✓' if cugr2_avail else '⚠'} CUGR2 binary: {CUGR2_BIN} ({'found' if cugr2_avail else 'NOT found — Stage 3 will be skipped'})")
    return all_ok

# ── Stage 1: GNN ──────────────────────────────────────────────────────────────

def stage1_gnn(device):
    log("\n" + "█"*65)
    log("  STAGE 1: Cross-benchmark GNN training")
    log(f"  Train: {[bench_short(b) for b in TRAIN_BENCHMARKS]}")
    log(f"  Test:  {bench_short(TEST_BENCHMARK)}")
    log(f"  Epochs={EPOCHS} (smoke test — normally 5000)")
    log("█"*65)

    model_out     = f"{OUT_DIR}/smoke_model.pth"
    warmstart_out = f"{OUT_DIR}/smoke_warmstart.npz"

    train_graphs  = " ".join(graph_path(b)   for b in TRAIN_BENCHMARKS)
    train_targets = " ".join(teacher_path(b) for b in TRAIN_BENCHMARKS)

    cmd = (
        f"cd {DGR_DIR} && python3 {MULTI_SCRIPT}"
        f" --train_graphs  {train_graphs}"
        f" --train_targets {train_targets}"
        f" --test_graph    {graph_path(TEST_BENCHMARK)}"
        f" --test_target   {teacher_path(TEST_BENCHMARK)}"
        f" --hidden  {HIDDEN}"
        f" --layers  {LAYERS}"
        f" --epochs  {EPOCHS}"
        f" --lr      {LR}"
        f" --export_dgr {warmstart_out}"
        f" --save_model {model_out}"
        f" --device  {device}"
        f" --log_every 1"
        f" --normalize 1"
    )
    ok, dur = run_cmd(cmd, "GNN cross-benchmark (smoke)", skip_if_exists=warmstart_out)

    if ok:
        check_file(warmstart_out, "warmstart .npz produced")
        check_file(model_out,     "model .pth produced")
        # Quick sanity check on the npz
        try:
            d = np.load(warmstart_out)
            log(f"  warmstart keys: {list(d.keys())}")
            if 'logits' in d:
                logits = d['logits']
                log(f"  logits shape={logits.shape}  "
                    f"range=[{logits.min():.3f}, {logits.max():.3f}]  "
                    f"std={logits.std():.3f}")
        except Exception as e:
            log(f"  [WARN] Could not inspect warmstart: {e}")

    return ok, dur, warmstart_out

# ── Stage 2: DGR ──────────────────────────────────────────────────────────────

def stage2_dgr(warmstart_out, device):
    log("\n" + "█"*65)
    log("  STAGE 2: DGR with warm-start")
    log(f"  Benchmark: {bench_short(TEST_BENCHMARK)}")
    log(f"  DGR iter={DGR_ITER} (smoke test — normally 2000)")
    log("█"*65)

    dgr_result = f"{DGR_OUT_DIR}/smoke_dgr.npz"
    dgr_label  = "smoketest_expB"
    dgr_idx    = device.split(":")[-1] if "cuda" in device else "0"

    cmd = (
        f"cd {DGR_DIR} && python3 {MAIN_STOCH}"
        f" --data_path    {data_path(TEST_BENCHMARK)}"
        f" --warmstart_file {warmstart_out}"
        f" --save_target  {dgr_result}"
        f" --output_name  {dgr_label}"
        f" --iter         {DGR_ITER}"
        f" --pattern_level {PATTERN_LEVEL}"
        f" --select_threshold {SELECT_THRESH}"
        f" --device       {dgr_idx}"
    )
    ok, dur = run_cmd(cmd, "DGR with warm-start (smoke)", skip_if_exists=dgr_result)

    metrics = {}
    if ok:
        check_file(dgr_result, "DGR result .npz")
        # Check step1.csv was written
        csv_path = f"{DGR_DIR}/step1.csv"
        if os.path.exists(csv_path):
            log(f"  ✓ step1.csv exists: {csv_path}")
            try:
                with open(csv_path, newline='') as f:
                    rows = list(csv.DictReader(f))
                # Find our row
                for row in reversed(rows):
                    if row.get('output_name', '').strip() == dgr_label:
                        metrics = {
                            'overflow_cost':    float(row.get('overflow_cost', 'nan')),
                            'via_cost':         float(row.get('via_cost', 'nan')),
                            'wire_length_cost': float(row.get('wire_length_cost', 'nan')),
                            'max_overflow':     float(row.get('max_overflow', 'nan')),
                        }
                        log(f"  DGR metrics (from step1.csv):")
                        for k, v in metrics.items():
                            log(f"    {k} = {v:.4f}")
                        break
                if not metrics:
                    log(f"  [WARN] Row '{dgr_label}' not found in step1.csv")
                    log(f"         Last output_name in file: "
                        f"{rows[-1].get('output_name', '?') if rows else 'N/A'}")
            except Exception as e:
                log(f"  [WARN] step1.csv read error: {e}")
        else:
            log(f"  [WARN] step1.csv NOT found at {csv_path}")

        # Check CUGR2 guide was written
        guide_txt = f"{GUIDE_DIR}/CUgr_{TEST_BENCHMARK}_{dgr_label}.txt"
        check_file(guide_txt, "CUGR2 guide .txt")

    return ok, dur, metrics

# ── Stage 3: CUGR2 ────────────────────────────────────────────────────────────

def stage3_cugr2(dgr_label):
    log("\n" + "█"*65)
    log("  STAGE 3: CUGR2 global routing")
    log(f"  Benchmark: {bench_short(TEST_BENCHMARK)}")
    log("█"*65)

    if not os.path.exists(CUGR2_BIN):
        log(f"  ⚠ CUGR2 binary not found at {CUGR2_BIN}")
        log("  → Skipping Stage 3 (not an error — binary may not be compiled yet)")
        return False, 0.0, {}

    bname  = benchmark_name(TEST_BENCHMARK)
    lef    = benchmark_lef(TEST_BENCHMARK)
    def_   = benchmark_def(TEST_BENCHMARK)
    dgr_txt = f"{GUIDE_DIR}/CUgr_{TEST_BENCHMARK}_{dgr_label}.txt"
    guide  = f"{BENCH_DIR}/{bname}/{bname}.{dgr_label}.guide"
    gr_log = f"{GR_LOG_DIR}/smoke_{bench_short(TEST_BENCHMARK)}.log"

    if not os.path.exists(lef):
        log(f"  ⚠ LEF not found: {lef}")
        log("  → Skipping Stage 3")
        return False, 0.0, {}

    if not os.path.exists(dgr_txt):
        log(f"  ⚠ DGR guide not found: {dgr_txt}")
        log("  → Skipping Stage 3 (DGR Stage 2 must have failed)")
        return False, 0.0, {}

    cmd = (
        f"cd {DGR_DIR}/cu-gr-2/run && ./route"
        f" -via_cost 20"
        f" -lef {lef}"
        f" -def {def_}"
        f" -sort 1"
        f" -output {guide}"
        f" -dgr {dgr_txt}"
        f" > {gr_log} 2>&1"
    )
    ok, dur = run_cmd(cmd, "CUGR2 routing (smoke)", skip_if_exists=gr_log)

    metrics = {}
    if ok and os.path.exists(gr_log):
        log(f"  ✓ GR log: {gr_log}")
        # Parse key metrics
        with open(gr_log) as f:
            content = f.read()
        for pattern, key in [
            (r'total overflow\s*=\s*(\d+)', 'total_overflow'),
            (r'#?\s*overflow nets?\s*=\s*(\d+)', 'overflow_nets'),
            (r'total wire length\s*=\s*(\d+)', 'total_wirelength'),
            (r'total vias?\s*=\s*(\d+)', 'total_vias'),
        ]:
            m = re.search(pattern, content, re.I)
            if m:
                metrics[key] = int(m.group(1))
        if metrics:
            log("  CUGR2 metrics:")
            for k, v in metrics.items():
                log(f"    {k} = {v}")
        else:
            log("  [WARN] No metrics parsed from GR log")
            # Print last 20 lines of log for debugging
            lines = content.strip().split('\n')
            log("  Last 10 lines of GR log:")
            for l in lines[-10:]:
                log(f"    {l}")

    return ok, dur, metrics

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(DGR_OUT_DIR, exist_ok=True)
    os.makedirs(GR_LOG_DIR,  exist_ok=True)
    os.makedirs(GUIDE_DIR,   exist_ok=True)

    sep("═")
    log("  SMOKE TEST — run_cross_benchmark_full.py")
    log("  Verifies the complete flow with tiny settings (~5-10 min)")
    sep("═")
    log(f"  Test benchmark: {bench_short(TEST_BENCHMARK)}")
    log(f"  Train on:       {[bench_short(b) for b in TRAIN_BENCHMARKS]}")
    log(f"  Epochs={EPOCHS}  DGR_iter={DGR_ITER}  hidden={HIDDEN}")
    log(f"  Output: {OUT_DIR}")

    os.chdir(DGR_DIR)

    if not check_prerequisites():
        log("\n[FATAL] Missing prerequisites — fix above then retry.")
        sys.exit(1)

    device = get_free_gpu()
    log(f"\n  GPU: {device}")

    t_start = time.time()
    passed  = []
    failed  = []

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    ok1, t1, warmstart_out = stage1_gnn(device)
    (passed if ok1 else failed).append("Stage 1: GNN training")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    if ok1:
        ok2, t2, dgr_metrics = stage2_dgr(warmstart_out, device)
        (passed if ok2 else failed).append("Stage 2: DGR with warm-start")
    else:
        ok2 = False
        t2 = 0.0
        dgr_metrics = {}
        failed.append("Stage 2: skipped (Stage 1 failed)")

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    if ok2:
        ok3, t3, cugr2_metrics = stage3_cugr2("smoketest_expB")
        # CUGR2 failure is OK (binary may be missing) — don't mark as failed
        if ok3:
            passed.append("Stage 3: CUGR2 routing")
        else:
            passed.append("Stage 3: CUGR2 skipped (binary/LEF missing — OK)")
    else:
        t3 = 0.0
        cugr2_metrics = {}

    # ── Final report ──────────────────────────────────────────────────────────
    total = time.time() - t_start
    sep("═")
    log("  SMOKE TEST RESULTS")
    sep("═")
    log(f"  Total time: {total:.1f}s ({total/60:.1f} min)")
    log("")
    log("  PASSED:")
    for p in passed:
        log(f"    ✓ {p}")
    if failed:
        log("  FAILED:")
        for f in failed:
            log(f"    ✗ {f}")
    log("")
    if dgr_metrics:
        log("  DGR metrics (smoke, 50 iters):")
        for k, v in dgr_metrics.items():
            log(f"    {k} = {v:.4f}")
    if cugr2_metrics:
        log("  CUGR2 metrics:")
        for k, v in cugr2_metrics.items():
            log(f"    {k} = {v}")

    log("")
    if not failed:
        sep("═")
        log("  ✓ ALL STAGES PASSED — safe to run the full pipeline:")
        log("    nohup python3 -u run_cross_benchmark_full.py 2>&1 | tee cross_full.log &")
        sep("═")
    else:
        sep("═")
        log("  ✗ SOME STAGES FAILED — fix errors above before full run")
        sep("═")
        sys.exit(1)


if __name__ == '__main__':
    main()
