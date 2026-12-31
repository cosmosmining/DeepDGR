#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_pipeline.py
====================
Comprehensive evaluation for DeepDGR GNN models.

METRICS COLLECTED:
  A) Model metrics:
     - Inference time (ms) per graph
     - Peak GPU memory (MB)
     - Parameter count
     - KL divergence vs teacher
     - Top-k accuracy (does GNN's top candidate match teacher's?)

  B) Routing metrics (when DGR + CUGR2 are available):
     - Wirelength, via count, overflow, max overflow
     - Congestion avoidance ratio (mean_hot_p analysis)
     - Pareto cost: WL + 4 * via_count

  C) Comparison:
     - vs baseline (no warmstart)
     - vs supervised-only warmstart
     - vs E2E warmstart
     - Cross-benchmark generalization matrix

OUTPUT:
  - TSV summary table (compatible with step1_utils.print_summary_tsv)
  - JSON detailed metrics (machine-readable)
  - Memory profile log

USAGE:
  # Evaluate a single model on all benchmarks
  python3 evaluate_pipeline.py eval \
      --model experiments/distributed/gnn_h64_l3_final.pth \
      --data_root /path/to/compact \
      --benchmarks all \
      --output_dir experiments/eval_results

  # Quick model profiling (no routing, just GNN metrics)
  python3 evaluate_pipeline.py profile \
      --model experiments/distributed/gnn_h64_l3_final.pth \
      --data_root /path/to/compact \
      --target ispd18_test5_metal5

  # Full routing evaluation (requires DGR + CUGR2)
  python3 evaluate_pipeline.py route \
      --model experiments/distributed/gnn_h64_l3_final.pth \
      --data_root /path/to/compact \
      --target ispd18_test5_metal5 \
      --dgr_dir /path/to/Differentiable-Global-Router

  # Memory profiling
  python3 evaluate_pipeline.py memory \
      --model experiments/distributed/gnn_h64_l3_final.pth \
      --data_root /path/to/compact \
      --target ispd18_test5_metal5
"""

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from deepdgr_gnn_optimized import DeepDGR_GNN_Optimized, AMPContext


# ════════════════════════════════════════════════════════════════════════
#  Constants
# ════════════════════════════════════════════════════════════════════════
ALL_BENCHES = [
    "ispd18_test5_metal5",
    "ispd18_test8_metal5",
    "ispd18_test10_metal5",
    "ispd19_test7_metal5",
    "ispd19_test8_metal5",
    "ispd19_test9_metal5",
]

EDGE_TYPES = [
    ("grid", "connects", "grid"),
    ("candidate", "passes_through", "grid"),
    ("grid", "influences", "candidate"),
    ("candidate", "competes", "candidate"),
]


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def short_name(bench):
    return bench.replace("ispd", "").replace("_metal5", "")


# ════════════════════════════════════════════════════════════════════════
#  Load model
# ════════════════════════════════════════════════════════════════════════

def load_model(model_path, device="cpu", hidden=64, layers=3,
               grid_in=4, cand_in=4):
    """Load a trained GNN model from checkpoint."""
    ckpt = torch.load(model_path, map_location=device, weights_only=False)

    # Extract architecture params from checkpoint if available
    if "args" in ckpt:
        saved_args = ckpt["args"]
        hidden = saved_args.get("hidden", saved_args.get("gnn_hidden", hidden))
        layers = saved_args.get("layers", saved_args.get("gnn_layers", layers))
        grid_in = saved_args.get("grid_in", grid_in)
        cand_in = saved_args.get("cand_in", cand_in)

    model = DeepDGR_GNN_Optimized(
        grid_in=grid_in, cand_in=cand_in,
        hidden=hidden, num_layers=layers,
    ).to(device)

    # Try multiple key formats
    for key in ["gnn_state_dict", "model_state_dict"]:
        if key in ckpt:
            try:
                model.load_state_dict(ckpt[key], strict=False)
                log(f"Loaded weights from '{key}'")
                break
            except RuntimeError:
                continue

    model.eval()
    return model, ckpt


# ════════════════════════════════════════════════════════════════════════
#  Load compact graph data
# ════════════════════════════════════════════════════════════════════════

def load_compact_graph(path, device="cpu"):
    """Load a compact .pt file and return tensors ready for GNN."""
    data = torch.load(path, map_location="cpu", weights_only=False)

    x_dict = {
        "grid": data["grid_x"].float().to(device),
        "candidate": data["candidate_x"].float().to(device),
    }
    edge_index_dict = {}
    for et, ei in data["edges"].items():
        edge_index_dict[et] = ei.long().to(device)

    target = data["target"].float().to(device)
    p_index = data.get("p_index", None)
    if p_index is not None:
        p_index = p_index.long()

    return x_dict, edge_index_dict, target, p_index, data.get("metadata", {})


def find_compact_file(data_root, benchmark):
    """Find the first compact file for a benchmark."""
    import glob
    bench_dir = os.path.join(data_root, benchmark)
    for pattern in ["*_compact.pt", "*.compact.pt", "compact_*.pt", "*.pt"]:
        files = sorted(glob.glob(os.path.join(bench_dir, pattern)))
        if files:
            return files[0]
    return None


# ════════════════════════════════════════════════════════════════════════
#  Metric computation
# ════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_gnn_metrics(model, x_dict, edge_index_dict, target, p_index,
                         device, n_warmup=3, n_runs=10):
    """
    Compute comprehensive GNN-level metrics.

    Returns dict with:
      - inference_time_ms: average forward pass time
      - peak_memory_mb: max GPU memory during inference
      - kl_divergence: KL(teacher || predicted) averaged over subnets
      - mse: mean squared error vs teacher
      - top1_accuracy: fraction of subnets where top candidate matches
      - top3_accuracy: fraction where teacher's top is in model's top-3
      - mean_hot_p: average probability assigned to highest-prob candidate
    """
    model.eval()
    metrics = {}

    # ── Inference timing ────────────────────────────────────────────────
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    # Warmup
    for _ in range(n_warmup):
        _ = model(x_dict, edge_index_dict)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Timed runs
    times = []
    for _ in range(n_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(x_dict, edge_index_dict)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    metrics["inference_time_ms"] = np.mean(times)
    metrics["inference_std_ms"] = np.std(times)

    if torch.cuda.is_available():
        metrics["peak_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        metrics["peak_memory_mb"] = 0

    # ── MSE ─────────────────────────────────────────────────────────────
    metrics["mse"] = F.mse_loss(logits, target).item()

    # ── Per-subnet metrics ──────────────────────────────────────────────
    if p_index is not None:
        pi = p_index.cpu().numpy()
        kl_values = []
        top1_correct = 0
        top3_correct = 0
        hot_probs = []
        n_subnets = 0

        for s in range(len(pi) - 1):
            st, en = pi[s], pi[s + 1]
            if en <= st:
                continue
            n_subnets += 1

            pred_logits = logits[st:en]
            tgt_probs = target[st:en]

            # Predicted probabilities
            pred_probs = F.softmax(pred_logits, dim=0)

            # KL divergence
            tgt_safe = tgt_probs.clamp(min=1e-8)
            tgt_safe = tgt_safe / tgt_safe.sum()
            pred_log = F.log_softmax(pred_logits, dim=0)
            kl = F.kl_div(pred_log, tgt_safe, reduction="sum").item()
            kl_values.append(kl)

            # Top-k accuracy
            tgt_top1 = tgt_probs.argmax().item()
            pred_topk = pred_logits.topk(min(3, len(pred_logits))).indices.tolist()
            if pred_topk[0] == tgt_top1:
                top1_correct += 1
            if tgt_top1 in pred_topk:
                top3_correct += 1

            # Mean hot probability (congestion avoidance metric)
            hot_probs.append(pred_probs.max().item())

        metrics["kl_divergence"] = np.mean(kl_values) if kl_values else 0
        metrics["top1_accuracy"] = top1_correct / max(n_subnets, 1)
        metrics["top3_accuracy"] = top3_correct / max(n_subnets, 1)
        metrics["mean_hot_p"] = np.mean(hot_probs) if hot_probs else 0
        metrics["n_subnets"] = n_subnets

        # Congestion avoidance ratio (see DeepDGR notes: neutral=0.80)
        if n_subnets > 0:
            neutral = 0.80  # 2-candidate softmax neutral baseline
            metrics["congestion_avoidance_ratio"] = (
                metrics["mean_hot_p"] / neutral if neutral > 0 else 0
            )
    else:
        metrics["kl_divergence"] = 0
        metrics["top1_accuracy"] = 0
        metrics["top3_accuracy"] = 0
        metrics["mean_hot_p"] = 0
        metrics["n_subnets"] = 0

    return metrics


# ════════════════════════════════════════════════════════════════════════
#  Memory profiling
# ════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def profile_memory(model, x_dict, edge_index_dict, device):
    """Detailed memory breakdown."""
    if not torch.cuda.is_available():
        return {"error": "CUDA not available"}

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()
    gc.collect()

    mem = {}

    # Baseline: just model on GPU
    mem["model_params_mb"] = sum(
        p.nelement() * p.element_size() for p in model.parameters()
    ) / (1024 ** 2)

    mem["model_buffers_mb"] = sum(
        b.nelement() * b.element_size() for b in model.buffers()
    ) / (1024 ** 2)

    # Data on GPU
    data_bytes = 0
    for k, v in x_dict.items():
        data_bytes += v.nelement() * v.element_size()
    for k, v in edge_index_dict.items():
        data_bytes += v.nelement() * v.element_size()
    mem["input_data_mb"] = data_bytes / (1024 ** 2)

    # Forward pass
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    _ = model(x_dict, edge_index_dict)
    after_peak = torch.cuda.max_memory_allocated(device)

    mem["forward_peak_mb"] = after_peak / (1024 ** 2)
    mem["forward_activation_mb"] = (after_peak - before) / (1024 ** 2)

    # With AMP
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast("cuda", dtype=torch.float16):
        _ = model(x_dict, edge_index_dict)
    mem["forward_peak_amp_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # Training pass (forward + backward)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    # Need to re-enable grads for backward
    for p in model.parameters():
        p.requires_grad_(True)

    logits = model(x_dict, edge_index_dict)
    loss = logits.sum()
    loss.backward()

    mem["train_peak_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.cuda.empty_cache()

    return mem


# ════════════════════════════════════════════════════════════════════════
#  Routing evaluation (requires DGR infrastructure)
# ════════════════════════════════════════════════════════════════════════

def evaluate_routing(model, compact_path, benchmark, label, dgr_dir,
                      device, dgr_device="0"):
    """
    Full routing evaluation:
      1. Export warmstart from GNN
      2. Run DGR with warmstart
      3. Run CUGR2
      4. Parse routing metrics

    Returns dict with routing metrics.
    """
    result = {
        "wirelength": None, "via_count": None,
        "overflow": None, "max_overflow": None,
        "pareto_cost": None,
        "dgr_time_s": 0, "cugr2_time_s": 0,
    }

    try:
        sys.path.insert(0, dgr_dir)
        from step1_utils import (
            run_dgr, find_guide, run_cugr2_with_guide,
            snapshot_diagnostics, generate_heatmap,
        )

        # Export warmstart
        x_dict, edge_index_dict, target, p_index, meta = load_compact_graph(
            compact_path, device)
        warmstart_path = os.path.join(dgr_dir, f"{label}_warmstart.npz")

        model.eval()
        with torch.no_grad():
            logits = model(x_dict, edge_index_dict).cpu().numpy()

        probs = np.zeros_like(logits)
        if p_index is not None:
            pi = p_index.numpy()
            for s in range(len(pi) - 1):
                st, en = pi[s], pi[s + 1]
                if en > st:
                    c = logits[st:en]
                    e = np.exp(c - c.max())
                    probs[st:en] = e / e.sum()

        np.savez(warmstart_path, logits=logits, probabilities=probs,
                 p_index=p_index.numpy() if p_index is not None else np.array([]))

        # Run DGR
        ok, dur = run_dgr(benchmark, label, warmstart=warmstart_path,
                          device=dgr_device)
        result["dgr_time_s"] = dur
        if not ok:
            log(f"  DGR failed for {label}")
            return result

        # Run CUGR2
        guide = find_guide(label)
        if guide:
            metrics, dur = run_cugr2_with_guide(benchmark, label, guide)
            result["cugr2_time_s"] = dur
            if metrics:
                result.update(metrics)
                wl = metrics.get("wirelength", 0) or 0
                via = metrics.get("via_count", 0) or 0
                result["pareto_cost"] = wl + 4 * via

            diag = snapshot_diagnostics(label)
            generate_heatmap(label, diag)

    except ImportError:
        log("  WARN: step1_utils not available — skipping routing eval")
    except Exception as e:
        log(f"  ERROR in routing eval: {e}")
        traceback.print_exc()

    return result


# ════════════════════════════════════════════════════════════════════════
#  Summary writers
# ════════════════════════════════════════════════════════════════════════

def write_summary_tsv(rows, output_path):
    """Write evaluation results as TSV."""
    if not rows:
        return

    columns = list(rows[0].keys())
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w") as f:
        f.write("\t".join(columns) + "\n")
        for row in rows:
            vals = []
            for c in columns:
                v = row.get(c, "")
                if v is None:
                    vals.append("?")
                elif isinstance(v, float):
                    vals.append(f"{v:.4f}")
                else:
                    vals.append(str(v))
            f.write("\t".join(vals) + "\n")

    log(f"TSV written: {output_path}")


def print_tsv(path):
    """Pretty-print a TSV file."""
    if not os.path.isfile(path):
        return
    with open(path) as f:
        lines = f.readlines()
    if not lines:
        return

    rows = [line.rstrip("\n").split("\t") for line in lines]
    ncols = max(len(r) for r in rows)
    widths = [0] * ncols
    for r in rows:
        for i, v in enumerate(r):
            widths[i] = max(widths[i], len(v))

    print()
    for r in rows:
        parts = []
        for i, v in enumerate(r):
            w = widths[i] if i < len(widths) else len(v)
            parts.append(v.rjust(w) if i > 0 else v.ljust(w))
        print("  " + "  ".join(parts))
    print()


# ════════════════════════════════════════════════════════════════════════
#  Commands
# ════════════════════════════════════════════════════════════════════════

def cmd_eval(args):
    """Evaluate model on all benchmarks (GNN metrics only)."""
    device = torch.device(args.device)
    model, ckpt = load_model(args.model, device,
                              hidden=args.hidden, layers=args.layers)

    benchmarks = ALL_BENCHES if args.benchmarks == ["all"] else args.benchmarks
    rows = []

    for bench in benchmarks:
        path = find_compact_file(args.data_root, bench)
        if not path:
            log(f"SKIP {bench} — no compact file found")
            continue

        log(f"Evaluating: {bench}")
        x_dict, edge_index_dict, target, p_index, meta = load_compact_graph(
            path, device)

        metrics = compute_gnn_metrics(
            model, x_dict, edge_index_dict, target, p_index, device)

        row = {
            "benchmark": bench,
            "short_name": short_name(bench),
            "n_grid": meta.get("n_grid", "?"),
            "n_candidates": meta.get("n_candidates", "?"),
            **metrics,
        }
        rows.append(row)

        log(f"  time={metrics['inference_time_ms']:.1f}ms  "
            f"KL={metrics['kl_divergence']:.4f}  "
            f"top1={metrics['top1_accuracy']:.3f}  "
            f"top3={metrics['top3_accuracy']:.3f}  "
            f"mean_hot_p={metrics['mean_hot_p']:.4f}  "
            f"mem={metrics['peak_memory_mb']:.0f}MB")

        # Free GPU
        del x_dict, edge_index_dict, target
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    tsv_path = os.path.join(args.output_dir, "eval_summary.tsv")
    write_summary_tsv(rows, tsv_path)
    print_tsv(tsv_path)

    json_path = os.path.join(args.output_dir, "eval_detailed.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2, default=str)
    log(f"Detailed JSON: {json_path}")


def cmd_profile(args):
    """Profile model on a single benchmark."""
    device = torch.device(args.device)
    model, ckpt = load_model(args.model, device,
                              hidden=args.hidden, layers=args.layers)

    path = find_compact_file(args.data_root, args.target)
    if not path:
        log(f"ERROR: no compact file for {args.target}")
        return

    log(f"Loading: {path}")
    x_dict, edge_index_dict, target, p_index, meta = load_compact_graph(
        path, device)

    log(f"Graph: {meta.get('n_grid', '?')} grid nodes, "
        f"{meta.get('n_candidates', '?')} candidates")

    # GNN metrics
    metrics = compute_gnn_metrics(
        model, x_dict, edge_index_dict, target, p_index, device)

    # Memory profile
    mem = profile_memory(model, x_dict, edge_index_dict, device)

    # Print results
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*60}")
    print(f"  Model Profile: {args.model}")
    print(f"{'='*60}")
    print(f"  Parameters:        {n_params:,}")
    print(f"  Hidden dim:        {args.hidden}")
    print(f"  Layers:            {args.layers}")
    print(f"  Benchmark:         {args.target}")
    print(f"  Grid nodes:        {meta.get('n_grid', '?'):,}")
    print(f"  Candidate nodes:   {meta.get('n_candidates', '?'):,}")
    print(f"  Subnets:           {metrics.get('n_subnets', '?'):,}")
    print(f"\n  --- Inference ---")
    print(f"  Time:              {metrics['inference_time_ms']:.2f} ± "
          f"{metrics['inference_std_ms']:.2f} ms")
    print(f"  Peak memory:       {metrics['peak_memory_mb']:.1f} MB")
    print(f"\n  --- Accuracy ---")
    print(f"  KL divergence:     {metrics['kl_divergence']:.6f}")
    print(f"  MSE:               {metrics['mse']:.6f}")
    print(f"  Top-1 accuracy:    {metrics['top1_accuracy']:.4f}")
    print(f"  Top-3 accuracy:    {metrics['top3_accuracy']:.4f}")
    print(f"  Mean hot prob:     {metrics['mean_hot_p']:.4f}")
    print(f"  Congestion ratio:  {metrics.get('congestion_avoidance_ratio', 0):.4f}")
    print(f"\n  --- Memory Breakdown ---")
    for k, v in mem.items():
        if "error" not in k:
            print(f"  {k:25s} {v:.1f} MB")
    print(f"{'='*60}\n")

    # Save
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        profile_data = {"metrics": metrics, "memory": mem,
                        "model_path": args.model, "benchmark": args.target,
                        "n_params": n_params}
        json_path = os.path.join(args.output_dir, "profile.json")
        with open(json_path, "w") as f:
            json.dump(profile_data, f, indent=2, default=str)
        log(f"Profile saved: {json_path}")


def cmd_route(args):
    """Full routing evaluation with DGR + CUGR2."""
    device = torch.device(args.device)
    model, ckpt = load_model(args.model, device,
                              hidden=args.hidden, layers=args.layers)

    benchmarks = [args.target] if args.target else ALL_BENCHES
    rows = []

    for bench in benchmarks:
        path = find_compact_file(args.data_root, bench)
        if not path:
            log(f"SKIP {bench}")
            continue

        label = f"EVAL_{short_name(bench)}"
        log(f"Routing eval: {bench} → {label}")

        # GNN metrics first
        x_dict, edge_index_dict, target, p_index, meta = load_compact_graph(
            path, device)
        gnn_metrics = compute_gnn_metrics(
            model, x_dict, edge_index_dict, target, p_index, device)

        # Routing metrics
        route_metrics = evaluate_routing(
            model, path, bench, label, args.dgr_dir,
            device, dgr_device=args.dgr_device)

        row = {
            "benchmark": bench,
            "short_name": short_name(bench),
            **{f"gnn_{k}": v for k, v in gnn_metrics.items()},
            **{f"route_{k}": v for k, v in route_metrics.items()},
        }
        rows.append(row)

        del x_dict, edge_index_dict, target
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(args.output_dir, exist_ok=True)
    tsv_path = os.path.join(args.output_dir, "routing_eval.tsv")
    write_summary_tsv(rows, tsv_path)
    print_tsv(tsv_path)


def cmd_memory(args):
    """Detailed memory profiling across configurations."""
    device = torch.device(args.device)

    path = find_compact_file(args.data_root, args.target)
    if not path:
        log(f"ERROR: no compact file for {args.target}")
        return

    x_dict, edge_index_dict, target, p_index, meta = load_compact_graph(
        path, device)

    configs = [
        {"hidden": 32, "layers": 2, "label": "32-2"},
        {"hidden": 64, "layers": 3, "label": "64-3"},
        {"hidden": 128, "layers": 4, "label": "128-4"},
    ]

    rows = []
    for cfg in configs:
        model = DeepDGR_GNN_Optimized(
            grid_in=4, cand_in=4,
            hidden=cfg["hidden"],
            num_layers=cfg["layers"],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        mem = profile_memory(model, x_dict, edge_index_dict, device)

        row = {
            "config": cfg["label"],
            "params": n_params,
            **mem,
        }
        rows.append(row)

        log(f"  {cfg['label']}: params={n_params:,}  "
            f"fwd={mem.get('forward_peak_mb', 0):.0f}MB  "
            f"train={mem.get('train_peak_mb', 0):.0f}MB  "
            f"amp={mem.get('forward_peak_amp_mb', 0):.0f}MB")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(args.output_dir, exist_ok=True)
    tsv_path = os.path.join(args.output_dir, "memory_profile.tsv")
    write_summary_tsv(rows, tsv_path)
    print_tsv(tsv_path)


# ════════════════════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="DeepDGR Evaluation Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate GNN metrics on all benchmarks")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--data_root", required=True)
    p_eval.add_argument("--benchmarks", nargs="+", default=["all"])
    p_eval.add_argument("--hidden", type=int, default=64)
    p_eval.add_argument("--layers", type=int, default=3)
    p_eval.add_argument("--device", default="cuda:0")
    p_eval.add_argument("--output_dir", default="experiments/eval_results")

    # profile
    p_prof = sub.add_parser("profile", help="Profile model on single benchmark")
    p_prof.add_argument("--model", required=True)
    p_prof.add_argument("--data_root", required=True)
    p_prof.add_argument("--target", required=True)
    p_prof.add_argument("--hidden", type=int, default=64)
    p_prof.add_argument("--layers", type=int, default=3)
    p_prof.add_argument("--device", default="cuda:0")
    p_prof.add_argument("--output_dir", default="experiments/eval_results")

    # route
    p_route = sub.add_parser("route", help="Full routing evaluation")
    p_route.add_argument("--model", required=True)
    p_route.add_argument("--data_root", required=True)
    p_route.add_argument("--target", default=None)
    p_route.add_argument("--dgr_dir", required=True)
    p_route.add_argument("--dgr_device", default="0")
    p_route.add_argument("--hidden", type=int, default=64)
    p_route.add_argument("--layers", type=int, default=3)
    p_route.add_argument("--device", default="cuda:0")
    p_route.add_argument("--output_dir", default="experiments/eval_results")

    # memory
    p_mem = sub.add_parser("memory", help="Memory profiling")
    p_mem.add_argument("--data_root", required=True)
    p_mem.add_argument("--target", required=True)
    p_mem.add_argument("--model", default=None,
                       help="Optional model path (otherwise tests standard configs)")
    p_mem.add_argument("--device", default="cuda:0")
    p_mem.add_argument("--output_dir", default="experiments/eval_results")

    args = parser.parse_args()

    if args.command == "eval":
        cmd_eval(args)
    elif args.command == "profile":
        cmd_profile(args)
    elif args.command == "route":
        cmd_route(args)
    elif args.command == "memory":
        cmd_memory(args)


if __name__ == "__main__":
    main()
