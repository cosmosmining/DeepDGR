#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR GNN v2 -- Complete Rewrite

KEY IMPROVEMENTS:
  1. FAST CONVERGENCE: Replace KL loss (which converges slow) with:
       - Hard cross-entropy on argmax labels (fast signal)
       - ListNet ranking loss (preserves full probability ordering)
       - Optional margin loss to widen gap between best/worst candidate
     These give much stronger gradient signal than KL on near-uniform distributions.

  2. END-TO-END (TODO from Feb 17 notes):
       --mode e2e: GNN output REPLACES net.p in DGR.
       Gradients flow:  DGR_loss -> softmax -> GNN parameters
       This is exactly:
         "Now in DGR - self.p = torch.nn.Parameter(...)
          What we can do: replace self.p as output of GNN"

  3. PER-EPOCH LOGGING to CSV (--log_csv): records every epoch's
     loss, accuracy, gradient norm for later analysis.

  4. VISUALIZATION (--visualize): prints graph structure and
     per-node/edge attributes for small artificial benchmarks.
     Also exports a lightweight HTML with plotly (if available).

  5. TRANSFER LEARNING EVAL (--eval_transfer):
     Load a trained model and test accuracy on a NEW benchmark graph
     without retraining.

Training modes:
  supervised  : GNN learns to mimic DGR converged probabilities
                  Loss = CrossEntropy(argmax) + ListNet + margin
  physics     : GNN directly minimizes DGR overflow formula
  e2e         : GNN output fed into DGR objective, gradients flow back
                  (The key DeepDGR research contribution)

Usage examples:
  # Supervised training (best starting point):
  python deepdgr_gnn_v2.py --graph_path ispd18_test1_graph.pt \\
      --target_path ispd18_test1_teacher.npz --mode supervised \\
      --epochs 2000 --lr 0.001 --log_csv train_log.csv --device cuda:0

  # End-to-end (DGR gradients -> GNN):
  python deepdgr_gnn_v2.py --graph_path ispd18_test1_graph.pt \\
      --mode e2e --epochs 500 --lr 0.0003 --device cuda:0

  # Visualize a graph (use a small benchmark):
  python deepdgr_gnn_v2.py --graph_path small_graph.pt --visualize --epochs 0

  # Transfer learning: train on test1, eval on test2:
  python deepdgr_gnn_v2.py --graph_path ispd18_test1_graph.pt \\
      --target_path ispd18_test1_teacher.npz --mode supervised \\
      --epochs 1000 --save_model test1_model.pth
  python deepdgr_gnn_v2.py --graph_path ispd18_test2_graph.pt \\
      --target_path ispd18_test2_teacher.npz --mode supervised \\
      --epochs 0 --load_model test1_model.pth --eval_transfer
"""

import os
import sys
import csv
import argparse
import time
import math
import gc
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv, Linear
from torch_scatter import scatter_softmax, scatter_sum, scatter_max

# ===========================================================================
# 1.  HETEROGENEOUS GNN MODEL (same architecture, but now supports e2e)
# ===========================================================================

class DeepDGR_GNN(nn.Module):
    """
    Hetero GNN with 4 edge types matching the DeepDGR graph:
      grid   <-> grid          : capacity propagation in the routing grid
      candidate -> grid        : candidate wires affect grid congestion
      grid   -> candidate      : grid capacity informs candidate quality  (THE FIX)
      candidate <-> candidate  : within-subnet competition for same 2-pin sub-net

    The final output is one logit per candidate.
    After scatter_softmax over p_index_full these become selection probabilities
    that can directly replace net.p in DGR (e2e mode).
    """

    def __init__(self, grid_in=4, cand_in=4, hidden=64, num_layers=3, dropout=0.1):
        super().__init__()
        # Input projections
        self.grid_lin = nn.Sequential(Linear(grid_in, hidden), nn.ReLU(), nn.LayerNorm(hidden))
        self.cand_lin = nn.Sequential(Linear(cand_in, hidden), nn.ReLU(), nn.LayerNorm(hidden))

        self.convs = nn.ModuleList()
        self.norms_grid = nn.ModuleList()
        self.norms_cand = nn.ModuleList()

        for layer_i in range(num_layers):
            conv_dict = {
                ('grid', 'connects', 'grid'): SAGEConv((hidden, hidden), hidden, normalize=True),
                ('candidate', 'passes_through', 'grid'): SAGEConv((hidden, hidden), hidden, normalize=True),
                ('grid', 'influences', 'candidate'): SAGEConv((hidden, hidden), hidden, normalize=True),
                ('candidate', 'competes', 'candidate'): SAGEConv((hidden, hidden), hidden, normalize=True),
            }
            self.convs.append(HeteroConv(conv_dict, aggr='sum'))
            self.norms_grid.append(nn.LayerNorm(hidden))
            self.norms_cand.append(nn.LayerNorm(hidden))

        self.dropout = dropout

        # Prediction head: deeper MLP for better expressiveness
        self.head = nn.Sequential(
            Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            Linear(hidden, hidden // 2),
            nn.ReLU(),
            Linear(hidden // 2, 1)
        )

    def forward(self, x_dict, edge_index_dict):
        # Project inputs
        x_dict = {
            'grid': self.grid_lin(x_dict['grid']),
            'candidate': self.cand_lin(x_dict['candidate']),
        }

        for i, conv in enumerate(self.convs):
            out_dict = conv(x_dict, edge_index_dict)
            new_x = {}
            for key in x_dict:
                if key in out_dict:
                    h = out_dict[key] + x_dict[key]     # residual skip connection
                    h = self.norms_grid[i](h) if key == 'grid' else self.norms_cand[i](h)
                    h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
                    new_x[key] = h
                else:
                    new_x[key] = x_dict[key]
            x_dict = new_x

        return self.head(x_dict['candidate']).squeeze(-1)   # shape: [total_candidates]


# ===========================================================================
# 2.  IMPROVED LOSS FUNCTIONS  (the main fix for slow convergence)
# ===========================================================================

def per_subnet_softmax(logits, p_index_full, temperature=1.0):
    """Differentiable per-subnet softmax, used in both training and e2e."""
    return scatter_softmax(logits / temperature, p_index_full)


def compute_ce_loss(logits, target_probs, p_index_full, label_smoothing=0.1):
    """
    Hard Cross-Entropy Loss: for each subnet, treat the highest-probability
    candidate as the "correct" label and compute CE.

    WHY THIS IS FASTER THAN KL:
      KL loss on nearly-uniform targets (e.g. [0.51, 0.49]) gives tiny gradients
      because the current prediction barely needs to change to match.
      Hard CE forces the GNN to pick ONE winner per subnet, creating large
      gradients even when the teacher probabilities are close to uniform.

    label_smoothing: prevents overconfident outputs which hurt generalization.
    """
    # Get hard labels: argmax within each subnet
    # We do this by finding the best candidate per subnet using scatter_max
    num_cands = logits.shape[0]

    # Determine hard labels: for each candidate, is it the best in its subnet?
    # scatter_max returns (values, argmax indices into the global tensor)
    _, best_idx = scatter_max(target_probs, p_index_full, out=target_probs.new_zeros(p_index_full.max().item() + 1))
    # best_idx[s] = global index of the best candidate for subnet s
    subnet_ids = p_index_full  # shape [num_cands], subnet index per candidate

    # Build hard binary labels: 1 if this candidate is the best for its subnet
    hard_labels = torch.zeros(num_cands, device=logits.device)
    hard_labels[best_idx[subnet_ids]] = 1.0
    # Note: best_idx[subnet_ids] maps each candidate to its subnet's best candidate

    # But multiple candidates map to the same best_idx → only set 1.0 once
    # Correct approach: for each subnet, only its best_idx entry = 1.0
    hard_labels = torch.zeros(num_cands, device=logits.device)
    hard_labels.scatter_(0, best_idx, 1.0)   # mark the best candidate in each subnet

    # Label smoothing: spread epsilon across all candidates in subnet
    subnet_sizes = scatter_sum(torch.ones(num_cands, device=logits.device), p_index_full)
    eps_per_cand = label_smoothing / subnet_sizes[p_index_full]  # epsilon/|subnet|
    smooth_labels = hard_labels * (1.0 - label_smoothing) + eps_per_cand

    # Compute per-subnet log-softmax then dot with smooth_labels
    log_probs = scatter_softmax(logits, p_index_full).log().clamp(min=-100)
    # CE loss = -sum_i smooth_label_i * log_prob_i (averaged over all candidates)
    ce_loss = -(smooth_labels * log_probs).sum() / num_cands

    return ce_loss


def compute_listnet_loss(logits, target_probs, p_index_full, temperature=1.0):
    """
    ListNet Loss: minimize KL(softmax(target/T) || softmax(logits/T)).
    This preserves the full ranking information, not just the top-1.

    WHY BETTER THAN VANILLA KL:
      Original KL uses raw target probs as the reference. ListNet
      first sharpens them via its own temperature, producing a clearer
      signal about the ordering even when the original probs are flat.
    """
    pred_probs = scatter_softmax(logits / temperature, p_index_full)
    # Sharpen target to make it more decisive as a reference distribution
    sharp_target = scatter_softmax(target_probs / temperature, p_index_full)
    loss = F.kl_div(
        (pred_probs + 1e-10).log(),
        sharp_target,
        reduction='batchmean'
    )
    return loss


def compute_margin_loss(logits, target_probs, p_index_full, margin=0.5):
    """
    Margin Loss: for each subnet with >1 candidate, the best candidate's
    logit should be at least `margin` higher than any other.

    This directly encourages the GNN to produce peaked (decisive) outputs,
    which is exactly what DGR needs for a good warm-start.
    """
    num_cands = logits.shape[0]

    # Get the best candidate per subnet
    _, best_idx = scatter_max(target_probs, p_index_full,
                               out=target_probs.new_zeros(p_index_full.max().item() + 1))

    best_logits = logits[best_idx]      # [num_subnets]
    # Broadcast best logit back to all candidates in the same subnet
    best_logits_per_cand = best_logits[p_index_full]  # [num_cands]

    # For each candidate, we want: best_logit - this_logit >= margin
    # Only penalize where this_logit is NOT the best candidate
    is_best = torch.zeros(num_cands, dtype=torch.bool, device=logits.device)
    is_best.scatter_(0, best_idx, True)

    # Hinge: max(0, margin - (best_logit - other_logit))
    diff = best_logits_per_cand - logits    # should be >= margin for non-best
    hinge = F.relu(margin - diff)
    # Zero out the loss contribution from best candidates themselves
    hinge = hinge * (~is_best).float()

    return hinge.mean()


def compute_overflow_loss(probs, hor_path, ver_path, via_info,
                          cap_mat, via_layer, min_ulsc,
                          act_scale=0.5, xmax=None, ymax=None):
    """
    Physics loss: directly minimize overflow using DGR's formula (Eq 9-10 in paper).
    Used in 'physics' mode and 'e2e' mode.

    Matches exactly the DGR paper:
      overflow_cost = sum_e f(cap_e - d_e)
      where d_e = sum_{i in P_e} q_tree(i) * p_i
    """
    via_map, via_count = via_info
    device = probs.device

    # Wire demand on horizontal and vertical edges
    hor_demand = torch.matmul(hor_path, probs)      # [xmax*(ymax-1)]
    ver_demand = torch.matmul(ver_path, probs)      # [(xmax-1)*ymax]

    # Via contribution (turning point penalty from paper Eq 10)
    if xmax is not None and ymax is not None and via_map is not None:
        # via_map is sparse [grid_edges x candidates]
        via_congestion = torch.sparse.mm(via_map, probs.unsqueeze(1)).squeeze(1)
        try:
            via_congestion = via_congestion.view(xmax, ymax)
            hor_via = ((via_congestion[:, :-1] + via_congestion[:, 1:]) * via_layer / 2).flatten()
            ver_via = ((via_congestion[:-1, :] + via_congestion[1:, :]) * via_layer / 2).flatten()
            hor_demand = hor_demand + hor_via
            ver_demand = ver_demand + ver_via
        except Exception:
            pass    # Skip via if shape is unexpected

    hor_cap = cap_mat[0].flatten().to(device)
    ver_cap = cap_mat[1].flatten().to(device)

    # Sigmoid activation (best per DGR paper experiments, Figure 6)
    overflow = (
        torch.sum(torch.sigmoid((hor_demand - hor_cap) * act_scale)) +
        torch.sum(torch.sigmoid((ver_demand - ver_cap) * act_scale))
    ) * min_ulsc

    return overflow


# ===========================================================================
# 3.  ACCURACY METRICS
# ===========================================================================

def compute_subnet_accuracy(logits_detach, target_probs, p_index):
    """
    Top-1 accuracy: for subnets with ≥2 candidates, does GNN's argmax
    match DGR's argmax?

    Also returns top-2 accuracy (GNN's top-1 is within DGR's top-2),
    and mean rank of DGR's best candidate in GNN's ranking.
    """
    num_subnets = len(p_index) - 1
    correct_top1, correct_top2, total = 0, 0, 0
    rank_sum = 0

    for s in range(num_subnets):
        start, end = p_index[s], p_index[s+1]
        n = end - start
        if n <= 1:
            continue

        pred_order = logits_detach[start:end].argsort(descending=True)   # local indices
        target_best = target_probs[start:end].argmax().item()

        if pred_order[0].item() == target_best:
            correct_top1 += 1
            correct_top2 += 1
        elif len(pred_order) >= 2 and pred_order[1].item() == target_best:
            correct_top2 += 1

        # Rank of DGR's best in GNN's sorted list (0-based; 0 = perfect)
        rank = (pred_order == target_best).nonzero(as_tuple=True)[0].item()
        rank_sum += rank
        total += 1

    acc1 = correct_top1 / max(total, 1)
    acc2 = correct_top2 / max(total, 1)
    mean_rank = rank_sum / max(total, 1)
    return acc1, acc2, mean_rank, correct_top1, total


# ===========================================================================
# 4.  VISUALIZATION  (--visualize flag)
# ===========================================================================

def visualize_graph(graph, p_index, p_index_full, max_subnets_to_print=10):
    """
    Print detailed graph stats and per-node/edge attributes.
    Works best on small/artificial benchmarks.
    Optionally saves an HTML file with plotly (falls back gracefully).
    """
    print("\n" + "="*70)
    print("  GRAPH VISUALIZATION")
    print("="*70)

    # ---- Node types ----
    for ntype in graph.node_types:
        x = graph[ntype].x
        print(f"\n  NODE TYPE: '{ntype}'  |  {x.shape[0]:,} nodes  |  {x.shape[1]} features")
        for f_idx in range(x.shape[1]):
            col = x[:, f_idx]
            print(f"    feature[{f_idx}]: min={col.min():.4f}  max={col.max():.4f}  "
                  f"mean={col.mean():.4f}  std={col.std():.4f}")

    # ---- Edge types ----
    print()
    for et in graph.edge_types:
        ei = graph[et].edge_index
        has_attr = hasattr(graph[et], 'edge_attr') and graph[et].edge_attr is not None
        attr_str = f"  edge_attr: {graph[et].edge_attr.shape}" if has_attr else "  (no edge_attr)"
        print(f"  EDGE TYPE: {et[0]}--{et[1]}--{et[2]}  |  {ei.shape[1]:,} edges{attr_str}")

    # ---- Subnet size distribution ----
    num_subnets = len(p_index) - 1
    sizes = [p_index[s+1] - p_index[s] for s in range(num_subnets)]
    from collections import Counter
    size_counts = Counter(sizes)
    print(f"\n  SUBNET SIZE DISTRIBUTION ({num_subnets:,} subnets total):")
    for sz in sorted(size_counts):
        cnt = size_counts[sz]
        bar = '█' * min(40, cnt // max(1, num_subnets // 40))
        print(f"    {sz:3d} candidates: {cnt:6,} subnets ({100*cnt/num_subnets:5.1f}%)  {bar}")

    # ---- Print a few subnets with their candidate features ----
    print(f"\n  SAMPLE SUBNETS (first {max_subnets_to_print} with ≥2 candidates):")
    shown = 0
    cand_x = graph['candidate'].x
    for s in range(num_subnets):
        start, end = p_index[s], p_index[s+1]
        if end - start < 2:
            continue
        print(f"\n    Subnet {s}: {end-start} candidates")
        for c in range(start, end):
            feats = cand_x[c].tolist()
            print(f"      cand[{c}]: wl={feats[0]:.3f}  via={feats[1]:.3f}  "
                  f"size_feat={feats[2]:.3f}  is_unique={feats[3]:.0f}")
        shown += 1
        if shown >= max_subnets_to_print:
            break

    # ---- Try plotly HTML export ----
    try:
        import plotly.graph_objects as go

        # Build a scatter plot of grid nodes colored by avg horizontal capacity
        gx = graph['grid'].x
        n_grid = gx.shape[0]
        # Infer xmax, ymax from the candidate features (approximate)
        x_coords = gx[:, 0].numpy()
        y_coords = gx[:, 1].numpy()
        cap_vals = gx[:, 2].numpy()  # norm_hor_cap

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_coords, y=y_coords,
            mode='markers',
            marker=dict(
                size=4,
                color=cap_vals,
                colorscale='RdYlGn',
                colorbar=dict(title='Norm hor cap'),
                showscale=True
            ),
            name='Grid nodes',
            text=[f"cap_h={c:.2f}" for c in cap_vals],
        ))
        fig.update_layout(
            title='DeepDGR Grid Node Capacities',
            xaxis_title='Normalized X', yaxis_title='Normalized Y',
            width=800, height=700
        )
        out_html = 'graph_visualization.html'
        fig.write_html(out_html)
        print(f"\n  Plotly visualization saved to: {out_html}")
    except ImportError:
        print("\n  (Install plotly for HTML visualization: pip install plotly)")


# ===========================================================================
# 5.  TRAINING LOOP
# ===========================================================================

def train(graph_path, args):
    device = torch.device(args.device)

    print(f"\n[GNN v2] Loading graph: {graph_path}")
    d = torch.load(graph_path, map_location='cpu')

    graph = d['graph']
    p_index = d['p_index']
    p_index_full = d['p_index_full']
    total_cand = d['total_candidates']
    xmax, ymax = d['xmax'], d['ymax']

    print(f"  Grid: {xmax}x{ymax}  |  Candidates: {total_cand:,}  |  Subnets: {d['num_subnets']:,}")

    # Check for required edges
    has_reverse = ('grid', 'influences', 'candidate') in graph.edge_types
    if not has_reverse:
        print("ERROR: Missing ('grid','influences','candidate') edges.")
        print("Rebuild graph with the fixed deepdgr_graph_from_dgr.py.")
        sys.exit(1)

    # ---- Visualization (runs before training if --epochs 0) ----
    if args.visualize:
        visualize_graph(graph, p_index, p_index_full)
        if args.epochs == 0:
            return None, None, None, p_index

    # ---- Move data to device ----
    x_dict = {k: graph[k].x.to(device) for k in ['grid', 'candidate']}
    edge_index_dict = {et: graph[et].edge_index.to(device) for et in graph.edge_types}
    p_index_full_dev = p_index_full.to(device)

    # Physics/e2e data
    hor_path = d['hor_path'].to(device)
    ver_path = d['ver_path'].to(device)
    via_info_dev = (d['via_info'][0].to(device), d['via_info'][1].to(device))
    cap_mat_dev = [c.to(device) for c in d['cap_mat']]

    # ---- Load teacher targets ----
    target_probs = None
    if args.target_path and os.path.exists(args.target_path):
        print(f"[GNN v2] Loading teacher targets: {args.target_path}")
        t_data = np.load(args.target_path)
        t_probs = torch.tensor(t_data['probabilities']).float().to(device)
        if t_probs.shape[0] == total_cand:
            # Re-normalize per subnet to handle float precision
            sums = scatter_sum(t_probs.clamp(min=1e-8), p_index_full_dev)
            t_probs = t_probs.clamp(min=1e-8) / sums[p_index_full_dev]
            target_probs = t_probs
            print(f"  Teacher: {total_cand:,} candidates  |  "
                  f"min={t_probs.min():.5f}  max={t_probs.max():.5f}  mean={t_probs.mean():.5f}")

            # Warn if targets are too uniform (this is why KL was slow)
            # Compute entropy per subnet to see how decisive DGR's solution was
            log_t = (t_probs + 1e-10).log()
            entropy = scatter_sum(-t_probs * log_t, p_index_full_dev)
            mean_entropy = entropy[entropy > 0].mean().item()
            print(f"  Mean per-subnet entropy: {mean_entropy:.4f}  "
                  f"(0=fully decisive, log(n)≈{math.log(2):.2f} for 2-candidate subnets)")
            if mean_entropy > 0.5:
                print("  WARNING: High entropy targets → KL will converge slowly.")
                print("  Using CrossEntropy + ListNet loss (v2 default) instead.")
        else:
            print(f"  WARNING: Shape mismatch ({t_probs.shape[0]} vs {total_cand}). No teacher.")
    elif args.target_path:
        print(f"  Target file not found: {args.target_path}")

    # Determine mode
    mode = args.mode
    if mode == 'auto':
        mode = 'supervised' if target_probs is not None else 'physics'
    if mode in ('supervised', 'e2e_supervised') and target_probs is None and mode != 'e2e':
        print("[GNN v2] ERROR: supervised mode needs --target_path")
        sys.exit(1)
    print(f"[GNN v2] Training mode: {mode}")

    # ---- Model ----
    model = DeepDGR_GNN(
        grid_in=graph['grid'].x.shape[1],
        cand_in=graph['candidate'].x.shape[1],
        hidden=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout
    ).to(device)

    if args.load_model and os.path.exists(args.load_model):
        ckpt = torch.load(args.load_model, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"[GNN v2] Loaded weights from {args.load_model}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}  |  hidden={args.hidden}  layers={args.layers}")

    # ---- Transfer eval only (no training) ----
    if args.eval_transfer or args.epochs == 0:
        print("\n[GNN v2] === TRANSFER / ZERO-SHOT EVALUATION ===")
        model.eval()
        with torch.no_grad():
            logits = model(x_dict, edge_index_dict)
        if target_probs is not None:
            acc1, acc2, mean_rank, correct, total = compute_subnet_accuracy(
                logits.detach(), target_probs, p_index
            )
            print(f"  Top-1 accuracy: {acc1:.4f}  ({correct}/{total} subnets)")
            print(f"  Top-2 accuracy: {acc2:.4f}")
            print(f"  Mean rank of best candidate: {mean_rank:.3f}  (lower=better)")
        else:
            # Physics eval
            with torch.no_grad():
                probs = per_subnet_softmax(logits, p_index_full_dev)
                of = compute_overflow_loss(probs, hor_path, ver_path, via_info_dev,
                                           cap_mat_dev, d['via_layer'],
                                           d['min_unit_length_short_cost'],
                                           act_scale=args.act_scale, xmax=xmax, ymax=ymax)
            print(f"  Overflow loss: {of.item():.2f}")
        logits_np = logits.detach().cpu().numpy()
        return model, logits_np, logits_np, p_index

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    # Warmup + cosine decay
    warmup_epochs = min(100, args.epochs // 10)
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / max(args.epochs - warmup_epochs, 1)
        return 0.01 + 0.5 * (1.0 - 0.01) * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- CSV logger ----
    csv_file = None
    csv_writer = None
    if args.log_csv:
        csv_file = open(args.log_csv, 'w', newline='')
        fieldnames = ['epoch', 'loss', 'ce_loss', 'listnet_loss', 'margin_loss',
                      'overflow_loss', 'acc_top1', 'acc_top2', 'mean_rank',
                      'grad_norm', 'lr', 'logit_std', 'time_s']
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()
        print(f"[GNN v2] Logging to: {args.log_csv}")

    # ---- Training ----
    best_loss = float('inf')
    best_logits_np = None
    loss_history = []

    # Listnet temperature annealing (sharpen over time)
    listnet_temp_start = 2.0
    listnet_temp_end = 0.5

    print(f"\n[GNN v2] Training {args.epochs} epochs ...")
    print(f"  Loss: CE + {args.listnet_weight}*ListNet + {args.margin_weight}*Margin"
          + (f" + {args.e2e_weight}*Overflow" if mode == 'e2e' else ""))
    print("="*80)

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()

        logits = model(x_dict, edge_index_dict)

        # Initialize loss components
        ce_loss = torch.tensor(0.0, device=device)
        listnet_loss = torch.tensor(0.0, device=device)
        margin_loss = torch.tensor(0.0, device=device)
        overflow_loss = torch.tensor(0.0, device=device)

        if mode == 'supervised' or mode == 'e2e':
            if target_probs is not None:
                # === FAST CONVERGENCE: Hard CE + ListNet + Margin ===
                # 1. Cross-Entropy on argmax labels (strongest gradient signal)
                ce_loss = compute_ce_loss(logits, target_probs, p_index_full_dev,
                                           label_smoothing=args.label_smoothing)

                # 2. ListNet with annealing temperature (preserves ranking info)
                t_anneal = listnet_temp_start - (listnet_temp_start - listnet_temp_end) * epoch / args.epochs
                listnet_loss = compute_listnet_loss(logits, target_probs, p_index_full_dev,
                                                    temperature=t_anneal)

                # 3. Margin: widen gap between best and rest
                if args.margin_weight > 0:
                    margin_loss = compute_margin_loss(logits, target_probs, p_index_full_dev,
                                                      margin=args.margin)

            if mode == 'e2e' and args.e2e_weight > 0:
                # === E2E: DGR gradient flows back through GNN ===
                # Replace net.p with GNN output: probs = softmax(GNN_logits)
                probs = per_subnet_softmax(logits, p_index_full_dev)
                overflow_loss = compute_overflow_loss(
                    probs, hor_path, ver_path, via_info_dev, cap_mat_dev,
                    d['via_layer'], d['min_unit_length_short_cost'],
                    act_scale=args.act_scale, xmax=xmax, ymax=ymax
                )

        elif mode == 'physics':
            # Pure physics: no teacher needed
            probs = per_subnet_softmax(logits, p_index_full_dev)
            overflow_loss = compute_overflow_loss(
                probs, hor_path, ver_path, via_info_dev, cap_mat_dev,
                d['via_layer'], d['min_unit_length_short_cost'],
                act_scale=args.act_scale, xmax=xmax, ymax=ymax
            )

        # Combine losses
        total_loss = (ce_loss
                      + args.listnet_weight * listnet_loss
                      + args.margin_weight * margin_loss
                      + args.e2e_weight * overflow_loss)

        optimizer.zero_grad()
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        loss_val = total_loss.item()
        loss_history.append(loss_val)

        # Track best
        if loss_val < best_loss:
            best_loss = loss_val
            with torch.no_grad():
                best_logits_np = model(x_dict, edge_index_dict).cpu().numpy()

        # ---- Logging ----
        elapsed = time.time() - t0
        row = {
            'epoch': epoch,
            'loss': loss_val,
            'ce_loss': ce_loss.item(),
            'listnet_loss': listnet_loss.item(),
            'margin_loss': margin_loss.item(),
            'overflow_loss': overflow_loss.item(),
            'acc_top1': 0.0, 'acc_top2': 0.0, 'mean_rank': 0.0,
            'grad_norm': grad_norm.item(),
            'lr': optimizer.param_groups[0]['lr'],
            'logit_std': logits.detach().std().item(),
            'time_s': elapsed
        }

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                logit_min = logits.min().item()
                logit_max = logits.max().item()
                logit_std = logits.std().item()

            if target_probs is not None:
                acc1, acc2, mean_rank, correct, total_mc = compute_subnet_accuracy(
                    logits.detach(), target_probs, p_index
                )
                row['acc_top1'] = acc1
                row['acc_top2'] = acc2
                row['mean_rank'] = mean_rank

                print(f"  E{epoch:5d} | loss={loss_val:.5f}  "
                      f"[ce={ce_loss.item():.4f} ln={listnet_loss.item():.4f} "
                      f"mg={margin_loss.item():.4f} of={overflow_loss.item():.2f}]  "
                      f"acc1={acc1:.3f} acc2={acc2:.3f} rank={mean_rank:.2f}  "
                      f"logit[{logit_min:.2f},{logit_max:.2f}] std={logit_std:.3f}  "
                      f"gnorm={grad_norm:.3f}  lr={optimizer.param_groups[0]['lr']:.6f}  "
                      f"{elapsed:.1f}s")
            else:
                print(f"  E{epoch:5d} | loss={loss_val:.2f}  of={overflow_loss.item():.2f}  "
                      f"logit[{logit_min:.2f},{logit_max:.2f}] std={logit_std:.3f}  "
                      f"gnorm={grad_norm:.3f}  {elapsed:.1f}s")

        if csv_writer:
            csv_writer.writerow(row)
            if epoch % 100 == 0:
                csv_file.flush()

        if epoch % 20 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---- End of training ----
    if csv_file:
        csv_file.close()

    print("="*80)
    print(f"\n  Best loss: {best_loss:.6f}")
    if len(loss_history) >= 20:
        first = np.mean(loss_history[:20])
        last  = np.mean(loss_history[-20:])
        print(f"  Convergence: first 20 avg={first:.6f}  →  last 20 avg={last:.6f}  "
              f"({(first-last)/max(abs(first),1e-9)*100:+.1f}%)")

    model.eval()
    with torch.no_grad():
        final_logits_np = model(x_dict, edge_index_dict).cpu().numpy()

    return model, best_logits_np, final_logits_np, p_index


# ===========================================================================
# 6.  EXPORT
# ===========================================================================

def export_for_dgr(logits_np, p_index, output_path):
    """Convert logits to per-subnet probabilities, save for DGR warm-start."""
    probs = np.zeros_like(logits_np)
    for s in range(len(p_index) - 1):
        start, end = p_index[s], p_index[s + 1]
        if end > start:
            c = logits_np[start:end]
            e = np.exp(c - c.max())
            probs[start:end] = e / e.sum()
    np.savez(output_path, logits=logits_np, probabilities=probs,
             p_index=np.array(p_index))
    print(f"[GNN v2] Exported warm-start: {output_path}  ({logits_np.shape[0]:,} candidates)")


# ===========================================================================
# 7.  MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="DeepDGR GNN v2")

    # --- Data ---
    parser.add_argument('--graph_path',   type=str, required=True, help='.pt graph file')
    parser.add_argument('--target_path',  type=str, default=None,  help='Teacher .npz from DGR baseline')
    parser.add_argument('--export_dgr',   type=str, default=None,  help='Output .npz for DGR warm-start')
    parser.add_argument('--save_model',   type=str, default=None,  help='Save .pth after training')
    parser.add_argument('--load_model',   type=str, default=None,  help='Load .pth for fine-tune or eval')

    # --- Training mode ---
    parser.add_argument('--mode', type=str, default='auto',
                        choices=['auto', 'supervised', 'physics', 'e2e'],
                        help=('auto=use teacher if available; '
                              'supervised=mimic DGR (fast CE+ListNet+Margin); '
                              'physics=minimize overflow; '
                              'e2e=GNN+DGR end-to-end (research mode)'))

    # --- Architecture ---
    parser.add_argument('--hidden',  type=int,   default=128, help='Hidden dimension (was 64, now 128)')
    parser.add_argument('--layers',  type=int,   default=4,   help='GNN layers (was 3, now 4)')
    parser.add_argument('--dropout', type=float, default=0.1)

    # --- Optimizer ---
    parser.add_argument('--epochs',       type=int,   default=2000)
    parser.add_argument('--lr',           type=float, default=0.001,  help='Learning rate (lower than v1)')
    parser.add_argument('--weight_decay', type=float, default=1e-4)

    # --- Loss weights (supervised mode) ---
    parser.add_argument('--listnet_weight', type=float, default=1.0,
                        help='Weight for ListNet ranking loss')
    parser.add_argument('--margin_weight',  type=float, default=0.5,
                        help='Weight for margin loss')
    parser.add_argument('--margin',         type=float, default=0.5,
                        help='Margin value for margin loss')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing for CE loss (prevents overconfidence)')
    parser.add_argument('--e2e_weight',     type=float, default=0.1,
                        help='Weight for DGR overflow loss in e2e mode')
    parser.add_argument('--act_scale',      type=float, default=0.5,
                        help='Sigmoid scale for overflow activation')

    # --- Logging ---
    parser.add_argument('--log_every', type=int,  default=20,   help='Print every N epochs')
    parser.add_argument('--log_csv',   type=str,  default=None, help='Path to CSV log file')

    # --- Special modes ---
    parser.add_argument('--visualize',     action='store_true',
                        help='Print detailed graph stats + generate HTML visualization')
    parser.add_argument('--eval_transfer', action='store_true',
                        help='Evaluate loaded model on this graph without training')
    parser.add_argument('--device',  type=str,   default='cuda:0')

    args = parser.parse_args()

    if not torch.cuda.is_available() and 'cuda' in args.device:
        print("[GNN v2] No CUDA available, using CPU")
        args.device = 'cpu'

    model, best_logits, final_logits, p_index = train(args.graph_path, args)

    if model is None:
        return   # visualization-only run

    if args.export_dgr and best_logits is not None:
        export_for_dgr(best_logits, p_index, args.export_dgr)

    if args.save_model:
        torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)},
                   args.save_model)
        print(f"[GNN v2] Model saved: {args.save_model}")


if __name__ == '__main__':
    main()
