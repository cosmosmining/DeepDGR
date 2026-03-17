#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Congestion Prediction
==============================
TODO 3 from Feb 17 notes:
  "Other applications (congestion prediction) of GNN trained by DGR"

What this does
--------------
DGR trains a GNN to predict good routing candidate probabilities.
As a byproduct, the GNN learns rich per-grid-node embeddings that
capture congestion structure.  This file re-uses those embeddings for
a second task: predicting per-edge routing overflow *before* routing runs.

Use cases:
  1. Fast congestion map preview during placement (before running DGR).
  2. Identifying hot-spots to drive placement improvement.
  3. Comparing routing quality across multiple placement solutions cheaply.

How the transfer works
----------------------
  Pretrained GNN (from deepdgr_gnn_v2.py or deepdgr_e2e.py)
    → grid node embeddings  [xmax*ymax, hidden]
    → reshape to [xmax, ymax, hidden]
    → lightweight CNN or MLP head
    → predicted overflow map  [xmax*(ymax-1), (xmax-1)*ymax]

  Target labels: actual DGR overflow values on each g-cell edge
    = max(0, demand_e - capacity_e)    (from a completed DGR run)

Training:
  1. Run DGR baseline on a set of benchmarks (already done for the teacher).
  2. From each completed DGR run, compute ground-truth overflow maps.
  3. Fine-tune the GNN encoder + add a prediction head.
  4. At inference, just run the GNN — no DGR iterations needed.

This file includes:
  - OverflowHead: lightweight prediction head on top of GNN embeddings
  - Label extractor: compute overflow labels from a DGR teacher .npz
  - Training loop with MSE + weighted positive-overflow loss
  - Inference / evaluation: compare predicted vs actual overflow maps
  - Visualization: side-by-side predicted vs actual congestion heatmaps

Usage
-----
  # Step 1: extract overflow labels from a DGR run
  python3 deepdgr_congestion_pred.py extract_labels \\
      --data_path cu-gr-2/run/ispd18_test1_metal5.pt \\
      --teacher_path ispd18_test1_teacher.npz \\
      --graph_path ispd18_test1_graph.pt \\
      --dgr_dir /home/chiungct/Differentiable-Global-Router \\
      --output ispd18_test1_overflow_labels.npz

  # Step 2: train congestion predictor (fine-tune from routing GNN)
  python3 deepdgr_congestion_pred.py train \\
      --graph_path ispd18_test1_graph.pt \\
      --labels_path ispd18_test1_overflow_labels.npz \\
      --pretrained_gnn ispd18_test1_model.pth \\
      --epochs 500 --lr 5e-4 --device cuda:0 \\
      --save_model congestion_model.pth \\
      --log_csv congestion_train.csv

  # Step 3: predict on a new benchmark (transfer)
  python3 deepdgr_congestion_pred.py predict \\
      --graph_path ispd18_test2_graph.pt \\
      --labels_path ispd18_test2_overflow_labels.npz \\
      --load_model congestion_model.pth \\
      --device cuda:0 --output_html congestion_heatmap.html
"""

import os
import sys
import argparse
import time
import math
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv, Linear
from torch_scatter import scatter_softmax


# ============================================================================
# GNN Encoder (shared; same as v2 — kept self-contained)
# ============================================================================

class DeepDGR_GNN(nn.Module):
    """
    Exact same architecture as deepdgr_gnn_aligned.py so that pretrained
    weights can be loaded directly as a backbone for congestion prediction.
    """
    def __init__(self, grid_in=4, cand_in=4, hidden=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.grid_lin = Linear(grid_in, hidden)
        self.cand_lin = Linear(cand_in, hidden)

        self.convs = nn.ModuleList()
        self.norms_grid = nn.ModuleList()
        self.norms_cand = nn.ModuleList()

        for _ in range(num_layers):
            conv_dict = {
                ('grid',      'connects',       'grid'):      SAGEConv((hidden, hidden), hidden),
                ('candidate', 'passes_through', 'grid'):      SAGEConv((hidden, hidden), hidden),
                ('grid',      'influences',     'candidate'): SAGEConv((hidden, hidden), hidden),
                ('candidate', 'competes',       'candidate'): SAGEConv((hidden, hidden), hidden),
            }
            self.convs.append(HeteroConv(conv_dict, aggr='sum'))
            self.norms_grid.append(nn.LayerNorm(hidden))
            self.norms_cand.append(nn.LayerNorm(hidden))

        self.dropout = dropout
        self.head = nn.Sequential(
            Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            Linear(hidden, 1)
        )

    def get_embeddings(self, x_dict, edge_index_dict):
        """Return grid + candidate embeddings without the routing head."""
        x_dict = {
            'grid':      self.grid_lin(x_dict['grid']),
            'candidate': self.cand_lin(x_dict['candidate']),
        }
        for i, conv in enumerate(self.convs):
            out_dict = conv(x_dict, edge_index_dict)
            for key in x_dict:
                if key in out_dict:
                    h = out_dict[key] + x_dict[key]
                    h = self.norms_grid[i](h) if key == 'grid' else self.norms_cand[i](h)
                    h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
                    x_dict[key] = h
        return x_dict['grid'], x_dict['candidate']

    def forward(self, x_dict, edge_index_dict):
        grid_emb, cand_emb = self.get_embeddings(x_dict, edge_index_dict)
        return self.head(cand_emb).squeeze(-1)


# ============================================================================
# Overflow Prediction Head
# ============================================================================

class OverflowHead(nn.Module):
    """
    Takes grid node embeddings [xmax*ymax, hidden] and predicts per-edge overflow.

    Two sub-heads:
      - hor_head: predicts horizontal edge overflow  [xmax*(ymax-1)]
      - ver_head: predicts vertical edge overflow    [(xmax-1)*ymax]

    Each edge is formed by averaging embeddings of its two endpoint grid nodes.
    This is simple but effective — it's O(E) not O(V^2).
    """

    def __init__(self, hidden=128, dropout=0.1):
        super().__init__()
        edge_feat = hidden * 2   # concatenate endpoint embeddings

        self.hor_head = nn.Sequential(
            nn.Linear(edge_feat, hidden), nn.ReLU(), nn.LayerNorm(hidden),
            nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Softplus()     # overflow is non-negative
        )
        self.ver_head = nn.Sequential(
            nn.Linear(edge_feat, hidden), nn.ReLU(), nn.LayerNorm(hidden),
            nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Softplus()
        )

    def forward(self, grid_emb, xmax, ymax):
        """
        grid_emb: [xmax*ymax, hidden]  (node embeddings from GNN)
        Returns:
          hor_pred: [xmax*(ymax-1)]  predicted horizontal overflow
          ver_pred: [(xmax-1)*ymax]  predicted vertical overflow
        """
        # Build horizontal edge features: edges go from (i,j) to (i,j+1)
        n1_h = torch.arange(xmax, device=grid_emb.device).unsqueeze(1) \
                    .expand(xmax, ymax-1).reshape(-1)
        n2_h = torch.arange(ymax-1, device=grid_emb.device).unsqueeze(0) \
                    .expand(xmax, ymax-1).reshape(-1)
        idx1_h = (n1_h * ymax + n2_h).long()        # left node global index
        idx2_h = (n1_h * ymax + n2_h + 1).long()    # right node global index
        hor_edge_feat = torch.cat([grid_emb[idx1_h], grid_emb[idx2_h]], dim=-1)
        hor_pred = self.hor_head(hor_edge_feat).squeeze(-1)   # [xmax*(ymax-1)]

        # Build vertical edge features: edges go from (i,j) to (i+1,j)
        n1_v = torch.arange(xmax-1, device=grid_emb.device).unsqueeze(1) \
                    .expand(xmax-1, ymax).reshape(-1)
        n2_v = torch.arange(ymax, device=grid_emb.device).unsqueeze(0) \
                    .expand(xmax-1, ymax).reshape(-1)
        idx1_v = (n1_v * ymax + n2_v).long()
        idx2_v = ((n1_v + 1) * ymax + n2_v).long()
        ver_edge_feat = torch.cat([grid_emb[idx1_v], grid_emb[idx2_v]], dim=-1)
        ver_pred = self.ver_head(ver_edge_feat).squeeze(-1)   # [(xmax-1)*ymax]

        return hor_pred, ver_pred


class CongestionPredictor(nn.Module):
    """Combined GNN encoder + overflow prediction head."""

    def __init__(self, gnn: DeepDGR_GNN, overflow_head: OverflowHead):
        super().__init__()
        self.gnn = gnn
        self.head = overflow_head

    def forward(self, x_dict, edge_index_dict, xmax, ymax):
        grid_emb, _ = self.gnn.get_embeddings(x_dict, edge_index_dict)
        return self.head(grid_emb, xmax, ymax)


# ============================================================================
# Label Extractor: compute actual overflow from a completed DGR run
# ============================================================================

def extract_overflow_labels(data_path, teacher_npz_path, graph_path, dgr_dir,
                             pattern_level=1, output_path=None):
    """
    Given a DGR teacher run (the .npz with final probabilities),
    reconstruct the routing demand on each g-cell edge and compute
    overflow = max(0, demand - capacity).

    Returns: (hor_overflow, ver_overflow) as numpy arrays.
    """
    sys.path.insert(0, os.path.abspath(dgr_dir))
    import data as dgr_data_mod
    import util as dgr_util

    print(f"[CongPred] Extracting labels from {data_path}")
    results = torch.load(data_path, map_location='cpu')
    RouteNets = results['net']
    RoutingRegion = results['region']
    RoutingRegion3D = results['region3D']
    xmax, ymax = RoutingRegion.xmax, RoutingRegion.ymax
    num_layer = (len(RoutingRegion3D.cap_mat_3D[0]) +
                 len(RoutingRegion3D.cap_mat_3D[1]))

    RoutingRegion.cap_mat = [
        torch.stack(RoutingRegion3D.cap_mat_3D[0]).sum(0),
        torch.stack(RoutingRegion3D.cap_mat_3D[1]).sum(0)
    ]
    results['edge_length'] = [results['edge_length'][1], results['edge_length'][0]]

    class _A: pass
    da = _A()
    da.xmax, da.ymax = xmax, ymax
    da.net_num = len(RouteNets)
    da.num_layer = num_layer
    da.hor_first = RoutingRegion3D.hor_first
    da.num_hor_layer = len(RoutingRegion3D.cap_mat_3D[0])
    da.num_ver_layer = len(RoutingRegion3D.cap_mat_3D[1])
    da.via_layer = float(np.sqrt(num_layer)) * 1.5
    da.device = 'cpu'
    da.local_net_ratio = da.pin_ratio = 1.0
    da.use_ilp_metric = False
    da.add_via = True
    da.pattern_level = pattern_level
    da.read_new_tree = da.add_CZ = False
    da.use_gumble = True
    da.select_threshold = 1.0

    hor_ed, ver_ed, _, _ = dgr_util.get_pin_demand(
        RouteNets, da, results['layers'], results['edge_length'])
    hor_ld, ver_ld = dgr_util.get_local_net(RouteNets, da)
    RoutingRegion.cap_mat[0] = RoutingRegion.cap_mat[0] - hor_ld
    RoutingRegion.cap_mat[0] = RoutingRegion.cap_mat[0] - torch.tensor(hor_ed)
    RoutingRegion.cap_mat[1] = RoutingRegion.cap_mat[1] - ver_ld
    RoutingRegion.cap_mat[1] = RoutingRegion.cap_mat[1] - torch.tensor(ver_ed)

    # Load graph for candidate info
    gd = torch.load(graph_path, map_location='cpu')
    total_cand = gd['total_candidates']
    hor_path = gd['hor_path']   # sparse [xmax*(ymax-1), total_cand]
    ver_path = gd['ver_path']   # sparse [(xmax-1)*ymax, total_cand]

    # Load teacher probabilities
    t_data = np.load(teacher_npz_path)
    probs = torch.tensor(t_data['probabilities']).float()
    if probs.shape[0] != total_cand:
        raise ValueError(f"Shape mismatch: {probs.shape[0]} vs {total_cand}")

    # Compute demand: d_e = hor_path @ probs  (Eq 10 in paper)
    hor_demand = torch.matmul(hor_path, probs).numpy()    # [xmax*(ymax-1)]
    ver_demand = torch.matmul(ver_path, probs).numpy()    # [(xmax-1)*ymax]

    hor_cap = RoutingRegion.cap_mat[0].flatten().numpy()
    ver_cap = RoutingRegion.cap_mat[1].flatten().numpy()

    # Overflow = max(0, demand - capacity)  (ReLU)
    hor_overflow = np.maximum(0.0, hor_demand - hor_cap)
    ver_overflow = np.maximum(0.0, ver_demand - ver_cap)

    print(f"  Horizontal edges: {len(hor_overflow):,}  |  "
          f"overflow>0: {(hor_overflow>0).sum():,}  |  "
          f"max={hor_overflow.max():.2f}  mean={hor_overflow.mean():.4f}")
    print(f"  Vertical edges:   {len(ver_overflow):,}  |  "
          f"overflow>0: {(ver_overflow>0).sum():,}  |  "
          f"max={ver_overflow.max():.2f}  mean={ver_overflow.mean():.4f}")

    if output_path:
        np.savez(output_path,
                 hor_overflow=hor_overflow, ver_overflow=ver_overflow,
                 hor_demand=hor_demand, ver_demand=ver_demand,
                 hor_cap=hor_cap, ver_cap=ver_cap,
                 xmax=xmax, ymax=ymax)
        print(f"  Labels saved: {output_path}")

    return hor_overflow, ver_overflow


# ============================================================================
# Training
# ============================================================================

def train_congestion(args):
    device = torch.device(args.device)

    # ---- Load graph ----
    print(f"[CongPred] Loading graph: {args.graph_path}")
    gd = torch.load(args.graph_path, map_location='cpu')
    graph = gd['graph']
    xmax, ymax = gd['xmax'], gd['ymax']

    x_dict = {k: graph[k].x.to(device) for k in ['grid', 'candidate']}
    edge_index_dict = {et: graph[et].edge_index.to(device)
                       for et in graph.edge_types}

    # ---- Load overflow labels ----
    print(f"[CongPred] Loading labels: {args.labels_path}")
    lab = np.load(args.labels_path)
    hor_target = torch.tensor(lab['hor_overflow']).float().to(device)
    ver_target = torch.tensor(lab['ver_overflow']).float().to(device)
    hor_pos_frac = (hor_target > 0).float().mean().item()
    ver_pos_frac = (ver_target > 0).float().mean().item()
    print(f"  Hor edges with overflow: {hor_pos_frac*100:.1f}%")
    print(f"  Ver edges with overflow: {ver_pos_frac*100:.1f}%")

    # Class imbalance: overflowed edges are rare → upweight them
    hor_weight = torch.where(hor_target > 0,
                              torch.tensor(args.overflow_weight, device=device),
                              torch.ones_like(hor_target))
    ver_weight = torch.where(ver_target > 0,
                              torch.tensor(args.overflow_weight, device=device),
                              torch.ones_like(ver_target))

    # ---- Build model ----
    gnn = DeepDGR_GNN(
        grid_in=graph['grid'].x.shape[1],
        cand_in=graph['candidate'].x.shape[1],
        hidden=args.hidden, num_layers=args.layers, dropout=args.dropout
    )

    # Load pretrained routing GNN if available (transfer learning!)
    if args.pretrained_gnn and os.path.exists(args.pretrained_gnn):
        ckpt = torch.load(args.pretrained_gnn, map_location='cpu')
        key = 'gnn_state_dict' if 'gnn_state_dict' in ckpt else 'model_state_dict'
        gnn.load_state_dict(ckpt[key])
        print(f"[CongPred] Loaded pretrained routing GNN from {args.pretrained_gnn}")
        print(f"  Transfer: routing GNN embeddings → congestion head")
    else:
        print("[CongPred] No pretrained GNN provided — training from scratch")

    head = OverflowHead(hidden=args.hidden, dropout=args.dropout)
    model = CongestionPredictor(gnn, head).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    head_params = sum(p.numel() for p in head.parameters())
    print(f"  Total params: {n_params:,}  |  Head only: {head_params:,}  "
          f"({100*head_params/n_params:.1f}%)")

    # Optionally freeze the GNN backbone and only train the head first
    if args.freeze_backbone:
        for p in gnn.parameters():
            p.requires_grad = False
        print(f"  Backbone frozen for first {args.freeze_epochs} epochs")
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                       weight_decay=args.weight_decay)
    else:
        # Use lower LR for backbone (fine-tuning) vs head (learning from scratch)
        optimizer = torch.optim.AdamW([
            {'params': gnn.parameters(), 'lr': args.lr * 0.1},   # slower for backbone
            {'params': head.parameters(), 'lr': args.lr}
        ], weight_decay=args.weight_decay)

    warmup = min(50, args.epochs // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda e: min(1.0, (e+1)/max(warmup,1)) *
                  (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * e / args.epochs)))
    )

    csv_file = None
    if args.log_csv:
        csv_file = open(args.log_csv, 'w', newline='')
        cw = csv.DictWriter(csv_file, fieldnames=[
            'epoch', 'loss', 'hor_mse', 'ver_mse', 'hor_mae', 'ver_mae',
            'hor_recall_overflow', 'ver_recall_overflow',
            'grad_norm', 'lr', 'time_s'])
        cw.writeheader()

    best_loss = float('inf')
    best_state = None

    print(f"\n[CongPred] Training {args.epochs} epochs ...")
    print(f"  Loss: weighted MSE  |  overflow_weight={args.overflow_weight}")
    print("="*70)

    for epoch in range(args.epochs):
        t0 = time.time()

        # Unfreeze backbone after freeze_epochs
        if args.freeze_backbone and epoch == args.freeze_epochs:
            for p in gnn.parameters():
                p.requires_grad = True
            print(f"  [epoch {epoch}] Backbone unfrozen")
            # Reset optimizer with lower backbone LR
            optimizer = torch.optim.AdamW([
                {'params': gnn.parameters(), 'lr': args.lr * 0.1},
                {'params': head.parameters(), 'lr': args.lr}
            ], weight_decay=args.weight_decay)

        model.train()
        hor_pred, ver_pred = model(x_dict, edge_index_dict, xmax, ymax)

        # Weighted MSE loss
        hor_loss = (hor_weight * (hor_pred - hor_target).pow(2)).mean()
        ver_loss = (ver_weight * (ver_pred - ver_target).pow(2)).mean()
        total_loss = hor_loss + ver_loss

        optimizer.zero_grad()
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        elapsed = time.time() - t0

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                hor_mae = (hor_pred - hor_target).abs().mean().item()
                ver_mae = (ver_pred - ver_target).abs().mean().item()

                # Recall: of actual overflow edges, how many does model flag (pred > 0.5)?
                hor_pos_mask = hor_target > 0.5
                ver_pos_mask = ver_target > 0.5
                hor_recall = (hor_pred[hor_pos_mask] > 0.5).float().mean().item() \
                    if hor_pos_mask.any() else 0.0
                ver_recall = (ver_pred[ver_pos_mask] > 0.5).float().mean().item() \
                    if ver_pos_mask.any() else 0.0

            print(f"  E{epoch:5d} | loss={total_loss.item():.5f}  "
                  f"hor_mae={hor_mae:.4f}  ver_mae={ver_mae:.4f}  "
                  f"hor_recall={hor_recall:.3f}  ver_recall={ver_recall:.3f}  "
                  f"gnorm={grad_norm:.3f}  {elapsed:.1f}s")

            if csv_file:
                cw.writerow({
                    'epoch': epoch, 'loss': total_loss.item(),
                    'hor_mse': hor_loss.item(), 'ver_mse': ver_loss.item(),
                    'hor_mae': hor_mae, 'ver_mae': ver_mae,
                    'hor_recall_overflow': hor_recall,
                    'ver_recall_overflow': ver_recall,
                    'grad_norm': grad_norm.item(),
                    'lr': optimizer.param_groups[-1]['lr'],
                    'time_s': elapsed
                })
                csv_file.flush()

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if csv_file:
        csv_file.close()

    print("="*70)
    print(f"\n[CongPred] Best loss: {best_loss:.5f}")

    if args.save_model:
        torch.save({'model_state_dict': best_state or model.state_dict(),
                    'args': vars(args), 'xmax': xmax, 'ymax': ymax}, args.save_model)
        print(f"[CongPred] Model saved: {args.save_model}")

    return model


# ============================================================================
# Inference / Evaluation
# ============================================================================

def predict_congestion(args):
    device = torch.device(args.device)

    print(f"[CongPred] Inference on: {args.graph_path}")
    gd = torch.load(args.graph_path, map_location='cpu')
    graph = gd['graph']
    xmax, ymax = gd['xmax'], gd['ymax']
    x_dict = {k: graph[k].x.to(device) for k in ['grid', 'candidate']}
    edge_index_dict = {et: graph[et].edge_index.to(device)
                       for et in graph.edge_types}

    ckpt = torch.load(args.load_model, map_location=device)
    saved_args = ckpt.get('args', {})
    hidden = saved_args.get('hidden', 128)
    layers = saved_args.get('layers', 4)
    dropout = saved_args.get('dropout', 0.1)

    gnn = DeepDGR_GNN(grid_in=graph['grid'].x.shape[1],
                       cand_in=graph['candidate'].x.shape[1],
                       hidden=hidden, num_layers=layers, dropout=dropout)
    head = OverflowHead(hidden=hidden, dropout=dropout)
    model = CongestionPredictor(gnn, head).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"[CongPred] Model loaded: hidden={hidden}  layers={layers}")

    with torch.no_grad():
        hor_pred, ver_pred = model(x_dict, edge_index_dict, xmax, ymax)
        hor_pred_np = hor_pred.cpu().numpy()
        ver_pred_np = ver_pred.cpu().numpy()

    print(f"  Hor pred: min={hor_pred_np.min():.3f}  max={hor_pred_np.max():.3f}  "
          f"mean={hor_pred_np.mean():.4f}  edges>0.5: {(hor_pred_np>0.5).sum()}")
    print(f"  Ver pred: min={ver_pred_np.min():.3f}  max={ver_pred_np.max():.3f}  "
          f"mean={ver_pred_np.mean():.4f}  edges>0.5: {(ver_pred_np>0.5).sum()}")

    # Evaluate if labels available
    if args.labels_path and os.path.exists(args.labels_path):
        lab = np.load(args.labels_path)
        hor_gt = lab['hor_overflow']
        ver_gt = lab['ver_overflow']
        hor_mae = np.abs(hor_pred_np - hor_gt).mean()
        ver_mae = np.abs(ver_pred_np - ver_gt).mean()
        hor_pos = hor_gt > 0.5
        ver_pos = ver_gt > 0.5
        hor_rec = (hor_pred_np[hor_pos] > 0.5).mean() if hor_pos.any() else 0.0
        ver_rec = (ver_pred_np[ver_pos] > 0.5).mean() if ver_pos.any() else 0.0
        hor_prec = (hor_gt[hor_pred_np > 0.5] > 0.5).mean() \
            if (hor_pred_np > 0.5).any() else 0.0
        ver_prec = (ver_gt[ver_pred_np > 0.5] > 0.5).mean() \
            if (ver_pred_np > 0.5).any() else 0.0

        print(f"\n  Evaluation vs ground truth:")
        print(f"    Hor MAE={hor_mae:.4f}  Precision={hor_prec:.3f}  Recall={hor_rec:.3f}")
        print(f"    Ver MAE={ver_mae:.4f}  Precision={ver_prec:.3f}  Recall={ver_rec:.3f}")

        # Optionally generate heatmap HTML
        if args.output_html:
            _save_heatmap(hor_pred_np, ver_pred_np, hor_gt, ver_gt,
                          xmax, ymax, args.output_html)

    return hor_pred_np, ver_pred_np


def _save_heatmap(hor_pred, ver_pred, hor_gt, ver_gt, xmax, ymax, out_path):
    """Save side-by-side congestion heatmap HTML using plotly."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        # Aggregate per-node congestion for visualization
        def edges_to_nodes(edge_overflow, is_hor, xmax, ymax):
            node_map = np.zeros((xmax, ymax))
            if is_hor:
                for i in range(xmax):
                    for j in range(ymax - 1):
                        v = edge_overflow[i * (ymax-1) + j]
                        node_map[i, j] += v * 0.5
                        node_map[i, j+1] += v * 0.5
            else:
                for i in range(xmax - 1):
                    for j in range(ymax):
                        v = edge_overflow[i * ymax + j]
                        node_map[i, j] += v * 0.5
                        node_map[i+1, j] += v * 0.5
            return node_map

        pred_map = edges_to_nodes(hor_pred, True, xmax, ymax) + \
                   edges_to_nodes(ver_pred, False, xmax, ymax)
        gt_map   = edges_to_nodes(hor_gt,   True, xmax, ymax) + \
                   edges_to_nodes(ver_gt,   False, xmax, ymax)

        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=['Predicted Congestion', 'Ground Truth (DGR)'])
        fig.add_trace(go.Heatmap(z=pred_map, colorscale='Reds',
                                  name='Predicted', showscale=True), row=1, col=1)
        fig.add_trace(go.Heatmap(z=gt_map,   colorscale='Reds',
                                  name='Ground Truth', showscale=True), row=1, col=2)
        fig.update_layout(title=f'Congestion Prediction ({xmax}x{ymax} grid)',
                          height=600, width=1200)
        fig.write_html(out_path)
        print(f"[CongPred] Heatmap saved: {out_path}")
    except ImportError:
        print("[CongPred] Install plotly for HTML heatmap: pip install plotly")


# ============================================================================
# Entry point
# ============================================================================

def main():
    p = argparse.ArgumentParser(description="DeepDGR Congestion Prediction")
    p.add_argument('mode', choices=['extract_labels', 'train', 'predict'])

    # Data
    p.add_argument('--data_path',      type=str, default=None)
    p.add_argument('--graph_path',     type=str, default=None)
    p.add_argument('--teacher_path',   type=str, default=None,
                   help='Teacher .npz from DGR baseline (for label extraction)')
    p.add_argument('--labels_path',    type=str, default=None,
                   help='Overflow labels .npz (output of extract_labels)')
    p.add_argument('--dgr_dir',        type=str,
                   default='/home/chiungct/Differentiable-Global-Router')
    p.add_argument('--pattern_level',  type=int, default=1)

    # Model
    p.add_argument('--hidden',         type=int,   default=128)
    p.add_argument('--layers',         type=int,   default=4)
    p.add_argument('--dropout',        type=float, default=0.1)
    p.add_argument('--pretrained_gnn', type=str,   default=None,
                   help='Pre-trained routing GNN .pth (for transfer)')
    p.add_argument('--load_model',     type=str,   default=None)
    p.add_argument('--save_model',     type=str,   default=None)

    # Training
    p.add_argument('--epochs',          type=int,   default=500)
    p.add_argument('--lr',              type=float, default=5e-4)
    p.add_argument('--weight_decay',    type=float, default=1e-4)
    p.add_argument('--overflow_weight', type=float, default=10.0,
                   help='Extra weight on overflowed edges in MSE loss')
    p.add_argument('--freeze_backbone', action='store_true',
                   help='Freeze GNN backbone initially')
    p.add_argument('--freeze_epochs',   type=int,   default=100,
                   help='How many epochs to keep backbone frozen')

    # Output
    p.add_argument('--output',      type=str, default=None,
                   help='Output .npz for extract_labels')
    p.add_argument('--output_html', type=str, default=None,
                   help='Path to save plotly heatmap HTML')
    p.add_argument('--device',    type=str, default='cuda:0')
    p.add_argument('--log_every', type=int, default=20)
    p.add_argument('--log_csv',   type=str, default=None)

    args = p.parse_args()

    if not torch.cuda.is_available() and 'cuda' in args.device:
        args.device = 'cpu'

    if args.mode == 'extract_labels':
        extract_overflow_labels(
            args.data_path, args.teacher_path, args.graph_path,
            args.dgr_dir, args.pattern_level, args.output
        )
    elif args.mode == 'train':
        train_congestion(args)
    elif args.mode == 'predict':
        predict_congestion(args)


if __name__ == '__main__':
    main()