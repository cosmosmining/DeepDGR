#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR GNN -- Heterogeneous GNN for DGR Warm-Start

CRITICAL FIX vs previous version:
  The old GNN had NO message flow from grid -> candidate.
  Candidates never received capacity information, so the GNN
  could not learn which candidates cause less congestion.

  Fixed by adding ('grid', 'influences', 'candidate') conv layer.

Training modes:
  supervised : Learn to predict DGR's converged probabilities (KL loss)
  physics    : Directly optimize overflow (deterministic softmax)
"""

import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv, Linear
import gc


# ===========================================================================
# 1. Heterogeneous GNN Model
# ===========================================================================

class DeepDGR_GNN(nn.Module):
    """
    Hetero GNN with 4 edge types:
      grid <-> grid          : capacity propagation
      candidate -> grid      : candidate affects grid congestion
      grid -> candidate      : grid capacity informs candidates  <-- THE FIX
      candidate <-> candidate: within-subnet competition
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
                # Grid receives from grid neighbors (capacity propagation)
                ('grid', 'connects', 'grid'): SAGEConv((hidden, hidden), hidden),
                # Grid receives from candidates passing through it
                ('candidate', 'passes_through', 'grid'): SAGEConv((hidden, hidden), hidden),
                # === THE FIX: Candidate receives from grid nodes it passes through ===
                # This is how capacity/congestion info reaches candidates!
                ('grid', 'influences', 'candidate'): SAGEConv((hidden, hidden), hidden),
                # Candidate receives from competing candidates (same subnet)
                ('candidate', 'competes', 'candidate'): SAGEConv((hidden, hidden), hidden),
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

    def forward(self, x_dict, edge_index_dict):
        x_dict = {
            'grid': self.grid_lin(x_dict['grid']),
            'candidate': self.cand_lin(x_dict['candidate']),
        }
        for i, conv in enumerate(self.convs):
            out_dict = conv(x_dict, edge_index_dict)
            for key in x_dict:
                if key in out_dict:
                    h = out_dict[key] + x_dict[key]  # residual
                    h = self.norms_grid[i](h) if key == 'grid' else self.norms_cand[i](h)
                    h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
                    x_dict[key] = h
        return self.head(x_dict['candidate']).squeeze(-1)


# ===========================================================================
# 2. Loss Functions
# ===========================================================================

def per_subnet_softmax(logits, p_index_full, temperature=1.0):
    """Deterministic softmax per subnet. No Gumbel noise."""
    from torch_scatter import scatter_softmax
    return scatter_softmax(logits / temperature, p_index_full)


def compute_kl_loss(logits, target_probs, p_index_full):
    """
    KL divergence: teach GNN to predict DGR's converged solution.
    Uses deterministic softmax (no noise).
    """
    pred_probs = per_subnet_softmax(logits, p_index_full, temperature=1.0)
    log_pred = (pred_probs + 1e-10).log()
    return F.kl_div(log_pred, target_probs, reduction='batchmean')


def compute_overflow_loss(probs, hor_path, ver_path, via_info,
                          cap_mat, via_layer, min_ulsc,
                          act_scale=0.5, xmax=None, ymax=None):
    """Overflow-only loss for physics mode."""
    via_map, via_count = via_info
    device = probs.device

    hor_demand = torch.matmul(hor_path, probs)
    ver_demand = torch.matmul(ver_path, probs)

    if xmax is not None and ymax is not None:
        via_congestion = torch.matmul(via_map, probs).to_dense().view(xmax, ymax)
        hor_via = ((via_congestion[:, :-1] + via_congestion[:, 1:]) * via_layer / 2).flatten()
        ver_via = ((via_congestion[:-1, :] + via_congestion[1:, :]) * via_layer / 2).flatten()
        hor_demand = hor_demand + hor_via
        ver_demand = ver_demand + ver_via

    hor_cap = cap_mat[0].flatten().to(device)
    ver_cap = cap_mat[1].flatten().to(device)

    overflow = (
        torch.sum(torch.sigmoid((hor_demand - hor_cap) * act_scale)) +
        torch.sum(torch.sigmoid((ver_demand - ver_cap) * act_scale))
    ) * min_ulsc

    return overflow


def compute_subnet_accuracy(logits, target_probs, p_index, p_index_full):
    """What % of multi-candidate subnets has GNN's argmax matching DGR's argmax?"""
    from torch_scatter import scatter_max
    num_subnets = len(p_index) - 1
    correct = 0
    total = 0

    pred_probs = per_subnet_softmax(logits.detach(), p_index_full, temperature=1.0)

    for s in range(num_subnets):
        start, end = p_index[s], p_index[s+1]
        if end - start <= 1:
            continue
        pred_choice = pred_probs[start:end].argmax()
        target_choice = target_probs[start:end].argmax()
        if pred_choice == target_choice:
            correct += 1
        total += 1

    return correct / max(total, 1), correct, total


# ===========================================================================
# 3. Training
# ===========================================================================

def train(graph_path, args):
    device = torch.device(args.device)
    print(f"\n[GNN] Loading {graph_path}...")
    d = torch.load(graph_path, map_location='cpu')

    graph = d['graph']
    p_index = d['p_index']
    p_index_full = d['p_index_full']
    total_cand = d['total_candidates']
    xmax, ymax = d['xmax'], d['ymax']

    print(f"  Grid: {xmax}x{ymax} | Candidates: {total_cand:,} | Subnets: {d['num_subnets']:,}")

    # Print edge types in graph
    print(f"\n  === GRAPH EDGE TYPES ===")
    for et in graph.edge_types:
        n = graph[et].edge_index.shape[1]
        print(f"    {et[0]}--{et[1]}--{et[2]}: {n:,} edges")

    # Check for the critical reverse edge
    has_reverse = ('grid', 'influences', 'candidate') in graph.edge_types
    if not has_reverse:
        print(f"\n  !!! WARNING: Graph is MISSING reverse edges (grid->candidate) !!!")
        print(f"  !!! You need to rebuild the graph with the fixed deepdgr_graph_from_dgr.py !!!")
        print(f"  !!! The GNN cannot learn without grid->candidate information flow !!!")
        sys.exit(1)
    else:
        print(f"  Reverse edges (grid->candidate) present: OK")

    x_dict = {k: graph[k].x.to(device) for k in ['grid', 'candidate']}
    edge_index_dict = {et: graph[et].edge_index.to(device) for et in graph.edge_types}
    hor_path = d['hor_path'].to(device)
    ver_path = d['ver_path'].to(device)
    via_info = (d['via_info'][0].to(device), d['via_info'][1].to(device))
    cap_mat = [c.to(device) for c in d['cap_mat']]
    p_index_full_dev = p_index_full.to(device)

    # --- Load teacher targets ---
    target_probs = None
    if args.target_path and os.path.exists(args.target_path):
        print(f"\n[GNN] Loading teacher targets from {args.target_path}")
        t_data = np.load(args.target_path)
        t_probs = torch.tensor(t_data['probabilities']).float().to(device)
        if t_probs.shape[0] == total_cand:
            # Label smoothing to avoid log(0)
            t_probs = t_probs.clamp(min=1e-6)
            # Re-normalize per subnet
            from torch_scatter import scatter_sum
            sums = scatter_sum(t_probs, p_index_full_dev)
            t_probs = t_probs / sums[p_index_full_dev]
            target_probs = t_probs
            print(f"  Teacher targets loaded: {total_cand:,} candidates")
            print(f"  Target prob stats: min={t_probs.min():.6f} max={t_probs.max():.6f} mean={t_probs.mean():.6f}")
        else:
            print(f"  WARNING: Shape mismatch ({t_probs.shape[0]} vs {total_cand})")
    elif args.target_path:
        print(f"  Target file {args.target_path} not found.")

    # Determine mode
    mode = args.mode
    if mode == 'auto':
        mode = 'supervised' if target_probs is not None else 'physics'
    if mode == 'supervised' and target_probs is None:
        print("[GNN] ERROR: supervised mode requires --target_path")
        sys.exit(1)
    print(f"\n[GNN] Training mode: {mode}")

    # --- Model ---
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
        print(f"[GNN] Loaded model from {args.load_model}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")
    print(f"  Hidden dim: {args.hidden}, Layers: {args.layers}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    best_loss, best_logits = float('inf'), None
    loss_history = []

    print(f"\n[GNN] Training {args.epochs} epochs ({mode})...")
    print(f"{'='*80}")

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        logits = model(x_dict, edge_index_dict)

        if mode == 'supervised':
            kl_loss = compute_kl_loss(logits, target_probs, p_index_full_dev)
            total_loss = kl_loss
        else:
            temperature = max(0.1, 1.0 - epoch / args.epochs * 0.9)
            probs = per_subnet_softmax(logits, p_index_full_dev, temperature=temperature)
            overflow = compute_overflow_loss(
                probs, hor_path, ver_path, via_info, cap_mat,
                d['via_layer'], d['min_unit_length_short_cost'],
                act_scale=args.act_scale, xmax=xmax, ymax=ymax
            )
            total_loss = overflow

        optimizer.zero_grad()
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_val = total_loss.item()
        loss_history.append(loss_val)

        if loss_val < best_loss:
            best_loss = loss_val
            with torch.no_grad():
                best_logits = model(x_dict, edge_index_dict).cpu().numpy()

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                logits_np = logits.detach()
                logit_min = logits_np.min().item()
                logit_max = logits_np.max().item()
                logit_std = logits_np.std().item()

            if mode == 'supervised':
                # Compute accuracy on multi-candidate subnets
                acc, correct, total_mc = compute_subnet_accuracy(
                    logits.detach(), target_probs, p_index, p_index_full_dev
                )
                print(f"  E{epoch:4d} | KL:{loss_val:.6f}  Acc:{acc:.3f} ({correct}/{total_mc})  "
                      f"logits[{logit_min:.2f},{logit_max:.2f}] std={logit_std:.3f}  "
                      f"grad={grad_norm:.4f}  lr={optimizer.param_groups[0]['lr']:.6f}  {time.time()-t0:.1f}s")
            else:
                print(f"  E{epoch:4d} | OF:{loss_val:.1f}  "
                      f"logits[{logit_min:.2f},{logit_max:.2f}] std={logit_std:.3f}  "
                      f"grad={grad_norm:.4f}  {time.time()-t0:.1f}s")

        if epoch % 20 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"{'='*80}")
    print(f"\n  Best loss: {best_loss:.6f}")

    # Loss trend analysis
    if len(loss_history) >= 10:
        first_10 = np.mean(loss_history[:10])
        last_10 = np.mean(loss_history[-10:])
        improvement = (first_10 - last_10) / first_10 * 100
        print(f"  Loss trend: first 10 avg={first_10:.6f} -> last 10 avg={last_10:.6f} ({improvement:+.1f}%)")

    model.eval()
    with torch.no_grad():
        final_logits = model(x_dict, edge_index_dict).cpu().numpy()
    return model, best_logits, final_logits, p_index


# ===========================================================================
# 4. Export
# ===========================================================================

def export_for_dgr(logits, p_index, output_path):
    """Convert logits to per-subnet probabilities and save."""
    probs = np.zeros_like(logits)
    for s in range(len(p_index) - 1):
        start, end = p_index[s], p_index[s + 1]
        if end > start:
            c = logits[start:end]
            e = np.exp(c - c.max())
            probs[start:end] = e / e.sum()
    np.savez(output_path, logits=logits, probabilities=probs, p_index=np.array(p_index))
    print(f"[GNN] Exported {output_path} | shape={logits.shape}")


def main():
    parser = argparse.ArgumentParser(description="DeepDGR GNN Training")
    parser.add_argument('--graph_path', type=str, required=True)
    parser.add_argument('--export_dgr', type=str, default=None)
    parser.add_argument('--target_path', type=str, default=None)
    parser.add_argument('--mode', type=str, default='auto', choices=['auto', 'supervised', 'physics'])
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--act_scale', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--save_model', type=str, default=None)
    parser.add_argument('--load_model', type=str, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available() and 'cuda' in args.device:
        print("[GNN] No CUDA, using CPU")
        args.device = 'cpu'

    model, best_logits, final_logits, p_index = train(args.graph_path, args)

    if args.export_dgr:
        export_for_dgr(best_logits if best_logits is not None else final_logits, p_index, args.export_dgr)
    if args.save_model:
        torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)}, args.save_model)
        print(f"[GNN] Model saved to {args.save_model}")


if __name__ == '__main__':
    main()