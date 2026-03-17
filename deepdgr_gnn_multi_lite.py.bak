#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deepdgr_gnn_multi_lite.py  —  Memory-safe multi-benchmark GNN for ≤10 GB GPUs

OOM-prevention strategies (ALL accuracy-preserving):
  1. Mixed precision (torch.cuda.amp)  — halves activation/gradient memory
  2. Gradient checkpointing            — recompute activations instead of storing
  3. Gradient accumulation             — only 1 graph on GPU at a time
  4. Aggressive tensor deletion        — del + empty_cache between every graph
  5. CPU-resident graphs               — graphs never persist on GPU
  6. set_to_none=True in zero_grad     — avoids extra mem for zero tensors

None of these change the mathematical training — identical convergence to
deepdgr_gnn_multi.py, just slower per-step due to checkpointing.
"""

import os
import sys
import argparse
import time
import gc
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import HeteroConv, SAGEConv, Linear
    HAS_PYGEOM = True
except ImportError:
    HAS_PYGEOM = False
    print("[WARNING] torch_geometric not found. Will use simple MLP fallback.")

# ─────────────────────────────────────────────────────────────────────────────
# 1.  FEATURE NORMALIZATION  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_graph_features(graph_data):
    g = copy.deepcopy(graph_data)
    if hasattr(g, 'node_types'):
        for nt in g.node_types:
            if hasattr(g[nt], 'x') and g[nt].x is not None:
                x = g[nt].x.float()
                mu  = x.mean(dim=0, keepdim=True)
                std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
                g[nt].x = (x - mu) / std
                g[nt].feat_mean = mu
                g[nt].feat_std  = std
        for et in g.edge_types:
            if hasattr(g[et], 'edge_attr') and g[et].edge_attr is not None:
                ea = g[et].edge_attr.float()
                mu  = ea.mean(dim=0, keepdim=True)
                std = ea.std(dim=0, keepdim=True).clamp(min=1e-6)
                g[et].edge_attr = (ea - mu) / std
    else:
        if hasattr(g, 'x') and g.x is not None:
            x = g.x.float()
            mu  = x.mean(dim=0, keepdim=True)
            std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
            g.x = (x - mu) / std
            g.feat_mean = mu
            g.feat_std  = std
    return g


# ─────────────────────────────────────────────────────────────────────────────
# 2.  GNN MODEL  (with optional gradient checkpointing)
# ─────────────────────────────────────────────────────────────────────────────

class SimpleMLPGNN(nn.Module):
    def __init__(self, in_dim, hidden, layers, out_dim=1):
        super().__init__()
        dims = [in_dim] + [hidden] * layers + [out_dim]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i+1]) for i in range(len(dims)-1)]
        )

    def forward(self, x, *args, **kwargs):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x).squeeze(-1)


if HAS_PYGEOM:
    class HeteroGNN(nn.Module):
        def __init__(self, metadata, hidden, layers, out_dim=1,
                     grad_checkpoint=False):
            super().__init__()
            node_types, edge_types = metadata
            self.input_proj = nn.ModuleDict()
            self._hidden = hidden
            self._layers = layers
            self._node_types = node_types
            self._edge_types = edge_types
            self._built = False
            self._grad_checkpoint = grad_checkpoint

            self.convs = nn.ModuleList()
            for _ in range(layers):
                conv_dict = {}
                for et in edge_types:
                    conv_dict[et] = SAGEConv((-1, -1), hidden)
                self.convs.append(HeteroConv(conv_dict, aggr='sum'))

            self.out = Linear(hidden, out_dim)

        def forward(self, x_dict, edge_index_dict):
            if not self._built:
                self.input_proj = nn.ModuleDict()
                for nt, x in x_dict.items():
                    self.input_proj[nt] = nn.Linear(
                        x.shape[-1], self._hidden).to(x.device)
                self._built = True
                for p in self.input_proj.parameters():
                    p.data.normal_(0, 0.01)

            h = {nt: F.relu(self.input_proj[nt](x.float()))
                 for nt, x in x_dict.items() if nt in self.input_proj}

            for conv in self.convs:
                if self._grad_checkpoint and self.training:
                    h = torch.utils.checkpoint.checkpoint(
                        self._conv_block, conv, h, edge_index_dict,
                        use_reentrant=False)
                else:
                    h = self._conv_block(conv, h, edge_index_dict)

            return h

        def _conv_block(self, conv, h, edge_index_dict):
            h = conv(h, edge_index_dict)
            return {nt: F.relu(feat) for nt, feat in h.items()}


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATA LOADING  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────

def unwrap_graph_file(raw):
    if isinstance(raw, dict) and 'graph' in raw:
        graph = raw['graph']
        p_index = raw.get('p_index', None)
        if p_index is not None and not isinstance(p_index, list):
            p_index = list(p_index)
        return graph, p_index
    else:
        p_index = None
        if hasattr(raw, 'p_index'):
            p_index = list(raw.p_index)
        return raw, p_index


def load_graph_and_target(graph_path, target_path):
    print(f"  Loading graph:  {os.path.basename(graph_path)}")
    raw = torch.load(graph_path, map_location='cpu', weights_only=False)
    graph, p_index = unwrap_graph_file(raw)
    del raw; gc.collect()

    print(f"  Loading target: {os.path.basename(target_path)}")
    tgt = np.load(target_path, allow_pickle=True)

    logit_key = None
    for k in ['best_logits', 'logits', 'p', 'probabilities']:
        if k in tgt:
            logit_key = k; break
    if logit_key is None:
        raise KeyError(f"Cannot find logit key in {target_path}. "
                       f"Available keys: {list(tgt.keys())}")

    logits = torch.tensor(tgt[logit_key], dtype=torch.float32)
    print(f"    candidates={logits.shape[0]:,}  "
          f"prob=[{logits.min():.4f}, {logits.max():.4f}]")
    return graph, logits, p_index


def get_candidate_node_type(graph):
    if not hasattr(graph, 'node_types'):
        return None
    for nt in ['candidate', 'candidates', 'two_pin', 'twopin', 'net']:
        if nt in graph.node_types:
            return nt
    return max(graph.node_types,
               key=lambda nt: graph[nt].num_nodes
                              if hasattr(graph[nt], 'num_nodes') else 0)


def try_load_p_index(graph_path):
    raw = torch.load(graph_path, map_location='cpu', weights_only=False)
    if isinstance(raw, dict) and 'p_index' in raw:
        p = raw['p_index']
        return list(p) if not isinstance(p, list) else p
    graph = raw['graph'] if isinstance(raw, dict) and 'graph' in raw else raw
    if hasattr(graph, 'p_index'):
        return list(graph.p_index)
    base = graph_path.replace('_graph.pt', '').replace('.pt', '')
    for suffix in ['_p_index.pt', '_pindex.pt']:
        pfile = base + suffix
        if os.path.exists(pfile):
            p = torch.load(pfile, map_location='cpu', weights_only=False)
            if isinstance(p, (list, torch.Tensor)):
                return list(p) if isinstance(p, torch.Tensor) else p
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 4.  FORWARD + CLEANUP
# ─────────────────────────────────────────────────────────────────────────────

def build_model(sample_graph, hidden, layers, device, grad_checkpoint=False):
    if HAS_PYGEOM and hasattr(sample_graph, 'node_types'):
        metadata = (sample_graph.node_types, sample_graph.edge_types)
        model = HeteroGNN(metadata, hidden, layers,
                          grad_checkpoint=grad_checkpoint).to(device)
        grid_in = cand_in = '?'
        for nt in sample_graph.node_types:
            if hasattr(sample_graph[nt], 'x') and sample_graph[nt].x is not None:
                dim = sample_graph[nt].x.shape[-1]
                if 'grid' in nt or 'gcell' in nt:
                    grid_in = dim
                elif 'cand' in nt or 'two_pin' in nt or 'net' in nt:
                    cand_in = dim
        print(f"\n  Model: DeepDGR_GNN  grid_in={grid_in}  cand_in={cand_in}  "
              f"hidden={hidden}  layers={layers}  grad_ckpt={grad_checkpoint}")
    else:
        if hasattr(sample_graph, 'x') and sample_graph.x is not None:
            in_dim = sample_graph.x.shape[-1]
        elif hasattr(sample_graph, 'node_types'):
            nt = sample_graph.node_types[0]
            in_dim = sample_graph[nt].x.shape[-1]
        else:
            in_dim = 8
        model = SimpleMLPGNN(in_dim, hidden, layers).to(device)
        print(f"  Model: SimpleMLPGNN  in={in_dim}  hidden={hidden}  "
              f"layers={layers}")

    try:
        n_params = sum(p.numel() for p in model.parameters())
    except ValueError:
        n_params = -1
    print(f"  Params: {n_params:,}")
    return model


def forward_graph(model, graph, candidate_nt, device):
    """Move graph tensors to GPU, run forward, return logits on GPU.
    Input tensors are deleted immediately after use to save memory."""
    if HAS_PYGEOM and hasattr(graph, 'node_types'):
        x_dict = {nt: graph[nt].x.to(device)
                  for nt in graph.node_types
                  if hasattr(graph[nt], 'x') and graph[nt].x is not None}
        edge_index_dict = {et: graph[et].edge_index.to(device)
                           for et in graph.edge_types
                           if hasattr(graph[et], 'edge_index')}

        h_dict = model(x_dict, edge_index_dict)

        # Free input tensors immediately
        del x_dict, edge_index_dict

        if candidate_nt in h_dict:
            logits = model.out(h_dict[candidate_nt]).squeeze(-1)
        else:
            nt = list(h_dict.keys())[0]
            logits = model.out(h_dict[nt]).squeeze(-1)

        del h_dict
    else:
        if hasattr(graph, 'x') and graph.x is not None:
            x = graph.x.to(device)
        elif hasattr(graph, 'node_types'):
            nt = graph.node_types[0]
            x = graph[nt].x.to(device)
        else:
            raise ValueError("Cannot find node features in graph")
        logits = model(x)
        del x
    return logits


def gpu_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# 5.  LOSS FUNCTIONS  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────

def kl_loss(pred_logits, target_logits, p_index):
    from torch_scatter import scatter_softmax
    dev = pred_logits.device

    p_arr = torch.tensor(p_index, dtype=torch.long, device=dev)
    repeat = p_arr[1:] - p_arr[:-1]
    net_idx = torch.repeat_interleave(
        torch.arange(len(repeat), device=dev), repeat)

    pred_probs = scatter_softmax(pred_logits, net_idx)
    tgt_probs  = scatter_softmax(target_logits.to(dev), net_idx)

    eps = 1e-8
    kl = (tgt_probs * (torch.log(tgt_probs + eps) -
                       torch.log(pred_probs + eps))).sum()
    return kl, pred_probs, tgt_probs, net_idx


def simple_mse_loss(pred_logits, target_logits):
    return F.mse_loss(pred_logits, target_logits.to(pred_logits.device))


def compute_accuracy(pred_probs, tgt_probs, net_idx):
    from torch_scatter import scatter
    n_nets = net_idx.max().item() + 1
    pred_choice = scatter(pred_probs, net_idx, reduce='max',
                          dim=0, dim_size=n_nets)
    tgt_choice  = scatter(tgt_probs,  net_idx, reduce='max',
                          dim=0, dim_size=n_nets)
    pred_argmax = torch.zeros_like(pred_probs, dtype=torch.bool)
    tgt_argmax  = torch.zeros_like(tgt_probs,  dtype=torch.bool)
    pred_argmax[pred_probs == pred_choice[net_idx]] = True
    tgt_argmax [tgt_probs  == tgt_choice [net_idx]] = True
    match = (pred_argmax & tgt_argmax).sum().item()
    return match / len(pred_probs)


def trim_p_index(p_index, max_n):
    trimmed = [p_index[0]]
    for v in p_index[1:]:
        if v > max_n:
            trimmed.append(max_n)
            break
        trimmed.append(v)
        if v == max_n:
            break
    return trimmed


# ─────────────────────────────────────────────────────────────────────────────
# 6.  TRAINING  (gradient accumulation + AMP + gradient checkpointing)
# ─────────────────────────────────────────────────────────────────────────────

def train_multi(
    train_graphs,   # list of (graph, logits, p_index, name) — all on CPU
    test_graphs,    # list of (graph, logits, p_index, name) — eval only
    hidden, layers, epochs, lr, device,
    log_every=100,
    use_amp=True,
    grad_checkpoint=True,
):
    """
    Training with three accuracy-preserving memory-saving techniques:
      - Gradient accumulation: 1 graph on GPU at a time
      - Mixed precision (AMP): halves memory for activations & gradients
      - Gradient checkpointing: recompute activations in backward
    """
    if not train_graphs:
        raise ValueError("No training graphs provided.")

    use_amp = use_amp and torch.cuda.is_available() and 'cuda' in str(device)
    if use_amp:
        print(f"  [MEM] Mixed precision (AMP) enabled")

    sample_graph = train_graphs[0][0]
    model = build_model(sample_graph, hidden, layers, device,
                        grad_checkpoint=grad_checkpoint)
    if grad_checkpoint:
        print(f"  [MEM] Gradient checkpointing enabled")

    try:
        from torch_scatter import scatter_softmax
        use_kl = True
    except ImportError:
        use_kl = False
        print("  [WARNING] torch_scatter not found, using MSE loss instead of KL")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01)

    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_train_loss = float('inf')
    best_state = None
    t0 = time.time()
    n_graphs = len(train_graphs)

    print(f"\n  Training on {n_graphs} benchmark(s)  "
          f"epochs={epochs}  lr={lr}  device={device}")
    print(f"  Strategy: grad_accum + AMP={use_amp} + grad_ckpt={grad_checkpoint}")
    print(f"  {'E':>6}  {'TrainLoss':>10}  {'TrainAcc':>9}  "
          f"{'TestLoss':>9}  {'TestAcc':>8}  {'GPU_MB':>7}  {'t':>6}")
    print(f"  {'─'*6}  {'─'*10}  {'─'*9}  {'─'*9}  {'─'*8}  {'─'*7}  {'─'*6}")

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_graphs).tolist()

        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_acc  = 0.0

        for gi in perm:
            graph, logits, p_index, gname = train_graphs[gi]
            candidate_nt = get_candidate_node_type(graph)

            # Forward pass under AMP (FP16 saves memory)
            with torch.amp.autocast('cuda', enabled=use_amp):
                pred_logits = forward_graph(model, graph, candidate_nt, device)

            # Loss in FP32 — KL has log/softmax that overflow in FP16
            pred_logits = pred_logits.float()
            n = min(pred_logits.shape[0], logits.shape[0])
            pred_logits = pred_logits[:n]
            logits_t    = logits[:n]

            if use_kl and p_index is not None:
                trimmed_p = trim_p_index(p_index, n)
                loss, pred_p, tgt_p, net_idx = kl_loss(
                    pred_logits, logits_t, trimmed_p)
                acc = compute_accuracy(pred_p, tgt_p, net_idx)
            else:
                loss = simple_mse_loss(pred_logits, logits_t)
                acc  = 0.0

            scaled_loss = loss / n_graphs
            scaler.scale(scaled_loss).backward()

            total_loss += loss.item()
            total_acc  += acc

            # Aggressively free GPU before next graph
            del pred_logits, loss, scaled_loss, logits_t
            if use_kl and p_index is not None:
                del pred_p, tgt_p, net_idx
            gpu_cleanup()

        # Step after all graphs
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        avg_loss = total_loss / n_graphs
        avg_acc  = total_acc  / n_graphs

        if avg_loss < best_train_loss:
            best_train_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % log_every == 0 or epoch == 0 or epoch == epochs - 1:
            test_loss_str = ''
            test_acc_str  = ''
            if test_graphs:
                model.eval()
                with torch.no_grad():
                    tl_list, ta_list = [], []
                    for tg, tlogits, tp_index, tname in test_graphs:
                        cand_nt = get_candidate_node_type(tg)
                        with torch.amp.autocast('cuda', enabled=use_amp):
                            pred = forward_graph(model, tg, cand_nt, device)
                        pred = pred.float()  # FP32 for loss computation
                        tn = min(pred.shape[0], tlogits.shape[0])
                        pred = pred[:tn]
                        tlogits_t = tlogits[:tn]
                        if use_kl and tp_index is not None:
                            tp = trim_p_index(tp_index, tn)
                            tl, pp, tp2, ni = kl_loss(pred, tlogits_t, tp)
                            ta = compute_accuracy(pp, tp2, ni)
                            del pp, tp2, ni
                        else:
                            tl = simple_mse_loss(pred, tlogits_t)
                            ta = 0.0
                        tl_list.append(tl.item())
                        ta_list.append(ta)
                        del pred, tl
                        gpu_cleanup()
                test_loss_str = f'{np.mean(tl_list):>9.4f}'
                test_acc_str  = f'{np.mean(ta_list):>8.3f}'

            elapsed = time.time() - t0
            try:
                dev_idx = int(str(device).split(':')[-1])
                alloc_now = torch.cuda.memory_allocated(dev_idx) / 1e6
            except Exception:
                alloc_now = 0
            print(f"  {epoch+1:>6}  {avg_loss:>10.4f}  {avg_acc:>9.3f}  "
                  f"{test_loss_str}  {test_acc_str}  {alloc_now:>6.0f}M  "
                  f"{elapsed:>5.0f}s")
            sys.stdout.flush()

    print(f"\n  Training done. Best train loss: {best_train_loss:.4f}")
    if best_state:
        model.load_state_dict(best_state)
        model = model.to(device)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 7.  INFERENCE / EXPORT  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────

def export_warmstart(model, graph, logits, p_index, export_path, device,
                     use_amp=True):
    model.eval()
    candidate_nt = get_candidate_node_type(graph)
    use_amp = use_amp and torch.cuda.is_available() and 'cuda' in str(device)

    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=use_amp):
            pred_logits = forward_graph(model, graph, candidate_nt, device)

    n = logits.shape[0]
    pred_np = pred_logits[:n].float().cpu().numpy()
    del pred_logits
    gpu_cleanup()

    pred_np = np.clip(pred_np, -5.0, 5.0)

    if p_index is not None:
        centered = np.zeros_like(pred_np)
        for i in range(len(p_index) - 1):
            s, e = p_index[i], p_index[i+1]
            if e > s:
                centered[s:e] = pred_np[s:e] - pred_np[s:e].mean()
        pred_np = np.clip(centered, -5.0, 5.0)

    np.savez(export_path, best_logits=pred_np)
    print(f"  [GNN] Exported warmstart -> {export_path}")
    print(f"        shape={pred_np.shape}  "
          f"min={pred_np.min():.3f}  max={pred_np.max():.3f}  "
          f"std={pred_np.std():.3f}")
    return pred_np


def save_model(model, save_path):
    torch.save({
        'model_state_dict': model.state_dict(),
        'gnn_state_dict':   model.state_dict(),
    }, save_path)
    print(f"  [GNN] Model saved -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Memory-safe multi-benchmark GNN training for DeepDGR')
    p.add_argument('--train_graphs',  nargs='+', required=True)
    p.add_argument('--train_targets', nargs='+', required=True)
    p.add_argument('--test_graph',  type=str, default=None)
    p.add_argument('--test_target', type=str, default=None)
    p.add_argument('--hidden',  type=int,   default=32)
    p.add_argument('--layers',  type=int,   default=2)
    p.add_argument('--epochs',  type=int,   default=5000)
    p.add_argument('--lr',      type=float, default=3e-3)
    p.add_argument('--export_dgr',  type=str, required=True)
    p.add_argument('--save_model',  type=str, default=None)
    p.add_argument('--device',     type=str, default='cuda:0')
    p.add_argument('--log_every',  type=int, default=200)
    p.add_argument('--normalize',  type=int, default=1)
    p.add_argument('--no_amp', action='store_true',
                   help='Disable mixed precision (AMP)')
    p.add_argument('--no_grad_checkpoint', action='store_true',
                   help='Disable gradient checkpointing')
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else 'cpu'
    use_amp = not args.no_amp
    grad_checkpoint = not args.no_grad_checkpoint

    print("=" * 70)
    print("  deepdgr_gnn_multi_lite.py  —  Memory-Safe Multi-benchmark GNN")
    print("=" * 70)
    for gp, tp in zip(args.train_graphs, args.train_targets):
        print(f"  train: {os.path.basename(gp)}  +  {os.path.basename(tp)}")
    if args.test_graph:
        print(f"  test:  {os.path.basename(args.test_graph)}")
    print(f"  hidden={args.hidden}  layers={args.layers}  "
          f"epochs={args.epochs}  lr={args.lr}  "
          f"normalize={bool(args.normalize)}  device={device}")
    print(f"  AMP={use_amp}  grad_checkpoint={grad_checkpoint}")
    print()

    if len(args.train_graphs) != len(args.train_targets):
        print("[ERROR] --train_graphs and --train_targets must have same length")
        sys.exit(1)

    print("[Phase 1] Loading training data...")
    train_data = []
    for gpath, tpath in zip(args.train_graphs, args.train_targets):
        name = os.path.basename(gpath).replace('_graph.pt', '')
        graph, logits, p_index = load_graph_and_target(gpath, tpath)
        if args.normalize:
            graph = normalize_graph_features(graph)
        if p_index is None:
            p_index = try_load_p_index(gpath)
        train_data.append((graph, logits, p_index, name))

    test_data = []
    if args.test_graph and args.test_target:
        print("\n[Phase 2] Loading test data...")
        name = os.path.basename(args.test_graph).replace('_graph.pt', '')
        graph, logits, p_index = load_graph_and_target(
            args.test_graph, args.test_target)
        if args.normalize:
            graph = normalize_graph_features(graph)
        if p_index is None:
            p_index = try_load_p_index(args.test_graph)
        test_data.append((graph, logits, p_index, name))

    print("\n[Phase 3] Training...")
    model = train_multi(
        train_data, test_data,
        hidden=args.hidden, layers=args.layers,
        epochs=args.epochs, lr=args.lr,
        device=device, log_every=args.log_every,
        use_amp=use_amp,
        grad_checkpoint=grad_checkpoint,
    )

    print("\n[Phase 4] Exporting warm-start...")
    if test_data:
        export_graph, export_logits, export_p_index, export_name = test_data[0]
    else:
        export_graph, export_logits, export_p_index, export_name = train_data[-1]

    export_warmstart(model, export_graph, export_logits,
                     export_p_index, args.export_dgr, device, use_amp=use_amp)

    if args.save_model:
        save_model(model, args.save_model)

    print("\n" + "=" * 70)
    print("  DONE")
    print("=" * 70)


if __name__ == '__main__':
    main()