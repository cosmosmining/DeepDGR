#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deepdgr_gnn_multi.py  —  Multi-benchmark supervised GNN training for DeepDGR

WHY ZERO-SHOT TRANSFER FAILS
─────────────────────────────
When deepdgr_gnn_aligned.py trains on benchmark A and you apply zero-shot
to benchmark B, the model sees completely foreign feature values:
  • Pin coordinates are in absolute gcell units  (test10: ~800×600 grid,
    test5: ~300×200 grid → totally different scales)
  • Bounding-box widths/heights similarly differ by 2-3×
  • Edge capacity values may differ across processes

The result: the GNN produces logits that are confidently WRONG for the
target benchmark (std=0.7 clamped at ±5 → DGR overflow stuck at 68.8).

THE FIX: PER-GRAPH FEATURE NORMALIZATION + MULTI-BENCHMARK TRAINING
─────────────────────────────────────────────────────────────────────
1. Per-graph normalization: Before passing features to the GNN, normalize
   EACH graph independently using its own mean/std. This removes the
   absolute-scale problem so all benchmarks look similar to the model.

2. Multi-benchmark training: Load graphs + labels from MULTIPLE benchmarks,
   shuffle them together (net-level), and train one shared GNN. The model
   then learns routing patterns that generalize across benchmarks.

3. At inference time on a NEW benchmark: just normalize that graph's features
   the same way → model can transfer zero-shot.

MEMORY OPTIMIZATION
───────────────────
All graphs are stored on CPU. During training, each graph is moved to GPU
one at a time for forward/backward (gradient accumulation), then immediately
freed. This means peak GPU memory = size of ONE graph, not all graphs combined.
This is critical for RTX 2080 Ti (11 GB) when training on 5+ large benchmarks.

USAGE
─────
# Train on 5 benchmarks, test on ispd18_test5:
python3 deepdgr_gnn_multi.py \\
    --train_graphs  graph_test1.pt graph_test2.pt graph_test3.pt graph_test4.pt graph_test10.pt \\
    --train_targets teacher_test1.npz teacher_test2.npz teacher_test3.npz teacher_test4.npz teacher_test10.npz \\
    --test_graph    graph_test5.pt \\
    --test_target   teacher_test5.npz \\
    --hidden 32 --layers 2 --epochs 5000 \\
    --export_dgr   multi_to_test5_warmstart.npz \\
    --save_model   multi_gnn_model.pth \\
    --device cuda:0

# Then use warm-start in DGR:
python3 main_stochastic.py \\
    --data_path  ispd18_test5_metal5.pt \\
    --warmstart_file multi_to_test5_warmstart.npz ...

INTEGRATION WITH EXISTING PIPELINE
────────────────────────────────────
The output files are identical in format to deepdgr_gnn_aligned.py:
  --export_dgr  → .npz warm-start (same format, drop-in for main_stochastic)
  --save_model  → .pth model file (saved as {'model_state_dict': ...})

So run_cross_benchmark.py can call this script with --train_graphs for all
leave-one-out experiments.
"""

import os
import sys
import argparse
import time
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Try to import torch_geometric ────────────────────────────────────────────
try:
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import HeteroConv, SAGEConv, Linear
    HAS_PYGEOM = True
except ImportError:
    HAS_PYGEOM = False
    print("[WARNING] torch_geometric not found. Will use simple MLP fallback.")

# ─────────────────────────────────────────────────────────────────────────────
# 1.  FEATURE NORMALIZATION
#     Normalize each graph independently so features are zero-mean, unit-std.
#     This is the KEY change that makes cross-benchmark transfer possible.
# ─────────────────────────────────────────────────────────────────────────────

def normalize_graph_features(graph_data):
    """
    Returns a NEW graph with all node feature tensors z-score normalized
    PER GRAPH (not across graphs).  Also stores the per-node-type mean/std
    as graph_data[nt].feat_mean / .feat_std for inference-time reuse.

    Why per-graph (not global)?
    → Each benchmark has a different grid size and physical dimensions.
      Global stats computed across benchmarks would be dominated by the
      largest benchmark. Per-graph normalization puts all benchmarks on
      equal footing regardless of absolute scale.
    """
    import copy
    g = copy.deepcopy(graph_data)

    if hasattr(g, 'node_types'):
        # HeteroData
        for nt in g.node_types:
            if hasattr(g[nt], 'x') and g[nt].x is not None:
                x = g[nt].x.float()
                mu  = x.mean(dim=0, keepdim=True)
                std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
                g[nt].x = (x - mu) / std
                g[nt].feat_mean = mu
                g[nt].feat_std  = std
        # Normalize edge attrs too
        for et in g.edge_types:
            if hasattr(g[et], 'edge_attr') and g[et].edge_attr is not None:
                ea = g[et].edge_attr.float()
                mu  = ea.mean(dim=0, keepdim=True)
                std = ea.std(dim=0, keepdim=True).clamp(min=1e-6)
                g[et].edge_attr = (ea - mu) / std
    else:
        # Homogeneous graph
        if hasattr(g, 'x') and g.x is not None:
            x = g.x.float()
            mu  = x.mean(dim=0, keepdim=True)
            std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
            g.x = (x - mu) / std
            g.feat_mean = mu
            g.feat_std  = std

    return g


# ─────────────────────────────────────────────────────────────────────────────
# 2.  GNN MODEL  (same architecture as deepdgr_gnn_aligned.py)
#     We replicate the GNN here so this script is self-contained and does
#     NOT require deepdgr_gnn_aligned to be importable.
#     If your repo has a different GNN class, swap it in here.
# ─────────────────────────────────────────────────────────────────────────────

class SimpleMLPGNN(nn.Module):
    """
    Fallback when torch_geometric is unavailable.
    Just an MLP that maps per-node features → logit per candidate.
    Much weaker than a real GNN but demonstrates the normalization concept.
    """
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
        """
        Heterogeneous GNN matching deepdgr_gnn_aligned.py architecture.
        Uses GraphSAGE convolutions on the HeteroData graph.
        """
        def __init__(self, metadata, hidden, layers, out_dim=1):
            super().__init__()
            node_types, edge_types = metadata

            # Input projections (different input dims per node type)
            self.input_proj = nn.ModuleDict()
            # We don't know input dims at init time; will be built on first forward
            self._hidden = hidden
            self._layers = layers
            self._node_types = node_types
            self._edge_types = edge_types
            self._built = False

            self.convs = nn.ModuleList()
            for _ in range(layers):
                conv_dict = {}
                for et in edge_types:
                    conv_dict[et] = SAGEConv((-1, -1), hidden)
                self.convs.append(HeteroConv(conv_dict, aggr='sum'))

            # Output head: maps hidden → logit for each candidate node
            self.out = Linear(hidden, out_dim)

        def forward(self, x_dict, edge_index_dict):
            # Lazy input projection
            if not self._built:
                self.input_proj = nn.ModuleDict()
                for nt, x in x_dict.items():
                    self.input_proj[nt] = nn.Linear(x.shape[-1], self._hidden).to(x.device)
                self._built = True
                for p in self.input_proj.parameters():
                    p.data.normal_(0, 0.01)

            # Project inputs to hidden dim
            h = {nt: F.relu(self.input_proj[nt](x.float()))
                 for nt, x in x_dict.items() if nt in self.input_proj}

            # Message passing
            for conv in self.convs:
                h = conv(h, edge_index_dict)
                h = {nt: F.relu(feat) for nt, feat in h.items()}

            # Output logit for candidate nodes (node type that maps to p/logit)
            # We use the first node type as output by default; caller can specify
            # which node type corresponds to candidates
            return h


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_graph_and_target(graph_path, target_path, device='cpu'):
    """
    Load one graph + DGR teacher labels.
    Returns (graph, logits_tensor) after per-graph normalization.

    NOTE: graph is always kept on CPU to save GPU memory.
    It will be moved to GPU only during forward pass and freed immediately after.

    graph     : HeteroData (or homogeneous Data)
    logits    : 1-D tensor, shape = (num_candidates,), the DGR solution logits
                (same as what deepdgr_gnn_aligned.py trains against)
    """
    print(f"  Loading graph:  {os.path.basename(graph_path)}")
    graph = torch.load(graph_path, map_location='cpu', weights_only=False)
    graph = normalize_graph_features(graph)

    print(f"  Loading target: {os.path.basename(target_path)}")
    tgt = np.load(target_path, allow_pickle=True)

    # deepdgr_gnn_aligned saves the teacher logits under key 'best_logits'
    # or 'logits' depending on version
    logit_key = None
    for k in ['best_logits', 'logits', 'p']:
        if k in tgt:
            logit_key = k
            break
    if logit_key is None:
        raise KeyError(f"Cannot find logit key in {target_path}. "
                       f"Available keys: {list(tgt.keys())}")

    logits = torch.tensor(tgt[logit_key], dtype=torch.float32)
    print(f"    candidates={logits.shape[0]:,}  "
          f"prob=[{logits.min():.4f}, {logits.max():.4f}]")
    return graph, logits


def get_candidate_node_type(graph):
    """
    Identify which node type in the HeteroData corresponds to candidates
    (i.e., the type whose output dimension matches len(logits)).
    In deepdgr_gnn_aligned, this is typically 'candidate' or 'net'.
    """
    if not hasattr(graph, 'node_types'):
        return None
    # Prefer explicit names
    for nt in ['candidate', 'candidates', 'two_pin', 'twopin', 'net']:
        if nt in graph.node_types:
            return nt
    # Fallback: node type with most nodes
    return max(graph.node_types,
               key=lambda nt: graph[nt].num_nodes
                              if hasattr(graph[nt], 'num_nodes') else 0)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  GPU MEMORY MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

def move_graph_to_device(graph, device):
    """
    Move a graph's tensors to the given device.
    Returns dicts for HeteroData, or tensors for homogeneous.
    Does NOT modify the original graph (which stays on CPU).
    """
    if HAS_PYGEOM and hasattr(graph, 'node_types'):
        x_dict = {}
        for nt in graph.node_types:
            if hasattr(graph[nt], 'x') and graph[nt].x is not None:
                x_dict[nt] = graph[nt].x.to(device)

        edge_index_dict = {}
        for et in graph.edge_types:
            if hasattr(graph[et], 'edge_index'):
                edge_index_dict[et] = graph[et].edge_index.to(device)

        return x_dict, edge_index_dict
    else:
        if hasattr(graph, 'x') and graph.x is not None:
            return graph.x.to(device), None
        elif hasattr(graph, 'node_types'):
            nt = graph.node_types[0]
            return graph[nt].x.to(device), None
        else:
            raise ValueError("Cannot find node features in graph")


def free_gpu_tensors(*tensor_dicts):
    """Delete GPU tensors and free CUDA cache."""
    for td in tensor_dicts:
        if isinstance(td, dict):
            for k in list(td.keys()):
                del td[k]
        elif isinstance(td, torch.Tensor):
            del td
    # Don't call empty_cache every time — it's expensive.
    # We rely on Python GC + PyTorch allocator reuse.


def force_gpu_cleanup():
    """Force GPU memory cleanup. Call between graphs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAINING (with gradient accumulation)
# ─────────────────────────────────────────────────────────────────────────────

def build_model(sample_graph, hidden, layers, device):
    """Build the GNN from a sample graph to infer input dimensions."""
    if HAS_PYGEOM and hasattr(sample_graph, 'node_types'):
        metadata = (sample_graph.node_types, sample_graph.edge_types)
        model = HeteroGNN(metadata, hidden, layers).to(device)

        # Do a quick dry-run on CPU to build lazy input_proj layers,
        # then move everything to device
        x_dict_cpu = {nt: sample_graph[nt].x[:2].float()
                      for nt in sample_graph.node_types
                      if hasattr(sample_graph[nt], 'x') and sample_graph[nt].x is not None}
        # We need edge_index too for the dry run — use empty edges
        edge_index_cpu = {et: torch.zeros(2, 0, dtype=torch.long)
                          for et in sample_graph.edge_types}

        # Move model to CPU temporarily for dry-run
        model_cpu = model.cpu()
        try:
            model_cpu(x_dict_cpu, edge_index_cpu)
        except Exception:
            pass  # It's OK if dry-run fails; lazy init will happen on first real forward
        model = model_cpu.to(device)

        grid_in = cand_in = '?'
        for nt in sample_graph.node_types:
            if hasattr(sample_graph[nt], 'x') and sample_graph[nt].x is not None:
                dim = sample_graph[nt].x.shape[-1]
                if 'grid' in nt or 'gcell' in nt:
                    grid_in = dim
                elif 'cand' in nt or 'two_pin' in nt or 'net' in nt:
                    cand_in = dim
        print(f"\n  Model: DeepDGR_GNN  grid_in={grid_in}  cand_in={cand_in}  "
              f"hidden={hidden}  layers={layers}")
    else:
        # Fallback: get feature dim from first node type or x
        if hasattr(sample_graph, 'x') and sample_graph.x is not None:
            in_dim = sample_graph.x.shape[-1]
        elif hasattr(sample_graph, 'node_types'):
            nt = sample_graph.node_types[0]
            in_dim = sample_graph[nt].x.shape[-1]
        else:
            in_dim = 8  # safe default
        model = SimpleMLPGNN(in_dim, hidden, layers).to(device)
        print(f"  Model: SimpleMLPGNN  in={in_dim}  hidden={hidden}  layers={layers}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,}")
    return model


def forward_graph_on_device(model, graph, candidate_nt, device):
    """
    Move graph to device, run forward pass, return logits ON DEVICE.
    The caller is responsible for freeing GPU tensors afterward.

    Returns: (logits_on_device, gpu_tensors_to_free)
    """
    if HAS_PYGEOM and hasattr(graph, 'node_types'):
        x_dict, edge_index_dict = move_graph_to_device(graph, device)
        h_dict = model(x_dict, edge_index_dict)

        # Output from candidate node type
        if candidate_nt in h_dict:
            logits = model.out(h_dict[candidate_nt]).squeeze(-1)
        else:
            nt = list(h_dict.keys())[0]
            logits = model.out(h_dict[nt]).squeeze(-1)

        # Collect tensors to free later
        gpu_refs = (x_dict, edge_index_dict, h_dict)
        return logits, gpu_refs
    else:
        # Homogeneous / MLP
        x_on_device, _ = move_graph_to_device(graph, device)
        logits = model(x_on_device)
        return logits, (x_on_device,)


def kl_loss(pred_logits, target_logits, p_index):
    """
    KL-divergence loss matching deepdgr_gnn_aligned.py.
    For each 2-pin net with multiple candidates, we softmax both
    pred and target then compute KL(target || pred).

    p_index: list[int], cumulative candidate counts per net
             (same format as DGR's p_index)
    """
    from torch_scatter import scatter_softmax
    # Build per-candidate net index
    repeat = torch.tensor(p_index[1:], dtype=torch.long) - \
             torch.tensor(p_index[:-1], dtype=torch.long)
    net_idx = torch.repeat_interleave(
        torch.arange(len(repeat), device=pred_logits.device), repeat)

    # Softmax within each net's candidates
    pred_probs = scatter_softmax(pred_logits, net_idx)
    tgt_probs  = scatter_softmax(target_logits.to(pred_logits.device), net_idx)

    # KL(tgt || pred) = sum tgt * log(tgt / pred)
    eps = 1e-8
    kl = (tgt_probs * (torch.log(tgt_probs + eps) -
                       torch.log(pred_probs + eps))).sum()
    return kl, pred_probs, tgt_probs, net_idx


def simple_mse_loss(pred_logits, target_logits):
    """Simpler MSE loss — fallback when torch_scatter unavailable."""
    return F.mse_loss(pred_logits, target_logits.to(pred_logits.device))


def compute_accuracy(pred_probs, tgt_probs, net_idx):
    """What fraction of nets have argmax(pred) == argmax(tgt)?"""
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


def train_multi(
    train_graphs,   # list of (graph, logits, p_index, name)  — graphs on CPU
    test_graphs,    # list of (graph, logits, p_index, name)  — eval only
    hidden, layers, epochs, lr, device,
    log_every=100,
):
    """
    Main training loop with GRADIENT ACCUMULATION.

    Key memory optimization:
      - All graphs live on CPU
      - Each epoch: for each graph, move it to GPU → forward → backward → free GPU
      - After all graphs: optimizer.step()
      - Peak GPU memory = model + ONE graph (the largest), NOT all graphs combined

    This is critical for fitting 5 benchmarks on an RTX 2080 Ti (11 GB).
    """
    if not train_graphs:
        raise ValueError("No training graphs provided.")

    # Build model from first training graph (graph stays on CPU)
    sample_graph = train_graphs[0][0]
    model = build_model(sample_graph, hidden, layers, device)

    try:
        from torch_scatter import scatter_softmax
        use_kl = True
    except ImportError:
        use_kl = False
        print("  [WARNING] torch_scatter not found, using MSE loss instead of KL")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01)

    best_train_loss = float('inf')
    best_state = None
    t0 = time.time()
    n_graphs = len(train_graphs)

    print(f"\n  Training on {n_graphs} benchmark(s)  "
          f"epochs={epochs}  lr={lr}  device={device}")
    print(f"  Memory strategy: gradient accumulation (1 graph on GPU at a time)")
    print(f"   {'Epoch':>6}   {'TrainLoss':>10}    {'TestLoss':>10}    {'Time':>5}")
    print(f"  {'─'*6}  {'─'*10}  {'─'*15}")

    for epoch in range(epochs):
        model.train()
        # Shuffle graph order each epoch
        perm = torch.randperm(n_graphs).tolist()

        # Zero gradients ONCE before accumulating across all graphs
        optimizer.zero_grad()
        total_loss = 0.0
        total_acc  = 0.0

        for gi in perm:
            graph, logits, p_index, gname = train_graphs[gi]
            candidate_nt = get_candidate_node_type(graph)

            # ── Forward: move ONE graph to GPU ──
            pred_logits, gpu_refs = forward_graph_on_device(
                model, graph, candidate_nt, device)

            # Trim pred to match logits size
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

            # Scale loss for gradient accumulation (average over graphs)
            scaled_loss = loss / n_graphs
            scaled_loss.backward()

            total_loss += loss.item()
            total_acc  += acc

            # ── Free GPU memory for this graph ──
            del pred_logits, scaled_loss, loss
            if use_kl and p_index is not None:
                del pred_p, tgt_p, net_idx
            free_gpu_tensors(*gpu_refs)
            del gpu_refs

            # Force cleanup between graphs to avoid accumulation
            force_gpu_cleanup()

        # ── Step optimizer AFTER all graphs ──
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        avg_loss = total_loss / n_graphs
        avg_acc  = total_acc  / n_graphs

        if avg_loss < best_train_loss:
            best_train_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % log_every == 0 or epoch == 0 or epoch == epochs - 1:
            # Eval on test graphs (also one at a time on GPU)
            test_loss_str = ''
            test_acc_str  = ''
            if test_graphs:
                model.eval()
                with torch.no_grad():
                    tl_list, ta_list = [], []
                    for graph, logits, p_index, gname in test_graphs:
                        candidate_nt = get_candidate_node_type(graph)
                        pred_logits, gpu_refs = forward_graph_on_device(
                            model, graph, candidate_nt, device)
                        n = min(pred_logits.shape[0], logits.shape[0])
                        pred_logits = pred_logits[:n]
                        logits_t    = logits[:n]
                        if use_kl and p_index is not None:
                            trimmed_p = trim_p_index(p_index, n)
                            tl, pp, tp, ni = kl_loss(
                                pred_logits, logits_t, trimmed_p)
                            ta = compute_accuracy(pp, tp, ni)
                        else:
                            tl = simple_mse_loss(pred_logits, logits_t)
                            ta = 0.0
                        tl_list.append(tl.item())
                        ta_list.append(ta)

                        # Free GPU memory for test graph
                        del pred_logits
                        free_gpu_tensors(*gpu_refs)
                        del gpu_refs
                        force_gpu_cleanup()

                test_loss_str = f'{np.mean(tl_list):>10.4f}'
                test_acc_str  = f'{np.mean(ta_list):>8.3f}'

            elapsed = time.time() - t0
            print(f"  {epoch+1:>6}  {avg_loss:>10.4f}  "
                  f"{test_loss_str:>10}  {elapsed:>5.0f}s")
            sys.stdout.flush()

    print(f"\n  Training done. Best train loss: {best_train_loss:.4f}")
    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)
        model = model.to(device)
    return model


def trim_p_index(p_index, max_n):
    """Trim p_index to at most max_n total candidates."""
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
# 6.  INFERENCE / EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def export_warmstart(model, graph, logits, p_index, export_path, device):
    """
    Run model on graph, export predicted logits as .npz warm-start
    in the EXACT same format as deepdgr_gnn_aligned.py.
    """
    model.eval()
    candidate_nt = get_candidate_node_type(graph)

    with torch.no_grad():
        pred_logits, gpu_refs = forward_graph_on_device(
            model, graph, candidate_nt, device)

    n = logits.shape[0]
    pred_np = pred_logits[:n].cpu().numpy()

    # Free GPU
    del pred_logits
    free_gpu_tensors(*gpu_refs)
    del gpu_refs
    force_gpu_cleanup()

    # Clamp to [-5, 5] like deepdgr_gnn_aligned
    pred_np = np.clip(pred_np, -5.0, 5.0)

    # Center per subnet (same post-processing as deepdgr_gnn_aligned line 375)
    if p_index is not None:
        centered = np.zeros_like(pred_np)
        for i in range(len(p_index) - 1):
            s, e = p_index[i], p_index[i+1]
            if e > s:
                centered[s:e] = pred_np[s:e] - pred_np[s:e].mean()
        pred_np = np.clip(centered, -5.0, 5.0)

    np.savez(export_path, best_logits=pred_np)
    print(f"  [GNN] Exported warmstart → {export_path}")
    print(f"        shape={pred_np.shape}  "
          f"min={pred_np.min():.3f}  max={pred_np.max():.3f}  "
          f"std={pred_np.std():.3f}")
    return pred_np


def save_model(model, save_path):
    """Save model compatible with both deepdgr_gnn_aligned and deepdgr_e2e."""
    torch.save({
        'model_state_dict': model.state_dict(),
        'gnn_state_dict':   model.state_dict(),  # also store under E2E key
    }, save_path)
    print(f"  [GNN] Model saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  P_INDEX LOADING
#     deepdgr_gnn_aligned needs p_index to compute per-net softmax.
#     It is saved alongside the graph file.
# ─────────────────────────────────────────────────────────────────────────────

def try_load_p_index(graph_path):
    """
    Try to find p_index for this graph.
    deepdgr_graph_from_dgr.py usually saves it as <graph>_p_index.pt
    or it may be embedded in the graph object.
    Returns list[int] or None.
    """
    # Option 1: embedded in graph
    graph = torch.load(graph_path, map_location='cpu', weights_only=False)
    if hasattr(graph, 'p_index'):
        return list(graph.p_index)

    # Option 2: sibling file
    base = graph_path.replace('_graph.pt', '').replace('.pt', '')
    for suffix in ['_p_index.pt', '_pindex.pt']:
        pfile = base + suffix
        if os.path.exists(pfile):
            p = torch.load(pfile, map_location='cpu', weights_only=False)
            if isinstance(p, (list, torch.Tensor)):
                return list(p) if isinstance(p, torch.Tensor) else p

    # Option 3: look in target .npz
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Multi-benchmark GNN training for DeepDGR')

    # ── Training data ─────────────────────────────────────────────────────
    p.add_argument('--train_graphs',  nargs='+', required=True,
                   help='Graph .pt files for training (can be 1 or many)')
    p.add_argument('--train_targets', nargs='+', required=True,
                   help='Teacher .npz files for training (same order)')

    # ── Test data (eval only, no backprop) ────────────────────────────────
    p.add_argument('--test_graph',  type=str, default=None,
                   help='Graph .pt file to evaluate transfer on (optional)')
    p.add_argument('--test_target', type=str, default=None,
                   help='Teacher .npz for test graph (optional)')

    # ── Model ─────────────────────────────────────────────────────────────
    p.add_argument('--hidden',  type=int,   default=32)
    p.add_argument('--layers',  type=int,   default=2)
    p.add_argument('--epochs',  type=int,   default=5000)
    p.add_argument('--lr',      type=float, default=3e-3)

    # ── Output ────────────────────────────────────────────────────────────
    p.add_argument('--export_dgr',  type=str, required=True,
                   help='Output .npz warm-start path')
    p.add_argument('--save_model',  type=str, default=None,
                   help='Output .pth model path')

    # ── Misc ──────────────────────────────────────────────────────────────
    p.add_argument('--device',     type=str, default='cuda:0')
    p.add_argument('--log_every',  type=int, default=200)
    p.add_argument('--normalize',  type=int, default=1,
                   help='1=per-graph normalization (recommended), 0=disable')
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else 'cpu'

    print("=" * 70)
    print("  deepdgr_gnn_multi.py  —  Multi-benchmark GNN Training")
    print("=" * 70)
    for gp, tp in zip(args.train_graphs, args.train_targets):
        print(f"  train: {os.path.basename(gp)}  +  {os.path.basename(tp)}")
    if args.test_graph:
        print(f"  test:  {os.path.basename(args.test_graph)}")
    print(f"  hidden={args.hidden}  layers={args.layers}  "
          f"epochs={args.epochs}  lr={args.lr}  "
          f"normalize={bool(args.normalize)}  device={device}")
    print()

    # ── Validate ──────────────────────────────────────────────────────────
    if len(args.train_graphs) != len(args.train_targets):
        print("[ERROR] --train_graphs and --train_targets must have same length")
        sys.exit(1)

    # ── Load training data (all on CPU) ───────────────────────────────────
    print("[Phase 1] Loading training data...")
    train_data = []
    for gpath, tpath in zip(args.train_graphs, args.train_targets):
        name = os.path.basename(gpath).replace('_graph.pt', '')
        graph, logits = load_graph_and_target(gpath, tpath, device='cpu')
        if not args.normalize:
            # Reload without normalization
            graph = torch.load(gpath, map_location='cpu', weights_only=False)
        p_index = try_load_p_index(gpath)
        train_data.append((graph, logits, p_index, name))

    # ── Load test data (on CPU) ───────────────────────────────────────────
    test_data = []
    if args.test_graph and args.test_target:
        print("\n[Phase 2] Loading test data...")
        name = os.path.basename(args.test_graph).replace('_graph.pt', '')
        graph, logits = load_graph_and_target(
            args.test_graph, args.test_target, device='cpu')
        if not args.normalize:
            graph = torch.load(args.test_graph, map_location='cpu', weights_only=False)
        p_index = try_load_p_index(args.test_graph)
        test_data.append((graph, logits, p_index, name))

    # ── Train ──────────────────────────────────────────────────────────────
    print("\n[Phase 3] Training...")
    model = train_multi(
        train_data, test_data,
        hidden=args.hidden, layers=args.layers,
        epochs=args.epochs, lr=args.lr,
        device=device, log_every=args.log_every,
    )

    # ── Export warm-start for test graph (or first train graph) ───────────
    print("\n[Phase 4] Exporting warm-start...")
    if test_data:
        export_graph, export_logits, export_p_index, export_name = test_data[0]
    else:
        # Export for last training graph (same-benchmark eval)
        export_graph, export_logits, export_p_index, export_name = train_data[-1]

    export_warmstart(model, export_graph, export_logits,
                     export_p_index, args.export_dgr, device)

    # ── Save model ────────────────────────────────────────────────────────
    if args.save_model:
        save_model(model, args.save_model)

    print("\n" + "=" * 70)
    print("  DONE")
    print("=" * 70)


if __name__ == '__main__':
    main()