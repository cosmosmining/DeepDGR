#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Graph Construction -- Aligned with DGR's main_stochastic.py

CRITICAL FIX: Added reverse edges (grid -> candidate) so GNN can propagate
capacity/congestion information to candidate nodes.

Usage:
    python deepdgr_graph_from_dgr.py \
        --data_path /path/to/ispd18_test5_metal5.pt \
        --dgr_dir /path/to/Differentiable-Global-Router/ \
        --output ispd18_test5_metal5_graph.pt
"""

import os, sys, argparse, time
import numpy as np
import torch
from torch_geometric.data import HeteroData


def load_dgr_data(data_path, pattern_level=1, capacity=1.0,
                  pin_ratio=1.0, local_net_ratio=1.0,
                  via_layer=1.5, device='cpu'):
    """Load .pt and preprocess EXACTLY like main_stochastic.py lines 110-148."""
    import data as dgr_data
    import util as dgr_util

    results = torch.load(data_path, map_location='cpu')
    RouteNets = results['net']
    RoutingRegion = results['region']
    RoutingRegion3D = results['region3D']

    xmax, ymax = RoutingRegion.xmax, RoutingRegion.ymax
    num_layer = len(RoutingRegion3D.cap_mat_3D[0]) + len(RoutingRegion3D.cap_mat_3D[1])
    hor_first = RoutingRegion3D.hor_first
    num_hor_layer = len(RoutingRegion3D.cap_mat_3D[0])
    num_ver_layer = len(RoutingRegion3D.cap_mat_3D[1])
    via_layer_val = float(np.sqrt(num_layer)) * via_layer

    # Rebuild 2D capacity from 3D (same as main_stochastic.py line 125)
    RoutingRegion.cap_mat = [
        torch.stack(RoutingRegion3D.cap_mat_3D[0]).sum(0),
        torch.stack(RoutingRegion3D.cap_mat_3D[1]).sum(0)
    ]
    RoutingRegion.cap_mat = [c * capacity for c in RoutingRegion.cap_mat]

    # Swap edge_length (same as main_stochastic.py line 127)
    results['edge_length'] = [results['edge_length'][1], results['edge_length'][0]]

    class Args: pass
    args = Args()
    args.xmax, args.ymax = xmax, ymax
    args.net_num = len(RouteNets)
    args.num_layer, args.hor_first = num_layer, hor_first
    args.num_hor_layer, args.num_ver_layer = num_hor_layer, num_ver_layer
    args.via_layer, args.device = via_layer_val, device
    args.local_net_ratio, args.pin_ratio = local_net_ratio, pin_ratio
    args.use_ilp_metric, args.add_via = False, True
    args.pattern_level = pattern_level
    args.read_new_tree = False
    args.add_CZ = False
    args.use_gumble = True
    args.select_threshold = 1.0

    hor_edge_demand, ver_edge_demand, hor_pin_demand, ver_pin_demand = \
        dgr_util.get_pin_demand(RouteNets, args, results['layers'], results['edge_length'])
    hor_local_net_demand, ver_local_net_demand = dgr_util.get_local_net(RouteNets, args)

    # Subtract local net and pin demand from capacity (same as main_stochastic.py lines 133-138)
    RoutingRegion.cap_mat[0] -= hor_local_net_demand * local_net_ratio
    RoutingRegion.cap_mat[1] -= ver_local_net_demand * local_net_ratio
    RoutingRegion.cap_mat[0] -= torch.tensor(hor_edge_demand) * pin_ratio
    RoutingRegion.cap_mat[1] -= torch.tensor(ver_edge_demand) * pin_ratio

    m2_pitch = results['m2_pitch']
    min_ulsc = min(l['unit_length_short_cost'] for l in results['layers'])

    return {
        'RouteNets': RouteNets, 'RoutingRegion': RoutingRegion,
        'RoutingRegion3D': RoutingRegion3D, 'edge_length': results['edge_length'],
        'layers': results['layers'], 'xmax': xmax, 'ymax': ymax,
        'num_layer': num_layer, 'hor_first': hor_first,
        'num_hor_layer': num_hor_layer, 'num_ver_layer': num_ver_layer,
        'via_layer': via_layer_val, 'm2_pitch': m2_pitch,
        'min_unit_length_short_cost': min_ulsc,
        'hor_pin_demand': hor_pin_demand, 'ver_pin_demand': ver_pin_demand,
        'args': args,
    }


def generate_candidates(dgr_data_dict, pattern_level=1, device='cpu'):
    """Call the SAME candidate generation as main_stochastic.py."""
    import util as dgr_util
    import data as dgr_data

    RouteNets = dgr_data_dict['RouteNets']
    xmax, ymax = dgr_data_dict['xmax'], dgr_data_dict['ymax']
    edge_length = dgr_data_dict['edge_length']

    print(f"[Graph] Generating candidates (pattern_level={pattern_level})...")
    t0 = time.time()
    candidate_pool = dgr_util.get_initial_candidate_pool(
        RouteNets, xmax, ymax, device=device, edge_length=edge_length,
        pattern_level=pattern_level, max_z=10, z_step=3, c_step=3, max_c=20, max_c_out_ratio=5
    )
    print(f"  Candidate pool: {time.time()-t0:.1f}s")

    t0 = time.time()
    (p_index, p_index_full, p_index2pattern_index,
     hor_path, ver_path, wire_length_count, via_info,
     tree_p_index, tree_index_per_candidate,
     tree_p_index2pattern_index, tree_p_index_full) = \
        dgr_data.process_pool(candidate_pool, xmax, ymax, device=device)

    total_candidates = p_index[-1]
    num_subnets = len(p_index) - 1
    print(f"  process_pool: {time.time()-t0:.1f}s")
    print(f"  Candidates: {total_candidates:,} | Subnets: {num_subnets:,}")

    # --- DIAGNOSTIC: Subnet size distribution ---
    sizes = [p_index[s+1] - p_index[s] for s in range(num_subnets)]
    from collections import Counter
    size_counts = Counter(sizes)
    print(f"\n  === SUBNET SIZE DISTRIBUTION ===")
    for sz in sorted(size_counts.keys()):
        cnt = size_counts[sz]
        print(f"    {sz} candidates: {cnt:,} subnets ({100*cnt/num_subnets:.1f}%)")
    multi_cand = sum(cnt for sz, cnt in size_counts.items() if sz > 1)
    print(f"    Multi-candidate subnets: {multi_cand:,} ({100*multi_cand/num_subnets:.1f}%)")
    print(f"    Single-candidate subnets: {num_subnets - multi_cand:,} ({100*(num_subnets-multi_cand)/num_subnets:.1f}%)")

    return {
        'candidate_pool': candidate_pool,
        'p_index': p_index, 'p_index_full': p_index_full,
        'p_index2pattern_index': p_index2pattern_index,
        'hor_path': hor_path, 'ver_path': ver_path,
        'wire_length_count': wire_length_count, 'via_info': via_info,
        'tree_p_index': tree_p_index,
        'tree_index_per_candidate': tree_index_per_candidate,
        'total_candidates': total_candidates, 'num_subnets': num_subnets,
    }


def build_hetero_graph(dgr_data_dict, cand_dict):
    """
    Build PyG HeteroData where candidate_node[i] == DGR self.p[i].

    From Jan 27 meeting notes:
      Node types:
        - grid node: grid in the layout
        - candidate node: [wirelength, turning_point_number]
      Edge types:
        - grid <-> grid: [capacity]
        - candidate -> grid: path topology
        - candidate <-> candidate: same-subnet competition

    CRITICAL FIX: Also adds REVERSE edge (grid -> candidate) so that
    capacity information can flow from grid nodes to candidate nodes
    during GNN message passing.
    """
    xmax, ymax = dgr_data_dict['xmax'], dgr_data_dict['ymax']
    cap_mat = dgr_data_dict['RoutingRegion'].cap_mat
    p_index = cand_dict['p_index']
    hor_path, ver_path = cand_dict['hor_path'], cand_dict['ver_path']
    wire_length_count = cand_dict['wire_length_count']
    via_map, via_count = cand_dict['via_info']
    total_candidates, num_subnets = cand_dict['total_candidates'], cand_dict['num_subnets']

    num_grid = xmax * ymax
    print(f"\n[Graph] Building HeteroData: {xmax}x{ymax}={num_grid:,} grid, {total_candidates:,} cand")
    t0 = time.time()
    hetero = HeteroData()
    hor_cap, ver_cap = cap_mat[0].cpu(), cap_mat[1].cpu()

    # ================================================================
    # GRID NODE FEATURES: [norm_x, norm_y, avg_hor_cap, avg_ver_cap]
    # ================================================================
    xs = torch.arange(xmax, dtype=torch.float32).unsqueeze(1).expand(xmax, ymax).reshape(-1) / max(xmax-1, 1)
    ys = torch.arange(ymax, dtype=torch.float32).unsqueeze(0).expand(xmax, ymax).reshape(-1) / max(ymax-1, 1)

    # Average edge capacities to nodes (paper Eq 1: cap_e = track_e - beta*pin_density - local_net)
    avg_hcap = torch.zeros(xmax, ymax)
    if ymax > 1:
        avg_hcap[:, 1:-1] = (hor_cap[:, :-1] + hor_cap[:, 1:]) / 2
        avg_hcap[:, 0], avg_hcap[:, -1] = hor_cap[:, 0], hor_cap[:, -1]
    avg_vcap = torch.zeros(xmax, ymax)
    if xmax > 1:
        avg_vcap[1:-1, :] = (ver_cap[:-1, :] + ver_cap[1:, :]) / 2
        avg_vcap[0, :], avg_vcap[-1, :] = ver_cap[0, :], ver_cap[-1, :]
    cap_max = max(avg_hcap.abs().max().item(), avg_vcap.abs().max().item(), 1.0)
    hetero['grid'].x = torch.stack([xs, ys, avg_hcap.reshape(-1)/cap_max, avg_vcap.reshape(-1)/cap_max], dim=1)

    print(f"\n  === GRID NODE FEATURES (4 dims) ===")
    gx = hetero['grid'].x
    for i, name in enumerate(['norm_x', 'norm_y', 'norm_hor_cap', 'norm_ver_cap']):
        print(f"    {name}: min={gx[:,i].min():.4f}  max={gx[:,i].max():.4f}  "
              f"mean={gx[:,i].mean():.4f}  std={gx[:,i].std():.4f}")

    # ================================================================
    # CANDIDATE NODE FEATURES: [norm_wl, norm_via, subnet_size, is_unique]
    # Meeting notes spec: [wirelength, turning_point_number]
    # via_count = turning points (TP_i in paper Eq 5)
    # ================================================================
    wl = wire_length_count.float().cpu()
    vc = via_count.float().cpu()
    cand_x = torch.zeros(total_candidates, 4)
    cand_x[:, 0] = wl / max(wl.max().item(), 1.0)          # normalized wirelength
    cand_x[:, 1] = vc / max(vc.max().item(), 1.0)          # normalized turning points
    for s in range(num_subnets):
        start, end = p_index[s], p_index[s+1]
        size = end - start
        cand_x[start:end, 2] = size / 10.0                  # subnet size
        cand_x[start:end, 3] = 1.0 if size == 1 else 0.0   # is single candidate
    hetero['candidate'].x = cand_x

    print(f"\n  === CANDIDATE NODE FEATURES (4 dims) ===")
    cx = hetero['candidate'].x
    for i, name in enumerate(['norm_wl', 'norm_via(turning_pts)', 'subnet_size/10', 'is_unique']):
        print(f"    {name}: min={cx[:,i].min():.4f}  max={cx[:,i].max():.4f}  "
              f"mean={cx[:,i].mean():.4f}  std={cx[:,i].std():.4f}")

    # ================================================================
    # EDGE TYPE 1: grid <-> grid (undirected, with capacity features)
    # Meeting notes: "grid2grid edge [feature: capacity]"
    # ================================================================
    hi = torch.arange(xmax).unsqueeze(1).expand(xmax, ymax-1).reshape(-1)
    hj = torch.arange(ymax-1).unsqueeze(0).expand(xmax, ymax-1).reshape(-1)
    h_n1, h_n2 = (hi*ymax+hj).long(), (hi*ymax+hj+1).long()

    vi = torch.arange(xmax-1).unsqueeze(1).expand(xmax-1, ymax).reshape(-1)
    vj = torch.arange(ymax).unsqueeze(0).expand(xmax-1, ymax).reshape(-1)
    v_n1, v_n2 = (vi*ymax+vj).long(), ((vi+1)*ymax+vj).long()

    # Bidirectional
    g2g_src = torch.cat([h_n1, h_n2, v_n1, v_n2])
    g2g_dst = torch.cat([h_n2, h_n1, v_n2, v_n1])
    nh, nv = h_n1.shape[0], v_n1.shape[0]
    cap_attr = torch.cat([hor_cap.reshape(-1)]*2 + [ver_cap.reshape(-1)]*2)
    is_h = torch.cat([torch.ones(2*nh), torch.zeros(2*nv)])
    is_v = torch.cat([torch.zeros(2*nh), torch.ones(2*nv)])
    cap_max_e = max(cap_attr.abs().max().item(), 1.0)

    hetero['grid', 'connects', 'grid'].edge_index = torch.stack([g2g_src, g2g_dst])
    hetero['grid', 'connects', 'grid'].edge_attr = torch.stack([cap_attr/cap_max_e, is_h, is_v], dim=1)

    print(f"\n  === EDGE TYPE: grid--connects--grid ===")
    print(f"    Edges: {g2g_src.shape[0]:,} (bidirectional)")
    print(f"    edge_attr[cap]: min={cap_attr.min()/cap_max_e:.4f}  max={cap_attr.max()/cap_max_e:.4f}")

    # ================================================================
    # EDGE TYPE 2: candidate -> grid (path topology)
    # Meeting notes: "path edge (candidate2grid): represents what candidate path looks like"
    # ================================================================
    print(f"\n  Building candidate->grid edges from hor_path/ver_path...")
    hor_coo = hor_path.coalesce().cpu()
    h_idx = hor_coo.indices(); ef_h, c_h = h_idx[0], h_idx[1]
    i_h, j_h = ef_h // (ymax-1), ef_h % (ymax-1)
    g1_h, g2_h = i_h*ymax+j_h, i_h*ymax+j_h+1

    ver_coo = ver_path.coalesce().cpu()
    v_idx = ver_coo.indices(); ef_v, c_v = v_idx[0], v_idx[1]
    i_v, j_v = ef_v // ymax, ef_v % ymax
    g1_v, g2_v = i_v*ymax+j_v, (i_v+1)*ymax+j_v

    c2g_src = torch.cat([c_h, c_h, c_v, c_v]).long()
    c2g_dst = torch.cat([g1_h, g2_h, g1_v, g2_v]).long()
    # Deduplicate
    combined = c2g_src * num_grid + c2g_dst
    unique_combined = combined.unique()
    c2g_src_final = (unique_combined // num_grid).long()
    c2g_dst_final = (unique_combined % num_grid).long()

    hetero['candidate', 'passes_through', 'grid'].edge_index = torch.stack([c2g_src_final, c2g_dst_final])

    print(f"\n  === EDGE TYPE: candidate--passes_through--grid ===")
    print(f"    Edges: {c2g_src_final.shape[0]:,}")
    print(f"    Candidate indices: min={c2g_src_final.min()}, max={c2g_src_final.max()} (should be < {total_candidates})")
    print(f"    Grid indices:      min={c2g_dst_final.min()}, max={c2g_dst_final.max()} (should be < {num_grid})")

    # ================================================================
    # EDGE TYPE 3: grid -> candidate (REVERSE - capacity info to candidates)
    # THIS IS THE CRITICAL FIX: Without this, candidates never see grid capacity!
    # ================================================================
    hetero['grid', 'influences', 'candidate'].edge_index = torch.stack([c2g_dst_final, c2g_src_final])

    print(f"\n  === EDGE TYPE: grid--influences--candidate (REVERSE) ===")
    print(f"    Edges: {c2g_src_final.shape[0]:,} (same topology, reversed direction)")
    print(f"    This allows grid capacity info to flow to candidate nodes!")

    # ================================================================
    # EDGE TYPE 4: candidate <-> candidate (same-subnet competition)
    # Meeting notes: "candidate2candidate edge"
    # ================================================================
    c2c_pairs = []
    for s in range(num_subnets):
        start, end = p_index[s], p_index[s+1]
        size = end - start
        if size <= 1:
            continue
        idxs = torch.arange(start, end)
        a = idxs.unsqueeze(1).expand(size, size).reshape(-1)
        b = idxs.unsqueeze(0).expand(size, size).reshape(-1)
        mask = a != b
        c2c_pairs.append(torch.stack([a[mask], b[mask]]))
    c2c = torch.cat(c2c_pairs, dim=1).long() if c2c_pairs else torch.zeros(2, 0, dtype=torch.long)
    hetero['candidate', 'competes', 'candidate'].edge_index = c2c

    print(f"\n  === EDGE TYPE: candidate--competes--candidate ===")
    print(f"    Edges: {c2c.shape[1]:,} (bidirectional within each subnet)")

    # ================================================================
    # SUMMARY
    # ================================================================
    total_edges = sum(hetero[et].edge_index.shape[1] for et in hetero.edge_types)
    print(f"\n  === GRAPH SUMMARY ===")
    print(f"    Grid nodes:      {num_grid:,}  (features: 4)")
    print(f"    Candidate nodes: {total_candidates:,}  (features: 4)")
    print(f"    Total nodes:     {num_grid + total_candidates:,}")
    print(f"    Total edges:     {total_edges:,}")
    print(f"    Edge types:")
    for et in hetero.edge_types:
        n = hetero[et].edge_index.shape[1]
        has_attr = hasattr(hetero[et], 'edge_attr') and hetero[et].edge_attr is not None
        attr_str = f"  (attr: {hetero[et].edge_attr.shape[1]}d)" if has_attr else ""
        print(f"      {et[0]}--{et[1]}--{et[2]}: {n:,}{attr_str}")
    print(f"    Built in {time.time()-t0:.1f}s")

    # --- Verify edge index ranges ---
    for et in hetero.edge_types:
        ei = hetero[et].edge_index
        src_type, _, dst_type = et
        src_max = hetero[src_type].x.shape[0]
        dst_max = hetero[dst_type].x.shape[0]
        assert ei[0].max() < src_max, f"Edge {et}: src index {ei[0].max()} >= {src_max}"
        assert ei[1].max() < dst_max, f"Edge {et}: dst index {ei[1].max()} >= {dst_max}"
    print(f"    All edge indices validated OK")

    return hetero


def main():
    parser = argparse.ArgumentParser(description="DeepDGR Graph (aligned with DGR)")
    parser.add_argument('--data_path', type=str, required=True, help='.pt from data_process_CUGR2.py')
    parser.add_argument('--dgr_dir', type=str, required=True, help='DGR source directory')
    parser.add_argument('--output', type=str, default='deepdgr_graph.pt')
    parser.add_argument('--pattern_level', type=int, default=1)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    sys.path.insert(0, os.path.abspath(args.dgr_dir))
    print(f"[Graph] DGR dir: {args.dgr_dir}")
    print(f"[Graph] Data: {args.data_path}")
    print(f"[Graph] Output: {args.output}")

    dgr_data_dict = load_dgr_data(args.data_path, pattern_level=args.pattern_level, device=args.device)
    cand_dict = generate_candidates(dgr_data_dict, pattern_level=args.pattern_level, device=args.device)
    hetero = build_hetero_graph(dgr_data_dict, cand_dict)

    # Verify alignment
    assert hetero['candidate'].x.shape[0] == cand_dict['total_candidates']
    print(f"\n[Graph] Alignment verified: {cand_dict['total_candidates']:,} candidates")

    save_dict = {
        'graph': hetero,
        'p_index': cand_dict['p_index'], 'p_index_full': cand_dict['p_index_full'],
        'total_candidates': cand_dict['total_candidates'], 'num_subnets': cand_dict['num_subnets'],
        'xmax': dgr_data_dict['xmax'], 'ymax': dgr_data_dict['ymax'],
        'hor_path': cand_dict['hor_path'].cpu(), 'ver_path': cand_dict['ver_path'].cpu(),
        'wire_length_count': cand_dict['wire_length_count'].cpu(),
        'via_info': (cand_dict['via_info'][0].cpu(), cand_dict['via_info'][1].cpu()),
        'cap_mat': [c.cpu() for c in dgr_data_dict['RoutingRegion'].cap_mat],
        'hor_pin_demand': dgr_data_dict['hor_pin_demand'],
        'ver_pin_demand': dgr_data_dict['ver_pin_demand'],
        'm2_pitch': dgr_data_dict['m2_pitch'],
        'min_unit_length_short_cost': dgr_data_dict['min_unit_length_short_cost'],
        'edge_length': dgr_data_dict['edge_length'],
        'num_layer': dgr_data_dict['num_layer'], 'via_layer': dgr_data_dict['via_layer'],
    }
    torch.save(save_dict, args.output)
    print(f"\n[Graph] Saved to {args.output}")


if __name__ == '__main__':
    main()