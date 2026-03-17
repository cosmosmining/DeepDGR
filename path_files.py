#!/usr/bin/env python3
"""
Run this on your server:
    cd /home/chiungct/Differentiable-Global-Router
    python3 patch_files.py

It patches deepdgr_e2e.py and deepdgr_gnn_aligned.py in-place.
"""

import re

# ============================================================
# PATCH 1: deepdgr_e2e.py
# Replace the broken GNN class with the correct one that
# exactly matches deepdgr_gnn_aligned.py architecture.
# ============================================================

CORRECT_GNN_CLASS = '''class DeepDGR_GNN(nn.Module):
    """
    Exact same architecture as deepdgr_gnn_aligned.py.
    grid_lin and cand_lin are plain Linear (not Sequential).
    head is 5 layers ending with Linear(hidden, 1).
    """
    def __init__(self, grid_in=4, cand_in=4, hidden=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.grid_lin = Linear(grid_in, hidden)
        self.cand_lin = Linear(cand_in, hidden)
        self.convs = nn.ModuleList()
        self.norms_grid = nn.ModuleList()
        self.norms_cand = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(HeteroConv({
                ('grid',      'connects',      'grid'):      SAGEConv((hidden, hidden), hidden),
                ('candidate', 'passes_through','grid'):      SAGEConv((hidden, hidden), hidden),
                ('grid',      'influences',    'candidate'): SAGEConv((hidden, hidden), hidden),
                ('candidate', 'competes',      'candidate'): SAGEConv((hidden, hidden), hidden),
            }, aggr='sum'))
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
        return self.head(x_dict['candidate']).squeeze(-1)
'''

CORRECT_LOAD_GNN = '''    if args.load_gnn and os.path.exists(args.load_gnn):
        ckpt = torch.load(args.load_gnn, map_location=device)
        if 'gnn_state_dict' in ckpt:
            state_dict = ckpt['gnn_state_dict']
        elif 'model_state_dict' in ckpt:
            state_dict = ckpt['model_state_dict']
        else:
            raise KeyError(f"Checkpoint has no known key. Keys: {list(ckpt.keys())}")
        gnn.load_state_dict(state_dict)
        print(f"[E2E] Loaded GNN weights from {args.load_gnn}")
'''

CORRECT_ARGPARSE_GNN = '''    # GNN - defaults match deepdgr_gnn_aligned.py architecture
    p.add_argument('--gnn_hidden',  type=int,   default=64)
    p.add_argument('--gnn_layers',  type=int,   default=3)
'''

print("=== Patching deepdgr_e2e.py ===")
with open('deepdgr_e2e.py', 'r', errors='replace') as f:
    src = f.read()

# Find and replace the GNN class (from 'class DeepDGR_GNN' to end of forward)
gnn_pattern = re.compile(
    r'class DeepDGR_GNN\(nn\.Module\):.*?'
    r'return self\.head\(x_dict\[.candidate.\]\)\.squeeze\(-1\).*?\n',
    re.DOTALL
)
if gnn_pattern.search(src):
    src = gnn_pattern.sub(CORRECT_GNN_CLASS + '\n', src, count=1)
    print("  [OK] GNN class replaced")
else:
    print("  [WARN] Could not find GNN class pattern - manual check needed")

# Fix load_gnn block
load_pattern = re.compile(
    r'    if args\.load_gnn and os\.path\.exists\(args\.load_gnn\):.*?'
    r'print\(f"\[E2E\] Loaded GNN weights from \{args\.load_gnn\}"\)\n',
    re.DOTALL
)
if load_pattern.search(src):
    src = load_pattern.sub(CORRECT_LOAD_GNN, src, count=1)
    print("  [OK] load_gnn block fixed")
else:
    print("  [WARN] Could not find load_gnn block - manual check needed")

# Fix argparse defaults
src = re.sub(
    r"p\.add_argument\('--gnn_hidden'.*?default=\d+\)",
    "p.add_argument('--gnn_hidden',  type=int,   default=64)",
    src
)
src = re.sub(
    r"p\.add_argument\('--gnn_layers'.*?default=\d+\)",
    "p.add_argument('--gnn_layers',  type=int,   default=3)",
    src
)
print("  [OK] argparse defaults fixed (hidden=64, layers=3)")

with open('deepdgr_e2e.py', 'w') as f:
    f.write(src)
print("  Saved deepdgr_e2e.py")

# ============================================================
# PATCH 2: deepdgr_gnn_aligned.py
# Fix unicode corruption (replace all non-ASCII bytes with '#')
# ============================================================
print("\n=== Patching deepdgr_gnn_aligned.py ===")
with open('deepdgr_gnn_aligned.py', 'rb') as f:
    raw = f.read()

# Replace any non-ASCII bytes with '#'
fixed = bytearray()
replacements = 0
for b in raw:
    if b > 127:
        fixed.append(ord('#'))
        replacements += 1
    else:
        fixed.append(b)

with open('deepdgr_gnn_aligned.py', 'wb') as f:
    f.write(bytes(fixed))
print(f"  [OK] Replaced {replacements} non-ASCII bytes with '#'")
print("  Saved deepdgr_gnn_aligned.py")

# ============================================================
# VERIFY
# ============================================================
print("\n=== Verification ===")
import ast

for fname in ['deepdgr_e2e.py', 'deepdgr_gnn_aligned.py']:
    try:
        with open(fname, 'r') as f:
            src = f.read()
        ast.parse(src)
        print(f"  [OK] {fname} - parses cleanly")
    except SyntaxError as e:
        print(f"  [FAIL] {fname} - SyntaxError: {e}")

# Check e2e GNN architecture
with open('deepdgr_e2e.py', 'r') as f:
    e2e = f.read()
if 'self.grid_lin = Linear(grid_in, hidden)' in e2e:
    print("  [OK] deepdgr_e2e.py - grid_lin is plain Linear (correct)")
else:
    print("  [FAIL] deepdgr_e2e.py - grid_lin is NOT plain Linear!")
if "Linear(hidden, 1)" in e2e and "hidden // 2" not in e2e.split("class DeepDGR_GNN")[1].split("class ")[0]:
    print("  [OK] deepdgr_e2e.py - head ends with Linear(hidden,1) (correct)")
else:
    print("  [FAIL] deepdgr_e2e.py - head has hidden//2 (wrong)!")

print("\nDone. Now run: python3 run_all_e2e.py")
