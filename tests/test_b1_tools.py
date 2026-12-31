"""Tools of the B1 detailed-routing flow on synthetic inputs:
route2guide_patch.py (the widened Dr.CU guide: hot-neighbour, via-support and pin-support boxes, per-net area cap;
the synthetic model and expected counts follow the unit test written with the tool) and the two Dr.CU 2.0 log
parsers, drcu_terms.py and ispd1819_summary.drcu_parse, on a synthetic log in Dr.CU's print format."""
import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

import numpy as np  # noqa: E402


def _model():
    X = Y = 5
    cap = np.zeros((4, X, Y), dtype=float)
    cap[1, :, 0:3] = 2.0          # Metal2 (vertical): net n1 uses half of it, so it is not hot
    cap[2, 1:4, 2] = 1.0          # Metal3 (horizontal): n0's demand / capacity is exactly 1
    return {"X": X, "Y": Y, "L": 4, "gx": [0, 10, 20, 30, 40, 50], "gy": [0, 10, 20, 30, 40, 50],
            "px": np.array([0, 10, 20, 30, 40]), "py": np.array([0, 10, 20, 30, 40]),
            "names": ["Metal1", "Metal2", "Metal3", "Metal4"], "dirs": [0, 1, 0, 1], "cap": cap,
            "ex": np.array([10, 10, 10, 10]), "ey": np.array([10, 10, 10, 10]), "minlen": [0.0] * 4,
            "nets": [(0, "n0", 2, [(1, 2, 1, 2)]), (1, "n1", 1, [(0, 0, 1, 1)])]}


def _inputs(d, patch, M):
    route = os.path.join(d, "input.route")
    with open(route, "w") as fh:
        fh.write("n0\n(\n1 2 2 3 2 2\n3 2 1 3 2 2\n)\nn1\n(\n0 0 1 0 2 1\n)\n")
    base = os.path.join(d, "base.guide")
    with open(base, "w") as fh:
        fh.write("n0\n(\n10 20 40 30 Metal3\n)\nn1\n(\n0 0 10 30 Metal2\n)\n")
    return route, patch.parse_guide(base, M["gx"], M["gy"], M["names"])


def test_guide_patch_counts_and_round_trip():
    import route2guide_patch as patch
    base_mod = patch._load_base(patch.DEFAULT_BASE_SCRIPT)
    M = _model()
    with C.workdir() as d:
        route, g0 = _inputs(d, patch, M)
        kw = dict(base_module=base_mod, max_added_area=-1)
        _, hot = patch.patch_guides(M, route, g0, neighbor_threshold=0.9, stack_padding=0, demand_neighbors=True,
                                    via_layers=False, pin_layers=False, **kw)
        assert hot["per_net"]["n0"]["inserted"]["hot_neighbors"] == 8 and hot["per_net"]["n1"]["added_area"] == 0
        _, via = patch.patch_guides(M, route, g0, neighbor_threshold=2.0, stack_padding=1, demand_neighbors=False,
                                    via_layers=True, pin_layers=False, **kw)
        assert via["per_net"]["n0"]["inserted"]["via_support"] == 2
        _, pins = patch.patch_guides(M, route, g0, neighbor_threshold=2.0, stack_padding=1, demand_neighbors=False,
                                     via_layers=False, pin_layers=True, **kw)
        assert pins["per_net"]["n0"]["inserted"]["pin_support"] == 2
        assert pins["per_net"]["n1"]["inserted"]["pin_support"] == 2
        allg, full = patch.patch_guides(M, route, g0, neighbor_threshold=0.9, stack_padding=1, demand_neighbors=True,
                                        via_layers=True, pin_layers=True, **kw)
        assert (full["per_net"]["n0"]["added_area"], full["per_net"]["n1"]["added_area"], full["added_area"]) == (12, 2, 14)
        out = os.path.join(d, "patched.guide")
        patch.write_guide(out, allg, M["gx"], M["gy"], M["names"])
        parsed = patch.parse_guide(out, M["gx"], M["gy"], M["names"])
        assert list(parsed) == ["n0", "n1"] and sum(len(v) for v in parsed.values()) == 16   # 2 base + 14 added


def test_guide_patch_area_cap_per_net():
    import route2guide_patch as patch
    base_mod = patch._load_base(patch.DEFAULT_BASE_SCRIPT)
    M = _model()
    with C.workdir() as d:
        route, g0 = _inputs(d, patch, M)
        _, r = patch.patch_guides(M, route, g0, neighbor_threshold=0.9, stack_padding=1, demand_neighbors=True,
                                  via_layers=True, pin_layers=True, max_added_area=3, base_module=base_mod)
        n0 = r["per_net"]["n0"]
        assert n0["added_area"] == 3 and n0["inserted"]["pin_support"] == 2 and n0["inserted"]["via_support"] == 1
        assert r["per_net"]["n1"]["added_area"] == 2


# A synthetic log in Dr.CU 2.0's print format (numbers made up, consistent with its score identities:
# total = 0.5 WL + 2 vias + 500 short + 500 space; short = BigSumW short area; space = BigSumW space + BigSumV).
_LOG = """[   0.001] # of threads      : 6
[  10.000] --- Wire-Wire Short/Spacing Vios Vios ---
[  10.000] usage      | # space    |        # short          |       short area
[  10.000] layer      | wire-wire  | wire-wire  | wire-fixed | wire-wire  | wire-fixed
[  10.000] Metal3     | 0          | 0          | 4          | 0          | 2
[  10.000] Metal4     | 1          | 1          | 2          | 0.5        | 1
[  10.000] SumW       | 1          | 1          | 6          | 0.5        | 3
[  10.000] BigSumW    | 1          | 7                       | 3.5
[  10.000] --- Via-Via/Wire Short/Spacing Vios ---
[  10.000] layer      |      via-via            |      via-wire           | via-fixed
[  10.000]            | same       | top        | bot        | top        |
[  10.000] SumV       | 0          | 0          | 0          | 0          | 0
[  10.000] BigSumV    | 0                       | 0                       | 0
[  10.000] --- Estimated Scores ---
[  10.000] item       | metric     | weight     | score      | %
[  10.000] wirelength | 1000       | 0.5        | 500        | 0.1
[  10.000] # vias     | 200        | 2          | 400        | 0.1
[  10.000] short      | 3.5        | 500        | 1750       | 0.6
[  10.000] space      | 1          | 500        | 500        | 0.2
[  10.000] total score = 3150
[  10.000] ----------------------------------------------------------------
wall 12.5 s  maxrss 1048576 KB
"""


def test_drcu_log_parsers():
    import drcu_terms
    import ispd1819_summary
    with C.workdir() as d:
        log = os.path.join(d, "drcu.log")
        with open(log, "w") as fh:
            fh.write(_LOG)
        r = drcu_terms.parse(log)
        assert (r["total"], r["wl"], r["vias"], r["short"], r["space"]) == (3150, 1000, 200, 3.5, 1)
        assert r["check_total"] == 3150 and r["threads"] == 6 and r["wall_s"] == 12.5
        assert r["M4_ww_short_area"] == 0.5 and r["M3_wf_short_n"] == 4
        js = os.path.join(d, "drcu.json")
        with contextlib.redirect_stdout(io.StringIO()):
            ispd1819_summary.drcu_parse(log, 0, js, attempts=1)
        s = json.load(open(js))
        assert s["finished"] and not s["crashed"] and s["threads"] == 6
        assert s["parsed"]["short"][0] == 3.5 and s["parsed"]["space"][0] == 1 and s["parsed"]["total score"] == [3150]
