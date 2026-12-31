#!/usr/bin/env python3
"""ispd1819_summary.py — tables of the ISPD'18/19 new-flow comparison (RESULTS/ISPD1819_NEWFLOW.md).

  python ispd1819_summary.py drcu_parse --log L --rc RC --json J     # Dr.CU 2.0 report -> json
  python ispd1819_summary.py summary [--root experiments/ispd1819]   # -> <root>/SUMMARY.md, <root>/summary.csv
                                                                     #    and RESULTS/ISPD1819_NEWFLOW_tables.md
Everything is read from the per-chip json files the jobs write; nothing is recomputed here.
"""
import argparse
import csv
import json
import os
import re
import sys

CHIPS = ["ispd18_test5_metal5", "ispd18_test8_metal5", "ispd18_test10_metal5",
         "ispd19_test7_metal5", "ispd19_test8_metal5", "ispd19_test9_metal5"]
SHORT = {c: c.replace("ispd", "").replace("_metal5", "").replace("test", "t") for c in CHIPS}   # 18_t5
# DGR (DAC'24) Table 2, CUGR2 / DGR: overflow, wirelength, vias (5 routing layers; CUGR2's own metrics)
DGR_T2 = {"ispd18_test5_metal5": ((9, 26748345, 878760), (7, 26569365, 868049)),
          "ispd18_test8_metal5": ((0, 62171869, 2182804), (0, 61697029, 2152936)),
          "ispd18_test10_metal5": ((1, 74439931, 2311291), (1, 74114344, 2283099)),
          "ispd19_test7_metal5": ((0, 105264205, 3830903), (0, 104697033, 3802312)),
          "ispd19_test8_metal5": ((14, 176164609, 6276063), (5, 173050359, 6189202)),
          "ispd19_test9_metal5": ((33, 262680776, 10438277), (33, 260689064, 10294296))}
# RESULTS/all6_beats_native_and_dgr.csv (CUGR2 logs; native and DGR at -wsa 500 -via_cost 20 -sort 1,
# all6 = all-6 GNN + FastDGR 600 it + per-chip CUGR2 knobs): (WL, vias, overflow)
OURS_CSV = {"ispd18_test5_metal5": ((26569635, 856342, 5), (26432520, 863898, 7), (26287785, 801320, 0)),
            "ispd18_test8_metal5": ((61307179, 2122848, 0), (61187719, 2138206, 0), (60495949, 1950548, 0)),
            "ispd18_test10_metal5": ((72767011, 2244966, 0), (72206925, 2258945, 1), (70194991, 2087150, 0)),
            "ispd19_test7_metal5": ((104651440, 3813121, 0), (104553115, 3826077, 0), (104010415, 3701024, 0)),
            "ispd19_test8_metal5": ((176905274, 6124546, 18), (176404419, 6154072, 19), (175640769, 6039143, 16)),
            "ispd19_test9_metal5": ((262160756, 10187117, 30), (261647831, 10243129, 37), (261336992, 9676653, 28))}
GR_ARMS = [("native", "arms/native.json", "native CUGR2 (stored guide)"),
           ("dgr", "arms/dgr.json", "DGR (S2 guide)"),
           ("dgr_rerun", "arms/dgr_rerun.json", "DGR rerun (BASELINE guide)"),
           ("gnn_dgr", "arms/gnn_dgr.json", "old GNN+DGR (CROSS64_3 s0 e2e guide)"),
           ("igr_w5", "newflow/igr_w5.json", "InstantGR, ISPD'24 weights"),
           ("igr_w500", "newflow/igr_w500.json", "InstantGR, overflow weight 500"),
           ("newflow", "newflow/final.json", "new flow (InstantGR + GR-DTLA)"),
           ("newflow_rrr", "newflow_rrr/final.json", "new flow + RRR (InstantGR + GR-DTLA + RRR + GR-DTLA)"),
           ("base_refined", "base_refined/final.json", "best CUGR2-family route + RRR + GR-DTLA (CUGR2 pin rule)")]
DR_ARMS = ["native", "dgr", "gnn_dgr", "instantgr", "newflow", "newflow_rrr", "base_refined"]
RRR_ARMS = [("newflow_rrr", "new flow + RRR"), ("base_refined", "best CUGR2-family + RRR")]
# DR-aware arms (slurm/ispd1819_rrr_dr.sh): dv0 = CUGR2 via demand only, dm10 / dm20 = + spare-capacity margin 0.1 / 0.2
for _set in ("dv0", "dm10", "dm20"):
    for _arm, _lab in (("newflow_dr", "new flow, DR-aware"), ("base_dr", "best CUGR2-family, DR-aware")):
        GR_ARMS.append((f"{_arm}_{_set}", f"{_arm}_{_set}/final.json", f"{_lab} ({_set})"))
        DR_ARMS.append(f"{_arm}_{_set}")
        RRR_ARMS.append((f"{_arm}_{_set}", f"{_lab} ({_set})"))
W_OF, W_VIA, W_WL = 500.0, 4.0, 0.5


def score(of, wl, v):
    return W_OF * of + W_VIA * v + W_WL * wl


def load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return None


def drcu_parse(log_path, rc, out, attempts=None):
    txt = open(log_path, errors="replace").read() if os.path.exists(log_path) else ""
    # finished = Dr.CU printed its score block (a segfault after "Finish multi-thread scheduling" is not finished)
    res = {"rc": rc, "finished": "total score" in txt, "crashed": "terminated by signal" in txt or rc == 139}
    m = re.findall(r"# of threads\s*:\s*(\d+)", txt)
    if m:
        res["threads"] = int(m[-1])
    if attempts is not None:
        res["attempts"] = attempts
    m = re.findall(r"wall ([\d.]+) s\s+maxrss (\d+) KB", txt)
    if m:
        res["wall_s"], res["maxrss_gb"] = float(m[-1][0]), round(int(m[-1][1]) / 2 ** 20, 2)
    i = txt.rfind("Estimated Scores")
    lines = []
    if i >= 0:
        for raw in txt[i:].splitlines()[1:80]:
            s = re.sub(r"^\[\s*[\d.]+\]\s*", "", raw).strip()
            if not s or set(s) <= set("-=+| "):
                continue
            lines.append(s)
    res["score_lines"] = lines
    parsed = {}
    for s in lines:
        nums = re.findall(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?", s)
        lab = re.sub(r"[^A-Za-z#\- ]", " ", s.split("|")[0].split(":")[0])
        lab = re.sub(r"\s+", " ", lab).strip().lower()
        if lab and nums:
            parsed[lab] = [float(n.replace(",", "")) for n in nums]
    res["parsed"] = parsed
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "score_lines"})[:2000])


def fmt(v, nd=0):
    if v is None:
        return "—"
    if isinstance(v, float) and nd:
        return f"{v:,.{nd}f}"
    return f"{int(round(v)):,}"


def summary(root, results_dir):
    out = []
    rows = []
    P = out.append
    P("# ISPD'18/19 new flow — generated tables\n")
    P("Generated by `ispd1819_summary.py summary` from the job outputs in `experiments/ispd1819/`. Metrics are "
      "CUGR2's own (GlobalRouter::printStatistics) recomputed on CUGR2's G-cell model: WL = wire length (metric) in "
      "M2 pitches, vias = total via count, OF = total wire overflow (wires only), #OFe = overflowed edges. "
      "Score = 500 OF + 4 vias + 0.5 WL (DGR / ICCAD'19 weights). opens = official ISPD'24 evaluator open nets "
      "(+ multi-pin nets missing from the route).\n")
    # A. published + quoted
    P("## A. Published bar (DGR DAC'24 Table 2) and our stored CUGR2 logs (quoted, not re-run)\n")
    P("| chip | DGR-paper CUGR2 OF/WL/vias | DGR-paper DGR OF/WL/vias | ours native (CSV) | ours DGR (CSV) | ours all6 GNN (CSV, knobs) |")
    P("|---|---|---|---|---|---|")
    for c in CHIPS:
        (a, b) = DGR_T2[c]
        n, d, g = OURS_CSV[c]
        P(f"| {SHORT[c]} | {a[0]} / {a[1]:,} / {a[2]:,} | {b[0]} / {b[1]:,} / {b[2]:,} | {n[2]} / {n[0]:,} / {n[1]:,} | "
          f"{d[2]} / {d[0]:,} / {d[1]:,} | {g[2]} / {g[0]:,} / {g[1]:,} |")
    P("")
    # B. validation of the metric code against CUGR2's own logs
    P("## B. Metric code vs CUGR2's own log, same guide (re-scored minus logged)\n")
    P("| chip | arm | CUGR2 log WL / vias / OF | re-scored WL / vias / OF | dWL | dvias (%) | dOF | pins not visited |")
    P("|---|---|---|---|---|---|---|---|")
    for c in CHIPS:
        prep = load(os.path.join(root, c, "model", "done.json")) or {}
        for arm in ("native", "dgr", "dgr_rerun", "gnn_dgr"):
            r = load(os.path.join(root, c, "arms", f"{arm}.json"))
            if not r:
                continue
            ref = None
            lp = os.path.join(root, c, "arms", f"{arm}.cugr2.log")
            if os.path.exists(lp):
                t = open(lp, errors="replace").read()
                f = [re.findall(p, t) for p in (r"wire length \(metric\):\s+(\d+)", r"total via count:\s+(\d+)",
                                               r"total wire overflow:\s+(-?\d+)")]
                if all(f):
                    ref = tuple(int(x[-1]) for x in f)
            if ref is None and arm == "native":
                n = OURS_CSV[c][0]
                ref = (n[0], n[1], n[2])
            if ref is None:
                continue
            dv = r["vias"] - ref[1]
            P(f"| {SHORT[c]} | {arm} | {ref[0]:,} / {ref[1]:,} / {ref[2]} | {r['wirelength']:,} / {r['vias']:,} / "
              f"{r['overflow']} | {r['wirelength'] - ref[0]:+,} | {dv:+,} ({100 * dv / max(ref[1], 1):+.3f}%) | "
              f"{r['overflow'] - ref[2]:+} | {r.get('pins_unvisited', '—')} |")
        if prep.get("fresh_native_wirelength") is not None:
            P(f"| {SHORT[c]} | native, fresh run (log) | {prep['fresh_native_wirelength']:,} / {prep['fresh_native_vias']:,} / "
              f"{prep['fresh_native_overflow']} | guide md5 {'==' if prep.get('fresh_native_guide_md5') == prep.get('stored_native_guide_md5') else '!='} stored | | | | |")
    P("")
    # C. GR-level comparison
    P("## C. GR level, every arm re-scored on the same CUGR2 model\n")
    P("score = as routed. *pin rule* = the same route with CUGR2's pin stacks restored (every pin's via stack reaches "
      "two layers above the pin layer, as CUGR2 builds and counts it; `ispd1819_rrr.py pinrule`): the apples-to-apples "
      "via count against CUGR2 / DGR routes, whose stored guides already contain those stacks.\n")
    P("| chip | arm | WL | vias | OF | #OFe | score | vs native | vs DGR | opens | vias, pin rule | score, pin rule | "
      "vs DGR, pin rule |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CHIPS:
        got, pr = {}, {}
        for arm, rel, _ in GR_ARMS:
            r = load(os.path.join(root, c, rel))
            if r:
                got[arm] = r
            q = load(os.path.join(root, c, rel[:-5] + ".pinrule.json"))
            if q:
                pr[arm] = q
        for arm, rel, label in GR_ARMS:
            r = got.get(arm)
            if not r:
                P(f"| {SHORT[c]} | {label} | — | — | — | — | — | | | pending/missing | | | |")
                continue
            s = r["score_dgr"]
            vn = f"{100 * (s / got['native']['score_dgr'] - 1):+.2f}%" if "native" in got else ""
            vd = f"{100 * (s / got['dgr']['score_dgr'] - 1):+.2f}%" if "dgr" in got else ""
            opens = r.get("open_nets", "?")
            if r.get("missing_multipin_nets"):
                opens = f"{opens} (+{r['missing_multipin_nets']} missing)"
            q = pr.get(arm)
            qv = f"{q['vias']:,}" if q else "—"
            qs = f"{q['score_dgr']:,.1f}" if q else "—"
            qd = f"{100 * (q['score_dgr'] / pr['dgr']['score_dgr'] - 1):+.2f}%" if q and "dgr" in pr else ""
            P(f"| {SHORT[c]} | {label} | {r['wirelength']:,} | {r['vias']:,} | {r['overflow']} | {r['overflow_edges']} | "
              f"{s:,.1f} | {vn} | {vd} | {opens} | {qv} | {qs} | {qd} |")
            rows.append(dict(chip=c, level="GR", arm=arm, wirelength=r["wirelength"], vias=r["vias"],
                             overflow=r["overflow"], overflow_edges=r["overflow_edges"], score=s, opens=r.get("open_nets"),
                             missing_multipin=r.get("missing_multipin_nets"),
                             vias_pinrule=q["vias"] if q else None, score_pinrule=q["score_dgr"] if q else None))
        a, b = DGR_T2[c]
        P(f"| {SHORT[c]} | *DGR paper: CUGR2* | {a[1]:,} | {a[2]:,} | {a[0]} | | {score(a[0], a[1], a[2]):,.1f} | | | "
          f"| | | |")
        P(f"| {SHORT[c]} | *DGR paper: DGR* | {b[1]:,} | {b[2]:,} | {b[0]} | | {score(b[0], b[1], b[2]):,.1f} | | | "
          f"| | | |")
    P("")
    # F. RRR stage
    P("## F. RRR stage (ispd1819_rrr.py) and the GR-DTLA rounds after it; every step kept only if the score drops\n")
    P("| chip | arm | base | step | score | OF | #OFe | WL | vias | kept | notes |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CHIPS:
        for arm, label in RRR_ARMS:
            d = os.path.join(root, c, arm)
            b = load(os.path.join(d, "base.json")) or {}
            ch = load(os.path.join(d, "choice.json")) or {}
            if not b:
                P(f"| {SHORT[c]} | {label} | | | | | | | | | pending |")
                continue
            bad = lambda q: q.get("open_nets", 1) + q.get("missing_multipin_nets", 1)
            cur = None
            for k in range(0, 10):
                r = load(os.path.join(d, f"s{k}.json"))
                if not r:
                    continue
                note, kept = "", ""
                # the job's own rule (slurm/ispd1819_rrr.sh `better`): kept iff no more opens and a lower score
                ok = cur is None or (bad(r) <= bad(cur) and r["score_dgr"] < cur["score_dgr"])
                if ok:
                    cur = r
                if k == 0:
                    note = f"pin rule {b.get('pin_rule')}"
                    kept = "base"
                elif k == 1:
                    x = load(os.path.join(d, "s1.rrr.json")) or {}
                    ng = x.get("negotiation") or {}
                    po = x.get("polish") or {}
                    note = (f"RRR: {len(ng.get('iterations', []))} negotiation it (best {ng.get('best_iteration', '—')}), "
                            f"exact pass {po.get('accepted', 0)}/{po.get('tried', 0)} nets, {x.get('runtime_s', '?')} s")
                else:
                    o = load(os.path.join(d, f"s{k}.opt.json")) or {}
                    note = f"GR-DTLA: {o.get('runs_moved', '')} runs moved, {o.get('total_s', '')} s"
                if k:
                    kept = "yes" if ok else "no"
                if ch.get("final_step") == f"s{k}":
                    kept += " (final)"
                P(f"| {SHORT[c]} | {label} | {os.path.basename(b.get('base', ''))} | s{k} | {r['score_dgr']:,.1f} | "
                  f"{r['overflow']} | {r['overflow_edges']} | {r['wirelength']:,} | {r['vias']:,} | {kept} | {note} |")
    P("")
    # D. new-flow rounds
    P("## D. New flow: InstantGR base and GR-DTLA rounds (kept only if the score improves)\n")
    P("| chip | base | round | score | OF | vias | moved runs | nets optimized | opt s | kept |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for c in CHIPS:
        n = os.path.join(root, c, "newflow")
        ch = load(os.path.join(n, "choice.json")) or {}
        r0 = load(os.path.join(n, "r0.json"))
        if r0:
            P(f"| {SHORT[c]} | {ch.get('base', '?')} | 0 | {r0['score_dgr']:,.1f} | {r0['overflow']} | {r0['vias']:,} | | | | base |")
        for k in range(1, 10):
            r = load(os.path.join(n, f"r{k}.json"))
            o = load(os.path.join(n, f"r{k}.opt.json")) or {}
            if not r:
                break
            kept = "yes" if os.path.exists(os.path.join(n, f"r{k}.route")) else "no"
            P(f"| {SHORT[c]} | | {k} | {r['score_dgr']:,.1f} | {r['overflow']} | {r['vias']:,} | {o.get('runs_moved', '')} | "
              f"{o.get('tried', 0) - o.get('frozen', 0)} | {o.get('total_s', o.get('opt_s', ''))} | {kept} |")
    P("")
    # E. Dr.CU
    P("## E. Detailed routing: Dr.CU 2.0's own report (no Innovus)\n")
    labels = []
    dr = {}
    for c in CHIPS:
        for arm in DR_ARMS:
            r = load(os.path.join(root, c, "drcu", f"{arm}.json"))
            if r:
                dr[(c, arm)] = r
                for lab in r.get("parsed", {}):
                    if lab not in labels:
                        labels.append(lab)
    if not dr:
        P("_No Dr.CU run has finished yet._\n")
    else:
        labels = [l for l in labels if l in ("wirelength", "# vias", "short", "space", "min area", "total score e")] + \
                 [l for l in labels if l not in ("wirelength", "# vias", "short", "space", "min area", "total score e",
                                                 "mem", "wall s maxrss kb")]
        P("Dr.CU's own estimate (metric / weight / weighted score); a run without the score block crashed "
          "(exit 139 = segfault inside Dr.CU).\n")
        P("| chip | arm | status | threads | wall s | " + " | ".join(labels) + " |")
        P("|---|---|---|---|---|" + "---|" * len(labels))
        for c in CHIPS:
            for arm in DR_ARMS:
                r = dr.get((c, arm))
                if not r:
                    P(f"| {SHORT[c]} | {arm} | pending | | | " + " | ".join("" for _ in labels) + " |")
                    continue
                fin = r.get("finished") and r.get("score_lines") and any("total score" in s for s in r["score_lines"])
                status = "finished" if fin else f"crashed (exit {r.get('rc')})"
                if r.get("attempts"):
                    status += f", {r['attempts']} attempt(s)"
                vals = []
                for lab in labels:
                    v = r.get("parsed", {}).get(lab) if fin else None
                    vals.append(" / ".join(fmt(x) for x in v[:3]) if v else "")
                P(f"| {SHORT[c]} | {arm} | {status} | {r.get('threads', '')} | {fmt(r.get('wall_s'))} | " +
                  " | ".join(vals) + " |")
                rows.append(dict(chip=c, level="DR", arm=arm, rc=r.get("rc"), wall_s=r.get("wall_s"),
                                 **{f"dr:{k}": " / ".join(str(x) for x in v) for k, v in r.get("parsed", {}).items()}))
        P("")
        P("Raw Dr.CU score blocks: `experiments/ispd1819/<chip>/drcu/<arm>.json` (`score_lines`).\n")
    md = "\n".join(out) + "\n"
    for p in (os.path.join(root, "SUMMARY.md"), os.path.join(results_dir, "ISPD1819_NEWFLOW_tables.md")):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(md)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(root, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["drcu_parse", "summary"])
    ap.add_argument("--log")
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--attempts", type=int)
    ap.add_argument("--json")
    ap.add_argument("--root", default="experiments/ispd1819")
    ap.add_argument("--results_dir", default="RESULTS")
    a = ap.parse_args()
    if a.cmd == "drcu_parse":
        drcu_parse(a.log, a.rc, a.json, a.attempts)
    else:
        summary(a.root, a.results_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
