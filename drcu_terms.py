#!/usr/bin/env python3
"""drcu_terms.py (12 Nov 2026, NEW): parse Dr.CU 2.0 logs into one TSV row each: the score terms as Dr.CU prints them
(wirelength, vias, short, space, total) plus the per-layer violation tables (wire-wire spacing / short counts / short
area per metal layer; via-via, via-wire, via-fixed spacing per via layer), wall time and threads.
  python drcu_terms.py LABEL=path.log [LABEL=path.log ...]   (a bare path uses the path as label)
Score identities checked: short = BigSumW short area (wire-wire + wire-fixed), space = BigSumW space + BigSumV."""
import re
import sys

NUM = r"[-+0-9.eE]+"


def parse(path):
    r = dict(path=path)
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError as e:
        r["error"] = str(e)
        return r
    strip = [re.sub(r"^\[\s*[0-9.]+\]\s?", "", l) for l in lines]
    sec = None
    for l in strip:
        if l.startswith("--- Wire-Wire Short/Spacing"):
            sec = "ww"; continue
        if l.startswith("--- Via-Via/Wire Short/Spacing"):
            sec = "vv"; continue
        if l.startswith("--- Estimated Scores"):
            sec = "sc"; continue
        m = re.search(r"# of threads\s*:\s*(\d+)", l)
        if m:
            r["threads"] = int(m.group(1))
        m = re.search(r"wall ([0-9.]+) s\s+maxrss (\d+) KB", l)
        if m:
            r["wall_s"] = float(m.group(1)); r["maxrss_gb"] = round(int(m.group(2)) / 2 ** 20, 1)
        t = [x.strip() for x in l.split("|")]
        if sec == "ww" and len(t) == 6 and re.fullmatch(r"Metal\d+", t[0]):
            k = t[0].replace("Metal", "M")
            r[k + "_ww_space"], r[k + "_ww_short_n"], r[k + "_wf_short_n"] = (float(x) for x in t[1:4])
            r[k + "_ww_short_area"], r[k + "_wf_short_area"] = float(t[4]), float(t[5])
        if sec == "vv" and len(t) == 6 and re.fullmatch(r"Via\d+", t[0]):
            k = t[0].replace("Via", "V")
            r[k + "_vv_same"], r[k + "_vv_top"], r[k + "_vw_bot"], r[k + "_vw_top"], r[k + "_vf"] = (float(x) for x in t[1:6])
        if sec == "sc":
            for key, name in (("wirelength", "wl"), ("# vias", "vias"), ("short", "short"), ("space", "space")):
                if len(t) == 5 and t[0] == key:
                    r[name] = float(t[1])
            m = re.match(r"total score = (" + NUM + ")", l)
            if m:
                r["total"] = float(m.group(1))
    if "total" in r:
        r["check_total"] = round(0.5 * r["wl"] + 2 * r["vias"] + 500 * r["short"] + 500 * r["space"])
    return r


def main(argv):
    rows = []
    for a in argv:
        lab, _, p = a.partition("=") if "=" in a else (a, "", a)
        d = parse(p)
        d["label"] = lab
        rows.append(d)
    keys = ["label", "total", "wl", "vias", "short", "space", "check_total", "threads", "wall_s", "maxrss_gb"]
    extra = sorted({k for d in rows for k in d if k not in keys and k != "path"})
    keys += extra + ["path"]
    print("\t".join(keys))
    for d in rows:
        print("\t".join(str(d.get(k, "NA")) for k in keys))


if __name__ == "__main__":
    main(sys.argv[1:])
