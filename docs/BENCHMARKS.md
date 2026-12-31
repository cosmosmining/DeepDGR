# Benchmarks: where to get them and where to put them

All reported results use the six ISPD 2018 and ISPD 2019 global-routing benchmarks in their 5-metal-layer
("metal5") versions. They are not redistributed here (contest terms); download them from the contest pages.

```
ispd18_test5_metal5   ispd18_test8_metal5   ispd18_test10_metal5
ispd19_test7_metal5   ispd19_test8_metal5   ispd19_test9_metal5
```

`scripts/smoke.sh` uses `ispd18_test1` (the smallest ISPD 2018 design) by default; any design in the same layout works.

## Where to get them

- ISPD 2018 initial detailed routing contest: http://www.ispd.cc/contests/18/ (LEF/DEF)
- ISPD 2019 initial detailed routing contest: http://www.ispd.cc/contests/19/ (LEF/DEF)

The CUGR2 repository (`github.com/wadmes/cu-gr-2`) documents the `.input.lef` / `.input.def` naming it reads.

## Where to put them

`BENCH_DIR` (default `cu-gr-2/benchmark/test`; use an absolute path when you set it) holds one folder per design:

```
$BENCH_DIR/
├── ispd18_test5_metal5/
│   ├── ispd18_test5_metal5.input.lef
│   └── ispd18_test5_metal5.input.def
├── ispd18_test8_metal5/ ...
└── ispd19_test9_metal5/ ...
```

`tune_cugr2.find_input()` (used by every routing script of the warm-start study) looks in `$BENCH_DIR` first, then in
`cu-gr-2/benchmark/test/<bench>/`, `cu-gr-2/benchmark/<bench>/` and `cu-gr-2/benchmark/`. The ISPD 2018/2019 new flow
also reads CUGR2's own guide of each design, `$BENCH_DIR/<bench>/<bench>.cugr2_baseline.guide` (a native CUGR2 run at
the base point `-wsa 500 -via_cost 20 -sort 1`, see `docs/REPRODUCE.md`, section H).

## Preprocessing to `.pt` (one-time per design)

`data_process_CUGR2.py <cugr2_dir> <benchmark_parent_dir>` runs CUGR2 on **every sub-folder** of the second
argument inside `<cugr2_dir>/run`, parses the files the fork dumps there (`layout.txt`, `capacity3D.txt`, `tree.txt`,
`edge_length.txt`) and saves `<cugr2_dir>/run/<bench>.pt` (nets, capacities, Steiner trees, layer data). Both
arguments must be absolute paths (the script changes directory before it uses them):

```bash
python3 data_process_CUGR2.py "$PWD/cu-gr-2" "$PWD/cu-gr-2/benchmark/test"      # all designs in that folder
```

To process one design only, give a folder that contains only that design (as `scripts/smoke.sh` does with symlinks).
The scripts look for `<bench>.pt` in the repo root or in `cu-gr-2/run/`.

## ISPD 2024 (optional)

`ispd24_adapter.py` converts ISPD 2024 `.cap` / `.net` contest files to the same internal format (no LEF/DEF needed):

```bash
python3 ispd24_adapter.py --cap <design>.cap --net <design>.net --out <design>.pt
python3 test_ispd24_adapter.py     # self-test of the adapter
```
