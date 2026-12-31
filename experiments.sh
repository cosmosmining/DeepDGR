#!/bin/bash
# Modified in the DeepDGR project (2026), changed from the NVlabs original: runs all six benchmarks;
# the three paths come from DEEPDGR_ROOT / BENCH_DIR / CUGR2_DIR instead of fixed absolute paths.
data_list=("ispd18_test5_metal5" "ispd18_test8_metal5" "ispd18_test10_metal5" "ispd19_test7_metal5" "ispd19_test8_metal5" "ispd19_test9_metal5")
#data_list=("ispd18_test5_metal5")
this_path="${DEEPDGR_ROOT:?set DEEPDGR_ROOT to this repo}" # DGR path
benchmark_path="${BENCH_DIR:?set BENCH_DIR to the benchmark folder}"
cugr2="${CUGR2_DIR:?set CUGR2_DIR to the built cu-gr-2 checkout}"
# python data_process_CUGR2.py $cugr2 $benchmark_path # first generate data for DGR
for data in "${data_list[@]}"
do
    # run the whole framework
    echo ""
    echo "Now Run data: $data"
    # echo "Now Run CUGR2 baseline"
    # ./CUGR2.sh $data $benchmark_path $cugr2 $this_path
    cd $this_path
    echo "Now run DGR"
    ./DGR.sh $data $benchmark_path $cugr2 $this_path
done
