#!/bin/bash
# From the public files to the tables and figures.   usage: bash run_all.sh [step ...]
# steps in order: data main extra ebike baselines followup tables figures   (default: all of them)
set -e
R=$(cd "$(dirname "$0")" && pwd); C=$R/cache; DEV="sf eb bos dc jc nyc"; TEST="chi msp pdx cmh sj lon mtl mex bue"; ALL="$DEV $TEST"; BUSY="sf bos dc nyc chi lon mtl mex bue"
export PYTHONPATH=$R/code:$R/figures; mkdir -p "$C/raw" "$R"/{results_main,results_extra,results_rel,results_ebike,out,tables_out,figures_out}; cd "$R/code"

data() {        # public files -> cache/city_<key>.npz and cache/wind_<key>.npz
    bash download.sh "$C/raw"; python download_extra.py "$C"; python data.py "$C"; python weather.py "$C" 35 4 wind
}
main() {        # terrain and wind of every region, comparison methods without training, parts removed
    bash run_all_main.sh "$C" "$R/results_main" $ALL
}
extra() {       # fewer trips, fewer docks, coarser clock; two halves of a log
    bash run_all_extra.sh "$C" "$R/results_extra" $ALL; for k in $ALL; do python reliability.py "$C" "$R/results_main" "$R/results_rel" $k; done
}
ebike() {       # classic and electric bikes
    for k in sf dc bos; do python ebike.py "$C" "$R/results_ebike" $k; done
    for k in sf dc bos chi; do python ebike_gain.py "$C" "$R/results_ebike" $k; python ebike_wind.py "$C" "$R/results_ebike" $k; done
}
baselines() {   # learned comparison methods, map of station correlations, intervals, shifted hours, summary
    python baselines_learned.py "$C" "$R/results_main" "$R/out/learned_terrain.jsonl" terrain 1; python baselines_learned.py "$C" "$R/results_main" "$R/out/learned_wind.jsonl" wind 2
    python localize.py "$C" "$R/results_main" "$R/out/localize.json" 1500 chi bos dc nyc lon mtl; python bootstrap.py "$R"; python placebo.py "$R"; python analyze.py "$R"
}
followup() {    # further checks; law.py needs response.py, plane.py needs law.py, deshrunk.py and short.py need out/summary.json
    cd "$R/exp"; for s in spread response law plane combos weights sameinput scales timescale recurring calibration lead_learned; do python $s.py; done
    for m in LightGBM TSMixer BiGRU; do python learned15.py $m; done
    for k in $ALL; do python matched.py $k; python crossfit.py $k; python deshrunk.py $k; python live.py $k; python regional.py $k; done
    for k in $BUSY; do python short.py $k; done; for k in sf dc bos chi; do python ebike_share.py $k; done
    python hrrr.py 2018 1 chi bos sf msp eb sj jc pdx cmh; python hrrr.py 2017 1 dc; for k in chi bos sf eb sj jc msp pdx cmh; do python hrrr_value.py $k 2018; done; python hrrr_value.py dc 2017
    python text_numbers.py; cd "$R/code"
}
tables() { python "$R/tables/make_tables.py" "$R" "$R/tables_out"; }
figures() {     # fonts: see README.md
    cd "$R/figures"; python fig_method.py "$R/figures_out"; python fig_tilt.py "$R" "$R/figures_out" "$R/out"; for f in ebike terrain wind map compare limits; do python fig_$f.py "$R" "$R/figures_out"; done; cd "$R/code"
}

for s in ${@:-data main extra ebike baselines followup tables figures}; do echo "== $s"; $s; done
