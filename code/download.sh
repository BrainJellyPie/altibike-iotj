#!/bin/bash
# usage: download.sh CACHE/raw   (public trip files; skips files that already exist)
D=$1; S=https://s3.amazonaws.com
get(){ [ -s "$D/$2" ] || { curl -sf --retry 4 --retry-delay 3 -o "$D/$2.part" "$1" && mv "$D/$2.part" "$D/$2" || echo "FAILED $1"; }; }
export -f get; export D S
{
echo "$S/tripdata/2014-citibike-tripdata.zip ny_2014.zip"
echo "$S/capitalbikeshare-data/2017-capitalbikeshare-tripdata.zip dc_2017.zip"
echo "$S/capitalbikeshare-data/202006-capitalbikeshare-tripdata.zip dcx_202006.zip"
echo "$S/baywheels-data/2017-fordgobike-tripdata.csv.zip bay_2017.zip"
for m in 201801 201802 201803 201804 201805 201806 201807 201808 201809 201810 201811 201812 201901 201902 201903 201904; do echo "$S/baywheels-data/$m-fordgobike-tripdata.csv.zip bay_$m.zip"; done
for m in 01 02 03 04 ; do echo "$S/hubway-data/2018$m-hubway-tripdata.zip bo_2018$m.zip"; done
for m in 05 06 07 08 09 10 11 12; do echo "$S/hubway-data/2018$m-bluebikes-tripdata.zip bo_2018$m.zip"; done
for y in 2016 2017 2018 2019; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do f=JC-$y$m-citibike; [ $y$m = 201708 ] && f=JC-201708%20citibike; echo "$S/tripdata/$f-tripdata.csv.zip jc_$y$m.zip"; done; done      # the name of August 2017 has a space
for q in 1 2 3 4; do echo "$S/divvy-tripdata/Divvy_Trips_2018_Q$q.zip chi_2018q$q.zip"; done
echo "$S/divvy-tripdata/Divvy_Trips_2017_Q3Q4.zip chi_2017b.zip"
for m in 04 05 06 07 08 09 10 11; do echo "$S/niceride-data/2018$m-niceride-tripdata.csv.zip msp_2018$m.zip"; echo "$S/niceride-data/2019$m-niceride-tripdata.csv.zip msp_2019$m.zip"; done
echo "$S/cogo-sys-data/201802-cogo-tripdata.zip cmh_201802.zip"
for m in 03 04 05 06 07 08 09 10 11 12; do echo "$S/cogo-sys-data/2018$m-cogo-tripdata.zip cmh_2018$m.zip"; done
for m in 01 02 03 04 05 06 07 08 09 10 11 12; do echo "$S/cogo-sys-data/2019$m-cogo-tripdata.zip cmh_2019$m.zip"; echo "$S/biketown-tripdata-public/2017_$m.csv pdx_2017$m.csv"; echo "$S/biketown-tripdata-public/2018_$m.csv pdx_2018$m.csv"; done
echo "https://huggingface.co/datasets/AntoineGiraud/bixi_opendata/resolve/main/rentals_2020.parquet mtl_2020.parquet"
echo "https://huggingface.co/datasets/AntoineGiraud/bixi_opendata/resolve/main/dim_station.parquet mtl_station.parquet"
echo "https://raw.githubusercontent.com/fraspass/gb-mep/master/data/santander_locs_2020.csv lon_station.csv"
echo "https://raw.githubusercontent.com/paupradel/ecobici_viz/master/data/estaciones/estaciones-de-ecobici.csv mex_station.csv"
echo "https://huggingface.co/datasets/juan-gallardo/trips_2021_to_2024_ecobici/resolve/e4beb03e6e9dc60b4b7b1586bae0efd5745378ed/trips_2021_to_2024_ecobici.parquet ../bue.parquet"
curl -s "https://s3-eu-west-1.amazonaws.com/cycling.data.tfl.gov.uk/?list-type=2&prefix=usage-stats/" | grep -o '<Key>[^<]*</Key>' | sed 's/<[^>]*>//g' | grep -E '2018-[0-9]+[A-Za-z]+201[89]\.csv' | while read k; do n=$(basename "$k" | grep -oE '^[0-9]+'); echo "https://s3-eu-west-1.amazonaws.com/cycling.data.tfl.gov.uk/$k lon_$n.csv"; done
} | sed 's/ 201/%20201/' > $D/list.txt
wc -l < $D/list.txt
xargs -P 5 -L 1 bash -c 'get "$0" "$1"' < $D/list.txt
bad=0; grep -q ' lon_[0-9]' $D/list.txt || { echo "MISSING list of the London files"; bad=1; }; while read -r u f; do [ -s "$D/$f" ] || { echo "MISSING $f   $u"; bad=1; }; done < $D/list.txt; [ $bad = 0 ] && echo "all trip files are in place"; exit $bad
