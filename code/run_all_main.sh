#!/bin/bash
# usage: run_all_main.sh CACHE OUTDIR key...   two regions at a time
C=$1; O=$2; shift 2; mkdir -p $O; export C O
printf '%s\n' "$@" | xargs -P 2 -I{} bash -c '[ -s $O/main_{}.json ] || python run_main.py $C $O {} > $O/main_{}.log 2>&1'
