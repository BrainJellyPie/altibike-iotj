#!/bin/bash
# usage: run_all_extra.sh CACHE OUTDIR key...   one region at a time
C=$1; O=$2; shift 2; mkdir -p $O; export C O
printf '%s\n' "$@" | xargs -P 1 -I{} bash -c '[ -s $O/extra_{}.json ] || python run_extra.py $C $O {} > $O/extra_{}.log 2>&1'
