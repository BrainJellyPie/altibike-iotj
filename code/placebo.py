"""Two checks of the wind score: the correlation after shifting the clock by a few hours, and after pairing the bikes with the wind of other weeks.
usage: placebo.py ROOT  -> out/placebo.json"""
import sys, json, numpy as np
import refwind as R
ROOT = sys.argv[1]; lag, shift = {}, {}
for k in ('sf', 'eb', 'bos', 'dc', 'jc', 'nyc', 'chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue'):
    a = np.load(f'{ROOT}/results_main/main_{k}.npz'); h, w, hr, ref = a['hour'], a['w'], a['refh'], a['ref']; f = lambda t, r: float(R.vcorr(*R.align(h, w, t, r, 'H')[1:])); lag[k] = {s: f(hr + s, ref) for s in range(-9, 10)}
    shift[k] = [f(hr, np.roll(ref, 24 * d, 0)) for d in range(7, len(hr) // 24 - 7, 7)]; print(k, 'best lag', max(lag[k], key=lag[k].get), 'r', round(lag[k][0], 3), 'other weeks: mean', round(np.mean(shift[k]), 3), 'max', round(max(shift[k]), 3))
json.dump(dict(lag=lag, shift=shift), open(f'{ROOT}/out/placebo.json', 'w'))
