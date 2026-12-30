"""Error in m/s when the gain is fitted to the closest station in one period of LEN days and tested against the mean of the stations in the rest of the log; means of all successive periods.   usage: calibration.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, refwind as R
C = f'{ROOT}/cache'; LEN = 84; out = {}
for k in data.DESIGN + data.HELD:
    a = np.load(f'{ROOT}/results_main/main_{k}.npz'); hr, ref = R.reference(C, k); near = R.reference(C, k, nearest=True)[1]; t, X, Y = R.align(a['hour'], a['w'], hr, ref, 'H'); t1, X1, N1 = R.align(a['hour'], a['w'], hr, near, 'H'); mo = (t1 // 24 - t1[0] // 24) // LEN; res = []
    for q in np.unique(mo):
        c = mo == q
        if c.sum() < LEN * 7: continue
        A, Z = X1[c] - X1[c].mean(0), N1[c] - N1[c].mean(0); g = max(float((A * Z).sum() / (A * A).sum()), 0.); e = ~np.isin(t, t1[c]); XX, YY = X[e] - X[e].mean(0), Y[e] - Y[e].mean(0); res.append([g, np.sqrt(((g * XX - YY) ** 2).sum(1).mean()), np.sqrt((YY ** 2).sum(1).mean())])
    m = np.mean(res, 0); out[k] = dict(gain=float(m[0]), error=float(m[1]), constant=float(m[2]), periods=len(res)); print(k, out[k], flush=True)
json.dump(out, open(f'{ROOT}/out/calibration.json', 'w'))
