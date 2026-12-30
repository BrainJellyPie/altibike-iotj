"""Response of the trips to the station wind, spread around it, and time step of the clock.   usage: response.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, refwind as R
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; out = {}
for k in ALL:
    z = data.load(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); hr, ref = R.reference(C, k); o = dict(minute=float(np.mean(np.abs(z['dur'] % 60) < .01)))
    D = W.tide(W.baseline(z, a['h1'])[0]); ix = np.minimum(np.searchsorted(hr, D['hour']), len(hr) - 1); w = ref[ix].copy(); w[hr[ix] != D['hour']] = np.nan; ok = np.isfinite(w).all(1) & (D['hour'] % 24 >= 8) & (D['hour'] % 24 < 20); g = np.random.default_rng(0)
    if ok.sum() > 2e6: ok &= g.random(len(ok)) < 2e6 / ok.sum()
    w = w[ok] - w[ok].mean(0); hd = -(D['cx'][ok] * w[:, 0] + D['cy'][ok] * w[:, 1]); r = D['r'][ok]; _, ih = np.unique(D['hour'][ok], return_inverse=True); nh = np.bincount(ih); r0 = r - (np.bincount(ih, np.clip(r, -.5, .5)) / nh)[ih]; h0 = hd - (np.bincount(ih, hd) / nh)[ih]; b, c = 0., 0.
    for _ in range(12): s = r0 - c - b * h0; sg = 1.48 * np.median(np.abs(s)); q = np.minimum(1, 1.345 * sg / (np.abs(s) + 1e-9)); m, n = np.average(h0, weights=q), np.average(r0, weights=q); b = (q * (h0 - m) * (r0 - n)).sum() / (q * (h0 - m) ** 2).sum(); c = n - b * m
    o['response'] = float(100 * b); o['noise'] = float(sg); o['wind sd'] = float(np.sqrt((w ** 2).sum(1).mean()))
    out[k] = o; print(k, {m: round(v, 4) for m, v in o.items()}, flush=True); del z, D
json.dump(out, open(f'{ROOT}/out/response.json', 'w'))
