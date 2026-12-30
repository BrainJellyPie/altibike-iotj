"""The methods that use only trips, applied to the residuals of ALTIBIKE (pooled expected time, commuter pattern removed).   usage: sameinput.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, refwind as R, baselines_free as B
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; out = {}
for k in ALL:
    z = data.load(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); D = W.tide(W.baseline(z, a['h1'])[0]); hr, ref = R.reference(C, k); u, est, n, N, y = B.wind_estimates(D, D['hour']); H = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); g = y[:, 1:] - N[:, 1:, 0] * y[:, :1] / (N[:, 0, :1] + 1e-9); sc = lambda w: [R.score(u, w, hr, ref, q)['r'] for q in 'HD']; o = {}
    for bw in (4, 6, 8, 12):
        for m, e in est.items(): o[f'{m}|{bw}'] = sc(B.gauss_smooth(u, e, n, bw))
        o[f'Kernel regression|{bw}'] = sc(B.kernel_ls(u, N, y, bw))
    for l in (10, 20, 40): o[f'Kalman smoother|{l}'] = sc(W.smooth(u.astype(float), H * 16, g * 16, .015 ** 2, float(l))[0])
    out[k] = o; print(k, {m: round(v[0], 3) for m, v in o.items() if m.endswith('|8') or m.endswith('|20')}, flush=True)
json.dump(out, open(f'{ROOT}/out/sameinput.json', 'w'))
