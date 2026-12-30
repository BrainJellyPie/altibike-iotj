"""(1) share of the station wind that returns at the same hour each day, and agreement after this part is removed from the stations as the method removes it from the trips
(2) error in m/s when the gain is fitted to one station during one month and tested on the remaining months.   usage: recurring.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, refwind as R, baselines_free as B
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; out = {}
def deday(h, X):
    c = W.dayclass(h); n = np.bincount(c, minlength=48); m = np.stack([np.bincount(c, X[:, i], 48) / np.maximum(n, 1) for i in range(2)], 1); return X - m[c]
for k in ALL:
    z = data.load(C, k); D = W.raw_residual(z); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); hr, ref = R.reference(C, k); near = R.reference(C, k, nearest=True)[1]; u, est, n, N, y = B.wind_estimates(D, D['hour']); H = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); g = y[:, 1:] - N[:, 1:, 0] * y[:, :1] / (N[:, 0, :1] + 1e-9)
    E = {'ALTIBIKE': (a['hour'], a['w']), 'Kalman smoother': (u, W.smooth(u.astype(float), H * 16, g * 16, .015 ** 2, 20.)[0]), 'Kernel': (u, B.kernel_ls(u, N, y, 8)), 'Ridge': (u, B.gauss_smooth(u, est['Ridge'], n, 6)), 'Huber': (u, B.gauss_smooth(u, est['Huber'], n, 8))}; o = {}
    for m, (h, w) in E.items():
        t, X, Y = R.align(h, w, hr, ref, 'H'); Yd = deday(t, Y - Y.mean(0)); o[m] = [R.vcorr(X, Y), R.vcorr(X, Yd), R.vcorr(deday(t, X - X.mean(0)), Yd)]
    t, X, Y = R.align(a['hour'], a['w'], hr, ref, 'H'); Y0 = Y - Y.mean(0); o['recurring share'] = float(1 - (deday(t, Y0) ** 2).sum() / (Y0 ** 2).sum()); o['wind sd'] = float(np.sqrt((Y0 ** 2).sum(1).mean()))
    t1, X1, N1 = R.align(a['hour'], a['w'], hr, near, 'H'); mo = (t1 // 24) // 28; res = []
    for q in np.unique(mo):
        c = mo == q
        if c.sum() < 200: continue
        A, Z = X1[c] - X1[c].mean(0), N1[c] - N1[c].mean(0); gn = max(float((A * Z).sum() / (A * A).sum()), 0.); e = ~np.isin(t, t1[c]); XX, YY = X[e] - X[e].mean(0), Y[e] - Y[e].mean(0); res.append([gn, float(np.sqrt(((gn * XX - YY) ** 2).sum(1).mean())), float(np.sqrt((YY ** 2).sum(1).mean()))])
    o['month'] = res; out[k] = o; r = np.array(res); print(k, {m: np.round(v, 3).tolist() for m, v in o.items() if m in E}, 'recurring', round(o['recurring share'], 3), 'month gain', np.round(r[:, 0].mean()), 'err', r[:, 1].mean().round(2), 'none', r[:, 2].mean().round(2), 'share better', np.mean(r[:, 1] < r[:, 2]).round(2), len(r), flush=True)
json.dump(out, open(f'{ROOT}/out/recurring.json', 'w'))
