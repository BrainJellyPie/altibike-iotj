"""Correlation of the changes within a day, and what the bikes add to one station.   usage: scales.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, refwind as R, baselines_free as B
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; out = {}; day = lambda h: (h % 24 >= 8) & (h % 24 < 20)
def within(t, X, Y):                                        # departure from the mean of the same daytime period
    d, i = np.unique(t // 24, return_inverse=True); n = np.bincount(i); keep = n[i] >= 8; m = lambda Z: Z - np.stack([np.bincount(i, Z[:, c]) / n for c in range(2)], 1)[i]; return R.vcorr(m(X)[keep], m(Y)[keep])
def change(t, X, Y, L):
    j = np.searchsorted(t, t + L); ok = (j < len(t)); j = np.minimum(j, len(t) - 1); ok &= t[j] == t + L; return R.vcorr((X[j] - X)[ok], (Y[j] - Y)[ok])
def fit(A, y): return np.linalg.lstsq(A, y, rcond=None)[0]
for k in ALL:
    z = data.load(C, k); D = W.raw_residual(z); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); hr, ref = R.reference(C, k); u, est, n, N, y = B.wind_estimates(D, D['hour']); H = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); g = y[:, 1:] - N[:, 1:, 0] * y[:, :1] / (N[:, 0, :1] + 1e-9); del z, D
    E = {'ALTIBIKE': (a['hour'], a['w']), 'Kalman smoother': (u, W.smooth(u.astype(float), H * 16, g * 16, .015 ** 2, 20.)[0]), 'Ridge': (u, B.gauss_smooth(u, est['Ridge'], n, 6)), 'Kernel regression': (u, B.kernel_ls(u, N, y, 8)), 'Huber': (u, B.gauss_smooth(u, est['Huber'], n, 8))}; o = {}
    for m, (h, w) in E.items(): t, X, Y = R.align(h, w, hr, ref, 'H'); o[m] = [R.vcorr(X, Y), within(t, X, Y)] + [change(t, X, Y, L) for L in (3, 6)]
    f = np.load(f'{C}/wind_{k}.npz'); St = np.stack([f['u'], f['v']], -1).astype(float); q = day(hr); s = []                       # single station against the mean of the others
    for i in range(len(St)):
        if len(St) < 2: break
        Y = np.nanmean(np.delete(St, i, 0), 0); ok = q & np.isfinite(St[i]).all(1) & np.isfinite(Y).all(1); s.append([R.vcorr(St[i][ok], Y[ok]), within(hr[ok], St[i][ok], Y[ok])] + [change(hr[ok], St[i][ok], Y[ok], L) for L in (3, 6)])
    if s: o['station'] = np.mean(s, 0).tolist()
    # target station predicted from one other station, with the bikes, and with a second station; fitted on even weeks, tested on odd weeks
    P = []; ix = np.searchsorted(hr, a['hour']); wb = np.full((len(hr), 2), np.nan); wb[ix] = a['w']
    for i in range(len(St)):
        for j in range(len(St)):
            if i == j: continue
            for l in [x for x in range(len(St)) if x not in (i, j)] or [None]:
                ok = q & np.isfinite(St[i]).all(1) & np.isfinite(St[j]).all(1) & np.isfinite(wb).all(1)
                if l is not None: ok &= np.isfinite(St[l]).all(1)
                e = (hr[ok] // 168) % 2 == 0; Y = St[i][ok]; one = np.ones((ok.sum(), 1)); F = {'mean': one, 'bikes': np.c_[one, wb[ok]], 'station': np.c_[one, St[j][ok]], 'station+bikes': np.c_[one, St[j][ok], wb[ok]]}
                if l is not None: F['two stations'] = np.c_[one, St[j][ok], St[l][ok]]; F['two stations+bikes'] = np.c_[F['two stations'], wb[ok]]
                P.append({m: float((((Y - A @ fit(A[e], Y[e]))[~e]) ** 2).sum(1).mean()) for m, A in F.items()})
    if P: o['add'] = {m: float(np.mean([p[m] for p in P if m in p])) for m in P[0]}
    out[k] = o; print(k, {m: np.round(v, 2).tolist() if m != 'add' else {c: round(x ** .5, 2) for c, x in v.items()} for m, v in o.items()}, flush=True)
json.dump(out, open(f'{ROOT}/out/scales.json', 'w'))
