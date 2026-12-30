"""Agreement by averaging time, and intervals for the value beside a station.   usage: timescale.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, refwind as R
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; out = {}; day = lambda h: (h % 24 >= 8) & (h % 24 < 20)
def avg(t, X, Y, g, m):
    u, i = np.unique(g, return_inverse=True); n = np.bincount(i); f = lambda Z: np.stack([np.bincount(i, Z[:, c]) / n for c in (0, 1)], 1); k = n >= m; return float(R.vcorr(f(X)[k], f(Y)[k])) if k.sum() > 12 else float('nan')
GR = {'1 h': (lambda t: t, 1), '3 h': (lambda t: t // 24 * 10 + (t % 24 - 8) // 3, 3), '6 h': (lambda t: t // 24 * 10 + (t % 24 - 8) // 6, 5), '1 d': (lambda t: t // 24, 9), '3 d': (lambda t: t // 72, 27), '7 d': (lambda t: t // 168, 60), '14 d': (lambda t: t // 336, 120)}
fit = lambda A, y: np.linalg.lstsq(A, y, rcond=None)[0]
for k in ALL:
    a = np.load(f'{ROOT}/results_main/main_{k}.npz'); hr, ref = R.reference(C, k); t, X, Y = R.align(a['hour'], a['w'], hr, ref, 'H'); o = dict(bikes={n: avg(t, X, Y, g(t), m) for n, (g, m) in GR.items()}); f = np.load(f'{C}/wind_{k}.npz'); St = np.stack([f['u'], f['v']], -1).astype(float); q = day(hr); s = []
    for i in range(len(St)):
        if len(St) < 2: break
        Yo = np.nanmean(np.delete(St, i, 0), 0); ok = q & np.isfinite(St[i]).all(1) & np.isfinite(Yo).all(1); s.append([avg(hr[ok], St[i][ok], Yo[ok], g(hr[ok]), m) for g, m in GR.values()])
    if s: o['station'] = dict(zip(GR, np.nanmean(s, 0).tolist()))
    ix = np.searchsorted(hr, a['hour']); wb = np.full((len(hr), 2), np.nan); wb[ix] = a['w']; nw = hr.max() // 168 - hr.min() // 168 + 1; wk = hr // 168 - hr.min() // 168; E = {m: np.zeros(nw) for m in ('station', 'station+bikes', 'two', 'two+bikes', 'bikes', 'mean')}; Nn = {m: np.zeros(nw) for m in E}
    for i in range(len(St)):
        for j in range(len(St)):
            if i == j: continue
            for l in [x for x in range(len(St)) if x not in (i, j)] or [None]:
                ok = q & np.isfinite(St[i]).all(1) & np.isfinite(St[j]).all(1) & np.isfinite(wb).all(1)
                if l is not None: ok &= np.isfinite(St[l]).all(1)
                e = (hr[ok] // 168) % 2 == 0; Yy = St[i][ok]; one = np.ones((ok.sum(), 1)); F = {'mean': one, 'bikes': np.c_[one, wb[ok]], 'station': np.c_[one, St[j][ok]], 'station+bikes': np.c_[one, St[j][ok], wb[ok]]}
                if l is not None: F['two'] = np.c_[one, St[j][ok], St[l][ok]]; F['two+bikes'] = np.c_[F['two'], wb[ok]]
                for m, A in F.items(): se = ((Yy - A @ fit(A[e], Yy[e])) ** 2).sum(1); E[m] += np.bincount(wk[ok][~e], se[~e], nw); Nn[m] += np.bincount(wk[ok][~e], minlength=nw)
    if len(St) > 1:
        w = np.where(Nn['station'] > 0)[0]; g = np.random.default_rng(0).integers(0, len(w), (4000, len(w))); rm = lambda m, b: np.sqrt(E[m][w][b].sum(-1) / Nn[m][w][b].sum(-1)); al = np.arange(len(w)); red = 1 - rm('station+bikes', g) / rm('station', g); o['reduction'] = [float(1 - rm('station+bikes', al) / rm('station', al)), *np.quantile(red, [.025, .975]).tolist()]
        if E['two'].sum() > 0: red2 = 1 - rm('two+bikes', g) / rm('two', g); o['reduction2'] = [float(1 - rm('two+bikes', al) / rm('two', al)), *np.quantile(red2, [.025, .975]).tolist()]
    out[k] = o; print(k, {m: np.round(list(v.values()), 2).tolist() for m, v in o.items() if isinstance(v, dict)}, {m: np.round(np.array(v) * 100, 1).tolist() for m, v in o.items() if isinstance(v, list)}, flush=True)
json.dump(out, open(f'{ROOT}/out/timescale.json', 'w'))
