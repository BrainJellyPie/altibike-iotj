"""The wind comes from one random half of the trips; the tilt is measured, predicted and removed in the other half.   usage: crossfit.py key"""
import os, sys, json, numpy as np, torch
torch.set_num_threads(1); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import wind as W, data, terrain as T, refwind as R, altibike as A
C = f'{ROOT}/cache'; k = sys.argv[1]; z = data.load(C, k); hr, ref = R.reference(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); g = np.random.default_rng(1); half = g.random(len(z['a'])) < .5; sub = lambda s: dict(z, **{c: z[c][s] for c in ('a', 'b', 't', 'dur', 'mem')})
S = W.altibike_wind(sub(half), a['h1']); y = sub(~half); h = y['t'] // 3600; ix = np.minimum(np.searchsorted(hr, h), len(hr) - 1); w = ref[ix].copy(); w[hr[ix] != h] = np.nan; X = np.c_[z['x'], z['y']]; X = X - X.mean(0); tw = A.tailwind(y, S)
day = (h % 24 >= 7) & (h % 24 < 21) & np.isfinite(w).all(1); cl = W.dayclass(h); n = np.bincount(cl[day], minlength=48); m = np.stack([np.bincount(cl[day], w[day, i], 48) / np.maximum(n, 1) for i in range(2)], 1); d = np.where(day[:, None], w - m[cl], 0.); U, s_, V = np.linalg.svd(d[day][::7], full_matrices=False); ax = V[0] * np.sign(V[0] @ np.array([1., .3])); pr = d @ ax; hi, lo = np.full(48, np.inf), np.full(48, -np.inf)
for c in range(48):
    if n[c] > 20: lo[c], hi[c] = np.quantile(pr[day & (cl == c)], [.25, .75])
q = (day & (pr >= hi[cl]), day & (pr <= lo[cl])); dW = w[q[0]].mean(0) - w[q[1]].mean(0)
def two(dl=None):
    H = []
    for s in q:
        v = {**y, **{c: y[c][s] for c in ('a', 'b', 't', 'dur', 'mem')}}
        if dl is not None: v['dur'] = np.exp(np.log(v['dur'].astype(np.float64)) + dl[s])
        H.append(T.physical(T.pairstats(v), minc=2, flow=False))
    D = H[0] - H[1]; t, *_ = np.linalg.lstsq(X, D, rcond=None); return dict(tilt=t.tolist(), rms=float(np.sqrt((D ** 2).mean())))
i2 = np.minimum(np.searchsorted(S['hour'], h), len(S['hour']) - 1); ok = S['hour'][i2] == h; wb = S['w'][i2]; o = dict(city=k, dW=dW.tolist(), kept=two(), removed=two(tw), pred=(-(wb[q[0] & ok].mean(0) - wb[q[1] & ok].mean(0)) / T.PHYS['b'] * 1000).tolist(), r=R.score(S['hour'], S['w'], hr, ref, 'H')['r'])
def groups(rw):
    w = rw[ix].copy(); w[hr[ix] != h] = np.nan; day = (h % 24 >= 7) & (h % 24 < 21) & np.isfinite(w).all(1); n = np.bincount(cl[day], minlength=48); m = np.stack([np.bincount(cl[day], w[day, i], 48) / np.maximum(n, 1) for i in range(2)], 1); d = np.where(day[:, None], w - m[cl], 0.); V = np.linalg.svd(d[day][::7], full_matrices=False)[2]; pr = d @ V[0]; hi, lo = np.full(48, np.inf), np.full(48, -np.inf)
    for c in range(48):
        if n[c] > 20: lo[c], hi[c] = np.quantile(pr[day & (cl == c)], [.25, .75])
    q = (day & (pr >= hi[cl]), day & (pr <= lo[cl])); return q, w[q[0]].mean(0) - w[q[1]].mean(0)
def terr(q): return [T.physical(T.pairstats({**y, **{c: y[c][s] for c in ('a', 'b', 't', 'dur', 'mem')}}), minc=2, flow=False) for s in q]
H = terr(q); D = H[0] - H[1]; t = np.array(o['kept']['tilt']); o['r2'] = float(1 - ((D - D.mean() - X @ t) ** 2).sum() / ((D - D.mean()) ** 2).sum()); o['angle'] = float(np.degrees(np.angle((t[0] + 1j * t[1]) * (dW[0] - 1j * dW[1])))); g = np.random.default_rng(0); bs = []
for _ in range(300): i = g.integers(0, len(D), len(D)); bs.append(np.linalg.lstsq(np.c_[X[i], np.ones(len(i))], D[i], rcond=None)[0][:2])
o['se'] = np.std(bs, 0).tolist(); o['other'] = []; nw = len(hr) // 168
for f in (.2, .4, .6, .8):
    q2, d2 = groups(np.roll(ref, 168 * int(round(f * nw)), 0)); H = terr(q2); D = H[0] - H[1]; o['other'].append(dict(tilt=np.linalg.lstsq(X, D, rcond=None)[0].tolist(), dW=d2.tolist(), rms=float(np.sqrt((D ** 2).mean()))))
json.dump(o, open(f'{ROOT}/out/cross_{k}.json', 'w')); u = -dW / np.hypot(*dW); print(k, 'kept', round(np.array(o['kept']['tilt']) @ u, 2), 'removed', round(np.array(o['removed']['tilt']) @ u, 2), 'pred', round(np.array(o['pred']) @ u, 2), 'rms', round(o['kept']['rms'], 1), round(o['removed']['rms'], 1), flush=True)
