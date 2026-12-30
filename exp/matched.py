"""Same hours of the day in both groups. Terrain from trips under opposite winds: (a) wind left in the trips, (b) recovered wind taken out first, (c) the same split with the wind of other weeks.
usage: matched.py key"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import wind as W, data, terrain as T, refwind as R, altibike as A
C = f'{ROOT}/cache'; k = sys.argv[1]; z = data.load(C, k); hr, ref = R.reference(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); S = dict(hour=a['hour'], w=a['w'])
h = z['t'] // 3600; ix = np.minimum(np.searchsorted(hr, h), len(hr) - 1); ok = hr[ix] == h; X = np.c_[z['x'], z['y']]; X = X - X.mean(0); tw = A.tailwind(z, S); ht = z['h'] - z['h'].mean(); out = dict(city=k)
def split(refw):
    w = refw[ix].copy(); w[~ok] = np.nan; day = (h % 24 >= 7) & (h % 24 < 21) & np.isfinite(w).all(1); cl = W.dayclass(h); n = np.bincount(cl[day], minlength=48); m = np.stack([np.bincount(cl[day], w[day, i], 48) / np.maximum(n, 1) for i in range(2)], 1); d = np.where(day[:, None], w - m[cl], 0.); U, s_, V = np.linalg.svd(d[day][::7], full_matrices=False); ax = V[0] * np.sign(V[0] @ np.array([1., .3])); pr = d @ ax; hi, lo = np.full(48, np.inf), np.full(48, -np.inf)
    for c in range(48):
        if n[c] > 20: lo[c], hi[c] = np.quantile(pr[day & (cl == c)], [.25, .75])
    q = (day & (pr >= hi[cl]), day & (pr <= lo[cl])); return q, w[q[0]].mean(0) - w[q[1]].mean(0)
def two(q, dl=None):
    H = []
    for s in q:
        y = dict(z, **{c: z[c][s] for c in ('a', 'b', 't', 'dur', 'mem')})
        if dl is not None: y['dur'] = np.exp(np.log(y['dur'].astype(np.float64)) + dl[s])
        H.append(T.physical(T.pairstats(y), minc=2, flow=False))
    d = H[0] - H[1]; t, *_ = np.linalg.lstsq(X, d, rcond=None); return dict(tilt=t.tolist(), rms=float(np.sqrt((d ** 2).mean())), err=[float(np.sqrt(np.mean((g - ht) ** 2))) for g in H])
q, dW = split(ref); out['dW'] = dW.tolist(); out['with'] = two(q); out['removed'] = two(q, tw); n = len(hr) // 168; out['other'] = []
for f in (.2, .4, .6, .8):
    q2, d2 = split(np.roll(ref, 168 * int(round(f * n)), 0)); r = two(q2); r['dW'] = d2.tolist(); out['other'].append(r)
bs = []; g = np.random.default_rng(0); d_ = None
h2 = [T.physical(T.pairstats(dict(z, **{c: z[c][s_] for c in ('a', 'b', 't', 'dur', 'mem')})), minc=2, flow=False) for s_ in q]; D = h2[0] - h2[1]; t = np.array(out['with']['tilt']); out['r2'] = float(1 - ((D - D.mean() - X @ t) ** 2).sum() / ((D - D.mean()) ** 2).sum())
for _ in range(300): i = g.integers(0, len(D), len(D)); bs.append(np.linalg.lstsq(np.c_[X[i], np.ones(len(i))], D[i], rcond=None)[0][:2])
out['se'] = np.std(bs, 0).tolist(); out['angle'] = float(np.degrees(np.angle((t[0] + 1j * t[1]) * (dW[0] - 1j * dW[1])))); wb = a['w'][np.minimum(np.searchsorted(a['hour'], h), len(a['hour']) - 1)]; out['pred'] = (-(wb[q[0]].mean(0) - wb[q[1]].mean(0)) / T.PHYS['b'] * 1000).tolist(); np.savez_compressed(f'{ROOT}/out/match_{k}.npz', a=h2[0], b=h2[1]); out['Wa'], out['Wb'] = ref[ix][q[0]].mean(0).tolist(), ref[ix][q[1]].mean(0).tolist()
json.dump(out, open(f'{ROOT}/out/match_{k}.json', 'w')); print(k, 'angle', round(out['angle']), 'r2', round(out['r2'], 2), 'dW', np.round(dW, 1), np.round(out['with']['tilt'], 2), np.round(out['removed']['tilt'], 2), [np.round(o['tilt'], 2).tolist() for o in out['other']], round(out['with']['rms'], 1), round(out['removed']['rms'], 1), flush=True)
