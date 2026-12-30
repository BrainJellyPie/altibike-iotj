"""The plane that the prevailing wind leaves in the recovered terrain, and the part of the two-way time gaps that a potential explains.   usage: plane.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, terrain as T, refwind as R
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; out = {}; S = json.load(open(f'{ROOT}/out/summary.json')); law = json.load(open(f'{ROOT}/out/law.json'))['regions']
for k in ALL:
    z = data.load(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); hr, ref = R.reference(C, k); h = z['t'] // 3600; ix = np.minimum(np.searchsorted(hr, h), len(hr) - 1); w = ref[ix].astype(float); w[hr[ix] != h] = np.nan; ok = np.isfinite(w).all(1); mw = w[ok].mean(0); p = T.pairstats(z); X = np.c_[z['x'], z['y']]; X = X - X.mean(0); t = z['h'] - z['h'].mean(); o = dict(mean_wind=mw.tolist(), beta=law[k]['response'])
    for nm, H in (('time', T.physical(p, minc=3, flow=False)), ('both', a['h1'])):
        A = np.c_[t, X, np.ones(len(t))]; c, *_ = np.linalg.lstsq(A, H, rcond=None); g = np.random.default_rng(0); bs = []
        for _ in range(300): i = g.integers(0, len(t), len(t)); bs.append(np.linalg.lstsq(A[i], H[i], rcond=None)[0][1:3])
        f = np.linalg.lstsq(np.c_[X, np.ones(len(t))], H - t, rcond=None)[0]; d = H - t; o[nm] = dict(scale=float(c[0]), plane=c[1:3].tolist(), se=np.std(bs, 0).tolist(), raw=f[:2].tolist(), rmse=float(np.sqrt((d - d.mean()) @ (d - d.mean()) / len(d))), rmse_noplane=float(np.sqrt(np.mean((d - np.c_[X, np.ones(len(t))] @ f) ** 2))))
    q = (p['cf'] >= 3) & (p['cb'] >= 3); i, j, L = p['i'][q], p['j'][q], p['L'][q]; y = p['mf'][q] - p['mb'][q]; v = 2 * .05 ** 2 + .25 ** 2 * (1 / p['cf'][q] + 1 / p['cb'][q]); sam = .25 ** 2 * (1 / p['cf'][q] + 1 / p['cb'][q]); H = T.physical(p, minc=3, flow=False); fit = 14 * (H[j] - H[i]) / L; w_ = 1 / v; o['gap'] = dict(total=float((w_ * y ** 2).sum() / w_.sum()), resid=float((w_ * (y - fit) ** 2).sum() / w_.sum()), sampling=float((w_ * sam).sum() / w_.sum())); big = (p['cf'][q] >= 50) & (p['cb'][q] >= 50); o['gap50'] = dict(n=int(big.sum()), total=float(np.mean(y[big] ** 2)), resid=float(np.mean((y - fit)[big] ** 2)), sampling=float(np.mean(sam[big]))) if big.sum() > 20 else None
    o['trueslope_r2'] = float(np.corrcoef(y, 14 * (t[j] - t[i]) / L)[0, 1] ** 2); pred = -np.array(mw) * law[k]['response'] / 100 / 7 * 1000; o['pred'] = pred.tolist(); out[k] = o; print(k, 'wind', mw.round(2), 'pred', pred.round(2), 'plane time', np.round(o['time']['plane'], 2), 'raw', np.round(o['time']['raw'], 2), 'both', np.round(o['both']['plane'], 2), 'rmse', round(o['both']['rmse'], 1), round(o['both']['rmse_noplane'], 1), 'gap', {a_: round(b, 4) for a_, b in o['gap'].items()}, o['gap50'] and {a_: round(b, 4) for a_, b in o['gap50'].items()}, flush=True)
    del z, p
json.dump(out, open(f'{ROOT}/out/plane.json', 'w'))
