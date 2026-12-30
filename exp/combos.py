"""Terrain without two parts at a time, and the spread of trips by type of rider and hour.   usage: combos.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, terrain as T, altibike as A, wind as W
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; H = {}; hs = {}; sp = {}
for k in ALL:
    z = data.load(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); S = dict(hour=a['hour'], w=a['w']); p = T.pairstats(A.with_time(z, -A.tailwind(z, S))); t = z['h'] - z['h'].mean(); hs[k] = t
    H[k] = {'full': T.physical(p, minc=3), 'no prior, no demand': T.physical(p, minc=3, prior=False, flow=False), 'no prior, no demand, no robust': T.physical(p, minc=3, prior=False, flow=False, robust=False)}
    if (z['mem'] >= 0).any():
        D = W.tide(W.baseline(z, a['h1'])[0]); h = D['hour'] % 24; wd = (D['hour'] // 24 + 3) % 7; f = lambda q: float(1.48 * np.median(np.abs(D['r'][q] - np.median(D['r'][q])))); m1 = (D['mem'] == 1) & (wd < 5) & (h >= 7) & (h < 9); m2 = (D['mem'] == 0) & (wd == 6) & (h >= 13) & (h < 17); sp[k] = dict(member=f(D['mem'] == 1), other=f(D['mem'] == 0), member_morning=f(m1), other_sunday=f(m2), n=[int(m1.sum()), int(m2.sum())]); print(k, {a_: (round(b, 3) if not isinstance(b, list) else b) for a_, b in sp[k].items()}, flush=True); del D
    del z, p
DEV, TE = ALL[:6], ALL[6:]; out = {}
for v in H['sf']:
    e = {}
    for k in ALL:
        c = [x for x in DEV if x != k]; ka = sum(H[x][v] @ hs[x] / (hs[x] @ hs[x]) for x in c) / sum(H[x][v] @ H[x][v] / (hs[x] @ hs[x]) for x in c); e[k] = float(np.sqrt(np.mean((ka * H[k][v] - hs[k]) ** 2)))
    out[v] = e; print(v, {k: round(x, 1) for k, x in e.items()}, 'dev', round(np.mean([e[k] for k in DEV]), 2), 'test', round(np.mean([e[k] for k in TE]), 2), flush=True)
json.dump(dict(rmse=out, spread=sp, flat={k: float(hs[k].std()) for k in ALL}), open(f'{ROOT}/out/combos.json', 'w')); print('flat', np.mean([hs[k].std() for k in DEV]), np.mean([hs[k].std() for k in TE]))
