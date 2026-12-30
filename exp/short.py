"""Terrain from short logs, with the wind left in the trips and with the wind taken out.   usage: short.py key"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, terrain as T, altibike as A
C = f'{ROOT}/cache'; k = sys.argv[1]; z = data.load(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); S = dict(hour=a['hour'], w=a['w']); tw = A.tailwind(z, S); Rl = json.load(open(f'{ROOT}/out/summary.json'))['regions'][k]; lam = Rl['reliability']; day = z['t'] // 86400; d0, d1 = day.min(), day.max(); t = z['h'] - z['h'].mean(); g = np.random.default_rng(0); out = {}
for L in (3, 7, 14, 28, 90):
    E = []
    for s in g.integers(d0, max(d0 + 1, d1 - L), 12 if L < 28 else 8):
        q = (day >= s) & (day < s + L)
        if q.sum() < 2000: continue
        y = {**z, **{c: z[c][q] for c in ('a', 'b', 't', 'dur', 'mem')}}; H = [T.physical(T.pairstats(y), minc=2, flow=False)]; y2 = dict(y); y2['dur'] = np.exp(np.log(y['dur'].astype(np.float64)) + tw[q] / lam); H.append(T.physical(T.pairstats(y2), minc=2, flow=False)); E.append([float(np.sqrt(np.mean((h - t) ** 2))) for h in H] + [int(q.sum())])
    if len(E) > 3: out[str(L)] = np.mean(E, 0).tolist() + [len(E)]
json.dump(out, open(f'{ROOT}/out/short_{k}.json', 'w')); print(k, {L: np.round(v, 2).tolist() for L, v in out.items()}, flush=True)
