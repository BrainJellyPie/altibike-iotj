"""The state model with simpler trip weights: equal, by the spread of the pair, and by type of rider and hour, all with robust weights within the hour.   usage: weights.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, refwind as R
C = f'{ROOT}/cache'; ALL = data.DESIGN + data.HELD; out = {}
for k in ALL:
    z = data.load(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); hr, ref = R.reference(C, k); D = W.tide(W.baseline(z, a['h1'])[0]); r = np.abs(D['r'] - np.median(D['r'])); o = {}
    _, ip, c = np.unique(D['p'], return_inverse=True, return_counts=True); q = np.lexsort((r, ip)); s0 = np.r_[0, np.cumsum(c)[:-1]]; mad = 1.48 * (r[q][s0 + (c - 1) // 2] * c + 25 * np.median(r)) / (c + 25); g = (D['mem'].astype(int) + 1) * 48 + W.dayclass(D['hour']); _, ig, cg = np.unique(g, return_inverse=True, return_counts=True); q = np.lexsort((r, ig)); s1 = np.r_[0, np.cumsum(cg)[:-1]]; mg = 1.48 * r[q][s1 + (cg - 1) // 2]; m0 = 1.48 * np.median(r)
    for n, w in (('equal', np.full(len(r), 1 / m0 ** 2)), ('pair', 1 / mad[ip] ** 2), ('rider', 1 / np.maximum(mg[ig], .05) ** 2), ('pair and rider', 1 / (mad[ip] * np.maximum(mg[ig], .05) / m0) ** 2)): S = W.solve(D, w); o[n] = R.score(S['hour'], S['w'], hr, ref, 'H')['r']
    o['network'] = R.score(a['hour'], a['w'], hr, ref, 'H')['r']; out[k] = o; print(k, {a_: round(b, 3) for a_, b in o.items()}, flush=True); del D, z
for n in out['sf']: print(n, 'dev', round(np.mean([out[k][n] for k in ALL[:6]]), 3), 'test', round(np.mean([out[k][n] for k in ALL[6:]]), 3))
json.dump(out, open(f'{ROOT}/out/weights.json', 'w'))
