"""size of each log, two-way pairs, scatter of single trips around the expected time"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, terrain as T
C = f'{ROOT}/cache'; out = {}
for k in ('sf','eb','bos','dc','jc','nyc','chi','msp','pdx','cmh','sj','lon','mtl','mex','bue'):
    z = data.load(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); n0 = len(z['a']); p = T.pairstats(z); D, B = W.baseline(z, a['h1'])
    out[k] = dict(trips=n0, pairs=int(len(p['i'])), two=int(((p['cf'] >= 3) & (p['cb'] >= 3)).sum()), kept=len(D['r']) / n0, dev=float(np.median(np.abs(D['r']))), dur=float(np.median(z['dur'])) / 60, L=float(np.median(D['L'])), wsd=a['w'].std(0).tolist()); print(k, out[k], flush=True); del z, D, B, p
json.dump(out, open(f'{ROOT}/out/spread.json', 'w'))
