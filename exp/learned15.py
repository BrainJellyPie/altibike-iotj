"""Methods trained on station winds with fourteen training regions: each region is left out once.   usage: learned15.py METHOD [seed]"""
import os, sys, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, refwind as R, baselines_learned as L
C, M = f'{ROOT}/cache', f'{ROOT}/results_main'; ALL = data.DESIGN + data.HELD
def one(a):
    nm, k, seed = a; torch.set_num_threads(1); tr = [L.wdata(C, M, q) for q in ALL if q != k]; f = L.fit_wind(nm, tr, seed); d = L.wdata(C, M, k); w = f(d); q = d['X'][:, 12:24].sum(1) > 0; hr, ref = R.reference(C, k); return dict(method=nm, city=k, seed=seed, H=R.score(d['h'][q], w[q], hr, ref, 'H')['r'], D=R.score(d['h'][q], w[q], hr, ref, 'D')['r'])
if __name__ == '__main__':
    from multiprocessing import get_context
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    with get_context('spawn').Pool(2) as p, open(f'{ROOT}/out/learned15.jsonl', 'a') as f:
        for r in p.imap_unordered(one, [(sys.argv[1], k, seed) for k in ALL]): f.write(json.dumps(r) + '\n'); f.flush(); print(r, flush=True)
