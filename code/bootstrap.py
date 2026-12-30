"""Interval of the hourly wind correlation and of its lead over the strongest label-free methods: blocks of seven days resampled 4000 times.
usage: bootstrap.py ROOT  -> out/bootstrap.json"""
import sys, json, numpy as np
import data, wind as W, refwind as R, baselines_free as B
ROOT = sys.argv[1]; C = f'{ROOT}/cache'; DES, HELD = ['sf', 'eb', 'bos', 'dc', 'jc', 'nyc'], ['chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue']; ALL = DES + HELD; J = {k: json.load(open(f'{ROOT}/results_main/main_{k}.json')) for k in ALL}; NM = ['Kalman smoother', 'Ridge', 'Kernel least squares', 'Huber']
pick = {n: max([v for v in J['sf']['wind_base'] if v.split('|')[0] == n and 'H' in J['sf']['wind_base'][v]], key=lambda v: np.mean([J[k]['wind_base'][v]['H']['r'] for k in DES])) for n in NM}; print(pick, flush=True); out = dict(pick=pick, city={}); BB = {}
for k in ALL:
    z = data.load(C, k); D = W.raw_residual(z); del z; hr, ref = R.reference(C, k); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); E = {'ALTIBIKE': (a['hour'], a['w'])}; u, est, n, N, y = B.wind_estimates(D, D['hour']); H = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); g = y[:, 1:] - N[:, 1:, 0] * y[:, :1] / (N[:, 0, :1] + 1e-9)
    for m in NM: s = float(pick[m].split('|')[1][1:]); E[m] = (u, W.smooth(u.astype(float), H * 16, g * 16, .015 ** 2, s)[0] if m[0:3] == 'Kal' else B.kernel_ls(u, N, y, s) if m[:3] == 'Ker' else B.gauss_smooth(u, est[m], n, s))
    A = {m: R.align(*E[m], hr, ref, 'H') for m in E}; t = A['ALTIBIKE'][0]
    for m in A: t = np.intersect1d(t, A[m][0])
    wk = t // 168; _, ix = np.unique(wk, return_inverse=True); nb = ix.max() + 1; T = {}
    for m in A: q = np.searchsorted(A[m][0], t); X, Y = A[m][1][q], A[m][2][q]; T[m] = np.stack([np.bincount(ix, v) for v in (np.ones(len(t)), *X.T, *Y.T, (X * Y).sum(1), (X ** 2).sum(1), (Y ** 2).sum(1))], 1)
    def r_(S): n = S[..., 0]; c = S[..., 5] - (S[..., 1] * S[..., 3] + S[..., 2] * S[..., 4]) / n; return c / np.sqrt((S[..., 6] - (S[..., 1] ** 2 + S[..., 2] ** 2) / n) * (S[..., 7] - (S[..., 3] ** 2 + S[..., 4] ** 2) / n))
    b = np.random.default_rng(3).integers(0, nb, (4000, nb)); B_ = {m: r_(T[m][b].sum(1)) for m in T}; BB[k] = B_; o = {m: dict(r=float(r_(T[m].sum(0))), lo=float(np.quantile(B_[m], .025)), hi=float(np.quantile(B_[m], .975))) for m in T}
    for m in NM: d = B_['ALTIBIKE'] - B_[m]; o[m]['lead'] = [o['ALTIBIKE']['r'] - o[m]['r'], float(np.quantile(d, .025)), float(np.quantile(d, .975)), float((d <= 0).mean())]
    out['city'][k] = dict(weeks=int(nb), **o); print(k, nb, {m: [round(o[m][q], 3) for q in ('r', 'lo', 'hi')] for m in o}, {m: [round(v, 3) for v in o[m]['lead']] for m in NM}, flush=True)
for g, ks in (('design', DES), ('held', HELD)): out[g] = {m: [float(np.mean([out['city'][k]['ALTIBIKE']['r'] - out['city'][k][m]['r'] for k in ks])), *map(float, np.quantile(np.mean([BB[k]['ALTIBIKE'] - BB[k][m] for k in ks], 0), [.025, .975]))] for m in NM}; print(g, out[g], flush=True)
json.dump(out, open(f'{ROOT}/out/bootstrap.json', 'w'))
