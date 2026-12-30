"""Label-free quality of the recovered wind: the trips are split into two random halves, the wind is solved from each half with the same trust weights,
and the agreement of the halves gives the share of real signal.  Also: expected times of dock pairs that were never ridden before.
usage: reliability.py CACHE MAINDIR OUTDIR key"""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
import data, terrain as T, wind as W, refwind as R
C, M, O, k = sys.argv[1:5]; z = data.load(C, k); a = np.load(f'{M}/main_{k}.npz'); hr, ref = a['refh'], a['ref']; S, D, w0, _, _ = W.altibike_wind(z, a['h1'], full=True); r = np.random.default_rng(0); out = dict(city=k, check=R.score(S['hour'], S['w'], hr, ref, 'H')['r'], halves=[])
for s in range(3):
    q = r.random(len(D['r'])) < .5; A, B = [W.solve({c: v[m] for c, v in D.items() if isinstance(v, np.ndarray) and len(v) == len(q)}, w0[m]) for m in (q, ~q)]; day = lambda S: (S['hour'] % 24 >= 8) & (S['hour'] % 24 < 20); h, i, j = np.intersect1d(A['hour'][day(A)], B['hour'][day(B)], return_indices=True); X, Y = A['w'][day(A)][i], B['w'][day(B)][j]; X, Y = X - X.mean(0), Y - Y.mean(0); c = (X * Y).sum(1).mean(); v = ((X ** 2).sum(1).mean() + (Y ** 2).sum(1).mean()) / 2; out['halves'].append(dict(r=float(c / v), lam=float(2 * c / (v + c)), signal=float(c)))
# ---- pairs never ridden before: a fifth of the dock pairs is removed from the log
x, y = z['a'].astype(np.int64), z['b'].astype(np.int64); n = len(z['h']); u, ix = np.unique(np.minimum(x, y) * n + np.maximum(x, y), return_inverse=True); q = (r.random(len(u)) < .2)[ix]; tr = dict(z, **{c: z[c][~q] for c in ('a', 'b', 't', 'dur', 'mem')}); te = dict(z, **{c: z[c][q] for c in ('a', 'b', 't', 'dur', 'mem')}); p, pt = T.pairstats(tr), T.pairstats(te); h = T.physical(p, minc=3); out['unseen'] = {}
i, j, L, c, m = [np.r_[p[f], p[g]] for f, g in (('i', 'j'), ('j', 'i'), ('L', 'L'), ('nf', 'nb'))] + [np.r_[p['qf'][:, 2], p['qb'][:, 2]]]; g = c > 0; i, j, L, c, m = i[g], j[g], L[g], c[g], m[g]; kn = np.quantile(np.log(L), np.linspace(0, 1, 8)); gt = (pt['nf'] >= 10) & (pt['nb'] >= 10); I, J2, L2 = pt['i'][gt], pt['j'][gt], pt['L'][gt]
for nm, hh in (('none', None), ('recovered', h), ('surveyed', z['h'] - z['h'].mean())):
    def X_(i, j, L):
        N = len(i); R_ = np.arange(N); X = [sp.csr_matrix(np.stack([np.interp(np.log(L), kn, np.eye(8)[q]) for q in range(8)], 1)), sp.csr_matrix((np.ones(N), (R_, i)), (N, n)), sp.csr_matrix((np.ones(N), (R_, j)), (N, n))]
        if hh is not None: s = (hh[j] - hh[i]) / L; X.append(sp.csr_matrix(np.c_[s, np.abs(s)] * 10))
        return sp.hstack(X).tocsr()
    X = X_(i, j, L); lam = [1e-3] * 8 + [2.] * (2 * n) + ([1e-2] * 2 if hh is not None else []); w = 1 / (1 / c + .35)
    for _ in range(3): th = sla.spsolve((X.T @ X.multiply(w[:, None]).tocsr() + sp.diags(lam)).tocsc(), X.T @ (w * m)); w = 1 / (1 / c + .35) / (1 + ((m - X @ th) / .4) ** 2)
    f, b = X_(I, J2, L2) @ th, X_(J2, I, L2) @ th; ef, eb = f - pt['qf'][gt][:, 2], b - pt['qb'][gt][:, 2]; out['unseen'][nm] = dict(rmse=float(np.sqrt(np.mean(np.r_[ef, eb] ** 2))), asym=float(np.sqrt(np.mean((ef - eb) ** 2))), n=int(gt.sum()))
out['unseen_h'] = T.score(h, z['h']); print(json.dumps(out)); json.dump(out, open(f'{O}/rel_{k}.json', 'w'))
