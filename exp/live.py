"""Live operation: expected times, commuter pattern, noise network, and terrain from the first half of the log; the wind of the second half by the forward filter alone.   usage: live.py key"""
import os, sys, json, numpy as np, torch, scipy.sparse as sp, scipy.sparse.linalg as sla
torch.set_num_threads(1); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import wind as W, data, terrain as T, refwind as R
C = f'{ROOT}/cache'; k = sys.argv[1]; z = data.load(C, k); hr, ref = R.reference(C, k); n = len(z['h']); cut = np.median(z['t'][::7]) // 86400 * 86400; sub = lambda s: dict(z, **{c: z[c][s] for c in ('a', 'b', 't', 'dur', 'mem')}); A, B = sub(z['t'] < cut), sub(z['t'] >= cut)
h1 = T.physical(T.pairstats(A), minc=3)
def desg(i, j, kn): dx, dy = z['x'][j] - z['x'][i], z['y'][j] - z['y'][i]; L = np.hypot(dx, dy); m = len(i); r = np.arange(m); s = (h1[j] - h1[i]) / (L * 1000); return sp.hstack([sp.csr_matrix(np.stack([np.interp(np.log(L), kn, np.eye(8)[q]) for q in range(8)], 1)), sp.csr_matrix((np.ones(m), (r, i)), (m, n)), sp.csr_matrix((np.ones(m), (r, j)), (m, n)), sp.csr_matrix(np.c_[s, np.abs(s)] * 10)]).tocsr(), L, dx / L, dy / L
def pairs(y): a, b = y['a'].astype(np.int64), y['b'].astype(np.int64); return a * n + b, np.log(y['dur'].astype(np.float64))
p, l = pairs(A); o = np.lexsort((l, p)); u, st, c = np.unique(p[o], return_index=True, return_counts=True); lo = l[o]; med = (lo[st + (c - 1) // 2] + lo[st + c // 2]) / 2; i, j = u // n, u % n; kn = np.quantile(np.log(np.hypot(z['x'][j] - z['x'][i], z['y'][j] - z['y'][i])), np.linspace(0, 1, 8)); X, *_ = desg(i, j, kn); lam = [1e-3] * 8 + [2.] * (2 * n) + [1e-2] * 2; w = 1 / (1 / c + .35)
for _ in range(3): th = sla.spsolve((X.T @ X.multiply(w[:, None]).tocsr() + sp.diags(lam)).tocsc(), X.T @ (w * med)); w = 1 / (1 / c + .35) / (1 + ((med - X @ th) / .4) ** 2)
def resid(y):
    p, l = pairs(y); v, ix = np.unique(p, return_inverse=True); X, L, cx, cy = desg(v // n, v % n, kn); pr = X @ th; f = np.minimum(np.searchsorted(u, v), len(u) - 1); hit = u[f] == v; cc = np.where(hit, c[f], 0.); mu = (cc * np.where(hit, med[f], 0.) + 15. * pr) / (cc + 15.); r = l - mu[ix]; q = np.abs(r) < .7; ix = ix[q]
    return dict(r=r[q], cx=cx[ix], cy=cy[ix], L=L[ix], T=np.exp(mu[ix]), p=v[ix], hour=y['t'][q] // 3600, cnt=np.maximum(cc[ix], 1), mem=y['mem'][q])
DA, DB = resid(A), resid(B); part = lambda D: np.digitize(D['hour'] % 24, [6, 10, 15, 19]) + 5 * (((D['hour'] // 24) + 3) % 7 >= 5)
ka = DA['p'] * 10 + part(DA); uk, ia, ca = np.unique(ka, return_inverse=True, return_counts=True); mm = np.bincount(ia, np.clip(DA['r'], -.4, .4)) / (ca + 15.); DA['r'] = DA['r'] - mm[ia]; kb = DB['p'] * 10 + part(DB); f = np.minimum(np.searchsorted(uk, kb), len(uk) - 1); DB['r'] = DB['r'] - np.where(uk[f] == kb, mm[f], 0.)
uc, ic, _, _, tc = W.blocks(W.dayclass(DA['hour']), DA['r'], DA['cx'], DA['cy'], np.full(len(DA['r']), 25.)); full = np.zeros((48, 3)); full[uc] = tc
for D in (DA, DB): q = W.dayclass(D['hour']); D['r'] = D['r'] - (full[q, 0] - D['cx'] * full[q, 1] - D['cy'] * full[q, 2])
def ctx(D, mad): hr_ = (D['hour'] % 24) * np.pi / 12; we = ((D['hour'] // 24) + 3) % 7 >= 5; return np.c_[np.log(mad) + 2.2, np.log(D['L']) - .5, np.log(D['T'] / D['L'] / 330), .3 * np.log(D['cnt']) - 1.5, D['mem'] == 1, D['mem'] == 0, np.sin(hr_), np.cos(hr_), np.sin(2 * hr_), np.cos(2 * hr_), we].astype(np.float32)
up, ip, cp = np.unique(DA['p'], return_inverse=True, return_counts=True); aa = np.abs(DA['r']); o = np.lexsort((aa, ip)); s0 = np.r_[0, np.cumsum(cp)[:-1]]; mad = (aa[o][s0 + (cp - 1) // 2] * cp + 25 * .12) / (cp + 25); f = np.minimum(np.searchsorted(up, DB['p']), len(up) - 1); XA, XB = ctx(DA, mad[ip]), ctx(DB, np.where(up[f] == DB['p'], mad[f], .12))
w0 = np.full(len(DA['r']), 25.); S = W.solve(DA, w0)
for _ in range(2): w0, _g, net = W.train_trust(DA, XA, S['w'][S['ix']], S['c'][S['ix']], expo=False); S = W.solve(DA, w0)
with torch.no_grad(): ls = np.concatenate([net(b)[0].numpy() for b in torch.tensor(XB).split(1 << 18)]).astype(np.float64)
q, L_ = W.STATE['q'], W.STATE['l']; ub, ix, H, g, t_ = W.blocks(DB['hour'], DB['r'], DB['cx'], DB['cy'], np.exp(-2 * ls)); wl = W.forward(ub.astype(np.float64), H, g, q * q, L_); ws, _, _ = W.smooth(ub.astype(np.float64), H, g, q * q, L_); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); keep = a['hour'] >= cut // 3600
o = dict(city=k, live=R.score(ub, wl, hr, ref, 'H')['r'], smooth=R.score(ub, ws, hr, ref, 'H')['r'], whole=R.score(a['hour'][keep], a['w'][keep], hr, ref, 'H')['r'], n=int(len(B['a']))); json.dump(o, open(f'{ROOT}/out/live_{k}.json', 'w')); print(o, flush=True)
