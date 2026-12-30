"""Terrain from dock timestamps: pair statistics, force-balance solver.

Notation   h (m) height of each dock, L (m) straight distance of a pair, s = (h_j - h_i) / L mean slope
  time     log T_ij - log T_ji = 2 b s + noise                             (riders lose time uphill and gain time downhill)
  demand   log n_ji / n_ij     = g (h_j - h_i) + noise                      (bikes are ridden downhill more often than uphill)
"""
import numpy as np

LS, AMP = (.5, 1., 2., 4.), (4., 8., 16., 32., 48.)
PHYS = dict(b=7., s0=np.inf, g=.013, tau=.05, sig=.25, tf=1.2, nu=4.)


def pairstats(z, f=.4, win=.5, sel=None):
    """Per unordered pair and direction: trips n, trips near the typical time c, their mean log time m, and quantiles q."""
    a, b, d = z['a'].astype(np.int64), z['b'].astype(np.int64), np.log(z['dur'].astype(np.float64))
    if sel is not None: a, b, d = a[sel], b[sel], d[sel]
    n = len(z['h']); p = a * n + b; o = np.lexsort((d, p)); u, s, c = np.unique(p[o], return_index=True, return_counts=True); dd = d[o]; g = np.repeat(np.arange(len(u)), c)
    q = lambda f_: (lambda x: dd[s + np.floor(x).astype(int)] * (1 - x % 1) + dd[np.minimum(s + np.floor(x).astype(int) + 1, s + c - 1)] * (x % 1))(f_ * (c - 1)); ctr = q(f)
    ok = np.abs(dd - ctr[g]) < win; cnt = np.bincount(g[ok], minlength=len(u)); mu = np.bincount(g[ok], dd[ok], len(u)) / np.maximum(cnt, 1); Q = np.stack([q(.1), q(.25), q(.5), q(.75)], 1)
    i, j = u // n, u % n; und = np.where(i < j, i * n + j, j * n + i); U, ix = np.unique(und, return_inverse=True); m = len(U); out = dict(n=n, i=U // n, j=U % n, x=z['x'], y=z['y'], h=z['h'] - z['h'].mean())
    out['L'] = np.hypot(z['x'][out['j']] - z['x'][out['i']], z['y'][out['j']] - z['y'][out['i']]) * 1000
    for nm, D in (('f', i < j), ('b', i > j)):
        for ky, v in (('c', cnt), ('m', mu), ('n', c)): w = np.zeros(m); w[ix[D]] = v[D]; out[ky + nm] = w
        w = np.zeros((m, 4)); w[ix[D]] = Q[D]; out['q' + nm] = w
    return out


def kern(x, y, l):
    D = np.sqrt((x[:, None] - x[None]) ** 2 + (y[:, None] - y[None]) ** 2); u = D * np.sqrt(3) / l; return (1 + u) * np.exp(-u)


def lap(n, i, j, w, y):
    A = np.zeros((n, n)); np.add.at(A, (i, j), -w); A = A + A.T; A[np.arange(n), np.arange(n)] -= A.sum(1); return A, np.bincount(j, w * y, n) - np.bincount(i, w * y, n)


def physical(p, minc=2, it=10, flow=True, time_=True, prior=True, robust=True, full=False, **kw):
    """Force-balance solver. The amplitude and length of the terrain prior maximise the evidence, so no height is used."""
    c = {**PHYS, **kw}; b, s0, g, tau, sig, tf, nu = [c[k] for k in ('b', 's0', 'g', 'tau', 'sig', 'tf', 'nu')]; n = p['n']; q = (p['cf'] >= minc) & (p['cb'] >= minc); i, j, L = p['i'][q], p['j'][q], p['L'][q]
    dl = p['mf'][q] - p['mb'][q]; v0 = 2 * tau ** 2 + sig ** 2 * (1 / p['cf'][q] + 1 / p['cb'][q]); fi, fj = p['i'], p['j']; fy = np.log((p['nb'] + .5) / (p['nf'] + .5)); fv = 1 / (p['nf'] + .5) + 1 / (p['nb'] + .5) + tf ** 2
    h = np.zeros(n); Ks = {l: kern(p['x'], p['y'], l) for l in LS}; hyp = (8., 1.); K = 64 * Ks[1.] + 100. if prior else 1e4 * np.eye(n)
    for t in range(it):
        A = np.zeros((n, n)); r = np.zeros(n)
        if time_:
            s = (h[j] - h[i]) / L; F = 2 * b * s / (1 + np.abs(s) / s0); dF = 2 * b / (1 + np.abs(s) / s0) ** 2 / L; e = dl - F; w = (nu + 1) / (nu + e ** 2 / v0) / v0 if robust else 1 / v0; A1, r1 = lap(n, i, j, w * dF ** 2, e / dF + h[j] - h[i]); A += A1; r += r1
        if flow:
            e = fy - g * (h[fj] - h[fi]); w = ((nu + 1) / (nu + e ** 2 / fv) if robust else 1.) / fv * g * g; A1, r1 = lap(n, fi, fj, w, fy / g); A += A1; r += r1
        if prior and t in (2, 5, 8):
            best = -np.inf
            for l in LS:
                for am in AMP:
                    Kt = am ** 2 * Ks[l] + 100.; B = np.eye(n) + Kt @ A; ev = .5 * r @ np.linalg.solve(B, Kt @ r) - .5 * np.linalg.slogdet(B)[1]
                    if ev > best: best, hyp = ev, (am, l)
            K = hyp[0] ** 2 * Ks[hyp[1]] + 100.
        h = np.linalg.solve(np.eye(n) + K @ A, K @ r); h -= h.mean()
    if not full: return h
    C = np.linalg.solve(np.eye(n) + K @ A, K); P = np.eye(n) - 1. / n; return h, hyp, np.sqrt(np.diag(P @ C @ P))


def score(h, t):
    t = t - t.mean(); h = h - h.mean(); return dict(rmse=float(np.sqrt(np.mean((h - t) ** 2))), r=float(np.corrcoef(h, t)[0, 1]) if h.std() > 1e-9 else 0., mae=float(np.mean(np.abs(h - t))), slope=float((h @ t) / (h @ h + 1e-9)))


def subsample(z, frac, keep, seed):
    r = np.random.default_rng(seed); n = len(z['h']); k = np.ones(n, bool)
    if keep < 1:                                                                # a compact part of the city, not a random thinning
        c = r.integers(n); d = np.hypot(z['x'] - z['x'][c], z['y'] - z['y'][c]); k = d <= np.quantile(d, keep)
    q = k[z['a']] & k[z['b']] & (r.random(len(z['a'])) < frac); mp = -np.ones(n, int); mp[k] = np.arange(k.sum()); o = {c: z[c][q] for c in ('t', 'dur', 'mem')}; o['a'] = mp[z['a'][q]].astype(np.int16); o['b'] = mp[z['b'][q]].astype(np.int16)
    for c in ('lat', 'lon', 'x', 'y', 'h', 'ids'): o[c] = z[c][k]
    return o
