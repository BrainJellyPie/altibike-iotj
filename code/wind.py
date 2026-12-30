"""Hourly wind over a city from dock timestamps.  A wind blowing over a flat city slows and speeds riders like a tilt of the ground,
so every hour the solver looks for the tilt that explains the trips of that hour.

Trip k from dock i to dock j in hour t:   log T_k = mu_ij + c_t - g_k e_ij . w_t + noise,  noise ~ Student-t(0, sigma_k)
  mu_ij     expected log time of the directed pair (distance, dock effects, recovered terrain, partial pooling)
  sigma_k   noise scale of the trip from a small network trained on the trips themselves, without wind labels
  g_k       1 in the paper (option expo=True lets the network also learn the exposure of a trip to the wind)
  w_t       hourly tilt, an Ornstein-Uhlenbeck state smoothed forwards and backwards in time
"""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.sparse.linalg as sla, torch, torch.nn as nn

STATE = dict(q=.015, l=20., phi=1.)                    # prior size (log-time units), memory (hours), noise inflation; set on the design regions


def pace(z, it=4):
    """Rider pace by hour of week, week of the record and membership, estimated within directed pairs."""
    a, b = z['a'].astype(np.int64), z['b'].astype(np.int64); n = len(z['h']); l = np.log(z['dur'].astype(np.float64)); _, ix, c = np.unique(a * n + b, return_inverse=True, return_counts=True)
    t = z['t']; dow = ((t // 86400) + 3) % 7; hr = (t // 3600) % 24; F = [hr + 24 * np.where(dow >= 5, dow - 4, 0), (t - t.min()) // (7 * 86400), (z['mem'] + 1) * 24 + hr]; st = np.r_[0, np.cumsum(c)[:-1]] + (c - 1) // 2; adj = np.zeros(len(l)); med = l[np.lexsort((l, ix))][st][ix]
    for _ in range(it):
        r = np.clip(l - adj - med, -.6, .6)
        for f in F: m = np.bincount(f, r) / np.maximum(np.bincount(f), 1); adj += m[f]; r -= m[f]
        x = l - adj; med = x[np.lexsort((x, ix))][st][ix]
    return adj - adj.mean()


def baseline(z, h=None, k0=15., s0=np.inf):
    """Expected log time of every directed pair: distance curve + dock effects + climb, pooled with the pair's own trips."""
    a, b = z['a'].astype(np.int64), z['b'].astype(np.int64); n = len(z['h']); p = a * n + b; l = np.log(z['dur'].astype(np.float64)); o = np.lexsort((l, p)); u, st, c = np.unique(p[o], return_index=True, return_counts=True); lo = l[o]; med = (lo[st + (c - 1) // 2] + lo[st + c // 2]) / 2
    i, j = u // n, u % n; dx, dy = z['x'][j] - z['x'][i], z['y'][j] - z['y'][i]; L = np.hypot(dx, dy); lL = np.log(L); kn = np.quantile(lL, np.linspace(0, 1, 8)); Bs = np.stack([np.interp(lL, kn, np.eye(8)[q]) for q in range(8)], 1); m = len(u); R = np.arange(m)
    X = [sp.csr_matrix(Bs), sp.csr_matrix((np.ones(m), (R, i)), (m, n)), sp.csr_matrix((np.ones(m), (R, j)), (m, n))]; lam = [1e-3] * 8 + [2.] * (2 * n)
    if h is not None: s = (h[j] - h[i]) / (L * 1000); X.append(sp.csr_matrix(np.c_[s / (1 + np.abs(s) / s0), np.abs(s)] * 10)); lam += [1e-2] * 2
    X = sp.hstack(X).tocsr(); w = 1 / (1 / c + .35)
    for _ in range(3): th = sla.spsolve((X.T @ X.multiply(w[:, None]).tocsr() + sp.diags(lam)).tocsc(), X.T @ (w * med)); w = 1 / (1 / c + .35) / (1 + ((med - X @ th) / .4) ** 2)
    pr = X @ th; mu = (c * med + k0 * pr) / (c + k0) if np.isfinite(k0) else pr; ix = np.searchsorted(u, p); r = l - mu[ix]; q = np.abs(r) < .7
    return dict(r=r[q], cx=(dx / L)[ix][q], cy=(dy / L)[ix][q], L=L[ix][q], T=np.exp(mu[ix][q]), p=ix[q], hour=z['t'][q] // 3600, cnt=c[ix][q], mem=z['mem'][q], idx=np.where(q)[0]), dict(u=u, c=c, med=med, pred=pr, mu=mu)


def raw_residual(z, minn=20):
    """Residual to the plain pair median, the usual preprocessing; used by the comparison methods."""
    a, b = z['a'].astype(np.int64), z['b'].astype(np.int64); n = len(z['h']); p = a * n + b; l = np.log(z['dur'].astype(np.float64)); o = np.lexsort((l, p)); u, s, c = np.unique(p[o], return_index=True, return_counts=True); med = l[o][s + (c - 1) // 2]; ix = np.searchsorted(u, p); r = l - med[ix]; q = (c[ix] >= minn) & (np.abs(r) < .7)
    dx, dy = z['x'][b] - z['x'][a], z['y'][b] - z['y'][a]; L = np.hypot(dx, dy); return dict(r=r[q], cx=(dx / L)[q], cy=(dy / L)[q], L=L[q], p=ix[q], hour=z['t'][q] // 3600, cnt=c[ix][q], mem=z['mem'][q])


def blocks(key, r, cx, cy, w0, nu=3., it=6):
    """Student-t regression r ~ c - w.e in every block at once; returns the 2x2 information and vector of w after removing c."""
    u, ix = np.unique(key, return_inverse=True); B = len(u); X = (np.ones(len(ix)), -cx, -cy); w = w0.copy(); N = np.zeros((B, 3, 3)); y = np.zeros((B, 3))
    for _ in range(it):
        for i in range(3):
            y[:, i] = np.bincount(ix, w * X[i] * r, B)
            for j in range(i, 3): N[:, i, j] = N[:, j, i] = np.bincount(ix, w * X[i] * X[j], B)
        th = np.linalg.solve(N + 1e-6 * np.eye(3), y[..., None])[..., 0]; e = r - (th[ix, 0] + X[1] * th[ix, 1] + X[2] * th[ix, 2]); w = w0 * (nu + 1) / (nu + e * e * w0)
    return u, ix, N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9), y[:, 1:] - N[:, 1:, 0] * (y[:, :1] / (N[:, 0, :1] + 1e-9)), th


@nb.njit(cache=False)
def smooth(t, H, g, q, l):
    """Forward-backward smoothing of the hourly tilt; observations in information form. Returns mean, covariance, log evidence."""
    B = len(t); I = np.eye(2); mf = np.zeros((B, 2)); Pf = np.zeros((B, 2, 2)); mp = np.zeros((B, 2)); Pp = np.zeros((B, 2, 2)); a = np.ones(B); m = np.zeros(2); P = q * I; ll = 0.
    for b in range(B):
        if b > 0: a[b] = np.exp(-(t[b] - t[b - 1]) / l); m = a[b] * m; P = a[b] ** 2 * P + q * (1 - a[b] ** 2) * I
        mp[b] = m; Pp[b] = P; M = I + P @ H[b]; Pn = np.linalg.solve(M, P); r = g[b] - H[b] @ m; ll += -.5 * np.log(np.linalg.det(M)) + .5 * (r @ Pn @ r); m = m + Pn @ r; P = .5 * (Pn + Pn.T); mf[b] = m; Pf[b] = P
    ms = mf.copy(); Ps = Pf.copy()
    for b in range(B - 2, -1, -1): G = a[b + 1] * Pf[b] @ np.linalg.inv(Pp[b + 1]); ms[b] = mf[b] + G @ (ms[b + 1] - mp[b + 1]); Ps[b] = Pf[b] + G @ (Ps[b + 1] - Pp[b + 1]) @ G.T
    return ms, Ps, ll


@nb.njit(cache=False)
def forward(t, H, g, q, l):
    """Causal version of `smooth`: the estimate of an hour uses that hour and the past only."""
    B = len(t); I = np.eye(2); out = np.zeros((B, 2)); m = np.zeros(2); P = q * I
    for b in range(B):
        if b > 0: a = np.exp(-(t[b] - t[b - 1]) / l); m = a * m; P = a ** 2 * P + q * (1 - a ** 2) * I
        M = I + P @ H[b]; Pn = np.linalg.solve(M, P); m = m + Pn @ (g[b] - H[b] @ m); P = .5 * (Pn + Pn.T); out[b] = m
    return out


def dayclass(h): return (h % 24) + 24 * (((h // 24) + 3) % 7 >= 5)


def tide(D, k0=15.):
    """Remove commuter tides: slow or fast hours of single pairs, and the direction bias that every hour of the week shows on average."""
    h = D['hour']; part = np.digitize(h % 24, [6, 10, 15, 19]) + 5 * (((h // 24) + 3) % 7 >= 5); _, ix, c = np.unique(D['p'] * 10 + part, return_inverse=True, return_counts=True); m = np.bincount(ix, np.clip(D['r'], -.4, .4)) / (c + k0); r = D['r'] - m[ix]
    _, ix, _, _, th = blocks(dayclass(h), r, D['cx'], D['cy'], np.full(len(r), 25.)); return dict(D, r=r - (th[ix, 0] - D['cx'] * th[ix, 1] - D['cy'] * th[ix, 2]))


class TrustNet(nn.Module):
    """context of a trip -> (log noise scale, log wind exposure)"""
    def __init__(s, k, d=32): super().__init__(); s.f = nn.Sequential(nn.Linear(k, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2)); nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
    def forward(s, x): o = s.f(x); return -1.6 + 1.2 * torch.tanh(o[:, 0]), .7 * torch.tanh(o[:, 1])


def context(D):
    a = np.abs(D['r']); n = D['p'].max() + 1; c = np.bincount(D['p'], minlength=n); o = np.lexsort((a, D['p'])); st = np.r_[0, np.cumsum(c)[:-1]]; med = np.zeros(n); q = c > 0; med[q] = a[o][st[q] + (c[q] - 1) // 2]; mad = (med * c + 25 * .12) / (c + 25); hr = (D['hour'] % 24) * np.pi / 12; we = ((D['hour'] // 24) + 3) % 7 >= 5
    X = np.c_[np.log(mad[D['p']]) + 2.2, np.log(D['L']) - .5, np.log(D['T'] / D['L'] / 330), .3 * np.log(D['cnt']) - 1.5, D['mem'] == 1, D['mem'] == 0, np.sin(hr), np.cos(hr), np.sin(2 * hr), np.cos(2 * hr), we]; return X.astype(np.float32)


def train_trust(D, X, w, c, seed=0, n=400000, ep=6, expo=True):
    """Maximise the Student-t likelihood of the trips around the current tilt. No wind or height label enters."""
    torch.manual_seed(seed); r = np.random.default_rng(seed); q = r.choice(len(X), min(n, len(X)), replace=False); f = lambda v: torch.tensor(v[q].astype(np.float32)); x, e0, pj = f(X), f(D['r'] - c), f(-(D['cx'] * w[:, 0] + D['cy'] * w[:, 1])); old = torch.get_default_dtype(); torch.set_default_dtype(torch.float32)
    m = TrustNet(X.shape[1]); o = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-3); N = len(q); bs = 8192; T = ep * (N // bs + 1); sc = torch.optim.lr_scheduler.OneCycleLR(o, 1e-2, T); nu = 4.
    for _ in range(ep):
        for ix in torch.randperm(N).split(bs):
            ls, lg = m(x[ix]); g = torch.exp(lg) if expo else 1.; z = (e0[ix] - g * pj[ix]) * torch.exp(-ls); L = (ls + (nu + 1) / 2 * torch.log1p(z * z / nu)).mean() + (.05 * lg.mean() ** 2 if expo else 0.); o.zero_grad(); L.backward(); o.step(); sc.step()
    with torch.no_grad(): P = [m(b) for b in torch.tensor(X).split(1 << 18)]; ls, lg = torch.cat([p[0] for p in P]).numpy().astype(np.float64), torch.cat([p[1] for p in P]).numpy().astype(np.float64)
    torch.set_default_dtype(old); return np.exp(-2 * ls), np.exp(lg - lg.mean()) if expo else np.ones(len(ls)), m


def solve(D, w0, g=None, q=STATE['q'], l=STATE['l'], phi=STATE['phi'], smooth_=True):
    g = 1. if g is None else g; u, ix, H, v, th = blocks(D['hour'], D['r'], D['cx'] * g, D['cy'] * g, w0)
    if smooth_: W, P, ll = smooth(u.astype(np.float64), H / phi, v / phi, q * q, l)
    else: P = np.linalg.inv(H + np.eye(2) / q ** 2); W = (P @ v[..., None])[..., 0]; ll = 0.
    return dict(hour=u, w=W, P=P, ll=ll, c=th[:, 0], ix=ix)


def altibike_wind(z, h=None, trust=True, expo=False, tides=True, pooled=True, smooth_=True, rounds=2, seed=0, full=False, **st):
    """Whole wind pipeline for one region. h: recovered terrain used by the expected trip time."""
    D = baseline(z, h)[0] if pooled else raw_residual(z)
    if 'T' not in D: D['T'] = D['L'] * 330.
    if tides: D = tide(D)
    w0, g, m = np.full(len(D['r']), 25.), None, None; S = solve(D, w0, g, smooth_=smooth_, **st)
    if trust:
        X = context(D)
        for k in range(rounds): w0, g, m = train_trust(D, X, S['w'][S['ix']], S['c'][S['ix']], seed=seed, expo=expo); S = solve(D, w0, g, smooth_=smooth_, **st)
    return (S, D, w0, g, m) if full else S


def daily(hour, W, lo=8, hi=20):
    q = (hour % 24 >= lo) & (hour % 24 < hi); d, ix = np.unique(hour[q] // 24, return_inverse=True); n = np.bincount(ix); return d, np.stack([np.bincount(ix, W[q, i]) / n for i in range(2)], 1)
