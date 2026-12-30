"""Label-free comparison methods.  Terrain: rankings and potentials on the dock graph.  Wind: per-hour or per-day regressions of trip residuals on heading."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, numba as nb


# ------------------------------------------------------------------ terrain: one unscaled score per dock
def hodge(n, a, b, y, w):
    m = len(a); G = sp.csr_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[a, b])), (m, n)); x = sla.spsolve((G.T @ sp.diags(w) @ G + 1e-6 * w.mean() * sp.eye(n)).tocsc(), G.T @ (w * y)); return x - x.mean(), y - G @ x


def terrain_scores(p, minn=5):
    """p: pair statistics of terrain.pairstats. Slow i->j means j is higher; more trips j->i means j is higher."""
    n = p['n']; M = np.zeros((n, n)); M[p['i'], p['j']] = p['nf']; M[p['j'], p['i']] = p['nb']; q = (p['cf'] >= minn) & (p['cb'] >= minn); a, b = p['i'][q], p['j'][q]; w = 1 / (1 / p['cf'][q] + 1 / p['cb'][q]); dl = p['mf'][q] - p['mb'][q]
    dt = np.exp(p['qf'][q][:, 2]) - np.exp(p['qb'][q][:, 2]); fl = np.log((p['nb'][q] + 1) / (p['nf'][q] + 1)); o = {}
    o['Flow imbalance'] = np.log((M.sum(1) + 1) / (M.sum(0) + 1))
    P = (M + 1e-9) / (M + 1e-9).sum(1, keepdims=True); v = np.ones(n) / n
    for _ in range(300): v = .15 / n + .85 * v @ P
    o['PageRank'] = -np.log(v)
    d = M.sum(1) + M.sum(0); o['SpringRank'] = np.linalg.solve(np.diag(d) - (M + M.T) + 1e-3 * np.eye(n), M.sum(1) - M.sum(0))
    s = np.ones(n)
    for _ in range(300): s = (M.sum(1) + .1) / (((M + M.T) / (s[:, None] + s[None])).sum(1) + .1); s /= np.exp(np.log(s).mean())
    o['Bradley-Terry'] = np.log(s); o['Hodge flow potential'] = hodge(n, a, b, fl, w)[0]
    o['HodgeRank (minutes)'], e = hodge(n, a, b, dt, w); o['HodgeRank (log time)'] = hodge(n, a, b, dl, w)[0]; x = o['HodgeRank (minutes)'].copy()
    for _ in range(10): x, e = hodge(n, a, b, dt, w / (1 + (e / 60) ** 2))
    o['Robust HodgeRank'] = x; y = dl * p['L'][q]; x, e = hodge(n, a, b, y, w / p['L'][q] ** 2); wi = w / p['L'][q] ** 2                  # climb-weighted: slope x distance, weighted like slopes
    for _ in range(10): x, e = hodge(n, a, b, y, wi / np.maximum(np.abs(e) / p['L'][q], .02))
    o['L1 HodgeRank (slope)'] = x; H = np.zeros((n, n)); H[a, b] = dt; H = H - H.T; U, s_, V = np.linalg.svd(H); q2 = U[:, :2]; one = np.ones(n) / n ** .5; c = q2.T @ one; z = q2[:, 0] * c[1] - q2[:, 1] * c[0]; ref = o['Robust HodgeRank']; o['SVD ranking'] = z * np.sign(np.corrcoef(z, ref)[0, 1])
    T = np.exp(1j * np.pi * np.clip(H, -300, 300) / 300) * (H != 0); w_, v_ = np.linalg.eigh(T / np.maximum(np.sqrt(np.outer((H != 0).sum(1), (H != 0).sum(1))), 1)); an = np.angle(v_[:, -1]); k = np.argsort(an); g = np.sort(an); j = np.argmax(np.r_[np.diff(g), g[0] + 2 * np.pi - g[-1]]); r = (an - g[(j + 1) % n]) % (2 * np.pi); o['SyncRank'] = r * np.sign(np.corrcoef(r, ref)[0, 1])
    C = np.sign(H); S = .5 * (n * np.ones((n, n)) + C @ C.T); ev, evec = np.linalg.eigh(np.diag(S.sum(1)) - S); f = evec[:, 1]; o['SerialRank'] = f * np.sign(np.corrcoef(f, ref)[0, 1])
    return {k: v - v.mean() for k, v in o.items()}


# ------------------------------------------------------------------ wind: per-block estimates
def irls(key, D, f, it=8, ridge=0.):
    u, ix = np.unique(key, return_inverse=True); B = len(u); X = (np.ones(len(ix)), -D['cx'], -D['cy']); r = D['r']; w = np.ones(len(r)); N = np.zeros((B, 3, 3)); y = np.zeros((B, 3)); R = np.diag([1e-6, ridge + 1e-3, ridge + 1e-3])
    for _ in range(it):
        for i in range(3):
            y[:, i] = np.bincount(ix, w * X[i] * r, B)
            for j in range(i, 3): N[:, i, j] = N[:, j, i] = np.bincount(ix, w * X[i] * X[j], B)
        th = np.linalg.solve(N + R, y[..., None])[..., 0]
        if f is None: break
        w = f(np.abs(r - (th[ix, 0] + X[1] * th[ix, 1] + X[2] * th[ix, 2])))
    return u, th[:, 1:], N, y, np.bincount(ix, minlength=B)


def bayes_ridge(N, y, n, D, key, it=20):
    u, ix = np.unique(key, return_inverse=True); rr = np.bincount(ix, D['r'] ** 2); H = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); g = y[:, 1:] - N[:, 1:, 0] * y[:, :1] / (N[:, 0, :1] + 1e-9); s2 = rr - y[:, 0] ** 2 / np.maximum(n, 1); a, b = np.full(len(u), 100.), np.full(len(u), 25.)
    for _ in range(it):
        S = np.linalg.inv(a[:, None, None] * np.eye(2) + b[:, None, None] * H); m = b[:, None] * (S @ g[..., None])[..., 0]; gm = 2 - a * (S[:, 0, 0] + S[:, 1, 1]); a = np.clip((gm + 1e-3) / ((m ** 2).sum(1) + 1e-7), 1, 1e7); e = s2 - 2 * (m * g).sum(1) + np.einsum('bi,bij,bj->b', m, H, m); b = np.maximum(n - 1 - gm, 1) / np.maximum(e, 1e-3)
    return m


@nb.njit
def subset_fits(st, r, cx, cy, K, m, mode, seed):
    """mode 0: median of many small exact fits (Theil-Sen); mode 1: RANSAC with an inlier band of 0.1"""
    np.random.seed(seed); B = len(st) - 1; W = np.zeros((B, 2))
    for b in range(B):
        lo, n = st[b], st[b + 1] - st[b]
        if n < 8: continue
        est = np.zeros((K, 3)); best = -1; bw = np.zeros(3)
        for k in range(K):
            A = np.zeros((3, 3)); y = np.zeros(3)
            for _ in range(m):
                i = lo + np.random.randint(n); x = np.array([1., -cx[i], -cy[i]])
                for p in range(3):
                    y[p] += x[p] * r[i]
                    for q in range(3): A[p, q] += x[p] * x[q]
            for p in range(3): A[p, p] += 1e-3
            est[k] = np.linalg.solve(A, y)
            if mode == 1:
                c = 0; step = max(1, n // 400)
                for i in range(lo, lo + n, step): c += abs(r[i] - est[k, 0] + cx[i] * est[k, 1] + cy[i] * est[k, 2]) < .1
                if c > best: best = c; bw = est[k].copy()
        if mode == 0: W[b, 0] = np.median(est[:, 1]); W[b, 1] = np.median(est[:, 2])
        else:
            A = np.zeros((3, 3)); y = np.zeros(3)
            for i in range(lo, lo + n):
                if abs(r[i] - bw[0] + cx[i] * bw[1] + cy[i] * bw[2]) < .1:
                    x = np.array([1., -cx[i], -cy[i]])
                    for p in range(3):
                        y[p] += x[p] * r[i]
                        for q in range(3): A[p, q] += x[p] * x[q]
            for p in range(3): A[p, p] += 1e-3
            W[b] = np.linalg.solve(A, y)[1:]
    return W


def sectors(key, D, K=12, med=True):
    """median (or clipped mean) residual and count per heading sector"""
    u, ix = np.unique(key, return_inverse=True); s = np.floor((np.arctan2(D['cy'], D['cx']) + np.pi) / (2 * np.pi / K)).astype(int).clip(0, K - 1); k = ix * K + s; B = len(u); c = np.bincount(k, minlength=B * K)
    if med: o = np.lexsort((D['r'], k)); st = np.r_[0, np.cumsum(c)[:-1]]; v = np.zeros(B * K); q = c > 0; rs = D['r'][o]; v[q] = .5 * (rs[st[q] + (c[q] - 1) // 2] + rs[st[q] + c[q] // 2])
    else: v = np.bincount(k, np.clip(D['r'], -.4, .4), B * K) / np.maximum(c, 1)
    return u, v.reshape(B, K), c.reshape(B, K), (np.arange(K) + .5) * 2 * np.pi / K - np.pi


def wind_estimates(D, key):
    """name -> (block, 2) array of unsmoothed estimates, plus trips per block and least-squares normal equations"""
    o = {}; u, o['Least squares'], N, y, n = irls(key, D, None); o['Ridge'] = irls(key, D, None, ridge=25.)[1]; o['Bayesian ridge'] = bayes_ridge(N, y, n, D, key); o['Huber'] = irls(key, D, lambda e: np.minimum(1, .1 / (e + 1e-9)))[1]; o['Least absolute deviation'] = irls(key, D, lambda e: 1 / (e + .01))[1]
    o['Cauchy M-estimator'] = irls(key, D, lambda e: 1 / (1 + (e / .15) ** 2))[1]; o['Tukey biweight'] = irls(key, D, lambda e: np.where(e < .6, (1 - (e / .6) ** 2) ** 2, 0.))[1]; k = np.argsort(key, kind='stable'); st = np.r_[0, np.cumsum(n)]; a = [D[c][k].astype(np.float64) for c in ('r', 'cx', 'cy')]
    o['Theil-Sen (subset medians)'] = subset_fits(st, *a, 200, 12, 0, 0); o['RANSAC'] = subset_fits(st, *a, 60, 6, 1, 0); _, v, c, an = sectors(key, D); w = c.astype(float); X = np.stack([np.ones(12), -np.cos(an), -np.sin(an)], 1); A = np.einsum('bk,ki,kj->bij', w, X, X) + np.diag([1e-6, 1e-2, 1e-2]); o['Sector medians'] = np.linalg.solve(A, np.einsum('bk,ki,bk->bi', w, X, v)[..., None])[:, 1:, 0]
    m = (v * w).sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1); T = np.where(c > 0, v - m, 0.); T = T - T.mean(0); sw = np.sqrt(np.minimum(n, np.quantile(n, .9)))[:, None]; U, S, Vt = np.linalg.svd(T * sw, full_matrices=False); L = (U[:, :2] * S[:2]) @ Vt[:2] / np.maximum(sw, 1); o['Profile PCA'] = -np.c_[L @ np.cos(an), L @ np.sin(an)] / 6
    return u, o, n, N, y


def gauss_smooth(u, W, n, bw):
    """trip-weighted Gaussian average over neighbouring blocks (bw in block units, 0 = none)"""
    if bw == 0: return W
    R = int(np.ceil(3 * bw)); t0 = u.min(); T = u.max() - t0 + 1; A = np.zeros((T, 3)); A[u - t0, :2] = W * n[:, None]; A[u - t0, 2] = n; k = np.exp(-.5 * (np.arange(-R, R + 1) / bw) ** 2); S = np.stack([np.convolve(A[:, c], k, 'same') if T >= len(k) else np.convolve(A[:, c], k, 'full')[R:R + T] for c in range(3)], 1); return S[u - t0, :2] / np.maximum(S[u - t0, 2:], 1e-9)


def kernel_ls(u, N, y, bw):
    """least squares with Gaussian weights in time: neighbouring normal equations are averaged before solving"""
    H = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); g = y[:, 1:] - N[:, 1:, 0] * y[:, :1] / (N[:, 0, :1] + 1e-9); F = np.c_[H.reshape(len(u), 4), g]; t0 = u.min(); T = u.max() - t0 + 1; A = np.zeros((T, 6)); A[u - t0] = F
    if bw > 0: R = int(np.ceil(3 * bw)); k = np.exp(-.5 * (np.arange(-R, R + 1) / bw) ** 2); A = np.stack([np.convolve(A[:, c], k, 'full')[R:R + T] for c in range(6)], 1)
    A = A[u - t0]; return np.linalg.solve(A[:, :4].reshape(-1, 2, 2) + 1. * np.eye(2), A[:, 4:, None])[..., 0]


def feature_table(D, K=12):
    """hourly inputs of the supervised comparison models: heading profile (mean residual), counts, time of day"""
    u, v, c, an = sectors(D['hour'], D, K, med=False); m = (v * c).sum(1, keepdims=True) / np.maximum(c.sum(1, keepdims=True), 1); t0, T = u.min(), u.max() - u.min() + 1; F = np.zeros((T, 2 * K), np.float32); F[u - t0, :K] = np.where(c > 0, (v - m) * np.sqrt(c / (c + 10.)), 0) * 10; F[u - t0, K:] = np.log1p(c) / 3; return np.arange(t0, t0 + T), F
