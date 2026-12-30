"""Does the wind from bikes add to other stations?  The wind at a station of the city is predicted from up to 150 stations 50 to 500 km away (ridge regression), with or without one other station of the city and the bikes; the stations also enter with averages over the neighboring hours, and the bikes of other weeks serve as a control; fitted in the even weeks, tested in the odd weeks.
usage: regional.py key"""
import os, sys, json, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import weather as WE, refwind as R
C = f'{ROOT}/cache'; k = sys.argv[1]; I = pd.read_csv(f'{C}/isd/isd-history.csv', dtype=str); I['la'] = pd.to_numeric(I.LAT, errors='coerce'); I['lo'] = pd.to_numeric(I.LON, errors='coerce'); I = I.dropna(subset=['la', 'lo'])
a = np.load(f'{ROOT}/results_main/main_{k}.npz'); la, lo = a['lat'].mean(), a['lon'].mean(); hb = a['hour']; yb = pd.to_datetime(hb * 3600, unit='s').year.values; y = int(pd.Series(yb).value_counts().index[0]); s_ = (yb == y) & (hb % 24 >= 8) & (hb % 24 < 20); hb, wb = hb[s_], a['w'][s_].astype(float)
utc = pd.to_datetime(hb * 3600, unit='s').tz_localize(WE.TZ[k], ambiguous=True, nonexistent='shift_forward').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype(np.int64) // 3600
d = np.hypot((I.lo - lo) * np.cos(np.radians((I.la + la) / 2)) * 111.32, (I.la - la) * 110.57); J = I.assign(d=d)[(d > 50) & (d < 500) & (I.BEGIN <= f'{y}0101') & (I.END >= f'{y}1231')].sort_values('d').head(220)
with ThreadPoolExecutor(8) as ex: Q = list(ex.map(lambda r: WE.one(C, f'{r.USAF}-{r.WBAN}', y), J.itertuples()))
P, D = [], []
def smo(t, X, at, sig):
    h0 = t.min(); n = int(t.max() - h0 + 1); A = np.zeros((n, 2)); m = np.zeros(n); i = (t - h0).astype(int); ok = np.isfinite(X).all(1); A[i[ok]] = X[ok]; m[i[ok]] = 1.; g = np.exp(-.5 * (np.arange(-4 * sig, 4 * sig + 1) / sig) ** 2); f = lambda v: np.convolve(v, g, 'same') if n >= len(g) else v; w = f(m); Y = np.stack([f(A[:, c]) for c in (0, 1)], 1) / np.maximum(w, 1e-9)[:, None]; Y[w < .3 * g.sum()] = np.nan; q = (at - h0).astype(int); o = np.full((len(at), 2), np.nan); k_ = (q >= 0) & (q < n); o[k_] = Y[q[k_]]; return o
for r, (t, u, v) in zip(J.itertuples(), Q):
    if len(t) < 3000 or np.hypot(u, v).mean() < .3 or len(P) >= 150: continue
    s = pd.Series(np.arange(len(t)), t); s = s[~s.index.duplicated()]; ix = s.reindex(utc).values; ok = np.isfinite(ix)
    if ok.mean() < .8: continue
    X = np.full((len(utc), 2), np.nan); X[ok] = np.c_[u, v][ix[ok].astype(int)]; P.append(np.c_[X, smo(t, np.c_[u, v].astype(float), utc, 3)]); D.append(r.d)
P = np.concatenate(P, 1); e = (hb // 168) % 2 == 0; m = np.nanmean(P[e], 0); P = np.where(np.isfinite(P), P - m, 0.); P /= P[e].std(0) + 1e-9; f = np.load(f'{C}/wind_{k}.npz'); hr = f['hour']; ix = np.searchsorted(hr, hb); Sf = np.stack([f['u'], f['v']], -1).astype(float); St = Sf[:, ix]; Ss = [np.concatenate([smo(hr, Sf[j], hb, g_) for g_ in (1, 3, 8)], 1) for j in range(len(Sf))]; wk = hb // 168; fold = (wk // 2) % 4; sb = wb[e].std(0)
def solve(X, Y, lam, free):
    A = X.T @ X; g = np.full(len(A), lam); g[-free:] = 1e-6 * len(X); return np.linalg.solve(A + np.diag(g), X.T @ Y)
def pred(X, Y, tr, free):                                   # penalty on the distant stations chosen within the fitting weeks
    best, bl = np.inf, None
    for lam in (100., 300., 1e3, 3e3, 1e4, 3e4, 1e5):
        er = 0.
        for q in range(4): t_ = tr & (fold != q); v_ = tr & (fold == q); er += ((Y[v_] - X[v_] @ solve(X[t_], Y[t_], lam, free)) ** 2).sum()
        if er < best: best, bl = er, lam
    return X @ solve(X[tr], Y[tr], bl, free), bl
nw = wk.max() - wk.min() + 1; names = ('mean', 'regional', 'regional+bikes', 'regional+station', 'regional+station+bikes', 'station', 'station+bikes', 'bikes', 'station+other', 'regional+station+other'); E = {n: np.zeros(nw) for n in names}; Nn = np.zeros(nw); E1 = {n: np.zeros(nw) for n in names[:2]}; one = np.ones((len(hb), 1)); lam_ = []
for i in range(len(St)):
    for j in range(len(St)):
        if i == j and len(St) > 1: continue
        ok = np.isfinite(St[i]).all(1) & np.isfinite(St[j]).all(1) & np.isfinite(wb).all(1); Y = np.where(np.isfinite(St[i]), St[i], 0.); sj = np.c_[St[j], Ss[j]]; ok &= np.isfinite(sj).all(1); sj = np.where(np.isfinite(sj), sj, 0.); tr = ok & e; te = ok & ~e; B = wb / sb; Bo = np.roll(B, len(B) // 2, 0); F = {'regional': [P, one], 'regional+bikes': [P, one, B], 'regional+station': [P, one, sj], 'regional+station+bikes': [P, one, sj, B], 'station': [one, sj], 'station+bikes': [one, sj, B], 'bikes': [one, B], 'mean': [one], 'station+other': [one, sj, Bo], 'regional+station+other': [P, one, sj, Bo]}
        for n, Z in F.items():
            if len(St) < 2 and 'station' in n: continue
            X = np.concatenate(Z, 1); fr = X.shape[1] - (P.shape[1] if 'regional' in n else 0)
            if 'regional' in n: yh, bl = pred(X, Y, tr, fr); lam_.append(bl)
            else: yh = X @ np.linalg.lstsq(X[tr], Y[tr], rcond=None)[0]
            E[n] += np.bincount(wk[te] - wk.min(), ((Y - yh)[te] ** 2).sum(1), nw)
        Nn += np.bincount(wk[te] - wk.min(), minlength=nw)
w = np.where(Nn > 0)[0]; g = np.random.default_rng(0).integers(0, len(w), (4000, len(w))); al = np.arange(len(w)); rm = lambda n, b: np.sqrt(E[n][w][b].sum(-1) / Nn[w][b].sum(-1)); o = dict(city=k, year=y, stations=len(D), dist=[float(min(D)), float(np.median(D)), float(max(D))], weeks=int(len(w)), rmse={n: float(rm(n, al)) for n in names if E[n].sum() > 0}, red={}, lam=float(np.median(lam_)))
for x, y_ in (('regional', 'regional+bikes'), ('regional+station', 'regional+station+bikes'), ('station', 'station+bikes'), ('station', 'station+other'), ('regional+station', 'regional+station+other')):
    if E[x].sum() > 0: b = 1 - rm(y_, g) / rm(x, g); o['red'][y_] = [float(1 - rm(y_, al) / rm(x, al)), *np.quantile(b, [.025, .975]).tolist()]
json.dump(o, open(f'{ROOT}/out/reg2_{k}.json', 'w')); print(k, y, len(D), np.round(o['dist']), {a_: round(b, 2) for a_, b in o['rmse'].items()}, {a_: np.round(np.array(b) * 100, 1).tolist() for a_, b in o['red'].items()}, 'lam', o['lam'], flush=True)
