"""Time lost to a measured headwind on classic and on electric bikes: robust slope of the trip residual on the headwind of the weather stations, interval from resampled days.
usage: ebike_gain.py CACHE OUTDIR key"""
import sys, glob, json, numpy as np, pandas as pd, polars as pl
import data, wind as W, weather as WE
C, O, k = sys.argv[1:4]; data.C = C; D = []; yr = dict(dc=2023, sf=2023, bos=2024, chi=2023)[k]
for f in sorted(glob.glob(f'{C}/raw/e_{k}_*.zip')):
    for n, b in data.csvs(f): D.append(data.norm_new(data.read(b)).filter(pl.col('i').is_not_null() & pl.col('j').is_not_null() & (pl.col('i') != '') & (pl.col('j') != '')))
D = pl.concat(D).filter(pl.col('kind').is_in(['classic_bike', 'electric_bike', 'docked_bike'])).with_columns((pl.col('kind') == 'electric_bike').cast(pl.Int8).alias('mem')); z = data.region(D.select('t', 'dur', 'i', 'j', 'la', 'lo', 'lb', 'lp', 'mem'), k); del D
I = pd.read_csv(f'{C}/isd/isd-history.csv', dtype=str); I['la'] = pd.to_numeric(I.LAT, errors='coerce'); I['lo'] = pd.to_numeric(I.LON, errors='coerce'); I = I.dropna(subset=['la', 'lo']); d = np.hypot((I.lo - z['lon'].mean()) * np.cos(np.radians(z['lat'].mean())) * 111.32, (I.la - z['lat'].mean()) * 110.57); J = I.assign(d=d)[(d < 35) & (I.BEGIN <= f'{yr}0101') & (I.END >= f'{yr}1231')].sort_values('d')
lh = np.arange(z['t'].min() // 3600, z['t'].max() // 3600 + 1); utc = pd.to_datetime(lh * 3600, unit='s').tz_localize(WE.TZ[k], ambiguous=True, nonexistent='shift_forward').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype(np.int64) // 3600; S = []
for r in J.itertuples():
    if len(S) == 4: break
    q = [WE.one(C, f'{r.USAF}-{r.WBAN}', y) for y in (yr, yr + 1)]; t, u, v = [np.concatenate([a[i] for a in q]) for i in range(3)]
    if len(t) < 5000 or np.hypot(u, v).mean() < .3: continue
    s = pd.Series(np.arange(len(t)), t); s = s[~s.index.duplicated()]; ix = s.reindex(utc).values; ok = np.isfinite(ix); U = np.full((len(lh), 2), np.nan); i = ix[ok].astype(int); U[ok] = np.c_[u[i], v[i]]
    if ok.mean() > .8: S.append(U)
with np.errstate(all='ignore'): ref = np.nanmean(np.array(S), 0)
e = z['mem'] == 1; out = dict(city=k, year=yr, stations=len(S)); rg = np.random.default_rng(0); B = {}
for nm, q in (('classic', ~e), ('electric', e)):
    y = dict(z, **{c: z[c][q] for c in ('a', 'b', 't', 'dur', 'mem')}); y['mem'] = np.full(q.sum(), -1, np.int8); D = W.tide(W.baseline(y)[0]); w = ref[D['hour'] - lh[0]]; ok = np.isfinite(w).all(1) & (D['hour'] % 24 >= 8) & (D['hour'] % 24 < 20); w = w[ok] - w[ok].mean(0); hd = -(D['cx'][ok] * w[:, 0] + D['cy'][ok] * w[:, 1]); r = D['r'][ok]; day = D['hour'][ok] // 24; _, ih = np.unique(D['hour'][ok], return_inverse=True); nh = np.bincount(ih); rc = np.clip(r, -.5, .5); r0, h0 = r - (np.bincount(ih, rc) / nh)[ih], hd - (np.bincount(ih, hd) / nh)[ih]
    b, c = 0., np.median(r0)                                                  # one level per hour is taken out, as in the wind model
    for _ in range(12): s = r0 - c - b * h0; sg = 1.48 * np.median(np.abs(s)); g = np.minimum(1, 1.345 * sg / (np.abs(s) + 1e-9)); m, n = np.average(h0, weights=g), np.average(r0, weights=g); b = (g * (h0 - m) * (r0 - n)).sum() / (g * (h0 - m) ** 2).sum(); c = n - b * m
    u, ix = np.unique(day, return_inverse=True); T = np.stack([np.bincount(ix, v) for v in (g, g * h0, g * r0, g * h0 * r0, g * h0 ** 2)], 1); pick = np.random.default_rng(7).integers(0, len(u), (2000, len(u))); K = T[pick].sum(1); B[nm] = (K[:, 3] - K[:, 1] * K[:, 2] / K[:, 0]) / (K[:, 4] - K[:, 1] ** 2 / K[:, 0]); bn = np.array([0, 1, 2, 3, 4, 5, 6.5, 9]); cv = []
    for a_, b_ in zip(bn[:-1], bn[1:]):                                       # against the wind minus with the wind at the same speed
        p, q_ = (hd >= a_) & (hd < b_), (hd <= -a_) & (hd > -b_)
        if min(p.sum(), q_.sum()) > 500: se = 1.253 * np.sqrt(r[p].var() / p.sum() + r[q_].var() / q_.sum()); cv.append([float((hd[p].mean() - hd[q_].mean()) / 2), float(np.median(r[p]) - np.median(r[q_])), float(se), int(p.sum() + q_.sum())])
    out[nm] = dict(n=int(ok.sum()), a=float(b), lo=float(np.quantile(B[nm], .025)), hi=float(np.quantile(B[nm], .975)), curve=cv, speed=float(np.median(D['L'][ok] * 1000 / D['T'][ok]))); print(k, nm, {i: (v if i != 'curve' else len(v)) for i, v in out[nm].items()}, flush=True)
out['same_days'] = bool(True); q = B['electric'] / B['classic']; out['ratio'] = [out['electric']['a'] / out['classic']['a'], float(np.quantile(q, .025)), float(np.quantile(q, .975))]; print(k, 'ratio', out['ratio'], flush=True)
json.dump(out, open(f'{O}/ebikegain_{k}.json', 'w'))
