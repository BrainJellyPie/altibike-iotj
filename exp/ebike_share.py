"""Does the choice of an electric bike depend on the wind?  Change of the share of electric trips between the same docks with the headwind, interval from resampled days.
usage: ebike_share.py key"""
import os, sys, glob, json, numpy as np, pandas as pd, polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, weather as WE
C = f'{ROOT}/cache'; k = sys.argv[1]; data.C = C; D = []; yr = dict(dc=2023, sf=2023, bos=2024, chi=2023)[k]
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

h = z['t'] // 3600; a, b = z['a'].astype(np.int64), z['b'].astype(np.int64); dx, dy = z['x'][b] - z['x'][a], z['y'][b] - z['y'][a]; L = np.hypot(dx, dy); w = ref[h - lh[0]]; ok = np.isfinite(w).all(1) & (h % 24 >= 8) & (h % 24 < 20); p = (a * len(z['h']) + b)[ok]; h = h[ok]; w = w[ok] - w[ok].mean(0); hd = -(dx[ok] * w[:, 0] + dy[ok] * w[:, 1]) / L[ok]; e = (z['mem'][ok] == 1).astype(float); _, ip = np.unique(p, return_inverse=True); _, ih = np.unique(h, return_inverse=True)
def within(v):
    v = v - v.mean()
    for _ in range(8):
        for i in (ip, ih): v = v - (np.bincount(i, v) / np.bincount(i))[i]
    return v
E_, H_ = within(e), within(hd); d = h // 24; _, idd = np.unique(d, return_inverse=True); n1, n2 = np.bincount(idd, E_ * H_), np.bincount(idd, H_ * H_); g = np.random.default_rng(0).integers(0, len(n1), (2000, len(n1))); bs = n1[g].sum(1) / n2[g].sum(1); o = dict(city=k, n=int(len(e)), share=float(e.mean()), per_ms=float(n1.sum() / n2.sum()), ci=np.quantile(bs, [.025, .975]).tolist()); print(o, flush=True); json.dump(o, open(f'{ROOT}/out/share_{k}.json', 'w'))
