"""Does the wind still show when the fleet turns electric?  Hourly wind from equal numbers of classic and electric trips of the same docks.
usage: ebike_wind.py CACHE OUTDIR key"""
import sys, glob, json, numpy as np, pandas as pd, polars as pl
import data, wind as W, refwind as R, weather as WE
C, O, k = sys.argv[1:4]; data.C = C; D = []; yr = dict(dc=2023, sf=2023, bos=2024, chi=2023)[k]
for f in sorted(glob.glob(f'{C}/raw/e_{k}_*.zip')):
    for n, b in data.csvs(f): D.append(data.norm_new(data.read(b)).filter(pl.col('i').is_not_null() & pl.col('j').is_not_null() & (pl.col('i') != '') & (pl.col('j') != '')))
D = pl.concat(D).filter(pl.col('kind').is_in(['classic_bike', 'electric_bike', 'docked_bike'])).with_columns((pl.col('kind') == 'electric_bike').cast(pl.Int8).alias('mem')); z = data.region(D.select('t', 'dur', 'i', 'j', 'la', 'lo', 'lb', 'lp', 'mem'), k); del D
w = np.load(f'{C}/wind_{k}.npz'); I = pd.read_csv(f'{C}/isd/isd-history.csv', dtype=str); I['la'] = pd.to_numeric(I.LAT, errors='coerce'); I['lo'] = pd.to_numeric(I.LON, errors='coerce'); I = I.dropna(subset=['la', 'lo']); d = np.hypot((I.lo - z['lon'].mean()) * np.cos(np.radians(z['lat'].mean())) * 111.32, (I.la - z['lat'].mean()) * 110.57); J = I.assign(d=d)[(d < 35) & (I.BEGIN <= f'{yr}0101') & (I.END >= f'{yr}1231')].sort_values('d')
lh = np.arange(z['t'].min() // 3600, z['t'].max() // 3600 + 1); utc = pd.to_datetime(lh * 3600, unit='s').tz_localize(WE.TZ[k], ambiguous=True, nonexistent='shift_forward').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype(np.int64) // 3600; S = []
for r in J.itertuples():
    if len(S) == 4: break
    q = [WE.one(C, f'{r.USAF}-{r.WBAN}', y) for y in (yr, yr + 1)]; t, u, v = [np.concatenate([a[i] for a in q]) for i in range(3)]
    if len(t) < 5000 or np.hypot(u, v).mean() < .3: continue
    s = pd.Series(np.arange(len(t)), t); s = s[~s.index.duplicated()]; ix = s.reindex(utc).values; ok = np.isfinite(ix); U = np.full((len(lh), 2), np.nan); i = ix[ok].astype(int); U[ok] = np.c_[u[i], v[i]]
    if ok.mean() > .8: S.append(U)
with np.errstate(all='ignore'): ref = np.nanmean(np.array(S), 0)
e = z['mem'] == 1; r = np.random.default_rng(0); m = int(min(e.sum(), (~e).sum())); out = dict(city=k, year=yr, n=m, stations=len(S), share=float(e.mean()))
for nm, q in (('classic', ~e), ('electric', e)):
    ix = np.sort(r.choice(np.where(q)[0], m, replace=False)); y = dict(z, **{c: z[c][ix] for c in ('a', 'b', 't', 'dur', 'mem')}); y['mem'] = np.full(m, -1, np.int8); F = W.altibike_wind(y); out[nm] = dict(H=R.score(F['hour'], F['w'], lh, ref, 'H'), D=R.score(F['hour'], F['w'], lh, ref, 'D')); print(k, nm, m, {u: (round(out[nm][u]['r'], 3), round(out[nm][u]['gain'] * 1e3, 2)) for u in 'HD'}, flush=True)
json.dump(out, open(f'{O}/ebikewind_{k}.json', 'w'))
