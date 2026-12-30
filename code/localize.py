"""Where on the weather map do the bikes think they are?  Correlation of the recovered hourly wind with every station within a radius.
usage: localize.py CACHE MAINDIR OUT.json radius_km key..."""
import sys, json, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import data, weather as WE, refwind as R
C, M, O, rad = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); I = pd.read_csv(f'{C}/isd/isd-history.csv', dtype=str); I['la'] = pd.to_numeric(I.LAT, errors='coerce'); I['lo'] = pd.to_numeric(I.LON, errors='coerce'); I = I.dropna(subset=['la', 'lo']); out = {}
for k in sys.argv[5:]:
    a = np.load(f'{M}/main_{k}.npz'); la, lo = a['lat'].mean(), a['lon'].mean(); hr = a['hour']; y = pd.Timestamp(int(np.median(hr)) * 3600, unit='s').year; loc = pd.to_datetime(hr * 3600, unit='s'); utc = loc.tz_localize(WE.TZ[k], ambiguous=True, nonexistent='shift_forward').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype(np.int64) // 3600
    d = np.hypot((I.lo - lo) * np.cos(np.radians((I.la + la) / 2)) * 111.32, (I.la - la) * 110.57); J = I.assign(d=d)[(d < rad) & (I.BEGIN <= f'{y}0101') & (I.END >= f'{y}1231')].sort_values('d')
    if len(J) > 420: J = pd.concat([J[J.d < 150], J[J.d >= 150].sample(420 - (J.d < 150).sum(), random_state=0)])
    with ThreadPoolExecutor(4) as ex: Q = list(ex.map(lambda r: WE.one(C, f'{r.USAF}-{r.WBAN}', y), J.itertuples()))
    S = []
    for r, (t, u, v) in zip(J.itertuples(), Q):
        if len(t) < 4000 or np.hypot(u, v).mean() < .3: continue
        s = pd.Series(np.arange(len(t)), t); s = s[~s.index.duplicated()]; ix = s.reindex(utc).values; ok = np.isfinite(ix) & (hr % 24 >= 8) & (hr % 24 < 20)
        if ok.sum() < 1500: continue
        i = ix[ok].astype(int); S.append((float(r.la), float(r.lo), float(r.d), R.vcorr(a['w'][ok], np.c_[u[i], v[i]]), str(r._3)))
    out[k] = dict(lat=float(la), lon=float(lo), year=int(y), stations=S); json.dump(out, open(O, 'w')); b = max(S, key=lambda s: s[3]); print(k, y, len(S), 'best', b, 'nearest', S[0], flush=True)
