"""Hourly surface wind from the public Integrated Surface Database, in local time of each region.  Used only for scoring.
usage: python weather.py CACHE radius_km max_stations out_prefix [key ...]     ->  cache/<out_prefix>_<key>.npz
"""
import sys, os, time, gzip, urllib.request, urllib.error, warnings
import numpy as np, pandas as pd
from data import DESIGN, HELD, NAMES, load
warnings.filterwarnings('ignore')
TZ = dict(sf='America/Los_Angeles', eb='America/Los_Angeles', sj='America/Los_Angeles', pdx='America/Los_Angeles', bos='America/New_York', dc='America/New_York', jc='America/New_York', nyc='America/New_York', cmh='America/New_York',
          chi='America/Chicago', msp='America/Chicago', lon='Europe/London', mtl='America/Toronto', mex='America/Mexico_City', bue='America/Argentina/Buenos_Aires')


def one(C, sid, y):
    """(utc hour, u, v) of one station-year; u and v point where the wind blows TO."""
    p = f'{C}/isd/{sid}-{y}.npz'
    if os.path.exists(p): z = np.load(p); return z['t'], z['u'], z['v']
    for attempt in range(5):
        try: raw = gzip.decompress(urllib.request.urlopen(f'https://s3.amazonaws.com/noaa-isd-pds/data/{y}/{sid}-{y}.gz', timeout=60).read()).decode(errors='ignore'); break
        except urllib.error.HTTPError as e:
            if e.code == 404: raw = ''; break
            time.sleep(3)
        except Exception: time.sleep(3)
    else: raise RuntimeError(f'no download {sid} {y}')
    T, U, V = [], [], []
    for l in raw.splitlines():
        if l[41:46] not in ('FM-15', 'FM-12', 'FM-13') or l[65:69] == '9999' or l[69] in '2367': continue
        s = int(l[65:69]) / 10; d = l[60:63]
        if d == '999':
            if s > 0: continue                       # variable direction: no usable vector
            d = '0'
        T.append(l[15:27]); r = np.radians(int(d)); U.append(-s * np.sin(r)); V.append(-s * np.cos(r))
    t = (pd.to_datetime(pd.Series(T), format='%Y%m%d%H%M').values.astype('datetime64[s]').astype(np.int64) if T else np.zeros(0, np.int64))
    h = (t + 1800) // 3600; g = pd.DataFrame(dict(h=h, u=U, v=V)).groupby('h').mean(); t, u, v = g.index.values.astype(np.int64), g.u.values.astype(np.float32), g.v.values.astype(np.float32)
    np.savez_compressed(p, t=t, u=u, v=v); return t, u, v


def main():
    C, R, M, pre = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; keys = sys.argv[5:] or DESIGN + HELD
    I = pd.read_csv(f'{C}/isd/isd-history.csv', dtype=str); I.columns = [c.strip() for c in I.columns]; I['la'] = pd.to_numeric(I.LAT, errors='coerce'); I['lo'] = pd.to_numeric(I.LON, errors='coerce'); I = I.dropna(subset=['la', 'lo'])
    for k in keys:
        o = f'{C}/{pre}_{k}.npz'
        if os.path.exists(o): continue
        c = load(C, k); la, lo = c['lat'].mean(), c['lon'].mean(); t0, t1 = c['t'].min(), c['t'].max(); yrs = range(pd.Timestamp(t0, unit='s').year, pd.Timestamp(t1 + 86400, unit='s').year + 1)
        d = np.hypot((I.lo - lo) * np.cos(np.radians(la)) * 111.32, (I.la - la) * 110.57); J = I.assign(d=d)[(d < R) & (I.BEGIN <= f'{yrs[0]}1231') & (I.END >= f'{yrs[-1]}0101')].sort_values('d'); S = []
        lh = np.arange(t0 // 3600, t1 // 3600 + 1); utc = pd.to_datetime(lh * 3600, unit='s').tz_localize(TZ[k], ambiguous=True, nonexistent='shift_forward').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype(np.int64) // 3600
        for _, r in J.iterrows():
            if len(S) >= M: break
            q = [one(C, f'{r.USAF}-{r.WBAN}', y) for y in yrs]; t, u, v = [np.concatenate([a[i] for a in q]) for i in range(3)]
            if len(t) == 0: continue
            s = pd.Series(np.arange(len(t)), t); s = s[~s.index.duplicated()]; ix = s.reindex(utc).values; ok = np.isfinite(ix); U = np.full(len(lh), np.nan, np.float32); V = U.copy(); U[ok] = u[ix[ok].astype(int)]; V[ok] = v[ix[ok].astype(int)]
            day = ok & np.isin(lh % 24, range(8, 20)); cov = day.sum() / np.isin(lh % 24, range(8, 20)).sum()
            if cov < .8 or np.nanmean(np.hypot(U, V)) < .3: continue      # too many gaps, or a station that only reports zeros
            S.append((r['STATION NAME'], r.la, r.lo, r.d, cov, U, V))
        np.savez_compressed(o, hour=lh, name=np.array([s[0] for s in S]), lat=np.array([s[1] for s in S]), lon=np.array([s[2] for s in S]), d=np.array([s[3] for s in S]), cov=np.array([s[4] for s in S]), u=np.array([s[5] for s in S]), v=np.array([s[6] for s in S]))
        print(f'{NAMES[k]:14s}', len(S), [(s[0], round(s[3], 1), round(s[4], 2), round(float(np.nanmean(np.hypot(s[5], s[6]))), 1)) for s in S[:6]], flush=True)


if __name__ == '__main__': main()
