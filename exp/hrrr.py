"""10 m wind of the hourly 3 km weather analysis of the United States at the stations and at the docks.   usage: hrrr.py YEAR step key ..."""
import os, sys, io, json, time, urllib.request, numpy as np, pandas as pd, eccodes as ec
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = f'{ROOT}/cache'; y, step = int(sys.argv[1]), int(sys.argv[2]); K = [x for x in sys.argv[3:] if x[0] != '-']; PT = []; own = []
for k in K:
    f = np.load(f'{C}/wind_{k}.npz'); a = np.load(f'{ROOT}/results_main/main_{k}.npz')
    for la, lo in list(zip(f['lat'], f['lon'])) + [(a['lat'].mean(), a['lon'].mean())]: PT.append((float(la), float(lo))); own.append(k)
PT = np.array(PT); H = pd.date_range(f'{y}-01-01', f'{y}-12-31 23:00', freq='h'); H = H[np.isin(H.hour, [h % 24 for h in range(13, 26, step)])]; IX = {}
def get(u, rng=None, n=4):
    for t in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers=dict(Range=f'bytes={rng[0]}-{rng[1]}') if rng else {}), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 403): return None
            time.sleep(2)
        except Exception: time.sleep(2)
def one(h):
    b = f'https://s3.amazonaws.com/noaa-hrrr-bdp-pds/hrrr.{h:%Y%m%d}/conus/hrrr.t{h:%H}z.wrfsfcf00.grib2'; i = get(b + '.idx')
    if not i: return None
    L = [l.split(':') for l in i.decode().splitlines()]; j = [n for n, l in enumerate(L) if l[3] in ('UGRD', 'VGRD') and l[4] == '10 m above ground']
    if len(j) != 2: return None
    d = get(b, (int(L[j[0]][1]), int(L[j[1] + 1][1]) - 1 if j[1] + 1 < len(L) else int(L[j[1]][1]) + 3000000))
    if not d: return None
    out = []; o = 0
    while o < len(d) - 8 and len(out) < 2:
        n = int.from_bytes(d[o + 8:o + 16], 'big'); m = ec.codes_new_from_message(d[o:o + n]); v = ec.codes_get_values(m)
        if not IX:
            la, lo = ec.codes_get_array(m, 'latitudes'), ec.codes_get_array(m, 'longitudes'); lo = np.where(lo > 180, lo - 360, lo); IX['i'] = np.stack([np.argsort((la - p) ** 2 + ((lo - q) * np.cos(np.radians(p))) ** 2)[:4] for p, q in PT])
        out.append(v[IX['i']].mean(1).astype(np.float32)); ec.codes_release(m); o += n
    return np.stack(out, 1) if len(out) == 2 else None
t0 = time.time(); A = [one(H[0])]; print('first', A[0] is not None, round(time.time() - t0, 1), 'files', len(H), flush=True); t0 = time.time()
with ThreadPoolExecutor(8) as ex: R = list(ex.map(one, H[1:33] if '--test' in sys.argv else H[1:]))
A += R; print('time', round(time.time() - t0), 'missing', sum(r is None for r in A), flush=True); ok = [i for i, r in enumerate(A) if r is not None]; np.savez_compressed(f'{ROOT}/out/hrrr_{y}.npz', utc=(H[ok].values.astype('datetime64[s]').astype(np.int64) // 3600), w=np.stack([A[i] for i in ok]), key=np.array(own), lat=PT[:, 0], lon=PT[:, 1])
