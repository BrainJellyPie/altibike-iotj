"""Turn the public trip files of fifteen bike-share regions into one compact format.

Every region becomes  cache/city_<key>.npz  with
  trips    a, b (dock index), t (local start time, seconds since 1970), dur (seconds), mem (1 member, 0 casual, -1 unknown)
  docks    lat, lon, x, y (km), h (surveyed ground height in metres, used only for scoring and for training on OTHER cities)
Docks with few trips, with an erroneous height, or with few two-way rides to the largest group of docks are left out (region, network).

Design regions (method and constants were chosen here): sf eb bos dc jc nyc
Held-out regions: chi msp pdx cmh sj lon mtl mex bue

usage: python data.py CACHE [key ...]
"""
import sys, os, re, glob, gzip, io, zipfile, urllib.request
import numpy as np, pandas as pd, polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

NAMES = dict(sf='San Francisco', eb='East Bay', bos='Boston', dc='Washington', jc='Jersey City', nyc='New York', chi='Chicago', msp='Minneapolis', pdx='Portland',
             cmh='Columbus', sj='San Jose', lon='London', mtl='Montreal', mex='Mexico City', bue='Buenos Aires')
DESIGN = ['sf', 'eb', 'bos', 'dc', 'jc', 'nyc']
HELD = ['chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue']
MINTRIPS = dict(jc=300, cmh=300, sj=300, pdx=300, msp=300)
C = None


def elev(lat, lon, T={}):
    """Bilinear ground height from the public one-arc-second terrain tiles."""
    out = []
    for a, o in zip(lat, lon):
        k = (int(np.floor(a)), int(np.floor(o)))
        if k not in T:
            n = f"{'N' if k[0] >= 0 else 'S'}{abs(k[0]):02d}"; m = f"{'E' if k[1] >= 0 else 'W'}{abs(k[1]):03d}"; p = f'{C}/{n}{m}.hgt.gz'
            if not os.path.exists(p):
                urllib.request.urlretrieve(f'https://s3.amazonaws.com/elevation-tiles-prod/skadi/{n}/{n}{m}.hgt.gz', p + '.part'); os.rename(p + '.part', p)
            T[k] = np.frombuffer(gzip.open(p).read(), '>i2').reshape(3601, 3601).astype(float)
        r, c = (k[0] + 1 - a) * 3600, (o - k[1]) * 3600; i, j = min(int(r), 3599), min(int(c), 3599); fr, fc = r - i, c - j; t = T[k]
        out.append(t[i, j] * (1 - fr) * (1 - fc) + t[i + 1, j] * fr * (1 - fc) + t[i, j + 1] * (1 - fr) * fc + t[i + 1, j + 1] * fr * fc)
    return np.array(out)


def csvs(p):
    """All CSV members of a zip file (one level of nesting) as raw bytes."""
    if p.endswith('.csv'): yield p, open(p, 'rb').read(); return
    z = zipfile.ZipFile(p)
    for n in z.namelist():
        if '__MACOSX' in n: continue
        if n.endswith('.csv'): yield n, z.read(n)
        elif n.endswith('.zip'):
            y = zipfile.ZipFile(io.BytesIO(z.read(n)))
            for m in y.namelist():
                if m.endswith('.csv') and '__MACOSX' not in m: yield m, y.read(m)


def read(b): return pl.read_csv(b, infer_schema_length=0, truncate_ragged_lines=True, encoding='utf8-lossy')


def stamp(c):
    """Local wall-clock text to seconds since 1970 for the formats found in the files."""
    s = pl.col(c).str.strip_chars().str.replace(r'\.\d+$', '')
    f = ['%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M']
    return pl.coalesce([s.str.to_datetime(x, strict=False) for x in f]).dt.epoch('s')


def f64(c): return pl.col(c).str.replace_all(',', '').cast(pl.Float64, strict=False)


def norm(D):
    """One table with columns t dur i j la lo lb lp mem from any of the North American schemas."""
    D = D.rename({c: re.sub(r'[^a-z0-9]+', '_', c.strip().lower()).strip('_') for c in D.columns}); K = set(D.columns)
    def pick(*o): return next((c for c in o if c in K), None)
    t0 = pick('start_time', 'starttime', 'start_date', 'start_time_and_date', '01_rental_details_local_start_time'); t1 = pick('end_time', 'stoptime', 'stop_time', 'end_date', 'stop_time_and_date', '01_rental_details_local_end_time')
    du = pick('tripduration', 'trip_duration', 'duration_sec', 'duration', '01_rental_details_duration_in_seconds_uncapped')
    i = pick('start_station_id', 'from_station_id', 'start_station_number', '03_rental_start_station_id'); j = pick('end_station_id', 'to_station_id', 'stop_station_id', 'end_station_number', '02_rental_end_station_id')
    u = pick('usertype', 'user_type', 'member_type')
    e = [stamp(t0).alias('t'), (f64(du) if du else stamp(t1) - stamp(t0)).cast(pl.Float64).alias('dur'), pl.col(i).str.replace(r'\.0$', '').alias('i'), pl.col(j).str.replace(r'\.0$', '').alias('j')]
    if 'from_station_location' in K:
        for a, b, c in (('la', 'lo', 'from_station_location'), ('lb', 'lp', 'to_station_location')):
            e += [pl.col(c).str.split(',').list.get(0, null_on_oob=True).cast(pl.Float64, strict=False).alias(a), pl.col(c).str.split(',').list.get(1, null_on_oob=True).cast(pl.Float64, strict=False).alias(b)]
    else:
        for a, o in (('la', ('start_station_latitude', 'start_station_lat')), ('lo', ('start_station_longitude', 'start_station_long')), ('lb', ('end_station_latitude', 'stop_station_lat')), ('lp', ('end_station_longitude', 'stop_station_long'))):
            c = pick(*o); e.append(f64(c).alias(a) if c else pl.lit(None, pl.Float64).alias(a))
    e.append(pl.when(pl.col(u).str.contains('(?i)subsc|member|regist')).then(1).when(pl.col(u).is_not_null()).then(0).otherwise(-1).cast(pl.Int8).alias('mem') if u else pl.lit(-1, pl.Int8).alias('mem'))
    if 'bike_type' in K: D = D.filter(pl.col('bike_type').str.contains('(?i)classic') | pl.col('bike_type').is_null())
    return D.select(e)


def many(pat):
    out = []
    for f in sorted(glob.glob(f'{C}/raw/{pat}')):
        for n, b in csvs(f):
            if 'tation' in n and 'rip' not in n.split('/')[-1].replace('tripdata', 'rip'): continue
            out.append(norm(read(b)))
    return pl.concat(out)


def with_coords(D, S):
    """Attach coordinates from a station table with columns id, la, lo."""
    S = S.unique('id'); return D.drop(['la', 'lo', 'lb', 'lp'], strict=False).join(S.rename({'id': 'i'}), on='i').join(S.rename({'id': 'j', 'la': 'lb', 'lo': 'lp'}), on='j')


def chi():
    D = many('chi_2018q*.zip'); b = [x for n, x in csvs(f'{C}/raw/chi_2017b.zip') if 'Stations' in n][0]; s = read(b)
    return with_coords(D, s.select(pl.col('id').str.strip_chars().alias('id'), f64('latitude').alias('la'), f64('longitude').alias('lo')))


def dc():
    D = many('dc_2017.zip'); x = pl.concat([norm_new(read(b)) for _, b in csvs(f'{C}/raw/dcx_202006.zip')]).drop_nulls()
    s = x.group_by('i').agg(pl.col('la').median(), pl.col('lo').median()).rename({'i': 'id'}); return with_coords(D, s)


def norm_new(D):
    """Schema used by the operators since 2020 (ride_id, rideable_type, ...)."""
    d = stamp('ended_at') - stamp('started_at')
    return D.select(stamp('started_at').alias('t'), d.cast(pl.Float64).alias('dur'), pl.col('start_station_id').str.replace(r'\.0$', '').alias('i'), pl.col('end_station_id').str.replace(r'\.0$', '').alias('j'),
                    f64('start_lat').alias('la'), f64('start_lng').alias('lo'), f64('end_lat').alias('lb'), f64('end_lng').alias('lp'), pl.col('member_casual').str.contains('(?i)member').cast(pl.Int8).alias('mem'), pl.col('rideable_type').alias('kind'))


def lon():
    s = pl.read_csv(f'{C}/raw/lon_station.csv'); s = s.select(pl.col('id').cast(pl.String), pl.col('latitude').alias('la'), pl.col('longitude').alias('lo')); out = []
    for f in sorted(glob.glob(f'{C}/raw/lon_[0-9]*.csv')):
        D = read(open(f, 'rb').read()); D = D.rename({c: re.sub(r'\s+', '', c.lower()) for c in D.columns if c})
        t = lambda c: pl.coalesce([pl.col(c).str.strip_chars().str.to_datetime(x, strict=False) for x in ('%d/%m/%Y %H:%M', '%d/%m/%Y %H:%M:%S')]).dt.epoch('s')
        out.append(D.select(t('startdate').alias('t'), f64('duration').alias('dur'), pl.col('startstationid').alias('i'), pl.col('endstationid').alias('j'), pl.lit(-1, pl.Int8).alias('mem')))
    return with_coords(pl.concat(out).filter(pl.col('t').is_not_null()), s)


def mtl():
    """Montreal 2020 is published with the start hour and the duration in whole minutes."""
    D = pl.read_parquet(f'{C}/raw/mtl_2020.parquet'); s = pl.read_parquet(f'{C}/raw/mtl_station.parquet')
    s = s.select(pl.col('station_year_code').alias('id'), pl.col('station_lat').cast(pl.Float64).alias('la'), pl.col('station_lng').cast(pl.Float64).alias('lo'))
    D = D.select((pl.col('start_date').cast(pl.Datetime).dt.epoch('s') + pl.col('start_hour') * 3600 + 1800).alias('t'), (pl.col('duration_min') * 60).cast(pl.Float64).alias('dur'), pl.col('start_station_year_code').alias('i'), pl.col('end_station_year_code').alias('j'), pl.col('is_member').cast(pl.Int8).alias('mem'))
    return with_coords(D, s)


def pdx():
    out = []
    for f in sorted(glob.glob(f'{C}/raw/pdx_201[78]*.csv')):
        D = read(open(f, 'rb').read()).filter(pl.col('StartHub').is_not_null() & pl.col('EndHub').is_not_null() & (pl.col('StartHub') != '') & (pl.col('EndHub') != ''))
        d = pl.col('Duration').str.split(':'); D = D.with_columns((d.list.get(0).cast(pl.Float64, strict=False) * 3600 + d.list.get(1, null_on_oob=True).cast(pl.Float64, strict=False) * 60 + d.list.get(2, null_on_oob=True).cast(pl.Float64, strict=False)).alias('dur'), (pl.col('StartDate') + ' ' + pl.col('StartTime')).alias('ts'))
        out.append(D.select(stamp('ts').alias('t'), 'dur', pl.col('StartHub').alias('i'), pl.col('EndHub').alias('j'), f64('StartLatitude').alias('la'), f64('StartLongitude').alias('lo'), f64('EndLatitude').alias('lb'), f64('EndLongitude').alias('lp'), pl.col('PaymentPlan').str.contains('(?i)subsc').cast(pl.Int8).alias('mem')))
    return pl.concat(out)


def bue():
    D = pl.scan_parquet(f'{C}/bue.parquet').select(pl.col('fecha_origen_recorrido').alias('ts'), pl.col('diferencia_segundos').cast(pl.Float64).alias('dur'), pl.col('id_estacion_origen').alias('i'), pl.col('id_estacion_destino').alias('j'), pl.col('lat_estacion_origen').alias('la'), pl.col('long_estacion_origen').alias('lo'),
                                                   pl.col('lat_estacion_destino').alias('lb'), pl.col('long_estacion_destino').alias('lp')).collect()
    return D.with_columns(stamp('ts').alias('t'), pl.lit(-1, pl.Int8).alias('mem')).drop('ts')


def mex():
    s = pl.read_csv(f'{C}/raw/mex_station.csv', separator=';', infer_schema_length=0); s = s.select(pl.col('ID').alias('id'), f64('location/lat').alias('la'), f64('location/lon').alias('lo')); D = pl.read_parquet(f'{C}/raw/mex_2018.parquet')
    p = lambda a, b: pl.coalesce([(pl.col(a) + ' ' + pl.col(b).str.replace(r'\.\d+$', '')).str.to_datetime(q, strict=False) for q in ('%d/%m/%Y %H:%M:%S', '%Y-%m-%d %H:%M:%S')]).dt.epoch('s')
    D = D.with_columns(p('fecha_retiro', 'hora_retiro').alias('t'), p('fecha_arribo', 'hora_arribo').alias('te')).select('t', (pl.col('te') - pl.col('t')).cast(pl.Float64).alias('dur'), pl.col('ciclo_estacion_retiro').alias('i'), pl.col('ciclo_estacion_arribo').alias('j'), pl.lit(-1, pl.Int8).alias('mem'))
    y0, y1 = 1514764800, 1546300800          # calendar year 2018
    return with_coords(D.filter((pl.col('t') >= y0) & (pl.col('t') < y1)), s)


BOX = dict(sf=(-122.6, -122.36, 37.6, 38.), eb=(-122.36, -122.0, 37.6, 38.), sj=(-122.05, -121.7, 37.2, 37.45))
SRC = dict(sf=lambda: many('bay_*.zip'), eb=lambda: many('bay_*.zip'), sj=lambda: many('bay_*.zip'), bos=lambda: many('bo_*.zip'), dc=dc, jc=lambda: many('jc_*.zip'), nyc=lambda: many('ny_2014.zip'), chi=chi, msp=lambda: many('msp_*.zip'), cmh=lambda: many('cmh_*.zip'), pdx=pdx, lon=lon, mtl=mtl, mex=mex, bue=bue)


def region(D, key):
    D = D.drop_nulls(['t', 'dur', 'i', 'j', 'la', 'lo', 'lb', 'lp']).filter((pl.col('dur') > 60) & (pl.col('dur') < 7200) & (pl.col('la').abs() > 1) & (pl.col('lb').abs() > 1))
    s = pl.concat([D.select('i', 'la', 'lo'), D.select(pl.col('j').alias('i'), pl.col('lb').alias('la'), pl.col('lp').alias('lo'))]).group_by('i').agg(pl.col('la').median(), pl.col('lo').median()).to_pandas().set_index('i').sort_index()
    if key in BOX: b = BOX[key]; s = s[(s.lo > b[0]) & (s.lo < b[1]) & (s.la > b[2]) & (s.la < b[3])]
    else: c = s.median(); s = s[(s.la - c.la).abs().lt(.5) & (s.lo - c.lo).abs().lt(.5)]
    d = D.filter(pl.col('i').is_in(list(s.index)) & pl.col('j').is_in(list(s.index)) & (pl.col('i') != pl.col('j')))
    n = pl.concat([d['i'], d['j'].alias('i')]).value_counts().to_pandas().set_index('i')['count']; s = s[n.reindex(s.index).fillna(0) > MINTRIPS.get(key, 500)].copy()
    s['h'] = elev(s.la, s.lo); s = s[(s.h > -5) & ((s.h - s.h.median()).abs() < 300)].copy()   # one Boston tile holds a corrupt pixel
    s['k'] = np.arange(len(s)); la0, lo0 = s.la.mean(), s.lo.mean(); s['x'] = (s.lo - lo0) * np.cos(np.radians(la0)) * 111.32; s['y'] = (s.la - la0) * 110.57
    m = pl.DataFrame({'i': list(s.index), 'k': s.k.values.astype(np.int32)}); d = d.join(m.rename({'k': 'a'}), on='i').join(m.rename({'i': 'j', 'k': 'b'}), on='j')
    a, b = d['a'].to_numpy(), d['b'].to_numpy(); L = np.hypot(s.x.values[b] - s.x.values[a], s.y.values[b] - s.y.values[a]); q = L > .3; o = np.argsort(d['t'].to_numpy()[q], kind='stable')
    g = lambda c, t: d[c].to_numpy()[q][o].astype(t); return dict(a=g('a', np.int16), b=g('b', np.int16), t=g('t', np.int64), dur=g('dur', np.float32), mem=g('mem', np.int8), lat=s.la.values, lon=s.lo.values, x=s.x.values, y=s.y.values, h=s.h.values, ids=np.array(list(s.index), dtype=str))


def network(r, m=5, deg=3):
    """Largest connected set of docks in which every dock shares at least deg pairs with m trips in each direction.  Uses the trips alone."""
    n = len(r['h']); a, b = r['a'].astype(np.int64), r['b'].astype(np.int64); u, c = np.unique(a * n + b, return_counts=True); u = u[c >= m]; u = u[(u // n < u % n) & np.isin((u % n) * n + u // n, u)]; i, j = u // n, u % n; keep = np.ones(n, bool)
    while True:
        ok = keep[i] & keep[j]; new = keep & (np.bincount(i[ok], minlength=n) + np.bincount(j[ok], minlength=n) >= deg)
        if new.sum() == keep.sum(): break
        keep = new
    ok = keep[i] & keep[j]; _, l = connected_components(csr_matrix((np.ones(ok.sum()), (i[ok], j[ok])), (n, n)), False); keep &= l == np.bincount(l[keep]).argmax()
    if keep.all(): return r
    mp = np.cumsum(keep) - 1; q = keep[a] & keep[b]; o = {c: r[c][q] for c in ('t', 'dur', 'mem')}; o['a'], o['b'] = mp[a[q]].astype(np.int16), mp[b[q]].astype(np.int16)
    for c in ('lat', 'lon', 'x', 'y', 'h', 'ids'): o[c] = r[c][keep]
    o['x'] = o['x'] - o['x'].mean(); o['y'] = o['y'] - o['y'].mean(); return o


def load(cache, key):
    z = np.load(f'{cache}/city_{key}.npz'); return {k: z[k] for k in z.files}


if __name__ == '__main__':
    C = sys.argv[1]; keys = sys.argv[2:] or DESIGN + HELD; memo = {}
    for k in keys:
        if os.path.exists(f'{C}/city_{k}.npz'): continue
        r = network(region(SRC[k](), k)); np.savez_compressed(f'{C}/city_{k}.npz', **r); dt = r['t']
        print(f"{NAMES[k]:14s} trips {len(r['a']):9,d} docks {len(r['h']):4d} height sd {r['h'].std():6.1f} m  days {len(np.unique(dt // 86400)):5d}  {pd.Timestamp(dt.min(), unit='s'):%Y-%m-%d} to {pd.Timestamp(dt.max(), unit='s'):%Y-%m-%d}  median {np.median(r['dur']) / 60:.1f} min members {np.mean(r['mem'] == 1):.2f}", flush=True)
