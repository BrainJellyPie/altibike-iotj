"""Files that download.sh does not fetch: the station list of the Integrated Surface Database, Mexico City 2018, classic/electric logs of 2023-24, and the Natural Earth outlines of the station maps.
usage: download_extra.py CACHE"""
import sys, os, io, re, time, urllib.request
import pyarrow as pa, pyarrow.parquet as pq
C = sys.argv[1]; os.makedirs(f'{C}/raw', exist_ok=True); os.makedirs(f'{C}/isd', exist_ok=True)


def get(u, p):
    if not os.path.exists(p): urllib.request.urlretrieve(u, p + '.part'); os.rename(p + '.part', p); print(os.path.basename(p), flush=True)


get('https://s3.amazonaws.com/noaa-isd-pds/isd-history.csv', f'{C}/isd/isd-history.csv')
for f in ('ne_50m_land', 'ne_50m_lakes', 'ne_50m_admin_1_states_provinces_lines', 'ne_50m_admin_0_boundary_lines_land'): get(f'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{f}.geojson', f'{C}/{f}.geojson')
for m in range(1, 13):
    for k, u in dict(sf=f'baywheels-data/2023{m:02d}-baywheels-tripdata.csv.zip', dc=f'capitalbikeshare-data/2023{m:02d}-capitalbikeshare-tripdata.zip', bos=f'hubway-data/2024{m:02d}-bluebikes-tripdata.zip', chi=f'divvy-tripdata/2023{m:02d}-divvy-tripdata.zip').items(): get('https://s3.amazonaws.com/' + u, f'{C}/raw/e_{k}_{2024 if k == "bos" else 2023}{m:02d}.zip')


class Remote(io.RawIOBase):
    """Read only the needed blocks of a remote parquet file."""
    def __init__(s, u): x = urllib.request.urlopen(urllib.request.Request(u, method='HEAD')); s.u, s.n, s.p = x.url, int(x.headers['Content-Length']), 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = {0: 0, 1: s.p, 2: s.n}[w] + o; return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else k
        if k == 0: return b''
        b = urllib.request.urlopen(urllib.request.Request(s.u, headers={'Range': f'bytes={s.p}-{min(s.p + k, s.n) - 1}'})).read(); s.p += len(b); return b
    def readinto(s, b): d = s.read(len(b)); b[:len(d)] = d; return len(d)


if not os.path.exists(f'{C}/raw/mex_2018.parquet'):
    f = pq.ParquetFile(io.BufferedReader(Remote('https://huggingface.co/datasets/dar4datascience/MX.Ecobici.DB/resolve/main/mx_ecobici_data.parquet'), buffer_size=1 << 22)); first = lambda g: f.read_row_group(g, columns=['fecha_retiro'])['fecha_retiro'][0].as_py()
    def ym(s): m = re.match(r'(\d+)/(\d+)/(\d{4})', s); return (int(m[3]), int(m[2])) if m else (int(s[:4]), int(s[5:7]))
    def cut(a, b, t):
        while b - a > 1:
            m = (a + b) // 2; a, b = (m, b) if ym(first(m)) < t else (a, m)
        return a, b
    g0, g1, T = cut(300, 450, (2018, 1))[0], cut(450, 500, (2019, 1))[1], []
    for g in range(g0, g1 + 1):
        for _ in range(6):
            try: T.append(f.read_row_group(g, columns=['ciclo_estacion_retiro', 'ciclo_estacion_arribo', 'fecha_retiro', 'hora_retiro', 'fecha_arribo', 'hora_arribo'])); break
            except Exception: time.sleep(20)
        time.sleep(.2)
    pq.write_table(pa.concat_tables(T), f'{C}/raw/mex_2018.parquet'); print('mex_2018.parquet')
