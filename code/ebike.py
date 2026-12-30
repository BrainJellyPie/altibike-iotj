"""The same docks ridden on classic and on electric bikes (Washington 2023, San Francisco 2023, Boston 2024).
usage: ebike.py CACHE OUTDIR key      -> ebike_<key>.json / .npz"""
import sys, glob, json, numpy as np, polars as pl
import data, terrain as T, altibike as A, wind as W, weather as WE
C, O, k = sys.argv[1:4]; data.C = C; D = []
for f in sorted(glob.glob(f'{C}/raw/e_{k}_*.zip')):
    for n, b in data.csvs(f): D.append(data.norm_new(data.read(b)))
D = pl.concat(D); D = D.filter(pl.col('kind').is_in(['classic_bike', 'electric_bike', 'docked_bike'])).with_columns((pl.col('kind') == 'electric_bike').alias('e')); D = D.filter(pl.col('i').is_not_null() & pl.col('j').is_not_null() & (pl.col('i') != '') & (pl.col('j') != ''))
D = D.with_columns(pl.when(pl.col('e')).then(1).otherwise(0).cast(pl.Int8).alias('mem')); z = data.region(D.select('t', 'dur', 'i', 'j', 'la', 'lo', 'lb', 'lp', 'mem'), k); out = dict(city=k, n=len(z['a']), docks=len(z['h']), share=float((z['mem'] == 1).mean())); arr = dict(x=z['x'], y=z['y'], h=z['h'], lat=z['lat'], lon=z['lon'])


def slope_cost(p, minc=5, B=200):
    """b: log-time cost per unit slope against surveyed heights, robust, with a dock bootstrap"""
    q = (p['cf'] >= minc) & (p['cb'] >= minc); i, j, L = p['i'][q], p['j'][q], p['L'][q]; s = (p['h'][j] - p['h'][i]) / L; dl = p['mf'][q] - p['mb'][q]; v0 = .005 + .06 * (1 / p['cf'][q] + 1 / p['cb'][q]); r = np.random.default_rng(0)
    def f(m):
        w = m / v0
        for _ in range(10): b = (w * s * dl).sum() / (w * s * s).sum(); w = m * 5 / (4 + (dl - b * s) ** 2 / v0) / v0
        return b / 2
    bs = []
    for _ in range(B): c = np.bincount(r.integers(0, p['n'], p['n']), minlength=p['n']); bs.append(f((c[i] * c[j]).astype(float)))
    e = np.quantile(s, np.linspace(0, 1, 13)); ix = np.clip(np.digitize(s, e) - 1, 0, 11); w = 1 / v0; cur = [(float(np.average(s[ix == a], weights=w[ix == a])), float(np.average(dl[ix == a], weights=w[ix == a])), float(np.sqrt(1 / w[ix == a].sum() + np.var(dl[ix == a]) / (ix == a).sum()))) for a in range(12)]
    return dict(b=float(f(np.ones(len(s)))), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), pairs=int(q.sum()), curve=cur)


e = z['mem'] == 1; sub = lambda q: dict(z, **{c: z[c][q] for c in ('a', 'b', 't', 'dur', 'mem')}); r = np.random.default_rng(0); m = min((~e).sum(), e.sum())
for nm, q in (('classic', ~e), ('electric', e)):
    ix = np.where(q)[0]; ix = np.sort(r.choice(ix, m, replace=False)); y = sub(ix); p = T.pairstats(y); out[nm] = dict(n=int(len(ix)), median_speed=float(np.median(np.hypot(z['x'][y['b']] - z['x'][y['a']], z['y'][y['b']] - z['y'][y['a']]) * 1000 / y['dur'])), **slope_cost(p)); h = T.physical(p, minc=3, flow=False); arr['h_' + nm] = h; out[nm]['fit'] = T.score(h, z['h']); hf = T.physical(p, minc=3, time_=False); arr['hflow_' + nm] = hf; out[nm]['fit_flow'] = T.score(hf, z['h'])
    dh = p['h'][p['j']] - p['h'][p['i']]; fl = np.log((p['nb'] + .5) / (p['nf'] + .5)); w = 1 / (1 / (p['nb'] + .5) + 1 / (p['nf'] + .5) + 1); out[nm]['g'] = float((w * dh * fl).sum() / (w * dh * dh).sum())
print(json.dumps(out)[:900]); json.dump(out, open(f'{O}/ebike_{k}.json', 'w')); np.savez_compressed(f'{O}/ebike_{k}.npz', **arr)
