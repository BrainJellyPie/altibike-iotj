"""Stress tests of one region.  usage: run_extra.py CACHE OUTDIR key
 riders   random thinning of the trips; clock   start and end times rounded down to a coarser clock; docks   compact parts of the dock network
 opposite the terrain solved from the hours of one wind direction and from the hours of the opposite one
"""
import sys, json, time, numpy as np
import data, terrain as T, wind as W, altibike as A, refwind as R, baselines_free as B
C, O, k = sys.argv[1:4]; z = data.load(C, k); hr, ref = R.reference(C, k); out = dict(city=k, riders=[], clock=[], docks=[]); arr = {}; t0 = time.time(); say = lambda *a: print(k, round(time.time() - t0), *a, flush=True)


def evaluate(y, tag, minn=20):
    """proposed method and the strongest comparison methods on a degraded log"""
    F = A.run(y); S = F['S']; rec = dict(tag, n=int(len(y['a'])), hours=int(len(np.unique(y['t'][(y['t'] // 3600 % 24 >= 8) & (y['t'] // 3600 % 24 < 20)] // 3600))), nday=int(((y['t'] // 3600 % 24 >= 8) & (y['t'] // 3600 % 24 < 20)).sum())); i = len(arr); rec['id'] = i
    arr[f'h_{i}'] = F['h2']; arr[f't_{i}'] = y['h']; rec['H'] = R.score(S['hour'], S['w'], hr, ref, 'H'); rec['D'] = R.score(S['hour'], S['w'], hr, ref, 'D'); D = W.raw_residual(y, minn)
    if len(D['r']) > 2000:
        u, th, N, v, n = B.irls(D['hour'], D, lambda e: np.minimum(1, .1 / (e + 1e-9))); H = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); u2, _, N0, v0, _ = B.irls(D['hour'], D, None); Hl = N0[:, 1:, 1:] - N0[:, 1:, :1] * N0[:, :1, 1:] / (N0[:, :1, :1] + 1e-9); gl = v0[:, 1:] - N0[:, 1:, 0] * v0[:, :1] / (N0[:, 0, :1] + 1e-9)
        for nm, w in (('Huber', B.gauss_smooth(u, th, n, 8)), ('Kernel least squares', B.kernel_ls(u2, N0, v0, 8)), ('Kalman smoother', W.smooth(u2.astype(float), Hl * 16, gl * 16, .015 ** 2, 20.)[0])): rec[nm] = dict(H=R.score(u, w, hr, ref, 'H')['r'], D=R.score(u, w, hr, ref, 'D')['r'])
    p = F['p1']; q = (p['cf'] >= 2) & (p['cb'] >= 2)
    if q.sum() > 10:
        s = B.terrain_scores(p, 2)
        for nm in ('L1 HodgeRank (slope)', 'SpringRank', 'Robust HodgeRank'): arr[f'{nm}_{i}'] = s[nm]
    say(tag, rec['n'], round(rec['H']['r'], 3), round(T.score(F['h2'], y['h'])['r'], 3)); return rec


r = np.random.default_rng(0); u = r.random(len(z['a']))
for f in (.5, .25, .12, .06, .03, .015):
    if f * len(u) < 4000: continue
    q = u < f; out['riders'].append(evaluate(dict(z, **{c: z[c][q] for c in ('a', 'b', 't', 'dur', 'mem')}), dict(frac=f)))
if k not in ('lon', 'mtl', 'mex', 'bue', 'nyc') or True:
    thin = u < min(1., 1.5e6 / len(u)); y0 = dict(z, **{c: z[c][thin] for c in ('a', 'b', 't', 'dur', 'mem')})
    for g in (0, 1, 2, 5, 10, 15, 20):                                        # minutes; both dock events are rounded down, so whole trips may get zero length
        y = dict(y0)
        if g: s = g * 60; a = y0['t'] + r.integers(0, 60, len(y0['t'])) * 0; e = a + y0['dur'].astype(np.int64); d = (e // s) * s - (a // s) * s; y['dur'] = np.maximum(d, s * .35).astype(np.float32); y['t'] = (a // s) * s
        out['clock'].append(evaluate(y, dict(minutes=g)))
for f in (.5, .25, .12):
    if f * len(z['h']) < 12: continue
    y = T.subsample(z, 1., f, 1); out['docks'].append(evaluate(y, dict(keep=f, ndock=int(len(y['h'])))))
# ---- opposite winds
h = z['t'] // 3600; ix = np.minimum(np.searchsorted(hr, h), len(hr) - 1); w = ref[ix].copy(); w[hr[ix] != h] = np.nan; day = (h % 24 >= 7) & (h % 24 < 21) & np.isfinite(w).all(1); m = w[day].mean(0); U, s_, V = np.linalg.svd(w[day][::7] - m, full_matrices=False); ax = V[0] * np.sign(V[0] @ np.array([1., .3])); pr = (w - m) @ ax; lo, hi = np.nanquantile(pr[day], [.25, .75]); H2 = []; Wm = []; nn = []
for q in (day & (pr >= hi), day & (pr <= lo)):
    y = dict(z, **{c: z[c][q] for c in ('a', 'b', 't', 'dur', 'mem')}); H2.append(T.physical(T.pairstats(y), minc=2, flow=False)); Wm.append(w[q].mean(0)); nn.append(int(q.sum()))
X = np.c_[z['x'], z['y']]; X = X - X.mean(0); dH = H2[0] - H2[1]; tl, *_ = np.linalg.lstsq(X, dH, rcond=None); r2 = 1 - ((dH - X @ tl) ** 2).sum() / (dH ** 2).sum(); arr['opp_a'], arr['opp_b'] = H2; dW = Wm[0] - Wm[1]
out['opposite'] = dict(tilt=tl.tolist(), dW=dW.tolist(), Wa=Wm[0].tolist(), Wb=Wm[1].tolist(), n=nn, plane_r2=float(r2), cos=float(tl @ dW / np.linalg.norm(tl) / np.linalg.norm(dW)), axis=ax.tolist()); say('opposite', out['opposite'])
np.savez_compressed(f'{O}/extra_{k}.npz', **arr); json.dump(out, open(f'{O}/extra_{k}.json', 'w')); say('saved')
