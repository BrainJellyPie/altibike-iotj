"""Lead over the two strongest methods trained on station winds, with intervals from resampled weeks, on the test regions; and the learned methods on the cleaned residuals of ALTIBIKE.   usage: lead_learned.py"""
import os, sys, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{ROOT}/code')
import data, wind as W, refwind as R, baselines_learned as L, baselines_free as B
C, M = f'{ROOT}/cache', f'{ROOT}/results_main'; DES, HELD = data.DESIGN, data.HELD
def stats(t, X, Y, nb, ix): return np.stack([np.bincount(ix, v, nb) for v in (np.ones(len(t)), *X.T, *Y.T, (X * Y).sum(1), (X ** 2).sum(1), (Y ** 2).sum(1))], 1)
def r_(S): n = S[..., 0]; c = S[..., 5] - (S[..., 1] * S[..., 3] + S[..., 2] * S[..., 4]) / n; return c / np.sqrt((S[..., 6] - (S[..., 1] ** 2 + S[..., 2] ** 2) / n) * (S[..., 7] - (S[..., 3] ** 2 + S[..., 4] ** 2) / n))
def one(a):
    nm, clean = a; torch.set_num_threads(1); pk = f'{ROOT}/out/clean_packs.npz' if clean else None; Z = {}
    for k in DES + HELD:
        d = L.wdata(C, M, k)
        if clean:
            q = np.load(pk); h, F = q['h_' + k], q['F_' + k]; ix = np.searchsorted(h, d['h']); ok = (ix < len(h)); ix = np.minimum(ix, len(h) - 1); ok &= h[ix] == d['h']; X = np.zeros((len(d['h']), F.shape[1]), np.float32); X[ok] = F[ix[ok]]; d['X'] = np.c_[X, d['X'][:, 24:]].astype(np.float32); d['m'] = d['m'] & (X[:, 12:].sum(1) > 0)
        Z[k] = d
    f = L.fit_wind(nm, [Z[k] for k in DES], 0); out = {}
    for k in HELD:
        d = Z[k]; w = f(d); q = d['X'][:, 12:24].sum(1) > 0; hr, ref = R.reference(C, k); t, X, Y = R.align(d['h'][q], w[q], hr, ref, 'H'); a_ = np.load(f'{M}/main_{k}.npz'); t2, X2, Y2 = R.align(a_['hour'], a_['w'], hr, ref, 'H'); tt = np.intersect1d(t, t2); i, j = np.searchsorted(t, tt), np.searchsorted(t2, tt); _, wk = np.unique(tt // 168, return_inverse=True); nb = wk.max() + 1; S1, S2 = stats(tt, X[i], Y[i], nb, wk), stats(tt, X2[j], Y2[j], nb, wk); g = np.random.default_rng(3).integers(0, nb, (4000, nb)); D = r_(S2[g].sum(1)) - r_(S1[g].sum(1)); out[k] = dict(r=float(r_(S1.sum(0))), ours=float(r_(S2.sum(0))), boot=D.astype(np.float32).tolist())
    return nm, clean, out
if __name__ == '__main__':
    P = {}
    for k in DES + HELD:
        z = data.load(C, k); a = np.load(f'{M}/main_{k}.npz'); D = W.tide(W.baseline(z, a['h1'])[0]); h, F = B.feature_table(D); P['h_' + k] = h; P['F_' + k] = F; del z, D
    np.savez_compressed(f'{ROOT}/out/clean_packs.npz', **P); from multiprocessing import get_context; res = {}
    with get_context('spawn').Pool(2) as p:
        for nm, clean, o in p.imap_unordered(one, [('BiGRU', False), ('TSMixer', False), ('BiGRU', True), ('TSMixer', True), ('LightGBM', True), ('LightGBM', False)]):
            d = np.array([o[k]['boot'] for k in HELD]); m = d.mean(0); lead = np.mean([o[k]['ours'] - o[k]['r'] for k in HELD]); res[f'{nm}|{"clean" if clean else "raw"}'] = dict(mean=float(np.mean([o[k]['r'] for k in HELD])), lead=float(lead), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), regions={k: [o[k]['r'], o[k]['ours'], float(np.quantile(o[k]['boot'], .025)), float(np.quantile(o[k]['boot'], .975))] for k in HELD}); print(nm, clean, {a: (np.round(b, 3) if a != 'regions' else {c: np.round(v, 3).tolist() for c, v in b.items()}) for a, b in res[f'{nm}|{"clean" if clean else "raw"}'].items()}, flush=True)
    json.dump(res, open(f'{ROOT}/out/lead_learned.json', 'w'))
