"""Main experiment, everything that needs one region only.  usage: run_main.py CACHE OUTDIR key   -> OUTDIR/main_<key>.npz (arrays) and main_<key>.json (scores of label-free methods)"""
import sys, os, json, time, numpy as np
import data, terrain as T, wind as W, altibike as A, refwind as R, baselines_free as B
C, O, k = sys.argv[1:4]; t0 = time.time(); z = data.load(C, k); hr, ref = R.reference(C, k); _, ref1 = R.reference(C, k, True); out = dict(city=k); arr = dict(ref=ref, ref1=ref1, refh=hr); say = lambda *a: print(k, round(time.time() - t0), *a, flush=True)
sc = lambda h, w: dict(H=R.score(h, w, hr, ref, 'H'), D=R.score(h, w, hr, ref, 'D'), H1=R.score(h, w, hr, ref1, 'H'), D1=R.score(h, w, hr, ref1, 'D'))
# ---- proposed method
F = A.run(z, 0); S = F['S']; arr.update(h1=F['h1'], h2=F['h2'], sd=F['sd'], htrue=z['h'], x=z['x'], y=z['y'], lat=z['lat'], lon=z['lon'], hour=S['hour'], w=S['w'], P=S['P'], hyp=np.array(F['hyp'])); out['wind'] = {'ALTIBIKE': [sc(S['hour'], S['w'])]}; say('full', out['wind']['ALTIBIKE'][0]['H']['r'], out['wind']['ALTIBIKE'][0]['D']['r'], T.score(F['h2'], z['h']))
D0, _ = W.baseline(z, F['h1']); D = W.tide(D0); X = W.context(D)
def go(D, seed=0, rounds=2, **kw):
    X = W.context(D); w0 = np.full(len(D['r']), 25.); S = W.solve(D, w0)
    for _ in range(rounds): w0, g, m = W.train_trust(D, X, S['w'][S['ix']], S['c'][S['ix']], seed=seed, expo=False); S = W.solve(D, w0)
    return S, w0
for s in (1, 2): S1, w0 = go(D, s); out['wind']['ALTIBIKE'].append(sc(S1['hour'], S1['w']))
S1, w0 = go(D, 0); ab = {}; q = W.solve(D, w0, smooth_=False); ab['w/o hourly state'] = sc(q['hour'], q['w'])
u, ix, H, v, th = W.blocks(D['hour'], D['r'], D['cx'], D['cy'], w0); st = W.STATE; mf = W.forward(u.astype(float), H, v, st['q'] ** 2, st['l']); ab['online (forward only)'] = sc(u, mf); arr['w_online'] = mf
q = W.solve(D, np.full(len(D['r']), 25.)); ab['w/o trust network'] = sc(q['hour'], q['w']); q, _ = go(D0); ab['w/o tide removal'] = sc(q['hour'], q['w']); Dq = W.raw_residual(z); q, _ = go(W.tide(dict(Dq, T=Dq['L'] * 330.))); ab['w/o pooled expected time'] = sc(q['hour'], q['w'])
D1, _ = W.baseline(z, None); q, _ = go(W.tide(D1)); ab['w/o terrain in expected time'] = sc(q['hour'], q['w']); out['wind_ablation'] = ab; say('wind ablation', {a: round(b['H']['r'], 3) for a, b in ab.items()}); del D1, q
# ---- terrain ablations (unscaled heights; the common scale is learned later on other regions)
p2, p1 = F['p2'], F['p1']; pp = T.pairstats(A.with_time(z, W.pace(z) - A.tailwind(z, S))); ab = {'full': F['h2'], 'w/o wind removal': F['h1'], 'with rider-pace removal': T.physical(pp, minc=3), 'w/o demand evidence': T.physical(p2, minc=3, flow=False), 'w/o time evidence': T.physical(p2, minc=3, time_=False), 'w/o spatial prior': T.physical(p2, minc=3, prior=False), 'w/o robust noise': T.physical(p2, minc=3, robust=False), 'with saturating slope cost': T.physical(p2, minc=3, s0=.2)}
for a, b in ab.items(): arr['ta_' + a] = b
for a, b in B.terrain_scores(p1).items(): arr['tb_' + a] = b
say('terrain done')
# ---- wind baselines on the usual residuals
Dr = W.raw_residual(z); day = (Dr['hour'] % 24 >= 8) & (Dr['hour'] % 24 < 20); u, est, n, N, y = B.wind_estimates(Dr, Dr['hour']); wb = {}; say('hourly baselines')
for bw in (0, 1, 2, 3, 4, 6, 8, 12, 18):
    for a, e in est.items(): w = B.gauss_smooth(u, e, n, bw); wb[f'{a}|h{bw}'] = sc(u, w)
    wb[f'Kernel least squares|h{bw}'] = sc(u, B.kernel_ls(u, N, y, bw))
Hl = N[:, 1:, 1:] - N[:, 1:, :1] * N[:, :1, 1:] / (N[:, :1, :1] + 1e-9); gl = y[:, 1:] - N[:, 1:, 0] * y[:, :1] / (N[:, 0, :1] + 1e-9)
for l in (6, 12, 20, 30, 48): w, _, _ = W.smooth(u.astype(float), Hl * 16, gl * 16, .015 ** 2, l); wb[f'Kalman smoother|l{l}'] = sc(u, w)
Dd = {a: b[day] for a, b in Dr.items()}; ud, ed, nd, Nd, yd = B.wind_estimates(Dd, Dd['hour'] // 24)
def dsc(w): h = (ud[:, None] * 24 + np.arange(8, 20)).ravel(); return dict(D=R.score(h, np.repeat(w, 12, 0), hr, ref, 'D'), D1=R.score(h, np.repeat(w, 12, 0), hr, ref1, 'D'))
for bw in (0, .5, 1, 2):
    for a, e in ed.items(): wb[f'{a}|d{bw}'] = dsc(B.gauss_smooth(ud, e, nd, bw))
    wb[f'Kernel least squares|d{bw}'] = dsc(B.kernel_ls(ud, Nd, yd, bw))
out['wind_base'] = wb; tf, Ff = B.feature_table(Dr); arr.update(feat_h=tf, feat=Ff)
# ---- agreement among the reference stations themselves (each station against the mean of the others)
w = np.load(f'{C}/wind_{k}.npz'); ag = []
for i in range(len(w['d'])):
    o = [j for j in range(len(w['d'])) if j != i]
    if o:
        with np.errstate(all='ignore'): V = np.c_[np.nanmean(w['u'][o].astype(float), 0), np.nanmean(w['v'][o].astype(float), 0)]
        ag.append(dict(name=str(w['name'][i]), d=float(w['d'][i]), H=R.score(hr, np.c_[w['u'][i], w['v'][i]].astype(float), hr, V, 'H')['r'], D=R.score(hr, np.c_[w['u'][i], w['v'][i]].astype(float), hr, V, 'D')['r'], bike=R.score(S['hour'], S['w'], hr, np.c_[w['u'][i], w['v'][i]].astype(float), 'H')['r']))
out['stations'] = ag; out['n_trips'] = int(len(z['a'])); out['n_docks'] = int(len(z['h'])); out['days'] = int(len(np.unique(z['t'] // 86400))); out['sec'] = time.time() - t0
np.savez_compressed(f'{O}/main_{k}.npz', **arr); json.dump(out, open(f'{O}/main_{k}.json', 'w')); say('saved')
