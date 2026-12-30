"""Collect every result file into one summary (summary.json) and readable tables (paper_tables.txt).
usage: python analyze.py ROOT            ROOT holds results_main, results_extra, out
Rules: smoothing widths, input variant and scale rule of every comparison method are the best ones on the six design regions; held-out regions take no part in any choice.
"""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import terrain as T, refwind as R, data
ROOT = sys.argv[1]; DES, HELD = data.DESIGN, data.HELD; ALL = DES + HELD; M = f'{ROOT}/results_main'; E = f'{ROOT}/results_extra'
J = {k: json.load(open(f'{M}/main_{k}.json')) for k in ALL}; A = {k: np.load(f'{M}/main_{k}.npz') for k in ALL}; H = {k: A[k]['htrue'] - A[k]['htrue'].mean() for k in ALL}; S = {}; txt = []


def out(t, df=None, f='%.3f'): txt.append('\n## ' + t + '\n'); txt.append(df if isinstance(df, str) else df.to_string(float_format=lambda v: f % v)) if df is not None else None


def lines(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def tests(ours, others, keys):
    """paired Wilcoxon over regions with Holm correction; ours, others: dict region -> value (larger is better)"""
    p = {n: float(wilcoxon([ours[k] for k in keys], [v[k] for k in keys]).pvalue) for n, v in others.items()}; o = sorted(p, key=p.get); h = {}; m = 0.
    for i, n in enumerate(o): m = max(m, min(1., p[n] * (len(o) - i))); h[n] = m
    return p, h


# ------------------------------------------------------------------ wind
W = {}
for u in ('H', 'D'):
    t = {'ALTIBIKE': {k: float(np.mean([s[u]['r'] for s in J[k]['wind']['ALTIBIKE']])) for k in ALL}}; ch = {}
    names = {}
    for v in J[ALL[0]]['wind_base']:
        if u in J[ALL[0]]['wind_base'][v]: names.setdefault(v.split('|')[0], []).append(v)
    for n, vs in names.items(): b = max(vs, key=lambda v: np.mean([J[k]['wind_base'][v][u]['r'] for k in DES])); ch[n] = b; t[n] = {k: J[k]['wind_base'][b][u]['r'] for k in ALL}
    L = lines(f'{ROOT}/out/learned_wind.jsonl')
    if L:
        d = pd.DataFrame([dict(m=r['method'], k=r['city'], v=r[u]['r']) for r in L]).groupby(['m', 'k']).v.mean()
        for n in d.index.levels[0]:
            if len(d[n]) == len(ALL): t[n + ' (supervised)'] = d[n].to_dict()
    df = pd.DataFrame(t).T[ALL]; df['design'] = df[DES].mean(axis=1); df['held'] = df[HELD].mean(axis=1); df['all'] = df[ALL].mean(axis=1); df = df.sort_values('held', ascending=False); p, h = tests(t['ALTIBIKE'], {n: t[n] for n in t if n != 'ALTIBIKE'}, ALL); df['wins'] = [sum(t['ALTIBIKE'][k] > t[n][k] for k in ALL) if n != 'ALTIBIKE' else np.nan for n in df.index]; df['p_holm'] = [h.get(n, np.nan) for n in df.index]
    out(f'Wind, vector correlation, {"hourly" if u == "H" else "daily"} (smoothing chosen on design regions: ' + ', '.join(c.split("|")[1] + " " + n for n, c in ch.items()) + ')', df); W[u] = df; S['wind_' + u] = {n: {k: (None if v != v else float(v)) for k, v in r.items()} for n, r in df.iterrows()}
S['wind_choice'] = ch
# metres per second: gain transferred from the design regions times the label-free reliability of the region (split halves of the trips)
RL = {k: json.load(open(f'{ROOT}/results_rel/rel_{k}.json')) for k in ALL if os.path.exists(f'{ROOT}/results_rel/rel_{k}.json')}; lam = {k: float(np.mean([h['lam'] for h in RL[k]['halves']])) if k in RL else 1. for k in ALL}; rh = {k: float(np.mean([h['r'] for h in RL[k]['halves']])) if k in RL else np.nan for k in ALL}
inv = {u: {k: J[k]['wind']['ALTIBIKE'][0][u]['inv'] for k in ALL} for u in 'HD'}; rows = {}; gain = {k: float(np.median([inv['H'][q] / lam[q] for q in DES if q != k]) * lam[k]) for k in ALL}; S['wind_gain'] = gain; S['lam'] = lam; S['split_half'] = rh; S['unseen'] = {k: RL[k]['unseen'] for k in RL}
def wsc(k, u, g): a = A[k]; return R.score(a['hour'], a['w'], a['refh'], a['ref'], u, gain=g)
for k in ALL:
    r = {}
    for u in 'HD': s = wsc(k, u, gain[k]); r.update({f'{u}_rmse': s['rmse'], f'{u}_none': s['rmse0'], f'{u}_angle': s['angle'], f'{u}_n': s['n']})
    r['trips_h'] = J[k]['n_trips'] / J[k]['days'] / 14.; r['trips'] = J[k]['n_trips']; r['docks'] = J[k]['n_docks']; r['days'] = J[k]['days']; r['sd_h'] = float(H[k].std()); r['station_r'] = float(np.mean([s['H'] for s in J[k]['stations']])) if J[k]['stations'] else np.nan; r['bike_station_r'] = float(np.mean([s['bike'] for s in J[k]['stations']])) if J[k]['stations'] else np.nan; r['split_half'] = rh[k]; r['reliability'] = lam[k]; r['gain'] = gain[k]; r['best_gain'] = inv['H'][k]
    a = A[k]; t, X, Y = R.align(a['hour'], a['w'], a['refh'], a['ref'], 'H'); wk = t // 168; u_, ix = np.unique(wk, return_inverse=True); X, Y = X - X.mean(0), Y - Y.mean(0); c = np.bincount(ix, (X * Y).sum(1)); xx = np.bincount(ix, (X ** 2).sum(1)); yy = np.bincount(ix, (Y ** 2).sum(1)); g = np.random.default_rng(0).integers(0, len(u_), (2000, len(u_))); b = c[g].sum(1) / np.sqrt(xx[g].sum(1) * yy[g].sum(1)); r['r_lo'], r['r_hi'] = np.quantile(b, [.025, .975]); rows[k] = r
df = pd.DataFrame(rows).T; out('Regions, wind error in m/s with the gain of other regions, agreement among stations, weekly block bootstrap of the hourly correlation', df, '%.2f'); S['regions'] = {k: {a: float(b) for a, b in r.items()} for k, r in rows.items()}
ab = pd.DataFrame({k: {a: b['H']['r'] for a, b in J[k]['wind_ablation'].items()} for k in ALL}).T; ab.insert(0, 'full', [np.mean([s['H']['r'] for s in J[k]['wind']['ALTIBIKE']]) for k in ALL]); ab = ab.T; ab['design'] = ab[DES].mean(axis=1); ab['held'] = ab[HELD].mean(axis=1); out('Wind ablation, hourly vector correlation', ab); S['wind_ablation'] = {n: r.to_dict() for n, r in ab.iterrows()}
sd = [np.std([s['H']['r'] for s in J[k]['wind']['ALTIBIKE']]) for k in ALL]; S['wind_seed_sd'] = float(np.max(sd)); out('Largest seed-to-seed s.d. of the hourly correlation', f'{max(sd):.4f}')

# ------------------------------------------------------------------ terrain
def scl(hs, ts, rule):
    if rule == 'norm': return sum((h @ t) / (t @ t) for h, t in zip(hs, ts)) / sum((h @ h) / (t @ t) for h, t in zip(hs, ts))
    if rule == 'pool': return sum(h @ t for h, t in zip(hs, ts)) / sum(h @ h for h, t in zip(hs, ts))
    if rule == 'mean': return float(np.mean([(h @ t) / (h @ h) for h, t in zip(hs, ts)]))
    return float(np.exp(np.mean([np.log(t.std() / h.std()) for h, t in zip(hs, ts)])))
def loco(X, rule):
    o = {}
    for k in ALL: tr = [q for q in DES if q != k]; s = scl([X[q] for q in tr], [H[q] for q in tr], rule); o[k] = dict(T.score(X[k] * s, H[k]), scale=s)
    return o
raw = {}
for k in ALL:
    for f in A[k].files:
        if f[:3] in ('tb_', 'ta_') or f in ('h2',): raw.setdefault(f, {})[k] = A[k][f] - A[k][f].mean()
TR = {'ALTIBIKE': loco(raw['h2'], 'norm')}; rule = {}
for f in raw:
    if f[:3] == 'tb_': c = {q: loco(raw[f], q) for q in ('norm', 'pool', 'mean', 'geo')}; b = min(c, key=lambda q: np.mean([c[q][k]['rmse'] for k in DES])); TR[f[3:]] = c[b]; rule[f[3:]] = b
L = lines(f'{ROOT}/out/learned_terrain.jsonl')
if L:
    d = pd.DataFrame(L).groupby(['method', 'city'])[['rmse', 'r', 'mae']].mean()
    for n in d.index.levels[0]:
        if len(d.loc[n]) == len(ALL): TR[n + ' (supervised)'] = d.loc[n].to_dict('index')
for ky, nm in (('rmse', 'RMSE in m'), ('r', 'correlation')):
    df = pd.DataFrame({n: {k: v[k][ky] for k in ALL} for n, v in TR.items()}).T; df['design'] = df[DES].mean(axis=1); df['held'] = df[HELD].mean(axis=1); df['all'] = df[ALL].mean(axis=1)
    if ky == 'rmse': df['held_norm'] = [np.mean([v / H[k].std() for k, v in r[HELD].items()]) for _, r in df.iterrows()]; p, h = tests({k: -TR['ALTIBIKE'][k]['rmse'] for k in ALL}, {n: {k: -v[k]['rmse'] for k in ALL} for n, v in TR.items() if n != 'ALTIBIKE'}, ALL); df['wins'] = [sum(TR['ALTIBIKE'][k]['rmse'] < TR[n][k]['rmse'] for k in ALL) if n != 'ALTIBIKE' else np.nan for n in df.index]; df['p_holm'] = [h.get(n, np.nan) for n in df.index]
    df = df.sort_values('held', ascending=ky == 'rmse'); out('Terrain, ' + nm + ' (scale learned on other regions)', df, '%.2f' if ky == 'rmse' else '%.3f'); S['terrain_' + ky] = {n: {k: (None if v != v else float(v)) for k, v in r.items()} for n, r in df.iterrows()}
S['terrain_scale'] = {k: TR['ALTIBIKE'][k]['scale'] for k in ALL}; S['terrain_rule'] = rule; flat = {k: float(H[k].std()) for k in ALL}; out('Height s.d. of the docks (error of a flat map)', pd.Series(flat).to_frame().T, '%.1f'); S['flat'] = flat
ta = {f[3:]: loco(raw[f], 'norm') for f in raw if f[:3] == 'ta_'}; df = pd.DataFrame({n: {k: v[k]['rmse'] for k in ALL} for n, v in ta.items()}).T; df['design'] = df[DES].mean(axis=1); df['held'] = df[HELD].mean(axis=1); df['r_held'] = [np.mean([ta[n][k]['r'] for k in HELD]) for n in df.index]; df['r_design'] = [np.mean([ta[n][k]['r'] for k in DES]) for n in df.index]; out('Terrain ablation, RMSE in m', df.sort_values('held'), '%.2f'); S['terrain_ablation'] = {n: r.to_dict() for n, r in df.iterrows()}
# known scale: how much of the error is the transferred scale
S['terrain_ownscale'] = {k: T.score(raw['h2'][k] * (raw['h2'][k] @ H[k]) / (raw['h2'][k] @ raw['h2'][k]), H[k])['rmse'] for k in ALL}
# terrain interval: posterior s.d. times a common factor, plus the relative uncertainty of the scale; both from the design regions
rel = np.std([np.log(TR['ALTIBIKE'][k]['slope']) for k in DES]); z = {}
def zs(k, c): s = TR['ALTIBIKE'][k]['scale']; h = raw['h2'][k] * s; return (h - H[k]) / np.sqrt((c * A[k]['sd'] * s) ** 2 + (rel * h) ** 2)
grid_ = np.linspace(1, 6, 51); infl = lambda ks: float(grid_[np.argmin([abs(np.mean([np.mean(np.abs(zs(k, c)) < 1.2816) for k in ks]) - .8) for c in grid_])])       # inflation that gives 80 % on the design regions
for k in ALL: z[k] = zs(k, infl([q for q in DES if q != k])).tolist()
S['terrain_inflation'] = infl(DES); S['terrain_rel'] = float(rel); S['terrain_z'] = z; q = [.5, .8, .9, .95]; from scipy.stats import norm
df = pd.DataFrame({k: [np.mean(np.abs(z[k]) < norm.ppf(.5 + p / 2)) for p in q] for k in ALL}, index=q); df['held'] = df[HELD].mean(axis=1); out(f'Terrain interval coverage (posterior s.d. times {S["terrain_inflation"]:.1f}, relative scale uncertainty {rel:.2f}; both set on design regions)', df, '%.2f'); S['terrain_cover'] = {str(p): float(df.loc[p, 'held']) for p in q}
# wind ellipse: posterior covariance in m/s plus an isotropic mismatch between city and stations, set to 80 % coverage on the design regions
def m2(k, rs): a = A[k]; g = gain[k]; t, X, Y = R.align(a['hour'], a['w'], a['refh'], a['ref'], 'H'); P = a['P'][np.searchsorted(a['hour'], t)] * g * g; e = (X - X.mean(0)) * g - (Y - Y.mean(0)); return np.einsum('bi,bij,bj->b', e, np.linalg.inv(P + rs ** 2 * np.eye(2)), e)
gr = np.linspace(.5, 4, 29); C8 = {k: np.array([np.mean(m2(k, r) < -2 * np.log(.2)) for r in gr]) for k in DES}; pick = lambda ks: float(gr[np.argmin(np.abs(np.mean([C8[k] for k in ks], 0) - .8))]); qq = np.linspace(.05, .98, 30); cov, curve = {}, {}
for k in ALL: v = m2(k, pick([x for x in DES if x != k])); cov[k] = {str(p): float(np.mean(v < -2 * np.log(1 - p))) for p in q}; curve[k] = [float(np.mean(v < -2 * np.log(1 - p))) for p in qq]
S['wind_mismatch'] = pick(DES); S['wind_curve'] = curve; S['curve_q'] = qq.tolist(); df = pd.DataFrame(cov); df['held'] = df[HELD].mean(axis=1); out(f'Wind ellipse coverage (posterior covariance plus {S["wind_mismatch"]:.2f} m/s mismatch per component, set on design regions)', df, '%.2f'); S['wind_cover'] = cov

# ------------------------------------------------------------------ stress tests
X = {k: json.load(open(f'{E}/extra_{k}.json')) for k in ALL if os.path.exists(f'{E}/extra_{k}.json')}
if X:
    S['extra'] = {}; opp = {}
    for k, x in X.items():
        a = np.load(f'{E}/extra_{k}.npz'); s = TR['ALTIBIKE'][k]['scale']; rec = {'riders': [], 'clock': [], 'docks': []}
        full = dict(frac=1., n=J[k]['n_trips'], H=dict(r=W['H'].loc['ALTIBIKE', k]), D=dict(r=W['D'].loc['ALTIBIKE', k]))
        for part in rec:
            for y in x[part]:
                i = y['id']; h, t = a[f'h_{i}'], a[f't_{i}']; o = {c: y[c] for c in y if c not in ('H', 'D', 'id') and not isinstance(y[c], dict)}; o.update(H=y['H']['r'], D=y['D']['r'], **{c + '_H': y[c]['H'] for c in y if isinstance(y[c], dict) and c not in 'HD'}, **{f'T_{a_}': b_ for a_, b_ in T.score(h * s, t).items()})
                for nm in ('L1 HodgeRank (slope)', 'SpringRank', 'Robust HodgeRank'):
                    if f'{nm}_{i}' in a.files: sb = scl([raw['tb_' + nm][q] for q in DES if q != k], [H[q] for q in DES if q != k], rule[nm]); o['T_' + nm] = T.score(a[f'{nm}_{i}'] * sb, t)['rmse']; o['Tr_' + nm] = T.score(a[f'{nm}_{i}'] * sb, t)['r']
                rec[part].append(o)
        S['extra'][k] = rec; o = x['opposite']; opp[k] = dict(cos=o['cos'], r2=o['plane_r2'], tilt=o['tilt'], dW=o['dW'], Wa=o['Wa'], Wb=o['Wb'], n=o['n'])
    S['opposite'] = opp; df = pd.DataFrame({k: dict(cos=o['cos'], plane_r2=o['r2'], tilt=np.hypot(*o['tilt']), dW=np.hypot(*o['dW']), per_ms=np.hypot(*o['tilt']) / np.hypot(*o['dW'])) for k, o in opp.items()}).T; out('Opposite winds: plane between two recovered maps against the wind difference', df, '%.3f')
    for part, key in (('riders', 'frac'), ('clock', 'minutes'), ('docks', 'keep')):
        d = pd.DataFrame([dict(city=k, **y) for k in X for y in S['extra'][k][part]])
        for v in ('H', 'Kalman smoother_H', 'Huber_H', 'T_rmse', 'T_r', 'T_L1 HodgeRank (slope)', 'Tr_L1 HodgeRank (slope)'):
            if v in d: out(f'{part}: {v}', d.pivot_table(index=key, columns='city', values=v)[[k for k in ALL if k in X]].assign(mean=lambda q: q.mean(axis=1)), '%.3f')
json.dump(S, open(f'{ROOT}/out/summary.json', 'w')); open(f'{ROOT}/out/paper_tables.txt', 'w').write('\n'.join(t if isinstance(t, str) else t for t in txt)); print('\n'.join(txt)[:int(sys.argv[2]) if len(sys.argv) > 2 else 3000])
