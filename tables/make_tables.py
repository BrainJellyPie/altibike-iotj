"""Rows of all result tables of the article (I to V) and the supplementary material (S-I, S-IV to S-XXXI), written as LaTeX rows.
Correlations of winds have three decimals, heights in meters and slopes in m/km have two.
Not included: the column Source of Table S-I, Table S-II (weather stations, from cache/wind_<key>.npz) and Table S-III (constants, set in altibike.py, terrain.py, wind.py and analyze.py). Table S-XXIX gives the station names of the database, which the article shortens.
usage: make_tables.py ROOT OUTDIR"""
import sys, os, re, json, collections, numpy as np, pandas as pd
from scipy.stats import norm
ROOT, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
DEV, TEST = ['sf', 'eb', 'bos', 'dc', 'jc', 'nyc'], ['chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue']; ALL = DEV + TEST; BUSY = ['sf', 'bos', 'dc', 'nyc', 'chi', 'lon', 'mtl', 'mex', 'bue']
NM = dict(sf='San Francisco', eb='East Bay', bos='Boston', dc='Washington', jc='Jersey City', nyc='New York', chi='Chicago', msp='Minneapolis', pdx='Portland', cmh='Columbus', sj='San Jose', lon='London', mtl='Montreal', mex='Mexico City', bue='Buenos Aires')
J = lambda n: json.load(open(f'{ROOT}/out/{n}.json')); have = lambda n: os.path.exists(f'{ROOT}/out/{n}.json'); S = J('summary'); R = S['regions']; BS = J('bootstrap'); W = {}


def f(v, d=2):
    if v is None or v != v: return ''
    s = f'{v:.{d}f}'; s = s[1:] if float(s) == 0 and s[0] == '-' else s; return s.replace('-', '$-$')


th = lambda v: f'{int(round(v)):,}'; mr = lambda v: [np.nanmean(v[:6]), np.nanmean(v[6:])]; mid = lambda k: '\n\\midrule' if k == 'nyc' else ''; row = lambda n, v, d: n + ' & ' + ' & '.join(f(x, d) for x in v) + '\\\\'; line = lambda k, *c: ' & '.join((NM[k],) + c) + '\\\\' + mid(k)
ci = lambda v: f'{f(100 * v[0], 1)} [{f(100 * v[1], 1)}, {f(100 * v[2], 1)}]'; ivl = lambda v, d=3: f'{f(v[0], d)} [{f(v[1], d)}, {f(v[2], d)}]'
nice = {'Kernel least squares': 'Kernel regression', 'Theil-Sen (subset medians)': 'Theil--Sen', 'Bradley-Terry': 'Bradley--Terry', 'L1 HodgeRank (slope)': 'L1 HodgeRank', 'HodgeRank (log time)': 'HodgeRank, log time', 'HodgeRank (minutes)': 'HodgeRank, minutes'}
def name(m): b = m.replace(' (supervised)', ''); return ('ALTIBIKE' if m == 'ALTIBIKE' else nice.get(b, b)) + ('$^{*}$' if 'superv' in m else '')
def head(L, t): L.append(('\\midrule\n' if L else '') + '\\multicolumn{18}{@{}l}{' + t + '}\\\\')
def full(X, d, best):
    ms = list(X); A = np.array([[X[m][k] for k in ALL + ['design', 'held']] for m in ms]); o = A.max(0) if best == 'max' else A.min(0); return '\n'.join(name(m) + ' & ' + ' & '.join(('\\textbf{%s}' if abs(round(A[i, j], d) - round(o[j], d)) < 1e-9 else '%s') % f(A[i, j], d) for j in range(A.shape[1])) + '\\\\' for i, m in enumerate(ms))


H, D, T, Tr = S['wind_H'], S['wind_D'], S['terrain_rmse'], S['terrain_r']; flat = [S['flat'][k] for k in ALL]; t0 = {k: np.load(f'{ROOT}/cache/city_{k}.npz')['t'] for k in ALL}; day = {k: [pd.Timestamp(int(q(t)), unit='s') for q in (np.min, np.max)] for k, t in t0.items()}; del t0
# ---- article
per = lambda k: str(day[k][0].year) if day[k][0].year == day[k][1].year else f'{day[k][0].year}--{day[k][1].year}'
W['I'] = '\n'.join(line(k, per(k), th(R[k]['docks']), f(R[k]['trips'] / 1e6), th(R[k]['trips_h']), f(R[k]['sd_h'], 1), str(len(np.load(f'{ROOT}/cache/wind_{k}.npz')['name']))) for k in ALL)
E, V = [{k: json.load(open(f'{ROOT}/results_ebike/{n}_{k}.json')) for k in ('sf', 'dc', 'bos', 'chi')} for n in ('ebikegain', 'ebikewind')]; B = {k: json.load(open(f'{ROOT}/results_ebike/ebike_{k}.json')) for k in ('sf', 'dc', 'bos')}
W['II'] = '\n'.join(f"{NM[k]}, {E[k]['year']} & " + (f"{f(B[k]['classic']['b'])} & {f(B[k]['electric']['b'])}" if k in B else 'flat & flat') + f" & {f(100 * E[k]['classic']['a'])} & {f(100 * E[k]['electric']['a'])} & {f(V[k]['classic']['H']['r'], 3)} & {f(V[k]['electric']['H']['r'], 3)}\\\\" for k in E)
bold = lambda s: '\\textbf{' + s + '}'; L = [f"ALTIBIKE & {bold(f(T['ALTIBIKE']['design']))} & {bold(f(T['ALTIBIKE']['held']))} & {bold(f(Tr['ALTIBIKE']['held']))} & \\\\"]
for m in [m for m in T if m != 'ALTIBIKE'][:5]: L.append(f"{name(m)} & {f(T[m]['design'])} & {f(T[m]['held'])} & {f(Tr[m]['held'])} & {int(T[m]['wins'])}\\\\")
L.append(f"Flat map & {f(mr(flat)[0])} & {f(mr(flat)[1])} & & {sum(T['ALTIBIKE'][k] < S['flat'][k] for k in ALL)}\\\\"); W['III'] = '\n'.join(L)
LL = J('lead_learned'); L = [f"ALTIBIKE & {bold(f(H['ALTIBIKE']['design'], 3))} & {bold(f(H['ALTIBIKE']['held'], 3))} & {bold(f(D['ALTIBIKE']['held'], 3))} & \\\\"]
for m in ('BiGRU (supervised)', 'TSMixer (supervised)', 'LightGBM (supervised)', 'Kalman smoother', 'Ridge', 'Kernel least squares', 'Huber'): q = LL.get(m.split(' (')[0] + '|raw') if 'superv' in m else None; L.append(f"{name(m)} & {f(H[m]['design'], 3)} & {f(H[m]['held'], 3)} & {f(D[m]['held'], 3)} & {ivl((q['lead'], q['lo'], q['hi']) if q else BS['held'][m])}\\\\")
W['IV'] = '\n'.join(L); R2 = {k: J('reg2_' + k) for k in ALL}; HV = {k: J('hv_' + k) for k in ALL if have('hv_' + k)}; L = []
for k in BUSY: r, h = R2[k], HV.get(k); L.append(f'{NM[k]} & ' + (f"{f(r['rmse']['station'])} & {ci(r['red']['station+bikes'])}" if 'station' in r['rmse'] else ' & ') + f" & {f(r['rmse']['regional'])} & {ci(r['red']['regional+bikes'])} & " + (f"{f(h['rmse']['analysis'])} & {ci(h['red']['analysis+bikes'])}" if h else ' & ') + '\\\\' + mid(k))
W['V'] = '\n'.join(L)
# ---- supplementary material
G = J('spread'); dt = lambda t: f'{t:%b} {t.day}, {t.year}'; W['S-I'] = '\n'.join(line(k, dt(day[k][0]), dt(day[k][1]), th(G[k]['pairs']), th(G[k]['two']), f(G[k]['dur'], 1), f(G[k]['L']), f(100 * G[k]['dev'], 0)) for k in ALL)
C = J('combos'); W['S-IV'] = '\n'.join(line(k, *[f(C['spread'][k][c]) for c in ('member', 'other', 'member_morning', 'other_sunday')]) for k in ALL if k in C['spread'])
w = J('weights'); W['S-V'] = '\n'.join(row(t, (lambda v: v + mr(v))([w[k][n] for k in ALL]), 3) for n, t in (('equal', 'One value'), ('rider', 'Type of rider and hour'), ('pair', 'Dock pair'), ('pair and rider', 'Dock pair, rider, and hour'), ('network', 'Network')))
W['S-VI'], W['S-VII'], W['S-XX'] = full(H, 3, 'max'), full(D, 3, 'max'), full(Tr, 2, 'max'); W['S-XIX'] = full(T, 2, 'min') + '\n\\midrule\n' + row('Flat map', flat + mr(flat), 2)
FR = ('Kalman smoother', 'Ridge', 'Kernel least squares', 'Huber'); L = [line(k, str(BS['city'][k]['weeks']), ivl([BS['city'][k]['ALTIBIKE'][q] for q in ('r', 'lo', 'hi')]), *[ivl(BS['city'][k][m]['lead']) for m in FR]) for k in ALL]
for g, n in (('design', 'Development mean'), ('held', 'Test mean')): L.append(('\\midrule\n' if g == 'design' else '') + n + ' & & & ' + ' & '.join(ivl(BS[g][m]) for m in FR) + '\\\\')
W['S-VIII'] = '\n'.join(L); L = []
for tag, t in (('raw', 'Own input'), ('clean', 'Residuals of ALTIBIKE as input')):
    L.append(('\\midrule\n' if L else '') + '\\multicolumn{4}{@{}l}{' + t + '}\\\\')
    for m in ('BiGRU', 'TSMixer', 'LightGBM'): v = LL[f'{m}|{tag}']; L.append(f"{m} & {f(v['mean'], 3)} & {ivl((v['lead'], v['lo'], v['hi']))} & {sum(x[2] > 0 for x in v['regions'].values())} / {sum(x[3] < 0 for x in v['regions'].values())}\\\\")
W['S-IX'] = '\n'.join(L); q = J('sameinput'); best = {}
for c in q['sf']:                                                          # smoothing chosen in the development regions
    m, v = c.split('|')[0], [q[k][c][0] for k in ALL]
    if m not in best or np.mean(v[:6]) > np.mean(best[m][:6]): best[m] = v
A17 = [H['ALTIBIKE'][k] for k in ALL]; W['S-X'] = '\n'.join([row('ALTIBIKE', A17 + mr(A17), 3)] + [row(name(m), v + mr(v), 3) for m, v in sorted(best.items(), key=lambda t: -np.mean(t[1][6:]))])
d = collections.defaultdict(dict)
for l in open(f'{ROOT}/out/learned15.jsonl'): r = json.loads(l); d[r['method']][r['city']] = r['H']
L = [row('ALTIBIKE', A17 + mr(A17), 3)]
for m in ('BiGRU', 'TSMixer', 'LightGBM'):
    for t, X in ((', 5 or 6', H[m + ' (supervised)']), (', 14', d[m])): v = [X[k] for k in ALL]; L.append(row(m + t, v + mr(v), 3))
W['S-XI'] = '\n'.join(L); sc = J('scales'); L = []
for i, t in ((1, 'Departure from the mean of the day'), (2, 'Change over 3~h'), (3, 'Change over 6~h')):
    head(L, t)
    for g, n in (('ALTIBIKE',) * 2, ('Kalman smoother',) * 2, ('Ridge',) * 2, ('Kernel regression',) * 2, ('Huber',) * 2, ('station', 'One station')): v = [sc[k][g][i] if g in sc[k] else np.nan for k in ALL]; L.append(row(n, v + mr(v), 3))
W['S-XII'] = '\n'.join(L); lv = {k: J('live_' + k) for k in ALL}; W['S-XIII'] = '\n'.join(row(n, (lambda v: v + mr(v))([lv[k][g] for k in ALL]), 3) for g, n in (('live', 'Up to the current hour'), ('smooth', 'With later hours'), ('whole', 'Whole log')))
L, M, Q = [], [], []
for k in ALL:
    r = R2[k]; e, c = r['rmse'], r['red']; g = lambda n: f(e[n]) if n in e else ''; q = lambda n: ci(c[n]) if n in c else ''
    L.append(line(k, str(r['year']), str(r['stations']), g('mean'), g('bikes'), g('station'), g('regional'), g('regional+station'))); M.append(line(k, q('station+bikes'), q('regional+bikes'), q('regional+station+bikes'), q('station+other'), q('regional+station+other')))
    if k in HV: h = HV[k]; e, c = h['rmse'], h['red']; Q.append(f"{NM[k]} & {h['year']} & {f(h['r_analysis'], 3)} & {g('analysis')} & {g('analysis+station')} & {q('analysis+bikes')} & {q('analysis+station+bikes')} & {q('analysis+other')} & {q('analysis+station+other')}\\\\" + ('\n\\midrule' if k == 'jc' else ''))
W['S-XIV'], W['S-XV'], W['S-XVI'] = ['\n'.join(v) for v in (L, M, Q)]; ts = J('timescale'); L = []
for g, t in (('bikes', 'Bikes'), ('station', 'One station')):
    head(L, t)
    for q in ('1 h', '3 h', '6 h', '1 d', '3 d', '7 d'): v = [ts[k][g][q] if g in ts[k] else np.nan for k in ALL]; L.append(row(q.replace(' ', '~'), v + mr(v), 3))
W['S-XVII'] = '\n'.join(L); c = J('calibration'); W['S-XVIII'] = '\n'.join(line(k, f(c[k]['constant']), f(c[k]['gain'], 0), f(c[k]['error']), f(R[k]['H_none']), f(R[k]['gain'], 0), f(R[k]['H_rmse']), f(R[k]['H_angle'], 0), f(R[k]['split_half'], 3), f(R[k]['reliability'], 3), f(R[k]['station_r'], 3), f(R[k]['bike_station_r'], 3)) for k in ALL)
pl = J('plane'); L = []
for k in ALL: z = np.load(f'{ROOT}/results_main/main_{k}.npz'); X = np.c_[z['x'], z['y']]; X = X - X.mean(0); L.append(line(k, f(np.hypot(*pl[k]['mean_wind']), 1), f(np.hypot(*pl[k]['pred'])), f((X @ np.array(pl[k]['pred'])).std())))
W['S-XXI'] = '\n'.join(L)
A = S['wind_ablation']; W['S-XXII'] = '\n'.join(row(n, [A[a][k] for k in ALL + ['design', 'held']], 3) for a, n in (('full', 'Full method'), ('w/o hourly state', 'Without the link of hours'), ('online (forward only)', 'Without later hours'), ('w/o trust network', 'Without trip weights'), ('w/o tide removal', 'Without commuter removal'), ('w/o pooled expected time', 'Without pooled times'), ('w/o terrain in expected time', 'Without climb in the time')))
A = S['terrain_ablation']; W['S-XXIII'] = '\n'.join([row(n, [A[a][k] for k in ALL + ['design', 'held']], 2) for a, n in (('full', 'Full method'), ('w/o time evidence', 'Without trip times'), ('w/o robust noise', 'Without robust weights'), ('w/o spatial prior', 'Without the terrain prior'), ('w/o demand evidence', 'Without demand'), ('w/o wind removal', 'Without wind removal'))] + [row(n, (lambda v: v + mr(v))([C['rmse'][q][k] for k in ALL]), 2) for q, n in (('no prior, no demand', 'Without prior and demand'), ('no prior, no demand, no robust', 'Without all three'))])
s = {k: J('short_' + k) for k in BUSY}; L = []
for n in ('3', '7', '14', '28', '90'):
    for j, t in ((0, 'kept'), (1, 'removed')): v = [s[k][n][j] for k in BUSY]; L.append((f'{n} days' if j == 0 else '') + f' & {t} & ' + ' & '.join(f(x) for x in v + [np.mean(v)]) + '\\\\')
W['S-XXIV'] = '\n'.join(L); G = J('law')['regions']; W['S-XXV'] = '\n'.join(line(k, th(G[k]['trips_h']), f(G[k]['response']), f(G[k]['wind'], 1), f(G[k]['noise']), *[f(G[k][q], 3) for q in ('S', 'predicted', 'common', 'r')]) for k in ALL)
X = S['extra']; pick = lambda k, g, key, val: next((r for r in X[k][g] if abs(r[key] - val) < 1e-9), None); L = []
for g, key, t, vals in (('riders', 'frac', 'Share of the trips', (.5, .25, .12, .06, .03, .015)), ('docks', 'keep', 'Share of the docks', (.5, .25, .12))):
    L.append(('\\midrule\n' if L else '') + '\\multicolumn{19}{@{}l}{' + t + '}\\\\'); L += [f'{100 * q:g}\\% & ' + ' & '.join(f(c['H'], 3) if c else '' for c in [pick(k, g, key, q) for k in ALL]) + ' &  &  & \\\\' for q in vals]
L.append('\\midrule\n\\multicolumn{19}{@{}l}{Step of the clock}\\\\')
for m in (0, 1, 2, 5, 10, 15, 20): c = [pick(k, 'clock', 'minutes', m) for k in ALL]; L.append(('As in the log' if m == 0 else f'{m}~min') + ' & ' + ' & '.join(f(r['H'], 3) for r in c) + f" & {f(np.mean([r['H'] for r in c]), 3)} & {f(np.mean([r['T_r'] for r in c]))} & {f(np.mean([r['T_rmse'] for r in c]))}\\\\")
W['S-XXVI'] = '\n'.join(L); PL = J('placebo'); L = []
for k in ALL: l = PL['lag'][k]; b = max(l, key=l.get); sh = PL['shift'][k]; L.append(line(k, f(l['0'], 3), b.replace('-', '$-$'), f(l[b], 3), str(len(sh)), f(np.mean(sh), 3), f(max(sh), 3)))
W['S-XXVII'] = '\n'.join(L); z, wc = S['terrain_z'], S['wind_cover']; hc = lambda k, p: np.mean(np.abs(z[k]) < norm.ppf(.5 + p / 2)); PQ = (.5, .8, .9, .95)
W['S-XXVIII'] = '\n'.join(row(f'Height, {100 * p:.0f}\\%', (lambda v: v + mr(v))([hc(k, p) for k in ALL]), 2) for p in PQ) + '\n\\midrule\n' + '\n'.join(row(f'Wind, {100 * p:.0f}\\%', (lambda v: v + mr(v))([wc[k][str(p)] for k in ALL]), 2) for p in PQ)
LO = J('localize'); L = []                                                # station names as in the database
for k in ('chi', 'mtl', 'bos', 'lon', 'dc', 'nyc'): s = sorted(LO[k]['stations'], key=lambda q: -q[3]); L.append(f"{NM[k]} & {LO[k]['year']} & {len(s)} & " + ' & '.join(f'{q[4].title()} & {f(q[2], 0)} & {f(q[3], 3)}' for q in s[:2]) + '\\\\')
W['S-XXIX'] = '\n'.join(L); U = lambda t, d: -float(np.array(t) @ np.array(d)) / np.hypot(*d); L, M = [], []
for k in ALL:
    m, x, q = J('match_' + k), J('cross_' + k), J('desh_' + k); up = lambda t: U(t, x['dW']); v = [np.hypot(*m['dW']), m['r2'], abs(m['angle']), U(m['with']['tilt'], m['dW']), up(x['kept']['tilt']), up(np.array(x['pred']) / R[k]['split_half']), up(q['removed']['tilt']), np.mean([U(c['tilt'], c['dW']) for c in x['other']]), x['kept']['rms'], q['removed']['rms']]; M.append(v); L.append(line(k, *[f(a, d) for a, d in zip(v, (1, 2, 1, 2, 2, 2, 2, 2, 2, 2))]))
M = np.array(M); L += ['\\midrule'] + [n + ' &  &  &  & ' + ' & '.join(f(a) for a in M[i].mean(0)[3:]) + '\\\\' for n, i in (('Development mean', slice(0, 6)), ('Test mean', slice(6, 15)), ('Mean', slice(0, 15)))]; L.append('Mean magnitude &  &  &  & ' + ' & '.join(f(a) for a in np.abs(M).mean(0)[3:8]) + ' &  & \\\\'); W['S-XXX'] = '\n'.join(L)
W['S-XXXI'] = '\n'.join(f"{NM[k]}, {E[k]['year']} & " + (' & '.join(ivl([B[k][t][q] for q in ('b', 'lo', 'hi')], 2) for t in ('classic', 'electric')) if k in B else ' & ') + ' & ' + ' & '.join(ivl([100 * E[k][t][q] for q in ('a', 'lo', 'hi')], 2) for t in ('classic', 'electric')) + f" & {ivl(E[k]['ratio'], 2)} & {f(V[k]['n'] / 1e6)}\\\\" for k in E)
for n, t in W.items(): open(f'{OUT}/table_{n}.tex', 'w').write(t + '\n')
print(len(W), 'tables in', OUT)
