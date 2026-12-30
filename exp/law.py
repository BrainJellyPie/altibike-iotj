"""One law for all regions: correlation with stations from the signal-to-noise ratio of an hour; two constants from the development regions."""
import os, json, numpy as np
from scipy.optimize import least_squares
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(f'{ROOT}/out/summary.json')); Q = json.load(open(f'{ROOT}/out/response.json')); X = S['extra']; ALL = list(Q); DEV = ALL[:6]; f = lambda p, x: p[0] * np.sqrt(p[1] * x / (1 + p[1] * x)); out = dict(regions={})
for k in ALL:
    R_ = X[k]['riders']; a = R_[0]; q = (Q[k]['response'] / 100 * Q[k]['wind sd'] / Q[k]['noise']) ** 2 / 4; N = a['nday'] / a['frac'] / a['hours']; out['regions'][k] = dict(per_trip=q, trips_h=N, S=q * N, r=S['wind_H']['ALTIBIKE'][k], thin=[[q * r['nday'] / a['hours'], r['H']] for r in R_], response=Q[k]['response'], noise=Q[k]['noise'], wind=Q[k]['wind sd'])
P = lambda ks: np.array([p for k in ks for p in [[out['regions'][k]['S'], out['regions'][k]['r']]] + out['regions'][k]['thin']]); D = P(DEV); s = least_squares(lambda p: f(p, D[:, 0]) - D[:, 1], [.9, 8]).x; out['r0'], out['hours'] = map(float, s)
for k in ALL: out['regions'][k]['predicted'] = float(f(s, out['regions'][k]['S']))
cb = float(np.median([out['regions'][k]['response'] for k in DEV])); out['common_beta'] = cb
for k in ALL: v = out['regions'][k]; v['common'] = float(f(s, v['trips_h'] * (cb / 100 * v['wind'] / v['noise']) ** 2 / 4))
T = ALL[6:]; q8 = [k for k in T if k != 'mex']; A8 = np.array([[out['regions'][k]['common'], out['regions'][k]['r']] for k in q8]); out['common_rms8'] = float(np.sqrt(np.mean((A8[:, 0] - A8[:, 1]) ** 2))); out['common_corr8'] = float(np.corrcoef(A8.T)[0, 1]); e = np.array([out['regions'][k]['predicted'] - out['regions'][k]['r'] for k in T]); out['test_rms'] = float(np.sqrt((e ** 2).mean())); A = P(T); out['test_rms_all'] = float(np.sqrt(np.mean((f(s, A[:, 0]) - A[:, 1]) ** 2))); Y, Z = np.array([out['regions'][k]['r'] for k in T]), np.array([out['regions'][k]['predicted'] for k in T]); out['test_corr'] = float(np.corrcoef(Y, Z)[0, 1])
md = {a: float(np.median([out['regions'][k][a] for k in ALL])) for a in ('response', 'wind', 'noise')}; need = lambda r: float((r / s[0]) ** 2 / (1 - (r / s[0]) ** 2) / s[1] / ((md['response'] / 100 * md['wind'] / md['noise']) ** 2 / 4)); out['median'] = md; out['trips for'] = {str(r): need(r) for r in (.5, .7, .8)}; print({a: b for a, b in out.items() if a != 'regions'}, 'sd of test r', Y.std()); json.dump(out, open(f'{ROOT}/out/law.json', 'w'))
for k in ALL: v = out['regions'][k]; print(k, round(v['trips_h']), {a: round(v[a], 3) for a in ('response', 'wind', 'noise', 'S', 'predicted', 'r')})
