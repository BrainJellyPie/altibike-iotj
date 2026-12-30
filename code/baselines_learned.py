"""Learned comparison methods.  They are trained on other regions with surveyed heights (terrain) or station winds (wind).
usage: python baselines_learned.py CACHE MAINDIR OUT.jsonl {terrain|wind} [workers]
Design regions: leave one region out.  Held-out regions: trained on all six design regions, several seeds.
"""
import sys, os, json, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from multiprocessing import get_context
import data, terrain as T, wind as W, baselines_free as B, refwind as R
DES, HELD = data.DESIGN, data.HELD


# =================================================================== terrain on the dock graph
def gpack(p, minc=3):
    """directed graph with both directions of every pair"""
    q = (p['nf'] + p['nb']) >= 6; i, j, L = p['i'][q], p['j'][q], p['L'][q]; nf, nb, cf, cb = [p[c][q] for c in ('nf', 'nb', 'cf', 'cb')]; two = (cf >= minc) & (cb >= minc); dl = np.where(two, p['mf'][q] - p['mb'][q], 0); dq = np.where(two[:, None], p['qf'][q] - p['qb'][q], 0); ms = np.where(two, (p['mf'][q] + p['mb'][q]) / 2, np.maximum(p['mf'][q], p['mb'][q])); slow = ms - np.log(L); slow = np.clip(slow - np.median(slow), -1, 1)
    fl = np.log((nb + 1) / (nf + 1)); mins = np.exp(ms) / 60; A = np.c_[dl * 5, dq * 4, dl * mins / 2, fl, dl * L / 300]; S = np.c_[np.log(L / 1000), np.log(nf + nb) / 3 - 1, slow * 3, two]; n = p['n']; o = np.bincount(i, nf, n) + np.bincount(j, nb, n); d = np.bincount(j, nf, n) + np.bincount(i, nb, n); w = np.minimum(nf, nb) + 1e-3
    asy = (np.bincount(j, w * dl, n) - np.bincount(i, w * dl, n)) / (np.bincount(i, w, n) + np.bincount(j, w, n) + 1e-9); N = np.c_[np.log(o + 1) / 3 - 2, np.log(d + 1) / 3 - 2, np.log((o + 1) / (d + 1)), asy * 10, p['x'] / 5, p['y'] / 5]; f = lambda v: torch.tensor(np.asarray(v, np.float32)); t = lambda v: torch.tensor(np.asarray(v, np.int64))
    return dict(n=n, src=t(np.r_[i, j]), dst=t(np.r_[j, i]), A=f(np.r_[A, -A]), S=f(np.r_[S, S]), N=f(N), h=f(p['h']), nij=f(np.r_[nf, nb]), a=i, b=j, An=A, Sn=S, w=1 / (1 / np.maximum(cf, .3) + 1 / np.maximum(cb, .3)), L=L)


def agg(x, ix, n, w=None): o = torch.zeros(n, x.shape[1]).index_add(0, ix, x if w is None else x * w); return o


class MP(nn.Module):
    """kind: gat (GATv2 attention), dir (Dir-GNN, separate in and out neighbours), gps (message passing + global attention), rank (GNNRank: encoder + unrolled proximal steps)"""
    def __init__(s, kind, d=48, layers=3):
        super().__init__(); s.k = kind; s.n = nn.Linear(6, d); s.e = nn.Sequential(nn.Linear(12, d), nn.SiLU(), nn.Linear(d, d)); s.l = nn.ModuleList(); s.o = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1)); s.st = nn.Parameter(torch.zeros(6)); s.y = nn.Linear(8, 1, bias=False)
        for _ in range(layers): s.l.append(nn.ModuleDict(dict(m=nn.Sequential(nn.Linear(3 * d, d), nn.SiLU()), a=nn.Linear(3 * d, 4), i=nn.Linear(d, d), o=nn.Linear(d, d), u=nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d)), nm=nn.LayerNorm(d), **(dict(g=nn.MultiheadAttention(d, 4, batch_first=True), gn=nn.LayerNorm(d)) if kind == 'gps' else {}))))
    def forward(s, c):
        n, i, j = c['n'], c['src'], c['dst']; x = s.n(c['N']); e = s.e(torch.cat([c['A'], c['S']], 1)); deg = torch.bincount(j, minlength=n).clamp(min=1).float()[:, None]
        for L in s.l:
            z = torch.cat([x[i], x[j], e], 1); m = L['m'](z)
            if s.k == 'gat':
                a = L['a'](F.leaky_relu(z, .2)); a = a - a.max(); a = torch.exp(a); a = a / (torch.zeros(n, 4).index_add(0, j, a)[j] + 1e-9); H = m.view(len(j), 4, -1) * a[:, :, None]; g = agg(H.reshape(len(j), -1), j, n)
            else: w = torch.sigmoid(L['a'](z)[:, :1]); w2 = c['nij'][:, None] / 50; g = L['i'](agg(m, j, n, w * w2 / (1 + w2)) / deg) + L['o'](agg(m, i, n, (1 - w) * w2 / (1 + w2)) / deg)
            x = L['nm'](x + L['u'](torch.cat([x, g], 1)))
            if s.k == 'gps': q = x[None]; x = L['gn'](x + L['g'](q, q, q, need_weights=False)[0][0])
        h = 10 * s.o(x)[:, 0]; h = h - h.mean()
        if s.k == 'rank':                                                      # proximal steps on the edge misfit, as in GNNRank
            y = 10 * s.y(c['A'])[:, 0]; w = c['nij'] / (c['nij'] + 10); D = torch.zeros(n).index_add(0, j, w) + 1e-3
            for k in range(6): h = h - torch.sigmoid(s.st[k]) * torch.zeros(n).index_add(0, j, w * (h[j] - h[i] - y)) / D; h = h - h.mean()
        return h


class MagNet(nn.Module):
    """spectral convolution with the magnetic Laplacian of the trip counts"""
    def __init__(s, d=48, K=3, layers=2, q=.25): super().__init__(); s.q = q; s.K = K; s.i = nn.Linear(6 + 8, d); s.W = nn.ParameterList([nn.Parameter(torch.randn(K, d, d) / d ** .5 / K) for _ in range(layers)]); s.o = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
    def forward(s, c):
        n = c['n']
        if 'mag' not in c:
            M = torch.zeros(n, n); M[c['src'], c['dst']] = c['nij']; A = (M + M.T) / 2; A = torch.log1p(A); d = A.sum(1).clamp(min=1e-6) ** -.5; dl = torch.zeros(n, n); dl[c['src'], c['dst']] = c['A'][:, 0]; th = 2 * np.pi * s.q * torch.tanh(dl + (M - M.T) / (M + M.T + 5)); S = d[:, None] * A * d[None]; c['mag'] = torch.complex(-S * torch.cos(th), -S * torch.sin(th))
        x = s.i(torch.cat([c['N'], agg(c['A'], c['dst'], n) / torch.bincount(c['dst'], minlength=n).clamp(min=1)[:, None]], 1)); x = torch.complex(x, x)
        for W_ in s.W:
            P = [x, c['mag'] @ x]
            for _ in range(s.K - 2): P.append(2 * c['mag'] @ P[-1] - P[-2])
            x = sum(p @ torch.complex(w, torch.zeros_like(w)) for p, w in zip(P, W_)); m = (x.real >= 0).float(); x = x * torch.complex(m, torch.zeros_like(m)) + P[0]
        h = 10 * s.o(torch.cat([x.real, x.imag], 1))[:, 0]; return h - h.mean()


TM = {'GATv2': lambda: MP('gat'), 'Dir-GNN': lambda: MP('dir'), 'GraphGPS': lambda: MP('gps'), 'GNNRank': lambda: MP('rank'), 'MagNet': lambda: MagNet()}


def thin(c, r, cap=2500):
    """a random part of the pairs per training step (edge dropping), which also bounds the cost of a step"""
    m = len(c['src']) // 2
    if m <= cap: return c
    q = torch.tensor(np.sort(r.choice(m, cap, replace=False))); q = torch.cat([q, q + m]); return {**{k: v for k, v in c.items() if k != 'mag'}, **{k: c[k][q] for k in ('src', 'dst', 'A', 'S', 'nij')}}


def fit_terrain(nm, train, seed, steps=250):
    torch.manual_seed(seed); r = np.random.default_rng(seed)
    if nm == 'LightGBM + Hodge':
        import lightgbm as lgb; X, y, w = [], [], []
        for reg in train:
            for c in reg[:3]: dh = c['h'].numpy(); dh = dh[c['b']] - dh[c['a']]; X += [np.c_[c['An'], c['Sn']], np.c_[-c['An'], c['Sn']]]; y += [dh, -dh]; w += [np.full(2 * len(dh), 1 / len(dh))]
        g = lgb.LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=50, n_jobs=1, verbose=-1, random_state=seed, subsample=.8, subsample_freq=1).fit(np.concatenate(X), np.concatenate(y), sample_weight=np.concatenate(w))
        return lambda c: B.hodge(c['n'], c['a'], c['b'], (g.predict(np.c_[c['An'], c['Sn']]) - g.predict(np.c_[-c['An'], c['Sn']])) / 2, c['w'])[0]
    m = TM[nm](); o = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps, 1e-4)
    for _ in range(steps):
        o.zero_grad(); L = 0.
        for reg in train:
            c = reg[r.integers(len(reg))] if r.random() > .15 else reg[0]
            if c['n'] > 260 and r.random() < .7: c = min(reg, key=lambda q: q['n'])
            c = thin(c, r); h = m(c); s = c['h'].std(); L = L + (F.smooth_l1_loss(h, c['h'], beta=5.) + .1 * F.smooth_l1_loss(h[c['dst']] - h[c['src']], c['h'][c['dst']] - c['h'][c['src']], beta=10.)) / s
        (L / len(train)).backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.); o.step(); sc.step()
    def f(c):
        with torch.no_grad(): return m(c).numpy().astype(float)
    return f


def packs(C):
    p = f'{C}/graph_packs.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    P = {}
    for k in DES + HELD:
        z = data.load(C, k); P[k] = [gpack(T.pairstats(z))]
        if k in DES:
            for i, (f, q) in enumerate(((.4, 1.), (.12, 1.), (1., .5), (.4, .6), (.15, .5))): P[k].append(gpack(T.pairstats(T.subsample(z, f, q, i))))
        print(k, P[k][0]['n'], flush=True)
    pickle.dump(P, open(p, 'wb')); return P


# =================================================================== wind from hourly heading profiles
class Seq(nn.Module):
    def __init__(s, kind, k=28, d=64, layers=2, win=72):
        super().__init__(); s.k = kind; s.i = nn.Linear(k, d); s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        if kind == 'BiGRU': s.b = nn.GRU(d, d // 2, layers, batch_first=True, bidirectional=True)
        if kind == 'Transformer': s.p = nn.Parameter(torch.randn(1, win, d) * .02); s.b = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, .1, batch_first=True, norm_first=True), layers)
        if kind == 'ModernTCN': s.b = nn.ModuleList([nn.ModuleDict(dict(c=nn.Conv1d(d, d, 25, padding=12, groups=d), n=nn.LayerNorm(d), f=nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)))) for _ in range(3)])
        if kind == 'TSMixer': s.b = nn.ModuleList([nn.ModuleDict(dict(t=nn.Sequential(nn.Linear(win, win), nn.GELU(), nn.Dropout(.1), nn.Linear(win, win)), n=nn.LayerNorm(d), n2=nn.LayerNorm(d), f=nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)))) for _ in range(layers)])
    def forward(s, x):
        x = s.i(x)
        if s.k == 'BiGRU': x = x + s.b(x)[0]
        if s.k == 'Transformer': x = s.b(x + s.p)
        if s.k == 'ModernTCN':
            for b in s.b: x = x + b['f'](b['n'](b['c'](x.transpose(1, 2)).transpose(1, 2)))
        if s.k == 'TSMixer':
            for b in s.b: x = x + b['t'](b['n'](x).transpose(1, 2)).transpose(1, 2); x = x + b['f'](b['n2'](x))
        return s.o(x)


def wdata(C, M, k):
    a = np.load(f'{M}/main_{k}.npz'); h, X = a['feat_h'], a['feat']; hr, ref = a['refh'], a['ref']; ix = np.searchsorted(hr, h); ok = ix < len(hr); ix = np.minimum(ix, len(hr) - 1); Y = np.where((ok & (hr[ix] == h))[:, None], ref[ix], np.nan); day = (h % 24 >= 8) & (h % 24 < 20) & (X[:, 12:].sum(1) > 0) & np.isfinite(Y).all(1); mu = Y[day].mean(0); Y = np.where(day[:, None], Y - mu, 0); a_ = h * np.pi / 12; Xt = np.c_[np.sin(a_), np.cos(a_), np.sin(2 * a_), np.cos(2 * a_)]
    return dict(h=h, X=np.c_[X, Xt].astype(np.float32), Y=Y.astype(np.float32), m=day)


def rot(X, Y, k):
    """turn the whole city by k x 30 degrees"""
    X = np.concatenate([np.roll(X[..., :12], k, -1), np.roll(X[..., 12:24], k, -1), X[..., 24:]], -1); a = k * np.pi / 6; return X, np.stack([Y[..., 0] * np.cos(a) - Y[..., 1] * np.sin(a), Y[..., 0] * np.sin(a) + Y[..., 1] * np.cos(a)], -1)


def lgb_feats(d):
    out = []
    for bw in (0, 2, 6, 15):
        X = d['X'][:, :12] / 10; n = np.expm1(d['X'][:, 12:24] * 3).sum(1) + 1e-6
        if bw: R_ = 3 * bw; k = np.exp(-.5 * (np.arange(-R_, R_ + 1) / bw) ** 2); X = np.stack([np.convolve(X[:, c] * n, k, 'same') for c in range(12)], 1) / np.convolve(n, k, 'same')[:, None]
        an = (np.arange(12) + .5) * np.pi / 6 - np.pi; out += [-X @ np.cos(an), -X @ np.sin(an), X @ np.cos(2 * an), X @ np.sin(2 * an)]
    return np.stack(out + [np.log(n), d['h'] % 24], 1)


def fit_wind(nm, train, seed, steps=1200, win=72):
    r = np.random.default_rng(seed); torch.manual_seed(seed)
    if nm == 'LightGBM':
        import lightgbm as lgb; X = np.concatenate([lgb_feats(d)[d['m']] for d in train]); Y = np.concatenate([d['Y'][d['m']] for d in train]); w = np.concatenate([np.full(d['m'].sum(), 1 / d['m'].sum()) for d in train]); g = [lgb.LGBMRegressor(n_estimators=300, learning_rate=.04, num_leaves=15, min_child_samples=80, n_jobs=1, verbose=-1, random_state=seed, subsample=.8, subsample_freq=1).fit(X, Y[:, i], sample_weight=w) for i in range(2)]
        return lambda d: np.stack([q.predict(lgb_feats(d)) for q in g], 1)
    m = Seq(nm); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); sc = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, steps)
    for _ in range(steps):
        xs, ys, ms = [], [], []
        for _ in range(48):
            d = train[r.integers(len(train))]; s = r.integers(0, len(d['h']) - win); x, y = rot(d['X'][s:s + win], d['Y'][s:s + win], r.integers(12)); xs.append(x); ys.append(y); ms.append(d['m'][s:s + win])
        x, y, q = torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys).astype(np.float32)), torch.tensor(np.stack(ms)); L = ((m(x) - y) ** 2).sum(-1)[q].mean(); o.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sc.step()
    m.eval()
    def f(d):
        X = d['X']; T_ = len(X); O_, c = np.zeros((T_, 2)), np.zeros(T_); st = sorted(set(list(range(0, T_ - win, win // 3)) + [T_ - win])); k = np.hanning(win + 2)[1:-1]
        with torch.no_grad():
            for b in range(0, len(st), 128):
                s = st[b:b + 128]; p = m(torch.tensor(np.stack([X[q:q + win] for q in s]))).numpy()
                for q, v in zip(s, p): O_[q:q + win] += v * k[:, None]; c[q:q + win] += k
        return O_ / c[:, None]
    return f


# =================================================================== jobs
def job(a):
    torch.set_num_threads(1); C, M, kind, nm, test, seed = a; t0 = time.time(); held = test == 'held'; tr = DES if held else [k for k in DES if k != test]; te = HELD if held else [test]; out = []
    if kind == 'terrain':
        P = pickle.load(open(f'{C}/graph_packs.pkl', 'rb')); f = fit_terrain(nm, [P[k] for k in tr], seed)
        for k in te: h = f(P[k][0]); out.append(dict(kind=kind, method=nm, city=k, seed=seed, sec=time.time() - t0, h=[round(float(v), 3) for v in h], **T.score(h, P[k][0]['h'].numpy().astype(float))))
    else:
        f = fit_wind(nm, [wdata(C, M, k) for k in tr], seed)
        for k in te:
            d = wdata(C, M, k); w = f(d); q = d['X'][:, 12:24].sum(1) > 0; hr, ref = R.reference(C, k); s = lambda u: R.score(d['h'][q], w[q], hr, ref, u, gain=1.); out.append(dict(kind=kind, method=nm, city=k, seed=seed, sec=time.time() - t0, H=s('H'), D=s('D')))
    return out


if __name__ == '__main__':
    C, M, O, kind = sys.argv[1:5]; nw = int(sys.argv[5]) if len(sys.argv) > 5 else 2; names = (['LightGBM + Hodge'] + list(TM)) if kind == 'terrain' else ['LightGBM', 'BiGRU', 'ModernTCN', 'TSMixer', 'Transformer']
    if kind == 'terrain': packs(C)
    done = set()
    if os.path.exists(O): done = {(r['kind'], r['method'], 'held' if r['city'] in HELD else r['city'], r['seed']) for r in map(json.loads, open(O))}
    J = [(C, M, kind, nm, t, s) for nm in names for t, s in [('held', s) for s in range(3)] + [(k, s) for k in DES for s in range(1)] if (kind, nm, t, s) not in done]
    with get_context('spawn').Pool(nw) as p, open(O, 'a') as f:
        for r in p.imap_unordered(job, J):
            for q in r: f.write(json.dumps(q) + '\n')
            f.flush(); print(r[0]['method'], r[0]['city'], r[0]['seed'], round(r[0]['sec']), 's', flush=True)
