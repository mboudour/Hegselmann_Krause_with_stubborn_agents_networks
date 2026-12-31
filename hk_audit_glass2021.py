"""Check of the stopping rule used by Glass and Glass (2021, Computational Economics 58(3),
doi:10.1007/s10614-020-10049-7): HK dynamics on a complete population of 200 regular agents with
two stubborn groups (opinions 1 and 0, sizes as averaging weights).

Each run is stopped by their rule (no opinion changes by more than 1e-5 in one step) and the
followers (|x - R| < 1e-3) are counted; the run is then continued until the exact stopping test
certifies the final pattern, and the followers are counted again at the exact limit.

Usage:  python hk_audit_glass2021.py
Writes: simulations/audit/glass_audit_summary.csv  (Figure 1 design, 14 x 14 sizes, 4 bounds, 200 runs)
        simulations/audit/glass_fig3_lines.csv     (Figure 3 lines, bound 0.5, 1000 runs per point)
"""

import numpy as np

TOL_GLASS = 1e-5     # Glass & Glass (2021), Sect. 2: stop when |x_i(t+1)-x_i(t)| <= 1e-5 for all i
FOLLOW = 1e-3        # follower if |x_i - R| < 1e-3
CHECK = 10           # check the exact stopping test every 10 steps after the Glass stop
T_MAX = 20000

def step(X, eps, w1, w2, R1, R2):
    R, n = X.shape
    X = np.sort(X, axis=1)
    off = (np.arange(R)[:, None] * 10.0)
    flat = (X + off).ravel()
    lo = np.searchsorted(flat, flat - eps, 'left')
    hi = np.searchsorted(flat, flat + eps, 'right')
    cs = np.concatenate([[0.0], np.cumsum(X.ravel())])
    S = (cs[hi] - cs[lo]).reshape(R, n)
    cnt = (hi - lo).reshape(R, n).astype(float)
    in1 = np.abs(X - R1) <= eps
    in2 = np.abs(X - R2) <= eps
    Xn = (S + w1 * R1 * in1 + w2 * R2 * in2) / (cnt + w1 * in1 + w2 * in2)
    sig = np.concatenate([(lo.reshape(R, n) - (np.arange(R)[:, None] * n)),
                          (hi.reshape(R, n) - (np.arange(R)[:, None] * n)),
                          in1, in2], axis=1)
    return X, Xn, sig

def certify(x, eps, w1, w2, R1, R2, boundary=None):
    """Exact stopping test on the complete population. Returns (ok, y)."""
    n = len(x)
    D = np.abs(x[:, None] - x[None, :])
    A = D <= eps
    in1 = np.abs(x - R1) <= eps
    in2 = np.abs(x - R2) <= eps
    d = A.sum(1) + w1 * in1 + w2 * in2
    order = np.argsort(x)
    xs = x[order]
    breaks = np.where(np.diff(xs) > eps)[0]
    comps = np.split(order, breaks + 1)
    y = np.empty(n)
    for C in comps:
        if in1[C].any() or in2[C].any():
            W = A[np.ix_(C, C)] / d[C][:, None]
            b = (w1 * R1 * in1[C] + w2 * R2 * in2[C]) / d[C]
            y[C] = np.linalg.solve(np.eye(len(C)) - W, b)
        else:
            dc = A[np.ix_(C, C)].sum(1)
            y[C] = np.dot(dc, x[C]) / dc.sum()
    Dy = np.abs(y[:, None] - y[None, :])
    same = np.array_equal(Dy <= eps, A) and np.array_equal(np.abs(y - R1) <= eps, in1) \
        and np.array_equal(np.abs(y - R2) <= eps, in2)
    if not same:
        return False, y
    iu = np.triu_indices(n, 1)
    m = min(np.min(np.abs(Dy[iu] - eps)), np.min(np.abs(np.abs(y - R1) - eps)),
            np.min(np.abs(np.abs(y - R2) - eps)))
    r = np.max(np.abs(x - y))
    if boundary is not None and m < boundary:
        return 'boundary', y
    return (2 * r < m), y

def run_setting(eps, w1, w2, R1=1.0, R2=0.0, n=200, runs=200, seed=0, boundary=None):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.random((runs, n)), axis=1)
    t = 0
    Tg = np.full(runs, -1); xstop = np.zeros((runs, n))
    last_change = np.zeros(runs, dtype=int)
    cert_t = np.full(runs, -1); ylim = np.zeros((runs, n)); bnd = np.zeros(runs, dtype=bool)
    prev_sig = None
    active = np.arange(runs)
    while active.size and t < T_MAX:
        Xa, Xn, sig = step(X[active], eps, w1, w2, R1, R2)
        X[active] = Xa
        if prev_sig is not None:
            ch = np.any(sig != prev_sig[active], axis=1)
            last_change[active[ch]] = t
        if prev_sig is None:
            prev_sig = np.zeros((runs, sig.shape[1]), dtype=sig.dtype)
        prev_sig[active] = sig
        dmax = np.max(np.abs(Xn - Xa), axis=1)
        newstop = (Tg[active] < 0) & (dmax <= TOL_GLASS)
        idx = active[newstop]
        Tg[idx] = t; xstop[idx] = Xa[newstop]
        X[active] = Xn
        t += 1
        if t % CHECK == 0:
            keep = []
            for k, r in enumerate(active):
                if Tg[r] >= 0:
                    ok, y = certify(X[r], eps, w1, w2, R1, R2, boundary)
                    if isinstance(ok, str):
                        bnd[r] = True
                        continue
                    if ok:
                        cert_t[r] = t; ylim[r] = y
                        continue
                keep.append(r)
            active = np.array(keep, dtype=int)
    out = dict(
        Tg=Tg, freeze=last_change, cert=cert_t, boundary=bnd,
        f1_stop=(np.abs(xstop - R1) < FOLLOW).sum(1), f2_stop=(np.abs(xstop - R2) < FOLLOW).sum(1),
        f1_lim=(np.abs(ylim - R1) < FOLLOW).sum(1), f2_lim=(np.abs(ylim - R2) < FOLLOW).sum(1),
        ylim_xstop_max=np.max(np.abs(ylim - xstop), axis=1))
    return out


SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 200]
EPS = [0.2, 0.3, 0.4, 0.5]

def figure1_grid():
    import pandas as pd
    rows = []
    for e in EPS:
        for a in SIZES:
            for b in SIZES:
                seed = int(round(1000 * e)) * 1000000 + a * 1000 + b
                o = run_setting(e, a, b, runs=200, seed=seed)
                cert = o['cert'] >= 0
                d1 = o['f1_lim'] - o['f1_stop']; d2 = o['f2_lim'] - o['f2_stop']
                rows.append(dict(eps=e, w1=a, w2=b, runs=200, uncertified=int((~cert).sum()),
                    stop_before_freeze=int(((o['Tg'] < o['freeze']) & cert).sum()),
                    runs_count_changed=int((((d1 != 0) | (d2 != 0)) & cert).sum()),
                    f1_stop=o['f1_stop'][cert].mean() if cert.any() else np.nan,
                    f1_lim=o['f1_lim'][cert].mean() if cert.any() else np.nan,
                    f2_stop=o['f2_stop'][cert].mean() if cert.any() else np.nan,
                    f2_lim=o['f2_lim'][cert].mean() if cert.any() else np.nan,
                    max_abs_d1=int(np.abs(d1[cert]).max()) if cert.any() else 0,
                    max_err=float(o['ylim_xstop_max'][cert].max()) if cert.any() else np.nan,
                    Tg_med=float(np.median(o['Tg'])), Tg_max=int(o['Tg'].max()),
                    freeze_max=int(o['freeze'].max())))
        print('bound', e, 'done', flush=True)
    pd.DataFrame(rows).to_csv('simulations/audit/glass_audit_summary.csv', index=False)

def figure3_lines():
    import pandas as pd
    rows = []
    for line, (a0, b0, a1) in {'3a': (20, 60, 60), '3b': (4, 20, 20)}.items():
        for w1 in range(a0, a1 + 1, 4 if line == '3a' else 1):
            w2 = a0 + b0 - w1
            o = run_setting(0.5, w1, w2, runs=1000, seed=7 * 10**7 + w1 * 1000 + w2, boundary=1e-9)
            cert = o['cert'] >= 0
            rows.append(dict(fig=line, w1=w1, w2=w2, runs=1000, certified=int(cert.sum()),
                boundary=int(o['boundary'].sum()),
                diff_stop=float((o['f1_stop'] - o['f2_stop'])[cert].mean()),
                diff_limit=float((o['f1_lim'] - o['f2_lim'])[cert].mean()),
                changed=int((((o['f1_lim'] != o['f1_stop']) | (o['f2_lim'] != o['f2_stop'])) & cert).sum()),
                none_stop=int(((o['f1_stop'] + o['f2_stop'])[cert] == 0).sum()),
                none_limit=int(((o['f1_lim'] + o['f2_lim'])[cert] == 0).sum())))
    pd.DataFrame(rows).to_csv('simulations/audit/glass_fig3_lines.csv', index=False)

if __name__ == '__main__':
    import os
    os.makedirs('simulations/audit', exist_ok=True)
    figure1_grid()
    figure3_lines()
