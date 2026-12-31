"""Simulation experiments for Hegselmann-Krause dynamics with stubborn agents on networks.

Model (d = 1): regular agents average the opinions in their closed neighbourhood
N_i(x) = {i} U {j : ij in E, |x_i - x_j| <= sigma}; stubborn agents never change.

For every run the script iterates the dynamics and, every CHECK steps, computes the
candidate limit x* of the current interaction pattern Gamma:
  * on regular components of Gamma that touch a stubborn agent, x* is the discrete
    harmonic (Dirichlet) extension of the stubborn opinions;
  * on regular components without a stubborn neighbour, x* is the mean of the current
    opinions weighted by 1 + (degree in Gamma), which the affine piece conserves.
If the pattern of x* equals Gamma and 2 r < margin, where r = max_i |x_i(t) - x*_i| and
margin = min over edges of | |x*_i - x*_j| - sigma |, then Gamma(x(s)) = Gamma for all
s >= t (the affine piece is non-expansive in the sup norm), so the interaction pattern
has frozen and x(t) -> x*. The freezing time is the last step at which the pattern
changed. After certification the run is continued for VERIFY steps to check that the
pattern stays fixed and that the distance to x* does not increase.

Usage:
  python hk_simulations.py --out results_dir [--runs 100] [--workers 8]
Outputs: hk_sim_runs.csv (one row per run) and hk_sim_summary.csv (means with
95% percentile-bootstrap intervals, 2000 resamples, seed 0).
"""
import argparse, csv, itertools, os
from multiprocessing import Pool

import numpy as np
import networkx as nx
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

N = 200
MEAN_DEGREE = 8
NETWORKS = ["ER", "WS", "BA"]
SIGMAS = [0.1, 0.2, 0.3]
SHARES = [0.0, 0.05, 0.10, 0.20]
PLACEMENTS = ["hubs", "random"]
T_MAX = 20000
CHECK = 10
VERIFY = 500
CLUSTER_GAP = 1e-6


def make_graph(network, seed):
    if network == "ER":
        p = MEAN_DEGREE / (N - 1)
        for k in itertools.count():
            G = nx.gnp_random_graph(N, p, seed=seed * 1000 + k)
            if nx.is_connected(G):
                return G
    if network == "WS":
        return nx.connected_watts_strogatz_graph(N, MEAN_DEGREE, 0.1, tries=1000, seed=seed)
    if network == "BA":
        return nx.barabasi_albert_graph(N, MEAN_DEGREE // 2, seed=seed)
    raise ValueError(network)


def setup(network, share, placement, seed):
    G = make_graph(network, seed)
    x = np.random.default_rng([seed, 7]).random(N)          # same initial opinions for all settings
    k = int(round(share * N))
    if k == 0:
        S = np.array([], dtype=int)
    elif placement == "hubs":
        S = np.array(sorted(G.nodes, key=lambda v: (-G.degree(v), v))[:k])
    else:
        S = np.random.default_rng([seed, 11, k]).choice(N, size=k, replace=False)
    S = np.random.default_rng([seed, 13, k]).permutation(S)
    x[S[: k // 2]] = 0.0                                      # half of the stubborn agents at 0
    x[S[k // 2:]] = 1.0                                       # the other half at 1
    stub = np.zeros(N, bool); stub[S] = True
    E = np.array([(u, v) for u, v in G.edges() if not (stub[u] and stub[v])])
    return G, x, stub, E[:, 0], E[:, 1]


def step(x, stub, u, v, sigma):
    a = np.abs(x[u] - x[v]) <= sigma
    ua, va = u[a], v[a]
    num = x + np.bincount(ua, x[va], N) + np.bincount(va, x[ua], N)
    cnt = 1.0 + np.bincount(ua, minlength=N) + np.bincount(va, minlength=N)
    xn = num / cnt
    xn[stub] = x[stub]
    return xn, a


def candidate_limit(x, stub, u, v, a):
    """Limit of the affine piece of the current pattern a, started from x."""
    xs = x.copy()
    ua, va = u[a], v[a]
    reg = ~stub
    rr = reg[ua] & reg[va]
    A = coo_matrix((np.ones(rr.sum()), (ua[rr], va[rr])), shape=(N, N))
    ncomp, lab = connected_components(A, directed=False)
    touch = np.zeros(ncomp, bool)                            # component has an active stubborn neighbour
    us = (reg[ua] & stub[va]); su = (stub[ua] & reg[va])
    touch[lab[ua[us]]] = True; touch[lab[va[su]]] = True
    deg = np.bincount(ua, minlength=N) + np.bincount(va, minlength=N)
    trapped = reg & touch[lab]
    free = reg & ~touch[lab]
    # free components: weighted mean with weights 1 + deg
    w = (1.0 + deg) * free
    sw = np.bincount(lab, w, ncomp); swx = np.bincount(lab, w * x, ncomp)
    xs[free] = (swx[lab] / np.where(sw[lab] > 0, sw[lab], 1))[free]
    # trapped components: Dirichlet problem L_TT x_T = A_TS x_S
    T = np.flatnonzero(trapped)
    if T.size:
        idx = -np.ones(N, int); idx[T] = np.arange(T.size)
        rows, cols, vals = [np.arange(T.size)], [np.arange(T.size)], [deg[T].astype(float)]
        b = np.zeros(T.size)
        for p, q in ((ua, va), (va, ua)):
            m = trapped[p] & trapped[q]
            rows.append(idx[p[m]]); cols.append(idx[q[m]]); vals.append(-np.ones(m.sum()))
            ms = trapped[p] & stub[q]
            np.add.at(b, idx[p[ms]], x[q[ms]])
        L = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(T.size, T.size)).tocsc()
        xs[T] = spsolve(L, b)
    return xs


def frozen_groups(stub, u, v, a):
    """Number of connected components of the frozen interaction graph restricted to regular
    agents, and the share of regular agents whose component has an active stubborn neighbour."""
    ua, va = u[a], v[a]
    reg = ~stub
    rr = reg[ua] & reg[va]
    A = coo_matrix((np.ones(rr.sum()), (ua[rr], va[rr])), shape=(N, N))
    ncomp, lab = connected_components(A, directed=False)
    touch = np.zeros(ncomp, bool)
    touch[lab[ua[reg[ua] & stub[va]]]] = True
    touch[lab[va[stub[ua] & reg[va]]]] = True
    groups = len(np.unique(lab[reg]))
    return groups, float(np.mean(touch[lab[reg]]))


def certified(x, xs, u, v, a, sigma):
    d = np.abs(xs[u] - xs[v])
    if not np.array_equal(d <= sigma, a):
        return False, 0.0
    margin = np.min(np.abs(d - sigma)) if d.size else np.inf
    r = np.max(np.abs(x - xs))
    return 2 * r < margin, margin


def run_one(args):
    network, sigma, share, placement, seed = args
    G, x, stub, u, v = setup(network, share, placement, seed)
    prev, tau, frozen, t = None, 0, False, 0
    xs = None
    while t < T_MAX:
        a = np.abs(x[u] - x[v]) <= sigma
        if prev is not None and not np.array_equal(a, prev):
            tau = t
        prev = a
        if t % CHECK == 0:
            xs = candidate_limit(x, stub, u, v, a)
            ok, margin = certified(x, xs, u, v, a, sigma)
            if ok:
                frozen = True
                break
        x, _ = step(x, stub, u, v, sigma)
        t += 1
    check_ok = ""
    if frozen:                                                # continue to verify the certificate
        r0 = np.max(np.abs(x - xs)); y = x.copy(); good = True
        for _ in range(VERIFY):
            y, ay = step(y, stub, u, v, sigma)
            r1 = np.max(np.abs(y - xs))
            if not np.array_equal(ay, prev) or r1 > r0 + 1e-12:
                good = False; break
            r0 = r1
        check_ok = int(good)
        reg = np.sort(xs[~stub])
        distinct = 1 + int(np.sum(np.diff(reg) > CLUSTER_GAP))
        spread = float(np.std(reg))
        groups, trapped_share = frozen_groups(stub, u, v, prev)
    else:
        distinct, spread, margin, groups, trapped_share = "", "", "", "", ""
    return dict(network=network, sigma=sigma, share=share, placement=placement, seed=seed,
                n_stubborn=int(stub.sum()), mean_degree=round(2 * G.number_of_edges() / N, 3),
                frozen=int(frozen), freezing_time=tau if frozen else "", steps_run=t,
                groups=groups, trapped_share=trapped_share, distinct_values=distinct,
                spread=spread, margin=margin, check_ok=check_ok)


def tasks(runs):
    for net, sig, sh in itertools.product(NETWORKS, SIGMAS, SHARES):
        for pl in (["none"] if sh == 0 else PLACEMENTS):
            for seed in range(1, runs + 1):
                yield (net, sig, sh, pl, seed)


def boot_ci(vals, rng, B=2000):
    vals = np.asarray(vals, float)
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    means = rng.choice(vals, (B, vals.size)).mean(1)
    return vals.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarise(rows, path):
    rng = np.random.default_rng(0)
    keys = sorted({(r["network"], r["sigma"], r["share"], r["placement"]) for r in rows})
    out = []
    for k in keys:
        g = [r for r in rows if (r["network"], r["sigma"], r["share"], r["placement"]) == k]
        f = [r for r in g if r["frozen"] == 1]
        rec = dict(network=k[0], sigma=k[1], share=k[2], placement=k[3], runs=len(g), frozen=len(f),
                   check_failures=sum(1 for r in f if r["check_ok"] == 0))
        for m in ("freezing_time", "groups", "trapped_share", "distinct_values", "spread"):
            mu, lo, hi = boot_ci([r[m] for r in f], rng)
            rec[m + "_mean"], rec[m + "_lo"], rec[m + "_hi"] = mu, lo, hi
        out.append(rec)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    job = list(tasks(args.runs))
    with Pool(args.workers) as pool:
        rows = pool.map(run_one, job, chunksize=20)
    with open(os.path.join(args.out, "hk_sim_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summarise(rows, os.path.join(args.out, "hk_sim_summary.csv"))
    print("runs:", len(rows), "| frozen:", sum(r["frozen"] for r in rows),
          "| verification failures:", sum(1 for r in rows if r["check_ok"] == 0))
