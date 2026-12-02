"""Shared pieces of the symmetry audit (brief audits/2026-11-02_symmetry-extra-atom): imports gmm10_proto read-only
from work/code, defines the symmetry-broken models and the post-run quantities (atoms vs centroid, eta at the centroid)."""
import os, sys, json
os.environ.setdefault("GMM10_THREADS", "1")          # read by gmm10_proto at import time
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)   # the folder code/ of the repository
sys.path.insert(0, CODE)
import numpy as np
import gmm10_proto as G

BASE = ["--p", "10", "--n", "1000000", "--m", "200", "--sep", "1.0", "--sigma", "1.0", "--R", "2.0", "--law", "cube",
        "--d", "0", "--D", "3", "--r", "6", "--Xi", "1.5", "--pen", "1e-3", "--solver", "SCS", "--eps", "1e-10",
        "--max_iters", "50000", "--rank_tol", "1e-3", "--nstart_eta", "200", "--layout", "simplex", "--weights", "equal"]
DELTA = {"a": 0.0, "b": 0.1, "c": 0.2, "d": 0.0, "e": 0.1}        # vertex perturbation, in units of sigma
UNEQUAL = {"a": False, "b": False, "c": False, "d": True, "e": True}
DESCR = {"a": "baseline: regular simplex, equal weights", "b": "vertices + N(0,(0.1 sigma)^2 I)", "c": "vertices + N(0,(0.2 sigma)^2 I)",
         "d": "regular simplex, weights prop. to (s,...,1)", "e": "vertices + 0.1 sigma noise and weights prop. to (s,...,1)"}


def model_variant(variant):
    """Replacement for gmm10_proto.model: the regular simplex of make_simplex (same rng, same subspace as the stored
    baseline), then (b, c, e) each vertex moved by delta*sigma*g_k with g_k ~ N(0, I_p) from a separate generator
    seeded 10000+seed (so that the component draws and the sample noise are those of the baseline, and (c) is (b)
    with the same directions scaled by 2), and (d, e) weights proportional to (s, s-1, ..., 1)."""
    def model(args):
        s = args.s
        rng = np.random.default_rng(args.seed)
        T, _ = G.make_simplex(args.p, s, args.sep, rng)
        delta = DELTA[variant] * args.sigma
        if delta > 0:
            prng = np.random.default_rng(10_000 + args.seed)
            T = T + delta * prng.standard_normal(T.shape)
        w = np.arange(s, 0, -1, dtype=float) if UNEQUAL[variant] else np.ones(s)
        return T, w / w.sum(), rng
    return model


class Capture:
    """Wraps the pipeline functions so that z, A, (y+, y-) and the polished residual u are available after main."""
    def __init__(self):
        self.z = self.A = self.yp = self.ym = self.u_pol = self.xi = self.Ghat = None
        o_sk, o_bd, o_sdp, o_sup = G.sample_and_sketch, G.build_data_matrix, G.solve_sdp, G.sup_eta
        def sk(T, w, sigma, n, xi, rng, chunk=100_000):
            self.z = o_sk(T, w, sigma, n, xi, rng, chunk); return self.z
        def bd(xi, Ghat, MON, idx, r, th):
            self.A = o_bd(xi, Ghat, MON, idx, r, th); return self.A
        def sdp(*a, **k):
            out = o_sdp(*a, **k); self.yp, self.ym = out[0], out[1]; return out
        def sup(xi, Ghat, u, pen, r, R, p, T_hat, rng, nstart=200):
            self.u_pol, self.xi, self.Ghat = u, xi, Ghat
            return o_sup(xi, Ghat, u, pen, r, R, p, T_hat, rng, nstart)
        G.sample_and_sketch, G.build_data_matrix, G.solve_sdp, G.sup_eta = sk, bd, sdp, sup


def atom_table(X, w, T_true):
    """For each atom: weight, distance to the nearest true centre (and its index), to the centroid of the true
    centres, and to the origin (centroid of the unperturbed regular simplex)."""
    X = np.atleast_2d(np.asarray(X, float)); c = T_true.mean(0); rows = []
    for k in range(len(w)):
        dists = np.linalg.norm(T_true - X[k], axis=1); j = int(np.argmin(dists))
        rows.append(dict(w=float(w[k]), d_nearest=float(dists[j]), nearest=j, d_centroid=float(np.linalg.norm(X[k] - c)),
                         d_origin=float(np.linalg.norm(X[k]))))
    return rows


def eta_summary(xi, Ghat, u, pen, r, m, T_true, atoms=None):
    """eta_hat at the centroid of the true centres, at the origin, at the true centres and at the atoms."""
    c = T_true.mean(0)
    out = dict(centroid=float(G.eta_fun(c, xi, Ghat, u, pen, r, m)[0]), origin=float(G.eta_fun(np.zeros_like(c), xi, Ghat, u, pen, r, m)[0]),
               true_centres=G.eta_fun(T_true, xi, Ghat, u, pen, r, m).tolist())
    if atoms is not None and len(atoms):
        out["atoms"] = G.eta_fun(np.atleast_2d(atoms), xi, Ghat, u, pen, r, m).tolist()
    # eta along the segment centroid -> each true centre (max over 21 points), to see whether the centroid is the local max
    seg = []
    for k in range(len(T_true)):
        pts = np.array([c + lam * (T_true[k] - c) for lam in np.linspace(0, 1, 21)])
        seg.append(float(G.eta_fun(pts, xi, Ghat, u, pen, r, m).max()))
    out["max_on_segments_centroid_to_centres"] = seg
    return out
