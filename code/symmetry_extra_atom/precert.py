"""Minimal-norm pre-certificate eta_V of the sketched BLASSO (no SDP, no samples): p in C^m of minimal norm with
eta_p(t_k) = 1 and grad eta_p(t_k) = 0 at the true centres, eta_p(t) = Re <p, Ghat e^{(xi)}(t)>. eta_V depends on the
positions only, not on the weights (so variants d and e coincide with a and b). For each configuration: eta_V at the
centroid and at the origin, gradient norm at the centroid, the local max of eta_V reached from the centroid, the max
over random points of the convex hull, and the multistart sup over the ball of radius R. Also a sweep in the side of
the regular simplex. Exact exponential kernel (r=None); the r=6 value at the centroid is reported for the side 1.
Usage: python -B precert.py  -> results/precert.json and a printed table."""
import os, sys, json, math, argparse, time
import symcommon as S
import numpy as np
from scipy.optimize import minimize
G = S.G
p_dim, m, sigma, Xi, R = 10, 200, 1.0, 1.5, 2.0
inv_tau = Xi / math.sqrt(p_dim)


def features(xi, Ghat, T, r=None):
    """v(t) = Ghat * e^{(xi)}(t) (m, nt) and its t-derivatives (p, m, nt)."""
    E = G.e_r(xi, np.atleast_2d(T), r)                      # (m, nt)
    Ep = G.e_r_prime(xi, np.atleast_2d(T), r)
    V = Ghat[:, None] * E
    dV = np.array([Ghat[:, None] * Ep * (1j * xi[:, i])[:, None] for i in range(xi.shape[1])])
    return V, dV


def precert(xi, Ghat, T, r=None):
    """Minimal-norm q = [Re p; Im p] with Re(conj(p) v(t_k)) = 1 and its gradient 0; returns p (complex, m)."""
    V, dV = features(xi, Ghat, T, r)
    rows = [np.concatenate([V.real[:, k], V.imag[:, k]]) for k in range(len(T))]
    rhs = [1.0] * len(T)
    for k in range(len(T)):
        for i in range(xi.shape[1]):
            rows.append(np.concatenate([dV[i].real[:, k], dV[i].imag[:, k]])); rhs.append(0.0)
    C = np.array(rows); b = np.array(rhs)
    q, *_ = np.linalg.lstsq(C, b, rcond=None)
    resid = float(np.abs(C @ q - b).max())
    return q[:m] + 1j * q[m:], resid, np.linalg.cond(C)


def eta_of(p_vec, xi, Ghat, r=None):
    def eta(t):
        V, _ = features(xi, Ghat, t, r)
        return np.real(np.conj(p_vec) @ V)
    def grad(t):
        V, dV = features(xi, Ghat, t, r)
        return np.array([np.real(np.conj(p_vec) @ dV[i][:, 0]) for i in range(xi.shape[1])])
    return eta, grad


def analyse(T, xi, Ghat, seed, r=None, nstart=100):
    p_vec, resid, cond = precert(xi, Ghat, T, r)
    eta, grad = eta_of(p_vec, xi, Ghat, r)
    c = T.mean(0); s = len(T)
    out = dict(constraint_resid=resid, cond=float(cond), eta_centroid=float(eta(c)[0]), eta_origin=float(eta(np.zeros(p_dim))[0]),
               grad_norm_centroid=float(np.linalg.norm(grad(c))), eta_at_centres=eta(T).tolist())
    # local max from the centroid
    res = minimize(lambda t: (-eta(t)[0], -grad(t)), c, jac=True, method="L-BFGS-B", options=dict(maxiter=500, gtol=1e-12))
    out.update(localmax_from_centroid=dict(eta=float(-res.fun), d_centroid=float(np.linalg.norm(res.x - c)),
                                           d_nearest_centre=float(np.linalg.norm(T - res.x, axis=1).min())))
    # random points of the convex hull
    rng = np.random.default_rng(seed)
    lam = rng.dirichlet(np.ones(s), size=4000); pts = lam @ T
    vals = eta(pts); j = int(np.argmax(vals))
    out.update(hull_max=dict(eta=float(vals[j]), d_centroid=float(np.linalg.norm(pts[j] - c))), hull_frac_above_1=float(np.mean(vals > 1)),
               hull_min=float(vals.min()))
    # multistart sup over the ball (reuse sup_eta: eta_fun(., u) with u = p * m * pen equals eta here)
    pen = 1e-3
    sup_v, sup_t, _ = G.sup_eta(xi, Ghat, p_vec * m * pen, pen, r, R, p_dim, T, np.random.default_rng(7), nstart)
    out.update(sup_ball=dict(eta=float(sup_v), d_centroid=float(np.linalg.norm(sup_t - c)), norm=float(np.linalg.norm(sup_t)),
                             d_nearest_centre=float(np.linalg.norm(T - sup_t, axis=1).min())))
    return out


results = {"configs": [], "side_sweep": []}
t0 = time.time()
print("| s | variant | seed | eta_V(centroid) - 1 | grad at centroid | local max from centroid: eta - 1, d_centroid | hull max eta - 1 (d_centroid) | frac hull > 1 | sup ball eta - 1 (d_centroid, d_nearest) |")
print("|---|---|---|---|---|---|---|---|---|")
for s in (4, 5):
    for seed in ([0, 1, 2, 3, 4] if s == 4 else [0, 1, 2, 3, 4, 11, 13]):
        xi = G.draw_freqs(m, p_dim, inv_tau, "cube", np.random.default_rng(100 + seed))
        Ghat = np.exp(-0.5 * sigma ** 2 * np.sum(xi ** 2, axis=1))
        for v in "abc":
            T, w, _ = S.model_variant(v)(argparse.Namespace(s=s, seed=seed, p=p_dim, sep=1.0, sigma=sigma))
            o = analyse(T, xi, Ghat, seed)
            if v == "a":
                o["eta_centroid_r6"] = float(eta_of(precert(xi, Ghat, T, 6)[0], xi, Ghat, 6)[0](T.mean(0))[0])
            o.update(s=s, seed=seed, variant=v, centroid_norm=float(np.linalg.norm(T.mean(0))))
            results["configs"].append(o)
            lm, hm, sb = o["localmax_from_centroid"], o["hull_max"], o["sup_ball"]
            print(f"| {s} | {v} | {seed} | {o['eta_centroid'] - 1:+.2e} | {o['grad_norm_centroid']:.1e} | {lm['eta'] - 1:+.2e}, {lm['d_centroid']:.3f} | "
                  f"{hm['eta'] - 1:+.2e} ({hm['d_centroid']:.2f}) | {o['hull_frac_above_1']:.2f} | {sb['eta'] - 1:+.2e} ({sb['d_centroid']:.2f}, {sb['d_nearest_centre']:.2f}) |", flush=True)
print()
print("| s | side | seed | eta_V(centroid) - 1 | sup ball eta - 1 | d_centroid of the sup |")
print("|---|---|---|---|---|---|")
for s in (4, 5):
    for side in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
        for seed in (1,):
            xi = G.draw_freqs(m, p_dim, inv_tau, "cube", np.random.default_rng(100 + seed))
            Ghat = np.exp(-0.5 * sigma ** 2 * np.sum(xi ** 2, axis=1))
            T, _ = G.make_simplex(p_dim, s, side, np.random.default_rng(seed))
            o = analyse(T, xi, Ghat, seed, nstart=50); o.update(s=s, side=side, seed=seed)
            results["side_sweep"].append(o)
            print(f"| {s} | {side} | {seed} | {o['eta_centroid'] - 1:+.2e} | {o['sup_ball']['eta'] - 1:+.2e} | {o['sup_ball']['d_centroid']:.2f} |", flush=True)
results["time"] = time.time() - t0
json.dump(results, open(os.path.join(S.HERE, "results", "precert.json"), "w"), indent=1)
print("time", results["time"])
