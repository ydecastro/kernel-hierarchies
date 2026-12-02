"""Baselines for the Gaussian mixture of fig_gmm10.ipynb, on exactly the same data as the sketched SDP.

For one configuration (the options of gmm10_proto.py), it rebuilds the true centres, the frequencies, the samples and the
sketch z_hat with the random draws of gmm10_proto.py (same seeds, same chunks, so z_hat is bit-identical), then runs
  * CL-OMPR, compressive learning by orthogonal matching pursuit with replacement (Keriven, Bourrier, Gribonval and
    Perez, "Sketching for large-scale learning of mixture models", Information and Inference, 2018), on z_hat with the
    same m frequencies and Gaussian atoms of the known covariance sigma^2 I: a(t) = Ghat * exp(i xi t);
  * EM, scikit-learn GaussianMixture with spherical covariances, k-means++ initialisation and n_init restarts, on the
    N samples.
Both are given the number of components s (the SDP is not). Errors are computed as in gmm10_proto.py (each true centre
matched to its nearest estimated atom). Output: <outdir>/<tag>.json.

Usage: python baselines_gmm10.py <options of gmm10_proto.py> [--methods clompr,em] [--restarts 10] [--em_ninit 10]
"""
import os, sys, math, time, json, argparse, resource
NTHREADS = os.environ.get("GMM10_THREADS", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, NTHREADS)
import numpy as np
from scipy.optimize import minimize, nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmm10_proto as G


def match(T_true, w_true, Xh, wh):
    """As in gmm10_proto.main: each true centre to its nearest estimated atom."""
    errs = []
    for k in range(len(T_true)):
        j = int(np.argmin(np.linalg.norm(Xh - T_true[k], axis=1)))
        errs.append((float(np.linalg.norm(Xh[j] - T_true[k])), float(abs(wh[j] - w_true[k]))))
    return dict(pos_err=[e[0] for e in errs], w_err=[e[1] for e in errs],
                pos_err_max=max(e[0] for e in errs), w_err_max=max(e[1] for e in errs))


# ----------------------------------------------------------------------------- CL-OMPR
def atoms(xi, Ghat, T):
    return Ghat[:, None] * np.exp(1j * (xi @ np.atleast_2d(T).T))          # (m, k)


def fit(z, xi, Ghat, T, a):
    res = z - atoms(xi, Ghat, T) @ a
    return 0.5 * float(np.sum(np.abs(res) ** 2)) / len(z), res


def nnls_c(A, z):
    """argmin_{a >= 0} ||z - A a||_2 for complex A, z (real stacking)."""
    a, _ = nnls(np.vstack([A.real, A.imag]), np.concatenate([z.real, z.imag]), maxiter=50 * A.shape[1] + 100)
    return a


def clompr(z, xi, Ghat, s, R, rng, restarts=10):
    """CL-OMPR (Keriven et al. 2018, Algorithm 1 with 2s iterations) for Gaussian atoms of known covariance.
    Step 1: new atom maximising Re<a(t), r> over the box [-R, R]^p (all atoms have the same norm ||Ghat||), by
    L-BFGS-B from `restarts` uniform points of the ball of radius R; step 2: add it; step 3 (iterations > s): hard
    thresholding to the s largest non-negative least-squares weights; step 4: non-negative least squares on the
    weights; step 5: joint L-BFGS-B on weights (>= 0) and positions (box) from the current point; the residual is then
    updated."""
    m, p = xi.shape
    T = np.zeros((0, p)); a = np.zeros(0); r = z.copy()

    def neg_corr(t, r):
        e = Ghat * np.exp(-1j * (xi @ t))                                    # conj(a_l(t))
        val = np.real(np.sum(e * r))
        g = np.real(1j * ((e * r) @ xi))                                    # d/dt Re sum conj(a) r = Re sum (-i xi) conj(a) r
        return -val, g

    def joint(theta, k):
        aa = theta[:k]; TT = theta[k:].reshape(k, p)
        A = atoms(xi, Ghat, TT); res = z - A @ aa
        f = 0.5 * float(np.sum(np.abs(res) ** 2))
        ga = -np.real(np.conj(A).T @ res)
        gT = np.empty((k, p))
        for j in range(k):
            gT[j] = -aa[j] * np.real((np.conj(res) * 1j * A[:, j]) @ xi)
        return f, np.concatenate([ga, gT.ravel()])

    for it in range(2 * s):
        best = None
        for _ in range(restarts):
            d = rng.standard_normal(p); d /= np.linalg.norm(d)
            t0 = d * R * rng.uniform(0, 1) ** (1 / p)
            res = minimize(neg_corr, t0, args=(r,), jac=True, method="L-BFGS-B", bounds=[(-R, R)] * p,
                           options=dict(maxiter=500))
            if best is None or res.fun < best.fun:
                best = res
        T = np.vstack([T, best.x]); a = np.concatenate([a, [0.0]])
        if it >= s:                                                         # hard thresholding
            beta = nnls_c(atoms(xi, Ghat, T), z)
            keep = np.sort(np.argsort(-beta)[:s])
            T = T[keep]
        a = nnls_c(atoms(xi, Ghat, T), z)
        k = len(a)
        res = minimize(joint, np.concatenate([a, T.ravel()]), args=(k,), jac=True, method="L-BFGS-B",
                       bounds=[(0, None)] * k + [(-R, R)] * (k * p), options=dict(maxiter=3000, ftol=1e-15, gtol=1e-12))
        a = res.x[:k]; T = res.x[k:].reshape(k, p)
        r = z - atoms(xi, Ghat, T) @ a
    return T, a


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = G.parser()
    ap.add_argument("--methods", type=str, default="clompr,em")
    ap.add_argument("--restarts", type=int, default=10, help="CL-OMPR: random starts of the atom search")
    ap.add_argument("--em_ninit", type=int, default=10)
    ap.add_argument("--em_tol", type=float, default=1e-5)
    args = ap.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    t_all = time.time()
    p, n, m, sigma, R = args.p, args.n, args.m, args.sigma, args.R
    T_true, w, rng = G.model(args)
    s = len(w)
    inv_tau = args.Xi / math.sqrt(p) if args.law == "cube" else args.Xi
    xi = G.draw_freqs(m, p, inv_tau, args.law, np.random.default_rng(args.seed_freq))
    Ghat = np.exp(-0.5 * sigma ** 2 * np.sum(xi ** 2, axis=1))
    methods = args.methods.split(",")
    t0 = time.time()
    z = np.zeros(m, complex); chunks = []
    for X in G.draw_samples(T_true, w, sigma, n, rng):                     # same draws and sums as sample_and_sketch
        z += np.exp(1j * (X @ xi.T)).sum(axis=0)
        if "em" in methods:
            chunks.append(X)
    z = z / n
    z_pop = Ghat * (np.exp(1j * (xi @ T_true.T)) @ w)
    out = dict(args=vars(args), true_T=T_true.tolist(), true_w=w.tolist(), s=s,
               sketch=dict(time=time.time() - t0, noise_linf=float(np.max(np.abs(z - z_pop)))))
    fit_true, _ = fit(z, xi, Ghat, T_true, w)
    out["fit_truth"] = fit_true
    print(f"[data] p={p} s={s} n={n} m={m} sep={args.sep}: sketch noise linf {out['sketch']['noise_linf']:.3e}, "
          f"fit at the truth {fit_true:.6e}")
    if "clompr" in methods:
        t0 = time.time()
        T_c, a_c = clompr(z, xi, Ghat, s, R, np.random.default_rng(10_000 + args.seed), args.restarts)
        tc = time.time() - t0
        f_c, _ = fit(z, xi, Ghat, T_c, a_c)
        w_c = a_c / a_c.sum() if a_c.sum() > 0 else a_c
        live = a_c > 1e-6 * max(a_c.sum(), 1e-300)                     # atoms of zero weight are not estimates (audit X9)
        mt = match(T_true, w, T_c[live], w_c[live]) if live.any() else dict(pos_err=[], w_err=[], pos_err_max=float("inf"), w_err_max=float("inf"))
        out["clompr"] = dict(T=T_c.tolist(), a=a_c.tolist(), w=w_c.tolist(), mass=float(a_c.sum()), n_live=int(live.sum()), fit=f_c,
                             fit_minus_truth_rel=(f_c - fit_true) / fit_true, time=tc, match=mt,
                             success=bool(mt["pos_err_max"] <= args.sep / 4))
        out["clompr"]["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
        json.dump(out, open(os.path.join(args.outdir, args.tag + ".partial.json"), "w"), indent=1, default=float)   # audit X10
        print(f"[clompr] {tc:.1f}s fit {f_c:.6e} (truth {fit_true:.6e}) pos err max {mt['pos_err_max']:.4f} "
              f"w err max {mt['w_err_max']:.4f} success {out['clompr']['success']}")
    if "em" in methods:
        from sklearn.mixture import GaussianMixture
        import sklearn
        X = np.concatenate(chunks); del chunks
        t0 = time.time()
        gm = GaussianMixture(n_components=s, covariance_type="spherical", init_params="k-means++",
                             n_init=args.em_ninit, max_iter=1000, tol=args.em_tol, random_state=args.seed).fit(X)
        te = time.time() - t0
        T_e, w_e = gm.means_, gm.weights_
        mt = match(T_true, w, T_e, w_e)
        out["em"] = dict(T=T_e.tolist(), w=w_e.tolist(), sigma2=gm.covariances_.tolist(), converged=bool(gm.converged_),
                         n_iter=int(gm.n_iter_), lower_bound=float(gm.lower_bound_), time=te, match=mt,
                         success=bool(mt["pos_err_max"] <= args.sep / 4), sklearn=sklearn.__version__)
        print(f"[em] {te:.1f}s ({gm.n_iter_} its, converged {gm.converged_}) pos err max {mt['pos_err_max']:.4f} "
              f"w err max {mt['w_err_max']:.4f} success {out['em']['success']}")
        del X
        out["em"]["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    out["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    out["total_time"] = time.time() - t_all
    print(f"[done] total {out['total_time']:.1f}s, maxrss {out['maxrss_GB']:.2f} GB")
    json.dump(out, open(os.path.join(args.outdir, args.tag + ".json"), "w"), indent=1, default=float)
    try:
        os.remove(os.path.join(args.outdir, args.tag + ".partial.json"))
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
