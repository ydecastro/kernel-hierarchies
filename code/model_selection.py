"""Model selection on the data of Table 3 (decision D31): the baselines without the number of components.

For one stored baseline run (same samples and sketch as the SDP run, regenerated with the generator of gmm10_proto.py):
  * CL-OMPR (baselines_gmm10.clompr) with K = s - 1, s, s + 1 atoms, on the same sketch: positions, weights, fit, and the
    match to the true centres; at K = s + 1 the weight of the atom farthest from every centre is the spurious mass;
  * EM with the number of components chosen by BIC over K in KS: for each K, scikit-learn GaussianMixture (spherical,
    k-means++, n_init restarts, tol 1e-4) then L-BFGS to the maximum-likelihood estimate (em_mle.nll_and_grad), and
    BIC = -2 N loglik + (K (p + 2) - 1) log N; the selected K and the match of the selected mixture.
The relaxation needs no K: its number of atoms is read in the rank of the moment matrix (stored run).
Output: <outdir>/<tag>.json.  Usage: python model_selection.py <options of gmm10_proto.py> --bl_json PATH [--ks 2,3,4,5,6,7]
"""
import os, sys, math, time, json, resource
NTHREADS = os.environ.get("GMM10_THREADS", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, NTHREADS)
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmm10_proto as G
from baselines_gmm10 import clompr, fit, match
from em_mle import nll_and_grad


def em_polished(X, xx, K, p, seed, n_init, tol, max_iter=150, gtol=1e-7):
    """EM (scikit-learn) then L-BFGS on the average log-likelihood; gtol 1e-7 per sample (0.1 nat in total over 1e6
    samples) is far below the BIC differences between values of K (hundreds of nats)."""
    from sklearn.mixture import GaussianMixture
    t0 = time.time()
    gm = GaussianMixture(n_components=K, covariance_type="spherical", init_params="k-means++", n_init=n_init, max_iter=max_iter,
                         tol=tol, random_state=seed).fit(X)
    th0 = np.concatenate([gm.means_.ravel(), np.log(gm.weights_), np.log(gm.covariances_)])
    res = minimize(nll_and_grad, th0, args=(X, K, p, xx), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=20000, maxcor=30, ftol=1e-12, gtol=gtol))
    th = res.x; T = th[:K * p].reshape(K, p); lg = th[K * p:K * p + K]; w = np.exp(lg - logsumexp(lg)); v = np.exp(th[K * p + K:])
    return dict(T=T.tolist(), w=w.tolist(), sigma2=v.tolist(), loglik=-float(res.fun), em_iters=int(gm.n_iter_), lbfgs_iters=int(res.nit),
                time=time.time() - t0)


def main(argv=None):
    ap = G.parser(); ap.add_argument("--bl_json", required=True); ap.add_argument("--ks", default="2,3,4,5,6,7")
    ap.add_argument("--em_ninit", type=int, default=1); ap.add_argument("--em_tol", type=float, default=1e-4)
    ap.add_argument("--em_max_iter", type=int, default=150); ap.add_argument("--em_gtol", type=float, default=1e-7)
    args = ap.parse_args(argv); os.makedirs(args.outdir, exist_ok=True)
    bl = json.load(open(args.bl_json))
    T_true, w, rng = G.model(args); s = len(w)
    p, n, m, sigma, R = args.p, args.n, args.m, args.sigma, args.R
    inv_tau = args.Xi / math.sqrt(p) if args.law == "cube" else args.Xi
    xi = G.draw_freqs(m, p, inv_tau, args.law, np.random.default_rng(args.seed_freq))
    Ghat = np.exp(-0.5 * sigma ** 2 * np.sum(xi ** 2, axis=1))
    z = np.zeros(m, complex); chunks = []
    for Xc in G.draw_samples(T_true, w, sigma, n, rng):
        z += np.exp(1j * (Xc @ xi.T)).sum(axis=0); chunks.append(Xc)
    z /= n; X = np.concatenate(chunks); del chunks; xx = np.sum(X ** 2, axis=1)
    noise = float(np.max(np.abs(z - Ghat * (np.exp(1j * (xi @ T_true.T)) @ w))))
    out = dict(args=vars(args), tag=args.tag, s=s, true_T=T_true.tolist(), true_w=w.tolist(),
               same_data=bool(noise == bl["sketch"]["noise_linf"] and T_true.tolist() == bl["true_T"]), clompr={}, em={})
    sep = args.sep
    # ---- CL-OMPR at K = s - 1, s, s + 1
    for K in (s - 1, s, s + 1):
        if K < 1: continue
        t0 = time.time()
        T_c, a_c = clompr(z, xi, Ghat, K, R, np.random.default_rng(10_000 + args.seed), 10)
        tc = time.time() - t0
        w_c = a_c / a_c.sum() if a_c.sum() > 0 else a_c
        live = a_c > 1e-6 * max(a_c.sum(), 1e-300)
        mt = match(T_true, w, T_c[live], w_c[live]) if live.any() else None
        far = None
        if K > s and live.any():                                           # the atom farthest from every true centre
            d = [np.min(np.linalg.norm(T_true - t, axis=1)) for t in T_c[live]]
            j = int(np.argmax(d)); far = dict(dist_to_nearest_centre=float(d[j]), weight=float(w_c[live][j]))
        out["clompr"][str(K)] = dict(T=T_c.tolist(), w=w_c.tolist(), n_live=int(live.sum()), fit=fit(z, xi, Ghat, T_c, a_c)[0], time=tc,
                                     match=mt, success=bool(mt and mt["pos_err_max"] <= sep / 4), spurious=far)
        print(f"[clompr K={K}] err {mt['pos_err_max'] if mt else float('nan'):.4f} spurious {far} ({tc:.1f}s)", flush=True)
    # ---- EM with BIC over K
    ks = [int(k) for k in args.ks.split(",")]; N = X.shape[0]
    for K in ks:
        r = em_polished(X, xx, K, p, args.seed, args.em_ninit, args.em_tol, args.em_max_iter, args.em_gtol)
        r["bic"] = float(-2 * N * r["loglik"] + (K * (p + 2) - 1) * math.log(N))
        mt = match(T_true, w, np.array(r["T"]), np.array(r["w"]))
        r["match"] = mt; r["success"] = bool(mt["pos_err_max"] <= sep / 4)
        out["em"][str(K)] = r
        print(f"[em K={K}] loglik {r['loglik']:.8f} bic {r['bic']:.1f} err {mt['pos_err_max']:.4f} ({r['time']:.0f}s)", flush=True)
    kbest = min(ks, key=lambda K: out["em"][str(K)]["bic"])
    out["em_bic"] = dict(K=kbest, correct=bool(kbest == s), success=bool(out["em"][str(kbest)]["success"] and kbest == s),
                         pos_err_max=out["em"][str(kbest)]["match"]["pos_err_max"], time=sum(out["em"][str(K)]["time"] for K in ks))
    out["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(f"[bic] selects K={kbest} (true s={s}); same data {out['same_data']}; {out['maxrss_GB']:.2f} GB", flush=True)
    json.dump(out, open(os.path.join(args.outdir, args.tag + ".json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
