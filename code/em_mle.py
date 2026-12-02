"""EM of baselines_gmm10.py polished to the maximum-likelihood estimate (decision D28, audit finding D1).

scikit-learn's GaussianMixture (tol = 1e-5 per sample) stops far from convergence at these overlaps. For one stored
baseline run, this script regenerates the same samples (generator of gmm10_proto.py), starts from the stored EM estimate
(means, weights, spherical variances) and minimises the negative average log-likelihood of the spherical mixture over
the means, the weights (softmax) and the log-variances by L-BFGS, to a gradient below about 1e-9. Output: <outdir>/<tag>.json.

Usage: python em_mle.py <options of gmm10_proto.py> --bl_json PATH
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
from baselines_gmm10 import match


def nll_and_grad(theta, X, s, p, xx):
    mu = theta[:s * p].reshape(s, p); lg = theta[s * p:s * p + s]; lv = theta[s * p + s:]
    lw = lg - logsumexp(lg); v = np.exp(lv)
    d = xx[:, None] - 2 * X @ mu.T + np.sum(mu ** 2, axis=1)[None, :]           # squared distances (n, s)
    L = lw[None, :] - 0.5 * p * (np.log(2 * np.pi) + lv)[None, :] - d / (2 * v[None, :])
    lse = logsumexp(L, axis=1); r = np.exp(L - lse[:, None]); n = X.shape[0]
    f = -lse.mean()
    rs = r.sum(0)
    g_mu = -((r.T @ X) - rs[:, None] * mu) / v[:, None] / n
    g_lg = -(rs - n * np.exp(lw)) / n
    g_lv = -((r * d).sum(0) / (2 * v) - 0.5 * p * rs) / n
    return f, np.concatenate([g_mu.ravel(), g_lg, g_lv])


def avg_loglik(X, xx, T, w, v):
    s, p = T.shape
    th = np.concatenate([T.ravel(), np.log(w), np.log(v)])
    return -nll_and_grad(th, X, s, p, xx)[0]


def main(argv=None):
    ap = G.parser(); ap.add_argument("--bl_json", required=True)
    args = ap.parse_args(argv); os.makedirs(args.outdir, exist_ok=True)
    bl = json.load(open(args.bl_json))
    T_true, w, rng = G.model(args)
    p, n, m, sigma = args.p, args.n, args.m, args.sigma
    inv_tau = args.Xi / math.sqrt(p) if args.law == "cube" else args.Xi
    xi = G.draw_freqs(m, p, inv_tau, args.law, np.random.default_rng(args.seed_freq))
    Ghat = np.exp(-0.5 * sigma ** 2 * np.sum(xi ** 2, axis=1))
    z = np.zeros(m, complex); chunks = []
    for Xc in G.draw_samples(T_true, w, sigma, n, rng):
        z += np.exp(1j * (Xc @ xi.T)).sum(axis=0); chunks.append(Xc)
    z /= n; X = np.concatenate(chunks); del chunks; xx = np.sum(X ** 2, axis=1)
    noise = float(np.max(np.abs(z - Ghat * (np.exp(1j * (xi @ T_true.T)) @ w))))
    s = len(w)
    T0, w0, v0 = np.array(bl["em"]["T"]), np.array(bl["em"]["w"]), np.array(bl["em"]["sigma2"])
    out = dict(args=vars(args), tag=args.tag, same_data=bool(noise == bl["sketch"]["noise_linf"] and T_true.tolist() == bl["true_T"]),
               loglik_truth=avg_loglik(X, xx, T_true, w, np.full(s, sigma ** 2)), loglik_stored=avg_loglik(X, xx, T0, w0, v0))
    t0 = time.time()
    th0 = np.concatenate([T0.ravel(), np.log(w0), np.log(v0)])
    res = minimize(nll_and_grad, th0, args=(X, s, p, xx), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=20000, maxcor=30, ftol=1e-15, gtol=1e-10))
    th = res.x; T1 = th[:s * p].reshape(s, p); lg = th[s * p:s * p + s]; w1 = np.exp(lg - logsumexp(lg)); v1 = np.exp(th[s * p + s:])
    mt = match(T_true, w, T1, w1)
    out["em_mle"] = dict(T=T1.tolist(), w=w1.tolist(), sigma2=v1.tolist(), loglik=-float(res.fun), iters=int(res.nit),
                         grad_inf=float(np.max(np.abs(res.jac))), time=time.time() - t0, match=mt,
                         success=bool(mt["pos_err_max"] <= args.sep / 4), message=str(res.message))
    out["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(f"[em_mle] {args.tag}: err {bl['em']['match']['pos_err_max']:.4f} -> {mt['pos_err_max']:.4f}, loglik stored {out['loglik_stored']:.8f}"
          f" truth {out['loglik_truth']:.8f} mle {out['em_mle']['loglik']:.8f}, {res.nit} its, |grad| {out['em_mle']['grad_inf']:.1e},"
          f" {out['em_mle']['time']:.1f} s, same data {out['same_data']}", flush=True)
    json.dump(out, open(os.path.join(args.outdir, args.tag + ".json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
