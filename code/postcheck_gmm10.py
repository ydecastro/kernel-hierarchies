"""Post-checks of a stored SDP run (decision D28, audit findings D4 and A5/C6), on the same data.

(1) Refit without penalty, with the objective scaled by 1e3 (not divided by m), so that
L-BFGS-B's tolerances do not stop it early: min 1e3 * 0.5 |z_hat - sum_k a_k Ghat exp(i xi t_k)|^2 over a >= 0 and t_k in
the box, from the extracted measure. (2) The lower side of the dual certificate: inf over the ball of eta_hat (the
certificate of the polished atoms, as in gmm10_proto.py), by the same multistart as sup eta (200 starts), so that
-1 <= eta_hat <= 1 is checked on both sides. Output: <outdir>/<tag>.json.

Usage: python postcheck_gmm10.py <options of gmm10_proto.py> --sdp_json PATH
"""
import os, sys, math, time, json
NTHREADS = os.environ.get("GMM10_THREADS", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, NTHREADS)
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmm10_proto as G
from baselines_gmm10 import atoms, fit, match

SCALE = 1e3


def refit(z, xi, Ghat, T0, a0, R):
    m, p = xi.shape; k = len(a0)

    def joint(theta):
        aa = theta[:k]; TT = theta[k:].reshape(k, p)
        A = atoms(xi, Ghat, TT); res = z - A @ aa
        f = SCALE * 0.5 * float(np.sum(np.abs(res) ** 2))
        ga = -SCALE * np.real(np.conj(A).T @ res)
        gT = np.empty((k, p))
        for j in range(k):
            gT[j] = -SCALE * aa[j] * np.real((np.conj(res) * 1j * A[:, j]) @ xi)
        return f, np.concatenate([ga, gT.ravel()])
    r = minimize(joint, np.concatenate([a0, T0.ravel()]), jac=True, method="L-BFGS-B",
                 bounds=[(0, None)] * k + [(-R, R)] * (k * p), options=dict(maxiter=50000, maxcor=30, ftol=1e-16, gtol=1e-12))
    return r.x[k:].reshape(k, p), r.x[:k], int(r.nit), float(np.max(np.abs(r.jac)))


def main(argv=None):
    ap = G.parser(); ap.add_argument("--sdp_json", required=True)
    args = ap.parse_args(argv); os.makedirs(args.outdir, exist_ok=True)
    sdp = json.load(open(args.sdp_json))
    T_true, w, rng = G.model(args)
    p, n, m, sigma, R, r = args.p, args.n, args.m, args.sigma, args.R, args.r
    inv_tau = args.Xi / math.sqrt(p) if args.law == "cube" else args.Xi
    xi = G.draw_freqs(m, p, inv_tau, args.law, np.random.default_rng(args.seed_freq))
    Ghat = np.exp(-0.5 * sigma ** 2 * np.sum(xi ** 2, axis=1))
    z = G.sample_and_sketch(T_true, w, sigma, n, xi, rng)
    noise = float(np.max(np.abs(z - Ghat * (np.exp(1j * (xi @ T_true.T)) @ w))))
    out = dict(args=vars(args), tag=args.tag, sdp_tag=os.path.basename(args.sdp_json)[:-5],
               same_data=bool(noise == sdp["sketch"]["noise_linf"] and T_true.tolist() == sdp["true_T"]))
    X0, a0 = np.array(sdp["extract"]["X"]), np.array(sdp["extract"]["w"])
    if len(a0):
        t0 = time.time(); T1, a1, nit, gi = refit(z, xi, Ghat, X0, np.maximum(a0, 0.0), R); tr = time.time() - t0
        live = a1 > 1e-6 * max(a1.sum(), 1e-300); w1 = a1 / a1.sum()
        out["refit"] = dict(T=T1.tolist(), a=a1.tolist(), n_live=int(live.sum()), fit=fit(z, xi, Ghat, T1, a1)[0], time=tr,
                            iters=nit, grad_inf=gi, match=match(T_true, w, T1[live], w1[live]))
    if sdp.get("polish"):
        a_pol, T_pol = np.array(sdp["polish"]["a"]), np.array(sdp["polish"]["T"])
        _, u = G.J_atomic(a_pol, T_pol, xi, Ghat, z, float(args.pen), r)
        best, arg, _ = G.sup_eta(xi, Ghat, -u, float(args.pen), r, R, p, T_pol, np.random.default_rng(7), args.nstart_eta)
        sup_chk = float(np.max(G.eta_fun(T_pol, xi, Ghat, u, float(args.pen), r, m)))
        out["certificate"] = dict(inf_eta=float(-best), argmin=np.asarray(arg).tolist(), eta_at_atoms_max=sup_chk,
                                  sup_minus_one_stored=sdp["certificate"]["sup_minus_one"])
    msg = f"[postcheck] {args.tag}: same data {out['same_data']}"
    if "refit" in out:
        msg += f"; refit err {out['refit']['match']['pos_err_max']:.4f} ({out['refit']['iters']} its, {out['refit']['time']:.2f} s)"
    if "certificate" in out:
        msg += f"; inf eta {out['certificate']['inf_eta']:.4f}"
    print(msg, flush=True)
    json.dump(out, open(os.path.join(args.outdir, args.tag + ".json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
