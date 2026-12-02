"""Debiasing of the one-dimensional sketched BLASSO of Section 4.4 (blasso1d.py), on the same data.

For each stored run of blasso1d_results (seed, N, bands 3, 5, 8), the samples and the frequencies are redrawn with the
seeds of blasso1d.py (samples default_rng(seed), frequencies default_rng(seed + 1)), and the extracted atoms are refitted
with no penalty: minimise 1e3 * 0.5 |z_hat - sum_k a_k Ghat exp(i xi t_k)|^2 over a >= 0 and t_k in [-1, 1] by L-BFGS-B,
from the extracted atoms. Output: debias1d_results/<tag>.json, one per stored run.
"""
import os, sys, glob, json, time
NTHREADS = os.environ.get("GMM10_THREADS", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, NTHREADS)
import numpy as np
from scipy.optimize import minimize

SIG6 = 0.15; T6 = np.array([-0.55, 0.05, 0.6]); A6 = np.array([0.4, 0.35, 0.25]); M6 = 100   # blasso1d.py
HERE = os.path.dirname(os.path.abspath(__file__))


def refit(z, xi, Ghat, t0, a0):
    k, m = len(a0), len(z)

    def f(th):
        a, t = th[:k], th[k:]
        E = Ghat[:, None] * np.exp(1j * np.outer(xi, t)); res = z - E @ a
        ga = -1e3 * np.real(np.conj(E).T @ res)
        gt = -1e3 * a * np.real((np.conj(res)[:, None] * 1j * xi[:, None] * E).sum(0))
        return 1e3 * 0.5 * float(np.sum(np.abs(res) ** 2)), np.concatenate([ga, gt])   # scaled by 1e3 (2026-11-01, D28): not /m
    r = minimize(f, np.concatenate([a0, t0]), jac=True, method="L-BFGS-B", bounds=[(0, None)] * k + [(-1, 1)] * k,
                 options=dict(maxiter=50000, maxcor=30, ftol=1e-16, gtol=1e-12))
    return r.x[k:], r.x[:k], f(r.x)[0]


def errors(at, w):
    w = w / w.sum()
    pe = [float(np.min(np.abs(at - t))) for t in T6]
    we = [float(abs(w[int(np.argmin(np.abs(at - t)))] - a)) for t, a in zip(T6, A6)]
    return max(pe), max(we)


def main():
    out_dir = os.path.join(HERE, "debias1d_results"); os.makedirs(out_dir, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(HERE, "blasso1d_results", "b1d_*.json"))):
        o = json.load(open(path)); seed, N = o["seed"], o["N"]
        rng6 = np.random.default_rng(seed)
        comp = rng6.choice(3, size=N, p=A6); X6 = T6[comp] + SIG6 * rng6.standard_normal(N)
        res = dict(seed=seed, N=N, bands={})
        for band, b in o["bands"].items():
            if not b.get("atoms"):
                res["bands"][band] = None; continue
            inv_tau = float(band)
            xi = np.random.default_rng(seed + 1).uniform(-inv_tau, inv_tau, M6)
            z = np.exp(1j * np.outer(xi, X6)).mean(1); Ghat = np.exp(-SIG6 ** 2 * xi ** 2 / 2)
            at0, a0 = np.array(b["atoms"]), np.array(b["weights"])
            t0 = time.time(); at1, a1, fv = refit(z, xi, Ghat, at0, np.maximum(a0, 0.0)); tr = time.time() - t0
            live = a1 > 1e-6 * a1.sum()
            pe0, we0 = errors(at0, a0); pe1, we1 = errors(at1[live], a1[live])
            res["bands"][band] = dict(before=dict(pos=pe0, w=we0), after=dict(pos=pe1, w=we1, atoms=at1.tolist(), weights=a1.tolist()),
                                      time=tr, check_pos=abs(pe0 - b["pos_err_max"]))
        json.dump(res, open(os.path.join(out_dir, os.path.basename(path)), "w"), indent=1)
        print(os.path.basename(path), {k: (round(v["before"]["pos"], 4), round(v["after"]["pos"], 4)) if v else None for k, v in res["bands"].items()}, flush=True)
    json.dump(dict(done=True), open(os.path.join(out_dir, "db1d_all.json"), "w"))     # marker read by run_pool.py


if __name__ == "__main__":
    main()
