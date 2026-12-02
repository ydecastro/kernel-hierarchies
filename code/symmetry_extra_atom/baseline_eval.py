"""Baseline (variant a) from the stored JSON, no SDP: python -B baseline_eval.py S SEED. Rebuilds xi and the sketch z
with the stored args (same seeds), recomputes J at the stored polished atoms as a check, and evaluates eta_hat (polished
residual) at the centroid. Writes results/sym_a_s<S>_seed<SEED>.json (a copy of the stored JSON plus "symmetry")."""
import os, sys, json, math, time, argparse
import symcommon as S
import numpy as np
G = S.G
s, seed = int(sys.argv[1]), int(sys.argv[2])
src = os.path.join(S.CODE, "gmm10_robust_results", f"simplex_s{s}_seed{seed}.json")
d = json.load(open(src))
args = argparse.Namespace(**d["args"]); pen, r, m, p = args.pen, args.r, args.m, args.p
T_true = np.array(d["true_T"]); w_true = np.array(d["true_w"])
sym = dict(variant="a", description=S.DESCR["a"], s=s, seed=seed, source=src, centroid=T_true.mean(0).tolist(),
           centroid_norm=float(np.linalg.norm(T_true.mean(0))))
t0 = time.time()
if d.get("extract", {}).get("n_atoms", 0):
    T_m, w_m, rng = G.model(args)
    assert np.allclose(T_m, T_true) and np.allclose(w_m, w_true), "model does not reproduce the stored centres"
    inv_tau = args.Xi / math.sqrt(p) if args.law == "cube" else args.Xi
    xi = G.draw_freqs(m, p, inv_tau, args.law, np.random.default_rng(args.seed_freq))
    Ghat = np.exp(-0.5 * args.sigma ** 2 * np.sum(xi ** 2, axis=1))
    z = G.sample_and_sketch(T_true, w_true, args.sigma, args.n, xi, rng)
    a_pol, T_pol = np.array(d["polish"]["a"]), np.array(d["polish"]["T"])
    Jp, u = G.J_atomic(a_pol, T_pol, xi, Ghat, z, pen, r)
    sym["J_polished_recomputed"] = Jp; sym["J_polished_stored"] = d["polish"]["J"]
    sym["J_rel_diff"] = abs(Jp - d["polish"]["J"]) / d["polish"]["J"]
    eta_at = G.eta_fun(T_pol, xi, Ghat, u, pen, r, m)
    sym["eta_at_atoms_recomputed"] = eta_at.tolist()
    sym["eta_polished"] = S.eta_summary(xi, Ghat, u, pen, r, m, T_true, T_pol)
    sym["eta_centroid"] = sym["eta_polished"]["centroid"]; sym["eta_centroid_source"] = "polished residual (sketch rebuilt from the stored seeds)"
    sym["atoms_extracted"] = S.atom_table(d["extract"]["X"], d["extract"]["w"], T_true)
    sym["atoms_polished"] = S.atom_table(T_pol, a_pol, T_true)
else:
    sym["eta_centroid"] = None; sym["eta_centroid_source"] = "unavailable (extraction failed in the stored run; y+, y- not stored)"
sym["wall_time"] = time.time() - t0
d["symmetry"] = sym
os.makedirs(os.path.join(S.HERE, "results"), exist_ok=True)
json.dump(d, open(os.path.join(S.HERE, "results", f"sym_a_s{s}_seed{seed}.json"), "w"), indent=1, default=float)
print("[sym]", json.dumps({k: v for k, v in sym.items() if k in ("variant", "s", "seed", "eta_centroid", "J_rel_diff", "eta_at_atoms_recomputed")}))
