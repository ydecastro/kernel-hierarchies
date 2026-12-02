"""One symmetry-broken run: python -B run_sym.py VARIANT S SEED  (VARIANT in b, c, d, e). Writes
results/sym_<variant>_s<S>_seed<SEED>.json via gmm10_proto.main (model monkeypatched), then adds the key "symmetry"."""
import os, sys, json, time
import symcommon as S
import numpy as np
G = S.G

variant, s, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
assert variant in "bcde"
outdir = os.path.join(S.HERE, "results"); tag = f"sym_{variant}_s{s}_seed{seed}"
G.model = S.model_variant(variant)
cap = S.Capture()
argv = S.BASE + ["--s", str(s), "--seed", str(seed), "--seed_freq", str(100 + seed), "--outdir", outdir, "--tag", tag]
t0 = time.time()
G.main(argv)
path = os.path.join(outdir, tag + ".json")
d = json.load(open(path))
args = d["args"]; pen, r, m = args["pen"], args["r"], args["m"]
T_true = np.array(d["true_T"]); w_true = np.array(d["true_w"])
sym = dict(variant=variant, description=S.DESCR[variant], s=s, seed=seed, centroid=T_true.mean(0).tolist(),
           centroid_norm=float(np.linalg.norm(T_true.mean(0))),
           min_pairwise_dist=float(min(np.linalg.norm(T_true[i] - T_true[j]) for i in range(s) for j in range(i))),
           max_pairwise_dist=float(max(np.linalg.norm(T_true[i] - T_true[j]) for i in range(s) for j in range(i))))
if cap.yp is not None:
    u_sdp = cap.z - cap.A @ (cap.yp - cap.ym)
    xi, Ghat = None, None
    # xi and Ghat as in main (frequencies from seed_freq)
    import math
    inv_tau = args["Xi"] / math.sqrt(args["p"])
    xi = G.draw_freqs(m, args["p"], inv_tau, args["law"], np.random.default_rng(args["seed_freq"]))
    Ghat = np.exp(-0.5 * args["sigma"] ** 2 * np.sum(xi ** 2, axis=1))
    sym["eta_sdp_residual"] = S.eta_summary(xi, Ghat, u_sdp, pen, r, m, T_true, d.get("extract", {}).get("X"))
    sym["eta_sdp_residual"]["note"] = "u = z - A (y+ - y-) from the SDP solution (eta* of the SDP dual), always computed"
if cap.u_pol is not None:
    sym["eta_polished"] = S.eta_summary(cap.xi, cap.Ghat, cap.u_pol, pen, r, m, T_true, d["polish"]["T"])
    sym["eta_polished"]["note"] = "u = polished residual, as the certificate of main"
    sym["eta_centroid"] = sym["eta_polished"]["centroid"]; sym["eta_centroid_source"] = "polished residual"
elif cap.yp is not None:
    sym["eta_centroid"] = sym["eta_sdp_residual"]["centroid"]; sym["eta_centroid_source"] = "SDP residual (extraction failed)"
if d.get("extract", {}).get("n_atoms", 0):
    sym["atoms_extracted"] = S.atom_table(d["extract"]["X"], d["extract"]["w"], T_true)
    sym["atoms_polished"] = S.atom_table(d["polish"]["T"], d["polish"]["a"], T_true)
# also the atoms of the SDP measure read through the moment matrices, when the extraction failed: nothing to read
sym["wall_time"] = time.time() - t0
d["symmetry"] = sym
json.dump(d, open(path, "w"), indent=1, default=float)
print("[sym]", json.dumps({k: v for k, v in sym.items() if k in ("variant", "s", "seed", "eta_centroid", "eta_centroid_source", "centroid_norm", "min_pairwise_dist")}))
if "atoms_extracted" in sym:
    for a in sym["atoms_extracted"]:
        print(f"[sym] atom w {a['w']:.3f} d_nearest {a['d_nearest']:.3f} (centre {a['nearest']}) d_centroid {a['d_centroid']:.3f} d_origin {a['d_origin']:.3f}")
