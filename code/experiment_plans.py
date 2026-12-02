"""Configurations of the experiments added on 2026-11-01 (robustness, baselines, scaling, one-dimensional seeds, and the
post-checks of the final audit: refit to convergence, lower side of the certificate, EM at the maximum-likelihood estimate).

Each plan is a list of dicts {tag, script, outdir, args, est_gb, timeout_s, exclusive, threads, chain, size}; `args`
are the command-line options of the script. The notebooks robustness_gmm10.ipynb, baselines_gmm10.ipynb and
scaling.ipynb read the results of these plans; with RECOMPUTE they run the missing ones (run_plan below, sequential).
"""
import math, os, subprocess, sys

BASE = dict(p=10, sigma=1.0, weights="0.4,0.35,0.25", R=2.0, law="cube", d=0, D=3, r=6, Xi=1.5, pen="1e-3",
            solver="SCS", eps="1e-10", max_iters=50000, rank_tol="1e-3", nstart_eta=200)    # fig_gmm10.ipynb
SEEDS = list(range(20))                    # sample seed s, frequency seed 100 + s, as in fig_gmm10.ipynb
NS = (3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)
SEPS = (0.5, 0.7, 1.0, 1.5, 2.0, 3.0)
SS = (2, 3, 4, 5, 6)
WMINS = (0.25, 0.15, 0.10, 0.05, 0.02)
PS = (2, 5, 10, 15)


def _job(tag, script, outdir, args, est_gb=1.6, timeout_s=1800, exclusive=False, threads=1, chain=None, size=None, kkt_gb=None):
    return dict(tag=tag, script=script, outdir=outdir, args=args, est_gb=est_gb, timeout_s=timeout_s,
                exclusive=exclusive, threads=threads, chain=chain, size=size, kkt_gb=kkt_gb)


def kkt_gb(n):
    """Clarabel: dense KKT block of a PSD cone of size n, 24 d^2 bytes with d = n(n+1)/2 (audit X1)."""
    d = n * (n + 1) / 2
    return 24 * d * d / 1e9


def pen_n(n):
    return f"{1e-3 * (1e6 / n) ** 0.5:.3e}"                # fig_gmm10.ipynb: pen proportional to n^{-1/2}


def weights_wmin(wm):
    a = (1 - wm) * 0.4 / 0.75; b = (1 - wm) * 0.35 / 0.75
    return f"{a:.6f},{b:.6f},{wm:.6f}"


def est_p(p):
    return {2: 1.0, 5: 1.4, 10: 1.6, 15: 3.6}[p]            # measured: 0.84, -, 1.65, 3.46 GB (audit X20)


def sdp_configs():
    """(tag, outdir, args) of every SDP run used by the robustness study (the central point is the N sweep at 10^6)."""
    out = []
    for n in NS:                                                       # I2: N sweep of fig_gmm10.ipynb, 20 seeds
        for s in SEEDS:
            out.append((f"n{n}_seed{s}", "gmm10_results",
                        dict(BASE, n=n, m=200, sep=1.0, seed=s, seed_freq=100 + s, pen=pen_n(n))))
    for sep in SEPS:
        if sep == 1.0: continue
        for s in SEEDS:
            out.append((f"sep{sep}_seed{s}", "gmm10_robust_results", dict(BASE, n=1_000_000, m=200, sep=sep, seed=s, seed_freq=100 + s)))
    for k in SS:
        for s in SEEDS:
            out.append((f"simplex_s{k}_seed{s}", "gmm10_robust_results",
                        dict(BASE, n=1_000_000, m=200, sep=1.0, seed=s, seed_freq=100 + s, layout="simplex", s=k, weights="equal")))
    for wm in WMINS:
        if wm == 0.25: continue
        for s in SEEDS:
            out.append((f"wmin{wm}_seed{s}", "gmm10_robust_results",
                        dict(BASE, n=1_000_000, m=200, sep=1.0, seed=s, seed_freq=100 + s, weights=weights_wmin(wm))))
    for p in PS:
        if p == 10: continue
        for s in SEEDS:
            out.append((f"p{p}_seed{s}", "gmm10_robust_results", dict(BASE, p=p, n=1_000_000, m=200, sep=1.0, seed=s, seed_freq=100 + s)))
    return out


def plan_robustness():
    return [_job(t, "gmm10_proto.py", d, a, est_gb=est_p(a["p"]), timeout_s=3600 if a["p"] == 15 else 1800)
            for t, d, a in sdp_configs()]


def central_tag(s):
    return f"n1000000_seed{s}"


def baseline_sources():
    """SDP runs that the baselines are compared with: the central point, the separation sweep, the simplex sweep."""
    cfg = {t: (d, a) for t, d, a in sdp_configs()}
    tags = [central_tag(s) for s in SEEDS]
    tags += [f"sep{sep}_seed{s}" for sep in SEPS if sep != 1.0 for s in SEEDS]
    tags += [f"simplex_s{k}_seed{s}" for k in SS for s in SEEDS]
    return [(t, cfg[t][0], cfg[t][1]) for t in tags]


def plan_baselines():
    return [_job("bl_" + t, "baselines_gmm10.py", "gmm10_baseline_results", dict(a, methods="clompr,em"), est_gb=1.7,
                 timeout_s=3600) for t, _, a in baseline_sources()]


def plan_blasso1d():
    jobs = [_job(f"b1d_N10000_seed{s}", "blasso1d.py", "blasso1d_results", dict(seed=s, N=10_000, bands="3,5,8"), est_gb=0.6)
            for s in SEEDS]
    for N, est in ((30_000, 0.8), (100_000, 1.0), (300_000, 2.0)):
        jobs += [_job(f"b1d_N{N}_seed{s}", "blasso1d.py", "blasso1d_results", dict(seed=s, N=N, bands="3,5,8"), est_gb=est)
                 for s in SEEDS]
    return jobs


def plan_scaling():
    """E3, run one at a time with 5 threads; each chain in increasing size, cut by the size guard of run_pool.py."""
    jobs = []
    for solver, eps, iters in (("SCS", "1e-10", 50000), ("CLARABEL", "1e-8", 500)):
        for p in (2, 5, 10, 15, 20):                                   # (a) sketched SDP, p at D = 3
            a = dict(BASE, p=p, n=1_000_000, m=200, sep=1.0, seed=0, seed_freq=100, solver=solver, eps=eps, max_iters=iters)
            jobs.append(_job(f"sc_p{p}_D3_{solver}", "gmm10_proto.py", "scaling_results", a, est_gb=2.0,
                             timeout_s=3 * 3600, exclusive=True, threads=5, chain=f"blasso_p_{solver}", size=math.comb(p + 3, 3),
                             kkt_gb=kkt_gb(math.comb(p + 3, 3)) if solver == "CLARABEL" else None))
        for D in (2, 3, 4, 5):                                         # (a) sketched SDP, D at p = 10, r = 2D
            a = dict(BASE, p=10, n=1_000_000, m=200, sep=1.0, seed=0, seed_freq=100, D=D, r=2 * D, solver=solver, eps=eps,
                     max_iters=iters)
            jobs.append(_job(f"sc_Dsweep_D{D}_p10_{solver}", "gmm10_proto.py", "scaling_results", a, est_gb=2.0,
                             timeout_s=3 * 3600, exclusive=True, threads=5, chain=f"blasso_D_{solver}", size=math.comb(10 + D, D),
                             kkt_gb=kkt_gb(math.comb(10 + D, D)) if solver == "CLARABEL" else None))
    for solver in ("SCS", "Clarabel"):                                 # (b) global SDP, kernel against standard
        for meth in ("KER", "STD-T"):
            for n in (2, 3, 4):
                for p in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
                    jobs.append(_job(f"sg_{meth}_{solver}_n{n}_p{p}", "scaling_global.py", "scaling_results",
                                     dict(p=p, n=n, meth=meth, solver=solver), est_gb=1.0, timeout_s=3 * 3600,
                                     exclusive=True, threads=5, chain=f"global_{meth}_{solver}_n{n}", size=math.comb(p + n, n),
                                     kkt_gb=kkt_gb(math.comb(p + n, n)) if solver == "Clarabel" else None))
    return jobs


def argv(job):
    out = []
    for k, v in job["args"].items():
        out += [f"--{k}", str(v)]
    return out + ["--outdir", job["outdir"], "--tag", job["tag"]]


def run_plan(jobs, here="."):
    """Sequential runner for the notebooks (RECOMPUTE): runs the jobs whose JSON is missing. No memory guard: the largest
    sizes of plan_scaling() need more memory than a laptop has (see scaling.ipynb); run them only on a large machine."""
    for j in jobs:
        if os.path.exists(os.path.join(here, j["outdir"], j["tag"] + ".json")):
            continue
        env = dict(os.environ, GMM10_THREADS=str(j["threads"]))
        print("run", j["tag"], flush=True)
        subprocess.run([sys.executable, j["script"]] + argv(j), cwd=here, env=env, check=False)


def plan_checks():
    """Decision D28 (final audit): post-checks of every stored SDP run (refit to convergence, inf eta) and EM polished to
    the maximum-likelihood estimate on every baseline run, 5 batches each; and the 1-D refit (debias1d.py, rescaled)."""
    jobs = [_job(f"pc_batch{i}", "check_batch.py", "gmm10_postcheck_results/batches", dict(kind="postcheck", part=i, nparts=5),
                 est_gb=1.5, timeout_s=4 * 3600) for i in range(5)]
    jobs += [_job(f"em_batch{i}", "check_batch.py", "gmm10_em_mle_results/batches", dict(kind="em_mle", part=i, nparts=5),
                  est_gb=1.8, timeout_s=6 * 3600) for i in range(5)]
    jobs.append(_job("db1d_all", "debias1d.py", "debias1d_results", {}, est_gb=2.0, timeout_s=3600))
    return jobs


def plan_modelsel():
    """Decision D31: model selection without s on the central point and the s sweep (20 seeds): CL-OMPR at s - 1, s, s + 1
    and EM with BIC over K = 2 to 7 (one start, at most 150 EM iterations, then L-BFGS to gradient 1e-7 per sample;
    the first three runs of the central point used two starts and gtol 1e-10)."""
    cfg = {t: (d, a) for t, d, a in sdp_configs()}
    tags = [central_tag(s) for s in SEEDS] + [f"simplex_s{k}_seed{s}" for k in SS for s in SEEDS]
    return [_job("ms_" + t, "model_selection.py", "gmm10_modelsel_results",
                 dict(cfg[t][1], bl_json=f"gmm10_baseline_results/bl_{t}.json", ks="2,3,4,5,6,7", em_ninit=1, em_max_iter=150, em_gtol="1e-7"),
                 est_gb=1.9, timeout_s=3 * 3600) for t in tags]


PENS = ("1e-4", "3e-4")


def plan_pensweep():
    """Decision D34: the SDP with the penalty beta/v_tau = 1e-4 and 3e-4 (1e-3 is the stored study) on the central point
    and the separation sweep, 20 seeds each; then the post-check (refit without penalty, inf eta) of every new run."""
    jobs = []
    for pen in PENS:
        for sep in SEPS:
            for s in SEEDS:
                jobs.append(_job(f"pen{pen}_sep{sep}_seed{s}", "gmm10_proto.py", "gmm10_pensweep_results",
                                 dict(BASE, n=1_000_000, m=200, sep=sep, seed=s, seed_freq=100 + s, pen=pen), est_gb=1.6, timeout_s=7200))   # 1800 -> 7200 s on 2026-11-03 (D35: seven slow solves timed out)
    jobs += [_job(f"pcpen_batch{i}", "check_batch.py", "gmm10_pensweep_results/batches", dict(kind="pensweep", part=i, nparts=3),
                  est_gb=1.5, timeout_s=3 * 3600) for i in range(3)]
    return jobs

