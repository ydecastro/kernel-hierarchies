"""Runs postcheck_gmm10.py (kind postcheck: every stored SDP run of experiment_plans.sdp_configs) or em_mle.py (kind em_mle:
every baseline run of experiment_plans.baseline_sources) on part i of the runs, in one process; writes <outdir>/<tag>.json
when the part is done. Usage: python check_batch.py --kind postcheck --part 0 --nparts 5 --outdir DIR --tag TAG"""
import os, sys, json, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import experiment_plans as E

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["postcheck", "em_mle", "pensweep"], required=True)
ap.add_argument("--part", type=int, required=True); ap.add_argument("--nparts", type=int, required=True)
ap.add_argument("--outdir", required=True); ap.add_argument("--tag", required=True)
a = ap.parse_args()
if a.kind == "postcheck":
    import postcheck_gmm10 as M
    res_dir = os.path.join(HERE, "gmm10_postcheck_results"); cfgs = E.sdp_configs()
    mk = lambda t, d, args: dict(args=dict(args, sdp_json=f"{d}/{t}.json"), outdir=res_dir, tag="pc_" + t)
elif a.kind == "pensweep":
    import postcheck_gmm10 as M
    res_dir = os.path.join(HERE, "gmm10_pensweep_postcheck"); cfgs = [(j["tag"], j["outdir"], j["args"]) for j in E.plan_pensweep() if j["script"] == "gmm10_proto.py"]
    mk = lambda t, d, args: dict(args=dict(args, sdp_json=f"{d}/{t}.json"), outdir=res_dir, tag="pc_" + t)
else:
    import em_mle as M
    res_dir = os.path.join(HERE, "gmm10_em_mle_results"); cfgs = E.baseline_sources()
    mk = lambda t, d, args: dict(args=dict(args, bl_json=f"gmm10_baseline_results/bl_{t}.json"), outdir=res_dir, tag="em_" + t)
t0 = time.time(); done = 0
for tag, d, args in cfgs[a.part::a.nparts]:
    job = mk(tag, d, args)
    if os.path.exists(os.path.join(res_dir, job["tag"] + ".json")):
        continue
    os.chdir(HERE); M.main(E.argv(job)); done += 1
os.makedirs(a.outdir, exist_ok=True)
json.dump(dict(kind=a.kind, part=a.part, nparts=a.nparts, done=done, time=time.time() - t0), open(os.path.join(a.outdir, a.tag + ".json"), "w"))
