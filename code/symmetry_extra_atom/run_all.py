"""Sequential scheduler: one job at a time, GMM10_THREADS=1, nice 10, lease check before each job (sum over the entries
of ~/Desktop/cores_lease.json of max(cores_in_use, cores_planned), entries older than 10 min count 0 as the file's own
rule says; no start if >= 6), wait 60 s and retry, at most 30 min of waiting in all. Resumable (skips existing JSON).
The lease file is specific to the machine of the runs: without it the jobs start at once."""
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
LEASE = os.path.expanduser("~/Desktop/cores_lease.json")
LOG = os.path.join(HERE, "logs", "run_all.log")
MAX_SDP, MAX_WAIT = 50, 1800

def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True); open(LOG, "a").write(line + "\n")

def lease_sum():
    try:
        data = json.load(open(LEASE))
    except Exception as e:
        log(f"lease unreadable ({e}); counting 0"); return 0.0, {}
    tot, detail = 0.0, {}
    for k, v in data.items():
        if not isinstance(v, dict): continue
        try:
            age = time.time() - time.mktime(time.strptime(v.get("updated", ""), "%Y-%m-%d %H:%M:%S"))
        except Exception:
            age = 0
        c = max(float(v.get("cores_in_use", 0) or 0), float(v.get("cores_planned", 0) or 0))
        if age > 600: c = 0.0
        detail[k] = (round(c, 2), int(age)); tot += c
    return tot, detail

jobs = []
for s, sd in ((4, 0), (4, 1), (4, 3), (4, 4), (5, 0), (5, 4), (5, 11), (5, 13)):
    jobs.append(("a", s, sd))
order = [(4, 1), (5, 4), (5, 11), (5, 13), (4, 0), (4, 2), (4, 3), (4, 4), (5, 0), (5, 1), (5, 2), (5, 3)]
for s, sd in order:
    for v in "bdec":
        jobs.append((v, s, sd))
waited, nsdp = 0.0, 0
for v, s, sd in jobs:
    out = os.path.join(HERE, "results", f"sym_{v}_s{s}_seed{sd}.json")
    if os.path.exists(out):
        log(f"skip {v} s{s} seed{sd} (exists)"); continue
    if v != "a" and nsdp >= MAX_SDP:
        log("SDP budget exhausted"); break
    while True:
        tot, detail = lease_sum()
        if tot < 6:
            break
        if waited >= MAX_WAIT:
            log(f"waited {waited:.0f} s in all; lease still {tot} {detail}; stopping"); sys.exit(0)
        log(f"lease sum {tot} >= 6 {detail}; waiting 60 s (waited {waited:.0f} s)")
        time.sleep(60); waited += 60
    script = "baseline_eval.py" if v == "a" else "run_sym.py"
    cmd = ["nice", "-n", "10", PY, "-B", os.path.join(HERE, script)] + ([str(s), str(sd)] if v == "a" else [v, str(s), str(sd)])
    env = dict(os.environ, GMM10_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    log(f"START {v} s{s} seed{sd} (lease {tot} {detail})")
    t0 = time.time()
    with open(os.path.join(HERE, "logs", f"sym_{v}_s{s}_seed{sd}.log"), "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    if v != "a": nsdp += 1
    log(f"END {v} s{s} seed{sd} rc {rc} wall {time.time() - t0:.0f} s (sdp runs so far {nsdp})")
log("all jobs done")
