"""Markdown tables from results/sym_*.json: python -B summarise.py [--atoms]"""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = {}
for f in glob.glob(os.path.join(HERE, "results", "sym_*.json")):
    d = json.load(open(f)); sym = d.get("symmetry", {})
    rows[(sym["s"], sym["variant"], sym["seed"])] = (d, sym)

def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"

def atom_str(sym):
    at = sym.get("atoms_polished") or sym.get("atoms_extracted")
    if not at: return "extraction failed"
    T = sorted(at, key=lambda a: -a["d_centroid"])
    # extra atoms: those farther than 0.3 from every true centre or nearer to the centroid than to any centre
    parts = []
    for a in at:
        tag = "*" if a["d_centroid"] < a["d_nearest"] else ""
        parts.append(f"{a['w']:.2f}/{a['d_nearest']:.2f}/{a['d_centroid']:.2f}{tag}")
    return " ; ".join(parts)

def extra(sym):
    at = sym.get("atoms_polished") or sym.get("atoms_extracted")
    if not at: return None
    ex = [a for a in at if a["d_centroid"] < a["d_nearest"]]
    return ex

print("| s | variant | seed | ranks M1/M2/M3 | atoms | extra atom (w, d_centroid, d_nearest centre) | sup eta - 1 | 1 - eta(centroid) | max(1 - eta) at true centres | source of u | atoms: w/d_nearest/d_centroid (* = nearer the centroid than any centre) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for key in sorted(rows, key=lambda k: (k[0], k[2], k[1])):
    d, sym = rows[key]; s, v, sd = key
    r = d.get("ranks", {}); ranks = f"{r.get('1','?')}/{r.get('2','?')}/{r.get('3','?')}"
    n = d.get("extract", {}).get("n_atoms", 0)
    ex = extra(sym)
    exs = "n/a" if ex is None else ("none" if not ex else " ; ".join(f"{a['w']:.2f}, {a['d_centroid']:.3f}, {a['d_nearest']:.2f}" for a in ex))
    sup = d.get("certificate", {}).get("sup_minus_one")
    sup_s = "n/a" if sup is None else f"{sup:.1e}"
    src = sym.get("eta_centroid_source", "n/a").split(" (")[0]
    ec = sym.get("eta_centroid"); ec_s = "n/a" if ec is None else f"{1 - ec:.1e}"
    es = sym.get("eta_polished", sym.get("eta_sdp_residual", {})).get("true_centres")
    es_s = "n/a" if not es else f"{max(1 - x for x in es):.1e}"
    print(f"| {s} | {v} | {sd} | {ranks} | {n} | {exs} | {sup_s} | {ec_s} | {es_s} | {src} | {atom_str(sym)} |")
if "--atoms" in sys.argv:
    for key in sorted(rows, key=lambda k: (k[0], k[2], k[1])):
        d, sym = rows[key]
        e1 = lambda x: "n/a" if x is None else f"{1 - x:.1e}"
        print(key, "1-eta_sdp(centroid)", e1(sym.get("eta_sdp_residual", {}).get("centroid")), "1-eta_pol(centroid)", e1(sym.get("eta_polished", {}).get("centroid")),
              "1-eta true centres", [e1(x) for x in sym.get("eta_polished", sym.get("eta_sdp_residual", {})).get("true_centres", [])],
              "1-seg max", [e1(x) for x in sym.get("eta_polished", sym.get("eta_sdp_residual", {})).get("max_on_segments_centroid_to_centres", [])],
              "sdp", d.get("sdp", {}).get("status"), d.get("sdp", {}).get("iters"), "min pair", fmt(sym.get("min_pairwise_dist")), "centroid norm", fmt(sym.get("centroid_norm")))
