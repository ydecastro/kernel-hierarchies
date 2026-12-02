Is the extra atom of the relaxation an effect of the symmetry of the regular simplex? (Section 4.4, "Robustness")

The relaxation of Figure 1 returns, from four components at the vertices of a regular simplex of side sigma, a flat
moment matrix with one atom more than the mixture has, near the centroid of the centres. This folder tests whether the
symmetry of the layout causes it. Variants: a, regular simplex and equal weights (stored runs of
../gmm10_robust_results, re-evaluated); b and c, vertices moved by a Gaussian of standard deviation 0.1 sigma and
0.2 sigma; d, unequal weights; e, both b and d. s = 4 (seeds 0 to 4) and s = 5 (seeds 0 to 4, 11, 13).

  symcommon.py      the layouts and the shared helpers (imports ../gmm10_proto.py)
  baseline_eval.py  variant a: certificate of a stored run at the centroid and along the segments to the centres
  run_sym.py        variants b to e: one relaxation (the pipeline of ../gmm10_proto.py)
  precert.py        the pre-certificate of the sketch operator, without any semidefinite program: its value on the
                    convex hull of the centres, and a sweep in the side of the simplex -> results/precert.json
  run_all.py        runs everything, one job at a time (skips the results that exist)
  summarise.py      prints the table of results/sym_*.json
  results/          56 runs (8 of variant a, 48 of variants b to e) and precert.json

Outcome: the extra atom persists when the symmetry is broken, 0.08 to 0.34 sigma from the centroid, and the regular
simplex does not always show it. The pre-certificate is within 1e-5 of 1 on the whole convex hull of the centres at
side sigma, for regular and perturbed simplices alike, and its margin at the centroid grows like the fourth power of
the side.
