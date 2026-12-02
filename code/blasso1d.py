"""One-dimensional sketched BLASSO of Section 4.4 (Kernel-Hierarchies.ipynb, Part I, section 5) for one seed.

Copy of the code of Kernel-Hierarchies.ipynb (helper cells 2 to 4 and cell 40), unchanged except that SEED, the sample
size N and the bands are options, the levels d = 1 are not run, and the result is written to <outdir>/<tag>.json.
SEED = 0 with N = 10^4 reproduces the run quoted in the paper (samples from default_rng(SEED), frequencies from
default_rng(SEED + 1), the same draw scaled for each band).

Usage: python blasso1d.py --seed 0 [--N 10000] [--bands 3,5,8] --outdir DIR --tag TAG
"""
import os, sys, math, time, json, argparse, itertools, warnings, resource
NTHREADS = os.environ.get("GMM10_THREADS", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, NTHREADS)
import numpy as np
import cvxpy as cp
warnings.filterwarnings("ignore", message="Solution may be inaccurate")

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--N", type=int, default=10_000)
ap.add_argument("--bands", type=str, default="3,5,8")
ap.add_argument("--outdir", type=str, required=True)
ap.add_argument("--tag", type=str, required=True)
ARGS = ap.parse_args()
SEED = ARGS.seed
SOLVER_LOG = []

def solve(prob, label):
    # Clarabel first, SCS as fallback (cell 2 of Kernel-Hierarchies.ipynb)
    for name, kw in (("CLARABEL", {}), ("SCS", dict(max_iters=200000, eps=1e-9))):
        try:
            prob.solve(solver=name, **kw)
            status = prob.status
        except cp.error.SolverError:
            status = "SolverError"
        SOLVER_LOG.append((label, name, status))
        if status in ("optimal", "optimal_inaccurate"):
            return prob.value
    return None

# ---- polynomials in p variables, stored as {alpha: coefficient} ----
def monomials(p, n):
    # exponents alpha in N^p with |alpha| <= n, graded order
    out = []
    for k in range(n + 1):
        for c in itertools.combinations_with_replacement(range(p), k):
            a = [0] * p
            for i in c:
                a[i] += 1
            out.append(tuple(a))
    out.sort(key=lambda a: (sum(a), tuple(-ai for ai in a)))
    return out

def padd(a, b):
    return tuple(i + j for i, j in zip(a, b))

def pmul(P, Q):
    R = {}
    for a, ca in P.items():
        for b, cb in Q.items():
            k = padd(a, b)
            R[k] = R.get(k, 0) + ca * cb
    return R

def peval(P, X):
    # evaluate P at the rows of X (shape (n, p))
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return sum(c * np.prod(X ** np.array(a), axis=1) for a, c in P.items())

def sqnorm_pow(p, k):
    # |x|^{2k}
    P = {tuple([0] * p): 1.0}
    base = {tuple(2 if j == i else 0 for j in range(p)): 1.0 for i in range(p)}
    for _ in range(k):
        P = pmul(P, base)
    return P

def theta(p, d, a=lambda k: 1 / math.factorial(k)):
    # theta_d = sum_{k<=d} a_k |x|^{2k}: partial Taylor truncation of omega^{-2} = g(|x|^2) under (W)
    T = {}
    for k in range(d + 1):
        for al, c in sqnorm_pow(p, k).items():
            T[al] = T.get(al, 0) + a(k) * c
    return T

def pnorm_sup(P, X):
    return np.abs(peval(P, X)).max()

# ---- truncated moment sequences y = (y_alpha)_{|alpha| <= 2n} ----
class Moments:
    def __init__(self, p, n):
        self.p, self.n = p, n
        self.all = monomials(p, 2 * n)
        self.idx = {a: i for i, a in enumerate(self.all)}
        self.y = cp.Variable(len(self.all))

    def vec(self, P):
        # coefficient vector of the polynomial P (degree <= 2n)
        v = np.zeros(len(self.all))
        for a, c in P.items():
            if c != 0:
                v[self.idx[a]] += c
        return v

    def L(self, P, y=None):
        # Riesz functional L_y(P) = sum_alpha P_alpha y_alpha
        return self.vec(P) @ (self.y if y is None else y)

    def M(self, k, g=None, y=None):
        # moment matrix M_k(y), or localizing matrix M_k(g y); numeric if y is given
        B = monomials(self.p, k)
        g = {tuple([0] * self.p): 1.0} if g is None else g
        T = np.zeros((len(B) ** 2, len(self.all)))
        for i, a in enumerate(B):
            for j, b in enumerate(B):
                for c, cg in g.items():
                    T[i * len(B) + j, self.idx[padd(padd(a, b), c)]] += cg
        if y is not None:
            return (T @ y).reshape(len(B), len(B))
        E = cp.reshape(T @ self.y, (len(B), len(B)), order="C")
        return 0.5 * (E + E.T)

def gram_poly(W, basis):
    # the polynomial v(x)^T W v(x) for the monomial vector v over `basis`
    P = {}
    for i, a in enumerate(basis):
        for j, b in enumerate(basis):
            k = padd(a, b)
            P[k] = P.get(k, 0) + W[i, j]
    return P

# ---- flat extension (10) and extraction of atoms (Theorem 8, Appendix B) ----
def numerical_rank(M, tol):
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > tol * s[0])), s / s[0]

def extract_atoms(y, mom, k, tol=1e-4, d0=1):
    # Returns atoms, weights and the ranks of M_{k-d0}(y), M_k(y). The atoms are the joint eigenvalues of the
    # multiplication matrices H^{-1} H_i in a monomial basis B of degree <= k-1, where H = (y_{a+b})_{a,b in B}
    # and H_i = (y_{a+b+e_i}) (Curto-Fialkow, Henrion-Lasserre); weights by a Vandermonde solve.
    p = mom.p
    r, _ = numerical_rank(mom.M(k, y=y), tol)
    r0, _ = numerical_rank(mom.M(k - d0, y=y), tol)
    scale = np.linalg.norm(mom.M(k, y=y), 2)
    chosen = []
    for a in monomials(p, k - 1):          # greedy well-conditioned basis
        trial = chosen + [a]
        H = np.array([[y[mom.idx[padd(u, v)]] for v in trial] for u in trial])
        if np.linalg.svd(H, compute_uv=False)[-1] > tol * scale:
            chosen = trial
        if len(chosen) == r:
            break
    H = np.array([[y[mom.idx[padd(u, v)]] for v in chosen] for u in chosen])
    Hinv = np.linalg.inv(H)
    Ns = []
    for i in range(p):
        e = tuple(1 if j == i else 0 for j in range(p))
        Ns.append(Hinv @ np.array([[y[mom.idx[padd(padd(u, v), e)]] for v in chosen] for u in chosen]))
    c = np.random.default_rng(SEED).random(p)
    _, P = np.linalg.eig(sum(ci * Ni for ci, Ni in zip(c / c.sum(), Ns)))
    Pinv = np.linalg.inv(P)
    atoms = np.real(np.array([[np.diag(Pinv @ N @ P)[j] for N in Ns] for j in range(len(chosen))]))
    V = np.array([[np.prod(x ** np.array(a)) for x in atoms] for a in chosen])
    w = np.linalg.lstsq(V, np.array([y[mom.idx[a]] for a in chosen]), rcond=None)[0]
    return atoms, w, r, r0


# ---- cell 40 of Kernel-Hierarchies.ipynb, with N6 = ARGS.N
rng6 = np.random.default_rng(SEED)
SIG6 = 0.15; T6 = np.array([-0.55, 0.05, 0.6]); A6 = np.array([0.4, 0.35, 0.25]); N6 = ARGS.N; M6 = 100
comp = rng6.choice(3, size=N6, p=A6); X6 = T6[comp] + SIG6 * rng6.standard_normal(N6)
PEN = 5e-3                                          # beta / v_tau in (23)
a_gmm = lambda k: (2 * SIG6 ** 2) ** (-k) / math.factorial(k)      # (W) for omega^{-2} = e^{x^2/(2 sigma^2)}
g_ball = {(0,): 1.0, (2,): -1.0}                   # X = [-1, 1], R = 1

def rng_freq(inv_tau):
    return np.random.default_rng(SEED + 1).uniform(-inv_tau, inv_tau, M6)   # same draw scaled for each band

def sketched_blasso(inv_tau, d, label):
    xi = rng_freq(inv_tau)
    zhat = np.exp(1j * np.outer(xi, X6)).mean(1)                    # (21a)
    Ghat = np.exp(-SIG6 ** 2 * xi ** 2 / 2)
    Xi = np.abs(xi).max()
    r = next(r for r in range(400) if Xi ** (r + 1) / math.factorial(r + 1) <= 1e-4)   # Lemma 21 with R = 1
    D = math.ceil((2 * d + r) / 2); th = theta(1, d, a_gmm)
    yp, ym = Moments(1, D), Moments(1, D)
    C = np.zeros((M6, len(yp.all)), complex)                       # c_xi: coefficients of theta_d e_r^(xi)
    for l, x in enumerate(xi):
        for al, co in pmul(th, {(j,): (1j * x) ** j / math.factorial(j) for j in range(r + 1)}).items():
            C[l, yp.idx[al]] += co
    Aop = Ghat[:, None] * C
    diff = yp.y - ym.y
    obj = (cp.sum_squares(zhat.real - Aop.real @ diff) + cp.sum_squares(zhat.imag - Aop.imag @ diff)) / (2 * M6) \
          + PEN * (yp.L(th) + ym.L(th))
    cons = [yp.M(D) >> 0, ym.M(D) >> 0, yp.M(D - 1, g_ball) >> 0, ym.M(D - 1, g_ball) >> 0]
    val = solve(cp.Problem(cp.Minimize(obj), cons), label)
    return dict(xi=xi, zhat=zhat, Ghat=Ghat, r=r, D=D, th=th, yp=yp, ym=ym, Aop=Aop, cons=cons, val=val,
                status=SOLVER_LOG[-1][1:], inv_tau=inv_tau, d=d)

t_all = time.time()
out = dict(seed=SEED, N=N6, bands={}, true_T=T6.tolist(), true_w=A6.tolist())
for inv_tau in [float(b) for b in ARGS.bands.split(",")]:
    t0 = time.time()
    o = sketched_blasso(inv_tau, 0, f"s6 band={inv_tau} d=0")
    rec = dict(r=o["r"], D=o["D"], status=list(o["status"]), value=o["val"], time=time.time() - t0)
    if o["val"] is not None:
        Yp = o["yp"].y.value
        try:
            at, w, rk, rk0 = extract_atoms(Yp, o["yp"], o["D"], 1e-4)
            wu = w * peval(o["th"], at); j = np.argsort(at[:, 0])
            at, wu = at[j, 0], wu[j]
            rec.update(atoms=at.tolist(), weights=wu.tolist(), rank=[int(rk0), int(rk)], n_atoms=len(at))
            # each true atom to its nearest extracted atom
            pe = [float(np.min(np.abs(at - t))) for t in T6]
            we = [float(abs(wu[int(np.argmin(np.abs(at - t)))] - a)) for t, a in zip(T6, A6)]
            rec.update(pos_err=pe, w_err=we, pos_err_max=max(pe), w_err_max=max(we))
        except Exception as e:
            rec.update(extract_error=str(e), n_atoms=0)
    out["bands"][str(inv_tau)] = rec
    print(f"seed {SEED} N {N6} band {inv_tau:.0f}: r={rec['r']} D={rec['D']} {rec['status']} atoms {rec.get('n_atoms')} "
          f"pos err max {rec.get('pos_err_max', float('nan')):.4f} w err max {rec.get('w_err_max', float('nan')):.4f} ({rec['time']:.1f}s)",
          flush=True)
out["solver_log"] = SOLVER_LOG
out["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
out["total_time"] = time.time() - t_all
os.makedirs(ARGS.outdir, exist_ok=True)
json.dump(out, open(os.path.join(ARGS.outdir, ARGS.tag + ".json"), "w"), indent=1, default=float)
