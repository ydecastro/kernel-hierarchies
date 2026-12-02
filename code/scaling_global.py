"""Scaling of the global-minimisation SDP of Section 3: kernel relaxation against the standard one, at identical sizes.

One solve per call. The instance family and the two programs are those of bench_comparison.ipynb, section 4: X the unit
ball of R^p, q a quartic with i.i.d. N(0,1) coefficients (seed 100 + p); KER is the kernel relaxation at level d = n
(normalisation L_y(theta_n) = 1, objective q), STD-T the standard relaxation (normalisation L_y(1) = 1) of the Taylor
fit q * taylor(omega^2, n - 2), with the same cones. Helper code copied unchanged from bench_comparison.ipynb (cells 1,
3 and 5: tolerances, polynomials, conic assembly and the Clarabel and SCS calls), except that Clarabel is not limited
to N <= 56 here. Output: <outdir>/<tag>.json with sizes, build and solve times, iterations, status, bound, residuals
and the peak memory.

Usage: python scaling_global.py --p 5 --n 3 --meth KER --solver SCS --outdir DIR --tag TAG
"""
import os, sys, math, time, json, argparse, itertools, resource
NTHREADS = os.environ.get("GMM10_THREADS", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, NTHREADS)
import numpy as np
import scipy.sparse as sp
import clarabel, scs
from numpy.polynomial import chebyshev as C

SCS_EPS = 1e-11       # SCS absolute and relative tolerances (bench_comparison.ipynb, cell 1)
SCS_MAXIT = 100000    # SCS iteration cap
RANK_TOL = 1e-4
CLAR_NMAX = 56        # used only by solve_all (not called here); main() calls Clarabel at any size

SQ2 = math.sqrt(2.0)


def exps(p, d):
    """Exponents |a| <= d in graded order."""
    out = []
    for k in range(d + 1):
        for c in itertools.combinations_with_replacement(range(p), k):
            e = [0] * p
            for i in c:
                e[i] += 1
            out.append(tuple(e))
    return out


def _uprod(a, b, basis):
    if basis == 'mono' or a == 0 or b == 0:
        return ((a + b, 1.0),)
    if a == b:
        return ((2 * a, 0.5), (0, 0.5))
    return ((a + b, 0.5), (abs(a - b), 0.5))


_BP = {}


def bprod(e, f, basis):
    """Product of two basis elements, as a dict in the same basis."""
    key = (e, f, basis)
    if key not in _BP:
        terms = {(): 1.0}
        for a, b in zip(e, f):
            new = {}
            for k0, c in terms.items():
                for k, w in _uprod(a, b, basis):
                    new[k0 + (k,)] = new.get(k0 + (k,), 0.0) + c * w
            terms = new
        _BP[key] = terms
    return _BP[key]


def pmul(P, Q, basis='mono'):
    out = {}
    for e, c in P.items():
        for f, w in Q.items():
            for g, v in bprod(e, f, basis).items():
                out[g] = out.get(g, 0.0) + c * w * v
    return out


def deg(P):
    return max(sum(e) for e in P)


_CV = {}


def convert(P, to):
    """Monomial <-> Chebyshev coefficients (to='cheb' or to='mono')."""
    fun = C.poly2cheb if to == 'cheb' else C.cheb2poly

    def uni(k):
        if (to, k) not in _CV:
            v = np.zeros(k + 1)
            v[k] = 1.0
            _CV[(to, k)] = fun(v)
        return _CV[(to, k)]

    out = {}
    for e, c in P.items():
        terms = {(): c}
        for k in e:
            new = {}
            for k0, w in terms.items():
                for j, uj in enumerate(uni(k)):
                    if uj != 0.0:
                        new[k0 + (j,)] = new.get(k0 + (j,), 0.0) + w * uj
            terms = new
        for k0, w in terms.items():
            out[k0] = out.get(k0, 0.0) + w
    return {e: c for e, c in out.items() if c != 0.0}


def in_basis(P, basis):
    return P if basis == 'mono' else convert(P, 'cheb')


def peval(P, U, basis='mono'):
    U = np.atleast_2d(U)
    dmax = deg(P)
    if basis == 'mono':
        pw = [U ** k for k in range(dmax + 1)]
    else:
        A = np.arccos(np.clip(U, -1, 1))
        pw = [np.cos(k * A) for k in range(dmax + 1)]
    out = np.zeros(U.shape[0])
    for e, c in P.items():
        t = np.full(U.shape[0], c)
        for i, k in enumerate(e):
            if k:
                t = t * pw[k][:, i]
        out += t
    return out


def const(p, c=1.0):
    return {(0,) * p: c}


def sqnorm_pow(p, k):
    """||u||^{2k} = sum_{|b|=k} k!/b! u^{2b}."""
    out = {}
    for b in exps(p, k):
        if sum(b) == k:
            out[tuple(2 * x for x in b)] = math.factorial(k) / np.prod([math.factorial(x) for x in b])
    return out


def theta(p, d, R2):
    """theta_d(u) = sum_{k<=d} (R^2||u||^2)^k/k!, partial Taylor sum of omega^{-2} = e^{R^2||u||^2}."""
    out = {}
    for k in range(d + 1):
        for e, c in sqnorm_pow(p, k).items():
            out[e] = out.get(e, 0.0) + c * R2 ** k / math.factorial(k)
    return out


def taylor_w2(p, k, R2):
    """sum_{j<=k} (-R^2||u||^2)^j/j!, Taylor polynomial of omega^2 = e^{-R^2||u||^2}."""
    out = {}
    for j in range(k + 1):
        for e, c in sqnorm_pow(p, j).items():
            out[e] = out.get(e, 0.0) + c * (-R2) ** j / math.factorial(j)
    return out


def box_g(p):
    """1 - u_i^2 >= 0. The ball localizer of p - ||u||^2 is the sum of these, hence implied."""
    return [{(0,) * p: 1.0, tuple(2 if j == i else 0 for j in range(p)): -1.0} for i in range(p)]


def ball_g(p):
    g = {(0,) * p: 1.0}
    for i in range(p):
        g[tuple(2 if j == i else 0 for j in range(p))] = -1.0
    return [g]


def cheb_fit(fun, p, D):
    """Least squares on the (D+1)^p tensor Chebyshev grid by Chebyshev polynomials of total degree <= D."""
    k = np.arange(D + 1)
    nodes = np.cos((2 * k + 1) * np.pi / (2 * (D + 1)))
    G = np.array(list(itertools.product(nodes, repeat=p)))
    E = exps(p, D)
    A = np.arccos(G)
    V = np.ones((G.shape[0], len(E)))
    for c, e in enumerate(E):
        for i, j in enumerate(e):
            if j:
                V[:, c] *= np.cos(j * A[:, i])
    coef = np.linalg.lstsq(V, fun(G), rcond=None)[0]
    return {e: float(c) for e, c in zip(E, coef)}

def build(p, n, obj, norm, gs, basis):
    E2 = exps(p, 2 * n)
    idx = {e: i for i, e in enumerate(E2)}
    rows, cols, vals, b = [], [], [], []
    for e, c in norm.items():
        rows.append(0); cols.append(idx[e]); vals.append(c)
    b.append(1.0)
    r = 1
    cones, blocks = [clarabel.ZeroConeT(1)], []
    for g in [const(p) if basis == 'mono' else convert(const(p), 'cheb')] + list(gs):
        B = exps(p, n - math.ceil(deg(g) / 2))
        N = len(B)
        start = r
        for j in range(N):
            for i in range(j + 1):
                s = 1.0 if i == j else SQ2
                for e, c in pmul(g, bprod(B[i], B[j], basis), basis).items():
                    rows.append(r); cols.append(idx[e]); vals.append(-s * c)
                b.append(0.0)
                r += 1
        cones.append(clarabel.PSDTriangleConeT(N))
        blocks.append((start, N))
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r, len(E2)))
    A.eliminate_zeros()
    c = np.zeros(len(E2))
    for e, v in obj.items():
        c[idx[e]] += v
    return dict(p=p, n=n, basis=basis, A=A, b=np.array(b), c=c, cones=cones, blocks=blocks,
                idx=idx, m=len(E2), N=blocks[0][1], rows=r)


def smat(v, N):
    M = np.zeros((N, N))
    k = 0
    for j in range(N):
        for i in range(j + 1):
            M[i, j] = M[j, i] = v[k] if i == j else v[k] / SQ2
            k += 1
    return M


def _negeig(M):
    """Most negative eigenvalue relative to the largest entry (nan if the matrix is not finite)."""
    if not np.all(np.isfinite(M)):
        return np.nan
    try:
        return max(0.0, -np.linalg.eigvalsh(M)[0]) / max(1e-300, np.abs(M).max())
    except np.linalg.LinAlgError:
        return np.nan


def _finish(S, y, z, out):
    s = S['b'] - S['A'] @ y
    Ms = [smat(s[a:a + N * (N + 1) // 2], N) for a, N in S['blocks']]
    Zs = [smat(z[a:a + N * (N + 1) // 2], N) for a, N in S['blocks']]
    pobj = float(S['c'] @ y)
    finite = bool(np.all(np.isfinite(y)) and np.all(np.isfinite(z)))
    if not finite:
        out['ok'] = False
    out.update(pobj=pobj, dobj=-z[0], y=y, M=Ms[0], finite=finite,
               normres=abs((S['A'][0] @ y)[0] - 1.0),
               pcone=max(_negeig(M) for M in Ms),
               dres=np.abs(S['c'] + S['A'].T @ z).max() / max(1.0, np.abs(S['c']).max()),
               dcone=max(_negeig(Z) for Z in Zs),
               gap=abs(pobj + z[0]) / (1.0 + abs(pobj)))
    return out


def solve_clarabel(S):
    st = clarabel.DefaultSettings()
    st.verbose = False
    t0 = time.perf_counter()
    sol = clarabel.DefaultSolver(sp.csc_matrix((S['m'], S['m'])), S['c'], S['A'], S['b'], S['cones'], st).solve()
    out = dict(solver='Clarabel', status=str(sol.status), ok=str(sol.status) == 'Solved', iters=sol.iterations,
               t=time.perf_counter() - t0, r_prim=sol.r_prim, r_dual=sol.r_dual)
    return _finish(S, np.array(sol.x), np.array(sol.z), out)


def _scs_perm(S):
    """Clarabel stores the upper triangle column-wise, SCS the lower triangle column-wise."""
    perm = [0]
    for a, N in S['blocks']:
        pos, k = {}, 0
        for j in range(N):
            for i in range(j + 1):
                pos[(j, i)] = a + k
                k += 1
        perm += [pos[(j, i)] for i in range(N) for j in range(i, N)]
    return np.array(perm)


def solve_scs(S, maxit=None):
    perm = _scs_perm(S)
    data = dict(A=S['A'][perm, :].tocsc(), b=S['b'][perm], c=S['c'])
    cone = dict(z=1, s=[N for _, N in S['blocks']])
    t0 = time.perf_counter()
    sol = scs.SCS(data, cone, eps_abs=SCS_EPS, eps_rel=SCS_EPS, max_iters=maxit or SCS_MAXIT, verbose=False).solve()
    z = np.zeros(len(S['b']))
    z[perm] = sol['y']
    info = sol['info']
    out = dict(solver='SCS', status=info['status'], ok=info['status'] == 'solved', iters=info['iter'],
               t=time.perf_counter() - t0, r_prim=info['res_pri'], r_dual=info['res_dual'])
    return _finish(S, np.array(sol['x']), z, out)


def solve_all(S, maxit=None):
    res = [solve_scs(S, maxit)]
    if S['N'] <= CLAR_NMAX:
        res.append(solve_clarabel(S))
    return res


def best(res):
    """Result used for plots: an 'ok' status first, then the smaller relative gap."""
    def score(r):
        v = r['gap'] + r['dres'] + r['pcone']
        return (not r['ok'], v if np.isfinite(v) else np.inf)
    return sorted(res, key=score)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--meth", choices=["KER", "STD-T"], required=True)
    ap.add_argument("--solver", choices=["SCS", "Clarabel"], required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    p, n = a.p, a.n
    rg = np.random.default_rng(100 + p)
    E = exps(p, 4)
    q = {e: float(v) for e, v in zip(E, rg.standard_normal(len(E)))}
    obj, nrm = (q, theta(p, n, 1.0)) if a.meth == "KER" else (pmul(q, taylor_w2(p, n - 2, 1.0)), const(p))
    t0 = time.perf_counter()
    S = build(p, n, obj, nrm, ball_g(p), "mono")
    tb = time.perf_counter() - t0
    r = solve_scs(S) if a.solver == "SCS" else solve_clarabel(S)
    out = dict(p=p, n=n, meth=a.meth, solver=a.solver, N=S["N"], nmom=S["m"], rows=S["rows"], nnzA=int(S["A"].nnz),
               build_time=tb, solve_time=r["t"], status=r["status"], ok=bool(r["ok"]), iters=int(r["iters"]),
               pobj=r["pobj"], dobj=float(r["dobj"]), gap=float(r["gap"]), dres=float(r["dres"]),
               pcone=float(r["pcone"]), dcone=float(r["dcone"]), normres=float(r["normres"]),
               maxrss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    print(json.dumps({k: v for k, v in out.items()}), flush=True)
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(out, open(os.path.join(a.outdir, a.tag + ".json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
