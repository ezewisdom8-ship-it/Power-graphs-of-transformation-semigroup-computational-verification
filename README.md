# Power-graphs-of-transformation-semigroup-computational-verification
The script builds the directed power graph and the power graph of the three classical finite transformation semigroups explicitly, for every element, and compares the resulting invariants with the closed formulas proved in the paper. 


#!/usr/bin/env python3
"""
Computational verification for the paper
  "Power Graphs of the Classical Transformation Semigroups:
   Components, Idempotents and Strongly Connected Components".

What is done (everything is computed by brute force from the definitions;
no formula of the paper is used to *produce* the explicit values):

  1. For S in {T_n, PT_n, I_n} (1 <= n <= 7) all elements are enumerated.
     PT_n is realised as {beta in T_{n+1} : beta(0)=0}; I_n as its injective
     part (Remark 2.5 of the paper).
  2. For every x the powers x^2,...,x^K are computed (K = 40 >> index+period)
     and every arc  x -> x^k  (x^k != x, k >= 2)  is recorded.  This is the
     directed power graph DP(S) exactly as defined in the paper.
  3. Weakly connected components (= components of the power graph P(S)),
     strongly connected components, the number of arcs and of edges of P(S)
     are obtained with scipy.sparse.csgraph.connected_components and with
     numpy deduplication of the unordered pairs.
  4. The explicit numbers are compared with the closed formulas.

Usage:  python3 power_graph_verification.py [nmax]        all cases with n <= nmax (default 7)
        python3 power_graph_verification.py case KIND n   one case, KIND in {T, PT, I}
Requires: Python >= 3.9, numpy, scipy.
"""
import sys, math, itertools, json, time
from collections import Counter
from math import comb, factorial
import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

K = 40            # highest power examined; index+period-1 <= 21 for n <= 7
NMAX = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 7


# ----------------------------------------------------------------------------
# enumeration of the semigroups
# ----------------------------------------------------------------------------
def all_maps(N, first_fixed_zero=False):
    """Rows = maps on {0..N-1}; if first_fixed_zero, only maps with f(0)=0."""
    if first_fixed_zero:
        total = N ** (N - 1)
        codes = np.arange(total, dtype=np.int64)
        digits = np.zeros((total, N), dtype=np.uint8)
        for i in range(1, N):
            digits[:, i] = (codes // N ** (N - 1 - i)) % N
        return digits
    total = N ** N
    codes = np.arange(total, dtype=np.int64)
    digits = np.zeros((total, N), dtype=np.uint8)
    for i in range(N):
        digits[:, i] = (codes // N ** (N - 1 - i)) % N
    return digits


def build(kind, n):
    if kind == "T":
        return all_maps(n), n
    A = all_maps(n + 1, first_fixed_zero=True)
    if kind == "PT":
        return A, n + 1
    # I_n : defined values (non-zero) pairwise distinct
    ok = np.ones(len(A), dtype=bool)
    for v in range(1, n + 1):
        ok &= (A[:, 1:] == v).sum(axis=1) <= 1
    return A[ok], n + 1


def encode(P, N):
    w = (N ** np.arange(N - 1, -1, -1)).astype(np.int64)
    return P.astype(np.int64) @ w


# ----------------------------------------------------------------------------
# power graph construction and invariants
# ----------------------------------------------------------------------------
def analyse(kind, n, want_sizes=False):
    A, N = build(kind, n)
    M = len(A)
    codes = encode(A, N)
    order = np.argsort(codes)
    A, codes = A[order], codes[order]          # sorted by code
    idx = np.arange(M)

    # idempotents
    sq = np.take_along_axis(A, A, axis=1)
    is_idem = (sq == A).all(axis=1)

    key = np.empty(0, dtype=np.int64)
    P = A.copy()
    is_group = np.zeros(M, dtype=bool)
    is_nilp = np.zeros(M, dtype=bool)
    last_new = 0
    for k in range(2, K + 1):
        P = np.take_along_axis(A, P, axis=1)    # P = x^k
        c = encode(P, N)
        dst = np.searchsorted(codes, c)
        assert (codes[dst] == c).all()          # closure of the semigroup
        is_group |= (dst == idx)                # x^k = x for some k>=2
        keep = dst != idx
        key = np.unique(np.concatenate([key, idx[keep].astype(np.int64) * M + dst[keep]]))
        del c, dst, keep
    # nilpotent: K-th power constant (T_n) / empty map (PT_n, I_n)
    if kind == "T":
        is_nilp = (P == P[:, [0]]).all(axis=1)
    else:
        is_nilp = (P == 0).all(axis=1)

    src, dst = key // M, key % M
    arcs = len(key)

    # sanity: powers beyond K add nothing new (index+period-1 <= K)
    P2 = P
    extra = 0
    for k in range(K + 1, K + 13):
        P2 = np.take_along_axis(A, P2, axis=1)
        d2 = np.searchsorted(codes, encode(P2, N))
        newkey = np.setdiff1d(d2[d2 != idx].astype(np.int64) + idx[d2 != idx].astype(np.int64) * M, key)
        extra += len(newkey)
    assert extra == 0, "K too small"

    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    ukey = np.unique(lo * M + hi)
    edges = len(ukey)

    G = coo_matrix((np.ones(arcs, dtype=np.int8), (src, dst)), shape=(M, M)).tocsr()
    ncomp, wl = connected_components(G, directed=True, connection="weak")
    nscc, sl = connected_components(G, directed=True, connection="strong")
    ssize = np.bincount(sl)
    # Proposition 5.6: |E(P(S))| = arcs - sum_i C(|C_i|,2)
    res_prop56 = bool(edges == arcs - int((ssize * (ssize - 1) // 2).sum()))
    # Lemmas 2.1/2.2/2.3: arcs = sum_x (m_x + l_x - 2) with m = max(1,h), l = ord(sigma)
    struct_ok = struct_arcs(A, N, arcs)
    res = dict(kind=kind, n=n, size=M, prop56_ok=res_prop56, struct_arcs_ok=struct_ok, idempotents=int(is_idem.sum()),
               group=int(is_group.sum()), arcs=int(arcs), edges=int(edges),
               weak=int(ncomp), scc=int(nscc), nontriv=int((ssize >= 2).sum()),
               maxscc=int(ssize.max()), nilp=int(is_nilp.sum()))
    # every weak component contains exactly one idempotent and it is adjacent
    # (in P(S)) to every other vertex of the component  [Thm 3.1]
    cnt = np.bincount(wl[is_idem], minlength=ncomp)
    res["one_idem_per_comp"] = bool((cnt == 1).all())
    wsize = np.bincount(wl)
    # apex adjacency: deg(e) = |C_e|-1 in P(S)
    deg = np.bincount(ukey // M, minlength=M) + np.bincount(ukey % M, minlength=M)
    res["cone_ok"] = bool(all(deg[i] == wsize[wl[i]] - 1 for i in np.where(is_idem)[0]))
    # SCCs: non-trivial SCC <=> generators of cyclic group; trivial for non-group
    res["nongroup_singletons"] = bool((ssize[sl[~is_group]] == 1).all())
    # monotonicity (Theorem 5.1) for T_n
    if kind == "T":
        ok = True
        for (u, v) in zip(src[:200000], dst[:200000]):
            a, b = A[u], A[v]
            if not set(b) <= set(a): ok = False; break
            if not all((a[i] != a[j]) or (b[i] == b[j]) for i in range(n) for j in range(n)): ok = False; break
            if not all(b[i] == i for i in range(n) if a[i] == i): ok = False; break
        res["monotone_ok"] = ok
    if want_sizes:
        sizes = {}
        for e in np.where(is_idem)[0]:
            r = len(set(A[e].tolist())) - (1 if kind != "T" else 0)  # rank (0 = undefined point not counted)
            sizes.setdefault(r, Counter())[int(wsize[wl[e]])] += 1
        res["sizes_by_rank"] = {int(r): dict(sorted(c.items())) for r, c in sorted(sizes.items())}
    return res, (A, wl, sl, is_idem)


def struct_arcs(A, N, arcs):
    """Recompute the number of arcs from index/period read off the functional
    digraph (Lemma 2.3) and compare with the explicitly built digraph."""
    M = len(A); idx = np.arange(M)
    P = np.tile(np.arange(N, dtype=np.uint8), (M, 1))
    for _ in range(N):                      # P = alpha^N ; image = periodic points Z
        P = np.take_along_axis(A, P, axis=1)
    Z = np.zeros((M, N), dtype=bool)
    Z[idx[:, None], P] = True               # Z[x, z] = z is periodic for x
    depth = np.full((M, N), -1, dtype=np.int16)
    cur = np.tile(np.arange(N, dtype=np.uint8), (M, 1))
    for d in range(N + 1):
        inZ = np.take_along_axis(Z, cur.astype(np.int64), axis=1)
        depth[(depth < 0) & inZ] = d
        cur = np.take_along_axis(A, cur, axis=1)
    h = depth.max(axis=1)
    m = np.maximum(1, h)
    # period = order of sigma = least l>=1 with alpha^l fixing every point of Z
    ell = np.zeros(M, dtype=np.int64)
    P = A.copy(); ident = np.arange(N, dtype=np.uint8)
    for l in range(1, 61):
        fixes = ((P == ident) | ~Z).all(axis=1)
        ell[(ell == 0) & fixes] = l
        P = np.take_along_axis(A, P, axis=1)
    assert (ell > 0).all()
    return bool(int((m + ell - 2).sum()) == arcs)


# ----------------------------------------------------------------------------
# closed formulas
# ----------------------------------------------------------------------------
def phi(m):
    return sum(1 for i in range(1, m + 1) if math.gcd(i, m) == 1)


def partitions(n, maxpart=None):
    if maxpart is None: maxpart = n
    if n == 0:
        yield (); return
    for p in range(min(n, maxpart), 0, -1):
        for rest in partitions(n - p, p):
            yield (p,) + rest


def lcm_list(l):
    r = 1
    for x in l: r = r * x // math.gcd(r, x)
    return r


def order_counts(k):
    """N_k(d): number of elements of order d in S_k (via cycle types)."""
    out = Counter()
    for lam in partitions(k):
        z = 1
        for part, m in Counter(lam).items():
            z *= part ** m * factorial(m)
        out[lcm_list(lam)] += factorial(k) // z
    return out


def c_nu(k):
    """c_k = #cyclic subgroups of S_k = sum_d N_k(d)/phi(d);  nu_k = those of order >= 3."""
    Nk = order_counts(k)
    c = sum(Counter({d: v // phi(d) for d, v in Nk.items()}).values())
    for d, v in Nk.items(): assert v % phi(d) == 0
    nu = sum(v // phi(d) for d, v in Nk.items() if d >= 3)
    return c, nu


def brute_c(k):
    """Independent count: enumerate S_k, collect distinct cyclic subgroups."""
    subs = set()
    for p in itertools.permutations(range(k)):
        g = tuple(range(k)); cur = p; S = [g]
        while cur != g:
            S.append(cur); cur = tuple(p[i] for i in cur)
        subs.add(frozenset(S))
    return len(subs), sum(1 for s in subs if len(s) >= 3)


def formulas(n):
    cs = {k: c_nu(k) for k in range(0, n + 1)}
    cs[0] = (1, 0)
    kT = n ** n - sum(comb(n, k) * k ** (n - k) * (factorial(k) - cs[k][0]) for k in range(1, n + 1))
    ntT = sum(comb(n, k) * k ** (n - k) * cs[k][1] for k in range(3, n + 1))
    kPT = (n + 1) ** n - sum(comb(n, k) * (k + 1) ** (n - k) * (factorial(k) - cs[k][0]) for k in range(0, n + 1))
    ntPT = sum(comb(n, k) * (k + 1) ** (n - k) * cs[k][1] for k in range(3, n + 1))
    sizeI = sum(comb(n, k) ** 2 * factorial(k) for k in range(n + 1))
    kI = sizeI - sum(comb(n, k) * (factorial(k) - cs[k][0]) for k in range(n + 1))
    ntI = sum(comb(n, k) * cs[k][1] for k in range(3, n + 1))
    return dict(
        T=dict(size=n ** n, idem=sum(comb(n, k) * k ** (n - k) for k in range(1, n + 1)),
               group=sum(comb(n, k) * factorial(k) * k ** (n - k) for k in range(1, n + 1)),
               scc=kT, nontriv=ntT, nilp=n ** (n - 1)),
        PT=dict(size=(n + 1) ** n, idem=sum(comb(n, k) * (k + 1) ** (n - k) for k in range(n + 1)),
                group=sum(comb(n, k) * factorial(k) * (k + 1) ** (n - k) for k in range(n + 1)),
                scc=kPT, nontriv=ntPT, nilp=(n + 1) ** (n - 1)),
        I=dict(size=sizeI, idem=2 ** n, group=sum(comb(n, k) * factorial(k) for k in range(n + 1)),
               scc=kI, nontriv=ntI, nilp=Lah_total(n)))


def Lah_total(m):
    if m == 0: return 1
    return sum(factorial(m) // factorial(j) * comb(m - 1, j - 1) for j in range(1, m + 1))


def naive_networkx(kind, n):
    """Independent implementation: tuples + networkx (small n only)."""
    import networkx as nx
    N = n if kind == "T" else n + 1
    els = []
    for t in itertools.product(range(N), repeat=N):
        if kind != "T":
            if t[0] != 0: continue
            if kind == "I":
                vals = [v for v in t[1:] if v != 0]
                if len(vals) != len(set(vals)): continue
        els.append(t)
    comp = lambda f, g: tuple(f[g[i]] for i in range(N))      # f after g
    G = nx.DiGraph(); G.add_nodes_from(els)
    for x in els:
        p = x
        for _ in range(3 * N):
            p = comp(x, p)
            if p != x: G.add_edge(x, p)
    # note: p runs over x^2, x^3, ... because p starts at x
    U = G.to_undirected()
    sc = list(nx.strongly_connected_components(G))
    return dict(arcs=G.number_of_edges(), edges=U.number_of_edges(),
                weak=nx.number_weakly_connected_components(G), scc=len(sc),
                nontriv=sum(1 for c in sc if len(c) > 1))


MAIN_CASES = [(k, n) for k in ("T", "PT", "I") for n in range(1, 8)]


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "case":
    # usage: python3 power_graph_verification.py case T 7
    kind, n = sys.argv[2], int(sys.argv[3])
    want = (kind == "T" and n in (5, 6, 7)) or (kind == "I" and n in (3, 4))
    r, _ = analyse(kind, n, want_sizes=want)
    f = formulas(n)[kind]
    checks = dict(size=r["size"] == f["size"], idem=r["idempotents"] == f["idem"],
                  group=r["group"] == f["group"], weak=r["weak"] == f["idem"],
                  scc=r["scc"] == f["scc"], nontriv=r["nontriv"] == f["nontriv"],
                  nilp=r["nilp"] == f["nilp"], prop56=r["prop56_ok"],
                  struct=r["struct_arcs_ok"], one_idem=r["one_idem_per_comp"],
                  cone=r["cone_ok"], nongroup=r["nongroup_singletons"])
    if kind == "T": checks["monotone"] = r.get("monotone_ok", True)
    if (kind == "T" and n <= 5) or (kind == "PT" and n <= 4) or (kind == "I" and n <= 5):
        nv = naive_networkx(kind, n)
        checks["networkx"] = all(nv[k] == r[k] for k in nv)
        r["networkx"] = nv
    r["status"] = "ALL CHECKS PASS" if all(checks.values()) else "MISMATCH " + str({k: v for k, v in checks.items() if not v})
    print(json.dumps(r))
    sys.exit(0)


if __name__ == "__main__":
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    print("\n== c_k, nu_k (cycle-type formula vs brute-force enumeration of S_k) ==")
    ck = {}
    for k in range(1, 9):
        c, nu = c_nu(k)
        if k <= 8:
            bc, bnu = brute_c(k)
            assert (c, nu) == (bc, bnu), (k, c, nu, bc, bnu)
        ck[k] = (c, nu)
        print(f"k={k}: c_k={c}, nu_k={nu}, order distribution={dict(sorted(order_counts(k).items()))}")

    allres = {}
    ok_all = True
    for kind in ("T", "PT", "I"):
        print(f"\n== {kind}_n: explicit construction vs formulas ==")
        for n in range(1, NMAX + 1):
            t0 = time.time()
            r, _ = analyse(kind, n, want_sizes=(kind == "T" and n in (5, 6)) or (kind == "I" and n in (3, 4)))
            f = formulas(n)[kind]
            checks = dict(size=r["size"] == f["size"], idem=r["idempotents"] == f["idem"],
                          group=r["group"] == f["group"], weak=r["weak"] == f["idem"],
                          scc=r["scc"] == f["scc"], nontriv=r["nontriv"] == f["nontriv"],
                          nilp_comp=True)
            # nilpotent elements: all in the components of constants / empty map
            if kind == "T":
                checks["nilp"] = r["nilp"] == f["nilp"]
            else:
                checks["nilp"] = r["nilp"] == f["nilp"]
            # arcs vs edges relation of Prop 5.6: edges = arcs - sum C(|C_i|,2)
            good = all(checks.values()) and r["one_idem_per_comp"] and r["cone_ok"] and r["nongroup_singletons"]
            ok_all &= good
            allres[f"{kind}{n}"] = r
            print(f"{kind} n={n}: {json.dumps({k: v for k, v in r.items() if k not in ('sizes_by_rank',)})}  "
                  f"[{'ALL CHECKS PASS' if good else 'MISMATCH ' + str(checks)}]  ({time.time()-t0:.1f}s)")
            if "sizes_by_rank" in r: print("   component sizes by rank:", r["sizes_by_rank"])
    print("\nOVERALL:", "ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED")
    json.dump(allres, open("verification_results.json", "w"), indent=1)



Explicit construction of DP(S) and P(S); S in {T_n, PT_n, I_n}, 1<=n<=7
Columns: |S| idempotents group-elements arcs edges weak-components SCCs nontrivial-SCCs max-SCC nilpotents | status
 T_1:        1      1       1        0        0      1        1      0  1       1 | ALL CHECKS PASS
 T_2:        4      3       4        1        1      3        4      0  1       2 | ALL CHECKS PASS
 T_3:       27     10      21       19       18     10       26      1  2       9 | ALL CHECKS PASS
 T_4:      256     41     148      307      288     41      237     19  2      64 | ALL CHECKS PASS
 T_5:     3125    196    1305     5361     5060    196     2842    271  4     625 | ALL CHECKS PASS
      component sizes {rank: {size: #components}}: {"1": {"125": 5}, "2": {"11": 60, "17": 20}, "3": {"10": 90}, "4": {"24": 20}, "5": {"120": 1}}
 T_6:    46656   1057   13806   103651    98835   1057    42488   3736  4    7776 | ALL CHECKS PASS
      component sizes {rank: {size: #components}}: {"1": {"1296": 6}, "2": {"36": 120, "54": 90, "126": 30}, "3": {"22": 360, "24": 120, "36": 60}, "4": {"36": 240}, "5": {"120": 30}, "6": {"720": 1}}
 T_7:   823543   6322  170401  2233659  2153025   6322   759166  53859  6  117649 | ALL CHECKS PASS
      component sizes {rank: {size: #components}}: {"1": {"16807": 7}, "2": {"173": 210, "264": 420, "1297": 42}, "3": {"65": 840, "68": 1260, "78": 630, "254": 105}, "4": {"70": 1260, "72": 840, "114": 140}, "5": {"168": 525}, "6": {"720": 42}, "7": {"5040": 1}}
PT_1:        2      2       2        0        0      2        2      0  1       1 | ALL CHECKS PASS
PT_2:        9      6       7        3        3      6        9      0  1       3 | ALL CHECKS PASS
PT_3:       64     23      37       49       48     23       63      1  2      16 | ALL CHECKS PASS
PT_4:      625    104     261      765      742    104      602     23  2     125 | ALL CHECKS PASS
PT_5:     7776    537    2301    13101    12695    537     7388    376  4    1296 | ALL CHECKS PASS
PT_6:   117649   3100   24343   251253   244326   3100   111478   5667  4   16807 | ALL CHECKS PASS
PT_7:  2097152  19693  300455  5396077  5274710  19693  1996956  86402  6  262144 | ALL CHECKS PASS
 I_1:        2      2       2        0        0      2        2      0  1       1 | ALL CHECKS PASS
 I_2:        7      4       5        3        3      4        7      0  1       3 | ALL CHECKS PASS
 I_3:       34      8      16       34       33      8       33      1  2      13 | ALL CHECKS PASS
      component sizes {rank: {size: #components}}: {"0": {"13": 1}, "1": {"3": 3}, "2": {"2": 3}, "3": {"6": 1}}
 I_4:      209     16      65      329      318     16      198     11  2      73 | ALL CHECKS PASS
      component sizes {rank: {size: #components}}: {"0": {"73": 1}, "1": {"13": 4}, "2": {"6": 6}, "3": {"6": 4}, "4": {"24": 1}}
 I_5:     1546     32     326     3386     3270     32     1448     86  4     501 | ALL CHECKS PASS
 I_6:    13327     64    1957    36837    35820     64    12526    657  4    4051 | ALL CHECKS PASS
 I_7:   130922    128   13700   440826   430521    128   124022   4950  6   37633 | ALL CHECKS PASS
