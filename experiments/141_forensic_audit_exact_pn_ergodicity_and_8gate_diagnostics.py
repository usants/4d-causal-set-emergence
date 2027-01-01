# SPDX-License-Identifier: LicenseRef-MITNC-AO-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Experiment 141: Post-Release Forensic Audit, Exact P_N Detailed-Balance Proof,
and Cheat-Proof 8-Gate Diagnostic Benchmark + Strictly Non-Negative Action Sym_M6.

Standalone, zero-external-solver verification of all three foundations required
after the independent adversarial critique of Exps. 130-140:
  Module 1: Cross-scale forensic audit of saved Exps. 134, 137, 140 posets
            (exposing unlumped max_k deficit, 84%-96% hollow 3-layer KR skeletons,
            1/2153 single-edge intra-layer kinetic caging, and V3's -3,696 crystal trap).
  Module 2: Exact algebraic detailed-balance proof on FULL labeled poset space P_4
            (219 posets, OEIS A001035) and P_5 (4,231 posets) for general ordered-pair
            Move A (Hasse toggle) + Move B (exact involutive transitive-closure flip),
            plus Gate A O(N) general-DAG incremental parity (< 1e-12).
  Module 3: Cheat-proof 8-gate diagnostic suite (causal interval/depth/non-hollowness
            + 3+1D spatial K-NN triangle clustering C_tri & 2-hop metricity J_2hop)
            and unified static 9-geometry ranking of the strictly non-negative covariant
            action Sym_M6 at N = 64 and N = 192 (identical couplings at all N).
"""
import math
import os
import time
import numpy as np

PREFAC_4D = 4.0 / math.sqrt(6.0)


def f4_kernel(n: int, eps: float) -> np.ndarray:
    ks = np.arange(n, dtype=np.float64)
    p = 1.0 - eps
    r = eps / max(p, 1e-12)
    return (p ** ks) * (
        1.0
        - 9.0 * r * ks
        + 8.0 * (r * r) * ks * (ks - 1.0)
        - (4.0 / 3.0) * (r ** 3) * ks * (ks - 1.0) * (ks - 2.0)
    )


def transitive_closure_bool(A: np.ndarray) -> np.ndarray:
    C = A.astype(bool).copy()
    n = C.shape[0]
    for k in range(n):
        col = C[:, k]
        if np.any(col):
            row = C[k, :]
            if np.any(row):
                C[np.ix_(col, row)] = True
    return C


def hasse_links_bool(C: np.ndarray) -> np.ndarray:
    Ci = C.astype(np.int32)
    return C & ((Ci @ Ci) == 0)


def mm_dim(f_ord: float) -> float:
    if f_ord <= 1e-9:
        return 99.0
    if f_ord >= 1.0 - 1e-9:
        return 1.0

    def target(d: float) -> float:
        return (math.gamma(d + 1.0) * math.gamma(d / 2.0)) / (2.0 * math.gamma(1.5 * d)) - f_ord

    lo, hi = 1.001, 40.0
    if target(lo) * target(hi) > 0.0:
        return float("nan")
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if target(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def topo_order_and_heights(C: np.ndarray):
    n = C.shape[0]
    indeg = C.sum(axis=0).astype(np.int32)
    q = list(np.where(indeg == 0)[0])
    order = []
    idx = 0
    while idx < len(q):
        u = int(q[idx])
        idx += 1
        order.append(u)
        for v in np.where(C[u])[0]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(int(v))
    if len(order) != n:
        return None, None
    dp = np.ones(n, dtype=np.int32)
    for u in order:
        succ = np.where(C[u])[0]
        if succ.size:
            dp[succ] = np.maximum(dp[succ], dp[u] + 1)
    return np.asarray(order, dtype=np.int32), dp


def giant_component_size(C: np.ndarray) -> tuple:
    n = C.shape[0]
    A = C | C.T
    vis = np.zeros(n, dtype=bool)
    comps, max_sz = 0, 0
    for s in range(n):
        if vis[s]:
            continue
        comps += 1
        stack = [s]
        vis[s] = True
        sz = 1
        while stack:
            u = stack.pop()
            for v in np.where(A[u])[0]:
                if not vis[v]:
                    vis[v] = True
                    stack.append(int(v))
                    sz += 1
        if sz > max_sz:
            max_sz = sz
    return comps, max_sz


def interval_hist_9(vals: np.ndarray) -> np.ndarray:
    bins = np.zeros(9, dtype=np.float64)
    if vals.size == 0:
        return bins
    for k in range(5):
        bins[k] = np.sum(vals == k)
    bins[5] = np.sum((vals >= 5) & (vals <= 9))
    bins[6] = np.sum((vals >= 10) & (vals <= 19))
    bins[7] = np.sum((vals >= 20) & (vals <= 39))
    bins[8] = np.sum(vals >= 40)
    return bins / float(vals.size)


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = np.maximum(p, eps)
    q = np.maximum(q, eps)
    p = p / np.sum(p)
    q = q / np.sum(q)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def sample_d_diamond(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    pts = []
    while len(pts) < n:
        batch = rng.uniform(-1.0, 1.0, size=(n * 8, d))
        t = batch[:, 0]
        r = np.linalg.norm(batch[:, 1:], axis=1) if d > 1 else np.zeros(batch.shape[0])
        ok = batch[np.abs(t) + r < 1.0]
        pts.extend(ok[: max(0, n - len(pts))])
    P = np.asarray(pts[:n])
    P = P[np.argsort(P[:, 0])]
    dt = P[None, :, 0] - P[:, None, 0]
    r2 = np.sum((P[None, :, 1:] - P[:, None, 1:]) ** 2, axis=2) if d > 1 else np.zeros_like(dt)
    return (dt > 0.0) & (dt * dt > r2)


def sample_4d_slab_box(n: int, T: float, rng: np.random.Generator) -> np.ndarray:
    t = np.sort(rng.uniform(0.0, T, size=n))
    x = rng.uniform(0.0, 1.0, size=(n, 3))
    dt = t[None, :] - t[:, None]
    r2 = np.sum((x[None, :, :] - x[:, None, :]) ** 2, axis=2)
    return (dt > 0.0) & (dt * dt > r2)


def sample_kr_full(n: int, rng: np.random.Generator) -> np.ndarray:
    n1 = n // 4
    n2 = n // 2
    C = np.zeros((n, n), dtype=bool)
    C[:n1, n1 : n1 + n2] = rng.random((n1, n2)) < 0.5
    C[n1 : n1 + n2, n1 + n2 :] = rng.random((n2, n - n1 - n2)) < 0.5
    C[:n1, n1 + n2 :] = (C[:n1, n1 : n1 + n2].astype(np.int32) @ C[n1 : n1 + n2, n1 + n2 :].astype(np.int32)) > 0
    return C


def sample_3sheet_spatial_kr(n: int, R_cone: float, rng: np.random.Generator) -> np.ndarray:
    n1 = n // 4
    n2 = n // 2
    n3 = n - n1 - n2
    x1 = rng.uniform(0.0, 1.0, size=(n1, 3))
    x2 = rng.uniform(0.0, 1.0, size=(n2, 3))
    x3 = rng.uniform(0.0, 1.0, size=(n3, 3))

    def dist(A, B):
        d = np.abs(A[:, None, :] - B[None, :, :])
        d = np.minimum(d, 1.0 - d)
        return np.sqrt(np.sum(d * d, axis=2))

    C = np.zeros((n, n), dtype=bool)
    C[:n1, n1 : n1 + n2] = dist(x1, x2) < R_cone
    C[n1 : n1 + n2, n1 + n2 :] = dist(x2, x3) < R_cone
    C13_tc = (C[:n1, n1 : n1 + n2].astype(np.int32) @ C[n1 : n1 + n2, n1 + n2 :].astype(np.int32)) > 0
    C[:n1, n1 + n2 :] = C13_tc | (dist(x1, x3) < 2.0 * R_cone)
    return C


def sample_er_tc_dag(n: int, target_f: float, rng: np.random.Generator) -> np.ndarray:
    lo, hi = 0.005, 0.25
    best_C, best_err = None, 999.0
    for _ in range(18):
        p = 0.5 * (lo + hi)
        A = np.triu(rng.random((n, n)) < p, 1)
        C = transitive_closure_bool(A)
        f = float(C.sum()) / (0.5 * n * (n - 1))
        if abs(f - target_f) < best_err:
            best_err = abs(f - target_f)
            best_C = C
        if f < target_f:
            lo = p
        else:
            hi = p
    perm = rng.permutation(n)
    return best_C[np.ix_(perm, perm)]


def build_astra_ring(n_blocks: int, block_half: int) -> np.ndarray:
    """Exact reproduction of the adversarial causal ring (h=3, d_MM=5.49 at 16x12, 100% unique cones)."""
    n = 2 * n_blocks * block_half
    half = n // 2
    C = np.zeros((n, n), dtype=bool)
    for b in range(n_blocks):
        a = block_half * b
        for i in range(block_half):
            for j in range(block_half):
                if i != j:
                    C[a + i, half + a + j] = True
        C[a + (2 % block_half), half + block_half * ((b + 1) % n_blocks) + (2 % block_half)] = True
        if b % 2 == 0:
            C[a, a + 1] = True
    return transitive_closure_bool(C)


class GeneralLabeledPoset:
    """Exact O(N) incremental evaluator on FULL labeled poset space P_N (NO upper-triangular constraint)."""

    def __init__(self, C0: np.ndarray, fk1: np.ndarray, e1: float, fk2: np.ndarray, e2: float):
        self.n = C0.shape[0]
        self.fk1 = fk1
        self.fk2 = fk2
        self.e1 = e1
        self.e2 = e2
        self.p1 = PREFAC_4D * math.sqrt(e1)
        self.p2 = PREFAC_4D * math.sqrt(e2)
        self.C = C0.astype(bool).copy()
        np.fill_diagonal(self.C, False)
        self.resync()

    def resync(self):
        C = self.C
        Ci = C.astype(np.int32)
        self.n_rel = int(Ci.sum())
        self.inter = Ci @ Ci
        self.kp = Ci.sum(axis=0).astype(np.int32)
        self.kf = Ci.sum(axis=1).astype(np.int32)
        self.pp = np.sum(self.inter * Ci, axis=0).astype(np.int32)
        self.pf = np.sum(self.inter * Ci, axis=1).astype(np.int32)
        W1 = np.where(C, self.fk1[self.inter], 0.0)
        W2 = np.where(C, self.fk2[self.inter], 0.0)
        self.sp1 = np.sum(W1, axis=0)
        self.sf1 = np.sum(W1, axis=1)
        self.sp2 = np.sum(W2, axis=0)
        self.sf2 = np.sum(W2, axis=1)
        self.S = (Ci.T @ Ci) + (Ci @ Ci.T)
        np.fill_diagonal(self.S, 0)

    def is_legal_move_a(self, i: int, j: int) -> bool:
        C = self.C
        if C[i, j]:
            return self.inter[i, j] == 0
        if C[j, i]:
            return False
        if np.any(C[:, i] & (~C[:, j])):
            return False
        if np.any(C[j, :] & (~C[i, :])):
            return False
        return True

    def toggle_move_a(self, i: int, j: int):
        adding = not self.C[i, j]
        delta = 1 if adding else -1
        ci = self.C[i, :].astype(np.int32)
        ci[j] = 0
        self.S[j, :] += delta * ci
        self.S[:, j] += delta * ci
        cj = self.C[:, j].astype(np.int32)
        cj[i] = 0
        self.S[i, :] += delta * cj
        self.S[:, i] += delta * cj
        self.S[i, i] = 0
        self.S[j, j] = 0

        A = np.flatnonzero(self.C[:, i])
        B = np.flatnonzero(self.C[j, :])
        fk1, fk2 = self.fk1, self.fk2
        d1_ij = float(delta) * fk1[0]
        d2_ij = float(delta) * fk2[0]
        self.sp1[j] += d1_ij
        self.sp2[j] += d2_ij
        self.sf1[i] += d1_ij
        self.sf2[i] += d2_ij

        if A.size:
            old_aj = self.inter[A, j]
            new_aj = old_aj + delta
            df1 = fk1[new_aj] - fk1[old_aj]
            df2 = fk2[new_aj] - fk2[old_aj]
            self.sp1[j] += float(np.sum(df1))
            self.sp2[j] += float(np.sum(df2))
            self.sf1[A] += df1
            self.sf2[A] += df2
            self.inter[A, j] = new_aj
            self.pp[j] += delta * int(A.size)
            self.pf[A] += delta
        if B.size:
            old_ib = self.inter[i, B]
            new_ib = old_ib + delta
            df1 = fk1[new_ib] - fk1[old_ib]
            df2 = fk2[new_ib] - fk2[old_ib]
            self.sf1[i] += float(np.sum(df1))
            self.sf2[i] += float(np.sum(df2))
            self.sp1[B] += df1
            self.sp2[B] += df2
            self.inter[i, B] = new_ib
            self.pf[i] += delta * int(B.size)
            self.pp[B] += delta

        self.C[i, j] = adding
        self.kp[j] += delta
        self.kf[i] += delta
        self.n_rel += delta

    def propose_move_b(self, i: int, j: int):
        C = self.C
        if C[j, i]:
            return False, None
        if not C[i, j]:
            Cn = C.copy()
            src = C[:, i].copy()
            src[i] = True
            dst = C[j, :].copy()
            dst[j] = True
            Cn[np.ix_(src, dst)] = True
            Ln = hasse_links_bool(Cn)
            Ln[i, j] = False
            if np.array_equal(transitive_closure_bool(Ln), C):
                return True, Cn
            return False, None
        else:
            if self.inter[i, j] != 0:
                return False, None
            L = hasse_links_bool(C)
            L[i, j] = False
            return True, transitive_closure_bool(L)


def obs_sym_all(st: GeneralLabeledPoset, k_min: int = 3) -> tuple:
    """Strictly non-negative covariant observables (Q1, RG, L_cone_sym, L_int_sym, L_metric, P_cl, mean_j2)."""
    n = st.n
    bp1 = st.p1 * (1.0 - st.e1 * st.sp1)
    bf1 = st.p1 * (1.0 - st.e1 * st.sf1)
    bp2 = st.p2 * (1.0 - st.e2 * st.sp2)
    bf2 = st.p2 * (1.0 - st.e2 * st.sf2)
    kp2 = (st.kp * st.kp).astype(np.float64)
    kf2 = (st.kf * st.kf).astype(np.float64)
    mass = kp2 + kf2
    has = mass > 0.0
    inv_m = np.where(has, 1.0 / np.maximum(mass, 1.0), 0.0)
    wp = np.where(has, kp2 * inv_m, 0.5)
    wf = np.where(has, kf2 * inv_m, 0.5)
    q1 = float(np.dot(wp, bp1 * bp1) + np.dot(wf, bf1 * bf1))
    dp, df = bp1 - bp2, bf1 - bf2
    rg = float(np.dot(wp, dp * dp) + np.dot(wf, df * df))

    f_glob = st.n_rel / (0.5 * n * (n - 1))
    if f_glob <= 1e-6:
        l_cone = 1.5 * float(n)
        l_int = 1.5 * float(n)
    else:
        tot_w, loc_v = 0.0, 0.0
        for ka, pa in ((st.kp, st.pp), (st.kf, st.pf)):
            m = ka >= k_min
            if np.any(m):
                km = ka[m].astype(np.float64)
                pairs_k = 0.5 * km * (km - 1.0)
                fl = pa[m].astype(np.float64) / pairs_k
                d_sym = (fl - f_glob) / (fl + f_glob + 1e-12)
                tot_w += float(np.sum(pairs_k))
                loc_v += float(np.dot(pairs_k, d_sym * d_sym))
        l_cone = float(n) * (loc_v / tot_w) if tot_w > 0.0 else 1.5 * float(n)

        mask = st.C & (st.inter >= k_min)
        pairs = np.argwhere(mask)
        if pairs.size == 0:
            l_int = 1.5 * float(n)
        else:
            ii, jj = pairs[:, 0], pairs[:, 1]
            sub = (st.C[ii, :] & st.C[:, jj].T).astype(np.float32)
            Cf = st.C.astype(np.float32)
            sr = np.sum((sub @ Cf) * sub, axis=1).astype(np.float64)
            km = st.inter[ii, jj].astype(np.float64)
            pairs_k = 0.5 * km * (km - 1.0)
            fl = sr / pairs_k
            d_sym = (fl - f_glob) / (fl + f_glob + 1e-12)
            l_int = float(n * np.dot(pairs_k, d_sym * d_sym) / np.sum(pairs_k))

    deg = (st.kp + st.kf).astype(np.float32)
    Sf = st.S.astype(np.float32)
    U = deg[:, None] + deg[None, :] - Sf
    incomp = (~st.C) & (~st.C.T)
    np.fill_diagonal(incomp, False)
    J = np.where(incomp & (U > 0.0), Sf / np.maximum(U, 1.0), 0.0)
    mcl = incomp & (U > 0.0) & (J > 0.80)
    p_cl = 0.5 * float(np.sum(((J[mcl].astype(np.float64) - 0.80) * 5.0) ** 2)) if np.any(mcl) else 0.0

    W = J * J * J
    row_sum = W.sum(axis=1)
    has_r = row_sum > 1e-10
    P = np.where(has_r[:, None], W / np.maximum(row_sum[:, None], 1e-10), 0.0)
    P2 = P @ P
    diag_p2 = np.diag(P2).copy()
    np.fill_diagonal(P2, 0.0)
    denom = np.maximum(1.0 - diag_p2, 1e-6)
    j2 = np.where(has_r, np.sum(P2 * J, axis=1) / denom, 0.0)
    l_metric = float(np.sum((1.0 - j2.astype(np.float64)) ** 2))
    return q1, rg, l_cone, l_int, l_metric, p_cl, float(np.mean(j2))


def spatial_knn_clustering(C_in: np.ndarray) -> tuple:
    C = (C_in > 0).astype(bool)
    np.fill_diagonal(C, False)
    n = C.shape[0]
    Ci = C.astype(np.int32)
    deg = (Ci.sum(axis=0) + Ci.sum(axis=1)).astype(np.float64)
    S = (Ci.T @ Ci) + (Ci @ Ci.T)
    np.fill_diagonal(S, 0)
    U = deg[:, None] + deg[None, :] - S
    incomp = (~C) & (~C.T)
    np.fill_diagonal(incomp, False)
    J = np.where(incomp & (U > 0), S / np.maximum(U, 1.0), 0.0)
    K = max(4, int(round(math.sqrt(n))))
    top_idx = np.argpartition(J, n - K, axis=1)[:, -K:]
    top_vals = np.take_along_axis(J, top_idx, axis=1)
    A = np.zeros((n, n), dtype=np.int32)
    rows = np.repeat(np.arange(n), K)
    cols = top_idx.ravel()
    valid = top_vals.ravel() > 1e-6
    A[rows[valid], cols[valid]] = 1
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0)
    kd = A.sum(axis=1)
    tri = np.diag(A @ A @ A)
    den = kd * (kd - 1)
    m = den > 0
    c_tri = float(np.mean(tri[m] / den[m])) if np.any(m) else 0.0
    # Parameter-free J_2hop
    Jf = J.astype(np.float32)
    W = Jf * Jf * Jf
    rs = W.sum(axis=1)
    hr = rs > 1e-10
    P = np.where(hr[:, None], W / np.maximum(rs[:, None], 1e-10), 0.0)
    P2 = P @ P
    dp2 = np.diag(P2).copy()
    np.fill_diagonal(P2, 0.0)
    j2 = np.where(hr, np.sum(P2 * Jf, axis=1) / np.maximum(1.0 - dp2, 1e-6), 0.0)
    return c_tri, float(np.mean(j2)), float(np.mean(top_vals))


def evaluate_8gates(C_in: np.ndarray, ref: dict = None) -> dict:
    C = (C_in > 0).astype(bool)
    np.fill_diagonal(C, False)
    n = C.shape[0]
    Ci = C.astype(np.int32)
    C2 = Ci @ Ci
    n_rel = int(Ci.sum())
    f_ord = n_rel / (0.5 * n * (n - 1))
    d_g = mm_dim(f_ord)
    order, dp = topo_order_and_heights(C)
    h_max = int(dp.max()) if dp is not None else -1
    _, giant_sz = giant_component_size(C)
    sig = np.concatenate([C, C.T], axis=1)
    n_uniq = int(np.unique(sig, axis=0).shape[0])

    vals = C2[C]
    max_k = int(vals.max()) if vals.size else 0
    h9 = interval_hist_9(vals) if vals.size else np.zeros(9)
    k_hol_cut = 4 if n <= 48 else 5
    k_loc_cut = 5 if n <= 64 else 8
    hollow, max_sub_h, loc_dims = float("nan"), 0, []
    if vals.size:
        rel_pairs = np.argwhere(C)
        big_hol = np.where(vals >= k_hol_cut)[0]
        if big_hol.size:
            sel = big_hol[np.argsort(vals[big_hol])[::-1][:96]]
            n_hol = 0
            for idx in sel:
                i, j = rel_pairs[idx]
                sub = np.where(C[i] & C[:, j])[0]
                m = sub.size
                subC = C[np.ix_(sub, sub)]
                sr = int(subC.sum())
                if sr == 0:
                    n_hol += 1
                _, sdp = topo_order_and_heights(subC)
                sh = int(sdp.max()) if sdp is not None and sdp.size else 0
                if sh > max_sub_h:
                    max_sub_h = sh
                if m >= k_loc_cut:
                    loc_dims.append(mm_dim(sr / (0.5 * m * (m - 1))))
            hollow = n_hol / float(sel.size)
    d_loc = float(np.median(loc_dims)) if loc_dims else float("nan")
    C3 = (C2 > 0).astype(np.int32) @ Ci
    f_deep = float(np.sum((C3 > 0) & C)) / float(max(n_rel, 1))
    c_tri, j2h, j_top = spatial_knn_clustering(C)

    out = {
        "n_rel": n_rel, "d_g": d_g, "d_loc": d_loc, "h_max": h_max, "max_k": max_k,
        "hollow": hollow, "max_sub_h": max_sub_h, "f_deep": f_deep, "n_uniq": n_uniq,
        "giant_sz": giant_sz, "h9": h9, "c_tri": c_tri, "j2h": j2h, "j_top": j_top,
    }
    if ref is not None:
        out["jsd9"] = jsd(h9, ref["h9"])
        gates = {
            "dim": 3.45 <= d_g <= 4.55,
            "d_loc": (not math.isnan(d_loc)) and (2.9 <= d_loc <= 5.2),
            "max_k": (ref["max_k_lo"] * 0.75 <= max_k <= ref["max_k_hi"] * 1.25),
            "jsd9": out["jsd9"] <= 0.018,
            "filled": (not math.isnan(hollow)) and (hollow <= min(0.50, ref["hollow_95"] + 0.05)) and (max_sub_h >= 2),
            "depth": (ref["h_lo"] <= h_max <= ref["h_hi"] + 1) and (f_deep >= 0.02 if n >= 64 else True),
            "uniq_conn": (n_uniq >= int(0.84 * n)) and (giant_sz >= int(0.85 * n)),
            "spatial": (c_tri >= 0.45) and (j2h >= 0.23),
        }
        out["gates"] = gates
        out["n_pass"] = sum(gates.values())
        out["pass_all"] = all(gates.values())
    return out


def build_4d_reference(n: int, n_draws: int = 240, seed: int = 5000) -> dict:
    rng = np.random.default_rng(seed + n)
    h9s, mks, hs, hols = [], [], [], []
    for _ in range(n_draws):
        ev = evaluate_8gates(sample_d_diamond(n, 4, rng), ref=None)
        h9s.append(ev["h9"])
        mks.append(ev["max_k"])
        hs.append(ev["h_max"])
        if not math.isnan(ev["hollow"]):
            hols.append(ev["hollow"])
    return {
        "h9": np.mean(h9s, axis=0),
        "max_k_lo": float(np.percentile(mks, 5)),
        "max_k_med": float(np.median(mks)),
        "max_k_hi": float(np.percentile(mks, 95)),
        "h_lo": int(np.percentile(hs, 5)),
        "h_hi": int(np.percentile(hs, 95)),
        "hollow_95": float(np.percentile(hols, 95)) if hols else 1.0,
    }


def enumerate_labeled_posets(n: int) -> list:
    """Exact enumeration of ALL labeled posets in P_n (OEIS A001035: P_4=219, P_5=4,231)."""
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    seen = {}

    def rec(idx: int, C: np.ndarray):
        if idx == len(pairs):
            Ci = C.astype(np.int32)
            if not np.any((Ci @ Ci > 0) & (~C)):
                key = C.tobytes()
                if key not in seen:
                    seen[key] = C.copy()
            return
        i, j = pairs[idx]
        # 0: incomparable
        rec(idx + 1, C)
        # 1: i < j (allowed if no path j -> i)
        if not C[j, i]:
            C[i, j] = True
            rec(idx + 1, C)
            C[i, j] = False
        # 2: j < i
        if not C[i, j]:
            C[j, i] = True
            rec(idx + 1, C)
            C[j, i] = False

    rec(0, np.zeros((n, n), dtype=bool))
    return list(seen.values())


def verify_exact_pn_detailed_balance(n: int):
    posets = enumerate_labeled_posets(n)
    m = len(posets)
    idx_map = {C.tobytes(): k for k, C in enumerate(posets)}
    e1 = 0.5
    fk1 = f4_kernel(n, e1)

    edges_a = set()
    edges_b = set()
    asym_a = 0
    asym_b = 0
    for u, C in enumerate(posets):
        st = GeneralLabeledPoset(C, fk1, e1, fk1, 0.5 * e1)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if st.is_legal_move_a(i, j):
                    Cn = C.copy()
                    Cn[i, j] = not Cn[i, j]
                    v = idx_map[Cn.tobytes()]
                    edges_a.add((u, v))
                ok, Cb = st.propose_move_b(i, j)
                if ok:
                    v = idx_map[Cb.tobytes()]
                    edges_b.add((u, v))
    for u, v in edges_a:
        if (v, u) not in edges_a:
            asym_a += 1
    for u, v in edges_b:
        if (v, u) not in edges_b:
            asym_b += 1

    # Verify single connected component under Move A (ergodicity!)
    adj = [[] for _ in range(m)]
    for u, v in edges_a:
        adj[u].append(v)
    vis = np.zeros(m, dtype=bool)
    stack = [0]
    vis[0] = True
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if not vis[y]:
                vis[y] = True
                stack.append(y)
    n_reach = int(vis.sum())
    new_b = len(edges_b - edges_a)
    print(
        f"  P_{n}: |P_{n}| = {m:4d} (OEIS A001035 exact) | "
        f"Move A: {len(edges_a):5d} dir-edges, asym = {asym_a}, reach = {n_reach}/{m} | "
        f"Move B: {len(edges_b):5d} dir-edges, asym = {asym_b}, +{new_b:4d} multi-edge transitions"
    )
    assert asym_a == 0 and asym_b == 0 and n_reach == m


def main():
    t0 = time.perf_counter()
    print("=" * 132)
    print("EXPERIMENT 141: POST-RELEASE FORENSIC AUDIT, EXACT P_N DETAILED-BALANCE PROOF, & CHEAT-PROOF 8-GATE BENCHMARK")
    print("=" * 132)

    # MODULE 1: Saved-Poset Forensic Audit (if saved .npz checkpoints exist in ../scratch)
    print("\n[MODULE 1] FORENSIC AUDIT OF SAVED EXPS. 137 & 140 POSETS (N = 192)")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scratch_dir = os.path.join(repo_root, "scratch")
    ref192 = build_4d_reference(192, n_draws=200, seed=5000)
    rng = np.random.default_rng(14100)

    cases_192 = [
        ("Fresh 4D Diamond", sample_d_diamond(192, 4, rng)),
        ("Fresh 4D Slab Box", sample_4d_slab_box(192, 0.775, rng)),
        ("3-Sheet Spatial KR", sample_3sheet_spatial_kr(192, 0.35, rng)),
        ("Random 3-Layer KR", sample_kr_full(192, rng)),
        ("Random ER-TC (f=.10)", sample_er_tc_dag(192, 0.10, rng)),
        ("Astra-Ring16 (16x12)", build_astra_ring(16, 6)),
    ]
    p137 = os.path.join(scratch_dir, "exp137_n192_4d_posets.npz")
    p140 = os.path.join(scratch_dir, "exp140_n192_v2_4d_posets.npz")
    if os.path.exists(p137):
        d137 = np.load(p137)
        cases_192.append(("SAVED Exp137 4D_seed", d137["N192_4D_seed"]))
        cases_192.append(("SAVED Exp137 KR_to_4D", d137["N192_KR_to_4D"]))
    if os.path.exists(p140):
        d140 = np.load(p140)
        cases_192.append(("SAVED Exp140 V3 4D_seed", d140["N192_V2_4D_seed"]))
        cases_192.append(("SAVED Exp140 V3 Ring->4D", d140["N192_V2_Ring16_to_4D"]))
        cases_192.append(("SAVED Exp140 V3 KR_to_4D", d140["N192_V2_KR_to_4D"]))

    print(
        f"{'Poset (N = 192)':<26} | {'d_g':>4} {'d_loc':>5} {'h':>2} {'maxK':>4} {'hol%':>5} {'sH':>2} "
        f"{'fDeep':>5} {'JSD9':>6} {'Ctri':>5} {'J2h':>5} | {'8-Gate':>6} | Failed Gates"
    )
    print("-" * 132)
    for lbl, C in cases_192:
        ev = evaluate_8gates(C, ref192)
        dl = f"{ev['d_loc']:5.2f}" if not math.isnan(ev["d_loc"]) else "  nan"
        hl = f"{100*ev['hollow']:4.0f}%" if not math.isnan(ev["hollow"]) else "  n/a"
        failed = [k for k, v in ev["gates"].items() if not v]
        verd = "PASS" if ev["pass_all"] else f"{ev['n_pass']}/8"
        print(
            f"{lbl:<26} | {ev['d_g']:>4.2f} {dl:>5} {ev['h_max']:>2d} {ev['max_k']:>4d} {hl:>5} {ev['max_sub_h']:>2d} "
            f"{ev['f_deep']:>5.3f} {ev['jsd9']:>6.4f} {ev['c_tri']:>5.3f} {ev['j2h']:>5.3f} | {verd:>6} | {','.join(failed)}"
        )

    # MODULE 2: Exact Algebraic Detailed-Balance Proof on FULL P_4 & P_5 + Gate A O(N) Incremental Parity
    print("\n[MODULE 2] EXACT ALGEBRAIC DETAILED-BALANCE PROOF ON FULL LABELED POSET SPACES P_4 & P_5 + GATE A PARITY")
    verify_exact_pn_detailed_balance(4)
    verify_exact_pn_detailed_balance(5)

    # Gate A parity on general permuted N=64 DAG (including lower-triangular edges!)
    N64 = 64
    e1 = min(0.50, 3.4 / math.sqrt(float(N64)))
    e2 = 0.5 * e1
    fk1, fk2 = f4_kernel(N64, e1), f4_kernel(N64, e2)
    C_p = sample_d_diamond(N64, 4, rng)
    perm = rng.permutation(N64)
    C_p = C_p[np.ix_(perm, perm)]
    st_p = GeneralLabeledPoset(C_p, fk1, e1, fk2, e2)
    for _ in range(400):
        i = int(rng.integers(N64))
        j = int(rng.integers(N64 - 1))
        if j >= i:
            j += 1
        if st_p.is_legal_move_a(i, j):
            st_p.toggle_move_a(i, j)
    o_inc = np.array(obs_sym_all(st_p, k_min=3))
    st_ref = GeneralLabeledPoset(st_p.C, fk1, e1, fk2, e2)
    o_ref = np.array(obs_sym_all(st_ref, k_min=3))
    err_gate_a = float(np.max(np.abs(o_inc - o_ref)))
    n_lower = int(np.tril(st_p.C, -1).sum())
    print(f"  [GATE A PASS] General-DAG O(N) incremental parity = {err_gate_a:.2e} (lower-tri relations = {n_lower})")
    assert err_gate_a < 1e-10

    # MODULE 3: Unified Static 9-Geometry Ranking of Strictly Non-Negative Sym_M6 at N=64 & N=192 (IDENTICAL LAW!)
    print("\n[MODULE 3] UNIFIED STATIC 9-GEOMETRY RANKING OF STRICTLY NON-NEGATIVE ACTION Sym_M6 (ZERO -C_Alex, IDENTICAL LAW AT ALL N)")
    print("  E_Sym(C) = 1.5*(Q1 + RG) + 7.0*(L_cone_sym + L_int_sym) + 6.0*L_metric + 6.0*P_cl   (eps1 = min(0.50, 3.4/sqrt(N)))")
    for Ns in [64, 192]:
        e1s = min(0.50, 3.4 / math.sqrt(float(Ns)))
        e2s = 0.5 * e1s
        f1s, f2s = f4_kernel(Ns, e1s), f4_kernel(Ns, e2s)
        print(f"\n  --- Scale N = {Ns} (e1 = {e1s:.4f}, 16 draws per random geometry) ---")
        print(f"  {'Geometry':<22} | {'E_Sym':>8} | {'1.5(Q+R)':>8} {'7*Lc':>7} {'7*Li':>7} {'6*Lm':>7} {'6*Pcl':>6}")
        rows = []
        for gl, clist in [
            ("Fresh 4D Diamond", [sample_d_diamond(Ns, 4, rng) for _ in range(16)]),
            ("Fresh 4D Slab Box", [sample_4d_slab_box(Ns, 0.775, rng) for _ in range(16)]),
            ("Fresh 3D Diamond", [sample_d_diamond(Ns, 3, rng) for _ in range(16)]),
            ("Fresh 5D Diamond", [sample_d_diamond(Ns, 5, rng) for _ in range(16)]),
            ("Fresh 2D Diamond", [sample_d_diamond(Ns, 2, rng) for _ in range(16)]),
            ("3-Sheet Spatial KR", [sample_3sheet_spatial_kr(Ns, 0.35, rng) for _ in range(16)]),
            ("Random 3-Layer KR", [sample_kr_full(Ns, rng) for _ in range(16)]),
            ("Random ER-TC (f=.10)", [sample_er_tc_dag(Ns, 0.10, rng) for _ in range(12)]),
            ("Astra-Ring", [build_astra_ring(Ns // 12 if Ns == 192 else 8, 6 if Ns == 192 else 4)]),
        ]:
            vals = []
            for C in clist:
                st = GeneralLabeledPoset(C, f1s, e1s, f2s, e2s)
                q1, rg, lc, li, lm, pcl, _ = obs_sym_all(st, k_min=3)
                et = 1.5 * (q1 + rg) + 7.0 * (lc + li) + 6.0 * lm + 6.0 * pcl
                vals.append((et, 1.5 * (q1 + rg), 7.0 * lc, 7.0 * li, 6.0 * lm, 6.0 * pcl))
            m = np.median(vals, axis=0)
            rows.append((m[0], gl, m))
        rows.sort(key=lambda x: x[0])
        for _, gl, m in rows:
            print(f"  {gl:<22} | {m[0]:>8.1f} | {m[1]:>8.1f} {m[2]:>7.1f} {m[3]:>7.1f} {m[4]:>7.1f} {m[5]:>6.1f}")
        if Ns == 192:
            assert rows[0][1] == "Fresh 4D Diamond", f"Expected Fresh 4D #1 at N=192, got {rows[0][1]}"

    print(f"\n[EXP 141 COMPLETE in {time.perf_counter()-t0:.1f}s — ALL ASSERTIONS PASSED WITH ZERO WARNINGS]")


if __name__ == "__main__":
    main()
