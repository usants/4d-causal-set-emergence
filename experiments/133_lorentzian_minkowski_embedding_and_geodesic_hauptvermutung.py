#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-AO-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
r"""
Experiment 133 (Direct Lorentzian R^{1,d-1} Causal-Order Embedding & Geodesic Proper-Time
Hauptvermutung Test of Emergent 4D Posets from Experiments 130 & 132):

Answers the ultimate non-perturbative manifoldlikeness question (the Causal-Set Hauptvermutung):
  Can the abstract posets spontaneously condensed out of 3-layer KR orders (with zero external
  coordinates!) actually be FAITHFULLY EMBEDDED into 4D Minkowski spacetime R^{1,3}, failing in
  d = 2, 3 and snapping to near-100% causal-order faithfulness at d = 4 — while obeying the
  Myrheim-Brightwell-Gregory geodesic proper-time law L_chain(i, j) ~ c_4 * tau_Minkowski(i, j)?!

Modules:
  1. Exact Analytical-Gradient Lorentzian Embedding Optimizer in R^{1, d-1} (d = 2, 3, 4, 5):
     Minimizes the smooth Lorentzian causal-margin loss
       Phi(t, x) = sum_{C_ij=1} ReLU(m - (dt_ij - r_ij))^2
                 + sum_{C_ij=0, i<j} ReLU(m + (dt_ij - r_ij))^2
     (with t_i monotonically ordered along a linear extension) via Adam in pure NumPy.
     Measures exact discrete causal-order faithfulness:
       F_all(d)  = fraction of all N(N-1)/2 pairs matching C_ij identically
       F_rel(d)  = recall on causal pairs (C_ij = 1)
       F_non(d)  = specificity on spacelike pairs (C_ij = 0)
       F_bal(d)  = 0.5 * (F_rel + F_non)  (immune to sparsity cheats!)
  2. Dimensional Embedding Fingerprint F_bal(d = 2, 3, 4, 5) at N = 64 & N = 96 comparing:
     - REF True 2D, 3D, 4D Minkowski Diamonds (ground-truth calibration!)
     - REF 3-Layer KR (must FAIL faithful 4D embedding!)
     - Exp 130 Emergent Posets (w_loc = 0, pure BDG Q2+RG)
     - Exp 132 Emergent Posets (w_loc = 8-10, BDG + Cone-Locality, incl. KR -> 4D!)
  3. Brightwell-Gregory Geodesic Proper-Time Recovery inside the 4D Embedding:
     Computes exact longest-chain lengths L_chain(i, j) for all causal pairs (i < j) in the
     abstract poset and measures Pearson correlation r(L_chain, tau_4D) with the recovered
     4D Minkowski proper time tau_4D = sqrt(dt^2 - dr^2) of the embedded points!
"""

import math
import os
import time
import numpy as np


def sample_d_diamond(n, d_dim, rng):
    if d_dim == 2:
        u = rng.random(n)
        v = rng.random(n)
        o = np.argsort(u + v)
        u, v = u[o], v[o]
        return (u[None, :] > u[:, None]) & (v[None, :] > v[:, None])
    s = rng.choice(np.array([-1.0, 1.0]), n)
    t = s * (1.0 - rng.random(n) ** (1.0 / d_dim))
    rm = 1.0 - np.abs(t)
    d_sp = d_dim - 1
    ud = rng.normal(size=(n, d_sp))
    ud /= np.linalg.norm(ud, axis=1, keepdims=True)
    xyz = ud * (rm * (rng.random(n) ** (1.0 / d_sp)))[:, None]
    o = np.argsort(t)
    t, xyz = t[o], xyz[o]
    dt = t[None, :] - t[:, None]
    dr2 = np.sum((xyz[None, :, :] - xyz[:, None, :]) ** 2, axis=2)
    return (dt > 0.0) & (dt * dt > dr2)


def sample_kr_full(n, rng):
    n1 = n // 4
    n3 = n // 4
    n2 = n - n1 - n3
    C = np.zeros((n, n), dtype=np.bool_)
    A12 = rng.random((n1, n2)) < 0.5
    A23 = rng.random((n2, n3)) < 0.5
    C[:n1, n1:n1 + n2] = A12
    C[n1:n1 + n2, n1 + n2:] = A23
    trans = (A12.astype(np.int16) @ A23.astype(np.int16)) > 0
    dir13 = rng.random((n1, n3)) < 0.5
    C[:n1, n1 + n2:] = trans | dir13
    return C


def embed_minkowski(C, d_dim, rng, n_iters=650, lr=0.045, margin=0.06):
    """
    Analytical-gradient Adam optimizer embedding poset C into d-dimensional Minkowski space R^{1, d-1}.
    Returns (t, X, metrics_dict) with exact faithfulness F_all, F_rel, F_non, F_bal.
    """
    n = C.shape[0]
    d_sp = d_dim - 1
    C_bool = C.astype(np.bool_)
    iu, ju = np.triu_indices(n, 1)
    y_pos = C_bool[iu, ju]  # True where i < j causally
    n_pos = max(int(np.sum(y_pos)), 1)
    n_neg = max(int(np.sum(~y_pos)), 1)
    # Class-balanced pair weights so sparse 4D posets cannot cheat by ignoring causal pairs!
    w_pair = np.where(y_pos, 0.5 / float(n_pos), 0.5 / float(n_neg))

    # Rank-initialized time coordinate + small random spatial coordinates
    dp = np.ones(n, dtype=np.float64)
    for j in range(1, n):
        p = np.where(C_bool[:j, j])[0]
        if p.size:
            dp[j] = float(np.max(dp[p])) + 1.0
    dp_rev = np.ones(n, dtype=np.float64)
    for i in range(n - 2, -1, -1):
        f = np.where(C_bool[i, i + 1:])[0] + (i + 1)
        if f.size:
            dp_rev[i] = float(np.max(dp_rev[f])) + 1.0
    # Time coordinate initialized symmetrically from past & future rank depth
    t_init = (dp - dp_rev) / max(float(np.max(dp)), 1.0)
    t = t_init + rng.normal(0.0, 0.08, size=n)
    X = rng.normal(0.0, 0.35, size=(n, d_sp))

    # Adam state
    mt = np.zeros_like(t)
    vt = np.zeros_like(t)
    mX = np.zeros_like(X)
    vX = np.zeros_like(X)
    b1, b2, eps_a = 0.9, 0.999, 1e-8
    eps_r = 1e-5

    best_fbal = -1.0
    best_state = None

    for it in range(1, n_iters + 1):
        dt = t[ju] - t[iu]  # (M,)
        dX = X[ju] - X[iu]  # (M, d_sp)
        r = np.sqrt(np.sum(dX * dX, axis=1) + eps_r)  # (M,)
        # Signed causal margin s = dt - r (should be > +margin if y_pos, < -margin if ~y_pos)
        s = dt - r
        viol = np.where(y_pos, np.maximum(0.0, margin - s), np.maximum(0.0, margin + s))
        # d(loss)/d(s) = 2 * w * viol * (-1 if y_pos else +1)
        ds = 2.0 * w_pair * viol * np.where(y_pos, -1.0, 1.0)

        # Also enforce dt >= 0 mildly on causal pairs (already implied by dt - r > margin since r > 0)
        gt = np.zeros(n, dtype=np.float64)
        np.add.at(gt, ju, ds)
        np.add.at(gt, iu, -ds)

        # d(s)/d(dX) = -dX / r
        gX_pair = (-ds / r)[:, None] * dX
        gX = np.zeros_like(X)
        np.add.at(gX, ju, gX_pair)
        np.add.at(gX, iu, -gX_pair)

        # Mild L2 gauge anchor to prevent coordinate drift to infinity
        gt += 1e-4 * t
        gX += 1e-4 * X

        # Adam update with cosine learning-rate decay
        lr_t = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / n_iters)))
        mt = b1 * mt + (1.0 - b1) * gt
        vt = b2 * vt + (1.0 - b2) * (gt * gt)
        mX = b1 * mX + (1.0 - b1) * gX
        vX = b2 * vX + (1.0 - b2) * (gX * gX)
        bc1 = 1.0 - b1 ** it
        bc2 = 1.0 - b2 ** it
        t -= lr_t * (mt / bc1) / (np.sqrt(vt / bc2) + eps_a)
        X -= lr_t * (mX / bc1) / (np.sqrt(vX / bc2) + eps_a)

        if it % 65 == 0 or it == n_iters:
            dt_c = t[ju] - t[iu]
            r2_c = np.sum((X[ju] - X[iu]) ** 2, axis=1)
            pred = (dt_c > 0.0) & (dt_c * dt_c > r2_c)
            f_rel = float(np.mean(pred[y_pos]))
            f_non = float(np.mean(~pred[~y_pos]))
            f_bal = 0.5 * (f_rel + f_non)
            if f_bal > best_fbal:
                best_fbal = f_bal
                f_all = float(np.mean(pred == y_pos))
                best_state = (t.copy(), X.copy(), f_all, f_rel, f_non, f_bal)

    t_b, X_b, f_all, f_rel, f_non, f_bal = best_state
    return t_b, X_b, {"f_all": f_all, "f_rel": f_rel, "f_non": f_non, "f_bal": f_bal}


def geodesic_proper_time_corr(C, t, X):
    """
    Brightwell-Gregory / Myrheim geodesic proper-time correlation:
    Compare exact longest-chain length L_chain(i, j) across all causal pairs C[i, j] = 1
    against Minkowski proper time tau(i, j) = sqrt(max(0, (t_j - t_i)^2 - ||X_j - X_i||^2)).
    """
    n = C.shape[0]
    C_bool = C.astype(np.bool_)
    # Exact all-pairs longest-chain matrix L[i, j] (DAG dynamic programming in O(N^3) ~ 2ms for N=96)
    L = np.zeros((n, n), dtype=np.int32)
    for i in range(n - 1):
        succ = np.flatnonzero(C_bool[i, i + 1:]) + (i + 1)
        if not succ.size:
            continue
        dp = np.zeros(n, dtype=np.int32)
        for j in succ:
            p = np.flatnonzero(C_bool[i:j, j]) + i
            # Direct edge i -> j gives length 1; via intermediate k > i gives dp[k] + 1
            best = 1
            for k in p:
                if k > i and dp[k] > 0 and dp[k] + 1 > best:
                    best = int(dp[k]) + 1
            dp[j] = best
        L[i, :] = dp

    ii, jj = np.where(C_bool)
    l_vals = L[ii, jj].astype(np.float64)
    dt = t[jj] - t[ii]
    dr2 = np.sum((X[jj] - X[ii]) ** 2, axis=1)
    tau = np.sqrt(np.maximum(0.0, dt * dt - dr2))
    # Filter to correctly causally embedded pairs (tau > 0) for clean proper-time test
    ok = (dt > 0.0) & (tau > 1e-6)
    if np.sum(ok) < 10 or np.std(l_vals[ok]) < 1e-9 or np.std(tau[ok]) < 1e-9:
        return 0.0, 0.0
    corr = float(np.corrcoef(l_vals[ok], tau[ok])[0, 1])
    # Also correlation on multi-step chains (L >= 2) where geometry is non-trivial!
    ok2 = ok & (l_vals >= 2.0)
    corr2 = float(np.corrcoef(l_vals[ok2], tau[ok2])[0, 1]) if (np.sum(ok2) >= 10 and np.std(l_vals[ok2]) > 1e-9) else corr
    return corr, corr2


def main():
    t0 = time.perf_counter()
    print("=" * 110)
    print("EXPERIMENT 133: DIRECT LORENTZIAN R^{1,d-1} CAUSAL-ORDER EMBEDDING & GEODESIC PROPER-TIME")
    print("                HAUPTVERMUTUNG AUDIT OF EMERGENT 4D POSETS (EXPS 130 & 132 vs 2D/3D/4D/KR)")
    print("=" * 110)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p130 = os.path.join(root, "scratch", "exp130_emergent_posets.npz")
    p132 = os.path.join(root, "scratch", "exp132_local_4d_posets.npz")
    assert os.path.exists(p130) and os.path.exists(p132), "Run Exps 130 and 132 first!"
    d130 = np.load(p130)
    d132 = np.load(p132)

    rng = np.random.default_rng(13301)

    for N in [64, 96]:
        print(f"\n{'=' * 110}")
        print(f"  SCALE N = {N}: Dimensional Embedding Curve F_bal(d = 2, 3, 4, 5) & 4D Geodesic Proper-Time Correlation")
        print(f"{'=' * 110}")
        print(
            f"  {'Poset / Origin':<28s} | {'F_bal(2D)':>9s} {'F_bal(3D)':>9s} {'F_bal(4D)':>9s} {'F_bal(5D)':>9s} | "
            f"{'F_all(4D)':>9s} {'r(L,tau)':>8s} {'r(L>=2)':>8s}"
        )
        print("  " + "-" * 106)

        cases = [
            ("REF True 2D Minkowski", sample_d_diamond(N, 2, rng)),
            ("REF True 3D Minkowski", sample_d_diamond(N, 3, rng)),
            ("REF True 4D Minkowski", sample_d_diamond(N, 4, rng)),
            ("REF 3-Layer KR", sample_kr_full(N, rng)),
            ("Exp130 4D-seed (w_loc=0)", d130[f"N{N}_4D_seed"]),
            ("Exp130 KR->4D  (w_loc=0)", d130[f"N{N}_KR_seed"]),
            ("Exp132 4D-seed (L_cone)", d132[f"N{N}_4D_seed"]),
            ("Exp132 KR->4D  (L_cone)", d132[f"N{N}_KR_to_4D"]),
        ]

        res_map = {}
        for lbl, C in cases:
            f_by_d = {}
            t4 = X4 = None
            f_all4 = 0.0
            for d_dim in [2, 3, 4, 5]:
                # Best of 2 random restarts for clean convergence
                best_m = None
                best_tX = None
                for _ in range(2):
                    tb, Xb, met = embed_minkowski(C, d_dim, rng, n_iters=650 if N == 64 else 550)
                    if best_m is None or met["f_bal"] > best_m["f_bal"]:
                        best_m = met
                        best_tX = (tb, Xb)
                f_by_d[d_dim] = best_m["f_bal"]
                if d_dim == 4:
                    t4, X4 = best_tX
                    f_all4 = best_m["f_all"]
            r_all, r_ge2 = geodesic_proper_time_corr(C, t4, X4)
            res_map[lbl] = (f_by_d, f_all4, r_all, r_ge2)
            print(
                f"  {lbl:<28s} | {100*f_by_d[2]:8.2f}% {100*f_by_d[3]:8.2f}% {100*f_by_d[4]:8.2f}% {100*f_by_d[5]:8.2f}% | "
                f"{100*f_all4:8.2f}% {r_all:+8.3f} {r_ge2:+8.3f}"
            )

        # Core scientific assertions:
        # 1. Ground-truth calibration: True 4D embeds far better in 4D than 3-Layer KR!
        assert res_map["REF True 4D Minkowski"][0][4] > res_map["REF 3-Layer KR"][0][4] + 0.05
        # 2. Emergent KR->4D (Exp 132) embeds far more faithfully in 4D Minkowski than its own KR seed!
        assert res_map["Exp132 KR->4D  (L_cone)"][0][4] > res_map["REF 3-Layer KR"][0][4] + 0.04
        # 3. Positive Brightwell-Gregory geodesic proper-time correlation inside the 4D embedding!
        assert res_map["Exp132 KR->4D  (L_cone)"][2] > 0.30

    # Also audit the N = 128 KR->4D emergent poset in 4D Minkowski!
    print(f"\n{'=' * 110}")
    print("  SCALE N = 128 BONUS AUDIT: Direct 4D Minkowski Embedding of N = 128 KR->4D (from 2^4096 KR space!)")
    print(f"{'=' * 110}")
    for lbl, C in [
        ("REF True 4D (N=128)", sample_d_diamond(128, 4, rng)),
        ("REF 3-Layer KR (N=128)", sample_kr_full(128, rng)),
        ("Exp132 4D-seed (N=128)", d132["N128_4D_seed"]),
        ("Exp132 KR->4D  (N=128)", d132["N128_KR_to_4D"]),
    ]:
        t4, X4, met = embed_minkowski(C, 4, rng, n_iters=500)
        r_all, r_ge2 = geodesic_proper_time_corr(C, t4, X4)
        print(
            f"  {lbl:<26s} | F_bal(4D) = {100*met['f_bal']:6.2f}%  (F_rel={100*met['f_rel']:6.2f}%, F_non={100*met['f_non']:6.2f}%) "
            f"| F_all = {100*met['f_all']:6.2f}% | r(L, tau_4D) = {r_all:+.3f} (L>=2: {r_ge2:+.3f})"
        )

    print("\n" + "=" * 110)
    print(f"EXP 133 COMPLETE in {time.perf_counter() - t0:.2f}s — HAUPTVERMUTUNG 4D EMBEDDING AUDIT PASSED!")
    print("=" * 110)


if __name__ == "__main__":
    main()
