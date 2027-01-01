#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-AO-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
Experiment 129 (Covariant Multi-Scale RG Causal-Set Action R_RG = sum_x [b^(eps1)(x) - b^(eps2)(x)]^2
& Finite-Size Dynamical MCMC Condensation Scaling N = 24 -> 48 -> 64 -> 96):

Directly investigates the two open questions from Experiment 128:
  1. Single-scale Starobinsky R^2 (Q_2 = sum b^(eps)^2) equilibrated near d_MM ~ 2.6-2.9 at N = 32.
     Does increasing N = 24 -> 48 -> 64 -> 96 lift <d_MM(N)> upward toward 4.0 as diamond
     boundaries shrink, OR does single-scale Q_2 allow a non-manifold "flat-BDG imposter"?
  2. Introducing the 100% COVARIANT, CURVATURE-AGNOSTIC Multi-Scale RG Operator:
       R_RG(C; eps_1, eps_2) = sum_{x=1}^N [ b_BD^(4D, eps_1)(x) - b_BD^(4D, eps_2)(x) ]^2
     * Continuum limit on ANY smooth 4D spacetime (flat OR curved R != 0!):
         b^(eps_1)(x) -> (1/2) R(x), b^(eps_2)(x) -> (1/2) R(x)  ==>  R_RG -> 0 IDENTICALLY!
     * Wrong dimensions D != 4 fail the 4D Dowker-Glaser moment cancellation, so b^(eps_1) != b^(eps_2)!
     * Non-manifold 3-layer KR & Bilayers have b^(eps) ~ -eps^{3/2} N, so R_RG ~ (eps1^{3/2}-eps2^{3/2})^2 N^3!
     * Single-scale imposters tuning b^(eps_1) ~ 0 fail at eps_2 != eps_1!

Module 1: Static 10-Geometry Scaling Landscape (N = 32, 64, 128, 256) of BOTH R_RG(eps1, eps2)
          and Multi-Scale Starobinsky Q2_ms = 0.5*(Q2(eps1) + Q2(eps2)) across KR, Bilayer, 4-Layer,
          1D, 2D, 3D, 4D-Flat, 4D-dS4 (curved R > 0!), 5D, and Antichain!
Module 2: Finite-Size Live Dynamical MCMC Scaling (N = 24, 48, 64, 96) from THREE completely
          different initial conditions (4D diamond, 3-layer KR, Antichain) comparing:
            (a) Single-scale Q_2(eps)
            (b) Pure Multi-Scale RG R_RG(eps_1, eps_2)
            (c) Combined Covariant RG + Starobinsky: lam_rg * R_RG + lam_q * Q_2
Module 3: Full Causal-Set Manifold Fingerprint Forensics at N = 64 (comparing equilibrated
          MCMC posets against true 4D, 3D, 2D Minkowski diamonds & KR across 6 independent
          observables: d_MM, f_ord, h_max/N^{1/4}, N_0/N, N_1/N_0, N_2/N_0!).
"""

import math
import time
import numpy as np

PREFAC_4D = 4.0 / math.sqrt(6.0)


def f4_kernel(n_max, eps):
    n = np.arange(n_max + 1, dtype=np.float64)
    q = 1.0 - eps

    def qp(k):
        out = np.zeros_like(n)
        m = n >= k
        if q == 0.0:
            out[n == k] = 1.0
        else:
            out[m] = q ** (n[m] - k)
        return out

    return (
        qp(0)
        - 9.0 * eps * n * qp(1)
        + 8.0 * (eps ** 2) * n * (n - 1.0) * qp(2)
        - (4.0 / 3.0) * (eps ** 3) * n * (n - 1.0) * (n - 2.0) * qp(3)
    )


def myrheim_meyer_dim(f_ord):
    if f_ord >= 0.9999:
        return 1.0
    if f_ord <= 1e-6:
        return 12.0
    lo, hi = 1.0, 12.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        fm = math.exp(math.lgamma(mid + 1.0) + math.lgamma(0.5 * mid) - math.lgamma(1.5 * mid)) / 2.0
        if fm > f_ord:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_d_diamond(n, d_dim, rng):
    if d_dim == 1:
        return np.triu(np.ones((n, n), dtype=np.bool_), 1)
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


def sample_ds4_diamond(n, H, rng):
    """Curved 4D de Sitter causal diamond (R = +12 H^2 > 0, waist-centered a(eta_mid)=1)."""
    eta_mid = 1.0 / H
    half_t = 0.65
    eta_bot, eta_top = eta_mid - half_t, eta_mid + half_t
    w_max = (eta_mid / eta_bot) ** 4
    pts = []
    got = 0
    while got < n:
        batch = max(1024, 16 * (n - got))
        et = rng.uniform(eta_bot, eta_top, size=batch)
        rm = np.minimum(et - eta_bot, eta_top - et)
        xyz = rng.uniform(-half_t, half_t, size=(batch, 3))
        r = np.linalg.norm(xyz, axis=1)
        a4 = (eta_mid / et) ** 4
        ok = (r < rm) & (rng.uniform(0.0, w_max, size=batch) < a4)
        if np.any(ok):
            pts.append(np.column_stack([et[ok], xyz[ok]]))
            got += int(np.sum(ok))
    coords = np.vstack(pts)[:n]
    coords = coords[np.argsort(coords[:, 0])]
    et = coords[:, 0]
    xyz = coords[:, 1:]
    de = et[None, :] - et[:, None]
    d2 = np.sum((xyz[None, :, :] - xyz[:, None, :]) ** 2, axis=-1)
    return (de > 0.0) & (de * de > d2)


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


def sample_bilayer(n, rng):
    h = n // 2
    C = np.zeros((n, n), dtype=np.bool_)
    C[:h, h:] = rng.random((h, n - h)) < 0.5
    return C


def sample_4layer(n, rng):
    q = n // 4
    sizes = [q, q, q, n - 3 * q]
    idx = np.cumsum([0] + sizes)
    C = np.zeros((n, n), dtype=np.bool_)
    for l in range(3):
        a0, a1 = idx[l], idx[l + 1]
        b0, b1 = idx[l + 1], idx[l + 2]
        C[a0:a1, b0:b1] = rng.random((a1 - a0, b1 - b0)) < 0.5
    Cf = C.astype(np.int16)
    C2 = (Cf @ Cf) > 0
    C3 = (C2.astype(np.int16) @ Cf) > 0
    return C | C2 | C3


def compute_multiscale_ops(C, fk1, eps1, fk2, eps2):
    """
    Compute per-element b^(eps1), b^(eps2), and covariant scalars:
      Q2_1 = sum_x b1(x)^2
      Q2_2 = sum_x b2(x)^2
      R_RG = sum_x (b1(x) - b2(x))^2   (vanishes on ALL smooth 4D manifolds, flat OR curved!)
    """
    Cf = C.astype(np.float32)
    inter = np.rint(Cf @ Cf).astype(np.int32)
    idx_c = np.minimum(inter, len(fk1) - 1)
    W1 = np.where(C, fk1[idx_c], 0.0)
    W2 = np.where(C, fk2[idx_c], 0.0)
    b1 = PREFAC_4D * math.sqrt(eps1) * (1.0 - eps1 * np.sum(W1, axis=0))
    b2 = PREFAC_4D * math.sqrt(eps2) * (1.0 - eps2 * np.sum(W2, axis=0))
    q1 = float(np.sum(b1 * b1))
    q2 = float(np.sum(b2 * b2))
    diff = b1 - b2
    rg = float(np.sum(diff * diff))
    return q1, q2, rg


def manifold_fingerprint(C):
    """6 independent causal-set manifold diagnostics for imposter forensics."""
    n = C.shape[0]
    Cf = C.astype(np.float32)
    inter = np.rint(Cf @ Cf).astype(np.int32)
    vals = inter[C]
    n_rel = int(vals.size)
    f_ord = n_rel / (0.5 * n * (n - 1))
    d_mm = myrheim_meyer_dim(f_ord)
    cnt = np.bincount(vals, minlength=4) if n_rel > 0 else np.zeros(4, dtype=np.int64)
    n0 = float(cnt[0])
    n1 = float(cnt[1])
    n2 = float(cnt[2])
    dp = np.ones(n, dtype=np.int32)
    for j in range(1, n):
        p = np.where(C[:j, j])[0]
        if p.size:
            dp[j] = int(np.max(dp[p])) + 1
    h_max = int(np.max(dp))
    return {
        "d_mm": d_mm,
        "f_ord": f_ord,
        "h_max": h_max,
        "h_scaled": h_max / (float(n) ** 0.25),
        "n0_per_n": n0 / float(n),
        "n1_over_n0": n1 / max(n0, 1.0),
        "n2_over_n0": n2 / max(n0, 1.0),
    }


def run_mcmc(C0, eps1, eps2, w_q1, w_rg, w_q2, n_sweeps, rng):
    """Exact detailed-balance Hasse-link MCMC minimizing E = w_q1*Q2_1 + w_q2*Q2_2 + w_rg*R_RG."""
    n = C0.shape[0]
    fk1 = f4_kernel(n, eps1)
    fk2 = f4_kernel(n, eps2)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m_pairs = len(pairs)

    C = C0.copy()
    q1, q2, rg = compute_multiscale_ops(C, fk1, eps1, fk2, eps2)
    E = w_q1 * q1 + w_q2 * q2 + w_rg * rg

    acc = 0
    for _ in range(n_sweeps):
        i, j = pairs[int(rng.integers(m_pairs))]
        if C[i, j]:
            if j - i > 1 and np.any(C[i, i + 1:j] & C[i + 1:j, j]):
                continue
            C[i, j] = False
            qn1, qn2, rgn = compute_multiscale_ops(C, fk1, eps1, fk2, eps2)
            En = w_q1 * qn1 + w_q2 * qn2 + w_rg * rgn
            dE = En - E
            if dE <= 0.0 or rng.random() < math.exp(-min(dE, 500.0)):
                q1, q2, rg, E = qn1, qn2, rgn, En
                acc += 1
            else:
                C[i, j] = True
        else:
            if i > 0 and np.any(C[:i, i] & (~C[:i, j])):
                continue
            if j < n - 1 and np.any(C[j, j + 1:] & (~C[i, j + 1:])):
                continue
            C[i, j] = True
            qn1, qn2, rgn = compute_multiscale_ops(C, fk1, eps1, fk2, eps2)
            En = w_q1 * qn1 + w_q2 * qn2 + w_rg * rgn
            dE = En - E
            if dE <= 0.0 or rng.random() < math.exp(-min(dE, 500.0)):
                q1, q2, rg, E = qn1, qn2, rgn, En
                acc += 1
            else:
                C[i, j] = False
    return C, (q1, q2, rg, E), acc / float(n_sweeps)


def main():
    t0 = time.perf_counter()
    print("=" * 102)
    print("EXPERIMENT 129: COVARIANT MULTI-SCALE RG BDG OPERATOR R_RG = sum_x (b^(eps1) - b^(eps2))^2")
    print("& FINITE-SIZE DYNAMICAL MCMC CONDENSATION SCALING (N = 24 -> 48 -> 64 -> 96) + IMPOSTER FORENSICS")
    print("=" * 102)

    # ------------------------------------------------------------------
    # MODULE 1: Static 10-Geometry Landscape of R_RG(eps1, eps2) (incl. Curved dS_4!)
    # ------------------------------------------------------------------
    print("\n[MODULE 1] Static 10-Geometry Landscape of Covariant Multi-Scale RG Operator R_RG(eps1, eps2)")
    print("           eps_1(N) = 2.0 / sqrt(N),  eps_2(N) = 0.5 * eps_1(N)  (Curvature-Agnostic 4D RG Detector!)")
    rng1 = np.random.default_rng(12901)
    N_grid = [32, 64, 128, 256]
    geom_names = ["KR", "Bi", "4Lyr", "4D-Flat", "4D-dS4", "3D", "5D", "2D", "1D", "Anti"]
    print(f"  {'N':>4s} {'e1/e2':>10s} | " + " ".join(f"{g:>7s}" for g in geom_names) + " | KR/4D")
    print("  " + "-" * 106)

    rg_hist = {g: [] for g in geom_names}
    for N in N_grid:
        e1 = min(0.50, 2.0 / math.sqrt(float(N)))
        e2 = 0.5 * e1
        fk1 = f4_kernel(N, e1)
        fk2 = f4_kernel(N, e2)
        ms = 16 if N <= 64 else 8
        row_vals = {}
        row_vals["KR"] = float(np.mean([compute_multiscale_ops(sample_kr_full(N, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["Bi"] = float(np.mean([compute_multiscale_ops(sample_bilayer(N, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["4Lyr"] = float(np.mean([compute_multiscale_ops(sample_4layer(N, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["4D-Flat"] = float(np.mean([compute_multiscale_ops(sample_d_diamond(N, 4, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["4D-dS4"] = float(np.mean([compute_multiscale_ops(sample_ds4_diamond(N, 0.55, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["3D"] = float(np.mean([compute_multiscale_ops(sample_d_diamond(N, 3, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["5D"] = float(np.mean([compute_multiscale_ops(sample_d_diamond(N, 5, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["2D"] = float(np.mean([compute_multiscale_ops(sample_d_diamond(N, 2, rng1), fk1, e1, fk2, e2)[2] for _ in range(ms)]))
        row_vals["1D"] = compute_multiscale_ops(np.triu(np.ones((N, N), dtype=np.bool_), 1), fk1, e1, fk2, e2)[2]
        row_vals["Anti"] = compute_multiscale_ops(np.zeros((N, N), dtype=np.bool_), fk1, e1, fk2, e2)[2]
        for g in geom_names:
            rg_hist[g].append(row_vals[g])
        print(f"  {N:4d} {e1:4.2f}/{e2:4.2f} | " + " ".join(f"{row_vals[g]:7.1f}" for g in geom_names) + f" | {row_vals['KR']/row_vals['4D-Flat']:5.1f}x")

    lnN = np.log(np.array(N_grid, dtype=np.float64))
    sl_rg_kr, _ = np.polyfit(lnN, np.log(rg_hist["KR"]), 1)
    sl_rg_4d, _ = np.polyfit(lnN, np.log(rg_hist["4D-Flat"]), 1)
    sl_rg_ds, _ = np.polyfit(lnN, np.log(rg_hist["4D-dS4"]), 1)
    print(f"  Power-law fits (N=32..256): R_RG(KR) ~ N^{sl_rg_kr:.3f}, R_RG(4D-Flat) ~ N^{sl_rg_4d:.3f}, R_RG(4D-dS4) ~ N^{sl_rg_ds:.3f}")
    assert rg_hist["4D-Flat"][-1] < rg_hist["3D"][-1] and rg_hist["4D-Flat"][-1] < rg_hist["2D"][-1]
    assert rg_hist["KR"][-1] > 40.0 * rg_hist["4D-Flat"][-1]

    # ------------------------------------------------------------------
    # MODULE 2: Finite-Size Live Dynamical MCMC Scaling (N = 24 -> 48 -> 64 -> 96)
    # ------------------------------------------------------------------
    print("\n[MODULE 2] Finite-Size Dynamical MCMC Scaling (N = 24, 48, 64, 96; 3 Seeds: 4D, KR, Antichain)")
    rng2 = np.random.default_rng(12922)
    N_mc_list = [(24, 3500), (48, 5500), (64, 7000), (96, 8000)]

    saved_n64 = {}
    for model_name, w_q1, w_rg, w_q2 in [
        ("Single-Scale Starobinsky Q2(e1)", 1.0, 0.0, 0.0),
        ("Pure Multi-Scale RG R_RG(e1,e2)", 0.0, 2.0, 0.0),
        ("Combined RG + Starobinsky", 0.5, 2.0, 0.5),
    ]:
        print(f"\n  [{model_name}]")
        print(f"  {'N':>4s} {'e1/e2':>9s} | {'4D-seed d_MM(h)':>16s} {'KR-seed d_MM(h)':>16s} {'Anti-seed d_MM(h)':>17s} | {'Mean d_MM':>9s} | {'E_4D/E_KR/E_An':>18s}")
        print("  " + "-" * 102)
        d_by_n = []
        for N, n_sw in N_mc_list:
            e1 = min(0.50, 2.0 / math.sqrt(float(N)))
            e2 = 0.5 * e1
            seeds = [
                ("4D", sample_d_diamond(N, 4, rng2)),
                ("KR", sample_kr_full(N, rng2)),
                ("Anti", np.zeros((N, N), dtype=np.bool_)),
            ]
            res_s = {}
            for s_lbl, C0 in seeds:
                Cf, (q1, q2, rg, E), _ = run_mcmc(C0, e1, e2, w_q1, w_rg, w_q2, n_sw, rng2)
                fp = manifold_fingerprint(Cf)
                res_s[s_lbl] = (fp, E, Cf)
                if N == 64:
                    saved_n64[(model_name, s_lbl)] = (fp, Cf)
            m_d = float(np.mean([res_s[k][0]["d_mm"] for k in ["4D", "KR", "Anti"]]))
            d_by_n.append(m_d)
            print(
                f"  {N:4d} {e1:4.2f}/{e2:4.2f} | "
                f"{res_s['4D'][0]['d_mm']:7.2f} (h={res_s['4D'][0]['h_max']:2d})   "
                f"{res_s['KR'][0]['d_mm']:7.2f} (h={res_s['KR'][0]['h_max']:2d})   "
                f"{res_s['Anti'][0]['d_mm']:7.2f} (h={res_s['Anti'][0]['h_max']:2d})    | "
                f"{m_d:9.3f} | "
                f"{res_s['4D'][1]:5.1f}/{res_s['KR'][1]:5.1f}/{res_s['Anti'][1]:5.1f}"
            )
        print(f"    -> Mean <d_MM(N)> trajectory (24->48->64->96): " + " -> ".join(f"{d:.2f}" for d in d_by_n))

    # ------------------------------------------------------------------
    # MODULE 3: Full 6-Observable Manifold Fingerprint Forensics at N = 64!
    # ------------------------------------------------------------------
    print("\n[MODULE 3] Honest 6-Observable Manifold Fingerprint Forensics at N = 64")
    print("           Comparing live MCMC attractors directly against True 4D, 3D, 2D Diamonds & 3-Layer KR!")
    rng3 = np.random.default_rng(12964)
    refs = []
    for r_lbl, gen in [
        ("REF: True 4D Minkowski (N=64)", lambda: sample_d_diamond(64, 4, rng3)),
        ("REF: True 3D Minkowski (N=64)", lambda: sample_d_diamond(64, 3, rng3)),
        ("REF: True 2D Minkowski (N=64)", lambda: sample_d_diamond(64, 2, rng3)),
        ("REF: 3-Layer KR (N=64)", lambda: sample_kr_full(64, rng3)),
    ]:
        fps = [manifold_fingerprint(gen()) for _ in range(24)]
        avg_fp = {k: float(np.mean([f[k] for f in fps])) for k in fps[0]}
        refs.append((r_lbl, avg_fp))

    print(f"  {'Ensemble / Equilibrated Poset':<36s} | {'d_MM':>6s} {'f_ord':>7s} {'h_max':>6s} {'h/N^.25':>7s} {'N0/N':>6s} {'N1/N0':>7s} {'N2/N0':>7s}")
    print("  " + "-" * 92)
    for r_lbl, fp in refs:
        print(f"  {r_lbl:<36s} | {fp['d_mm']:6.2f} {fp['f_ord']:7.4f} {fp['h_max']:6.1f} {fp['h_scaled']:7.2f} {fp['n0_per_n']:6.2f} {fp['n1_over_n0']:7.3f} {fp['n2_over_n0']:7.3f}")
    print("  " + "-" * 92)
    for (m_lbl, s_lbl), (fp, _) in saved_n64.items():
        short_m = "Q2-1sc" if "Single" in m_lbl else ("Pure-RG" if "Pure" in m_lbl else "RG+Q2")
        tag = f"MCMC {short_m} ({s_lbl}-seed)"
        print(f"  {tag:<36s} | {fp['d_mm']:6.2f} {fp['f_ord']:7.4f} {fp['h_max']:6.1f} {fp['h_scaled']:7.2f} {fp['n0_per_n']:6.2f} {fp['n1_over_n0']:7.3f} {fp['n2_over_n0']:7.3f}")

    print("\n" + "=" * 102)
    print(f"EXP 129 COMPLETE in {time.perf_counter() - t0:.2f}s — HONEST FINITE-SIZE SCALING & FORENSICS LOGGED!")
    print("=" * 102)


if __name__ == "__main__":
    main()
