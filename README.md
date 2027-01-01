# 4D Causal-Set Gravity: Covariant BDG Curvature, Lorentzian Path Integrals, Forensic Audit & Full-$\mathcal{P}_N$ Ergodic Dynamics

**Author:** `euphre` (`usants`)  
**License:** [`MITNC-AO-1.0`](LICENSE) — MIT + No Capture / No Anthropic / No OpenAI License (TDM reserved under EU 2019/790 Art. 4(3), subject to `LICENSE`).

Pure-Python + NumPy, zero-external-solver computational suite and preprints studying non-perturbative four-dimensional causal-set quantum gravity (`Exps. 104–142`), explicitly separated into three parts:

1. **Continuum Covariance & Exact Lorentzian Sums (`Exps. 104–128` — Unaffected by Audit):**
   - Non-locally smeared 4D Benincasa–Dowker–Glaser (BDG) curvature recovery across flat 4D, $\mathrm{dS}_4$ (`+7.37σ`, exact BDJS waist $\sqrt{\pi/6}$), all four 4D FLRW equations of state (`99.97%` cancellation of $H^2$ and $a(\eta)^4$ gradients on radiation $R \equiv 0$), exact nonlinear Cahen–Wallach vacuum gravitational $pp$-waves ($C_{abcd}\neq 0, R_{ab}=0$ up to $90\%$ of the Penrose focusing horizon), null-dust waves, and Petrov Type D Schwarzschild exteriors.
   - Exact Lorentzian phase sums up to $N = 7$ ($96{,}428$ posets), exact row-factorized 3-layer Kleitman–Rothschild (KR) sums up to $N = 32$ ($2^{128}$ posets), Euclidean one-loop SJ Antichain-vs-KR no-go (`Exp. 120`), super-exponential bilayer cancellation, the 3-layer KR transitive dephasing escape, and unitary link-parity suppression (`Exp. 128`).
   - Live 2026 observational falsification audit (`Exps. 118–119, 121, 124`, Paper 2) against `ACT DR6`, `DESI DR2`, `Pantheon+`, `BICEP/Keck`, `LZ`, and `ADMX Run 2A` (`1.6423 GHz`).
2. **Post-Release Forensic Audit & Erratum on `Exps. 130–140` (`Exp. 141`):**
   - Prompted by an independent adversarial replication of `Exp. 137` that exposed a hidden interval-tail discrepancy inside our lumped $k \ge 5$ histogram bin, we audited all 23 saved poset checkpoints (`Exps. 130, 132, 134, 137, 140`) and identified **7 structural defects** in those earlier upper-triangular MCMC studies: (i) single-edge kinetic caging leaving `Exp. 137` and `Exp. 140` `KR→4D` posets `83%–95%` hollow (`1/2,153` legal intra-layer moves, `max_k = 13–21` vs. `45` on genuine 4D diamonds); (ii) `0` completed HREX round trips; (iii) fixed upper-triangular $e(P)$ linear-extension bias; (iv) unbounded negative `-68*C_Alex` crystal runaway in `Exp. 140` Unified V3 (`Ring16→4D` reaching `-3,696.3 < 4D_seed -3,389.2`); (v) non-manifold false positives in raw `F(4D)`, raw `r(L,τ)`, lumped `JSD6`, link-matrix `W_SJ` slopes, and Sorkin MI ratios; (vi) parameter mismatches & unequal tail budgets; and (vii) per-$N$ coupling retuning.
   - **Retracted prior `v7`/`v8` claims:** We explicitly retract prior claims of spontaneous KR→4D emergence at $N = 192$, a "non-perturbative Dvali species bound," and "emergent 4D QFT $1/r^2$" from `Exps. 134–140` (kept in the repository for full transparency).
3. **Redesigned Full-$\mathcal{P}_N$ Ergodic Framework & Strictly Non-Negative Covariant Action `Sym_M6` (`Exps. 141–142`):**
   - **Exact Detailed Balance on Full Labeled Poset Space $\mathcal{P}_N$:** Eliminates upper-triangular $e(P)$ bias permanently; exhaustive enumeration proves `max|T - T^T| = 0` and single-component ergodicity across **all `219` posets of $\mathcal{P}_4$** (`1,176` edges, `+576` Move B jumps) and **all `4,231` posets of $\mathcal{P}_5$** (`33,560` edges, `+17,600` Move B jumps) for general ordered-pair Move A + exact involutive transitive-closure Move B, with Gate A general-DAG $O(N)$ incremental parity `5.68e-14`.
   - **Cheat-Proof 8-Gate Diagnostic Suite:** Unlumped 9-bin `JSD9`, `max_k`, non-hollow `d_loc`, `hollow%`, interval sub-height, deep-chain fraction `f_deep`, unique cones & giant component, plus 3+1D spatial $K$-NN clustering `C_tri` & 2-hop metricity `J_2hop`. Passes genuine 4D diamonds (`8/8`) while rejecting all tested fakes and hollow `Exp. 137/140` KR endpoints (`2/8–6/8`).
   - **Strictly Non-Negative Covariant Action `Sym_M6` (Zero `-C_Alex`, Identical Law Across All $N$):** Replaces unbounded `-C_Alex` with bounded symmetric cone/interval self-similarity and parameter-free continuum-vanishing 2-hop spatial metricity $L_{\mathrm{metric}} = \sum_x (1 - J_{2\mathrm{hop}}(x))^2$. Ranks fresh 4D Minkowski **#1 at both $N = 64$ (`1,221.8`) and $N = 192$ (`1,596.5`)** ahead of all 8 non-4D, slab, ring, expander, and KR rivals.
   - **Controlled Ablation, 3-Start Convergence & Open Frontiers (`Exp. 142`):** Removing $L_{\mathrm{metric}}$ collapses even 4D diamonds into non-spatial expanders (`J_2hop = 0.16–0.17`, `C_tri = 0.42–0.43`); restoring $L_{\mathrm{metric}}$ produces tight **3-start convergence (`4D = Astra-Ring = Empty`)** on full $\mathcal{P}_{48}$ (pure-$\beta$ PT, $\mu \equiv 0$) and $\mathcal{P}_{64}$ (`hol = 0%`, `d_g ≈ d_loc ≈ 3.4–4.0`, `C_tri = 0.46–0.50`, `J_2hop = 0.24–0.28`, with `Astra-Ring` at $N = 64$ condensing to `h = 5, max_k = 10, f_deep = 0.046, JSD9 = 0.0090`). Two dynamical frontiers remain explicitly open: (a) a genuine first-order `KR ↔ 4D` coexistence barrier (melting `KR` from `E = 7,055 → 569.6`, `hol: 100% → 14%` at $N = 64$, still `+265` above the converged `4D/Ring/Empty` ground state with `RT_2h = 0`), and (b) large-$N$ ($N = 96$) deep-interval nucleation lag (`4D` stays rock-solid at `E = 502.0, h = 5, max_k = 28, hol = 3%, JSD9 = 0.0018`, while `Ring/Empty` stall at `h = 4, max_k = 5`).

*(Note: $d = 4$ is encoded in the four-dimensional BDG curvature operator itself; our dynamical experiments test manifold emergence from non-manifold combinatorial ensembles rather than a dimension-blind derivation of $d = 4$.)*

---

## Preprints & Bitcoin OpenTimestamps Proofs

| Document | Version / Scope | SHA-256 | Bitcoin `.ots` Proof |
|---|---|---|---|
| **Paper 1 (Latest v9)** | [`arxiv_season7_smeared_4d_csqg_v9.pdf`](papers/arxiv_season7_smeared_4d_csqg_v9.pdf) (`24` pp., `Exps. 104–142` + Forensic Audit, Erratum, Exact $\mathcal{P}_N$ Proof & `Sym_M6`) · [LaTeX](papers/arxiv_season7_smeared_4d_csqg_v9.tex) | `90ae2de259fdb7d20176a2bfa4919a5ef6a4e9a8eb8ea4203ad3e3249e9a8f52` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg_v9.pdf.ots) |
| **Paper 1 (v8 Archive)** | [`arxiv_season7_smeared_4d_csqg_v8.pdf`](papers/arxiv_season7_smeared_4d_csqg_v8.pdf) (`21` pp., historical archive preserved untouched) · [LaTeX](papers/arxiv_season7_smeared_4d_csqg_v8.tex) | `54ad43a4725c61c64eef9ad92f5c9625b1be4f0f59f048f617ea8e769128c5aa` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg_v8.pdf.ots) |
| **Paper 1 (v7 Archive)** | [`arxiv_season7_smeared_4d_csqg_v7.pdf`](papers/arxiv_season7_smeared_4d_csqg_v7.pdf) (`18` pp., historical archive preserved untouched) · [LaTeX](papers/arxiv_season7_smeared_4d_csqg_v7.tex) | `5ed07aa2e825555249f4d78897007efa9a701e449d117f7380d1a86ffb7633f9` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg_v7.pdf.ots) |
| **Paper 1 (Baseline v2)** | [`arxiv_season7_smeared_4d_csqg.pdf`](papers/arxiv_season7_smeared_4d_csqg.pdf) (dual-block confirmed `#981662`/`#981676`) | `aabaffaee5a22f24097a145dba9d76cd25ab96bd0ac0a1334a6d513567544da7` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg.pdf.ots) |
| **Paper 2 (2026 Audit)** | [`arxiv_blueprint_2026_falsification.pdf`](papers/arxiv_blueprint_2026_falsification.pdf) (`Exps. 118–119, 121, 124`, confirmed) · [LaTeX](papers/arxiv_blueprint_2026_falsification.tex) | `9d0638d2ab1d540668bd905093f966f3be5ce7b8e88129cad188d193c105ce49` | [`.ots`](papers/arxiv_blueprint_2026_falsification.pdf.ots) |

Verify any proof independently with `sha256sum <file>` and `ots verify <file>.ots`.

---

## Key Visual Summaries

![Forensic Audit, Strictly Non-Negative Sym_M6 Action, & Full P_N Ergodic Dynamics (Exps. 141-142)](papers/figures/fig14_forensic_audit_and_ergodic_pn.png)

![Covariant 4D FLRW Smeared BDG Proof (Exp. 122)](papers/figures/fig5_flrw_covariant_bdg.png)

![Exact Nonlinear pp-Wave Weyl Covariance & Lorentzian KR Dephasing (Exps. 125-128)](papers/figures/fig8_weyl_and_lorentzian_kr.png)

---

## Full-$\mathcal{P}_N$ Ablation & Multi-Start Ergodic Results (`Exp. 142`, Strictly Non-Negative `Sym_M6`)

| Module / Start | $E_{\mathrm{med}}$ | $\mathrm{RT}_{2h}$ | $\mathrm{medSw}$ | $d_g$ | $d_{\mathrm{loc}}$ | $h$ | $\max_k$ | $\mathrm{hol}\%$ | $f_{\mathrm{deep}}$ | $\mathrm{JSD9}$ | $C_\triangle$ | $J_{2\mathrm{hop}}$ | $F_4$ ($F_4{-}F_3$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1 NoMetric (N=48, 4D)` | `46.2` | `0` | `34%` | `3.82` | `4.00` | `4` | `5` | `0%` | `0.008` | `0.0144` | `0.425` | `0.173` | `71.5% (+4.9%)` |
| `M1 NoMetric (N=48, Empty)` | `38.4` | `0` | `41%` | `3.94` | `4.00` | `4` | `5` | `0%` | `0.008` | `0.0124` | `0.416` | `0.157` | `70.2% (+3.3%)` |
| `M2 Pure-β (N=48, 4D)` | **`181.9`** | `0` | `42%` | `3.43` | `3.57` | `5` | `11` | **`0%`** | `0.055` | `0.0138` | `0.461` | `0.258` | `73.0% (+2.6%)` |
| `M2 Pure-β (N=48, Ring)` | **`173.8`** | `0` | `37%` | `3.73` | `3.66` | `4` | `6` | **`0%`** | `0.015` | **`0.0115`** | `0.485` | `0.260` | `73.5% (+5.4%)` |
| `M2 Pure-β (N=48, Empty)` | **`163.8`** | `0` | `33%` | `3.85` | `3.83` | `4` | `6` | **`0%`** | `0.015` | `0.0121` | `0.496` | `0.244` | `72.7% (+4.3%)` |
| `M2 Pure-β (N=48, KR)` | `817.8` | `0` | `23%` | `2.34` | `99.00` | `4` | `11` | `59%` | `0.110` | `0.1102` | `0.653` | `0.504` | `76.7% (+0.4%)` |
| `M3 Sym_M6 (N=64, 4D)` | **`295.9`** | `0` | `21%` | `3.95` | `4.06` | `4` | `7` | **`0%`** | `0.017` | `0.0216` | `0.480` | `0.267` | `71.5% (+5.1%)` |
| `M3 Sym_M6 (N=64, Ring)` | **`321.3`** | `0` | `20%` | `3.70` | `3.70` | `5` | `10` | **`0%`** | `0.046` | **`0.0090`** | `0.475` | `0.284` | `70.6% (+2.0%)` |
| `M3 Sym_M6 (N=64, Empty)` | **`301.1`** | `0` | `23%` | `4.04` | `4.00` | `4` | `5` | **`0%`** | `0.005` | `0.0194` | `0.458` | `0.240` | `70.6% (+4.1%)` |
| `M3 Sym_M6 (N=64, KR)` | `569.6` | `0` | `18%` | `2.85` | `3.71` | `5` | `14` | `14%` | `0.067` | `0.0398` | `0.485` | `0.338` | `73.6% (+4.7%)` |

---

## Reproducibility

Every experiment is a standalone pure-Python + NumPy script (`numpy` only; zero external physics solvers) verified cleanly under `-W error::RuntimeWarning`.

```bash
pip install numpy

# Reproduce the forensic audit, exact P_4/P_5 detailed-balance proof, & 8-gate benchmark (~25s):
python3 -W error::RuntimeWarning experiments/141_forensic_audit_exact_pn_ergodicity_and_8gate_diagnostics.py

# Reproduce the full-P_N spatial-metricity ablation & multi-start Sym_M6 convergence (~8 min on 8 cores):
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -W error::RuntimeWarning \
  experiments/142_strictly_nonnegative_sym_m6_ergodic_pn_convergence.py
```

### Repository Layout
- `papers/` — Paper 1 (`v9` latest + untouched `v8`, `v7`, & confirmed `v2` archives), Paper 2, LaTeX sources, Bitcoin OpenTimestamps `.ots` proofs, `generate_figures.py`, and all 14 vector PDF/PNG figures (`papers/figures/`).
- `experiments/` — Standalone verified scripts `104`–`142`, including the continuum & exact-sum core (`104–128`), historical upper-triangular MCMC record (`129–140`), forensic audit + exact $\mathcal{P}_4/\mathcal{P}_5$ proof (`141`), and full-$\mathcal{P}_N$ `Sym_M6` ablation & convergence suite (`142`).
- `scratch/` — Compact `.npz` archives of historical (`exp13*`, `exp140`) and redesigned full-$\mathcal{P}_N$ (`exp142_ergodic_pn_posets.npz`) posets.
- `LICENSE` — Canonical `MITNC-AO-1.0` license (`Copyright (c) 2026 usants`).
