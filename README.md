# 4D Causal-Set Emergence, Dynamical Curvature, Live 1-Loop SJ Matter & 2026 Falsification Audit

**Author:** `euphre` (`usants`)  
**License:** [`MITNC-AO-1.0`](LICENSE) — MIT + No Capture / No Anthropic / No OpenAI License (TDM reserved under EU 2019/790 Art. 4(3), subject to `LICENSE`).

Pure-Python + NumPy, zero-external-solver computational suite and preprints studying non-perturbative four-dimensional causal-set quantum gravity:
1. **Spontaneous condensation of 4D-like causal geometry from non-manifold combinatorial ensembles** — melting unstructured 3-layer Kleitman–Rothschild (KR) orders up to $N = 192$ ($2^{9216} > 10^{2774}$ labeled 3-layer KR posets), empty antichains, and adversarial 16-block causal rings using an exact $O(N)$ incremental covariant gravity action and exact detailed-balance Hamiltonian Replica Exchange (HREX). *(Note: $d = 4$ is encoded in the four-dimensional Benincasa–Dowker–Glaser curvature operator; the dynamical result is emergence of 4D-like manifold geometry from overwhelmingly non-manifold combinatorial phase space, not a dimension-blind derivation of $d = 4$.)*
2. **Post-release adversarial audit & Unified V3 covariant fix (`Exp 140`):** Following an independent adversarial audit (`causal_ring_check.py`) that exposed a real Module 1/Module 2 parameter mismatch in `Exp 137` and a lower-energy 16-block causal ring counterexample (`E = -4,817.61 < -3,690.2`, confirmed trapped under unmodified `Exp 137`), **`Exp 140`** reproduces the flaw, diagnoses the exact loopholes (global-averaged `L_cone` + an $N/(2K)$ cluster instability of $-\overline{G}_{\mathrm{all}}$), and introduces the **Unified V3 covariant action** (per-vertex cone homogeneity `L_loc`, macroscopic $K = \lfloor\sqrt{N}\rceil = 14$ overlap with $\gamma = 0.35$, smooth clone repulsion, and **identical couplings in both static ranking and MCMC**). Under Unified V3, both `4D-Flat (-802.7)` and curved `4D-dS4 (-683.8)` beat all 16 non-4D rivals and adversarial rings by `+985` to `+105,200` units (flipping `Astra-Ring16` from `-4,818` to `+13,968`), and live $N = 192$ HREX spontaneously escapes **both** `Astra-Ring16` (`-17,664` units melted) and `3-Layer KR` (`-33,432` units melted).
3. **Finite-$N$ discrete analogues of gravitational dynamics & emergent QFT locality (`Exps. 134–136, 139`):** Direct $\mathbb{R}^{1,3}$ Hauptvermutung causal embeddings (`92.0%–99.2%`, `100%` unique cones), smooth linear Einstein–Hilbert curvature response ($\chi_{\mathrm{EH}} = +4.39,\; R^2 = 0.9951$), live 1-loop Sorkin–Johnston (SJ) matter backreaction and a finite-$N$ bosonic species-bound evaporation threshold, positive monotonic $W_{\mathrm{SJ}}(r) \propto r^{-2}$ Wightman decay *(with the explicit caveat in Paper 1 that link-matrix $L$ also decays similarly on 2D/3D sprinklings)*, localized 3-axis Sorkin UV mutual information, and thermodynamic melting / automatic hyperuniformity relaxation toward Poisson-4D variance with $N$ (`Exp 139`).
4. **Covariant 4D BDG curvature recovery & live 2026 observational falsification audit:** Flat 4D, $\mathrm{dS}_4$, all four FLRW equations of state (`99.97%` radiation null), exact nonlinear Cahen–Wallach gravitational $pp$-waves, null-dust waves, Petrov Type D Schwarzschild exteriors, and a live 2026 audit against `ACT DR6`, `DESI DR2`, `Pantheon+`, `BICEP/Keck`, `LZ`, and `ADMX Run 2A` (`1.6423 GHz`).

---

## Preprints & Bitcoin OpenTimestamps Proofs

| Document | Version / Scope | SHA-256 | Bitcoin `.ots` Proof |
|---|---|---|---|
| **Paper 1 (Latest v8)** | [`arxiv_season7_smeared_4d_csqg_v8.pdf`](papers/arxiv_season7_smeared_4d_csqg_v8.pdf) (`21` pp., `Exps. 104–140` + Adversarial Audit & Unified V3 Fix) · [LaTeX](papers/arxiv_season7_smeared_4d_csqg_v8.tex) | `54ad43a4725c61c64eef9ad92f5c9625b1be4f0f59f048f617ea8e769128c5aa` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg_v8.pdf.ots) |
| **Paper 1 (v7 Archive)** | [`arxiv_season7_smeared_4d_csqg_v7.pdf`](papers/arxiv_season7_smeared_4d_csqg_v7.pdf) (`18` pp., `Exps. 104–137`, preserved untouched) · [LaTeX](papers/arxiv_season7_smeared_4d_csqg_v7.tex) | `5ed07aa2e825555249f4d78897007efa9a701e449d117f7380d1a86ffb7633f9` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg_v7.pdf.ots) |
| **Paper 1 (Baseline v2)** | [`arxiv_season7_smeared_4d_csqg.pdf`](papers/arxiv_season7_smeared_4d_csqg.pdf) (dual-block confirmed `#981662`/`#981676`) | `aabaffaee5a22f24097a145dba9d76cd25ab96bd0ac0a1334a6d513567544da7` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg.pdf.ots) |
| **Paper 2 (2026 Audit)** | [`arxiv_blueprint_2026_falsification.pdf`](papers/arxiv_blueprint_2026_falsification.pdf) (`Exps. 118–119, 121, 124`, confirmed) · [LaTeX](papers/arxiv_blueprint_2026_falsification.tex) | `9d0638d2ab1d540668bd905093f966f3be5ce7b8e88129cad188d193c105ce49` | [`.ots`](papers/arxiv_blueprint_2026_falsification.pdf.ots) |

Verify any proof independently with `sha256sum <file>` and `ots verify <file>.ots`.

---

## Key Visual Summaries

![Adversarial 16-Block Causal-Ring Audit & Unified V3 Covariant Fix at N=192 (Exp. 140)](papers/figures/fig13_adversarial_ring_and_unified_v3.png)

![4-Term Covariant 4D Gravity & Direct Minkowski Embedding Hauptvermutung Audit (Exps. 132–134)](papers/figures/fig10_hauptvermutung_4d_embedding.png)

![Dynamical Curvature, Live SJ Matter & Emergent 4D QFT on KR->4D Spacetime (Exp. 135)](papers/figures/fig11_emergent_4d_curvature_matter_qft.png)

![Sorkin Quantum Entanglement Locality & N=192 Scale-Up (Exps. 136–137)](papers/figures/fig12_entanglement_and_n192_scaleup.png)

---

## Post-Audit Unified V3 Results at $N = 192$ (`Exp 140`, Identical Couplings in Ranking & HREX)

All 7 orthogonal manifold & QFT diagnostics under Unified V3 ($\epsilon_1 = 3.4/\sqrt{N}$, $K = 14$, $\gamma = 0.35$, $w = (4, 4, 14, 68)$, pure unmodified target $\alpha = 1, \mu = 0$):

| Poset / Origin ($N = 192$) | $E_{\mathrm{V3}}$ | $F_{\mathrm{bal}}(4\mathrm{D})$ | $h_{\max}$ | $p(k\ge 2)$ | $r(L,\tau)$ | Unique Cones | $d_{\mathrm{glob}}$ | $\mathrm{JSD4}$ | $W_{\mathrm{SJ}}$ Slope | $W$ N/F | Sorkin MI A/F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF True 4D Minkowski` | `-802.7` | `98.23%` | `6` | `0.240` | `+0.828` | `176/192` | `4.16` | `0.0007` | `-2.31` | `17.0×` | `5.41×` |
| `REF 3-Layer KR` | `+30,813` | `82.42%` | `3` | `0.331` | `+0.932*` | `192/192` | `2.36` | `0.1329` | `+0.02` | `1.0×` | `0.69×` |
| `REF Astra-Ring16` | `+13,968` | `99.59%†` | `3` | `0.000` | `+0.433` | `192/192` | `5.49` | `0.1108` | `+0.00` | `<0` | `54.88×†` |
| `V3 HREX 4D-seed (sw=30)` | `-3,389.2` | **`92.04%`** | **`6`** | `0.381` | `+0.865` | **`192/192`** | `3.11` | `0.0125` | `-1.24` | `6.4×` | `2.84×` |
| **`V3 HREX Ring16→4D (sw=55)`** | **`-3,696.3`** | **`97.18%`** | **`4`** | **`0.165`** | `+0.762` | **`192/192`** | `4.49` | `0.0202` | **`-2.36`** | **`21.5×`** | **`3.15×`** |
| **`V3 HREX KR→4D (sw=108)`** | `-2,619.9` | **`92.68%`** | **`4`** | **`0.298`** | `+0.776` | **`192/192`** | `3.38` | **`0.0036`** | **`-2.21`** | **`21.1×`** | **`3.24×`** |

*\*Raw 3-layer KR's high $r(L,\tau)$ is a two-value artifact ($L_{\mathrm{chain}} \in \{1,2\}$). †`Astra-Ring16` consists of 16 shallow height-3 beads that embed trivially along a spacelike ring (`p(k>=2) = 0.000`, flat `W_SJ = 0.00`). Under finite-time $N = 192$ HREX, the three seeds retain an openly reported residual dimensional spread $d_{\mathrm{glob}} \in [3.11, 4.49]$ bracketing $d = 4$.*

---

## Reproducibility

Every experiment is a standalone pure-Python + NumPy script (`numpy` only; zero external physics solvers) verified cleanly under `-W error::RuntimeWarning`. Saved emergent poset checkpoints (`scratch/exp13*.npz`, `scratch/exp140_n192_v2_4d_posets.npz`) are included so downstream audits run standalone in any order.

```bash
pip install numpy

# Reproduce the post-audit adversarial causal-ring & Unified V3 fix (N = 192):
python3 -W error::RuntimeWarning experiments/140_adversarial_causal_ring_audit_and_unified_v2_fix.py

# Or reproduce the full flagship suite (Exps. 104–140):
for f in 104 105 106 107 108 109 110 111 112 113 114 115 116 \
         118 119 120 121 122 123 124 125 126 127 128 129 130 \
         131 132 133 134 135 136 137 139 140; do
  python3 -W error::RuntimeWarning experiments/${f}_*.py
done
```

### Repository Layout
- `papers/` — Paper 1 (`v8` latest + `v7` & confirmed `v2` archives), Paper 2, LaTeX sources, Bitcoin OpenTimestamps `.ots` proofs, `generate_figures.py`, and all 13 vector PDF/PNG figures (`papers/figures/`).
- `experiments/` — Standalone verified scripts `104`–`140` covering smeared 4D BDG gravity, FLRW & exact nonlinear $pp$-wave/Schwarzschild covariance, Lorentzian poset sums & 4D Lefschetz thimbles, 4-term & Unified V3 emergent 4D spacetime up to $N = 192$, live 1-loop SJ matter, emergent 4D QFT & Sorkin entanglement, thermodynamic melting ($T_c$), adversarial causal-ring auditing, and the live 2026 `ACT DR6` / `ADMX Run 2A` falsification audit.
- `scratch/` — Compact `.npz` archives of the emerged 4D posets (`N = 48, 64, 96, 128, 192`).
- `LICENSE` — Canonical `MITNC-AO-1.0` license (`Copyright (c) 2026 usants`).
