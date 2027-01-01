# 4D Causal-Set Emergence, Dynamical Curvature, Live 1-Loop SJ Matter & 2026 Falsification Audit

**Author:** `euphre` (`usants`)  
**License:** [`MITNC-AO-1.0`](LICENSE) — MIT + No Capture / No Anthropic / No OpenAI License (TDM reserved under EU 2019/790 Art. 4(3), subject to `LICENSE`).

Pure-Python + NumPy, zero-external-solver computational suite and preprints demonstrating:
1. **Spontaneous emergence of 4D Minkowski spacetime** from unstructured 3-layer Kleitman–Rothschild (KR) orders and empty antichains up to $N = 192$ ($2^{9216} > 10^{2774}$ labeled 3-layer KR posets) using an exact $O(N)$ incremental covariant 4-term causal-set gravity action and exact detailed-balance Hamiltonian Replica Exchange (HREX);
2. **Direct $\mathbb{R}^{1,3}$ Hauptvermutung causal embeddings** (`92.8%–99.2%` faithfulness, `100%` unique causal cones, Brightwell–Gregory geodesic proper-time correlation $r = +0.65\text{–}+0.82$), **smooth dynamical Einstein–Hilbert curvature** ($\chi_{\mathrm{EH}} = +4.39,\; R^2 = 0.9951$), **live 1-loop Sorkin–Johnston (SJ) quantum matter backreaction** (resolving the Euclidean SJ no-go and revealing a non-perturbative Dvali species bound), **emergent 4D massless QFT propagation** ($\mathrm{Re}[W_{\mathrm{SJ}}(r)] \propto 1/\sigma = r^{-2.0}$), and **localized 3-axis Sorkin–Johnston quantum entanglement**;
3. **Covariant 4D Benincasa–Dowker–Glaser (BDG) curvature recovery** across flat 4D, $\mathrm{dS}_4$, all four FLRW equations of state (including a `99.97%` radiation null test), exact nonlinear Cahen–Wallach gravitational $pp$-waves, null-dust waves, and Petrov Type D Schwarzschild exteriors; and
4. **Live 2026 observational falsification audit** of the 4-input geometric blueprint against `ACT DR6`, `DESI DR2`, `Pantheon+`, `BICEP/Keck`, `LZ`, and `ADMX Run 2A` (`1.6423 GHz`).

---

## Preprints & Bitcoin OpenTimestamps Proofs

| Document | Version / Scope | SHA-256 | Bitcoin `.ots` Proof |
|---|---|---|---|
| **Paper 1 (Latest)** | [`arxiv_season7_smeared_4d_csqg_v7.pdf`](papers/arxiv_season7_smeared_4d_csqg_v7.pdf) (`18` pp., `Exps. 104–137`) · [LaTeX](papers/arxiv_season7_smeared_4d_csqg_v7.tex) | `5ed07aa2e825555249f4d78897007efa9a701e449d117f7380d1a86ffb7633f9` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg_v7.pdf.ots) |
| **Paper 1 (Baseline v2)** | [`arxiv_season7_smeared_4d_csqg.pdf`](papers/arxiv_season7_smeared_4d_csqg.pdf) (dual-block confirmed `#981662`/`#981676`) | `aabaffaee5a22f24097a145dba9d76cd25ab96bd0ac0a1334a6d513567544da7` | [`.ots`](papers/arxiv_season7_smeared_4d_csqg.pdf.ots) |
| **Paper 2 (2026 Audit)** | [`arxiv_blueprint_2026_falsification.pdf`](papers/arxiv_blueprint_2026_falsification.pdf) (`Exps. 118–119, 121, 124`, confirmed) · [LaTeX](papers/arxiv_blueprint_2026_falsification.tex) | `9d0638d2ab1d540668bd905093f966f3be5ce7b8e88129cad188d193c105ce49` | [`.ots`](papers/arxiv_blueprint_2026_falsification.pdf.ots) |

Verify any proof independently with `sha256sum <file>` and `ots verify <file>.ots`.

---

## Key Visual Summaries

![4-Term Covariant 4D Gravity & Direct Minkowski Embedding Hauptvermutung Audit (Exps. 132–134)](papers/figures/fig10_hauptvermutung_4d_embedding.png)

![Dynamical Curvature, Live SJ Matter & Emergent 4D QFT on KR->4D Spacetime (Exp. 135)](papers/figures/fig11_emergent_4d_curvature_matter_qft.png)

![Sorkin Quantum Entanglement Locality & N=192 Scale-Up (Exps. 136–137)](papers/figures/fig12_entanglement_and_n192_scaleup.png)

---

## Headline Numerical Results (`Exps. 130–137`)

| Scale ($N$) | KR Poset Space | Origin (Pure Target $\alpha=1,\mu=0$) | $F_{\mathrm{bal}}(4\mathrm{D})$ | Unique Cones | $d_{\mathrm{glob}}$ | $\mathrm{JSD}\to 4\mathrm{D}$ | $r(L,\tau_{4D})$ | $\mathrm{Re}[W_{\mathrm{SJ}}(r)]$ Slope | Sorkin $I_{\mathrm{adj}}/I_{\mathrm{far}}$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `64` | $2^{1024}$ | `4-Term HREX KR→4D` (`Exp 134`) | **`99.23%`** (`+11.2%` vs KR) | `64/64` (`100%`) | `4.00` | `0.0074` | `+0.731` | **`-2.02`** (`R²=0.985`) | `13.00×` |
| `96` | $2^{2304}$ | `4-Term HREX KR→4D` (`Exp 134`) | **`95.97%`** (`+10.6%` vs KR) | `96/96` (`100%`) | `3.86` | `0.0075` | `+0.680` | **`-2.10`** (`R²=0.903`) | `4.68×` |
| `128` | $2^{4096}$ | `4-Term KR→4D` (`Exp 134`) | **`95.71%`** (`+11.3%` vs KR) | `128/128` (`100%`) | `3.88` | `0.0029` | `+0.721` | **`-1.98`** (`R²=0.937`) | `4.66×` |
| `192` | $2^{9216}$ | `4-Term HREX KR→4D` (`Exp 137`) | **`92.82%`** (`+10.6%` vs KR) | `192/192` (`100%`) | `3.78` | `0.0033` | `+0.645` | **`-1.63`** (`8.7×` N/F) | `2.34×` |
| `192` | $2^{9216}$ | `4-Term HREX 4D-seed` (`Exp 137`) | **`94.56%`** (`+12.3%` vs KR) | `192/192` (`100%`) | `3.79` | `0.0011` | `+0.818` | **`-2.31`** (`26.2×` N/F) | `4.33×` |
| `192` | $2^{9216}$ | `REF Raw 3-Layer KR` | `82.24%` | `192/192` | `2.38` | `0.1325` | `+0.921` | `+0.05` (`1.0×` flat) | `1.00×` |

- **Dynamical Einstein–Hilbert Curvature (`Exp 135`, $N = 96$):** Sweeping $-\beta_{\mathrm{EH}} S_{\mathrm{BD}}^{\mathrm{sym}}$ across $\beta_{\mathrm{EH}} \in [-2, +3]$ yields linear susceptibility $\chi_{\mathrm{EH}} = +4.39$ ($R^2 = 0.9951$) with `F(4D) = 95.8%–96.6%` and `96/96` unique cones throughout.
- **Live 1-Loop SJ Matter & Dvali Species Bound (`Exp 135`, $N = 48$):** At unit stiffness $g_G = 1$, exact SM + Mirror SM (`dN_BF = -62`) and bosons through `+100` remain `99.1%–99.8%` 4D Minkowski (`0` evaporated nodes); above `+100`, bosonic vacuum pressure nucleates isolated antichain dust (`Iso: 0 → 14 → 21 → 26/48`). At $g_G = 5$, from-scratch live-SJ HREX melts 3-layer KR directly into `99.90%` 4D (`dN_BF = -62`) and `99.67%` 4D (`dN_BF = +216.5`).

---

## Reproducibility

Every experiment is a standalone pure-Python + NumPy script (`numpy` only; zero external physics solvers) verified to run cleanly under `-W error::RuntimeWarning`. Saved emergent poset checkpoints (`scratch/exp13*.npz`, 16 KB total) are included so downstream audits (`131, 133, 134, 135, 136`) also run standalone in any order.

```bash
pip install numpy

# Run any individual experiment (strict warning mode):
python3 -W error::RuntimeWarning experiments/135_emergent_4d_curvature_sj_matter_and_qft_propagator.py

# Or reproduce the entire flagship suite (Exps. 104–137):
for f in 104 105 106 107 108 109 110 111 112 113 114 115 116 \
         118 119 120 121 122 123 124 125 126 127 128 129 130 \
         131 132 133 134 135 136 137; do
  python3 -W error::RuntimeWarning experiments/${f}_*.py
done
```

### Repository Layout
- `papers/` — Paper 1 (`v7` + confirmed `v2`), Paper 2, LaTeX sources, Bitcoin OpenTimestamps `.ots` proofs, `generate_figures.py`, and all 12 vector PDF figures (`papers/figures/`).
- `experiments/` — Standalone verified scripts `104`–`137` covering smeared 4D BDG gravity, FLRW & exact nonlinear $pp$-wave/Schwarzschild covariance, Lorentzian poset sums & 4D Lefschetz thimbles, 4-term emergent 4D spacetime up to $N = 192$, live 1-loop SJ matter, emergent 4D QFT & Sorkin entanglement, and the live 2026 `ACT DR6` / `ADMX Run 2A` falsification audit.
- `scratch/` — Compact `.npz` archives of the emerged 4D posets (`N = 48, 64, 96, 128, 192`).
- `LICENSE` — Canonical `MITNC-AO-1.0` license (`Copyright (c) 2026 usants`).
