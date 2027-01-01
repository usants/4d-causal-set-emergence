#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-AO-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
Pure-Python publication-grade vector SVG generator -> PDF & high-DPI PNG via rsvg-convert.
Generates 4 figures directly from verified Exp 111, 114, 116, and 118 data for both arXiv papers.
Zero matplotlib / zero scipy dependencies.
"""

import math
import pathlib
import subprocess

OUT_DIR = pathlib.Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT = "Helvetica, Arial, sans-serif"
C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0F766E"
C_AMBER = "#C05621"
C_RED = "#B91C1C"
C_GRAY = "#64748B"
C_LIGHT = "#E2E8F0"
C_BG = "#FFFFFF"
C_TEXT = "#0F172A"


def svg_header(w, h):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="{w}" height="{h}" fill="{C_BG}"/>'
        f'<style>'
        f'text {{ font-family: {FONT}; fill: {C_TEXT}; }}'
        f'.title {{ font-size: 15px; font-weight: 700; }}'
        f'.sub {{ font-size: 12px; font-weight: 600; fill: #334155; }}'
        f'.tick {{ font-size: 10.5px; fill: #334155; }}'
        f'.label {{ font-size: 11.5px; font-weight: 600; fill: #1E293B; }}'
        f'.note {{ font-size: 9.8px; fill: #475569; }}'
        f'.leg {{ font-size: 10.5px; fill: #1E293B; }}'
        f'</style>'
    )


def save_fig(name, svg_str):
    svg_path = OUT_DIR / f"{name}.svg"
    pdf_path = OUT_DIR / f"{name}.pdf"
    png_path = OUT_DIR / f"{name}.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["rsvg-convert", "-d", "180", "-p", "180", "-f", "png", "-o", str(png_path), str(svg_path)], check=True)
    print(f"Generated {pdf_path.name} ({pdf_path.stat().st_size} B) & {png_path.name}")


def build_fig1_ds4_regions():
    """Exp 111: Region-by-region sum b_j (Flat vs dS_4) & local Delta R_est / R."""
    W, H = 760, 320
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="24" text-anchor="middle" class="title">4D Smeared BDG Action Decomposition on Flat vs. Curved dS₄ Diamonds (N = 3,500, ε = 0.05)</text>')

    regions = ["Deep\nInterior", "Waist\nSkin", "Past\nCone", "Trans.\nBulk"]
    flat_vals = [-1.30, 221.50, 36.64, 136.34]
    ds_vals = [30.72, 182.87, 5.12, 202.07]
    dr_vals = [0.2902, 0.3594, 0.4772, 0.1837]

    # Left panel: Grouped bars
    x0, y0, pw, ph = 66, 56, 320, 210
    ymin, ymax = -20.0, 250.0
    def ly(v): return y0 + ph * (ymax - v) / (ymax - ymin)
    s.append(f'<text x="{x0 + pw/2}" y="46" text-anchor="middle" class="sub">(a) Regional Action Contribution Σ bⱼ</text>')
    for tv in [0, 50, 100, 150, 200, 250]:
        yy = ly(tv)
        col = "#94A3B8" if tv == 0 else C_LIGHT
        sw = "1.2" if tv == 0 else "0.8"
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"/>')
        s.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv}</text>')
    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')

    gw = pw / len(regions)
    bw = 24
    y_zero = ly(0.0)
    for i, (reg, fv, dv) in enumerate(zip(regions, flat_vals, ds_vals)):
        cx = x0 + (i + 0.5) * gw
        # Flat bar
        yf = ly(fv)
        h_f = abs(y_zero - yf)
        s.append(f'<rect x="{cx - bw - 2:.1f}" y="{min(yf, y_zero):.1f}" width="{bw}" height="{max(1.5, h_f):.1f}" fill="{C_BLUE}" rx="1.5"/>')
        # dS_4 bar
        yd = ly(dv)
        h_d = abs(y_zero - yd)
        s.append(f'<rect x="{cx + 2:.1f}" y="{min(yd, y_zero):.1f}" width="{bw}" height="{max(1.5, h_d):.1f}" fill="{C_AMBER}" rx="1.5"/>')
        # Labels
        parts = reg.split("\n")
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{parts[0]}</text>')
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+29}" text-anchor="middle" class="tick">{parts[1]}</text>')
        fy_lbl = yf - 5 if fv >= 0 else y_zero + 12
        s.append(f'<text x="{cx - bw/2 - 2:.1f}" y="{fy_lbl:.1f}" text-anchor="middle" class="note">{fv:.0f}</text>')
        s.append(f'<text x="{cx + bw/2 + 2:.1f}" y="{yd - 5:.1f}" text-anchor="middle" class="note">{dv:.0f}</text>')

    # Legend left
    s.append(f'<rect x="{x0+10}" y="{y0+10}" width="11" height="11" fill="{C_BLUE}" rx="1.5"/>')
    s.append(f'<text x="{x0+26}" y="{y0+19}" class="leg">Flat 4D (R = 0)</text>')
    s.append(f'<rect x="{x0+10}" y="{y0+28}" width="11" height="11" fill="{C_AMBER}" rx="1.5"/>')
    s.append(f'<text x="{x0+26}" y="{y0+37}" class="leg">dS₄ (+18.75)</text>')
    s.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 20 {y0+ph/2})" class="label">Σ bⱼ (action units)</text>')

    # Right panel: Local curvature estimator Delta R_est / R
    x1, pw1 = 456, 276
    ymin1, ymax1 = 0.0, 0.60
    def ry(v): return y0 + ph * (ymax1 - v) / (ymax1 - ymin1)
    s.append(f'<text x="{x1 + pw1/2}" y="46" text-anchor="middle" class="sub">(b) Local Curvature Ratio ΔR_est / R</text>')
    for tv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        yy = ry(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x1-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.1f}</text>')
    # Exact target line 0.500
    yt = ry(0.50)
    s.append(f'<line x1="{x1}" y1="{yt:.1f}" x2="{x1+pw1}" y2="{yt:.1f}" stroke="{C_RED}" stroke-width="1.6" stroke-dasharray="6,4"/>')
    s.append(f'<text x="{x1+pw1-4}" y="{yt-6:.1f}" text-anchor="end" class="note" style="fill:{C_RED};font-weight:700;">Exact EH target: +0.500</text>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')

    gw1 = pw1 / len(regions)
    bw1 = 36
    for i, (reg, val) in enumerate(zip(regions, dr_vals)):
        cx = x1 + (i + 0.5) * gw1
        yv = ry(val)
        s.append(f'<rect x="{cx - bw1/2:.1f}" y="{yv:.1f}" width="{bw1}" height="{ry(0)-yv:.1f}" fill="{C_TEAL}" rx="2"/>')
        if val > 0.45:
            s.append(f'<text x="{cx:.1f}" y="{yv+16:.1f}" text-anchor="middle" class="note" style="fill:#FFFFFF;font-weight:700;">+{val:.3f}</text>')
        else:
            s.append(f'<text x="{cx:.1f}" y="{yv-6:.1f}" text-anchor="middle" class="note" style="font-weight:700;">+{val:.3f}</text>')
        parts = reg.split("\n")
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{parts[0]}</text>')
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+29}" text-anchor="middle" class="tick">{parts[1]}</text>')

    s.append(f'<text x="{x1-40}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-40} {y0+ph/2})" class="label">ΔR_est / R</text>')
    s.append('</svg>')
    save_fig("fig1_ds4_regions", "".join(s))


def build_fig2_continuum_convergence():
    """Exp 114: Exact zero-noise Milne-dS_4 continuum convergence to +0.500000."""
    W, H = 740, 320
    s = [svg_header(W, H)]
    s.append(f'<text x="370" y="24" text-anchor="middle" class="title">Exact Zero-Noise Continuum dS₄ Curvature Limit (Milne-dS₄ Gauss–Legendre, Exp. 114)</text>')

    # Left panel: N_eff convergence at H = 0.60
    x0, y0, pw, ph = 70, 56, 330, 206
    ns = [858, 8579, 85786, 857864]
    vals = [0.43998, 0.47371, 0.48923, 0.49580]
    lx_min, lx_max = math.log10(500), math.log10(2e6)
    ymin, ymax = 0.425, 0.515
    def px(n): return x0 + pw * (math.log10(n) - lx_min) / (lx_max - lx_min)
    def py(v): return y0 + ph * (ymax - v) / (ymax - ymin)

    s.append(f'<text x="{x0 + pw/2}" y="46" text-anchor="middle" class="sub">(a) Convergence with Density (H = 0.60, R = 4.32)</text>')
    for tv in [0.44, 0.46, 0.48, 0.50]:
        yy = py(tv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.2f}</text>')
    for e_val, lbl in [(1e3, "10³"), (1e4, "10⁴"), (1e5, "10⁵"), (1e6, "10⁶")]:
        xx = px(e_val)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{lbl}</text>')
    yt = py(0.50)
    s.append(f'<line x1="{x0}" y1="{yt:.1f}" x2="{x0+pw}" y2="{yt:.1f}" stroke="{C_RED}" stroke-width="1.6" stroke-dasharray="6,4"/>')
    s.append(f'<text x="{x0+8}" y="{yt-6:.1f}" class="note" style="fill:{C_RED};font-weight:700;">Exact EH continuum: +0.500000</text>')
    pts = " ".join(f"{px(n):.1f},{py(v):.1f}" for n, v in zip(ns, vals))
    s.append(f'<polyline points="{pts}" fill="none" stroke="{C_NAVY}" stroke-width="2.4"/>')
    for n, v in zip(ns, vals):
        cx, cy = px(n), py(v)
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.2"/>')
        dy = 16
        s.append(f'<text x="{cx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" class="note" style="font-weight:700;">{v:.5f}</text>')
    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Effective Element Count N_eff ≈ ρ_s V₄</text>')
    s.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 20 {y0+ph/2})" class="label">(⟨b(0)⟩ − ⟨b_flat⟩) / R</text>')

    # Right panel: Linear-response limit H = 0.40, 0.20, 0.10 at rho_s = 10^5
    x1, pw1 = 468, 244
    hs = [0.40, 0.20, 0.10]
    hvals = [0.493810, 0.498291, 0.499546]
    ymin1, ymax1 = 0.490, 0.502
    def qx(h): return x1 + pw1 * (h - 0.04) / 0.42
    def qy(v): return y0 + ph * (ymax1 - v) / (ymax1 - ymin1)
    s.append(f'<text x="{x1 + pw1/2}" y="46" text-anchor="middle" class="sub">(b) Linear-Response Limit (ρ_s = 10⁵)</text>')
    for tv in [0.490, 0.493, 0.496, 0.499, 0.500]:
        yy = qy(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        if tv != 0.499:
            s.append(f'<text x="{x1-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.3f}</text>')
    for hv in [0.1, 0.2, 0.3, 0.4]:
        xx = qx(hv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{hv:.1f}</text>')
    yt1 = qy(0.500)
    s.append(f'<line x1="{x1}" y1="{yt1:.1f}" x2="{x1+pw1}" y2="{yt1:.1f}" stroke="{C_RED}" stroke-width="1.6" stroke-dasharray="6,4"/>')
    pts1 = " ".join(f"{qx(h):.1f},{qy(v):.1f}" for h, v in zip(hs, hvals))
    s.append(f'<polyline points="{pts1}" fill="none" stroke="{C_BLUE}" stroke-width="2.4"/>')
    for h, v in zip(hs, hvals):
        cx, cy = qx(h), qy(v)
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{C_AMBER}" stroke="#FFFFFF" stroke-width="1.2"/>')
        if h == 0.10:
            dx, dy = 14, 18
        elif h == 0.20:
            dx, dy = 28, -9
        else:
            dx, dy = -26, 16
        s.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" class="note" style="font-weight:700;">{v:.6f}</text>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Hubble Curvature H (T_past = 1.60)</text>')
    s.append(f'<text x="{x1+pw1-6}" y="{yt1-7:.1f}" text-anchor="end" class="note" style="fill:{C_RED};font-weight:700;">0.09% error at H = 0.10</text>')
    s.append('</svg>')
    save_fig("fig2_continuum_convergence", "".join(s))


def build_fig3_kr_hysteresis():
    """Exp 116: Local Hasse PT vs Non-Local Involution PT hysteresis gap (N = 48)."""
    W, H = 740, 316
    s = [svg_header(W, H)]
    s.append(f'<text x="370" y="24" text-anchor="middle" class="title">Parallel-Tempering KR ↔ 4D Action &amp; Hysteresis Gap (N = 48, 6 Replicas, Exp. 116)</text>')

    betas = [0.00, 0.15, 0.35, 0.65, 1.10, 1.80]
    gap_loc = [2.09, 2.30, 2.19, 1.79, 1.22, 1.42]
    gap_nl = [2.73, 1.55, 0.66, 1.59, 1.76, 0.10]
    nl_kr = [13.00, 13.44, 15.06, 17.63, 19.09, 21.85]
    nl_4d = [10.27, 11.90, 14.40, 16.03, 20.85, 21.94]

    # Left: NL KR-start vs 4D-start <S_BD>
    x0, y0, pw, ph = 66, 56, 306, 204
    def px(b): return x0 + pw * b / 1.90
    def py(v): return y0 + ph * (24.5 - v) / (24.5 - 9.0)
    s.append(f'<text x="{x0+pw/2}" y="46" text-anchor="middle" class="sub">(a) Non-Local Involution PT: ⟨S_BD^(0.15)⟩</text>')
    for tv in [10, 13, 16, 19, 22]:
        yy = py(tv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv}</text>')
    for bv in [0.0, 0.5, 1.0, 1.5]:
        xx = px(bv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{bv:.1f}</text>')
    p_kr = " ".join(f"{px(b):.1f},{py(v):.1f}" for b, v in zip(betas, nl_kr))
    p_4d = " ".join(f"{px(b):.1f},{py(v):.1f}" for b, v in zip(betas, nl_4d))
    s.append(f'<polyline points="{p_kr}" fill="none" stroke="{C_AMBER}" stroke-width="2.4"/>')
    s.append(f'<polyline points="{p_4d}" fill="none" stroke="{C_BLUE}" stroke-width="2.4" stroke-dasharray="6,3"/>')
    for b, vk, v4 in zip(betas, nl_kr, nl_4d):
        s.append(f'<circle cx="{px(b):.1f}" cy="{py(vk):.1f}" r="3.8" fill="{C_AMBER}"/>')
        s.append(f'<circle cx="{px(b):.1f}" cy="{py(v4):.1f}" r="3.8" fill="{C_BLUE}"/>')
    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<line x1="{x0+10}" y1="{y0+16}" x2="{x0+30}" y2="{y0+16}" stroke="{C_AMBER}" stroke-width="2.4"/>')
    s.append(f'<text x="{x0+36}" y="{y0+20}" class="leg">KR-start (h = 3)</text>')
    s.append(f'<line x1="{x0+10}" y1="{y0+34}" x2="{x0+30}" y2="{y0+34}" stroke="{C_BLUE}" stroke-width="2.4" stroke-dasharray="5,3"/>')
    s.append(f'<text x="{x0+36}" y="{y0+38}" class="leg">4D-start</text>')
    s.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Inverse Coupling β</text>')
    s.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 20 {y0+ph/2})" class="label">⟨S_BD^(4D, 0.15)⟩</text>')
    # Callout at beta = 1.80
    s.append(f'<text x="{px(1.80)-4:.1f}" y="{py(21.94)-10:.1f}" text-anchor="end" class="note" style="fill:{C_TEAL};font-weight:700;">Δ = 0.10 (93% closed!)</text>')

    # Right: Hysteresis gap |<S_4D> - <S_KR>|
    x1, pw1 = 428, 286
    def gx(b): return x1 + pw1 * b / 1.90
    def gy(v): return y0 + ph * (3.1 - v) / 3.1
    s.append(f'<text x="{x1+pw1/2}" y="46" text-anchor="middle" class="sub">(b) Hysteresis Gap |⟨S_4D⟩ − ⟨S_KR⟩|</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        yy = gy(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x1-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.1f}</text>')
    for bv in [0.0, 0.5, 1.0, 1.5]:
        xx = gx(bv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{bv:.1f}</text>')
    pl = " ".join(f"{gx(b):.1f},{gy(v):.1f}" for b, v in zip(betas, gap_loc))
    pn = " ".join(f"{gx(b):.1f},{gy(v):.1f}" for b, v in zip(betas, gap_nl))
    s.append(f'<polyline points="{pl}" fill="none" stroke="{C_GRAY}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    s.append(f'<polyline points="{pn}" fill="none" stroke="{C_TEAL}" stroke-width="2.5"/>')
    for b, vl, vn in zip(betas, gap_loc, gap_nl):
        s.append(f'<circle cx="{gx(b):.1f}" cy="{gy(vl):.1f}" r="3.6" fill="{C_GRAY}"/>')
        s.append(f'<circle cx="{gx(b):.1f}" cy="{gy(vn):.1f}" r="4.0" fill="{C_TEAL}"/>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<line x1="{x1+100}" y1="{y0+16}" x2="{x1+120}" y2="{y0+16}" stroke="{C_GRAY}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    s.append(f'<text x="{x1+126}" y="{y0+20}" class="leg">Local Hasse (mean 1.84)</text>')
    s.append(f'<line x1="{x1+100}" y1="{y0+34}" x2="{x1+120}" y2="{y0+34}" stroke="{C_TEAL}" stroke-width="2.5"/>')
    s.append(f'<text x="{x1+126}" y="{y0+38}" class="leg">Non-local Inv. (mean 1.40)</text>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Inverse Coupling β</text>')
    s.append(f'<text x="{x1-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-36} {y0+ph/2})" class="label">Action Gap</text>')
    s.append('</svg>')
    save_fig("fig3_kr_hysteresis", "".join(s))


def build_fig4_act_dr6_mirror():
    """Exp 118: ACT DR6, DES Y6, and KiDS-Legacy constraints on Mirror-Brane x = T'/T."""
    W, H = 760, 326
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="24" text-anchor="middle" class="title">Live 2025–2026 Mirror-Brane Constraints: ACT DR6, DES Y6 &amp; KiDS-Legacy (Exp. 118)</text>')

    xs = [0.15 + 0.01 * i for i in range(46)]  # 0.15 .. 0.60
    c_gam, c_tot = 4.4032, 7.4472

    # Left: N_eff(x) & N_idr(gamma', x)
    x0, y0, pw, ph = 64, 56, 314, 208
    def px(x): return x0 + pw * (x - 0.15) / 0.45
    def py(v): return y0 + ph * (4.00 - v) / 1.30  # 2.70 .. 4.00
    s.append(f'<text x="{x0+pw/2}" y="46" text-anchor="middle" class="sub">(a) N_eff(x) vs. ACT DR6 + BBN (2.89 ± 0.11)</text>')
    # ACT DR6 2-sigma and 1-sigma bands
    s.append(f'<rect x="{x0}" y="{py(3.11):.1f}" width="{pw}" height="{py(2.70)-py(3.11):.1f}" fill="#CCFBF1" opacity="0.65"/>')
    s.append(f'<rect x="{x0}" y="{py(3.00):.1f}" width="{pw}" height="{py(2.78)-py(3.00):.1f}" fill="#99F6E4" opacity="0.7"/>')
    s.append(f'<line x1="{x0}" y1="{py(2.89):.1f}" x2="{x0+pw}" y2="{py(2.89):.1f}" stroke="{C_TEAL}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    s.append(f'<line x1="{x0}" y1="{py(3.11):.1f}" x2="{x0+pw}" y2="{py(3.11):.1f}" stroke="{C_TEAL}" stroke-width="1.0" stroke-dasharray="2,3"/>')
    for tv in [2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0]:
        yy = py(tv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{x0-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.1f}</text>')
    for xv in [0.2, 0.3, 0.4, 0.5, 0.6]:
        xx = px(xv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    pts = " ".join(f"{px(x):.1f},{py(min(4.0, 3.044 + c_tot * x**4)):.1f}" for x in xs)
    s.append(f'<polyline points="{pts}" fill="none" stroke="{C_NAVY}" stroke-width="2.5"/>')

    # Mark x=0.320 (safe), x=0.465 (killed), x=0.570 (killed)
    for xm, col, lbl, dx, dy in [
        (0.320, C_TEAL, "x=0.32 (NEW)", -12, -12),
        (0.465, C_RED, "x=0.465 (4.6σ!)", 8, 18),
        (0.570, C_RED, "x=0.57", -32, 3),
    ]:
        ym = 3.044 + c_tot * xm**4
        s.append(f'<circle cx="{px(xm):.1f}" cy="{py(ym):.1f}" r="4.8" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        s.append(f'<text x="{px(xm)+dx:.1f}" y="{py(ym)+dy:.1f}" text-anchor="middle" class="note" style="fill:{col};font-weight:700;">{lbl}</text>')
    # Vertical line at N_idr(gamma') = 0.134 limit (x = 0.418)
    s.append(f'<line x1="{px(0.418):.1f}" y1="{y0}" x2="{px(0.418):.1f}" y2="{y0+ph}" stroke="{C_AMBER}" stroke-width="1.3" stroke-dasharray="5,3"/>')
    s.append(f'<text x="{px(0.418)-4:.1f}" y="{y0+16:.1f}" text-anchor="end" class="note" style="fill:{C_AMBER};font-weight:700;">N_idr &lt; 0.134</text>')
    s.append(f'<text x="{x0+8}" y="{py(2.83):.1f}" class="note" style="fill:{C_TEAL};">ACT DR6 + BBN (1σ/2σ)</text>')
    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Mirror-Brane Temperature Ratio x = T′ / T</text>')
    s.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 20 {y0+ph/2})" class="label">Effective N_eff</text>')

    # Right: S_8(x) vs DES Y6 & KiDS-Legacy & CMB
    x1, pw1 = 442, 294
    def qx(x): return x1 + pw1 * (x - 0.15) / 0.45
    def qy(v): return y0 + ph * (0.860 - v) / 0.110  # 0.750 .. 0.860
    s.append(f'<text x="{x1+pw1/2}" y="46" text-anchor="middle" class="sub">(b) Mirror-DAO S₈(x) vs. 2025–2026 Surveys</text>')
    # Bands: CMB, KiDS-Legacy, DES Y6
    s.append(f'<rect x="{x1}" y="{qy(0.849):.1f}" width="{pw1}" height="{qy(0.823)-qy(0.849):.1f}" fill="#E2E8F0" opacity="0.8"/>')
    s.append(f'<text x="{x1+6}" y="{qy(0.839):.1f}" class="note" style="fill:#334155;">Planck+ACT+SPT (0.836)</text>')
    s.append(f'<rect x="{x1}" y="{qy(0.831):.1f}" width="{pw1}" height="{qy(0.794)-qy(0.831):.1f}" fill="#DBEAFE" opacity="0.55"/>')
    s.append(f'<text x="{x1+pw1-6}" y="{qy(0.818):.1f}" text-anchor="end" class="note" style="fill:{C_BLUE};">KiDS-Legacy (0.815)</text>')
    s.append(f'<rect x="{x1}" y="{qy(0.801):.1f}" width="{pw1}" height="{qy(0.777)-qy(0.801):.1f}" fill="#FEF3C7" opacity="0.65"/>')
    s.append(f'<text x="{x1+pw1-6}" y="{qy(0.785):.1f}" text-anchor="end" class="note" style="fill:{C_AMBER};">DES Y6 (0.789)</text>')
    for tv in [0.76, 0.78, 0.80, 0.82, 0.84, 0.86]:
        yy = qy(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.6"/>')
        s.append(f'<text x="{x1-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.2f}</text>')
    for xv in [0.2, 0.3, 0.4, 0.5, 0.6]:
        xx = qx(xv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.6"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    s8_pts = " ".join(f"{qx(x):.1f},{qy(0.836 - 0.068 * min(1.0, x / 0.465)):.1f}" for x in xs)
    s.append(f'<polyline points="{s8_pts}" fill="none" stroke="{C_NAVY}" stroke-width="2.5"/>')
    s.append(f'<circle cx="{qx(0.320):.1f}" cy="{qy(0.789):.1f}" r="5.0" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.3"/>')
    s.append(f'<text x="{qx(0.320)-2:.1f}" y="{qy(0.789)+19:.1f}" text-anchor="middle" class="note" style="fill:{C_TEAL};font-weight:700;">x=0.32 → 0.789</text>')
    s.append(f'<circle cx="{qx(0.465):.1f}" cy="{qy(0.768):.1f}" r="4.5" fill="{C_RED}" stroke="#FFFFFF" stroke-width="1.2"/>')
    s.append(f'<text x="{qx(0.465):.1f}" y="{qy(0.768)-9:.1f}" text-anchor="middle" class="note" style="fill:{C_RED};font-weight:700;">old 0.465</text>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Mirror-Brane Temperature Ratio x = T′ / T</text>')
    s.append(f'<text x="{x1-39}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-39} {y0+ph/2})" class="label">S₈ = σ₈ (Ω_m / 0.3)⁰·⁵</text>')
    s.append('</svg>')
    save_fig("fig4_act_dr6_mirror_constraints", "".join(s))


def build_fig5_flrw_covariant_bdg():
    """Exp 122: Covariant 4D smeared BDG across Stiff (R<0), Radiation (R=0), Matter (R>0), & dS_4."""
    W, H = 760, 326
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="24" text-anchor="middle" class="title">Covariant 4D Smeared BDG Beyond dS₄: Stiff (R &lt; 0), Radiation (R = 0) &amp; Matter FLRW (Exp. 122)</text>')

    # Left panel: Zero-noise continuum convergence across rho_s = 10^2 -> 10^6
    x0, y0, pw, ph = 66, 56, 332, 206
    rhos = [1e2, 1e3, 1e4, 1e5, 1e6]
    stiff = [0.49156, 0.53621, 0.51367, 0.50446, 0.50139]
    rad   = [0.00882, -0.00796, -0.00317, -0.00106, -0.00033]
    mat   = [0.53184, 0.48198, 0.49208, 0.49714, 0.49902]
    ds4   = [0.51594, 0.51225, 0.50417, 0.50129, 0.50038]

    lx_min, lx_max = 1.85, 6.20
    ymin, ymax = -0.06, 0.58
    def px(r): return x0 + pw * (math.log10(r) - lx_min) / (lx_max - lx_min)
    def py(v): return y0 + ph * (ymax - v) / (ymax - ymin)

    s.append(f'<text x="{x0+pw/2}" y="46" text-anchor="middle" class="sub">(a) Zero-Noise Continuum Limit (16-digit V_FLRW)</text>')
    for tv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        yy = py(tv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x0-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.1f}</text>')
    for rv, lbl in [(1e2, "10²"), (1e3, "10³"), (1e4, "10⁴"), (1e5, "10⁵"), (1e6, "10⁶")]:
        xx = px(rv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{lbl}</text>')

    # Target lines +0.500 and 0.000
    s.append(f'<line x1="{x0}" y1="{py(0.5):.1f}" x2="{x0+pw}" y2="{py(0.5):.1f}" stroke="{C_RED}" stroke-width="1.3" stroke-dasharray="5,3"/>')
    s.append(f'<line x1="{x0}" y1="{py(0.0):.1f}" x2="{x0+pw}" y2="{py(0.0):.1f}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,3"/>')
    s.append(f'<text x="{x0+pw-4}" y="{py(0.5)-7:.1f}" text-anchor="end" class="note" style="fill:{C_RED};font-weight:700;">Exact EH: +0.50000</text>')
    s.append(f'<text x="{x0+pw-4}" y="{py(0.0)-7:.1f}" text-anchor="end" class="note" style="fill:#334155;font-weight:700;">Radiation Null (R = 0): −0.00033</text>')

    for series, col, dash in [(stiff, C_AMBER, ""), (mat, C_TEAL, ""), (ds4, C_BLUE, "5,3"), (rad, C_NAVY, "")]:
        pts = " ".join(f"{px(r):.1f},{py(v):.1f}" for r, v in zip(rhos, series))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for r, v in zip(rhos, series):
            s.append(f'<circle cx="{px(r):.1f}" cy="{py(v):.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    # Legend inside mid-empty region
    ly0 = y0 + 76
    for idx, (lbl, col, dash) in enumerate([
        ("Stiff (w=+1, R&lt;0): Δ⟨b⟩/R → +0.5014", C_AMBER, ""),
        ("Matter (w=0, R&gt;0): Δ⟨b⟩/R → +0.4990", C_TEAL, ""),
        ("de Sitter (w=−1): Δ⟨b⟩/R → +0.5004", C_BLUE, "5,3"),
        ("Radiation (R=0, H≠0): Δ⟨b⟩/12H² → 0", C_NAVY, ""),
    ]):
        yy = ly0 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<line x1="{x0+10}" y1="{yy}" x2="{x0+28}" y2="{yy}" stroke="{col}" stroke-width="2.2"{da}/>')
        s.append(f'<text x="{x0+34}" y="{yy+3.5}" class="note">{lbl}</text>')
    s.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Smeared Density ρ_s = ε ρ</text>')
    s.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 20 {y0+ph/2})" class="label">Normalized Δ⟨b_BD⟩</text>')

    # Right panel: Matter FLRW local epoch tracking R(t)=4/(3t^2) + discrete N=2,800 bars
    x1, pw1 = 460, 274
    epochs = [6.0, 8.0, 12.0, 18.0]
    rats_m = [0.492909, 0.495717, 0.497950, 0.499042]
    ymin1, ymax1 = 0.490, 0.502
    def qx(e): return x1 + pw1 * (e - 4.5) / 15.0
    def qy(v): return y0 + ph * (ymax1 - v) / (ymax1 - ymin1)
    s.append(f'<text x="{x1+pw1/2}" y="46" text-anchor="middle" class="sub">(b) Matter FLRW Local R(t) = 4/(3t²) Tracking</text>')
    for tv in [0.490, 0.493, 0.496, 0.499, 0.500]:
        yy = qy(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        if tv != 0.499:
            s.append(f'<text x="{x1-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.3f}</text>')
    for ev in [6, 8, 12, 18]:
        xx = qx(ev)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{ev}</text>')
    s.append(f'<line x1="{x1}" y1="{qy(0.500):.1f}" x2="{x1+pw1}" y2="{qy(0.500):.1f}" stroke="{C_RED}" stroke-width="1.5" stroke-dasharray="6,4"/>')
    ptm = " ".join(f"{qx(e):.1f},{qy(v):.1f}" for e, v in zip(epochs, rats_m))
    s.append(f'<polyline points="{ptm}" fill="none" stroke="{C_TEAL}" stroke-width="2.5"/>')
    for e, v in zip(epochs, rats_m):
        cx, cy = qx(e), qy(v)
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.2"/>')
        dx, dy = (14, -10) if e == 6.0 else ((18, 16) if e == 8.0 else ((-8, 17) if e == 12.0 else (-16, 17)))
        s.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" class="note" style="font-weight:700;">{v:.4f}</text>')
    # Callout box cleanly placed in bottom-right clear of eta0 = 6 point
    s.append(f'<rect x="{x1+56}" y="{y0+144}" width="{pw1-64}" height="52" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9" rx="3"/>')
    s.append(f'<text x="{x1+63}" y="{y0+160}" class="note" style="font-weight:700;fill:{C_NAVY};">Discrete 4D (N=2,800, ε=0.04):</text>')
    s.append(f'<text x="{x1+63}" y="{y0+175}" class="note">Matter: +9.81σ | dS₄: +5.04σ</text>')
    s.append(f'<text x="{x1+63}" y="{y0+189}" class="note">0.19% err at η₀ = 18 (ρ_s = 10⁵)</text>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Conformal Epoch η₀ (R = 12 / η₀²)</text>')
    s.append(f'<text x="{x1-39}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-39} {y0+ph/2})" class="label">Δ⟨b_BD⟩ / R(η₀)</text>')
    s.append('</svg>')
    save_fig("fig5_flrw_covariant_bdg", "".join(s))


def build_fig6_4d_thimble_and_sj_nogo():
    """Exps 120 & 123: Euclidean SJ-coupled Antichain-vs-KR no-go & 4D Coupled Lefschetz Thimble."""
    W, H = 760, 326
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="24" text-anchor="middle" class="title">Euclidean SJ Matter No-Go (Exp. 120) vs. 4D Lorentzian Lefschetz Thimble Relief (Exp. 123)</text>')

    # Left panel: Exp 120 6,000-sweep d_MM(t) trajectories from 4D & KR seeds
    x0, y0, pw, ph = 62, 56, 318, 206
    ts = [0, 1500, 6000]
    t_4d_bos216 = [4.1, 4.8, 4.91]
    t_4d_bos40  = [3.9, 3.9, 4.10]
    t_4d_fer62  = [3.7, 2.8, 2.53]
    t_kr_bos216 = [2.3, 2.4, 2.45]
    def px(t): return x0 + pw * (t / 6300.0)
    def py(d): return y0 + ph * (5.5 - d) / (5.5 - 1.8)
    s.append(f'<text x="{x0+pw/2}" y="46" text-anchor="middle" class="sub">(a) Euclidean SJ + Non-Local PT Drift (N = 36, β = 1.5)</text>')
    # Target 4D band [3.8, 4.2]
    s.append(f'<rect x="{x0}" y="{py(4.2):.1f}" width="{pw}" height="{py(3.8)-py(4.2):.1f}" fill="#DCFCE7" opacity="0.7"/>')
    s.append(f'<text x="{x0+pw*0.50:.1f}" y="{py(4.27):.1f}" text-anchor="middle" class="note" style="fill:{C_TEAL};font-weight:700;">4D target band (d_MM ≈ 4)</text>')
    for dv in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
        yy = py(dv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{x0-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{dv:.1f}</text>')
    for tv in [0, 1500, 3000, 4500, 6000]:
        xx = px(tv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{tv}</text>')

    for series, col, dash, end_lbl, dy in [
        (t_4d_bos216, C_RED, "", "4D→AC (dN=+216.5)", -8),
        (t_4d_bos40, C_AMBER, "5,3", "4D (dN=+40, Γ↓)", 13),
        (t_4d_fer62, C_BLUE, "", "4D→KR (SM dN=−62)", -9),
        (t_kr_bos216, C_GRAY, "4,3", "KR stuck (+216.5)", 13),
    ]:
        pts = " ".join(f"{px(t):.1f},{py(d):.1f}" for t, d in zip(ts, series))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.3"{da}/>')
        for t, d in zip(ts, series):
            s.append(f'<circle cx="{px(t):.1f}" cy="{py(d):.1f}" r="3.6" fill="{col}"/>')
        s.append(f'<text x="{px(6000)-4:.1f}" y="{py(series[-1])+dy:.1f}" text-anchor="end" class="note" style="fill:{col};font-weight:700;">{end_lbl}</text>')
    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">MCMC Sweeps (Exact Non-Local Involution Chain)</text>')
    s.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 20 {y0+ph/2})" class="label">Myrheim–Meyer d_MM</text>')

    # Right panel: Exp 123 Lorentzian sign relief (Real Axis vs 4D Lefschetz Thimble + N=6 Smearing)
    x1, pw1 = 446, 290
    cats = ["N=6 Exact\n(ε=1→0.15)", "4D Coupled\nFresnel", "4D Quartic\n(λ=0.50)", "4D BDG\nAniso. Q4"]
    real_s = [0.0728, 0.0196, 0.0128, 0.0078]
    thim_s = [0.9919, 1.0000, 0.9921, 0.9304]
    boosts = ["13.6×", "51.0×", "77.6×", "120×"]
    def ry(v): return y0 + ph * (1.28 - v) / 1.28
    s.append(f'<text x="{x1+pw1/2}" y="46" text-anchor="middle" class="sub">(b) Lorentzian Phase Coherence |⟨e^(iθ)⟩| Relief</text>')
    for tv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = ry(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{x1-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:.1f}</text>')
    gw = pw1 / len(cats)
    bw = 22
    for i, (cat, rv, tv, bst) in enumerate(zip(cats, real_s, thim_s, boosts)):
        cx = x1 + (i + 0.5) * gw
        yr, yt = ry(rv), ry(tv)
        s.append(f'<rect x="{cx-bw-2:.1f}" y="{yr:.1f}" width="{bw}" height="{max(2.0, ry(0)-yr):.1f}" fill="{C_RED}" rx="1.5"/>')
        s.append(f'<rect x="{cx+2:.1f}" y="{yt:.1f}" width="{bw}" height="{ry(0)-yt:.1f}" fill="{C_TEAL}" rx="1.5"/>')
        s.append(f'<text x="{cx+bw/2+2:.1f}" y="{yt-5:.1f}" text-anchor="middle" class="note" style="fill:{C_TEAL};font-weight:700;">{bst}</text>')
        parts = cat.split("\n")
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+15}" text-anchor="middle" class="tick">{parts[0]}</text>')
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+28}" text-anchor="middle" class="tick">{parts[1]}</text>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<rect x="{x1+8}" y="{y0+7}" width="10" height="10" fill="{C_RED}" rx="1.5"/>')
    s.append(f'<text x="{x1+22}" y="{y0+16}" class="note">Unsmeared / Real axis</text>')
    s.append(f'<rect x="{x1+142}" y="{y0+7}" width="10" height="10" fill="{C_TEAL}" rx="1.5"/>')
    s.append(f'<text x="{x1+156}" y="{y0+16}" class="note">Smeared / 4D Thimble</text>')
    s.append(f'<text x="{x1-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-36} {y0+ph/2})" class="label">Average Sign |⟨e^(iθ)⟩|</text>')
    s.append('</svg>')
    save_fig("fig6_4d_thimble_and_sj_nogo", "".join(s))


def build_fig7_2026_cascade_and_bayesian():
    """Exps 121 & 124: Downstream Mirror BBN/Burnout Cascade & 24-pt Bayesian Evidence ln B_10."""
    W, H = 760, 326
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="24" text-anchor="middle" class="title">ACT-Safe Mirror-Brane Cascade (Exp. 121) &amp; 24-Point MCMC Bayesian Evidence (Exp. 124)</text>')

    # Left panel: Mirror He-4 Y'_p (%) and 1 M_sun Mirror-star burnout tau'_MS (Gyr) vs x
    x0, y0, pw, ph = 60, 56, 282, 206
    xs_c = [0.267, 0.300, 0.320, 0.465, 0.570]
    yps  = [66.0, 63.4, 61.8, 52.0, 46.0]
    taus = [0.223, 0.301, 0.357, 0.980, 1.725]
    def px(x): return x0 + pw * (x - 0.24) / 0.36
    def py_y(v): return y0 + ph * (72.0 - v) / 32.0  # 40..72 %
    def py_t(v): return y0 + ph * (2.0 - v) / 2.0    # 0..2.0 Gyr

    s.append(f'<text x="{x0+pw/2}" y="46" text-anchor="middle" class="sub">(a) Mirror He-4 Y′_p &amp; 1 M_sun Burnout τ′_MS</text>')
    # ACT-safe shaded zone x <= 0.32
    s.append(f'<rect x="{x0}" y="{y0}" width="{px(0.32)-x0:.1f}" height="{ph}" fill="#DCFCE7" opacity="0.55"/>')
    s.append(f'<line x1="{px(0.32):.1f}" y1="{y0}" x2="{px(0.32):.1f}" y2="{y0+ph}" stroke="{C_TEAL}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    s.append(f'<text x="{px(0.32)-4:.1f}" y="{y0+15}" text-anchor="end" class="note" style="fill:{C_TEAL};font-weight:700;">ACT-safe</text>')

    for tv in [44, 52, 60, 68]:
        yy = py_y(tv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{x0-7}" y="{yy+4:.1f}" text-anchor="end" class="tick" style="fill:{C_BLUE};">{tv}%</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        yy = py_t(tv)
        s.append(f'<text x="{x0+pw+5}" y="{yy+4:.1f}" text-anchor="start" class="tick" style="fill:{C_AMBER};">{tv:.1f}</text>')
    for xv in [0.25, 0.30, 0.40, 0.50, 0.57]:
        xx = px(xv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.6"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{xv:.2f}</text>')

    pts_y = " ".join(f"{px(x):.1f},{py_y(v):.1f}" for x, v in zip(xs_c, yps))
    pts_t = " ".join(f"{px(x):.1f},{py_t(v):.1f}" for x, v in zip(xs_c, taus))
    s.append(f'<polyline points="{pts_y}" fill="none" stroke="{C_BLUE}" stroke-width="2.4"/>')
    s.append(f'<polyline points="{pts_t}" fill="none" stroke="{C_AMBER}" stroke-width="2.4" stroke-dasharray="6,3"/>')
    for x, vy, vt in zip(xs_c, yps, taus):
        s.append(f'<circle cx="{px(x):.1f}" cy="{py_y(vy):.1f}" r="4.0" fill="{C_BLUE}" stroke="#FFFFFF" stroke-width="1"/>')
        s.append(f'<circle cx="{px(x):.1f}" cy="{py_t(vt):.1f}" r="4.0" fill="{C_AMBER}" stroke="#FFFFFF" stroke-width="1"/>')
    s.append(f'<text x="{px(0.320)+8:.1f}" y="{py_y(63.4)-4:.1f}" class="note" style="fill:{C_BLUE};font-weight:700;">Y′_p = 63.4%</text>')
    s.append(f'<text x="{px(0.320)+8:.1f}" y="{py_t(0.301)+13:.1f}" class="note" style="fill:{C_AMBER};font-weight:700;">τ′ = 301 Myr</text>')
    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Mirror Temperature Ratio x = T′ / T</text>')
    s.append(f'<text x="16" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 16 {y0+ph/2})" class="label" style="fill:{C_BLUE};">Mirror He-4 Y′_p (%)</text>')
    s.append(f'<text x="{x0+pw+34}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(90 {x0+pw+34} {y0+ph/2})" class="label" style="fill:{C_AMBER};">Burnout τ′_MS (Gyr)</text>')

    # Right panel: 24-pt Bayesian Evidence ln B_10 (4-chain MCMC, all R-hat < 1.008)
    x1, pw1 = 472, 268
    models = ["ΛCDM\n(3p ref)", "Free Mirror\n(5p)", "Mirror x=0.30\n(4p)", "w₀wₐCDM\n(5p)"]
    lnBs   = [0.00, -0.76, -1.45, -1.53]
    cols   = [C_NAVY, C_TEAL, C_BLUE, C_AMBER]
    def ry(v): return y0 + ph * (0.45 - v) / 2.45  # -2.00 .. +0.45
    s.append(f'<text x="{x1+pw1/2}" y="46" text-anchor="middle" class="sub">(b) 24-pt MCMC Bayesian Evidence ln B₁₀ (+ SNe)</text>')
    for tv in [-2.0, -1.5, -1.0, -0.5, 0.0]:
        yy = ry(tv)
        col_g = "#475569" if tv == 0.0 else C_LIGHT
        sw_g = "1.2" if tv == 0.0 else "0.7"
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{col_g}" stroke-width="{sw_g}"/>')
        s.append(f'<text x="{x1-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:+.1f}</text>')
    gw = pw1 / len(models)
    bw = 40
    y_z = ry(0.0)
    for i, (ml, val, col) in enumerate(zip(models, lnBs, cols)):
        cx = x1 + (i + 0.5) * gw
        yv = ry(val)
        if abs(val) > 1e-4:
            s.append(f'<rect x="{cx-bw/2:.1f}" y="{y_z:.1f}" width="{bw}" height="{yv-y_z:.1f}" fill="{col}" rx="2"/>')
            s.append(f'<text x="{cx:.1f}" y="{yv+14:.1f}" text-anchor="middle" class="note" style="fill:{col};font-weight:700;">{val:+.2f}</text>')
        else:
            s.append(f'<rect x="{cx-bw/2:.1f}" y="{y_z-3:.1f}" width="{bw}" height="6" fill="{col}" rx="1"/>')
            s.append(f'<text x="{cx:.1f}" y="{y_z-8:.1f}" text-anchor="middle" class="note" style="fill:{col};font-weight:700;">0.00</text>')
        parts = ml.split("\n")
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+15}" text-anchor="middle" class="tick">{parts[0]}</text>')
        s.append(f'<text x="{cx:.1f}" y="{y0+ph+28}" text-anchor="middle" class="tick">{parts[1]}</text>')
    s.append(f'<text x="{x1+pw1-6}" y="{y0+16}" text-anchor="end" class="note" style="fill:{C_TEAL};font-weight:700;">All R-hat &lt; 1.008; P(N_idr&lt;0.134)=100%</text>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1-38}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-38} {y0+ph/2})" class="label">Bayes Factor ln B₁₀</text>')
    s.append('</svg>')
    save_fig("fig7_2026_cascade_and_bayesian", "".join(s))


def build_fig8_weyl_and_lorentzian_kr():
    """Exps 125 & 127: Non-conformally-flat 4D Weyl BDG null decay + Bilayer vs 3-Layer KR escape."""
    W, H = 760, 326
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="24" text-anchor="middle" class="title">Weyl-Curved 4D BDG Null Proof (Exp. 125) &amp; Bilayer vs. 3-Layer KR Lorentzian Escape (Exp. 127)</text>')

    # Left panel: Log-log |Delta<b>|/scale vs rho_s across Vacuum GW, Null Dust, Schwarzschild Type D
    x0, y0, pw, ph = 68, 56, 318, 206
    # x: log10(rho_s) in [3.8, 8.2], y: log10(|Delta|/scale) in [-5.6, -0.6]
    def px(r): return x0 + pw * (math.log10(r) - 3.7) / 4.6
    def py(v): return y0 + ph * (-0.5 - math.log10(v)) / 5.1

    s.append(f'<text x="{x0+pw/2}" y="46" text-anchor="middle" class="sub">(a) Non-Conformally-Flat R = 0 Null Scaling (Exp. 125)</text>')
    for lv, lbl in [(-1, "10⁻¹"), (-2, "10⁻²"), (-3, "10⁻³"), (-4, "10⁻⁴"), (-5, "10⁻⁵")]:
        yy = y0 + ph * (-0.5 - lv) / 5.1
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x0-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{lbl}</text>')
    for lr, lbl in [(4, "10⁴"), (5, "10⁵"), (6, "10⁶"), (7, "10⁷"), (8, "10⁸")]:
        xx = x0 + pw * (lr - 3.7) / 4.6
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{lbl}</text>')

    # Reference slope -1/2 dashed line
    s.append(f'<line x1="{px(1e4):.1f}" y1="{py(1e-2):.1f}" x2="{px(1e8):.1f}" y2="{py(1e-4):.1f}" stroke="#64748B" stroke-width="1.3" stroke-dasharray="5,4"/>')
    s.append(f'<text x="{px(3e6):.1f}" y="{py(1.1e-3):.1f}" class="note" style="fill:#475569;">slope −1/2</text>')

    # Exact Exp 125 series: (rho_s, |Delta b|/scale)
    gw_weak = [(1e4, 3.922e-3), (1e6, 4.03e-4), (1e8, 4.04e-5)]
    gw_str  = [(1e4, 5.049e-2), (1e6, 6.117e-3), (1e8, 6.245e-4)]
    nd_weak = [(1e4, 1.488e-3), (1e6, 7.45e-5), (1e8, 6.74e-6)]
    sch_d   = [(1e4, 3.044e-3), (1e5, 1.250e-3), (1e6, 4.849e-4)]

    for series, col, dash in [
        (gw_str, C_RED, ""),
        (gw_weak, C_BLUE, ""),
        (sch_d, C_AMBER, "4,3"),
        (nd_weak, C_TEAL, ""),
    ]:
        pts = " ".join(f"{px(r):.1f},{py(v):.1f}" for r, v in series)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for r, v in series:
            s.append(f'<circle cx="{px(r):.1f}" cy="{py(v):.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')

    # Legend in clean white box in bottom-left with extra y-headroom, or top-right wide-open space:
    # Top-right above red line (rho_s >= 3e5, y >= 2e-2) is completely empty!
    lx0, ly0 = x0 + 132, y0 + 8
    s.append(f'<rect x="{lx0-4}" y="{ly0-4}" width="184" height="68" fill="#FFFFFF" fill-opacity="0.92" stroke="{C_LIGHT}" stroke-width="0.8" rx="3"/>')
    for idx, (lbl, col, dash) in enumerate([
        ("Vacuum GW strong (+2,−2, ω=1.41)", C_RED, ""),
        ("Vacuum GW weak (+1,−1, C≠0)", C_BLUE, ""),
        ("Schwarzschild Type D (K=48M²/r⁶)", C_AMBER, "4,3"),
        ("Null Dust NEC (−1,−1, R_uu=+2)", C_TEAL, ""),
    ]):
        yy = ly0 + 8 + idx * 15
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<line x1="{lx0+2}" y1="{yy}" x2="{lx0+16}" y2="{yy}" stroke="{col}" stroke-width="2.1"{da}/>')
        s.append(f'<text x="{lx0+20}" y="{yy+3.2}" class="note">{lbl}</text>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Smeared Density ρ_s = ε ρ</text>')
    s.append(f'<text x="18" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 18 {y0+ph/2})" class="label">|Δ⟨b_BD⟩| / Curvature Scale</text>')

    # Right panel: Exact Bilayer cancellation band vs 3-Layer KR N=16, 24, 32 (Exp 127)
    x1, pw1 = 450, 290
    # x: beta * eps^{3/2} in [0.0, 3.05], y: exponent gamma in [-2.2, +0.9]
    def qx(x): return x1 + pw1 * x / 3.05
    def qy(v): return y0 + ph * (0.90 - v) / 3.10

    s.append(f'<text x="{x1+pw1/2}" y="46" text-anchor="middle" class="sub">(b) Bilayer Band vs. 3-Layer KR Escape (Exp. 127)</text>')
    # Shade exact Bilayer super-exponential killing band (1.2825, 2.5651)
    s.append(f'<rect x="{qx(1.2825):.1f}" y="{y0}" width="{qx(2.5651)-qx(1.2825):.1f}" height="{ph}" fill="#FEE2E2" opacity="0.55"/>')
    s.append(f'<text x="{qx(1.9238):.1f}" y="{y0+15}" text-anchor="middle" class="note" style="fill:{C_RED};font-weight:700;">Bilayer γ &lt; 0 band</text>')

    for tv in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5]:
        yy = qy(tv)
        col_g = "#475569" if tv == 0.0 else C_LIGHT
        sw_g = "1.2" if tv == 0.0 else "0.7"
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{col_g}" stroke-width="{sw_g}"/>')
        s.append(f'<text x="{x1-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:+.1f}</text>')
    for xv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        xx = qx(xv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    # Smooth analytic Bilayer curve ln(2 |cos(2/sqrt(6) x)|) clipped at -2.2
    bi_pts_L, bi_pts_R = [], []
    for k in range(151):
        xv = 3.0 * k / 150.0
        val = math.log(max(2.0 * abs(math.cos(2.0 / math.sqrt(6.0) * xv)), 1e-12))
        if val >= -2.15:
            if xv < 1.9238:
                bi_pts_L.append(f"{qx(xv):.1f},{qy(val):.1f}")
            else:
                bi_pts_R.append(f"{qx(xv):.1f},{qy(val):.1f}")
    s.append(f'<polyline points="{" ".join(bi_pts_L)}" fill="none" stroke="{C_NAVY}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    s.append(f'<polyline points="{" ".join(bi_pts_R)}" fill="none" stroke="{C_NAVY}" stroke-width="2.2" stroke-dasharray="5,3"/>')

    # Exact Exp 127 row-factorized 3-layer KR curves (eps = 0.50)
    xg = [0.0, 0.50, 1.00, 1.283, 1.600, 1.924, 2.250, 2.565, 3.000]
    kr16 = [0.752, 0.351, 0.467, 0.344, 0.259, -1.699, 0.372, 0.308, 0.424]
    kr24 = [0.712, 0.492, 0.455, 0.442, 0.383,  0.057, 0.451, 0.315, 0.375]
    kr32 = [0.699, 0.584, 0.442, 0.432, 0.441,  0.420, 0.441, 0.275, 0.316]

    for series, col in [(kr16, C_TEAL), (kr24, C_AMBER), (kr32, C_RED)]:
        pts = " ".join(f"{qx(x):.1f},{qy(v):.1f}" for x, v in zip(xg, series))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for x, v in zip(xg, series):
            s.append(f'<circle cx="{qx(x):.1f}" cy="{qy(v):.1f}" r="3.0" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>')

    # Legend in bottom-left empty space (y < -0.5, x < 1.2)
    ly1 = y0 + 136
    for idx, (lbl, col, dash) in enumerate([
        ("Exact Bilayer (all N)", C_NAVY, "5,3"),
        ("3-Lyr KR N=16 (2³²)", C_TEAL, ""),
        ("3-Lyr KR N=24 (2⁷²)", C_AMBER, ""),
        ("3-Lyr KR N=32 (2¹²⁸)", C_RED, ""),
    ]):
        yy = ly1 + idx * 15
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<line x1="{x1+6}" y1="{yy}" x2="{x1+20}" y2="{yy}" stroke="{col}" stroke-width="2.1"{da}/>')
        s.append(f'<text x="{x1+24}" y="{yy+3.5}" class="note">{lbl}</text>')

    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Coupling x = β ε^(3/2)</text>')
    s.append(f'<text x="{x1-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-36} {y0+ph/2})" class="label">Exponent γ = ln|Z|/(N₁N₂)</text>')
    s.append('</svg>')
    save_fig("fig8_weyl_and_lorentzian_kr", "".join(s))


def build_fig9_starobinsky_rg_condensation():
    """Exps 128-131: (a) 10-geometry time-symmetric E_sym = Q2^sym + R_RG^sym at N=256 (log scale);
    (b) Independent Alexandrov P(k) interval spectrum of HREX emergent 4D & KR-melted posets (N=96)."""
    W, H = 760, 340
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="23" text-anchor="middle" class="title">Time-Symmetric Starobinsky + Multi-Scale RG Action &amp; Spontaneous 4D Condensation (Exps. 128–131)</text>')

    # Left panel: Horizontal log-scale bar chart of E_sym at N = 256 (Exp 130 Module 1)
    x0, y0, pw, ph = 86, 56, 286, 224
    s.append(f'<text x="{x0 + pw/2}" y="45" text-anchor="middle" class="sub">(a) 10-Geometry E_sym at N = 256 (Log Scale)</text>')

    geoms = [
        ("4D-Flat", 76.2, C_TEAL),
        ("4D-dS₄", 83.8, C_BLUE),
        ("Anti", 92.7, C_GRAY),
        ("1D", 94.5, C_GRAY),
        ("5D", 107.3, C_GRAY),
        ("2D", 249.0, C_AMBER),
        ("3D", 312.3, C_AMBER),
        ("KR", 4201.4, C_RED),
        ("Bilayer", 6384.2, C_RED),
        ("4-Layer", 10503.7, C_RED),
    ]
    lmin, lmax = 1.5, 4.72  # 10^1.5 = 31.6 to 10^4.72 = 52480 (clean margin for 10,504 label)
    def lx(v): return x0 + pw * (math.log10(v) - lmin) / (lmax - lmin)

    for p10, lbl in [(2, "10²"), (3, "10³"), (4, "10⁴")]:
        xx = lx(10 ** p10)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.9"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{lbl}</text>')
    # Vertical highlight line at 4D-Flat minimum
    x4d = lx(76.2)
    s.append(f'<line x1="{x4d:.1f}" y1="{y0}" x2="{x4d:.1f}" y2="{y0+ph}" stroke="{C_TEAL}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    row_h = ph / len(geoms)
    bh = row_h * 0.62
    for idx, (g, val, col) in enumerate(geoms):
        cy = y0 + (idx + 0.5) * row_h
        bw = max(4.0, lx(val) - x0)
        fw = "700" if g in ("4D-Flat", "4D-dS₄") else "400"
        s.append(f'<rect x="{x0}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="2" opacity="0.90"/>')
        s.append(f'<text x="{x0-7}" y="{cy+3.8:.1f}" text-anchor="end" class="tick" style="font-weight:{fw};">{g}</text>')
        v_txt = f"{val:,.0f}" if val >= 1000 else f"{val:.1f}"
        extra = " (#1)" if g == "4D-Flat" else (" (55×)" if g == "KR" else (" (4.1×)" if g == "3D" else ""))
        s.append(f'<text x="{x0 + bw + 4:.1f}" y="{cy+3.5:.1f}" class="note" style="font-weight:{fw};fill:{col if g in ("4D-Flat","KR") else "#334155"};">{v_txt}{extra}</text>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0 + pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Covariant Action E_sym = Q₂ˢʸᵐ + R_RGˢʸᵐ</text>')

    # Right panel: Independent Alexandrov k-Interval Spectrum P(k) at N = 96 (Exp 131 Test 1)
    x1, pw1 = 442, 298
    s.append(f'<text x="{x1 + pw1/2}" y="45" text-anchor="middle" class="sub">(b) Emergent Alexandrov P(k) Audit (N = 96, Exp. 131)</text>')
    # y in [0, 0.85]
    ymax = 0.85
    def ry(v): return y0 + ph * (ymax - v) / ymax
    def rx(k): return x1 + 22 + (pw1 - 44) * (k / 5.0)

    for tv in [0.0, 0.2, 0.4, 0.6, 0.8]:
        yy = ry(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x1-7}" y="{yy+3.8:.1f}" text-anchor="end" class="tick">{tv:.1f}</text>')
    k_labels = ["k=0", "k=1", "k=2", "k=3", "k=4", "k≥5"]
    for k, kl in enumerate(k_labels):
        xx = rx(k)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{kl}</text>')

    curves = [
        ("REF 4D Minkowski",       [0.719, 0.129, 0.059, 0.032, 0.017, 0.044], C_NAVY,  "5,3", 2.4),
        ("HREX 4D-seed (JSD=.002)",[0.727, 0.155, 0.044, 0.027, 0.017, 0.030], C_TEAL,  "",    2.3),
        ("HREX KR→4D (JSD=.010)",  [0.756, 0.135, 0.065, 0.030, 0.009, 0.005], C_BLUE,  "",    2.1),
        ("REF 3D Minkowski",       [0.413, 0.168, 0.098, 0.069, 0.050, 0.203], C_AMBER, "3,2", 1.8),
        ("REF 3-Layer KR",         [0.668, 0.000, 0.000, 0.000, 0.001, 0.331], C_RED,   "2,2", 1.9),
    ]
    for lbl, vals, col, dash, sw in curves:
        pts = " ".join(f"{rx(k):.1f},{ry(v):.1f}" for k, v in enumerate(vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for k, v in enumerate(vals):
            r_pt = 3.2 if not dash else 2.4
            s.append(f'<circle cx="{rx(k):.1f}" cy="{ry(v):.1f}" r="{r_pt}" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Clean white legend card in upper-right empty space (k = 1.6..5, y = 0.42..0.82)
    lx0, ly0, lw, lh = x1 + 108, y0 + 8, 182, 86
    s.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_LIGHT}" stroke-width="0.9" rx="3"/>')
    for idx, (lbl, _, col, dash, sw) in enumerate(curves):
        yy = ly0 + 13 + idx * 15.5
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<line x1="{lx0+7}" y1="{yy:.1f}" x2="{lx0+24}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"{da}/>')
        s.append(f'<text x="{lx0+29}" y="{yy+3.5:.1f}" class="note">{lbl}</text>')

    # Callout box noting zero-hysteresis N=96 HREX convergence
    s.append(f'<text x="{x1 + pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Alexandrov Interval Cardinality k (N_k / N_rel)</text>')
    s.append(f'<text x="{x1-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-36} {y0+ph/2})" class="label">Abundance P(k)</text>')
    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append('</svg>')
    save_fig("fig9_starobinsky_rg_4d_condensation", "".join(s))


def build_fig10_hauptvermutung_embedding():
    """Exps 132-134: (a) 10-geometry 4-term action E_4D at N=256 (4D-Flat=3.6, 4D-dS4=11.8 crushing all 8 rivals);
    (b) Direct 4D Minkowski causal-embedding faithfulness F_bal(4D) ladder across N=64, 96, 128 (100% unique cones!)."""
    W, H = 760, 345
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="23" text-anchor="middle" class="title">4-Term Covariant 4D Gravity &amp; Direct Minkowski Embedding Hauptvermutung Audit (Exps. 132–134)</text>')

    # Left panel: 10-geometry E_4D at N=256 (log scale from 1 to 10^5)
    x0, y0, pw, ph = 86, 56, 286, 228
    s.append(f'<text x="{x0 + pw/2}" y="45" text-anchor="middle" class="sub">(a) 4-Term Action E₄D at N = 256 (Log Scale)</text>')

    geoms = [
        ("4D-Flat", 3.6, C_TEAL),
        ("4D-dS₄", 11.8, C_BLUE),
        ("5D", 57.8, C_GRAY),
        ("1D", 94.5, C_GRAY),
        ("3D", 222.5, C_AMBER),
        ("2D", 231.0, C_AMBER),
        ("Anti", 476.7, C_AMBER),
        ("KR", 4344.2, C_RED),
        ("Bilayer", 6567.1, C_RED),
        ("4-Layer", 10586.4, C_RED),
    ]
    lmin, lmax = 0.0, 5.15  # 1 to 141,000 for clean right-side labels
    def lx(v): return x0 + pw * (math.log10(max(v, 1.0)) - lmin) / (lmax - lmin)

    for p10, lbl in [(0, "1"), (1, "10"), (2, "10²"), (3, "10³"), (4, "10⁴")]:
        xx = lx(10 ** p10)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.9"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{lbl}</text>')
    x4d = lx(3.6)
    s.append(f'<line x1="{x4d:.1f}" y1="{y0}" x2="{x4d:.1f}" y2="{y0+ph}" stroke="{C_TEAL}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    row_h = ph / len(geoms)
    bh = row_h * 0.62
    for idx, (g, val, col) in enumerate(geoms):
        cy = y0 + (idx + 0.5) * row_h
        bw = max(5.0, lx(val) - x0)
        fw = "700" if g in ("4D-Flat", "4D-dS₄") else "400"
        s.append(f'<rect x="{x0}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="2" opacity="0.90"/>')
        s.append(f'<text x="{x0-7}" y="{cy+3.8:.1f}" text-anchor="end" class="tick" style="font-weight:{fw};">{g}</text>')
        v_txt = f"{val:,.0f}" if val >= 1000 else f"{val:.1f}"
        extra = " (#1)" if g == "4D-Flat" else (" (16×)" if g == "5D" else (" (62×)" if g == "3D" else (" (1,207×)" if g == "KR" else "")))
        s.append(f'<text x="{x0 + bw + 4:.1f}" y="{cy+3.5:.1f}" class="note" style="font-weight:{fw};fill:{col if g in ("4D-Flat","KR") else "#334155"};">{v_txt}{extra}</text>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0 + pw/2}" y="{y0+ph+36}" text-anchor="middle" class="label">E₄D = Q₂ˢʸᵐ + R_RGˢʸᵐ + 1.5 L_cone − 1.5 C_Alex</text>')

    # Right panel: Grouped bar chart of Direct 4D Minkowski Embedding Faithfulness F_bal(4D) across N = 64, 96, 128!
    x1, pw1 = 442, 298
    s.append(f'<text x="{x1 + pw1/2}" y="45" text-anchor="middle" class="sub">(b) Direct R¹˒³ Embedding Faithfulness F_bal(4D)</text>')
    ymin, ymax = 80.0, 102.0
    def ry(v): return y0 + ph * (ymax - v) / (ymax - ymin)

    for tv in [80, 85, 90, 95, 100]:
        yy = ry(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.9"/>')
        s.append(f'<text x="{x1-7}" y="{yy+3.8:.1f}" text-anchor="end" class="tick">{tv}%</text>')

    # Groups: N=64, N=96, N=128
    groups = [
        ("N = 64",  [88.01, 97.30, 99.23, 99.54]),
        ("N = 96",  [85.36, 94.46, 95.97, 99.10]),
        ("N = 128", [84.43, 92.89, 95.71, 98.71]),
    ]
    bar_cols = [C_RED, C_AMBER, C_TEAL, C_NAVY]
    bar_lbls = ["REF 3-Layer KR", "Exp. 132 KR→4D (+L_cone)", "Exp. 134 KR→4D (4-Term, 100% uniq)", "REF True 4D Minkowski"]
    gw = pw1 / len(groups)
    bw = 17.5
    gap = 3.0
    tot_w = 4 * bw + 3 * gap
    for gi, (glbl, vals) in enumerate(groups):
        gx = x1 + (gi + 0.5) * gw - tot_w / 2.0
        for bi, (val, col) in enumerate(zip(vals, bar_cols)):
            bx = gx + bi * (bw + gap)
            by = ry(val)
            bh_v = ry(ymin) - by
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh_v:.1f}" fill="{col}" rx="1.8" opacity="0.92"/>')
            if bi in (0, 2):
                s.append(f'<text x="{bx + bw/2:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" class="note" style="font-size:8.6px;font-weight:700;fill:{col};">{val:.1f}</text>')
        s.append(f'<text x="{x1 + (gi + 0.5) * gw:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick" style="font-weight:700;">{glbl}</text>')

    # Legend in bottom-right / bottom-center below x-axis? No, place clean white card at bottom of right panel? Wait: y=80..84 is occupied by bars!
    # Put clean compact 2x2 legend right above the plot? No, ymax=102 -> raise ymax=107.5 so top strip 100.5..107 holds a crisp 2x2 legend with ZERO bar overlap!
    s2 = []
    ymax_new = 108.5
    def ry2(v): return y0 + ph * (ymax_new - v) / (ymax_new - ymin)
    # Rebuild right panel cleanly with ymax_new = 108.5
    idx_cut = next(i for i, item in enumerate(s) if "(b) Direct R" in item)
    s = s[:idx_cut]
    s.append(f'<text x="{x1 + pw1/2}" y="45" text-anchor="middle" class="sub">(b) Direct R¹˒³ Embedding Faithfulness F_bal(4D)</text>')
    for tv in [80, 85, 90, 95, 100]:
        yy = ry2(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.9"/>')
        s.append(f'<text x="{x1-7}" y="{yy+3.8:.1f}" text-anchor="end" class="tick">{tv}%</text>')
    for gi, (glbl, vals) in enumerate(groups):
        gx = x1 + (gi + 0.5) * gw - tot_w / 2.0
        for bi, (val, col) in enumerate(zip(vals, bar_cols)):
            bx = gx + bi * (bw + gap)
            by = ry2(val)
            bh_v = ry2(ymin) - by
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh_v:.1f}" fill="{col}" rx="1.8" opacity="0.92"/>')
            if bi in (0, 2, 3):
                dy = -3.5 if bi != 3 else -3.5
                s.append(f'<text x="{bx + bw/2:.1f}" y="{by + dy:.1f}" text-anchor="middle" class="note" style="font-size:8.4px;font-weight:700;fill:{col};">{val:.1f}</text>')
        s.append(f'<text x="{x1 + (gi + 0.5) * gw:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick" style="font-weight:700;">{glbl}</text>')

    # Crisp 2x2 legend box in top empty band (y = 102..108)
    s.append(f'<rect x="{x1+6}" y="{y0+5}" width="{pw1-12}" height="34" fill="#FFFFFF" fill-opacity="0.96" stroke="{C_LIGHT}" stroke-width="0.9" rx="3"/>')
    leg_short = ["REF 3-Layer KR", "Exp. 132 (+L_cone)", "Exp. 134 (4-Term KR→4D)", "REF True 4D"]
    coords_leg = [(x1+12, y0+17), (x1+144, y0+17), (x1+12, y0+31), (x1+144, y0+31)]
    for (lx_c, ly_c), col, lbl in zip(coords_leg, bar_cols, leg_short):
        s.append(f'<rect x="{lx_c}" y="{ly_c-7.5:.1f}" width="9" height="9" fill="{col}" rx="1.5"/>')
        s.append(f'<text x="{lx_c+13}" y="{ly_c:.1f}" class="note" style="font-size:9.0px;">{lbl}</text>')

    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1 + pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Causal-Set Cardinality N (Zero Coordinates in MCMC)</text>')
    s.append(f'<text x="{x1-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-36} {y0+ph/2})" class="label">4D Faithfulness F_bal(4D)</text>')
    s.append('</svg>')
    save_fig("fig10_hauptvermutung_4d_embedding", "".join(s))


def build_fig11_curvature_matter_qft():
    """Exp 135: 3-panel summary of (a) Dynamical Einstein-Hilbert curvature response (-beta_EH * S_BD^sym) at N=64, 96;
    (b) Live 1-loop SJ matter backreaction & non-perturbative Dvali species bound (N=48, g_G=1 vs g_G=5 HREX);
    (c) Emergent 4D massless QFT Wightman propagator Re[W_SJ(r)] ~ 1/sigma = r^{-2} on Exp 134 KR->4D (N=128)."""
    W, H = 780, 325
    s = [svg_header(W, H)]
    s.append(f'<text x="{W/2}" y="22" text-anchor="middle" class="title" style="font-size:13.2px;">Dynamical Curvature, Live SJ Matter &amp; Emergent 4D QFT on KR→4D Spacetime (Exp. 135)</text>')

    y0, ph = 56, 206

    # -------- Panel (a): Dynamical EH Curvature Response <S_BD^sym>(beta_EH) --------
    x0, pw0 = 54, 198
    s.append(f'<text x="{x0+pw0/2}" y="44" text-anchor="middle" class="sub">(a) EH Curvature (N=64, 96)</text>')
    bmin, bmax = -2.3, 3.3
    smin, smax = -14.0, 23.0
    def ax0(b): return x0 + pw0 * (b - bmin) / (bmax - bmin)
    def ay0(v): return y0 + ph * (smax - v) / (smax - smin)

    for tv in [-10, 0, 10, 20]:
        yy = ay0(tv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw0}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x0-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tv:+d}</text>')
    for bv in [-2, -1, 0, 1, 2, 3]:
        xx = ax0(bv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+15}" text-anchor="middle" class="tick">{bv:+d}</text>')
    s.append(f'<line x1="{x0}" y1="{ay0(0):.1f}" x2="{x0+pw0}" y2="{ay0(0):.1f}" stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="3,2"/>')

    betas = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    s64 = [-10.64, -2.53, -1.31, 2.87, 5.77, 11.06]
    s96 = [-3.43, 1.99, 5.25, 9.97, 13.65, 19.34]
    for vals, col in [(s96, C_TEAL), (s64, C_BLUE)]:
        pts = " ".join(f"{ax0(b):.1f},{ay0(v):.1f}" for b, v in zip(betas, vals))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for b, v in zip(betas, vals):
            s.append(f'<circle cx="{ax0(b):.1f}" cy="{ay0(v):.1f}" r="3.1" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Clean legend box top-left of Panel (a)
    s.append(f'<rect x="{x0+5}" y="{y0+5}" width="118" height="34" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_LIGHT}" stroke-width="0.8" rx="2.5"/>')
    s.append(f'<line x1="{x0+10}" y1="{y0+16}" x2="{x0+24}" y2="{y0+16}" stroke="{C_TEAL}" stroke-width="2.2"/>')
    s.append(f'<text x="{x0+28}" y="{y0+19.5}" class="note" style="font-size:8.6px;">N=96 (χ=+4.39, R²=.995)</text>')
    s.append(f'<line x1="{x0+10}" y1="{y0+30}" x2="{x0+24}" y2="{y0+30}" stroke="{C_BLUE}" stroke-width="2.2"/>')
    s.append(f'<text x="{x0+28}" y="{y0+33.5}" class="note" style="font-size:8.6px;">N=64 (χ=+3.93, R²=.963)</text>')
    s.append(f'<text x="{x0+pw0-5}" y="{y0+ph-7}" text-anchor="end" class="note" style="font-size:8.3px;fill:{C_TEAL};font-weight:700;">F(4D)=96–99%, 100% uniq</text>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw0}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw0/2}" y="{y0+ph+34}" text-anchor="middle" class="label">EH Coupling β_EH</text>')
    s.append(f'<text x="{x0-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x0-36} {y0+ph/2})" class="label">Mean Action ⟨S_BDˢʸᵐ⟩</text>')

    # -------- Panel (b): Live 1-Loop SJ Matter & Dvali Species Bound (N=48) --------
    x1, pw1 = 308, 204
    s.append(f'<text x="{x1+pw1/2}" y="44" text-anchor="middle" class="sub">(b) Live SJ Matter &amp; Species Bound</text>')
    dmin, dmax = -100.0, 640.0
    imin, imax = -3.0, 69.0  # Iso % of N=48 (0% to 54.2%), extra top air for legend
    def ax1(d): return x1 + pw1 * (d - dmin) / (dmax - dmin)
    def ay1(v): return y0 + ph * (imax - v) / (imax - imin)

    # Shaded stable 4D region [-62, +100] at g_G = 1
    s.append(f'<rect x="{ax1(-62):.1f}" y="{y0}" width="{ax1(100)-ax1(-62):.1f}" height="{ph}" fill="{C_TEAL}" opacity="0.10"/>')
    s.append(f'<line x1="{ax1(100):.1f}" y1="{y0}" x2="{ax1(100):.1f}" y2="{y0+ph}" stroke="{C_AMBER}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    for tv in [0, 20, 40, 60]:
        yy = ay1(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x1-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tv}%</text>')
    for dv in [-62, 0, 100, 217, 400, 600]:
        xx = ax1(dv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        lbl = "-62" if dv == -62 else ("217" if dv == 217 else str(dv))
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+15}" text-anchor="middle" class="tick" style="font-size:8.6px;">{lbl}</text>')

    dns = [-62.0, -20.0, 0.0, 20.0, 40.0, 100.0, 216.5, 350.0, 600.0]
    iso_pct = [100.0 * k / 48.0 for k in [0, 0, 0, 0, 0, 0, 14, 21, 26]]
    pts_iso = " ".join(f"{ax1(d):.1f},{ay1(p):.1f}" for d, p in zip(dns, iso_pct))
    s.append(f'<polyline points="{pts_iso}" fill="none" stroke="{C_RED}" stroke-width="2.2"/>')
    for d, p in zip(dns, iso_pct):
        col = C_TEAL if p == 0 else C_RED
        s.append(f'<circle cx="{ax1(d):.1f}" cy="{ay1(p):.1f}" r="3.2" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # g_G = 5.0 HREX KR->4D markers at -62 and +216.5 (0% evaporated, 99.7-99.9% 4D!)
    for d in [-62.0, 216.5]:
        xx, yy = ax1(d), ay1(0.0)
        s.append(f'<rect x="{xx-4:.1f}" y="{yy-4:.1f}" width="8" height="8" fill="{C_NAVY}" stroke="#FFFFFF" stroke-width="0.9" transform="rotate(45 {xx:.1f} {yy:.1f})"/>')

    # Legend box top-left of Panel (b)
    s.append(f'<rect x="{x1+4}" y="{y0+4}" width="124" height="44" fill="#FFFFFF" fill-opacity="0.96" stroke="{C_LIGHT}" stroke-width="0.8" rx="2.5"/>')
    s.append(f'<circle cx="{x1+12}" cy="{y0+14}" r="3.0" fill="{C_RED}"/>')
    s.append(f'<text x="{x1+19}" y="{y0+17.2}" class="note" style="font-size:8.0px;">g_G=1: Evap. (&gt;+100)</text>')
    s.append(f'<rect x="{x1+8.8}" y="{y0+23.8}" width="6.4" height="6.4" fill="{C_NAVY}" transform="rotate(45 {x1+12} {y0+27})"/>')
    s.append(f'<text x="{x1+19}" y="{y0+30.2}" class="note" style="font-size:8.0px;">g_G=5 HREX KR→4D (0%)</text>')
    s.append(f'<text x="{x1+8}" y="{y0+42.5}" class="note" style="font-size:7.9px;fill:{C_TEAL};font-weight:700;">SM+Mir (-62): 99.9% 4D!</text>')

    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+34}" text-anchor="middle" class="label">Matter Species dN_BF (N = 48)</text>')
    s.append(f'<text x="{x1-34}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-34} {y0+ph/2})" class="label">Evaporated Nodes (Iso/N)</text>')

    # -------- Panel (c): Emergent 4D Massless QFT Propagator Re[W_SJ(r)] (N=128, Log-Log) --------
    x2, pw2 = 568, 198
    s.append(f'<text x="{x2+pw2/2}" y="44" text-anchor="middle" class="sub">(c) Emergent 4D QFT W_SJ (N=128)</text>')
    lr_min, lr_max = -1.60, -0.48  # r in [0.025, 0.33]
    lw_min, lw_max = -2.55, -0.55  # Re(W) in [0.0028, 0.28]
    def ax2(r): return x2 + pw2 * (math.log10(r) - lr_min) / (lr_max - lr_min)
    def ay2(w): return y0 + ph * (lw_max - math.log10(max(w, 1e-4))) / (lw_max - lw_min)

    for rv, rlbl in [(0.03, "0.03"), (0.06, "0.06"), (0.10, "0.10"), (0.20, "0.20"), (0.30, "0.30")]:
        xx = ax2(rv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+15}" text-anchor="middle" class="tick" style="font-size:8.6px;">{rlbl}</text>')
    for wv, wlbl in [(0.005, "5e-3"), (0.01, "0.01"), (0.05, "0.05"), (0.10, "0.10"), (0.20, "0.20")]:
        yy = ay2(wv)
        s.append(f'<line x1="{x2}" y1="{yy:.1f}" x2="{x2+pw2}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x2-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick" style="font-size:8.6px;">{wlbl}</text>')

    # Exact continuum 4D QFT guide line: W ~ c / r^2 anchored at r=0.106, W=0.0514
    r_g = [0.055, 0.25]
    w_g = [0.0514 * (0.106 / rr) ** 2 for rr in r_g]
    s.append(f'<line x1="{ax2(r_g[0]):.1f}" y1="{ay2(w_g[0]):.1f}" x2="{ax2(r_g[1]):.1f}" y2="{ay2(w_g[1]):.1f}" stroke="#64748B" stroke-width="1.4" stroke-dasharray="4,3"/>')

    r_kr4d = [0.063, 0.106, 0.134, 0.161, 0.191, 0.234]
    w_kr4d = [0.1055, 0.0514, 0.0345, 0.0249, 0.0159, 0.0065]
    r_t4d  = [0.081, 0.130, 0.167, 0.201, 0.238]  # 6th bin 0.0003 sits below floor; show 5 clean bins
    w_t4d  = [0.0774, 0.0452, 0.0216, 0.0127, 0.0052]
    r_raw  = [0.030, 0.048, 0.060, 0.072, 0.085, 0.102]
    w_raw  = [0.1657, 0.1706, 0.1746, 0.1846, 0.1514, 0.1371]

    for rs, ws, col, dash in [(r_t4d, w_t4d, C_NAVY, "4,2"), (r_kr4d, w_kr4d, C_TEAL, ""), (r_raw, w_raw, C_RED, "")]:
        pts = " ".join(f"{ax2(r):.1f},{ay2(w):.1f}" for r, w in zip(rs, ws))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for r, w in zip(rs, ws):
            s.append(f'<circle cx="{ax2(r):.1f}" cy="{ay2(w):.1f}" r="2.9" fill="{col}" stroke="#FFFFFF" stroke-width="0.6"/>')

    # Legend box bottom-left of Panel (c) (r=0.03..0.11, W=0.003..0.025 is completely empty!)
    s.append(f'<rect x="{x2+5}" y="{y0+ph-63}" width="126" height="58" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_LIGHT}" stroke-width="0.8" rx="2.5"/>')
    c_legs = [
        (C_TEAL, "", "KR→4D (r⁻¹·⁹⁸, R²=.94)"),
        (C_NAVY, "4,2", "True 4D Minkowski"),
        (C_RED, "", "Raw KR (flat, r⁻⁰·¹²)"),
        ("#64748B", "4,3", "4D QFT 1/σ = r⁻²"),
    ]
    for idx, (col, dash, lbl) in enumerate(c_legs):
        yy = y0 + ph - 52 + idx * 13.5
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<line x1="{x2+10}" y1="{yy:.1f}" x2="{x2+24}" y2="{yy:.1f}" stroke="{col}" stroke-width="2.0"{da}/>')
        s.append(f'<text x="{x2+28}" y="{yy+3.2:.1f}" class="note" style="font-size:8.2px;">{lbl}</text>')

    s.append(f'<rect x="{x2}" y="{y0}" width="{pw2}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x2+pw2/2}" y="{y0+ph+34}" text-anchor="middle" class="label">Geodesic Distance r = √σ</text>')
    s.append(f'<text x="{x2-38}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x2-38} {y0+ph/2})" class="label">Wightman Re[W_SJ(r)]</text>')

    s.append('</svg>')
    save_fig("fig11_emergent_4d_curvature_matter_qft", "".join(s))


def build_fig12_entanglement_and_n192():
    """Exps 136-137: (a) 3-axis Sorkin-Johnston spatial quantum mutual information decay I_adj/I_far (UV-cut)
    across N=96, 128, 192 (KR->4D vs True 4D vs flat non-local Raw KR); (b) Complete 4D Minkowski Hauptvermutung
    scaling ladder from N=64 to N=192 (2^9216 KR space!) with 100% unique cones at every scale."""
    W, H = 760, 335
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="23" text-anchor="middle" class="title" style="font-size:13.6px;">Sorkin Quantum Entanglement Locality &amp; N = 192 (2⁹²¹⁶ KR Space) 4D Scale-Up (Exps. 136–137)</text>')

    y0, ph = 56, 214

    # -------- Left panel (a): 3-Axis Sorkin Mutual Information Decay I_adj / I_far (UV-cut) --------
    x0, pw0 = 64, 304
    s.append(f'<text x="{x0+pw0/2}" y="44" text-anchor="middle" class="sub">(a) 3-Axis Sorkin Mutual Info Ratio I_adj / I_far</text>')
    ymax0 = 7.8
    def ay0(v): return y0 + ph * (ymax0 - v) / ymax0

    for tv in [0, 1, 2, 3, 4, 5, 6, 7]:
        yy = ay0(tv)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw0}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tv}×</text>')
    # Non-local reference line at 1.0x
    s.append(f'<line x1="{x0}" y1="{ay0(1.0):.1f}" x2="{x0+pw0}" y2="{ay0(1.0):.1f}" stroke="{C_RED}" stroke-width="1.1" stroke-dasharray="4,3"/>')

    # Groups: N=96, N=128, N=192 -> [Raw KR, KR->4D, 4D-seed, True 4D]
    mi_groups = [
        ("N = 96",  [1.02, 4.68, 2.77, 6.67]),
        ("N = 128", [0.75, 4.66, 3.70, 4.01]),
        ("N = 192", [1.00, 2.34, 4.33, 3.17]),
    ]
    bcols = [C_RED, C_TEAL, C_BLUE, C_NAVY]
    gw = pw0 / len(mi_groups)
    bw = 17.5
    gap = 3.2
    tw = 4 * bw + 3 * gap
    for gi, (glbl, vals) in enumerate(mi_groups):
        gx = x0 + (gi + 0.5) * gw - tw / 2.0
        for bi, (val, col) in enumerate(zip(vals, bcols)):
            bx = gx + bi * (bw + gap)
            by = ay0(val)
            bh = ay0(0.0) - by
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="1.8" opacity="0.92"/>')
            if bi in (0, 1, 2):
                s.append(f'<text x="{bx+bw/2:.1f}" y="{by-3.5:.1f}" text-anchor="middle" class="note" style="font-size:8.2px;font-weight:700;fill:{col};">{val:.2f}</text>')
        s.append(f'<text x="{x0+(gi+0.5)*gw:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick" style="font-weight:700;">{glbl}</text>')

    # Legend top-right of Panel (a) (above N=128 & N=192 bars, y = 5.4..7.6 is completely empty!)
    s.append(f'<rect x="{x0+104}" y="{y0+5}" width="194" height="36" fill="#FFFFFF" fill-opacity="0.96" stroke="{C_LIGHT}" stroke-width="0.9" rx="3"/>')
    legs_a = [("Raw 3-Layer KR (flat)", C_RED, x0+110, y0+18), ("KR→4D Emergent", C_TEAL, x0+210, y0+18),
              ("4D-Seed Emergent", C_BLUE, x0+110, y0+33), ("True 4D Minkowski", C_NAVY, x0+210, y0+33)]
    for lbl, col, lx_c, ly_c in legs_a:
        s.append(f'<rect x="{lx_c}" y="{ly_c-7.5:.1f}" width="8.5" height="8.5" fill="{col}" rx="1.4"/>')
        s.append(f'<text x="{lx_c+12}" y="{ly_c:.1f}" class="note" style="font-size:8.2px;">{lbl}</text>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw0}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw0/2}" y="{y0+ph+35}" text-anchor="middle" class="label">Cardinality N (S_rand / S_geom = 1.35–1.43×)</text>')
    s.append(f'<text x="{x0-40}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x0-40} {y0+ph/2})" class="label">Spatial Mutual Info I_adj / I_far</text>')

    # -------- Right panel (b): Scaling Curve of Direct 4D Embedding F_bal(4D) Across N = 64, 96, 128, 192 --------
    x1, pw1 = 442, 298
    s.append(f'<text x="{x1+pw1/2}" y="44" text-anchor="middle" class="sub">(b) R¹˒³ Embedding Scaling N = 64 → 192 (100% Uniq)</text>')
    nmin, nmax = 52.0, 206.0
    fmin, fmax = 80.0, 102.0
    def ax1(nv): return x1 + pw1 * (nv - nmin) / (nmax - nmin)
    def ay1(fv): return y0 + ph * (fmax - fv) / (fmax - fmin)

    for tv in [80, 85, 90, 95, 100]:
        yy = ay1(tv)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x1-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tv}%</text>')
    for nv in [64, 96, 128, 192]:
        xx = ax1(nv)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick" style="font-weight:700;">{nv}</text>')

    ns = [64, 96, 128, 192]
    f_true4 = [99.54, 99.10, 98.71, 97.49]
    f_kr4d  = [99.23, 95.97, 95.71, 92.82]
    f_4dsd  = [99.15, 96.29, 94.87, 94.56]
    f_rawkr = [88.01, 85.36, 84.43, 82.24]

    # Shaded gap between KR->4D and Raw KR showing persistent +10.6% to +11.3% 4D lift all the way to N=192!
    poly_pts = " ".join(f"{ax1(n):.1f},{ay1(v):.1f}" for n, v in zip(ns, f_kr4d)) + " " + " ".join(f"{ax1(n):.1f},{ay1(v):.1f}" for n, v in zip(reversed(ns), reversed(f_rawkr)))
    s.append(f'<polygon points="{poly_pts}" fill="{C_TEAL}" opacity="0.10"/>')

    for vals, col, dash, sw in [(f_true4, C_NAVY, "4,3", 2.0), (f_4dsd, C_BLUE, "2,2", 1.9), (f_kr4d, C_TEAL, "", 2.5), (f_rawkr, C_RED, "", 2.2)]:
        pts = " ".join(f"{ax1(n):.1f},{ay1(v):.1f}" for n, v in zip(ns, vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for n, v in zip(ns, vals):
            s.append(f'<circle cx="{ax1(n):.1f}" cy="{ay1(v):.1f}" r="3.2" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Crisp end-point annotations at N = 192
    s.append(f'<text x="{ax1(192)-4:.1f}" y="{ay1(97.49)-6:.1f}" text-anchor="end" class="note" style="font-size:8.3px;font-weight:700;fill:{C_NAVY};">97.5%</text>')
    s.append(f'<text x="{ax1(192)-5:.1f}" y="{ay1(94.56)-5:.1f}" text-anchor="end" class="note" style="font-size:8.3px;font-weight:700;fill:{C_BLUE};">94.6%</text>')
    s.append(f'<text x="{ax1(192)-4:.1f}" y="{ay1(92.82)+12:.1f}" text-anchor="end" class="note" style="font-size:8.5px;font-weight:700;fill:{C_TEAL};">92.8% (+10.6%)</text>')
    s.append(f'<text x="{ax1(192)-4:.1f}" y="{ay1(82.24)-5:.1f}" text-anchor="end" class="note" style="font-size:8.3px;font-weight:700;fill:{C_RED};">82.2%</text>')

    # Callout pill in open middle teal band (y ~ 87.5%..91.2%, zero line overlap!)
    s.append(f'<rect x="{x1+18}" y="{y0+ph-106}" width="174" height="36" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_LIGHT}" stroke-width="0.8" rx="3"/>')
    s.append(f'<text x="{x1+25}" y="{y0+ph-92}" class="note" style="font-size:8.3px;fill:{C_TEAL};font-weight:700;">N=192: d_g = 3.78 (KR) vs 3.79 (4D)</text>')
    s.append(f'<text x="{x1+25}" y="{y0+ph-78}" class="note" style="font-size:8.2px;">192/192 uniq · JSD4=.0033 · 2⁹²¹⁶ KR!</text>')

    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+35}" text-anchor="middle" class="label">Causal-Set Cardinality N (From-Scratch HREX)</text>')
    s.append(f'<text x="{x1-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-36} {y0+ph/2})" class="label">4D Faithfulness F_bal(4D)</text>')

    s.append('</svg>')
    save_fig("fig12_entanglement_and_n192_scaleup", "".join(s))


def build_fig13_adversarial_ring_and_v3():
    """Exp 140: (a) Exact-MCMC-coupling 18-geometry & adversarial comparison at N=192 under Unified V3
    (contrasting Exp 137's Astra-Ring16 loophole E=-4818 vs V3 E=+13968); (b) Live N=192 V3 HREX
    spontaneous escape from BOTH Astra-Ring16 (d_g: 5.49->4.49, W: 0->-2.36) and 3-Layer KR (2.36->3.38, W: 0->-2.21)."""
    W, H = 760, 350
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="23" text-anchor="middle" class="title" style="font-size:13.4px;">Adversarial 16-Block Causal-Ring Audit &amp; Unified V3 Covariant Fix at N = 192 (Exp. 140)</text>')

    y0, ph = 58, 224

    # -------- Left panel (a): Shifted-log Energy Comparison (Exact MCMC Couplings, n=64) --------
    x0, pw0 = 96, 286
    s.append(f'<text x="{x0+pw0/2}" y="45" text-anchor="middle" class="sub">(a) Unified V3 Action E_V3 (Exact MCMC Params)</text>')

    shift = 1200.0
    lmin, lmax = 2.45, 5.62
    def lx(e_val):
        return x0 + pw0 * (math.log10(max(e_val + shift, 300.0)) - lmin) / (lmax - lmin)

    for e_tick, lbl in [(-800, "-800"), (0, "0"), (1000, "+1k"), (10000, "+10k"), (100000, "+100k")]:
        xx = lx(e_tick)
        col_g = "#94A3B8" if e_tick == 0 else C_LIGHT
        sw_g = "1.2" if e_tick == 0 else "0.8"
        da_g = ' stroke-dasharray="3,2"' if e_tick == 0 else ""
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{col_g}" stroke-width="{sw_g}"{da_g}/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{lbl}</text>')

    geoms = [
        ("4D-Flat (64×)", -802.7, C_TEAL),
        ("4D-dS₄ (64×)", -683.8, C_BLUE),
        ("2D-Flat", 301.3, C_GRAY),
        ("1D-Chain", 548.9, C_GRAY),
        ("SpBip-6×16", 669.3, C_AMBER),
        ("Astra-Bip12", 783.4, C_AMBER),
        ("3D-Flat", 885.6, C_GRAY),
        ("5D-Flat (64×)", 1078.2, C_GRAY),
        ("Disj-4D-×2", 3103.5, C_AMBER),
        ("Astra-Ring16", 13968.1, C_RED),
        ("KR-3Layer", 30812.5, C_RED),
        ("4-Layer", 104403.6, C_RED),
    ]
    x_zero = lx(0.0)
    row_h = ph / len(geoms)
    bh = row_h * 0.64
    for idx, (g, val, col) in enumerate(geoms):
        cy = y0 + (idx + 0.5) * row_h
        xv = lx(val)
        fw = "700" if g in ("4D-Flat (64×)", "4D-dS₄ (64×)", "Astra-Ring16") else "400"
        if val < 0:
            s.append(f'<rect x="{xv:.1f}" y="{cy-bh/2:.1f}" width="{x_zero-xv:.1f}" height="{bh:.1f}" fill="{col}" rx="1.8" opacity="0.92"/>')
            s.append(f'<text x="{x_zero+4:.1f}" y="{cy+3.3:.1f}" class="note" style="font-size:8.2px;font-weight:700;fill:{col};">{val:.0f}</text>')
        else:
            s.append(f'<rect x="{x_zero:.1f}" y="{cy-bh/2:.1f}" width="{max(3.0, xv-x_zero):.1f}" height="{bh:.1f}" fill="{col}" rx="1.8" opacity="0.88"/>')
            v_txt = f"+{val:,.0f}"
            if g == "Astra-Ring16":
                v_txt = "+13,968 (was −4,818!)"
            s.append(f'<text x="{xv+4:.1f}" y="{cy+3.3:.1f}" class="note" style="font-size:8.0px;font-weight:{fw};fill:{col if col==C_RED else "#334155"};">{v_txt}</text>')
        s.append(f'<text x="{x0-6}" y="{cy+3.4:.1f}" text-anchor="end" class="tick" style="font-size:8.5px;font-weight:{fw};">{g}</text>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw0}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw0/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Unified V3 Action E_V3 (N = 192, Lower = Preferred)</text>')

    # -------- Right panel (b): Phase-Space Escape Trajectory (d_glob vs QFT Propagator Slope W_slp) --------
    x1, pw1 = 448, 294
    s.append(f'<text x="{x1+pw1/2}" y="45" text-anchor="middle" class="sub">(b) Spontaneous Escape Into 4D Continuum (N = 192)</text>')
    dmin, dmax = 2.0, 5.8
    wmin, wmax = -2.85, 0.35
    def ax1(d): return x1 + pw1 * (d - dmin) / (dmax - dmin)
    def ay1(w): return y0 + ph * (wmax - w) / (wmax - wmin)

    for dt in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]:
        xx = ax1(dt)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{dt:.1f}</text>')
    for wt in [0.0, -0.5, -1.0, -1.5, -2.0, -2.5]:
        yy = ay1(wt)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x1-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{wt:+.1f}</text>')

    s.append(f'<rect x="{ax1(3.05):.1f}" y="{ay1(-1.15):.1f}" width="{ax1(4.55)-ax1(3.05):.1f}" height="{ay1(-2.60)-ay1(-1.15):.1f}" fill="{C_TEAL}" opacity="0.10" stroke="{C_TEAL}" stroke-width="0.9" stroke-dasharray="3,2" rx="4"/>')
    s.append(f'<line x1="{ax1(4.0):.1f}" y1="{y0}" x2="{ax1(4.0):.1f}" y2="{y0+ph}" stroke="{C_NAVY}" stroke-width="1.0" stroke-dasharray="4,3" opacity="0.55"/>')
    s.append(f'<line x1="{x1}" y1="{ay1(-2.0):.1f}" x2="{x1+pw1}" y2="{ay1(-2.0):.1f}" stroke="{C_NAVY}" stroke-width="1.0" stroke-dasharray="4,3" opacity="0.55"/>')

    s.append('<defs>'
             f'<marker id="arrT" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C_TEAL}"/></marker>'
             f'<marker id="arrB" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C_BLUE}"/></marker>'
             f'<marker id="arrR" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C_RED}"/></marker>'
             '</defs>')

    # Trajectory 1: Astra-Ring16 (5.49, 0.00) -> V3 Ring16->4D (4.49, -2.36)
    s.append(f'<line x1="{ax1(5.44):.1f}" y1="{ay1(-0.08):.1f}" x2="{ax1(4.55):.1f}" y2="{ay1(-2.26):.1f}" stroke="{C_BLUE}" stroke-width="2.2" marker-end="url(#arrB)"/>')
    # Trajectory 2: Raw KR (2.36, +0.02) -> V3 KR->4D (3.38, -2.21)
    s.append(f'<line x1="{ax1(2.41):.1f}" y1="{ay1(-0.06):.1f}" x2="{ax1(3.33):.1f}" y2="{ay1(-2.12):.1f}" stroke="{C_TEAL}" stroke-width="2.2" marker-end="url(#arrT)"/>')
    # Unmodified Exp 137 trapped indicator: Ring16 (5.49, 0.08) -> Trapped (5.12, 0.08)
    s.append(f'<line x1="{ax1(5.49):.1f}" y1="{ay1(0.10):.1f}" x2="{ax1(5.16):.1f}" y2="{ay1(0.10):.1f}" stroke="{C_RED}" stroke-width="1.6" stroke-dasharray="2,2" marker-end="url(#arrR)"/>')

    pts = [
        (4.16, -2.31, C_NAVY, "REF True 4D", -6, -8, "end"),
        (2.36, 0.02, C_RED, "Raw KR (h=3)", 7, -6, "start"),
        (5.49, 0.00, C_RED, "Astra-Ring16", 6, 15, "end"),
        (5.12, 0.10, C_RED, "Exp137 TRAPPED", -6, -7, "end"),
        (3.38, -2.21, C_TEAL, "V3 KR→4D", -4, 14, "middle"),
        (4.49, -2.36, C_BLUE, "V3 Ring16→4D", 6, 14, "middle"),
        (3.11, -1.24, "#0F766E", "V3 4D-seed (h=6)", 7, 3, "start"),
    ]
    for dv, wv, col, lbl, dx, dy, anc in pts:
        r_c = 4.2 if "V3" in lbl or "True" in lbl else 3.5
        s.append(f'<circle cx="{ax1(dv):.1f}" cy="{ay1(wv):.1f}" r="{r_c}" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
        s.append(f'<text x="{ax1(dv)+dx:.1f}" y="{ay1(wv)+dy:.1f}" text-anchor="{anc}" class="note" style="font-size:8.0px;font-weight:700;fill:{col};">{lbl}</text>')

    s.append(f'<rect x="{x1+76}" y="{y0+32}" width="132" height="32" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_LIGHT}" stroke-width="0.8" rx="3"/>')
    s.append(f'<text x="{x1+142}" y="{y0+45}" text-anchor="middle" class="note" style="font-size:7.8px;font-weight:700;fill:{C_TEAL};">Ring16: −17,664 E melted!</text>')
    s.append(f'<text x="{x1+142}" y="{y0+58}" text-anchor="middle" class="note" style="font-size:7.6px;fill:#334155;">KR: −33,432 E · 192/192 uniq</text>')

    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label">Myrheim–Meyer Dimension d_glob (True 4D ≈ 4.0)</text>')
    s.append(f'<text x="{x1-36}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-36} {y0+ph/2})" class="label">QFT Propagator Slope W_SJ (4D ≈ −2.0)</text>')

    s.append('</svg>')
    save_fig("fig13_adversarial_ring_and_unified_v3", "".join(s))


def build_fig14_forensic_audit_and_ergodic_pn():
    """Exps 141-142: (a) Strictly non-negative covariant Sym_M6 9-geometry ranking at N=192
    (zero -C_Alex runaway, identical law across all N) with Exp 141 forensic summary;
    (b) Full P_N spatial-metricity ablation (NoMetric expander vs Sym_M6 3-start convergence
    4D = Ring = Empty) and honest open KR <-> 4D first-order coexistence frontier."""
    W, H = 760, 360
    s = [svg_header(W, H)]
    s.append(f'<text x="380" y="22" text-anchor="middle" class="title" style="font-size:13.2px;">Forensic Audit, Strictly Non-Negative Sym_M6 Action, &amp; Full P_N Ergodic Dynamics (Exps. 141–142)</text>')

    y0, ph = 56, 232

    # -------- Left panel (a): Sym_M6 strictly non-negative 9-geometry ranking at N = 192 --------
    x0, pw0 = 112, 266
    s.append(f'<text x="{x0+pw0/2}" y="44" text-anchor="middle" class="sub" style="font-size:11.2px;">(a) Strictly Non-Negative Sym_M6 Ranking (N = 192)</text>')

    lmin, lmax = 3.0, 4.48
    def lx(val):
        return x0 + pw0 * (math.log10(max(val, 1000.0)) - lmin) / (lmax - lmin)

    for v_tick, lbl in [(1000, "1k"), (2000, "2k"), (4000, "4k"), (8000, "8k"), (16000, "16k")]:
        xx = lx(v_tick)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{lbl}</text>')

    geoms = [
        ("Fresh 4D Diamond", 1596.5, C_TEAL, "1,597 (#1, 8/8)"),
        ("Fresh 2D Diamond", 1767.1, C_GRAY, "1,767"),
        ("Fresh 5D Diamond", 1921.0, C_GRAY, "1,921"),
        ("Fresh 3D Diamond", 2302.9, C_GRAY, "2,303"),
        ("4D Slab Box",      2434.4, C_AMBER, "2,434 (6/8)"),
        ("Astra-Ring16",     3381.0, C_RED,   "3,381 (2/8)"),
        ("3-Sheet Sp. KR",   3791.7, C_RED,   "3,792 (4/8)"),
        ("Random ER-TC",     8363.5, C_AMBER, "8,364 (3/8)"),
        ("Random 3-Lyr KR", 14656.8, C_RED,   "14,657 (2/8)"),
    ]
    row_h = ph / len(geoms)
    bh = row_h * 0.62
    for idx, (g, val, col, tag) in enumerate(geoms):
        cy = y0 + (idx + 0.5) * row_h
        xv = lx(val)
        fw = "700" if idx in (0, 5, 8) else "400"
        s.append(f'<rect x="{x0:.1f}" y="{cy-bh/2:.1f}" width="{max(4.0, xv-x0):.1f}" height="{bh:.1f}" fill="{col}" rx="1.8" opacity="0.88"/>')
        # Place label inside bar if near right edge, else to right
        if val > 10000:
            s.append(f'<text x="{xv-5:.1f}" y="{cy+3.2:.1f}" text-anchor="end" class="note" style="font-size:8.0px;font-weight:700;fill:#FFFFFF;">{tag}</text>')
        else:
            s.append(f'<text x="{xv+4:.1f}" y="{cy+3.2:.1f}" class="note" style="font-size:8.0px;font-weight:{fw};fill:{col if col in (C_TEAL, C_RED) else "#334155"};">{tag}</text>')
        s.append(f'<text x="{x0-6}" y="{cy+3.3:.1f}" text-anchor="end" class="tick" style="font-size:8.6px;font-weight:{fw};">{g}</text>')

    # Compact forensic callout box in open top-right white space of panel (a) (zero bar/label overlap!)
    s.append(f'<rect x="{x0+116}" y="{y0+26}" width="144" height="52" fill="#FFFFFF" fill-opacity="0.96" stroke="{C_LIGHT}" stroke-width="0.9" rx="3"/>')
    s.append(f'<text x="{x0+122}" y="{y0+40}" class="note" style="font-size:7.6px;font-weight:700;fill:{C_NAVY};">Exp. 141 Audit &amp; P_N Proof:</text>')
    s.append(f'<text x="{x0+122}" y="{y0+53}" class="note" style="font-size:7.3px;fill:{C_RED};">137/140 KR: 83–95% hol (4/8)</text>')
    s.append(f'<text x="{x0+122}" y="{y0+66}" class="note" style="font-size:7.3px;fill:{C_TEAL};">P₄/P₅ Move A+B: |T−Tᵀ|=0</text>')

    s.append(f'<rect x="{x0}" y="{y0}" width="{pw0}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x0+pw0/2}" y="{y0+ph+36}" text-anchor="middle" class="label" style="font-size:10.5px;">E_Sym (Strictly ≥ 0, Lower = Preferred, Log Scale)</text>')

    # -------- Right panel (b): Spatial-Metricity Ablation & Full P_N Convergence (J_2hop vs d_g) --------
    x1, pw1 = 446, 296
    s.append(f'<text x="{x1+pw1/2}" y="44" text-anchor="middle" class="sub" style="font-size:11.2px;">(b) Full P_N Convergence &amp; Metricity Ablation (Exp. 142)</text>')

    jmin, jmax = 0.13, 0.44
    dmin, dmax = 2.15, 4.35
    def ax1(j): return x1 + pw1 * (j - jmin) / (jmax - jmin)
    def ay1(d): return y0 + ph * (dmax - d) / (dmax - dmin)

    for jt in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        xx = ax1(jt)
        s.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{C_LIGHT}" stroke-width="0.7"/>')
        s.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{jt:.2f}</text>')
    for dt in [2.5, 3.0, 3.5, 4.0]:
        yy = ay1(dt)
        s.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw1}" y2="{yy:.1f}" stroke="{C_LIGHT}" stroke-width="0.8"/>')
        s.append(f'<text x="{x1-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{dt:.1f}</text>')

    # Reference 4D target band (J2h in [0.23, 0.32], d_g in [3.50, 4.15])
    s.append(f'<rect x="{ax1(0.23):.1f}" y="{ay1(4.15):.1f}" width="{ax1(0.32)-ax1(0.23):.1f}" height="{ay1(3.50)-ay1(4.15):.1f}" fill="{C_TEAL}" opacity="0.11" stroke="{C_TEAL}" stroke-width="0.9" stroke-dasharray="3,2" rx="4"/>')
    # Non-spatial expander band (J2h in [0.14, 0.20], d_g in [3.65, 4.10])
    s.append(f'<rect x="{ax1(0.14):.1f}" y="{ay1(4.10):.1f}" width="{ax1(0.20)-ax1(0.14):.1f}" height="{ay1(3.65)-ay1(4.10):.1f}" fill="{C_AMBER}" opacity="0.10" stroke="{C_AMBER}" stroke-width="0.9" stroke-dasharray="3,2" rx="4"/>')
    s.append(f'<line x1="{x1}" y1="{ay1(4.0):.1f}" x2="{x1+pw1}" y2="{ay1(4.0):.1f}" stroke="{C_NAVY}" stroke-width="0.9" stroke-dasharray="4,3" opacity="0.5"/>')

    s.append('<defs>'
             f'<marker id="arrG14" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C_TEAL}"/></marker>'
             f'<marker id="arrR14" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C_RED}"/></marker>'
             '</defs>')

    # Arrow showing ablation shift (NoMetric -> Sym_M6)
    s.append(f'<line x1="{ax1(0.185):.1f}" y1="{ay1(3.86):.1f}" x2="{ax1(0.242):.1f}" y2="{ay1(3.86):.1f}" stroke="{C_TEAL}" stroke-width="1.8" marker-end="url(#arrG14)"/>')
    s.append(f'<text x="{ax1(0.214):.1f}" y="{ay1(3.93):.1f}" text-anchor="middle" class="note" style="font-size:7.6px;font-weight:700;fill:{C_TEAL};">+L_metric</text>')

    # Arrow showing KR partial melt (Raw KR -> M3 KR at N=64)
    s.append(f'<line x1="{ax1(0.420):.1f}" y1="{ay1(2.36):.1f}" x2="{ax1(0.346):.1f}" y2="{ay1(2.77):.1f}" stroke="{C_RED}" stroke-width="1.8" stroke-dasharray="3,2" marker-end="url(#arrR14)"/>')

    # Data points from bit-for-bit deterministic Exp 142 output
    # NoMetric (w_m = 0) expander points (amber squares)
    for jv, dv in [(0.173, 3.82), (0.157, 3.94)]:
        s.append(f'<rect x="{ax1(jv)-3.8:.1f}" y="{ay1(dv)-3.8:.1f}" width="7.6" height="7.6" fill="{C_AMBER}" stroke="#FFFFFF" stroke-width="0.8"/>')
    s.append(f'<text x="{x1+8:.1f}" y="{ay1(3.52):.1f}" text-anchor="start" class="note" style="font-size:7.7px;font-weight:700;fill:{C_AMBER};">NoMetric (w_m=0)</text>')
    s.append(f'<text x="{x1+8:.1f}" y="{ay1(3.38):.1f}" text-anchor="start" class="note" style="font-size:7.3px;fill:{C_AMBER};">4D &amp; Empty→Expander</text>')

    # Fresh 4D reference star/navy dot
    s.append(f'<circle cx="{ax1(0.292):.1f}" cy="{ay1(3.93):.1f}" r="4.8" fill="{C_NAVY}" stroke="#FFFFFF" stroke-width="1.0"/>')
    s.append(f'<text x="{ax1(0.298):.1f}" y="{ay1(4.19):.1f}" text-anchor="start" class="note" style="font-size:7.9px;font-weight:700;fill:{C_NAVY};">Fresh 4D Ref</text>')

    # N=48 Pure-beta converged 3-start cluster (teal circles): 4D, Ring, Empty
    for jv, dv in [(0.258, 3.43), (0.260, 3.73), (0.244, 3.85)]:
        s.append(f'<circle cx="{ax1(jv):.1f}" cy="{ay1(dv):.1f}" r="4.0" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="0.8"/>')
    # N=64 Sym_M6 converged 3-start cluster (blue circles): 4D, Ring, Empty
    for jv, dv in [(0.267, 3.95), (0.284, 3.70), (0.240, 4.04)]:
        s.append(f'<circle cx="{ax1(jv):.1f}" cy="{ay1(dv):.1f}" r="4.0" fill="{C_BLUE}" stroke="#FFFFFF" stroke-width="0.8"/>')

    s.append(f'<text x="{ax1(0.326):.1f}" y="{ay1(3.84):.1f}" text-anchor="start" class="note" style="font-size:7.8px;font-weight:700;fill:{C_BLUE};">N=64 Sym_M6</text>')
    s.append(f'<text x="{ax1(0.326):.1f}" y="{ay1(3.71):.1f}" text-anchor="start" class="note" style="font-size:7.4px;fill:#334155;">4D=Ring=Empty</text>')
    s.append(f'<text x="{ax1(0.326):.1f}" y="{ay1(3.56):.1f}" text-anchor="start" class="note" style="font-size:7.8px;font-weight:700;fill:{C_TEAL};">N=48 Pure-β PT</text>')
    s.append(f'<text x="{ax1(0.326):.1f}" y="{ay1(3.43):.1f}" text-anchor="start" class="note" style="font-size:7.4px;fill:#334155;">hol=0%, mK=6–11</text>')

    # KR points (raw KR and melted N=64 KR -> open coexistence barrier)
    s.append(f'<polygon points="{ax1(0.422):.1f},{ay1(2.36)-4.8:.1f} {ax1(0.422)+4.8:.1f},{ay1(2.36):.1f} {ax1(0.422):.1f},{ay1(2.36)+4.8:.1f} {ax1(0.422)-4.8:.1f},{ay1(2.36):.1f}" fill="{C_RED}" stroke="#FFFFFF" stroke-width="0.8"/>')
    s.append(f'<text x="{ax1(0.422)-4:.1f}" y="{ay1(2.22):.1f}" text-anchor="end" class="note" style="font-size:7.6px;font-weight:700;fill:{C_RED};">Raw KR (hol=100%)</text>')

    s.append(f'<polygon points="{ax1(0.338):.1f},{ay1(2.85)-4.8:.1f} {ax1(0.338)+4.8:.1f},{ay1(2.85):.1f} {ax1(0.338):.1f},{ay1(2.85)+4.8:.1f} {ax1(0.338)-4.8:.1f},{ay1(2.85):.1f}" fill="{C_RED}" opacity="0.85" stroke="#FFFFFF" stroke-width="0.8"/>')
    s.append(f'<text x="{ax1(0.328):.1f}" y="{ay1(2.98):.1f}" text-anchor="end" class="note" style="font-size:7.6px;font-weight:700;fill:{C_RED};">N=64 KR Melted (hol=14%)</text>')
    s.append(f'<text x="{ax1(0.328):.1f}" y="{ay1(2.85):.1f}" text-anchor="end" class="note" style="font-size:7.2px;fill:#64748B;">Open 1st-order wall (ΔE≈+265)</text>')

    # Legend box bottom-left of panel (b)
    s.append(f'<rect x="{x1+8}" y="{y0+ph-46}" width="150" height="40" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_LIGHT}" stroke-width="0.8" rx="3"/>')
    s.append(f'<text x="{x1+14}" y="{y0+ph-33}" class="note" style="font-size:7.5px;font-weight:700;fill:{C_NAVY};">Full P_N (No e(P) Bias):</text>')
    s.append(f'<text x="{x1+14}" y="{y0+ph-21}" class="note" style="font-size:7.3px;fill:#334155;">3 starts (4D, Ring, Empty) overlap</text>')
    s.append(f'<text x="{x1+14}" y="{y0+ph-10}" class="note" style="font-size:7.3px;fill:{C_RED};">KR↔4D barrier &amp; N≥96 lag open</text>')

    s.append(f'<rect x="{x1}" y="{y0}" width="{pw1}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{x1+pw1/2}" y="{y0+ph+36}" text-anchor="middle" class="label" style="font-size:10.5px;">2-Hop Spatial Metricity J_2hop (Expander ≈ 0.17, 4D ≈ 0.28)</text>')
    s.append(f'<text x="{x1-34}" y="{y0+ph/2}" text-anchor="middle" transform="rotate(-90 {x1-34} {y0+ph/2})" class="label" style="font-size:10.5px;">Myrheim–Meyer Dimension d_glob</text>')

    s.append('</svg>')
    save_fig("fig14_forensic_audit_and_ergodic_pn", "".join(s))


if __name__ == "__main__":
    build_fig1_ds4_regions()
    build_fig2_continuum_convergence()
    build_fig3_kr_hysteresis()
    build_fig4_act_dr6_mirror()
    build_fig5_flrw_covariant_bdg()
    build_fig6_4d_thimble_and_sj_nogo()
    build_fig7_2026_cascade_and_bayesian()
    build_fig8_weyl_and_lorentzian_kr()
    build_fig9_starobinsky_rg_condensation()
    build_fig10_hauptvermutung_embedding()
    build_fig11_curvature_matter_qft()
    build_fig12_entanglement_and_n192()
    build_fig13_adversarial_ring_and_v3()
    build_fig14_forensic_audit_and_ergodic_pn()
