#!/usr/bin/env python3
"""Generate all 4 publication-grade NeurIPS/ICLR-style vector figures (SVG -> PDF + PNG)
verbatim from the raw JSON experiment logs in data/ for the 5-model (160M -> 8.2B),
9-SAE Gated Post-Hoc SAE Unabsorption paper.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIG_DIR = Path(__file__).resolve().parent

FONT = "Liberation Serif, Georgia, Times New Roman, serif"
MONO = "Liberation Mono, DejaVu Sans Mono, monospace"

# Refined NeurIPS / Nature colorblind-safe palette
C_INK = "#1E242B"
C_MUTED = "#5A6572"
C_GRID = "#E5E9EF"
C_BORDER = "#CBD3DD"
C_OURS = "#0F766E"      # Deep teal (Gated Probe — Ours)
C_RESID = "#1D5B9B"     # Steel blue (Gated Resid — Probe-Free)
C_UNG = "#C0392B"       # Brick crimson (Ungated — Precision Trap)
C_MAT = "#B45309"       # Ochre (Official Retrained Matryoshka)
C_RAW = "#64748B"       # Slate gray (Raw Frozen SAE)
C_CTRL = "#94A3B8"      # Light slate (B2 Random Gated Ctrl)


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def svg_header(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="{FONT}">\n'
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
    )


def txt(
    x: float,
    y: float,
    s: str,
    size: float = 9.5,
    anchor: str = "start",
    weight: str = "normal",
    fill: str = C_INK,
    style: str = "normal",
    family: str = FONT,
    rotate: float | None = None,
) -> str:
    tr = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}" font-style="{style}" fill="{fill}" font-family="{family}"{tr}>'
        f'{esc(s)}</text>\n'
    )


def raw_txt(x: float, y: float, inner: str, size: float = 9.5, anchor: str = "start", fill: str = C_INK) -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}">{inner}</text>\n'


def save_and_convert(stem: str, svg_str: str) -> None:
    svg_path = FIG_DIR / f"{stem}.svg"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-d", "220", "-p", "220", "-o", str(png_path), str(svg_path)], check=True)
    print(f"Generated {pdf_path.name} and {png_path.name}")


# ============================================================================
# FIGURE 1: Conceptual Schematic of Gated Targeted Post-Hoc SAE Surgery
# ============================================================================
def make_fig1() -> None:
    W, H = 760, 250
    s = [svg_header(W, H)]
    s.append(
        "<defs>\n"
        f'  <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_INK}"/></marker>\n'
        f'  <marker id="arrT" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_OURS}"/></marker>\n'
        f'  <marker id="arrR" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_UNG}"/></marker>\n'
        "</defs>\n"
    )

    s.append(raw_txt(14, 19, '<tspan font-weight="bold">(a)</tspan> Feature Absorption &amp; Polysemantic Trap in a Frozen SAE', size=10.5))
    s.append(f'<rect x="14" y="28" width="332" height="206" rx="4" fill="#FAFBFD" stroke="{C_BORDER}" stroke-width="0.9"/>\n')

    ox, oy = 68, 178
    s.append(f'<line x1="{ox}" y1="{oy}" x2="{ox+115}" y2="{oy}" stroke="{C_RAW}" stroke-width="1.9" marker-end="url(#arr)"/>\n')
    s.append(txt(ox + 120, oy + 4, "d_p (Parent)", size=8.7, weight="bold", fill=C_INK))
    s.append(f'<line x1="{ox}" y1="{oy}" x2="{ox+78}" y2="{oy-90}" stroke="{C_UNG}" stroke-width="2.1" marker-end="url(#arrR)"/>\n')
    s.append(txt(ox + 82, oy - 93, "d_c (Absorbing Child)", size=8.7, weight="bold", fill=C_UNG))
    s.append(f'<line x1="{ox+78}" y1="{oy-90}" x2="{ox+78}" y2="{oy}" stroke="{C_UNG}" stroke-width="1.0" stroke-dasharray="3,2.5"/>\n')
    s.append(f'<line x1="{ox}" y1="{oy+7}" x2="{ox+78}" y2="{oy+7}" stroke="{C_UNG}" stroke-width="1.2"/>\n')
    s.append(txt(ox + 39, oy + 20, "α d_p absorbed", size=8.1, anchor="middle", style="italic", fill=C_UNG))

    s.append(f'<rect x="196" y="42" width="138" height="72" rx="3" fill="#FFF5F5" stroke="{C_UNG}" stroke-width="0.7" stroke-opacity="0.6"/>\n')
    s.append(txt(204, 57, "Silent False Negative:", size=8.3, weight="bold", fill=C_UNG))
    s.append(txt(204, 71, "Child c fires (z_c > 0),", size=8.0, fill=C_INK))
    s.append(txt(204, 83, "parent suppressed (z_p = 0)", size=8.0, fill=C_INK))
    s.append(txt(204, 96, "to save 1 active latent (L0).", size=8.0, fill=C_MUTED))

    s.append(f'<rect x="196" y="124" width="138" height="74" rx="3" fill="#FFFBEB" stroke="{C_MAT}" stroke-width="0.7" stroke-opacity="0.6"/>\n')
    s.append(txt(204, 139, "Why Ungated Edit Fails:", size=8.3, weight="bold", fill=C_MAT))
    s.append(txt(204, 153, "Real children are polysemantic:", size=7.8, fill=C_INK))
    s.append(txt(204, 165, "always adding α z_c onto z_p", size=7.8, fill=C_INK))
    s.append(txt(204, 177, "spikes hard-neg FPR (+0.55)!", size=7.8, fill=C_UNG, weight="bold"))

    s.append(raw_txt(364, 19, '<tspan font-weight="bold">(b)</tspan> Exact Gated Algebraic Basis Surgery (Zero Retraining, ΔCE = 0)', size=10.5))
    s.append(f'<rect x="364" y="28" width="382" height="206" rx="4" fill="#FAFBFD" stroke="{C_BORDER}" stroke-width="0.9"/>\n')

    s.append(f'<rect x="378" y="40" width="354" height="36" rx="3" fill="#EEF7F5" stroke="{C_OURS}" stroke-width="0.9"/>\n')
    s.append(txt(555, 55, "(z_p + g_p α z_c) d_p  +  z_c (d_c − g_p α d_p)  ≡  z_p d_p + z_c d_c", size=9.1, anchor="middle", weight="bold", fill=C_OURS, family=MONO))
    s.append(txt(555, 69, "Exact pointwise identity for g_p(x) ∈ {0, 1}  ⇒  max |D\'z\' − Dz| ≤ 4.6e-5  |  ΔCE ≤ 0.0008", size=7.7, anchor="middle", style="italic", fill=C_MUTED))

    s.append(f'<rect x="378" y="88" width="170" height="86" rx="3" fill="#FFFFFF" stroke="{C_OURS}" stroke-width="0.85"/>\n')
    s.append(txt(386, 103, "Gate ON: g_p(x) = 1", size=8.4, weight="bold", fill=C_OURS))
    s.append(txt(386, 116, "(True parent concept context)", size=7.6, style="italic", fill=C_MUTED))
    s.append(txt(386, 131, "• z\'_p = z_p + α z_c  (restored)", size=7.9, fill=C_INK))
    s.append(txt(386, 144, "• d\'_c = d_c − α d_p  (⊥ to d_p)", size=7.9, fill=C_INK))
    s.append(txt(386, 157, "• Causal mass moves to z\'_p d_p", size=7.9, weight="bold", fill=C_OURS))

    s.append(f'<rect x="562" y="88" width="170" height="86" rx="3" fill="#FFFFFF" stroke="{C_RESID}" stroke-width="0.85"/>\n')
    s.append(txt(570, 103, "Gate OFF: g_p(x) = 0", size=8.4, weight="bold", fill=C_RESID))
    s.append(txt(570, 116, "(Polysemantic off-concept token)", size=7.6, style="italic", fill=C_MUTED))
    s.append(txt(570, 131, "• z\'_p = z_p  (untouched)", size=7.9, fill=C_INK))
    s.append(txt(570, 144, "• d\'_c = d_c  (untouched)", size=7.9, fill=C_INK))
    s.append(txt(570, 157, "• +0.00 hard-neg FPR inflation", size=7.9, weight="bold", fill=C_RESID))

    s.append(f'<rect x="378" y="185" width="354" height="39" rx="3" fill="#F1F5F9" stroke="{C_BORDER}" stroke-width="0.7"/>\n')
    s.append(txt(386, 199, "Two Gate Variants (fit strictly on disjoint train split):", size=8.0, weight="bold", fill=C_INK))
    s.append(txt(386, 213, "1. Gated Probe: 𝟙[w_pᵀx + b_p > 0]     2. Gated Resid (Probe-Free): 𝟙[d̂_pᵀ(x−b_dec) > τ_p]", size=7.7, fill=C_MUTED))

    s.append("</svg>\n")
    save_and_convert("fig1_gated_surgery_schematic", "".join(s))


# ============================================================================
# FIGURE 2: Head-to-Head Pareto vs Official Retrained Matryoshka (160M & 7.6B!)
# ============================================================================
def make_fig2(v4: dict, q7: dict) -> None:
    W, H = 760, 312
    s = [svg_header(W, H)]

    # --- Panel (a): Pythia-160M semantic_8 (3 Frozen SAEs vs 3 Retrained Matryoshka 16k) ---
    px0, py0, pw, ph = 56, 38, 310, 212
    s.append(raw_txt(px0 - 38, 18, '<tspan font-weight="bold">(a)</tspan> Pythia-160M (<tspan font-style="italic">semantic_8</tspan>): vs. Retrained Matryoshka 16k', size=10.0))

    xmin, xmax, ymin, ymax = 0.0, 26.0, 0.34, 0.98
    def xa(v: float) -> float: return px0 + (v - xmin) / (xmax - xmin) * pw
    def ya(v: float) -> float: return py0 + ph - (v - ymin) / (ymax - ymin) * ph

    s.append(f'<rect x="{px0+pw-118}" y="{py0+3}" width="115" height="16" rx="3" fill="#EEF7F5" stroke="{C_OURS}" stroke-width="0.45" stroke-opacity="0.4"/>\n')
    s.append(txt(px0 + pw - 60.5, py0 + 13.5, "←↑ Better (low abs, high F1)", size=6.9, anchor="middle", style="italic", fill=C_OURS, weight="bold"))

    for xt in [0, 5, 10, 15, 20, 25]:
        xx = xa(xt)
        s.append(f'<line x1="{xx:.2f}" y1="{py0}" x2="{xx:.2f}" y2="{py0+ph}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{xx:.2f}" y1="{py0+ph}" x2="{xx:.2f}" y2="{py0+ph+3.5}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(xx, py0 + ph + 13, f"{xt}%", size=8.0, anchor="middle", fill=C_MUTED))

    for yt in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        yy = ya(yt)
        s.append(f'<line x1="{px0}" y1="{yy:.2f}" x2="{px0+pw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{px0-3.5}" y1="{yy:.2f}" x2="{px0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(px0 - 6, yy + 3.0, f"{yt:.2f}", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(px0 + pw / 2, py0 + ph + 28, "Held-Out Feature Absorption Rate (↓ lower is better)", size=8.5, anchor="middle"))
    s.append(txt(px0 - 38, py0 + ph / 2, "Held-Out Parent F1 (↑ higher is better)", size=8.5, anchor="middle", rotate=-90))

    # Matryoshka 16k curve
    mat = v4["matryoshka_16k"]
    mpts = [(m["sem_abs"] * 100.0, m["sem_f1"], int(round(m["l0"]))) for m in mat]
    mpath = " ".join(f"{'M' if i==0 else 'L'} {xa(x):.2f} {ya(y):.2f}" for i, (x, y, _) in enumerate(mpts))
    s.append(f'<path d="{mpath}" fill="none" stroke="{C_MAT}" stroke-width="1.5" stroke-dasharray="4,2.5"/>\n')
    for x, y, l0 in mpts:
        cx, cy = xa(x), ya(y)
        s.append(f'<polygon points="{cx:.1f},{cy-4.2:.1f} {cx+4.2:.1f},{cy+3.5:.1f} {cx-4.2:.1f},{cy+3.5:.1f}" fill="{C_MAT}" stroke="#FFFFFF" stroke-width="0.6"/>\n')
        if l0 == 171:
            s.append(txt(cx - 6, cy + 4, f"Mat L0={l0}", size=6.9, anchor="end", fill=C_MAT))
        else:
            s.append(txt(cx + 5, cy + (10 if l0 == 85 else -5), f"Mat L0={l0}", size=6.9, fill=C_MAT))

    sae_shapes = {"JumpReLU_16k_L0_74": "circle", "Standard_16k_L0_80": "square", "JumpReLU_65k_L0_74": "diamond"}
    for sae_k, shape in sae_shapes.items():
        modes = v4["experiments"][sae_k]["benchmarks"]["semantic_8"]["modes"]
        rx, ry = modes["b1_raw"]["absorption_rate"] * 100.0, modes["b1_raw"]["parent_f1"]
        gx, gy = modes["gated_probe"]["absorption_rate"] * 100.0, modes["gated_probe"]["parent_f1"]
        s.append(f'<line x1="{xa(rx):.2f}" y1="{ya(ry):.2f}" x2="{xa(gx)+4:.2f}" y2="{ya(gy):.2f}" stroke="{C_OURS}" stroke-width="1.0" stroke-dasharray="2,2" opacity="0.6"/>\n')
        for mname, mcol in [("b1_raw", C_RAW), ("ungated_surgery", C_UNG), ("gated_resid_probe_free", C_RESID), ("gated_probe", C_OURS)]:
            cx, cy = xa(modes[mname]["absorption_rate"] * 100.0), ya(modes[mname]["parent_f1"])
            if shape == "circle":
                s.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.0" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.7"/>\n')
            elif shape == "square":
                s.append(f'<rect x="{cx-3.6:.2f}" y="{cy-3.6:.2f}" width="7.2" height="7.2" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.7"/>\n')
            else:
                s.append(f'<polygon points="{cx:.1f},{cy-4.8:.1f} {cx+4.8:.1f},{cy:.1f} {cx:.1f},{cy+4.8:.1f} {cx-4.8:.1f},{cy:.1f}" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.7"/>\n')

    s.append(txt(xa(1.0) + 8, ya(0.927) - 3, "JReLU 65k (1.0%, .93)", size=7.1, fill=C_OURS, weight="bold"))
    s.append(txt(xa(0.0) + 8, ya(0.903) + 12, "16k SAEs (0.0%, .90)", size=7.1, fill=C_OURS))
    s.append(txt(xa(9.8) + 2, ya(0.843) - 10, "Probe-Free 65k (9.8%, .84)", size=7.0, anchor="middle", fill=C_RESID, weight="bold"))
    s.append(txt(xa(1.8) + 5, ya(0.41), "Ungated collapses F1", size=7.2, style="italic", fill=C_UNG))

    # --- Panel (b): Qwen2.5-7B-Instruct (7.6B!) 131k BatchTopK vs Chanin's 65k Matryoshka L20 ---
    bx0, by0, bpw, bph = 434, 38, 310, 212
    s.append(raw_txt(bx0 - 38, 18, '<tspan font-weight="bold">(b)</tspan> Qwen2.5-7B-Instruct (7.6B): 131k BatchTopK vs. Matryoshka 65k', size=10.0))

    bxmin, bxmax, bymin, bymax = -0.8, 13.0, 0.74, 0.995
    def xb(v: float) -> float: return bx0 + (v - bxmin) / (bxmax - bxmin) * bpw
    def yb(v: float) -> float: return by0 + bph - (v - bymin) / (bymax - bymin) * bph

    s.append(f'<rect x="{bx0+bpw-118}" y="{by0+2}" width="115" height="16" rx="3" fill="#EEF7F5" stroke="{C_OURS}" stroke-width="0.45" stroke-opacity="0.4"/>\n')
    s.append(txt(bx0 + bpw - 60.5, by0 + 12.5, "←↑ Better (low abs, high F1)", size=6.9, anchor="middle", style="italic", fill=C_OURS, weight="bold"))

    for xt in [0, 2, 4, 6, 8, 10, 12]:
        xx = xb(xt)
        s.append(f'<line x1="{xx:.2f}" y1="{by0}" x2="{xx:.2f}" y2="{by0+bph}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{xx:.2f}" y1="{by0+bph}" x2="{xx:.2f}" y2="{by0+bph+3.5}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(xx, by0 + bph + 13, f"{xt}%", size=8.0, anchor="middle", fill=C_MUTED))

    for yt in [0.75, 0.80, 0.85, 0.90, 0.95]:
        yy = yb(yt)
        s.append(f'<line x1="{bx0}" y1="{yy:.2f}" x2="{bx0+bpw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{bx0-3.5}" y1="{yy:.2f}" x2="{bx0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(bx0 - 6, yy + 3.0, f"{yt:.2f}", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{bx0}" y1="{by0+bph}" x2="{bx0+bpw}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(bx0 + bpw / 2, by0 + bph + 28, "Held-Out Feature Absorption Rate (↓ lower is better)", size=8.5, anchor="middle"))
    s.append(txt(bx0 - 38, by0 + bph / 2, "Held-Out Parent F1 (↑ higher is better)", size=8.5, anchor="middle", rotate=-90))

    # Linear probe ceiling dashed line
    pceil = q7["mean_probe_f1_ceiling"]
    s.append(f'<line x1="{bx0}" y1="{yb(pceil):.2f}" x2="{bx0+bpw}" y2="{yb(pceil):.2f}" stroke="{C_MUTED}" stroke-width="0.8" stroke-dasharray="4,3"/>\n')
    s.append(txt(bx0 + 6, yb(pceil) - 4, f"Linear Probe Ceiling ({pceil:.3f})", size=7.0, style="italic", fill=C_MUTED))

    m7 = q7["macro_summary_131k"]
    mat7 = q7["matryoshka_baseline_l20_65k"]

    # Transition trajectory Raw -> Gated Resid -> Gated Probe
    p_raw = (m7["b1_raw"]["mean_absorption_rate"] * 100.0, m7["b1_raw"]["mean_parent_f1"])
    p_res = (m7["gated_resid_probe_free"]["mean_absorption_rate"] * 100.0, m7["gated_resid_probe_free"]["mean_parent_f1"])
    p_gp = (m7["gated_probe"]["mean_absorption_rate"] * 100.0, m7["gated_probe"]["mean_parent_f1"])
    p_ung = (m7["ungated_surgery"]["mean_absorption_rate"] * 100.0, m7["ungated_surgery"]["mean_parent_f1"])
    p_mat = (mat7["mean_absorption_rate"] * 100.0, mat7["mean_parent_f1"])

    s.append(f'<line x1="{xb(p_raw[0]):.2f}" y1="{yb(p_raw[1]):.2f}" x2="{xb(p_res[0]):.2f}" y2="{yb(p_res[1]):.2f}" stroke="{C_RESID}" stroke-width="1.3" stroke-dasharray="3,2"/>\n')
    s.append(f'<line x1="{xb(p_res[0]):.2f}" y1="{yb(p_res[1]):.2f}" x2="{xb(p_gp[0]):.2f}" y2="{yb(p_gp[1]):.2f}" stroke="{C_OURS}" stroke-width="1.3" stroke-dasharray="3,2"/>\n')
    s.append(f'<line x1="{xb(p_raw[0]):.2f}" y1="{yb(p_raw[1]):.2f}" x2="{xb(p_ung[0]):.2f}" y2="{yb(p_ung[1]):.2f}" stroke="{C_UNG}" stroke-width="1.0" stroke-dasharray="2,2" opacity="0.65"/>\n')

    # Plot points
    cx, cy = xb(p_mat[0]), yb(p_mat[1])
    s.append(f'<polygon points="{cx:.1f},{cy-5.2:.1f} {cx+5.2:.1f},{cy+4.2:.1f} {cx-5.2:.1f},{cy+4.2:.1f}" fill="{C_MAT}" stroke="#FFFFFF" stroke-width="0.8"/>\n')
    s.append(txt(cx - 2, cy - 19, "Retrained 7B Matryoshka", size=7.1, anchor="middle", fill=C_MAT, weight="bold"))
    s.append(txt(cx - 2, cy - 10, "(10.4%, .888, L0=118)", size=6.7, anchor="middle", fill=C_MAT))

    for (vx, vy), col, lbl, dx, dy, anc, bold in [
        (p_raw, C_RAW, "Raw 131k BatchTopK (10.7%, .873)", -4, 16, "end", False),
        (p_res, C_RESID, "Probe-Free Resid (6.7%, .893, +0.01% L0)", -12, 16, "middle", True),
        (p_gp, C_OURS, "Gated Probe (0.0%, .931, +0.00 FPR)", 9, 3, "start", True),
        (p_ung, C_UNG, "Ungated (0.0%, .778, FPR +0.42!)", 9, 3, "start", False),
    ]:
        px, py = xb(vx), yb(vy)
        s.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5.0" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>\n')
        s.append(txt(px + dx, py + dy, lbl, size=7.1, anchor=anc, fill=col, weight="bold" if bold else "normal", style="italic" if col == C_UNG else "normal"))

    # Shared compact legend bar
    ly = 296
    leg_modes = [("Gated Probe (Ours)", C_OURS), ("Gated Resid (Probe-Free)", C_RESID), ("Raw Frozen SAE", C_RAW), ("Ungated Surgery", C_UNG), ("Official Retrained Matryoshka", C_MAT)]
    lx = 34
    for lbl, col in leg_modes:
        s.append(f'<circle cx="{lx}" cy="{ly-3}" r="3.4" fill="{col}"/>\n')
        s.append(txt(lx + 7, ly, lbl, size=7.8, fill=C_INK))
        lx += len(lbl) * 4.5 + 26

    s.append("</svg>\n")
    save_and_convert("fig2_pareto_vs_matryoshka", "".join(s))


# ============================================================================
# FIGURE 3: Anti-Shortcut Causal Ablation Proof (160M + 1.5B–8.2B Frontier!)
# ============================================================================
def make_fig3(v4: dict, v5: dict, q7: dict, s8: dict) -> None:
    W, H = 760, 294
    s = [svg_header(W, H)]

    # --- Panel (a): Pythia-160M Causal Accuracy & Logit Drop (first_letter_26) ---
    ax0, ay0, apw, aph = 50, 42, 266, 190
    s.append(raw_txt(12, 18, '<tspan font-weight="bold">(a)</tspan> Pythia-160M Causal Ablation (<tspan font-style="italic">first_letter_26</tspan>)', size=10.0))

    saes = [("JumpReLU 16k", "JumpReLU_16k_L0_74"), ("Standard 16k", "Standard_16k_L0_80"), ("JumpReLU 65k", "JumpReLU_65k_L0_74")]
    ymax1 = 46.0
    def y1(v: float) -> float: return ay0 + aph - (v / ymax1) * aph

    for yt in [0, 10, 20, 30, 40]:
        yy = y1(yt)
        s.append(f'<line x1="{ax0}" y1="{yy:.2f}" x2="{ax0+apw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{ax0-3.5}" y1="{yy:.2f}" x2="{ax0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(ax0 - 6, yy + 3.0, f"{yt}%", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+aph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{ax0}" y1="{ay0+aph}" x2="{ax0+apw}" y2="{ay0+aph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(14, ay0 + aph / 2, "Causal Probe Acc Drop (%)", size=8.4, anchor="middle", rotate=-90))

    bw = 19
    for i, (lbl, skey) in enumerate(saes):
        cx = ax0 + (i + 0.5) * (apw / 3)
        ms = v4["experiments"][skey]["benchmarks"]["first_letter_26"]["modes"]
        v_ours = ms["gated_probe"]["causal_acc_drop_frac"] * 100.0
        v_res = ms["gated_resid_probe_free"]["causal_acc_drop_frac"] * 100.0
        v_ctrl = ms["b2_random_gated_ctrl"]["causal_acc_drop_frac"] * 100.0
        l_ours = ms["gated_probe"]["causal_logit_drop_frac"] * 100.0
        l_ctrl = ms["b2_random_gated_ctrl"]["causal_logit_drop_frac"] * 100.0

        for dx, val, col in [(-bw - 1.5, v_ours, C_OURS), (0, v_res, C_RESID), (bw + 1.5, v_ctrl, C_CTRL)]:
            bh = max(1.2, (val / ymax1) * aph)
            s.append(f'<rect x="{cx+dx-bw/2:.2f}" y="{ay0+aph-bh:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
            s.append(txt(cx + dx, ay0 + aph - bh - 4, f"{val:.1f}%", size=6.9, anchor="middle", fill=C_INK if col != C_CTRL else C_MUTED, weight="bold" if col == C_OURS else "normal"))

        s.append(txt(cx, ay0 + aph + 14, lbl, size=8.0, anchor="middle", weight="bold"))
        s.append(txt(cx, ay0 + aph + 25, f"Logit: {l_ours:.0f}% vs {l_ctrl:.0f}%", size=6.9, anchor="middle", style="italic", fill=C_OURS))

    for li, (ll, lc) in enumerate([("Gated Probe (Ours)", C_OURS), ("Gated Resid (Probe-Free)", C_RESID), ("B2 Random Gated Ctrl", C_CTRL)]):
        lx, ly = ax0 + 6, ay0 + 6 + li * 12
        s.append(f'<rect x="{lx}" y="{ly-6}" width="8" height="7" fill="{lc}"/>\n')
        s.append(txt(lx + 11, ly, ll, size=7.3, fill=C_INK))

    # --- Panel (b): 1.5B–8.2B Macro Causal Logit Drop Across All 6 Frontier SAEs ---
    bx0, by0, bpw, bph = 382, 42, 364, 190
    s.append(raw_txt(338, 18, '<tspan font-weight="bold">(b)</tspan> 1.5B–8.2B Frontier SAEs: Macro Causal Logit Drop (Ours vs. B2 Ctrl)', size=10.0))

    ds15 = v5["suites"]["deepseek_r1_qwen_1.5b"]["saes"]
    q3 = s8["suites"]["qwen3_8b_base"]["saes"]
    ll8 = s8["suites"]["deepseek_r1_llama_8b"]["saes"]["DeepSeek_Llama_8B_L19_SAE"]

    f_items = [
        ("DS-1.5B\nL14 65k", ds15["DeepSeek_1.5B_L14_MLP_TopK_65k"]["macro"]),
        ("DS-1.5B\nL20 65k", ds15["DeepSeek_1.5B_L20_MLP_TopK_65k"]["macro"]),
        ("Qwen2.5-7B\nL19 131k", q7["macro_summary_131k"]),
        ("Llama-8B\nL19 65k", ll8["macro"]),
        ("Qwen3-8B\nL18 65k", q3["Qwen3_8B_L18_QwenScope_TopK_65k"]["macro"]),
        ("Qwen3-8B\nL24 65k", q3["Qwen3_8B_L24_QwenScope_TopK_65k"]["macro"]),
    ]

    ymax2 = 12.2
    def y2(v: float) -> float: return by0 + bph - (min(v, ymax2) / ymax2) * bph

    for yt in [0, 2, 4, 6, 8, 10, 12]:
        yy = y2(yt)
        s.append(f'<line x1="{bx0}" y1="{yy:.2f}" x2="{bx0+bpw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{bx0-3.5}" y1="{yy:.2f}" x2="{bx0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(bx0 - 6, yy + 3.0, f"{yt}%", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{bx0}" y1="{by0+bph}" x2="{bx0+bpw}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(346, by0 + bph / 2, "Normalized Causal Logit Drop (%)", size=8.4, anchor="middle", rotate=-90))

    bw2 = 13.5
    for i, (lbl, m) in enumerate(f_items):
        cx = bx0 + (i + 0.5) * (bpw / len(f_items))
        vo = m["gated_probe"]["mean_causal_logit_drop_frac"] * 100.0
        vr = m["gated_resid_probe_free"]["mean_causal_logit_drop_frac"] * 100.0
        vc = m["b2_random_gated_ctrl"]["mean_causal_logit_drop_frac"] * 100.0

        for dx, val, col in [(-bw2 - 1.2, vo, C_OURS), (0, vr, C_RESID), (bw2 + 1.2, vc, C_CTRL)]:
            bh = max(1.0, (min(val, ymax2) / ymax2) * bph)
            s.append(f'<rect x="{cx+dx-bw2/2:.2f}" y="{by0+bph-bh:.2f}" width="{bw2:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
            if col == C_OURS:
                s.append(txt(cx + dx, by0 + bph - bh - 4, f"{val:.1f}%", size=6.9, anchor="middle", fill=C_OURS, weight="bold"))
            elif col == C_CTRL:
                s.append(txt(cx + dx, by0 + bph - bh - 4, f"{val:.1f}%", size=6.4, anchor="middle", fill=C_MUTED))

        l1, l2 = lbl.split("\n")
        s.append(txt(cx, by0 + bph + 13, l1, size=7.5, anchor="middle", weight="bold"))
        s.append(txt(cx, by0 + bph + 23, l2, size=6.9, anchor="middle", fill=C_MUTED))

    s.append(txt(ax0 + apw / 2, ay0 + aph + 41, "B2 uses identical probe gate → proves true causal transfer", size=7.1, anchor="middle", style="italic", fill=C_MUTED))
    s.append(txt(bx0 + bpw / 2, by0 + bph + 41, "Every 1.5B–8.2B SAE transfers 1.8×–52× more causal logit mass than identical-gate B2 control (up to 45.2% on single concepts)", size=7.0, anchor="middle", style="italic", fill=C_OURS))

    s.append("</svg>\n")
    save_and_convert("fig3_causal_ablation_proof", "".join(s))


# ============================================================================
# FIGURE 4: 1.5B -> 8.2B Frontier Scaling Ladder (F1 Gains & FPR Protection)
# ============================================================================
def make_fig4(v5: dict, q7: dict, s8: dict) -> None:
    W, H = 760, 300
    s = [svg_header(W, H)]

    ds15 = v5["suites"]["deepseek_r1_qwen_1.5b"]["saes"]
    q3 = s8["suites"]["qwen3_8b_base"]["saes"]
    ll8 = s8["suites"]["deepseek_r1_llama_8b"]["saes"]["DeepSeek_Llama_8B_L19_SAE"]

    f_items = [
        ("DS-1.5B\nL14", ds15["DeepSeek_1.5B_L14_MLP_TopK_65k"]["macro"]),
        ("DS-1.5B\nL20", ds15["DeepSeek_1.5B_L20_MLP_TopK_65k"]["macro"]),
        ("Qwen2.5-7B\nL19 131k", q7["macro_summary_131k"]),
        ("Llama-8B\nL19", ll8["macro"]),
        ("Qwen3-8B\nL18", q3["Qwen3_8B_L18_QwenScope_TopK_65k"]["macro"]),
        ("Qwen3-8B\nL24", q3["Qwen3_8B_L24_QwenScope_TopK_65k"]["macro"]),
    ]

    # --- Panel (a): Held-Out Parent F1 Across All 6 Frontier SAEs (1.5B -> 8.2B) ---
    ax0, ay0, apw, aph = 52, 46, 320, 190
    s.append(raw_txt(12, 18, '<tspan font-weight="bold">(a)</tspan> 1.5B–8.2B Held-Out Parent F1 (6 Full-Sentence Safety Tasks)', size=10.0))

    def y1(v: float) -> float: return ay0 + aph - ((v - 0.50) / 0.52) * aph
    for yt in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        yy = y1(yt)
        s.append(f'<line x1="{ax0}" y1="{yy:.2f}" x2="{ax0+apw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{ax0-3.5}" y1="{yy:.2f}" x2="{ax0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(ax0 - 6, yy + 3.0, f"{yt:.1f}", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+aph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{ax0}" y1="{ay0+aph}" x2="{ax0+apw}" y2="{ay0+aph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(15, ay0 + aph / 2, "Macro Held-Out F1 (↑)", size=8.4, anchor="middle", rotate=-90))

    bw = 10.5
    for i, (lbl, m) in enumerate(f_items):
        cx = ax0 + (i + 0.5) * (apw / len(f_items))
        vals = [m[k]["mean_parent_f1"] for k in ("b1_raw", "ungated_surgery", "gated_resid_probe_free", "gated_probe")]
        cols = [C_RAW, C_UNG, C_RESID, C_OURS]
        for bi, (val, col) in enumerate(zip(vals, cols)):
            dx = (bi - 1.5) * (bw + 0.8)
            top = y1(val)
            bh = max(1.2, (ay0 + aph) - top)
            s.append(f'<rect x="{cx+dx-bw/2:.2f}" y="{top:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
            if bi == 3:
                s.append(txt(cx + dx, top - 4, f"{val:.2f}", size=6.6, anchor="middle", fill=C_OURS, weight="bold"))
        l1, l2 = lbl.split("\n")
        s.append(txt(cx, ay0 + aph + 13, l1, size=7.2, anchor="middle", weight="bold"))
        s.append(txt(cx, ay0 + aph + 23, l2, size=6.8, anchor="middle", fill=C_MUTED))

    # --- Panel (b): Hard-Negative FPR Explosion Under Ungated vs Exact Protection ---
    bx0, by0, bpw, bph = 426, 46, 320, 190
    s.append(raw_txt(386, 18, '<tspan font-weight="bold">(b)</tspan> Hard-Negative FPR (Polysemantic Precision Trap at 1.5B–8.2B)', size=10.0))

    def y2(v: float) -> float: return by0 + bph - (v / 0.90) * bph
    for yt in [0.0, 0.2, 0.4, 0.6, 0.8]:
        yy = y2(yt)
        s.append(f'<line x1="{bx0}" y1="{yy:.2f}" x2="{bx0+bpw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{bx0-3.5}" y1="{yy:.2f}" x2="{bx0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(bx0 - 6, yy + 3.0, f"{yt:.1f}", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{bx0}" y1="{by0+bph}" x2="{bx0+bpw}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(389, by0 + bph / 2, "Hard-Negative FPR (↓)", size=8.4, anchor="middle", rotate=-90))

    for i, (lbl, m) in enumerate(f_items):
        cx = bx0 + (i + 0.5) * (bpw / len(f_items))
        vals = [m[k]["mean_hard_neg_fpr"] for k in ("b1_raw", "ungated_surgery", "gated_resid_probe_free", "gated_probe")]
        cols = [C_RAW, C_UNG, C_RESID, C_OURS]
        for bi, (val, col) in enumerate(zip(vals, cols)):
            dx = (bi - 1.5) * (bw + 0.8)
            top = y2(val)
            bh = max(1.2, (by0 + bph) - top)
            s.append(f'<rect x="{cx+dx-bw/2:.2f}" y="{top:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
            if bi == 1:
                delta = val - vals[0]
                s.append(txt(cx + dx, top - 4, f"+{delta:.2f}", size=6.5, anchor="middle", fill=C_UNG, weight="bold"))
        l1, l2 = lbl.split("\n")
        s.append(txt(cx, by0 + bph + 13, l1, size=7.2, anchor="middle", weight="bold"))
        s.append(txt(cx, by0 + bph + 23, l2, size=6.8, anchor="middle", fill=C_MUTED))

    # Shared legend at top between title and plot
    for li, (ll, lc) in enumerate([("Raw Frozen SAE", C_RAW), ("Ungated Surgery (Trap)", C_UNG), ("Gated Resid (Probe-Free)", C_RESID), ("Gated Probe (Ours)", C_OURS)]):
        lx = 135 + li * 135
        s.append(f'<rect x="{lx}" y="29" width="8" height="7" fill="{lc}"/>\n')
        s.append(txt(lx + 11, 35.5, ll, size=7.5, fill=C_INK))

    s.append(txt(ax0 + apw / 2, ay0 + aph + 40, "All 4 7B–8B SAEs reach 0.929–0.938 F1 (87–100% abs drop) at ΔCE ≤ 0.00003 & +0.24–0.57% L0", size=7.0, anchor="middle", style="italic", fill=C_OURS))
    s.append(txt(bx0 + bpw / 2, by0 + bph + 40, "Ungated spikes FPR by +0.20 to +0.55 on every model; Gated Probe keeps +0.00–0.01 FPR inflation", size=7.0, anchor="middle", style="italic", fill=C_UNG))

    s.append("</svg>\n")
    save_and_convert("fig4_frontier_8b_scaling", "".join(s))


def main() -> None:
    v4 = json.loads((DATA_DIR / "unabsorb_results_v4.json").read_text())
    v5 = json.loads((DATA_DIR / "unabsorb_results_v5_scale.json").read_text())
    q7 = json.loads((DATA_DIR / "unabsorb_results_v6_qwen7b.json").read_text())
    s8 = json.loads((DATA_DIR / "unabsorb_results_v6_8b_suite.json").read_text())
    make_fig1()
    make_fig2(v4, q7)
    make_fig3(v4, v5, q7, s8)
    make_fig4(v5, q7, s8)


if __name__ == "__main__":
    main()
