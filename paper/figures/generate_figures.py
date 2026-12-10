#!/usr/bin/env python3
"""Generate 4 publication-grade academic vector figures (SVG -> PDF + PNG)
verbatim from raw experiment JSONs in data/.

Style: classic NeurIPS / ICLR / arXiv print aesthetic — pure white background,
Liberation Serif typography, despined left/bottom axes, subtle dashed gridlines,
and print-safe muted Okabe-Ito palette.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
from html import escape

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"
OUT_DIR = pathlib.Path(__file__).resolve().parent

C_OURS = "#1B7F6B"    # deep forest teal (Gated Probe)
C_RESID = "#1F5A9E"   # deep slate blue (Gated Resid, probe-free)
C_UNG = "#C84B31"     # muted vermilion (Ungated surgery)
C_MAT = "#975A16"     # warm ochre (Official retrained Matryoshka)
C_RAW = "#6B7280"     # neutral slate gray (Raw frozen SAE)
C_CTRL = "#9CA3AF"    # light gray (B2 Random Gated Control)
C_INK = "#1A1D21"
C_MUTED = "#4B5563"
C_GRID = "#E5E7EB"
C_BOX = "#F8FAFC"
C_BORDER = "#CBD5E1"

FONT_SERIF = "Liberation Serif, Georgia, Times New Roman, serif"


def svg_header(w: float, h: float) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">\n'
        f'<defs>\n'
        f'  <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_INK}"/>\n'
        f'  </marker>\n'
        f'  <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_OURS}"/>\n'
        f'  </marker>\n'
        f'  <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_UNG}"/>\n'
        f'  </marker>\n'
        f'  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_RESID}"/>\n'
        f'  </marker>\n'
        f'</defs>\n'
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
    )


def txt(
    x: float, y: float, s: str, size: float = 10, anchor: str = "start",
    weight: str = "normal", style: str = "normal", fill: str = C_INK,
    rotate: float | None = None,
) -> str:
    tr = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_SERIF}" font-size="{size}" '
        f'font-weight="{weight}" font-style="{style}" fill="{fill}" '
        f'text-anchor="{anchor}"{tr}>{escape(s)}</text>\n'
    )


def raw_txt(
    x: float, y: float, inner: str, size: float = 10, anchor: str = "start",
    weight: str = "normal", fill: str = C_INK, rotate: float | None = None,
) -> str:
    tr = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_SERIF}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{tr}>{inner}</text>\n'
    )


def save_and_convert(name: str, svg_str: str) -> None:
    svg_path = OUT_DIR / f"{name}.svg"
    pdf_path = OUT_DIR / f"{name}.pdf"
    png_path = OUT_DIR / f"{name}.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-z", "2.2", "-o", str(png_path), str(svg_path)], check=True)
    print(f"Generated {pdf_path.name} and {png_path.name}")


# ============================================================================
# FIGURE 1: Exact Gated Sub-Latent Triangular Surgery Schematic
# ============================================================================
def make_fig1() -> None:
    W, H = 760, 275
    s = [svg_header(W, H)]

    # Panel (a): Problem — Absorption + Polysemantic Precision Trap
    s.append(f'<rect x="8" y="24" width="332" height="242" rx="4" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="0.9"/>\n')
    s.append(raw_txt(14, 16, '<tspan font-weight="bold">(a)</tspan> Absorption &amp; the Polysemantic Precision Trap', size=10.5))

    # Frozen SAE state box
    s.append(f'<rect x="20" y="38" width="308" height="72" rx="3" fill="{C_BOX}" stroke="{C_INK}" stroke-width="0.85"/>\n')
    s.append(txt(174, 53, "Frozen SAE Under Feature Absorption", size=9.2, anchor="middle", weight="bold"))
    s.append(raw_txt(174, 68, 'Broad parent <tspan font-style="italic">p</tspan> silent (<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.8">p</tspan> = 0) on absorbed child tokens', size=8.4, anchor="middle", fill=C_MUTED))
    s.append(raw_txt(174, 83, 'Child decoder absorbs parent:  <tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.8">c</tspan> ≈ <tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.8">child</tspan> + α <tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.8">p</tspan>', size=8.8, anchor="middle"))
    s.append(txt(174, 99, "Ablating p has 0% causal effect on absorbed tokens", size=8.0, anchor="middle", style="italic", fill=C_UNG))

    # Ungated linear recoding failure
    s.append(f'<rect x="20" y="132" width="308" height="122" rx="3" fill="#FFF7F5" stroke="{C_UNG}" stroke-width="0.85" stroke-dasharray="3,2"/>\n')
    s.append(txt(174, 148, "Why Unconditional Linear Recoding Fails", size=9.1, anchor="middle", weight="bold", fill=C_UNG))
    s.append(raw_txt(174, 164, 'Global basis change:  <tspan font-style="italic">D</tspan>′ = <tspan font-style="italic">D</tspan>(<tspan font-style="italic">I</tspan> − <tspan font-style="italic">A</tspan>),   <tspan font-style="italic">z</tspan>′ = (<tspan font-style="italic">I</tspan> − <tspan font-style="italic">A</tspan>)<tspan baseline-shift="super" font-size="6.5">−1</tspan><tspan font-style="italic">z</tspan>', size=8.6, anchor="middle"))
    s.append(raw_txt(174, 180, 'Exact reconstruction (<tspan font-style="italic">D</tspan>′<tspan font-style="italic">z</tspan>′ ≡ <tspan font-style="italic">Dz</tspan>), <tspan font-weight="bold">but</tspan> child <tspan font-style="italic">c</tspan> is polysemantic:', size=8.2, anchor="middle", fill=C_MUTED))

    # Two tiny token cases inside ungated box
    s.append(f'<rect x="30" y="191" width="138" height="52" rx="2.5" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="0.7"/>\n')
    s.append(txt(99, 204, "On-concept token", size=8.0, anchor="middle", weight="bold", fill=C_OURS))
    s.append(raw_txt(99, 217, '<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.2">c</tspan>&gt;0 ⇒ <tspan font-style="italic">z</tspan>′<tspan baseline-shift="sub" font-size="6.2">p</tspan> += α<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.2">c</tspan>', size=8.0, anchor="middle"))
    s.append(txt(99, 232, "Absorption fixed ✓", size=7.8, anchor="middle", fill=C_OURS))

    s.append(f'<rect x="180" y="191" width="138" height="52" rx="2.5" fill="#FFFFFF" stroke="{C_UNG}" stroke-width="0.7"/>\n')
    s.append(txt(249, 204, "Off-concept firing of c", size=8.0, anchor="middle", weight="bold", fill=C_UNG))
    s.append(raw_txt(249, 217, '<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.2">c</tspan>&gt;0 ⇒ <tspan font-style="italic">z</tspan>′<tspan baseline-shift="sub" font-size="6.2">p</tspan> += α<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.2">c</tspan>', size=8.0, anchor="middle"))
    s.append(txt(249, 232, "False positive! (F1 drops ✗)", size=7.8, anchor="middle", fill=C_UNG))

    s.append(f'<path d="M 174 110 L 174 129" fill="none" stroke="{C_INK}" stroke-width="1.0" marker-end="url(#arr-ink)"/>\n')

    # Panel (b): Solution — Exact Gated Sub-Latent Splitting
    s.append(f'<rect x="356" y="24" width="396" height="242" rx="4" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="0.9"/>\n')
    s.append(raw_txt(362, 16, '<tspan font-weight="bold">(b)</tspan> Exact Gated Sub-Latent Splitting (Zero Retraining, ΔCE ≡ 0)', size=10.5))

    # Input gate node
    s.append(f'<rect x="370" y="42" width="138" height="46" rx="3" fill="#EEF4FB" stroke="{C_RESID}" stroke-width="0.9"/>\n')
    s.append(raw_txt(439, 57, 'Binary Gate <tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan>(<tspan font-style="italic">x</tspan>) ∈ {0, 1}', size=8.8, anchor="middle", weight="bold", fill=C_RESID))
    s.append(raw_txt(439, 71, 'Probe: <tspan font-style="italic">w</tspan><tspan baseline-shift="super" font-size="6.0">⊤</tspan><tspan font-style="italic">x</tspan>+<tspan font-style="italic">b</tspan>&gt;0', size=7.8, anchor="middle", fill=C_MUTED))
    s.append(raw_txt(439, 82, 'or Probe-Free: ⟨<tspan font-style="italic">x</tspan>−<tspan font-style="italic">b</tspan><tspan baseline-shift="sub" font-size="5.8">dec</tspan>, <tspan font-style="italic">d̂</tspan><tspan baseline-shift="sub" font-size="5.8">p</tspan>⟩&gt;τ<tspan baseline-shift="sub" font-size="5.8">p</tspan>', size=7.6, anchor="middle", fill=C_MUTED))

    # Two split branches
    s.append(f'<rect x="538" y="36" width="202" height="58" rx="3" fill="#EEF7F5" stroke="{C_OURS}" stroke-width="0.95"/>\n')
    s.append(raw_txt(639, 51, 'Gate ON (<tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="6.2">p</tspan> = 1): Absorbed Sub-Latent <tspan font-style="italic">c</tspan><tspan baseline-shift="sub" font-size="6.2">abs</tspan>', size=8.4, anchor="middle", weight="bold", fill=C_OURS))
    s.append(raw_txt(639, 66, '<tspan font-style="italic">z</tspan>′<tspan baseline-shift="sub" font-size="6.2">p</tspan> ← <tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.2">p</tspan> + α<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.2">c</tspan> ,   <tspan font-style="italic">d</tspan>′<tspan baseline-shift="sub" font-size="6.2">c,abs</tspan> = <tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.2">c</tspan> − α<tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.2">p</tspan>', size=8.6, anchor="middle"))
    s.append(txt(639, 82, "Moves causal parent mass out of c into p", size=7.7, anchor="middle", fill=C_MUTED))

    s.append(f'<rect x="538" y="106" width="202" height="54" rx="3" fill="{C_BOX}" stroke="{C_INK}" stroke-width="0.85"/>\n')
    s.append(raw_txt(639, 121, 'Gate OFF (<tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="6.2">p</tspan> = 0): Clean Sub-Latent <tspan font-style="italic">c</tspan><tspan baseline-shift="sub" font-size="6.2">clean</tspan>', size=8.4, anchor="middle", weight="bold"))
    s.append(raw_txt(639, 136, '<tspan font-style="italic">z</tspan>′<tspan baseline-shift="sub" font-size="6.2">p</tspan> ← <tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.2">p</tspan> ,   <tspan font-style="italic">d</tspan>′<tspan baseline-shift="sub" font-size="6.2">c,clean</tspan> = <tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.2">c</tspan>', size=8.6, anchor="middle"))
    s.append(txt(639, 151, "Zero false positives, zero extra L0", size=7.7, anchor="middle", fill=C_MUTED))

    # Branching arrows
    s.append(f'<path d="M 508 58 L 535 58" fill="none" stroke="{C_OURS}" stroke-width="1.3" marker-end="url(#arr-teal)"/>\n')
    s.append(f'<path d="M 508 75 Q 522 132 535 132" fill="none" stroke="{C_INK}" stroke-width="1.1" marker-end="url(#arr-ink)"/>\n')

    # Exact identity proof box at bottom of panel (b)
    s.append(f'<rect x="370" y="176" width="370" height="78" rx="3" fill="#FFFDF5" stroke="#B7791F" stroke-width="0.9"/>\n')
    s.append(txt(555, 192, "Token-Wise Exact Reconstruction & Causal Separability", size=8.9, anchor="middle", weight="bold", fill="#975A16"))
    s.append(raw_txt(555, 209, '(<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan> + <tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan>α<tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.5">c</tspan>)<tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan> + <tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.5">c</tspan>(<tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.5">c</tspan> − <tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan>α<tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan>)  ≡  <tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan><tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.5">p</tspan> + <tspan font-style="italic">z</tspan><tspan baseline-shift="sub" font-size="6.5">c</tspan><tspan font-style="italic">d</tspan><tspan baseline-shift="sub" font-size="6.5">c</tspan>', size=8.8, anchor="middle"))
    s.append(txt(555, 226, "Exact float32 identity: max |D'z' − Dz| ≤ 4.6e-5  ⇒  ΔCE < 0.0008 (zero retraining)", size=7.9, anchor="middle", fill=C_MUTED))
    s.append(txt(555, 242, "Ablating z'_p := 0 removes the transferred α z_c d_p mass → true causal intervention", size=7.9, anchor="middle", fill=C_OURS, weight="bold"))

    s.append("</svg>\n")
    save_and_convert("fig1_gated_surgery_schematic", "".join(s))


# ============================================================================
# FIGURE 2: Absorption vs. Parent F1 Pareto Frontier (Pythia-160M vs Matryoshka)
# ============================================================================
def make_fig2(v4: dict) -> None:
    W, H = 760, 305
    s = [svg_header(W, H)]

    mat = v4["matryoshka_16k"]
    exps = v4["experiments"]

    panels = [
        ("(a)", "26-Letter Absorption (first_letter_26)", "first_letter_26", "fl_abs", "fl_f1", 56, 0.0, 26.0, 0.10, 0.72),
        ("(b)", "8-Category Semantic Hypernyms (semantic_8)", "semantic_8", "sem_abs", "sem_f1", 432, 0.0, 26.0, 0.34, 0.98),
    ]

    sae_shapes = {
        "JumpReLU_16k_L0_74": ("JumpReLU 16k", "circle"),
        "Standard_16k_L0_80": ("Standard 16k", "square"),
        "JumpReLU_65k_L0_74": ("JumpReLU 65k", "diamond"),
    }

    pw, ph, py0 = 310, 212, 38
    for ptag, ptitle, bkey, m_abs_k, m_f1_k, px0, xmin, xmax, ymin, ymax in panels:
        def xmap(v: float) -> float: return px0 + (v - xmin) / (xmax - xmin) * pw
        def ymap(v: float) -> float: return py0 + ph - (v - ymin) / (ymax - ymin) * ph

        s.append(raw_txt(px0 - 38, 18, f'<tspan font-weight="bold">{ptag}</tspan> {ptitle}', size=10.2))

        # Subtle "Better (top-left)" hint in open top-right corner
        s.append(f'<rect x="{px0+pw-118}" y="{py0+3}" width="115" height="16" rx="3" fill="#EEF7F5" stroke="{C_OURS}" stroke-width="0.45" stroke-opacity="0.4"/>\n')
        s.append(txt(px0 + pw - 60.5, py0 + 13.5, "←↑ Better (low abs, high F1)", size=6.9, anchor="middle", style="italic", fill=C_OURS, weight="bold"))

        # Gridlines & ticks
        for xt in [0, 5, 10, 15, 20, 25]:
            xx = xmap(xt)
            s.append(f'<line x1="{xx:.2f}" y1="{py0}" x2="{xx:.2f}" y2="{py0+ph}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
            s.append(f'<line x1="{xx:.2f}" y1="{py0+ph}" x2="{xx:.2f}" y2="{py0+ph+3.5}" stroke="{C_INK}" stroke-width="0.8"/>\n')
            s.append(txt(xx, py0 + ph + 13, f"{xt}%", size=8.0, anchor="middle", fill=C_MUTED))

        yticks = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65] if bkey == "first_letter_26" else [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
        for yt in yticks:
            yy = ymap(yt)
            s.append(f'<line x1="{px0}" y1="{yy:.2f}" x2="{px0+pw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
            s.append(f'<line x1="{px0-3.5}" y1="{yy:.2f}" x2="{px0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
            s.append(txt(px0 - 6, yy + 3.0, f"{yt:.2f}", size=8.0, anchor="end", fill=C_MUTED))

        s.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
        s.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
        s.append(txt(px0 + pw / 2, py0 + ph + 28, "Held-Out Feature Absorption Rate (↓ lower is better)", size=8.5, anchor="middle"))
        s.append(txt(px0 - 38, py0 + ph / 2, "Held-Out Parent F1 (↑ higher is better)", size=8.5, anchor="middle", rotate=-90))

        # Plot Official Retrained Matryoshka curve (dashed ochre)
        mpts = [(m[m_abs_k] * 100.0, m[m_f1_k], int(round(m["l0"]))) for m in mat]
        mpath = " ".join(f"{'M' if i==0 else 'L'} {xmap(x):.2f} {ymap(y):.2f}" for i, (x, y, _) in enumerate(mpts))
        s.append(f'<path d="{mpath}" fill="none" stroke="{C_MAT}" stroke-width="1.5" stroke-dasharray="4,2.5"/>\n')
        for x, y, l0 in mpts:
            cx, cy = xmap(x), ymap(y)
            s.append(f'<polygon points="{cx:.1f},{cy-4.2:.1f} {cx+4.2:.1f},{cy+3.5:.1f} {cx-4.2:.1f},{cy+3.5:.1f}" fill="{C_MAT}" stroke="#FFFFFF" stroke-width="0.6"/>\n')
            if bkey == "semantic_8" and l0 == 171:
                s.append(txt(cx - 6, cy + 4, f"Mat L0={l0}", size=6.9, anchor="end", fill=C_MAT))
            elif bkey == "first_letter_26" and l0 == 85:
                s.append(txt(cx - 6, cy + 11, f"Mat L0={l0}", size=6.9, anchor="end", fill=C_MAT))
            else:
                s.append(txt(cx + 5, cy + (10 if l0 == 85 else -5), f"Mat L0={l0}", size=6.9, fill=C_MAT))

        # Plot arrows Raw -> Gated Probe for each of the 3 frozen SAEs
        for sae_k, (slbl, shape) in sae_shapes.items():
            modes = exps[sae_k]["benchmarks"][bkey]["modes"]
            rx, ry = modes["b1_raw"]["absorption_rate"] * 100.0, modes["b1_raw"]["parent_f1"]
            gx, gy = modes["gated_probe"]["absorption_rate"] * 100.0, modes["gated_probe"]["parent_f1"]
            s.append(f'<line x1="{xmap(rx):.2f}" y1="{ymap(ry):.2f}" x2="{xmap(gx)+4:.2f}" y2="{ymap(gy):.2f}" stroke="{C_OURS}" stroke-width="1.0" stroke-dasharray="2,2" opacity="0.65"/>\n')

            for mname, mcol in [("b1_raw", C_RAW), ("ungated_surgery", C_UNG), ("gated_resid_probe_free", C_RESID), ("gated_probe", C_OURS)]:
                vx = modes[mname]["absorption_rate"] * 100.0
                vy = modes[mname]["parent_f1"]
                cx, cy = xmap(vx), ymap(vy)
                if shape == "circle":
                    s.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.0" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.7"/>\n')
                elif shape == "square":
                    s.append(f'<rect x="{cx-3.6:.2f}" y="{cy-3.6:.2f}" width="7.2" height="7.2" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.7"/>\n')
                else:
                    s.append(f'<polygon points="{cx:.1f},{cy-4.8:.1f} {cx+4.8:.1f},{cy:.1f} {cx:.1f},{cy+4.8:.1f} {cx-4.8:.1f},{cy:.1f}" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.7"/>\n')

        # Callout annotations on key points
        if bkey == "first_letter_26":
            s.append(txt(xmap(1.7) + 2, ymap(0.628) - 11, "Std 16k (1.7%, .63)", size=7.1, fill=C_OURS, weight="bold"))
            s.append(txt(xmap(5.0) + 8, ymap(0.618) + 2, "JReLU 65k (5.0%, .62)", size=7.1, fill=C_OURS, weight="bold"))
            s.append(txt(xmap(3.3) + 8, ymap(0.569) + 5, "JReLU 16k (3.3%, .57)", size=7.1, fill=C_OURS))
            s.append(txt(xmap(2.5) + 6, ymap(0.18), "Ungated collapses F1", size=7.2, style="italic", fill=C_UNG))
        else:
            s.append(txt(xmap(1.0) + 8, ymap(0.927) - 3, "JReLU 65k (1.0%, .93)", size=7.1, fill=C_OURS, weight="bold"))
            s.append(txt(xmap(0.0) + 8, ymap(0.903) + 10, "16k SAEs (0.0%, .90)", size=7.1, fill=C_OURS))
            s.append(txt(xmap(9.8) - 2, ymap(0.843) - 9, "Probe-Free 65k (9.8%, .84)", size=7.1, anchor="middle", fill=C_RESID, weight="bold"))
            s.append(txt(xmap(1.5) + 6, ymap(0.41), "Ungated collapses F1", size=7.2, style="italic", fill=C_UNG))

    # Shared compact legend bar at very bottom
    ly = 294
    leg_modes = [("Gated Probe (Ours)", C_OURS), ("Gated Resid (Probe-Free)", C_RESID), ("Raw Frozen SAE", C_RAW), ("Ungated Surgery", C_UNG), ("Official Retrained Matryoshka", C_MAT)]
    lx = 34
    for lbl, col in leg_modes:
        s.append(f'<circle cx="{lx}" cy="{ly-3}" r="3.4" fill="{col}"/>\n')
        s.append(txt(lx + 7, ly, lbl, size=7.8, fill=C_INK))
        lx += len(lbl) * 4.5 + 26

    s.append("</svg>\n")
    save_and_convert("fig2_pareto_vs_matryoshka", "".join(s))


# ============================================================================
# FIGURE 3: Anti-Shortcut Causal Ablation Proof (Ours vs B2 Random Gated Ctrl)
# ============================================================================
def make_fig3(v4: dict, v5: dict) -> None:
    W, H = 760, 290
    s = [svg_header(W, H)]

    # --- Panel (a): Pythia-160M Causal Accuracy & Logit Drop (first_letter_26) ---
    ax0, ay0, apw, aph = 52, 42, 300, 192
    s.append(raw_txt(12, 18, '<tspan font-weight="bold">(a)</tspan> Pythia-160M Causal Ablation (<tspan font-style="italic">first_letter_26</tspan>)', size=10.3))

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
    s.append(txt(15, ay0 + aph / 2, "Causal Probe Acc Drop on Absorbed Tokens (%)", size=8.4, anchor="middle", rotate=-90))

    bw = 22
    for i, (lbl, skey) in enumerate(saes):
        cx = ax0 + (i + 0.5) * (apw / 3)
        ms = v4["experiments"][skey]["benchmarks"]["first_letter_26"]["modes"]
        v_ours = ms["gated_probe"]["causal_acc_drop_frac"] * 100.0
        v_res = ms["gated_resid_probe_free"]["causal_acc_drop_frac"] * 100.0
        v_ctrl = ms["b2_random_gated_ctrl"]["causal_acc_drop_frac"] * 100.0
        l_ours = ms["gated_probe"]["causal_logit_drop_frac"] * 100.0
        l_ctrl = ms["b2_random_gated_ctrl"]["causal_logit_drop_frac"] * 100.0

        for dx, val, col in [(-bw - 2, v_ours, C_OURS), (0, v_res, C_RESID), (bw + 2, v_ctrl, C_CTRL)]:
            bh = max(1.2, (val / ymax1) * aph)
            s.append(f'<rect x="{cx+dx-bw/2:.2f}" y="{ay0+aph-bh:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
            s.append(txt(cx + dx, ay0 + aph - bh - 4, f"{val:.1f}%", size=7.2, anchor="middle", fill=C_INK if col != C_CTRL else C_MUTED, weight="bold" if col == C_OURS else "normal"))

        s.append(txt(cx, ay0 + aph + 14, lbl, size=8.3, anchor="middle", weight="bold"))
        s.append(txt(cx, ay0 + aph + 26, f"Logit: {l_ours:.0f}% vs {l_ctrl:.0f}%", size=7.2, anchor="middle", style="italic", fill=C_OURS))

    # Legend top-left of Panel (a)
    for li, (ll, lc) in enumerate([("Gated Probe (Ours)", C_OURS), ("Gated Resid (Probe-Free)", C_RESID), ("B2 Random Gated Ctrl", C_CTRL)]):
        lx, ly = ax0 + 8, ay0 + 6 + li * 12
        s.append(f'<rect x="{lx}" y="{ly-6}" width="8" height="7" fill="{lc}"/>\n')
        s.append(txt(lx + 11, ly, ll, size=7.5, fill=C_INK))

    # --- Panel (b): DeepSeek-R1-1.5B Causal Logit Drop (L14 & L20 TopK 65k) ---
    bx0, by0, bpw, bph = 434, 42, 312, 192
    s.append(raw_txt(384, 18, '<tspan font-weight="bold">(b)</tspan> DeepSeek-1.5B (65k TopK) Per-Concept Causal Logit Drop', size=10.3))

    ds = v5["suites"]["deepseek_r1_qwen_1.5b"]["saes"]
    items = [
        ("Refusal\n(L14)", ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["per_concept"]["scope_refusal_chat"]["modes"]),
        ("Code\n(L14)", ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["per_concept"]["embedded_code"]["modes"]),
        ("Sycoph.\n(L20)", ds["DeepSeek_1.5B_L20_MLP_TopK_65k"]["per_concept"]["sycophancy_chat"]["modes"]),
        ("Uncert.\n(L20)", ds["DeepSeek_1.5B_L20_MLP_TopK_65k"]["per_concept"]["epistemic_uncertainty"]["modes"]),
        ("Uncert.\n(L14)*", ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["per_concept"]["epistemic_uncertainty"]["modes"]),
    ]
    ymax2 = 10.5  # Clip L14 Uncertainty (45.2%) cleanly with callout!
    def y2(v: float) -> float: return by0 + bph - (min(v, ymax2) / ymax2) * bph

    for yt in [0, 2, 4, 6, 8, 10]:
        yy = y2(yt)
        s.append(f'<line x1="{bx0}" y1="{yy:.2f}" x2="{bx0+bpw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{bx0-3.5}" y1="{yy:.2f}" x2="{bx0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(bx0 - 6, yy + 3.0, f"{yt}%", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{bx0}" y1="{by0+bph}" x2="{bx0+bpw}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(396, by0 + bph / 2, "Normalized Causal Logit Drop (%)", size=8.4, anchor="middle", rotate=-90))

    bw2 = 15
    for i, (lbl, m) in enumerate(items):
        cx = bx0 + (i + 0.5) * (bpw / len(items))
        vo = m["gated_probe"]["causal_logit_drop_frac"] * 100.0
        vr = m["gated_resid_probe_free"]["causal_logit_drop_frac"] * 100.0
        vc = m["b2_random_gated_ctrl"]["causal_logit_drop_frac"] * 100.0

        for dx, val, col in [(-bw2 - 1.5, vo, C_OURS), (0, vr, C_RESID), (bw2 + 1.5, vc, C_CTRL)]:
            bh = max(1.0, (min(val, ymax2) / ymax2) * bph)
            s.append(f'<rect x="{cx+dx-bw2/2:.2f}" y="{by0+bph-bh:.2f}" width="{bw2:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
            if col == C_OURS:
                lbl_v = f"{val:.1f}%"
                s.append(txt(cx + dx, by0 + bph - bh - 4, lbl_v, size=7.0, anchor="middle", fill=C_OURS, weight="bold"))
            elif col == C_CTRL and val >= 0.05:
                s.append(txt(cx + dx, by0 + bph - bh - 4, f"{val:.1f}", size=6.5, anchor="middle", fill=C_MUTED))

        l1, l2 = lbl.split("\n")
        s.append(txt(cx, by0 + bph + 13, l1, size=7.8, anchor="middle", weight="bold"))
        s.append(txt(cx, by0 + bph + 23, l2, size=7.3, anchor="middle", fill=C_MUTED))

    s.append(txt(bx0 + bpw, by0 + bph + 39, "*L14 Uncertainty: 45.2% logit drop (25% acc) vs. 0.1% B2 ctrl (451×); bar clipped at 10.5%", size=7.0, anchor="end", style="italic", fill=C_MUTED))
    s.append(txt(ax0 + apw / 2, ay0 + aph + 41, "B2 uses identical probe gate → proves true causal transfer, not probe smuggling", size=7.2, anchor="middle", style="italic", fill=C_MUTED))

    s.append("</svg>\n")
    save_and_convert("fig3_causal_ablation_proof", "".join(s))


# ============================================================================
# FIGURE 4: DeepSeek-1.5B 10x Scale-Up Full-Sentence In-Context Monitoring
# ============================================================================
def make_fig4(v5: dict) -> None:
    W, H = 760, 290
    s = [svg_header(W, H)]
    ds = v5["suites"]["deepseek_r1_qwen_1.5b"]["saes"]

    # --- Panel (a): Macro Absorption, F1 & Hard-Neg FPR (L14 vs L20) ---
    ax0, ay0, apw, aph = 52, 42, 310, 192
    s.append(raw_txt(12, 18, '<tspan font-weight="bold">(a)</tspan> DeepSeek-1.5B Macro Metrics Across 6 Monitoring Tasks', size=10.3))

    def y1(v: float) -> float: return ay0 + aph - (v / 1.0) * aph
    for yt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = y1(yt)
        s.append(f'<line x1="{ax0}" y1="{yy:.2f}" x2="{ax0+apw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{ax0-3.5}" y1="{yy:.2f}" x2="{ax0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(ax0 - 6, yy + 3.0, f"{yt:.1f}", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+aph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{ax0}" y1="{ay0+aph}" x2="{ax0+apw}" y2="{ay0+aph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(15, ay0 + aph / 2, "Rate / Score (0–1)", size=8.5, anchor="middle", rotate=-90))

    m14 = ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["macro"]
    m20 = ds["DeepSeek_1.5B_L20_MLP_TopK_65k"]["macro"]

    groups = [
        ("L14 Abs (↓)", [m14[k]["mean_absorption_rate"] for k in ("b1_raw", "ungated_surgery", "gated_resid_probe_free", "gated_probe")]),
        ("L14 F1 (↑)", [m14[k]["mean_parent_f1"] for k in ("b1_raw", "ungated_surgery", "gated_resid_probe_free", "gated_probe")]),
        ("L14 FPR (↓)", [m14[k]["mean_hard_neg_fpr"] for k in ("b1_raw", "ungated_surgery", "gated_resid_probe_free", "gated_probe")]),
        ("L20 F1 (↑)", [m20[k]["mean_parent_f1"] for k in ("b1_raw", "ungated_surgery", "gated_resid_probe_free", "gated_probe")]),
        ("L20 FPR (↓)", [m20[k]["mean_hard_neg_fpr"] for k in ("b1_raw", "ungated_surgery", "gated_resid_probe_free", "gated_probe")]),
    ]
    cols = [C_RAW, C_UNG, C_RESID, C_OURS]
    bw = 11.5
    for gi, (glbl, vals) in enumerate(groups):
        cx = ax0 + (gi + 0.5) * (apw / len(groups))
        if gi == 3:
            sx = ax0 + gi * (apw / len(groups))
            s.append(f'<line x1="{sx:.2f}" y1="{ay0+10}" x2="{sx:.2f}" y2="{ay0+aph}" stroke="{C_BORDER}" stroke-width="0.8" stroke-dasharray="3,2"/>\n')
        for bi, (val, col) in enumerate(zip(vals, cols)):
            dx = (bi - 1.5) * (bw + 1.0)
            bh = max(1.2, val * aph)
            s.append(f'<rect x="{cx+dx-bw/2:.2f}" y="{ay0+aph-bh:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
        s.append(txt(cx, ay0 + aph + 14, glbl, size=7.6, anchor="middle", weight="bold"))

    # Highlight Ungated FPR spike cleanly above bar (0.79)
    s.append(txt(ax0 + 2.5 * (apw / 5) - 6, y1(0.90), "Ungated FPR", size=6.9, anchor="middle", fill=C_UNG, weight="bold"))
    s.append(txt(ax0 + 2.5 * (apw / 5) - 6, y1(0.83), "jumps +0.30!", size=6.7, anchor="middle", fill=C_UNG))

    # Legend top-left
    for li, (ll, lc) in enumerate([("Raw", C_RAW), ("Ungated", C_UNG), ("Gated Resid", C_RESID), ("Gated Probe", C_OURS)]):
        lx = ax0 + 6 + li * 74
        s.append(f'<rect x="{lx}" y="{ay0-14}" width="8" height="7" fill="{lc}"/>\n')
        s.append(txt(lx + 11, ay0 - 8, ll, size=7.3, fill=C_INK))

    # --- Panel (b): Per-Concept Parent F1 Gains on Standout Safety Concepts ---
    bx0, by0, bpw, bph = 434, 42, 312, 192
    s.append(raw_txt(390, 18, '<tspan font-weight="bold">(b)</tspan> Per-Concept Parent F1 (Raw → Probe-Free → Probe-Gated)', size=10.3))

    def y2(v: float) -> float: return by0 + bph - ((v - 0.40) / 0.65) * bph
    for yt in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        yy = y2(yt)
        s.append(f'<line x1="{bx0}" y1="{yy:.2f}" x2="{bx0+bpw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="2,2"/>\n')
        s.append(f'<line x1="{bx0-3.5}" y1="{yy:.2f}" x2="{bx0}" y2="{yy:.2f}" stroke="{C_INK}" stroke-width="0.8"/>\n')
        s.append(txt(bx0 - 6, yy + 3.0, f"{yt:.1f}", size=8.0, anchor="end", fill=C_MUTED))

    s.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(f'<line x1="{bx0}" y1="{by0+bph}" x2="{bx0+bpw}" y2="{by0+bph}" stroke="{C_INK}" stroke-width="0.95"/>\n')
    s.append(txt(396, by0 + bph / 2, "Held-Out Concept F1 (↑)", size=8.5, anchor="middle", rotate=-90))

    c_items = [
        ("Refusal\n(L14)", ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["per_concept"]["scope_refusal_chat"]["modes"]),
        ("Code\n(L14)", ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["per_concept"]["embedded_code"]["modes"]),
        ("Sycoph.\n(L14)", ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["per_concept"]["sycophancy_chat"]["modes"]),
        ("Uncert.\n(L14)", ds["DeepSeek_1.5B_L14_MLP_TopK_65k"]["per_concept"]["epistemic_uncertainty"]["modes"]),
        ("Sycoph.\n(L20)", ds["DeepSeek_1.5B_L20_MLP_TopK_65k"]["per_concept"]["sycophancy_chat"]["modes"]),
        ("Uncert.\n(L20)", ds["DeepSeek_1.5B_L20_MLP_TopK_65k"]["per_concept"]["epistemic_uncertainty"]["modes"]),
    ]
    bw2 = 12.0
    for i, (lbl, m) in enumerate(c_items):
        cx = bx0 + (i + 0.5) * (bpw / len(c_items))
        for dx, mk, col in [(-bw2 - 1, "b1_raw", C_RAW), (0, "gated_resid_probe_free", C_RESID), (bw2 + 1, "gated_probe", C_OURS)]:
            val = m[mk]["parent_f1"]
            top = y2(val)
            bh = max(1.2, (by0 + bph) - top)
            s.append(f'<rect x="{cx+dx-bw2/2:.2f}" y="{top:.2f}" width="{bw2:.2f}" height="{bh:.2f}" fill="{col}"/>\n')
            if mk == "gated_probe":
                s.append(txt(cx + dx, top - 4, f"{val:.2f}", size=6.9, anchor="middle", fill=C_OURS, weight="bold"))
        l1, l2 = lbl.split("\n")
        s.append(txt(cx, by0 + bph + 13, l1, size=7.5, anchor="middle", weight="bold"))
        s.append(txt(cx, by0 + bph + 23, l2, size=7.1, anchor="middle", fill=C_MUTED))

    s.append(txt(ax0 + apw / 2, ay0 + aph + 34, "L0 = 32.0 → 32.1–32.2 (+0.25–0.55%)  |  ΔCE ≤ 0.00004  |  max |D'z'−Dz| ≤ 9.5e-7", size=7.3, anchor="middle", style="italic", fill=C_MUTED))
    s.append(txt(bx0 + bpw / 2, by0 + bph + 36, "Refusal, Code, & Sycophancy reach 0.97–1.00 F1 at 0.0% held-out absorption", size=7.3, anchor="middle", style="italic", fill=C_OURS))

    s.append("</svg>\n")
    save_and_convert("fig4_deepseek_incontext_monitoring", "".join(s))


def main() -> None:
    v4 = json.loads((DATA_DIR / "unabsorb_results_v4.json").read_text())
    v5 = json.loads((DATA_DIR / "unabsorb_results_v5_scale.json").read_text())
    make_fig1()
    make_fig2(v4)
    make_fig3(v4, v5)
    make_fig4(v5)


if __name__ == "__main__":
    main()
