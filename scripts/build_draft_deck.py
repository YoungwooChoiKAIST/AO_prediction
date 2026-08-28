"""Assemble the DRAFT upgraded-figure PowerPoint from the panels produced by
scripts/make_draft_figures.py.

One slide per proposed figure (Fig 1/2/3/5), each with lettered panels, a
caption, and a provenance note. A leading slide summarises what is real vs what
the advisor's AI mock-up fabricated, and a closing slide explains why Fig 4
(XPS/SEM/TGA) cannot be produced from data we have.

Output: manuscript/figures/draft_v2/AO_figures_draft_v2.pptx
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "manuscript" / "figures" / "draft_v2"
OUTPPTX = FIG / "AO_figures_draft_v2.pptx"

NAVY = RGBColor(0x1a, 0x2b, 0x50)
GREEN = RGBColor(0x2e, 0x8b, 0x57)
ORANGE = RGBColor(0xc8, 0x7a, 0x0a)
GREY = RGBColor(0x55, 0x55, 0x55)
RED = RGBColor(0xc0, 0x2a, 0x2a)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _txt(slide, l, t, w, h, text, size=14, bold=False, color=NAVY,
         align=PP_ALIGN.LEFT, italic=False, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = ln
        f = r.font; f.size = Pt(size); f.bold = bold; f.italic = italic
        f.color.rgb = color
    return tb


def _pic(slide, path, l, t, max_w, max_h):
    """Add picture scaled to fit within (max_w, max_h), centred in that box."""
    with Image.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    box_ar = max_w / max_h
    if ar > box_ar:
        w = max_w; h = int(max_w / ar)
    else:
        h = max_h; w = int(max_h * ar)
    left = l + (max_w - w) // 2
    top = t + (max_h - h) // 2
    slide.shapes.add_picture(str(path), Emu(int(left)), Emu(int(top)),
                             width=Emu(int(w)), height=Emu(int(h)))


def _letter(slide, l, t, ch):
    _txt(slide, l, t, Inches(0.3), Inches(0.3), ch, size=16, bold=True, color=NAVY)


def title_bar(slide, text):
    bar = slide.shapes.add_textbox(Inches(0.35), Inches(0.15), SW - Inches(0.7), Inches(0.6))
    tf = bar.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = text
    r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY


def caption(slide, text):
    _txt(slide, Inches(0.35), SH - Inches(1.15), SW - Inches(0.7), Inches(1.05),
         text, size=10.5, color=GREY)


# ---------------------------------------------------------------------------
# Slide 0 — overview / honesty map
# ---------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
title_bar(s, "Figure upgrade plan — grounded in our actual results")
_txt(s, Inches(0.4), Inches(0.95), Inches(6.2), Inches(5.8),
     "WHAT WE CAN SHOW (real data / results)", size=14, bold=True, color=GREEN)
_txt(s, Inches(0.4), Inches(1.35), Inches(6.2), Inches(5.6),
     "• Erosion-yield distribution, ~1.8-decade range (n=37)\n"
     "• Chemistry grouping of the 37 training polymers\n"
     "• Property vs Ey trends: density (r=-0.72), oxygen index, ash, F/C\n"
     "• Two feature-importance views (Ridge β + ensemble permutation)\n"
     "• Parity: training LOOCV (R2=0.76), post-MISSE-2, PLAVIS + ×2.77\n"
     "• Null-baseline vs model bar chart (Table 1 numbers)\n"
     "• Model-derived design map (density × ash), clearly 'illustrative'\n"
     "• KOLON CPI genuine blind prediction (1.58e-24; ×2.77 -> 4.4e-24)\n"
     "• CORIN POSS-PI as a LITERATURE reference point (ref 11)\n"
     "• Concept schematics: LEO env., ML pipeline, discovery loop",
     size=11.5, color=NAVY)

_txt(s, Inches(6.9), Inches(0.95), Inches(6.0), Inches(5.8),
     "WHAT THE AI MOCK-UP FABRICATES (must NOT copy)", size=14, bold=True, color=RED)
_txt(s, Inches(6.9), Inches(1.35), Inches(6.0), Inches(5.6),
     "✗ Fig4 XPS / SEM / TGA curves — we ran no such experiments\n"
     "✗ 'Predicted vs measured new hybrids' (POSS-PI-5/15%, Ceramic-PI)\n"
     "   — these materials were never synthesized or measured by us\n"
     "✗ Benchmark bars 'Banks-de Groh 0.72', 'structure-aware 0.74',\n"
     "   'hybrid 0.82' — not computed; the paper states an out-of-sample\n"
     "   Banks-de Groh comparison was NOT possible\n"
     "✗ Top-predictor ranking with F/C=0.32 as #1 — our REAL permutation\n"
     "   ranking is O/C > oxygen index > density > N/C > ash (F/C is #7)\n"
     "✗ Ash-fraction axis to 0.4 — our real ash values top out near 0.06\n"
     "✗ PSX (polysiloxane) family count — none in the training set",
     size=11.5, color=NAVY)
_txt(s, Inches(0.4), SH - Inches(0.55), SW - Inches(0.8), Inches(0.4),
     "Provenance tags on every panel:  [DATA] = from CSVs   [MODEL] = model visualization   "
     "[SCHEMATIC] = concept sketch.  Fig 4 intentionally omitted (no experimental surface data).",
     size=10, italic=True, color=GREY)


# ---------------------------------------------------------------------------
# helper for a 2x2 panel figure slide
# ---------------------------------------------------------------------------
def figure_slide(title, panels, cap, layout="2x2"):
    s = prs.slides.add_slide(BLANK)
    title_bar(s, title)
    top0 = Inches(0.85)
    if layout == "2x2":
        cw, ch = Inches(6.2), Inches(2.75)
        pos = [(Inches(0.35), top0), (Inches(6.75), top0),
               (Inches(0.35), top0 + ch + Inches(0.15)),
               (Inches(6.75), top0 + ch + Inches(0.15))]
    elif layout == "1x4":
        cw, ch = Inches(3.15), Inches(5.3)
        pos = [(Inches(0.2) + i*(cw + Inches(0.08)), top0) for i in range(4)]
    elif layout == "3wide":
        cw, ch = Inches(4.25), Inches(5.3)
        pos = [(Inches(0.15) + i*(cw + Inches(0.1)), top0) for i in range(3)]
    for (letter, path), (l, t) in zip(panels, pos):
        _pic(s, path, l, t, cw, ch)
        _letter(s, l, t - Inches(0.05), letter)
    caption(s, cap)
    return s


# ---------------------------------------------------------------------------
# Fig 1
# ---------------------------------------------------------------------------
figure_slide(
    "Figure 1 | Problem, data landscape, and prediction pipeline",
    [("a", FIG / "fig1a_leo_schematic.png"),
     ("b", FIG / "fig1b_family_bar.png"),
     ("c", FIG / "fig1c_ey_hist.png"),
     ("d", FIG / "fig1d_pipeline_schematic.png")],
    "a, LEO atomic-oxygen environment and the erosion-yield definition (schematic). "
    "b, Chemistry grouping of the 37 MISSE-2 training polymers (heuristic — adjust as needed). "
    "c, Erosion-yield distribution spanning ~1.8 decades; Kapton-HN reference marked. "
    "d, Machine-learning pipeline: 14 tabulated + composition features -> log-space equal-weight "
    "ensemble of 4 learners. Role: define the problem and the data-driven approach.")

# ---------------------------------------------------------------------------
# Fig 2
# ---------------------------------------------------------------------------
figure_slide(
    "Figure 2 | Design rules recovered from the data",
    [("a", FIG / "fig2a_ridge_coef.png"),
     ("b", FIG / "fig2b_perm_importance.png"),
     ("c", FIG / "fig2c_density_scatter.png"),
     ("d", FIG / "fig2d_oxygenindex_scatter.png")],
    "a, Standardized RidgeCV coefficients (negative beta -> higher AO resistance). "
    "b, Ensemble permutation importance (non-linear). Both converge on composition ratios "
    "(F/C, N/C, O/C), oxygen index, density and ash fraction. c, Density vs erosion yield "
    "(colour = ash fraction): denser polymers erode less (r=-0.72). d, Oxygen index vs erosion "
    "yield (colour = F/C). Role: quantify the design axes. All panels [DATA].")

# ---------------------------------------------------------------------------
# Fig 3
# ---------------------------------------------------------------------------
figure_slide(
    "Figure 3 | Model performance and independent validation",
    [("a", FIG / "fig3a_parity_oof.png"),
     ("b", FIG / "fig3b_parity_test.png"),
     ("c", FIG / "fig3c_parity_experimental.png"),
     ("d", FIG / "fig3d_baseline_bar.png")],
    "a, Training leave-one-out parity, ensemble R2(log)=0.76. b, Post-MISSE-2 validation "
    "(9 unseen polymers, all within factor of 2). c, Experimental PLAVIS films: raw predictions "
    "under-predict (domain shift); a single ×2.77 facility calibration restores factor-of-2 "
    "agreement. d, Model decisively beats predict-mean / shuffled-target null baselines. "
    "Role: honest validation. All panels [DATA].")

# ---------------------------------------------------------------------------
# Fig 5
# ---------------------------------------------------------------------------
figure_slide(
    "Figure 5 | Design map and model-guided discovery outlook",
    [("a", FIG / "fig5a_design_map.png"),
     ("b", FIG / "fig5b_blind_prediction.png"),
     ("c", FIG / "fig5c_discovery_workflow.png")],
    "a, Model-predicted erosion-yield surface over density × ash fraction (other features at "
    "median) — an ILLUSTRATIVE design map [MODEL], not measurements; the high-density/high-ash "
    "corner is a predicted-resistant hypothesis. b, KOLON CPI genuine blind prediction in context "
    "of the measured PLAVIS spread and the CORIN POSS-PI literature point. c, Proposed model-guided "
    "discovery loop. Role: turn the surrogate into a screening tool WITHOUT claiming unmeasured data.",
    layout="3wide")

# ---------------------------------------------------------------------------
# Fig 4 note
# ---------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
title_bar(s, "Figure 4 (mechanism) — intentionally NOT drafted")
_txt(s, Inches(0.5), Inches(1.2), Inches(12.3), Inches(5.5),
     "The advisor's mock-up Fig 4 shows TGA ash-fraction curves, SEM before/after AO surface\n"
     "morphology, and XPS Si 2p / O 1s spectra for a SiO2 passivation mechanism.\n\n"
     "We have run none of these experiments, so drawing those curves would be fabricated data.\n\n"
     "Options that stay honest:\n"
     "   1. Omit Fig 4 for now (recommended until measurements exist).\n"
     "   2. Replace with a LITERATURE-only passivation schematic (cite CORIN / POSS-PI refs\n"
     "       11-14) clearly labelled as 'proposed mechanism from prior work' — no spectra.\n"
     "   3. Keep it on the roadmap: if KOLON CPI / PLAVIS films are later characterised by\n"
     "       XPS/SEM/TGA, this figure becomes real.\n\n"
     "Note: 'inorganic ash fraction' IS a real tabulated feature we use (Fig 2, Fig 5) — but a\n"
     "measured TGA curve for our specific films is a different thing we do not have.",
     size=14, color=NAVY)
caption(s, "Bottom line: everything in this deck is traceable to a CSV, a model output, or a "
           "labelled concept sketch. No experimental spectra or unmeasured hybrid yields.")

prs.save(str(OUTPPTX))
print("Saved deck:", OUTPPTX)
print("Slides:", len(prs.slides._sldIdLst))
