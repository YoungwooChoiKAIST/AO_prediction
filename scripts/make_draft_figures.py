"""Generate DRAFT upgraded manuscript figure panels.

This produces the individual panels for a proposed multi-panel figure set
(Fig 1/2/3/5) that stays strictly grounded in the data and results we actually
have. Panels are tagged by provenance in their on-figure caption:

    [DATA]      computed directly from training/validation CSVs
    [MODEL]     a model-derived visualization (clearly an illustration)
    [SCHEMATIC] a hand-drawn concept sketch, no data plotted

Nothing here fabricates measurements we do not possess (no XPS/SEM/TGA curves,
no synthesized-hybrid erosion yields, no Banks-de Groh benchmark numbers).

Output: manuscript/figures/draft_v2/*.png
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "manuscript" / "figures" / "draft_v2"
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "runs_final" / "20260810_164937"
TARGET = "MISSE-2 erosion yield (cm^3/atom)"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})
BLUE, RED, PURPLE, ORANGE, GREEN, GREY = (
    "#3b7dd8", "#e2483d", "#7d5bd6", "#f0a12e", "#3bb273", "#8a8a8a")


def _prov(ax, tag):
    """Stamp a provenance tag in the corner of a panel."""
    colors = {"DATA": GREEN, "MODEL": ORANGE, "SCHEMATIC": GREY}
    ax.text(0.985, 0.02, tag, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="white", weight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc=colors[tag], ec="none", alpha=0.9))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_all():
    tr = pd.read_csv(ROOT / "training.csv", encoding="utf-8-sig")
    va = pd.read_csv(ROOT / "validation(post-MISSE-2).csv", encoding="utf-8-sig")
    ex = pd.read_csv(ROOT / "validation(experimental).csv", encoding="utf-8-sig")
    # normalise the awkward CTE column name
    for df in (tr, va, ex):
        df.columns = [c.replace("\n", " ").replace("\r", " ").strip() for c in df.columns]
    return tr, va, ex


def classify_family(row):
    """Transparent, adjustable chemistry grouping (heuristic, NOT authoritative).

    Groups: Fluoropolymer / Polyimide & heteroaromatic / Hydrocarbon / Other heteroatom.
    Printed to stdout so the user can verify and edit.
    """
    name = str(row.get("Name", "")).lower()
    ab = str(row.get("Abbrev", "")).lower()
    formula = str(row.get("Formula", ""))
    has_F = "F" in formula and ("f" not in formula[:0])  # crude element check below
    # proper element presence
    import re
    elems = dict(re.findall(r"([A-Z][a-z]?)(\d*)", formula))
    has_F = "F" in elems
    has_N = "N" in elems
    aromatic_keys = ("imide", "kevlar", "nomex", "zylon", "benzimid", "pbo", "pbi")
    if has_F and not has_N:
        return "Fluoropolymer"
    if any(k in name for k in aromatic_keys) or ab in ("ppdt (kevlar)", "pbo (zylon)", "pbi", "pppa (nomex)"):
        return "Polyimide / heteroaromatic"
    if ab in ("pe", "ps", "pp", "abs") or name in ("polyethylene", "polystyrene", "polypropylene"):
        return "Hydrocarbon"
    return "Other heteroatom (O/N/S/Cl)"


# ---------------------------------------------------------------------------
# FIGURE 1 — problem & data landscape
# ---------------------------------------------------------------------------
def fig1a_leo_schematic():
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("LEO atomic-oxygen environment")
    earth = Circle((3, 3), 2.6, fc="#1f6f43", ec="none"); ax.add_patch(earth)
    ax.text(3, 3, "Earth", color="white", ha="center", va="center", weight="bold")
    th = np.linspace(0.15, 1.45, 100)
    ax.plot(3 + 5.6*np.cos(th), 3 + 5.6*np.sin(th), ls="--", color=BLUE, lw=1.2)
    ax.text(7.4, 8.0, "LEO orbit (~200–700 km)", color=BLUE, fontsize=9)
    # spacecraft
    ax.add_patch(FancyBboxPatch((7.0, 6.2), 1.1, 0.6, boxstyle="round,pad=0.05",
                                fc="#c9c9c9", ec="black"))
    ax.plot([6.4, 7.0], [6.5, 6.5], color="#3b7dd8", lw=3)
    ax.plot([8.1, 8.7], [6.5, 6.5], color="#3b7dd8", lw=3)
    ax.text(7.55, 7.1, "spacecraft\npolymer surface", ha="center", fontsize=8)
    # velocity + AO flux
    ax.add_patch(FancyArrowPatch((7.55, 6.9), (6.6, 7.6), arrowstyle="->",
                                 mutation_scale=14, color=GREEN, lw=2))
    ax.text(6.3, 7.7, "v ≈ 7.7 km/s", color=GREEN, fontsize=8)
    for dx in (-0.35, 0, 0.35):
        ax.add_patch(FancyArrowPatch((7.55+dx, 5.3), (7.55+dx, 6.15), arrowstyle="->",
                                     mutation_scale=12, color=RED, lw=1.6))
    ax.text(7.55, 4.9, "AO flux 10¹⁴–10¹⁵ cm⁻² s⁻¹\n~5 eV impact", ha="center",
            color=RED, fontsize=8)
    ax.text(0.2, 0.5, "Erosion yield $E_y$ = polymer volume removed per O atom (cm³/atom)",
            fontsize=8, style="italic")
    _prov(ax, "SCHEMATIC")
    fig.savefig(OUT / "fig1a_leo_schematic.png"); plt.close(fig)


def fig1b_family_bar(tr):
    fams = tr.apply(classify_family, axis=1)
    counts = fams.value_counts()
    print("[fig1b] chemistry grouping (training n=%d):" % len(tr))
    for k, v in counts.items():
        print(f"    {k}: {v}")
    order = ["Fluoropolymer", "Polyimide / heteroaromatic",
             "Other heteroatom (O/N/S/Cl)", "Hydrocarbon"]
    order = [o for o in order if o in counts.index]
    vals = [counts[o] for o in order]
    cols = [BLUE, RED, PURPLE, GREEN]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    bars = ax.bar(range(len(order)), vals, color=cols[:len(order)])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.replace(" / ", "/\n").replace(" (", "\n(") for o in order],
                       fontsize=8)
    ax.set_ylabel("Number of polymers")
    ax.set_title("Training-set chemistry grouping\n(37 MISSE-2 polymers)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.15, str(v), ha="center", weight="bold")
    ax.set_ylim(0, max(vals)+2)
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig1b_family_bar.png"); plt.close(fig)


def fig1c_ey_hist(tr, va):
    y_tr = np.log10(tr[TARGET].astype(float).values)
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.hist(y_tr, bins=np.arange(np.floor(y_tr.min()), np.ceil(y_tr.max())+0.25, 0.25),
            color=BLUE, edgecolor="white", alpha=0.9, label="Training (n=37)")
    ax.axvline(np.log10(2.81e-24), color=RED, ls="--", lw=1.5)
    ax.text(np.log10(2.81e-24)+0.03, ax.get_ylim()[1]*0.9, "Kapton-HN\n(reference)",
            color=RED, fontsize=8)
    ax.set_xlabel("log₁₀ erosion yield (cm³ atom⁻¹)")
    ax.set_ylabel("Count")
    span = y_tr.max() - y_tr.min()
    ax.set_title(f"Erosion-yield distribution\n(~{span:.1f} decades dynamic range)")
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig1c_ey_hist.png"); plt.close(fig)


def fig1d_pipeline_schematic():
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    ax.set_title("Machine-learning prediction pipeline", loc="center")
    boxes = [
        ("9 bulk properties\n+ 5 composition\nratios (14 feat.)", BLUE),
        ("median impute →\nstandardize\n(per fold)", PURPLE),
        ("4 base learners\nRidge · GPR ·\nXGB-RF · XGB-GB", GREEN),
        ("log-space\nequal-weight\nensemble", ORANGE),
        ("predicted $E_y$\n(cm³/atom)", RED),
    ]
    x = 0.3; w = 1.7; gap = 0.25
    centers = []
    for txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.8), w, 1.4, boxstyle="round,pad=0.06",
                                    fc=col, ec="none", alpha=0.9))
        ax.text(x+w/2, 1.5, txt, ha="center", va="center", color="white",
                fontsize=8.5, weight="bold")
        centers.append(x+w/2); x += w + gap
    for i in range(len(centers)-1):
        ax.add_patch(FancyArrowPatch((centers[i]+w/2, 1.5), (centers[i+1]-w/2, 1.5),
                                     arrowstyle="-|>", mutation_scale=14, color="black", lw=1.4))
    ax.text(5.0, 0.35, "Trained & validated on 37 MISSE-2 polymers · LOOCV (37 folds) · "
            "log₁₀ target · 1-SE ensemble weighting", ha="center", fontsize=8, style="italic")
    _prov(ax, "SCHEMATIC")
    fig.savefig(OUT / "fig1d_pipeline_schematic.png"); plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 2 — design rules from data
# ---------------------------------------------------------------------------
def fig2a_ridge():
    df = pd.read_csv(RUN / "feature_importance_ridge.csv")
    df = df.reindex(df["abs_coef"].sort_values(ascending=True).index)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    cols = [RED if c < 0 else BLUE for c in df["coef"]]
    ax.barh(df["feature"], df["coef"], color=cols)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Standardized RidgeCV coefficient β")
    ax.set_title("Linear feature importance\n(negative β → more AO-resistant)")
    ax.tick_params(axis="y", labelsize=8)
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig2a_ridge_coef.png"); plt.close(fig)


def fig2b_perm():
    df = pd.read_csv(RUN / "permutation_importance_blender.csv")
    df = df.sort_values("delta_rmse")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.barh(df["feature"], df["delta_rmse"]*1e25, color=PURPLE,
            xerr=df["std"]*1e25, ecolor=GREY, capsize=2)
    ax.set_xlabel("Permutation importance ΔRMSE (×10⁻²⁵ cm³ atom⁻¹)")
    ax.set_title("Ensemble permutation importance\n(non-linear, model-agnostic)")
    ax.tick_params(axis="y", labelsize=8)
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig2b_perm_importance.png"); plt.close(fig)


def _scatter_property(tr, xcol, color_col, xlabel, clabel, fname, title):
    x = tr[xcol].astype(float).values
    y = np.log10(tr[TARGET].astype(float).values)
    c = tr[color_col].astype(float).values
    m = ~np.isnan(x)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    sc = ax.scatter(x[m], y[m], c=c[m], cmap="viridis", s=55, edgecolor="k",
                    linewidth=0.4)
    # OLS trend on available points
    if m.sum() > 3:
        b, a = np.polyfit(x[m], y[m], 1)
        xs = np.linspace(np.nanmin(x[m]), np.nanmax(x[m]), 50)
        ax.plot(xs, a + b*xs, ls="--", color=GREY, lw=1.3)
        r = np.corrcoef(x[m], y[m])[0, 1]
        ax.text(0.03, 0.05, f"Pearson r = {r:.2f} (n={m.sum()})",
                transform=ax.transAxes, fontsize=8)
    cb = fig.colorbar(sc, ax=ax); cb.set_label(clabel, fontsize=9)
    ax.set_xlabel(xlabel); ax.set_ylabel("log₁₀ erosion yield (cm³ atom⁻¹)")
    ax.set_title(title)
    _prov(ax, "DATA")
    fig.savefig(OUT / fname); plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 3 — model performance & validation
# ---------------------------------------------------------------------------
def _parity(ax, meas, pred, labels=None, band2=True, title="", label_pts=False):
    lm, lp = np.log10(meas), np.log10(pred)
    lo = min(lm.min(), lp.min()) - 0.2
    hi = max(lm.max(), lp.max()) + 0.2
    xs = np.array([lo, hi])
    ax.plot(xs, xs, "k--", lw=1.1, zorder=1)
    if band2:
        ax.fill_between(xs, xs-np.log10(2), xs+np.log10(2), color=GREY, alpha=0.15,
                        zorder=0, label="factor of 2")
    ax.scatter(lm, lp, s=55, color=BLUE, edgecolor="k", linewidth=0.4, zorder=3)
    if label_pts and labels is not None:
        for xi, yi, t in zip(lm, lp, labels):
            ax.annotate(t, (xi, yi), fontsize=6.5, xytext=(3, 3),
                        textcoords="offset points")
    r2 = 1 - np.sum((lm-lp)**2)/np.sum((lm-lm.mean())**2)
    ax.text(0.03, 0.93, f"R²(log) = {r2:.2f}\nn = {len(meas)}",
            transform=ax.transAxes, fontsize=8, va="top")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("measured log₁₀ $E_y$"); ax.set_ylabel("predicted log₁₀ $E_y$")
    ax.set_title(title)


def fig3a_oof():
    df = pd.read_csv(RUN / "oof_predictions.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    _parity(ax, df["y_true"].values, df["oof_VotingBlender"].values,
            title="Training LOOCV parity (ensemble)")
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig3a_parity_oof.png"); plt.close(fig)


def fig3b_test():
    df = pd.read_csv(RUN / "test_predictions.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    _parity(ax, df[TARGET].values, df["pred_VotingBlender"].values,
            labels=df["Abbrev"].values, title="Post-MISSE-2 validation (unseen)",
            label_pts=True)
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig3b_parity_test.png"); plt.close(fig)


def fig3c_experimental():
    # Values straight from manuscript Table 3 (the official model outputs).
    films = ["PLAVIS-N", "PLAVIS-ESD", "PLAVIS-S1", "PLAVIS-HM"]
    meas = np.array([6.67e-24, 2.38e-24, 2.35e-24, 5.74e-24])
    pred = np.array([1.63e-24, 1.59e-24, 1.20e-24, 1.17e-24])
    calib = pred * 2.77
    lm = np.log10(meas)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    lo, hi = np.log10(8e-25), np.log10(9e-24)
    xs = np.array([lo, hi]); ax.plot(xs, xs, "k--", lw=1.1)
    ax.fill_between(xs, xs-np.log10(2), xs+np.log10(2), color=GREY, alpha=0.15,
                    label="factor of 2")
    ax.scatter(lm, np.log10(pred), s=60, color=RED, edgecolor="k",
               label="raw prediction", zorder=3)
    ax.scatter(lm, np.log10(calib), s=60, marker="s", facecolor="none",
               edgecolor=GREEN, linewidth=1.8, label="×2.77 facility-calibrated", zorder=3)
    for xi, p, cc, t in zip(lm, pred, calib, films):
        ax.plot([xi, xi], [np.log10(p), np.log10(cc)], color=GREY, lw=0.8, zorder=2)
        ax.annotate(t, (xi, np.log10(p)), fontsize=6.5, xytext=(3, -9),
                    textcoords="offset points")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("measured log₁₀ $E_y$ (ground simulator)")
    ax.set_ylabel("predicted log₁₀ $E_y$")
    ax.set_title("Experimental PLAVIS films\n+ one-parameter facility calibration")
    ax.legend(fontsize=7, loc="lower right")
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig3c_parity_experimental.png"); plt.close(fig)


def fig3d_baseline_bar():
    # Real numbers from Table 1 of the manuscript.
    labels = ["Predict-mean\n(null)", "Shuffled-target\n(null)", "RidgeCV",
              "XGB-GB", "XGB-RF", "GPR", "Ensemble"]
    r2 = [-0.056, -0.136, 0.745, 0.614, 0.666, 0.761, 0.758]
    cols = [GREY, GREY, BLUE, PURPLE, PURPLE, GREEN, RED]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    bars = ax.bar(range(len(labels)), r2, color=cols)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("LOOCV out-of-fold R² (log space)")
    ax.set_title("Model vs null baselines (37-polymer LOOCV)")
    for b, v in zip(bars, r2):
        ax.text(b.get_x()+b.get_width()/2, v + (0.02 if v >= 0 else -0.06),
                f"{v:.2f}", ha="center", fontsize=8,
                va="bottom" if v >= 0 else "top")
    ax.set_ylim(-0.25, 0.9)
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig3d_baseline_bar.png"); plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 5 — design map & discovery outlook
# ---------------------------------------------------------------------------
LEAN_RATIO = ["H/C ratio", "O/C ratio", "N/C ratio", "F/C ratio", "Other/C ratio",
              "Density [g/cm3]", "Mass fraction of polymer that is ash",
              "Volume Resistivity [ohm-cm]", "Oxygen Index [%]",
              "Glass Transition Temp [C]", "Outgassing - Total Mass Loss [%]",
              "CTE linear [µm/m-°C]", "Ultimate Tensile Strength [MPa]",
              "Specific Heat Capacity [J/kg-K]"]


def _fit_illustrative_model(tr):
    """Fit a small ensemble (Ridge+GPR+RF+GBR averaged in log space) for the
    design-map visualization. Illustrative only — sklearn learners, not the
    XGBoost pipeline, but the same features/target transform."""
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import RidgeCV
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.compose import TransformedTargetRegressor

    feats = [c for c in LEAN_RATIO if c in tr.columns]
    X = tr[feats].astype(float).copy()
    X["Volume Resistivity [ohm-cm]"] = np.log10(X["Volume Resistivity [ohm-cm]"].clip(lower=1e-300))
    y = tr[TARGET].astype(float).values

    def wrap(est):
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()), ("m", est)])
        return TransformedTargetRegressor(pipe, func=np.log10,
                                          inverse_func=lambda z: np.power(10.0, z))
    models = [
        wrap(RidgeCV(alphas=np.logspace(-3, 3, 20))),
        wrap(GaussianProcessRegressor(
            kernel=ConstantKernel()*RBF() + WhiteKernel(), normalize_y=True)),
        wrap(RandomForestRegressor(n_estimators=300, random_state=42)),
        wrap(GradientBoostingRegressor(random_state=42)),
    ]
    for m in models:
        m.fit(X, y)
    return models, feats, X


def fig5a_design_map(tr):
    models, feats, X = _fit_illustrative_model(tr)
    dcol, acol = "Density [g/cm3]", "Mass fraction of polymer that is ash"
    med = X.median()
    dg = np.linspace(np.nanpercentile(X[dcol], 2), np.nanpercentile(X[dcol], 98), 60)
    ag = np.linspace(0.0, min(0.45, np.nanpercentile(X[acol], 98)), 60)
    DD, AA = np.meshgrid(dg, ag)
    grid = pd.DataFrame(np.tile(med.values, (DD.size, 1)), columns=feats)
    grid[dcol] = DD.ravel(); grid[acol] = AA.ravel()
    preds = np.mean([np.log10(m.predict(grid)) for m in models], axis=0)
    Z = preds.reshape(DD.shape)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cf = ax.contourf(DD, AA, Z, levels=14, cmap="RdYlGn_r")
    cb = fig.colorbar(cf, ax=ax); cb.set_label("predicted log₁₀ $E_y$ (cm³ atom⁻¹)")
    # overlay real training points
    ax.scatter(X[dcol], X[acol], s=28, color="k", alpha=0.55, label="training polymers")
    # target zone annotation (predicted-resistant corner)
    ax.add_patch(plt.Rectangle((dg[int(0.72*len(dg))], ag[int(0.55*len(ag))]),
                 dg[-1]-dg[int(0.72*len(dg))], ag[-1]-ag[int(0.55*len(ag))],
                 fill=False, ec=BLUE, lw=1.8, ls="--"))
    ax.text(dg[int(0.73*len(dg))], ag[int(0.55*len(ag))]*0.94, "predicted\nresistant zone\n(hypothesis)",
            color=BLUE, fontsize=7.5, va="top", ha="left")
    ax.set_xlabel("Density (g cm⁻³)"); ax.set_ylabel("Inorganic ash fraction")
    ax.set_title("Design map: density × ash → predicted $E_y$\n"
                 "(other features at median; illustrative)")
    ax.legend(fontsize=7, loc="lower left")
    _prov(ax, "MODEL")
    fig.savefig(OUT / "fig5a_design_map.png"); plt.close(fig)


def fig5b_blind_prediction():
    """KOLON CPI blind prediction in context of the measured PLAVIS range and the
    CORIN literature reference. Real numbers only; CORIN flagged as literature."""
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    # measured PLAVIS spread (ground simulator)
    plavis = [6.67e-24, 2.38e-24, 2.35e-24, 5.74e-24]
    ax.scatter([0]*4, np.log10(plavis), s=55, color=GREY, edgecolor="k",
               label="PLAVIS measured (simulator)")
    # KOLON CPI blind prediction (raw + facility-calibrated expectation)
    ax.scatter([1], [np.log10(1.58e-24)], s=110, marker="*", color=RED,
               edgecolor="k", zorder=4, label="KOLON CPI: raw prediction 1.58e-24")
    ax.scatter([1], [np.log10(4.4e-24)], s=90, marker="*", facecolor="none",
               edgecolor=ORANGE, linewidth=1.8, zorder=4,
               label="KOLON CPI: ×2.77 expected-in-simulator 4.4e-24")
    ax.annotate("", (1, np.log10(1.58e-24)), (1, np.log10(4.4e-24)),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.8))
    # CORIN literature point (POSS-polyimide) — extreme AO resistance
    ax.scatter([2], [np.log10(3.05e-26)], s=90, marker="D", color=GREEN,
               edgecolor="k", zorder=4, label="CORIN POSS-PI (literature, ref 11)")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["PLAVIS\n(measured)", "KOLON CPI\n(blind pred.)",
                        "POSS-PI\n(literature)"], fontsize=8)
    ax.set_ylabel("log₁₀ erosion yield (cm³ atom⁻¹)")
    ax.set_title("Prospective / blind prediction spotlight")
    ax.legend(fontsize=6.5, loc="upper right")
    ax.set_ylim(-25.8, -23.0)
    _prov(ax, "DATA")
    fig.savefig(OUT / "fig5b_blind_prediction.png"); plt.close(fig)


def fig5c_discovery_workflow():
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("Model-guided discovery loop")
    nodes = [
        (2.0, 8.2, "1. Rank virtual\nlibrary of backbones\n& inorganic hybrids", BLUE),
        (8.0, 8.2, "2. Select top &\nmost-informative\ncandidates", PURPLE),
        (8.0, 2.0, "3. Synthesize &\nAO-expose\n(ground simulator)", ORANGE),
        (2.0, 2.0, "4. Add measured\n$E_y$ back to\ntraining table", GREEN),
    ]
    for x, y, t, c in nodes:
        ax.add_patch(Circle((x, y), 1.5, fc=c, ec="none", alpha=0.9))
        ax.text(x, y, t, ha="center", va="center", color="white", fontsize=7.5, weight="bold")
    arcs = [((3.5, 8.2), (6.5, 8.2)), ((8.0, 6.7), (8.0, 3.5)),
            ((6.5, 2.0), (3.5, 2.0)), ((2.0, 3.5), (2.0, 6.7))]
    for a, b in arcs:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                     color="black", lw=1.5))
    ax.text(5.0, 5.0, "facility\ncalibration\n(×2.77)", ha="center", va="center",
            fontsize=7.5, style="italic", color=RED,
            bbox=dict(boxstyle="round", fc="white", ec=RED))
    _prov(ax, "SCHEMATIC")
    fig.savefig(OUT / "fig5c_discovery_workflow.png"); plt.close(fig)


def main():
    tr, va, ex = load_all()
    print("Loaded:", len(tr), "train,", len(va), "post-MISSE-2,", len(ex), "experimental")
    # Fig 1
    fig1a_leo_schematic()
    fig1b_family_bar(tr)
    fig1c_ey_hist(tr, va)
    fig1d_pipeline_schematic()
    # Fig 2
    fig2a_ridge()
    fig2b_perm()
    _scatter_property(tr, "Density [g/cm3]", "Mass fraction of polymer that is ash",
                      "Density (g cm⁻³)", "inorganic ash fraction",
                      "fig2c_density_scatter.png",
                      "Density vs erosion yield\n(colour = ash fraction)")
    _scatter_property(tr, "Oxygen Index [%]", "F/C ratio",
                      "Oxygen index (%)", "F/C ratio",
                      "fig2d_oxygenindex_scatter.png",
                      "Oxygen index vs erosion yield\n(colour = F/C ratio)")
    # Fig 3
    fig3a_oof()
    fig3b_test()
    fig3c_experimental()
    fig3d_baseline_bar()
    # Fig 5
    fig5a_design_map(tr)
    fig5b_blind_prediction()
    fig5c_discovery_workflow()
    print("Saved panels to", OUT)
    print("PNG files:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
