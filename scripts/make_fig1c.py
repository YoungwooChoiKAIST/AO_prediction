"""Regenerate Figure 1c: experimental PLAVIS parity + facility calibration.

Standalone reproduction of manuscript/figures/parity_experimental_calibrated.png
using the current (ash=0.004) VotingBlender predictions and the geometric-mean
facility calibration factor.
"""
import numpy as np
import matplotlib.pyplot as plt

# Measured erosion yields (ground-based simulator), cm^3/atom
measured = {
    "N":   6.67e-24,
    "ESD": 2.38e-24,
    "S1":  2.35e-24,
    "HM":  5.74e-24,
}
# VotingBlender predictions from runs_final/20260810_163100/experimental_predictions.csv
predicted = {
    "N":   1.632291e-24,
    "ESD": 1.585091e-24,
    "S1":  1.200836e-24,
    "HM":  1.170679e-24,
}

films = ["N", "ESD", "S1", "HM"]
m = np.array([measured[f] for f in films])
p = np.array([predicted[f] for f in films])

# Facility calibration = geometric mean of measured/predicted
ratio = m / p
facility = float(np.exp(np.mean(np.log(ratio))))
p_cal = p * facility

# Metrics in log10 space (raw)
lm, lp = np.log10(m), np.log10(p)
ss_res = np.sum((lm - lp) ** 2)
ss_tot = np.sum((lm - lm.mean()) ** 2)
r2_log = 1.0 - ss_res / ss_tot
within2_raw = int(np.sum((ratio <= 2.0) & (ratio >= 0.5)))
ratio_cal = m / p_cal
within2_cal = int(np.sum((ratio_cal <= 2.0) & (ratio_cal >= 0.5)))

print(f"facility factor = {facility:.4f}")
print(f"R2(log) raw = {r2_log:.4f}")
print(f"within2 raw = {within2_raw}/4, cal = {within2_cal}/4")

# ---- Plot ----
fig, ax = plt.subplots(figsize=(7.2, 6.6))

lo, hi = 8e-25, 9e-24
xs = np.array([lo, hi])
# y = x
ax.plot(xs, xs, "k--", lw=1.8, label="y = x", zorder=1)
# factor-of-2 band
ax.fill_between(xs, xs / 2.0, xs * 2.0, color="0.85", alpha=0.7,
                label="factor-of-2 band", zorder=0)

# connector lines raw -> calibrated
for i in range(len(films)):
    ax.plot([m[i], m[i]], [p[i], p_cal[i]], ":", color="0.5", lw=1.0, zorder=2)

# raw predictions (filled red circles)
ax.scatter(m, p, s=90, facecolor="#c0392b", edgecolor="k", lw=0.8,
           zorder=4, label="raw prediction")
# calibrated (open blue squares)
ax.scatter(m, p_cal, s=110, facecolor="none", edgecolor="#2166ac", lw=2.0,
           marker="s", zorder=4, label=f"after ×{facility:.2f} facility cal.")

# film labels
for i, f in enumerate(films):
    ax.annotate(f, (m[i], p[i]), textcoords="offset points", xytext=(9, -4),
                color="#c0392b", fontsize=11)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("Measured erosion yield (cm$^3$ atom$^{-1}$)", fontsize=13)
ax.set_ylabel("Predicted erosion yield (cm$^3$ atom$^{-1}$)", fontsize=13)
ax.set_title("Experimental PLAVIS films (ground-based simulator)", fontsize=13)

txt = (f"n = 4\n"
       f"raw: {within2_raw}/4 within 2×, R$^2$(log) = {r2_log:.2f}\n"
       f"facility factor = {facility:.2f}×\n"
       f"calibrated: {within2_cal}/4 within 2×")
ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=11, bbox=dict(boxstyle="round", fc="white", ec="0.6"))

ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
fig.tight_layout()

out = r"D:\Projects\AO_prediction\AO_prediction\manuscript\figures\parity_experimental_calibrated.png"
fig.savefig(out, dpi=200)
print(f"saved {out}")
