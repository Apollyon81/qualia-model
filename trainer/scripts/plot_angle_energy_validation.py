"""Plot 3-panel diagnostic figure for ternary angle math in energy-based training."""
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

with open("artifacts/angle_energy_validation.json", "r", encoding="utf-8") as f:
    data = json.load(f)

os.makedirs("figures", exist_ok=True)

ang = data["angular_floor"]
e1 = data["exp_e1_ebm_2nd_order"]
e2 = data["exp_e2_o3_force_nve"]

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), constrained_layout=True)

# ------------------------------------------------------------------
# Panel A: Intrinsic Angular Quantization Floor (degrees) vs dim d
# ------------------------------------------------------------------
ax = axes[0]
dims = [r["dim"] for r in ang]
x = np.arange(len(dims))
ax.plot(x, [r["outlier_1trit_no_rot_deg"] for r in ang], marker="o", linestyle="--", color=colors.theme_red, label="1-trit + outlier (no rot)")
ax.plot(x, [r["iso_1trit_hadamard_deg"] for r in ang], marker="s", linestyle="-", color=colors.theme_orange, label="1-trit isotropic + H_d")
ax.plot(x, [r["outlier_2trit_no_rot_deg"] for r in ang], marker="^", linestyle="--", color=colors.theme_blue, label="2-trit + outlier (no rot)")
ax.plot(x, [r["iso_2trit_hadamard_deg"] for r in ang], marker="D", linestyle="-", color=colors.theme_green, label="2-trit balanced + H_d")
ax.set_xticks(x)
ax.set_xticklabels([str(d) for d in dims])
ax.set_ylim(0, 62)
ax.set_xlabel("Vector dimension d")
ax.set_ylabel("Mean angular error (degrees)")
ax.set_title("A. Intrinsic angular quantization floor")
ax.legend(fontsize=8, loc="upper left", ncol=1, frameon=True)
ax.grid(axis="y", alpha=0.3)

# ------------------------------------------------------------------
# Panel B: Exp E1 - 2nd-Order EBM Score Error (3 seeds, mean +- SD)
# ------------------------------------------------------------------
ax = axes[1]
e1_labels = [
    "FP32 baseline",
    "1-trit STE\n(no rotation)",
    "1-trit free R\n(no SO(d))",
    "1-trit Cayley\n+ hard STE",
    "1-trit Cayley\n+ soft anneal",
    "2-trit Cayley\n+ soft anneal",
]
e1_scores = [r["score_rel_err_pct"] for r in e1]
e1_sds = [r.get("score_rel_err_sd", 0.0) for r in e1]
e1_cols = [
    colors.theme_blue,
    colors.theme_orange,
    colors.theme_red,
    colors.theme_red,
    colors.theme_orange,
    colors.theme_green,
]
y1 = np.arange(len(e1))
bars = ax.barh(y1, e1_scores, xerr=e1_sds, color=e1_cols, height=0.60, capsize=3)
ax.set_yticks(y1)
ax.set_yticklabels(e1_labels, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(0, max(e1_scores) * 1.28)
ax.set_xlabel("Held-out score relative error (%)")
ax.set_title("B. 2nd-order EBM training (3 seeds)")
for bar, val, sd, r in zip(bars, e1_scores, e1_sds, e1):
    extra = f" (||R^TR-I||={r['ortho_err_frob']:.1f})" if r["ortho_err_frob"] > 0.1 else ""
    ax.text(val + sd + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%{extra}", va="center", ha="left", fontsize=8)
ax.grid(axis="x", alpha=0.3)

# ------------------------------------------------------------------
# Panel C: Exp E2 - O(3) Equivariance Violation & NVE Energy Drift
# ------------------------------------------------------------------
ax = axes[2]
e2_labels = [
    "FP32 O(3)",
    "1-trit m-mix\n(breaks SO(3))",
    "1-trit Cartesian\nvector quant",
    "1-trit equiv.\nCayley + STE",
    "1-trit equiv.\nCayley + soft",
    "2-trit equiv.\nCayley + soft",
]
y2 = np.arange(len(e2))
lee_vals = [max(r["lee_force_max"], 1e-7) for r in e2]
nve_vals = [max(r["nve_max_energy_drift"], 1e-7) for r in e2]
h = 0.34
b_lee = ax.barh(y2 - h / 2, lee_vals, height=h, color=colors.theme_red, label="Force LEE (SO(3) err)")
b_nve = ax.barh(y2 + h / 2, nve_vals, height=h, color=colors.theme_blue, label="NVE max energy drift")
ax.set_xscale("log")
ax.set_yticks(y2)
ax.set_yticklabels(e2_labels, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(1e-4, 3e1)
ax.set_xlabel("Error magnitude (log scale, lower is better)")
ax.set_title("C. O(3) force symmetry & NVE drift")
ax.legend(fontsize=8, loc="lower right", frameon=True)
for bar, val in zip(b_nve, nve_vals):
    ax.text(val * 1.25, bar.get_y() + bar.get_height() / 2, f"{val:.1e}", va="center", ha="left", fontsize=7.5)
ax.grid(axis="x", alpha=0.3)

fig.suptitle("Why Incorrect Angle Math Breaks Ternary Energy-Based Training (RTX 3050 Validation)", fontsize=11.5)
qualia.style(fig)
qualia.save_figure(fig, "figures/angle_energy_training_validation.png", dpi=180)
print("Saved figures/angle_energy_training_validation.png")
