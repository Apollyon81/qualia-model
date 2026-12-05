"""Publication-grade v5 figures for the Clean Voltron 1.1 Mini Cloud GPU Campaign:
  1. `figures/voltron_v5_cloud_pareto.svg` (+ .png):
     3-panel horizontal comparison on identical NVIDIA L4 24 GB population:
     (A) Held-out WikiText-2 Test PPL, (B) 24-Task Verifiable Accuracy (temp=0),
     (C) Real NVIDIA L4 NVML Generation Energy (mJ/token).
  2. `figures/voltron_v5_sheaf_transport_audit.svg` (+ .png):
     2-panel Cellular Sheaf / Parallel Transport Coherence diagnostic:
     (A) Layer-to-layer transport distortion exposing and fixing the 3 raw O(64) det=-1
         reflection spikes (L1->L2, L7->L8, L22->L23) via Kabsch SO(64) weighted transport;
     (B) Summary of SO(64) weighted transport, conditioned SO(32) transport, and 2-step
         triangle holonomy defect O3 across M6, ablations, QAT, Stiefel-Muon, and Butterfly QOFT.

Follows Qualia plotting standards (consistent semantic colors with plot_voltron_clean_v2.py,
qualia.style(fig), qualia.save_figure SVG+sidecar, zero-based axes, legible labels).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors


def _load(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_cloud_pareto(res_dir: str, fig_dir: str) -> None:
    bf16 = _load(os.path.join(res_dir, "v5_BF16_clean_L4.json"))
    iq4 = _load(os.path.join(res_dir, "baseline_iq4xs_24tasks.json"))
    m6_raw = _load(os.path.join(res_dir, "v5_M6_raw_L4.json"))
    m6_tri = _load(os.path.join(res_dir, "v5_M6_CachedH_Triton_L4.json"))
    qat_opd = _load(os.path.join(res_dir, "v5_OPD_Sheaf_Cayley_HESTIA_Tequila.json"))
    stiefel = _load(os.path.join(res_dir, "v5_OPD_Sheaf_QOFT_StiefelMuon_24L_lr3e4.json"))
    abl_nosheaf = _load(os.path.join(res_dir, "v5_Ablation_Butterfly_24L_NoSheaf_FwdKL.json"))
    bfly_py = _load(os.path.join(res_dir, "v5_OPD_Sheaf_Butterfly_QOFT_24L.json"))
    bfly_tri = _load(os.path.join(res_dir, "v5_OPD_Sheaf_Butterfly_QOFT_Triton_L4.json"))

    rows = [
        ("BF16 clean reference (3.98 GB, cuBLAS)", bf16, colors.theme_blue),
        ("IQ4_XS clean GGUF ref (1.15 GB, C++)", iq4, colors.theme_purple),
        ("M6 2-trit PTQ base (PyTorch T-MAC)", m6_raw, colors.theme_cyan),
        ("M6 2-trit PTQ + H2048 cache + Triton", m6_tri, colors.theme_cyan),
        ("QAT OPD+Sheaf Cayley+HESTIA (0 MB ad.)", qat_opd, colors.theme_orange),
        ("Ablation: Butterfly 24L (no sheaf/revKL)", abl_nosheaf, colors.theme_orange),
        ("QOFT Stiefel-Muon 24L SO(64) (FP64)", stiefel, colors.theme_green),
        ("QOFT Butterfly Givens 24L (PyTorch)", bfly_py, colors.theme_green),
        ("QOFT Butterfly 24L + Triton (0.89 MB)", bfly_tri, colors.theme_green),
    ]
    rows = [(lbl, d, c) for lbl, d, c in rows if d is not None]
    rows = list(reversed(rows))
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))
    bar_h = 0.66

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.4), sharey=True, constrained_layout=True)

    # Panel A: Held-out WikiText-2 Test PPL
    ax = axes[0]
    for i, (lbl, d, col) in enumerate(rows):
        v = d.get("ppl_test")
        if v is None:
            ax.text(1.5, i, "n/a (external GGUF)", va="center", ha="left", fontsize=8.5, style="italic", color="#666666")
        else:
            ax.barh(i, v, height=bar_h, color=col, alpha=0.92)
            ax.text(v + 1.0, i, f"{v:.2f}", va="center", ha="left", fontsize=8.5)
    if bf16 and bf16.get("ppl_test") is not None:
        ax.axvline(bf16["ppl_test"], color=colors.theme_blue, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 74)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Held-out WikiText-2 Test PPL (lower is better)", fontsize=9.5)
    ax.set_title("A. Held-out Perplexity", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: 24-Task Verifiable Capability Accuracy at temp=0
    ax = axes[1]
    for i, (lbl, d, col) in enumerate(rows):
        n_ok = int(d.get("n_passed_24", 0))
        n_sem = int(d.get("n_passed_24_semantic", n_ok))
        pct = 100.0 * n_ok / 24.0
        ax.barh(i, pct, height=bar_h, color=col, alpha=0.92)
        tag = f"{n_ok}/24 ({n_sem}/24 sem)" if n_sem > n_ok else f"{n_ok}/24 ({pct:.1f}%)"
        ax.text(pct + 1.5, i, tag, va="center", ha="left", fontsize=8.3)
    if bf16:
        ax.axvline(100.0 * bf16["n_passed_24"] / 24.0, color=colors.theme_blue, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_xlim(0, 140)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("24-Task Verifiable Accuracy at temp=0 (%)", fontsize=9.5)
    ax.set_title("B. Verifiable Math, Code & Logic", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Real NVIDIA L4 NVML Energy (mJ/tok)
    ax = axes[2]
    max_e = max((d.get("gen_mj_per_tok", 0.0) or 0.0) for _, d, _ in rows)
    for i, (lbl, d, col) in enumerate(rows):
        e = d.get("gen_mj_per_tok")
        tps = d.get("gen_tok_per_s")
        if e is None:
            ax.text(180.0, i, "n/a (local llama-cli)", va="center", ha="left", fontsize=8.5, style="italic", color="#666666")
        else:
            ax.barh(i, e, height=bar_h, color=col, alpha=0.92)
            ax.text(e + 160.0, i, f"{e:,.0f} ({tps:.1f} tok/s)", va="center", ha="left", fontsize=8.2)
    if bf16 and bf16.get("gen_mj_per_tok") is not None:
        ax.axvline(bf16["gen_mj_per_tok"], color=colors.theme_blue, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_xlim(0, max(13800, max_e * 1.48))
    ax.set_xticks([0, 3000, 6000, 9000, 12000])
    ax.set_xticklabels(["0", "3k", "6k", "9k", "12k"])
    ax.set_xlabel("NVIDIA L4 NVML Energy (mJ / token)", fontsize=9.5)
    ax.set_title("C. Hardware Energy & Speed (L4)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Voltron 1.1 Mini (LFM3 1.991B) — Plan v5 Cloud GPU Campaign (NVIDIA L4 24 GB)",
        fontsize=11.5,
        fontweight="bold",
    )
    qualia.style(fig)
    svg_path = os.path.join(fig_dir, "voltron_v5_cloud_pareto.svg")
    png_path = os.path.join(fig_dir, "voltron_v5_cloud_pareto.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {svg_path} and {png_path}")


def plot_sheaf_audit(res_dir: str, fig_dir: str) -> None:
    m6 = _load(os.path.join(res_dir, "v5_M6_raw_L4.json"))
    bfly = _load(os.path.join(res_dir, "v5_OPD_Sheaf_Butterfly_QOFT_24L.json"))
    stiefel = _load(os.path.join(res_dir, "v5_OPD_Sheaf_QOFT_StiefelMuon_24L_lr3e4.json"))
    qat = _load(os.path.join(res_dir, "v5_OPD_Sheaf_Cayley_HESTIA_Tequila.json"))
    abl = _load(os.path.join(res_dir, "v5_Ablation_Butterfly_24L_NoSheaf_FwdKL.json"))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), constrained_layout=True)

    # Panel A: Per-edge transport across L0->L1 .. L22->L23
    ax = axes[0]
    edges = np.arange(23)
    m6_edges = m6["sheaf_v5"]["SO_64"]["per_edge"]
    ax.plot(edges, [e["raw_ok_dist"] for e in m6_edges], color=colors.theme_red, linestyle="--", marker="x", markersize=4.5, linewidth=1.4, label="M6 raw O(64) [3 det=-1 spikes]")
    ax.plot(edges, [e["weighted_so_transport_dist"] for e in m6_edges], color=colors.theme_cyan, marker="o", markersize=4.0, linewidth=1.8, label="M6 Kabsch SO(64) weighted")
    if abl:
        abl_edges = abl["sheaf_v5"]["SO_64"]["per_edge"]
        ax.plot(edges, [e["weighted_so_transport_dist"] for e in abl_edges], color=colors.theme_orange, linestyle="-.", marker="^", markersize=3.8, linewidth=1.5, label="Ablation Butterfly (no sheaf/revKL)")
    if stiefel:
        st_edges = stiefel["sheaf_v5"]["SO_64"]["per_edge"]
        ax.plot(edges, [e["weighted_so_transport_dist"] for e in st_edges], color=colors.theme_purple, linestyle=":", marker="d", markersize=4.0, linewidth=1.6, label="QOFT Stiefel-Muon 24L (lr=3e-4)")
    if bfly:
        bf_edges = bfly["sheaf_v5"]["SO_64"]["per_edge"]
        ax.plot(edges, [e["weighted_so_transport_dist"] for e in bf_edges], color=colors.theme_green, marker="s", markersize=4.2, linewidth=2.0, label="QOFT Butterfly 24L (OPD + Sheaf)")

    ax.set_xlim(-0.5, 22.5)
    ax.set_ylim(0, 0.37)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 22])
    ax.set_xticklabels(["L0→1", "L4→5", "L8→9", "L12→13", "L16→17", "L20→21", "L22→23"], fontsize=8.5)
    ax.set_xlabel("Inter-Layer Sheaf Edge", fontsize=9.5)
    ax.set_ylabel("Parallel Transport Distortion (vs BF16)", fontsize=9.5)
    ax.set_title("A. Reflection Bug Fix & Layerwise Transport", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, columnspacing=1.0)
    ax.grid(alpha=0.25)

    # Panel B: Grouped summary of geometric sheaf invariants
    ax = axes[1]
    models = [
        ("M6 PTQ\nbase", m6),
        ("QAT OPD\nCayley+HESTIA", qat),
        ("Ablation\nNoSheaf", abl),
        ("QOFT\nStiefel-Muon", stiefel),
        ("QOFT\nButterfly 24L", bfly),
    ]
    models = [(n, d) for n, d in models if d is not None]
    x = np.arange(len(models)) * 1.15
    w = 0.30
    v_w64 = [d["sheaf_v5"]["SO_64"]["mean_weighted_so_transport_dist"] for _, d in models]
    v_s32 = [d["sheaf_v5"]["SO_32_conditioned"]["mean_so_transport_dist"] for _, d in models]
    v_hol = [d["sheaf_v5"]["SO_32_conditioned"]["mean_holonomy_diff_O3"] for _, d in models]

    b1 = ax.bar(x - w, v_w64, width=w * 0.86, color=colors.theme_blue, label="SO(64) weighted")
    b2 = ax.bar(x, v_s32, width=w * 0.86, color=colors.theme_cyan, label="SO(32) conditioned")
    b3 = ax.bar(x + w, v_hol, width=w * 0.86, color=colors.theme_green, label="SO(32) holonomy O3")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.0014, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], fontsize=8.5)
    ax.set_ylim(0, max(v_w64 + v_s32 + v_hol) * 1.32)
    ax.set_ylabel("Mean Distortion vs Clean BF16 (lower is better)", fontsize=9.5)
    ax.set_title("B. Global Sheaf Transport & Cycle Holonomy (O3)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True, columnspacing=0.9)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Cellular Sheaf Parallel-Transport Audit on Disjoint Validation Activations (Voltron 1.1 Mini)",
        fontsize=11.5,
        fontweight="bold",
    )
    qualia.style(fig)
    svg_path = os.path.join(fig_dir, "voltron_v5_sheaf_transport_audit.svg")
    png_path = os.path.join(fig_dir, "voltron_v5_sheaf_transport_audit.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {svg_path} and {png_path}")


def main():
    res_dir = "results"
    fig_dir = "../figures"
    os.makedirs(fig_dir, exist_ok=True)
    plot_cloud_pareto(res_dir, fig_dir)
    plot_sheaf_audit(res_dir, fig_dir)


if __name__ == "__main__":
    main()
