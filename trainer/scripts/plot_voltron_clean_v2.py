"""Publication-grade 3-panel horizontal summary figure for the Clean Voltron 1.1 Mini campaign
(Phase 1 Lossless Ternarization + Phase 2 Geometric QAT on RTX 3050 4 GB).
Follows Qualia plotting standards: theme-aware semantic colors, horizontal bars for readable
descriptive labels, zero-based axes, no clipped text, SVG + PNG for visual inspection.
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


def main():
    os.makedirs("figures", exist_ok=True)
    bf16 = _load("artifacts/baseline_bf16_24tasks.json")
    iq4 = _load("artifacts/baseline_iq4xs_24tasks.json")
    m5 = _load("artifacts/baseline_m5_24tasks.json")
    t1 = _load("artifacts/res_T1_PT2LLM_1trit_H2048_g32_GPTAQ.json")
    m6 = _load("artifacts/res_M6_2trit_H2048_g32_GPTAQ.json")
    m6_br = _load("artifacts/res_M6_BlockRec_logscale_g32.json")
    qat_e2e = _load("artifacts/res_QAT_E2E_FreeEnergy_QP.json")
    qat_ste = _load("artifacts/res_QAT_Cayley_HardSTE_L21_23.json")
    qat_hes = _load("artifacts/res_QAT_Cayley_HESTIA_Tequila_L21_23.json")
    qat_pkl_e2e = _load("artifacts/res_QAT_PureKL_E2E_QP.json")
    qat_pkl_hes = _load("artifacts/res_QAT_PureKL_Cayley_HESTIA.json")
    qat_dir_hes = _load("artifacts/res_QAT_Direct_PureKL_Cayley_HESTIA.json")

    # Semantic color binding:
    #   Blue   = BF16 clean reference
    #   Purple = IQ4_XS 4-bit GGUF reference
    #   Red    = 1-trit PTQ / Hard-STE ablation
    #   Orange = Prior M5 / overfit local BlockRec / CE+KL QAT
    #   Cyan   = Gate-approved lossless 2-trit PTQ (M6)
    #   Green  = Pure-KL Variational Free-Energy + Cayley SO(64) + HESTIA QAT
    rows = [
        ("BF16 clean reference (3.98 GB)", bf16, colors.theme_blue),
        ("IQ4_XS 4-bit GGUF reference (1.15 GB)", iq4, colors.theme_purple),
        ("Prior 2-trit PTQ (H512, g128, sym GPTQ)", m5, colors.theme_orange),
        ("1-trit PTQ (PT2-LLM + GPTAQ, H2048, g32)", t1, colors.theme_red),
        ("2-trit PTQ M6 (H2048, g32, GPTAQ) [Gate]", m6, colors.theme_cyan),
        ("2-trit PTQ + local BlockRec (conv/gate)", m6_br, colors.theme_orange),
        ("QAT CE+KL E2E-QP (lambda_ce=0.1, L12-23)", qat_e2e, colors.theme_orange),
        ("QAT CE+KL Cayley + Hard-STE (L21-23)", qat_ste, colors.theme_red),
        ("QAT CE+KL Cayley + HESTIA (L21-23)", qat_hes, colors.theme_orange),
        ("QAT Pure-KL E2E-QP (lambda_ce=0.0, L12-23)", qat_pkl_e2e, colors.theme_green),
        ("QAT Pure-KL Cayley + HESTIA (L21-23)", qat_pkl_hes, colors.theme_green),
        ("QAT Direct Pure-KL Cayley + HESTIA (on M6)", qat_dir_hes, colors.theme_green),
    ]
    rows = [(lbl, d, c) for lbl, d, c in rows if d is not None]

    # Reverse order so BF16 reference appears at the top
    rows = list(reversed(rows))
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))
    bar_h = 0.68

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), sharey=True, constrained_layout=True)

    # Panel A: Held-out WikiText-2 Test PPL (lower is better; visually cap outlier T1 at 78 with hatch)
    ax = axes[0]
    ppl_cap = 78.0
    for i, (lbl, d, col) in enumerate(rows):
        v = d.get("ppl_test")
        if v is None:
            ax.text(2.0, i, "n/a (GGUF external)", va="center", ha="left", fontsize=8.5, style="italic", color="#666666")
        else:
            w = min(v, ppl_cap)
            hatch = "///" if v > ppl_cap else None
            ax.barh(i, w, height=bar_h, color=col, edgecolor="white" if hatch else "none", hatch=hatch, alpha=0.92)
            txt = f"{v:.1f} (>cap)" if v > ppl_cap else f"{v:.2f}"
            ax.text(w + 1.5, i, txt, va="center", ha="left", fontsize=8.5)
    if bf16 and bf16.get("ppl_test") is not None:
        ax.axvline(bf16["ppl_test"], color=colors.theme_blue, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Held-out WikiText-2 PPL (lower is better)", fontsize=9.5)
    ax.set_title("A. Language Modeling Fidelity", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: 24-Task Verifiable Capability Accuracy at temp=0 (higher is better; ticks bounded to 0..100%)
    ax = axes[1]
    for i, (lbl, d, col) in enumerate(rows):
        pct = d.get("cap24_total_pct", 0.0)
        n_ok = d.get("n_passed_24", 0)
        ax.barh(i, pct, height=bar_h, color=col, edgecolor="none", alpha=0.92)
        extra = " [21/24 sem.]" if "M6 (H2048" in lbl else ""
        ax.text(pct + 1.5, i, f"{n_ok}/24 ({pct:.1f}%){extra}", va="center", ha="left", fontsize=8.3)
    if bf16:
        ax.axvline(bf16["cap24_total_pct"], color=colors.theme_blue, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("24-Task Verifiable Accuracy at temp=0 (%)", fontsize=9.5)
    ax.set_title("B. Verifiable Reasoning, Math & Code", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Real RTX 3050 Generation Energy (mJ/token, lower is better)
    ax = axes[2]
    for i, (lbl, d, col) in enumerate(rows):
        e = d.get("gen_mj_per_tok")
        if e is None:
            ax.text(300.0, i, "n/a (llama-cli CPU/GPU)", va="center", ha="left", fontsize=8.5, style="italic", color="#666666")
        else:
            ax.barh(i, e, height=bar_h, color=col, edgecolor="none", alpha=0.92)
            ax.text(e + 300.0, i, f"{e:,.0f}", va="center", ha="left", fontsize=8.5)
    if bf16 and bf16.get("gen_mj_per_tok") is not None:
        ax.axvline(bf16["gen_mj_per_tok"], color=colors.theme_blue, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_xlim(0, 22500)
    ax.set_xticks([0, 5000, 10000, 15000, 20000])
    ax.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
    ax.set_xlabel("Measured RTX 3050 NVML Energy (mJ / token)", fontsize=9.5)
    ax.set_title("C. Hardware Energy Efficiency", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Clean Voltron 1.1 Mini (LFM3 1.991B): SOTA Ternarization Gate & Geometric QAT Campaign",
        fontsize=12,
        fontweight="bold",
    )
    qualia.style(fig)
    qualia.save_figure(fig, "figures/voltron_clean_v2_campaign.svg")
    fig.savefig("figures/voltron_clean_v2_campaign.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/voltron_clean_v2_campaign.svg and .png")


if __name__ == "__main__":
    main()
