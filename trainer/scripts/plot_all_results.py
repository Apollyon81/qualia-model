"""Generate publication-quality, theme-aware figures reading directly from canonical Qualia tables."""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors


async def load_table_rows(name: str) -> list[dict]:
    tbl = qualia.table(name)
    snap = await tbl.read()
    return snap["rows"]


def plot_voltron_figures(raw_rows: list[dict]) -> None:
    os.makedirs("figures", exist_ok=True)
    order = [
        ("bf16_baseline", "BF16 Baseline (16.0 bpw)"),
        ("M1_twn_row_norot", "M1: TWN Row (no phi)"),
        ("M2a_twn_g128_norot", "M2a: TWN g128 (no phi)"),
        ("M2b_rot_phi_twn_g128", "M2b: Phi + TWN g128"),
        ("M3a_rot_phi_gptq_sym_g128", "M3a: Phi + GPTQ Sym"),
        ("M3b_rot_phi_gptq_asym_g128", "M3b: Phi + GPTQ Asym"),
        ("M4a_rot512_gptq_g64_ste", "M4a: Phi512 + STE (1-trit)"),
        ("M4c_rot512_dual_ternary", "M4c: Phi512 + Dual (2 GPTQ)"),
        ("M5_rot512_balanced_2trit_g128", "M5: Phi512 + Bal. 2-Trit"),
    ]
    by_method = {r["method"]: r for r in raw_rows}
    rows = []
    for k, lbl in order:
        if k in by_method:
            r = dict(by_method[k])
            r["label"] = lbl
            rows.append(r)

    labels = [r["label"] for r in rows]
    y_pos = np.arange(len(rows))
    bar_colors = [
        colors.theme_blue if r["method"] == "bf16_baseline"
        else (colors.theme_red if "norot" in r["method"]
              else (colors.theme_orange if ("M2b" in r["method"] or "M3" in r["method"] or "M4a" in r["method"])
                    else colors.theme_green))
        for r in rows
    ]

    # Figure 1: Held-out WikiText-2 PPL & 16-Task Verifiable Capabilities
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), constrained_layout=True, sharey=True)

    ppls = [float(r["wikitext2_ppl"]) for r in rows]
    bars1 = ax1.barh(y_pos, ppls, color=bar_colors, height=0.62)
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Held-out WikiText-2 Perplexity (log scale, lower is better)")
    ax1.set_title("Perplexity across causal ablation steps")
    ax1.set_xlim(10, max(ppls) * 10.0)
    for bar, val in zip(bars1, ppls):
        ax1.text(val * 1.18, bar.get_y() + bar.get_height() / 2, f"{val:,.1f}", va="center", ha="left", fontsize=8.5)

    caps = [float(r["cap_total_pct"]) for r in rows]
    bars2 = ax2.barh(y_pos, caps, color=bar_colors, height=0.62)
    ax2.set_xlim(0, 140)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("16-Task Verifiable Capability Accuracy (%)")
    ax2.set_title("Math, Python Code & Logic Retention (temp=0)")
    for bar, r in zip(bars2, rows):
        c_val = float(r["cap_total_pct"])
        code_val = float(r["cap_code_pct"])
        ax2.text(c_val + 2.0, bar.get_y() + bar.get_height() / 2, f"{c_val:.1f}% (Code {code_val:.0f}%)", va="center", ha="left", fontsize=8.5)

    fig.suptitle("Voltron 1.1 Mini: Causal Effect of Orthogonal Rotation phi, Hessian GPTQ, and Balanced 2-Trit", fontsize=11.5)
    qualia.style(fig)
    qualia.save_figure(fig, "figures/voltron_ternary_ablation.png", dpi=160)
    plt.close(fig)

    # Figure 2: Real GPU Energy (mJ/token) & Weight Compression vs Logit Fidelity Pareto
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    mj = [float(r["gen_mj_per_tok"]) for r in rows]
    b_e = ax1.barh(y_pos, mj, color=bar_colors, height=0.62)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(mj) * 1.48)
    ax1.set_xlabel("GPU Energy per Generated Token (mJ / token, NVML)")
    ax1.set_title("Real RTX 3050 Energy Cost and Throughput")
    for bar, r in zip(b_e, rows):
        m_val = float(r["gen_mj_per_tok"])
        t_val = float(r["gen_tok_per_s"])
        ax1.text(m_val + max(mj) * 0.02, bar.get_y() + bar.get_height() / 2, f"{m_val:,.0f} mJ ({t_val:.1f} t/s)", va="center", ha="left", fontsize=8.5)

    # Non-overlapping explicit annotation offsets (dx_pts, dy_pts) in offset-points coordinates
    ann_cfg = {
        "bf16_baseline": ("BF16", (-34, -14)),
        "M1_twn_row_norot": ("M1", (8, -4)),
        "M2a_twn_g128_norot": ("M2a", (28, -1)),
        "M2b_rot_phi_twn_g128": ("M2b", (8, 5)),
        "M3a_rot_phi_gptq_sym_g128": ("M3a", (-34, -10)),
        "M3b_rot_phi_gptq_asym_g128": ("M3b", (10, 6)),
        "M4a_rot512_gptq_g64_ste": ("M4a", (10, -10)),
        "M4c_rot512_dual_ternary": ("M4c", (10, -4)),
        "M5_rot512_balanced_2trit_g128": ("M5 (Bal. 2-Trit)", (10, 2)),
    }
    for r, c in zip(rows, bar_colors):
        k = r["method"]
        marker = "s" if k == "bf16_baseline" else ("D" if k in ("M4c_rot512_dual_ternary", "M5_rot512_balanced_2trit_g128") else "o")
        xv = float(r["layers_vram_mb"])
        yv = float(r["top1_agree_pct"])
        ax2.scatter(xv, yv, color=c, s=85, marker=marker, zorder=4)
        short, (ox, oy) = ann_cfg.get(k, (k, (8, 4)))
        ax2.annotate(
            short,
            xy=(xv, yv),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.5,
            arrowprops={"arrowstyle": "-", "alpha": 0.4, "lw": 0.7} if abs(ox) > 15 or abs(oy) > 8 else None,
        )
    ax2.set_xlim(0, 3150)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("24-Layer Weight Footprint (MB)")
    ax2.set_ylabel("Top-1 Token Agreement vs BF16 (%)")
    ax2.set_title("Compression vs Logit Fidelity Pareto")

    fig2.suptitle("Voltron 1.1 Mini: Real GPU Energy Gain and Weight Compression Pareto (RTX 3050)", fontsize=11.5)
    qualia.style(fig2)
    qualia.save_figure(fig2, "figures/voltron_energy_pareto.png", dpi=160)
    plt.close(fig2)
    print("Saved Voltron figures cleanly.")


def plot_mace_figure(raw_rows: list[dict]) -> None:
    label_map = {
        "dense_fp32": "Dense\nFP32",
        "ternary_pure": "Ternary\nPure",
        "ternary_haar_phi": "Ternary +\nHaar phi",
        "ternary_learned_phi": "Ternary +\nLearned phi",
        "pruned_tp_paths": "TP Pruned\n(45.5%)",
        "combined_ternary_phi_pruned": "Combined\n(T + phi + Prune)",
    }
    order = list(label_map.keys())
    by_v = {r["variant"]: r for r in raw_rows}
    rows = [by_v[k] for k in order if k in by_v]

    names = [label_map[r["variant"]] for r in rows]
    mae_e = [float(r["heldout_mae_e"]) for r in rows]
    mae_f = [float(r["heldout_mae_f"]) for r in rows]
    x = np.arange(len(rows))
    w = 0.36

    fig, ax = plt.subplots(figsize=(9.8, 4.5), constrained_layout=True)
    b1 = ax.bar(x - w / 2, mae_e, width=w, label="Held-out Energy MAE", color=colors.theme_blue)
    b2 = ax.bar(x + w / 2, mae_f, width=w, label="Held-out Force MAE", color=colors.theme_orange)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, max(max(mae_e), max(mae_f)) * 1.24)
    ax.set_ylabel("Mean Absolute Error (held-out bond angles)")
    ax.set_title("Equivariant O(3) Potential: Ternary Weights, Equivariant Channel Rotation phi, and TP Path Pruning")
    ax.legend(frameon=False, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    qualia.style(fig)
    qualia.save_figure(fig, "figures/mace_triad_ablation.png", dpi=160)
    plt.close(fig)
    print("Saved MACE figure cleanly.")


def plot_openebfm_figure(raw_rows: list[dict]) -> None:
    label_map = {
        "bf16_baseline": "BF16\nBaseline",
        "ternary_pure_g128": "Ternary Pure\n(1-trit, no phi)",
        "ternary_rot_phi_gptq_g128": "1-Trit +\nPhi + GPTQ",
        "dual_ternary_rot_phi_g128": "Bal. 2-Trit +\nPhi + GPTQ",
    }
    order = list(label_map.keys())
    by_v = {r["variant"]: r for r in raw_rows}
    rows = [by_v[k] for k in order if k in by_v]

    names = [label_map[r["variant"]] for r in rows]
    x = np.arange(len(rows))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    r_rand = [float(r["rank_acc_rand_pct"]) for r in rows]
    r_hard = [float(r["rank_acc_hard_pct"]) for r in rows]
    b1 = ax1.bar(x - w / 2, r_rand, width=w, label="Random distractor", color=colors.theme_blue)
    b2 = ax1.bar(x + w / 2, r_hard, width=w, label="Hard in-doc distractor", color=colors.theme_orange)
    ax1.axhline(75.0, linestyle="--", color=colors.theme_red, linewidth=1.1, label="Original Gate B1 (75%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("P(E_steer(true) < E_steer(distractor)) (%)")
    ax1.set_title("Gate B1 Test: Direct Token-Embedding Energy Ranking")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    p0 = [float(r["ppl_k0"]) for r in rows]
    p1 = [float(r["ppl_k1"]) for r in rows]
    b3 = ax2.bar(x - w / 2, p0, width=w, label="K=0 (Unsteered z0)", color=colors.theme_purple)
    b4 = ax2.bar(x + w / 2, p1, width=w, label="K=1 (Energy-steered z1)", color=colors.theme_green)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.5)
    ax2.set_ylim(20, max(p0) * 6.0)
    ax2.set_ylabel("Held-out WikiText-2 Perplexity (log scale)")
    ax2.set_title("Gate B2: Energy Steering Gain Under Ternary Quantization")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h * 1.18, f"{h:,.0f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("OpenEBFM-OWT-160M: Energy Ranking Falsification (B1) and Steering Preservation Under Ternary (B2)", fontsize=11.5)
    qualia.style(fig)
    qualia.save_figure(fig, "figures/openebfm_triad_ablation.png", dpi=160)
    plt.close(fig)
    print("Saved OpenEBFM figure cleanly.")


def plot_ggml_bt2_figure(raw_rows: list[dict]) -> None:
    by_c = {r["codec"]: r for r in raw_rows}
    order = [
        ("BT2_0_base9_hadamard", "BT2_0 Base-9\n+ FWHT (3.38 bpw)"),
        ("BT2_1_tmac_hadamard", "BT2_1 T-MAC\n+ FWHT (4.13 bpw)"),
        ("Q4_0_exact_hadamard", "Q4_0 Exact\n+ prism.hadamard"),
        ("Q8_0_unfolded_weff", "Q8_0 Unfolded\n(b12823 today)"),
        ("Q4_0_unfolded_weff_negctrl", "Q4_0 Unfolded\n(no FWHT, neg. ctrl)"),
    ]
    rows = [dict(by_c[k], short=lbl) for k, lbl in order if k in by_c]
    y = np.arange(len(rows))
    cols = [colors.theme_green, colors.theme_green, colors.theme_blue, colors.theme_orange, colors.theme_red]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True, sharey=True)

    mib24 = [float(r["layers_24_mib"]) for r in rows]
    full = [float(r["est_full_gguf_mib"]) for r in rows]
    b1 = ax1.barh(y, mib24, color=cols, height=0.58)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["short"] for r in rows], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(mib24) * 1.80)
    ax1.set_xticks([0, 500, 1000, 1500, 2000])
    ax1.set_xlabel("24-Layer Weight Storage (MiB, lower is better)")
    ax1.set_title("Memory Footprint on Voltron M5 (1.466B layer weights)")
    for bar, m24, mf in zip(b1, mib24, full):
        ax1.text(m24 + 28, bar.get_y() + bar.get_height() / 2, f"{m24:,.1f} MiB (GGUF {mf/1024:.2f} GiB)", va="center", ha="left", fontsize=8.5)

    rmse = [float(r["rel_rmse_vs_m5_pct"]) for r in rows]
    b2 = ax2.barh(y, rmse, color=cols, height=0.58)
    ax2.set_xlim(0, max(rmse) * 1.38)
    ax2.set_xlabel("Relative Weight RMSE vs Exact M5 (%)")
    ax2.set_title("Fidelity to M5 Weights (0.000% = Bit-Exact)")
    for bar, rv in zip(b2, rmse):
        lbl = "0.000% (Bit-Exact)" if rv == 0 else f"{rv:.3f}%"
        ax2.text(rv + 0.22, bar.get_y() + bar.get_height() / 2, lbl, va="center", ha="left", fontsize=8.5)

    fig.suptitle("Preserving Voltron 1.1 Mini M5 in llama.cpp/ggml: Online FWHT vs Unfolded Storage", fontsize=11.5)
    qualia.style(fig)
    qualia.save_figure(fig, "figures/ggml_bt2_codec_comparison.png", dpi=160)
    plt.close(fig)
    print("Saved GGML BT2 figure cleanly.")


async def main():
    v_rows = await load_table_rows("voltron-ternary-eval")
    m_rows = await load_table_rows("mace-triad-eval")
    o_rows = await load_table_rows("openebfm-triad-eval")
    g_rows = await load_table_rows("ggml-bt2-formalization")
    plot_voltron_figures(v_rows)
    plot_mace_figure(m_rows)
    plot_openebfm_figure(o_rows)
    plot_ggml_bt2_figure(g_rows)


if __name__ == "__main__":
    asyncio.run(main())
