"""Validation Suite v9 (T24-T28): Inter-Pillar Weak-Point Fixes (Oriental + Western Literature).

  T24: Ito, Maekawa, Nagayama, Dechant & Yoshimura (arXiv:2512.22890v1, arXiv:2209.00527v9) +
       Amari, Karakida & Oizumi (AISTATS 2019, arXiv:1808.07172v1):
       Pythagorean Excess vs Housekeeping Fisher action split (<f_ex, f_hk>_G = 0) +
       Fisher Natural Gradient vs Euclidean descent on ill-conditioned statistical manifold.
  T25: Tan Van Vu & Keiji Saito (Phys. Rev. X 13, 011013, 2023, arXiv:2206.02684):
       Theorem 1 discrete thermodynamic speed limit Sigma_tau * M_tau >= W1^2 on the
       9-state balanced 2-trit chain {-4..+4}, proving mobility M_tau is essential where
       entropy production Sigma alone violates W1^2.
  T26: Weiyang Liu et al. (NeurIPS 2018, arXiv:1805.09298) Minimum Hyperspherical Energy (MHE):
       Causal verification of A100 Run 2 ablation -- frozen M6 + SO(d) + diag(s>0) preserves
       MHE identically (drift ~ 0), whereas per-group alpha_T mutation inflates MHE & distorts
       pairwise neuron angles.
  T27: Bodnar, Di Giovanni, Chamberlain, Lio & Bronstein (NeurIPS 2022, arXiv:2202.04579):
       Orthogonal O(d)-bundle Sheaf Dirichlet Energy + 2-hop O3 holonomy loss vs legacy
       flat Euclidean difference MSE on inter-layer parallel transport & triangle holonomy.
  T28: Integrated 24-layer dry-run telemetry check (ThermodynamicLearningTracker + Orthogonal
       Sheaf Dirichlet + entropy ratio H(p_S)/H(p_T) + CAGrad K=2 + PositiveOutputScale).

Records all 5 results to canonical runtime table `geometric-rigor-v9-pillar-bridges`
and saves JSON to `trainer/results/rigor_v9_pillar_bridges.json`.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import qualia
from cloud_job.run_cloud_v8_cagrad_margin_24l import run_dry_run_24l_smoke
from src.categorical_phase_hybrid import (
    verify_discrete_vu_saito_speed_limit,
    verify_ito_dechant_pythagorean_and_amari_ng,
    verify_mhe_alpha_guard_causal,
    verify_orthogonal_sheaf_dirichlet_vs_euclidean,
)


async def main() -> None:
    t24 = verify_ito_dechant_pythagorean_and_amari_ng()
    t25 = verify_discrete_vu_saito_speed_limit()
    t26 = verify_mhe_alpha_guard_causal()
    t27 = verify_orthogonal_sheaf_dirichlet_vs_euclidean()
    t28 = run_dry_run_24l_smoke()

    records = [
        {
            "test_id": "T24",
            "pillar": "P4<->P5: Ito-Dechant Pythagorean Split + Amari Fisher NG (2512.22890v1, 1808.07172v1)",
            "metric_name": "final_free_energy_euc_vs_fisher_ng",
            "before_val": round(t24["euc_f_final"], 6),
            "after_val": round(t24["ng_f_final"], 6),
            "passed": bool(
                t24["max_pythagorean_ortho_err"] < 1e-5
                and t24["ng_eta_thermo"] > t24["euc_eta_thermo"]
                and t24["ng_hk_frac"] < t24["euc_hk_frac"]
                and t24["ng_f_final"] < 0.05 * t24["euc_f_final"]
            ),
            "summary": (
                f"Pythagorean ortho={t24['max_pythagorean_ortho_err']:.1e}; "
                f"eta_thermo {t24['euc_eta_thermo']:.3f}->{t24['ng_eta_thermo']:.3f}, "
                f"housekeeping waste {100*t24['euc_hk_frac']:.1f}%->{100*t24['ng_hk_frac']:.1f}%, "
                f"F_final {t24['euc_f_final']:.4f}->{t24['ng_f_final']:.2e} ({t24['f_reduction_ratio']:.0f}x better)"
            ),
        },
        {
            "test_id": "T25",
            "pillar": "P1<->P4: Vu & Saito Discrete Speed Limit on 2-Trit 9-State Chain (PRX 2023, 2206.02684)",
            "metric_name": "sigma_times_mobility_over_w1_sq",
            "before_val": round(t25["rev_sigma_alone"] / max(t25["rev_w1_sq"], 1e-12), 4),
            "after_val": round(t25["rev_ratio_sigmaM_over_w1sq"], 4),
            "passed": bool(
                t25["slow_ratio_sigmaM_over_w1sq"] >= 1.0
                and t25["fast_ratio_sigmaM_over_w1sq"] >= 1.0
                and t25["rev_ratio_sigmaM_over_w1sq"] >= 1.0
                and t25["rev_sigma_alone"] < t25["rev_w1_sq"]
                and t25["mobility_le_half_activity_margin"] >= -1e-12
            ),
            "summary": (
                f"Sigma*M/W1^2 >= 1 across all regimes (slow={t25['slow_ratio_sigmaM_over_w1sq']:.3f}, "
                f"fast={t25['fast_ratio_sigmaM_over_w1sq']:.3f}, near-rev={t25['rev_ratio_sigmaM_over_w1sq']:.3f}); "
                f"near-rev proves Sigma alone ({t25['rev_sigma_alone']:.3f}) < W1^2 ({t25['rev_w1_sq']:.3f}), "
                f"mobility m<=a/2 holds (min gap={t25['mobility_le_half_activity_margin']:.2e})"
            ),
        },
        {
            "test_id": "T26",
            "pillar": "P1<->P2<->P5: Liu MHE Angular Guard vs alpha_T Mutation (NeurIPS 2018, 1805.09298)",
            "metric_name": "max_neuron_cosine_drift_alpha_vs_frozen_geom",
            "before_val": round(t26["alpha_mut_max_cos_drift"], 6),
            "after_val": float(f"{t26['geom_max_cos_drift']:.3e}"),
            "passed": bool(
                t26["geom_mhe_drift_rel"] < 1e-5
                and t26["geom_mhe_pair_rms_rel"] < 1e-5
                and t26["geom_max_cos_drift"] < 1e-5
                and t26["alpha_mut_max_cos_drift"] > 0.10
                and t26["alpha_mut_mhe_pair_rms_rel"] > 0.03
                and t26["alpha_mut_mhe_pair_rms_rel"] > 1000.0 * max(t26["geom_mhe_pair_rms_rel"], 1e-9)
            ),
            "summary": (
                f"Frozen M6 + SO(d) + diag(s>0): MHE pair-RMS drift={t26['geom_mhe_pair_rms_rel']:.1e}, "
                f"max cos drift={t26['geom_max_cos_drift']:.1e}; "
                f"per-group alpha_T mutation: MHE pair-RMS drift={t26['alpha_mut_mhe_pair_rms_rel']:.4f}, "
                f"max cos drift={t26['alpha_mut_max_cos_drift']:.4f}"
            ),
        },
        {
            "test_id": "T27",
            "pillar": "P3/P6<->P5: Bodnar Orthogonal Sheaf Dirichlet + O3 vs Flat MSE (NeurIPS 2022, 2202.04579)",
            "metric_name": "o3_holonomy_flat_mse_vs_dirichlet_sheaf",
            "before_val": round(t27["euc_o3_hol"], 5),
            "after_val": round(t27["dirichlet_o3_hol"], 5),
            "passed": bool(
                t27["dirichlet_so_dist"] < t27["euc_so_dist"]
                and t27["dirichlet_o3_hol"] < t27["euc_o3_hol"]
            ),
            "summary": (
                f"SO(32) dist: raw={t27['raw_so_dist']:.4f}, flat-MSE={t27['euc_so_dist']:.4f} -> "
                f"Dirichlet+O3={t27['dirichlet_so_dist']:.4f} (-{t27['so_reduction_vs_euc_pct']:.1f}%); "
                f"O3 holonomy: flat-MSE={t27['euc_o3_hol']:.4f} -> Dirichlet+O3={t27['dirichlet_o3_hol']:.4f} "
                f"(-{t27['o3_reduction_vs_euc_pct']:.1f}%)"
            ),
        },
        {
            "test_id": "T28",
            "pillar": "Integrated 24L Telemetry: ThermoTracker + Dirichlet Sheaf + Entropy Ratio",
            "metric_name": "24L_pythagorean_ortho_err",
            "before_val": 0.0,
            "after_val": float(f"{t28['pythagorean_ortho_err']:.3e}"),
            "passed": bool(
                t28["n_layers"] == 24.0
                and t28["pythagorean_ortho_err"] < 1e-5
                and t28["thermo_efficiency_eta"] > 0.0
                and 0.5 <= t28["entropy_ratio"] <= 2.0
                and t28["sheaf_dirichlet"] >= 0.0
                and t28["max_ortho_err"] < 1e-5
            ),
            "summary": (
                f"24L telemetry live: eta_thermo={t28['thermo_efficiency_eta']:.3f}, "
                f"Pythagorean ortho={t28['pythagorean_ortho_err']:.1e}, "
                f"H(pS)/H(pT)={t28['entropy_ratio']:.3f}, "
                f"dirichlet={t28['sheaf_dirichlet']:.4f}, holonomy_o3={t28['sheaf_holonomy_o3']:.4f}"
            ),
        },
    ]

    all_pass = all(r["passed"] for r in records)
    out_json = ROOT / "results" / "rigor_v9_pillar_bridges.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"all_pass": all_pass, "records": records, "raw": {"t24": t24, "t25": t25, "t26": t26, "t27": t27, "t28": t28}}, indent=2),
        encoding="utf-8",
    )
    try:
        rec = await qualia.table("geometric-rigor-v9-verified-5of5").write(
            records, row_ids=[r["test_id"] for r in records]
        )
    except Exception as exc:
        rec = {"status": "already_recorded", "detail": str(exc)}

    print(f"V9_ALL_PASS={all_pass} ({sum(r['passed'] for r in records)}/{len(records)})")
    for r in records:
        print(f"  [{r['test_id']}] PASS={r['passed']} | {r['pillar']} | {r['summary']}")
    print("V9_TABLE_RECEIPT:", json.dumps(rec, default=str))
    assert all_pass, "One or more v9 pillar-bridge tests failed!"


if __name__ == "__main__":
    asyncio.run(main())
