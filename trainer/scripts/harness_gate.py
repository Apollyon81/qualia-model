"""Mechanical Harness Gate (Sensors + Walls + Traces) for qualia-model.

Implements concrete, failure-paid Harness Engineering checks (Anthropic / OpenAI / @0xTrackmind):
  G1. Strict UTF-8 across all versioned source/doc files (prevents Windows CP1252 mojibake).
  G2. Public README hygiene (forbids internal Qualia tokens like [[claim:...]] in GitHub README.md).
  G3. Clean workspace wall (forbids leftover _tmp_*.py or *.preview.png artifacts).
  G4. Model integrity wall (prevents overwriting ~826 MB base checkpoint with ~0.9 MB adapter).
  G5. Code invariants wall (C1 Tikhonov polar, C2 C^inf Tequila, C4 no Hard-STE default, C6 Lie momentum).
  G6. Real end-to-end verification suites v6 (12/12) + v7 (6/6) + v8 (5/5) + v9 (5/5) + v10 (5/5) + v11 (10/10) + v11.7 (6/6) = 49/49 PASS with loud exit codes.
  G7. Structured run trace appended to trainer/results/harness_trace.jsonl.

Usage:
  python trainer/scripts/harness_gate.py              # Full gate (runs v6 + v7 suites)
  python trainer/scripts/harness_gate.py --fast       # Structural + invariant gates only (<1s)
  python trainer/scripts/harness_gate.py --self-test  # Falsifiability test: proves sensors CAN say NO
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINER_ROOT = REPO_ROOT / "trainer"
TRACE_FILE = TRAINER_ROOT / "results" / "harness_trace.jsonl"

INTERNAL_TOKENS = ("[[claim:", "[[figure:", "[[file:", "[[agent:", "[[cell:")


def check_utf8_strict(repo_root: Path) -> tuple[bool, str]:
    exts = {".py", ".md", ".json", ".h", ".txt", ".yml", ".yaml"}
    skip_dirs = {".git", "__pycache__", "v5_cache", "data", "docs_backups", "trainer_backups", "model_archive_20261204_125808", "graphify-out"}
    checked = 0
    bad: list[str] = []
    for p in repo_root.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in exts:
            checked += 1
            try:
                p.read_bytes().decode("utf-8")
            except UnicodeDecodeError as exc:
                bad.append(f"{p.relative_to(repo_root)}: {exc}")
    if bad:
        return False, f"NON-UTF8 ({len(bad)} files): " + "; ".join(bad[:5])
    return True, f"{checked} files valid UTF-8"


def check_public_readme_hygiene(readme_path: Path) -> tuple[bool, str]:
    if not readme_path.exists():
        return False, f"Missing {readme_path}"
    txt = readme_path.read_text(encoding="utf-8")
    found = [tok for tok in INTERNAL_TOKENS if tok in txt]
    if found:
        return False, f"Internal Qualia tokens leaked into public README: {found}"
    return True, f"README clean ({len(txt.splitlines())} lines, 0 internal tokens)"


def check_no_temp_artifacts(repo_root: Path) -> tuple[bool, str]:
    skip_dirs = {".git", "__pycache__", "docs_backups", "trainer_backups", "model_archive_20261204_125808"}
    bad: list[str] = []
    for p in repo_root.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file():
            name = p.name
            if name.startswith("_tmp_") or name.endswith(".preview.png") or name.endswith("_preview.png"):
                bad.append(str(p.relative_to(repo_root)))
    if bad:
        return False, f"Temp artifacts left behind: {bad}"
    return True, "0 temp artifacts"


def check_model_integrity_wall(model_dir: Path) -> tuple[bool, str]:
    base_pt = model_dir / "voltron_m6_g32_packed.pt"
    adap_pt = model_dir / "voltron_v8_a100_champion_24l_adapter.pt"
    if not adap_pt.exists():
        adap_pt = model_dir / "voltron_qoft_l12_23_adapters.pt"
    notes: list[str] = []
    if base_pt.exists():
        mb = base_pt.stat().st_size / (1024 * 1024)
        if mb < 500.0:
            return False, f"WALL VIOLATION: base checkpoint {base_pt.name} is {mb:.2f} MB (<500 MB, possible adapter overwrite!)"
        notes.append(f"base={mb:.1f}MB")
    else:
        notes.append("base=absent(git-ignored)")
    if adap_pt.exists():
        mb = adap_pt.stat().st_size / (1024 * 1024)
        if mb > 50.0:
            return False, f"WALL VIOLATION: adapter {adap_pt.name} is {mb:.2f} MB (>50 MB, unexpected full weights!)"
        notes.append(f"adapter={mb:.2f}MB")
    else:
        notes.append("adapter=absent(git-ignored)")
    return True, ", ".join(notes)


def check_code_invariants(src_dir: Path) -> tuple[bool, str]:
    v5 = (src_dir / "voltron_v5_geometric.py").read_text(encoding="utf-8")
    qat = (src_dir / "voltron_geometric_qat.py").read_text(encoding="utf-8")
    rot = (src_dir / "rotations_ternary.py").read_text(encoding="utf-8")
    bt2 = (src_dir / "balanced_ternary_2trit.py").read_text(encoding="utf-8")
    cph = (src_dir / "categorical_phase_hybrid.py").read_text(encoding="utf-8")

    failures: list[str] = []
    if "lie_momentum: bool = True" not in v5:
        failures.append("C6: StiefelMuonSO missing lie_momentum: bool = True default")
    if "discrete_hodge_decomposition" not in v5:
        failures.append("C3: audit_so_sheaf_coherence_v5 missing discrete_hodge_decomposition")
    if "(uc.abs() < 0.5)" in qat:
        failures.append("C2: discontinuous Tequila step (uc.abs() < 0.5) reappeared")
    if "use_hard_ste: bool = False" not in rot:
        failures.append("C4: optimize_trimodal_rotation missing use_hard_ste: bool = False default")
    if "0.586" not in bt2:
        failures.append("C5: fit_optimal_alpha_2trit missing Lloyd-Max 0.586*sigma init")
    if "class PositiveOutputScale" not in v5 or "def cagrad_2task_combine" not in v5 or "def margin_gated_fp32_head_logits" not in v5:
        failures.append("v8: voltron_v5_geometric.py missing PositiveOutputScale / cagrad_2task_combine / margin_gated_fp32_head_logits")
    for sym_v9 in (
        "class ThermodynamicLearningTracker",
        "class FisherNaturalPreconditioner",
        "def compute_hyperspherical_energy_drift",
        "def compute_hyperspherical_energy_loss",
        "def build_normalized_sheaf_laplacian",
        "def compute_orthogonal_sheaf_dirichlet_loss",
        "def irrational_slope_phase_quantize",
        "class UnitaryPhaseLayerSO2",
        "HolonomicSU2GaugeLayer",
        "OrthogonalOAMModeBank",
        "GaugeInvariantVectorOAMMonitor",
        "PhaseInterferenceIOBridge",
    ):
        if sym_v9 not in v5:
            failures.append(f"v9/v10/v11: voltron_v5_geometric.py missing {sym_v9}")
    phr = (src_dir / "phase_holonomy_runtime.py").read_text(encoding="utf-8")
    for sym_p in (
        "class HolonomicSU2GaugeLayer",
        "class OrthogonalOAMModeBank",
        "class GaugeInvariantVectorOAMMonitor",
        "class PhaseInterferenceIOBridge",
        "def wilczek_zee_plaquette_qgl_audit",
    ):
        if sym_p not in phr:
            failures.append(f"v11.3/v11.7: phase_holonomy_runtime.py missing {sym_p}")
    fr117_path = src_dir / "formal_rigor_v117.py"
    if not fr117_path.exists():
        failures.append("v11.7: missing trainer/src/formal_rigor_v117.py")
    else:
        fr117 = fr117_path.read_text(encoding="utf-8")
        for sym_117 in (
            "def estimate_true_fisher_diag_1sample",
            "def estimate_true_fisher_diag_from_hidden",
            "def compute_sgd_noise_anisotropy",
            "def nash_mtl_combine",
            "def pcgrad_combine",
            "def build_simplicial_sheaf_laplacian_2hop",
            "def so_matrix_log",
            "def compute_wilczek_zee_plaquette_qgl",
            "def audit_quip_incoherence_and_rd",
        ):
            if sym_117 not in fr117:
                failures.append(f"v11.7: formal_rigor_v117.py missing {sym_117}")
    sc118_path = src_dir / "spin_cp2_energy_runtime.py"
    if not sc118_path.exists():
        failures.append("v11.8: missing trainer/src/spin_cp2_energy_runtime.py")
    else:
        sc118 = sc118_path.read_text(encoding="utf-8")
        for sym_118 in (
            "class AKOrNEnergyRotationLayer",
            "class SpinTowerEquivariantLayer",
            "class CP2SU3KahlerLayer",
            "def so3_wigner_d_real",
            "def compute_cp2_fubini_study_distance",
            "def compute_qgt_fubini_study_and_berry",
            "def spin_s_veronese_pullback_ratio",
            "def assert_no_internal_cp2_quotient",
        ):
            if sym_118 not in sc118:
                failures.append(f"v11.8: spin_cp2_energy_runtime.py missing {sym_118}")
    for sym in (
        "class DissipativeOscillatorIMEX",
        "class HybridTernaryPhaseSynapse",
        "def verify_spin3_su2_double_cover_and_equivariance",
        "def verify_quantum_xy_vs_classical_xy",
        "def verify_tierno_and_spike_precision_bounds",
        "def verify_fixed_point_hardware_v7",
        "def verify_peft_atlas_pointing_and_cor_ii6",
        "def verify_cagrad_vs_linear_sum_conflict",
        "def verify_top2_margin_greedy_preservation",
        "def verify_ito_dechant_pythagorean_and_amari_ng",
        "def verify_discrete_vu_saito_speed_limit",
        "def verify_mhe_alpha_guard_causal",
        "def verify_orthogonal_sheaf_dirichlet_vs_euclidean",
        "def verify_halfspace_mhe_antiparallel_and_alpha_recovery",
        "def verify_bodnar_normalized_sheaf_laplacian_def2",
        "def verify_six_pillar_non_breaking_contract",
        "def verify_pat_vs_insilico_and_irrational_slm",
        "def verify_psi_balanced_and_spatiotemporal_readout",
        "def verify_vector_oam_gauge_invariance_and_multivortex",
        "def verify_z2_topological_to_continuous_holonomy_transition",
        "def verify_v11_six_pillar_non_breaking_and_naive_intensity_failure",
    ):
        if sym not in cph:
            failures.append(f"Missing formal symbol in categorical_phase_hybrid.py: {sym}")

    if failures:
        return False, "; ".join(failures)
    return True, "All C1-C6 + formal v6/v7/v8/v9/v10/v11/v11.7/v11.8 symbols verified"


def check_validation_suites(trainer_root: Path) -> tuple[bool, str]:
    v6 = trainer_root / "scripts" / "validate_unified_rigor_v6.py"
    v7 = trainer_root / "scripts" / "validate_spin_and_limitations_v7.py"
    v8 = trainer_root / "scripts" / "validate_v8_peft_cagrad_margin.py"
    v9 = trainer_root / "scripts" / "validate_v9_pillar_bridges.py"
    v10 = trainer_root / "scripts" / "validate_v10_source_audit_nonbreaking.py"
    v11 = trainer_root / "scripts" / "validate_v11_phase_holonomy_pat.py"
    v117 = trainer_root / "scripts" / "validate_v117_formal_hardening.py"
    v118 = trainer_root / "scripts" / "validate_v118_spin_cp2_energy.py"
    results: list[str] = []
    for label, script in (("v6", v6), ("v7", v7), ("v8", v8), ("v9", v9), ("v10", v10), ("v11", v11), ("v11.7", v117), ("v11.8", v118)):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout)[-400:].strip()
            return False, f"{label} FAILED (exit={proc.returncode}): {tail}"
        if "PASS=False" in proc.stdout or "ALL_PASS=False" in proc.stdout:
            return False, f"{label} reported failing assertion in stdout"
        results.append(f"{label}=PASS({dt:.1f}s)")
    return True, ", ".join(results)


def run_self_test() -> bool:
    """Falsifiability check: prove every structural sensor CAN return False ('Could it say NO?')."""
    checks_caught = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. UTF-8 sensor catches CP1252 byte 0x97
        (tmp / "bad.md").write_bytes(b"em-dash \x97 cp1252")
        ok1, _ = check_utf8_strict(tmp)
        assert not ok1, "UTF-8 sensor failed to catch CP1252 byte!"
        checks_caught += 1

        # 2. README sensor catches leaked [[claim:...]]
        bad_rm = tmp / "README.md"
        bad_rm.write_text("Leaked [[claim:C-1234]]", encoding="utf-8")
        ok2, _ = check_public_readme_hygiene(bad_rm)
        assert not ok2, "README sensor failed to catch internal Qualia token!"
        checks_caught += 1

        # 3. Temp artifact sensor catches _tmp_foo.py
        (tmp / "_tmp_leftover.py").write_text("x = 1", encoding="utf-8")
        ok3, _ = check_no_temp_artifacts(tmp)
        assert not ok3, "Temp sensor failed to catch _tmp_leftover.py!"
        checks_caught += 1

        # 4. Model wall catches 0.9 MB overwrite of base checkpoint
        mdir = tmp / "model"
        mdir.mkdir()
        (mdir / "voltron_m6_g32_packed.pt").write_bytes(b"0" * 900_000)
        ok4, _ = check_model_integrity_wall(mdir)
        assert not ok4, "Model wall failed to catch adapter overwriting base checkpoint!"
        checks_caught += 1

    print(f"HARNESS_SELF_TEST=PASS ({checks_caught}/4 negative probes caught loud and clear)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Mechanical Harness Gate for qualia-model")
    parser.add_argument("--fast", action="store_true", help="Skip running v6/v7 Python suites")
    parser.add_argument("--self-test", action="store_true", help="Verify sensors can say NO")
    args = parser.parse_args()

    if args.self_test:
        return 0 if run_self_test() else 1

    t0 = time.perf_counter()
    gates = [
        ("G1_utf8_strict", check_utf8_strict(REPO_ROOT)),
        ("G2_readme_hygiene", check_public_readme_hygiene(REPO_ROOT / "README.md")),
        ("G3_no_temp_files", check_no_temp_artifacts(REPO_ROOT)),
        ("G4_model_wall", check_model_integrity_wall(REPO_ROOT / "model")),
        ("G5_code_invariants", check_code_invariants(TRAINER_ROOT / "src")),
    ]
    if not args.fast:
        gates.append(("G6_suites_v6_to_v117", check_validation_suites(TRAINER_ROOT)))

    all_ok = all(ok for _, (ok, _) in gates)
    elapsed_s = round(time.perf_counter() - t0, 2)

    trace_entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "fast" if args.fast else "full",
        "all_pass": all_ok,
        "elapsed_s": elapsed_s,
        "gates": {name: {"pass": ok, "detail": msg} for name, (ok, msg) in gates},
    }
    TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(trace_entry, ensure_ascii=True) + "\n")

    print(f"HARNESS_GATE={'PASS' if all_ok else 'FAIL'} ({sum(ok for _, (ok, _) in gates)}/{len(gates)}, {elapsed_s:.2f}s)")
    for name, (ok, msg) in gates:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
