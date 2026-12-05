"""Verify and replace the local trained Voltron model in qualia-model/model/ with a checkpoint
downloaded from a rented GPU / Qualia Cloud workspace, backing up the previous local model first
and verifying compatibility with the local Lfm3 2-trit loader.

Usage (from workspace root):
    python qualia-model/trainer/scripts/sync_cloud_model.py \
        --cloud-file "C:\\Users\\Taiwue\\Downloads\\voltron_cloud_onpolicy_cayley_hestia_packed.pt"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAINER_DIR = ROOT / "qualia-model" / "trainer"
if str(TRAINER_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINER_DIR))

QM_MODEL_DEFAULT = ROOT / "qualia-model" / "model"
RESULTS_DIR_DEFAULT = TRAINER_DIR / "results"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_if_zip(path: Path) -> tuple[Path, Path | None]:
    """Extract .zip archive into a sibling temp folder and return (best_checkpoint, cloud_report_or_None)."""
    if path.suffix.lower() != ".zip":
        return path, None
    extract_dir = path.parent / f"{path.stem}_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(extract_dir)
    candidates = sorted(
        list(extract_dir.rglob("*.pt")) + list(extract_dir.rglob("*.gguf")),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No .pt or .gguf checkpoint found inside {path}")
    reports = list(extract_dir.rglob("cloud_job_report*.json"))
    return candidates[0], (reports[0] if reports else None)


def verify_checkpoint(path: Path, verify_loader: bool = True) -> dict:
    """Validate file hash, structural schema, and local Lfm3 2-trit loader compatibility."""
    info = {
        "source_path": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 2),
        "sha256": sha256(path),
        "format": path.suffix.lower(),
        "artifact_kind": "unknown",
        "loader_verified": False,
    }
    if path.suffix.lower() == ".pt":
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Expected dict checkpoint in {path}, got {type(ckpt)}")
        info["top_keys"] = sorted(list(ckpt.keys()))[:20]
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            sd = ckpt["state_dict"]
            layer_ids = {
                int(k.split(".")[1])
                for k in sd.keys()
                if k.startswith("layers.") and len(k.split(".")) >= 2 and k.split(".")[1].isdigit()
            }
            info["artifact_kind"] = "full_24layer_model"
            info["n_layers"] = len(layer_ids)
            info["n_state_keys"] = len(sd)
            info["hadamard_block"] = ckpt.get("hadamard_block")
            if info["n_layers"] != 24:
                raise ValueError(f"Expected 24 Lfm3 layers in state_dict, found {info['n_layers']}")
            del ckpt
            if verify_loader:
                from scripts.run_voltron_geometric_qat import load_sota_2trit_layers
                from src.voltron_model import VOLTRON_SNAP_DEFAULT, Lfm3MinimalConfig

                cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
                layers, meta = load_sota_2trit_layers(str(path), cfg, torch.bfloat16)
                if len(layers) != cfg.num_hidden_layers:
                    raise RuntimeError(f"Loader returned {len(layers)} layers != {cfg.num_hidden_layers}")
                info["loader_verified"] = True
                info["loader_meta_keys"] = sorted(list(meta.keys())) if isinstance(meta, dict) else []
                del layers
        elif any(k in ckpt for k in ("adapters", "butterfly", "angles", "givens", "qoft", "skew_A")):
            info["artifact_kind"] = "adapter_on_m6"
            n_tensors = sum(len(v) if isinstance(v, dict) else 1 for k, v in ckpt.items() if k in ("adapters", "butterfly", "angles", "givens", "qoft", "skew_A"))
            info["n_adapter_tensors"] = n_tensors
            info["adapter_block_size"] = ckpt.get("block_size")
            info["loader_verified"] = n_tensors > 0
        elif all(isinstance(v, torch.Tensor) for v in ckpt.values()) and len(ckpt) > 0:
            info["artifact_kind"] = "adapter_on_m6"
            info["n_adapter_tensors"] = len(ckpt)
            info["loader_verified"] = True
        else:
            raise ValueError(f"Unrecognized .pt checkpoint schema in {path}; keys={info['top_keys']}")
    elif path.suffix.lower() == ".gguf":
        with path.open("rb") as f:
            magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        info["artifact_kind"] = "full_gguf_model"
        info["gguf_magic"] = "GGUF"
        info["loader_verified"] = True
    else:
        raise ValueError(f"Unsupported checkpoint format: {path.suffix}")
    return info


def main():
    ap = argparse.ArgumentParser(description="Sync a cloud-trained checkpoint into qualia-model/model/.")
    ap.add_argument("--cloud-file", required=True, help="Path to downloaded .pt, .gguf, or .zip from Qualia Cloud")
    ap.add_argument(
        "--target",
        default="voltron_qat_purekl_cayley_hestia_packed.pt",
        help="Target filename inside model dir to replace (default: voltron_qat_purekl_cayley_hestia_packed.pt)",
    )
    ap.add_argument("--model-dir", default=str(QM_MODEL_DEFAULT), help="Destination model directory")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR_DEFAULT), help="Directory to write sync receipt JSON")
    ap.add_argument("--skip-loader-check", action="store_true", help="Skip full Lfm3 loader instantiation check")
    ap.add_argument("--dry-run", action="store_true", help="Verify source checkpoint only without modifying target dir")
    args = ap.parse_args()

    src = Path(args.cloud_file).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Cloud file not found: {src}")
    ckpt_path, report_path = extract_if_zip(src)
    info = verify_checkpoint(ckpt_path, verify_loader=not args.skip_loader_check)
    print("Verified cloud checkpoint:", json.dumps(info, indent=2))

    model_dir = Path(args.model_dir).resolve()
    backup_dir = model_dir / "checkpoints_ablation" / "local_backups"
    results_dir = Path(args.results_dir).resolve()
    dst = model_dir / args.target

    # Safety guard: NEVER allow an adapter (<100 MB) to overwrite a full 24-layer model (~826 MB) or vice versa!
    if dst.exists() and dst.suffix.lower() == ".pt" and dst.stat().st_size > 1000:
        dst_is_full = dst.stat().st_size > 200_000_000
        src_is_full = info["artifact_kind"] == "full_24layer_model"
        if src_is_full != dst_is_full:
            raise ValueError(
                f"Refusing mismatched replacement: source is {info['artifact_kind']} ({info['size_mb']} MB) "
                f"but existing target {dst.name} is {'full_24layer_model' if dst_is_full else 'adapter'} "
                f"({dst.stat().st_size/1e6:.2f} MB). Adapters must be paired with frozen M6, never overwrite a full model."
            )
    if info["artifact_kind"] == "adapter_on_m6":
        m6_base = model_dir / "voltron_m6_g32_packed.pt"
        if not m6_base.exists():
            print(f"[warn] Adapter targets frozen base {m6_base}, which is not in {model_dir}.")

    if args.dry_run:
        print(f"[dry-run] Would back up {dst} and install {ckpt_path} -> {dst}")
        return

    model_dir.mkdir(parents=True, exist_ok=True)
    backup_path = None
    if dst.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"{dst.stem}_local_backup_{ts}{dst.suffix}"
        shutil.move(str(dst), str(backup_path))
        print(f"Backed up previous local model to: {backup_path}")

    shutil.copy2(ckpt_path, dst)
    dst_sha = sha256(dst)
    assert dst_sha == info["sha256"], "SHA-256 mismatch after copy!"
    # Re-verify installed artifact directly from destination path
    post_info = verify_checkpoint(dst, verify_loader=not args.skip_loader_check)
    assert post_info["sha256"] == info["sha256"] and post_info["loader_verified"], "Post-install verification failed!"

    copied_report = None
    if report_path and report_path.exists():
        results_dir.mkdir(parents=True, exist_ok=True)
        copied_report = results_dir / report_path.name
        shutil.copy2(report_path, copied_report)

    record = {
        "synced_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cloud_source": info,
        "installed_path": str(dst),
        "installed_sha256": dst_sha,
        "post_install_loader_verified": post_info["loader_verified"],
        "previous_local_backup": str(backup_path) if backup_path else None,
        "cloud_report_copied": str(copied_report) if copied_report else None,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "cloud_model_sync_receipt.json"
    out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Installed & verified cloud model at {dst} (SHA-256={dst_sha[:16]}...) -> receipt: {out_json}")


if __name__ == "__main__":
    main()
