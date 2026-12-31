#!/usr/bin/env python3
"""
push_v7_to_hf.py — Safe Parallel Uploader for PaniniGraph v7.0 to Hugging Face Hub.

CRITICAL VERSION ISOLATION GUARANTEE:
  - Uploads ONLY parallel `paninigraph_v7_*` files, v7 code/reports, and `v7_export_manifest.json`
    to `CodeIsAbstract/PaniniGraph-70M`!
  - NEVER modifies, overwrites, or deletes ANY `v6.0` `paninigraph_70m_*` ONNX/PyTorch weights
    on HF `main` or immutable tags (`v3.0`, `v4`, `v4.0`, `v5`, `v5.0`, `v5.0-rc1`, `v5.1`,
    `v6.0-rc1`, `v6.0-rc2`, `v6.0`)!
  - Also supports uploading `checkpoint_best.pt` to branch `checkpoints-wip` for power-cut safety,
    and uploading v7 dataset summaries/splits to `CodeIsAbstract/PaniniGraph-Vakya` (tag `v7.0`).
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

MODEL_REPO = "CodeIsAbstract/PaniniGraph-70M"
DATASET_REPO = "CodeIsAbstract/PaniniGraph-Vakya"
ROOT = Path("/home/samarth/AIExp/samskrit-ml")
EXPORT_DIR = ROOT / "exports/paninigraph-70m"
V7_DATA_DIR = ROOT / "artifacts/datasets/v7_tuples"


def upload_wip_checkpoint(api: HfApi, ckpt_path: Path, remote_name: str):
    api.create_branch(repo_id=MODEL_REPO, repo_type="model", branch="checkpoints-wip", exist_ok=True)
    commit = api.upload_file(
        path_or_fileobj=str(ckpt_path),
        path_in_repo=remote_name,
        repo_id=MODEL_REPO,
        repo_type="model",
        revision="checkpoints-wip",
        commit_message=f"Power-cut backup: upload {remote_name} to checkpoints-wip",
    )
    print(f"[PASS] Uploaded power-cut backup to checkpoints-wip/{remote_name}: {commit.commit_url}", flush=True)


IMMUTABLE_TAGS = {
    "v3.0", "v4", "v4.0", "v5", "v5.0", "v5.0-rc1", "v5.1",
    "v6.0", "v6.0-rc1", "v6.0-rc2", "v7.0", "v7.0-rc1", "v7.1", "v7.2", "v7.3", "v7.4", "v7.5", "v7.5.1",
}


def upload_v7_release(api: HfApi, docs_dir: Path, commit_message: str, tags: list, report_subdir: str = "reports/v7.6"):
    with tempfile.TemporaryDirectory(prefix="paninigraph_v7_hf_") as tmp:
        stage = Path(tmp)
        rep_dst = stage / report_subdir
        rep_dst.mkdir(parents=True, exist_ok=True)

        # Parallel v7 weights, ontology & manifests ONLY (ZERO v6 paninigraph_70m_* files touched!)
        v7_export_files = [
            "paninigraph_v7_yogyata_int8.onnx",
            "paninigraph_v7_yogyata_web_int8.onnx",
            "paninigraph_v7_yogyata_fp32.onnx",
            "paninigraph_v7_yogyata_fp16.pt",
            "v7_export_manifest.json",
            "amarakosha_ontology.json",
            "v7_kosha_fixed_linga.json",
        ]
        for fn in v7_export_files:
            p = EXPORT_DIR / fn
            assert p.exists(), f"Missing required v7 export artifact: {p}"
            shutil.copy2(p, stage / fn)

        dmeta_src = ROOT / "artifacts/profiles/dhatu_meta.json"
        if dmeta_src.exists():
            shutil.copy2(dmeta_src, stage / "v7_dhatu_meta.json")

        # Standalone v7 inference & model code (parallel filenames — v6 inference.py & paninigraph_model.py untouched!)
        for fn in (
            "paninigraph_v7_model.py",
            "v7_node_featurizer.py",
            "v7_factorizer_solver.py",
            "verify_v7_13family.py",
            "verify_v7_blind_oov.py",
            "sutra_coverage_audit.py",
            "paninian_sutra_bank_v76.py",
            "export_kosha_fixed_linga.py",
        ):
            p = Path(fn)
            if p.exists():
                shutil.copy2(p, stage / fn)

        # Pick ONLY the matching release technical report & release_report JSON (never copy older version reports into rep_dst!)
        ver_slug = Path(report_subdir).name.lstrip("v").replace(".", "_")
        tech_report_candidates = [
            docs_dir / f"PANINIGRAPH_V{ver_slug}_TECHNICAL_REPORT.md",
            docs_dir / "PANINIGRAPH_V7_6_TECHNICAL_REPORT.md",
            docs_dir / "PANINIGRAPH_V7_5_1_TECHNICAL_REPORT.md",
        ]
        tech_report_src = next((p for p in tech_report_candidates if p.exists()), None)
        rel_report_candidates = [
            docs_dir / f"release_report_v{ver_slug}.json",
            docs_dir / "release_report_v7_6.json",
            docs_dir / "release_report_v7_5_1.json",
        ]
        rel_report_src = next((p for p in rel_report_candidates if p.exists()), None)

        # Reports & docs
        copy_pairs = [
            (docs_dir / "README.md", stage / "README.md"),
            (docs_dir / "V7_DESIGN_CONFIRMATION.md", stage / "V7_DESIGN_CONFIRMATION.md"),
            (EXPORT_DIR / "v7_export_manifest.json", rep_dst / "v7_export_manifest.json"),
            (EXPORT_DIR / "v7_locked_7split_scorecard.json", rep_dst / "v7_locked_7split_scorecard.json"),
            (EXPORT_DIR / "v7_13family_int8.json", rep_dst / "v7_13family_int8.json"),
            (EXPORT_DIR / "v7_13family_web_int8.json", rep_dst / "v7_13family_web_int8.json"),
            (EXPORT_DIR / "v7_13family_fp32.json", rep_dst / "v7_13family_fp32.json"),
            (EXPORT_DIR / f"v{ver_slug}_ontology_purity_audit.json", rep_dst / f"v{ver_slug}_ontology_purity_audit.json"),
            (EXPORT_DIR / f"v{ver_slug}_oov_gate.json", rep_dst / f"v{ver_slug}_oov_gate.json"),
            (EXPORT_DIR / f"v{ver_slug}_sutra_coverage_audit.json", rep_dst / f"v{ver_slug}_sutra_coverage_audit.json"),
            (V7_DATA_DIR / "v7_dataset_manifest.json", rep_dst / "v7_dataset_manifest.json"),
            (V7_DATA_DIR / "v7_6_sutra_train_manifest.json", rep_dst / "v7_6_sutra_train_manifest.json"),
        ]
        if tech_report_src is not None:
            copy_pairs.append((tech_report_src, rep_dst / tech_report_src.name))
        if rel_report_src is not None:
            copy_pairs.append((rel_report_src, rep_dst / "release_report.json"))
        for src, dst in copy_pairs:
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

        files = sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())
        tot_mb = sum((stage / f).stat().st_size for f in files) / 1e6
        print(f"Staging {len(files)} parallel v7 release files ({tot_mb:.2f} MB) — ZERO v6 files touched:", flush=True)
        for f in files:
            assert "paninigraph_70m_" not in str(f), f"SAFETY VIOLATION: refusing to touch v6 file {f}"
            print(f"  {str(f):52s} {(stage / f).stat().st_size / 1e6:8.2f} MB", flush=True)

        commit = api.upload_folder(
            folder_path=str(stage),
            repo_id=MODEL_REPO,
            repo_type="model",
            commit_message=commit_message,
        )
        print(f"[PASS] Uploaded v7 model bundle to HF: {commit.commit_url}", flush=True)

        for tag in tags:
            if tag in IMMUTABLE_TAGS:
                raise RuntimeError(f"SAFETY VIOLATION: refusing to modify immutable tag {tag}!")
            try:
                api.delete_tag(repo_id=MODEL_REPO, repo_type="model", tag=tag)
                print(f"  Replacing existing mutable tag: {tag}", flush=True)
            except Exception:
                pass
            api.create_tag(repo_id=MODEL_REPO, repo_type="model", tag=tag, tag_message=commit_message)
            print(f"  Created HF model tag: {tag}", flush=True)


def upload_v7_dataset_metadata(api: HfApi, commit_message: str, tags: list):
    """Uploads v7 tuple dataset manifest + val splits + release tag to PaniniGraph-Vakya (preserving all earlier tags!)."""
    with tempfile.TemporaryDirectory(prefix="paninigraph_v7_ds_") as tmp:
        stage = Path(tmp)
        (stage / "v7_tuples").mkdir(parents=True, exist_ok=True)
        for fn in ("v7_dataset_manifest.json", "v7_6_sutra_train_manifest.json", "h1_val.pt", "h2_val.pt", "h3_val.pt"):
            p = V7_DATA_DIR / fn
            if p.exists():
                shutil.copy2(p, stage / "v7_tuples" / fn)
        for fn in ("amarakosha_ontology.json", "v7_kosha_fixed_linga.json"):
            ep = EXPORT_DIR / fn
            if ep.exists():
                shutil.copy2(ep, stage / "v7_tuples" / fn)
        commit = api.upload_folder(
            folder_path=str(stage),
            repo_id=DATASET_REPO,
            repo_type="dataset",
            commit_message=commit_message,
        )
        print(f"[PASS] Uploaded v7 tuple dataset artifacts to HF Dataset: {commit.commit_url}", flush=True)
        for tag in tags:
            if tag in IMMUTABLE_TAGS:
                raise RuntimeError(f"SAFETY VIOLATION: refusing to modify immutable dataset tag {tag}!")
            try:
                api.create_tag(repo_id=DATASET_REPO, repo_type="dataset", tag=tag, tag_message=commit_message)
                print(f"  Created immutable HF dataset tag: {tag}", flush=True)
            except Exception as e:
                print(f"  Dataset tag {tag} note: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wip", "release", "dataset"], required=True)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--remote-name", type=str, default="v7.6/paninigraph_v7_6_release_checkpoint_best.pt")
    ap.add_argument("--docs-dir", type=str, default="hf_docs_v7")
    ap.add_argument("--report-subdir", type=str, default="reports/v7.6")
    ap.add_argument("--commit-message", type=str, default="Release PaniniGraph v7.6 (ISSUE-0006 Exhaustive Ashtadhyayi Sutra Coverage & Training Generalization)")
    ap.add_argument("--tags", nargs="+", default=["v7.6"])
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN not set in runtime_env!"
    api = HfApi(token=token)
    print(f"Authenticated on HF as: {api.whoami().get('name')}", flush=True)

    if args.mode == "wip":
        assert args.ckpt, "--ckpt required for wip mode"
        upload_wip_checkpoint(api, Path(args.ckpt), args.remote_name)
    elif args.mode == "release":
        upload_v7_release(api, Path(args.docs_dir), args.commit_message, args.tags, report_subdir=args.report_subdir)
    elif args.mode == "dataset":
        upload_v7_dataset_metadata(api, args.commit_message, args.tags)


if __name__ == "__main__":
    main()
