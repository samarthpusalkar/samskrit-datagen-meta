#!/usr/bin/env python3
"""
push_v5_to_hf.py — Reusable uploader for PaniniGraph-70M v5.x release bundles
to Hugging Face Hub (CodeIsAbstract/PaniniGraph-70M), including Dual ONNX
(FP32 + INT8 + Web-INT8 for Main & Samasa), PyTorch FP16/FP32, amarakosha_ontology.json (REQ-1),
vocabularies, standalone inference code, and verified scorecards + immutable release tags.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "CodeIsAbstract/PaniniGraph-70M"
ROOT = Path("/home/samarth/AIExp/samskrit-ml")
EXPORT_DIR = ROOT / "exports/paninigraph-70m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--docs-dir", type=str, required=True)
    ap.add_argument("--commit-message", type=str, required=True)
    ap.add_argument("--tags", nargs="+", default=["v5.0-rc1"])
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN not set in runtime_env!"
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name')}", flush=True)
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)

    run_dir = Path(args.run_dir)
    docs_dir = Path(args.docs_dir)

    with tempfile.TemporaryDirectory(prefix="paninigraph_v5_hf_") as tmp:
        stage = Path(tmp)
        (stage / "reports").mkdir(parents=True, exist_ok=True)

        # Docs & code
        for src_fn, dst_rel in [
            (docs_dir / "README.md", "README.md"),
            (docs_dir / "config.json", "config.json"),
            (docs_dir / "PANINIGRAPH_70M_TECHNICAL_REPORT.md", "reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md"),
            (Path("paninigraph_model.py"), "paninigraph_model.py"),
            (Path("inference.py"), "inference.py"),
        ]:
            if src_fn.exists():
                shutil.copy2(src_fn, stage / dst_rel)

        # Exported Dual ONNX + PyTorch + Vocabs + REQ-1 Amarakosha Ontology
        export_files = [
            "paninigraph_70m_int8.onnx",
            "paninigraph_70m_web_int8.onnx",
            "paninigraph_70m_fp32.onnx",
            "paninigraph_70m_samasa_int8.onnx",
            "paninigraph_70m_samasa_web_int8.onnx",
            "paninigraph_70m_samasa_fp32.onnx",
            "paninigraph_70m_fp16.pt",
            "paninigraph_70m_fp32.pt",
            "dhatu_vocab.json",
            "prat_vocab.json",
            "amarakosha_ontology.json",
            "export_manifest.json",
        ]
        for fn in export_files:
            p = EXPORT_DIR / fn
            assert p.exists(), f"Missing required export artifact: {p}"
            shutil.copy2(p, stage / fn)

        # Scorecards & Audits
        for src, dst in [
            (run_dir / "eval_scorecard.json", stage / "reports/eval_scorecard.json"),
            (EXPORT_DIR / "int8_eval_scorecard.json", stage / "reports/int8_eval_scorecard.json"),
            (EXPORT_DIR / "ontology_purity_audit.json", stage / "reports/ontology_purity_audit.json"),
            (EXPORT_DIR / "live_onnx_int8.json", stage / "reports/live_onnx_int8.json"),
            (EXPORT_DIR / "live_onnx_web_int8.json", stage / "reports/live_onnx_web_int8.json"),
        ]:
            if src.exists():
                shutil.copy2(src, dst)

        files = sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())
        tot_mb = sum((stage / f).stat().st_size for f in files) / 1e6
        print(f"Staged {len(files)} files ({tot_mb:.2f} MB total) for upload:", flush=True)
        for f in files:
            print(f"  {str(f):48s} {(stage / f).stat().st_size / 1e6:8.2f} MB", flush=True)

        commit = api.upload_folder(
            folder_path=str(stage),
            repo_id=REPO_ID,
            repo_type="model",
            commit_message=args.commit_message,
        )
        print(f"[PASS] Uploaded to Hugging Face: {commit.commit_url}", flush=True)

        for tag in args.tags:
            try:
                api.create_tag(repo_id=REPO_ID, repo_type="model", tag=tag, tag_message=args.commit_message)
                print(f"  Created immutable HF tag: {tag}", flush=True)
            except Exception as e:
                print(f"  Tag {tag} note: {e}", flush=True)


if __name__ == "__main__":
    main()
