"""Build EvidenceLens_colab_bundle.zip: code, corpus, index, datasets, evaluation and frozen outputs; no PDFs.

  python tools/make_colab_bundle.py  ->  ../EvidenceLens_colab_bundle.zip (next to the repo folder)
"""
import hashlib, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {"data/pdfs", "data/processed", ".git", "__pycache__", ".pytest_cache", "runs", "_scratch", "colab_results"}
EXCLUDE_SUFFIX = {".pyc", ".pt", ".safetensors", ".bin"}

def included(p: Path) -> bool:
    rel = p.relative_to(ROOT).as_posix()
    return not any(rel == d or rel.startswith(d + "/") or f"/{d}/" in f"/{rel}" for d in EXCLUDE_DIRS) and p.suffix not in EXCLUDE_SUFFIX

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "EvidenceLens_colab_bundle.zip"
files = sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p))
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, "EvidenceLens/" + p.relative_to(ROOT).as_posix())
print(f"{out}  files={len(files)}  MB={out.stat().st_size/1e6:.1f}  sha256={hashlib.sha256(out.read_bytes()).hexdigest()[:16]}")
