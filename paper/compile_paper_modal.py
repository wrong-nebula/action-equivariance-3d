"""Compile experiments/cleanjepa/paper/main.tex on a lightweight Modal CPU container
with TeX Live + BibTeX + Poppler, returning main.pdf + per-page 150-DPI PNGs for visual layout audit.

Run via:
  /Library/Frameworks/Python.framework/Versions/3.13/bin/modal run \
    experiments/cleanjepa/paper/compile_paper_modal.py
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import modal

PAPER_DIR = Path(__file__).resolve().parent
APP_NAME = "forma-paper-latex-compile"
app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "texlive-latex-base",
        "texlive-latex-recommended",
        "texlive-latex-extra",
        "texlive-fonts-recommended",
        "texlive-science",
        "texlive-bibtex-extra",
        "poppler-utils",
    )
)


@app.function(image=image, cpu=4, memory=4096, timeout=600)
def compile_tex_bundle(tar_bytes: bytes) -> dict:
    work = Path(tempfile.mkdtemp(prefix="tex_build_"))
    try:
        in_tar = work / "bundle.tar.gz"
        in_tar.write_bytes(tar_bytes)
        with tarfile.open(in_tar, "r:gz") as tar:
            tar.extractall(work)

        src = work / "paper"
        logs = []
        steps = [
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ["bibtex", "main"],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ]
        ok = True
        for cmd in steps:
            p = subprocess.run(cmd, cwd=src, capture_output=True, text=True)
            logs.append(f"$ {' '.join(cmd)} -> rc={p.returncode}\n{p.stdout[-2500:]}\n{p.stderr[-1000:]}")
            if p.returncode != 0:
                ok = False
                break

        log_text = (src / "main.log").read_text(errors="replace") if (src / "main.log").exists() else ""
        warnings = [
            ln.strip()
            for ln in log_text.splitlines()
            if any(k in ln for k in ("Overfull \\hbox", "LaTeX Warning:", "Package natbib Warning:", "Undefined", "Error"))
        ]

        pdf_bytes = (src / "main.pdf").read_bytes() if (src / "main.pdf").exists() else b""
        pages_tar_bytes = b""
        num_pages = 0
        if pdf_bytes:
            png_dir = work / "pages"
            png_dir.mkdir(exist_ok=True)
            subprocess.run(
                ["pdftoppm", "-png", "-r", "130", str(src / "main.pdf"), str(png_dir / "page")],
                check=True,
                capture_output=True,
            )
            pngs = sorted(png_dir.glob("page-*.png"))
            num_pages = len(pngs)
            out_tar = work / "pages.tar.gz"
            with tarfile.open(out_tar, "w:gz") as tar:
                for p in pngs:
                    tar.add(p, arcname=p.name)
            pages_tar_bytes = out_tar.read_bytes()

        return {
            "ok": ok,
            "num_pages": num_pages,
            "pdf_size": len(pdf_bytes),
            "pdf_bytes": pdf_bytes,
            "pages_tar_bytes": pages_tar_bytes,
            "warnings": warnings[:120],
            "logs": "\n---\n".join(logs),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.local_entrypoint()
def main():
    # Dereference symlinks in paper/figures/ when packing the tar!
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_path = Path(tf.name)
    try:
        with tarfile.open(tar_path, "w:gz", dereference=True) as tar:
            tar.add(PAPER_DIR / "main.tex", arcname="paper/main.tex")
            tar.add(PAPER_DIR / "references.bib", arcname="paper/references.bib")
            fig_dir = PAPER_DIR / "figures"
            if fig_dir.exists():
                for p in sorted(fig_dir.iterdir()):
                    if p.suffix.lower() in (".png", ".pdf", ".jpg", ".jpeg"):
                        tar.add(p, arcname=f"paper/figures/{p.name}")
        res = compile_tex_bundle.remote(tar_path.read_bytes())
    finally:
        tar_path.unlink(missing_ok=True)

    print(f"Compile OK: {res['ok']} | Pages: {res['num_pages']} | PDF: {res['pdf_size']/1e6:.2f} MB")
    print(f"Warnings ({len(res['warnings'])}):")
    for w in res["warnings"][:50]:
        print("  ", w)
    if not res["ok"]:
        print("\n=== BUILD LOGS ===\n", res["logs"])
        raise SystemExit(1)

    pdf_out = PAPER_DIR / "main.pdf"
    pdf_out.write_bytes(res["pdf_bytes"])
    pages_dir = PAPER_DIR / "_audit_pages"
    if pages_dir.exists():
        shutil.rmtree(pages_dir)
    pages_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        ptar = Path(tf.name)
    try:
        ptar.write_bytes(res["pages_tar_bytes"])
        with tarfile.open(ptar, "r:gz") as tar:
            tar.extractall(pages_dir)
    finally:
        ptar.unlink(missing_ok=True)
    print(f"Saved {pdf_out} and {res['num_pages']} audit PNGs in {pages_dir}")
