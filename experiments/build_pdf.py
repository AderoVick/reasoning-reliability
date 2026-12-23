"""Print docs/paper.html to docs/paper.pdf with a headless Chromium browser.

    python experiments/build_pdf.py

build_site.py calls this after it writes docs/, so normally you do not run it
by hand.  It needs Microsoft Edge or Google Chrome, and network access for
MathJax, which typesets the equations before the page is printed.  Set the
BROWSER environment variable to use a browser installed somewhere else.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

# Written into the PDF's document properties, which indexers such as Google
# Scholar read alongside the first page.
METADATA = {
    "/Title": "Right answer, wrong reasoning: estimating how often correct answers "
              "rest on invalid reasoning, with imperfect verifiers and a small expert audit",
    "/Author": "Victor Odhiambo Adero",
    "/Subject": "Working paper, 23 December 2026. DOI 10.5281/zenodo.25578292",
    "/Keywords": "AI evaluation; chain of thought; process supervision; latent class models; "
                 "misclassification; two-phase sampling; Neyman allocation; Monte Carlo",
}

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
NAMES = ["msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"]


def find_browser() -> str | None:
    if os.environ.get("BROWSER") and Path(os.environ["BROWSER"]).exists():
        return os.environ["BROWSER"]
    for path in CANDIDATES:
        if Path(path).exists():
            return path
    for name in NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def print_pdf(html_path: Path = DOCS / "paper.html", pdf_path: Path = DOCS / "paper.pdf") -> Path:
    browser = find_browser()
    if browser is None:
        raise RuntimeError("no Edge or Chrome found; set BROWSER to a Chromium-based browser")
    pdf_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                "--run-all-compositor-stages-before-draw",
                "--virtual-time-budget=30000",  # time for MathJax to typeset
                f"--print-to-pdf={pdf_path}",
                html_path.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=300,
        )
    if not pdf_path.exists() or pdf_path.stat().st_size < 50_000:
        raise RuntimeError(f"the browser did not write a usable PDF to {pdf_path}")
    set_metadata(pdf_path)
    return pdf_path


def set_metadata(pdf_path: Path) -> None:
    """Replace the browser's page-title metadata with the paper's own."""
    try:
        import logging

        from pypdf import PdfReader, PdfWriter

        logging.getLogger("pypdf").setLevel(logging.ERROR)  # Skia's trailer size warning
    except ImportError:
        print("note: pypdf not installed, so the PDF keeps the browser's metadata", file=sys.stderr)
        return
    writer = PdfWriter(clone_from=PdfReader(pdf_path))
    writer.add_metadata(METADATA)
    with open(pdf_path, "wb") as fh:
        writer.write(fh)


if __name__ == "__main__":
    try:
        out = print_pdf()
    except (RuntimeError, subprocess.SubprocessError) as err:
        sys.exit(f"PDF not built: {err}")
    print("PDF written to", out)
