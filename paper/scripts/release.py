"""Build the paper from a clean source tree, check for drift and package only the TeX dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release.json"
DOCUMENTS = ("main", "supplement")
# The source date identifies this revision cycle, independent of build time or checkout mtimes.
EPOCH = 1797790555  # 2026-12-20 18:15:55 UTC


def sources():
    return [
        *(ROOT / f"{name}.tex" for name in DOCUMENTS),
        ROOT / "format.tex",
        ROOT / "references.bib",
        *sorted(ROOT.glob("sections/*.tex")),
        *sorted(ROOT.glob("tables/*.tex")),
        *sorted(ROOT.glob("figures/*.pdf")),
    ]


def fingerprint():
    files = [*sources(), *(ROOT / f"{name}.pdf" for name in DOCUMENTS), *sorted(ROOT.glob("scripts/*.py"))]
    files.extend(p for p in ROOT.joinpath("data").rglob("*") if p.suffix in {".json", ".csv", ".gz", ".png"})
    files.extend(
        [
            ROOT / "../experiments/transfer/diagnostics/depth_historical.json",
            ROOT / "../experiments/transfer/diagnostics/depth_iid27.json",
            ROOT / "../experiments/transfer/diagnostics/rewording/results.json",
            ROOT / "../experiments/transfer/diagnostics/execution/summary.json",
            ROOT / "../experiments/transfer/diagnostics/second_view/summary.json",
            ROOT / "../experiments/transfer/diagnostics/partial/summary.json",
            ROOT / "../experiments/transfer/diagnostics/partial/trials.csv",
            ROOT / "../experiments/depth_audit/results/summary.json",
            ROOT / "../experiments/depth_audit/results/support.csv",
            ROOT / "../experiments/depth_audit/plot.py",
            ROOT / "../experiments/depth_audit/thresholds.json",
            ROOT / "../experiments/depth_audit/stress/summary.json",
        ]
    )
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def check():
    actual = fingerprint()
    stored = json.loads(MANIFEST.read_text())
    changed = sorted(p for p in stored.keys() | actual.keys() if stored.get(p) != actual.get(p))
    if changed:
        raise SystemExit(f"Paper changed since the last build: {changed}. Run python paper/scripts/release.py --build")
    print(f"Verified both paper PDFs and {len(actual) - len(DOCUMENTS)} inputs.")


def script(name, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args], check=True, cwd=ROOT.parent)


def build():
    os.environ.update(SOURCE_DATE_EPOCH=str(EPOCH), TZ="UTC", PYTHONHASHSEED="0")
    script("make_tables.py")
    script("check_numbers.py")
    script("make_figures.py")
    subprocess.run(
        [sys.executable, "-m", "experiments.depth_audit.plot", "--out", str(ROOT / "figures/fig5_camera.pdf")],
        check=True,
        cwd=ROOT.parent,
    )
    # Copy just the files that will be in the archive. Old aux/bbl files and local symlinks
    # cannot hide missing dependencies here.
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for src in sources():
            dst = tmp / src.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
        compiled = {}
        for name in DOCUMENTS:
            subprocess.run(["tectonic", "--untrusted", "-k", "--keep-logs", name + ".tex"], check=True, cwd=tmp)
            log = (tmp / f"{name}.log").read_text(errors="replace")
            issue = re.search(
                r"undefined (references|citations)|(?:Reference|Citation) .+ undefined|Overfull \\[hv]box", log
            )
            if issue:
                raise SystemExit(
                    f"Resolve references or overflowing boxes in {name}: {log[issue.start() : issue.end() + 120]}"
                )
            pdf = (tmp / f"{name}.pdf").read_bytes()
            if not pdf.startswith(b"%PDF-"):
                raise ValueError("Compilation did not produce a PDF")
            compiled[name] = pdf
        for name, pdf in compiled.items():
            replace(ROOT / f"{name}.pdf", pdf)
        replace(MANIFEST, (json.dumps(fingerprint(), indent=2, sort_keys=True) + "\n").encode())


def replace(path: Path, data: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        os.fchmod(f.fileno(), 0o644)
    os.replace(f.name, path)


def package(path: Path):
    if path.suffix != ".zip":
        raise ValueError("Choose a .zip output")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / "source.zip"
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED) as archive:
            for src in sources():
                entry = ZipInfo(src.relative_to(ROOT).as_posix(), time.gmtime(EPOCH)[:6])
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, src.read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(candidate) as archive:
            if archive.testzip() is not None or any(
                archive.read(src.relative_to(ROOT).as_posix()) != src.read_bytes() for src in sources()
            ):
                raise ValueError("Archive verification failed")
        os.replace(candidate, path)
    print(f"Packaged {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true", help="Regenerate tables, figures, PDF and release checksums")
    p.add_argument("--zip", type=Path, help="Optional source archive with main.tex at the root")
    args = p.parse_args()
    if args.build:
        build()
    check()
    if args.zip:
        package(args.zip)


if __name__ == "__main__":
    main()
