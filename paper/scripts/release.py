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
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release.json"


def sources():
    return [
        ROOT / "main.tex",
        ROOT / "references.bib",
        *sorted(ROOT.glob("sections/*.tex")),
        *sorted(ROOT.glob("tables/*.tex")),
        *sorted(ROOT.glob("figures/*.pdf")),
    ]


def fingerprint():
    files = [*sources(), ROOT / "main.pdf", *ROOT.glob("scripts/make_*.py")]
    files.extend(p for p in ROOT.joinpath("data").rglob("*") if p.suffix in {".json", ".csv", ".gz", ".png"})
    files.extend(
        [
            ROOT / "../experiments/transfer/diagnostics/depth_historical.json",
            ROOT / "../experiments/depth_audit/results/summary.json",
            ROOT / "../experiments/depth_audit/results/support.csv",
        ]
    )
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def check():
    actual = fingerprint()
    stored = json.loads(MANIFEST.read_text())
    changed = sorted(p for p in stored.keys() | actual.keys() if stored.get(p) != actual.get(p))
    if changed:
        raise SystemExit(f"Paper changed since the last build: {changed}. Run python paper/scripts/release.py --build")
    print(f"Verified the paper PDF and {len(actual) - 1} inputs.")


def script(name, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args], check=True, cwd=ROOT.parent)


def build():
    script("make_tables.py")
    script("check_numbers.py")
    script("make_figures.py")
    # Copy just the files that will be in the archive. Old aux/bbl files and local symlinks
    # cannot hide missing dependencies here.
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for src in sources():
            dst = tmp / src.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
        subprocess.run(["tectonic", "--untrusted", "-k", "--keep-logs", "main.tex"], check=True, cwd=tmp)
        log = (tmp / "main.log").read_text(errors="replace")
        if re.search(r"undefined (references|citations)|(?:Reference|Citation) .+ undefined|Overfull \\[hv]box", log):
            raise SystemExit("Resolve unbound references or overflowing boxes before updating the PDF")
        pdf = (tmp / "main.pdf").read_bytes()
        if not pdf.startswith(b"%PDF-"):
            raise ValueError("Compilation did not produce a PDF")
        replace(ROOT / "main.pdf", pdf)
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
                archive.write(src, arcname=src.relative_to(ROOT))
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
