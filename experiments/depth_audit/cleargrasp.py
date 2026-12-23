"""Recompute the sensor gate on paired transparent and opaque camera captures."""

from __future__ import annotations

import argparse
import csv
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from vpvla.provenance import file_digest

OUT = Path(__file__).resolve().parent / "results"
ARCHIVE_SHA256 = "7a420da2821835d071db33d61f562e1f350ec2455b50e031ec44eac3dac40acb"
KEY = re.compile(
    r"cleargrasp-dataset-test-val/(real-(?:val|test))/(d415|d435)/(\d{9})-(mask\.png|(?:opaque|transparent)-depth-img\.exr)"
)
SPLITS = {("real-test", "d415"): 90, ("real-test", "d435"): 23, ("real-val", "d435"): 173}
TOLS = (10, 20, 30, 50)
VIEWS = ("foreground", "eroded", "component", "background")
COUNTS = ("pixels", "returned", "unknown", *(f"within_{t}" for t in TOLS))


def region_counts(raw, reference, mask):
    """Compare valid raw depth with the reference, keeping missing references in the denominator."""
    raw = raw[mask].astype(np.float64)
    reference = reference[mask].astype(np.float64)
    valid = (raw > 0.001) & (raw < 2.0)
    labeled = (reference > 0.001) & (reference < 2.0)
    usable = valid & labeled
    mm = 1000 * np.abs(raw[usable] - reference[usable])
    return dict(
        pixels=len(raw),
        returned=int(valid.sum()),
        unknown=int((valid & ~labeled).sum()),
        **{f"within_{t}": int((mm <= t).sum()) for t in TOLS},
    )


def regions(foreground: np.ndarray):
    import cv2

    image = foreground.astype(np.uint8)
    yield "foreground", 0, foreground
    yield "eroded", 0, cv2.erode(image, np.ones((5, 5), np.uint8)).astype(bool)
    yield "background", 0, cv2.dilate(image, np.ones((11, 11), np.uint8)) == 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=8)
    for c in range(1, n):
        if stats[c, cv2.CC_STAT_AREA] >= 200:
            yield "component", c, labels == c


def captures(archive: Path):
    """Read only the three named files per real view. OpenCV returns EXR as BGR."""
    if file_digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Use the pinned ClearGrasp validation and test archive")
    import cv2

    cv2.setNumThreads(1)
    with tarfile.open(archive, mode="r:") as stream:
        images = defaultdict(dict)
        for member in stream:
            match = KEY.fullmatch(member.name)
            if not match:
                continue
            split, camera, index, name = match.groups()
            record = images[split, camera, index]
            if not member.isfile() or name in record or member.size > 32 * 1024**2:
                raise ValueError(f"Invalid file {member.name}")
            record[name] = member
        if Counter((s, c) for s, c, _ in images) != SPLITS or any(len(r) != 3 for r in images.values()):
            raise ValueError("Require all 286 real views and all three matched channels")
        for (split, camera, index), record in sorted(images.items()):
            decoded = {}
            for k, m in record.items():
                buf = np.frombuffer(stream.extractfile(m).read(), np.uint8)
                x = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                if x is None:
                    raise ValueError(f"Cannot decode {m.name}")
                if x.ndim == 3:
                    x = x[:, :, 2]
                decoded[k] = x
            raw, ref = (decoded[f"{s}-depth-img.exr"] for s in ("transparent", "opaque"))
            mask = decoded["mask.png"] > 0
            if raw.shape != ref.shape or raw.shape != mask.shape or raw.ndim != 2 or not mask.any():
                raise ValueError(f"Invalid dimensions or mask at {split}/{camera}/{index}")
            yield split, camera, index, raw, ref, mask


def frames(archive: Path):
    for split, camera, index, raw, ref, mask in captures(archive):
        for name, c, area in regions(mask):
            yield {
                "split": split,
                "camera": camera,
                "frame": index,
                "region": name,
                "component": c,
                **region_counts(raw, ref, area),
            }


def rates(rows: list[dict]):
    """Compare counts as integers so exactly 30 percent valid passes."""
    if not rows:
        raise ValueError("No observations")
    for r in rows:
        if not (0 <= r["unknown"] <= r["returned"] <= r["pixels"] and r["pixels"] > 0):
            raise ValueError("Invalid support counts")
        matched = [r[f"within_{t}"] for t in TOLS]
        if matched != sorted(matched) or matched[0] < 0 or matched[-1] > r["returned"] - r["unknown"]:
            raise ValueError("Invalid tolerance counts")
    accepted = [r for r in rows if 10 * r["returned"] >= 3 * r["pixels"]]
    report = dict(n=len(rows), accepted=len(accepted))
    for t in TOLS:
        # Minimum false passes count all unresolved reference pixels as accurate.
        lower = sum(10 * (r[f"within_{t}"] + r["unknown"]) < 3 * r["pixels"] for r in accepted)
        upper = sum(10 * r[f"within_{t}"] < 3 * r["pixels"] for r in accepted)
        report[f"unsupported_{t}mm"] = [lower, upper]
    return report


def summarize(rows):
    data = defaultdict(list)
    keys = set()
    for row in rows:
        r = {**row, **{k: int(row[k]) for k in COUNTS}}
        split, camera, i, region, c = r["split"], r["camera"], r["frame"], r["region"], int(r["component"])
        key = split, camera, i, region, c
        if (
            key in keys
            or (split, camera) not in SPLITS
            or region not in VIEWS
            or (region == "component" and (c < 1 or r["pixels"] < 200))
            or (region != "component" and c != 0)
        ):
            raise ValueError("Unexpected or repeated region")
        keys.add(key)
        data[split, camera, region].append(r)
    result = {}
    for (split, camera), count in SPLITS.items():
        expected = {r["frame"] for r in data[split, camera, "foreground"]}
        if len(expected) != count:
            raise ValueError(f"Incomplete frame list in {split}/{camera}")
        cells = {}
        for view in VIEWS:
            group = data[split, camera, view]
            ids = {r["frame"] for r in group}
            if not ids <= expected or (view != "component" and ids != expected):
                raise ValueError("Mismatched scene IDs")
            cells[view] = rates(group)
        result[f"{camera}_{split}"] = cells
    return result


def generate(archive: Path, out: Path):
    rows = list(frames(archive))
    report = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "support.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    data = {"archive_sha256": ARCHIVE_SHA256, "support_sha256": file_digest(out / "support.csv"), "groups": report}
    (out / "summary.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def check(out: Path):
    expected = json.loads((out / "summary.json").read_text())
    if expected["archive_sha256"] != ARCHIVE_SHA256 or expected["support_sha256"] != file_digest(out / "support.csv"):
        raise ValueError("Source checksums disagree")
    with (out / "support.csv").open() as handle:
        report = summarize(csv.DictReader(handle))
    if report != expected["groups"]:
        raise ValueError("Stale ClearGrasp summary")
    for group, cells in report.items():
        print(group, cells["foreground"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Also recompute from the original ClearGrasp .tar")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.archive:
        generate(args.archive, args.out)
    check(args.out)


if __name__ == "__main__":
    main()
