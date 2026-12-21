#!/usr/bin/env python3
"""Check that every number in the paper's LaTeX can be traced to the results ledger.

A number passes when, at its printed precision, it equals a ledger value (as written, as a
percentage of a fraction, or in kJ for a value in J), a value in DERIVED (computed here from ledger
values), or a design constant in STRUCTURAL. The check is deliberately one-sided: it finds numbers
that have no source, such as a typing error or a value from an old run. It does not prove that a
number sits beside the right claim.

Usage: python paper/scripts/check_numbers.py [-v]
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
LEDGER = PAPER_DIR / "data" / "verified_results.json"
SOURCES = [
    PAPER_DIR / "main.tex",
    PAPER_DIR / "supplement.tex",
    *sorted((PAPER_DIR / "sections").glob("*.tex")),
    *sorted((PAPER_DIR / "tables").glob("*.tex")),
]

# Design constants of the protocol and the method. They are stated in the configs and the
# pre-registration, not measured, so the ledger does not hold them.
STRUCTURAL = {
    "480": "image height in pixels",
    "640": "image width in pixels",
    "5": "control rate in Hz; wordings per rollout; scenes in T3",
    "120": "step limit for a one-move task",
    "240": "step limit for two moves; episodes of T3",
    "360": "step limit for three moves",
    "21": "tasks in the evaluation",
    "20": "fine-tuning steps in thousands and camera agreement tolerance in mm",
    "30": "percentage of valid or accurate depth required by the sensor rule",
    "0.001": "minimum valid depth in meters",
    "200": "minimum component area in annotated pixels",
    "1000": "DAgger corrections",
    "40": "last policy step before a DAgger takeover",
    "95": "confidence level; percentile of the object's top surface",
    "10000": "bootstrap draws",
    "0.05": "significance level",
    "0.1": "auxiliary prompt loss weight",
    "0.012": "coefficient of range noise (HARSH_DEPTH)",
    "20000": "optimizer updates per VLA fine-tuning run",
    "0.5": "probability of missing target depth; routing threshold",
    "0.25": "escalation margin; first level of the depth sweep",
    "1600": "episodes of the feature ablation (four cells of 400)",
    "2800": "episodes of the depth sweep (seven levels of 400)",
    "250": "demonstration cap for a training task",
    "50": "learning-curve demonstration cap and camera sensitivity tolerance in mm",
    "125": "learning-curve demonstration cap per task",
    "12": "unfrozen upper VLM layers",
    "36": "total VLM layers in Qwen3-VL-4B",
    "75": "percentage of targeted demonstrations in VLA-PLT",
    "25": "percentage of random coverage demonstrations in VLA-PLT",
    "188": "targeted demonstrations per standard task in VLA-PLT",
    "62": "random coverage demonstrations per standard task in VLA-PLT",
    "60": "mimic-P demonstrations per standard task",
    "0.3": "valid-depth threshold for monocular depth completion",
    "55": "per-subtask VLA step cap",
    "1": "identifiers and unit values",
    "2": "identifiers and unit values",
}

# Names and identifiers that contain digits but are not results.
NAME_PATTERNS = [
    r"\\vla\{0\}",
    r"VLA-0",
    r"mimic-0",
    r"SAM~?\s?3(\.1)?",
    r"Qwen3-VL(-4B)?",
    r"ResNet-18",
    r"Depth Anything~?V2",
    r"Cosmos-Predict2",
    r"RT-2",
    r"ManiSkill2",
    r"WidowX-250S",
    r"[Ff]rame[-~ ]0",
    r"\bL2\b",
    r"\d-DOF",
    r"\d-D\b",
    r"RealSense",
    r"D4(?:15|35)",
    r"\$\\pi_0\$",
]


def _ledger_numbers(node, out: list[float]) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        out.append(float(node))
    elif isinstance(node, dict):
        for key, value in node.items():
            out.extend(float(n) for n in re.findall(r"(?<![A-Za-z\d])\d+(?![A-Za-z\d])", key))  # "VLA-P_1125"
            _ledger_numbers(value, out)
    elif isinstance(node, list):
        for value in node:
            _ledger_numbers(value, out)


def _derived(ledger: dict) -> dict[str, tuple[float, float]]:
    """Numbers that the paper computes from ledger values, each as the range that the ledger's rounding allows."""
    gap1 = ledger["pending_gap1"]
    energy = {name: row for name, row in gap1["energy"].items() if isinstance(row, dict)}
    cells = gap1["cells"]
    half = 0.005  # the ledger gives energy to 0.01 kJ

    def kj(name: str) -> tuple[float, float]:
        value = energy[name]["controller_gpu_kj"]
        return value - half, value + half

    def saving(name: str) -> tuple[float, float]:
        (lo, hi), (base_lo, base_hi) = kj(name), kj("g1_energy_vlapl_t1_clean")
        return 100 * (1 - hi / base_lo), 100 * (1 - lo / base_hi)

    out: dict[str, tuple[float, float]] = {}
    for name, row in energy.items():
        successes = round(row["success_pct"] / 100 * row["episodes"])
        lo, hi = kj(name)
        out[f"kJ per success, {name}"] = (lo * row["episodes"] / successes, hi * row["episodes"] / successes)
    out["planner saving against VLA-PL (%)"] = saving("g1_energy_vlmplan_t1_clean")
    out["unified saving against VLA-PL, clean (%)"] = saving("g1_energy_married_t1_clean")
    out["unified saving against VLA-PL, harsh (%)"] = saving("g1_energy_married_t1_harsh")
    for name, a, b in [
        ("oracle gap on T1 harsh (pp)", cells["T1_harsh"]["oracle_pct"], cells["T1_harsh"]["married_asm_pct"]),
        ("oracle gap on T3 harsh (pp)", cells["T3_harsh"]["oracle_pct"], cells["T3_harsh"]["married_asm_pct"]),
        ("unified minus planner on T5 (pp)", cells["T5_clean"]["married_asm_pct"], cells["T5_clean"]["vlmplan_pct"]),
    ]:
        out[name] = (a - b, a - b)
    return out


def _strip_latex(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(
        r"\\(label|ref|cite|bstctlcite|input|includegraphics|bibliography|bibliographystyle)(\[[^\]]*\])?\{[^}]*\}",
        " ",
        text,
    )
    text = re.sub(
        r"\\(setlength|vspace|hspace|fontsize|documentclass|usepackage|definecolor)(\[[^\]]*\])?(\{[^}]*\})+",
        " ",
        text,
    )
    text = re.sub(r"\\begin\{tabular\}\{[^}]*\}", " ", text)
    text = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", " ", text)
    text = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", " ", text)
    text = re.sub(r"\\(lay|tn|vla)\{[^}]*\}", " ", text)
    text = re.sub(r"\\newcommand\{[^}]*\}(\[\d\])?", " ", text)
    text = re.sub(r"#\d", " ", text)
    for pattern in NAME_PATTERNS:
        text = re.sub(pattern, " ", text)
    text = re.sub(r"(\d)\{,\}(\d)", r"\1\2", text)
    text = re.sub(r"(\d(?:\.\d+)?)\{\\times\}10\^\{(-?\d+)\}", r"\1e\2", text)
    text = re.sub(r"[_^]\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)
    text = re.sub(r"[_^](\\[A-Za-z]+|[A-Za-z0-9])", " ", text)
    text = re.sub(r"(\d)\s*(?:--|-)\s*(?=\d)", r"\1 ", text)
    return text


def _matches(token: str, values: list[float], ranges: list[tuple[float, float]]) -> bool:
    number = abs(float(token))
    if "e" in token:
        mantissa_digits = len(token.split("e")[0].split(".")[1]) if "." in token.split("e")[0] else 0
        return any(v > 0 and abs(float(f"{v:.{mantissa_digits}e}") - number) <= 1e-12 * number for v in values)
    decimals = len(token.split(".")[1]) if "." in token else 0
    tolerance = 0.5 * 10**-decimals + 1e-9
    if any(lo - tolerance <= number <= hi + tolerance for lo, hi in ranges):
        return True
    for v in values:
        for candidate in (abs(v), abs(v) * 100, abs(v) / 1000):
            if abs(candidate - number) <= tolerance:
                return True
    return False


def main() -> int:
    verbose = "-v" in sys.argv[1:]
    ledger = json.loads(LEDGER.read_text())
    values: list[float] = []
    _ledger_numbers(ledger, values)
    data = LEDGER.parent
    for name in ("standalone_comparisons", "energy", "routing/diagnostics", "historical_handoffs"):
        _ledger_numbers(json.loads((data / (name + ".json")).read_text()), values)
    demonstrations = json.loads((data / "demonstrations.json").read_text())
    _ledger_numbers(demonstrations, values)
    derived = _derived(ledger)

    def count(label, number):
        derived[label] = (number, number)

    experiments = PAPER_DIR.parent / "experiments"
    for name in ("transfer/summary", "transfer/calibration"):
        _ledger_numbers(json.loads((data / (name + ".json")).read_text()), values)
    for name in ("depth_iid27", "rewording/results", "second_view/summary"):
        _ledger_numbers(json.loads((experiments / f"transfer/diagnostics/{name}.json").read_text()), values)
    traces = json.loads((experiments / "transfer/diagnostics/execution/summary.json").read_text())["runs"]
    _ledger_numbers(traces, values)
    count("Executed transfer trials", sum(v["n"] for v in traces.values()))
    count("Successes with diagnostics", sum(v["success_with_error"] for v in traces.values()))
    for name, v in traces.items():
        count(f"Failed executions {name}", v["n"] - v["successful"])
    _ledger_numbers(json.loads((experiments / "transfer/diagnostics/partial/summary.json").read_text()), values)
    study = json.loads((data / "transfer/summary.json").read_text())
    for k, cell in study["cells"].items():
        for a, b in (("G", "A"), ("G", "planner"), ("G", "policy"), ("G", "L"), ("A", "planner")):
            count(f"Fresh {k} {a} vs {b}", cell["successes"][a] - cell["successes"][b])
    labeled = json.loads((data / "transfer/calibration.json").read_text())["results"]["harsh"]["targeting_at_8"]
    count("Additional successes over a fixed choice", labeled["successes"] - labeled["best_fixed_after_F"])
    holes = json.loads((experiments / "transfer/diagnostics/depth_historical.json").read_text())
    _ledger_numbers(holes, values)
    miss = holes["t5"]["miss"]
    count("Threshold gain in missing-depth trials", miss["simple_ok"] - miss["planner_ok"])
    _ledger_numbers(json.loads((experiments / "depth_audit/thresholds.json").read_text()), values)
    stress = json.loads((experiments / "depth_audit/stress/summary.json").read_text())
    _ledger_numbers(stress, values)
    for mode in ("gaps", "signed"):
        counts = stress[mode]["successes"]
        count(f"Change from permitting repair, {mode}", counts["repaired"] - counts["guard"])
    camera = json.loads((experiments / "depth_audit/results/summary.json").read_text())["groups"]
    _ledger_numbers(camera, values)
    real = [camera[f"{d}_real-test"]["foreground"] for d in ("d415", "d435")]
    components = [camera[f"{d}_real-test"]["component"] for d in ("d415", "d435")]
    count("Test components", sum(r["accepted"] for r in components))
    for bound in (0, 1):
        count(f"Unsupported components {bound}", sum(r["unsupported_20mm"][bound] for r in components))
    intact = miss["unassigned"]
    changed = intact["planner_outcomes_changed"]
    net = intact["planner_ok"] - intact["clean_planner_ok"]
    count("Intact gains", (changed + net) / 2)
    count("Intact losses", (changed - net) / 2)
    with (data / "demonstrations.csv").open() as source:
        joint = [r for r in csv.DictReader(source) if r["max_initial_xyz_error_m"]]
    for kind in ("planner", "self"):
        count(f"Mean length on matched {kind} demonstrations", sum(int(r[f"{kind}_steps"]) for r in joint) / len(joint))
    for key in ("n", "accepted"):
        count(f"ClearGrasp test {key}", sum(record[key] for record in real))
    for mm in (20, 50):
        for side in (0, 1):
            count(f"Real test failures {mm} mm bound {side}", sum(r[f"unsupported_{mm}mm"][side] for r in real))

    for name in ("planner", "self"):
        count(f"{name} steps, millions", demonstrations["all"][name]["frames_with_rewordings"] / 1_000_000)
        standard = {
            "PutSpoonOnTableClothInScene-v0",
            "PutCarrotOnPlateInScene-v0",
            "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
            "PutEggplantInBasketScene-v0",
        }
        count(
            f"{name} standard demonstrations", sum(demonstrations["tasks"][t][name]["demonstrations"] for t in standard)
        )
    with gzip.open(data / "routing/trials.csv.gz", "rt") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    count("selector training rows", len(train))
    count("harder training layouts", sum(r["condition"] == "T3_clean" for r in train))
    count("language gate", sum(r["gate"] == "1" for r in train))
    count("fit rows", sum(r["gate"] == "0" for r in train))
    diagnostics = json.loads((data / "routing/diagnostics.json").read_text())
    for name, row in diagnostics.items():
        if "rescues" in row:
            count(f"{name} net", abs(row["rescues"] - row["losses"]))
    ranges = list(derived.values())

    missing: list[tuple[str, int, str, str]] = []
    checked = 0
    for path in SOURCES:
        for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
            line = _strip_latex(raw)
            for match in re.finditer(r"(?<![A-Za-z\\])\d+(?:\.\d+)?(?:e-?\d+)?", line):
                token = match.group()
                checked += 1
                if token in STRUCTURAL or _matches(token, values, ranges):
                    continue
                context = line[max(0, match.start() - 45) : match.end() + 25].strip()
                missing.append((path.name, line_number, token, context))

    if verbose:
        for name, (lo, hi) in derived.items():
            print(f"derived  {lo:9.4f} to {hi:9.4f}  {name}")
    for name, line_number, token, context in missing:
        print(f"NO SOURCE  {name}:{line_number}  {token}   ...{context}...")
    print(f"{checked} numbers checked in {len(SOURCES)} files, {len(missing)} without a source")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
