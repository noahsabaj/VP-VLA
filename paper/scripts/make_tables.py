"""Write the manuscript's quantitative rows from named ledger fields or check them in CI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
MID = r"\midrule"


def row(label, *values):
    return " & ".join([label, *map(str, values)]) + r" \\"


def pct(x, highlight=False):
    if x is None:
        return "---"
    v = f"{x:.1f}"
    return rf"\textbf{{{v}}}" if highlight else v


def probability(p):
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}{{\times}}10^{{{int(e)}}}$"
    return f"${p:.2g}$" if p != 1 else "$1.0$"


def gap(d, ci, digits=1):
    return f"${d:+.{digits}f}$ [${ci[0]:.{digits}f}$, ${ci[1]:.{digits}f}$]"


def hypotheses(data):
    labels = (
        r"VLA-P vs.\ VLA-0 ($T_1$)",
        r"VLA-PL vs.\ VLA-S ($T_1$, $T_2$)",
        r"VLA-PL vs.\ best original\tn{a} ($T_2$)",
        r"VP-marks vs.\ baseline ($T_1^{\text{h}}$, $T_2$, $T_3$)",
        r"VP-marks vs.\ baseline ($T_5$)",
        r"VLA-PLT vs.\ VLA-PL ($T_1$, $T_2$)",
    )
    for i, label in enumerate(labels, 1):
        x = data["marriage_study"]["planned_tests"][f"H{i}"]
        yield row(
            f"$H_{i}$",
            label,
            gap(x.get("diff_pp", x.get("min_diff_pp")), x["ci"]),
            probability(x["p"]),
            r"\pass" if x["win"] else r"\fail",
        )
    yield MID
    for code, label in (
        ("I1_vlapl_drop", r"VLA-PL trained vs.\ new pairs"),
        ("I2_vlapl_vs_vla0_drop", r"Gap in VLA-PL vs.\ VLA-0"),
        ("I3_vp_planner_vs_vlapl_new", r"Planner vs.\ VLA-PL (new pairs)"),
    ):
        x = data["instruction_study"]["planned_tests"][code]
        yield row(
            f"$I_{code[1]}$", label, gap(x["diff_pp"], x["ci"]), probability(x["p"]), r"\pass" if x["shown"] else r"\ns"
        )
    yield MID
    tests = data["pending_gap1"]["tests"]
    for code, label in (
        ("U1_married_vs_vlmplan_degraded", r"Unified vs.\ planner ($T_1^{\text{h,m}}$)"),
        ("U2_married_vs_vlapl_T5", r"Unified vs.\ VLA-PL ($T_5$)"),
        ("U3_married_vs_vlapl_degraded_plus_T5", r"Unified vs.\ VLA-PL ($T_1^{\text{h,m}}$, $T_5$)\tn{b}"),
    ):
        x = tests[code]
        yield row(
            f"$U_{code[1]}$",
            label,
            gap(x["diff_pp"], x["ci_pp"]),
            probability(x["p_value"]),
            r"\pass" if x["significant"] else r"\ns",
        )
    u4 = tests["U4_married_vs_vlapl_energy"]
    for k, label in (("clean", r"Energy saved vs.\ VLA-PL\tn{c}, clean"), ("harsh", r"\quad the same, harsh depth")):
        x = u4[k]
        yield row(
            "$U_4$" if k == "clean" else "",
            label,
            gap(-x["diff_kj"], [-v for v in x["ci_kj"][::-1]], 2),
            probability(x["p_value"]),
            r"\pass" if u4["significant"] else r"\ns",
        )
    yield MID
    yield r"$M_{1\text{--}3}$ & mimic-P hypotheses & \multicolumn{2}{c}{\textcolor{mutedc}{no test\tn{d}}} & --- \\"


def distillation(data):
    table = data["marriage_study"]["table"]
    cols = ("T1", "synonyms", "attributes", "order", "reasoning", "T2")
    methods = {
        "VLA-0": "VLA-0 (released VP-VLA)",
        "VLA-0_subtask": "VLA-0 with subtask text",
        "VLA-S": "VLA-S (own rollouts, control)",
        "small_policy": "Small policy (VLA-P's data)",
        "VLA-P": "VLA-P (planner demonstrations)",
        "VLA-PL": r"\rowcolor{ourrow} VLA-PL (+ four rewordings)",
        "VLA-PLT": "VLA-PLT (chosen layouts)",
        "VLA-PLTD": "VLA-PLTD (+ DAgger)",
    }
    for code, label in methods.items():
        if code == "VLA-P":
            yield MID
        yield row(
            label,
            *(pct(table[code].get(c), table[code].get(c) == max(table[m].get(c, -1) for m in methods)) for c in cols),
        )
    yield MID
    for code, label in (("planner_rule_clean", "rule"), ("planner_vp_clean", "VP marks")):
        yield row("Planner, " + label, *(pct(table[code][c]) for c in cols))
    vlm = data["vlmplan_clean_t1_t5"]
    yield row("Planner, VLM plan", *(pct(vlm[c if c in ("T1", "T2") else "T2_" + c]) for c in cols))


def choice(data):
    rates = data["instruction_study"]["rates"]
    cols = ("spoon_towel", "carrot_plate", "spoon_plate", "carrot_towel")
    for code, label in (("VLA-0", "VLA-0"), ("VLA-PL", r"\rowcolor{ourrow} VLA-PL"), ("planner_rule", r"Planner\tn{a}")):
        yield row(label, *(pct(rates[code][k]) for k in (*cols, "trained", "new", "following_score")))
    m = data["pending_gap2"]["runs"]["g2_mimic0_choice"]
    yield row(
        "mimic-0",
        *(pct(m["per_task"][k]) for k in cols),
        pct(m["trained_pct"]),
        pct(m["unseen_pct"]),
        pct(m["following_score"]),
    )


def routing(data):
    harsh, miss, camera, hard, vlm = (
        data[k] for k in ("vlm_plan_study", "missing_depth", "camera_noise", "harder_system", "vlm_router")
    )
    for label, source, controller, asm, other, note in (
        (r"\lay{15}, harsh depth", harsh, "vlmplan", "vlm_asm", harsh["rows"]["retrieval_router_k25"]["all"], "a"),
        (
            r"\lay{15}, missing target depth",
            miss,
            "vlmplan",
            "depth_aware_asm",
            miss["overall"]["per_task_choice"]["all"],
            "b",
        ),
        (r"\lay{12}, camera + depth noise\tn{r}", camera, "planner_only", "asm", camera["rule_c"], "c"),
        (r"\lay{13}, harder + reworded, harsh", hard, "vlmplan", "asm", hard["secondary"]["rule_a"], "d"),
        (r"\lay{14}, harsh depth\tn{r}", vlm, "planner_rule", "asm", vlm["vlm_router_rates"], "e"),
    ):
        info = source.get("rows", source.get("overall", source))
        vals = [info[k]["all"] if isinstance(info[k], dict) else info[k] for k in (controller, "vla0", asm, "oracle")]
        best = max(*vals[:3], other)
        yield row(
            label,
            source["episodes"],
            *(pct(v, v == best) for v in vals[:3]),
            pct(other, other == best) + rf"\tn{{{note}}}",
            pct(vals[-1]),
        )


def systems(data):
    old = data["marriage_study"]["systems"]
    modern = data["pending_gap1"]["cells"]
    cols = ("T1_clean", "T1_harsh", "T1_miss", "T2", "T3_clean", "T3_harsh", "T5_clean")
    values = {}
    for key in ("old_asm", "old_oracle", "married_asm", "married_oracle"):
        values[key] = [old.get(c if c != "T2" else "T2_clean", {}).get(key) for c in cols]
    for key in ("vlmplan_pct", "vlapl_pct", "married_asm_pct", "planner_share_pct", "oracle_pct"):
        values[key] = [modern[c][key] for c in cols]
    eligible = ("old_asm", "married_asm", "vlmplan_pct", "vlapl_pct", "married_asm_pct")
    for k, label in zip(
        values,
        (
            "Baseline system",
            r"\quad its oracle",
            "VP-marks system",
            r"\quad its oracle",
            "VLM-plan planner alone",
            "VLA-PL alone",
            r"\rowcolor{ourrow} Unified system",
            r"\quad share sent to planner",
            r"\quad its oracle",
        ),
        strict=True,
    ):
        if k == "vlmplan_pct":
            yield MID
        cells = []
        for i, value in enumerate(values[k]):
            best = max(values[j][i] for j in eligible if values[j][i] is not None)
            note = r"\tn{a}" if k == "married_asm_pct" and cols[i] == "T1_harsh" else ""
            cells.append(pct(value, k in eligible and value == best) + note)
        yield row(label, *cells)


def energy(data):
    old = data["energy_study"]
    low, high = min(old["idle_watts"].values()), max(old["idle_watts"].values())
    yield (
        r"\rowcolor{rowtint} \multicolumn{6}{@{}l}{\emph{Rule planner + VLA-0 (\lay{15}, idle power $%s$--$%s$\,W)}} \\"
        % (low, high)
    )
    for depth, system in (("clean", "vla0"), ("clean", "planner"), ("clean", "asm"), ("harsh", "asm")):
        name = {
            "vla0": "VLA-0 alone",
            "planner": "Planner alone (clean)",
            "asm": f"ASM ({depth}, {old['asm_episodes_to_vla'][depth]})",
        }[system]
        x = old[depth][system]
        yield row(
            name,
            pct(x["success"]) + r"\%",
            f"{x['ctrl_kj']:.2f}",
            f"{x['kj_per_success']:.2f}",
            "---" if system == "vla0" else pct(x["saving_vs_vla_pct"]) + r"\%",
            pct(x["seconds"]) + r"\,s",
        )
    yield MID
    modern = data["pending_gap1"]["energy"]
    yield (
        r"\rowcolor{rowtint} \multicolumn{6}{@{}l}{\emph{VLM-plan planner and VLA-PL (\lay{16}, idle power $%s$\,W)}} \\"
        % modern["idle_watts"]
    )
    means = json.loads((PAPER / "data/energy.json").read_text())["original"]["mean_kj"]
    for run in ("vlapl_t1_clean", "vlmplan_t1_clean", "married_t1_clean", "married_t1_harsh"):
        x = modern["g1_energy_" + run]
        if run.startswith("married"):
            count = round(x["episodes"] * (1 - x["planner_share_pct"] / 100))
            name = f"Unified ({run.split('_')[-1]}, {count})"
        else:
            name = r"VLA-PL alone\tn{a}" if run == "vlapl_t1_clean" else "Planner alone (clean)"
        per = means[run] * x["episodes"] / round(x["episodes"] * x["success_pct"] / 100)
        saving = "---" if run == "vlapl_t1_clean" else pct(100 * (1 - means[run] / means["vlapl_t1_clean"])) + r"\%"
        yield row(
            (r"\rowcolor{ourrow} " if run == "married_t1_clean" else "") + name,
            pct(x["success_pct"]) + r"\%",
            f"{x['controller_gpu_kj']:.2f}",
            f"{per:.2f}",
            saving,
            pct(x["mean_seconds"]) + r"\,s",
        )


def exploratory(data):
    for key, label, note in (
        ("monodepth_vs_vlmplan_T1_miss", "Depth filling ($T_1$ miss.)", "a"),
        ("monodepth_vs_unified_asm_T1_miss", r"\quad vs.\ unified system", "b"),
        ("escalate_vs_closed_loop_unified_T1_harsh", "Escalation ($T_1$ harsh)", "c"),
        ("escalate_vs_unified_asm_T3_harsh", "Escalation ($T_3$ harsh)", "b"),
        ("rich_asm_vs_unified_asm_T1_harsh", "More features ($T_1$ harsh)", "b"),
        ("unified_asm_vs_vlmplan_T5_harsh", "Frame-0 ASM ($T_5$ harsh)", "a"),
        ("per_subtask_harsh_vs_vlmplan_T5", "Per-subtask ($T_5$ harsh)", "a"),
        ("unified_asm_vs_vlmplan_T5_miss", "Frame-0 ASM ($T_5$ miss.)", "a"),
        ("per_subtask_miss_vs_vlmplan_T5", "Per-subtask ($T_5$ miss.)", "a"),
    ):
        if key == "unified_asm_vs_vlmplan_T5_harsh":
            yield MID
        x = data["final_tests"]["tests"][key]
        yield row(
            label,
            x["episodes"],
            pct(x["new_pct"]),
            pct(x["base_pct"]) + rf"\tn{{{note}}}",
            gap(x["diff_pp"], x["ci_pp"]),
            probability(x["p_value"]),
        )


def conditional(data):
    diagnostics = json.loads((PAPER / "data/routing/diagnostics.json").read_text())
    for condition in ("T1_clean", "T1_harsh", "T1_miss", "T5_harsh", "T5_miss"):
        d = diagnostics[condition]
        task, depth = condition.split("_")
        if condition == "T5_harsh":
            yield MID
        label = (
            (r"\rowcolor{rowtint} " if task == "T5" else "")
            + f"$T_{task[1]}$ "
            + ("missing" if depth == "miss" else depth)
        )
        yield row(
            label,
            d["score_selected_policy"],
            *(pct(d[f"{a}_{m}_pct"]) for a in ("planner", "policy") for m in ("estimate", "success")),
            f"${d['within_task_pp']:+.1f}$",
        )


def threshold(_data):
    archive = json.loads((PAPER.parent / "experiments/transfer/diagnostics/depth_historical.json").read_text())
    for task in ("t1", "t5"):
        if task == "t5":
            yield MID
        for condition, label in (("clean", "clean"), ("harsh", "harsh"), ("miss", "missing")):
            d = archive[task][condition]
            yield row(
                f"$T_{task[1]}$ {label}",
                d["n"],
                d["planner_ok"],
                d["rgb_ok"],
                d["simple_ok"],
                d["learned_ok"],
                d["actions_differ"],
            )


def coverage(_data):
    sources = json.loads((PAPER / "data/demonstrations.json").read_text())
    pairs = (
        ("PutCarrotOnPlateInScene-v0", "Carrot"),
        ("PutSpoonOnTableClothInScene-v0", "Spoon"),
        ("PutEggplantInBasketScene-v0", "Eggplant"),
        ("StackGreenCubeOnYellowCubeBakedTexInScene-v0", "Cubes"),
        ("ClutteredCarrotOnPlate-v0", "Cluttered carrot"),
        ("ClutteredSpoonOnTowel-v0", "Cluttered spoon"),
        ("CarrotOnNearPlate-v0", "Near plate"),
        ("CarrotOnFarPlate-v0", "Far plate"),
        ("TwoStepSpoonAndCarrot-v0", "Two moves"),
        ("all", "Total"),
    )
    for name, label in pairs:
        if name == "all":
            yield MID
        d = sources["all"] if name == "all" else sources["tasks"][name]
        yield row(
            label,
            *(
                f"{d[source][metric]:,}".replace(",", "{,}")
                for metric in ("demonstrations", "frames_with_rewordings")
                for source in ("planner", "self")
            ),
            d["matched"],
        )


def camera(_data):
    measurements = json.loads((PAPER.parent / "experiments/depth_audit/results/summary.json").read_text())["groups"]
    for key, label in (("d415_real-test", "D415 test"), ("d435_real-test", "D435 test"), ("d435_real-val", "D435 val.")):
        d = measurements[key]["foreground"]
        bounds = []
        for tolerance in (10, 20, 30, 50):
            a, b = d[f"unsupported_{tolerance}mm"]
            bounds.append(f"{a}--{b}" if a != b else str(a))
        yield row(label, d["n"], d["accepted"], *bounds)


def guards(_data):
    study = json.loads((PAPER / "data/transfer/summary.json").read_text())
    for label, name, other in (
        (r"$T_5$ noisy vs.\ A", "t5_harsh", "A"),
        (r"$T_1$ noisy vs.\ F", "t1_harsh", "F"),
        (r"$T_2$ noisy vs.\ L", "t2_harsh", "L"),
        (r"$T_5$ missing vs.\ plan", "t5_miss", "planner"),
    ):
        counts = study["cells"][name]["successes"]
        test = study["primary"][f"{name}_G_vs_{other}"]
        yield row(label, counts["G"], counts[other], gap(test["diff_pp"], test["ci_pp"]), probability(test["holm_p"]))


def transfer(_data):
    study = json.loads((PAPER / "data/transfer/summary.json").read_text())
    for number in (1, 2, 5):
        if number > 1:
            yield MID
        for level, name in (("clean", "clean"), ("harsh", "noisy"), ("miss", "missing")):
            key = f"t{number}_{level}"
            if level == "miss" and number != 5:
                continue
            cell = study["cells"][key]
            yield row(
                rf"$T_{number}$, {name}",
                cell["n"],
                *(cell["successes"][k] for k in ("planner", "policy", "A", "F", "L", "G", "union")),
            )


def partial(_data):
    folder = PAPER.parent / "experiments/transfer/diagnostics/partial"
    report = json.loads((folder / "summary.json").read_text())
    for level in ("80", "50"):
        if level == "50":
            yield MID
        item = report[level]
        for pattern, label in (("scatter", "Scatter"), ("side", "Side")):
            before, after = (item["cells"][pattern + "_" + m] for m in ("raw", "plane"))
            change = item["correction_" + pattern]
            yield row(
                level + r"\% " + label,
                before["success"],
                after["success"],
                change["positive"],
                change["negative"],
                gap(change["diff_pp"], change["ci_pp"]),
            )


def views(_data):
    f = PAPER.parent / "experiments/transfer/diagnostics/second_view/summary.json"
    s = json.loads(f.read_text())
    yield row("First view", 0, 0, s["no_look"], "---", "---")
    yield row("Plane repair", 0, 0, s["plane_targeted"], "---", "---")
    for k, label in (("second", "Clear"), ("shared", "Shared")):
        yield MID
        for mode, which in (("all", "all"), ("targeted", "selected")):
            z = s[k][mode]
            yield row(f"{label}, {which}", z["reserved"], z["acquired"], z["success"], z["rescues"], z["losses"])


def transplanted(_data):
    stress = json.loads((PAPER.parent / "experiments/depth_audit/stress/summary.json").read_text())
    for mode, title in (("gaps", "Gaps"), ("signed", "Gaps and error")):
        obs = stress["observations"]
        scores = stress[mode]["successes"]
        yield row(
            title,
            *(pct(obs[mode + "_" + k]["median_error_mm"]) for k in ("raw", "plane")),
            *(scores[k] for k in ("rgb", "raw", "plane", "guard")),
            stress[mode]["sensitivity"]["fixed_choices_raw_plan"],
            scores["repaired"],
        )


def budget(_data):
    calibration = json.loads((PAPER / "data/transfer/calibration.json").read_text())
    costs = calibration["results"]["harsh"]["budgets"]
    for k in sorted(costs, key=int):
        record = costs[k]
        values = record["subset_sensitivity"]
        if int(k) == calibration["reference_budget"]:
            yield r"\rowcolor{ourrow}"
        yield row(
            k,
            record["successes"],
            record["rescues"],
            record["losses"],
            pct(values["mean_successes"]),
            "--".join(map(str, values["central_95_counts"])),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((PAPER / "data/verified_results.json").read_text())
    tables = (
        hypotheses,
        distillation,
        choice,
        routing,
        systems,
        energy,
        exploratory,
        conditional,
        threshold,
        camera,
        coverage,
        budget,
        guards,
        transfer,
        partial,
        views,
        transplanted,
    )
    for table in tables:
        path = PAPER / "tables" / (table.__name__ + ".tex")
        text = "\n".join(table(data)) + "\n"
        if args.check:
            if path.read_text() != text:
                raise SystemExit(f"Stale table {path.name}. Run python paper/scripts/make_tables.py")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
    print(f"{'Verified' if args.check else 'Wrote'} {len(tables)} tables.")


if __name__ == "__main__":
    main()
