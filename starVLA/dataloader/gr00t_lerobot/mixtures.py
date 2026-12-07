"""Dataset mixture registry for Bridge and planner-to-VLA distillation runs."""

DATASET_NAMED_MIXTURES = {
    "bridge": [("bridge_orig_1.0.0_lerobot", 1.0, "oxe_bridge")],
    "vla_p": [("planner_demos", 1.0, "oxe_bridge")],
    "vla_pl": [("planner_demos_reworded", 1.0, "oxe_bridge")],
    "vla_plt": [("targeted_demos_reworded", 1.0, "oxe_bridge")],
    "vla_pltd": [("targeted_corrections_reworded", 1.0, "oxe_bridge")],
    "vla_s": [("vla_successes_reworded", 1.0, "oxe_bridge")],
    "vla_p450": [("planner_demos_450", 1.0, "oxe_bridge")],
    "vla_p1125": [("planner_demos_1125", 1.0, "oxe_bridge")],
}
