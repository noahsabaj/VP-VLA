# Paper Experiment Scope Freeze & Pre-Registered Completion Protocol

**Frozen Date:** `2026-11-22`
**Branch:** `refactor/vpvla-v2`
**Target Core Claim:** *Bidirectional Planner–VLA Marriage (`VLA-PL` + `Qwen3-VL vlmplan` + calibrated depth-aware `TwoModelASM`)* spans clean precision, sensor degradation (`harsh depth`, `missing target depth`), unseen scenes (`T5`), compositional instruction following (`choice_scenes`), and GPU compute/energy efficiency—generalizing across two distinct learned policy families (`VP-VLA` and `mimic-video`).

---

## 1. Completed Studies Preserved Directly (Pre-Registered, Zero Re-Runs Needed)

All results below are already run, scored, and stored on `yilab` under `/data2/noah/selector_dev/`:

1. **VLM-Plan ASM, 7-Level Depth Sweep, Missing Target Depth, Camera Noise, Harder-Task System, VLM-Router, and NVML GPU Energy (`Oct 24 – Nov 1`):**
   - `vlm_plan_scores.txt`, `sweep_scores.txt`, `missing_depth_scores.txt`, `camera_noise_scores.txt`, `harder_system_scores.txt`, `vlm_router_scores.txt`, `energy_scores.txt`.
2. **Marriage Study H1–H6 + Scaling + Control Ablations (`Nov 2 – Nov 12`):**
   - `marriage_scores.txt` (8 trained models, 27 evals, 57/57 pipeline steps).
3. **Instruction Study on `choice_scenes` (`Nov 13`):**
   - `instruction_scores.txt` (192 eps/controller on `iid19`, resolving `T1` shortcut red flag).
4. **Clean-Depth `Qwen3-VL vlmplan` Across T1, T2, T3, T5 (`Nov 13`):**
   - `vlmplan_iid16_none`, `vlmplan_words_*_paper_none`, `vlmplan_harder_iid17_none`, `vlmplan_novel_iid18_none`.
5. **mimic-video Parity & Training Throughput Benchmark (`Nov 14`):**
   - `mimic_eq_k1`, `mimic_eq_k2`, `mimic_paper120`, and `mimic_check/ft/test/*.json` (`3e-8 m` pose parity, 2.65× speedup via precomputed video embeddings).

---

## 2. Gap #1: Unified Married System Matrix (`Qwen3-VL vlmplan` + `VLA-PL` + Depth-Aware `TwoModelASM` + NVML Energy)

### Why Needed
Previous sections paired `Qwen3-VL vlmplan` with `VLA-0` (Oct studies) and `VP-marks planner` with `VLA-PL` (Marriage Study H4/H5). Running the remaining missing `vlmplan` cells + unified ASM training + NVML energy measurements puts the **single recommended system** across every column of Table I & Table V without switching planners or policies between sections.

### Exact Runs (Reused + New)
- **Reused runs imported from `/data2/noah/selector_dev/`:**
  -Planner (`vlmplan` clean): `vlmplan_iid11_none`, `vlmplan_iid16_none`, `vlmplan_words_{synonyms,attributes,order,reasoning}_paper_none`, `vlmplan_harder_iid17_none`, `vlmplan_novel_iid18_none`.
  -Planner (`vlmplan` degraded): `vlmplan_iid11_harsh`, `miss_iid11_none`, `vlmplan_harder_paper_harsh`.
  -Policy (`VLA-PL`): `vlapl_iid11`, `vlapl_harder_paper`, `vlapl_iid16`, `vlapl_words_{synonyms,attributes,order,reasoning}_paper`, `vlapl_harder_iid17`, `vlapl_novel_iid18`.
- **New Gap #1 evaluation configs (`experiments/paper/configs/g1_*.json`):**
  1. `g1_vlmplan_t1_harsh` — `vlmplan` on `T1` (`iid16`, `depth=harsh`, 400 eps).
  2. `g1_vlmplan_t1_miss` — `vlmplan` on `T1` (`iid16`, `missing_depth=target`, 400 eps).
  3. `g1_vlmplan_t3_harsh` — `vlmplan` on `T3` (`iid17`, `depth=harsh`, 240 eps).
  4. `g1_vlmplan_harder_paper_none` — `vlmplan` on harder fixed layouts (`paper`, clean depth, 480 eps) to train clean-depth harder-scene ASM weights alongside `vlapl_harder_paper`.
  5. `asm_unified_seen.json` — `TwoModelASM` trained on clean + harsh + missing-depth (`vlmplan_iid11_{none,harsh}`, `miss_iid11_none`, `g1_vlmplan_harder_paper_none`, `vlmplan_harder_paper_harsh` paired with `vlapl_iid11` / `vlapl_harder_paper`) with 10-fold grouped CV selecting among `{plan_ok, plan_path_ratio}`, `{+ sam3_score}`, and `{+ valid_depth_frac}`.
  6. `asm_unified_t5.json` — Task-agnostic (`--no-task-columns`) `TwoModelASM` trained on the same pairs for unseen `T5` (`novel` suite).
  7. `g1_closed_loop_married_t1_harsh` — End-to-end closed-loop `SelectorController` verification (`vlmplan` + `VLA-PL` + `asm_unified_seen.json`, 400 eps) matching offline selection.
  8. **NVML GPU Energy (`T1` `iid16[0:16]`, 64 eps, `workers=1`, `ENERGY_GPU=0`, `save_videos=false`):** `g1_energy_null_t1`, `g1_energy_vlmplan_t1_clean`, `g1_energy_vlapl_t1_clean`, `g1_energy_married_t1_clean`, `g1_energy_married_t1_harsh`, plus `idle_power.json`.

### Pre-Registered Gap #1 Hypotheses (Holm-Bonferroni at $\alpha = 0.05$, Paired Two-Sided Sign-Flip)
- **U1 (Sensor degradation):** Unified Married System beats `vlmplan` alone on `T1` harsh depth + `T1` missing target depth (unit: episode index).
- **U2 (Unseen generalization):** Unified Married System beats `VLA-PL` alone on unseen `T5` (unit: episode) and closes/eliminates clean-`T2` regression relative to Marriage H4.
- **U3 (Dual-regime dominance):** Unified Married System beats `VLA-PL` alone across combined degraded + unseen regime (`T1` harsh + `T1` miss + `T5`).
- **U4 (Energy saving):** Unified Married System uses strictly less controller GPU energy per episode (kJ, net of idle + sim step energy) than `VLA-PL` alone on both clean and harsh `T1[0:16]`.

---

## 3. Gap #2: Cross-Architecture Policy Generality (`mimic-video`, \$0 API Cost)

### Why Needed
Tests whether planner-demo distillation, compositional `choice_scenes` behavior (with vs without explicit visual prompts), and depth-aware ASM routing generalize to a non-VLM world action model (`mimic-video`, Cosmos-Predict2 2B + action decoder, arXiv:2512.15692).

### Resource & Config Constraints
- `mimic-video` uses ~35 GB VRAM and serves one episode step sequentially (`~60 s/ep`), so all `mimic` configs use `workers=1` (`K=1`).
- `g2_closed_loop_mimic_asm_t1_harsh` uses `planner.task_source="rule"` on `T1` (standard instructions where `rule` achieves 88.0% vs `vlmplan` 87.8%), avoiding a third VLM server (~9 GB) so `mimic-video` + `SAM 3.1` fits safely within 48 GB VRAM.

### Exact Runs
1. `g2_mimic0_t1` — Released Bridge `mimic-0` on `T1` (`iid16`, 400 eps, 120 steps).
2. `g2_mimic0_choice` — Released `mimic-0` on `choice_scenes` (`iid19`, 192 eps).
3. Export planner demos (`/data2/noah/marriage/data` + `/data2/noah/marriage/vp`) via `vpvla demos export-mimic`, precompute video latents/embeddings (2.65× profiled speedup), and fine-tune `mimic-P` (action decoder on 1×48 GB GPU).
4. `g2_mimicp_iid11` — `mimic-P` on `iid11` (400 eps) to train `asm_mimic_t1.json`.
5. `g2_mimicp_t1` — `mimic-P` on `T1` (`iid16`, 400 eps).
6. `g2_mimicp_choice` — `mimic-P` on `choice_scenes` (`iid19`, 192 eps) — direct ablation against visual-prompted `VLA-PL` (89.6% unseen pairings).
7. `g2_closed_loop_mimic_asm_t1_harsh` — Closed-loop `SelectorController` (`rule` planner + `mimic-P` + `asm_mimic_t1.json`) on `T1` harsh depth (400 eps).

### Pre-Registered Gap #2 Hypotheses (Holm-Bonferroni at $\alpha = 0.05$)
- **M1 (Cross-architecture distillation):** `mimic-P` beats released `mimic-0` on `T1` (`iid16`, unit: episode index).
- **M2 (Cross-architecture ASM routing):** `Planner + mimic-P + ASM` beats both `mimic-P` alone and `Planner` alone on `T1` harsh depth.
- **M3 (Visual-prompt ablation, two-sided exploratory/secondary):** Compare `mimic-P` vs `VLA-PL` trained-vs-unseen pairing drop (`choice_scenes`, `iid19`) to isolate how much compositional generalization is driven by VP-VLA's explicit visual prompts vs planner trajectories alone.

---

## 4. Explicit Scope Freeze — Cut Out of Paper Scope (Item #4)

To finish and submit cleanly without spinning into new local maxima, the following threads are **explicitly frozen/excluded** from the current manuscript:
- **CUT:** Further ASM feature engineering, tree/boosted selectors, VLM plan-check v3, and `VLA-PLT` active-selection variants (H6 negative result is already complete and informative).
- **CUT:** Additional SimplerEnv WidowX custom scenes beyond the existing 21 tasks (`T1–T5` + `choice_scenes`).
- **HELD AS VENUE DECISION GATE (Dr. Zhu):** Second simulator (RoboCasa) or 20–40 real-arm RGB-D missing-depth trials if required for target venue submission.

---

## 5. Addendum of 2026-12-04: What Changed After the Freeze

Sections 1 to 4 are the text as frozen on 2026-11-22 and are not changed. This addendum records the outcome of the pre-registered work and the deviations from it.

### Pre-Registered Work
- **Gap #1 is complete.** `g1_energy_vlapl_t1_clean` was run again alone on GPU 0 on 2026-11-25, because the first run overlapped another user's job. U1 to U4 pass Holm-Bonferroni. U4: the married system uses 5.98 kJ less per episode than `VLA-PL` alone with clean depth (p = 3.1e-5) and 0.64 kJ less with harsh depth (p = 0.039).
- **Gap #2 is not complete, and M1 to M3 have no test.** `mimic-P` did not reach a full evaluation. Its first training was halted during `g2_mimicp_iid11` (17/188 episodes, 9.0%). Its LoRA retrain did not pass the smoke gate (43.8% against 75.0% for `mimic-0` on 16 episodes). Runs 5 to 7 of Section 3 were not made.

### Deviations (Exploratory, Not Pre-Registered)
- **`mimic-0` in place of `mimic-P`.** `g2_mimic0_iid11` and `g2_closed_loop_mimic0_asm_t1_harsh` repeat the routing test of M2 with the released `mimic-0`: 66.8% closed-loop on harsh `T1`, against 47.8% for `mimic-0` alone and 51.0% for the rule planner alone.
- **Final tests of 2026-11-27 and 2026-11-28** (`/data2/noah/paper_runs_final`): monocular depth completion for the planner, 2x harsh depth, escalation on failure, per-subtask routing on `T5`, and an ASM with more depth features. The last three are ASM work of the kind that Section 4 cut.
- **Added 2026-12-05: the planner alone on `T5` with harsh and with missing depth** (`ablation_vlmplan_t5_harsh`, `ablation_vlmplan_t5_miss`, 384 episodes each): 52.1% and 50.3%. They are the base that the per-subtask runs did not have. Per-subtask routing is above them (59.4%, +7.3 pp, p = 0.0013; 59.1%, +8.9 pp, p = 0.00012). The unified ASM, offline, is below the planner alone with harsh depth (32.8%, -19.3 pp) and above it with missing depth (57.0%, +6.8 pp).
- **Updated 2026-12-06: `MissingDepth.SCENE_TARGETS` basket fix on exploratory `T5` missing depth.** `NovelCarrotInBasket-v0` had been omitted from `MissingDepth.SCENE_TARGETS` (causing 28/48 basket episodes to drop target depth despite the basket being part of the scene). Re-running those 48 episodes in `ablation_vlmplan_t5_miss` and `ablation_per_subtask_t5_miss` kept the planner alone at 50.3%, raised offline Frame-0 ASM on `T5` missing depth from 57.0% to 60.9% (+10.7 pp vs planner, p = 1.0e-11; oracle 61.2%), and raised per-subtask routing from 59.1% to 62.2% (+12.0 pp vs planner, p = 3.5e-9). Rescoring also updated Gap #1 single-run energy CIs to 10,000 index-clustered draws, added a 484-unit clustered sensitivity check alongside pre-registered `U3`, and recorded `mimic-0` choice `following_score` (37.5%) and `wrong_target_pct` (1.0%).

### Decision (Noah, 2026-12-04)
These results stay in the manuscript. They are in one subsection ("Exploratory Ablations After the Scope Freeze") and one table, each marked exploratory, and their exact paired tests have no correction for their number. With them the manuscript has 9 pages; it had 8.

### Where the Numbers Are
`paper/data/verified_results.json` (`pending_gap1`, `pending_gap2`, `final_tests`), written by `experiments/paper/score_paper.py`. The work of the `refactor/vpvla-v2` branch has been on `main` since 2026-12-04.

## 6. Reproduction notes from December 20, 2026

This addendum records differences found during the audit. The original protocol and its dated decisions above remain unchanged.

- The two fixed harder training sets each contained 352 trials (96 each for three kitchen tasks and 32 each for the two plate tasks). The November outline had anticipated 480 trials for the clean set. Together with three sets of 400 standard trials this gives 1,904 training rows. The feasibility gate excluded 59 rows. Refitting the selected features on the remaining 1,845 rows reproduced the archived parameters within numerical precision.
- U1 tests the pooled harsh and missing-depth comparison. U2's recorded test is against VLA-PL on clean T5. The clean T2 recovery is descriptive. U3 reuses the standard RGB trials. The separately reported 484-unit analysis groups both conditions and the four standard tasks by index. The energy scorer subtracts a matched stationary simulation cost per step. The [energy sensitivity table](../../paper/data/energy.json) additionally subtracts idle watts times wall time from both measured and stationary runs. Sparse utilization samples cannot exclude other work between samples.
- Historical per-subtask runs bundled several changes. An instruction mismatch could reset the active VLA to the whole request. The final policy record showed no handoff in 99 of the 163 harsh-depth policy episodes and 100 of 156 missing-depth policy episodes. This flag describes the last activation, not every step. The budget applied before advancing to another move. These outcomes cannot estimate the effect of atomic wording in isolation. The archived task-free selectors named `asm_rich_t5` and `asm_unified_t5` are identical. A distinct richer fit was selected for seen tasks.
- The [compact routing table](../../paper/data/routing/) reproduces the four original U decisions and adds comparisons to both controllers. The paired difference in switching gains and the within-task shuffle are exploratory. The [new transfer experiment](../transfer/PROTOCOL.md) uses a separate fixed family on new layouts. None of its conclusions change the November tests or reopen the failed mimic-P gate.
