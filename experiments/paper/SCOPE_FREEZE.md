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
- **CUT:** Claude Mythos 5.2 **agent arm** (tool-use API loop, high API cost, orthogonal to planner–VLA marriage).
- **DEFERRED / OPTIONAL:** Claude Mythos 5.2 **plan arm** on `T2`/`T3`/`T5` (frames already exported in `/data2/noah/selector_dev/frames_*`; only run as an optional 1-row frontier VLM ceiling if Dr. Zhu approves the ~\$50–\$170 API spend; not required for the core paper claim).
- **CUT:** Further ASM feature engineering, tree/boosted selectors, VLM plan-check v3, and `VLA-PLT` active-selection variants (H6 negative result is already complete and informative).
- **CUT:** Additional SimplerEnv WidowX custom scenes beyond the existing 21 tasks (`T1–T5` + `choice_scenes`).
- **HELD AS VENUE DECISION GATE (Dr. Zhu):** Second simulator (RoboCasa) or 20–40 real-arm RGB-D missing-depth trials only if targeting ICRA/CoRL/RSS main track rather than RA-L / IROS.
