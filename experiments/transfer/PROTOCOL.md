# Does a learned fallback transfer when the sensor and task both change?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show transfer` prints.

## Scope and chronology

This is a new prospective simulation study, designed on December 20, 2026 after looking at the earlier results. The first commit of this file fixes the analysis before any new layout is run. It is not an amendment to the November study or an independent replication. The authors' original hypotheses, code history and unsuccessful experiments remain in the record.

Development used the old fixed layouts and iid11, iid16, iid17, iid18 and iid19. In particular, on iid18 with harsh depth the first-frame selector rescued 37 episodes and lost 111 relative to the planner. With missing depth the counts were 42 and 1. A simple pregrasp and target-depth check looked competitive on iid18. These are **development** results. The fast settings sweep on iid16 is separate and will not choose parameters here.

## Prediction

A low planner score alone is poor evidence that a policy trained on other tasks can help. When target depth is absent, however, the planner has a concrete reason to defer. A policy can also recognize a rephrased request for a familiar move. We predict an advantage from distinguishing those cases before motion.

## Fixed routing decisions

Use the previously fit task-free two-model selector (the file called `asm_unified_t5.json`, trained on iid11 and fixed harder layouts, no task intercepts), VLM-plan and VLA-PL at step 20,000. This study evaluates **one** selector for all suites. Decisions use the instruction, VLM move list, first detections and pregrasp attempt. No test task identifier, noise label, simulator segmentation, success outcome or later plan is a routing input.

* **A** is the original task-free selector. It sends infeasible language plans to the policy and otherwise chooses the higher predicted success probability, with ties to the planner.
* **F** chooses the planner only for a feasible language plan, a successful first pregrasp plan and a valid-depth fraction of at least 0.30 in the first target mask. Missing features fail that check. The cutoff comes from the existing depth-completion protocol.
* **L** uses A for an exact normalized instruction from VLA-PL's 280 training wordings and F otherwise. Normalize lower case and punctuation and collapse whitespace.
* **G** also allows A for a single predicted move if its object and destination form a pair seen in at least half the clean training requests for some task, and each SAM query returns exactly one instance. Otherwise G behaves like L. Count pairs only from single-step plans on the clean iid11 and harder training layouts. No match from a separate step in a longer request is sufficient. Report the number of requests supported by each condition.

Record planner-only and VLA-only baselines, the union of successes, planner share, successes rescued and successes lost, and the exact decisions of all four rules. Show failures even if the new rule loses. Accuracy in paired replay assumes that the counterfactual controller is started independently, without first-look handoff. Validate in the simulator separately.

## Data and analysis

Use the existing SimplerEnv WidowX suites with independently drawn **iid27** layouts, indices 0 through 31 inclusive per task. Use the existing depth generator with seed 0, no RGB noise, the original episode lengths, planner time limit 0.75 s with screw precheck, action stride and SAM refresh interval 1. No retuning after inspecting this seed. The same physical layouts across depth conditions and a single RGB policy rollout per layout are intentional. Keep all failures. Report infrastructure errors separately and resume missing IDs only under the same runtime and model identity.

| Requests | Tasks | Primary depth | Episodes per controller |
|---|---:|---|---:|
| Standard (T1) | 4 | Harsh | 128 |
| New wordings of standard tasks (T2 synonyms) | 4 | Harsh | 128 |
| Unseen tasks (T5) | 8 | Harsh and missing target | 256 per condition |

Run these four paired tests as one family. Require the observed sign to agree with the hypothesis and apply Holm at 0.05 to the two-sided exact sign-flip probabilities. Use one unit per layout index across the four shared-layout tasks on T1 and T2 and one per (task, index) on T5, whose generator includes the task name in its seed. Give unadjusted 95% paired percentile bootstrap intervals with 10,000 draws, seed 0, clustering T1 and T2 by index and stratifying T5 by task. Report absolute percentage points. Do not pool repeated conditions as independent trials.

1. On unseen tasks under harsh depth G improves on A.
2. On standard tasks under harsh depth G improves on F.
3. On reworded standard tasks under harsh depth G improves on L.
4. On unseen tasks with missing target depth G improves on the planner alone.

Report all comparisons with both standalone controllers, a leave-one-task-out sensitivity analysis on T5, and clean-depth controls on the same layouts as descriptive checks. Gains against one comparator do not imply dominance. If the full family cannot be collected, flag the incomplete cells and make no confirmatory claims from that family.

## Separate online checks

On the first 16 layouts per task of iid27, evaluate G end-to-end on harsh T5, with no transfer of VLM prompts to the standalone policy. Compare choices and outcomes with replay, including disagreement counts. Separately, compare full instructions and atomic instructions with the same per-move routing, rich task-free selector, 0.25 escalation margin, and 55-step budget before moving to a subsequent subtask. Log each policy activation. Use all eight T5 tasks with harsh depth. The previous per-subtask study sometimes reset atomic prompts to the full instruction, so its figures are separate historical observations. The new contrast changes the language context for the policy and its tracker. It does not isolate every mechanism behind per-subtask routing.

These checks are exploratory. Keep the initial routing study distinct from model selection, training-speed comparisons, the live learner and memory experiments. The simulator, arm, eight novel tasks, training data and deployment stack are shared with development. Independent layouts establish repeatability within that setting. They do not establish generalization to other task populations or hardware.

## CPU replay

The transfer export retains a pre-motion table alongside the paired standalone outcomes. The rows of `first_look.csv` follow `paired.csv` in order and repeat the condition, task and index to guard against misalignment. Together they supply the six numerical predictor inputs and the scores. Source and destination strings are normalized and retained only for single moves. Instance counts come from the detector. The task, index and condition identify the measured pair. The predictor does not consume them.

Run `python -m experiments.transfer.score paper/data/transfer --check` after the complete export. The verifier checks the published file fingerprints, matches the two predictors and training run digests to the [historical fit](../../paper/data/routing/), reconstructs each score using its standardized coefficients, and checks support membership and routing. The full exporter also checks each decision against the actual selector implementation on the raw controller records. The public inputs allow independent analysis after detection and planning. They do not rerun perception, motion planning or closed-loop execution.
