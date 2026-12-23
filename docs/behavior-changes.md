# How new runs differ from the recorded studies

Commit `97007ad` is the last one with the old behavior. The code after it fixes defects that affected recorded runs, and there is no switch that restores them. To repeat a recorded run, use the commit in its `run.json`. The [YiLab workflow](yilab.md#start-a-run-from-any-pushed-branch) explains how to pin one.

Archived results, their tables and the published numbers are unchanged, and `scripts/verify_results.sh` still reproduces them. Do not pool new runs with recorded ones, and do not resume a recorded run with the new code. A resume with changed source is refused.

## Planner and controllers

| Topic | Recorded runs | New runs |
| --- | --- | --- |
| Hand orientation after a takeover | Since commit `66a99be`, the planner used the wrist tilt that the policy left. This covers live-imitation, Ark and later DAgger runs. The published DAgger corrections are older. | Pregrasp and place poses use the hand orientation of frame 0. |
| Takeover while an object is held | The planner continued the current step, so a held carrot could go to the towel. | In a multi-step task the planner switches to a later step when its object is the nearest to the gripper and within 8 cm of it. This costs one SAM search per remaining step. If neither such an object nor the object of the current step is detected, the episode ends with `held object not found`. |
| Points from the VLM plan | The first look and the placement after the lift used them. A takeover used them to find a held object and completed steps. All other searches took the mask with the highest score. | Retries, later steps and pickups after a takeover use them too. An object may have moved since the plan, so after the first look its point only chooses between similar objects and never lowers the SAM threshold. Plain rule plans have no points and do not change. The two-plate Ark plans store the chosen plate as a point, so a takeover before the pickup now keeps that plate. |
| Gripper state at a live takeover | It came from the action that the policy had just proposed, which was never sent. | It comes from the last executed command. A trigger on a first close starts a new grasp, and a trigger on a release keeps the object. |
| Missed grasp with `per_subtask_routing` | An empty close followed by a reopening counted as a finished move. | A grasp counts only from finger readings taken after an executed close. The policy keeps its move until a real release or `subtask_vla_max_steps`. The archived per-move T5 runs used the old rule and must not be rescored. |
| Escalation in a multi-step task | The policy forgot the later moves or restarted from the first. | The policy starts at the current move and keeps the later ones. The archived `ablation_escalate_t3_harsh` cell (62.5%) has two-move episodes, so a rerun may differ. |
| `"null"` and `"none"` from the VLM | They went to SAM as object names. | They count as absent. mimic-video with visual prompts then uses the place target from the instruction. How often this happened was not recorded. |

## Fine-tuning and exports

| Topic | Recorded fine-tunes and exports | New ones |
| --- | --- | --- |
| Optimizer updates | Two clipped AdamW updates per batch, first on the action loss and then on the visual-prompt loss. | One clipped update per batch on the action loss plus `trainer.loss_scale.visual_prompt` (default 0.1) times the visual-prompt loss. |
| Samples in later epochs | Every epoch repeated the samples of the first. VLA-P ran for about 2.7 epochs and never saw about 37% of its frames. VLA-PL and VLA-S stayed within one epoch. | Each epoch draws new samples. With seed 42, the first epoch is the same as before. |
| Sampling seed | Always 42. | `seed` in the training YAML, or 42 without one. |
| Visual-prompt loss | It covered padding, image tokens and the instruction. | It covers only the answer tokens. Earlier `vp_loss` and `*_vp_loss` values are not comparable. |
| Padding past the end of an episode | Action chunks repeated the last motion. | New LeRobot exports mark the six motion values as relative, so the padding is zero motion. The gripper still repeats. |
| Reworded instructions | Five single-goal phrases with "and" were split in the middle. | They stay whole, so their prompts differ from the published reworded sets. |
| Final weights | Also written to `final_model/pytorch_model.pt`. | Only in `checkpoints/steps_<max>_pytorch_model.pt`. |

Archived datasets keep the old padding, because their `meta/modality.json` has no `absolute` flags. To reproduce an archived export, remove those flags from the new file. A mixture of both kinds is rejected.

Fine-tuning stops with an error where it used to continue. This covers missing videos or prompts, missing checkpoint modules, unknown names in `freeze_modules` or `learning_rate`, `is_resume=true` and gradient accumulation other than 1.

## Live imitation and Ark memory

No tracked run was found that used the options in the first four points.

- `random_budget` routing follows a seed per episode instead of the global random state. `periodic_budget` now reaches linear targets below 0.5. Targets of 0.5 and above, such as the recorded 0.85, are unchanged.
- With `include_prev_action`, the independent half of the Ark loss receives the recorded previous action instead of zeros.
- With a supported or calibrated selector, the planner may intervene when the selector finds it eligible. Before, such a selector disabled every intervention.
- Runs with `after_lift` handback return control at most once per episode.
- A live run stops at the next request when its learner has died. It used to continue with old weights or the planner.
- New checkpoints store the replay buffer as tensors. Older checkpoints still load. The fixed action checks read only the older format, and [their page](../experiments/live_imitation/FIXED_ACTIONS.md#reproduction) shows how to convert a new `latest.pt`.

## Records and timing

- `model_calls` excludes requests made after the last step. New mimic-video episodes therefore show one `vla` call fewer, and live-imitation episodes no longer include the commit request.
- The `vla_vp_sensitivity` feature changes only the overlay image. Earlier values are not comparable.
- SAM encodes the text of a prompt once and no longer batches requests across workers. Masks should not change, but this was not checked on a GPU. Simulator workers started outside `scripts/gpu0.sh` get the same thread limits as those inside it. Do not mix timing or energy from before and after these changes.
- `--no-fast` now also turns off TF32 and compilation on the planner's servers and TF32 on the SAM server for visual prompts, and it keeps per-query VLM seeding. Before, it had no effect on planner runs, and VP-VLA runs lost the seeding and ignored `--vlm-seed-offset`. No tracked run used it.
- `--vlm-seed-offset` now also applies to planner runs with `--task-source vp`. They used to ignore it.
- An episode whose video cannot be written gets no record, and `--resume` runs it again.
- GPU numbers always mean the `nvidia-smi` index.
- `run.json` lists hub models without local files with `sha256` null.
- The pooled failure probe of the [counterfactual JEPA study](../experiments/counterfactual_jepa/README.md#archived-run) groups its folds by anchor.

## Stricter checks

- Scorers and the frozen, placement and retarget launchers reject a run whose code or simulator checkout is modified or unknown.
- `vpvla compare --unit index` stops when tasks have different episode counts, unless `--allow-partial` is given.
- `vpvla import-legacy` rejects folders that mix conditions or seeds, or that repeat an episode.
- The live and Ark runners no longer offer `--new-data-ratio`, which never had an effect. A config that sets it is rejected.
- Offline live and Ark runs reject a selector and non-default `--trigger-mode` and `--handback-mode` values, because the planner drives all their demonstrations to the end. Ark runs used to ignore all three. Live-imitation runs ignored the two modes, but a selector could hand demonstrations to the untrained policy.
- `vpvla eval` rejects options that it used to ignore, unknown keys in the machine file, and more `paper` or `seedN` episodes than there are distinct layouts.
