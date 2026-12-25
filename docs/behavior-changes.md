# Coming from commit 97007ad

`97007ad` is the last commit with the behavior and the commands of the recorded studies. This page says what is different since then and what to do about it.

- **Recorded studies stay on their commits.** Repeat, resume and score a recorded run with the commit in its `run.json`. `scripts/evidence.py --show STUDY` prints the commits and commands of a study, and the [YiLab workflow](yilab.md#start-a-run-from-any-pushed-branch) explains how to check one out. The published numbers and tables have not changed.
- **Do not pool new runs with recorded ones.** Some of the changes fix defects that affected results, and no switch brings the old behavior back.

## Commands

| At `97007ad` | Now |
| --- | --- |
| `vpvla eval --config FILE`, in YAML, TOML or JSON | `vpvla eval RUN.json`, with a file like those in [configs/](../configs/) |
| `vpvla eval --name x --controller planner --task-source vlm ...` | `vpvla eval configs/t5_plan_clean.json --set name=x` |
| `scripts/yilab.sh eval --name x ...` | `scripts/yilab.sh eval configs/t5_plan_clean.json --set name=x` |
| `vpvla finetune NAME vla_p --data-root D --vp-dir V` | `vpvla finetune configs/finetune/vla_p.json --set name=NAME --set data_root=D --set vp_dir=V` |
| `vpvla demos export-lerobot --all`, with failed episodes | Only successful ones, without `--all` |
| `vpvla demos export-mimic --embeddings E` | `vpvla demos export-mimic ROOT --out OUT --checkpoints MODELS`, in the environment of mimic-video, which has T5 |
| `vpvla demos export-mimic --limit N --visual-prompts --t5-device cuda` | These options are gone, and T5 runs on the CPU |
| `vpvla serve sam31 ...` | `python -m vpvla.services.sam31 --run ATTEMPT/run.json --socket S.sock`. When GPU 1 is off limits, put `python -m vpvla.gpu_guard 1` before it |
| `vpvla gpu-guard --check` | `python -m vpvla.gpu_guard 1`, for GPU 1 |
| `vpvla eval --vlm-plan-min-score S` | Gone. No plan is refused for a low score, as with the default 0 |
| `vpvla import-legacy` | At commit `175e6c0` only |
| `scripts/verify_results.sh`, which came shortly after `97007ad` | `python scripts/evidence.py --verify`, and the [checks of the paper](../README.md#paper) |
| `scripts/gpu0.sh` with `sweep`, `live`, `ark` and other modes of studies | At the commit of the study only |

The options of `vpvla eval` are now [settings of the run file](../README.md#2-run-evaluations):

| Option at `97007ad` | Setting now |
| --- | --- |
| `--controller`, `--policy` | The `kind` of `controller`: `Planner`, `VpVla`, `MimicVideo`, `EpisodeSelector`, `MoveSelector` or `Idle` |
| `--suite novel`, `--tasks A B` | `tasks=novel`, `tasks=A,B` |
| `--layouts iid27 --episodes 32` | `layouts.seed=27` and `layouts.episodes=32`. Without `--episodes` it was 100, now the number is always stated |
| `--layouts paper` | `layouts={"kind": "PaperLayouts"}` |
| `--ckpt`, or the variable `CKPT` | `ckpt` of the policy. A run file always names it, and `CKPT` is not read |
| `--action-stride`, `--action-aggregation`, `--sam-refresh-every` | `action_stride`, `aggregation` and `sam_refresh_every` of the policy |
| `--task-source rule`, `--task-source vlm` | `plan` of the planner |
| `--depth-noise`, `--missing-depth` | `depth_noise` and `missing_depth` of the planner |
| `--rgb-noise`, `--instruction-set`, `--episode-steps` | `rgb_noise`, `instructions`, `episode_steps` |
| `--selector FILE` | `model` of the selector |
| `--workers`, `--measure-energy` | `execution.workers`, `execution={"kind": "MeasureEnergy"}` |
| `--no-videos`, `--record-demos` | `save_videos=false`, `record_demos=true` |
| `per_subtask_routing`, `subtask_prompt` | `MoveSelector` and its `prompt` |
| `handoff_first_look`, on unless it was false | `share_first_look`, off unless it is true |

`--gpu`, `--resume`, `--episode-range`, `--machine-config` and `--dry-run` are still options. The first three were settings of the file before.

The options of `vpvla finetune` have the same names in its [run file](../README.md#4-demonstrations-and-fine-tuning), with these exceptions:

| Option at `97007ad` | Now |
| --- | --- |
| `--workers` | `loader_workers` |
| `--validation-root`, `--validation-vp-dir` | `validation.data_root` and `validation.vp_dir`, set together as one object |
| `--lr-action`, `--lr-vlm`, `--eval-interval`, `--config-yaml` | The values in the `config.yaml` of the checkpoint count. [Another one](architecture.md#fine-tuning) needs an edited copy |
| `--save-interval` | Only the last weights are saved |
| `--run-root` | The run is below `RUNS_DIR`, no longer in `playground/Checkpoints` |
| `--port` | Always 29517 |

## Machine file and environment

- The machine file is JSON. `off_limits_gpus` is a list of numbers.
- `SAM3_PYTHON` and `sam3_python` are gone. Set `VLM_PYTHON` or `vlm_python`.
- The Hugging Face cache is `HF_HOME` or `hf_home`, or else `huggingface` below `XDG_CACHE_HOME`. `HF_HUB_CACHE` is not read.
- The planner has no cache of its own. At older commits it copies the arm to `vpvla_planner/widowx_description` below `XDG_CACHE_HOME`, where MPlib makes a list of link pairs by random sampling. Keep that folder on the lab while a study at an older commit is pending, because without it the rest of the study can get another list.
- Nothing is downloaded. A model that is missing is an error with the command that fetches it.
- `COSMOS_PREDICT2_ARGS` in the environment has no effect. The mimic-video server and `vpvla demos export-mimic` set it from the folder of the models.

## Removed

`175e6c0` is the last commit with live imitation, Ark memory and the DAgger takeover, and has the defects of the December 2026 audit fixed. The published results of the takeover and of the planner with VP-VLA marks are older and were made with `2cfc3a9f47e6`.

A `MoveSelector` always hands a move to the policy after the planner failed, within a margin of 0.25, as in all recorded runs that chose before every move. An `EpisodeSelector` never does. Two recorded runs did.

These are gone too, because no recorded run after the v2 refactor used or varied them. The value that all of them had is now fixed.

- mimic-video with visual prompts, the confidence probe of the policy, and energy weights in the selector.
- `seedN` layouts, planner targets from the simulator, the subtask as the instruction of the policy, camera noise named `same`, and the seeds of noise, planner and VLM.
- Options of the model servers, TCP ports, and the switches for MPS, shared memory and compiled layers. MPS runs with VP-VLA only.
- These settings of the planner: `vlm_plan_min_score` (0), `pregrasp_height` (0.06 m), `place_height` (0.05 m), `cloud_voxel` (0.01 m), the retry sizes `retry_perturb_m` (0.015 m) and `retry_lower_z_m` (0.005 m), `depth_completion_threshold` (0.3) and `depth_model` (Depth Anything V2 Small).
- `subtask_vla_max_steps` (55), the longest move of a policy in a `MoveSelector`.

For scripts that used them, `holm` and `holm_report` of `vpvla.analysis` are gone too, and the scorers of the studies have them at their commits.

## Other results

### Planner and controllers

| Topic | At `97007ad` | Now |
| --- | --- | --- |
| Points from the VLM plan | The first look and the placement after the lift used them. All other searches took the mask with the highest score. | Retries and later steps use them too. After the first look a point only chooses between similar objects and never lowers the SAM threshold. Plain rule plans have no points and do not change. |
| Missed grasp with a choice before every move | An empty close followed by a reopening counted as a finished move. | A grasp counts only after the fingers were measured around something. The policy keeps its move until a real release or 55 steps. Do not rescore the archived per-move T5 runs with the new rule. |
| `"null"` and `"none"` from the VLM | Went to SAM as object names. | Count as absent, and a VLM plan with one is not feasible. None of the 24,668 recorded moves that were checked has one. |
| `action_stride` longer than the chunk | Meant the whole chunk. | Refused, also `execute` of mimic-video. |
| Requests of several workers | The policy and the VLM answered them together, which changed the answers. An episode depended on what the other workers asked at that moment, and two runs of the same code could differ. | Answered one at a time. An episode is the same in every run and with any number of workers. Runs of the planner with the VLM take about 10% longer, and those of VP-VLA as long as before. |
| Text prompts of SAM | Encoded for every request. | Encoded once. The masks do not change: 396 of 396 were identical on the lab's GPU. |

Do not mix timing or energy from before and after `97007ad`.

### Fine-tuning

| Topic | At `97007ad` | Now |
| --- | --- | --- |
| Updates | Two clipped AdamW updates per batch, first on the action loss and then on the visual-prompt loss. | One clipped update on the action loss plus `trainer.loss_scale.visual_prompt` (0.1) times the visual-prompt loss. |
| Samples in later epochs | Every epoch repeated the samples of the first. VLA-P ran for about 2.7 epochs and never saw about 37% of its frames. VLA-PL and VLA-S stayed within one epoch. | Each epoch draws new samples. With seed 42, the first epoch is the same as before. |
| Sampling seed | Always 42. | `seed` in the `config.yaml` of the checkpoint, or 42 without one. |
| Visual-prompt loss | Covered padding, image tokens and the instruction. | Covers only the answer. Do not compare `vp_loss` or `*_vp_loss` with earlier values. |
| Action error of the probes | `eval_vla_mse` was a vector norm divided by the number of coordinates, on another batch. | `*_action_mse` is a mean over a fixed batch. |
| Padding past the end of an episode | Repeated the last motion. | No motion. The gripper still repeats. |
| Reworded instructions | Five single-goal phrases with "and" were split in the middle. | They stay whole, so their prompts differ from the published sets. |
| `--per-task-limit N` of the export | The first N names in text order, with episode 10 before episode 2. | The first N episodes by number, in the order of the folders given, as in the published sets. |
| Base model that is not on the host | Downloaded by transformers. | An error. |
| Start | Trained at once. | First passes the [training contract](architecture.md#the-training-contract). |
| Settings in `config.yaml` | `include_state`, `reload_modules` and `is_debug` were read. | They have no effect. No model read the state, and a checkpoint is always loaded as a whole. |
| Final weights | Also in `final_model/pytorch_model.pt`. | Only in `checkpoints/steps_<max>_pytorch_model.pt`. |

Fine-tuning stops where it used to continue: for missing videos or prompts, checkpoint weights that do not fit the model, unknown names in `freeze_modules` or `learning_rate`, `is_resume=true`, gradient accumulation other than 1, and a `trainer.gradient_clipping` other than the 1.0 in `starVLA/config/deepseeds/ds_config.yaml`. DeepSpeed has always clipped to the value in that file.

## Old files

### Older exports

A LeRobot dataset from before 2026-12-23 is refused, because `meta/modality.json` has no `absolute` flags and its padding repeated the last motion. A file with all flags `true` asks for the same padding and is refused too. The archived datasets themselves stay as they are. Choose one:

1. **New padding, new export:** export the demonstrations again with `vpvla demos export-lerobot`.
2. **New padding, same files:** in the `action` section of `meta/modality.json`, set `"absolute": false` for `x`, `y`, `z`, `roll`, `pitch` and `yaw`, and `"absolute": true` for `gripper`. All other files of a plain export are the same as in a new one. An export with `--reword` keeps its five split phrases. Edit a copy if the original belongs to a recorded study. This is also the way for a public dataset without the flags, such as Bridge, if its motions are relative and its gripper is absolute.
3. **Old padding:** fine-tune with commit `97007ad`, which also has the rest of the old procedure.

An incomplete `meta/stats_gr00t.json` is an error. The loader used to replace it. It now writes nothing into a dataset folder, and ignores a `meta/steps_data_index.pkl` from older commits, which can still use the folder.

### Checkpoints of VP-VLA

- `config.yaml` and `dataset_statistics.json` must be in the folder above `checkpoints/`.
- Both launchers refuse a `config.yaml` with other inputs or outputs than [policy_io.py](../vpvla/policy_io.py): one image instead of two, `point` marks, a `past_action_window_size` other than 0, views other than 224 x 224, or actions without exactly seven values. Such a policy was trained as asked and then served with other inputs. Both published checkpoints pass.
- `dataset_statistics.json` needs the entry `oxe_bridge` and its `mask`.

### Runs

| Command | For a run from `97007ad` or earlier |
| --- | --- |
| Summaries | `vpvla summarize` works. It prints the name of the folder and `unknown` for the controller |
| Comparisons | `vpvla compare` needs `--exploratory` and then claims no significance. For a test of two old runs, use their commit |
| Selectors and resume | `vpvla selector train`, `vpvla selector eval` and `--resume` refuse it. Use its commit |

`run.json` now has the whole resolved run file under `spec`, and the place, revision and SHA-256 of the model files under `inputs`. [For mimic-video](architecture.md#a-run-on-disk) it does not have all of them. The detector is one input `sam` instead of `vp_sam` and `planner_sam`.

A script that reads `episodes.jsonl` must follow record format 3:

| Field at `97007ad` | Now |
| --- | --- |
| Plans, features, SAM results and errors in `controller` | In `controller.sessions`, one entry for each planner move and each part that a policy drove, with `driver`, `move`, `first_step` and `steps` |
| `selector`, `subtask_decisions`, `escalated`, `escalation_events`, `policy_segments` | `controller.routes`, one entry for each choice, with its `handover` and `end`. Steps count from 0 |
| `steps_done` | `placed` in each session |
| `vlm_plan_sam` | `sam` in each session |
| `ee_path_length_planner`, over all moves and the ways between them | `ee_path_length` in each session, for its own path |
| Settings that every record repeated, such as `depth_noise` and `action_stride` | Only in `run.json` |
| `rejected`, `command_changes`, `closed_queries`, `later_open` | Gone |
| `model_calls.vla` of mimic-video, one for each step | One for each action chunk, for example 20 instead of 81. The executed actions do not change |

## Running and comparing

- A resume compares the settings, the bytes of every model file, the packages and the source files, and names what differs. Files and checkouts may move.
- `vpvla compare` rejects two runs unless both record the same source, simulator and packages from unmodified checkouts. New files outside the packages do not count as a modification. Model files may differ only when a setting names other ones, and instructions only when `instructions` is the only change. With `--unit index` it stops when tasks have different numbers of episodes, unless `--allow-partial` is given.
- Nothing survives the launcher, also after SIGKILL. SIGTERM and SIGHUP end the launcher itself, and a shell sees the same status as before.
- A server that is lost stops the run at once, and the error names it. Before, the workers failed and the error named them.
- `run.json` appears when all servers are ready. A launch that fails before needs no `--resume` the next time.
- An episode whose video cannot be written gets no record, and `--resume` runs it again.
- GPU numbers always mean the index of `nvidia-smi`.
- Logs have new names: `sam.log` and `vlm.log` in `logs/attempt_NNN`, and `contract.log` beside `train.log` for a fine-tune.
