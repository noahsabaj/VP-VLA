# How new runs differ from the recorded studies

Commit `97007ad` is the last one with the old behavior. The code after it fixes defects that affected recorded runs, and there is no switch that restores them. To repeat a recorded run, use the commit in its `run.json`. The [YiLab workflow](yilab.md#start-a-run-from-any-pushed-branch) explains how to pin one.

Archived results, their tables and the published numbers are unchanged, and `scripts/evidence.py --verify` still reproduces them from their pinned commits. Do not pool new runs with recorded ones, and do not resume a recorded run with the new code. A resume with changed source is refused.

## Removed

`97007ad` still has what the code after it no longer has. The [index of studies](../evidence/INDEX.toml) names the commit of each study. `175e6c0` has the final live-imitation and Ark code, with the defects of the audit fixed.

- Study code, live imitation and Ark memory, the DAgger takeover, the planner with VP-VLA marks, the confidence probe of the policy, energy weights in the selector, mimic-video with visual prompts and `vpvla import-legacy`. The published VP-marks and takeover results are older than the v2 refactor and were made with `2cfc3a9f47e6`.
- A handover to the policy in a run that chooses once per episode. Per-move routing keeps it. All recorded per-move runs had `escalate_on_failure=true` and a margin of 0.25, so both are now a fixed part of `MoveSelector`.
- Settings that had the same value in every recorded v2 run. Their values are now constants, so old `run.json` configurations no longer load. A recorded run resumes only at its own commit.
  - `seedN` layouts, which drew 48 layouts once for the whole run. `iidN` draws one for each episode.
  - `--mps` and `--no-mps`. MPS is on in every run with VP-VLA and off in all others, as it was without the option.
  - `--action-instruction`. VP-VLA always gets the instruction that it was started with, and never that of a VLM subtask.
  - `--vlm-seed-offset`. The random numbers of a VLM request depend only on its content.
  - `noise.rgb="same"`. Name the level of the camera noise itself.
  - Options of the model servers that the launcher always or never passed: `--attn`, `--use_bf16`, `--compile`, `--tf32`, `--seed-per-query`, `--seed-offset`, `--batch-wait-ms`, `--device`, `--cache-size`, `--model-path`, `--model-id`, `--video-model`, `--img-horizon`, `--lowdim-horizon`, `--stop-step`, `--host`, `--no-shm` and `--idle-timeout`.
- `vpvla serve`, `vpvla gpu-guard`, TCP ports and the `--port` of each server. A server listens only on the Unix socket that `--socket` names. `python -m vpvla.gpu_guard 1` shows what the guard would block for GPU 1, and with a command after the number it runs that command.
- A second SAM server. The planner and VP-VLA share one.
- One option for each setting of `vpvla eval`, YAML and TOML files, and `policy_extra_args` and `sam_extra_args`. See [run files](#run-files).
- Record fields that were constant in every recorded run: `rejected` in `vlm_plan_sam`, and `visual_prompts` and `sam_queries` of mimic-video.

## Planner and controllers

| Topic | Recorded runs | New runs |
| --- | --- | --- |
| Points from the VLM plan | The first look and the placement after the lift used them. All other searches took the mask with the highest score. | Retries and later steps use them too. An object may have moved since the plan, so after the first look its point only chooses between similar objects and never lowers the SAM threshold. Plain rule plans have no points and do not change. |
| Missed grasp with a choice before every move | An empty close followed by a reopening counted as a finished move. | A grasp counts only from finger readings taken after an executed close. The policy keeps its move until a real release or 55 steps. The archived per-move T5 runs used the old rule and must not be rescored. |
| `"null"` and `"none"` from the VLM | They went to SAM as object names. | They count as absent. How often this happened to the policy was not recorded. A VLM plan with such an object or target is not feasible, like one without a name. None of the 24,668 moves in the recorded episodes that were checked has one. |
| Instruction of an episode | Read again at every step. A change would have restarted the policy in the middle of the episode. | Fixed when the simulator resets. No scene ever changed it. |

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

### Older exports

A LeRobot dataset that was exported before 2026-12-23 is refused, because `meta/modality.json` has no `absolute` flags and its padding repeated the last motion. A file with all flags set to `true`, which this page once recommended, asks for the same padding and is refused too. The archived datasets themselves stay as they are. Choose one:

1. **New padding, new export:** export the demonstrations again with `vpvla demos export-lerobot`.
2. **New padding, same files:** in the `action` section of `meta/modality.json`, set `"absolute": false` for `x`, `y`, `z`, `roll`, `pitch` and `yaw`, and `"absolute": true` for `gripper`. All other files of a plain export are the same as in a new one. An export with `--reword` keeps its old prompts, in which five single-goal phrases with "and" are split in the middle. Edit a copy if the original belongs to a recorded study.
3. **Old padding:** fine-tune with commit `97007ad`, which also has the rest of the old training procedure.

### Checks and files

- `vpvla eval` and `vpvla finetune` refuse a VP-VLA checkpoint whose `config.yaml` disagrees with `vpvla/policy_io.py`: `feed_both_images: false`, `point` marks, a `past_action_window_size` other than 0, views other than 224 x 224 or actions without exactly seven values. Such a policy was trained as asked and then served with other inputs. Both published checkpoints pass.
- `config.yaml` and `dataset_statistics.json` must be in the folder above `checkpoints/`. The policy client also looked beside the weights, where the policy server never did.
- `dataset_statistics.json` needs the entry `oxe_bridge` and its `mask`. Without them the policy client guessed.
- A dataset with an incomplete or unreadable `meta/stats_gr00t.json` is an error. The loader replaced the file with statistics of its own.
- The loader writes nothing into a dataset folder. Step lists, and statistics for a dataset without any, are in the [store](architecture.md#core-design-principles). It ignores a `meta/steps_data_index.pkl` of an earlier version, so older commits can share the folder.
- `datasets.vla_data.include_state` has no effect. It added a field that no model read.
- T5 embeddings are in the store, one entry for each text, encoder and device. `demos export-mimic --embeddings` is gone and `--checkpoints` is required.
- The mimic-video server and `demos export-mimic` set `COSMOS_PREDICT2_ARGS` from their `--checkpoints`. A value in the environment used to win.
- An interrupted export leaves no folder with the name of the export.

Fine-tuning stops with an error where it used to continue. This covers missing videos or prompts, missing checkpoint modules, unknown names in `freeze_modules` or `learning_rate`, `is_resume=true` and gradient accumulation other than 1.

Every `vpvla finetune` launch now runs the [training contract](architecture.md#the-training-contract) before it trains, and the trainer refuses to start without it. The training steps themselves do not change.

## Run files

`vpvla eval RUN.json` with `--set PATH=VALUE` replaces the options and the old configuration files. A [run file](../README.md#2-run-evaluations) holds only settings that its controller reads. All 95 distinct configurations of recorded runs on the Mac were converted, and every process then gets the same models and options as before. The exceptions are two runs with a handover inside a whole-episode choice, which is gone.

| Topic | Before | Now |
| --- | --- | --- |
| Settings | `--name x --controller vla --action-stride 2`, or `--config FILE` in YAML, TOML or JSON. | `RUN.json --set controller.action_stride=2`. JSON only. |
| GPU, resume, range of episodes | Settings of the configuration file or options. | Only options of one launch: `--gpu` (0 without it), `--resume` and `--episode-range`. |
| Checkpoint of VP-VLA | `CKPT` or `default_ckpt` chose one for every run without its own. | A run file always names it, and `vpvla finetune` needs `--ckpt`. `CKPT` is not read. |
| Start of VP-VLA from the plan of the first look | On unless `handoff_first_look` was false, also where it had no effect. | Only with `share_first_look: true`. |
| Number of `iid` layouts | 100 without `--episodes`. | Always stated. For a part of the fixed layouts use `--episode-range`. |
| `action_stride` | A stride longer than the chunk quietly meant the whole chunk. | Refused before anything starts. |
| Missing models | The SAM and depth servers downloaded them. | An error with the command that fetches them. The servers run with `HF_HUB_OFFLINE=1`. |
| Hugging Face cache | `HF_HUB_CACHE` or `HF_HOME`. | `HF_HOME` or `hf_home`. |
| Machine file | JSON, YAML or TOML. | JSON, with a list of numbers for `off_limits_gpus`. `SAM3_PYTHON` and `sam3_python` are gone, use `VLM_PYTHON`. |
| Resume | Refused other paths of the same model files. | Compares the bytes, so files and checkouts may move. |

`run.json` holds the resolved run file under `spec`, the revision and SHA-256 of every model file under `inputs`, also of hub models and of the base model of VP-VLA, and `schema: 3`. Older ones are not read:

- `vpvla summarize` works for older runs. It prints the name of the folder and `unknown` for the controller.
- `vpvla compare` works for older runs with `--exploratory`, which claims no significance. For a significance test of two older runs use their commit.
- `vpvla selector train`, `vpvla selector eval` and `--resume` refuse them.

## Processes

| Topic | Before | Now |
| --- | --- | --- |
| The launcher is killed | After SIGKILL its servers and its MPS daemon kept running, two of the servers for 30 minutes and the others without a limit. | Nothing survives, and a resume can start when the last worker has ended. |
| SIGTERM and SIGHUP | The launcher stopped its children and exited with 128 plus the signal number. | The signal ends the launcher itself, and its children follow. A shell sees the same status. |
| A server is lost during a run | The workers failed, and the error named them. | The run stops at once, and the error names the server and its log. |
| `run.json` of a run | Written before the servers started, so a launch that failed to load a model needed `--resume`. | Written when all servers are ready. The same command works again. Each `logs/attempt_NNN` has the `run.json` of its launch. |
| Loading | 15 minutes for each server, one after the other. | 30 minutes for all together. |
| Logs | `vp_sam31.log` or `planner_sam31.log`, and `vp_vlm.log` or `planner_vlm.log`. Both stages of a fine-tune shared `train.log`. | `sam.log` and `vlm.log`. The training contract has its own `contract.log`. |

## Records and timing

- `episodes.jsonl` has record format 3 (`schema_version`). `controller.sessions` has one entry for each planner move and each part that a policy drove, with `driver`, `move`, `first_step` and `steps`.
  - Plans, features, SAM results (`sam`, before `vlm_plan_sam`), errors, retries and `transit_contact` are in the planner session that they belong to. `placed` in each session replaces `steps_done`. All planner runs have both now, not only those with a VLM plan.
  - `routes` has one entry for each choice of a selector, with its `handover` and its `end`. It replaces `selector`, `subtask_decisions`, `escalated`, `escalation_events` and `policy_segments`. Steps are counted from 0.
  - `first_look` holds the seconds and model calls of the first look. `depth_faults`, next to `controller`, holds what the simulated camera lost.
  - Settings that every record repeated are only in `run.json`: `planner`, `sam_model`, `depth_noise`, `missing_depth`, `action_stride`, `sam_refresh_every` and `action_aggregation`. `command_changes`, `closed_queries` and `later_open` are gone.
- `ee_path_length` is the planner's path in one session. The old `ee_path_length_planner` joined all moves of an episode, so it also counted the way from one move to the next, even when the policy drove it.
- `model_calls.vla` of mimic-video counts action chunks, for example 20 where it was 81. The client asks the server once for each chunk and no longer at every step. The executed actions do not change.
- An `execute` that is longer than the chunk of mimic-video stops the run with an error that says so.
- mimic-video chunks of several workers are no longer batched. The server had switched that off on GPUs below 60 GB, such as the one of the lab.
- `run.json` names the detector `sam` and no longer `vp_sam` and `planner_sam`.
- `model_calls` excludes requests made after the last step. New mimic-video episodes therefore show one `vla` call fewer.
- SAM encodes the text of a prompt once and no longer batches requests across workers. Masks should not change, but this was not checked on a GPU. Simulator workers started outside `scripts/gpu0.sh` get the same thread limits as those inside it. Do not mix timing or energy from before and after these changes.
- An episode whose video cannot be written gets no record, and `--resume` runs it again.
- GPU numbers always mean the `nvidia-smi` index.

## Stricter checks

- `vpvla compare --unit index` stops when tasks have different episode counts, unless `--allow-partial` is given.
- `vpvla compare` and `compare_runs` reject two runs unless both record the same source digest, simulator and package versions from unmodified checkouts. Model files may differ only when a setting such as `controller.ckpt` names other ones, and instructions only when `instructions` is the only change to the experiment. Runs without provenance are rejected too. `--exploratory` compares such runs anyway. The result then gives the reasons instead of a significance. Runs on different layouts are never paired.
- `vpvla eval` rejects unknown keys in the machine file and in run files, and every setting that the run would not read, such as an action stride without VP-VLA or depth noise for a policy that sees only RGB.
