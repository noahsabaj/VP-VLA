# `vpvla` v2 Architecture

This document summarizes the architectural boundaries introduced in the v2 clean-slate refactor (commit `2cfc3a9f47e6` holds the code before it).

New runs differ from the recorded studies in several ways. [Behavior changes](behavior-changes.md) lists them.

## Core Design Principles

1. **One simulator boundary (`vpvla.sim.adapter`)**
   - `SimplerAdapter` is the only module that builds or steps the simulator and reads its raw observations.
   - Three other `vpvla` modules import simulator packages, each for one purpose. `scenes/envs.py` registers the custom tasks, `sim/evaluator.py` uses the video writer of `simpler_env` when it saves an episode, and `services/mimic_video.py` loads the external policy that ships inside `simpler_env`.
   - No controller imports any of them.
   - Every controller receives a typed `Observation` (`rgb`, `CameraObservation`, `RobotState`, `instruction`, `step_info`, optional `SimTruth`) and returns a typed `StepAction`.
   - Controllers can be unit-tested on CPU with synthetic `Observation` objects without installing ManiSkill2, SAPIEN, or MPlib.

2. **Shared robot motion primitive (`vpvla.controllers.motion.MotionExecutor`)**
   - `MotionExecutor` owns MPlib planning, joint-angle sphere masking (`widowx_spheres.json`), straight-line interpolation, trajectory resampling, waypoint queues, settling, gripper holds, and `ee_delta_action` emission.
   - `PickAndPlaceController` delegates all low-level motion execution directly to `MotionExecutor`.

3. **Composable controllers & meta-controllers**
   - `PickAndPlaceController` composes `MotionExecutor` + `ObjectLocalizer` + a pluggable `TaskPlanner` (`RuleTaskPlanner`, `MultiStepRuleTaskPlanner`, `VlmTaskPlanner`, `VpMarksTaskPlanner`).
   - `VpvlaPolicyController` and `MimicPolicyController` implement the same `Controller` protocol.
   - `SelectorController(planner, policy, asm)` and `TakeoverController(policy, planner, takeover_steps)` are thin meta-controllers around the planner and any learned policy.

4. **Single task registry (`vpvla.scenes.specs`)**
   - All 21 tasks across 4 suites (`simpler`, `harder`, `novel`, `choice`) are declared once as `TaskSpec` records owning robot setup, overlay filename, default step budget, objects, goals, logged pairs, and deterministic layout generators.
   - `vpvla.scenes.envs` registers the 17 custom tasks dynamically from `CUSTOM_TASKS`.

5. **Unified RPC transport (`vpvla.services.rpc`)**
   - QwenOFT policy (`policy.py`), SAM 3.1 (`sam31.py`), Qwen3-VL (`vlm.py`), Depth Anything V2 (`depth.py`), `mimic-video` (`mimic_video.py`) and the live learner (`live_learner.py`) share `RpcServer`, `RpcClient`, and `ServiceClient` (WebSocket + msgpack-numpy with optional Unix/SHM IPC), including retry-connect and automatic `ModelMeter` round-trip timing.
   - Dynamic micro-batching applies to the policy, VLM and mimic-video servers. The other servers answer one request at a time.
   - RPC connections bypass proxies. With `--idle-timeout`, the idle watchdog stops a server only when no client is connected.
   - Visual-prompt rendering (`visual_prompts.py`) is pure and decoupled from networking.

6. **Pure-Python orchestration (`vpvla.runner`)**
   - Replaces all 6 legacy bash runners, `common.sh`, and 30+ implicit env vars with typed `EvalConfig` validation upfront, automatic free-port allocation (`allocate_ports`), private MPS lifecycle, Linux Landlock GPU isolation (`gpu_guard.py`), and automatic `--resume` by skipping `(task, episode_id)` pairs already present in `episodes.jsonl`.
   - Each launch writes its server and worker logs to a new `logs/attempt_NNN`. SIGTERM and SIGHUP stop the workers and servers of the run.

7. **Unified run storage & composable analysis (`vpvla.schema`, `vpvla.analysis`)**
   - Every run writes `<run_dir>/run.json` (manifest) and `<run_dir>/episodes.jsonl` (one structured `EpisodeRecord` per episode) plus optional flat `videos/<task>/ep_0000_success.mp4`.
   - `Run`, `compare_runs`, `holm_report`, and `offline_asm_eval` build on pure-NumPy exact statistical tests (`vpvla.analysis.stats`).
   - `import_legacy_run` converts pre-refactor `$RUNS_DIR` folders when comparing against historical runs.

8. **Unified demonstration & training pipeline (`vpvla.training`)**
   - `DemoRecorder` records RGB frames, Bridge 8D states, VP-VLA 7D action labels, measured 2-finger joint positions (`fingers`), object maps, and 3D object trajectories.
   - `discover_demos` + `filter_demos` feed both `export_lerobot` (VP-VLA LeRobot v2.0 + visual prompt `.npz` + `rewordings.py`) and `export_mimic` (mimic-video `.safetensors` + cached T5 embeddings).
   - `vpvla finetune` replaces `run_finetune_1gpu.sh` with validated 1-GPU DeepSpeed launching. It starts from a checkpoint and cannot continue a stopped run. Before it trains, it checks a few real steps against the [training contract](#the-training-contract).

9. **Run identity and resume (`vpvla.provenance`, `vpvla.environment`)**
   - `provenance.py` records the Git commit and state of this code and of the simulator, digests of their source files, digests of the model and selector files in use, and the package versions from `environment.py`.
   - A resume needs the same configuration, source digests, inputs and package versions as the first launch. A commit that changes neither runtime source nor inputs does not block it.
   - `run_lock` allows one writer per run folder. The workers hold the lock as well, so a worker that outlives a killed launcher still blocks a resume.
   - Scorers call `require_clean`, which rejects a run whose code or simulator checkout was modified or could not be identified.

10. **Live imitation (`vpvla.live`, `vpvla.services.live_learner`)**
    - `network.py` holds the memoryless (Markov) diffusion policy and `ark_policy.py` the episodic-memory policy built on `ark.py`. Both study arms use the loss, sampler and candidate choice in `diffusion.py` and the layers in `layers.py`.
    - `buffer.py` is the replay buffer with intervention-bounded action chunks, and `vision.py` the frozen ViT extractors whose tokens it caches.
    - `LiveLearnerEngine` trains on a background thread and serves inference from a separate published copy of the weights. `pause` finishes the running update and publishes it. Checkpoints hold weights, optimizer, RNG and replay buffer of one training step, and loading one requires paused training.
    - `LiveImitationController` is its client. It runs the policy, hands control to the planner on intervention and commits finished episodes.
    - `runner/live_runs.py` starts the learner, the model servers and one simulator worker for the scripts in `experiments/live_imitation` and `experiments/ark_memory`. It resumes from the last evaluated checkpoint and moves later rows into `interrupted-*` folders.

### Measuring learning on fixed examples

The fine-tuning launcher records `action_probes.jsonl` at initialization, every
`--eval-interval` optimizer updates and the final update. The training probe
reuses the first batch. No probe advances the training iterator. Each row includes
hashes of the actual images, text and normalized actions. MSE and MAE average
over all future action coordinates, including the current step, just as in the
Qwen-OFT loss. Missing visual-prompt targets leave the corresponding loss absent.
The older `eval_vla_mse` was a vector norm divided by the number of coordinates
on another training batch. Its values are incomparable with the new curves.

For a validation probe, export demonstrations on independent layout seeds to
**separate** LeRobot and visual-prompt trees with the same dataset names. Pass
`--validation-root /path/to/validation/data --validation-vp-dir /path/to/validation/vp`.
The launcher checks every training and validation `meta/sources.jsonl` against
`meta/episodes.jsonl` and rejects shared (layout label, index) groups even across
different task names or rewordings. Data from earlier pretraining need a separate
overlap audit. The trainer takes one fixed minibatch from the validation tree,
uses training normalization and disables stochastic transforms for it. Without
these flags only the training probe is measured. Compare curves only if each
probe hash is constant. Use independent rollouts for claims about task success.

### Fine-tunes before and after 2026-12-23

Checkpoints and learning curves made before this date came from a different
training procedure. They used two optimizer updates per batch, repeated samples
after the first epoch, a fixed sampling seed of 42 and a visual-prompt loss over
the whole prompt. The export padding, five reworded phrases and the output files
also changed. [Behavior changes](behavior-changes.md#fine-tuning-and-exports)
gives the details and says how to reproduce the archived exports. Do not compare
`vp_loss` or `*_vp_loss` across this date.

The trainer now stops at startup on a setting that it cannot honor.
`trainer.is_resume=true` and gradient accumulation other than 1 are rejected.
Missing videos and missing visual prompts are errors. For partly annotated Bridge
data, set `datasets.vla_data.allow_missing_visual_prompts=true` in the training
YAML. `delete_pause_frame` never had an effect, and setting it prints a warning.

### The training contract

`vpvla finetune` starts the trainer twice with the same arguments. The first
process has the extra flag `--contract`. It builds everything as training does,
runs three real training steps and the checks below, writes `contract.json` into
the run folder and exits. The second process trains. It refuses to start without
a passed `contract.json` for the same config and code. `launch.txt` holds both
commands, and `train.log` the output of both.

| Check | What must hold |
| --- | --- |
| Weights | Training starts from the weights in `trainer.pretrained_checkpoint`. The first values of every loaded tensor are compared. |
| Samples | The second epoch draws other samples than the first, and all of them exist. The real loader and its workers list both epochs without decoding them. |
| Statistics | With the `dataset_statistics.json` that training saves, the policy client turns training targets back into the recorded actions. |
| Updates | Each batch makes one optimizer update, after the last loss, and one learning-rate step. DeepSpeed's own counters are used, and a skipped update is an error. |
| Answers | The supervised tokens decode to the declared visual-prompt answers and nothing else. |
| Losses | Each loss with a weight changes the gradient of a trainable parameter, and twice the weight gives twice the gradient. Parameters under `trainer.freeze_modules` get no gradient. |
| Served actions | The policy returns as many actions as each training chunk holds, starting at the current step. They are as far from the targets as the action loss says. |
| Padding | `meta/modality.json` says for every action value whether it is `absolute`. Rows outside an episode hold no motion for a relative value and repeat an absolute one. |

The check is a separate process, so the run that follows has the same weights,
random states and batches as a run without it, and the GPU never holds two
models. A CPU test compares both runs bit by bit. The price is a second start.
Expect two to four minutes per launch, or about a minute more for all of Bridge.
This is an estimate: nobody has run the contract on a GPU or with the real
DeepSpeed yet. `contract.json` records the seconds it took.

Exports made before 2026-12-23 have no `absolute` flags, so the contract stops
them. Export them again to get the new padding. To repeat the old padding on
purpose, set `"absolute": true` for all action values. If only few episodes have
visual prompts, the first three batches may contain none. The contract then stops
too, because it cannot check the visual-prompt loss. Set
`trainer.loss_scale.visual_prompt` to 0 if you do not need that loss.
A weight in `trainer.loss_scale` for a loss that this trainer does not have, such
as `vlm`, is reported in `contract.json` and does not stop the launch.
