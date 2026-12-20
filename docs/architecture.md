# `vpvla` v2 Architecture

This document summarizes the architectural boundaries introduced in the v2 clean-slate refactor (pre-refactor code is tagged at `archive/pre-refactor-2026-11` and `archive/mimic-video-train-2026-11`).

## Core Design Principles

1. **One simulator boundary (`vpvla.sim.adapter`)**
   - `SimplerAdapter` is the only module that imports `simpler_env` / `mani_skill2_real2sim` or indexes raw ManiSkill2 observation dicts.
   - Every controller receives a typed `Observation` (`rgb`, `CameraObservation`, `RobotState`, `instruction`, `step_info`, optional `SimTruth`) and returns a typed `StepAction`.
   - Controllers can be unit-tested on CPU with synthetic `Observation` objects without installing ManiSkill2, SAPIEN, or MPlib.

2. **Shared robot motion primitive (`vpvla.controllers.motion.MotionExecutor`)**
   - `MotionExecutor` owns MPlib planning, joint-angle sphere masking (`widowx_spheres.json`), straight-line interpolation, trajectory resampling, waypoint queues, settling, gripper holds, and `ee_delta_action` emission.
   - `PickAndPlaceController` delegates all low-level motion execution directly to `MotionExecutor`.

3. **Composable controllers & meta-controllers**
   - `PickAndPlaceController` composes `MotionExecutor` + `ObjectLocalizer` + a pluggable `TaskPlanner` (`RuleTaskPlanner`, `VlmTaskPlanner`, `VpMarksTaskPlanner`).
   - `VpvlaPolicyController` and `MimicPolicyController` implement the same `Controller` protocol.
   - `SelectorController(planner, policy, asm)` and `TakeoverController(policy, planner, takeover_steps)` are thin meta-controllers wrapping any two controllers.

4. **Single task registry (`vpvla.scenes.specs`)**
   - All 21 tasks across 4 suites (`simpler`, `harder`, `novel`, `choice`) are declared once as `TaskSpec` records owning robot setup, overlay filename, default step budget, objects, goals, logged pairs, and deterministic layout generators.
   - `vpvla.scenes.envs` registers the 17 custom tasks dynamically from `CUSTOM_TASKS`.

5. **Unified RPC transport (`vpvla.services.rpc`)**
   - QwenOFT policy (`policy.py`), SAM 3.1 (`sam31.py`), Qwen3-VL (`vlm.py`), Depth Anything V2 (`depth.py`), and `mimic-video` (`mimic_video.py`) share `RpcServer`, `RpcClient`, and `ServiceClient` (WebSocket + msgpack-numpy with dynamic micro-batching and optional Unix/SHM IPC), including idle watchdogs, proxy stripping, retry-connect, and automatic `ModelMeter` round-trip timing.
   - Visual-prompt rendering (`visual_prompts.py`) is pure and decoupled from networking.

6. **Pure-Python orchestration (`vpvla.runner`)**
   - Replaces all 6 legacy bash runners, `common.sh`, and 30+ implicit env vars with typed `EvalConfig` validation upfront, automatic free-port allocation (`allocate_ports`), private MPS lifecycle, Linux Landlock GPU isolation (`gpu_guard.py`), and automatic `--resume` by skipping `(task, episode_id)` pairs already present in `episodes.jsonl`.

7. **Unified run storage & composable analysis (`vpvla.schema`, `vpvla.analysis`)**
   - Every run writes `<run_dir>/run.json` (manifest) and `<run_dir>/episodes.jsonl` (one structured `EpisodeRecord` per episode) plus optional flat `videos/<task>/ep_0000_success.mp4`.
   - `Run`, `compare_runs`, `holm_report`, and `offline_asm_eval` build on pure-NumPy exact statistical tests (`vpvla.analysis.stats`).
   - `import_legacy_run` converts pre-refactor `$RUNS_DIR` folders when comparing against historical runs.

8. **Unified demonstration & training pipeline (`vpvla.training`)**
   - `DemoRecorder` records RGB frames, Bridge 8D states, VP-VLA 7D action labels, measured 2-finger joint positions (`fingers`), object maps, and 3D object trajectories.
   - `discover_demos` + `filter_demos` feed both `export_lerobot` (VP-VLA LeRobot v2.0 + visual prompt `.npz` + `rewordings.py`) and `export_mimic` (mimic-video `.safetensors` + cached T5 embeddings).
   - `vpvla finetune` replaces `run_finetune_1gpu.sh` with validated 1-GPU DeepSpeed launching.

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
