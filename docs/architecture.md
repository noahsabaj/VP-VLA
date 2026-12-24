# `vpvla` v2 Architecture

This document summarizes the architectural boundaries introduced in the v2 clean-slate refactor (commit `2cfc3a9f47e6` holds the code before it).

New runs differ from the recorded studies in several ways. [Behavior changes](behavior-changes.md) lists them.

## Core Design Principles

1. **One simulator boundary (`vpvla.sim.adapter`)**
   - `SimplerAdapter` is the only module that builds or steps the simulator and reads its raw observations.
   - Three other `vpvla` modules import simulator packages, each for one purpose. `scenes/envs.py` registers the custom tasks, `sim/evaluator.py` uses the video writer of `simpler_env` when it saves an episode, and `services/mimic_video.py` loads the external policy that ships inside `simpler_env`.
   - No controller imports any of them.
   - Every control step gives the controller a frozen `Frame`: the step number, the RGB picture, the `RobotState`, the last executed command, and `SimTruth`, which goes into records and never controls the arm. `frame.look()` takes a depth picture. Only the adapter creates frames and `Executed` commands.
   - The adapter also applies the simulated camera errors. `EpisodeCameras` holds the random streams of one episode, so a controller sees only the resulting pictures.
   - Controllers can be unit-tested on CPU with synthetic frames without installing ManiSkill2, SAPIEN, or MPlib.

2. **A fresh session for each episode (`vpvla.controllers.base`)**
   - A controller is a frozen dataclass of clients, models and settings. `controller.start(episode)` returns a session with `step(frame)`, which proposes one command, and `result()`, which gives its record. All that changes during an episode lives in the session, so nothing is ever cleared, and one controller can drive several episodes in turn or at the same time.
   - `Episode` holds what is fixed when the simulator resets: the key, the instruction and the first frame, and with it the orientation of the hand that later moves return to.
   - `frame.holding` is the only test of whether the hand holds something: the last *executed* command closed the fingers, and they did not meet. A proposed command counts for nothing.
   - A plan is a tuple of `Move`s. Each names its object and target as a `Ref`, a phrase with maybe a point and the frame that the point was marked on. `ObjectLocalizer.locate` compares that frame with the current one: on its own frame a point is exact and lowers SAM's threshold, later it only chooses between similar objects.
   - MPlib has one random stream per process. Each episode seeds it again, so planner episodes at the same time in one process would share it.

3. **Planner, policies and selector**
   - `PickAndPlaceController` combines `MPlibPlanner`, `RobotSpheres` (joint-angle sphere masking with `widowx_spheres.json`), `ObjectLocalizer` and a `TaskPlanner` (`RuleTaskPlanner`, `VlmTaskPlanner`). `PlannerEpisode` is the first look and then one `PlannerMove` for each move. `PlannerMove._run` is the whole move in order: approach, grasp, lift, place, let go. Each `yield` gives a command and gets the next frame.
   - `VpvlaPolicyController` and `MimicPolicyController` drive whole episodes. VP-VLA can also start in the middle of one with `start_move`.
   - `SelectorController(planner, policy, asm, settings)` chooses after the planner's first look. `WholeEpisodeChoice` (`EpisodeSelector` in a run file) chooses once. `PerMoveRouting` (`MoveSelector`) chooses before every move: the planner gets all remaining moves and the policy only its own. `Release` ends a policy's move after three commands to open a hand that held something, or after 55 steps.
   - Only per-move routing hands a move over to the policy after the planner has failed, on the frame on which the planner knows it. It tries the planner first unless the policy looks better by more than 0.25.

4. **Single task registry (`vpvla.scenes.specs`)**
   - All 21 tasks across 4 suites (`simpler`, `harder`, `novel`, `choice`) are declared once as `TaskSpec` records owning robot setup, overlay filename, default step budget, objects, goals, logged pairs, and deterministic layout generators.
   - `vpvla.scenes.envs` registers the 17 custom tasks dynamically from `CUSTOM_TASKS`.

5. **Model servers that keep no state (`vpvla.services`)**
   - QwenOFT policy (`policy.py`), SAM 3.1 (`sam31.py`), Qwen3-VL (`vlm.py`), Depth Anything V2 (`depth.py`) and mimic-video (`mimic_video.py`) share `RpcServer`, `RpcClient` and `ServiceClient` (`rpc.py`): msgpack over WebSockets on a Unix socket, with POSIX shared memory for arrays of 32 KB and more. There is no TCP and no port.
   - A server first listens and then gives its socket the name `<folder>/<server>.sock`. The file therefore means that the server accepts requests.
   - No server keeps anything that belongs to an episode. `MimicSession` keeps the last five pictures, the rest of the action chunk and the target of the hand. The mimic-video server turns one request into one chunk.
   - The policy and VLM servers answer waiting requests of several workers in one batch. The other servers answer one request at a time.
   - `ModelMeter` counts the requests of each kind and their round-trip time.
   - `visual_prompts.py` finds the object and place that an instruction names and asks SAM for them. `vpvla.policy_io` draws the marks.

6. **One owner for processes (`vpvla.processes`, `vpvla.runner`)**
   - `Processes` starts, watches and ends every child of `vpvla eval` and `vpvla finetune`. Ruff refuses `subprocess.Popen` elsewhere in the package.
   - Each child reads from a pipe that only the launcher can write to. The kernel closes the pipe when the launcher ends, also after SIGKILL, and `exit_with_launcher` then ends the child with everything it started. A normal end closes the same pipes. There is no idle timeout, and a server that is started by hand ends when its input closes.
   - An evaluation starts a small `sh` child first, the keeper. It makes the socket folder and, for VP-VLA, a private MPS daemon in that folder, and removes both at the end. Then all servers load at once, and the workers start when every socket exists.
   - A server that ends while others load or during the run stops everything at once, and the error names it and its log. A worker that fails lets the others finish.
   - `gpu_guard.py` blocks the device files of the off-limits GPUs with Linux Landlock. `Processes` starts every child through it when `OFF_LIMITS_GPUS` is set. The launcher itself stays unrestricted, because each guard must find the forbidden card to block it. The keeper is the first guarded child, so a guard that fails stops the run before any server starts. GPU numbers always mean `nvidia-smi` indices.
   - There is one SAM server, which the planner and VP-VLA share.
   - Each launch writes a `run.json`, the episodes of each worker and all logs to a new `logs/attempt_NNN`. `<run_dir>/run.json` appears when all servers are ready, so a launch that fails before leaves no run behind and needs no `--resume`. It is the `run.json` of that first launch and never changes.
   - A server gets `--run <attempt>/run.json` and `--socket`, and a worker also its episodes and the run folder. No other option exists, so a server started by hand with the same two arguments is the same server.
   - `--resume` skips the `(task, episode_id)` pairs that `episodes.jsonl` already has.

7. **Unified run storage & composable analysis (`vpvla.schema`, `vpvla.analysis`)**
   - Every run writes `<run_dir>/run.json` (manifest) and `<run_dir>/episodes.jsonl` (one structured `EpisodeRecord` per episode) plus optional flat `videos/<task>/ep_0000_success.mp4`.
   - `EpisodeRecord.controller` holds the results of all sessions in order under `sessions`. Planner and selector add the task plan, the cost of the first look and the planner's last `failure`, and the selector adds one entry in `routes` for each choice. A planner session with 0 `steps` only looked. `depth_faults` says what the simulated camera lost.
   - `first_look(record.controller)` is what a selector may know. Training, `vpvla selector eval` and the running selector all use it.
   - `Run`, `compare_runs` and `offline_asm_eval` build on pure-NumPy exact statistical tests (`vpvla.analysis.stats`).

8. **Unified demonstration & training pipeline (`vpvla.training`)**
   - `DemoRecorder` records RGB frames, Bridge 8D states, VP-VLA 7D action labels, measured 2-finger joint positions (`fingers`), object maps, and 3D object trajectories.
   - `discover_demos` + `filter_demos` feed both `export_lerobot` (VP-VLA LeRobot v2.0 + visual prompt `.npz` + `rewordings.py`) and `export_mimic` (mimic-video `.safetensors` + T5 embeddings from the store). An export gets its name only when it is complete, and a dataset only after its visual prompts.
   - `vpvla finetune` replaces `run_finetune_1gpu.sh` with validated 1-GPU DeepSpeed launching. It starts from a checkpoint and cannot continue a stopped run. Before it trains, it checks a few real steps against the [training contract](#the-training-contract).

9. **Run files, identity and resume (`vpvla.spec`, `vpvla.codec`, `vpvla.machine`, `vpvla.resolve`)**
   - A run file is JSON for the frozen dataclass `EvalSpec`. Where a field can hold several classes, `kind` names one, and only the settings of that class can be written: mimic-video has no checkpoint of VP-VLA, and the planner has no action stride. So no setting is accepted and then ignored. An unknown or missing key and a wrong type are errors that name their place, with the closest valid setting for an unknown one.
   - `--set` changes the JSON before it is decoded, so the order of several does not matter. `broken_rules` holds the few rules that types cannot say.
   - The run file says what is evaluated and the machine file (`Machine`) where this host keeps it. Only the launcher reads the machine file and the environment. The exceptions are listed in `tests/test_spec.py`.
   - `resolve.make_manifest` turns both into `Manifest`, which is `run.json`: the settings with absolute paths, task names and defaults written out, and the path, SHA-256 and Hugging Face revision of every model file that a process loads. A hub model is the snapshot that `refs/main` names in the local cache, and SAM 3.1 a pinned one. Nothing is downloaded.
   - `Manifest` also has the commit and state of this code and of the simulator, digests of their source files, and the package versions of each interpreter.
   - `Manifest.identity()` says what the launches of one run share, and `--resume` refuses any difference by name. It leaves out all paths, because inputs count by their bytes, and the commit, because only the source files matter. GPU and number of workers may change unless the run measures energy.
   - `run_lock` allows one writer per run folder. The workers hold the lock as well, so one that is inside a long library call when the launcher is killed blocks a resume until it ends.
   - `compare_runs` rejects a run whose code or simulator checkout was modified or could not be identified. Model files may differ only where the settings name other ones.
   - Two tests keep the settings few. One changes each setting alone and fails when nothing that a process or the simulator gets changes. The other fails for an option that no file in `configs/` uses.

10. **One contract for training and serving (`vpvla.policy_io`)**
   - One module holds the prompt text, the marks, the view size, the action columns and which of them are relative, padding, normalization and the names of the files saved with a checkpoint. Training, both exporters, the policy client and both launchers import it, and it has no second copy. The chunk length comes from the model.
   - `vpvla eval` and `vpvla finetune` refuse a checkpoint whose `config.yaml` describes other inputs or outputs, before they start anything. The policy client refuses `dataset_statistics.json` with other normalized columns, and the data loader refuses a dataset with other columns or padding.
   - Training and serving differ on purpose in five points. The published checkpoints were trained and evaluated with these differences, so do not remove one as a cleanup.

   | Point | Training or export | Serving |
   | --- | --- | --- |
   | Resize to 224 x 224 | Pillow, bicubic | OpenCV, area |
   | Frames | decoded from h264 | raw from the simulator |
   | Marks | the simulator's masks and a tight box | SAM's masks and boxes |
   | Box without area | dropped, because its answer text needs an area | drawn as a line |
   | Finger opening for mimic-video | clipped to 0..1 | not clipped |

11. **One store for derived data (`vpvla.store`)**
   - The step list of a dataset, the statistics of a public dataset without its own, and T5 embeddings go to `VPVLA_STORE`. Each entry is addressed by its inputs and by the code that made it, so a change makes a new entry. `inputs.json` in the entry names the inputs.
   - Nothing is written into a dataset folder. Nothing deletes old entries, and the whole store may be removed while nothing runs.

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
overlap audit. The trainer takes one fixed minibatch from the validation tree and
uses training normalization. Without these flags only the training probe is
measured. Compare curves only if each probe hash is constant. Use independent
rollouts for claims about task success.

### Fine-tunes before and after 2026-12-23

Checkpoints and learning curves made before this date came from a different
training procedure. They used two optimizer updates per batch, repeated samples
after the first epoch, a fixed sampling seed of 42 and a visual-prompt loss over
the whole prompt. The export padding, five reworded phrases and the output files
also changed. [Behavior changes](behavior-changes.md#fine-tuning-and-exports)
gives the details and says what to do with an older export. Do not compare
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
commands, and `contract.log` and `train.log` hold their output.

| Check | What must hold |
| --- | --- |
| Weights | Training starts from the weights in `trainer.pretrained_checkpoint`. The first values of every loaded tensor are compared. |
| Samples | The second epoch draws other samples than the first, and all of them exist. The real loader and its workers list both epochs without decoding them. |
| Statistics | With the `dataset_statistics.json` that training saves, the policy client turns training targets back into the actions recorded from the current step on. |
| Updates | Each batch makes one optimizer update, after the last loss, and one learning-rate step. DeepSpeed's own counters are used, and a skipped update is an error. |
| Answers | The supervised tokens decode to the declared visual-prompt answers and nothing else. |
| Losses | Each loss with a weight changes the gradient of a trainable parameter, and twice the weight gives twice the gradient. Parameters under `trainer.freeze_modules` get no gradient. |
| Served actions | The policy returns as many actions as each training chunk holds. They are as far from the targets as the action loss says. |
| Padding | Rows past the end of an episode hold no motion and repeat the last gripper command. |

The check is a separate process, so the run that follows has the same weights,
random states and batches as a run without it, and the GPU never holds two
models. A CPU test compares both runs bit by bit. The price is a second start.
Expect two to four minutes per launch, or about a minute more for all of Bridge.
This is an estimate: nobody has run the contract on a GPU or with the real
DeepSpeed yet. `contract.json` records the seconds it took.

Exports made before 2026-12-23 have no `absolute` flags in `meta/modality.json`
and are refused when the first process loads them. The same holds for a file with
all flags `true`. [Older exports](behavior-changes.md#older-exports) says what to
do. A public dataset without the flags, such as Bridge, cannot be exported again.
If its motions are relative and its gripper is absolute, set `"absolute": false`
for `x`, `y`, `z`, `roll`, `pitch` and `yaw` and `"absolute": true` for `gripper`
in its file. If only few episodes have visual prompts, the first three batches may
contain none. The contract then stops too, because it cannot check the
visual-prompt loss. Set `trainer.loss_scale.visual_prompt` to 0 if you do not need
that loss.
A weight in `trainer.loss_scale` for a loss that this trainer does not have, such
as `vlm`, is reported in `contract.json` and does not stop the launch.
