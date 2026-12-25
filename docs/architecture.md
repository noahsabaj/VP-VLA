# Architecture

The [README](../README.md) shows how to use the commands and where each module is. This page explains how the parts work together and which rules they follow. [Coming from commit 97007ad](behavior-changes.md) lists what is different from the code of the recorded studies.

## Which module may import which

A launcher, a model server, a simulator worker and the trainer run in different Python environments, so what a module imports decides where it can run.

- `store`, `processes`, `gpu_guard`, `codec`, `spec`, `sim/timing`, `machine` and `provenance` need only the standard library.
- `policy_io` and `scenes` need only NumPy. OpenCV, Pillow, torch, SciPy and OmegaConf load inside the functions that use them.
- The launchers are `machine`, `resolve`, `provenance`, `environment`, `runner/orchestrator`, `runner/servers` and `training/finetune`. No server, worker, controller or trainer imports one.
- `starVLA` imports only `policy_io`, `store` and `processes` from `vpvla`.

`tests/test_imports.py` has the whole table and fails for any other import. `tests/test_reachability.py` fails for a module that no command, server or trainer uses. Ruff refuses `subprocess.Popen` and `os.environ`, and each exception states its reason in its line.

## Tasks and the simulator

- `scenes/specs.py` declares all 21 tasks of the four suites as `TaskSpec`s: robot setup, overlay, step limit, objects, goals and layout generators. `scenes/envs.py` registers the 17 custom ones with the simulator.
- `SimplerAdapter` in `sim/adapter.py` is the only code that builds or steps the simulator and reads its raw observations. `sim/evaluator.py` also uses the video writer of `simpler_env`, and `services/mimic_video.py` loads the external policy that ships with it.
- Each control step gives the controller a frozen `Frame`: the step number, the RGB picture, the `RobotState`, the last executed command, and `SimTruth`, which goes into records and never controls the arm. `frame.look()` takes a depth picture. Only the adapter creates frames and `Executed` commands.
- The adapter also applies the simulated camera errors. `EpisodeCameras` holds the random streams of one episode, so a controller sees only the resulting pictures.

## Controllers and sessions

- A controller is a frozen dataclass of clients, models and settings. `controller.start(episode)` returns a session with `step(frame)`, which proposes one command, and `result()`, which gives its record. All that changes during an episode lives in the session, so one controller can drive several episodes in turn or at the same time.
- `Episode` holds what is fixed when the simulator resets: the key, the instruction and the first frame, and with it the orientation of the hand that later moves return to.
- `frame.holding` is the only test of whether the hand holds something: the last *executed* command closed the fingers, and they did not meet. A proposed command counts for nothing.
- A plan is a tuple of `Move`s. Each names its object and target as a `Ref`, a phrase with maybe a point and the frame that the point was marked on. On its own frame a point is exact and lowers SAM's threshold. Later it only chooses between similar objects.
- `controllers/widowx.srdf` lists the pairs of arm links that are never tested for a collision. MPlib would otherwise make this list on each host by random sampling, and write it beside the files of the simulator.
- MPlib has one random stream per process. Each episode seeds it again, so two planner episodes at the same time in one process would share it.

| Controller | What drives |
| --- | --- |
| `PickAndPlaceController` | `PlannerEpisode` is the first look and then one `PlannerMove` for each move. `PlannerMove._run` is the whole move in order: approach, grasp, lift, place, let go. Each `yield` gives a command and gets the next frame |
| `VpvlaPolicyController`, `MimicPolicyController` | The policy for a whole episode. VP-VLA can also start in the middle of one with `start_move` |
| `SelectorController` with `EpisodeSelector` | One choice for the whole episode, after the planner's first look |
| `SelectorController` with `MoveSelector` | A choice before every move. The planner gets all remaining moves and the policy only its own. `Release` ends a policy's move after three commands to open a hand that held something, or after 55 steps |

Only a `MoveSelector` hands a move over to the policy after the planner has failed, on the frame on which the planner knows it. It tries the planner first unless the policy looks better by more than 0.25. `first_look(record.controller)` is what a selector may know, in training, in offline scores and in a run.

`vpvla selector train` does not make the selector files with a guard for unknown requests (`support`) or with earlier outcomes of the policy (`calibration`), which come from the pinned studies `transfer` (`experiments.transfer.prepare`) and `online-calibration` (`experiments.transfer.online_setup`) in [the index](../evidence/INDEX.toml).

## Model servers

- The policy, SAM 3.1, Qwen3-VL, Depth Anything V2 and mimic-video each have a server and a client in one module of `services/`. They share `rpc.py`: msgpack over WebSockets on a Unix socket, with shared memory for arrays of 32 KB and more.
- A server first listens and then gives its socket its name, so the file means that the server accepts requests.
- No server keeps anything that belongs to an episode. `MimicSession` keeps the last five pictures, the rest of the action chunk and the target of the hand, and the mimic-video server turns one request into one chunk.
- Every server answers one request at a time. A model gives other numbers for the same request in a batch, so with batches an episode would depend on what the other workers ask at that moment. Now it is the same in every run and with any number of workers. Only a path search that reaches `planning_time` still depends on the load of the machine.
- The planner and VP-VLA share one SAM server.
- A server gets `--run <attempt>/run.json` and `--socket`, a worker also its episodes and the run folder. There is no other option, so a server that is started by hand with the same two arguments is the same server. Start it through `python -m vpvla.gpu_guard OFF_LIMITS`, because only the launcher does that by itself.
- `ModelMeter` counts the requests of each kind and their round-trip time.

## Processes

- `Processes` starts, watches and ends every child of `vpvla eval` and `vpvla finetune`. Each child reads from a pipe that only the launcher can write to. The kernel closes the pipe when the launcher ends, also after SIGKILL, and `exit_with_launcher` then ends the child with everything it started. A normal end closes the same pipes.
- An evaluation starts a small `sh` child first, the keeper. It makes the socket folder and, for VP-VLA, a private MPS daemon in that folder, and removes both at the end. Then all servers load at once, and the workers start when every socket exists.
- A server that ends while others load or during the run stops everything, and the error names it and its log. A worker that fails lets the others finish.
- `gpu_guard.py` blocks the device files of the off-limits GPUs with Linux Landlock. Every child starts through it when `OFF_LIMITS_GPUS` is set. The launcher itself stays unrestricted, because each guard must find the forbidden card to block it. The first child is guarded too, so a guard that fails stops the launch before any model loads.

## Run files and the machine file

- A run file is JSON for a frozen dataclass in `spec.py`: `EvalSpec` for an evaluation and `TrainSpec` for a fine-tune. Where a field can hold several classes, `kind` names one, and only the settings of that class can be written: mimic-video has no checkpoint of VP-VLA, and the planner has no action stride. So no setting is accepted and then ignored.
- `--set` changes the JSON before it is decoded, so the order of several does not matter. `broken_rules` in `resolve.py` holds the few rules that types cannot say.
- The run file says what is done and the machine file (`Machine`) where this host keeps things. Only launchers read the machine file and the environment.
- Three tests keep the settings few. One changes each setting of an evaluation alone and fails when nothing that a process or the simulator gets changes. One does the same for a fine-tune. The third fails for an option that no file in `configs/` uses, except those in its list with their reasons.

## A run on disk

- `resolve.make_manifest` turns a run file into `Manifest`, which is `run.json`: the settings with absolute paths, task names and defaults written out, and the path, SHA-256 and Hugging Face revision of the model files that the processes load. A hub model is the snapshot that `refs/main` names in the local cache, and SAM 3.1 a pinned one. It also has the commit and state of this code and of the simulator, digests of their source files, and the package versions of each interpreter. A checkout counts as modified when a tracked file has changed, or when its packages have a new file that Git does not ignore.
- For mimic-video, `run.json` does not have everything. The T5 encoder is not among its inputs, and neither the state of the mimic-video checkout nor [its patch](yilab.md#check-software-versions) is recorded. Two such runs can differ there, and neither `--resume` nor `vpvla compare` notices it.
- Each launch writes a `run.json`, the episodes of each worker and all logs to a new `logs/attempt_NNN`. `<run>/run.json` is that of the first launch whose servers were ready, and never changes.
- `episodes.jsonl` has one `EpisodeRecord` per episode. Its `controller.sessions` holds the results of all sessions in order, and a selector adds one entry in `routes` for each choice. A planner session with 0 `steps` only looked. `depth_faults` says what the simulated camera lost.
- `Manifest.identity()` says what the launches of one run share, and `--resume` refuses any difference by name. It leaves out all paths, because inputs count by their bytes, and the commit, because only the source files matter. GPU and number of workers may change unless the run measures energy.
- `run_lock` allows one writer per run folder. The workers hold the lock as well, so one that is inside a long library call when the launcher is killed blocks a resume until it ends.
- `analysis/compare.py` pairs the trials of two runs and uses exact tests. It rejects a run whose code or simulator was modified or could not be identified, and model files that differ although the settings that name them are the same. The base model of VP-VLA is named by the `config.yaml` of the checkpoint, and the video model of mimic-video by no setting.

## One definition of what a policy sees and does

`policy_io.py` holds the prompt text, the marks, the view size, the action columns and which of them are relative, padding, normalization and the names of the files saved with a checkpoint. Training, both exporters, the policy client and both launchers use it, and there is no second copy. The chunk length comes from the model. Both launchers refuse a checkpoint whose `config.yaml` describes other inputs or outputs, and the data loader refuses a dataset with other columns or padding.

Training and serving differ on purpose in five points. The published checkpoints were trained and evaluated with these differences, so do not remove one as a cleanup.

| Point | Training or export | Serving |
| --- | --- | --- |
| Resize to 224 x 224 | Pillow, bicubic | OpenCV, area |
| Frames | Decoded from h264 | Raw from the simulator |
| Marks | The simulator's masks and a tight box | SAM's masks and boxes |
| Box without area | Dropped, because its answer text needs an area | Drawn as a line |
| Finger opening for mimic-video | Clipped to 0..1 | Not clipped |

## Demonstrations and derived data

- `DemoRecorder` records RGB frames, robot states, action labels, measured finger positions, object maps and object trajectories. `export_lerobot.py` makes a LeRobot v2.0 dataset with visual prompts for VP-VLA, and `export_mimic.py` `.safetensors` episodes for mimic-video. An export gets its name only when it is complete, and a dataset only after its visual prompts.
- The step list of a dataset, the statistics of a public dataset without its own, and T5 embeddings are in the store (`VPVLA_STORE`). Each entry is addressed by its inputs and by the code that made it, so a change makes a new entry, and `inputs.json` in the entry names the inputs. Nothing is written into a dataset folder. Nothing deletes old entries, and the whole store may be removed while nothing runs.

## Fine-tuning

`vpvla finetune` joins the settings of the run file with the `config.yaml` of the checkpoint that it starts from, and writes the result to `config.yaml` in the run folder. That file is the only argument of the trainer, and an evaluation or the next fine-tune of the new checkpoint reads it too. It names the base model by its folder. The launcher checks the data, the visual prompts and the validation split first, and then starts the trainer twice, once for the contract below and once to train. `launch.txt` holds the commit and both commands. A stopped run cannot be continued.

`TrainSpec` has only what another host or data set needs. All other settings, such as the learning rates, the loss weights, the seed and the interval of the probes, come from the `config.yaml` of the checkpoint. To change one, make a folder with an edited copy of that file and a link `checkpoints/<name>` to the weights, and use the link as `ckpt`. Two of them matter for other data:

- `datasets.vla_data.allow_missing_visual_prompts: true` accepts episodes without visual prompts, as in partly annotated Bridge data. Otherwise a missing file is an error, like a missing video.
- `trainer.loss_scale.visual_prompt: 0` turns the visual-prompt loss off. This is needed if so few episodes have prompts that the first three batches may contain none, because the contract could not check the loss then.

### Measuring learning on fixed examples

The trainer writes `action_probes.jsonl` before the first update, every `trainer.eval_interval` updates and after the last one. The training probe is the first batch. MSE and MAE are means over all future action coordinates, as in the loss of the policy. Each row has hashes of the images, texts and normalized actions, so compare two curves only if their hashes are the same. No probe advances the training data.

For a validation probe, export demonstrations on other layout seeds to **separate** LeRobot and visual-prompt folders with the same dataset names, and add `--set 'validation={"data_root": "/path/to/data", "vp_dir": "/path/to/vp"}'`. The launcher compares `meta/sources.jsonl` of both and refuses a layout that is in both, even with another task or wording. It cannot know the data of earlier training. The trainer takes one fixed batch from the validation data and uses the normalization of the training data. Use separate rollouts for claims about task success.

### The training contract

The first of the two trainer processes has the extra flag `--contract`. It builds everything as training does, runs three real training steps and the checks below, writes `contract.json` into the run folder and exits. The second process refuses to start without a passed `contract.json` for the same config and code.

| Check | What must hold |
| --- | --- |
| Weights | Training starts from the weights in `trainer.pretrained_checkpoint`. The first values of every tensor are compared. |
| Samples | The second epoch draws other samples than the first, and all of them exist. The real loader and its workers list both epochs without decoding them. |
| Statistics | With the `dataset_statistics.json` that training saves, the policy client turns training targets back into the actions recorded from the current step on. |
| Updates | Each batch makes one optimizer update, after the last loss, and one learning-rate step. DeepSpeed's own counters are used, and a skipped update is an error. |
| Answers | The supervised tokens are the fewest that spell the declared visual-prompt answers. |
| Losses | Each loss with a weight changes the gradient of a trainable parameter, and twice the weight gives twice the gradient. Parameters under `trainer.freeze_modules` get no gradient. |
| Served actions | The policy returns as many actions as each training chunk holds. They are as far from the targets as the action loss says. |
| Padding | Rows past the end of an episode hold no motion and repeat the last gripper command. |

The check is a process of its own, so the training that follows has the same weights, random states and batches as without it, and the GPU never holds two models. A CPU test compares both bit by bit. The price is a second start. Expect two to four minutes per launch, or about a minute more for all of Bridge. This is an estimate: nobody has run the contract on a GPU or with the real DeepSpeed yet. `contract.json` records the seconds. It also reports a weight in `trainer.loss_scale` for a loss that this trainer does not have, such as `vlm`.
