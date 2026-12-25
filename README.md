# VP-VLA

This project studies when a robot should follow a motion plan and when it should switch to a vision-language-action policy. It builds on [VP-VLA](https://arxiv.org/abs/2603.22003) and tests the two controllers on matched SimplerEnv layouts.

- [Research draft](paper/main.pdf), [supplementary analyses](paper/supplement.pdf) and [original study protocol](experiments/paper/SCOPE_FREEZE.md)
- [Original paired trials](paper/data/routing/), [new transfer results](paper/data/transfer/) and [four planned comparisons](experiments/transfer/PROTOCOL.md)
- [Mac, GitHub and YiLab workflow](docs/yilab.md) for synchronized checkouts, pinned jobs and verified results
- [Controller learning curves](experiments/dynamics/) and the width experiment on new layouts
- [Imitation and memory checks](experiments/learning_results/) with paired interventions on saved policies
- [Timing and validation protocol](experiments/paper/SPEED.md) for choosing runtime settings on one layout set and testing on another
- [A simple depth threshold](experiments/transfer/diagnostics/) and a [real-camera check](experiments/depth_audit/) of how often that rule accepts misleading returns
- [Partial depth loss](experiments/transfer/PARTIAL.md), [reserving an extra camera view](experiments/transfer/SECOND_VIEW.md) and [online calibration](experiments/transfer/ONLINE_CALIBRATION.md) (protocol only, it is run and scored from its pinned commits)
- [Counterfactual JEPA stress test](experiments/counterfactual_jepa/), an exploratory side study outside the paper with no reported result
- [What changed since the recorded studies](docs/behavior-changes.md), with a table from the old commands to the new ones

The archived routing study can be checked with Python 3.11 and NumPy 1.26.4. Python 3.10 also needs `tomli`. Run `python scripts/evidence.py --verify routing` to refit the four predictors and check all four U comparisons on CPU. GPU work on YiLab uses the [guarded launcher](docs/yilab.md).

> **Code of finished studies:** It is not in this checkout. [evidence/INDEX.toml](evidence/INDEX.toml) names the commit and the commands of each study, and `scripts/evidence.py --show STUDY` prints them. Pruned upstream `starVLA`/`deployment` models and one-off paper bash runners are preserved in the tag `pre-delete-half-2026-12-07`.

---

## Package Layout

```text
vpvla/               Evaluation, planning, analysis and training (`python -m vpvla ...`)
  spec.py            What a run file and run.json can say. A setting exists only in the class that reads it
  codec.py           JSON to these classes and back, --set, and where two runs differ
  machine.py         Where this host keeps interpreters, models and runs: the machine file and its variables
  resolve.py         Checks a run file and finds its tasks, model files and revisions
  schema.py          Run storage: episodes.jsonl records, and reading run.json
  provenance.py      Which code ran, and the run lock
  policy_io.py       What VP-VLA sees and what its actions mean, for training, export and serving
  store.py           Files and folders that appear only when complete, and the store of derived data
  processes.py       Starts, watches and ends every child process of a launcher
  gpu_guard.py       Keeps a child process away from the off-limits GPUs (Linux Landlock)
  scenes/            The 21 tasks in 4 suites, layouts, noise, instructions
  sim/               The only code that steps the simulator, the episode loop, energy and timing
  services/          Model servers and their clients: policy, SAM 3.1, Qwen3-VL, depth, mimic-video. Visual prompts
  controllers/       One session for each episode: planner, VP-VLA, mimic-video and the TwoModelASM selector
  runner/            Evaluation launcher, the model servers of a run and its workers
  analysis/          Exact nonparametric stats, run summaries and paired comparisons
  training/          Recording and export of demonstrations, rewordings, and the fine-tune launcher
starVLA/             The VP-VLA model (QwenOFT), its data loader, trainer and training contract
configs/             Run files for `vpvla eval`, most of them the settings of recorded runs
  finetune/          Run files for `vpvla finetune`
experiments/         Protocols, write-ups and recorded results of the studies, without their code
evidence/            Index of the studies: commits, files and commands
scripts/             Evidence check, host reconciliation, GPU queue guard, result snapshots, environment setup
docs/                Architecture, changes since the recorded studies and the YiLab workflow
tests/               CPU tests, with stand-ins for the simulator and the models
```

[docs/architecture.md](docs/architecture.md) explains how these parts work together.

---

## Quick Start

### 1. Configure Host Environments

`pip install -e .` installs the `vpvla` command with the few packages that the CLI and the RPC layer need. [pyproject.toml](pyproject.toml) has four extras. `eval` adds image prompts, `train` adds VP-VLA fine-tuning, `test` adds the packages of the CPU tests and `dev` adds ruff. The simulator, SAM 3.1, Qwen3-VL and mimic-video keep their own environments.

Configure the five roles using environment variables or a machine file of JSON (`--machine-config machine.json` or `VPVLA_MACHINE_CONFIG`). The simulator and VP-VLA inference roles can share a compatible interpreter. YiLab has a [tested evaluation profile](docs/yilab.md#combine-the-simulator-and-policy-for-new-evaluations) for this. Existing runs and training use the original environments.

| Variable / Key | Default | Role |
|---|---|---|
| `CONDA_ENVS_ROOT` | `~/miniconda3/envs` | Base directory for default conda Pythons |
| `STARVLA_PYTHON` | `$CONDA_ENVS_ROOT/starVLA/bin/python` | VP-VLA policy server & fine-tuning |
| `SAM31_PYTHON` | `$CONDA_ENVS_ROOT/sam31/bin/python` | SAM 3.1 detector server (`scripts/build_env_sam31.sh`) |
| `VLM_PYTHON` | `$CONDA_ENVS_ROOT/sam3/bin/python` | Qwen3-VL subtask / plan server, and the depth server |
| `SIMPLER_PYTHON` | `$CONDA_ENVS_ROOT/simpler_env/bin/python` | SimplerEnv simulation workers & MPlib |
| `MIMIC_PYTHON` | `$CONDA_ENVS_ROOT/mimic/bin/python` | mimic-video policy server, and `vpvla demos export-mimic` |
| `MIMIC_CHECKPOINTS` | *(unset)* | Released mimic-video models |
| `HF_HOME` | `$XDG_CACHE_HOME/huggingface`, or `~/.cache/huggingface` | Hugging Face cache with SAM 3.1 and Depth Anything |
| `SAM31_CHECKPOINT` | *(unset)* | Another SAM 3.1 checkpoint than the pinned one in the cache |
| `VPVLA_DEPTH_BANK` (file key `depth_bank`) | *(unset)* | Camera archive for `missing_depth` `paired_gaps` and `paired_signed` |
| `SIMPLERENV_PATH` | `~/Development/SimplerEnv` | SimplerEnv checkout |
| `RUNS_DIR` | `./runs` | Output root for run directories |
| `VPVLA_OUTPUT_ROOT` (file key `output_root`) | *(unset)* | Refuse a run folder that is not below this one |
| `VPVLA_STORE` (file key `store`) | `$XDG_CACHE_HOME/vpvla`, or `~/.cache/vpvla` | Derived data: step lists and statistics of datasets, T5 embeddings. Safe to delete while nothing runs |
| `OFF_LIMITS_GPUS` | *(unset)* | Comma-separated `nvidia-smi` GPU indices blocked via Linux Landlock |

Environment variables take precedence over the machine file. Its keys are the lower-case names, such as `starvla_python`, and an unknown key is an error. A relative path in the environment or in the machine file starts at the repository root.

A launch downloads nothing. A model that is missing is an error with the `hf download` command that fetches it. Qwen3-VL belongs in `playground/Pretrained_models/Qwen3-VL-4B-Instruct`.

### 2. Run Evaluations

A run file says what is evaluated: the controller with its settings, the tasks, the layouts and what to save. The machine file above says where this host keeps things. [configs/](configs/) has a run file for each kind of run. Take the closest one, and change it with `--set PATH=VALUE` or in a copy.

```bash
# The planner with a VLM plan (MPlib, SAM 3.1 and Qwen3-VL), on the eight unfamiliar tasks
python -m vpvla eval configs/t5_plan_clean.json --gpu 0

# VP-VLA on the same layouts, and the released VP-VLA with reworded instructions
python -m vpvla eval configs/t5_vla.json --gpu 0
python -m vpvla eval configs/vpvla_synonyms.json --gpu 0

# mimic-video
python -m vpvla eval configs/sweep_mimic_e8_st10.json --set name=mimic_smoke --set layouts.episodes=8

# A selector that chooses once for each episode, and one that chooses before every move. Both have depth noise.
python -m vpvla eval configs/sweep_handoff_on.json
python -m vpvla eval configs/route_moves_atomic.json

# The planner again, with depth noise, on other layouts and with one worker
python -m vpvla eval configs/t5_plan_clean.json --set name=plan_harsh --set controller.depth_noise=harsh \
    --set layouts.seed=31 --set execution.workers=1

# Show the work without starting anything, and continue a run that was stopped
python -m vpvla eval configs/t5_plan_clean.json --dry-run
python -m vpvla eval configs/t5_plan_clean.json --resume
```

- Every run needs its own `name`, which is its folder below `RUNS_DIR`.
- `--set` names a setting by its place in the file. An unknown one is an error that names the closest one, and so is a setting that the run would not read, such as `controller.action_stride` for the planner. A list is `--set tasks=novel` or `--set tasks=A,B`, nothing is `null`, and an object is JSON: `--set 'execution={"kind": "MeasureEnergy"}'`.
- A setting that is not in the file has the default of [spec.py](vpvla/spec.py). A suite name in `tasks` stands for its tasks.
- A relative path in a run file starts at the repository root, and one in `--set` at the current folder.
- `--gpu`, `--resume`, `--episode-range START END` and `--dry-run` belong to one launch. They are not settings of the run.

| Run files | Controller | What they show |
|---|---|---|
| `t5_plan_clean`, `sweep_plan_t200_noscrew_clean`, `worker_spread` | `Planner` | A plain run, the full search time without the straight way first, and each task on all workers |
| `target_side_80_plane`, `look_second`, `look_shared`, `ablation_t1_miss_monodepth` | `Planner` | Lost depth of the target, completed from its plane, from a second view or by a depth model |
| `demos_train` | `Planner` | Rule plans, and recorded demonstrations |
| `t5_vla`, `chunk_two_aligned`, `chunk_two_direct`, `chunk_two_gripper` | `VpVla` | A plain run, and two actions for each query |
| `vpvla_synonyms` | `VpVla` | The released checkpoint on the fixed layouts of SimplerEnv, with reworded instructions |
| `sweep_mimic_e8_st10` | `MimicVideo` | The released decoder with 8 actions for each chunk |
| `sweep_handoff_on`, `g2_closed_loop_mimic_asm_t1_harsh` | `EpisodeSelector` | One choice for each episode, with VP-VLA or a tuned mimic-video |
| `route_moves_atomic`, `route_moves_episode` | `MoveSelector` | A choice before every move |
| `idle` | `Idle` | The energy baseline |

The launcher finds every model file, starts the servers and writes [`run.json`](docs/architecture.md#a-run-on-disk) with the settings and the inputs of the run. All processes end with the launcher, also when it is killed, and `--resume` then continues the run. It refuses a setting, model file, package or source file that has changed since, and names it.

Commit changes before a run that counts. `vpvla compare` claims no significance for a run from a modified checkout, neither of this repository nor of the simulator, and a launch warns when that will happen. New files count only in `vpvla/` and `starVLA/`, or in the packages of the simulator. So run files, models and exports of your own can lie in the repository without a commit.

On the Mac, `scripts/yilab.sh eval configs/t5_plan_clean.json --dry-run` checks the published revision and the lab packages and previews the pinned run. See the [YiLab workflow](docs/yilab.md) for longer jobs.

### 3. Summarize, Compare & Train Selectors

```bash
# Summarize runs (success rate per task + failure breakdown)
python -m vpvla summarize runs/t5_plan_clean runs/t5_vla

# Exact paired comparison (McNemar / sign-flip + 95% bootstrap CI)
python -m vpvla compare runs/t5_plan_clean runs/t5_vla --unit episode

# Train and offline-score a TwoModelASM selector
OPENBLAS_NUM_THREADS=1 python -m vpvla selector train --pair runs/planner_train:runs/vla_train --out models/asm.json
python -m vpvla selector eval --model models/asm.json --planner-run runs/planner_test --policy-run runs/vla_test
```

### 4. Demonstrations and fine-tuning

```bash
# Record demonstrations. `record_demos` works in any run file.
python -m vpvla eval configs/demos_train.json

# Inspect them, and export them to LeRobot v2.0 (VP-VLA) or safetensors (mimic-video).
# Each export needs packages of the model that it is for, so run it in the environment of that model.
python -m vpvla demos inspect runs/demos_train/demos
"$STARVLA_PYTHON" -m vpvla demos export-lerobot runs/demos_train/demos --out data/planner_demos \
    --stats checkpoint/dataset_statistics.json --visual-prompts vp_data
"$MIMIC_PYTHON" -m vpvla demos export-mimic runs/demos_train/demos --out mimic_data/my_ds \
    --checkpoints "$MIMIC_CHECKPOINTS"

# Fine-tune VP-VLA on the exported demonstrations. First check the files and show the training config.
python -m vpvla finetune configs/finetune/vla_p.json --set data_root=data --set vp_dir=vp_data --dry-run
python -m vpvla finetune configs/finetune/vla_p.json --set data_root=data --set vp_dir=vp_data --gpu 0

# Evaluate the result, or start the next fine-tune from it
python -m vpvla eval configs/t5_vla.json --set name=my_vla \
    --set controller.ckpt=runs/vla_p/checkpoints/steps_20000_pytorch_model.pt
python -m vpvla finetune configs/finetune/vla_plt.json \
    --set ckpt=runs/vla_p/checkpoints/steps_20000_pytorch_model.pt
```

[configs/finetune/](configs/finetune/) has a run file for each mixture of data sets. It works like the run file of an evaluation, with `--set`, `--gpu`, `--machine-config` and `--dry-run`, and names the data, the visual prompts and the checkpoint to start from. The names of the data sets are fixed, so give an export the name in this table.

| Mixture | Data set | Demonstrations |
|---|---|---|
| `vla_p` | `planner_demos` | Of the planner on random layouts, with the instructions of the tasks |
| `vla_p450`, `vla_p1125` | `planner_demos_450`, `planner_demos_1125` | The first 50 and the first 125 of them for each task |
| `vla_pl` | `planner_demos_reworded` | Those of `vla_p`, also with reworded instructions (`--reword`) |
| `vla_plt` | `targeted_demos_reworded` | Of the planner on layouts that success predictors chose, with rewordings |
| `vla_pltd` | `targeted_corrections_reworded` | Those of `vla_plt` and corrections of the policy by the planner, with rewordings |
| `vla_s` | `vla_successes_reworded` | Successes of the policy itself, with rewordings |
| `bridge` | `bridge_orig_1.0.0_lerobot` | The public Bridge data with visual prompts of your own |

`--per-task-limit N` keeps the first N successes of each task by episode number, in the order of the folders given. The published `planner_demos` and `planner_demos_reworded` have 250. To build them again, name the folder of each task in the order of their `meta/sources.jsonl`.

The defaults of `TrainSpec` in [spec.py](vpvla/spec.py) are those of the published fine-tunes. Everything that it does not set, such as the learning rates, is [as in the checkpoint](docs/architecture.md#fine-tuning). Every launch first checks a few real training steps, the [training contract](docs/architecture.md#the-training-contract). The run folder below `RUNS_DIR` then has the last weights in `checkpoints/`. Set `validation` to [measure learning](docs/architecture.md#measuring-learning-on-fixed-examples) on demonstrations of other layouts.

---

## Development and CI

[CI](.github/workflows/ci.yml) runs on pushes to main, pull requests and manual dispatch. It lints and formats the whole repository, checks the shell scripts, runs the CPU tests, compares the recorded results with their pinned commits and repeats the archived checks there. For the same tests on your machine, use Python 3.10:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[test,dev]'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 pytest -q
ruff check . && ruff format --check .
```

## Paper

The original [results ledger](paper/data/verified_results.json) is preserved. The companion evidence under `paper/data/` includes disaggregated outcome pairs, training-set coverage and energy measurements. The study-specific scorers regenerate the additional analyses. The build checks the manuscript and supplement against a checksum manifest. Both documents are in the same source ZIP. Compile `main.tex` and `supplement.tex` separately from its root. The release script fixes the source date at the start of this revision cycle to keep repeated builds on the same toolchain byte-identical. PDF and ZIP timestamps identify the source epoch. Use Git for the edit history.

```bash
# Check the recorded files and recompute the finished studies from their pinned commits, as CI does.
# Needs the full Git history, but no GPU, simulator or network access.
python scripts/evidence.py --verify

# Check the tables, numbers and PDFs of the paper against the recorded files
python paper/scripts/make_tables.py --check
python paper/scripts/check_numbers.py
python paper/scripts/release.py

# Regenerate the tables and figures, build in a fresh directory and verify the source ZIP.
# Requires Matplotlib, Pillow and Tectonic with the IEEEtran bundle.
python paper/scripts/release.py --build --zip output/VP-VLA-IROS-2027.zip
```

`python scripts/evidence.py --show paper-ledger` prints the commands for a full audit against the original snapshot and for scoring the earlier evaluations with their archived code. The lexical number checker is a final sanity check. The named tests and regenerated tables provide the comparison-specific checks.

## Upstream policy citation

`starVLA/` derives from the StarVLA codebase by Jinhui Ye, Fangjing Wang, Junqiu Yu and the StarVLA team, under the terms in [LICENSE](LICENSE). The policy is VP-VLA:

```bibtex
@article{wang2026vp,
  title={VP-VLA: Visual Prompting as an Interface for Vision-Language-Action Models},
  author={Wang, Zixuan and Chen, Yuxin and Liu, Yuqi and Ye, Jinhui and Chen, Pengguang and Lu, Changsheng and Liu, Shu and Yu, Bei and Jia, Jiaya},
  journal={arXiv preprint arXiv:2603.22003},
  year={2026}
}
```
