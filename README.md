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
- [Behavior changes](docs/behavior-changes.md) that separate new runs from the recorded ones

The archived routing study can be checked with Python 3.11 and NumPy 1.26.4. Python 3.10 also needs `tomli`. Run `python scripts/evidence.py --verify routing` to refit the four predictors and check all four U comparisons on CPU. GPU work on YiLab uses the [guarded launcher](docs/yilab.md).

> **Code of finished studies:** It is not in this checkout. [evidence/INDEX.toml](evidence/INDEX.toml) names the commit and the commands of each study, and `scripts/evidence.py --show STUDY` prints them. Commit `175e6c0` holds the final live-imitation and Ark code, with the defects of the December 2026 audit fixed. Commit `2cfc3a9f47e6` holds the code before the v2 refactor, and [replay_legacy.sh](https://github.com/noahsabaj/VP-VLA/blob/97007ad85819b75459a0bde13d0353f04c86cc71/experiments/paper/replay_legacy.sh) runs it. Pruned upstream `starVLA`/`deployment` models and one-off paper bash runners are preserved in the tag `pre-delete-half-2026-12-07`. `python -m vpvla import-legacy` at commit `175e6c0` converts an old `$RUNS_DIR` folder into the v2 format.

---

## Package Layout

```text
vpvla/               First-class platform package (`python -m vpvla ...`)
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
  scenes/            Single TaskSpec registry (21 tasks across 4 suites), layouts, noise, instructions
  sim/               SimplerAdapter (observation and stepping boundary), evaluator loop, ModelMeter
  services/          Model servers and their clients: policy, SAM 3.1, Qwen3-VL, depth, mimic-video. Visual prompts
  controllers/       One session for each episode: planner, VP-VLA, mimic-video and the TwoModelASM selector
  runner/            Evaluation launcher, the model servers of a run and its workers
  analysis/          Exact nonparametric stats, run summaries and paired comparisons
  training/          DemoRecorder (with finger joints), LeRobot & mimic-video exporters, rewordings, 1-GPU finetune
starVLA/             VP-VLA model & training framework (QwenOFT)
configs/             Run files for `vpvla eval`, most of them the settings of recorded runs
experiments/         Protocols, write-ups and recorded results of the studies, without their code
evidence/            Index of the studies: commits, files and commands
scripts/             Evidence check, host reconciliation, GPU queue guard, result snapshots, environment setup
docs/                Architecture, behavior changes and the YiLab workflow
tests/               CPU unit tests
```

See [docs/architecture.md](docs/architecture.md) for detailed design notes.

---

## Quick Start

### 1. Configure Host Environments

`pip install -e .` installs the `vpvla` command with the few packages that the CLI and the RPC layer need. [pyproject.toml](pyproject.toml) has four extras. `eval` adds image prompts, `train` adds VP-VLA fine-tuning, `test` adds the packages of the CPU tests and `dev` adds ruff and IPython. The simulator, SAM 3.1, Qwen3-VL and mimic-video keep their own environments.

Configure the five roles using environment variables or a machine file of JSON (`--machine-config machine.json` or `VPVLA_MACHINE_CONFIG`). The simulator and VP-VLA inference roles can share a compatible interpreter. YiLab has a [tested evaluation profile](docs/yilab.md#combine-the-simulator-and-policy-for-new-evaluations) for this. Existing runs and training use the original environments.

| Variable / Key | Default | Role |
|---|---|---|
| `CONDA_ENVS_ROOT` | `~/miniconda3/envs` | Base directory for default conda Pythons |
| `STARVLA_PYTHON` | `$CONDA_ENVS_ROOT/starVLA/bin/python` | VP-VLA policy server & fine-tuning |
| `SAM31_PYTHON` | `$CONDA_ENVS_ROOT/sam31/bin/python` | SAM 3.1 detector server (`scripts/build_env_sam31.sh`) |
| `VLM_PYTHON` | `$CONDA_ENVS_ROOT/sam3/bin/python` | Qwen3-VL subtask / plan server, and the depth server |
| `SIMPLER_PYTHON` | `$CONDA_ENVS_ROOT/simpler_env/bin/python` | SimplerEnv simulation workers & MPlib |
| `MIMIC_PYTHON` | `$CONDA_ENVS_ROOT/mimic/bin/python` | mimic-video policy server & T5 exporter |
| `MIMIC_CHECKPOINTS` | *(unset)* | Released mimic-video models |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache with SAM 3.1 and Depth Anything |
| `SAM31_CHECKPOINT` | *(unset)* | Another SAM 3.1 checkpoint than the pinned one in the cache |
| `VPVLA_DEPTH_BANK` (file key `depth_bank`) | *(unset)* | Camera archive for `missing_depth` `paired_gaps` and `paired_signed` |
| `SIMPLERENV_PATH` | `~/Development/SimplerEnv` | SimplerEnv checkout |
| `RUNS_DIR` | `./runs` | Output root for run directories |
| `VPVLA_OUTPUT_ROOT` (file key `output_root`) | *(unset)* | Refuse a run folder that is not below this one |
| `VPVLA_STORE` (file key `store`) | `~/.cache/vpvla` | Derived data: step lists and statistics of datasets, T5 embeddings. Safe to delete while nothing runs |
| `OFF_LIMITS_GPUS` | *(unset)* | Comma-separated `nvidia-smi` GPU indices blocked via Linux Landlock |

Environment variables take precedence over the machine file. Its keys are the lower-case names, such as `starvla_python`, and an unknown key is an error. A relative path in the environment or in the machine file starts at the repository root.

An evaluation downloads nothing. A model that is missing is an error with the `hf download` command that fetches it. Qwen3-VL belongs in `playground/Pretrained_models/Qwen3-VL-4B-Instruct`.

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

The launcher finds every model file, starts the servers and writes `run.json`: the settings with their defaults, and the revision and SHA-256 of each model file. The servers and workers read only that file. All processes end with the launcher, also when it is killed, and `--resume` then continues the run. It refuses a setting, model file, package or source file that has changed since, and names it.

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

### 4. Demonstrations & Fine-Tuning

```bash
# Record demonstrations. `record_demos` works in any run file.
python -m vpvla eval configs/demos_train.json

# Inspect and export demonstrations to LeRobot v2.0 (VP-VLA) or safetensors (mimic-video)
python -m vpvla demos inspect runs/demos_train/demos
python -m vpvla demos export-lerobot runs/demos_train/demos --out data/planner_demos \
    --stats checkpoint/dataset_statistics.json --visual-prompts vp_data
python -m vpvla demos export-mimic runs/demos_train/demos --out mimic_data/my_ds \
    --checkpoints "$MIMIC_CHECKPOINTS"

# Launch 1-GPU VP-VLA fine-tuning
python -m vpvla finetune my_run vla_p --data-root data --vp-dir vp_data --gpu 0 \
    --ckpt playground/Checkpoints/VP-VLA-OXE/checkpoints/steps_70000_pytorch_model.pt
```

Relative paths in this command start at the current folder. The exception is `--base-vlm`, which takes a hub id or an absolute path. Every launch first checks a few real training steps in a separate process and stops with an error if they do not do what the config and dataset declare. The [training contract](docs/architecture.md#the-training-contract) lists the checks, and `contract.json` in the run folder holds the result. The last weights are in `playground/Checkpoints/my_run/checkpoints/steps_20000_pytorch_model.pt`, where 20000 is the default `--max-steps`. Use the [fixed validation probe](docs/architecture.md#measuring-learning-on-fixed-examples) to measure learning on separate demonstration layouts. The optional validation tree must have corresponding visual prompts.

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

For a full audit against the original snapshot, run `python -m experiments.paper.audit --data SNAPSHOT_ROOT` at commit `97007ad`. The [legacy scoring script](https://github.com/noahsabaj/VP-VLA/blob/97007ad85819b75459a0bde13d0353f04c86cc71/experiments/paper/replay_legacy.sh) reconstructs the earlier evaluations from their archived code. The lexical number checker is a final sanity check. The named tests and regenerated tables provide the comparison-specific checks.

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
