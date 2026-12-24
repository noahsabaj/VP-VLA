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

The archived routing study can be checked with Python 3.10+ and NumPy 1.26.4. Run `python scripts/evidence.py --verify routing` to refit the four predictors and check all four U comparisons on CPU. GPU work on YiLab uses the [guarded launcher](docs/yilab.md).

> **Code of finished studies:** It is not in this checkout. [evidence/INDEX.toml](evidence/INDEX.toml) names the commit and the commands of each study, and `scripts/evidence.py --show STUDY` prints them. Commit `175e6c0` holds the final live-imitation and Ark code, with the defects of the December 2026 audit fixed. Commit `2cfc3a9f47e6` holds the code before the v2 refactor, and [replay_legacy.sh](https://github.com/noahsabaj/VP-VLA/blob/97007ad85819b75459a0bde13d0353f04c86cc71/experiments/paper/replay_legacy.sh) runs it. Pruned upstream `starVLA`/`deployment` models and one-off paper bash runners are preserved in the tag `pre-delete-half-2026-12-07`. Use `python -m vpvla import-legacy` to convert any old `$RUNS_DIR` folder into the unified v2 format.

---

## Package Layout

```text
vpvla/               First-class platform package (`python -m vpvla ...`)
  config.py          Typed MachineConfig & EvalConfig (YAML/TOML/JSON + CLI overrides)
  schema.py          Unified run storage: run.json manifest + episodes.jsonl records
  provenance.py      Code, simulator, package and input identities, resume checks and the run lock
  policy_io.py       What VP-VLA sees and what its actions mean, for training, export and serving
  store.py           Files and folders that appear only when complete, and the store of derived data
  processes.py       Starts, watches and ends every child process of a launcher
  gpu_guard.py       Keeps a child process away from the off-limits GPUs (Linux Landlock)
  scenes/            Single TaskSpec registry (21 tasks across 4 suites), layouts, noise, instructions
  sim/               SimplerAdapter (observation and stepping boundary), evaluator loop, ModelMeter
  services/          Model servers and their clients: policy, SAM 3.1, Qwen3-VL, depth, mimic-video. Visual prompts
  controllers/       Shared MotionExecutor + composable controllers (Planner, VP-VLA, mimic-video,
                     TwoModelASM Selector)
  runner/            Evaluation launcher, the model servers of a run and its workers
  analysis/          Exact nonparametric stats, run summaries and paired comparisons
  training/          DemoRecorder (with finger joints), LeRobot & mimic-video exporters, rewordings, 1-GPU finetune
starVLA/             VP-VLA model & training framework (QwenOFT)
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

Configure the five roles using environment variables or a machine config file (`VPVLA_MACHINE_CONFIG=/path/to/machine.yaml`). The simulator and VP-VLA inference roles can share a compatible interpreter. YiLab has a [tested evaluation profile](docs/yilab.md#combine-the-simulator-and-policy-for-new-evaluations) for this. Existing runs and training use the original environments.

| Variable / Key | Default | Role |
|---|---|---|
| `CONDA_ENVS_ROOT` | `~/miniconda3/envs` | Base directory for default conda Pythons |
| `STARVLA_PYTHON` | `$CONDA_ENVS_ROOT/starVLA/bin/python` | VP-VLA policy server & fine-tuning |
| `SAM31_PYTHON` | `$CONDA_ENVS_ROOT/sam31/bin/python` | SAM 3.1 detector server (`scripts/build_env_sam31.sh`) |
| `VLM_PYTHON` (or `SAM3_PYTHON`) | `$CONDA_ENVS_ROOT/sam3/bin/python` | Qwen3-VL subtask / plan server |
| `SIMPLER_PYTHON` | `$CONDA_ENVS_ROOT/simpler_env/bin/python` | SimplerEnv simulation workers & MPlib |
| `MIMIC_PYTHON` / `MIMIC_CHECKPOINTS` | *(unset)* | mimic-video policy server & T5 exporter |
| `CKPT` (file key `default_ckpt`) | `playground/Checkpoints/VP-VLA-OXE/checkpoints/steps_70000_pytorch_model.pt` | VP-VLA policy weights for `eval` and base weights for `finetune`, unless `--ckpt` is given |
| `SIMPLERENV_PATH` | `~/Development/SimplerEnv` | SimplerEnv checkout |
| `RUNS_DIR` | `./runs` | Output root for run directories |
| `VPVLA_STORE` (file key `store`) | `~/.cache/vpvla` | Derived data: step lists and statistics of datasets, T5 embeddings. Safe to delete while nothing runs |
| `OFF_LIMITS_GPUS` | *(unset)* | Comma-separated `nvidia-smi` GPU indices blocked via Linux Landlock |

Environment variables take precedence over the machine file. Its keys are the lower-case names, such as `starvla_python`, and an unknown key is an error. Relative paths on the command line start at the current folder. The exception is `finetune --base-vlm`, which is passed on unchanged: give a hub id or an absolute path. Relative checkpoint, selector, simulator and store paths in the environment, the machine file or an `eval --config` file start at the repository root.

### 2. Run Evaluations

On the Mac, `scripts/yilab.sh eval --dry-run --name preview --episodes 1` checks the published revision and lab packages and previews the pinned run. See the [YiLab workflow](docs/yilab.md) for longer jobs.

The following examples use a configured standalone host. The CLI validates the configuration, starts the requested servers and saves a manifest and per-episode records. All its processes end with it, also when it is killed. `--resume` then continues the run.

```bash
# Planner-only eval (MPlib + SAM 3.1 + VLM plan) on novel scenes
python -m vpvla eval --name planner_novel --controller planner --task-source vlm \
    --suite novel --layouts iid18 --episodes 48 --gpu 0 --workers 4

# RGB policy on the same novel layouts
python -m vpvla eval --name vpvla_novel --controller vla --policy vpvla \
    --suite novel --layouts iid18 --episodes 48 --gpu 0 --workers 4

# VP-VLA learned policy on SimplerEnv with reworded instructions
python -m vpvla eval --name vpvla_syn --controller vla --policy vpvla \
    --suite simpler --layouts paper --instruction-set synonyms --gpu 0 --workers 4

# mimic-video learned policy
python -m vpvla eval --name mimic_smoke --controller vla --policy mimic \
    --suite simpler --layouts iid98 --episodes 8 --gpu 0 --workers 1

# Or drive from a versioned YAML/JSON config file, with automatic --resume
python -m vpvla eval --config experiment.yaml --resume
```

Add `--dry-run` to validate config, inspect server topology, and count pending episodes without launching any GPU process.

### 3. Summarize, Compare & Train Selectors

```bash
# Summarize runs (success rate per task + failure breakdown)
python -m vpvla summarize runs/planner_novel runs/vpvla_novel

# Exact paired comparison (McNemar / sign-flip + 95% bootstrap CI)
python -m vpvla compare runs/planner_novel runs/vpvla_novel --unit episode

# Train and offline-score a TwoModelASM selector
OPENBLAS_NUM_THREADS=1 python -m vpvla selector train --pair runs/planner_train:runs/vla_train --out models/asm.json
python -m vpvla selector eval --model models/asm.json --planner-run runs/planner_test --policy-run runs/vla_test
```

### 4. Demonstrations & Fine-Tuning

```bash
# Record demonstrations during any evaluation
python -m vpvla eval --name demos_train --controller planner --suite harder --layouts iid11 --record-demos

# Inspect and export demonstrations to LeRobot v2.0 (VP-VLA) or safetensors (mimic-video)
python -m vpvla demos inspect runs/demos_train/demos
python -m vpvla demos export-lerobot runs/demos_train/demos --out data/planner_demos \
    --stats checkpoint/dataset_statistics.json --visual-prompts vp_data
python -m vpvla demos export-mimic runs/demos_train/demos --out mimic_data/my_ds \
    --checkpoints "$MIMIC_CHECKPOINTS"

# Launch 1-GPU VP-VLA fine-tuning
python -m vpvla finetune my_run vla_p --data-root data --vp-dir vp_data --gpu 0
```

Every launch first checks a few real training steps in a separate process and stops with an error if they do not do what the config and dataset declare. The [training contract](docs/architecture.md#the-training-contract) lists the checks, and `contract.json` in the run folder holds the result. The last weights are in `playground/Checkpoints/my_run/checkpoints/steps_20000_pytorch_model.pt`, where 20000 is the default `--max-steps`. Use the [fixed validation probe](docs/architecture.md#measuring-learning-on-fixed-examples) to measure learning on separate demonstration layouts. The optional validation tree must have corresponding visual prompts.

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
