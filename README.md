# VP-VLA

Unified robotics evaluation, motion planning, adaptive selection, analysis, and fine-tuning platform built alongside `starVLA/` and `deployment/` (from [VP-VLA, arXiv:2603.22003](https://arxiv.org/abs/2603.22003)).

> **Historical studies archive:** All 17 pre-refactor studies, their 18 `score_*.py` scripts, legacy bash runners, and lab notebook are preserved intact in git tags `archive/pre-refactor-2026-11` and `archive/mimic-video-train-2026-11`. Use `python -m vpvla import-legacy` to convert any old `$RUNS_DIR` folder into the unified v2 format.

---

## Package Layout

```text
vpvla/               First-class platform package (`python -m vpvla ...`)
  config.py          Typed MachineConfig & EvalConfig (YAML/TOML/JSON + CLI overrides)
  schema.py          Unified run storage: run.json manifest + episodes.jsonl records
  scenes/            Single TaskSpec registry (21 tasks across 4 suites), layouts, noise, instructions
  sim/               SimplerAdapter (sole ManiSkill2 boundary), evaluator loop, ModelMeter
  services/          Shared WebSocket/msgpack RPC base + SAM 3.1, Qwen3-VL, mimic-video, visual prompts
  controllers/       Shared MotionExecutor + composable controllers (Planner, VP-VLA, mimic-video,
                     TwoModelASM Selector, DAgger Takeover)
  runner/            Pure-Python EvalOrchestrator, free-port ServerManager, worker, Landlock GPU guard
  analysis/          Exact nonparametric stats, composable Run/Holm comparisons, legacy importer
  training/          DemoRecorder (with finger joints), LeRobot & mimic-video exporters, rewordings, 1-GPU finetune
starVLA/             VP-VLA model & training framework (QwenOFT)
deployment/          VP-VLA WebSocket policy server (`server_policy.py`)
scripts/             Environment setup helpers (`build_env_sam31.sh`)
docs/                Architecture overview (`docs/architecture.md`)
tests/               Fast CPU unit tests (full ruff + pytest CI)
```

See [docs/architecture.md](docs/architecture.md) for detailed design notes.

---

## Quick Start

### 1. Configure Host Environments

Because `starVLA`, `sam31` (Meta SAM 3.1), `sam3` (Qwen3-VL), `simpler_env` (ManiSkill2/MPlib), and `mimic_video` require separate Python environments, configure paths via environment variables or a single machine config file (`VPVLA_MACHINE_CONFIG=/path/to/machine.yaml`):

| Variable / Key | Default | Role |
|---|---|---|
| `CONDA_ENVS_ROOT` | `~/miniconda3/envs` | Base directory for default conda Pythons |
| `STARVLA_PYTHON` | `$CONDA_ENVS_ROOT/starVLA/bin/python` | VP-VLA policy server & fine-tuning |
| `SAM31_PYTHON` | `$CONDA_ENVS_ROOT/sam31/bin/python` | SAM 3.1 detector server (`scripts/build_env_sam31.sh`) |
| `VLM_PYTHON` (or `SAM3_PYTHON`) | `$CONDA_ENVS_ROOT/sam3/bin/python` | Qwen3-VL subtask / plan server |
| `SIMPLER_PYTHON` | `$CONDA_ENVS_ROOT/simpler_env/bin/python` | SimplerEnv simulation workers & MPlib |
| `MIMIC_PYTHON` / `MIMIC_CHECKPOINTS` | *(unset)* | mimic-video policy server & T5 exporter |
| `SIMPLERENV_PATH` | `~/Development/SimplerEnv` | SimplerEnv checkout |
| `RUNS_DIR` | `./runs` | Output root for run directories |
| `OFF_LIMITS_GPUS` | *(unset)* | Comma-separated GPU indices blocked via Linux Landlock |

### 2. Run Evaluations

No bash runners or manual port math — `vpvla eval` validates configs upfront, allocates free ports, boots only required servers (with optional MPS and Landlock GPU guard), runs `K` sim workers in parallel, and writes `<run_dir>/run.json` + `<run_dir>/episodes.jsonl`:

```bash
# Planner-only eval (MPlib + SAM 3.1 + VLM plan) on novel scenes
python -m vpvla eval --name planner_novel --controller planner --task-source vlm \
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

# Import a pre-refactor $RUNS_DIR folder into v2 format
python -m vpvla import-legacy /old/runs/vp_novel_iid18_none runs/vp_novel_v2

# Train and offline-score a TwoModelASM selector
python -m vpvla selector train --pair runs/planner_train:runs/vla_train --out models/asm.json
python -m vpvla selector eval --model models/asm.json --planner-run runs/planner_test --policy-run runs/vla_test
```

### 4. Demonstrations & Fine-Tuning

```bash
# Record demonstrations during any planner or DAgger takeover eval
python -m vpvla eval --name demos_train --controller planner --suite harder --layouts iid11 --record-demos

# Inspect and export demonstrations to LeRobot v2.0 (VP-VLA) or safetensors (mimic-video)
python -m vpvla demos inspect runs/demos_train/demos
python -m vpvla demos export-lerobot runs/demos_train/demos --out data/my_ds \
    --stats checkpoint/dataset_statistics.json --visual-prompts vp_data --reword
python -m vpvla demos export-mimic runs/demos_train/demos --out mimic_data/my_ds \
    --embeddings mimic_data/t5_cache.npz --checkpoints "$MIMIC_CHECKPOINTS"

# Launch 1-GPU VP-VLA fine-tuning
python -m vpvla finetune my_run vla_p --data-root data --vp-dir vp_data --gpu 0
```

---

## Development & CI

CI enforces `ruff check vpvla tests`, `ruff format --check vpvla tests`, and `pytest -v` on every push and pull request.

```bash
ruff check vpvla tests
ruff format --check vpvla tests
pytest -v
```

## Paper

The manuscript is in `paper/` (`main.tex`, `sections/`). Its numbers come from one ledger, `paper/data/verified_results.json`.

```bash
# Score the paper's runs (Gap #1, Gap #2 and the final tests) from their run folders
python experiments/paper/score_paper.py --runs-dir "$PAPER_RUNS" --final-runs-dir "$PAPER_RUNS_FINAL"

# Check the ledger, draw the figures from it, build the PDF, and check the text's numbers against the ledger
python experiments/paper/score_paper.py --check-verified
python paper/scripts/make_figures.py
(cd paper && tectonic main.tex)   # or pdflatex + bibtex
python paper/scripts/check_numbers.py
```

`experiments/paper/SCOPE_FREEZE.md` has the pre-registered hypotheses. Results that came after it are marked exploratory in the ledger and in the text.

## Citation

```bibtex
@article{wang2026vp,
  title={VP-VLA: Visual Prompting as an Interface for Vision-Language-Action Models},
  author={Wang, Zixuan and Chen, Yuxin and Liu, Yuqi and Ye, Jinhui and Chen, Pengguang and Lu, Changsheng and Liu, Shu and Yu, Bei and Jia, Jiaya},
  journal={arXiv preprint arXiv:2603.22003},
  year={2026}
}
```
