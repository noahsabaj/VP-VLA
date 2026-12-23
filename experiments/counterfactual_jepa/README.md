# Counterfactual JEPA stress test

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show counterfactual-jepa` prints.

This exploratory side study reproduces the residual reuse of [arXiv:2611.24778](https://arxiv.org/abs/2611.24778) on SimplerEnv WidowX and looks for the conditions where it fails. It is not part of the paper, and no result from it is reported or committed.

After executing action `a` and observing the outcome, residual reuse predicts another action as `z_obs + f(z_t, a') - f(z_t, a)`. The study compares that prediction with the uncorrected predictor and a paired oracle. It covers four hidden disturbances, horizons of 1, 3, 5 and 10 steps, and three representations (simulator state, frozen DINOv2-base and frozen SigLIP2-base). It also tests one-shot replanning after a failed attempt and a probe that predicts when reuse hurts.

The regime key `mass_friction` is kept for existing data files. That regime changes the friction and damping of the object, not its mass.

## Run

From a clean pinned worktree on YiLab, with a new output folder:

```bash
CF_JEPA_OUT_DIR=/data2/noah/counterfactual_jepa_v2 experiments/counterfactual_jepa/run_yilab.sh
```

The script calls `scripts/gpu0.sh counterfactual-collect` in the simulator environment and `scripts/gpu0.sh counterfactual-eval` in the `VLM_PYTHON` environment, then draws the figure. Before a full run, try a small collection:

```bash
scripts/gpu0.sh counterfactual-collect --out-dir /data2/noah/counterfactual_jepa_smoke \
    --factual-eps-per-cell 2 --test-anchors-per-regime 3 --hindsight-tasks-per-regime 3
```

Each data file records its collection settings. A rerun reuses files whose settings match and stops on any other file. Pass `--force` to replace all of them. Embeddings are cached with digests of the data files and encoded again when those change.

The CPU tests use synthetic physics and stub simulators: `python -m pytest tests/test_counterfactual_jepa.py`.

## Archived run

One run finished on 2026-11-26. Its summary and log are in the ignored folders `output/yilab/counterfactual_jepa_runs/` and `output/yilab/gpu0_queue/paper/cf_jepa/`, so they are not in Git. It predates these corrections:

- The failure probe pooled over all horizons put rows of one anchor in both training and test folds. Its pooled AUROC, AUPRC, selective and soft-gated values, including panel D of the figure, are therefore likely optimistic. Folds are now grouped by anchor. The per-horizon probes keep their old folds.
- AUPRC depended on row order when scores were tied. Tied scores now share one threshold.
- The simulator and model steps ran without the Landlock guard that the old script announced.
- The data files have no recorded settings and the embedding caches have no input digests. Collection refuses those data files, and evaluation encodes their frames again.
- The summary does not record the training seed, epochs, widths or batch sizes.
- A failed grasp check was stored as "not grasped" without a message. The log does not show whether that happened.
