# Does generalization change after interpolation?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show router-dynamics` prints.

This exploratory study uses existing SimplerEnv outcomes. It is separate from the iid27 study. The prediction problem is to estimate the two standalone success indicators from the initial observation and pregrasp plan. We keep trials with a feasible path so either controller can be chosen. There are 349 training examples on iid11 and 348 test examples on iid16, all on the four standard tasks with harsh depth. Test outcomes were available during study design. No test example or simulator ground-truth feature enters fitting.

We vary two quantities independently.

* **Feature count.** For each of ten random seeds, draw one fixed bank of random ReLU features. Vary its prefix from 8 to 8 times the training count and fit two linear readouts by minimum-norm least squares. Use the same singular values and a ridge penalty of 0.01 on the normalized features as a control. Check actual rank and training error at each width. Report raw squared error, error after clipping to [0,1], and the fraction of selected controllers that succeed. Numerical extrapolation can make raw error large without an equally large cost in decisions.
* **Training steps.** Use a two-hidden-layer ReLU network (128 units per layer) with binary cross entropy, full batches and AdamW at 0.003, separately with decay 0.01 and 0.5. Run five seeds each to 16,384 updates. Use training-only standardization throughout. Save curves at logarithmically spaced checkpoints with more frequent measurements early on. No early stopping or hyperparameter choice on the test set.

For a descriptive check of delayed generalization, require at least 99% training-label accuracy and then an increase of at least ten percentage points in held-out label accuracy sustained at the final three measurements, each at least ten times as late as the first fit. This is an operational check for a large effect in these runs. It does not define grokking in general. A peak in unregularized regression error near interpolation is a different observation. The training examples, task frequencies and actor weights stay fixed for both studies.

The saved policies were already trained. These diagnostics cannot recover the learning dynamics of the VLA itself. The original action training diagnostics used another batch from the training stream, and the original learner's live replay distribution grew over time.

The concepts follow [Power et al. on grokking](https://arxiv.org/abs/2201.02177) and [Nakkiran et al. on double descent](https://arxiv.org/abs/1912.02292).

## Sensitivity checks

The iid16 width curves motivated two additional checks. First, clip each standardized input to three training standard deviations in both splits and repeat the full ten-seed sweep. The original raw test features include an extreme planned-path ratio. Second, keep the iid11 fits fixed and use the new iid27 T1 harsh layouts as a separate evaluation after those runs finish. For that check compare widths 32, 350 and 2,792, each with and without the same ridge penalty. Report all widths and fit ranks. No changes will be made to the simulator study, the primary router or its hypotheses as a result of this diagnostic.

Legacy policy records have layout seed and index but no logged geometry. Matching them to the planner relies on the common deterministic generator. The nonoverlap check uses the planner's recorded physical geometry. Treat related index draws across tasks as paired when estimating uncertainty. The ten seeds only vary the fitted models, and the two decay settings share seeds.

## Initial findings

At 349 training rows, the median unregularized clipped MSE across ten feature draws fell from 0.209 (8 features) to 0.180 (32), spiked to 0.494 (350) and then fell to 0.277 (2,792). The corresponding controller choices succeeded on 80.9%, 81.6%, 68.5% and 73.6% of test trials. Always choosing the RGB policy solved 81.0% of these pregrasp-feasible trials. The rebound at the widest setting still left a substantial deficit.

The peak coincides with severe numerical ill-conditioning. Six of ten matrices had full row rank at width 349, nine at 350 and ten at 354. At width 350 the median ratio of the largest to smallest retained singular value exceeded one million. The median raw squared error was over 10,000. With ridge the clipped error at that width was 0.194 and selected-controller success rose to 79.7%. After bounding standardized inputs to ±3, clipped errors followed the same pattern (0.176, 0.482 and 0.269 at widths 32, 350 and 2,792). Extreme input values amplified the raw error but do not account for the peak in decision errors.

All ten neural fits first reached 99% training-label accuracy at a recorded step between 122 and 146. Median held-out label accuracy was 70.5% at that measurement and 69.4% at step 16,384. None met the delayed-gain criterion. Longer training, other optimizers, architectures or split sizes may give different results. These are observations about routing on a particular simulation cohort. Interpolation provides no reason on its own to extend VLA training.

## A second evaluation on new layouts

We kept the same 349 training rows, random features, regularization values and seeds. All 104 training summaries, including ranks and the bounded-input check, match the earlier run. The new test uses 114 of the 128 noisy iid27 standard trials where the first pregrasp was feasible. This restriction means the figures differ from the full [transfer study](../../paper/data/transfer/).

| Random features | Unregularized clipped error | Selected controller success | Ridge clipped error | Ridge controller success |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.175 | 76.3% | 0.173 | 76.8% |
| 350 | 0.472 | 69.3% | 0.185 | 76.3% |
| 2,792 | 0.259 | 72.8% | 0.186 | 75.4% |

The interpolation peak and partial recovery repeat. With bounded inputs the three unregularized errors are 0.174, 0.494 and 0.254. Choosing the RGB policy on every feasible trial would solve 74.6%. The widest unregularized readout still loses to this baseline. This is a width effect in a small random-feature model. The delayed-training experiment above concerns a different neural router. Neither experiment retrains the VLA. See [all widths](iid27/width.csv), [bounded inputs](iid27/width_bounded.csv) and [cohort metadata](iid27/cohort.json).

## Reproduce

The small numeric archive contains the original pre-motion features, four task indicators, layout indices and paired planner and policy labels. Source digests in `cohort.json` identify the logs used to create it. Test inputs are transformed with the training means and standard deviations. We scale random features by one over the square root of their count and use an SVD to solve both readouts. Clipping is applied only for the clipped error metric. For routing we use raw output scores with ties going to the planner. The percentiles in the width tables are across feature draws. They do not quantify layout uncertainty.

Run from the repository root with the NumPy and CPU PyTorch versions from CI.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.dynamics.run experiments/dynamics/iid16/trials.npz --out output/learning
python -m experiments.dynamics.report output/learning --out output/learning/summary
```

Use `experiments/dynamics/iid27/trials.npz` as the input and a separate output directory for the second evaluation. To recreate the numeric archive from the original logs, replace the first argument with the snapshot's `paper_runs` directory. For the separate layout check, also pass `--fresh /path/to/iros27/transfer` and use a new output directory. The new-layout run repeats just the two width sweeps. Near-singular matrices and long neural trajectories can vary numerically between hardware and library versions.
