# Does generalization change after interpolation?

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
