# Controller cost and feature checks

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show frontier` prints.

These are retrospective calculations on the completed original studies. They close the offline portion of the interrupted speed study. They do not mix new timings or the new transfer outcomes into the original ledger.

- [selection.json](selection.json) contains the ten-fold grouped training log losses in the order given by the `features` array, with zero-based selected indices. The original predictor compared indices 0–2. The added-feature search compared indices 2–5. Depth validity accounted for the largest improvement. Additional features made little difference in the seen-task fit and were not selected for the task-free fit. At twice harsh depth, both fitted systems chose the policy in every episode at zero energy penalty.
- [predictions.csv](predictions.csv) covers the four depth conditions on the same 400 standard layouts. The two scores are unused for gated trials and encoded as zero. The RGB outcome is shared across conditions.
- [tradeoffs.csv](tradeoffs.csv) reports all nine penalties per setting. The selector maximizes predicted success minus penalty times the assigned cost in kJ. A dominated point has an alternative at least as good on both axes and strictly better on one, within that condition and cost model. Repeated identical decisions at different penalties are intentional.

The historical proxy uses 0.58 kJ for the planner and 9.5 kJ for the policy. The second proxy uses the clean standalone means from the [energy measurements](../../../paper/data/energy.json). Both proxies ignore scene-dependent runtimes, selection overhead and the actual cost of a failed plan. Only the separate NVML runs measured energy. None of these weights were chosen as a deployment default.

To reproduce the table from the recorded scores run `python -m experiments.paper.frontier`. To rerun the feature selection and compare every historical threshold against the deployed routing code, append `--snapshot SNAPSHOT_ROOT` with the original runs. Single-threaded BLAS is recommended for these small regressions.
