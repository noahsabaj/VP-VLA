# Recovering the timing study

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show speed` prints.

The older four-worker mimic-video sweep stopped during model execution. The VP-VLA baseline from the same sweep solved 5 of 64 trials. That revision bypassed part of the Qwen forward pass. The corrected baseline solves 54 of the same 64. Its outcomes agree on 62 of 64 layouts with the single-worker energy run, which also solved 54. We preserve the old results as a debugging record and restart every candidate.

## Selection cohort

Use the historical grid in [sweep_optimizations.py](https://github.com/noahsabaj/VP-VLA/blob/97007ad85819b75459a0bde13d0353f04c86cc71/experiments/paper/sweep_optimizations.py). There are seven VLA settings, four planner settings under both clean and harsh depth, two ways of handing off the first observation and five video-policy settings. Each cell uses the same four standard tasks with 16 iid16 layouts per task. Hold the revision and model files fixed within each comparison. Use four simulator workers for the VLA and planner and one for mimic-video. The video runs use the released policy. The fine-tuned mimic-P weights failed their independent training gate.

For each series choose the lowest mean episode wall time among settings within one percentage point of its reference success rate. The planner must pass the budget both on clean depth alone and averaged over clean and harsh. Fit the handoff comparison **after** choosing the planner and VLA settings. Neither collection nor ranking changes the transfer protocol. Per-episode elapsed time includes service contention within a run and excludes model startup. These values are unsuitable as isolated policy latency.

## Validation cohort

Before seeing results for any of the alternative speed settings, set aside iid28 indices 0 through 15 for each standard task. Repeat the reference and selected settings on those same layouts, with a common evaluation revision for both sides. Use one evaluation when selection and reference coincide. Compare planner settings in both conditions. Compare handoff off and on under the winning planner and VLA settings. Report counts of successes, gains, losses, a paired interval clustered by layout index and mean elapsed time. Do not choose a different setting from the validation set. No change to runtime defaults follows automatically from this study.

With 64 trials, even a single lost success exceeds one percentage point. This selection rule is an engineering screen. It cannot demonstrate a population noninferiority margin of one point. Timing results and offline cost projections are separate from the original NVML energy comparisons.

The full post-sweep script in the pre-cleanup history also duplicated the previously reported paper matrix and included later-stopped mimic-P ablations. The original runs remain the evidence for that paper. The repeated paired selection and validation cohorts address current runtime behavior without replacing those results. The [cost and feature study](frontier/) uses the original complete matrix.

## Reproduction

Use a clean [pinned checkout on YiLab](../../docs/yilab.md). Do the scoring steps on CPU. The input directory must have every completed candidate, including the two handoff runs with the selected component settings. The first two commands stop on missing trials, mixed settings or an incompatible run. The loop acquires the shared GPU lock separately for each comparison arm.

```bash
base=/data2/noah/iros27
python -m experiments.paper.sweep_optimizations --score-only \
    --runs-dir "$base/sweep" --out-profile "$base/sweep/winning_profile.json" || exit 1
python -m experiments.paper.speed_check prepare \
    --sweep "$base/sweep" --validation "$base/validation" || exit 1
for cfg in "$base"/validation/configs/check_*.json; do
    RUNS_DIR="$base/validation" scripts/gpu0.sh eval --config "$cfg" || exit 1
done
```

After collecting both folders with `scripts/snapshot.py`, set `base` to the local snapshot's `iros27` folder. The export drops machine-specific paths and retains the measured times, paired binary outcomes, model and code fingerprints, and input log hashes for the validation runs.

```bash
python -m experiments.paper.speed_check export --sweep "$base/sweep" --validation "$base/validation"
python -m experiments.paper.speed_check verify
```
