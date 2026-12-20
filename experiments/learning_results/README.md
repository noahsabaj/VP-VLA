# Live imitation and memory evidence

These are development experiments on a learner trained from scratch. The main VLA paper uses pretrained policies. A success while the planner can intervene does not count as a success by the autonomous learner.

## Audit of the earlier runs

The [historical audit](historical.json) covers the two initial live smoke tests and all 21 archived memory runs. Of these, 22 reached their original evaluation budget. The interrupted eight-minute near/far baseline recorded 83 training episodes but only completed its first evaluation after 46. Its remaining 37 episodes did not get a final evaluation. Its historical record is preserved separately from the replacement run.

Twelve runs have at least one policy-version mismatch, across 25 evaluations. The field `changed_version` includes regular evaluations whose initial or final episode policy version differs from the declared snapshot and end-of-run interventions whose version differs from the last ordinary snapshot. A mismatch can occur between probes as well as within one probe. A stable version cannot verify that diffusion noise was paired. Treat these curves as development history.

## Frozen comparisons

Use the last saved **evaluation** checkpoint of each original five-way blackout and three-way two-step run. Repeat the original held-out seeds and use new iid31 layouts, with 16 trials per blackout arm and eight per two-step arm. Use the same noise seed at the same layout and time across arms. Do not resume training. The blackout conceals RGB from frame 6 through 25. On iid31 repeat the learned router with all-linear and all-key/value overrides. On the blackout task also override the first six frames only and keep only those frames in key/value memory. The default label `learned` in raw logs means no intervention. For the fixed baselines this retains their native settings. This is a new evaluation of saved weights with the current decoder. It cannot repair the historical trial stream in place.

The lab launcher accepts each archived study name separately, for example

```bash
scripts/gpu0.sh ark-frozen p2_5way_ark_15pct --from-root "$ARCHIVE" --out "$NEW_RESULTS"
```

## Early cue replay

The [cue replay protocol](../ark_memory/CUE_REPLAY.md) compares two versions of an identical history. In both historical 12-minute checkpoints, the gradient step in the saved weights is one higher than the step recorded at the beginning of the evaluation. The replay freezes the actual saved weights and records their fingerprints. It measures command sensitivity and external decoding of the target. The [per-layout files](cue/) contain no video or model weights.

For the original 12-minute Markov control, changing the first five frames had zero effect at frames 12 and 30, as required. At frame 30, a held-out linear decoder could rank the earlier cue correctly for 41 of 48 paired Ark states (85.4%). Its commands changed by a median 0.33 mm against 0.99 mm when changing the diffusion seed, or 2.12 mm when flashing the cue at the end. Projected toward the requested plate, the mean command difference was +0.24 mm [0.13, 0.35] with the early cue and +1.30 mm [0.90, 1.73] with the late cue. At frame 12 the earlier cue instead produced a negative mean projection (−0.20 mm). These are common-history measurements on successful far-plate videos. A positive late projection is insufficient to establish that the robot can reach that plate.

## Rechecking frozen evaluations

With the [snapshot tool](../../docs/yilab.md), collect the completed `iros27/frozen`, `iros27/placement` and archived `ark_memory_runs` folders. Provide the three local folder paths as follows.

```bash
python -m experiments.ark_memory.rechecks frozen --root "$FROZEN" --archive "$ARCHIVE"
python -m experiments.ark_memory.rechecks placement --root "$PLACEMENT"
```

The export checks task, layout, model, simulator and per-trial control records. Rerun either command with only the study name to reproduce the outcome summaries from the released tables. The [placement protocol](../ark_memory/PLACEMENT.md) supplies successful recorded pickups in a separate study. The complete planner replay is a positive control.

## Checking the new learner histories

Use `python -m experiments.learning_audit SNAPSHOT/iros27` after collecting all four live-imitation and four cue-flash runs. The export keeps assisted training steps and autonomous evaluation trials in separate files. The comparison uses the final scheduled probe of each model. The rerouting controls compare the same checkpoint and layout indices with its native routing behavior.

Run `python -m experiments.learning_audit --check` after export to recalculate the reported contrasts. Intervals resample layout indices. They describe a single trained model per arm. The live, batch and offline conditions have different numbers of updates and demonstrations, so they cannot isolate an effect of learning schedule.
