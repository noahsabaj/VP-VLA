# Live imitation and memory evidence

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show learners` prints.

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

The launch commands of the 12-minute cue arms (`p1_cue_markov_12m` and `p1_cue_ark_12m`) and of `p3_twostep_all_linear` were not kept. Their `config.json` files on the lab host are authoritative. The [run script](https://github.com/noahsabaj/VP-VLA/blob/97007ad85819b75459a0bde13d0353f04c86cc71/experiments/ark_memory/run_yilab.sh) can start a new all-linear two-step arm. With `NAME_SUFFIX=_12m` it names the learned cue arm `p1_cue_ark_15pct_12m`, so it does not reproduce the archived name `p1_cue_ark_12m`.

### Results of the frozen rechecks

We verified [288 executions](rechecks/frozen.csv), comprising 224 blackout and 64 two-step attempts. Each row of the table below tests the model with its native routing on the same 16 blackout layouts per seed. The number of gradient updates differed substantially.

| Model | Updates | Blackout solved on iid16 | Blackout solved on iid31 |
| --- | ---: | ---: | ---: |
| Markov | 19,844 | 6 | 4 |
| Learned Ark | 9,044 | 0 | 1 |
| All linear | 9,541 | 2 | 1 |
| All key/value | 9,510 | 0 | 1 |
| Periodic | 9,484 | 0 | 2 |

For the same learned checkpoint on iid31, forcing every step through linear memory solved 0/16. Using key/value memory on every step solved 2/16. Forcing the first six frames to linear memory and retaining learned routing elsewhere solved 1/16. Storing only the first six frames in key/value memory and using linear recurrence thereafter solved 3/16. That last intervention gained two trials and lost none relative to the learned route, a paired difference of 12.5 points [0.0, 31.25]. This small result suggests a timing question and cannot establish a general benefit from early memory.

None of the 64 two-step executions completed both goals. This count includes repeated interventions on the same 16 layouts. Some attempts achieved one goal. In particular the learned two-step model reached each goal once on iid16, on different layouts. The low completion rate prevents a meaningful comparison of how well the models chain moves. The [per-arm summaries](rechecks/frozen.json) and [checkpoint fingerprints](rechecks/frozen_sources.json) retain every intervention.

## Early cue replay

The [cue replay protocol](../ark_memory/CUE_REPLAY.md) compares two versions of an identical history. In both historical 12-minute checkpoints, the gradient step in the saved weights is one higher than the step recorded at the beginning of the evaluation. The replay freezes the actual saved weights and records their fingerprints. It measures command sensitivity and external decoding of the target. The [per-layout files](cue/) contain no video or model weights.

For the original 12-minute Markov control, changing the first five frames had zero effect at frames 12 and 30, as required. At frame 30, a held-out linear decoder could rank the earlier cue correctly for 41 of 48 paired Ark states (85.4%). Its commands changed by a median 0.33 mm against 0.99 mm when changing the diffusion seed, or 2.12 mm when flashing the cue at the end. Projected toward the requested plate, the mean command difference was +0.24 mm [0.13, 0.35] with the early cue and +1.30 mm [0.90, 1.73] with the late cue. At frame 12 the earlier cue instead produced a negative mean projection (−0.20 mm). These are common-history measurements on successful far-plate videos. A positive late projection is insufficient to establish that the robot can reach that plate.

## A shared pickup and two conflicting goals

All 16 recorded far-plate plans succeeded on replay. The initial recorded and simulated object positions matched. At handoff, all 128 assisted trials had raised the carrot more than 40 mm. The largest difference in lift height across conditions on any one layout was 0.011 mm after rounding up. Both models used the historical 12-minute checkpoints. No planner intervention was allowed after handoff.

| Policy | Marker | Near correct | Far correct | Wrong plate | Neither plate | Both requests solved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Markov | Early | 6/16 | 5/16 | 11/32 | 10/32 | 0/16 |
| Markov | Refreshed | 6/16 | 6/16 | 14/32 | 6/32 | 0/16 |
| Ark | Early | 4/16 | 1/16 | 4/32 | 23/32 | 0/16 |
| Ark | Refreshed | 8/16 | 1/16 | 4/32 | 19/32 | 0/16 |

With just the early marker, the Markov policy finished in the same destination category on both requests in all 16 layouts. Its 11 individual successes therefore provide no evidence of goal selection. Ark's gain with a reminder was 12.5 percentage points, with a paired interval of −3.1 to +28.1. The Markov gain was 3.1 points, with an interval of −9.4 to +15.6. All four extra Ark successes were on the near goal. The [144 trial records](rechecks/placement.csv) include all pickups and reference replays. The [summary](rechecks/placement.json) counts a success only when the requested physical plate held the carrot.

The original eight- and twelve-minute training procedures alternated the two requests while advancing the layout index. The same model never trained on both requests at a single index within one run. Success with planner help and a readable memory state left an important gap between retaining a signal and executing both corresponding actions.

### Could the same state support either placement?

We ran a [second control](../ark_memory/RETARGET.md) after seeing the learner results. It replays a successful recording and uses the known relative displacement of the plates to redirect the carry. It reached both goals on **16/16 layouts**. This gives a way to collect examples where only the requested destination and subsequent actions differ. It uses privileged information and cannot establish visual goal inference or generalization. The corresponding learner score was 0/16 for each checkpoint, both with and without a reminder.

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

## What the new runs learned

The four imitation runs and four cue runs completed every scheduled evaluation. No new probe changed model version during measurement. The [training log](training.csv), [autonomous evaluation outcomes](evaluation.csv), [training histories](runs.json) and [comparisons](comparisons.json) use the final scheduled checkpoints. We keep the earlier interrupted study in the historical record.

| Imitation run | Assisted successes / training episodes | Updates | Autonomous successes at minutes 0, 5, 10, 15, 20, 25, 30 |
| --- | ---: | ---: | --- |
| Live carrot | 308/347 | 25,116 | 0, 2, 6, 8, 11, 15, 11 |
| Live spoon | 216/352 | 24,767 | 0, 0, 2, 2, 4, 6, 8 |
| Batch online carrot | 311/360 | 9,000 | 0, 0, 2, 1, 9, 5, 12 |
| Offline carrot | 39/40 | 3,000 | One final probe, 0 |

Each autonomous probe uses 24 layouts without the teacher. Batch online ends one success ahead of live carrot, with a paired 95% interval of −25.0 to 33.3 percentage points. The offline arm has the fewest demonstrations and updates. Its name in the code comes from the planned comparison. The realized budgets differ considerably.

### Action prediction versus execution

We replayed 24 separate planner demonstrations at every checkpoint using identical input windows and sampling seeds. The [fixed-action protocol](../live_imitation/FIXED_ACTIONS.md) and [per-trajectory measurements](actions/) distinguish imitation error from successful manipulation.

| Run | Median translation error at 5 min | At 30 min | Trajectories improved |
| --- | ---: | ---: | ---: |
| Live carrot | 9.50 mm | 6.07 mm | 21/24 |
| Live spoon | 12.11 mm | 7.16 mm | 22/24 |
| Batch online carrot | 11.05 mm | 6.75 mm | 21/24 |

From minute 25 to 30 the live carrot learner loses four autonomous successes, but the median paired change in translation error is −0.18 mm [−1.72, 0.74]. This check gives little evidence that matching the teacher became worse. The offline learner reaches 8.51 mm on the fixed windows but completes none of its autonomous trials. Small logged action errors alone cannot establish that the policy can recover from its own earlier errors. Run `python -m experiments.live_imitation.fixed_actions --check` to recalculate the summaries.

### Can the command use an early cue?

Each eight-minute cue run tests two requests on the same eight layouts at its final evaluation. The learned-router checkpoint was also evaluated under four forced routing strategies. None of those interventions produced a successful placement. The independent [cue recordings](cue/) measure whether a marker seen in the first five frames changes later commands.

| Eight-minute run | Updates | Autonomous successes | Correct paired rankings at frame 30 | Median command change, early cue | Same cue refreshed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Markov | 8,250 | 2/16 | 50% (ties) | 0 mm | 11.04 mm |
| Learned Ark | 1,299 | 0/16 | 35/48 | 0.0067 mm | 8.12 mm |
| All linear | 1,443 | 0/16 | 33/48 | 0.0012 mm | 7.42 mm |
| All key/value | 1,446 | 0/16 | 35/48 | 0.0038 mm | 8.09 mm |

A decoder can recover the ordering of several pairs even when the command barely changes. For learned Ark the median change from resampling the diffusion noise is 4.61 mm. Its mean change projected toward the requested goal is −0.0017 mm [−0.0044, 0.0010] for the early cue. This is poor evidence of useful steering from memory. The run with the Markov model made many more updates in the same time, and the assisted training distributions differ. Comparing these final success rates cannot isolate a memory architecture effect.

### Can the destination be recovered without the opposite request?

The [single-history follow-up](../ark_memory/SINGLE_HISTORY.md) used 96 separate recordings to fit each linear readout, then 32 previously unused recordings for evaluation. On every layout the same actions and scene history are paired with either a near or a far cue. There are 64 individual requests. Single decodes just the final memory state. Difference subtracts the state obtained from those images without the initial marker. Visible decodes the state while the cue is present. The coordinate control receives the marker position directly.

| Frozen model | Single correct / 64 | Single both / 32 | Difference correct / 64 | Difference both / 32 | Visible correct / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Markov | 32 | 0 | 32 | 0 | 58 |
| Learned Ark | 37 | 5 | 47 | 18 | 42 |
| All linear | 36 | 5 | 51 | 19 | 45 |
| All key/value | 40 | 9 | 53 | 21 | 46 |

The learned Ark readout chooses the same destination for both requests on 27 of 32 layouts using a single history. Subtracting the no-marker state adds 15.6 percentage points of individual accuracy [3.1, 26.6]. It requires an extra state stream and the underlying unmarked images. Storing the two marker coordinates gives 64/64 correct decisions under this fixed camera geometry. It receives the requested location explicitly.

We also executed both **privileged** paths in the simulator for every test layout. The two paths both worked on 31 of 32 layouts. On layout 607 neither pickup reproduced the lift, so both failures remain in the evaluation. With this supplied executor, learned Ark's single-state choices would solve 36/64 requests and both requests on 5/32 layouts. Subtraction would give 46/64 and 18/32. Coordinates give 62/64 and 31/32. These numbers measure a readout connected to a recorded pickup and a privileged carry. The original learned policy cannot be credited with these successes.

The [state vectors, trial table and scores](history/) permit refitting with `python -m experiments.ark_memory.single_history --check`. A stronger future control would supply only the observed cue and test what remains useful after the camera moves. Compare a stored image location, a location transformed into robot coordinates and a recurrent state with identical access to observations.
