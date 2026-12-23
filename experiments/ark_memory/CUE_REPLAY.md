# Does a brief target marker still affect the policy after it disappears?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show cue-replay` prints.

This is a separate, exploratory test. Earlier autonomous two-plate evaluations sometimes failed without reaching **either** plate. Their binary success cannot distinguish forgetting the cue from difficulty moving the carrot. This diagnostic changes the marker alone while holding the observed video, state, past commands, task embedding and diffusion noise fixed.

## Recorded inputs

Take the first 48 successful far-plate planner demonstrations on iid100, in order of episode index starting at 300, with at least 31 frames and both plate masks visible at frame zero. Check that these indices were absent from the specific learner's training journal. The policy under study is trained from scratch. These recordings are part of the separate VLA-PL dataset, so this is unsuitable as a held-out VLA evaluation. We use one recording per layout. The robot always follows the recorded motion even when the policy would have issued a different command.

Generate two versions using the same cyan ring and dot as the live probe. Center one on the near plate and one on the far plate. Here centers come from the simulator's initial object masks to remove segmenter failures. Show the mark only at frames 0 through 4. Compare model responses on frame 4 (still visible), frame 12 and frame 30 (absent). Separately flash the mark on frames 26 through 30 as a positive control on exactly the same final image. Indices are zero-based. Reset recurrent state between sequences. Feed past recorded actions when a historical policy expects them.

## Measurements

- Run each frozen model in CPU evaluation mode with task ID zero. Draw eight diffusion candidates at zero DDIM eta using identical noise between the two cue conditions. Measure the root mean squared length of the change in the first two translation commands, in millimeters. Report the median across layouts for both the selected action and the full set of corresponding candidate actions. Measure the effect of changing only the diffusion seed as a scale reference. A different selected candidate can create a large change despite small changes in the candidate set.
- Test whether a fixed linear readout can distinguish the two target conditions. Use the final recurrent output, or the current visual embedding for a memoryless model. Assign both members of each layout pair to the same one of four folds, cyclically in layout order. Standardize on the training folds only and fit ridge regression on labels −1 and +1 with the linear kernel divided by feature dimension and a unit diagonal penalty. A pair counts as correct if the far cue scores above the near cue. Ties get half credit. Readout accuracy gauges information available to an external decoder. It does not measure correct action or task completion.
- A memoryless model should have exactly equal outputs after the mark vanishes. Repeat the analysis on the older 12-minute models and the four new short-run checkpoints separately. Historical checkpoint weights are loaded into the current compatible decoder, with strict checks on names and tensor shapes. Never pool these cohorts or the repeated frames as independent runs.

The replay covers one task geometry with a bias toward successful far-plate trajectories. Cue swaps are counterfactual interventions on the video. There is no ground-truth alternative action in the logs. This test does not determine whether an observed change moves toward the requested plate or would improve manipulation.

Run from a clean checkout on the lab host in the PyTorch environment. Use two matched draws, eight candidates in each, and a single CPU thread. The first command creates a private, reusable trace directory. Substitute the desired checkpoint run directories for the example historical pair in the second command.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.ark_memory.cue_replay --traces "$CACHE" --collect-from "$DATA_ROOT"
python -m experiments.ark_memory.cue_replay --traces "$CACHE" --out "$RESULTS" \
  --runs "$DATA_ROOT/ark_memory_runs/p1_cue_markov_12m" "$DATA_ROOT/ark_memory_runs/p1_cue_ark_12m"
```

The last evaluation checkpoint is identified by its probe tag. Training and replay IDs are checked for overlap. The per-layout CSV stores the two command-change measures, the changed-seed reference and the held-out ranking outcome. The summary records checkpoint, analysis and trace fingerprints. The actual recordings and weights remain on the host.

## Directional follow-up

After seeing the historical cue sensitivity, we added a descriptive directional check. The same recordings and fixed query times are used. For each pair, subtract the near-cued translation command from the far-cued command. Project this difference onto the unit horizontal vector from the near to the far plate, averaging the first two commands and matched noise draws. Positive values indicate relative motion toward the cued plate. We also report the corresponding mean over all candidates. Report means and descriptive 95% percentile intervals from 10,000 layout resamples with seed zero.

The recorded Bridge scene uses an arm base rotated by π around the vertical axis. The world and base horizontal axes therefore have opposite signs. On all 48 recordings, wrist and object displacement while the carrot was at least 4 cm above its starting height agreed more closely after that sign change. This coordinate check uses the recorded successful motion and never enters the model. The projection is a local measure of commanded translation. It cannot measure executed trajectories, eventual placement or behavior on an independently reached state.
