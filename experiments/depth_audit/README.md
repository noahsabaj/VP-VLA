# Real sensor check

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show camera-audit` prints.

The test asks how often our 30% depth gate would accept a region with insufficient accurate returns. It uses paired recordings from the ClearGrasp project, with annotated masks. Each recording of a transparent object has a reference capture in which an opaque replica occupies the same position. We apply the simulator rule at the original camera resolution. The [protocol](PROTOCOL.md) specifies the decision, reference uncertainty and sensitivity checks.

## Results

![Each point gives the valid fraction and the upper bound on the accurate fraction in one annotated foreground region. Orange triangles pass the threshold but miss the accuracy criterion.](support.png)

The gate would accept 82 of 113 test frames. In **51 to 61 of the 82**, fewer than 30% of the region's pixels agreed with the paired reference within 20 mm. Even allowing a 50 mm discrepancy leaves at least 20 accepted test frames below that coverage. These ranges come from unresolved reference pixels. They are not confidence intervals.

| Camera and split | Frames | Accepted | Below required coverage at 20 mm | After two-pixel erosion | Background |
| --- | ---: | ---: | ---: | ---: | ---: |
| D415 test | 90 | 59 | 43–52 of 59 | 44–52 of 59 | 0 of 90 |
| D435 test | 23 | 23 | 8–9 of 23 | 8–9 of 23 | 0 of 23 |
| D435 validation | 173 | 147 | 93–100 of 147 | 92–97 of 144 | 0 of 173 |

The result also appears at the scale of connected regions. Of 180 accepted components in the combined test frames, 93–112 fell below 30% agreement at 20 mm. The component analysis does not identify individual objects reliably when they overlap. Erosion reduces boundary effects but cannot correct misregistration between captures. All estimates use annotated regions and include the transparent objects' surroundings only for the separate background check. The experiment provides no estimate of robot task success.

A validity check recognizes conspicuous holes. These recordings show why it is also worth checking whether repeated depth readings or a second view support the geometry. That is a separate test to run on a calibrated arm.

## Would a stricter threshold work?

Raising the cutoff to 50% validity leaves 26 of 113 test frames, with 3–8 accepted regions still below the agreement criterion. A 70% cutoff has zero observed failures but accepts only ten frames, all from the D435. That apparent improvement also changes the camera mix.

We checked every possible cutoff after seeing the original result. The table shows the smallest fraction of unsupported regions among rules that accept at least half of each sample. The final column instead limits the unsupported share to 10% and reports the largest attainable count. In each case the cutoff can be chosen in hindsight and can differ between the two assumptions about missing reference depth.

| Sample | Frames | Best rate if unknown returns agree | Best rate if they disagree | Most accepted at ≤10% failures |
| --- | ---: | ---: | ---: | ---: |
| D415 test | 90 | 30/46 | 38/45 | 0–10 |
| D435 test | 23 | 0/14 | 1/14 | 14–15 |
| Test, one common cutoff | 113 | 27/57 | 36/57 | 14–24 |
| D435 validation | 173 | 36/87 | 41/87 | 13–14 |

Even granting all unresolved returns the benefit of the doubt, every shared cutoff that retains half of these test frames leaves at least 27/57 (47.4%) of accepted regions below the criterion. The D435 results differ sharply between validation and test. These measurements use fixed recordings and annotated regions. They do not rank the two cameras.

Run `python -m experiments.depth_audit.thresholds` to verify [all operating points](thresholds.json) including the 25% failure limit. The sweep sorts exact fractions and keeps ties together.

## Reproduce the counts

The [per-region counts](results/support.csv) contain sufficient statistics for reconstructing the [summary](results/summary.json). Verify them with `python -m experiments.depth_audit.cleargrasp` on CPU. To independently extract the same counts from the authors' original data, download the 1.81 GB evaluation archive. The script checks its SHA-256 before reading the named camera channels. Use an OpenCV build with OpenEXR support. No training data, inference model or GPU is needed.

```bash
mkdir -p output/cleargrasp
curl -fL 'https://storage.googleapis.com/cleargrasp/cleargrasp-dataset-test-val.tar?generation=1582472522833776' \
     -o output/cleargrasp/evaluation.tar
OPENCV_IO_ENABLE_OPENEXR=1 python -m experiments.depth_audit.cleargrasp \
    --archive output/cleargrasp/evaluation.tar --out output/cleargrasp/check
diff -ru experiments/depth_audit/results output/cleargrasp/check
```

The [official evaluator](https://github.com/Shreeyak/cleargrasp/blob/master/eval_depth_completion/eval_depth_completion.py) identifies the raw transparent capture and the opaque reference. We use the red channel of each EXR. The `returned` column counts valid raw pixels. The `unknown` column counts valid raw pixels without a usable reference. `within_20`, for example, counts measured pixels within 20 mm of their paired reference. A lower bound on the number of unsupported acceptances gives every unknown pixel the benefit of the doubt. The upper bound counts none of those pixels as verified. The binary comparisons use integer arithmetic to include exactly 30%.

The data come from [Sajjan et al., ClearGrasp (ICRA 2020)](https://arxiv.org/abs/1910.02550), via the [real-world dataset page](https://sites.google.com/view/cleargrasp/real-world-dataset). [Adhikari, Diagnosing Silent Depth Failures on Transparent Objects (2026 preprint)](https://arxiv.org/abs/2612.22514) studies error direction and pixel-level reliability on these and other recordings. Our outcome is a decision by one fixed coverage rule. We computed these results directly from the paired files.

## From camera error to a controlled manipulation test

A separate [simulation study](TRANSFER.md) assigned empirical error patterns to 112 new layouts. Under the measured gaps and signed discrepancies, the raw planner solved 86, plane correction solved 90 and the RGB policy solved 31. A replay that allows repair before switching improves from 74 to 88. Ten of those 14 gains come from changing the decision to switch. The remaining four come from the improved center estimate. This experiment transplants camera errors into a simulator. No physical robot trials are included.
