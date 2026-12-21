# Does 30% valid depth also mean 30% accurate depth?

This test uses [ClearGrasp real images](https://sites.google.com/view/cleargrasp/real-world-dataset) from Sajjan et al. Their paired captures use a transparent object and a corresponding opaque replica. [Adhikari](https://arxiv.org/abs/2612.22514) studied wrong returns and missing values on these images. We ask how often the specific 30% gate from our simulator accepts a region without 30% verified depth support. The distinction between availability and accuracy matters for interpreting the near-perfect detection of complete simulated dropouts.

We chose this exploratory check after seeing the old simulation results, the first fresh harsh planner run and published sensor statistics. We specified its metrics on December 20 before computing gate outcomes on the real frames. We use no labeled images to choose the threshold and do no model fitting.

## Measurements

Use all real test and validation views in the authors' [test/validation archive](https://storage.googleapis.com/cleargrasp/cleargrasp-dataset-test-val.tar). Check the native resolution transparent and opaque depth channels and the authors' foreground masks. Keep cameras and splits separate. Measure the following on the full foreground mask in every frame. A mask may contain multiple objects.

* A return is valid when it is strictly between 0.001 and 2.0 meters, as in the controller. The gate accepts a frame if at least 30% of foreground pixels return valid depth.
* The reference is the opaque depth at the same coordinates. Count a valid return as supported if the reference is valid and the absolute discrepancy is at most 20 mm. This tolerance is an illustrative operating point. Also report 10, 30 and 50 mm.
* Bound the supported fraction by treating every valid return whose reference is invalid first as unsupported, then as supported. The denominator is always the entire region. Count accepted frames where even the upper bound falls short of 30%, and those where the lower bound falls short. Do not silently remove missing reference pixels. Both bounds are conditional on the validity and alignment of the recorded references.

## Sensitivity and scope

Repeat on masks eroded by two pixels as in the object localizer. Also evaluate individual 8-connected foreground components of at least 200 pixels to reduce the effect of pooling objects. These components can still contain several touching objects or fragments. Treat the area outside the mask and more than five pixels from its boundary as a background check on alignment and sensor disagreement. Give counts for these subsets without treating components or neighboring views as independent replicates.

We use annotated regions in place of a detector. These measurements do not test spatial planning, controller success or the plane correction, and they do not estimate how often this fault would occur on a deployed arm. The 30% check concerns availability and cannot by itself certify geometric accuracy.

## Could a stricter validity threshold fix this?

We added a retrospective check after plotting all three foreground sets. Keep the target criterion fixed at 30% agreement within 20 mm. Examine every attainable nonempty set from the rule that the valid fraction must reach a scalar cutoff. Sort exact integer ratios, retaining ties as a block. A cutoff below 30% can only add failures. Do not count rejection of all frames as a successful gate.

For the D415 and D435 test sets separately, for one shared cutoff on their pooled test frames and for the D435 validation data separately, report the following.

* Count accepted and unsupported frames at 30%, 50%, 70%, 90%, 95%, 99% and 100% validity.
* At the most favorable cutoff that accepts at least half the frames, what fraction of accepted frames still fail the support criterion?
* How many frames could a hindsight threshold accept if at most 10% or at most 25% of accepted frames were unsupported? Record zero when no nonempty set qualifies.

Optimize separately at both extremes of reference availability. Apply the half-coverage requirement only to the second check. The coverage and error levels are descriptive operating points. These are sample bounds on a class of rules. They do not establish generalization or specify safe thresholds for a robot.
