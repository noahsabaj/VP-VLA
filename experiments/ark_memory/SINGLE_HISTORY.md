# Can one history identify a remembered destination?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show single-history` prints.

The first cue experiment asked a decoder to rank the two histories of a layout. It could succeed by detecting a tiny change between the two states. A controller normally sees only one request. This follow-up asks whether a frozen state can identify that request by itself and whether a second pass over the same images without the marker helps. We specified this study after the first direction and assisted placement results, before measuring the new cohorts.

## Data

Use the first 96 qualifying far-plate planner recordings from iid100 indices 410 through 599 in order for training a linear readout. Reserve the first 32 qualifying recordings from indices 600 through 699 as the test set. Require the same successful recording, marker visibility and 40 mm lift conditions as the [placement test](PLACEMENT.md), a handoff after the initial five cue frames and a valid [redirected command sequence](RETARGET.md). Check the training logs of each scratch learner for overlap with both sets. The earlier 16 placement scenes and 48 cue recordings are excluded. Each new recording contributes the same visual and proprioceptive history twice with different requested destinations. Use a shared task embedding.

## Predictors

Freeze the final evaluation checkpoint for each of the four new eight-minute cue arms. The comparison of interest is the learned Ark router. For each input, present the marker only on frames 0 to 4. Predict near or far at the first recorded handoff, before executing any goal-specific command. Fit the following independent ridge readouts on the training split only.

* **Single history** uses the state at handoff, with no comparison to the other request.
* **Cue difference** uses the same state minus a state computed by replaying the same images, poses and previous actions with the initial marker omitted. This needs a second memory stream and access to the unmarked image behind the synthetic overlay. It never uses the other destination's cue at inference.
* **Visible** uses the frozen state at frame 4, when the cue is still present.
* **Coordinates** keeps the original two normalized marker coordinates in an explicit register, bypassing the frozen model. This control has direct access to the supplied location. It bounds what the fixed camera layout can make possible with a simple external memory.

Use the same training-only standardization and dual ridge estimator as the original [paired ranking probe](CUE_REPLAY.md). Scale the linear kernel by feature count and use a unit ridge penalty. Predict far for scores strictly above zero and near otherwise. Measure accuracy on the 64 individual requests and count the 32 layouts on which both predictions are correct. Also report both wrong, equal decisions, and within-layout ranking with half credit on ties. Compare the paired change in correct decisions per layout, resampling the 32 layouts together with 10,000 draws and seed zero. These are descriptive analyses.

## Separating memory from execution

On every test layout, execute both physical continuations in the simulator as a feasibility check. These are privileged paths based on previously successful recordings. The readout chooses one of the two paths on each request. Use both measured plate predicates for the selected path, even if that path misses its designated target. This measures what the decoded decision could do with a supplied executor. It does not measure an autonomous pickup or the original diffusion policy. Keep all failed trials. No exposure to the test outcomes enters fitting.

## Reproduction

Set `DATA_ROOT` to the lab data root and `NEW` to a separate folder outside the code checkout. With the recorded checkpoints, run these commands in a pinned checkout. Each CPU replay keeps only the frozen state vectors needed to refit the probes, the normalized marker coordinates, and file fingerprints.

```bash
for arm in p1_cue_markov p1_cue_ark_15pct p1_cue_linear_0pct p1_cue_allkv_100pct; do
  CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$STARVLA_PYTHON" -m experiments.ark_memory.single_history \
    --data "$DATA_ROOT" --run "$arm" --out "$NEW/features" || exit 1
done
scripts/gpu0.sh retarget --history --data "$DATA_ROOT" --out "$NEW/execution"
python -m experiments.ark_memory.single_history --paths "$NEW/execution" --out "$NEW/features"
```

Recheck the compact output with `python -m experiments.ark_memory.single_history --check --out "$NEW/features"`. The paired histories share exactly the same observations after the initial marker. If the training features match for every pair, the true ridge solution is identically zero because the signed labels cancel. We resolve this case exactly to keep floating point rounding from deciding ties.
