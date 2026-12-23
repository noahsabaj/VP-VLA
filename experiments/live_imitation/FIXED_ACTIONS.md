# Fixed action checks on the live checkpoints

We added this exploratory diagnostic after observing the seven autonomous evaluation points for the first live carrot learner. The final count fell from 15 to 11 successes on 24 layouts. With only those outcomes one cannot tell whether matching the teacher also got worse. The definitions below precede the action comparisons. No probe selects a checkpoint or changes training.

* **Early replay.** From the actual final buffer take the first 24 successful episodes with at least four eligible starts of a complete five-action chunk. Verify episode order, intervention masks and that these episodes had all entered replay by the first post-training probe. Eligibility means the data were available for training. The stochastic optimizer need not have seen each sampled window.
* **Separate demonstrations.** Use the first 24 successful archived planner episodes for the same task in iid100 indices 600 through 699. Reject overlap in episode IDs with any training rollout. They were collected independently of these scratch learners. Report their identities and check that every carrot model sees the same archive inputs. These are video-decoded teacher observations. The early replay images are stored directly in the buffer, and interventions may start from states reached by the learner. The two levels of error are not directly comparable.
* For each trajectory select four action windows at the midpoints of the four quartiles of eligible start positions. Freeze the RGB frame, gripper state, other proprioception and five target actions. Reuse their diffusion seeds for every checkpoint. Recompute the training denoising loss with eight fixed draws per window in CPU evaluation mode. Separately sample eight candidates with deterministic DDIM updates. As in the deployed scheme select one chunk and compare its first two translations to the teacher in millimeters. Record gripper command mismatches too.
* Average denoising loss across demonstrations. Report median per-demonstration RMS translation error. Use the autonomous probe's scheduled successes as the separate closed-loop outcome. A different action can also accomplish the task. The probe uses CPU arithmetic and frozen observations without any environment transitions.

The training buffer grows, the sampling distribution changes, and there is only one run per condition. These curves can show whether fitting a fixed slice and succeeding in the simulator move together. They cannot by themselves establish grokking or epoch-wise double descent.

## Reproduction

From the lab checkout with the original replay buffers and archive, run the following once per arm. The example uses the live carrot model. Other run names are `live_spoon`, `batch_online_carrot` and `offline_matched_carrot`. The full replay checkpoint goes through the restricted PyTorch reader with the NumPy array types used by this project. Use your own recorded checkpoints. A full buffer can require several GiB of CPU memory.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$STARVLA_PYTHON" -m experiments.live_imitation.fixed_actions \
  --data "$DATA_ROOT" --run live_carrot --out "$RUNS_DIR/actions"
```

The recorded runs need no conversion. Runs made after commit `97007ad` store the replay buffer as tensors, which this script cannot read. Copy such a run to `$DATA_ROOT/iros27/live/` and convert the checkpoint of the copy first:

```python
import torch

path = "checkpoints/latest.pt"  # in the copied run folder
saved = torch.load(path, map_location="cpu", weights_only=True)
saved["buffer"] = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in saved["buffer"].items()}
torch.save(saved, path)
```

After verifying the exported files against the originals, put the CSV and JSON pairs in `experiments/learning_results/actions/` and run `python -m experiments.live_imitation.fixed_actions --check`. This checks the learner journal, checkpoint update numbers and trial identities against the live-history export. A descriptive follow-up compares the final archive errors with the first trained probe and the preceding probe, taking a difference of medians and resampling 24 trajectories jointly 10,000 times with seed zero. We added these intervals after viewing the first carrot curve.
