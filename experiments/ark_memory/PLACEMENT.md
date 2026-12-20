# Does displaying a stored target again help after pickup?

This is an exploratory simulation experiment following the command-direction analysis. Its outcomes are separate from the paper's four primary transfer tests. The earlier two-plate learners rarely reached either plate. To distinguish a pickup bottleneck from a destination-choice problem, supply the same recorded planner pickup before every policy rollout.

## Fixed intervention

Use the archived 12-minute Markov and Ark checkpoints from the [matched history study](CUE_REPLAY.md). Select the first 16 successful far-plate planner demonstrations with both initial plate masks, a recorded carrot lift of at least 40 mm, and iid100 indices from 160 through 299 inclusive. These indices are separate from the cue replay (300 and up). Check every selected index against both training logs. They are part of the separate VLA-PL training archive. This exercise is restricted to the scratch learners.

For each layout reset the same far-plate simulation for both requests. Reuse the same position, orientation, arm prefix and diffusion noise. The simulator logs both destination predicates on this task. Score the requested predicate, the other predicate and neither separately. The simulator's original success bit always means far. Both controllers get task ID zero and no instruction text.

Replay recorded actions up to the first frame in which the source rose 40 mm. Supply the usual RGB frames and proprioception throughout. Then allow the policy to control the arm until the normal 120-step budget ends, without further assistance. Flash a cyan marker at the requested plate center for frames zero through four. The intervention repeats the same marker for five frames from handoff. The comparator receives only the initial cue. Use mask centroids from the recorded initial frame in both conditions. This uses privileged information and a recorded successful prefix. It does not estimate end-to-end success using camera-based perception.

Run all four conditions on both models, yielding 128 assisted rollouts. Also replay the 16 complete planner commands as a positive control for the saved prefixes. Record the actual source height at the handoff, the initial layout discrepancy and the final outcomes. Keep trials with missed pickups. Report success for both conflicting requests on the same layout and the paired gain from refreshing the cue, grouping the two requests by layout. These are descriptive checks. Goal geometry, planner coverage and sampling variation limit generalization.
