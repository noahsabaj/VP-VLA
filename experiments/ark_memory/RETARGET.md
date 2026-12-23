# Can the same pickup support both endings?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show retarget` prints.

This positive control was added after the [assisted placement test](PLACEMENT.md). Neither checkpoint reached both requested goals on the same layout. All complete planner recordings in that test went to the far plate. We want to check whether one can construct a near-plate solution from the very same pickup.

Use exactly the original 16 prefixes and repeat the full recorded far trajectory. For the second request, keep each recorded command until handoff. Between handoff and the first gripper opening, rotate and scale the horizontal translation vectors so their sum changes by the recorded displacement from far plate to near plate. The Bridge arm's base is turned by half a turn, so the horizontal displacement changes sign between world and base coordinates. Split any transformed translation longer than 20 mm into equal substeps, splitting its axis-angle increment as well. Leave vertical displacement, gripper state and the final release and retreat unchanged in aggregate. Reject commands exceeding the simulator budget.

The intervention uses privileged positions from each recorded scene and a successful trajectory. It has no online perception, collision planning or corrective feedback. Use only in the simulator. Score both plate predicates after the same far-scene reset, check actual lift at handoff and report the number of layouts with both goals reached. This checks the feasibility of obtaining paired demonstrations. These layouts are evaluation examples for the earlier checkpoints and should stay outside any future training set used to compare on them.

## Observed outcomes

Both endings worked on all 16 layouts. The [trial records](../learning_results/rechecks/retarget.csv) include the achieved plate, handoff step, final duration and measured object rise. Every initial object position agreed with its recording, and the smallest measured lift was 40.47 mm. The verifier compares both sets of prefix hashes, layout indices and handoff steps against the [assisted learner records](../learning_results/rechecks/placement.csv).

Run `scripts/gpu0.sh retarget --data "$DATA_ROOT" --out "$RUNS_DIR/retarget"` on the pinned simulator host. Export the resulting snapshot with `python -m experiments.ark_memory.rechecks retarget --root "$SNAPSHOT/iros27/retarget"`. Omit the last two arguments to verify the compact tables. The complete planner replay and the redirected path use the same far-scene task ID. Its default success bit always denotes the far goal. The verifier scores the two measured plate predicates for the actual requested target.
