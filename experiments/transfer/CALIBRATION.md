# Can a few RGB trials identify which unfamiliar requests to trust?

This secondary analysis was specified on December 20 after inspecting iid18, before the iid27 evaluations. It leaves [the four primary comparisons](PROTOCOL.md) unchanged. On iid18 the same policy solved 45/48 eggplant-on-plate trials and 0/48 can-on-towel trials. Treating every unfamiliar request alike could therefore discard useful behavior.

In a setting where the same instruction recurs, estimate policy competence from the first eight previously collected RGB policy trials for that instruction on iid18. Use a uniform Beta prior, giving (successes + 1) / (trials + 2). This is **adaptation with labeled experience**. Eight tasks require 64 successful or failed rollouts, one binary outcome per rollout. Use no planner outcomes for fitting. No replay or labels from iid27 enter the estimates.

Keep the task-free planner predictor and its language-feasibility gate fixed. For each novel request, choose the planner when its predicted probability is at least the adapted policy estimate and the geometric check F succeeds. Otherwise choose the learned policy. For requests with no calibration record, revert to G. Use the normalized instruction as the key, never the simulator task name or noise condition.

Report the difference from G on the same 256 layouts per depth condition on iid27, disaggregated by task, with paired intervals. Also show nested budgets of 2, 4, 16 and 32 probes. Eight is the reference budget regardless of which looks best. This analysis tests reuse of a fixed set of requests under changed layouts and sensing. It cannot support a claim of zero-shot generalization. Results are exploratory and carry no new formal hypothesis test.
