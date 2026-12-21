# Can a few RGB trials identify which unfamiliar requests to trust?

This secondary analysis was specified on December 20 after inspecting iid18, before the iid27 evaluations. It leaves [the four primary comparisons](PROTOCOL.md) unchanged. On iid18 the same policy solved 45/48 eggplant-on-plate trials and 0/48 can-on-towel trials. Treating every unfamiliar request alike could therefore discard useful behavior.

In a setting where the same instruction recurs, estimate policy competence from the first eight previously collected RGB policy trials for that instruction on iid18. Use a uniform Beta prior, giving (successes + 1) / (trials + 2). This is **adaptation with labeled experience**. Eight tasks require 64 successful or failed rollouts, one binary outcome per rollout. Use no planner outcomes for fitting. No replay or labels from iid27 enter the estimates.

Keep the task-free planner predictor and its language-feasibility gate fixed. For each novel request, choose the planner when its predicted probability is at least the adapted policy estimate and the geometric check F succeeds. Otherwise choose the learned policy. For requests with no calibration record, revert to G. Use the normalized instruction as the key, never the simulator task name or noise condition.

Report the difference from G on the same 256 layouts per depth condition on iid27, disaggregated by task, with paired intervals. Also show nested budgets of 2, 4, 16 and 32 probes. Eight is the reference budget regardless of which looks best. This analysis tests reuse of a fixed set of requests under changed layouts and sensing. It cannot support a claim of zero-shot generalization. Results are exploratory and carry no new formal hypothesis test.

## Sensitivity to which earlier examples were available

We added this check after seeing the first eight-example result on iid27. Keep those first examples as the original comparison. For sensitivity, hold each evaluation trial fixed and consider selecting a different uniform subset without replacement from the 48 earlier RGB outcomes per instruction. Draw the subsets independently across instructions. The same subset determines the estimate for every layout of a given request.

For budget b and H successes in the earlier 48 trials, the number of subsets with k successes is the product of the binomial coefficients choosing k from H and b−k from the other 48−H. For each k we compute exactly how many of the 32 new layouts of that task would be solved. Combine the counts over requests by convolution. This enumerates score frequencies without random subsampling, and the test compares a small instance with explicit enumeration. We report the mean, the central 95% of scores and the fractions above and below the original guard.

These are conditional distributions over past example choices. The new layouts, model and eight requests never change in this calculation. The ranges quantify sensitivity to calibration selection and have a different interpretation from paired intervals over the new layouts.

## Does calibration help select layouts within a request?

After observing the eight-trial result, we decomposed it on the same evaluation set. This comparison measures what the planner score contributes beyond choosing how often to switch on an instruction. Keep all geometry-forced switches intact. Among the remaining layouts for each normalized request, fix the number of additional switches made by the calibrated rule. Distribute those switches uniformly without replacement inside that request. This comparison requires that G and F made identical choices and that all requests have calibration histories. The code checks both conditions.

If the eligible trials contain W potential rescues, L potential losses and T ties, the number of ways to switch k times and realize w rescues and l losses is
`choose(W,w) × choose(L,l) × choose(T,k−w−l)`. Sum these counts by net gain and convolve the request-specific distributions. This gives the exact distribution for randomly assigning the same extra switches. It conditions on the observed outcomes, counts and requests. Its central range is descriptive, distinct from both the sensitivity to earlier labels and uncertainty about new layouts.

We also calculate a hindsight benchmark. After the same forced deferrals, choose whichever single controller solves more of the remaining layouts for each request. This benchmark uses the evaluation outcomes and cannot be deployed. Its gap from the calibrated score addresses a different question from shuffling a fixed switch budget. All these checks are exploratory.
