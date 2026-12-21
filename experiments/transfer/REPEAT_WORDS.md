# Does a paraphrase change which layouts the robot solves?

We designed this exploratory follow-up after seeing the original iid27 RGB results. Both instruction sets gave 96 successes in 128 episodes, with 10 gains and 10 losses. Those changes could come from ordinary variation in the rollout pipeline. Re-run the same four tasks, layouts and configurations under the original code revision and checkpoint. Reverse the order of instruction sets for the two additional runs. There is no new tuning, and these repeats do not enter the original transfer comparisons.

For each layout, denote the standard outcomes by A and A′ and the synonym outcomes by B and B′. Count failures and successes as zero and one. Compare the average disagreement over all four cross-wording pairs with the average over the two same-wording pairs. For one layout their difference is

```
[(A−B)² + (A−B′)² + (A′−B)² + (A′−B′)²] / 4
    − [(A−A′)² + (B−B′)²] / 2
  = (A−B)(A′−B′).
```

The right side counts a repeated difference in the same direction as +1, a reversed difference as −1 and anything else as zero. Its mean can be negative. Under independent repeated executions of each pair with stable success probabilities, it estimates the average squared change in success probability. That interpretation is conditional. These simulations reuse model weights, seeds and a shared machine. The observed contrast is descriptive, even when the independence assumption fails.

Report both direction counts in each pass, both marginal success rates, within- and cross-wording disagreement and the difference in percentage points. Give a paired percentile interval for the contrast with 10,000 bootstrap draws of the 32 layout indices and seed zero, keeping all four tasks for an index together. Include per-task counts. The robot's language system also generates visual prompts. A consistent difference would implicate the whole pipeline, without isolating semantic understanding in the action head.
