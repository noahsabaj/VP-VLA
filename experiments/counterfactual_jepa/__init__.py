"""Standalone reproduction and stress-test of arXiv:2611.24778 on SimplerEnv WidowX.

Tests JEPA residual reuse (y_cf(a') = y_obs + f(s, a') - f(s, a)) across four
diagnostic disturbance regimes, four action-chunk horizons h in {1, 3, 5, 10},
three representations (state physics oracle, frozen DINOv2-base, frozen SigLIP2-base),
1-shot hindsight planning recovery, and a test-time failure-mode detector probe.
"""
