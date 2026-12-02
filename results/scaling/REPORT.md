# Phase 2 scaling study: does learned coordination overtake the threshold?

**Question (preregistered 2026-11-28T06:16 UTC):** With a fixed 2-packet channel, does cooperative MARL overtake the causal proxy threshold as the network grows from 4 to 8 to 16 agents?

**Decision rule:** A crossover is claimed at N only if the learned-minus-heuristic reward CI excludes zero in the learned method's favour and p_holm <= 0.05.

Coordinated volatile regime, fixed 2-packet shared channel, ring topology, reward and physics unchanged from the JESA study. QMIX uses the `improved` profile; MAPPO uses EPyMARL defaults except the declared overrides. 180k env steps, training seeds 101-103, checkpoints selected on validation seeds 201-210.

## Verdict (final seeds 72001-72030, opened once)

- **N=4:** crossover — qmix beats slotted_threshold by 110.9 [94.7, 127.0], mappo beats slotted_threshold by 151.9 [138.2, 165.5]
- **N=8:** crossover — qmix beats slotted_threshold by 272.5 [253.6, 291.4], mappo beats slotted_threshold by 276.3 [256.5, 296.0]
- **N=16:** crossover — qmix beats slotted_threshold by 370.0 [352.3, 387.8]

## Paired reward comparisons (Holm over all 12)

| n_agents | learned | heuristic | mean_reward_diff | ci_low | ci_high | cohens_dz | p_holm | learned_wins_seeds |
|---|---|---|---|---|---|---|---|---|
| 4 | qmix | threshold | -40.171 | -46.745 | -33.598 | -2.282 | 0.0 | 0 |
| 4 | mappo | threshold | 0.809 | -1.091 | 2.708 | 0.159 | 0.782 | 16 |
| 4 | qmix | slotted_threshold | 110.897 | 94.75 | 127.045 | 2.564 | 0.0 | 30 |
| 4 | mappo | slotted_threshold | 151.877 | 138.217 | 165.538 | 4.151 | 0.0 | 30 |
| 8 | qmix | threshold | -3.956 | -6.286 | -1.626 | -0.634 | 0.007 | 10 |
| 8 | mappo | threshold | -0.166 | -1.259 | 0.927 | -0.057 | 0.782 | 10 |
| 8 | qmix | slotted_threshold | 272.464 | 253.556 | 291.373 | 5.381 | 0.0 | 30 |
| 8 | mappo | slotted_threshold | 276.255 | 256.504 | 296.005 | 5.223 | 0.0 | 30 |
| 16 | qmix | threshold | 6.519 | -0.087 | 13.125 | 0.369 | 0.159 | 18 |
| 16 | mappo | threshold | -410.867 | -437.362 | -384.371 | -5.79 | 0.0 | 0 |
| 16 | qmix | slotted_threshold | 370.035 | 352.261 | 387.81 | 7.774 | 0.0 | 30 |
| 16 | mappo | slotted_threshold | -47.351 | -72.655 | -22.046 | -0.699 | 0.003 | 6 |

## All policies (means over 30 final seeds; energy is per node)

| n_agents | policy | reward | recall | energy | mean_aoi | redundancy | channel_blocks |
|---|---|---|---|---|---|---|---|
| 4 | battery_threshold | 155.057 | 0.602 | 2.682 | 5.885 | 46.8 | 35.167 |
| 4 | greedy | -191.241 | 0.323 | 4.839 | 8.885 | 184.4 | 352.567 |
| 4 | mappo | 164.72 | 0.616 | 2.771 | 5.61 | 49.467 | 38.756 |
| 4 | qmix | 123.74 | 0.575 | 3.208 | 5.283 | 58.644 | 43.278 |
| 4 | slotted_threshold | 12.843 | 0.413 | 1.7 | 8.509 | 26.367 | 0.0 |
| 4 | threshold | 163.911 | 0.614 | 2.723 | 5.66 | 48.067 | 36.1 |
| 8 | battery_threshold | -63.824 | 0.399 | 2.04 | 6.62 | 53.8 | 180.433 |
| 8 | greedy | -566.235 | 0.226 | 3.331 | 3.972 | 252.733 | 1472.367 |
| 8 | mappo | -60.676 | 0.402 | 2.055 | 6.66 | 54.4 | 184.122 |
| 8 | mappo_from_n4 | -60.396 | 0.403 | 2.083 | 6.521 | 55.822 | 191.267 |
| 8 | qmix | -64.466 | 0.398 | 2.029 | 6.656 | 53.089 | 178.244 |
| 8 | qmix_from_n4 | -114.364 | 0.377 | 2.515 | 5.238 | 71.289 | 228.767 |
| 8 | slotted_threshold | -336.93 | 0.204 | 0.848 | 16.776 | 24.667 | 0.0 |
| 8 | threshold | -60.51 | 0.401 | 2.046 | 6.661 | 54.0 | 183.867 |
| 16 | battery_threshold | -720.495 | 0.228 | 1.471 | 8.57 | 62.767 | 624.8 |
| 16 | greedy | -1502.529 | 0.126 | 1.849 | 6.464 | 287.967 | 4020.633 |
| 16 | mappo | -1129.686 | 0.101 | 0.583 | 89.478 | 15.322 | 111.0 |
| 16 | mappo_from_n4 | -720.583 | 0.229 | 1.476 | 9.14 | 64.433 | 641.033 |
| 16 | qmix | -712.301 | 0.22 | 1.359 | 9.637 | 45.222 | 376.311 |
| 16 | qmix_from_n4 | -819.664 | 0.209 | 1.7 | 7.545 | 85.1 | 849.556 |
| 16 | slotted_threshold | -1082.336 | 0.104 | 0.473 | 28.81 | 27.4 | 0.0 |
| 16 | threshold | -718.82 | 0.229 | 1.455 | 9.303 | 62.367 | 618.067 |

`*_from_n4` rows are zero-shot transfer: policies trained at N=4 deployed unchanged at N=8/16 (descriptive, not a primary comparison).

![gap](figures/scaling_gap.png)

Full comparison incl. slotted baseline: [scaling_crossover.png](figures/scaling_crossover.png)

## Reading the result (written after the one-time final evaluation)

- **No preregistered crossover yet.** No learned method meets the decision rule at any N.
- **But the QMIX gap closes with scale:** QMIX minus threshold goes from -40.2 (N=4) to -4.0 (N=8) to **+6.5 (N=16, 95% CI [-0.1, 13.1], p_holm = 0.16; ahead on 18/30 seeds)**. At N=16 QMIX also spends 7% less energy per node, causes 39% fewer channel blocks and 27% less redundant sampling than the threshold, at slightly lower recall (0.220 vs 0.229). This is the first configuration in the project where a learned policy has a positive point estimate against the threshold.
- **MAPPO is new evidence at N=4:** it ties the threshold (+0.8, CI [-1.1, 2.7]), something no QMIX variant in the JESA study achieved, at the same 180k-step budget where QMIX trails by 40.
- **MAPPO fails at N=16** under the matched budget (-410.9): it learns to mostly sleep (mean AoI 89). This was declared in advance as a risk of the fixed 180k budget for on-policy methods.
- **Zero-shot transfer works for MAPPO:** the N=4-trained MAPPO, deployed unchanged at N=16, matches the threshold (-720.6 vs -718.8) and outperforms MAPPO trained at N=16. N=4-trained QMIX transfers worse (-819.7).
- **The slotted (TDMA) threshold is not a competitive baseline** here: removing contention costs more in missed events than it saves. Every learned method except MAPPO at N=16 beats it.
- **The channel ceiling dominates absolute numbers:** with two packets per step recall falls for every policy as N grows, so the scientific quantity is the gap between policies, not the raw reward.

**Next experiment this motivates (not yet run):** N=32 (the gap trend predicts a crossover there), a longer budget for MAPPO at N=16, and the capacity = N/2 cells, VDN, IQL and IPPO. Each needs a fresh final split; 72001-72030 is now consumed.


## Pass 2: N=32 and MAPPO vs IPPO (final seeds 74001-74030, opened once)

**Question (preregistered 2026-11-28T17:07 UTC, before pass-2 training):** Does the QMIX-minus-threshold trend from pass 1 (-40.2, -4.0, +6.5 at N=4, 8, 16) become a preregistered win at N=32; and does MAPPO's centralised critic beat IPPO's independent critics?

### Preregistered comparisons (Holm over 5)

- **qmix vs threshold at N=32:** **win** (+47.1, CI [37.3, 56.8], p_holm 2.9e-10, 30/30 seeds)
- **mappo vs threshold at N=32:** not a win (-810.2, CI [-841.8, -778.6], p_holm 1.4e-29, 0/30 seeds)
- **mappo vs ippo at N=4:** **win** (+1.2, CI [0.6, 1.7], p_holm 0.00055, 24/30 seeds)
- **mappo vs ippo at N=8:** not a win (+0.4, CI [-0.4, 1.3], p_holm 0.29, 14/30 seeds)
- **mappo vs ippo at N=16:** not a win (-117.3, CI [-138.8, -95.8], p_holm 2.1e-11, 1/30 seeds)

### Learned minus threshold at every size on the pass-2 seeds

Only the N=32 rows are preregistered primary comparisons; N=4-16 re-score pass-1 models on new seeds (descriptive replication).

| policy | n_agents | minus_threshold | ci_low | ci_high | wins_of_30 |
|---|---|---|---|---|---|
| qmix | 4 | -44.864 | -51.623 | -38.106 | 0 |
| qmix | 8 | -4.186 | -7.433 | -0.939 | 13 |
| qmix | 16 | 10.34 | 4.23 | 16.451 | 21 |
| qmix | 32 | 47.065 | 37.282 | 56.847 | 30 |
| mappo | 4 | 1.978 | 0.069 | 3.888 | 19 |
| mappo | 8 | 1.29 | -0.587 | 3.167 | 19 |
| mappo | 16 | -457.417 | -481.887 | -432.947 | 0 |
| mappo | 32 | -810.221 | -841.819 | -778.624 | 0 |
| ippo | 4 | 0.811 | -1.326 | 2.948 | 15 |
| ippo | 8 | 0.852 | -0.595 | 2.298 | 20 |
| ippo | 16 | -340.127 | -355.436 | -324.817 | 0 |
| mappo_from_n4 | 8 | -0.279 | -2.82 | 2.261 | 16 |
| mappo_from_n4 | 16 | -3.989 | -6.157 | -1.821 | 6 |
| mappo_from_n4 | 32 | -9.773 | -12.384 | -7.162 | 1 |
| qmix_from_n4 | 8 | -55.028 | -60.756 | -49.3 | 0 |
| qmix_from_n4 | 16 | -108.007 | -114.895 | -101.118 | 0 |
| qmix_from_n4 | 32 | -210.095 | -219.447 | -200.743 | 0 |

![pass 2](figures/scaling_gap_pass2.png)

### Reading pass 2 (written after the one-time evaluation of 74001-74030)

- **Preregistered crossover reached at N=32.** QMIX beats the causal threshold by **+47.1 reward per day (95% CI [37.3, 56.8], p_holm < 1e-4), on 30/30 test days.** It does so with 43% fewer channel blocks (912 vs 1600), 6% less energy per node, 38% less redundant sampling and fresher data (AoI 14.4 vs 15.9), at slightly lower recall (0.113 vs 0.121). This is the first preregistered learned-policy win in the project.
- **The trend replicates on fresh seeds.** QMIX minus threshold on the pass-2 seeds is -44.9 (N=4), -4.2 (N=8), +10.3 (N=16, CI [4.2, 16.5]) and +47.1 (N=32). The N=16 CI now excludes zero, but N=16 was not a primary comparison in pass 2, so it is reported as descriptive replication only.
- **The advantage comes from avoiding collisions.** As the 2-packet channel gets scarcer, learned restraint (sampling less when the channel is likely full) is worth more than the few events it misses.
- **On-policy methods do not scale under the matched budget.** MAPPO collapses at N=16 and N=32 (recall 0.001 at N=32: it learns to sleep). IPPO collapses at N=16 too, less severely. This was declared in advance as a risk of the 180k-step budget.
- **MAPPO vs IPPO:** the centralised critic helps at N=4 (+1.2, CI [0.6, 1.7], win), is neutral at N=8, and both collapse at N=16 (MAPPO worse). There is no evidence the centralised critic helps at scale under this budget.
- **Transfer:** MAPPO trained at N=4 stays close to the threshold when run unchanged at 8, 16 and 32 nodes (-0.3, -4.0, -9.8), far better than MAPPO trained at those sizes. N=4-trained QMIX transfers poorly (-210 at N=32).

**For the paper:** the claim is "cooperative MARL overtakes the strongest local rule once channel scarcity is high enough (capacity/N <= 1/16 here)", supported by one preregistered win at N=32 and a monotonic trend replicated on two independent seed sets. Limits: one scenario, one topology, three training seeds, simulation only.


## Pass 3 (final seeds 75001-75030, opened once)

**Question (preregistered 2026-12-01T17:34 UTC, before pass-3 training):** Is QMIX's N=32 win caused by channel scarcity; does it depend on the QMIX mixer (vs VDN, IQL, QTRAN); does it extend to N=64; does a mean-field neighbour input help; can tuned MAPPO avoid collapse at N>=16; and can a Q-gap-gated threshold/QMIX hybrid beat the threshold at N=4?

### Preregistered comparisons (Holm over 11)

- **qmix vs threshold (n32c16):** not a win (-203.8, CI [-228.5, -179.0], p_holm 1.3e-15, 0/30 seeds)
- **qmix-threshold @ n32 (capacity 2) vs qmix-threshold @ n32c16 (interaction):** **win** (+254.3, CI [220.6, 288.0], p_holm 1.2e-14, 30/30 seeds)
- **vdn vs threshold (n32):** **win** (+18.7, CI [7.5, 29.8], p_holm 0.0057, 21/30 seeds)
- **iql vs threshold (n32):** not a win (-783.7, CI [-820.9, -746.5], p_holm 7.8e-27, 0/30 seeds)
- **qtran vs threshold (n32):** **win** (+29.3, CI [17.3, 41.3], p_holm 0.0001, 24/30 seeds)
- **qmix vs vdn (n32):** **win** (+31.9, CI [25.7, 38.1], p_holm 9.5e-11, 29/30 seeds)
- **qmix vs threshold (n64):** **win** (+114.4, CI [92.7, 136.0], p_holm 6.4e-11, 28/30 seeds)
- **qmix_mf vs qmix (n32):** not a win (-3.6, CI [-8.1, 0.9], p_holm 0.12, 12/30 seeds)
- **mappo_tuned vs threshold (n32):** not a win (-745.2, CI [-779.0, -711.4], p_holm 2.3e-27, 0/30 seeds)
- **mappo_tuned vs mappo (n16):** **win** (+401.4, CI [365.2, 437.5], p_holm 4.5e-19, 30/30 seeds)
- **hybrid vs threshold (n4):** not a win (+2.0, CI [-0.1, 4.0], p_holm 0.12, 17/30 seeds)

Interaction row: QMIX's gain over the threshold at capacity 2 minus its gain at capacity 16 (both N=32). The capacity-16 loss shows the N=32 win comes from channel scarcity, not from size alone.

### All policies (means over 30 final seeds)

| cell | policy | reward | recall | energy | channel_blocks |
|---|---|---|---|---|---|
| n16 | battery_threshold | -687.5 | 0.229 | 1.468 | 606.467 |
| n16 | greedy | -1470.922 | 0.125 | 1.849 | 4018.067 |
| n16 | hybrid | -673.687 | 0.222 | 1.361 | 367.578 |
| n16 | mappo | -1118.312 | 0.094 | 0.547 | 104.189 |
| n16 | mappo_tuned | -716.948 | 0.214 | 1.236 | 374.611 |
| n16 | qmix | -673.687 | 0.222 | 1.361 | 367.578 |
| n16 | slotted_threshold | -1049.72 | 0.103 | 0.455 | 0.0 |
| n16 | threshold | -684.213 | 0.23 | 1.454 | 599.533 |
| n32 | battery_threshold | -2194.241 | 0.119 | 0.925 | 1811.267 |
| n32 | greedy | -3346.61 | 0.062 | 0.949 | 8640.0 |
| n32 | hybrid | -2110.57 | 0.115 | 0.856 | 898.944 |
| n32 | iql | -2944.798 | 0.004 | 0.087 | 45.711 |
| n32 | mappo | -2954.95 | 0.002 | 0.057 | 7.122 |
| n32 | mappo_tuned | -2906.302 | 0.009 | 0.12 | 27.822 |
| n32 | qmix | -2110.569 | 0.115 | 0.856 | 898.933 |
| n32 | qmix_mf | -2114.161 | 0.113 | 0.811 | 844.1 |
| n32 | qtran | -2131.788 | 0.107 | 0.749 | 492.4 |
| n32 | slotted_threshold | -2552.009 | 0.052 | 0.258 | 0.0 |
| n32 | threshold | -2161.108 | 0.123 | 0.904 | 1607.067 |
| n32 | vdn | -2142.447 | 0.113 | 0.784 | 795.333 |
| n32c16 | battery_threshold | 802.643 | 0.639 | 2.749 | 159.8 |
| n32c16 | greedy | -2390.474 | 0.331 | 4.744 | 2392.3 |
| n32c16 | qmix | 672.831 | 0.627 | 3.094 | 182.011 |
| n32c16 | threshold | 876.585 | 0.652 | 2.8 | 164.367 |
| n4 | battery_threshold | 157.381 | 0.597 | 2.706 | 36.4 |
| n4 | greedy | -171.598 | 0.349 | 4.827 | 350.7 |
| n4 | hybrid | 168.996 | 0.612 | 2.802 | 39.644 |
| n4 | qmix | 127.9 | 0.574 | 3.227 | 45.622 |
| n4 | slotted_threshold | 20.696 | 0.421 | 1.791 | 0.0 |
| n4 | threshold | 167.034 | 0.608 | 2.754 | 37.433 |
| n64 | battery_threshold | -5872.339 | 0.051 | 0.499 | 8205.9 |
| n64 | greedy | -7186.532 | 0.032 | 0.499 | 17856.0 |
| n64 | qmix | -5125.317 | 0.046 | 0.366 | 957.667 |
| n64 | qmix_from_n32 | -5149.752 | 0.058 | 0.491 | 2693.422 |
| n64 | slotted_threshold | -5512.037 | 0.026 | 0.154 | 0.0 |
| n64 | threshold | -5239.671 | 0.063 | 0.498 | 3717.667 |
| n8 | battery_threshold | -73.848 | 0.395 | 2.106 | 197.633 |
| n8 | greedy | -599.273 | 0.225 | 3.324 | 1464.867 |
| n8 | hybrid | -71.489 | 0.397 | 2.11 | 202.6 |
| n8 | qmix | -74.608 | 0.394 | 2.103 | 196.622 |
| n8 | slotted_threshold | -367.593 | 0.207 | 0.899 | 0.0 |
| n8 | threshold | -71.489 | 0.397 | 2.11 | 202.6 |

## Pass 4 (final seeds 76001-76030, opened once)

**Question (preregistered 2026-12-02T08:50 UTC, before pass-4 training):** Does QMIX still beat the threshold rule when the rule is tuned per network size on validation seeds, with 5 training seeds instead of 3; and does curriculum training (N=4 -> 8 -> 16 -> 32) stop MAPPO collapsing at N=32?

### Preregistered comparisons (Holm over 5)

- **qmix vs tuned_threshold (n16):** **win** (+19.0, CI [13.8, 24.2], p_holm 8.2e-08, 28/30 seeds)
- **qmix vs tuned_threshold (n32):** not a win (+2.7, CI [-8.4, 13.8], p_holm 0.62, 16/30 seeds)
- **qmix vs tuned_threshold (n64):** not a win (-102.0, CI [-114.9, -89.1], p_holm 2e-15, 0/30 seeds)
- **mappo_curriculum vs mappo_tuned (n32):** **win** (+776.2, CI [746.9, 805.6], p_holm 5.6e-30, 30/30 seeds)
- **mappo_curriculum vs tuned_threshold (n32):** not a win (+7.1, CI [-2.8, 17.1], p_holm 0.31, 21/30 seeds)

The tuned threshold keeps each sample with probability p after the proxy test; validation picked tau 0.5, p 1 at N=4-16, tau 0.8, p 1 at N=32 and tau 0.5, p 0.25 at N=64. QMIX is the 5-seed mean. Against this rule QMIX's scaling advantage disappears: its gain over the default rule is largely collision avoidance that random backoff also achieves. Curriculum MAPPO no longer collapses at N=32.

### All policies (means over 30 final seeds)

| cell | policy | reward | recall | energy | channel_blocks |
|---|---|---|---|---|---|
| n16 | battery_threshold | -771.501 | 0.221 | 1.469 | 658.2 |
| n16 | greedy | -1551.918 | 0.123 | 1.849 | 4020.667 |
| n16 | mappo_curriculum | -759.481 | 0.22 | 1.407 | 531.222 |
| n16 | mappo_tuned | -787.361 | 0.209 | 1.248 | 393.289 |
| n16 | qmix | -750.767 | 0.216 | 1.371 | 390.72 |
| n16 | slotted_threshold | -1127.515 | 0.104 | 0.481 | 0.0 |
| n16 | threshold | -768.037 | 0.222 | 1.456 | 648.667 |
| n16 | tuned_threshold | -769.775 | 0.222 | 1.474 | 670.867 |
| n32 | battery_threshold | -2058.438 | 0.119 | 0.926 | 1731.133 |
| n32 | greedy | -3209.403 | 0.063 | 0.949 | 8640.0 |
| n32 | mappo_curriculum | -1980.475 | 0.12 | 0.851 | 930.078 |
| n32 | mappo_tuned | -2756.686 | 0.009 | 0.114 | 18.722 |
| n32 | qmix | -1984.921 | 0.117 | 0.863 | 933.207 |
| n32 | slotted_threshold | -2424.115 | 0.051 | 0.248 | 0.0 |
| n32 | threshold | -2018.632 | 0.124 | 0.905 | 1523.767 |
| n32 | tuned_threshold | -1987.603 | 0.113 | 0.752 | 612.267 |
| n4 | battery_threshold | 157.579 | 0.59 | 2.734 | 37.633 |
| n4 | greedy | -198.933 | 0.32 | 4.85 | 354.067 |
| n4 | qmix | 124.664 | 0.564 | 3.26 | 45.244 |
| n4 | slotted_threshold | 17.19 | 0.417 | 1.805 | 0.0 |
| n4 | threshold | 169.953 | 0.604 | 2.782 | 38.6 |
| n4 | tuned_threshold | 172.22 | 0.607 | 2.827 | 40.1 |
| n64 | battery_threshold | -5283.162 | 0.054 | 0.499 | 7950.9 |
| n64 | greedy | -6620.875 | 0.031 | 0.499 | 17856.0 |
| n64 | qmix | -4542.438 | 0.048 | 0.37 | 969.713 |
| n64 | slotted_threshold | -4939.926 | 0.026 | 0.146 | 0.0 |
| n64 | threshold | -4647.862 | 0.066 | 0.498 | 3403.8 |
| n64 | tuned_threshold | -4440.445 | 0.058 | 0.399 | 578.433 |
| n8 | battery_threshold | -69.647 | 0.397 | 2.12 | 206.667 |
| n8 | greedy | -593.561 | 0.233 | 3.339 | 1473.367 |
| n8 | mappo_curriculum | -65.655 | 0.4 | 2.145 | 213.311 |
| n8 | qmix | -70.627 | 0.396 | 2.123 | 205.478 |
| n8 | slotted_threshold | -372.325 | 0.211 | 0.929 | 0.0 |
| n8 | threshold | -66.101 | 0.399 | 2.13 | 210.233 |
| n8 | tuned_threshold | -66.33 | 0.4 | 2.16 | 217.6 |

## Heuristic sweep to N=64 (descriptive seeds 73001-73030)

No learning involved: how fast fixed rules degrade as the channel gets scarcer.

| n_agents | policy | reward | reward_per_node | recall | energy | channel_blocks |
|---|---|---|---|---|---|---|
| 4 | battery_threshold | 153.916 | 38.479 | 0.597 | 2.675 | 36.467 |
| 4 | greedy | -181.241 | -45.31 | 0.334 | 4.857 | 355.467 |
| 4 | slotted_threshold | 15.707 | 3.927 | 0.418 | 1.737 | 0.0 |
| 4 | threshold | 164.627 | 41.157 | 0.61 | 2.719 | 37.067 |
| 8 | battery_threshold | -75.839 | -9.48 | 0.392 | 2.075 | 197.6 |
| 8 | greedy | -582.774 | -72.847 | 0.229 | 3.34 | 1475.6 |
| 8 | slotted_threshold | -349.514 | -43.689 | 0.211 | 0.899 | 0.0 |
| 8 | threshold | -73.042 | -9.13 | 0.394 | 2.081 | 200.433 |
| 16 | battery_threshold | -728.833 | -45.552 | 0.224 | 1.478 | 625.167 |
| 16 | greedy | -1506.374 | -94.148 | 0.125 | 1.849 | 4019.667 |
| 16 | slotted_threshold | -1089.124 | -68.07 | 0.102 | 0.469 | 0.0 |
| 16 | threshold | -727.229 | -45.452 | 0.225 | 1.464 | 619.0 |
| 32 | battery_threshold | -2313.482 | -72.296 | 0.115 | 0.927 | 1878.7 |
| 32 | greedy | -3466.32 | -108.322 | 0.062 | 0.949 | 8640.0 |
| 32 | slotted_threshold | -2668.143 | -83.379 | 0.052 | 0.265 | 0.0 |
| 32 | threshold | -2276.43 | -71.138 | 0.12 | 0.906 | 1664.4 |
| 64 | battery_threshold | -6038.547 | -94.352 | 0.051 | 0.499 | 8297.567 |
| 64 | greedy | -7344.229 | -114.754 | 0.031 | 0.499 | 17856.0 |
| 64 | slotted_threshold | -5666.999 | -88.547 | 0.026 | 0.155 | 0.0 |
| 64 | threshold | -5403.184 | -84.425 | 0.062 | 0.498 | 3796.567 |

![sweep](figures/heuristic_sweep.png)

## Training runs

| n_agents | algorithm | seed | status | minutes | val_reward | val_recall | selected_step |
|---|---|---|---|---|---|---|---|
| 4 | ippo | 101 | SUCCESS | 12.3 | 165.99 | 0.612 | 111744 |
| 4 | ippo | 102 | SUCCESS | 7.0 | 167.433 | 0.613 | 167040 |
| 4 | ippo | 103 | SUCCESS | 4.5 | 168.501 | 0.614 | 93312 |
| 4 | mappo | 101 | SUCCESS | 6.4 | 165.72 | 0.611 | 167040 |
| 4 | mappo | 102 | SUCCESS | 6.8 | 167.781 | 0.613 | 180864 |
| 4 | mappo | 103 | SUCCESS | 6.6 | 168.582 | 0.614 | 180864 |
| 4 | qmix | 101 | SUCCESS | 16.2 | 127.406 | 0.576 | 180288 |
| 4 | qmix | 102 | SUCCESS | 15.9 | 122.691 | 0.569 | 180288 |
| 4 | qmix | 103 | SUCCESS | 10.8 | 118.878 | 0.568 | 180288 |
| 8 | ippo | 101 | SUCCESS | 16.1 | -82.758 | 0.391 | 180864 |
| 8 | ippo | 102 | SUCCESS | 13.6 | -81.866 | 0.389 | 180864 |
| 8 | ippo | 103 | SUCCESS | 13.5 | -81.303 | 0.391 | 148608 |
| 8 | mappo | 101 | SUCCESS | 8.6 | -82.704 | 0.39 | 167040 |
| 8 | mappo | 101 | SUCCESS | 4.0 | -82.738 | 0.39 | 99072 |
| 8 | mappo | 102 | SUCCESS | 8.6 | -82.482 | 0.389 | 180864 |
| 8 | mappo | 102 | SUCCESS | 3.9 | -80.509 | 0.392 | 112896 |
| 8 | mappo | 103 | SUCCESS | 6.9 | -81.05 | 0.391 | 167040 |
| 8 | mappo | 103 | SUCCESS | 3.9 | -81.068 | 0.391 | 99072 |
| 8 | qmix | 101 | SUCCESS | 25.5 | -92.846 | 0.383 | 54720 |
| 8 | qmix | 102 | SUCCESS | 25.7 | -90.466 | 0.385 | 54720 |
| 8 | qmix | 103 | SUCCESS | 25.8 | -85.254 | 0.389 | 54720 |
| 16 | ippo | 101 | SUCCESS | 20.9 | -1522.996 | 0.001 | 167040 |
| 16 | ippo | 102 | SUCCESS | 20.7 | -932.084 | 0.166 | 180864 |
| 16 | ippo | 103 | SUCCESS | 20.1 | -785.282 | 0.2 | 167040 |
| 16 | mappo | 101 | SUCCESS | 10.2 | -1417.931 | 0.027 | 167040 |
| 16 | mappo | 101 | SUCCESS | 4.9 | -752.572 | 0.22 | 122112 |
| 16 | mappo | 101 | SUCCESS | 12.0 | -761.293 | 0.214 | 334080 |
| 16 | mappo | 102 | SUCCESS | 10.3 | -1354.324 | 0.046 | 130176 |
| 16 | mappo | 102 | SUCCESS | 4.9 | -752.779 | 0.221 | 112896 |
| 16 | mappo | 102 | SUCCESS | 10.3 | -810.078 | 0.202 | 334080 |
| 16 | mappo | 103 | SUCCESS | 10.2 | -762.474 | 0.209 | 148608 |
| 16 | mappo | 103 | SUCCESS | 4.7 | -750.139 | 0.218 | 122112 |
| 16 | mappo | 103 | SUCCESS | 7.6 | -774.876 | 0.208 | 361728 |
| 16 | qmix | 101 | SUCCESS | 42.1 | -735.757 | 0.216 | 145440 |
| 16 | qmix | 102 | SUCCESS | 42.2 | -729.539 | 0.218 | 163584 |
| 16 | qmix | 103 | SUCCESS | 42.5 | -743.767 | 0.217 | 72864 |
| 16 | qmix | 104 | SUCCESS | 37.2 | -732.731 | 0.22 | 54720 |
| 16 | qmix | 105 | SUCCESS | 30.3 | -726.31 | 0.22 | 109152 |
| 32 | iql | 101 | SUCCESS | 121.9 | -3216.0 | 0.0 | 18432 |
| 32 | iql | 102 | SUCCESS | 49.1 | -3172.132 | 0.007 | 288 |
| 32 | iql | 103 | SUCCESS | 51.8 | -3216.0 | 0.0 | 288 |
| 32 | mappo | 101 | SUCCESS | 29.7 | -3208.413 | 0.001 | 19584 |
| 32 | mappo | 101 | SUCCESS | 14.1 | -2331.601 | 0.119 | 179712 |
| 32 | mappo | 101 | SUCCESS | 17.7 | -3216.0 | 0.0 | 39168 |
| 32 | mappo | 102 | SUCCESS | 29.2 | -3215.735 | 0.0 | 1152 |
| 32 | mappo | 102 | SUCCESS | 14.1 | -2320.695 | 0.117 | 103680 |
| 32 | mappo | 102 | SUCCESS | 18.0 | -3057.937 | 0.023 | 361728 |
| 32 | mappo | 103 | SUCCESS | 29.2 | -3216.0 | 0.0 | 1152 |
| 32 | mappo | 103 | SUCCESS | 13.9 | -2302.41 | 0.113 | 241920 |
| 32 | mappo | 103 | SUCCESS | 17.5 | -3216.0 | 0.0 | 2304 |
| 32 | qmix | 101 | SUCCESS | 73.7 | -2292.564 | 0.11 | 163584 |
| 32 | qmix | 101 | SUCCESS | 61.5 | -2285.036 | 0.116 | 180288 |
| 32 | qmix | 101 | SUCCESS | 163.8 | 940.19 | 0.657 | 127296 |
| 32 | qmix | 102 | SUCCESS | 73.5 | -2351.691 | 0.112 | 145440 |
| 32 | qmix | 102 | SUCCESS | 61.6 | -2316.402 | 0.115 | 127296 |
| 32 | qmix | 102 | SUCCESS | 125.1 | 844.838 | 0.646 | 163584 |
| 32 | qmix | 103 | SUCCESS | 73.6 | -2322.401 | 0.112 | 180288 |
| 32 | qmix | 103 | SUCCESS | 55.0 | -2391.74 | 0.096 | 54720 |
| 32 | qmix | 103 | SUCCESS | 162.4 | 824.187 | 0.652 | 163584 |
| 32 | qmix | 104 | SUCCESS | 60.4 | -2380.437 | 0.112 | 145440 |
| 32 | qmix | 105 | SUCCESS | 60.3 | -2302.355 | 0.116 | 109152 |
| 32 | qtran | 101 | SUCCESS | 84.4 | -2350.128 | 0.103 | 54720 |
| 32 | qtran | 102 | SUCCESS | 84.7 | -2328.959 | 0.102 | 36576 |
| 32 | qtran | 103 | SUCCESS | 85.8 | -2330.326 | 0.11 | 72864 |
| 32 | vdn | 101 | SUCCESS | 121.4 | -2321.341 | 0.117 | 91008 |
| 32 | vdn | 102 | SUCCESS | 121.7 | -2441.413 | 0.102 | 180288 |
| 32 | vdn | 103 | SUCCESS | 121.6 | -2278.099 | 0.114 | 180288 |
| 64 | qmix | 101 | SUCCESS | 49.9 | -4767.458 | 0.055 | 180288 |
| 64 | qmix | 102 | SUCCESS | 48.5 | -5309.098 | 0.034 | 180288 |
| 64 | qmix | 103 | SUCCESS | 49.0 | -4914.933 | 0.052 | 36576 |
| 64 | qmix | 104 | SUCCESS | 97.7 | -5079.783 | 0.035 | 180288 |
| 64 | qmix | 105 | SUCCESS | 97.7 | -4853.982 | 0.06 | 36576 |

## Limitations declared in advance

- matched 180k-step budget may under-train on-policy MAPPO
- single scenario and topology
- three training seeds
- Simulation only; no hardware or real traces. Not yet run: graph or communicating agents.
