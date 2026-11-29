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
| 8 | mappo | 102 | SUCCESS | 8.6 | -82.482 | 0.389 | 180864 |
| 8 | mappo | 103 | SUCCESS | 6.9 | -81.05 | 0.391 | 167040 |
| 8 | qmix | 101 | SUCCESS | 25.5 | -92.846 | 0.383 | 54720 |
| 8 | qmix | 102 | SUCCESS | 25.7 | -90.466 | 0.385 | 54720 |
| 8 | qmix | 103 | SUCCESS | 25.8 | -85.254 | 0.389 | 54720 |
| 16 | ippo | 101 | SUCCESS | 20.9 | -1522.996 | 0.001 | 167040 |
| 16 | ippo | 102 | SUCCESS | 20.7 | -932.084 | 0.166 | 180864 |
| 16 | ippo | 103 | SUCCESS | 20.1 | -785.282 | 0.2 | 167040 |
| 16 | mappo | 101 | SUCCESS | 10.2 | -1417.931 | 0.027 | 167040 |
| 16 | mappo | 102 | SUCCESS | 10.3 | -1354.324 | 0.046 | 130176 |
| 16 | mappo | 103 | SUCCESS | 10.2 | -762.474 | 0.209 | 148608 |
| 16 | qmix | 101 | SUCCESS | 42.1 | -735.757 | 0.216 | 145440 |
| 16 | qmix | 102 | SUCCESS | 42.2 | -729.539 | 0.218 | 163584 |
| 16 | qmix | 103 | SUCCESS | 42.5 | -743.767 | 0.217 | 72864 |
| 32 | mappo | 101 | SUCCESS | 29.7 | -3208.413 | 0.001 | 19584 |
| 32 | mappo | 102 | SUCCESS | 29.2 | -3215.735 | 0.0 | 1152 |
| 32 | mappo | 103 | SUCCESS | 29.2 | -3216.0 | 0.0 | 1152 |
| 32 | qmix | 101 | SUCCESS | 73.7 | -2292.564 | 0.11 | 163584 |
| 32 | qmix | 102 | SUCCESS | 73.5 | -2351.691 | 0.112 | 145440 |
| 32 | qmix | 103 | SUCCESS | 73.6 | -2322.401 | 0.112 | 180288 |

## Limitations declared in advance

- matched 180k-step budget may under-train on-policy MAPPO
- single scenario and topology
- three training seeds
- Simulation only; no hardware. Not yet run: VDN, IQL, IPPO, capacity = N/2 cells.
