# QMIX Deployment Ensemble Evaluation

Split: `selection`. This experiment changes deployment aggregation only; trained weights, environment, and reward are unchanged.

| Policy | Reward | Recall | Energy | AoI | Redundancy | Sample fraction |
|---|---:|---:|---:|---:|---:|---:|
| Entropy Threshold | 156.89 | 0.615 | 10.84 | 5.56 | 49.05 | 0.217 |
| Battery + Entropy | 149.26 | 0.605 | 10.67 | 5.67 | 48.15 | 0.214 |
| Greedy | -193.51 | 0.324 | 19.47 | 8.69 | 186.20 | 0.644 |
| Extended QMIX Replica Mean | 149.88 | 0.612 | 11.80 | 5.06 | 53.78 | 0.238 |
| QMIX Majority Ensemble | 150.30 | 0.612 | 11.77 | 5.06 | 53.40 | 0.238 |
| QMIX Unanimous Ensemble | 152.79 | 0.614 | 11.58 | 5.17 | 52.55 | 0.234 |

## Paired candidate comparisons

Positive values favor the candidate in the engineering direction. Holm adjustment covers the displayed comparison family.

| Candidate | Comparator | Metric | Advantage | 95% CI | Holm p |
|---|---|---|---:|---:|---:|
| QMIX Majority Ensemble | Extended QMIX Replica Mean | raw_episode_reward | 0.4168 | [-0.3270, 1.1605] | 1.000e+00 |
| QMIX Majority Ensemble | Extended QMIX Replica Mean | event_recall | 0.0001 | [-0.0008, 0.0010] | 1.000e+00 |
| QMIX Majority Ensemble | Extended QMIX Replica Mean | total_energy_consumption | 0.0258 | [-0.0016, 0.0533] | 6.344e-01 |
| QMIX Majority Ensemble | Extended QMIX Replica Mean | mean_aoi | 0.0039 | [-0.0482, 0.0559] | 1.000e+00 |
| QMIX Majority Ensemble | Extended QMIX Replica Mean | redundant_sampling | 0.3833 | [0.0621, 0.7045] | 2.403e-01 |
| QMIX Majority Ensemble | Extended QMIX Replica Mean | network_coverage | 0.0003 | [-0.0002, 0.0007] | 1.000e+00 |
| QMIX Majority Ensemble | Entropy Threshold | raw_episode_reward | -6.5895 | [-10.4005, -2.7785] | 2.559e-02 |
| QMIX Majority Ensemble | Entropy Threshold | event_recall | -0.0038 | [-0.0094, 0.0018] | 1.000e+00 |
| QMIX Majority Ensemble | Entropy Threshold | total_energy_consumption | -0.9325 | [-1.0732, -0.7918] | 5.162e-10 |
| QMIX Majority Ensemble | Entropy Threshold | mean_aoi | 0.5039 | [0.2740, 0.7339] | 3.622e-03 |
| QMIX Majority Ensemble | Entropy Threshold | redundant_sampling | -4.3500 | [-5.5483, -3.1517] | 7.501e-06 |
| QMIX Majority Ensemble | Entropy Threshold | network_coverage | 0.0013 | [-0.0009, 0.0036] | 1.000e+00 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | raw_episode_reward | 2.9050 | [1.7888, 4.0212] | 5.616e-04 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | event_recall | 0.0026 | [0.0014, 0.0039] | 4.845e-03 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | total_energy_consumption | 0.2183 | [0.1787, 0.2579] | 1.102e-08 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | mean_aoi | -0.1018 | [-0.1638, -0.0398] | 3.585e-02 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | redundant_sampling | 1.2333 | [0.6672, 1.7994] | 3.639e-03 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | network_coverage | 0.0002 | [-0.0007, 0.0010] | 1.000e+00 |
| QMIX Unanimous Ensemble | Entropy Threshold | raw_episode_reward | -4.1013 | [-7.3622, -0.8404] | 1.969e-01 |
| QMIX Unanimous Ensemble | Entropy Threshold | event_recall | -0.0013 | [-0.0058, 0.0032] | 1.000e+00 |
| QMIX Unanimous Ensemble | Entropy Threshold | total_energy_consumption | -0.7400 | [-0.8716, -0.6084] | 8.299e-09 |
| QMIX Unanimous Ensemble | Entropy Threshold | mean_aoi | 0.3983 | [0.1794, 0.6171] | 1.777e-02 |
| QMIX Unanimous Ensemble | Entropy Threshold | redundant_sampling | -3.5000 | [-4.7749, -2.2251] | 3.093e-04 |
| QMIX Unanimous Ensemble | Entropy Threshold | network_coverage | 0.0013 | [-0.0006, 0.0031] | 1.000e+00 |

## Decision

Promote the highest-reward candidate only when its paired reward 95% CI versus the three-replica Extended mean is above zero, the candidate-screening Holm reward p-value is at most 0.05, recall advantage is at least -0.005, energy advantage at least -0.25, and redundancy advantage at least -2.0.

Promoted candidate: `QMIX Unanimous Ensemble`.
