# QMIX Deployment Ensemble Evaluation

Split: `final`. This experiment changes deployment aggregation only; trained weights, environment, and reward are unchanged.

| Policy | Reward | Recall | Energy | AoI | Redundancy | Sample fraction |
|---|---:|---:|---:|---:|---:|---:|
| Entropy Threshold | 160.86 | 0.607 | 11.00 | 5.56 | 48.57 | 0.221 |
| Battery + Entropy | 151.59 | 0.596 | 10.83 | 5.84 | 47.73 | 0.217 |
| Greedy | -177.04 | 0.343 | 19.40 | 8.80 | 184.73 | 0.640 |
| Extended QMIX Replica Mean | 152.21 | 0.601 | 11.96 | 5.16 | 54.00 | 0.241 |
| QMIX Unanimous Ensemble | 155.91 | 0.604 | 11.76 | 5.24 | 52.83 | 0.237 |

## Paired candidate comparisons

Positive values favor the candidate in the engineering direction. Holm adjustment covers the displayed comparison family.

| Candidate | Comparator | Metric | Advantage | 95% CI | Holm p |
|---|---|---|---:|---:|---:|
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | raw_episode_reward | 3.7026 | [2.1011, 5.3041] | 4.314e-04 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | event_recall | 0.0034 | [0.0017, 0.0051] | 2.039e-03 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | total_energy_consumption | 0.2006 | [0.1731, 0.2280] | 4.150e-14 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | mean_aoi | -0.0734 | [-0.1474, 0.0007] | 2.083e-01 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | redundant_sampling | 1.1667 | [0.7693, 1.5640] | 1.412e-05 |
| QMIX Unanimous Ensemble | Extended QMIX Replica Mean | network_coverage | 0.0008 | [-0.0002, 0.0017] | 3.202e-01 |
| QMIX Unanimous Ensemble | Entropy Threshold | raw_episode_reward | -4.9506 | [-8.4413, -1.4600] | 3.518e-02 |
| QMIX Unanimous Ensemble | Entropy Threshold | event_recall | -0.0027 | [-0.0067, 0.0013] | 3.651e-01 |
| QMIX Unanimous Ensemble | Entropy Threshold | total_energy_consumption | -0.7533 | [-0.8260, -0.6806] | 4.094e-18 |
| QMIX Unanimous Ensemble | Entropy Threshold | mean_aoi | 0.3225 | [0.1805, 0.4645] | 4.760e-04 |
| QMIX Unanimous Ensemble | Entropy Threshold | redundant_sampling | -4.2667 | [-5.1379, -3.3954] | 6.362e-10 |
| QMIX Unanimous Ensemble | Entropy Threshold | network_coverage | 0.0009 | [-0.0014, 0.0032] | 4.523e-01 |

## Decision

Promote the highest-reward candidate only when its paired reward 95% CI versus the three-replica Extended mean is above zero, the candidate-screening Holm reward p-value is at most 0.05, recall advantage is at least -0.005, energy advantage at least -0.25, and redundancy advantage at least -2.0.

Promoted candidate: `QMIX Unanimous Ensemble`.
