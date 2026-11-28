# Phase 2 pre-hardware study: when does cooperative MARL beat the threshold?

## Intent

The JESA paper answers the project question at one point (4 agents, 2-packet
channel): no, a causal proxy threshold wins. Phase 2 turns that point into a
curve. We scale the network and channel scarcity and add actor-critic methods,
to find whether, and where, learned coordination overtakes local rules. This
gives (a) visible Phase 2 results before hardware and (b) the core of a second,
distinct paper ("scaling / crossover"), not a re-run of JESA.

## Goals

- Sweep network size and channel scarcity in the coordinated volatile regime.
- Compare IQL, VDN, QMIX (existing) with MAPPO and IPPO (new, already vendored
  in EPyMARL) under one matched environment-step budget.
- Include a coordination-aware heuristic so a MARL win is not a strawman win.
- Zero-shot transfer: the improved profile has no agent ID, so its policy is
  N-agnostic; evaluate 4-agent-trained policies at 8 and 16 agents.
- Keep the project's split-locked protocol: fresh seeds, locked final split
  opened once, paired stats, Holm correction.

## Non-goals

- No hardware, quantization or board work (that is the next phase).
- No change to reward weights, energy model, proxy model or event physics.
- No edits to the JESA manuscript or to any historical results directory.
- No new algorithm implementations beyond configuring vendored EPyMARL ones.

## Anti-goals (failure even if it "works")

- Tuning per cell until MARL wins, or choosing cells after seeing final seeds.
- Comparing MARL only against heuristics that ignore the channel.
- Mixing new numbers with drifted historical numbers in one table.

## Constraints

- CPU only; QMIX 180k steps at N=4 takes ~9 min. Estimated ~20-25 CPU-hours
  serial for the grid, ~6 h with 4 runs in parallel on the 10-core machine.
- `shared_config.NUM_AGENTS = 4` is a module constant used by the PettingZoo
  env, EPyMARL wrapper, policy runtime, baselines and dimension contracts.
  `MultiAgentSensorEnv` already takes `num_agents`; the layers above it do not.
- All earlier final splits are consumed; new seed blocks are required.

## Approaches considered

1. **Scaling crossover + MAPPO/IPPO (chosen).** Answers the project's own
   "when" question; can convert the negative result into a boundary.
2. Algorithm breadth at N=4 only. Cheapest, but reads as JESA plus rows.
3. Deployment-aware distillation / size-accuracy trade-off. Overlaps the
   hardware phase. Rejected for now.

User picked 1 (2026-11-28).

## Design

**Experiment grid** (coordinated regime, volatile scenario):

| N agents | channel capacity | capacity / N |
|---|---|---|
| 4 | 2 | 0.50 (the JESA cell, re-run on current code) |
| 8 | 4 | 0.50 |
| 8 | 2 | 0.25 |
| 16 | 8 | 0.50 |
| 16 | 2 | 0.125 |

Topology stays ring. Five algorithms x five cells x three training seeds
(101, 102, 103) = 75 runs at 180k env steps each.

**Plumbing** (minimal): thread `num_agents` and `channel_capacity` from
`train_all.py` CLI (`--n-agents`, `--channel-capacity`) through EPyMARL
`env_args` -> `env_wrapper` -> `IoTSensorEnv` -> `MultiAgentSensorEnv`, and
into `policy_runtime` and the baseline evaluator. Defaults stay 4 / regime
value so every existing path and test is unchanged.

**Algorithms**: IQL/VDN/QMIX use the `improved` profile as-is. MAPPO/IPPO
use vendored configs with `hidden_dim=64` (same TinyML-sized GRU actor),
`obs_agent_id=False`, `t_max=180000`; other PPO hyperparameters stay at
EPyMARL defaults, stated as such. Greedy (argmax logits) at evaluation.
`train_all.py` gains `mappo` and `ippo` in its algorithm set; epsilon
arguments are only passed to the Q-learners.

**Heuristics**: all existing baselines plus one new
`SlottedThreshold`: proxy threshold, but agent i may sample only in slots
where `(i - t) mod N < capacity` (TDMA-style, uses no learned information).

**Seeds**: checkpoint selection on validation `71001-71010`; locked final
`72001-72030`, consumed once via `FinalSplitLock` after the analysis script
and model hashes are frozen.

**Analysis**: per cell, mean +/- 95% CI of reward, recall, energy, AoI,
channel rejections; paired test of best learned vs best heuristic with the
environment seed as unit, Holm over the 5 cells. Headline figure: reward gap
(best MARL - best heuristic) vs N, one line per capacity ratio. Transfer table:
N=4-trained QMIX/MAPPO evaluated at N=8 and 16 on the same final seeds.

**Outputs**: `results/scaling/` (runs, manifests, REPORT.md, figures). No
historical directory is touched.

**Check left behind**: one test that builds the env at N=8, capacity=2, steps
it with all-SAMPLE, and asserts at most 2 deliveries per step and an
8-length joint obs/state.

## 2026-11-28 cut for a 2-hour deliverable (what actually ran first)

User needed results within two hours, so the first pass is the fixed
2-packet line only: N in {4, 8, 16}, QMIX + MAPPO, seeds 101-103, 180k steps
(18 runs). Analysis plan frozen in `results/scaling/PREREGISTRATION.json`
before evaluation; final seeds 72001-72030. VDN, IQL, IPPO and the
capacity = N/2 cells remain for an overnight second pass.

Implementation notes: `IoTSensorEnv` and `policy_runtime.py` are hash-locked
by the historical current-confirmation protocol, so the agent count lives in
`environment/scaled_env.py` instead. `setuptools` is pinned below 81 because
sacred 0.8 imports `pkg_resources`.

## Left to the builder

- Exact MAPPO/IPPO batch/epoch values if defaults crash at small budgets
  (record any change in the manifest).
- Parallel launch mechanics.
- Figure styling.

## Calls I made (check these)

- Fixed 180k-step budget for all algorithms, including on-policy ones (fair
  matched compute; may disadvantage PPO, which we will state).
- Capacity grid of ratio 0.5 plus a fixed 2-packet line.
- Adding `SlottedThreshold` as the fair coordinated baseline.
- Re-running the N=4 cell on current code rather than reusing JESA numbers.
