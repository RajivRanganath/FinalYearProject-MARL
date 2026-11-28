"""Phase 2 scaling study: does learned coordination overtake the threshold as N grows?

Fixed 2-packet channel, coordinated volatile regime, N in {4, 8, 16}.
Checkpoints were selected on validation seeds 201-210 during training; this
script opens the fresh final split 72001-72030 exactly once (FinalSplitLock).
The analysis plan is frozen in results/scaling/PREREGISTRATION.json.

    venv/bin/python deployment/evaluate_scaling.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import shared_config
from deployment.evaluate_all import BatteryEntropy, EntropyThreshold, GreedyHeuristic
from deployment.split_lock import FinalSplitLock, atomic_dataframe_csv
from environment.scaled_env import ScaledIoTSensorEnv, reset_policy
from training.policy_runtime import ONNXPolicy, ObservationMaskPolicy

OUT = ROOT_DIR / "results" / "scaling"
PREREG = OUT / "PREREGISTRATION.json"
SIZES = (4, 8, 16)
ALGS = ("qmix", "mappo")
TRAIN_SEEDS = (101, 102, 103)
FINAL_SEEDS = tuple(range(72001, 72031))
REGIME, SCENARIO = "coordinated", "volatile"
CAPACITY = int(shared_config.REGIMES[REGIME]["channel_capacity"])
METRICS = ("reward", "recall", "energy", "mean_aoi", "redundancy", "channel_blocks")


class SlottedThreshold(EntropyThreshold):
    """Proxy threshold, but only CAPACITY agents may transmit per slot (TDMA).

    The fair coordinated heuristic: it removes contention without learning.
    """

    def __init__(self, num_agents: int):
        self.num_agents = num_agents

    def select_action(self, agent_id: str, obs: np.ndarray, info: dict) -> int:
        idx = int(agent_id.split("_")[1])
        if (idx - info["timestep"]) % self.num_agents >= CAPACITY:
            return shared_config.ACTION_SLEEP
        return super().select_action(agent_id, obs, info)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _learned(alg: str, trained_n: int) -> List[Any]:
    policies = []
    for seed in TRAIN_SEEDS:
        path = OUT / "models" / f"n{trained_n}" / f"{alg}_seed{seed}.onnx"
        inner = ONNXPolicy(path, include_agent_id=False)
        # The improved profile trains with the lagged neighbour feature masked.
        policies.append(
            ObservationMaskPolicy(inner, [shared_config.STATE_INDEX_NEIGHBOR_SAMPLING_RATE])
        )
    return policies


def run_episode(policy: Any, n: int, seed: int) -> Dict[str, float]:
    env = ScaledIoTSensorEnv(scenario=SCENARIO, regime=REGIME, seed=seed, num_agents=n)
    obs, infos = env.reset(seed=seed)
    if isinstance(policy, ObservationMaskPolicy):
        reset_policy(policy.policy, env.possible_agents)
    else:
        policy.reset(seed)
    totals: Dict[str, float] = dict.fromkeys(METRICS, 0.0)
    events = captures = 0
    aoi: List[float] = []
    step, done = 0, False
    while not done:
        actions = {
            aid: policy.select_action(
                aid, obs[aid], {"timestep": step, "action_mask": infos[aid]["action_mask"]}
            )
            for aid in env.possible_agents
        }
        obs, rewards, terms, truncs, infos = env.step(actions)
        step += 1
        totals["reward"] += sum(rewards.values())
        for info in infos.values():
            events += int(info["is_high_entropy"])
            captures += int(info["is_high_entropy"] and info["sample_delivered"])
            totals["energy"] += info["consumed_energy"]
            totals["channel_blocks"] += int(info.get("channel_blocked", False))
            totals["redundancy"] += info.get("neighbor_co_samplers", 0) / 2.0
            aoi.append(float(info["aoi"]))
        done = all(terms.values()) or all(truncs.values())
    totals["recall"] = captures / max(1, events)
    totals["mean_aoi"] = float(np.mean(aoi))
    # Per-node energy so networks of different size share one scale.
    totals["energy"] /= n
    return totals


def _policies(n: int) -> Dict[str, List[Any]]:
    roster: Dict[str, List[Any]] = {
        "threshold": [EntropyThreshold()],
        "slotted_threshold": [SlottedThreshold(n)],
        "battery_threshold": [BatteryEntropy()],
        "greedy": [GreedyHeuristic()],
    }
    for alg in ALGS:
        roster[alg] = _learned(alg, n)
        if n != 4:
            roster[f"{alg}_from_n4"] = _learned(alg, 4)
    return roster


def evaluate() -> pd.DataFrame:
    rows = []
    for n in SIZES:
        for name, replicas in _policies(n).items():
            for seed in FINAL_SEEDS:
                # Learned replicas are averaged within each environment seed.
                per = [run_episode(p, n, seed) for p in replicas]
                rows.append({
                    "n_agents": n, "policy": name, "environment_seed": seed,
                    **{m: float(np.mean([r[m] for r in per])) for m in METRICS},
                })
            print(f"n={n} {name} done", flush=True)
    return pd.DataFrame(rows)


def _ci(x: np.ndarray) -> tuple[float, float]:
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - half), float(x.mean() + half)


def analyse(raw: pd.DataFrame, plan: Dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = []
    for (n, name), g in raw.groupby(["n_agents", "policy"]):
        row = {"n_agents": n, "policy": name}
        for m in METRICS:
            row[m] = g[m].mean()
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = _ci(g[m].to_numpy())
        summary.append(row)
    comps = []
    for n in SIZES:
        cell = raw[raw.n_agents == n].set_index(["policy", "environment_seed"])["reward"]
        for learned, heuristic in plan["primary_comparisons"]:
            d = (cell[learned] - cell[heuristic]).to_numpy()
            t, p = stats.ttest_1samp(d, 0.0)
            lo, hi = _ci(d)
            comps.append({
                "n_agents": n, "learned": learned, "heuristic": heuristic,
                "mean_reward_diff": d.mean(), "ci_low": lo, "ci_high": hi,
                "t": t, "p": p, "cohens_dz": d.mean() / d.std(ddof=1),
                "learned_wins_seeds": int((d > 0).sum()),
            })
    comps = pd.DataFrame(comps)
    # Holm over every primary comparison in every cell.
    order = np.argsort(comps.p.to_numpy())
    m = len(comps)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * comps.p.iloc[i])
        adjusted[i] = min(1.0, running)
    comps["p_holm"] = adjusted
    return pd.DataFrame(summary), comps


def plot(summary: pd.DataFrame, comps: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    for (learned, heuristic), g in comps.groupby(["learned", "heuristic"]):
        g = g.sort_values("n_agents")
        ax.errorbar(g.n_agents, g.mean_reward_diff,
                    yerr=[g.mean_reward_diff - g.ci_low, g.ci_high - g.mean_reward_diff],
                    marker="o", capsize=3, label=f"{learned} − {heuristic}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set(xscale="log", xticks=SIZES, xticklabels=SIZES, xlabel="agents (2-packet channel)",
           ylabel="Δ episode reward (95% CI)", title="Learned minus heuristic")
    ax.legend(fontsize=7)
    for ax, metric, label in ((axes[1], "recall", "event recall"),
                              (axes[2], "energy", "energy per node")):
        for name, g in summary.groupby("policy"):
            if name.endswith("_from_n4") or name in {"greedy", "battery_threshold"}:
                continue
            g = g.sort_values("n_agents")
            ax.plot(g.n_agents, g[metric], marker="o", label=name)
        ax.set(xscale="log", xticks=SIZES, xticklabels=SIZES, xlabel="agents", title=label)
        ax.legend(fontsize=7)
    fig.tight_layout()
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "scaling_crossover.png", dpi=160)


SWEEP_SIZES = (4, 8, 16, 32, 64)
SWEEP_SEEDS = tuple(range(73001, 73031))  # descriptive only; disjoint from the final split


def heuristic_sweep() -> None:
    """How fast do untrained rules degrade as N grows on a fixed 2-packet channel?"""
    rows = []
    for n in SWEEP_SIZES:
        roster = {
            "threshold": EntropyThreshold(),
            "slotted_threshold": SlottedThreshold(n),
            "battery_threshold": BatteryEntropy(),
            "greedy": GreedyHeuristic(),
        }
        for name, policy in roster.items():
            for seed in SWEEP_SEEDS:
                rows.append({"n_agents": n, "policy": name, "environment_seed": seed,
                             **run_episode(policy, n, seed)})
        print(f"sweep n={n} done", flush=True)
    raw = pd.DataFrame(rows)
    (OUT / "heuristic_sweep").mkdir(parents=True, exist_ok=True)
    atomic_dataframe_csv(raw, OUT / "heuristic_sweep" / "per_seed.csv")
    summary = raw.groupby(["n_agents", "policy"])[list(METRICS)].mean().reset_index()
    # Reward per node makes networks of different size comparable.
    summary["reward_per_node"] = summary.reward / summary.n_agents
    atomic_dataframe_csv(summary, OUT / "heuristic_sweep" / "summary.csv")
    print(summary.round(3).to_string(index=False))


def main() -> None:
    if "--heuristic-sweep" in sys.argv:
        heuristic_sweep()
        return
    plan = json.loads(PREREG.read_text())
    models = {
        str(p.relative_to(ROOT_DIR)): _sha256(p)
        for p in sorted((OUT / "models").glob("n*/*.onnx"))
    }
    if len(models) != len(SIZES) * len(ALGS) * len(TRAIN_SEEDS):
        raise RuntimeError(f"Expected 18 frozen ONNX models, found {len(models)}")
    lock = FinalSplitLock(OUT / "final", {
        "final_seeds": list(FINAL_SEEDS),
        "model_fingerprints": models,
        "analysis_sha256": _sha256(Path(__file__)),
        "preregistration_sha256": _sha256(PREREG),
    })
    lock.acquire()
    raw = evaluate()
    summary, comps = analyse(raw, plan)
    atomic_dataframe_csv(raw, OUT / "final" / "per_seed.csv")
    atomic_dataframe_csv(summary, OUT / "final" / "summary.csv")
    atomic_dataframe_csv(comps, OUT / "final" / "paired_comparisons.csv")
    plot(summary, comps)
    lock.mark_complete({"rows": len(raw)})
    pd.set_option("display.width", 200)
    print(summary[["n_agents", "policy", *METRICS]].round(3).to_string(index=False))
    print(comps.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
