"""Phase 2 scaling study, pass 3: channel-size control, VDN/IQL/QTRAN, N=64,
mean-field input, tuned MAPPO and a QMIX/threshold hybrid.

Plan frozen in results/scaling/PREREGISTRATION_PASS3.json before training.

    venv/bin/python deployment/evaluate_scaling_pass3.py --select-hybrid   # validation seeds 201-210 only
    venv/bin/python deployment/evaluate_scaling_pass3.py                   # opens final seeds 75001-75030 once
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import shared_config
from deployment.evaluate_all import BatteryEntropy, EntropyThreshold, GreedyHeuristic
from deployment.evaluate_scaling import METRICS, OUT, REGIME, SCENARIO, SlottedThreshold, _ci, _sha256
from deployment.evaluate_scaling_pass2 import _holm
from deployment.split_lock import FinalSplitLock, atomic_dataframe_csv
from environment.scaled_env import ScaledIoTSensorEnv, reset_policy
from training.policy_runtime import ONNXPolicy, ObservationMaskPolicy

PREREG = OUT / "PREREGISTRATION_PASS3.json"
FINAL = OUT / "final_pass3"
SELECTION = OUT / "pass3_hybrid_selection.json"
FINAL_SEEDS = tuple(range(75001, 75031))
TRAIN_SEEDS = (101, 102, 103)
HYBRID_SIZES = (4, 8, 16, 32)
QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
NEIGHBOR = shared_config.STATE_INDEX_NEIGHBOR_SAMPLING_RATE

# cell -> (n_agents, channel capacity or None for the default 2)
CELLS = {"n4": (4, None), "n8": (8, None), "n16": (16, None), "n32": (32, None),
         "n32c16": (32, 16), "n64": (64, None)}
# cell -> {policy name: (model directory, onnx stem, neighbour signal masked)}
LEARNED = {
    "n4": {"qmix": ("n4", "qmix", True)},
    "n8": {"qmix": ("n8", "qmix", True)},
    "n16": {"qmix": ("n16", "qmix", True), "mappo": ("n16", "mappo", True),
            "mappo_tuned": ("n16", "mappo_tuned", True)},
    "n32": {"qmix": ("n32", "qmix", True), "vdn": ("n32", "vdn", True), "iql": ("n32", "iql", True),
            "qtran": ("n32", "qtran", True), "qmix_mf": ("n32", "qmix_mf", False),
            "mappo": ("n32", "mappo", True), "mappo_tuned": ("n32", "mappo_tuned", True)},
    "n32c16": {"qmix": ("n32c16", "qmix", True)},
    "n64": {"qmix": ("n64", "qmix", True), "qmix_from_n32": ("n32", "qmix", True)},
}


def _model_paths() -> List[Path]:
    return sorted({OUT / "models" / d / f"{stem}_seed{s}.onnx"
                   for cell in LEARNED.values() for d, stem, _ in cell.values() for s in TRAIN_SEEDS})


def _replicas(model_dir: str, stem: str, masked: bool) -> List[ObservationMaskPolicy]:
    return [ObservationMaskPolicy(ONNXPolicy(OUT / "models" / model_dir / f"{stem}_seed{s}.onnx",
                                             include_agent_id=False), [NEIGHBOR] if masked else [])
            for s in TRAIN_SEEDS]


class Hybrid:
    """QMIX greedy action when its Q-gap is at least ``margin``, else the threshold rule."""

    def __init__(self, qmix: ObservationMaskPolicy, margin: float):
        self.qmix, self.margin, self.rule = qmix, margin, EntropyThreshold()
        self.gaps: List[float] = []

    def select_action(self, agent_id: str, obs: np.ndarray, info: dict) -> int:
        learned = self.qmix.select_action(agent_id, obs, info)  # always run: keeps the GRU state current
        q = self.qmix.last_q[agent_id]
        gap = abs(float(q[shared_config.ACTION_SAMPLE] - q[shared_config.ACTION_SLEEP]))
        self.gaps.append(gap)
        return learned if gap >= self.margin else self.rule.select_action(agent_id, obs, info)


def run_episode(policy: Any, n: int, seed: int, capacity: Optional[int] = None) -> Dict[str, float]:
    """evaluate_scaling.run_episode plus a channel-capacity override (that file is hash-locked)."""
    env = ScaledIoTSensorEnv(scenario=SCENARIO, regime=REGIME, seed=seed, num_agents=n,
                             channel_capacity=capacity)
    obs, infos = env.reset(seed=seed)
    inner = policy.qmix if isinstance(policy, Hybrid) else policy
    if isinstance(inner, ObservationMaskPolicy):
        reset_policy(inner.policy, env.possible_agents)
    else:
        policy.reset(seed)
    totals: Dict[str, float] = dict.fromkeys(METRICS, 0.0)
    events = captures = 0
    aoi: List[float] = []
    step, done = 0, False
    while not done:
        actions = {aid: policy.select_action(aid, obs[aid], {"timestep": step,
                                                             "action_mask": infos[aid]["action_mask"]})
                   for aid in env.possible_agents}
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
    totals["energy"] /= n
    return totals


def _select_one(n: int) -> Dict[str, Any]:
    replicas = _replicas(f"n{n}", "qmix", True)
    probe = [Hybrid(p, 0.0) for p in replicas]
    for h in probe:
        for seed in shared_config.VAL_SEEDS:
            run_episode(h, n, seed)
    gaps = np.concatenate([h.gaps for h in probe])
    margins = [float(np.quantile(gaps, q)) for q in QUANTILES[:-1]] + [float(np.inf)]
    scores = []
    for m in margins:
        rewards = [np.mean([run_episode(Hybrid(p, m), n, seed)["reward"] for p in replicas])
                   for seed in shared_config.VAL_SEEDS]
        scores.append(float(np.mean(rewards)))
    best = max(range(len(margins)), key=lambda i: (scores[i], i))  # ties -> larger margin
    print(f"hybrid n={n}: margins {np.round(margins, 4).tolist()} rewards {np.round(scores, 2).tolist()}",
          flush=True)
    return {"n": n, "quantiles": list(QUANTILES), "margins": margins, "validation_reward": scores,
            "selected_quantile": QUANTILES[best], "selected_margin": margins[best]}


def select_hybrid() -> None:
    if SELECTION.exists():
        raise SystemExit(f"{SELECTION} already written; selection is done once")
    with ProcessPoolExecutor(max_workers=len(HYBRID_SIZES)) as pool:
        rows = list(pool.map(_select_one, HYBRID_SIZES))
    SELECTION.write_text(json.dumps({"validation_seeds": list(shared_config.VAL_SEEDS),
                                     "rule": json.loads(PREREG.read_text())["hybrid"],
                                     "by_n": {str(r["n"]): r for r in rows}}, indent=2) + "\n")
    print(f"wrote {SELECTION}")


def _roster(cell: str) -> Dict[str, List[Any]]:
    n, capacity = CELLS[cell]
    roster: Dict[str, List[Any]] = {"threshold": [EntropyThreshold()], "battery_threshold": [BatteryEntropy()],
                                    "greedy": [GreedyHeuristic()]}
    if capacity is None:
        roster["slotted_threshold"] = [SlottedThreshold(n)]
    for name, spec in LEARNED[cell].items():
        roster[name] = _replicas(*spec)
    if n in HYBRID_SIZES and capacity is None:
        margin = json.loads(SELECTION.read_text())["by_n"][str(n)]["selected_margin"]
        roster["hybrid"] = [Hybrid(p, margin) for p in _replicas(f"n{n}", "qmix", True)]
    return roster


def _evaluate_cell(cell: str) -> List[Dict[str, Any]]:
    n, capacity = CELLS[cell]
    rows = []
    for name, replicas in _roster(cell).items():
        for seed in FINAL_SEEDS:
            per = [run_episode(p, n, seed, capacity) for p in replicas]
            rows.append({"cell": cell, "n_agents": n, "channel_capacity": capacity or 2, "policy": name,
                         "environment_seed": seed, **{m: float(np.mean([r[m] for r in per])) for m in METRICS}})
        print(f"{cell} {name} done", flush=True)
    return rows


def _diff(raw: pd.DataFrame, cell: str, first: str, second: str) -> np.ndarray:
    r = raw[raw.cell == cell].set_index(["policy", "environment_seed"])["reward"]
    return (r[first] - r[second]).sort_index().to_numpy()


def analyse(raw: pd.DataFrame, plan: Dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = []
    for (cell, name), g in raw.groupby(["cell", "policy"]):
        row = {"cell": cell, "policy": name}
        for m in METRICS:
            row[m] = g[m].mean()
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = _ci(g[m].to_numpy())
        summary.append(row)
    comps = []
    for c in plan["primary_comparisons"]:
        if c["cell"] == "interaction":
            d = _diff(raw, "n32", "qmix", "threshold") - _diff(raw, "n32c16", "qmix", "threshold")
        else:
            d = _diff(raw, c["cell"], c["first"], c["second"])
        t, p = stats.ttest_1samp(d, 0.0)
        lo, hi = _ci(d)
        comps.append({"cell": c["cell"], "first": c["first"], "second": c["second"],
                      "mean_reward_diff": d.mean(), "ci_low": lo, "ci_high": hi, "t": t, "p": p,
                      "cohens_dz": d.mean() / d.std(ddof=1), "first_wins_seeds": int((d > 0).sum())})
    comps = pd.DataFrame(comps)
    comps["p_holm"] = _holm(comps.p.to_numpy())
    comps["win"] = (comps.ci_low > 0) & (comps.p_holm <= 0.05)
    return pd.DataFrame(summary), comps


def main() -> None:
    plan = json.loads(PREREG.read_text())
    if not SELECTION.exists():
        raise SystemExit("Run --select-hybrid first (validation seeds only)")
    paths = _model_paths()
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing frozen models: {missing}")
    lock = FinalSplitLock(FINAL, {
        "final_seeds": list(FINAL_SEEDS),
        "model_fingerprints": {str(p.relative_to(ROOT_DIR)): _sha256(p) for p in paths},
        "analysis_sha256": _sha256(Path(__file__)),
        "environment_sha256": _sha256(ROOT_DIR / "environment" / "scaled_env.py"),
        "preregistration_sha256": _sha256(PREREG),
        "hybrid_selection_sha256": _sha256(SELECTION),
    })
    lock.acquire()
    with ProcessPoolExecutor(max_workers=len(CELLS)) as pool:
        raw = pd.DataFrame([r for rows in pool.map(_evaluate_cell, list(CELLS)) for r in rows])
    summary, comps = analyse(raw, plan)
    atomic_dataframe_csv(raw, FINAL / "per_seed.csv")
    atomic_dataframe_csv(summary, FINAL / "summary.csv")
    atomic_dataframe_csv(comps, FINAL / "paired_comparisons.csv")
    lock.mark_complete({"rows": len(raw)})
    pd.set_option("display.width", 220)
    print(summary[["cell", "policy", *METRICS]].round(3).to_string(index=False))
    print(comps.round(4).to_string(index=False))


if __name__ == "__main__":
    select_hybrid() if "--select-hybrid" in sys.argv else main()
