"""Phase 2 scaling study, pass 4: per-N tuned threshold, 5 QMIX seeds, curriculum MAPPO.

Plan frozen in results/scaling/PREREGISTRATION_PASS4.json before training.

    python deployment/evaluate_scaling_pass4.py --select-threshold   # validation seeds 201-210 only, once
    python deployment/evaluate_scaling_pass4.py                      # opens final seeds 76001-76030 once
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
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
from deployment.evaluate_scaling import METRICS, OUT, SlottedThreshold, _ci, _sha256
from deployment.evaluate_scaling_pass2 import _holm
from deployment.evaluate_scaling_pass3 import NEIGHBOR, run_episode
from deployment.split_lock import FinalSplitLock, atomic_dataframe_csv
from training.policy_runtime import ONNXPolicy, ObservationMaskPolicy

PREREG = OUT / "PREREGISTRATION_PASS4.json"
FINAL = OUT / "final_pass4"
SELECTION = OUT / "pass4_threshold_selection.json"
FINAL_SEEDS = tuple(range(76001, 76031))
SIZES = (4, 8, 16, 32, 64)
TAUS = (0.4, 0.5, 0.6, 0.7, 0.8)
PS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
SEEDS3, SEEDS5 = (101, 102, 103), (101, 102, 103, 104, 105)
# cell -> {policy: (onnx stem, training seeds)}; all masked like pass 3.
LEARNED = {
    4: {"qmix": ("qmix", SEEDS3)},
    8: {"qmix": ("qmix", SEEDS3), "mappo_curriculum": ("mappo_curriculum", SEEDS3)},
    16: {"qmix": ("qmix", SEEDS5), "mappo_tuned": ("mappo_tuned", SEEDS3),
         "mappo_curriculum": ("mappo_curriculum", SEEDS3)},
    32: {"qmix": ("qmix", SEEDS5), "mappo_tuned": ("mappo_tuned", SEEDS3),
         "mappo_curriculum": ("mappo_curriculum", SEEDS3)},
    64: {"qmix": ("qmix", SEEDS5)},
}


class TunedThreshold(EntropyThreshold):
    """Threshold rule at proxy level ``tau``, each would-be sample kept with probability ``p``."""

    def __init__(self, tau: float, p: float):
        self.tau, self.p = tau, p
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, agent_id: str, obs: np.ndarray, info: dict) -> int:
        keep = self.rng.random() < self.p  # drawn every call so the stream does not depend on obs
        sample = obs[shared_config.STATE_INDEX_EVENT_PROXY] >= self.tau and info["action_mask"][1] and keep
        return shared_config.ACTION_SAMPLE if sample else shared_config.ACTION_SLEEP


def _model_paths() -> List[Path]:
    return sorted({OUT / "models" / f"n{n}" / f"{stem}_seed{s}.onnx"
                   for n, cell in LEARNED.items() for stem, seeds in cell.values() for s in seeds})


def _replicas(n: int, stem: str, seeds: tuple) -> List[ObservationMaskPolicy]:
    return [ObservationMaskPolicy(ONNXPolicy(OUT / "models" / f"n{n}" / f"{stem}_seed{s}.onnx",
                                             include_agent_id=False), [NEIGHBOR]) for s in seeds]


def _select_one(n: int) -> Dict[str, Any]:
    grid = list(itertools.product(TAUS, PS))  # tau ascending, then p descending
    scores = [float(np.mean([run_episode(TunedThreshold(t, p), n, s)["reward"] for s in shared_config.VAL_SEEDS]))
              for t, p in grid]
    best = max(range(len(grid)), key=lambda i: (scores[i], -i))  # ties -> earlier grid entry
    print(f"tuned threshold n={n}: tau={grid[best][0]} p={grid[best][1]} val reward {scores[best]:.2f}", flush=True)
    return {"n": n, "grid": [{"tau": t, "p": p, "validation_reward": r} for (t, p), r in zip(grid, scores)],
            "tau": grid[best][0], "p": grid[best][1], "validation_reward": scores[best]}


def select_threshold() -> None:
    if SELECTION.exists():
        raise SystemExit(f"{SELECTION} already written; selection is done once")
    with ProcessPoolExecutor(max_workers=len(SIZES)) as pool:
        rows = list(pool.map(_select_one, SIZES))
    SELECTION.write_text(json.dumps({"validation_seeds": list(shared_config.VAL_SEEDS),
                                     "rule": json.loads(PREREG.read_text())["tuned_threshold"],
                                     "by_n": {str(r["n"]): r for r in rows}}, indent=2) + "\n")
    print(f"wrote {SELECTION}")


def _roster(n: int) -> Dict[str, List[Any]]:
    chosen = json.loads(SELECTION.read_text())["by_n"][str(n)]
    roster: Dict[str, List[Any]] = {
        "threshold": [EntropyThreshold()], "tuned_threshold": [TunedThreshold(chosen["tau"], chosen["p"])],
        "battery_threshold": [BatteryEntropy()], "greedy": [GreedyHeuristic()],
        "slotted_threshold": [SlottedThreshold(n)]}
    for name, (stem, seeds) in LEARNED[n].items():
        roster[name] = _replicas(n, stem, seeds)
    return roster


def _evaluate_size(n: int) -> List[Dict[str, Any]]:
    rows = []
    for name, replicas in _roster(n).items():
        for seed in FINAL_SEEDS:
            per = [run_episode(p, n, seed) for p in replicas]
            rows.append({"cell": f"n{n}", "n_agents": n, "policy": name, "environment_seed": seed,
                         **{m: float(np.mean([r[m] for r in per])) for m in METRICS}})
        print(f"n{n} {name} done", flush=True)
    return rows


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
        r = raw[raw.cell == c["cell"]].set_index(["policy", "environment_seed"])["reward"]
        d = (r[c["first"]] - r[c["second"]]).sort_index().to_numpy()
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
        raise SystemExit("Run --select-threshold first (validation seeds only)")
    paths = _model_paths()
    missing = [p.relative_to(ROOT_DIR).as_posix() for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing frozen models: {missing}")
    lock = FinalSplitLock(FINAL, {
        "final_seeds": list(FINAL_SEEDS),
        "model_fingerprints": {p.relative_to(ROOT_DIR).as_posix(): _sha256(p) for p in paths},
        "analysis_sha256": _sha256(Path(__file__)),
        "runner_sha256": _sha256(ROOT_DIR / "deployment" / "evaluate_scaling_pass3.py"),
        "environment_sha256": _sha256(ROOT_DIR / "environment" / "scaled_env.py"),
        "preregistration_sha256": _sha256(PREREG),
        "threshold_selection_sha256": _sha256(SELECTION),
    })
    lock.acquire()
    with ProcessPoolExecutor(max_workers=len(SIZES)) as pool:
        raw = pd.DataFrame([r for rows in pool.map(_evaluate_size, SIZES) for r in rows])
    summary, comps = analyse(raw, plan)
    atomic_dataframe_csv(raw, FINAL / "per_seed.csv")
    atomic_dataframe_csv(summary, FINAL / "summary.csv")
    atomic_dataframe_csv(comps, FINAL / "paired_comparisons.csv")
    lock.mark_complete({"rows": len(raw)})
    pd.set_option("display.width", 220)
    print(summary[["cell", "policy", *METRICS]].round(3).to_string(index=False))
    print(comps.round(4).to_string(index=False))


if __name__ == "__main__":
    select_threshold() if "--select-threshold" in sys.argv else main()
