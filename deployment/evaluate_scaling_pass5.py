"""Phase 2 scaling study, pass 5: frozen QMIX plus random thinning vs the pass-4 tuned threshold.

Plan frozen in results/scaling/PREREGISTRATION_PASS5.json. No training.

    python deployment/evaluate_scaling_pass5.py --select-thinning   # validation seeds 201-210 only, once
    python deployment/evaluate_scaling_pass5.py                     # opens final seeds 77001-77030 once
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import shared_config
from deployment.evaluate_all import EntropyThreshold
from deployment.evaluate_scaling import METRICS, OUT, _sha256
from deployment.evaluate_scaling_pass3 import run_episode
from deployment.evaluate_scaling_pass4 import SEEDS5, TunedThreshold, _replicas, analyse
from deployment.split_lock import FinalSplitLock, atomic_dataframe_csv
from environment.scaled_env import reset_policy
from training.policy_runtime import ObservationMaskPolicy

PREREG = OUT / "PREREGISTRATION_PASS5.json"
FINAL = OUT / "final_pass5"
SELECTION = OUT / "pass5_thinning_selection.json"
THRESHOLD_SELECTION = OUT / "pass4_threshold_selection.json"
FINAL_SEEDS = tuple(range(77001, 77031))
SIZES = (16, 32, 64)
PS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)


class Thinned:
    """QMIX greedy action, with each SAMPLE kept with probability ``p`` (one draw per agent and step)."""

    def __init__(self, qmix: ObservationMaskPolicy, n: int, p: float):
        self.qmix, self.n, self.p = qmix, n, p
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        # run_episode only resets ObservationMaskPolicy itself, so reset the GRU state here.
        reset_policy(self.qmix.policy, [f"agent_{i}" for i in range(self.n)])
        self.rng = np.random.default_rng(seed)

    def select_action(self, agent_id: str, obs: np.ndarray, info: dict) -> int:
        keep = self.rng.random() < self.p  # drawn every call so the stream does not depend on obs
        action = self.qmix.select_action(agent_id, obs, info)
        return action if action != shared_config.ACTION_SAMPLE or keep else shared_config.ACTION_SLEEP


def _qmix(n: int) -> List[ObservationMaskPolicy]:
    return _replicas(n, "qmix", SEEDS5)


def _select_one(n: int) -> Dict[str, Any]:
    replicas = _qmix(n)
    scores = [float(np.mean([run_episode(Thinned(q, n, p), n, s)["reward"]
                             for q in replicas for s in shared_config.VAL_SEEDS])) for p in PS]
    best = max(range(len(PS)), key=lambda i: (scores[i], -i))  # ties -> larger p (earlier in grid)
    print(f"thinning n={n}: p={PS[best]} val reward {scores[best]:.2f}", flush=True)
    return {"n": n, "grid": [{"p": p, "validation_reward": r} for p, r in zip(PS, scores)],
            "p": PS[best], "validation_reward": scores[best]}


def select_thinning() -> None:
    if SELECTION.exists():
        raise SystemExit(f"{SELECTION} already written; selection is done once")
    with ProcessPoolExecutor(max_workers=len(SIZES)) as pool:
        rows = list(pool.map(_select_one, SIZES))
    SELECTION.write_text(json.dumps({"validation_seeds": list(shared_config.VAL_SEEDS),
                                     "rule": json.loads(PREREG.read_text())["qmix_thinned"],
                                     "by_n": {str(r["n"]): r for r in rows}}, indent=2) + "\n")
    print(f"wrote {SELECTION}")


def _roster(n: int) -> Dict[str, List[Any]]:
    tau_p = json.loads(THRESHOLD_SELECTION.read_text())["by_n"][str(n)]
    p = json.loads(SELECTION.read_text())["by_n"][str(n)]["p"]
    return {"threshold": [EntropyThreshold()],
            "tuned_threshold": [TunedThreshold(tau_p["tau"], tau_p["p"])],
            "qmix": _qmix(n),
            "qmix_thinned": [Thinned(q, n, p) for q in _qmix(n)]}


def _evaluate_size(n: int) -> List[Dict[str, Any]]:
    rows = []
    for name, replicas in _roster(n).items():
        for seed in FINAL_SEEDS:
            per = [run_episode(p, n, seed) for p in replicas]
            rows.append({"cell": f"n{n}", "n_agents": n, "policy": name, "environment_seed": seed,
                         **{m: float(np.mean([r[m] for r in per])) for m in METRICS}})
        print(f"n{n} {name} done", flush=True)
    return rows


def main() -> None:
    plan = json.loads(PREREG.read_text())
    if not SELECTION.exists():
        raise SystemExit("Run --select-thinning first (validation seeds only)")
    paths = sorted(OUT / "models" / f"n{n}" / f"qmix_seed{s}.onnx" for n in SIZES for s in SEEDS5)
    missing = [p.relative_to(ROOT_DIR).as_posix() for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing frozen models: {missing}")
    lock = FinalSplitLock(FINAL, {
        "final_seeds": list(FINAL_SEEDS),
        "model_fingerprints": {p.relative_to(ROOT_DIR).as_posix(): _sha256(p) for p in paths},
        "analysis_sha256": _sha256(Path(__file__)),
        "pass4_code_sha256": _sha256(ROOT_DIR / "deployment" / "evaluate_scaling_pass4.py"),
        "runner_sha256": _sha256(ROOT_DIR / "deployment" / "evaluate_scaling_pass3.py"),
        "environment_sha256": _sha256(ROOT_DIR / "environment" / "scaled_env.py"),
        "preregistration_sha256": _sha256(PREREG),
        "thinning_selection_sha256": _sha256(SELECTION),
        "threshold_selection_sha256": _sha256(THRESHOLD_SELECTION),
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
    select_thinning() if "--select-thinning" in sys.argv else main()
