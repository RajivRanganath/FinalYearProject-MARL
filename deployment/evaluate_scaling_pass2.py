"""Phase 2 scaling study, pass 2: N=32 and the MAPPO-vs-IPPO critic comparison.

Plan frozen in results/scaling/PREREGISTRATION_PASS2.json before training.
Opens final seeds 74001-74030 exactly once. Reuses the pass-1 episode runner;
evaluate_scaling.py itself is left unchanged because its hash is in the pass-1 lock.

    venv/bin/python deployment/evaluate_scaling_pass2.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from deployment.evaluate_all import BatteryEntropy, EntropyThreshold, GreedyHeuristic
from deployment.evaluate_scaling import METRICS, OUT, SlottedThreshold, _ci, _learned, _sha256, run_episode
from deployment.split_lock import FinalSplitLock, atomic_dataframe_csv

PREREG = OUT / "PREREGISTRATION_PASS2.json"
FINAL = OUT / "final_pass2"
FINAL_SEEDS = tuple(range(74001, 74031))
SIZES = (4, 8, 16, 32)


def _roster(n: int, models: dict) -> dict:
    roster = {
        "threshold": [EntropyThreshold()],
        "slotted_threshold": [SlottedThreshold(n)],
        "battery_threshold": [BatteryEntropy()],
        "greedy": [GreedyHeuristic()],
    }
    for alg, sizes in models.items():
        if n in sizes:
            roster[alg] = _learned(alg, n)
        if n != 4 and alg in {"qmix", "mappo"}:
            roster[f"{alg}_from_n4"] = _learned(alg, 4)
    return roster


def _evaluate_size(args: tuple) -> list:
    n, models = args
    rows = []
    for name, replicas in _roster(n, models).items():
        for seed in FINAL_SEEDS:
            per = [run_episode(p, n, seed) for p in replicas]
            rows.append({"n_agents": n, "policy": name, "environment_seed": seed,
                         **{m: float(np.mean([r[m] for r in per])) for m in METRICS}})
        print(f"n={n} {name} done", flush=True)
    return rows


def _holm(p: np.ndarray) -> np.ndarray:
    order, m, running = np.argsort(p), len(p), 0.0
    adjusted = np.empty(m)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def analyse(raw: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = []
    for (n, name), g in raw.groupby(["n_agents", "policy"]):
        row = {"n_agents": n, "policy": name}
        for m in METRICS:
            row[m] = g[m].mean()
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = _ci(g[m].to_numpy())
        summary.append(row)
    comps = []
    for c in plan["primary_comparisons"]:
        cell = raw[raw.n_agents == c["n"]].set_index(["policy", "environment_seed"])["reward"]
        d = (cell[c["learned"]] - cell[c["heuristic"]]).to_numpy()
        t, p = stats.ttest_1samp(d, 0.0)
        lo, hi = _ci(d)
        comps.append({"n_agents": c["n"], "first": c["learned"], "second": c["heuristic"],
                      "mean_reward_diff": d.mean(), "ci_low": lo, "ci_high": hi, "t": t, "p": p,
                      "cohens_dz": d.mean() / d.std(ddof=1), "first_wins_seeds": int((d > 0).sum())})
    comps = pd.DataFrame(comps)
    comps["p_holm"] = _holm(comps.p.to_numpy())
    comps["win"] = (comps.ci_low > 0) & (comps.p_holm <= 0.05)
    return pd.DataFrame(summary), comps


def main() -> None:
    plan = json.loads(PREREG.read_text())
    models_plan = {alg: tuple(sizes) for alg, sizes in plan["evaluated_models"].items()}
    paths = sorted(
        OUT / "models" / f"n{n}" / f"{alg}_seed{s}.onnx"
        for alg, sizes in models_plan.items() for n in sizes for s in (101, 102, 103)
    )
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing frozen models: {missing}")
    lock = FinalSplitLock(FINAL, {
        "final_seeds": list(FINAL_SEEDS),
        "model_fingerprints": {str(p.relative_to(ROOT_DIR)): _sha256(p) for p in paths},
        "analysis_sha256": _sha256(Path(__file__)),
        "runner_sha256": _sha256(ROOT_DIR / "deployment" / "evaluate_scaling.py"),
        "preregistration_sha256": _sha256(PREREG),
    })
    lock.acquire()
    with ProcessPoolExecutor(max_workers=len(SIZES)) as pool:
        raw = pd.DataFrame([r for rows in pool.map(_evaluate_size, [(n, models_plan) for n in SIZES]) for r in rows])
    summary, comps = analyse(raw, plan)
    atomic_dataframe_csv(raw, FINAL / "per_seed.csv")
    atomic_dataframe_csv(summary, FINAL / "summary.csv")
    atomic_dataframe_csv(comps, FINAL / "paired_comparisons.csv")
    lock.mark_complete({"rows": len(raw)})
    pd.set_option("display.width", 200)
    print(summary[["n_agents", "policy", *METRICS]].round(3).to_string(index=False))
    print(comps.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
