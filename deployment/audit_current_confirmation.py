"""Fail-closed audit of the fresh current-code frozen-policy confirmation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import shared_config
from deployment.evaluate_current_confirmation import FINAL_SEEDS, SELECTION_SEEDS


RESULT_ROOT = ROOT_DIR / "results/current_confirmation"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit() -> Dict[str, Any]:
    protocol = json.loads((RESULT_ROOT / "PREREGISTRATION.json").read_text())
    checks: Dict[str, bool] = {}
    checks["protocol_prelocked"] = protocol["status"] == "PRELOCKED_BEFORE_EVALUATION"
    checks["selection_seeds_match"] = protocol["selection_seeds"] == list(SELECTION_SEEDS)
    checks["final_seeds_match"] = protocol["final_seeds_locked"] == list(FINAL_SEEDS)
    historical = set(shared_config.TRAIN_SEEDS + shared_config.VAL_SEEDS + shared_config.TEST_SEEDS)
    checks["splits_disjoint"] = (
        set(SELECTION_SEEDS).isdisjoint(FINAL_SEEDS)
        and set(SELECTION_SEEDS).isdisjoint(historical)
        and set(FINAL_SEEDS).isdisjoint(historical)
    )
    checks["model_fingerprints_match"] = all(
        (ROOT_DIR / name).is_file() and _sha256(ROOT_DIR / name) == digest
        for name, digest in protocol["model_fingerprints"].items()
    )
    checks["analysis_fingerprints_match"] = all(
        (ROOT_DIR / name).is_file() and _sha256(ROOT_DIR / name) == digest
        for name, digest in protocol["analysis_fingerprints"].items()
    )

    split_details: Dict[str, Any] = {}
    expected = {"selection": (SELECTION_SEEDS, 160), "final": (FINAL_SEEDS, 210)}
    for split, (seeds, rows) in expected.items():
        root = RESULT_ROOT / split
        started = json.loads((root / "CONSUMPTION_STARTED.json").read_text())
        complete = json.loads((root / "CONSUMPTION_COMPLETE.json").read_text())
        raw = pd.read_csv(root / "raw.csv")
        checks[f"{split}_consumption_complete"] = (
            started["state"] == "STARTED"
            and complete["state"] == "COMPLETE"
            and complete["row_count"] == rows
        )
        checks[f"{split}_cardinality"] = (
            len(raw) == rows
            and set(raw["environment_seed"]) == set(seeds)
            and raw.groupby("policy")["environment_seed"].nunique().eq(len(seeds)).all()
        )
        checks[f"{split}_clean_before_consumption"] = (
            complete["git_worktree_dirty_before_consumption"] is False
        )
        split_details[split] = {
            "rows": len(raw),
            "environment_seed_count": raw["environment_seed"].nunique(),
            "git_sha_before_consumption": complete["git_sha_before_consumption"],
        }

    decision = json.loads(
        (RESULT_ROOT / "selection/selection_decision.json").read_text()
    )
    checks["selection_gate_promoted_unanimous"] = (
        decision["promoted_candidate"] == "QMIX Unanimous Ensemble"
        and decision["candidate_evidence"]["QMIX Unanimous Ensemble"]["passed"] is True
        and decision["candidate_evidence"]["QMIX Majority Ensemble"]["passed"] is False
    )
    final_comparisons = pd.read_csv(RESULT_ROOT / "final/candidate_comparisons.csv")
    reward = final_comparisons[
        (final_comparisons["candidate"] == "QMIX Unanimous Ensemble")
        & (final_comparisons["comparator"] == "Extended QMIX Replica Mean")
        & (final_comparisons["metric"] == "raw_episode_reward")
    ].iloc[0]
    checks["final_reward_replication_positive"] = (
        reward["ci95_low"] > 0.0 and reward["p_value_holm"] <= 0.05
    )

    checks = {name: bool(value) for name, value in checks.items()}
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": protocol["scope"],
        "checks": checks,
        "split_details": split_details,
        "final_reward_advantage": float(reward["engineering_advantage_mean"]),
        "final_reward_ci95": [float(reward["ci95_low"]), float(reward["ci95_high"])],
        "final_reward_p_holm": float(reward["p_value_holm"]),
    }
    output = RESULT_ROOT / "audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "PASS":
        failed = [name for name, value in checks.items() if not value]
        raise SystemExit(f"Current confirmation audit failed: {failed}")
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
