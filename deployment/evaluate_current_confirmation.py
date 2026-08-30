"""Fresh split-locked replication of frozen Extended policies on current code.

This protocol validates the current evaluator/environment against the frozen
historical Extended ONNX policies. It does not claim that those weights were
trained by the current code. Selection and final seeds are new and irreversible.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from deployment.evaluate_all import evaluate_episode
from deployment.evaluate_training_v3 import (
    CANDIDATES,
    _candidate_comparisons,
    _fingerprints,
    _git_sha,
    _model_paths,
    _policy_sets,
    _promotion_decision,
    _sha256,
    _summaries,
    _write_report,
)
from deployment.split_lock import FinalSplitLock, atomic_dataframe_csv


RESULT_ROOT = ROOT_DIR / "results" / "current_confirmation"
PREREGISTRATION = RESULT_ROOT / "PREREGISTRATION.json"
SELECTION_SEEDS = tuple(range(61_001, 61_021))
FINAL_SEEDS = tuple(range(62_001, 62_031))


def _atomic_json(payload: Dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _protocol_worktree_dirty() -> bool:
    """Ignore only the user's unrelated, untracked literature workspace."""

    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    relevant = []
    for line in result.stdout.splitlines():
        path = line[3:].strip().strip('"')
        if not path.startswith("Literature_survey/"):
            relevant.append(line)
    return bool(relevant)


def _load_and_verify_preregistration(
    model_hashes: Dict[str, str], analysis_hashes: Dict[str, str]
) -> Dict[str, Any]:
    if not PREREGISTRATION.is_file():
        raise RuntimeError(f"Missing preregistration: {PREREGISTRATION}")
    protocol = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    if protocol.get("status") != "PRELOCKED_BEFORE_EVALUATION":
        raise RuntimeError("Current confirmation is not marked prelocked")
    if protocol.get("selection_seeds") != list(SELECTION_SEEDS):
        raise RuntimeError("Selection seeds differ from preregistration")
    if protocol.get("final_seeds_locked") != list(FINAL_SEEDS):
        raise RuntimeError("Final seeds differ from preregistration")
    if protocol.get("model_fingerprints") != model_hashes:
        raise RuntimeError("Frozen policy fingerprints differ from preregistration")
    if protocol.get("analysis_fingerprints") != analysis_hashes:
        raise RuntimeError("Current analysis fingerprints differ from preregistration")
    return protocol


def evaluate(split: str) -> pd.DataFrame:
    if split not in {"selection", "final"}:
        raise ValueError("split must be selection or final")

    paths = _model_paths()
    model_hashes, analysis_hashes = _fingerprints(paths)
    analysis_hashes["deployment/evaluate_current_confirmation.py"] = _sha256(
        ROOT_DIR / "deployment/evaluate_current_confirmation.py"
    )
    protocol = _load_and_verify_preregistration(model_hashes, analysis_hashes)
    pre_run_git_sha = _git_sha()
    pre_run_worktree_dirty = _protocol_worktree_dirty()
    if pre_run_worktree_dirty:
        raise RuntimeError("Commit protocol changes before consuming a confirmation split")

    seeds = SELECTION_SEEDS if split == "selection" else FINAL_SEEDS
    candidate = None
    decision_path = RESULT_ROOT / "selection" / "selection_decision.json"
    if split == "final":
        if not (RESULT_ROOT / "selection" / "CONSUMPTION_COMPLETE.json").is_file():
            raise RuntimeError("Selection must complete before final evaluation")
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        candidate = decision.get("promoted_candidate")
        if candidate not in CANDIDATES:
            raise RuntimeError("No candidate passed the predeclared promotion rule")
        if decision.get("model_fingerprints") != model_hashes:
            raise RuntimeError("Model fingerprints changed after selection")
        if decision.get("analysis_fingerprints") != analysis_hashes:
            raise RuntimeError("Analysis fingerprints changed after selection")

    output = RESULT_ROOT / split
    lock = FinalSplitLock(output, {
        "protocol": "current_confirmation_v1",
        "split": split,
        "environment_seeds": list(seeds),
        "scope": protocol["scope"],
        "git_sha_before_consumption": pre_run_git_sha,
        "git_worktree_dirty_before_consumption": pre_run_worktree_dirty,
    })
    lock.acquire()

    rows: List[Dict[str, Any]] = []
    for label, policies in _policy_sets(paths, candidate).items():
        print(f"EVALUATE {label} ({len(policies)} replica(s))")
        for policy in policies:
            for seed in seeds:
                metric, _, _, _ = evaluate_episode(
                    label, policy, "volatile", "coordinated", seed
                )
                rows.append(metric)

    raw = pd.DataFrame(rows)
    summary, per_environment = _summaries(raw)
    comparisons = _candidate_comparisons(per_environment)
    if split == "selection":
        decision = _promotion_decision(comparisons)
        decision.update({
            "scope": protocol["scope"],
            "selection_seeds": list(seeds),
            "final_seeds_locked": list(FINAL_SEEDS),
            "model_fingerprints": model_hashes,
            "analysis_fingerprints": analysis_hashes,
        })
    else:
        decision = json.loads(decision_path.read_text(encoding="utf-8"))

    atomic_dataframe_csv(raw, output / "raw.csv")
    atomic_dataframe_csv(per_environment, output / "per_environment_seed.csv")
    atomic_dataframe_csv(summary, output / "summary.csv")
    atomic_dataframe_csv(comparisons, output / "candidate_comparisons.csv")
    if split == "selection":
        _atomic_json(decision, decision_path)
    _atomic_json({
        "status": "CURRENT_CODE_FROZEN_POLICY_REPLICATION",
        "scope": protocol["scope"],
        "split": split,
        "environment_seeds": list(seeds),
        "candidate": candidate,
        "git_sha_before_consumption": pre_run_git_sha,
        "git_worktree_dirty_before_consumption": pre_run_worktree_dirty,
        "model_fingerprints": model_hashes,
        "analysis_fingerprints": analysis_hashes,
    }, output / "evaluation_manifest.json")
    _write_report(output, split, summary, comparisons, decision)
    lock.mark_complete({
        "row_count": len(raw),
        "promoted_candidate": decision.get("promoted_candidate"),
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["selection", "final"], default="selection")
    args = parser.parse_args()
    summary = evaluate(args.split)
    print(summary[[
        "policy",
        "raw_episode_reward_mean",
        "event_recall_mean",
        "total_energy_consumption_mean",
        "mean_aoi_mean",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
