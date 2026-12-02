"""Quantization-approach comparison for the promoted recurrent policy.

Runs the real ONNX Runtime quantizers and the real environment on one
Extended replica with deliberately tiny calibration / test / seed budgets so
the suite stays fast. The shipped comparison report uses the full budgets.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from hardware_eval import compare_quantization as cq

ROOT = Path(__file__).resolve().parents[1]
FLOAT_MODEL = ROOT / "results/upgrade_models/extended/coordinated/qmix_seed101.onnx"

TINY = dict(calibration_sequence_count=4, calibration_steps_per_sequence=5,
            test_sequence_count=6, test_steps_per_sequence=5)


def test_variant_table_starts_with_the_shipped_ptq_configuration():
    names = list(cq.VARIANTS)
    assert names[0] == "static_ptq_entropy_per_tensor"
    spec = cq.VARIANTS[names[0]]
    assert spec["family"] == "static_ptq"
    assert spec["calibrate_method"] == "Entropy"
    assert spec["activation_type"] == "QUInt8"
    assert spec["weight_type"] == "QInt8"
    assert spec["per_channel"] is False
    assert {"static_ptq", "dynamic", "fp16", "qat_distillation"} <= {v["family"] for v in cq.VARIANTS.values()}


@pytest.mark.parametrize("name", [n for n, v in cq.VARIANTS.items() if v["family"] != "qat_distillation"])
def test_each_non_qat_variant_yields_a_loadable_model_and_fidelity_metrics(name, tmp_path):
    result = cq.evaluate_variant(name, FLOAT_MODEL, tmp_path, seed=7, **TINY)
    sess = ort.InferenceSession(str(result["model_path"]))
    assert [i.name for i in sess.get_inputs()] == ["obs", "hidden_state_in"]
    assert [o.name for o in sess.get_outputs()] == ["q_values", "hidden_state_out"]
    m = result["fidelity"]
    assert 0.0 <= m["action_concordance_percentage"] <= 100.0
    assert m["mean_absolute_error_q_values"] >= 0.0
    assert m["test_samples_evaluated"] == TINY["test_sequence_count"] * TINY["test_steps_per_sequence"]
    assert result["file_size_kb"] > 0.0 and result["float32_file_size_kb"] > result["file_size_kb"]


def test_int8_variants_are_smaller_than_fp16_which_is_smaller_than_fp32(tmp_path):
    fp16 = cq.evaluate_variant("fp16", FLOAT_MODEL, tmp_path, seed=7, **TINY)
    int8 = cq.evaluate_variant("static_ptq_entropy_per_tensor", FLOAT_MODEL, tmp_path, seed=7, **TINY)
    assert int8["file_size_kb"] < fp16["file_size_kb"] < fp16["float32_file_size_kb"]


def test_qat_distillation_lowers_distillation_loss_and_keeps_the_io_contract(tmp_path):
    out = cq.qat_distill(
        cq.SEED101_CHECKPOINT, tmp_path / "qat_seed101.onnx",
        steps=12, sequence_count=4, steps_per_sequence=5, seed=3,
    )
    assert out["loss_history"][-1] < out["loss_history"][0]
    sess = ort.InferenceSession(str(out["onnx_path"]))
    assert [i.name for i in sess.get_inputs()] == ["obs", "hidden_state_in"]
    assert int(sess.get_inputs()[0].shape[1]) == 5
    assert out["weights_changed"] is True


def test_environment_evaluation_is_paired_per_seed_and_deterministic():
    seeds = [201, 202]
    a = cq.environment_evaluation(FLOAT_MODEL, seeds=seeds)
    b = cq.environment_evaluation(FLOAT_MODEL, seeds=seeds)
    assert [r["environment_seed"] for r in a["rows"]] == seeds
    assert all({"raw_episode_reward", "event_recall", "total_energy_consumption", "mean_aoi"} <= set(r) for r in a["rows"])
    assert a["rows"] == b["rows"]
    assert a["mean_reward"] == pytest.approx(np.mean([r["raw_episode_reward"] for r in a["rows"]]))


def test_run_comparison_writes_json_and_markdown_with_one_row_per_variant(tmp_path):
    subset = ["static_ptq_entropy_per_tensor", "dynamic", "fp16"]
    report = cq.run_comparison(
        out_dir=tmp_path, variants=subset, env_seeds=[201], seed=5,
        qat_steps=6, **TINY,
    )
    js = json.loads((tmp_path / "quantization_comparison.json").read_text())
    md = (tmp_path / "quantization_comparison.md").read_text()
    assert [r["variant"] for r in js["variants"]] == subset
    assert js["float_reference"]["environment"]["mean_reward"] == pytest.approx(report["float_reference"]["environment"]["mean_reward"])
    for r in js["variants"]:
        assert "environment" in r and "reward_delta_vs_float" in r["environment"]
        assert r["variant"] in md
    assert "distillation" in js["notes"]["qat"].lower()
    assert "not" in js["status"].lower() or "HOST" in js["status"]


def test_environment_calibrated_variant_uses_real_trajectories_from_unpartitioned_seeds(tmp_path):
    spec = cq.VARIANTS["static_ptq_entropy_env_calibrated"]
    assert spec["family"] == "static_ptq" and spec["calibration_source"] == "environment"
    protected = set(cq.shared_config.TRAIN_SEEDS) | set(cq.shared_config.VAL_SEEDS)
    assert not (set(cq.CALIBRATION_ENV_SEEDS) & protected)
    feeds = cq.environment_calibration_feeds(FLOAT_MODEL, seeds=cq.CALIBRATION_ENV_SEEDS[:1], max_samples=40)
    assert len(feeds) == 40
    assert set(feeds[0]) == {"obs", "hidden_state_in"}
    assert feeds[0]["obs"].shape == (1, 5) and feeds[0]["hidden_state_in"].shape == (1, 64)
    result = cq.evaluate_variant("static_ptq_entropy_env_calibrated", FLOAT_MODEL, tmp_path, seed=7, **TINY)
    assert result["calibration_samples"] > 0 and result["calibration_source"] == "environment"


def test_long_horizon_fidelity_is_reported_at_episode_length(tmp_path):
    result = cq.evaluate_variant("fp16", FLOAT_MODEL, tmp_path, seed=7, long_horizon_sequences=1, **TINY)
    lh = result["fidelity_long_horizon"]
    assert lh["test_steps_per_sequence"] == cq.EPISODE_STEPS == 288
    assert lh["test_samples_evaluated"] == 288
    assert 0.0 <= lh["action_concordance_percentage"] <= 100.0


def test_environment_trajectories_are_full_episode_obs_sequences_per_agent():
    seqs = cq.environment_trajectories(FLOAT_MODEL, seeds=cq.CALIBRATION_ENV_SEEDS[:1])
    assert seqs.shape == (cq.shared_config.NUM_AGENTS, cq.EPISODE_STEPS, 5)
    assert seqs.dtype == np.float32
    assert np.all(seqs[:, :, cq.shared_config.STATE_INDEX_NEIGHBOR_SAMPLING_RATE] == 0.0)


def test_qat_can_distill_on_supplied_trajectories(tmp_path):
    seqs = np.random.default_rng(0).uniform(0, 1, size=(3, 6, 5)).astype(np.float32)
    out = cq.qat_distill(cq.SEED101_CHECKPOINT, tmp_path / "qat_env.onnx", steps=5, obs_sequences=seqs, seed=1)
    assert out["sequence_count"] == 3 and out["steps_per_sequence"] == 6
    assert out["loss_history"][-1] < out["loss_history"][0]


def test_env_distilled_qat_variant_is_declared_and_paired_with_env_calibration():
    spec = cq.VARIANTS["qat_distillation_env"]
    assert spec["family"] == "qat_distillation"
    assert spec["distillation_source"] == "environment" and spec["calibration_source"] == "environment"
    assert cq.VARIANTS["qat_distillation"].get("distillation_source", "synthetic") == "synthetic"


def test_markdown_key_findings_are_derived_from_the_report_data(tmp_path):
    report = json.loads((ROOT / "hardware_eval/quantization_comparison.json").read_text())
    md = cq._markdown(report)
    shipped = report["variants"][0]["environment"]["reward_delta_vs_float"]
    best = min(report["variants"], key=lambda r: abs(r["environment"]["reward_delta_vs_float"]))
    assert "## Key findings" in md
    assert f"{shipped:+.2f}" in md
    assert best["variant"] in md.split("## Key findings")[1]
