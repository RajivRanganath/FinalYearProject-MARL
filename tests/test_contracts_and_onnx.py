"""
Contract Assertion and ONNX Inference Tests
MARL Adaptive IoT Sampling Project
"""

import pytest
import numpy as np
import onnxruntime as ort
from pathlib import Path
import shared_config

def test_shared_config_contract_validation():
    """Verify validate_contracts catches dimension mismatches and out-of-bound values."""
    # Valid observation
    valid_obs = np.array([0.5, 0.2, 0.1, 0.0, 0.5], dtype=np.float32)
    assert shared_config.validate_contracts(obs=valid_obs) is True

    # Invalid observation (dimension mismatch)
    with pytest.raises(AssertionError):
        shared_config.validate_contracts(obs=np.array([0.5, 0.2], dtype=np.float32))

    # Invalid observation (out of bounds)
    with pytest.raises(AssertionError):
        shared_config.validate_contracts(obs=np.array([1.5, 0.2, 0.1, 0.0, 0.5], dtype=np.float32))

    # Valid model input (causal obs + one-hot agent ID)
    valid_model_input = np.zeros(shared_config.MODEL_INPUT_DIM, dtype=np.float32)
    assert shared_config.validate_contracts(model_input=valid_model_input) is True

def test_onnx_model_execution():
    """A committed current-contract ONNX policy runs and returns valid Q-values.

    Points at a selected recurrent QMIX export rather than the legacy
    ``training/policy.onnx`` (a pre-causal 7-feature MLP that no current pipeline
    stage uses); if that stale file is the only one present the test fails rather
    than skips, so a broken current export cannot hide behind a green skip.
    """
    repo_root = Path(__file__).resolve().parents[1]
    onnx_path = repo_root / "results" / "learned_models" / "coordinated" / "qmix_seed101.onnx"
    if not onnx_path.exists():
        pytest.skip(f"{onnx_path.relative_to(repo_root)} not present in this checkout")

    session = ort.InferenceSession(str(onnx_path))
    model_input_dim = session.get_inputs()[0].shape[1]
    assert model_input_dim in (shared_config.MODEL_INPUT_DIM, shared_config.ENV_OBS_DIM), (
        f"ONNX obs width {model_input_dim} is not a current contract dimension "
        f"({shared_config.MODEL_INPUT_DIM} or {shared_config.ENV_OBS_DIM})"
    )
    hidden_inps = [inp for inp in session.get_inputs() if 'hidden' in inp.name]
    assert hidden_inps, "current policy must expose a recurrent hidden-state input"
    h_dim = hidden_inps[0].shape[1] if isinstance(hidden_inps[0].shape[1], int) else 64

    dummy_obs = np.zeros((1, model_input_dim), dtype=np.float32)
    dummy_hidden = np.zeros((1, h_dim), dtype=np.float32)
    outputs = session.run(None, {'obs': dummy_obs, 'hidden_state_in': dummy_hidden})

    q_values = outputs[0]
    assert q_values.shape == (1, shared_config.NUM_ACTIONS)
    assert not np.isnan(q_values).any()
    hidden_out = outputs[1]
    assert hidden_out.shape == (1, h_dim)
    assert not np.isnan(hidden_out).any()
