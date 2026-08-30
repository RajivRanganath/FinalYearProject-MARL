"""Static int8 host evaluation for the promoted recurrent QMIX policy.

The evaluation deliberately follows recurrent trajectories: calibration carries
the float model's hidden state, while fidelity testing lets float and quantized
models carry their own hidden states. This exposes accumulated recurrent error
that independent zero-hidden samples cannot detect.

This is ONNX Runtime host evidence for one Extended QMIX replica. It is not a
microcontroller conversion, operator-support proof, timing test, or power test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import onnxruntime as ort

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import shared_config

try:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantType,
        quantize_static,
    )

    QUANT_AVAILABLE = True
except ImportError:
    QUANT_AVAILABLE = False


class MARLCalibrationDataReader(CalibrationDataReader):
    """Replay precomputed recurrent inputs to ONNX Runtime's calibrator."""

    def __init__(self, feeds: Iterable[Dict[str, np.ndarray]]):
        self._feeds = list(feeds)
        self._index = 0

    def get_next(self):
        if self._index >= len(self._feeds):
            return None
        item = self._feeds[self._index]
        self._index += 1
        return item


def _portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _sample_observation(rng: np.random.Generator) -> np.ndarray:
    """Sample a bounded deployable observation, with neighbour input masked."""

    obs = np.array(
        [[
            rng.uniform(0.1, 1.0),
            rng.beta(0.5, 0.5),
            rng.uniform(0.0, 1.0),
            0.0,
            rng.uniform(0.0, 1.0),
        ]],
        dtype=np.float32,
    )
    obs[0, shared_config.STATE_INDEX_NEIGHBOR_SAMPLING_RATE] = 0.0
    return obs


def _recurrent_calibration_feeds(
    session: ort.InferenceSession,
    *,
    sequence_count: int,
    steps_per_sequence: int,
    seed: int,
) -> List[Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    feeds: List[Dict[str, np.ndarray]] = []
    for _ in range(sequence_count):
        hidden = np.zeros((1, shared_config.HIDDEN_DIM), dtype=np.float32)
        for _ in range(steps_per_sequence):
            obs = _sample_observation(rng)
            model_input = {"obs": obs, "hidden_state_in": hidden.copy()}
            feeds.append(model_input)
            _, hidden = session.run(["q_values", "hidden_state_out"], model_input)
            hidden = hidden.astype(np.float32, copy=False)
    return feeds


def _serialized_size_kb(model_path: Path) -> float:
    """Count an ONNX model plus a possible external-weight sidecar."""

    total_bytes = model_path.stat().st_size
    external_path = model_path.with_name(model_path.name + ".data")
    if external_path.is_file():
        total_bytes += external_path.stat().st_size
    return total_bytes / 1024.0


def run_quantization_evaluation(
    float_model_path: str = "results/upgrade_models/extended/coordinated/qmix_seed101.onnx",
    quant_model_path: str = "hardware_eval/qmix_seed101_int8.onnx",
    n_test_samples: int = 2000,
    seed: int = 99,
    *,
    calibration_sequence_count: int = 50,
    calibration_steps_per_sequence: int = 10,
    test_steps_per_sequence: int = 20,
) -> Dict[str, Any]:
    float_path = Path(float_model_path)
    quant_path = Path(quant_model_path)

    if not float_path.exists():
        raise FileNotFoundError(f"Real Float32 ONNX model not found at {float_path}.")
    if float_path.resolve() == quant_path.resolve():
        raise ValueError(
            "Quantized output path must not be the float input model path "
            f"({float_path}); choose a distinct destination."
        )
    if n_test_samples <= 0 or test_steps_per_sequence <= 0:
        raise ValueError("Test sample and sequence lengths must be positive.")
    if n_test_samples % test_steps_per_sequence:
        raise ValueError("n_test_samples must be divisible by test_steps_per_sequence.")
    if calibration_sequence_count <= 0 or calibration_steps_per_sequence <= 0:
        raise ValueError("Calibration sequence counts and lengths must be positive.")
    if not QUANT_AVAILABLE:
        raise RuntimeError(
            "onnxruntime.quantization is unavailable; install the pinned requirements."
        )

    float_session = ort.InferenceSession(str(float_path))
    calibration_feeds = _recurrent_calibration_feeds(
        float_session,
        sequence_count=calibration_sequence_count,
        steps_per_sequence=calibration_steps_per_sequence,
        seed=42,
    )
    quant_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        quantize_static(
            model_input=str(float_path),
            model_output=str(quant_path),
            calibration_data_reader=MARLCalibrationDataReader(calibration_feeds),
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.Entropy,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Static int8 quantization of {float_path} failed: {exc}. "
            "Do not substitute float-model results."
        ) from exc

    quant_session = ort.InferenceSession(str(quant_path))
    rng = np.random.default_rng(seed)
    q_errors: List[np.ndarray] = []
    hidden_errors: List[np.ndarray] = []
    action_matches: List[bool] = []
    test_sequence_count = n_test_samples // test_steps_per_sequence

    for _ in range(test_sequence_count):
        hidden_float = np.zeros((1, shared_config.HIDDEN_DIM), dtype=np.float32)
        hidden_int8 = np.zeros((1, shared_config.HIDDEN_DIM), dtype=np.float32)
        for _ in range(test_steps_per_sequence):
            obs = _sample_observation(rng)
            q_float, hidden_float = float_session.run(
                ["q_values", "hidden_state_out"],
                {"obs": obs, "hidden_state_in": hidden_float},
            )
            q_int8, hidden_int8 = quant_session.run(
                ["q_values", "hidden_state_out"],
                {"obs": obs, "hidden_state_in": hidden_int8},
            )
            q_errors.append(np.abs(q_float - q_int8))
            hidden_errors.append(np.abs(hidden_float - hidden_int8))
            action_matches.append(bool(np.argmax(q_float) == np.argmax(q_int8)))

    q_error = np.concatenate([value.ravel() for value in q_errors])
    hidden_error = np.concatenate([value.ravel() for value in hidden_errors])
    fp32_size_kb = _serialized_size_kb(float_path)
    int8_size_kb = _serialized_size_kb(quant_path)
    report = {
        "status": "HOST_ONNX_RUNTIME_RECURRENT_FIDELITY_ONLY",
        "quantization_method": "Static PTQ (KL Divergence / Entropy)",
        "scope_limit": (
            "One Extended QMIX replica on host ONNX Runtime; no target-runtime "
            "conversion, operator validation, board timing, or power measurement."
        ),
        "float32_model_path": _portable_path(float_path),
        "quantized_int8_model_path": _portable_path(quant_path),
        "input_dim": shared_config.ENV_OBS_DIM,
        "hidden_dim": shared_config.HIDDEN_DIM,
        "neighbor_sampling_rate_masked": True,
        "calibration_sequence_count": calibration_sequence_count,
        "calibration_steps_per_sequence": calibration_steps_per_sequence,
        "calibration_samples": len(calibration_feeds),
        "test_sequence_count": test_sequence_count,
        "test_steps_per_sequence": test_steps_per_sequence,
        "test_samples_evaluated": n_test_samples,
        "float32_file_size_kb": round(fp32_size_kb, 2),
        "int8_file_size_kb": round(int8_size_kb, 2),
        "compression_ratio": round(fp32_size_kb / max(0.1, int8_size_kb), 2),
        "mean_absolute_error_q_values": round(float(q_error.mean()), 6),
        "max_q_value_error": round(float(q_error.max()), 6),
        "mean_absolute_error_hidden_state": round(float(hidden_error.mean()), 6),
        "max_hidden_state_error": round(float(hidden_error.max()), 6),
        "action_concordance_percentage": round(100.0 * float(np.mean(action_matches)), 2),
    }

    out_path = ROOT_DIR / "hardware_eval/quantization_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_quantization_evaluation(), indent=2))
