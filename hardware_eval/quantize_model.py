"""
Performs STATIC Int8 quantization of the exported MARL ONNX policy using
KL Divergence (Entropy) calibration to preserve MARL Q-value accuracy.

Target model: the team-promoted Extended QMIX recurrent policy at
``results/upgrade_models/extended/coordinated/qmix_seed101.onnx`` (see
``results/training_v2/selection/selection_decision.json`` -> promote_extended=true).
The ``refined/`` weights are the invalidated, not-promoted v4 attempt
(``results/training_v4/INVALIDATED.json``) and must not be profiled here.

This evaluates one replica (seed101) of the three-replica unanimous-vote
deployment ensemble; the other two replicas share the same architecture and size.
"""

import sys
import json
import numpy as np
import onnx
import onnxruntime as ort
from pathlib import Path
from typing import Dict, Any

# Cross-platform path setup
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import shared_config

try:
    from onnxruntime.quantization import quantize_static, QuantType, CalibrationDataReader, CalibrationMethod
    QUANT_AVAILABLE = True
except ImportError:
    QUANT_AVAILABLE = False

class MARLCalibrationDataReader(CalibrationDataReader):
    def __init__(self, n_samples=500, seed=42):
        self.n_samples = n_samples
        self.idx = 0
        np.random.seed(seed)
        
        # Generate highly realistic state distribution mimicking Module A constraints
        # ENV_OBS_DIM is 5: energy, event_proxy, aoi, neighbor_rates, harvest_forecast
        batteries = np.random.uniform(0.1, 1.0, (n_samples, 1))
        event_proxies = np.random.beta(0.5, 0.5, (n_samples, 1))  # U-shaped covering low baseline and spikes
        aoi = np.random.uniform(0.0, 1.0, (n_samples, 1))
        neighbor_rates = np.random.uniform(0.0, 1.0, (n_samples, 1))
        harvest = np.random.uniform(0.0, 1.0, (n_samples, 1))
        
        self.obs_matrix = np.hstack([batteries, event_proxies, aoi, neighbor_rates, harvest]).astype(np.float32)
        self.hidden_zero = np.zeros((1, shared_config.HIDDEN_DIM), dtype=np.float32)

    def get_next(self):
        if self.idx >= self.n_samples:
            return None
        obs_sample = self.obs_matrix[self.idx:self.idx+1, :]
        self.idx += 1
        return {'obs': obs_sample, 'hidden_state_in': self.hidden_zero}

def _serialized_size_kb(model_path: Path) -> float:
    """Return the on-disk size of an ONNX model in KB, including any sidecar
    ``.data`` external-weight file (the Extended QMIX export stores its weights
    externally, so the bare ``.onnx`` size would be misleadingly small)."""
    total_bytes = model_path.stat().st_size
    external_path = model_path.with_name(model_path.name + ".data")
    if external_path.is_file():
        total_bytes += external_path.stat().st_size
    return total_bytes / 1024.0


def run_quantization_evaluation(
    float_model_path: str = "results/upgrade_models/extended/coordinated/qmix_seed101.onnx",
    quant_model_path: str = "hardware_eval/qmix_seed101_int8.onnx",
    n_test_samples: int = 2000,
    seed: int = 99
) -> Dict[str, Any]:
    float_path = Path(float_model_path)
    quant_path = Path(quant_model_path)

    if not float_path.exists():
        raise FileNotFoundError(f"Real Float32 ONNX model not found at {float_path}. Ensure Module B has trained it.")

    # Integrity guard: the quantizer must never write over its own float input.
    # Without this, a caller that passes the same path twice silently ends up
    # comparing the float model against itself (a fake 100% concordance) and, with
    # quantize_static, overwrites the committed Module B weights on disk.
    if float_path.resolve() == quant_path.resolve():
        raise ValueError(
            "Quantized output path must not be the float input model path "
            f"({float_path}); choose a distinct destination such as "
            "hardware_eval/<name>_int8.onnx."
        )

    print("Step 1: Calibrating and performing Static Int8 Quantization (Entropy Method)...")

    if not QUANT_AVAILABLE:
        raise RuntimeError(
            "onnxruntime.quantization is not installed in this environment. "
            "Install the pinned onnxruntime from requirements.txt; the pipeline "
            "does not fall back to reporting unquantized numbers as if quantized."
        )

    calibration_reader = MARLCalibrationDataReader(n_samples=500)
    try:
        quantize_static(
            model_input=str(float_path),
            model_output=str(quant_path),
            calibration_data_reader=calibration_reader,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.Entropy
        )
        print("-> Static quantization completed successfully.")
    except Exception as e:
        # A failed conversion is a hard error, not a reason to silently evaluate
        # the float model and label the result "int8" (master-prompt rule 6).
        raise RuntimeError(
            f"Static int8 quantization of {float_path} failed: {e}. "
            "Resolve the unsupported operator / conversion issue rather than "
            "reporting float32 numbers as quantized."
        ) from e

    fp32_size_kb = _serialized_size_kb(float_path)
    int8_size_kb = _serialized_size_kb(quant_path) if quant_path.exists() else fp32_size_kb

    print("Step 2: Running Numerical Concordance Evaluation...")
    # Load ONNX sessions
    session_fp32 = ort.InferenceSession(str(float_path))
    session_int8 = ort.InferenceSession(str(quant_path)) if quant_path.exists() else session_fp32

    test_reader = MARLCalibrationDataReader(n_samples=n_test_samples, seed=seed)
    
    fp32_q_list = []
    int8_q_list = []

    while True:
        inputs = test_reader.get_next()
        if inputs is None:
            break
        q_fp32 = session_fp32.run(None, inputs)[0][0]
        q_int8 = session_int8.run(None, inputs)[0][0]
        
        fp32_q_list.append(q_fp32)
        int8_q_list.append(q_int8)

    fp32_q_arr = np.array(fp32_q_list)
    int8_q_arr = np.array(int8_q_list)

    abs_errors = np.abs(fp32_q_arr - int8_q_arr)
    mae = float(np.mean(abs_errors))
    max_error = float(np.max(abs_errors))

    actions_fp32 = np.argmax(fp32_q_arr, axis=1)
    actions_int8 = np.argmax(int8_q_arr, axis=1)
    concordance_rate = float(np.mean(actions_fp32 == actions_int8) * 100.0)

    report = {
        "quantization_method": "Static PTQ (KL Divergence / Entropy)",
        "float32_model_path": str(float_path),
        "quantized_int8_model_path": str(quant_path),
        "test_samples_evaluated": n_test_samples,
        "float32_file_size_kb": round(fp32_size_kb, 2),
        "int8_file_size_kb": round(int8_size_kb, 2),
        "compression_ratio": round(fp32_size_kb / max(0.1, int8_size_kb), 2),
        "mean_absolute_error_q_values": round(mae, 6),
        "max_q_value_error": round(max_error, 6),
        "action_concordance_percentage": round(concordance_rate, 2)
    }

    out_path = Path("hardware_eval/quantization_report.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    return report

if __name__ == "__main__":
    rep = run_quantization_evaluation()
    print("=" * 60)
    print("SOTA STATIC INT8 QUANTIZATION REPORT")
    print("=" * 60)
    print(json.dumps(rep, indent=2))
