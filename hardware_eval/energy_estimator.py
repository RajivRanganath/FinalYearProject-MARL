"""
Hardware Energy-Per-Inference and Harvesting-Budget Fit Engine
Module C — TinyML Hardware Evaluation

For each candidate microcontroller this computes, via E = V * I * t:

- Energy per single-replica inference and per 3-replica agent decision.
- That decision energy as a fraction of Module A's per-decision solar harvesting
  budget. This fraction is the number Phase 7's energy-fit criterion consumes.
- A realistic per-timestep duty-cycle energy that folds in the device's deep
  sleep current, also expressed against the harvesting budget.
- Secondary context: decision energy vs. a full sense + RF-transmit sample
  action, and the resulting sleep-vs-decide energy ROI.

Module A's ``PhysicalEnergyProfile`` is imported when available; a documented
local fallback with the same committed constants keeps this module runnable if
``hardware_eval/`` is exercised in isolation (master-prompt rule 2).
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any

# Cross-platform path setup
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from hardware_eval.latency_estimator import estimate_inference_latencies

# Deployment votes a 3-replica ensemble per agent decision (see model_analysis.py).
DEPLOYMENT_REPLICA_COUNT = 3

# Module A's normalized peak harvest rate: the fraction of the simulation battery
# reservoir that can be harvested in one timestep at peak sun. Mirrored here so
# the import-fallback path stays in step with environment/energy_model.py.
_NORMALIZED_MAX_HARVEST_RATE = 0.08

# Below this fraction of the per-decision harvesting budget, energy fit stops
# being a feasibility question and is only an efficiency tiebreak. Phase 7 and
# the report use this to decide whether to caveat the energy-fit axis.
NEGLIGIBLE_BUDGET_FRACTION = 0.01


class _FallbackEnergyProfile:
    """Local mirror of ``environment.energy_model.PhysicalEnergyProfile``.

    Used only when Module A cannot be imported. These are the committed v2
    environment constants; keep them in step with the real profile.
    """

    voltage_volts = 3.3
    simulation_battery_capacity_joules = 100.0
    timestep_duration_seconds = 300.0
    nominal_peak_harvest_power_mw = 50.0
    sensor_current_ma = 3.5
    sensor_duration_seconds = 0.015
    radio_tx_current_ma = 120.0
    radio_tx_duration_seconds = 0.035


try:
    from environment.energy_model import PhysicalEnergyProfile
    _PROFILE_SOURCE = "environment.energy_model.PhysicalEnergyProfile"
except Exception as _exc:  # ImportError, or a downstream failure inside Module A
    PhysicalEnergyProfile = _FallbackEnergyProfile
    _PROFILE_SOURCE = f"hardware_eval local fallback ({_exc.__class__.__name__})"


def harvest_budget_joules(profile) -> Dict[str, Any]:
    """Per-decision solar harvesting budget derived from Module A's model.

    One MARL decision is taken per 300 s timestep, so the per-decision budget is
    the energy harvestable in a single timestep at peak sun.
    """
    ideal = (profile.nominal_peak_harvest_power_mw * 1e-3) * profile.timestep_duration_seconds
    effective = _NORMALIZED_MAX_HARVEST_RATE * profile.simulation_battery_capacity_joules
    return {
        "ideal_peak_joules_per_timestep": round(ideal, 3),          # 15.0 J
        "effective_peak_joules_per_timestep": round(effective, 3),  # 8.0 J
        "normalized_max_harvest_rate": _NORMALIZED_MAX_HARVEST_RATE,
        "timestep_seconds": profile.timestep_duration_seconds,
        "decisions_per_timestep": 1,
        "profile_source": _PROFILE_SOURCE,
    }


def evaluate_hardware_energy(specs_path: str = "hardware_eval/device_specs.json") -> Dict[str, Any]:
    """Energy per inference/decision and harvesting-budget fit across candidates.

    Returns a dict keyed by device key, plus a ``_harvest_budget`` meta entry.
    Consumers iterating ``.values()`` / ``.items()`` must skip keys starting
    with an underscore.
    """
    specs_file = Path(specs_path)
    with open(specs_file, "r", encoding="utf-8") as f:
        db = json.load(f)

    devices = db["devices"]
    latency_report = estimate_inference_latencies(specs_path)
    profile = PhysicalEnergyProfile()

    budget = harvest_budget_joules(profile)
    budget_j = budget["effective_peak_joules_per_timestep"]

    # Full sample-action reference cost (sense + RF transmit), Module A parameters.
    sensor_j = profile.voltage_volts * (profile.sensor_current_ma * 1e-3) * profile.sensor_duration_seconds
    radio_j = profile.voltage_volts * (profile.radio_tx_current_ma * 1e-3) * profile.radio_tx_duration_seconds
    sample_action_j = sensor_j + radio_j  # ~0.01403 J (14.03 mJ)

    results: Dict[str, Any] = {
        "_harvest_budget": {
            **budget,
            "sample_action_reference_millijoules": round(sample_action_j * 1e3, 4),
            "negligible_budget_fraction_threshold": NEGLIGIBLE_BUDGET_FRACTION,
        }
    }

    for dev_key, dev in devices.items():
        v = dev["voltage_volts"]
        i_active_a = dev["active_current_ma"] * 1e-3
        i_sleep_a = dev["sleep_current_ua"] * 1e-6

        # Phase 5 nominal latency is already the 3-replica agent-decision time
        # (model_analysis.py multiplies the MAC count by the replica count).
        t_decision_s = latency_report[dev_key]["estimated_latency_nominal_ms"] * 1e-3

        e_decision_j = v * i_active_a * t_decision_s
        e_single_inference_j = e_decision_j / DEPLOYMENT_REPLICA_COUNT

        # Deep-sleep energy over the remainder of the 300 s timestep: this is why
        # sleep_current_ua is collected. Compares the decision against a realistic
        # duty cycle, not the active figure alone.
        idle_seconds = max(0.0, profile.timestep_duration_seconds - t_decision_s)
        e_idle_step_j = v * i_sleep_a * idle_seconds
        e_duty_cycle_step_j = e_decision_j + e_idle_step_j

        decision_budget_fraction = e_decision_j / budget_j
        duty_cycle_budget_fraction = e_duty_cycle_step_j / budget_j

        decision_pct_of_sample = (e_decision_j / sample_action_j) * 100.0
        roi_vs_sample = sample_action_j / max(1e-12, e_decision_j)

        results[dev_key] = {
            "device_name": dev["name"],
            "replica_count": DEPLOYMENT_REPLICA_COUNT,
            "active_power_mw": round(v * dev["active_current_ma"], 2),
            "sleep_power_microwatts": round(v * dev["sleep_current_ua"], 3),
            "estimated_latency_nominal_ms": latency_report[dev_key]["estimated_latency_nominal_ms"],

            "energy_per_single_inference_microjoules": round(e_single_inference_j * 1e6, 3),
            "energy_per_decision_microjoules": round(e_decision_j * 1e6, 2),
            "energy_per_decision_millijoules": round(e_decision_j * 1e3, 6),

            # --- Phase 7 energy-fit input ---------------------------------------
            "decision_energy_as_fraction_of_harvest_budget": round(decision_budget_fraction, 9),
            "duty_cycle_step_energy_millijoules": round(e_duty_cycle_step_j * 1e3, 4),
            "duty_cycle_step_as_fraction_of_harvest_budget": round(duty_cycle_budget_fraction, 9),
            "decision_energy_negligible_vs_budget": decision_budget_fraction < NEGLIGIBLE_BUDGET_FRACTION,
            "fits_within_harvest_budget": duty_cycle_budget_fraction < 1.0,

            # --- Secondary context (ROI analysis) -----------------------------
            "decision_energy_as_pct_of_sample_action": round(decision_pct_of_sample, 3),
            "energy_savings_roi_per_sleep_decision": f"{round(roi_vs_sample, 1)}x net energy saved per avoided sample",
        }

    return results


if __name__ == "__main__":
    energy_report = evaluate_hardware_energy()
    print("=" * 65)
    print("ENERGY PER INFERENCE & HARVESTING-BUDGET FIT REPORT")
    print("=" * 65)
    print(json.dumps(energy_report, indent=2))
