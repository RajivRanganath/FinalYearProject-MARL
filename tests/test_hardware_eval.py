"""Module C hardware pipeline: every stored board is evaluated end to end.

These tests run the real estimators (memory / latency / energy) and the Phase 7
ranking engine against ``hardware_eval/device_specs.json``. They pin the
board roster, validate the spec schema, and check the ranking invariants that
the report relies on, including the Phase 4 disqualification path, which
only fires when a board genuinely cannot fit the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hardware_eval.energy_estimator import evaluate_hardware_energy
from hardware_eval.latency_estimator import estimate_inference_latencies
from hardware_eval.memory_estimator import evaluate_memory_footprint
from hardware_eval.rank_devices import (
    generate_hardware_report_markdown,
    rank_microcontrollers,
)

ROOT = Path(__file__).resolve().parents[1]
SPECS_PATH = ROOT / "hardware_eval" / "device_specs.json"

# The small-form-factor roster the evaluation is expected to cover.
EXPECTED_BOARDS = {
    # Original four
    "ESP32", "Bharat_Pi", "RP2040", "Arduino_Nano_33_BLE",
    # Espressif family
    "ESP32_D1_Mini", "XIAO_ESP32S3", "ESP32_C3", "ESP32_C6",
    # Arm Cortex-M family
    "RP2350", "XIAO_nRF52840", "STM32F411_Black_Pill", "STM32F103_Blue_Pill",
    "Teensy_40", "Arduino_Nano_RP2040_Connect", "Arduino_Uno_R4_Minima",
    "SparkFun_Edge",
    # Deliberate negative cases: 2 KB SRAM (ATmega328P) and 64 KB flash
    # (STM32F103C8) both fail the Phase 4 gate for different reasons.
    "Arduino_Uno_ATmega328P",
}

REQUIRED_NUMERIC_KEYS = (
    "clock_speed_mhz", "num_cores", "sram_kb", "flash_mb", "voltage_volts",
    "active_current_ma", "sleep_current_ua", "unit_cost_usd",
    "cycles_per_int8_mac_optimistic", "cycles_per_int8_mac_nominal",
    "cycles_per_int8_mac_conservative",
)
REQUIRED_TEXT_KEYS = (
    "name", "architecture", "simd_library", "tflite_micro_support",
    "wireless", "datasheet_source", "datasheet_url",
)


@pytest.fixture(scope="module")
def devices() -> dict:
    return json.loads(SPECS_PATH.read_text(encoding="utf-8"))["devices"]


@pytest.fixture(scope="module")
def rankings() -> list:
    return rank_microcontrollers()


def test_specs_cover_expanded_small_board_roster(devices):
    assert EXPECTED_BOARDS <= set(devices), sorted(EXPECTED_BOARDS - set(devices))


def test_every_device_spec_is_complete_and_physically_sane(devices):
    for key, dev in devices.items():
        for k in REQUIRED_NUMERIC_KEYS:
            assert k in dev, f"{key} missing {k}"
            assert isinstance(dev[k], (int, float)) and dev[k] > 0, f"{key}.{k}={dev[k]!r}"
        for k in REQUIRED_TEXT_KEYS:
            assert isinstance(dev.get(k), str) and dev[k].strip(), f"{key} missing {k}"
        assert isinstance(dev["native_simd_support"], bool), key
        assert dev["tflite_micro_support"] in {"strong", "moderate", "experimental"}, key
        assert (
            dev["cycles_per_int8_mac_optimistic"]
            <= dev["cycles_per_int8_mac_nominal"]
            <= dev["cycles_per_int8_mac_conservative"]
        ), f"{key}: MAC cycle bounds are not ordered"


def test_every_device_is_evaluated_by_every_stage(devices, rankings):
    keys = set(devices)
    assert set(evaluate_memory_footprint()) == keys
    assert set(estimate_inference_latencies()) == keys
    assert set(evaluate_hardware_energy()) - {"_harvest_budget"} == keys
    assert {r["device_key"] for r in rankings} == keys


def test_feasible_devices_get_unique_consecutive_ranks_and_disqualified_sort_last(rankings):
    eligible = [r for r in rankings if not r["disqualified"]]
    disqualified = [r for r in rankings if r["disqualified"]]
    assert eligible, "no feasible device"
    assert [r["rank"] for r in eligible] == list(range(1, len(eligible) + 1))
    scores = [r["composite_score"] for r in eligible]
    assert scores == sorted(scores, reverse=True)
    assert all(r["rank"] is None for r in disqualified)
    assert rankings[: len(eligible)] == eligible


@pytest.mark.parametrize(
    "device_key, bound",
    [("Arduino_Uno_ATmega328P", "sram"), ("STM32F103_Blue_Pill", "flash")],
)
def test_undersized_boards_are_disqualified_by_phase4_memory_gate(rankings, device_key, bound):
    by_key = {r["device_key"]: r for r in rankings}
    r = by_key[device_key]
    assert r["disqualified"] is True
    assert r["rank"] is None
    assert "Analytical memory bound exceeds device capacity" in r["disqualification_reason"]
    mem = evaluate_memory_footprint()[device_key]
    if bound == "sram":
        assert mem["required_sram_kb"] > mem["available_sram_kb"]
    else:
        assert mem["required_sram_kb"] <= mem["available_sram_kb"]
        assert mem["required_flash_kb"] > mem["available_flash_kb"]


def test_all_scores_are_within_0_to_100(rankings):
    for r in rankings:
        assert 0.0 <= r["composite_score"] <= 100.0, r["device_key"]
        for name, value in r["breakdown"].items():
            assert 0.0 <= value <= 100.0, f"{r['device_key']}.{name}={value}"


def test_every_device_has_a_spec_derived_justification(rankings):
    for r in rankings:
        assert r["justification"].strip(), f"{r['device_key']} has no justification"
        if r["disqualified"]:
            assert r["justification"].startswith("Disqualified at Phase 4"), r["device_key"]
        else:
            assert f"${r['raw_metrics']['unit_cost_usd']:.2f}" in r["justification"], r["device_key"]


def test_latency_scales_with_clock_and_mac_cycles(devices, tmp_path):
    base = dict(devices["ESP32"])
    fast = dict(base, clock_speed_mhz=base["clock_speed_mhz"] * 2)
    slow_kernel = dict(
        base,
        cycles_per_int8_mac_optimistic=base["cycles_per_int8_mac_optimistic"] * 3,
        cycles_per_int8_mac_nominal=base["cycles_per_int8_mac_nominal"] * 3,
        cycles_per_int8_mac_conservative=base["cycles_per_int8_mac_conservative"] * 3,
    )
    specs = tmp_path / "specs.json"
    specs.write_text(json.dumps({"devices": {"base": base, "fast": fast, "slow": slow_kernel}}))

    lat = estimate_inference_latencies(str(specs))
    nominal = {k: lat[k]["estimated_latency_nominal_ms"] for k in lat}
    assert nominal["fast"] == pytest.approx(nominal["base"] / 2, rel=1e-3)
    assert nominal["slow"] == pytest.approx(nominal["base"] * 3, rel=1e-3)


def test_report_lists_every_board_and_the_disqualified_section(devices, tmp_path):
    out = tmp_path / "report.md"
    text = generate_hardware_report_markdown(str(out))
    assert out.read_text(encoding="utf-8") == text
    for dev in devices.values():
        assert dev["name"] in text, dev["name"]
    assert "**Disqualified (Phase 4 memory gate):**" in text
    assert "| **DQ** |" in text
    assert "all four" not in text
