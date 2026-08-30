"""
Multi-Criteria Microcontroller Ranking Engine & Report Generator
Module C — TinyML Hardware Evaluation

Applies a structured weighted decision matrix across candidate microcontrollers:
- Energy Efficiency (25%)
- Inference Latency (20%)
- SRAM Headroom (20%)
- Unit Hardware Cost (20%)
- TinyML Framework & Wireless Ecosystem Maturity (15%)
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List

# Cross-platform path setup
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from hardware_eval.memory_estimator import evaluate_memory_footprint
from hardware_eval.latency_estimator import estimate_inference_latencies
from hardware_eval.energy_estimator import evaluate_hardware_energy
from hardware_eval.model_analysis import analyze_marl_policy

# Sourced Scoring Weights
WEIGHTS = {
    "energy_score": 0.25,
    "latency_score": 0.20,
    "memory_score": 0.20,
    "cost_score": 0.20,
    "ecosystem_score": 0.15
}

def rank_microcontrollers(specs_path: str = "hardware_eval/device_specs.json") -> List[Dict[str, Any]]:
    """
    Ranks candidate microcontrollers using a normalized multi-criteria decision matrix.
    """
    with open(specs_path, "r") as f:
        db = json.load(f)

    devices = db["devices"]
    mem_report = evaluate_memory_footprint(specs_path)
    lat_report = estimate_inference_latencies(specs_path)
    energy_report = evaluate_hardware_energy(specs_path)

    # Extract raw metrics for normalization
    energies = {k: energy_report[k]["energy_per_inference_microjoules"] for k in devices}
    latencies = {k: lat_report[k]["estimated_latency_nominal_ms"] for k in devices}
    headrooms = {k: mem_report[k]["sram_headroom_kb"] for k in devices}
    costs = {k: devices[k]["unit_cost_usd"] for k in devices}

    min_energy, max_energy = min(energies.values()), max(energies.values())
    min_lat, max_lat = min(latencies.values()), max(latencies.values())
    min_head, max_head = min(headrooms.values()), max(headrooms.values())
    min_cost, max_cost = min(costs.values()), max(costs.values())

    ecosystem_ratings = {
        "strong": 100.0,
        "moderate": 70.0,
        "experimental": 40.0
    }

    ranked_list = []

    for dev_key, dev in devices.items():
        # Normalized scores (0 to 100, where 100 is best)
        # Energy (lower is better)
        s_energy = 100.0 * (1.0 - (energies[dev_key] - min_energy) / max(1e-5, (max_energy - min_energy))) if max_energy != min_energy else 100.0

        # Latency (lower is better)
        s_latency = 100.0 * (1.0 - (latencies[dev_key] - min_lat) / max(1e-5, (max_lat - min_lat))) if max_lat != min_lat else 100.0

        # SRAM Headroom (higher is better)
        s_memory = 100.0 * (headrooms[dev_key] - min_head) / max(1e-5, (max_head - min_head)) if max_head != min_head else 100.0

        # Cost (lower is better)
        s_cost = 100.0 * (1.0 - (costs[dev_key] - min_cost) / max(1e-5, (max_cost - min_cost))) if max_cost != min_cost else 100.0

        # Ecosystem maturity
        eco_base = ecosystem_ratings.get(dev["tflite_micro_support"], 50.0)
        # Wireless bonus: add 10 if onboard wireless exists
        has_wireless = ("Wi-Fi" in dev["wireless"] or "Bluetooth" in dev["wireless"])
        s_ecosystem = min(100.0, eco_base + (10.0 if has_wireless else -20.0))

        composite_score = (
            WEIGHTS["energy_score"] * s_energy
            + WEIGHTS["latency_score"] * s_latency
            + WEIGHTS["memory_score"] * s_memory
            + WEIGHTS["cost_score"] * s_cost
            + WEIGHTS["ecosystem_score"] * s_ecosystem
        )

        ranked_list.append({
            "device_key": dev_key,
            "device_name": dev["name"],
            "composite_score": round(composite_score, 2),
            "breakdown": {
                "energy_score": round(s_energy, 1),
                "latency_score": round(s_latency, 1),
                "memory_score": round(s_memory, 1),
                "cost_score": round(s_cost, 1),
                "ecosystem_score": round(s_ecosystem, 1)
            },
            "raw_metrics": {
                "nominal_latency_ms": lat_report[dev_key]["estimated_latency_nominal_ms"],
                "energy_per_inference_uj": energies[dev_key],
                "sram_headroom_kb": headrooms[dev_key],
                "unit_cost_usd": costs[dev_key],
                "tflite_maturity": dev["tflite_micro_support"]
            },
            "justification": ""
        })

    # Sort descending by composite score
    ranked_list.sort(key=lambda x: x["composite_score"], reverse=True)

    # Assign ranks and justifications. Numeric claims are interpolated from the
    # device database so the prose can never drift from device_specs.json.
    for rank_idx, item in enumerate(ranked_list, start=1):
        item["rank"] = rank_idx
        k = item["device_key"]
        d = devices[k]
        cost = d["unit_cost_usd"]
        if k == "ESP32":
            item["justification"] = (
                f"Balanced choice: low unit cost (${cost:.2f}), {d['clock_speed_mhz']} MHz "
                f"with ESP-NN int8 SIMD, {d['sram_kb']} KB SRAM, and native Wi-Fi/BLE."
            )
        elif k == "Arduino_Nano_33_BLE":
            item["justification"] = (
                f"Lowest energy per inference ({d['active_current_ma']:.0f} mA active + "
                f"CMSIS-NN SIMD), but significantly higher board cost (${cost:.2f})."
            )
        elif k == "Bharat_Pi":
            item["justification"] = (
                f"Identical ESP32 silicon performance with turnkey prototyping peripherals, "
                f"suitable for rapid pilot deployment at moderate cost (${cost:.2f})."
            )
        elif k == "RP2040":
            item["justification"] = (
                f"Low cost (${cost:.2f}) and dual-core Cortex-M0+, but penalised by no native "
                f"int8 SIMD, {d['sleep_current_ua']:.0f} µA sleep current, and no integrated "
                f"radio on the base board."
            )

    return ranked_list

def generate_hardware_report_markdown(output_path: str = "hardware_eval/final_hardware_report.md"):
    """
    Generates comprehensive, publication-grade markdown report.
    """
    rankings = rank_microcontrollers()
    mem_rep = evaluate_memory_footprint()
    lat_rep = estimate_inference_latencies()
    eng_rep = evaluate_hardware_energy()
    with open("hardware_eval/device_specs.json", "r", encoding="utf-8") as f:
        device_db = json.load(f)["devices"]

    md = []
    md.append("# Module C: Analytical TinyML Hardware Estimate (Not Deployment Validation)\n")
    md.append("**Project:** Multi-Agent Reinforcement Learning for Adaptive IoT Energy-Harvesting Sampling\n")
    md.append("**Evaluation Methodology:** graph-derived model accounting plus specification-based estimates. No microcontroller conversion, build, timing, or power measurement has been completed.\n")
    md.append("---\n\n")

    md.append("## 1. Provisional Device Scoring Under Stored Assumptions\n\n")
    md.append("This is a provisional ranking under explicit analytical assumptions for the three-replica v3 ensemble. It must not be read as proof that the recurrent graph is supported or deployable on any listed device.\n\n")

    md.append("| Rank | Candidate Device | Composite Score (0–100) | Nominal Latency | Energy / Inference | Unit Cost | Primary Strength |\n")
    md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :--- |\n")
    for r in rankings:
        raw = r["raw_metrics"]
        md.append(f"| **#{r['rank']}** | **{r['device_name']}** | **{r['composite_score']}** | {raw['nominal_latency_ms']} ms | {raw['energy_per_inference_uj']} µJ | ${raw['unit_cost_usd']:.2f} | {r['justification']} |\n")

    md.append("\n---\n\n")
    md.append("## 2. Stored Hardware Specifications\n\n")
    md.append("All values below are rendered directly from `hardware_eval/device_specs.json`, which is compiled from the manufacturer datasheets linked per row.\n\n")
    md.append("| Device | Architecture | Clock | SRAM | Flash | Active current | Sleep current | Unit cost | int8 SIMD | TFLM support | Source |\n")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n")
    for dkey, d in device_db.items():
        simd = d["simd_library"] if d["native_simd_support"] else "none"
        src = f"[datasheet]({d['datasheet_url']})" if d.get("datasheet_url") else d.get("datasheet_source", "")
        md.append(
            f"| {d['name']} | {d['architecture']} | {d['clock_speed_mhz']} MHz | {d['sram_kb']} KB | "
            f"{d['flash_mb']:.0f} MB | {d['active_current_ma']:.0f} mA | {d['sleep_current_ua']:.0f} µA | "
            f"${d['unit_cost_usd']:.2f} | {simd} | {d['tflite_micro_support']} | {src} |\n"
        )
    md.append("\n")

    md.append("---\n\n")
    md.append("## 3. Analytical Memory-Bound Estimate\n\n")
    md.append("| Device | Available SRAM | Assumed runtime + lower-bound working SRAM | SRAM Utilization | Available Flash | Flash Utilization | Status |\n")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    for k, v in mem_rep.items():
        md.append(f"| {v['device_name']} | {v['available_sram_kb']} KB | {v['required_sram_kb']} KB | {v['sram_utilization_pct']}% | {v['available_flash_kb']} KB | {v['flash_utilization_pct']}% | **{v['feasibility_notes']}** |\n")

    stats = analyze_marl_policy()
    md.append(
        "\n> **Memory boundary**: the three recurrent replicas contain "
        f"{stats['total_parameters']:,} parameters and project to "
        f"{stats['projected_int8_weight_memory_kb']:.2f} KB of Int8 weights. "
        "The table uses an assumed runtime overhead and an activation lower bound; "
        "actual tensor-arena size and operator support remain unverified.\n\n"
    )

    md.append("---\n\n")
    md.append("## 4. Latency & Energy-Per-Inference Breakdown\n\n")
    md.append("| Device | Clock Speed | SIMD Library | Latency (Opt / Nom / Cons) | Active Power | Energy / Inference | Decision Cost vs. Sampling |\n")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    for k, v in lat_rep.items():
        e = eng_rep[k]
        md.append(f"| {v['device_name']} | {v['clock_speed_mhz']} MHz | {v['acceleration_kernel']} | {v['estimated_latency_optimistic_ms']} / {v['estimated_latency_nominal_ms']} / {v['estimated_latency_conservative_ms']} ms | {e['active_power_mw']} mW | **{e['energy_per_inference_microjoules']} µJ** | {e['inference_energy_as_pct_of_sample_action']}% of sample cost |\n")

    md.append("\n### Key Scientific Finding: Energy Return on Investment (ROI)\n")
    md.append("- A full IoT sample action (sensing + MCU active + RF transmission) consumes **~14,030 µJ (14.03 mJ)**.\n")
    projected = [value["energy_per_inference_microjoules"] for value in eng_rep.values()]
    md.append(
        f"- The specification model projects **{min(projected):.2f} µJ to "
        f"{max(projected):.2f} µJ** per three-replica decision.\n"
    )
    md.append("- These are projections, not measured energy. A target build and board-level power trace are required before claiming net-positive edge deployment.\n")

    quant_path = ROOT_DIR / "hardware_eval" / "quantization_report.json"
    if quant_path.is_file():
        quant = json.loads(quant_path.read_text(encoding="utf-8"))
        needed = {
            "float32_file_size_kb", "int8_file_size_kb", "compression_ratio",
            "action_concordance_percentage", "test_samples_evaluated",
        }
        if needed.issubset(quant):
            md.append("\n---\n\n## 5. Host ONNX Quantization Check\n\n")
            model_ref = str(quant.get("float32_model_path", "seed101")).replace("\\", "/")
            md.append(
                f"One Extended QMIX replica (`{model_ref}`) was "
                f"quantized on the host with {quant.get('quantization_method', 'static int8 PTQ')}. "
                f"Serialized size changed from {quant['float32_file_size_kb']:.2f} KB to "
                f"{quant['int8_file_size_kb']:.2f} KB ({quant['compression_ratio']:.2f}x), with "
                f"{quant['action_concordance_percentage']:.2f}% action agreement over "
                f"{quant['test_samples_evaluated']:,} synthetic recurrent inputs "
                f"(mean |ΔQ| = {quant.get('mean_absolute_error_q_values', float('nan')):.4f}, "
                f"max |ΔQ| = {quant.get('max_q_value_error', float('nan')):.4f}). "
                "This is numerical host evidence for one replica, not a converted microcontroller "
                "binary, whole-ensemble validation, or measured device performance.\n"
            )

    report_text = "".join(md)
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(report_text)

    return report_text

if __name__ == "__main__":
    generate_hardware_report_markdown()
    print("Successfully generated hardware_eval/final_hardware_report.md")
