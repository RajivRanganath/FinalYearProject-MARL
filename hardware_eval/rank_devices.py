"""
Multi-Criteria Microcontroller Ranking Engine & Report Generator
Module C — TinyML Hardware Evaluation

Applies the Phase 7 weighted decision matrix across candidate microcontrollers.
Criteria and weights are read from ``hardware_eval/scoring_config.json`` (spec
default: Energy fit 40 / Memory fit 30 / Latency 20 / Cost + toolchain 10):

- Energy fit    — estimated energy per inference vs. Module A's solar harvesting budget
- Memory fit    — SRAM headroom for the quantized model + TFLM runtime
- Latency       — nominal inference time vs. the sub-100 ms real-time target
- Cost + toolchain maturity — unit cost blended with TFLite Micro support quality

Any device that fails the Phase 4 analytical memory check is automatically
disqualified and excluded from the ranking, regardless of its other scores.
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

SCORING_CONFIG_PATH = "hardware_eval/scoring_config.json"

# Spec defaults (module_c_hardware_eval_prompt.md, Phase 7). Used only if the
# config file is missing so the pipeline still runs; edit the JSON, not this.
_DEFAULT_SCORING_CONFIG = {
    "weights": {
        "energy_fit": 0.40,
        "memory_fit": 0.30,
        "latency": 0.20,
        "cost_and_toolchain": 0.10,
    },
    "latency_realtime_target_ms": 100.0,
    "toolchain_maturity_scores": {
        "strong": 100.0,
        "moderate": 70.0,
        "experimental": 40.0,
        "_default": 50.0,
    },
    "cost_and_toolchain_blend": {
        "unit_cost": 0.5,
        "toolchain_maturity": 0.5,
    },
}


def load_scoring_config(config_path: str = SCORING_CONFIG_PATH) -> Dict[str, Any]:
    """Load the Phase 7 rubric from JSON, falling back to the spec defaults."""
    path = Path(config_path)
    if not path.exists():
        print(f"Warning: {config_path} not found; using built-in Phase 7 spec defaults.")
        return json.loads(json.dumps(_DEFAULT_SCORING_CONFIG))

    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    weights = cfg.get("weights", {})
    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Scoring weights in {config_path} must sum to 1.0 (got {weight_sum:.4f}). "
            "Adjust the four criterion weights."
        )
    return cfg


def _minmax_lower_is_better(value: float, lo: float, hi: float) -> float:
    """Map value in [lo, hi] to a 0-100 score where the minimum scores 100."""
    if hi == lo:
        return 100.0
    return 100.0 * (1.0 - (value - lo) / (hi - lo))


def _memory_fit_score(headroom_kb: float, available_sram_kb: float) -> float:
    """Absolute 'how comfortably it fits': free SRAM as a percentage of total.

    Deliberately not a relative min-max across candidates - with only a ~19 KB
    requirement against 256-520 KB parts, every device fits with huge margin, and
    a relative scale would exaggerate an immaterial 20 KB gap into a 0-vs-100
    spread. A device near its SRAM ceiling still scores low here; the hard
    infeasible case is already handled by the Phase 4 disqualification gate.
    """
    if available_sram_kb <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * headroom_kb / available_sram_kb))


def _latency_score(latency_ms: float, target_ms: float) -> float:
    """Piecewise-linear: 100 at 0 ms, 50 at the real-time target, 0 at 2x target."""
    if latency_ms <= target_ms:
        return 100.0 * (1.0 - 0.5 * latency_ms / target_ms)
    return max(0.0, 50.0 * (2.0 - latency_ms / target_ms))


def _build_justification(
    dev: Dict[str, Any], raw: Dict[str, Any], cost_lo: float, cost_hi: float, target_ms: float
) -> str:
    """One-line strength/weakness summary derived from the stored spec fields.

    Rule-based rather than per-board prose so any device added to
    ``device_specs.json`` is described consistently: compute tier (SIMD kernel
    and clock), cost tier within the feasible pool, radio, and the standout
    energy or sleep-current figure.
    """
    cost = dev["unit_cost_usd"]
    cost_span = max(cost_hi - cost_lo, 1e-9)
    cost_pos = (cost - cost_lo) / cost_span
    cost_tier = "low" if cost_pos < 0.25 else "moderate" if cost_pos < 0.6 else "high"

    if dev["native_simd_support"]:
        kernel = dev["simd_library"].split(" (")[0].split(" with ")[0].split(" via ")[0]
        compute = f"{dev['clock_speed_mhz']} MHz with {kernel} int8 SIMD"
    else:
        compute = f"{dev['clock_speed_mhz']} MHz on generic C kernels"

    strengths = [compute, f"{dev['sram_kb']} KB SRAM"]
    if cost_tier != "high":
        strengths.insert(0, f"{cost_tier} unit cost (${cost:.2f})")
    radio = dev.get("wireless", "None")
    if radio and not radio.lower().startswith("none"):
        strengths.append("integrated " + radio.split(" via ")[0].split(" (")[0])

    weaknesses = []
    if not dev["native_simd_support"]:
        weaknesses.append("no native int8 SIMD")
    if raw["nominal_latency_ms"] > 0.5 * target_ms:
        weaknesses.append(
            f"nominal latency {raw['nominal_latency_ms']:.1f} ms against the {target_ms:.0f} ms target"
        )
    if dev["sleep_current_ua"] >= 100.0:
        weaknesses.append(f"{dev['sleep_current_ua']:.0f} µA sleep current")
    if radio.lower().startswith("none"):
        weaknesses.append("no integrated radio")
    if dev["tflite_micro_support"] != "strong":
        weaknesses.append(f"{dev['tflite_micro_support']} TFLite Micro toolchain support")
    if cost_tier == "high":
        weaknesses.append(f"high board cost (${cost:.2f})")

    text = "Strengths: " + ", ".join(strengths) + "."
    if dev["active_current_ma"] <= 20.0:
        text += f" Lowest-tier active current ({dev['active_current_ma']:.1f} mA)."
    if weaknesses:
        text += " Penalised by " + ", ".join(weaknesses) + "."
    return text


def rank_microcontrollers(
    specs_path: str = "hardware_eval/device_specs.json",
    config_path: str = SCORING_CONFIG_PATH,
) -> List[Dict[str, Any]]:
    """
    Ranks candidate microcontrollers using the configurable Phase 7 rubric.

    Devices that fail the Phase 4 analytical memory check are disqualified: they
    are scored for transparency but carry ``disqualified = True``, ``rank = None``
    and are sorted to the end of the returned list.
    """
    with open(specs_path, "r", encoding="utf-8") as f:
        db = json.load(f)

    devices = db["devices"]
    cfg = load_scoring_config(config_path)
    weights = cfg["weights"]
    target_ms = cfg["latency_realtime_target_ms"]
    maturity_scores = cfg["toolchain_maturity_scores"]
    blend = cfg["cost_and_toolchain_blend"]

    mem_report = evaluate_memory_footprint(specs_path)
    lat_report = estimate_inference_latencies(specs_path)
    energy_report = evaluate_hardware_energy(specs_path)

    # Phase 4 disqualification gate.
    feasible_keys = [k for k in devices if mem_report[k]["is_feasible"]]
    if not feasible_keys:
        print(
            "CRITICAL: every candidate device fails the Phase 4 analytical memory "
            "check. No ranking is produced; Module B's network likely needs to "
            "shrink. Flag to the team (see module_c_hardware_eval_prompt.md)."
        )

    # The cost pool is built from feasible devices only, so a disqualified device
    # cannot stretch or compress the scale used to rank the survivors. Energy fit
    # and memory fit are scored on absolute targets, not a relative pool.
    pool = feasible_keys if feasible_keys else list(devices.keys())
    decision_energy_uj = {k: energy_report[k]["energy_per_decision_microjoules"] for k in devices}
    budget_fractions = {
        k: energy_report[k]["decision_energy_as_fraction_of_harvest_budget"] for k in devices
    }
    latencies = {k: lat_report[k]["estimated_latency_nominal_ms"] for k in devices}
    headrooms = {k: mem_report[k]["sram_headroom_kb"] for k in devices}
    costs = {k: devices[k]["unit_cost_usd"] for k in devices}

    c_lo, c_hi = min(costs[k] for k in pool), max(costs[k] for k in pool)

    ranked_list = []

    for dev_key, dev in devices.items():
        disqualified = not mem_report[dev_key]["is_feasible"]

        # Energy fit (40%): decision energy as a fraction of the per-decision solar
        # harvesting budget, less is better. Absolute, not a relative rank: a
        # device that would strain the budget is punished; devices far under it
        # all score near 100 (the report flags when this axis is non-discriminating).
        energy_budget_fraction = budget_fractions[dev_key]
        s_energy = 100.0 * max(0.0, min(1.0, 1.0 - energy_budget_fraction))

        # Memory fit (30%): how comfortably the model fits in this device's SRAM.
        s_memory = _memory_fit_score(
            headrooms[dev_key], mem_report[dev_key]["available_sram_kb"]
        )

        # Latency (20%): scored against the sub-100 ms real-time target.
        s_latency = _latency_score(latencies[dev_key], target_ms)

        # Cost + toolchain maturity (10%): cheaper + better-supported => better.
        s_cost = _minmax_lower_is_better(costs[dev_key], c_lo, c_hi)
        s_toolchain = maturity_scores.get(
            dev["tflite_micro_support"], maturity_scores.get("_default", 50.0)
        )
        s_cost_toolchain = (
            blend["unit_cost"] * s_cost + blend["toolchain_maturity"] * s_toolchain
        )

        composite_score = (
            weights["energy_fit"] * s_energy
            + weights["memory_fit"] * s_memory
            + weights["latency"] * s_latency
            + weights["cost_and_toolchain"] * s_cost_toolchain
        )

        ranked_list.append({
            "device_key": dev_key,
            "device_name": dev["name"],
            "composite_score": round(composite_score, 2),
            "disqualified": disqualified,
            "disqualification_reason": (
                mem_report[dev_key]["feasibility_notes"] if disqualified else None
            ),
            "breakdown": {
                "energy_fit_score": round(s_energy, 1),
                "memory_fit_score": round(s_memory, 1),
                "latency_score": round(s_latency, 1),
                "cost_and_toolchain_score": round(s_cost_toolchain, 1),
            },
            "raw_metrics": {
                "nominal_latency_ms": latencies[dev_key],
                "energy_per_decision_uj": decision_energy_uj[dev_key],
                "energy_as_fraction_of_harvest_budget": energy_budget_fraction,
                "sram_headroom_kb": headrooms[dev_key],
                "unit_cost_usd": costs[dev_key],
                "tflite_maturity": dev["tflite_micro_support"],
            },
            "justification": "",
        })

    # Feasible devices first (best score first), disqualified devices last.
    ranked_list.sort(key=lambda x: (x["disqualified"], -x["composite_score"]))

    rank_counter = 0
    for item in ranked_list:
        if item["disqualified"]:
            item["rank"] = None
            item["justification"] = (
                f"Disqualified at Phase 4: {item['disqualification_reason']}. "
                "Not eligible for recommendation regardless of other scores."
            )
        else:
            rank_counter += 1
            item["rank"] = rank_counter
            item["justification"] = _build_justification(
                devices[item["device_key"]], item["raw_metrics"], c_lo, c_hi, target_ms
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
    cfg = load_scoring_config()
    w = cfg["weights"]
    target_ms = cfg["latency_realtime_target_ms"]
    harvest_meta = eng_rep["_harvest_budget"]
    harvest_budget_j = harvest_meta["effective_peak_joules_per_timestep"]

    eligible = [r for r in rankings if not r["disqualified"]]
    disqualified = [r for r in rankings if r["disqualified"]]
    device_keys = list(device_db.keys())
    max_budget_fraction = max(
        eng_rep[k]["decision_energy_as_fraction_of_harvest_budget"] for k in device_keys
    )
    energy_non_discriminating = all(
        eng_rep[k]["decision_energy_negligible_vs_budget"] for k in device_keys
    )

    md = []
    md.append("# Module C: Analytical TinyML Hardware Estimate (Not Deployment Validation)\n")
    md.append("**Project:** Multi-Agent Reinforcement Learning for Adaptive IoT Energy-Harvesting Sampling\n")
    md.append("**Evaluation Methodology:** graph-derived model accounting plus specification-based estimates. No microcontroller conversion, build, timing, or power measurement has been completed.\n")
    md.append("---\n\n")

    md.append("## 1. Provisional Device Scoring Under Stored Assumptions\n\n")
    md.append("This is a provisional ranking under explicit analytical assumptions for the three-replica v3 ensemble. It must not be read as proof that the recurrent graph is supported or deployable on any listed device.\n\n")
    md.append(
        "**Phase 7 rubric** (from `hardware_eval/scoring_config.json`): "
        f"Energy fit {w['energy_fit'] * 100:.0f}% · Memory fit {w['memory_fit'] * 100:.0f}% · "
        f"Latency {w['latency'] * 100:.0f}% · Cost + toolchain {w['cost_and_toolchain'] * 100:.0f}%. "
        f"Latency is scored against a {target_ms:.0f} ms real-time target; energy fit is "
        f"decision energy as a fraction of Module A's {harvest_budget_j:.0f} J per-decision "
        "solar budget (less is better). Any device failing the Phase 4 memory check is "
        "disqualified before ranking.\n\n"
    )

    if energy_non_discriminating:
        md.append(
            f"> **Read the energy-fit column with care.** Every candidate's per-decision energy "
            f"is under {max_budget_fraction * 100:.4f}% of the {harvest_budget_j:.0f} J harvesting "
            f"budget, so all {len(device_keys)} score at the ceiling on energy fit and the 40%-weighted axis is "
            "**not** separating the devices on feasibility. The ranking is effectively decided by "
            "memory headroom, latency margin, and cost + toolchain maturity. If the team wants "
            "energy efficiency to drive the result, retune the weights in `scoring_config.json`.\n\n"
        )

    if not eligible:
        md.append(
            "> **CRITICAL — no recommendation issued.** Every candidate device fails the "
            "Phase 4 analytical memory check. Per the Module C brief this most likely means "
            "Module B's network must be made smaller; raise this with the team before Phase 3.\n\n"
        )

    md.append("| Rank | Candidate Device | Composite (0–100) | Energy fit | Memory fit | Latency | Cost + toolchain | Nominal Latency | Energy / Decision | Unit Cost | Primary Strength |\n")
    md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n")
    for r in rankings:
        raw = r["raw_metrics"]
        b = r["breakdown"]
        rank_label = "DQ" if r["disqualified"] else f"#{r['rank']}"
        md.append(
            f"| **{rank_label}** | **{r['device_name']}** | **{r['composite_score']}** | "
            f"{b['energy_fit_score']} | {b['memory_fit_score']} | {b['latency_score']} | "
            f"{b['cost_and_toolchain_score']} | {raw['nominal_latency_ms']} ms | "
            f"{raw['energy_per_decision_uj']} µJ | ${raw['unit_cost_usd']:.2f} | {r['justification']} |\n"
        )

    if disqualified:
        md.append("\n**Disqualified (Phase 4 memory gate):** ")
        md.append(
            "; ".join(f"{r['device_name']} — {r['disqualification_reason']}" for r in disqualified)
        )
        md.append("\n")

    if eligible:
        top = eligible[0]
        md.append(
            f"\n**Top recommendation: {top['device_name']}** (composite {top['composite_score']}). "
            f"{top['justification']} This is an analytical estimate for a panel to scrutinise, "
            "not a validated deployment result.\n"
        )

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
    md.append("## 4. Latency, Energy & Harvesting-Budget Fit (Phase 5–6)\n\n")
    md.append(
        "One MARL decision is three single-replica inferences (the deployment ensemble votes). "
        "Energy is `V x I x t` with `t` the nominal per-decision latency. "
        "Latency counts Gemm/MatMul MACs only; GRU gate elementwise ops and sigmoid/tanh "
        "activations are **not** counted, which understates latency on the FPU-less RP2040.\n\n"
    )
    md.append("| Device | Clock Speed | SIMD Library | Latency (Opt / Nom / Cons) | Active Power | Energy / Inference | Energy / Decision | Decision vs. Sample Action |\n")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    for k in device_keys:
        v = lat_rep[k]
        e = eng_rep[k]
        md.append(
            f"| {v['device_name']} | {v['clock_speed_mhz']} MHz | {v['acceleration_kernel']} | "
            f"{v['estimated_latency_optimistic_ms']} / {v['estimated_latency_nominal_ms']} / "
            f"{v['estimated_latency_conservative_ms']} ms | {e['active_power_mw']} mW | "
            f"{e['energy_per_single_inference_microjoules']} µJ | "
            f"**{e['energy_per_decision_microjoules']} µJ** | "
            f"{e['decision_energy_as_pct_of_sample_action']}% of sample cost |\n"
        )

    md.append(
        f"\n### Harvesting-budget fit\n\n"
        f"Module A's model ({harvest_meta['profile_source']}) gives an effective per-decision "
        f"solar budget of **{harvest_budget_j:.0f} J** at peak sun "
        f"({harvest_meta['ideal_peak_joules_per_timestep']:.0f} J idealised, before the "
        f"{harvest_meta['normalized_max_harvest_rate']} normalized cap), one decision per "
        f"{harvest_meta['timestep_seconds']:.0f} s timestep. The per-decision figure below "
        "folds each device's deep-sleep current across the rest of the timestep.\n\n"
    )
    md.append("| Device | Energy / Decision | Decision as % of solar budget | Duty-cycle step (decision + sleep) | Duty-cycle as % of budget |\n")
    md.append("| :--- | :---: | :---: | :---: | :---: |\n")
    for k in device_keys:
        e = eng_rep[k]
        md.append(
            f"| {e['device_name']} | {e['energy_per_decision_microjoules']} µJ | "
            f"{e['decision_energy_as_fraction_of_harvest_budget'] * 100:.5f}% | "
            f"{e['duty_cycle_step_energy_millijoules']} mJ | "
            f"{e['duty_cycle_step_as_fraction_of_harvest_budget'] * 100:.4f}% |\n"
        )

    if energy_non_discriminating:
        md.append(
            f"\n> **Is energy fit a real discriminator here? No.** Every candidate uses under "
            f"{max_budget_fraction * 100:.5f}% of the per-decision harvesting budget, and even the "
            "full duty-cycle step (decision plus a whole timestep of deep sleep) stays a small "
            "fraction of it. Energy fit is not a feasibility risk for any listed device; it only "
            "separates them on efficiency margin. The Phase 7 ranking is carried by memory, "
            "latency, and cost + toolchain.\n"
        )
    else:
        md.append(
            f"\n> At least one candidate uses a non-trivial share of the per-decision harvesting "
            f"budget (max {max_budget_fraction * 100:.2f}%); energy fit is a genuine discriminator "
            "in this ranking.\n"
        )

    md.append("\n### Energy Return on Investment (ROI)\n")
    md.append("- A full IoT sample action (sensing + MCU active + RF transmission) consumes **~14,030 µJ (14.03 mJ)**.\n")
    projected = [eng_rep[k]["energy_per_decision_microjoules"] for k in device_keys]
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
            "test_sequence_count", "test_steps_per_sequence",
            "mean_absolute_error_hidden_state", "max_hidden_state_error",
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
                f"{quant['test_samples_evaluated']:,} inputs arranged as "
                f"{quant['test_sequence_count']} recurrent sequences of "
                f"{quant['test_steps_per_sequence']} steps "
                f"(mean |ΔQ| = {quant.get('mean_absolute_error_q_values', float('nan')):.4f}, "
                f"max |ΔQ| = {quant.get('max_q_value_error', float('nan')):.4f}; "
                f"mean hidden-state error = "
                f"{quant.get('mean_absolute_error_hidden_state', float('nan')):.4f}, "
                f"max = {quant.get('max_hidden_state_error', float('nan')):.4f}). "
                "This is numerical host evidence for one replica, not a converted microcontroller "
                "binary, whole-ensemble validation, or measured device performance.\n"
            )

    md.append("\n---\n\n## 6. Interface Deviation from the Master-Prompt Contract\n\n")
    md.append(
        "The master prompt's shared interface contract described a 3-input / 2-output "
        "feed-forward policy. The delivered model does not match that shape; "
        "`shared_config.py` is the source of truth and every estimate above is built "
        "against the real graph:\n\n"
    )
    md.append(
        f"- **Observation is {stats['input_dim']}-dimensional**, not 3.\n"
        f"- **The policy is recurrent (GRU)**: each call also takes and returns a "
        f"{stats['hidden_dim']}-dim hidden state alongside the {stats['output_dim']} Q-values.\n"
        f"- **Deployment votes a {stats['replica_count']}-replica ensemble per agent decision** "
        "(unanimous-vote SAMPLE aggregation), so one \"inference\" in Phases 5–6 is "
        f"{stats['replica_count']} forward passes of the single-replica graph.\n\n"
    )
    md.append(
        f"Deployment cost of the deviation: {stats['total_parameters']:,} parameters "
        f"({stats['parameters_per_replica']:,} per replica x {stats['replica_count']}), "
        f"{stats['total_macs_per_agent_decision']:,} MACs per agent decision, plus a "
        f"{stats['recurrent_state_fp32_bytes']:,}-byte fp32 recurrent-state buffer carried "
        "between timesteps. Synthetic calibration and concordance inputs in Phase 3 use the "
        f"{stats['input_dim']}-dim observation with a zeroed initial hidden state.\n"
    )

    report_text = "".join(md)
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(report_text)

    return report_text

if __name__ == "__main__":
    generate_hardware_report_markdown()
    print("Successfully generated hardware_eval/final_hardware_report.md")
