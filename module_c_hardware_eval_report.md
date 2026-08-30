# Module C — Hardware Profiling & Evaluation: Work Record

**Project:** Multi-Agent Reinforcement Learning for Adaptive IoT Energy-Harvesting Sampling
**Module C scope:** decide which candidate microcontroller the team should physically build with, entirely from simulation + published datasheets, with no physical hardware.
**Status:** all 8 phases complete. Pipeline runs end-to-end and regenerates the final report.
**Last updated:** 2026-08-30 · branch `hardware-eval`

> This document is the single place to recall everything Module C did, phase by phase, with the exact evaluated numbers, the formulae behind them, and plain-English definitions of the jargon. It replaces the old `module_c_hardware_eval_prompt.md` and `hardware_eval/PHASE_1_2_3_REPORT.md`.

---

## 0. One-minute summary

| Question | Answer |
| :--- | :--- |
| What model is being deployed? | Team-promoted **Extended QMIX** recurrent policy, 3-replica voting ensemble. `results/upgrade_models/extended/coordinated/qmix_seed101.onnx` |
| Does it fit the candidate devices? | **Yes**, all four fit SRAM and Flash with large margin (analytical estimate). |
| Is inference fast enough? | **Yes**, nominal 1.3–6.8 ms per decision vs a 100 ms real-time target. |
| Is inference energy affordable? | **Yes**, every device uses **< 0.009%** of the per-decision solar budget. Energy is not a deciding factor. |
| **Recommended device** | **Espressif ESP32-WROOM-32** — composite score **98.76 / 100**. Wins on cost + toolchain maturity; ties on everything else. |
| Runner-up | Bharat Pi (96.86) — same ESP32 silicon, higher board cost. |
| Evidence status | **Analytical estimate only.** No ONNX→MCU conversion, no on-device timing, no power trace has been done. |

---

## 1. Key terminology (student-friendly)

| Term | Meaning in this project |
| :--- | :--- |
| **MARL** | Multi-Agent Reinforcement Learning. Several agents (here 4 sensor nodes) each learn a policy while sharing an environment. |
| **QMIX** | A cooperative MARL algorithm. Agents act on local observations; a "mixing network" combines their values during training only. At deployment each agent runs just its own small policy network. |
| **Policy / policy network** | The neural network that maps an agent's observation to action values (Q-values). Here: `obs → Q(sleep), Q(sample)`. |
| **Q-value** | Estimated long-run reward of taking an action in a state. The agent picks the action with the higher Q-value. |
| **Replica / ensemble / vote** | Deployment runs **3 independently trained copies** of the policy per decision and takes the **unanimous-vote SAMPLE** rule (sample only if all 3 agree). More robust than a single network. One "decision" = 3 forward passes. |
| **Recurrent policy / GRU** | The network has memory. A **GRU** (Gated Recurrent Unit) cell carries a 64-number *hidden state* from one timestep to the next, so the agent's choice depends on history, not just the current observation. |
| **Hidden state** | The 64-number memory vector the GRU reads in (`hidden_state_in`) and writes out (`hidden_state_out`) every step. Reset only at the start of an episode. |
| **ONNX** | Open Neural Network Exchange. A portable **binary** file (Protocol Buffers) holding the network's weights + compute graph. Open it visually at [netron.app](https://netron.app), not in a text editor. |
| **Quantization** | Replacing 32-bit floating-point weights/activations with 8-bit integers (**int8**) to shrink the model and let the MCU use fast integer math. |
| **PTQ (Post-Training Quantization)** | Quantize an already-trained model (no retraining). |
| **Static vs dynamic PTQ** | **Static**: integer scaling factors are computed once, offline, from calibration data — best for MCUs. **Dynamic**: scales computed at runtime — adds latency, avoided here. |
| **Calibration** | Feeding representative inputs through the float model to observe activation ranges, so good int8 scaling factors can be chosen. |
| **KL-divergence / Entropy calibration** | A calibration method that chooses int8 ranges to **minimise information loss** (Kullback–Leibler divergence) between the float and int8 activation distributions. Better than plain min/max when outputs have outliers, which MARL Q-values do. |
| **Action concordance** | % of test states where the int8 model picks the **same action** as the float32 model. The headline "did quantization keep the intelligence?" metric. |
| **MAC** | Multiply-Accumulate: one `a += w * x`. The unit of neural-network compute. 1 MAC ≈ 2 FLOPs. |
| **FLOP** | Floating-point operation. Used here only as a lower-bound compute figure (`2 × MACs`). |
| **Tensor arena** | The scratch RAM a TinyML runtime needs for intermediate activations during inference. Its true size needs a real conversion; we use a documented lower bound. |
| **TFLM (TensorFlow Lite Micro)** | The most common runtime for running quantized models on microcontrollers. "Support maturity" = how well a device is documented/used with it. |
| **SIMD / ESP-NN / CMSIS-NN** | Single-Instruction-Multiple-Data: hardware that does several int8 MACs per cycle. **ESP-NN** = Espressif's kernels for ESP32; **CMSIS-NN** = Arm's kernels for Cortex-M. A device without int8 SIMD (RP2040) is much slower per MAC. |
| **SRAM / Flash** | SRAM = fast volatile working memory (holds the tensor arena + runtime state). Flash = non-volatile storage (holds the model weights + runtime code). |
| **Duty cycle** | The node is awake for a few ms per 5-minute timestep and in deep sleep the rest. "Duty-cycle energy" = one decision + one timestep of sleep. |
| **Harvesting budget** | How much solar energy the panel delivers per decision. From Module A: **8 J per 300 s timestep** at peak sun (effective, after the model's normalized cap). |
| **Normalized units** | Module A runs the battery on a 0–1 scale where **1.0 = 100 J**. "Normalized max harvest rate 0.08" therefore means 8 J per timestep. |
| **Disqualification gate (Phase 4)** | Any device whose model does **not** fit memory is removed from the ranking outright, before latency/energy/cost are even considered. |

---

## 2. Key formulae (every number in this report traces to one of these)

**Model graph accounting** (`model_analysis.py`, from the real ONNX initializers)

- MACs of a dense/GRU weight matrix of shape `[out, in]` = `out × in`.
- `MACs_per_replica = Σ (out_i × in_i)` over `Gemm`/`MatMul`/GRU weight matrices.
- `MACs_per_decision = MACs_per_replica × replica_count` (replica_count = 3).
- `FLOPs_lower_bound = 2 × MACs_per_decision`.
- `float32_weight_KB = params × 4 / 1024`
- `int8_weight_KB (projected) = params × 1 / 1024`
- `recurrent_state_bytes = agents × replicas × hidden_dim × 4` = `4 × 3 × 64 × 4 = 3072 B`.

**Quantization** (`quantize_model.py`)

- `compression_ratio = float32_file_KB / int8_file_KB`
- `action_concordance % = 100 × (# states where argmax Q_int8 == argmax Q_float) / N`
- `mean |ΔQ| = mean over states of mean_a |Q_int8(a) − Q_float(a)|`

**Memory footprint** (`memory_estimator.py`)

- `required_SRAM_KB = TFLM_SRAM_overhead (16) + largest_activation_int8_bytes/1024 + recurrent_state_bytes/1024`
- `required_Flash_KB = TFLM_Flash_overhead (120) + int8_weight_KB (74.63)`
- `SRAM_utilization % = 100 × required_SRAM / available_SRAM`
- `SRAM_headroom_KB = available_SRAM − required_SRAM`
- `feasible ⇔ required_SRAM ≤ available_SRAM AND required_Flash ≤ available_Flash`

**Latency** (`latency_estimator.py`)

- `t_latency_ms = (MACs_per_decision × cycles_per_int8_MAC) / (clock_MHz × 10⁶) × 1000`
- Three bands from the device's optimistic / nominal / conservative `cycles_per_int8_MAC`.
- `throughput_Hz = 1000 / t_nominal_ms`

**Energy** (`energy_estimator.py`)

- `E = V × I_active × t`  (Joules; V in volts, I in amps, t in seconds)
- `E_per_decision = V × I_active × t_nominal_decision`
- `E_per_single_inference = E_per_decision / 3`
- `active_power_mW = V × I_active_mA`
- `idle_step_J = V × I_sleep × (300 s − t_decision)`
- `duty_cycle_step_J = E_per_decision + idle_step_J`
- `decision_budget_fraction = E_per_decision / 8 J`   ← **Phase 7 energy-fit input**
- `ROI = E_full_sample_action / E_per_decision`, where `E_full_sample_action ≈ 14.0333 mJ` (sense + MCU + RF transmit, Module A).

**Harvesting budget** (from Module A `PhysicalEnergyProfile`)

- `ideal_peak_J_per_timestep = (50 mW × 10⁻³) × 300 s = 15 J`
- `effective_peak_J_per_timestep = normalized_max_harvest_rate (0.08) × battery_capacity (100 J) = 8 J`

**Phase 7 weighted score** (`rank_devices.py` + `scoring_config.json`)

- `energy_fit_score = 100 × clamp(1 − decision_budget_fraction, 0, 1)`
- `memory_fit_score = 100 × clamp(SRAM_headroom_KB / available_SRAM_KB, 0, 1)`  *(absolute, not ranked against peers)*
- `latency_score`:  if `t ≤ 100 ms`: `100 × (1 − 0.5 × t/100)` ;  if `t > 100 ms`: `max(0, 50 × (2 − t/100))`
- `cost_score = 100 × (1 − (cost − cost_min) / (cost_max − cost_min))`  *(min–max, cheapest = 100)*
- `toolchain_score = {strong: 100, moderate: 70, experimental: 40}`
- `cost_and_toolchain_score = 0.5 × cost_score + 0.5 × toolchain_score`
- `composite = 0.40·energy_fit + 0.30·memory_fit + 0.20·latency + 0.10·cost_and_toolchain`
- **Gate:** if `not feasible` (Phase 4) → disqualified, `rank = None`, excluded from ordering.

---

## 3. The model under evaluation (Phase 2 subject)

**Provenance:** `results/upgrade_models/extended/coordinated/qmix_seed101.onnx`
Promotion record: `results/training_v2/selection/selection_decision.json` → `"promote_extended": true`.
**Not** the `refined/` weights — those are the invalidated, not-promoted v4 attempt (`results/training_v4/INVALIDATED.json`).

### Per-replica architecture (shared recurrent GRU policy)

| Layer | Shape `[out, in]` | MACs | Role |
| :--- | :---: | ---: | :--- |
| `fc1.weight` | [64, 5] | 320 | observation → hidden features |
| `rnn.weight_ih` | [192, 64] | 12,288 | input → GRU gates (3 gates × 64) |
| `rnn.weight_hh` | [192, 64] | 12,288 | hidden → GRU gates |
| `fc2.weight` | [2, 64] | 128 | hidden → Q(sleep), Q(sample) |
| **Total / replica** | | **25,024** | |

- **Inputs:** `obs[b, 5]`, `hidden_state_in[b, 64]`
- **Outputs:** `q_values[b, 2]`, `hidden_state_out[b, 64]`
- **Parameters/replica:** 25,474  ·  **Parameters/decision (×3):** 76,422
- **MACs/decision (×3):** 75,072  ·  **FLOPs lower bound:** 150,144
- **Recurrent-state buffer:** 3,072 bytes fp32 (4 agents × 3 replicas × 64)

### The 5 observation features (from `shared_config.py`)

| Idx | Feature | Note |
| :---: | :--- | :--- |
| 0 | `residual_energy` | battery state of charge |
| 1 | `event_proxy` | causal noisy pre-decision "something happening" signal |
| 2 | `normalized_aoi` | Age of Information since last sample |
| 3 | `neighbor_sampling_rate` | lagged local radio activity of neighbours |
| 4 | `harvest_forecast` | known time-of-day solar envelope (not the realised future) |

**Actions:** `0 = SLEEP` (harvest / retain energy) · `1 = SAMPLE` (sense, process, transmit).
**Agents:** 4 · **Episode:** 288 timesteps × 5 min = 24 h.

### Interface deviation (important talking point)

The master-prompt "shared contract" described a **3-input / 2-output feed-forward** policy. The delivered model is different, and every estimate here is built against the real graph:

| Master-prompt contract | Delivered model (`shared_config.py` = source of truth) |
| :--- | :--- |
| 3-dim observation | **5-dim** observation |
| feed-forward | **recurrent** (GRU, 64-dim hidden state in + out) |
| 1 network per decision | **3-replica ensemble**, unanimous-vote SAMPLE |

**Deployment cost of the deviation:** 76,422 params, 75,072 MACs/decision, plus a 3,072-byte recurrent-state buffer carried between timesteps.

---

## 4. Phase 1 — Device Specification Database

**File:** `hardware_eval/device_specs.json` (v1.1). Every value tied to an official 2026 manufacturer datasheet; each device carries a `datasheet_url` so a claim can be checked live in front of a panel.

| Field | ESP32-WROOM-32 | Bharat Pi Node | RP2040 (Pico) | Arduino Nano 33 BLE Sense |
| :--- | :---: | :---: | :---: | :---: |
| Architecture | Xtensa dual-core LX6 | Xtensa dual-core LX6 | Cortex-M0+ dual-core | Cortex-M4F **+ FPU** |
| Clock | 240 MHz | 240 MHz | 133 MHz | 64 MHz |
| Cores | 2 | 2 | 2 | 1 |
| SRAM | 520 KB | 520 KB | 264 KB | 256 KB |
| Flash | 4 MB | 4 MB | 2 MB | 1 MB |
| Supply voltage | 3.3 V | 3.3 V | 3.3 V | 3.3 V |
| Active current | 160 mA | 170 mA | 20 mA | 15 mA |
| Deep-sleep current | 5 µA | 20 µA | 390 µA | 5 µA |
| Unit cost | **$3.50** | $14.00 | $4.00 | $31.00 |
| int8 SIMD | Yes — ESP-NN | Yes — ESP-NN | **No** | Yes — CMSIS-NN |
| TFLM maturity | strong | strong | moderate | strong |
| cycles / int8 MAC (opt/nom/cons) | 2 / 4 / 8 | 2 / 4 / 8 | 8 / 12 / 18 | 1 / 2 / 4 |

**Datasheet corrections made vs. the initial draft:** ESP32 deep sleep 15 µA → **5 µA** (Espressif v4.4); RP2040 currents pinned to the **chip** (20 mA / 390 µA) rather than board-level estimates; `datasheet_url` added for all four.

---

## 5. Phase 2 — Model Testing First

**What changed:** the original plan (a *dummy* feed-forward ONNX + *dynamic* quantization) was dropped. Module B delivered the real model, so the whole pipeline runs against the **promoted Extended QMIX** artifact (Section 3). Dynamic quantization was rejected because runtime scale computation adds latency on an MCU.

**`model_analysis.py`** parses the real ONNX graph (not hard-coded numbers): reads initializers for parameter counts, walks `Gemm`/`MatMul`/GRU nodes for MACs, and derives the int8 memory projection. Output is labelled `ANALYTICAL_GRAPH_ACCOUNTING_ONLY` — it does **not** claim a successful conversion.

**Synthetic inputs** (until Module B ships logged observations): 5-dim observations arranged in recurrent trajectories. Hidden state is zeroed only at each sequence boundary and then carried step to step. Feature ranges mimic Module A (battery 0.1–1.0, event-proxy U-shaped `Beta(0.5,0.5)`, AoI and harvest uniform 0–1). The neighbour-rate input is fixed at zero because the deployed Extended profile masks that unavailable signal.

---

## 6. Phase 3 — Quantization Simulation

**File:** `hardware_eval/quantize_model.py` → writes `hardware_eval/quantization_report.json` and `hardware_eval/qmix_seed101_int8.onnx`.

**Method:** ONNX Runtime `quantize_static`, weights `QInt8`, activations `QUInt8`, **Entropy (KL-divergence) calibration** with a custom `MARLCalibrationDataReader` (50 recurrent sequences × 10 steps = 500 inputs). One replica (`seed101`) is quantized; the other two share the same architecture and size. Fidelity testing uses 100 independent 20-step sequences and lets the float and int8 models carry their own hidden states, so recurrent error can accumulate rather than being reset at every sample.

**Guards added:** refuses to write the int8 file over the float input path; hard-errors if `onnxruntime.quantization` is missing or the conversion fails (never silently scores the float model as "int8"); counts the external `.data` weight file in size figures.

### Results (Extended model, current)

| Metric | Value |
| :--- | :---: |
| Quantization method | Static PTQ, KL-divergence / Entropy calibration |
| Test inputs evaluated | 2,000 (100 recurrent sequences × 20 steps) |
| float32 file size | 116.92 KB |
| int8 file size | 52.06 KB |
| **Compression ratio** | **2.25×** |
| mean \|ΔQ\| (float vs int8) | 0.007478 |
| max \|ΔQ\| | 0.131009 |
| mean hidden-state absolute error | 0.007148 |
| max hidden-state absolute error | 0.085905 |
| **Action concordance** | **99.7%** |

**Reading:** across 2,000 synthetic recurrent inputs the int8 model chose the same action as the float model **99.7%** of the time. The error figures are small on this synthetic host test, including after each model carries its own hidden state. This supports numerical fidelity for one replica only; it does not prove task-return equivalence or target-device compatibility. (The earlier "int8 file is bigger than float32" anomaly was an artifact of the tiny single-file `refined` model and **no longer applies** to the Extended model.)

**Presentation tip:** open `qmix_seed101_int8.onnx` at [netron.app](https://netron.app) to show the injected `QuantizeLinear` / `DequantizeLinear` nodes — visual proof the static quantization graph was built.

---

## 7. Phase 4 — Memory Footprint Estimation

**File:** `hardware_eval/memory_estimator.py`.
**Planning assumptions (documented, not measured):** TFLM Flash runtime ≈ **120 KB**, TFLM SRAM interpreter/arena ≈ **16 KB**.

- `required_SRAM = 16 + 192 B/1024 + 3072 B/1024 = 19.19 KB` (same for all devices)
- `required_Flash = 120 + 74.63 = 194.63 KB` (same for all devices)

| Device | Avail SRAM | Req SRAM | SRAM util | SRAM headroom | Avail Flash | Flash util | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ESP32 | 520 KB | 19.19 KB | 3.69% | 500.81 KB | 4096 KB | 4.75% | **fits** |
| Bharat Pi | 520 KB | 19.19 KB | 3.69% | 500.81 KB | 4096 KB | 4.75% | **fits** |
| RP2040 | 264 KB | 19.19 KB | 7.27% | 244.81 KB | 2048 KB | 9.50% | **fits** |
| Arduino Nano 33 BLE | 256 KB | 19.19 KB | 7.50% | 236.81 KB | 1024 KB | 19.01% | **fits** |

**All four pass the Phase 4 gate.** None is disqualified. Caveat: tensor-arena size and operator support are unverified until a real conversion is done.

---

## 8. Phase 5 — Latency Estimation

**File:** `hardware_eval/latency_estimator.py`. `t = MACs_per_decision (75,072) × cycles_per_MAC / clock`.

**Documented simplification (say this before the panel asks):** the MAC count covers `Gemm`/`MatMul`/GRU weight matrices only. GRU **gate elementwise ops and sigmoid/tanh activations are not counted**, which *understates* latency on a device with no FPU or SIMD (the RP2040 most of all).

| Device | Optimistic | **Nominal** | Conservative | Throughput (nom) | vs 100 ms target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ESP32 | 0.626 ms | **1.251 ms** | 2.502 ms | 799 dec/s | 80× headroom |
| Bharat Pi | 0.626 ms | **1.251 ms** | 2.502 ms | 799 dec/s | 80× headroom |
| RP2040 | 4.516 ms | **6.773 ms** | 10.160 ms | 148 dec/s | 15× headroom |
| Arduino Nano 33 BLE | 1.173 ms | **2.346 ms** | 4.692 ms | 426 dec/s | 43× headroom |

**All devices clear the 100 ms real-time target with wide margin**, even in the conservative band.

---

## 9. Phase 6 — Energy per Inference & Harvesting-Budget Fit

**File:** `hardware_eval/energy_estimator.py`. `E = V × I × t`, with `t` the nominal per-decision latency (already ×3 replicas).

**Harvesting budget (Module A `PhysicalEnergyProfile`, imported at runtime with a documented local fallback):**
50 mW peak panel · 300 s timestep · 100 J battery reservoir · normalized cap 0.08 → **effective 8 J per decision** (15 J idealised). One decision per timestep.
Full sample-action reference cost (sense + MCU + RF transmit): **14.0333 mJ**.

| Device | Active power | Sleep power | E / single inference | **E / decision (×3)** | Decision as % of 14.03 mJ sample | Sleep-vs-decide ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ESP32 | 528 mW | 16.5 µW | 220.18 µJ | **660.53 µJ** | 4.71% | 21.2× |
| Bharat Pi | 561 mW | 66.0 µW | 233.94 µJ | **701.81 µJ** | 5.00% | 20.0× |
| RP2040 | 66 mW | 1287 µW | 149.01 µJ | **447.02 µJ** | 3.19% | 31.4× |
| Arduino Nano 33 BLE | 49.5 mW | 16.5 µW | 38.71 µJ | **116.13 µJ** | 0.83% | 120.8× |

### Fit against the 8 J per-decision solar budget

| Device | E / decision | **Decision as % of 8 J budget** | Duty-cycle step (decision + 300 s sleep) | Duty-cycle as % of budget |
| :--- | :---: | :---: | :---: | :---: |
| ESP32 | 660.53 µJ | **0.00826%** | 5.611 mJ | 0.0701% |
| Bharat Pi | 701.81 µJ | **0.00877%** | 20.502 mJ | 0.2563% |
| RP2040 | 447.02 µJ | **0.00559%** | 386.538 mJ | 4.8317% |
| Arduino Nano 33 BLE | 116.13 µJ | **0.00145%** | 5.066 mJ | 0.0633% |

**Verdict — is energy fit a real discriminator? No.** Every candidate's per-decision energy is **under 0.009%** of the harvesting budget, and even a full duty-cycle step (decision + a whole timestep of deep sleep) stays a small fraction of it. The RP2040's high 390 µA sleep current is the only visible effect (4.8% duty-cycle vs <0.3% for the others) and it is still far inside budget. Energy is **not** a feasibility risk for any device; it only separates them on efficiency margin. Energy-return-on-investment is strongly positive for all (20–121× energy saved per avoided sample).

---

## 10. Phase 7 — Weighted Scoring Rubric

**Files:** `hardware_eval/scoring_config.json` (weights + targets, team-editable, validated to sum to 1.0) and `hardware_eval/rank_devices.py` (engine).

| Criterion | Weight | How it is scored |
| :--- | :---: | :--- |
| **Energy fit** | 40% | `100 × (1 − decision/8 J fraction)` — absolute vs Module A's budget, less is better |
| **Memory fit** | 30% | `100 × headroom / total SRAM` — absolute comfort, **not** ranked against peers |
| **Latency** | 20% | 100 at 0 ms, 50 at the 100 ms target, 0 at 200 ms (piecewise-linear) |
| **Cost + toolchain** | 10% | `0.5 × cost_score` (min–max, cheapest = 100) `+ 0.5 × toolchain_score` (strong 100 / moderate 70) |

**Disqualification gate:** any device failing Phase 4 is scored for transparency but removed from the ranking. If *all* devices fail → no recommendation issued, flagged loudly (does not apply here; all 4 pass).

### Per-device scorecard

| Device | Energy fit (40%) | Memory fit (30%) | Latency (20%) | Cost + toolchain (10%) | **Composite** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ESP32** | 100.0 | 96.3 | 99.4 | 100.0 | **98.76** |
| **Bharat Pi** | 100.0 | 96.3 | 99.4 | 80.9 | **96.86** |
| **RP2040** | 100.0 | 92.7 | 96.6 | 84.1 | **95.55** |
| **Arduino Nano 33 BLE** | 100.0 | 92.5 | 98.8 | 50.0 | **92.52** |

*Worked example (ESP32):* `0.40·100 + 0.30·96.3 + 0.20·99.4 + 0.10·100 = 40 + 28.89 + 19.88 + 10 = 98.77` (≈ 98.76 after per-criterion rounding).

Because energy fit is 100 for everyone, the ranking is effectively decided by **memory headroom, latency margin, and cost + toolchain maturity**.

---

## 11. Phase 8 — Final Ranked Recommendation

**Generated file:** `hardware_eval/final_hardware_report.md` (regenerated by `rank_devices.py`, never hand-edited — every number traces to `device_specs.json`, `scoring_config.json`, and the estimator outputs).

| Rank | Device | Composite | Nominal latency | Energy / decision | Unit cost | Why |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Espressif ESP32-WROOM-32** | **98.76** | 1.251 ms | 660.53 µJ | **$3.50** | Cheapest, strong TFLM + native ESP-NN int8 SIMD, 520 KB SRAM, onboard Wi-Fi/BLE. Ties best on every other axis. |
| #2 | Bharat Pi Node | 96.86 | 1.251 ms | 701.81 µJ | $14.00 | Identical ESP32 silicon + turnkey prototyping peripherals; loses only on board cost. Good rapid-pilot option. |
| #3 | Raspberry Pi Pico (RP2040) | 95.55 | 6.773 ms | 447.02 µJ | $4.00 | Cheap dual-core, but no int8 SIMD (slowest per MAC), 390 µA sleep current, no radio on the base board. |
| #4 | Arduino Nano 33 BLE Sense | 92.52 | 2.346 ms | 116.13 µJ | $31.00 | Lowest energy per inference (Cortex-M4F + CMSIS-NN), but ~9× the ESP32's board cost sinks the cost axis. |

**Recommendation: build with the ESP32-WROOM-32.** All four candidates are analytically feasible on memory, latency, and energy; the ESP32 wins on cost and toolchain maturity, which is the risk that matters for a time-boxed student build.

**What would change the ranking:**
- If the team decides board cost is irrelevant and re-weights toward raw efficiency, the Arduino Nano 33 BLE rises (lowest energy, Cortex-M4F).
- If a real tensor-arena measurement pushes any device over its SRAM ceiling, the Phase 4 gate disqualifies it regardless of score.
- Editing `scoring_config.json` weights re-runs the whole ranking with no code change.

---

## 12. Evidence boundary (read this before any strong claim)

| Done (analytical / host) | **Not done** (would need physical work) |
| :--- | :--- |
| Graph accounting from the real ONNX | ONNX → microcontroller conversion |
| Host int8 static quantization + concordance | Compiled target-runtime build |
| Datasheet-based memory / latency / energy models | Operator-support proof on device |
| Weighted multi-criteria ranking | Tensor-arena measurement |
| | On-device latency timing |
| | Board-level power trace |

Every memory / latency / energy / score number in this document is an **estimate for a panel to scrutinise**, not a measured deployment result. The report headers state this explicitly.

---

## 13. Deliverables & file map (`hardware_eval/`)

| File | Phase | What it is |
| :--- | :---: | :--- |
| `device_specs.json` | 1 | Datasheet-sourced spec database (4 devices) + `datasheet_url`s |
| `architecture.md` | 2 | Human-readable per-replica contract + evidence boundary |
| `model_analysis.py` | 2 | Graph accounting from the real ONNX (params, MACs, memory projection) |
| `quantize_model.py` | 3 | Static int8 PTQ + concordance evaluation |
| `quantization_report.json` | 3 | Quantization results (sizes, ratio, concordance, ΔQ) |
| `qmix_seed101_int8.onnx` | 3 | The quantized replica (view in Netron) |
| `memory_estimator.py` | 4 | SRAM/Flash fit + Phase 4 feasibility gate |
| `latency_estimator.py` | 5 | MAC-based latency, 3 bands |
| `energy_estimator.py` | 6 | `E=V·I·t`, harvesting-budget fraction, duty cycle, ROI |
| `scoring_config.json` | 7 | Weights + targets (team-editable), sum-to-1 validated |
| `rank_devices.py` | 7–8 | Weighted ranking engine + report generator |
| `final_hardware_report.md` | 8 | The generated panel-facing report |

---

## 14. Work log (commits on `hardware-eval`)

| Commit | Summary |
| :--- | :--- |
| `55a24a4` | Device specs updated to official 2026 datasheet values + source URLs (Phase 1) |
| `24c2d22` | Quantization pipeline refactored to Static PTQ + KL-divergence calibration (Phase 3) |
| `ca9be98` / `a760f68` | Quantized int8 ONNX + concordance report added |
| `6b6148b` / `ae95601` | Progress report + Netron graph diagram |
| `cfbf2db` | Phase 2/3 pointed at the retrained QMIX model |
| `02ba584` | Repointed to the **promoted Extended** model; report generator hardened (UTF-8/LF, integrity guards) |
| `facf0f4` | Phase 7 reworked to the 40/30/20/10 spec rubric, config-driven, memory-fail DQ gate |
| `b759260` | Phase 6 harvesting-budget fit completed and wired into Phase 7/8; interface-deviation + latency-caveat sections added |

---

## 15. Outstanding / optional (nice-to-have, not blocking)

1. Quantize **all 3 replicas** (not just `seed101`) and re-check the unanimous vote. Currently one replica; the other two are assumed identical in size/architecture.
2. Replace synthetic calibration/test inputs with **real logged observations** from Module B when available.
3. If any device later fails a real tensor-arena check, re-run — the Phase 4 gate will auto-disqualify it.

---

## 16. Test status

Full suite: **40 passed · 2 failed · 1 skipped** (`./venv/Scripts/python.exe -m pytest tests/`).

**All Module C tests pass:** `test_hardware_analysis_reads_recurrent_ensemble_graph`, `test_quantizer_refuses_float_model_as_its_output`, `test_export_marks_recurrent_outputs_with_dynamic_batch`.

The 2 failures are **not Module C** — both live in `training/`, `results/upgrade_experiments/`, `results/sanity/`, `environment/`:

| Failing test | Owner | Cause |
| :--- | :--- | :--- |
| `test_training_upgrade.py::test_resume_resolves_exact_validation_selected_step` | Module B | `results/upgrade_experiments/training_manifest_*_full.json` store `selected_checkpoint.checkpoint` as a hardcoded absolute path on a teammate's machine (`C:\Users\rajiv\...`); the referenced `agent.th`/`mixer.th`/`opt.th` are not in the repo, so `train_all.py:158` raises `FileNotFoundError`. Fix: store the path repo-relative, or skip when the checkpoint tree is absent. |
| `test_integrity_repairs.py::test_recorded_sanity_digest_matches_current_environment_source` | Module A | `results/sanity/*_volatile.json` record `config_digest` values (`ae510abba91917cb` / `6834240e8e625a6c`) that no longer match what `training/sanity_checks.py::config_digest` computes from source (`4f57f7d56d8d2705` / `45d9ee31187aff80`) — and never matched, even at the commit that recorded them. Fix: re-record those digests + `environment_drift.json::config_digest_drift.current`, or identify what environment/config change moved them. |

The 1 skipped test (`test_contracts_and_onnx.py`, legacy 7-feature ONNX contract) is intentional.

---

## Appendix — the original 8-phase brief (for reference)

| Phase | Brief (condensed) |
| :---: | :--- |
| 1 | Build a structured device spec database from datasheets (SRAM, Flash, clock, cores, int8 SIMD, currents, cost, TFLM maturity). |
| 2 | Test against the real trained model; document any interface deviation from the master contract. |
| 3 | Simulate float32 → int8 (ONNX static PTQ); report size + accuracy difference on representative inputs. |
| 4 | Per device, check the quantized model + TFLM overhead fits SRAM/Flash; disqualify misfits before latency/energy. |
| 5 | Estimate latency from published throughput × model MACs; document the method and its simplifications. |
| 6 | Energy per decision from active current × latency; compare against Module A's solar-harvesting budget. |
| 7 | Configurable weighted rubric — Energy 40 / Memory 30 / Latency 20 / Cost+toolchain 10; auto-disqualify Phase 4 failures. |
| 8 | Ranked table across all criteria + written justification for the top pick, drop-in ready for the report/slides. |
