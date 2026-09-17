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
| Does it fit the candidate devices? | **15 of 17 fit** SRAM and Flash (analytical estimate). 2 are disqualified by the Phase 4 gate: Blue Pill (STM32F103C8T6), Arduino Uno R3 (ATmega328P). |
| Is inference fast enough? | **Yes**, nominal 0.25–6.8 ms per decision on every feasible device vs a 100 ms real-time target. |
| Is inference energy affordable? | **Yes**, every device uses **< 0.13%** of the per-decision solar budget. Energy is not a deciding factor. |
| **Recommended device** | **Espressif ESP32-WROOM-32** — composite score **98.68 / 100**. Wins on cost + toolchain maturity with native Wi-Fi/BLE; ties on energy and memory. |
| Runner-up | Raspberry Pi Pico 2 (RP2350) (98.44) — Strengths: low unit cost ($5.00), 150 MHz with Arm CMSIS-NN int8 SIMD, 520 KB SRAM. Penalised by 180 µA sleep current, no integrated radio. |
| Does int8 quantization keep the policy? | **Not with the shipped calibration.** 99.7% synthetic concordance, but -33.00 reward/episode in the simulation (-21%). Calibrating on real trajectories (-0.78) or dynamic quantization (-0.71) fixes it; QAT does not help further. See §6a. |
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

**File:** `hardware_eval/device_specs.json` (v1.2). Every value tied to a manufacturer datasheet or vendor product specification; each device carries a `datasheet_url` so a claim can be checked live in front of a panel.

The database was expanded on 2026-09-17 from the original four candidates to **17 small-form-factor boards** spanning Espressif Xtensa LX6/LX7 and RISC-V, Arm Cortex-M0+/M3/M4F/M7/M33, and one 8-bit AVR. Two boards (Blue Pill STM32F103C8T6, Arduino Uno R3 ATmega328P) were included deliberately as undersized negative cases so the Phase 4 disqualification gate is exercised on real data.

| Device | Architecture | Clock | Cores | SRAM | Flash | V | Active | Sleep | Cost | int8 SIMD | TFLM | cyc/MAC (o/n/c) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | Xtensa dual-core 32-bit LX6 | 240 MHz | 2 | 520 KB | 4 MB | 3.3 V | 160 mA | 5 µA | $3.50 | Yes — ESP-NN | strong | 2 / 4 / 8 |
| Raspberry Pi Pico 2 (RP2350) | Arm Cortex-M33 dual-core with FPU + DSP extension | 150 MHz | 2 | 520 KB | 4 MB | 3.3 V | 25 mA | 180 µA | $5.00 | Yes — Arm CMSIS-NN | strong | 1 / 2 / 4 |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | Xtensa dual-core 32-bit LX6 | 240 MHz | 2 | 520 KB | 4 MB | 3.3 V | 160 mA | 10 µA | $6.00 | Yes — ESP-NN | strong | 2 / 4 / 8 |
| Seeed Studio XIAO ESP32S3 | Xtensa dual-core 32-bit LX7 | 240 MHz | 2 | 512 KB | 8 MB | 3.3 V | 100 mA | 14 µA | $7.49 | Yes — ESP-NN | strong | 1 / 2 / 4 |
| Bharat Pi Node (ESP32 Silicon Core) | Xtensa dual-core 32-bit LX6 | 240 MHz | 2 | 520 KB | 4 MB | 3.3 V | 170 mA | 20 µA | $14.00 | Yes — ESP-NN | strong | 2 / 4 / 8 |
| ESP32-C3 SuperMini | RISC-V single-core 32-bit RV32IMC | 160 MHz | 1 | 400 KB | 4 MB | 3.3 V | 130 mA | 5 µA | $3.00 | **No** | moderate | 6 / 10 / 16 |
| Seeed Studio XIAO nRF52840 | Arm Cortex-M4F with FPU | 64 MHz | 1 | 256 KB | 1 MB | 3.3 V | 12 mA | 5 µA | $9.90 | Yes — Arm CMSIS-NN | strong | 1 / 2 / 4 |
| Espressif ESP32-C6-DevKitC-1 | RISC-V single-core 32-bit RV32IMAC (+ low-power RISC-V core) | 160 MHz | 1 | 512 KB | 4 MB | 3.3 V | 130 mA | 7 µA | $8.00 | **No** | moderate | 6 / 10 / 16 |
| SparkFun Edge (Ambiq Apollo3 Blue) | Arm Cortex-M4F with FPU (sub-threshold SPOT) | 48 MHz | 1 | 384 KB | 1 MB | 3.3 V | 1.5 mA | 1 µA | $16.50 | Yes — Arm CMSIS-NN | strong | 1 / 2 / 4 |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | Arm Cortex-M7 with FPU (dual-issue) | 600 MHz | 1 | 1024 KB | 2 MB | 3.3 V | 100 mA | 100 µA | $23.80 | Yes — Arm CMSIS-NN | strong | 1 / 2 / 4 |
| Raspberry Pi Pico (RP2040) | Arm Cortex-M0+ dual-core | 133 MHz | 2 | 264 KB | 2 MB | 3.3 V | 20 mA | 390 µA | $4.00 | **No** | moderate | 8 / 12 / 18 |
| WeAct Black Pill (STM32F411CEU6) | Arm Cortex-M4F with FPU | 100 MHz | 1 | 128 KB | 512 KB | 3.3 V | 20 mA | 2.4 µA | $4.00 | Yes — Arm CMSIS-NN | strong | 1 / 2 / 4 |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | Arm Cortex-M4F with FPU | 64 MHz | 1 | 256 KB | 1 MB | 3.3 V | 15 mA | 5 µA | $31.00 | Yes — Arm CMSIS-NN | strong | 1 / 2 / 4 |
| Arduino Nano RP2040 Connect | Arm Cortex-M0+ dual-core | 133 MHz | 2 | 264 KB | 16 MB | 3.3 V | 40 mA | 800 µA | $28.00 | **No** | moderate | 8 / 12 / 18 |
| Arduino Uno R4 Minima (Renesas RA4M1) | Arm Cortex-M4F with FPU | 48 MHz | 1 | 32 KB | 256 KB | 5.0 V | 25 mA | 30 µA | $20.00 | Yes — Arm CMSIS-NN | moderate | 1 / 2 / 4 |
| Blue Pill (STM32F103C8T6) | Arm Cortex-M3 | 72 MHz | 1 | 20 KB | 64 KB | 3.3 V | 36 mA | 2 µA | $2.50 | **No** | moderate | 4 / 8 / 14 |
| Arduino Uno R3 (ATmega328P) | AVR 8-bit RISC | 16 MHz | 1 | 2 KB | 32 KB | 5.0 V | 45 mA | 0.1 µA | $27.60 | **No** | experimental | 6 / 10 / 20 |

**Assumption note (stated in the JSON metadata):** `cycles_per_int8_mac_*` are analytical assumptions grouped by core family, not measurements — Cortex-M4F/M7/M33 with CMSIS-NN and ESP32-S3 with ESP-NN SIMD 1/2/4; Xtensa LX6 with ESP-NN 2/4/8; Cortex-M3 4/8/14; RISC-V IMC 6/10/16; Cortex-M0+ 8/12/18; 8-bit AVR 6/10/20. `active_current_ma` is the vendor-quoted typical operating figure and `sleep_current_ua` the deepest sleep mode the board exposes.

**Datasheet corrections made vs. the initial draft:** ESP32 deep sleep 15 µA → **5 µA** (Espressif v4.4); RP2040 currents pinned to the **chip** (20 mA / 390 µA) rather than board-level estimates; `datasheet_url` present for every device.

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

**Reading:** across 2,000 synthetic recurrent inputs the int8 model chose the same action as the float model **99.7%** of the time. The error figures are small on this synthetic host test, including after each model carries its own hidden state. This supports numerical fidelity for one replica only on the synthetic distribution; it does not prove task-return equivalence or target-device compatibility — and §6a shows it does **not** hold in the simulation with this calibration. (The earlier "int8 file is bigger than float32" anomaly was an artifact of the tiny single-file `refined` model and **no longer applies** to the Extended model.)

**Presentation tip:** open `qmix_seed101_int8.onnx` at [netron.app](https://netron.app) to show the injected `QuantizeLinear` / `DequantizeLinear` nodes — visual proof the static quantization graph was built.

### 6a. Quantization approach comparison (added 2026-09-17)

**Files:** `hardware_eval/compare_quantization.py` → `hardware_eval/quantization_comparison.json` / `.md` (variant models regenerate into the gitignored `hardware_eval/quant_variants/`). The shipped Phase 3 artifacts are unchanged.

**Question:** is the 99.7% concordance above deployment fidelity, and does PTQ vs QAT (or any other approach) matter? Ten variants of the same seed-101 replica were scored on (i) the Phase 3 synthetic recurrent test, (ii) the same test stretched to a full 288-step episode, and (iii) **the actual simulation** on the reusable validation seeds 201–210, paired per seed against the float replica (float: 155.89 reward).

| Variant | Size | Ratio | Concordance 20-step | 288-step | Sim reward | Δ vs float |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static PTQ · KL/Entropy · per-tensor (shipped) | 52.06 KB | 2.25× | 99.7% | 99.5% | 122.90 | **-33.00** |
| Static PTQ · MinMax | 52.06 KB | 2.25× | 99.7% | 99.5% | 122.90 | **-33.00** |
| Static PTQ · Percentile 99.99 | 52.06 KB | 2.25× | 99.7% | 99.65% | 123.92 | **-31.97** |
| Static PTQ · KL/Entropy · per-channel weights | 57.89 KB | 2.02× | 99.5% | 99.26% | 121.01 | **-34.88** |
| Static PTQ · KL/Entropy · int8 (symmetric) activations | 52.16 KB | 2.24× | 99.7% | 99.5% | 122.90 | **-33.00** |
| Static PTQ · KL/Entropy · calibrated on real environment trajectories | 52.06 KB | 2.25× | 99.45% | 99.65% | 155.12 | **-0.78** |
| Dynamic quantization · int8 weights, runtime activation ranges | 41.34 KB | 2.83× | 99.95% | 99.9% | 155.19 | **-0.71** |
| FP16 weight storage · fp32 compute | 67.21 KB | 1.74× | 100.0% | 100.0% | 155.89 | **+0.00** |
| QAT (distillation fine-tune) → Static PTQ · KL/Entropy | 40.98 KB | 2.85× | 99.5% | 99.6% | 123.02 | **-32.88** |
| QAT distilled on real trajectories → Static PTQ · KL/Entropy · env-calibrated | 40.98 KB | 2.85× | 99.35% | 99.06% | 153.52 | **-2.38** |

**Findings (computed in the report, not transcribed):**

1. The shipped static PTQ scores 99.7% on the synthetic test yet loses **33.00 reward per episode (-21.2%)** in the simulation on 10/10 seeds. The synthetic test calibrates and scores on the same sampler, so it is blind to this.
2. Calibration **method** is not the lever: KL, MinMax, Percentile, per-channel and symmetric-activation variants all land between -34.88 and -31.97 (KL and MinMax produce byte-identical scales on this model).
3. Calibration **data** is the lever: the same quantizer calibrated on recorded environment trajectories (seeds [9001, 9002, 9003, 9004, 9005], outside every protocol partition) recovers to -0.78 at the same size.
4. Dynamic quantization reaches -0.71 at 41.34 KB (2.83×) because activation ranges are computed per inference; it needs `MatMulInteger` support on the target runtime.
5. **PTQ vs QAT:** QAT here is quantization-aware fine-tuning by distillation from the frozen policy (straight-through fake quant, MSE on Q and hidden state), then static PTQ — not QAT inside RL training. On synthetic data it inherits the calibration failure (-32.88); on real trajectories it reaches -2.38, which does not beat plain env-calibrated PTQ at ~93 s vs 0.5 s.
6. FP16 weight storage is exact (67.21 KB, 1.74×) — the fallback if the target lacks int8 kernels.

**Say this before the panel asks:** "the 99.7% number is real but measures the wrong thing; when we put the int8 model back in the simulation it lost a fifth of its reward. The fix is the calibration data, not the quantizer — and we show that." Environment rows are one replica on selection seeds, not the ensemble on a locked split; nothing here is device validation.

---

## 7. Phase 4 — Memory Footprint Estimation

**File:** `hardware_eval/memory_estimator.py`.
**Planning assumptions (documented, not measured):** TFLM Flash runtime ≈ **120 KB**, TFLM SRAM interpreter/arena ≈ **16 KB**.

- `required_SRAM = 16 + 192 B/1024 + 3072 B/1024 = 19.19 KB` (same for all devices)
- `required_Flash = 120 + 74.63 = 194.63 KB` (same for all devices)

| Device | Avail SRAM | Req SRAM | SRAM util | SRAM headroom | Avail Flash | Flash util | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 520 KB | 19.19 KB | 3.69% | 500.81 KB | 4096 KB | 4.75% | **fits** |
| Raspberry Pi Pico 2 (RP2350) | 520 KB | 19.19 KB | 3.69% | 500.81 KB | 4096 KB | 4.75% | **fits** |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 520 KB | 19.19 KB | 3.69% | 500.81 KB | 4096 KB | 4.75% | **fits** |
| Seeed Studio XIAO ESP32S3 | 512 KB | 19.19 KB | 3.75% | 492.81 KB | 8192 KB | 2.38% | **fits** |
| Bharat Pi Node (ESP32 Silicon Core) | 520 KB | 19.19 KB | 3.69% | 500.81 KB | 4096 KB | 4.75% | **fits** |
| ESP32-C3 SuperMini | 400 KB | 19.19 KB | 4.8% | 380.81 KB | 4096 KB | 4.75% | **fits** |
| Seeed Studio XIAO nRF52840 | 256 KB | 19.19 KB | 7.5% | 236.81 KB | 1024 KB | 19.01% | **fits** |
| Espressif ESP32-C6-DevKitC-1 | 512 KB | 19.19 KB | 3.75% | 492.81 KB | 4096 KB | 4.75% | **fits** |
| SparkFun Edge (Ambiq Apollo3 Blue) | 384 KB | 19.19 KB | 5.0% | 364.81 KB | 1024 KB | 19.01% | **fits** |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | 1024 KB | 19.19 KB | 1.87% | 1004.81 KB | 2048 KB | 9.5% | **fits** |
| Raspberry Pi Pico (RP2040) | 264 KB | 19.19 KB | 7.27% | 244.81 KB | 2048 KB | 9.5% | **fits** |
| WeAct Black Pill (STM32F411CEU6) | 128 KB | 19.19 KB | 14.99% | 108.81 KB | 512 KB | 38.01% | **fits** |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 256 KB | 19.19 KB | 7.5% | 236.81 KB | 1024 KB | 19.01% | **fits** |
| Arduino Nano RP2040 Connect | 264 KB | 19.19 KB | 7.27% | 244.81 KB | 16384 KB | 1.19% | **fits** |
| Arduino Uno R4 Minima (Renesas RA4M1) | 32 KB | 19.19 KB | 59.96% | 12.81 KB | 256 KB | 76.03% | **fits** |
| Blue Pill (STM32F103C8T6) | 20 KB | 19.19 KB | 95.94% | 0.81 KB | 64 KB | 304.11% | **DISQUALIFIED** |
| Arduino Uno R3 (ATmega328P) | 2 KB | 19.19 KB | 959.38% | -17.19 KB | 32 KB | 608.22% | **DISQUALIFIED** |

**15 of 17 pass the Phase 4 gate; 2 are disqualified** and excluded from the ranking:

- **Blue Pill (STM32F103C8T6)** — Flash: needs 194.63 KB, has 64 KB (SRAM fits at 95.94% utilisation).
- **Arduino Uno R3 (ATmega328P)** — SRAM: needs 19.19 KB, has 2 KB.

The two failures are for different reasons (one SRAM-bound, one Flash-bound), which confirms both branches of the gate fire on real data. Caveat: tensor-arena size and operator support are unverified until a real conversion is done.

---

## 8. Phase 5 — Latency Estimation

**File:** `hardware_eval/latency_estimator.py`. `t = MACs_per_decision (75,072) × cycles_per_MAC / clock`.

**Documented simplification (say this before the panel asks):** the MAC count covers `Gemm`/`MatMul`/GRU weight matrices only. GRU **gate elementwise ops and sigmoid/tanh activations are not counted**, which *understates* latency on a device with no FPU or SIMD (the RP2040 most of all).

| Device | Optimistic | **Nominal** | Conservative | Throughput (nom) | vs 100 ms target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 0.626 ms | **1.251 ms** | 2.502 ms | 799 dec/s | 80× headroom |
| Raspberry Pi Pico 2 (RP2350) | 0.500 ms | **1.001 ms** | 2.002 ms | 999 dec/s | 100× headroom |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 0.626 ms | **1.251 ms** | 2.502 ms | 799 dec/s | 80× headroom |
| Seeed Studio XIAO ESP32S3 | 0.313 ms | **0.626 ms** | 1.251 ms | 1598 dec/s | 160× headroom |
| Bharat Pi Node (ESP32 Silicon Core) | 0.626 ms | **1.251 ms** | 2.502 ms | 799 dec/s | 80× headroom |
| ESP32-C3 SuperMini | 2.815 ms | **4.692 ms** | 7.507 ms | 213 dec/s | 21× headroom |
| Seeed Studio XIAO nRF52840 | 1.173 ms | **2.346 ms** | 4.692 ms | 426 dec/s | 43× headroom |
| Espressif ESP32-C6-DevKitC-1 | 2.815 ms | **4.692 ms** | 7.507 ms | 213 dec/s | 21× headroom |
| SparkFun Edge (Ambiq Apollo3 Blue) | 1.564 ms | **3.128 ms** | 6.256 ms | 320 dec/s | 32× headroom |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | 0.125 ms | **0.250 ms** | 0.500 ms | 3996 dec/s | 400× headroom |
| Raspberry Pi Pico (RP2040) | 4.516 ms | **6.773 ms** | 10.160 ms | 148 dec/s | 15× headroom |
| WeAct Black Pill (STM32F411CEU6) | 0.751 ms | **1.501 ms** | 3.003 ms | 666 dec/s | 67× headroom |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 1.173 ms | **2.346 ms** | 4.692 ms | 426 dec/s | 43× headroom |
| Arduino Nano RP2040 Connect | 4.516 ms | **6.773 ms** | 10.160 ms | 148 dec/s | 15× headroom |
| Arduino Uno R4 Minima (Renesas RA4M1) | 1.564 ms | **3.128 ms** | 6.256 ms | 320 dec/s | 32× headroom |
| Blue Pill (STM32F103C8T6) | 4.171 ms | **8.341 ms** | 14.597 ms | 120 dec/s | 12× headroom |
| Arduino Uno R3 (ATmega328P) | 28.152 ms | **46.920 ms** | 93.840 ms | 21 dec/s | 2× headroom |

**Every device clears the 100 ms real-time target**, even in the conservative band (worst case 93.8 ms on the Arduino Uno R3 (ATmega328P), which is disqualified on memory anyway). Devices without int8 SIMD (RP2040 family, ESP32-C3/C6, Blue Pill, AVR) are the ones where the uncounted GRU elementwise work matters most.

---

## 9. Phase 6 — Energy per Inference & Harvesting-Budget Fit

**File:** `hardware_eval/energy_estimator.py`. `E = V × I × t`, with `t` the nominal per-decision latency (already ×3 replicas).

**Harvesting budget (Module A `PhysicalEnergyProfile`, imported at runtime with a documented local fallback):**
50 mW peak panel · 300 s timestep · 100 J battery reservoir · normalized cap 0.08 → **effective 8 J per decision** (15 J idealised). One decision per timestep.
Full sample-action reference cost (sense + MCU + RF transmit): **14.0333 mJ**.

| Device | Active power | Sleep power | E / single inference | **E / decision (×3)** | Decision as % of 14.03 mJ sample | Sleep-vs-decide ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 528 mW | 16.5 µW | 220.18 µJ | **660.53 µJ** | 4.71% | 21.2× |
| Raspberry Pi Pico 2 (RP2350) | 82.5 mW | 594 µW | 27.53 µJ | **82.58 µJ** | 0.59% | 169.9× |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 528 mW | 33 µW | 220.18 µJ | **660.53 µJ** | 4.71% | 21.2× |
| Seeed Studio XIAO ESP32S3 | 330 mW | 46.2 µW | 68.86 µJ | **206.58 µJ** | 1.47% | 67.9× |
| Bharat Pi Node (ESP32 Silicon Core) | 561 mW | 66 µW | 233.94 µJ | **701.81 µJ** | 5.00% | 20.0× |
| ESP32-C3 SuperMini | 429 mW | 16.5 µW | 670.96 µJ | **2012.87 µJ** | 14.34% | 7.0× |
| Seeed Studio XIAO nRF52840 | 39.6 mW | 16.5 µW | 30.97 µJ | **92.90 µJ** | 0.66% | 151.1× |
| Espressif ESP32-C6-DevKitC-1 | 429 mW | 23.1 µW | 670.96 µJ | **2012.87 µJ** | 14.34% | 7.0× |
| SparkFun Edge (Ambiq Apollo3 Blue) | 4.95 mW | 3.3 µW | 5.16 µJ | **15.48 µJ** | 0.11% | 906.3× |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | 330 mW | 330 µW | 27.50 µJ | **82.50 µJ** | 0.59% | 170.1× |
| Raspberry Pi Pico (RP2040) | 66 mW | 1287 µW | 149.01 µJ | **447.02 µJ** | 3.19% | 31.4× |
| WeAct Black Pill (STM32F411CEU6) | 66 mW | 7.92 µW | 33.02 µJ | **99.07 µJ** | 0.71% | 141.7× |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 49.5 mW | 16.5 µW | 38.71 µJ | **116.13 µJ** | 0.83% | 120.8× |
| Arduino Nano RP2040 Connect | 132 mW | 2640 µW | 298.01 µJ | **894.04 µJ** | 6.37% | 15.7× |
| Arduino Uno R4 Minima (Renesas RA4M1) | 125 mW | 150 µW | 130.33 µJ | **391.00 µJ** | 2.79% | 35.9× |
| Blue Pill (STM32F103C8T6) | 118.8 mW | 6.6 µW | 330.30 µJ | **990.91 µJ** | 7.06% | 14.2× |
| Arduino Uno R3 (ATmega328P) | 225 mW | 0.5 µW | 3519.00 µJ | **10557.00 µJ** | 75.23% | 1.3× |

### Fit against the 8 J per-decision solar budget

| Device | E / decision | **Decision as % of 8 J budget** | Duty-cycle step (decision + 300 s sleep) | Duty-cycle as % of budget |
| :--- | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 660.53 µJ | **0.00826%** | 5.611 mJ | 0.0701% |
| Raspberry Pi Pico 2 (RP2350) | 82.58 µJ | **0.00103%** | 178.282 mJ | 2.2285% |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 660.53 µJ | **0.00826%** | 10.560 mJ | 0.1320% |
| Seeed Studio XIAO ESP32S3 | 206.58 µJ | **0.00258%** | 14.067 mJ | 0.1758% |
| Bharat Pi Node (ESP32 Silicon Core) | 701.81 µJ | **0.00877%** | 20.502 mJ | 0.2563% |
| ESP32-C3 SuperMini | 2012.87 µJ | **0.02516%** | 6.963 mJ | 0.0870% |
| Seeed Studio XIAO nRF52840 | 92.90 µJ | **0.00116%** | 5.043 mJ | 0.0630% |
| Espressif ESP32-C6-DevKitC-1 | 2012.87 µJ | **0.02516%** | 8.943 mJ | 0.1118% |
| SparkFun Edge (Ambiq Apollo3 Blue) | 15.48 µJ | **0.00019%** | 1.006 mJ | 0.0126% |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | 82.50 µJ | **0.00103%** | 99.082 mJ | 1.2385% |
| Raspberry Pi Pico (RP2040) | 447.02 µJ | **0.00559%** | 386.538 mJ | 4.8317% |
| WeAct Black Pill (STM32F411CEU6) | 99.07 µJ | **0.00124%** | 2.475 mJ | 0.0309% |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 116.13 µJ | **0.00145%** | 5.066 mJ | 0.0633% |
| Arduino Nano RP2040 Connect | 894.04 µJ | **0.01118%** | 792.876 mJ | 9.9110% |
| Arduino Uno R4 Minima (Renesas RA4M1) | 391.00 µJ | **0.00489%** | 45.391 mJ | 0.5674% |
| Blue Pill (STM32F103C8T6) | 990.91 µJ | **0.01239%** | 2.971 mJ | 0.0371% |
| Arduino Uno R3 (ATmega328P) | 10557.00 µJ | **0.13196%** | 10.707 mJ | 0.1338% |

**Verdict — is energy fit a real discriminator? No.** Every candidate's per-decision energy is **under 0.13%** of the harvesting budget, and even a full duty-cycle step (decision + a whole timestep of deep sleep) stays a small fraction of it (worst 9.91% on the Arduino Nano RP2040 Connect, driven by its sleep current). Sleep current, not inference energy, is the only visible energy-side differentiator: the RP2040-based boards (390–800 µA) and the Teensy/Pico 2 (100–180 µA) stand out against the 1–20 µA class.

---

## 10. Phase 7 — Weighted Scoring Rubric

**Files:** `hardware_eval/scoring_config.json` (weights + targets, team-editable, validated to sum to 1.0) and `hardware_eval/rank_devices.py` (engine).

| Criterion | Weight | How it is scored |
| :--- | :---: | :--- |
| **Energy fit** | 40% | `100 × (1 − decision/8 J fraction)` — absolute vs Module A's budget, less is better |
| **Memory fit** | 30% | `100 × headroom / total SRAM` — absolute comfort, **not** ranked against peers |
| **Latency** | 20% | 100 at 0 ms, 50 at the 100 ms target, 0 at 200 ms (piecewise-linear) |
| **Cost + toolchain** | 10% | `0.5 × cost_score` (min–max, cheapest = 100) `+ 0.5 × toolchain_score` (strong 100 / moderate 70) |

**Disqualification gate:** any device failing Phase 4 is scored for transparency but removed from the ranking. If *all* devices fail → no recommendation issued, flagged loudly (does not apply here; 15 of 17 pass).

### Per-device scorecard

| Device | Energy fit (40%) | Memory fit (30%) | Latency (20%) | Cost + toolchain (10%) | **Composite** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Espressif ESP32-WROOM-32** | 100.0 | 96.3 | 99.4 | 99.1 | **98.68** |
| **Raspberry Pi Pico 2 (RP2350)** | 100.0 | 96.3 | 99.5 | 96.4 | **98.44** |
| **LOLIN D1 Mini ESP32 (ESP32-WROOM-32)** | 100.0 | 96.3 | 99.4 | 94.6 | **98.23** |
| **Seeed Studio XIAO ESP32S3** | 100.0 | 96.3 | 99.7 | 92.0 | **98.01** |
| **Bharat Pi Node (ESP32 Silicon Core)** | 100.0 | 96.3 | 99.4 | 80.4 | **96.8** |
| **ESP32-C3 SuperMini** | 100.0 | 95.2 | 97.7 | 85.0 | **96.58** |
| **Seeed Studio XIAO nRF52840** | 100.0 | 92.5 | 98.8 | 87.7 | **96.28** |
| **Espressif ESP32-C6-DevKitC-1** | 100.0 | 96.3 | 97.7 | 76.1 | **96.0** |
| **SparkFun Edge (Ambiq Apollo3 Blue)** | 100.0 | 95.0 | 98.4 | 75.9 | **95.78** |
| **PJRC Teensy 4.0 (NXP i.MX RT1062)** | 100.0 | 98.1 | 99.9 | 62.9 | **95.7** |
| **Raspberry Pi Pico (RP2040)** | 100.0 | 92.7 | 96.6 | 83.2 | **95.46** |
| **WeAct Black Pill (STM32F411CEU6)** | 100.0 | 85.0 | 99.2 | 98.2 | **95.17** |
| **Arduino Nano 33 BLE Sense (Nordic nRF52840)** | 100.0 | 92.5 | 98.8 | 50.0 | **92.52** |
| **Arduino Nano RP2040 Connect** | 100.0 | 92.7 | 96.6 | 40.4 | **91.17** |
| **Arduino Uno R4 Minima (Renesas RA4M1)** | 100.0 | 40.0 | 98.4 | 54.6 | **77.16** |
| Blue Pill (STM32F103C8T6) (DQ) | 100.0 | 4.0 | 95.8 | 85.9 | **68.97** |
| Arduino Uno R3 (ATmega328P) (DQ) | 99.9 | 0.0 | 76.5 | 26.1 | **57.86** |

*Worked example (Espressif ESP32-WROOM-32):* `0.40·100.0 + 0.30·96.3 + 0.20·99.4 + 0.10·99.1 = 98.68` (≈ 98.68 after per-criterion rounding).

Disqualified devices are scored for transparency only. The cost min–max pool is built from feasible devices, so a disqualified board cannot stretch the cost scale used to rank the survivors.

Because energy fit is 100 for everyone, the ranking is effectively decided by **memory headroom, latency margin, and cost + toolchain maturity**.

---

## 11. Phase 8 — Final Ranked Recommendation

**Generated file:** `hardware_eval/final_hardware_report.md` (regenerated by `rank_devices.py`, never hand-edited — every number traces to `device_specs.json`, `scoring_config.json`, and the estimator outputs).

| Rank | Device | Composite | Nominal latency | Energy / decision | Unit cost | Why |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Espressif ESP32-WROOM-32** | 98.68 | 1.251 ms | 660.53 µJ | $3.50 | Strengths: low unit cost ($3.50), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 4.2 BR/EDR/BLE. |
| #2 | Raspberry Pi Pico 2 (RP2350) | 98.44 | 1.001 ms | 82.58 µJ | $5.00 | Strengths: low unit cost ($5.00), 150 MHz with Arm CMSIS-NN int8 SIMD, 520 KB SRAM. Penalised by 180 µA sleep current, no integrated radio. |
| #3 | LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 98.23 | 1.251 ms | 660.53 µJ | $6.00 | Strengths: low unit cost ($6.00), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 4.2 BR/EDR/BLE. |
| #4 | Seeed Studio XIAO ESP32S3 | 98.01 | 0.626 ms | 206.58 µJ | $7.49 | Strengths: low unit cost ($7.49), 240 MHz with ESP-NN int8 SIMD, 512 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 5.0 LE. |
| #5 | Bharat Pi Node (ESP32 Silicon Core) | 96.8 | 1.251 ms | 701.81 µJ | $14.00 | Strengths: moderate unit cost ($14.00), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, integrated Wi-Fi + BLE + Optional 4G/LTE modular footprint. |
| #6 | ESP32-C3 SuperMini | 96.58 | 4.692 ms | 2012.87 µJ | $3.00 | Strengths: low unit cost ($3.00), 160 MHz on generic C kernels, 400 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 5.0 LE. Penalised by no native int8 SIMD, moderate TFLite Micro toolchain support. |
| #7 | Seeed Studio XIAO nRF52840 | 96.28 | 2.346 ms | 92.90 µJ | $9.90 | Strengths: low unit cost ($9.90), 64 MHz with Arm CMSIS-NN int8 SIMD, 256 KB SRAM, integrated Bluetooth 5.0 LE / 802.15.4 Thread / Zigbee. Lowest-tier active current (12.0 mA). |
| #8 | Espressif ESP32-C6-DevKitC-1 | 96.0 | 4.692 ms | 2012.87 µJ | $8.00 | Strengths: low unit cost ($8.00), 160 MHz on generic C kernels, 512 KB SRAM, integrated Wi-Fi 6 802.11ax + Bluetooth 5.3 LE + IEEE 802.15.4. Penalised by no native int8 SIMD, moderate TFLite Micro toolchain support. |
| #9 | SparkFun Edge (Ambiq Apollo3 Blue) | 95.78 | 3.128 ms | 15.48 µJ | $16.50 | Strengths: moderate unit cost ($16.50), 48 MHz with Arm CMSIS-NN int8 SIMD, 384 KB SRAM, integrated Bluetooth 5.0 LE. Lowest-tier active current (1.5 mA). |
| #10 | PJRC Teensy 4.0 (NXP i.MX RT1062) | 95.7 | 0.250 ms | 82.50 µJ | $23.80 | Strengths: 600 MHz with Arm CMSIS-NN int8 SIMD, 1024 KB SRAM. Penalised by 100 µA sleep current, no integrated radio, high board cost ($23.80). |
| #11 | Raspberry Pi Pico (RP2040) | 95.46 | 6.773 ms | 447.02 µJ | $4.00 | Strengths: low unit cost ($4.00), 133 MHz on generic C kernels, 264 KB SRAM. Lowest-tier active current (20.0 mA). Penalised by no native int8 SIMD, 390 µA sleep current, no integrated radio, moderate TFLite Micro toolchain support. |
| #12 | WeAct Black Pill (STM32F411CEU6) | 95.17 | 1.501 ms | 99.07 µJ | $4.00 | Strengths: low unit cost ($4.00), 100 MHz with Arm CMSIS-NN int8 SIMD, 128 KB SRAM. Lowest-tier active current (20.0 mA). Penalised by no integrated radio. |
| #13 | Arduino Nano 33 BLE Sense (Nordic nRF52840) | 92.52 | 2.346 ms | 116.13 µJ | $31.00 | Strengths: 64 MHz with Arm CMSIS-NN int8 SIMD, 256 KB SRAM, integrated Bluetooth 5.0 / 802.15.4 Thread / Zigbee. Lowest-tier active current (15.0 mA). Penalised by high board cost ($31.00). |
| #14 | Arduino Nano RP2040 Connect | 91.17 | 6.773 ms | 894.04 µJ | $28.00 | Strengths: 133 MHz on generic C kernels, 264 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 4.2. Penalised by no native int8 SIMD, 800 µA sleep current, moderate TFLite Micro toolchain support, high board cost ($28.00). |
| #15 | Arduino Uno R4 Minima (Renesas RA4M1) | 77.16 | 3.128 ms | 391.00 µJ | $20.00 | Strengths: 48 MHz with Arm CMSIS-NN int8 SIMD, 32 KB SRAM. Penalised by no integrated radio, moderate TFLite Micro toolchain support, high board cost ($20.00). |
| **DQ** | Blue Pill (STM32F103C8T6) | 68.97 | 8.341 ms | 990.91 µJ | $2.50 | Disqualified at Phase 4: Analytical memory bound exceeds device capacity. Not eligible for recommendation regardless of other scores. |
| **DQ** | Arduino Uno R3 (ATmega328P) | 57.86 | 46.920 ms | 10557.00 µJ | $27.60 | Disqualified at Phase 4: Analytical memory bound exceeds device capacity. Not eligible for recommendation regardless of other scores. |

**Recommendation: build with the Espressif ESP32-WROOM-32.** 15 of 17 candidates are analytically feasible on memory, latency, and energy; the ESP32 wins on cost and toolchain maturity with an integrated radio, which is the risk that matters for a time-boxed student build.

**Notable from the expanded roster:** the Raspberry Pi Pico 2 (RP2350) is a close #2 (98.44) at 83 µJ per decision versus the ESP32's 661 µJ — roughly 8× less inference energy — but has no integrated radio on the base board. The LOLIN D1 Mini ESP32 and XIAO ESP32S3 are the smallest-footprint boards in the top four. The Uno R4 Minima is the only feasible board materially penalised on memory fit (32 KB SRAM, 60% utilised).

**What would change the ranking:**
- If the team decides board cost is irrelevant and re-weights toward raw efficiency, the SparkFun Edge (Apollo3, 15 µJ/decision) and the Cortex-M boards rise.
- If a real tensor-arena measurement pushes any device over its SRAM ceiling, the Phase 4 gate disqualifies it regardless of score (the Uno R4 Minima at 60% utilisation is the most exposed).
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
| `device_specs.json` | 1 | Datasheet-sourced spec database (17 devices) + `datasheet_url`s |
| `architecture.md` | 2 | Human-readable per-replica contract + evidence boundary |
| `model_analysis.py` | 2 | Graph accounting from the real ONNX (params, MACs, memory projection) |
| `quantize_model.py` | 3 | Static int8 PTQ + concordance evaluation |
| `quantization_report.json` | 3 | Quantization results (sizes, ratio, concordance, ΔQ) |
| `qmix_seed101_int8.onnx` | 3 | The quantized replica (view in Netron) |
| `compare_quantization.py` | 3 | PTQ / QAT / dynamic / fp16 comparison with simulation scoring (§6a) |
| `quantization_comparison.json` / `.md` | 3 | Comparison results and computed findings |
| `memory_estimator.py` | 4 | SRAM/Flash fit + Phase 4 feasibility gate |
| `latency_estimator.py` | 5 | MAC-based latency, 3 bands |
| `energy_estimator.py` | 6 | `E=V·I·t`, harvesting-budget fraction, duty cycle, ROI |
| `scoring_config.json` | 7 | Weights + targets (team-editable), sum-to-1 validated |
| `rank_devices.py` | 7–8 | Weighted ranking engine + report generator (justifications derived from spec fields, not per-board prose) |
| `../tests/test_quantization_comparison.py` | 3 | Runs every quantization variant, QAT distillation, and the environment scorer on tiny budgets |
| `../tests/test_hardware_eval.py` | 1–8 | Runs every stage against every stored board; pins roster, schema, ranking invariants, and the two disqualification cases |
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

## 15. Outstanding (item 1 blocks any deployment build; the rest are nice-to-have)

1. **Recalibrate `quantize_model.py` on recorded environment trajectories, or switch to dynamic quantization** (§6a); the shipped synthetic-calibrated int8 artifact loses a fifth of its reward in the simulation.
2. Quantize **all 3 replicas** (not just `seed101`) and re-check the unanimous vote. Currently one replica; the other two are assumed identical in size/architecture.
3. Replace synthetic calibration/test inputs with **real logged observations** from Module B when available.
4. If any device later fails a real tensor-arena check, re-run — the Phase 4 gate will auto-disqualify it.

---

## 16. Test status

Full suite (2026-09-17): **76 passed · 0 failed · 0 skipped** (`python -m pytest tests/`).

**Module C tests:** `tests/test_hardware_eval.py` (10 tests) runs the memory, latency, energy, and ranking stages against every board in `device_specs.json` and pins: the 17-board roster; spec schema and physical sanity (positive values, ordered MAC-cycle bounds, valid toolchain tiers); every board reaches every stage; feasible boards get unique consecutive ranks and disqualified boards sort last with `rank = None`; all scores in [0, 100]; every board has a spec-derived justification; latency scales linearly with clock and MAC cycles; the ATmega328P (SRAM-bound) and Blue Pill (Flash-bound) are disqualified; the generated report lists every board and the disqualified section. `tests/test_quantization_comparison.py` (19 tests) runs every quantization variant, the QAT distillation loop, environment calibration/trajectory capture, and the paired environment scorer on tiny budgets, and checks the markdown findings are derived from the JSON. Plus the earlier `test_hardware_analysis_reads_recurrent_ensemble_graph`, `test_quantizer_refuses_float_model_as_its_output`, and `test_export_marks_recurrent_outputs_with_dynamic_batch` in `tests/test_integrity_repairs.py`.

The two Module A/B failures recorded in the earlier version of this section were repaired in commits `66312d8` (portable checkpoint manifests) and `3301037` (sanity-digest and provenance repair).

--- | :--- | :--- |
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
