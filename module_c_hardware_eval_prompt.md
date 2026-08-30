# Module C — Hardware Profiling and Evaluation

Paste the master prompt first, then this.

## Your Role

You are responsible for determining which candidate microcontroller platform is best suited to run Module B's trained policy in the real world, entirely through simulation and published specifications, without requiring access to physical hardware.

## Goal

Given an ONNX exported MARL policy from Module B, evaluate it against multiple candidate hardware platforms and produce a ranked, justified recommendation for which device the team should physically build with in the final implementation phase.

## Phase 1, Device Specification Database

Research and document the following fields for each candidate device. Use manufacturer datasheets and published benchmarks, do not guess values.

Candidate devices to include at minimum:
- **ESP32** (the baseline reference device from the project's literature survey, has native ESP NN optimized kernels and strong TensorFlow Lite Micro support)
- **Bharat Pi** (note, this board is itself built on ESP32 silicon and uses ESP32 board libraries in the Arduino IDE, so expect it to score similarly to ESP32 on compute and memory, the comparison value here is board level differences such as cost, onboard peripherals, and local availability, not a different architecture)
- **Raspberry Pi Pico, RP2040** (dual core, different memory architecture than ESP32, no native Wi Fi on the base model, genuinely distinct comparison point)
- **Arduino Nano 33 BLE Sense** (a common TinyML benchmark board, useful third comparison point)

Fields required per device:
- SRAM available in KB
- Flash storage available in KB or MB
- Clock speed in MHz
- Number of cores
- Native int8 SIMD or ML acceleration support, yes or no, and which library supports it (e.g. ESP NN for ESP32)
- Active mode current draw in mA
- Sleep or deep sleep mode current draw in microamps or mA
- Approximate unit cost
- TensorFlow Lite Micro support maturity, rate as strong, moderate, or experimental based on documentation and community usage you find

Build this as a structured data file (JSON or a Python dict), not just a written table, so the scoring logic in later phases can read it programmatically.

## Phase 2, Model Testing First

Module B has delivered its trained model, so the evaluation pipeline runs against the real artifact, not a placeholder. Use the team-promoted Extended QMIX policy at `results/upgrade_models/extended/coordinated/qmix_seed101.onnx` (promotion record: `results/training_v2/selection/selection_decision.json`, `promote_extended: true`). Do not use the `refined/` artifacts, they are the invalidated, not-promoted v4 attempt (`results/training_v4/INVALIDATED.json`).

The real model's interface departs from the 3 input, 2 output feedforward contract in the master prompt. Take `shared_config.py` as the source of truth:

- The observation is 5 dimensional (`ENV_OBS_DIM = 5`), not 3.
- The policy is a recurrent GRU. Each call also takes a 64 dim `hidden_state_in` and returns a 64 dim `hidden_state_out` alongside the 2 Q values.
- Deployment runs a 3 replica ensemble per agent decision and votes (unanimous-vote SAMPLE aggregation), so every "inference" in later phases is three forward passes of the single-replica graph, not one.

Build synthetic inputs that match this shape (5 dim obs plus zeroed initial hidden state) for quantization calibration and concordance testing until real logged observations from Module B are available. Record this interface deviation explicitly in the final report so the panel is not misled by the master prompt's older contract.

## Phase 3, Quantization Simulation

Use an ONNX-native post training static int8 quantization tool (onnxruntime quantization, `quantize_static` with entropy calibration) to convert one ensemble replica from float32 to int8. TensorFlow Lite is not in this path, the model is ONNX end to end. A failed conversion or a missing quantization backend is a hard error, never fall back to scoring the float model and labelling the result int8. Measure and report:

- The serialized model size before and after quantization, in KB, counting any external `.data` weight file, and the resulting compression ratio
- The output difference between the float32 and int8 versions on synthetic test inputs matching the 5 dim recurrent interface: action concordance percentage plus mean and max absolute Q value error
- Which replica was quantized, noting the other two share the same architecture and size

Quantizing all three replicas and re-checking the unanimous vote is a stretch goal, not a blocker for later phases.

## Phase 4, Memory Footprint Estimation

For each candidate device, calculate whether the quantized model actually fits within that device's available SRAM, accounting not just for the model weights themselves but also realistic overhead for the TensorFlow Lite Micro interpreter and buffers, which typically require additional working memory beyond the raw model size. Flag any device where the model does not fit as infeasible outright, before even considering latency or energy.

## Phase 5, Latency Estimation

Since you cannot run the model live on physical chips, estimate inference latency using published benchmark figures for each chip's compute throughput, cross referenced against the model's estimated FLOP or MAC, multiply accumulate, count. Clearly document your estimation method and its assumptions, since this number will be presented to a panel and needs to be defensible as an estimate, not misrepresented as a measured result.

Document the known simplifications so the estimate is honest: the MAC count covers the Gemm and MatMul layers only, the GRU gate elementwise operations and the sigmoid and tanh activations are not counted, which understates latency on a device without an FPU or SIMD such as the RP2040. Report three bands, optimistic, nominal, conservative, driven by the per device cycles-per-MAC assumption in the spec database.

## Phase 6, Energy per Inference Estimation

For each candidate device, combine active mode current draw, supply voltage, and the Phase 5 nominal latency into an energy cost per MARL decision using E = V x I x t. Because deployment votes a 3 replica ensemble, the per decision figure is three single-replica inferences. Report both the per inference and the per decision number, in microjoules.

Ground the harvesting comparison in Module A's energy model, not an arbitrary assumption. From `environment/energy_model.py`, `PhysicalEnergyProfile`:

- The solar panel delivers a nominal 50 mW peak regulated power.
- One environment timestep is 300 s and one MARL decision is taken per timestep.
- Simulation battery capacity is 100 J and the effective normalized peak harvest rate is 0.08, giving an effective per decision solar budget of 0.08 x 100 J = 8 J at peak sun (15 J idealized, before the normalized cap).

Report, per device:

- Energy per 3 replica decision, in microjoules.
- That energy as a fraction of the 8 J per decision harvesting budget. This is the energy-fit number Phase 7 consumes.
- Secondary context: the same energy as a fraction of a full sample action (sense plus MCU active plus RF transmit, about 14.03 mJ), and the resulting sleep-versus-decide energy ROI.

`sleep_current_ua` from the Phase 1 database must actually be used here, fold it into the idle-step energy so the decision cost is compared against a realistic duty cycle, not the active figure alone.

If the inference energy is a negligible fraction of the harvesting budget for every candidate, as the current estimates suggest, state that plainly. It means the energy-fit axis is not a feasibility risk and is only separating devices on efficiency margin, and the Phase 7 weighting must be read in that light. The energy estimator must not depend on Module A internals with no fallback, guard the `environment.energy_model` import so the pipeline still runs standalone.

## Phase 7, Weighted Scoring Rubric

Build a configurable scoring system that ranks candidate devices using weighted criteria. The weights and reference targets live in a JSON config file the ranking engine reads, `hardware_eval/scoring_config.json`, not a hardcoded dict, so the team can retune them without touching code. The config must validate that the four weights sum to 1.0. Default weighting:

- **Energy fit, 40 percent** — the Phase 6 energy-per-decision as a fraction of the harvesting budget, less is better
- **Memory fit, 30 percent** — how comfortably the quantized model fits in available SRAM, scored on absolute headroom as a fraction of total SRAM, not a relative rank across candidates, since all current candidates fit with large margin
- **Latency, 20 percent** — how close nominal inference time is to the sub 100 millisecond real time target, scored 100 at 0 ms, 50 at the target, 0 at twice the target
- **Cost and toolchain maturity, 10 percent** — unit cost blended 50/50 with a TensorFlow Lite Micro support score (strong, moderate, experimental), since a device that is technically superior but poorly documented adds major risk to a limited timeline student project

Any device that failed the memory fit check in Phase 4 is automatically disqualified, scored for transparency but excluded from the ranking regardless of its other scores. If every candidate is disqualified, issue no recommendation and flag it, per the note at the end of this document.

When the energy-fit differences between candidates are immaterial in absolute terms (see Phase 6), the report must say so alongside the ranking, so a reader understands the 40 percent axis is separating devices on efficiency margin rather than feasibility.

## Phase 8, Final Report

Produce a single generated markdown report that a panel can read end to end:

- A ranked table of all candidate devices with per criterion sub scores, the composite score, and the final weighted ranking, with disqualified devices shown but clearly marked.
- A clear written justification for the top recommendation, written so it can be dropped directly into a project report or presentation slide as the bridge between the simulation phase and the physical hardware implementation phase.
- An interface deviation note covering the 5 dim observation, the recurrent 64 dim hidden state, and the 3 replica ensemble, and what that costs at deployment (see Phase 2).
- The Phase 5 latency simplifications and the Phase 6 statement on whether energy fit is a real discriminator or an efficiency-margin tiebreak.
- A standing caveat that nothing here is a measured device result. No conversion, build, on-device timing, or power trace has been done.

The report is regenerated by the ranking script, it is not hand edited, so every number traces back to `device_specs.json`, `scoring_config.json`, and the estimator outputs.

## Deliverables

1. Structured device specification database, in the `hardware_eval/` folder
2. Quantization simulation code and results, run against Module B's promoted Extended QMIX model with synthetic inputs matching its 5 dim recurrent interface
3. Memory footprint estimator with results per device, including the Phase 4 feasibility gate
4. Latency and energy estimators with documented assumptions, the energy estimator comparing against Module A's harvesting budget
5. Weighted scoring rubric with weights and targets in `scoring_config.json`, plus the auto-disqualification gate
6. Final ranked recommendation report with written justification and the interface deviation note

If every candidate device fails the memory or energy fit check once the real trained model is evaluated, flag this immediately rather than forcing a recommendation, since it likely means Module B's network needs to be made smaller, and that conversation needs to happen with the team early, not discovered late.
