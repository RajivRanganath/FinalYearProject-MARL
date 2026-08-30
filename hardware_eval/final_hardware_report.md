# Module C: Analytical TinyML Hardware Estimate (Not Deployment Validation)
**Project:** Multi-Agent Reinforcement Learning for Adaptive IoT Energy-Harvesting Sampling
**Evaluation Methodology:** graph-derived model accounting plus specification-based estimates. No microcontroller conversion, build, timing, or power measurement has been completed.
---

## 1. Provisional Device Scoring Under Stored Assumptions

This is a provisional ranking under explicit analytical assumptions for the three-replica v3 ensemble. It must not be read as proof that the recurrent graph is supported or deployable on any listed device.

**Phase 7 rubric** (from `hardware_eval/scoring_config.json`): Energy fit 40% · Memory fit 30% · Latency 20% · Cost + toolchain 10%. Latency is scored against a 100 ms real-time target; energy fit is measured against Module A's per-decision solar budget of 8 J. Any device failing the Phase 4 memory check is disqualified before ranking.

| Rank | Candidate Device | Composite (0–100) | Energy fit | Memory fit | Latency | Cost + toolchain | Nominal Latency | Energy / Inference | Unit Cost | Primary Strength |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Arduino Nano 33 BLE Sense (Nordic nRF52840)** | **92.52** | 100.0 | 92.5 | 98.8 | 50.0 | 2.346 ms | 116.13 µJ | $31.00 | Lowest energy per inference (15 mA active + CMSIS-NN SIMD), but significantly higher board cost ($31.00). |
| **#2** | **Raspberry Pi Pico (RP2040)** | **72.95** | 43.5 | 92.7 | 96.6 | 84.1 | 6.773 ms | 447.02 µJ | $4.00 | Low cost ($4.00) and dual-core Cortex-M0+, but penalised by no native int8 SIMD, 390 µA sleep current, and no integrated radio on the base board. |
| **#3** | **Espressif ESP32-WROOM-32** | **61.59** | 7.0 | 96.3 | 99.4 | 100.0 | 1.251 ms | 660.53 µJ | $3.50 | Balanced choice: low unit cost ($3.50), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, and native Wi-Fi/BLE. |
| **#4** | **Bharat Pi Node (ESP32 Silicon Core)** | **56.86** | 0.0 | 96.3 | 99.4 | 80.9 | 1.251 ms | 701.81 µJ | $14.00 | Identical ESP32 silicon performance with turnkey prototyping peripherals, suitable for rapid pilot deployment at moderate cost ($14.00). |

**Top recommendation: Arduino Nano 33 BLE Sense (Nordic nRF52840)** (composite 92.52). Lowest energy per inference (15 mA active + CMSIS-NN SIMD), but significantly higher board cost ($31.00). This is an analytical estimate for a panel to scrutinise, not a validated deployment result.

---

## 2. Stored Hardware Specifications

All values below are rendered directly from `hardware_eval/device_specs.json`, which is compiled from the manufacturer datasheets linked per row.

| Device | Architecture | Clock | SRAM | Flash | Active current | Sleep current | Unit cost | int8 SIMD | TFLM support | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Espressif ESP32-WROOM-32 | Xtensa dual-core 32-bit LX6 | 240 MHz | 520 KB | 4 MB | 160 mA | 5 µA | $3.50 | ESP-NN (vectorized assembly kernels) | strong | [datasheet](https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf) |
| Bharat Pi Node (ESP32 Silicon Core) | Xtensa dual-core 32-bit LX6 | 240 MHz | 520 KB | 4 MB | 170 mA | 20 µA | $14.00 | ESP-NN via ESP-IDF / Arduino ESP32 core | strong | [datasheet](https://bharatpi.net/docs/) |
| Raspberry Pi Pico (RP2040) | Arm Cortex-M0+ dual-core | 133 MHz | 264 KB | 2 MB | 20 mA | 390 µA | $4.00 | none | moderate | [datasheet](https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf) |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | Arm Cortex-M4F with FPU | 64 MHz | 256 KB | 1 MB | 15 mA | 5 µA | $31.00 | Arm CMSIS-NN (vectorized DSP instructions) | strong | [datasheet](https://infocenter.nordicsemi.com/pdf/nRF52840_PS_v1.7.pdf) |

---

## 3. Analytical Memory-Bound Estimate

| Device | Available SRAM | Assumed runtime + lower-bound working SRAM | SRAM Utilization | Available Flash | Flash Utilization | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 520 KB | 19.19 KB | 3.69% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Bharat Pi Node (ESP32 Silicon Core) | 520 KB | 19.19 KB | 3.69% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Raspberry Pi Pico (RP2040) | 264 KB | 19.19 KB | 7.27% | 2048.0 KB | 9.5% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 256 KB | 19.19 KB | 7.5% | 1024.0 KB | 19.01% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |

> **Memory boundary**: the three recurrent replicas contain 76,422 parameters and project to 74.63 KB of Int8 weights. The table uses an assumed runtime overhead and an activation lower bound; actual tensor-arena size and operator support remain unverified.

---

## 4. Latency & Energy-Per-Inference Breakdown

| Device | Clock Speed | SIMD Library | Latency (Opt / Nom / Cons) | Active Power | Energy / Inference | Decision Cost vs. Sampling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 240 MHz | ESP-NN (vectorized assembly kernels) | 0.626 / 1.251 / 2.502 ms | 528.0 mW | **660.53 µJ** | 4.707% of sample cost |
| Bharat Pi Node (ESP32 Silicon Core) | 240 MHz | ESP-NN via ESP-IDF / Arduino ESP32 core | 0.626 / 1.251 / 2.502 ms | 561.0 mW | **701.81 µJ** | 5.001% of sample cost |
| Raspberry Pi Pico (RP2040) | 133 MHz | None (Standard 32-bit ALU emulation) | 4.516 / 6.773 / 10.16 ms | 66.0 mW | **447.02 µJ** | 3.185% of sample cost |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 64 MHz | Arm CMSIS-NN (vectorized DSP instructions) | 1.173 / 2.346 / 4.692 ms | 49.5 mW | **116.13 µJ** | 0.828% of sample cost |

### Key Scientific Finding: Energy Return on Investment (ROI)
- A full IoT sample action (sensing + MCU active + RF transmission) consumes **~14,030 µJ (14.03 mJ)**.
- The specification model projects **116.13 µJ to 701.81 µJ** per three-replica decision.
- These are projections, not measured energy. A target build and board-level power trace are required before claiming net-positive edge deployment.

---

## 5. Host ONNX Quantization Check

One Extended QMIX replica (`results/upgrade_models/extended/coordinated/qmix_seed101.onnx`) was quantized on the host with Static PTQ (KL Divergence / Entropy). Serialized size changed from 116.92 KB to 52.07 KB (2.25x), with 99.50% action agreement over 2,000 synthetic recurrent inputs (mean |ΔQ| = 0.0055, max |ΔQ| = 0.1545). This is numerical host evidence for one replica, not a converted microcontroller binary, whole-ensemble validation, or measured device performance.
