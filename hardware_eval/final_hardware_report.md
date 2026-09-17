# Module C: Analytical TinyML Hardware Estimate (Not Deployment Validation)
**Project:** Multi-Agent Reinforcement Learning for Adaptive IoT Energy-Harvesting Sampling
**Evaluation Methodology:** graph-derived model accounting plus specification-based estimates. No microcontroller conversion, build, timing, or power measurement has been completed.
---

## 1. Provisional Device Scoring Under Stored Assumptions

This is a provisional ranking under explicit analytical assumptions for the three-replica v3 ensemble. It must not be read as proof that the recurrent graph is supported or deployable on any listed device.

**Phase 7 rubric** (from `hardware_eval/scoring_config.json`): Energy fit 40% · Memory fit 30% · Latency 20% · Cost + toolchain 10%. Latency is scored against a 100 ms real-time target; energy fit is decision energy as a fraction of Module A's 8 J per-decision solar budget (less is better). Any device failing the Phase 4 memory check is disqualified before ranking.

> **Read the energy-fit column with care.** Every candidate's per-decision energy is under 0.1320% of the 8 J harvesting budget, so all 17 score at the ceiling on energy fit and the 40%-weighted axis is **not** separating the devices on feasibility. The ranking is effectively decided by memory headroom, latency margin, and cost + toolchain maturity. If the team wants energy efficiency to drive the result, retune the weights in `scoring_config.json`.

| Rank | Candidate Device | Composite (0–100) | Energy fit | Memory fit | Latency | Cost + toolchain | Nominal Latency | Energy / Decision | Unit Cost | Primary Strength |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Espressif ESP32-WROOM-32** | **98.68** | 100.0 | 96.3 | 99.4 | 99.1 | 1.251 ms | 660.53 µJ | $3.50 | Strengths: low unit cost ($3.50), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 4.2 BR/EDR/BLE. |
| **#2** | **Raspberry Pi Pico 2 (RP2350)** | **98.44** | 100.0 | 96.3 | 99.5 | 96.4 | 1.001 ms | 82.58 µJ | $5.00 | Strengths: low unit cost ($5.00), 150 MHz with Arm CMSIS-NN int8 SIMD, 520 KB SRAM. Penalised by 180 µA sleep current, no integrated radio. |
| **#3** | **LOLIN D1 Mini ESP32 (ESP32-WROOM-32)** | **98.23** | 100.0 | 96.3 | 99.4 | 94.6 | 1.251 ms | 660.53 µJ | $6.00 | Strengths: low unit cost ($6.00), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 4.2 BR/EDR/BLE. |
| **#4** | **Seeed Studio XIAO ESP32S3** | **98.01** | 100.0 | 96.3 | 99.7 | 92.0 | 0.626 ms | 206.58 µJ | $7.49 | Strengths: low unit cost ($7.49), 240 MHz with ESP-NN int8 SIMD, 512 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 5.0 LE. |
| **#5** | **Bharat Pi Node (ESP32 Silicon Core)** | **96.8** | 100.0 | 96.3 | 99.4 | 80.4 | 1.251 ms | 701.81 µJ | $14.00 | Strengths: moderate unit cost ($14.00), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, integrated Wi-Fi + BLE + Optional 4G/LTE modular footprint. |
| **#6** | **ESP32-C3 SuperMini** | **96.58** | 100.0 | 95.2 | 97.7 | 85.0 | 4.692 ms | 2012.87 µJ | $3.00 | Strengths: low unit cost ($3.00), 160 MHz on generic C kernels, 400 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 5.0 LE. Penalised by no native int8 SIMD, moderate TFLite Micro toolchain support. |
| **#7** | **Seeed Studio XIAO nRF52840** | **96.28** | 100.0 | 92.5 | 98.8 | 87.7 | 2.346 ms | 92.9 µJ | $9.90 | Strengths: low unit cost ($9.90), 64 MHz with Arm CMSIS-NN int8 SIMD, 256 KB SRAM, integrated Bluetooth 5.0 LE / 802.15.4 Thread / Zigbee. Lowest-tier active current (12.0 mA). |
| **#8** | **Espressif ESP32-C6-DevKitC-1** | **96.0** | 100.0 | 96.3 | 97.7 | 76.1 | 4.692 ms | 2012.87 µJ | $8.00 | Strengths: low unit cost ($8.00), 160 MHz on generic C kernels, 512 KB SRAM, integrated Wi-Fi 6 802.11ax + Bluetooth 5.3 LE + IEEE 802.15.4. Penalised by no native int8 SIMD, moderate TFLite Micro toolchain support. |
| **#9** | **SparkFun Edge (Ambiq Apollo3 Blue)** | **95.78** | 100.0 | 95.0 | 98.4 | 75.9 | 3.128 ms | 15.48 µJ | $16.50 | Strengths: moderate unit cost ($16.50), 48 MHz with Arm CMSIS-NN int8 SIMD, 384 KB SRAM, integrated Bluetooth 5.0 LE. Lowest-tier active current (1.5 mA). |
| **#10** | **PJRC Teensy 4.0 (NXP i.MX RT1062)** | **95.7** | 100.0 | 98.1 | 99.9 | 62.9 | 0.25 ms | 82.5 µJ | $23.80 | Strengths: 600 MHz with Arm CMSIS-NN int8 SIMD, 1024 KB SRAM. Penalised by 100 µA sleep current, no integrated radio, high board cost ($23.80). |
| **#11** | **Raspberry Pi Pico (RP2040)** | **95.46** | 100.0 | 92.7 | 96.6 | 83.2 | 6.773 ms | 447.02 µJ | $4.00 | Strengths: low unit cost ($4.00), 133 MHz on generic C kernels, 264 KB SRAM. Lowest-tier active current (20.0 mA). Penalised by no native int8 SIMD, 390 µA sleep current, no integrated radio, moderate TFLite Micro toolchain support. |
| **#12** | **WeAct Black Pill (STM32F411CEU6)** | **95.17** | 100.0 | 85.0 | 99.2 | 98.2 | 1.501 ms | 99.07 µJ | $4.00 | Strengths: low unit cost ($4.00), 100 MHz with Arm CMSIS-NN int8 SIMD, 128 KB SRAM. Lowest-tier active current (20.0 mA). Penalised by no integrated radio. |
| **#13** | **Arduino Nano 33 BLE Sense (Nordic nRF52840)** | **92.52** | 100.0 | 92.5 | 98.8 | 50.0 | 2.346 ms | 116.13 µJ | $31.00 | Strengths: 64 MHz with Arm CMSIS-NN int8 SIMD, 256 KB SRAM, integrated Bluetooth 5.0 / 802.15.4 Thread / Zigbee. Lowest-tier active current (15.0 mA). Penalised by high board cost ($31.00). |
| **#14** | **Arduino Nano RP2040 Connect** | **91.17** | 100.0 | 92.7 | 96.6 | 40.4 | 6.773 ms | 894.04 µJ | $28.00 | Strengths: 133 MHz on generic C kernels, 264 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 4.2. Penalised by no native int8 SIMD, 800 µA sleep current, moderate TFLite Micro toolchain support, high board cost ($28.00). |
| **#15** | **Arduino Uno R4 Minima (Renesas RA4M1)** | **77.16** | 100.0 | 40.0 | 98.4 | 54.6 | 3.128 ms | 391.0 µJ | $20.00 | Strengths: 48 MHz with Arm CMSIS-NN int8 SIMD, 32 KB SRAM. Penalised by no integrated radio, moderate TFLite Micro toolchain support, high board cost ($20.00). |
| **DQ** | **Blue Pill (STM32F103C8T6)** | **68.97** | 100.0 | 4.0 | 95.8 | 85.9 | 8.341 ms | 990.91 µJ | $2.50 | Disqualified at Phase 4: Analytical memory bound exceeds device capacity. Not eligible for recommendation regardless of other scores. |
| **DQ** | **Arduino Uno R3 (ATmega328P)** | **57.86** | 99.9 | 0.0 | 76.5 | 26.1 | 46.92 ms | 10557.0 µJ | $27.60 | Disqualified at Phase 4: Analytical memory bound exceeds device capacity. Not eligible for recommendation regardless of other scores. |

**Disqualified (Phase 4 memory gate):** Blue Pill (STM32F103C8T6) — Analytical memory bound exceeds device capacity; Arduino Uno R3 (ATmega328P) — Analytical memory bound exceeds device capacity

**Top recommendation: Espressif ESP32-WROOM-32** (composite 98.68). Strengths: low unit cost ($3.50), 240 MHz with ESP-NN int8 SIMD, 520 KB SRAM, integrated Wi-Fi 802.11 b/g/n + Bluetooth 4.2 BR/EDR/BLE. This is an analytical estimate for a panel to scrutinise, not a validated deployment result.

---

## 2. Stored Hardware Specifications

All values below are rendered directly from `hardware_eval/device_specs.json`, which is compiled from the manufacturer datasheets linked per row.

| Device | Architecture | Clock | SRAM | Flash | Active current | Sleep current | Unit cost | int8 SIMD | TFLM support | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Espressif ESP32-WROOM-32 | Xtensa dual-core 32-bit LX6 | 240 MHz | 520 KB | 4 MB | 160 mA | 5 µA | $3.50 | ESP-NN (vectorized assembly kernels) | strong | [datasheet](https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf) |
| Bharat Pi Node (ESP32 Silicon Core) | Xtensa dual-core 32-bit LX6 | 240 MHz | 520 KB | 4 MB | 170 mA | 20 µA | $14.00 | ESP-NN via ESP-IDF / Arduino ESP32 core | strong | [datasheet](https://bharatpi.net/docs/) |
| Raspberry Pi Pico (RP2040) | Arm Cortex-M0+ dual-core | 133 MHz | 264 KB | 2 MB | 20 mA | 390 µA | $4.00 | none | moderate | [datasheet](https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf) |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | Arm Cortex-M4F with FPU | 64 MHz | 256 KB | 1 MB | 15 mA | 5 µA | $31.00 | Arm CMSIS-NN (vectorized DSP instructions) | strong | [datasheet](https://infocenter.nordicsemi.com/pdf/nRF52840_PS_v1.7.pdf) |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | Xtensa dual-core 32-bit LX6 | 240 MHz | 520 KB | 4 MB | 160 mA | 10 µA | $6.00 | ESP-NN (vectorized assembly kernels) | strong | [datasheet](https://www.wemos.cc/en/latest/d1/d1_mini_esp32.html) |
| Seeed Studio XIAO ESP32S3 | Xtensa dual-core 32-bit LX7 | 240 MHz | 512 KB | 8 MB | 100 mA | 14 µA | $7.49 | ESP-NN with ESP32-S3 PIE 128-bit SIMD extensions | strong | [datasheet](https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/) |
| ESP32-C3 SuperMini | RISC-V single-core 32-bit RV32IMC | 160 MHz | 400 KB | 4 MB | 130 mA | 5 µA | $3.00 | none | moderate | [datasheet](https://www.espressif.com/sites/default/files/documentation/esp32-c3_datasheet_en.pdf) |
| Espressif ESP32-C6-DevKitC-1 | RISC-V single-core 32-bit RV32IMAC (+ low-power RISC-V core) | 160 MHz | 512 KB | 4 MB | 130 mA | 7 µA | $8.00 | none | moderate | [datasheet](https://www.espressif.com/sites/default/files/documentation/esp32-c6_datasheet_en.pdf) |
| Raspberry Pi Pico 2 (RP2350) | Arm Cortex-M33 dual-core with FPU + DSP extension | 150 MHz | 520 KB | 4 MB | 25 mA | 180 µA | $5.00 | Arm CMSIS-NN (M33 DSP SIMD instructions) | strong | [datasheet](https://datasheets.raspberrypi.com/rp2350/rp2350-datasheet.pdf) |
| Seeed Studio XIAO nRF52840 | Arm Cortex-M4F with FPU | 64 MHz | 256 KB | 1 MB | 12 mA | 5 µA | $9.90 | Arm CMSIS-NN (vectorized DSP instructions) | strong | [datasheet](https://wiki.seeedstudio.com/XIAO_BLE/) |
| WeAct Black Pill (STM32F411CEU6) | Arm Cortex-M4F with FPU | 100 MHz | 128 KB | 0 MB | 20 mA | 2 µA | $4.00 | Arm CMSIS-NN (vectorized DSP instructions) | strong | [datasheet](https://www.st.com/resource/en/datasheet/stm32f411ce.pdf) |
| Blue Pill (STM32F103C8T6) | Arm Cortex-M3 | 72 MHz | 20 KB | 0 MB | 36 mA | 2 µA | $2.50 | none | moderate | [datasheet](https://www.st.com/resource/en/datasheet/stm32f103c8.pdf) |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | Arm Cortex-M7 with FPU (dual-issue) | 600 MHz | 1024 KB | 2 MB | 100 mA | 100 µA | $23.80 | Arm CMSIS-NN (M7 SIMD, dual-issue pipeline) | strong | [datasheet](https://www.pjrc.com/store/teensy40.html) |
| Arduino Nano RP2040 Connect | Arm Cortex-M0+ dual-core | 133 MHz | 264 KB | 16 MB | 40 mA | 800 µA | $28.00 | none | moderate | [datasheet](https://docs.arduino.cc/resources/datasheets/ABX00053-datasheet.pdf) |
| Arduino Uno R4 Minima (Renesas RA4M1) | Arm Cortex-M4F with FPU | 48 MHz | 32 KB | 0 MB | 25 mA | 30 µA | $20.00 | Arm CMSIS-NN (vectorized DSP instructions) | moderate | [datasheet](https://docs.arduino.cc/resources/datasheets/ABX00080-datasheet.pdf) |
| SparkFun Edge (Ambiq Apollo3 Blue) | Arm Cortex-M4F with FPU (sub-threshold SPOT) | 48 MHz | 384 KB | 1 MB | 2 mA | 1 µA | $16.50 | Arm CMSIS-NN (vectorized DSP instructions) | strong | [datasheet](https://learn.sparkfun.com/tutorials/sparkfun-edge-hookup-guide) |
| Arduino Uno R3 (ATmega328P) | AVR 8-bit RISC | 16 MHz | 2 KB | 0 MB | 45 mA | 0 µA | $27.60 | none | experimental | [datasheet](https://ww1.microchip.com/downloads/en/DeviceDoc/ATmega328P-Data-Sheet-DS40002061B.pdf) |

---

## 3. Analytical Memory-Bound Estimate

| Device | Available SRAM | Assumed runtime + lower-bound working SRAM | SRAM Utilization | Available Flash | Flash Utilization | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 520 KB | 19.19 KB | 3.69% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Bharat Pi Node (ESP32 Silicon Core) | 520 KB | 19.19 KB | 3.69% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Raspberry Pi Pico (RP2040) | 264 KB | 19.19 KB | 7.27% | 2048.0 KB | 9.5% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 256 KB | 19.19 KB | 7.5% | 1024.0 KB | 19.01% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 520 KB | 19.19 KB | 3.69% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Seeed Studio XIAO ESP32S3 | 512 KB | 19.19 KB | 3.75% | 8192.0 KB | 2.38% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| ESP32-C3 SuperMini | 400 KB | 19.19 KB | 4.8% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Espressif ESP32-C6-DevKitC-1 | 512 KB | 19.19 KB | 3.75% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Raspberry Pi Pico 2 (RP2350) | 520 KB | 19.19 KB | 3.69% | 4096.0 KB | 4.75% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Seeed Studio XIAO nRF52840 | 256 KB | 19.19 KB | 7.5% | 1024.0 KB | 19.01% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| WeAct Black Pill (STM32F411CEU6) | 128 KB | 19.19 KB | 14.99% | 512.0 KB | 38.01% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Blue Pill (STM32F103C8T6) | 20 KB | 19.19 KB | 95.94% | 64.0 KB | 304.11% | **Analytical memory bound exceeds device capacity** |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | 1024 KB | 19.19 KB | 1.87% | 2048.0 KB | 9.5% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Arduino Nano RP2040 Connect | 264 KB | 19.19 KB | 7.27% | 16384.0 KB | 1.19% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Arduino Uno R4 Minima (Renesas RA4M1) | 32 KB | 19.19 KB | 59.96% | 256.0 KB | 76.03% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| SparkFun Edge (Ambiq Apollo3 Blue) | 384 KB | 19.19 KB | 5.0% | 1024.0 KB | 19.01% | **Estimated memory fit; conversion, operators, tensor arena, and target build unverified** |
| Arduino Uno R3 (ATmega328P) | 2 KB | 19.19 KB | 959.38% | 32.0 KB | 608.22% | **Analytical memory bound exceeds device capacity** |

> **Memory boundary**: the three recurrent replicas contain 76,422 parameters and project to 74.63 KB of Int8 weights. The table uses an assumed runtime overhead and an activation lower bound; actual tensor-arena size and operator support remain unverified.

---

## 4. Latency, Energy & Harvesting-Budget Fit (Phase 5–6)

One MARL decision is three single-replica inferences (the deployment ensemble votes). Energy is `V x I x t` with `t` the nominal per-decision latency. Latency counts Gemm/MatMul MACs only; GRU gate elementwise ops and sigmoid/tanh activations are **not** counted, which understates latency on the FPU-less RP2040.

| Device | Clock Speed | SIMD Library | Latency (Opt / Nom / Cons) | Active Power | Energy / Inference | Energy / Decision | Decision vs. Sample Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 240 MHz | ESP-NN (vectorized assembly kernels) | 0.626 / 1.251 / 2.502 ms | 528.0 mW | 220.176 µJ | **660.53 µJ** | 4.707% of sample cost |
| Bharat Pi Node (ESP32 Silicon Core) | 240 MHz | ESP-NN via ESP-IDF / Arduino ESP32 core | 0.626 / 1.251 / 2.502 ms | 561.0 mW | 233.937 µJ | **701.81 µJ** | 5.001% of sample cost |
| Raspberry Pi Pico (RP2040) | 133 MHz | None (Standard 32-bit ALU emulation) | 4.516 / 6.773 / 10.16 ms | 66.0 mW | 149.006 µJ | **447.02 µJ** | 3.185% of sample cost |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 64 MHz | Arm CMSIS-NN (vectorized DSP instructions) | 1.173 / 2.346 / 4.692 ms | 49.5 mW | 38.709 µJ | **116.13 µJ** | 0.828% of sample cost |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 240 MHz | ESP-NN (vectorized assembly kernels) | 0.626 / 1.251 / 2.502 ms | 528.0 mW | 220.176 µJ | **660.53 µJ** | 4.707% of sample cost |
| Seeed Studio XIAO ESP32S3 | 240 MHz | ESP-NN with ESP32-S3 PIE 128-bit SIMD extensions | 0.313 / 0.626 / 1.251 ms | 330.0 mW | 68.86 µJ | **206.58 µJ** | 1.472% of sample cost |
| ESP32-C3 SuperMini | 160 MHz | ESP-NN generic C kernels (no vector extension on RV32IMC) | 2.815 / 4.692 / 7.507 ms | 429.0 mW | 670.956 µJ | **2012.87 µJ** | 14.344% of sample cost |
| Espressif ESP32-C6-DevKitC-1 | 160 MHz | ESP-NN generic C kernels (no vector extension on RV32IMAC) | 2.815 / 4.692 / 7.507 ms | 429.0 mW | 670.956 µJ | **2012.87 µJ** | 14.344% of sample cost |
| Raspberry Pi Pico 2 (RP2350) | 150 MHz | Arm CMSIS-NN (M33 DSP SIMD instructions) | 0.5 / 1.001 / 2.002 ms | 82.5 mW | 27.527 µJ | **82.58 µJ** | 0.588% of sample cost |
| Seeed Studio XIAO nRF52840 | 64 MHz | Arm CMSIS-NN (vectorized DSP instructions) | 1.173 / 2.346 / 4.692 ms | 39.6 mW | 30.967 µJ | **92.9 µJ** | 0.662% of sample cost |
| WeAct Black Pill (STM32F411CEU6) | 100 MHz | Arm CMSIS-NN (vectorized DSP instructions) | 0.751 / 1.501 / 3.003 ms | 66.0 mW | 33.022 µJ | **99.07 µJ** | 0.706% of sample cost |
| Blue Pill (STM32F103C8T6) | 72 MHz | None (single-cycle 32-bit MUL, no DSP extension) | 4.171 / 8.341 / 14.597 ms | 118.8 mW | 330.304 µJ | **990.91 µJ** | 7.061% of sample cost |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | 600 MHz | Arm CMSIS-NN (M7 SIMD, dual-issue pipeline) | 0.125 / 0.25 / 0.5 ms | 330.0 mW | 27.5 µJ | **82.5 µJ** | 0.588% of sample cost |
| Arduino Nano RP2040 Connect | 133 MHz | None (Standard 32-bit ALU emulation) | 4.516 / 6.773 / 10.16 ms | 132.0 mW | 298.012 µJ | **894.04 µJ** | 6.371% of sample cost |
| Arduino Uno R4 Minima (Renesas RA4M1) | 48 MHz | Arm CMSIS-NN (vectorized DSP instructions) | 1.564 / 3.128 / 6.256 ms | 125.0 mW | 130.333 µJ | **391.0 µJ** | 2.786% of sample cost |
| SparkFun Edge (Ambiq Apollo3 Blue) | 48 MHz | Arm CMSIS-NN (vectorized DSP instructions) | 1.564 / 3.128 / 6.256 ms | 4.95 mW | 5.161 µJ | **15.48 µJ** | 0.11% of sample cost |
| Arduino Uno R3 (ATmega328P) | 16 MHz | None (8-bit ALU, 2-cycle hardware MUL) | 28.152 / 46.92 / 93.84 ms | 225.0 mW | 3519.0 µJ | **10557.0 µJ** | 75.228% of sample cost |

### Harvesting-budget fit

Module A's model (environment.energy_model.PhysicalEnergyProfile) gives an effective per-decision solar budget of **8 J** at peak sun (15 J idealised, before the 0.08 normalized cap), one decision per 300 s timestep. The per-decision figure below folds each device's deep-sleep current across the rest of the timestep.

| Device | Energy / Decision | Decision as % of solar budget | Duty-cycle step (decision + sleep) | Duty-cycle as % of budget |
| :--- | :---: | :---: | :---: | :---: |
| Espressif ESP32-WROOM-32 | 660.53 µJ | 0.00826% | 5.6105 mJ | 0.0701% |
| Bharat Pi Node (ESP32 Silicon Core) | 701.81 µJ | 0.00877% | 20.5017 mJ | 0.2563% |
| Raspberry Pi Pico (RP2040) | 447.02 µJ | 0.00559% | 386.5383 mJ | 4.8317% |
| Arduino Nano 33 BLE Sense (Nordic nRF52840) | 116.13 µJ | 0.00145% | 5.0661 mJ | 0.0633% |
| LOLIN D1 Mini ESP32 (ESP32-WROOM-32) | 660.53 µJ | 0.00826% | 10.5605 mJ | 0.1320% |
| Seeed Studio XIAO ESP32S3 | 206.58 µJ | 0.00258% | 14.0666 mJ | 0.1758% |
| ESP32-C3 SuperMini | 2012.87 µJ | 0.02516% | 6.9628 mJ | 0.0870% |
| Espressif ESP32-C6-DevKitC-1 | 2012.87 µJ | 0.02516% | 8.9428 mJ | 0.1118% |
| Raspberry Pi Pico 2 (RP2350) | 82.58 µJ | 0.00103% | 178.282 mJ | 2.2285% |
| Seeed Studio XIAO nRF52840 | 92.9 µJ | 0.00116% | 5.0429 mJ | 0.0630% |
| WeAct Black Pill (STM32F411CEU6) | 99.07 µJ | 0.00124% | 2.4751 mJ | 0.0309% |
| Blue Pill (STM32F103C8T6) | 990.91 µJ | 0.01239% | 2.9709 mJ | 0.0371% |
| PJRC Teensy 4.0 (NXP i.MX RT1062) | 82.5 µJ | 0.00103% | 99.0824 mJ | 1.2385% |
| Arduino Nano RP2040 Connect | 894.04 µJ | 0.01118% | 792.8762 mJ | 9.9110% |
| Arduino Uno R4 Minima (Renesas RA4M1) | 391.0 µJ | 0.00489% | 45.3905 mJ | 0.5674% |
| SparkFun Edge (Ambiq Apollo3 Blue) | 15.48 µJ | 0.00019% | 1.0055 mJ | 0.0126% |
| Arduino Uno R3 (ATmega328P) | 10557.0 µJ | 0.13196% | 10.707 mJ | 0.1338% |

> **Is energy fit a real discriminator here? No.** Every candidate uses under 0.13196% of the per-decision harvesting budget, and even the full duty-cycle step (decision plus a whole timestep of deep sleep) stays a small fraction of it. Energy fit is not a feasibility risk for any listed device; it only separates them on efficiency margin. The Phase 7 ranking is carried by memory, latency, and cost + toolchain.

### Energy Return on Investment (ROI)
- A full IoT sample action (sensing + MCU active + RF transmission) consumes **~14,030 µJ (14.03 mJ)**.
- The specification model projects **15.48 µJ to 10557.00 µJ** per three-replica decision.
- These are projections, not measured energy. A target build and board-level power trace are required before claiming net-positive edge deployment.

---

## 5. Host ONNX Quantization Check

One Extended QMIX replica (`results/upgrade_models/extended/coordinated/qmix_seed101.onnx`) was quantized on the host with Static PTQ (KL Divergence / Entropy). Serialized size changed from 116.92 KB to 52.06 KB (2.25x), with 99.70% action agreement over 2,000 inputs arranged as 100 recurrent sequences of 20 steps (mean |ΔQ| = 0.0075, max |ΔQ| = 0.1310; mean hidden-state error = 0.0071, max = 0.0859). This is numerical host evidence for one replica, not a converted microcontroller binary, whole-ensemble validation, or measured device performance.

---

## 6. Interface Deviation from the Master-Prompt Contract

The master prompt's shared interface contract described a 3-input / 2-output feed-forward policy. The delivered model does not match that shape; `shared_config.py` is the source of truth and every estimate above is built against the real graph:

- **Observation is 5-dimensional**, not 3.
- **The policy is recurrent (GRU)**: each call also takes and returns a 64-dim hidden state alongside the 2 Q-values.
- **Deployment votes a 3-replica ensemble per agent decision** (unanimous-vote SAMPLE aggregation), so one "inference" in Phases 5–6 is 3 forward passes of the single-replica graph.

Deployment cost of the deviation: 76,422 parameters (25,474 per replica x 3), 75,072 MACs per agent decision, plus a 3,072-byte fp32 recurrent-state buffer carried between timesteps. Synthetic calibration and concordance inputs in Phase 3 use the 5-dim observation with a zeroed initial hidden state.
