# Quantization Approach Comparison (Host + Simulation, Not Device Validation)

**Replica:** `results/upgrade_models/extended/coordinated/qmix_seed101.onnx` · **fp32 size:** 116.92 KB

**Fidelity protocol:** 50×10 recurrent calibration steps; 100×20 recurrent test steps with each model carrying its own hidden state.

**Environment protocol:** one replica, coordinated regime, `volatile` scenario, validation seeds 201–210 (10 paired episodes). Float reference: reward 155.89, recall 0.605, energy 12.12, AoI 5.33.

| Variant | Size | Ratio | Concordance (20-step) | Concordance (288-step) | Q MAE | Q max | Hidden MAE | Hidden max | Env reward | Δ vs float | Seeds identical | Quantize time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static PTQ · KL/Entropy · per-tensor (shipped)<br>`static_ptq_entropy_per_tensor` | 52.06 KB | 2.25× | **99.7%** | 99.5% | 0.0075 | 0.1310 | 0.0071 | 0.0859 | 122.90 | -33.00 | 0/10 | 0.07 s |
| Static PTQ · MinMax<br>`static_ptq_minmax` | 52.06 KB | 2.25× | **99.7%** | 99.5% | 0.0075 | 0.1310 | 0.0071 | 0.0859 | 122.90 | -33.00 | 0/10 | 0.09 s |
| Static PTQ · Percentile 99.99<br>`static_ptq_percentile` | 52.06 KB | 2.25× | **99.7%** | 99.65% | 0.0072 | 0.1310 | 0.0070 | 0.1233 | 123.92 | -31.97 | 0/10 | 0.06 s |
| Static PTQ · KL/Entropy · per-channel weights<br>`static_ptq_entropy_per_channel` | 57.89 KB | 2.02× | **99.5%** | 99.26% | 0.0073 | 0.1310 | 0.0066 | 0.0675 | 121.01 | -34.88 | 0/10 | 0.08 s |
| Static PTQ · KL/Entropy · int8 (symmetric) activations<br>`static_ptq_entropy_symmetric_act` | 52.16 KB | 2.24× | **99.7%** | 99.5% | 0.0075 | 0.1310 | 0.0071 | 0.0859 | 122.90 | -33.00 | 0/10 | 0.07 s |
| Static PTQ · KL/Entropy · calibrated on real environment trajectories<br>`static_ptq_entropy_env_calibrated` | 52.06 KB | 2.25× | **99.45%** | 99.65% | 0.0087 | 0.0454 | 0.0079 | 0.1653 | 155.12 | -0.78 | 0/10 | 0.52 s |
| Dynamic quantization · int8 weights, runtime activation ranges<br>`dynamic` | 41.34 KB | 2.83× | **99.95%** | 99.9% | 0.0039 | 0.0170 | 0.0034 | 0.0201 | 155.19 | -0.71 | 3/10 | 0.01 s |
| FP16 weight storage · fp32 compute<br>`fp16` | 67.21 KB | 1.74× | **100.0%** | 100.0% | 0.0001 | 0.0003 | 0.0000 | 0.0002 | 155.89 | +0.00 | 10/10 | 0.0 s |
| QAT (distillation fine-tune) → Static PTQ · KL/Entropy<br>`qat_distillation` | 40.98 KB | 2.85× | **99.5%** | 99.6% | 0.0080 | 0.1310 | 0.0065 | 0.0677 | 123.02 | -32.88 | 0/10 | 7.01 s |
| QAT distilled on real trajectories → Static PTQ · KL/Entropy · env-calibrated<br>`qat_distillation_env` | 40.98 KB | 2.85× | **99.35%** | 99.06% | 0.0169 | 0.0568 | 0.0081 | 0.1899 | 153.52 | -2.38 | 0/10 | 93.27 s |

QAT fine-tune (`qat_distillation`, synthetic data): 300 steps × 32 sequences × 20 timesteps, lr 0.0001; distillation loss 0.005987 → 0.000089.

QAT fine-tune (`qat_distillation_env`, environment data): 300 steps × 20 sequences × 288 timesteps, lr 0.0001; distillation loss 0.001194 → 0.000940.

## Key findings

1. **The shipped method (`static_ptq_entropy_per_tensor`) scores 99.7% action concordance on the synthetic fidelity test yet loses 33.00 reward per episode (-21.2%) in the environment**, on 10/10 seeds. The synthetic test is calibrated and evaluated on the same sampler, so it cannot see this.
2. **Calibration method is not the lever.** Every synthetic-calibrated static variant (MinMax, Percentile, per-channel, symmetric activations) lands between -34.88 and -31.97; the choice of KL vs MinMax vs Percentile changes nothing material.
3. **Calibration data is the lever.** The same static PTQ calibrated on real environment trajectories instead of the synthetic sampler moves from -33.00 to -0.78, with the same file size. The synthetic sampler does not cover the deployed activation ranges, and fixed static ranges then clip.
4. **Dynamic quantization sidesteps the problem** (-0.71, 41.34 KB, 2.83×) because activation ranges are computed per inference; the cost is that MatMulInteger + DynamicQuantizeLinear must be supported by the target runtime.
5. **PTQ vs QAT: on this model QAT does not earn its cost.** QAT distilled on synthetic data inherits the synthetic-calibration failure (-32.88); QAT distilled on real trajectories reaches -2.38, which does not beat plain env-calibrated PTQ (-0.78) at 93 s versus 0.5 s. On a 25k-parameter model the fine-tune has little to recover once calibration matches deployment; the distillation loss on real trajectories fell only 0.00119 → 0.00094 in 300 steps.
6. **Closest to float among int8 options: `dynamic`** (-0.71). FP16 weight storage is exact (67.21 KB, 1.74×) and is the fallback if the target runtime lacks int8 kernels.
7. **Actionable for the shipped pipeline:** `quantize_model.py`'s 99.70% concordance should not be read as deployment fidelity. Either calibrate on recorded environment trajectories or use dynamic quantization, and evaluate the quantized policy in the environment, not only against the synthetic sampler. This comparison leaves the shipped artifacts untouched.

## Reading the table

- **qat:** QAT row is quantization-aware fine-tuning by distillation from the frozen float policy (straight-through fake quantization, MSE on Q-values and hidden state over recurrent trajectories), then the baseline static PTQ. It is not QAT inside the RL training loop; that would require re-running training under the full protocol.
- **calibration:** Static rows calibrate on the synthetic recurrent sampler used by quantize_model.py unless marked 'calibrated on real environment trajectories', which records the exact (obs, hidden) pairs the float policy received over full episodes on seeds [9001, 9002, 9003, 9004, 9005] (outside every protocol partition).
- **identical_rows:** KL/Entropy and MinMax produce identical quantization parameters on this model (KL selects the full range), and symmetric int8 activations use the same scale with zero-points shifted by 128, so those rows coincide exactly.
- **fp16:** FP16 row stores weights in half precision and casts to fp32 at load; compute is unchanged.
- **environment:** Environment rows are a single replica, not the deployed three-replica unanimous ensemble, and validation seeds are reusable selection seeds, not a locked final split.

> One Extended QMIX replica (seed 101). Fidelity is host ONNX Runtime; environment rows are the simulation on reusable validation seeds. No microcontroller conversion, operator-support proof, board timing, or power measurement.
