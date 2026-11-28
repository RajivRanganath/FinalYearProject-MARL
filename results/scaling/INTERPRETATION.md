## Reading the result (written after the one-time final evaluation)

- **No preregistered crossover yet.** No learned method meets the decision rule at any N.
- **But the QMIX gap closes with scale:** QMIX minus threshold goes from -40.2 (N=4) to -4.0 (N=8) to **+6.5 (N=16, 95% CI [-0.1, 13.1], p_holm = 0.16; ahead on 18/30 seeds)**. At N=16 QMIX also spends 7% less energy per node, causes 39% fewer channel blocks and 27% less redundant sampling than the threshold, at slightly lower recall (0.220 vs 0.229). This is the first configuration in the project where a learned policy has a positive point estimate against the threshold.
- **MAPPO is new evidence at N=4:** it ties the threshold (+0.8, CI [-1.1, 2.7]), something no QMIX variant in the JESA study achieved, at the same 180k-step budget where QMIX trails by 40.
- **MAPPO fails at N=16** under the matched budget (-410.9): it learns to mostly sleep (mean AoI 89). This was declared in advance as a risk of the fixed 180k budget for on-policy methods.
- **Zero-shot transfer works for MAPPO:** the N=4-trained MAPPO, deployed unchanged at N=16, matches the threshold (-720.6 vs -718.8) and outperforms MAPPO trained at N=16. N=4-trained QMIX transfers worse (-819.7).
- **The slotted (TDMA) threshold is not a competitive baseline** here: removing contention costs more in missed events than it saves. Every learned method except MAPPO at N=16 beats it.
- **The channel ceiling dominates absolute numbers:** with two packets per step recall falls for every policy as N grows, so the scientific quantity is the gap between policies, not the raw reward.

**Next experiment this motivates (not yet run):** N=32 (the gap trend predicts a crossover there), a longer budget for MAPPO at N=16, and the capacity = N/2 cells, VDN, IQL and IPPO. Each needs a fresh final split; 72001-72030 is now consumed.
