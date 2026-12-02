# Pass 5 outcome: final evaluation not run

[PREREGISTRATION_PASS5.json](PREREGISTRATION_PASS5.json) asked whether random thinning (keep each QMIX SAMPLE with probability p) lets the frozen pass-4 QMIX policies beat the pass-4 tuned threshold at N = 16, 32 and 64.

The preregistered selection on validation seeds 201-210 ([pass5_thinning_selection.json](pass5_thinning_selection.json)) chose **p = 1.0 at N = 16, 32 and 64**: every lower p reduced validation reward (at N = 64: -4985 at p = 1.0, -5008 at 0.5, down to -5563 at 0.03125). With p = 1, `qmix_thinned` is identical to plain `qmix`, so the preregistered comparisons would only replicate pass 4, and the `qmix_thinned` vs `qmix` comparison would have all-zero differences (undefined t-test).

The preregistered final evaluation was therefore **not run**. Final seeds **77001-77030 remain unopened** and are available for a future pass.

Interpretation: random backoff on top of QMIX does not help; QMIX's learned policy already limits channel contention (pass 4, N = 64: 970 channel blocks per episode vs 3404 for the default threshold), and further random thinning only drops useful samples.
