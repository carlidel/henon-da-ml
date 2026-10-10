Figures of this iteration (PDF or PNG). The template looks for these names;
a missing figure renders as a placeholder box describing what it must show.

| File | Content |
| --- | --- |
| `stability-maps` | loss turn over the (x, y) grid for representative pairs at eps = 0, 16, 64 |
| `edge-vs-eps` | coarse edge and tracked DA at the label horizon against eps and family |
| `da-curves` | tracked DA(N) of the long and gold pairs |
| `indicator-separation` | indicator distributions of orbits lost before/after the label horizon, with AUC |
| `feature-importance` | LightGBM importance and survival-network permutation importance |
| `reliability` | reliability diagrams before and after temperature scaling |
| `da-parity` | predicted vs tracked angular DA at the label horizon |
| `timehead-curves` | time-head posteriors vs tracked long/gold DA (Models 2 and 4) |
| `rho-kappa` | posterior medians of rho* and kappa against eps |
| `da-tune-maps` | worst-seed pair DA of the held-out configurations over the tune plane: tracked to the feature horizon, tracked to the label horizon, predicted at the label horizon |
| `da-tune-scan` | regular tune scan, four modulation amplitudes: pair DA tracked for 10^4 turns, tracked for 10^6 turns, predicted for 10^6 turns |
| `da-tune-scan-error` | tune scan: absolute difference from the DA tracked for 10^6 turns (10^4-turn tracking, prediction) and prediction against the DA target |
| `da-tune-scan-parity` | tune scan: 10^4-turn and predicted DA against the DA tracked for 10^6 turns |
| `da-tune-scan-relerr` | tune scan: absolute relative error of the 10^4-turn and predicted DA against the DA tracked for 10^6 turns, scatter and distributions |
| `da-tune-scan-relerr-map` | tune scan: maps of the absolute relative error of the 10^4-turn and predicted DA against the DA tracked for 10^6 turns |
| `da-tune-scan-relerr-signed` | tune scan: the relative-error maps with their sign (the only signed error figure) |
| `ablation-cost` | indicator subsets: error of the predicted pair DA against tracking cost, with plain tracking of the same cost |
| `ablation-ranking` | indicator subsets, cheapest first: prediction and equal-cost tracking on test pairs and tune scan, bad points accepted |
| `ablation-scan-eps` | indicator subsets on the tune scan, per modulation amplitude |
| `readout-compare` | training variants and read-outs of the DA: error on validation, test and tune scan, with the scatter between ensemble members |
