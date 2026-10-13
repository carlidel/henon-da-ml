# Edge-position head against the survival read-out

Features `fma`, inputs clipped: True; 5-member ensembles; pair DA = mean of the angular DA over the 22 angles at 10^6 turns; conformal intervals (90 %) calibrated on the calibration split, at the line and at the pair level; 'margin' = accepted although below the threshold when the lower conformal bound is required to exceed it; IBS and C from the hazard head where there is one (temperature-scaled). Sorted by validation error.

| variant | read-out | val | test | ± members | ood | line MAE test | cov. line test | cov. pair test | cov. pair ood | own 5-95 % cov. test | Spearman test | acc. bad test (margin) | IBS test | C test | scan | cov. pair scan | acc. bad scan (margin) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| edge | edge-median | 0.0071 | 0.0090 | 0.0008 | 0.0113 | 0.0146 | 0.90 | 0.90 | 0.79 | 0.90 | 0.985 | 8/32 (1) | – | – | 0.0119 | 0.77 | 19/443 (7) |
| hybrid | runmin | 0.0072 | 0.0091 | 0.0004 | 0.0127 | 0.0144 | 0.90 | 0.86 | 0.78 | – | 0.986 | 8/32 (1) | 0.0483 | 0.937 | 0.0113 | 0.82 | 20/443 (7) |
| hybrid | edge-median | 0.0072 | 0.0085 | 0.0004 | 0.0122 | 0.0146 | 0.89 | 0.90 | 0.76 | 0.89 | 0.986 | 7/32 (1) | 0.0483 | 0.937 | 0.0119 | 0.74 | 23/443 (9) |
| product | runmin | 0.0072 | 0.0091 | 0.0004 | 0.0124 | 0.0145 | 0.89 | 0.89 | 0.80 | – | 0.986 | 8/32 (1) | 0.0505 | 0.935 | 0.0107 | 0.86 | 18/443 (5) |
| hybrid | edge-expect | 0.0076 | 0.0089 | 0.0006 | 0.0114 | 0.0154 | 0.90 | 0.89 | 0.78 | 0.89 | 0.986 | 6/32 (1) | 0.0483 | 0.937 | 0.0122 | 0.73 | 16/443 (8) |
| edge | edge-expect | 0.0077 | 0.0098 | 0.0007 | 0.0107 | 0.0158 | 0.90 | 0.86 | 0.80 | 0.90 | 0.986 | 7/32 (1) | – | – | 0.0125 | 0.75 | 14/443 (7) |
