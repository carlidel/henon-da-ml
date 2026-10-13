# Learning curve of the survival network

Study loss, features `fma`, inputs clipped: True, running-minimum read-out, 5 members per ensemble; subsets of the 280 training configurations (all 4 error seeds of a chosen configuration), fixed validation, calibration, test and OOD splits and the 2,500-point tune scan. Mean ± std over the random draws of the subset.

| configurations | pairs | draws | pair-DA MAE val | pair-DA MAE test | pair-DA MAE ood | angular-DA MAE test | test IBS | test concordance | Spearman test | accepted bad test | pair-DA MAE scan | scan accepted bad | member scatter (test) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 80 | 3 | 0.0154 ± 0.0036 | 0.0195 ± 0.0028 | 0.0192 ± 0.0050 | 0.0249 ± 0.0023 | 0.0735 ± 0.0067 | 0.883 ± 0.013 | 0.971 ± 0.005 | 9 ± 3 | 0.0425 ± 0.0394 | 29 ± 25 | 0.0020 |
| 40 | 160 | 3 | 0.0121 ± 0.0015 | 0.0121 ± 0.0009 | 0.0183 ± 0.0031 | 0.0181 ± 0.0005 | 0.0609 ± 0.0002 | 0.909 ± 0.001 | 0.979 ± 0.002 | 6 ± 2 | 0.0210 ± 0.0027 | 28 ± 11 | 0.0008 |
| 80 | 320 | 2 | 0.0101 ± 0.0003 | 0.0112 ± 0.0007 | 0.0154 ± 0.0004 | 0.0168 ± 0.0005 | 0.0544 ± 0.0016 | 0.924 ± 0.003 | 0.979 ± 0.007 | 8 ± 4 | 0.0151 ± 0.0003 | 30 ± 11 | 0.0005 |
| 140 | 560 | 2 | 0.0083 ± 0.0008 | 0.0099 ± 0.0007 | 0.0140 ± 0.0015 | 0.0156 ± 0.0007 | 0.0513 ± 0.0008 | 0.931 ± 0.004 | 0.981 ± 0.004 | 8 | 0.0129 ± 0.0021 | 26 ± 6 | 0.0004 |
| 200 | 800 | 1 | 0.0068 | 0.0094 | 0.0130 | 0.0152 | 0.0491 | 0.934 | 0.983 | 9 | 0.0122 | 21 | 0.0006 |
| 280 | 1120 | 1 | 0.0073 | 0.0091 | 0.0124 | 0.0145 | 0.0502 | 0.935 | 0.986 | 8 | 0.0105 | 18 | 0.0004 |

Log-log slope of the test pair-DA error against the number of configurations: -0.26; on the tune scan: -0.49.
