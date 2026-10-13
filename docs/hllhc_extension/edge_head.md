# The edge-position formulation as the DA head

Study requested by the owner on 14 October 2026 ("work on point 3 as long as
no data have to be generated"). Script `workflow/edge_head_study.py`; raw
outputs `~/.cache/henonda/edge-head/`; full table `edge_head_table.md`;
figure `figures/edge-head.pdf`. Data, features, splits and clipping are
those of the final report (FMA + orbit statistics, inputs clipped to the
training range, 5-member ensembles); the tune scan (2,500 points, never
trained on) is evaluated too. The DA is always the **angular mean** (pair
DA = mean of the angular DA over the 22 angles at 10^6 turns); per-line
(angular) errors are reported as well.

## What was compared

| Variant | Network output | Loss | DA read-outs |
| --- | --- | --- | --- |
| `product` (the report's model, reference) | K hazard logits per orbit | survival likelihood + 0.1 x DA error (product) | running minimum of the survival |
| `edge` | K edge scores per orbit: a categorical distribution over "j connected orbits survive", j = 0..R, per horizon | cross-entropy + 0.1 x DA error | median or expectation of the edge distribution |
| `hybrid` (new) | both: K hazard logits and K edge scores from one transformer | survival likelihood + cross-entropy + 0.1 x DA error of the edge expectation | running minimum (hazard head) or edge median / expectation (edge head) |

The `product` members are the report's; `edge` and `hybrid` were trained
here (5 members each, 5 minutes per ensemble on the laptop GPU). Intervals:
split-conformal 90 % intervals of the angular and of the pair DA calibrated
on the calibration split; for the edge distributions also their own 5-95 %
quantiles. "Margin" acceptance: a pair is accepted only if the lower conformal
bound of its pair DA exceeds the threshold.

## Results (pair DA error, mean over angles; ± = scatter between the 5 members)

| Variant / read-out | val | test | OOD | scan | cov. pair test / OOD / scan | own 5-95 % cov. test (width) | false accepts test (of 32 below), with margin | false accepts scan (of 443), with margin | IBS / C test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| product / runmin (reference) | 0.0072 | 0.0091 ± 0.0004 | 0.0124 | **0.0107** | 0.89 / 0.80 / **0.86** | – | 8 → **1** | 18 → **5** | 0.0505 / 0.935 |
| edge / median | **0.0071** | 0.0090 ± 0.0008 | 0.0113 | 0.0119 | 0.90 / 0.79 / 0.77 | 0.90 (0.055) | 8 → 1 | 19 → 7 | – |
| edge / expectation | 0.0077 | 0.0098 ± 0.0007 | **0.0107** | 0.0125 | 0.86 / 0.80 / 0.75 | 0.90 (0.055) | 7 → 1 | 14 → 7 | – |
| hybrid / runmin | 0.0072 | 0.0091 ± 0.0004 | 0.0127 | 0.0113 | 0.86 / 0.78 / 0.82 | – | 8 → 1 | 20 → 7 | **0.0483 / 0.937** |
| hybrid / edge median | 0.0072 | **0.0085 ± 0.0004** | 0.0122 | 0.0119 | 0.90 / 0.76 / 0.74 | 0.89 (0.052) | 7 → 1 | 23 → 9 | 0.0483 / 0.937 |
| hybrid / edge expectation | 0.0076 | 0.0089 ± 0.0006 | 0.0114 | 0.0122 | 0.89 / 0.78 / 0.73 | 0.89 (0.052) | 6 → 1 | 16 → 8 | 0.0483 / 0.937 |

Per-line (angular) DA error on the test split: 0.0144 to 0.0146 for every
median / running-minimum read-out, 0.0154 to 0.0158 for the expectations.
Per family (OOD): the edge read-outs are clearly better on the new-element
family (0.012 to 0.015 against 0.021) and equal elsewhere; on the scan they
are worse at every modulation amplitude, most at eps = 0 (0.0091 to 0.0107
against 0.0066).

## Reading

1. **In distribution the edge head is as good as or slightly better than
   the survival read-out.** The hybrid's edge median has the lowest test
   error, 0.0085 against 0.0091, a 7 % gain that is about 1.5 times the
   member scatter: real but small. Its own 5-95 % intervals are calibrated
   on test (0.89 to 0.90) and narrower than the conformal ones (0.052 to
   0.055 against 0.070 to 0.075 at the line level), which is a genuine
   advantage: the edge distribution carries a usable uncertainty without
   calibration.
2. **Out of the training distribution the edge head is less robust.** On
   the tune scan (machines without octupole, outside the training
   distribution in that respect) every edge read-out has a 10 to 17 %
   larger error than the running minimum and its conformal coverage falls
   to 0.73 to 0.77 against 0.86. The survival read-out degrades more
   gracefully there. On the OOD families the two are even (edge better on
   the new element, equal elsewhere).
3. **The edge task helps the survival head.** Trained with the edge
   cross-entropy as an auxiliary loss, the hazard head of the hybrid has a
   better Brier score (0.0483 against 0.0505, −4 %) and concordance (0.937
   against 0.935) than the report's network, at no inference cost. The
   auxiliary task is worth keeping even where the DA is then read from the
   hazard head.
4. **No formulation changes the false-accept problem; the margin does.**
   Without a margin 6 to 8 of the 32 test pairs below the threshold are
   accepted by every variant; requiring the lower conformal bound to exceed
   the threshold brings this to 1 for all of them, and from 14-23 to 5-9 on
   the scan, at the price of rejecting 7 to 10 % of the good test pairs and
   2 % of the good scan points. This is the acceptance rule to adopt (it
   acts on the angular-mean DA, as the owner asked).
5. **Recommendation.** Keep the survival network with the running-minimum
   read-out as the default DA head (most robust on the scan, best
   coverage), train it with the edge head as an auxiliary task (the hybrid),
   report the edge median as a second read-out with its own intervals, and
   take acceptance decisions with the conformal margin. Do not adopt the
   edge head alone: it drops the per-orbit survival that E1, E2 and the
   calibration need and is the less robust of the two out of distribution.

## What this means for the HL-LHC

Only the structure transfers: the HL-LHC model should have both heads (the
code change is a second output block, as in `workflow/edge_head_study.py`),
both read-outs should be reported on the OOD families, and the acceptance
rule should be the conformal margin on the angular-mean DA. Which head is
more robust on a real lattice is exactly what the new-optics and
new-filling-scheme families will show; the Hénon result (survival read-out
more robust, edge head marginally better in distribution) is a prior, not a
prediction.
