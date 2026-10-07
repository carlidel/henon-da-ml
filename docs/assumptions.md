# Assumptions and decisions taken in the session

Choices that `docs/PLAN.md` leaves open, recorded as they were made. Each entry
names the task that introduced it. The pull request lists them all.

## Owner decisions taken after the task-0 gate (7 October 2026)

- **Modulation spectrum.** `configs/modulation_gst1998.yaml` was filled by the
  session on the owner's instruction with the seven-line spectrum used in the
  later modulated-Hénon literature (Ω_k = h_k 2π/868.12, h = 1, 2, 3, 6, 7, 10, 12;
  10^4 ε_k = 1.000, 0.218, 0.708, 0.254, 0.100, 0.078, 0.218). Only Ω_1 and ε_1
  were confirmed by a source the session could reach; the rest are recalled and
  must be checked against GST 1998 Table 1 before production. ε is explored in
  [0, 64] as in the plan (0 with probability 0.2, else 2^u, u ∈ [0, 6]).
- **Beam-beam element.** No xfields element is backtrackable, so the
  "new element" out-of-distribution family uses a surrogate long-range
  beam-beam kick: the multipole expansion of the field of a round beam at
  separation d, truncated, as one backtrackable `xt.Multipole`. Head-on effects
  are ignored.

## Task 0

- `xsuite` (prebuilt kernels) is not installed; all trackers are built with
  `use_prebuilt_kernels=False`.

## Task 3 (design)

- **Out-of-distribution sizes.** Each OOD family is 13 configurations × 4 seeds
  = 52 pairs (plan: "about 50"), so the full preset has 1,808 pairs instead of
  1,800; per-configuration metrics (worst-seed DA) work on every family.
  Smoke: 1 configuration × 2 seeds per family.
- **Strong modulation.** ε = 2^u with u uniform in [6, 7] (log-uniform in
  [64, 128], like the training ε).
- **Fresh seeds.** Configurations drawn at random from the training split;
  their new realizations use seed indices 4–7 (smoke 2–3).
- **Splits.** Configurations are shuffled within each family and interleaved
  A, B, A, B, … before cutting 70/10/10/10 by largest remainder, with at least
  one configuration per split (needed by the smoke preset, which has only 4
  A/B configurations).
- **Long and gold selection.** Long labels go to A/B pairs ranked test, cal,
  val, train (random within a split), so held-out pairs get them first
  (full: all 160 test pairs, all 160 cal pairs and 80 val pairs), plus
  `fraction_ood` of each OOD family. Gold pairs are long A/B test pairs (or all
  long A/B pairs if fewer than `gold.n_pairs`), sorted by ε, cut into
  `n_pairs` equal groups, one pair drawn per group.
- **Random streams.** Knobs from (global seed, family code × 10^6 + index);
  error multipoles from (global seed, configuration code, seed index); per-pair
  randomness from (global seed, pair index).
