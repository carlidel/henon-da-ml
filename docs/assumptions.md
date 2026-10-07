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
