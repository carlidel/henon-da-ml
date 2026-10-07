# henon-da-ml

Survival-model study of long-term stability on the modulated 4D Hénon map:
short-orbit chaos indicators and one-turn-map features predict stability times,
and a Nekhoroshev-form time head extrapolates dynamic aperture to 10^8–10^9 turns.

The full plan is in `docs/PLAN.md`. The pipeline is built in a Claude cloud
session and run at scale on a GPU machine, starting with Stage 0.

## Before the first cloud session

1. Export the "Hénon exploration plan" tab of the review as Markdown to `docs/PLAN.md`,
   and the "xtrack chaos indicators" tab to `docs/xtrack_chaos.md`.
2. Fill `configs/modulation_gst1998.yaml` from Table 1 of Giovannozzi, Scandale and
   Todesco, PRE 57, 3432 (1998).
3. Commit everything on `main` and push.

`cloud/setup.sh` and `cloud/kickoff_prompt.txt` are pasted into claude.ai/code;
the session does not run them from the repository.
