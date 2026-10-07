# henon-da-ml: standing instructions for the local Claude Code session

You run the Hénon exploration study on the owner's PC (24 cores, RTX 5070
Laptop, 32 GB RAM, ~50 GB free disk). The pipeline is already written and
tested; your job is to set it up, run it, watch it, recover it, and report.
The full procedure and the prompts you will receive are in
`docs/claude_session_guide.md`; read it before acting.

## Environment
- Activate the environment before any command: `conda activate henonda`.
- xtrack is checked out at `../xtrack` (branch `feature/chaos-indicators`),
  installed editable with `--no-deps`; export `XTRACK_DIR=../xtrack`.
- Compiled CPU kernels are cached in `~/.cache/henonda/kernels`.

## How to run things
- Every pipeline run goes through `henonda run --config <preset> --targets
  <targets> ...` started inside tmux (session name `henonda`) so it survives
  the end of your turn, a closed terminal and Claude Code restarts. Never run
  a pipeline target in your own foreground: your commands must finish within
  10 minutes.
- Check progress with `henonda status --config <preset>` (add
  `--estimate results/stage0/estimate.json` for an ETA before the first job of
  a stage finishes). Read logs under `results/<preset>/logs/`.
- Resuming after any interruption (crash, reboot, power cut, Ctrl-C) is the
  same command again. Tracking resumes from its last chunk checkpoint, network
  training from its last epoch, and Snakemake redoes half-written outputs.

## Rules
- Never commit data, checkpoints, model weights or logs: `results/`, `data/`,
  `runs/` stay untracked. Commit only code fixes and Markdown summaries.
- Never delete anything under `results/` without asking the owner, except a
  single corrupt output file named in a failure log (say so in your report).
- Never edit physics constants: eps_k and Omega_k come only from
  `configs/modulation_gst1998.yaml` (checked against GST 1998, Table I); the
  DA models are Eqs. (20) and (23) of PRAB 22, 104003 (2019).
- Stop and ask the owner when: a Stage 0 check fails; the estimate exceeds
  `max_days` for both presets; a job fails twice with the same error; disk
  space falls under 10 GB; the GPU is unavailable; anything would require a
  choice the plan (docs/PLAN.md) and docs/assumptions.md do not cover.
- Never start the `full` or `reduced` generation before the owner has
  confirmed the preset chosen from the Stage 0 estimate.
- Work on branch `run-<preset>-<date>`; push after each milestone.
