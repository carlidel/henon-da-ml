# henon-da-ml: standing instructions

- Activate the environment first: `source /opt/venv/bin/activate`.
- xtrack is checked out at /opt/xtrack (branch feature/chaos-indicators); run `git -C /opt/xtrack pull` at session start.
- The plan is docs/PLAN.md; xtrack.chaos usage is in docs/xtrack_chaos.md.
- Execute the plan's task list in order on branch pipeline-v1, one commit per task, push after each.
- Never commit data, checkpoints or model weights (data/, results/, runs/ are git-ignored).
- No GPU here: write GPU paths against xo.ContextCupy, run only on CPU, mark GPU tests @pytest.mark.gpu.
- Never type physics constants from memory: eps_k and Omega_k come only from configs/modulation_gst1998.yaml.
- If the xtrack API differs from the plan, or a choice is not covered by the plan, stop and ask.
- Keep commands under 10 minutes; run longer jobs in the background and poll them.
