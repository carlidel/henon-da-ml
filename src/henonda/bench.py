"""Stage 0 throughput benchmark and wall-time estimator.

``run_bench`` launches P concurrent worker processes (P in
``bench.processes``), each tracking N particles (N in ``bench.particles``) on
a representative modulated family-A line, for every mode:

* ``plain`` -- plain tracking, ``bench.turns`` turns;
* ``fli`` -- 4 ghosts, renormalisation every 10 turns (FLI, SALI, GALI);
* ``rem`` -- reversibility error (forward + backward);
* ``fma`` -- in-line Birkhoff tune monitor;
* ``all`` -- ``xt.chaos.compute_indicators`` as in stage 4.

Workers compile and warm up first; the timed section excludes compilation.
Aggregate throughput = sum(N * turns) / max(elapsed) in orbit-turns per
second. ``estimate`` turns the best throughput of each mode into wall time
per stage of a preset and recommends ``full`` or ``reduced`` against
``compute.max_days``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np


# ---------------------------------------------------------------- worker
def _bench_line(context, n_particles: int, window: int, cfg):
    import xtrack as xt

    from henonda.lattice import build_line, spectrum_from_config

    specs = [{"kind": "henon", "omega0_x": 2 * np.pi * 0.168, "omega0_y": 2 * np.pi * 0.201,
              "coeffs": [2.0, 0.0], "eps": 8.0},
             {"kind": "multipole", "knl": [0, 0, 0, 0, 0.05], "ksl": [0, 0, 0.1, 0.05]}]
    mon = xt.chaos.BirkhoffTuneMonitor(num_particles=n_particles, window=window, _context=context)
    return build_line(specs, spectrum_from_config(cfg), context=context,
                      loss_radius=cfg.grid.loss_radius, prepend=[mon])


def worker(config_path: str, mode: str, n_particles: int, turns: int) -> dict:
    import xtrack as xt

    from henonda.config import load_config
    from henonda.lattice import make_context

    cfg = load_config(config_path)
    ctx = make_context(cfg.context, cfg.compute.omp_threads)
    window = max(1, (turns - 1) // 2)
    line = _bench_line(ctx, n_particles, window, cfg)
    gen = np.random.default_rng(0)
    r = 0.3 * np.sqrt(gen.uniform(size=n_particles))
    a = gen.uniform(0, np.pi / 2, n_particles)

    def particles(n=n_particles):
        return xt.Particles(x=r[:n] * np.cos(a[:n]), y=r[:n] * np.sin(a[:n]), _context=ctx)

    def run(n_turns, n=n_particles):
        if mode == "plain":
            line.track(particles(n), num_turns=n_turns)
        elif mode == "fli":
            xt.chaos.compute_tangent_indicators(line, particles(n), num_turns=n_turns, n_ghosts=4,
                                                renorm_every=10)
        elif mode == "rem":
            xt.chaos.compute_rem(line, particles(n), rem_turns=[n_turns])
        elif mode == "fma":
            xt.chaos.compute_fma(line, particles(n), window=max(1, (n_turns - 1) // 2))
        elif mode == "all":
            xt.chaos.compute_indicators(line, particles(n), num_turns=n_turns,
                                        sample_turns=[n_turns], n_ghosts=4, renorm_every=10,
                                        rem_turns=[n_turns], fma_window=max(1, (n_turns - 1) // 2))
        else:
            raise ValueError(mode)
        if hasattr(ctx, "synchronize"):
            ctx.synchronize()

    run(turns, n=min(2, n_particles))  # compile and warm up on two particles
    t0 = time.perf_counter()
    run(turns)
    elapsed = time.perf_counter() - t0
    return {"mode": mode, "n_particles": n_particles, "turns": turns, "elapsed_s": elapsed,
            "orbit_turns_per_s": n_particles * turns / elapsed}


# ---------------------------------------------------------------- driver
def run_bench(cfg, config_path: str, out_path) -> dict:
    from henonda import io

    b = cfg.bench
    rows = []
    for mode in b.modes:
        turns = b.turns if mode == "plain" else b.indicator_turns
        for n in b.particles:
            for procs in b.processes:
                cmd = [sys.executable, "-m", "henonda.bench", "worker", config_path, mode, str(n),
                       str(turns)]
                ps = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True) for _ in range(procs)]
                outs = []
                for p in ps:
                    so, se = p.communicate()
                    if p.returncode != 0:
                        raise RuntimeError(f"bench worker failed: {se[-2000:]}")
                    outs.append(json.loads(so.strip().splitlines()[-1]))
                wall = max(o["elapsed_s"] for o in outs)
                rows.append({"mode": mode, "n_particles": n, "processes": procs, "turns": turns,
                             "max_elapsed_s": wall,
                             "orbit_turns_per_s": sum(o["n_particles"] * turns for o in outs) / wall})
    best = {}
    for mode in b.modes:
        cand = [r for r in rows if r["mode"] == mode]
        top = max(cand, key=lambda r: r["orbit_turns_per_s"])
        best[mode] = {"orbit_turns_per_s": top["orbit_turns_per_s"],
                      "processes": top["processes"], "n_particles": top["n_particles"]}
    out = {"context": cfg.context, "rows": rows, "best": best,
           "gpu_slots_recommended": best["plain"]["processes"]}
    io.write_json(out_path, out, cfg, kind="bench")
    return out


# ---------------------------------------------------------------- estimator
def orbit_turns(cfg) -> dict[str, dict]:
    """Orbit-turns per stage and the benchmark mode that prices it."""
    from henonda.design import build_pairs

    pairs = build_pairs(cfg)
    g, t = cfg.grid, cfg.tracking
    n_pairs = len(pairs)
    band = g.n_angles * (g.band_n_radii + g.deep_n_radii)
    f = cfg.bench.survival_fraction
    n_rep = (cfg.replicas.n_orbits if cfg.replicas.n_orbits is not None
             else max(1, round(cfg.replicas.fraction * band)))
    n_long, n_gold = int(pairs["long"].sum()), int(pairs["gold"].sum())
    return {
        "coarse": {"mode": "plain", "orbit_turns": n_pairs * g.n_angles * g.coarse_n_radii * t.coarse_turns},
        "features": {"mode": "all", "orbit_turns": n_pairs * band * t.feature_turns},
        "orbit_stats": {"mode": "plain", "orbit_turns": n_pairs * band * t.feature_turns},
        "labels": {"mode": "plain", "orbit_turns": n_pairs * band * t.label_turns * f},
        "replicas": {"mode": "plain",
                     "orbit_turns": n_pairs * n_rep * cfg.replicas.copies * t.label_turns},
        "long": {"mode": "plain",
                 "orbit_turns": n_long * band * f * (cfg.long.turns - t.label_turns)},
        "gold": {"mode": "plain",
                 "orbit_turns": n_gold * band * f * (cfg.gold.turns - cfg.long.turns)},
    }


def estimate(cfg, bench: dict) -> dict:
    stages = orbit_turns(cfg)
    rows, total_s = [], 0.0
    for name, st in stages.items():
        rate = bench["best"].get(st["mode"], bench["best"]["plain"])["orbit_turns_per_s"]
        sec = st["orbit_turns"] / rate
        total_s += sec
        rows.append({"stage": name, "mode": st["mode"], "orbit_turns": st["orbit_turns"],
                     "hours": sec / 3600})
    rows.append({"stage": "train + time head + evaluate (allowance)", "mode": "-",
                 "orbit_turns": 0, "hours": cfg.bench.train_hours})
    total_h = total_s / 3600 + cfg.bench.train_hours
    return {"preset": cfg.name, "rows": rows, "total_hours": total_h,
            "total_days": total_h / 24, "max_days": cfg.compute.max_days,
            "fits": total_h / 24 <= cfg.compute.max_days}


def recommend(full_est: dict, reduced_est: dict) -> str:
    if full_est["fits"]:
        return "full"
    if reduced_est["fits"]:
        return "reduced"
    return "neither fits max_days: reduce long/gold fractions further or extend the budget"


def format_estimate(est: dict) -> str:
    lines = [f"Preset {est['preset']}:", f"  {'stage':42s} {'mode':6s} {'orbit-turns':>12s} {'hours':>9s}"]
    for r in est["rows"]:
        lines.append(f"  {r['stage']:42s} {r['mode']:6s} {r['orbit_turns']:12.3g} {r['hours']:9.2f}")
    lines.append(f"  total {est['total_hours']:.1f} h = {est['total_days']:.2f} days "
                 f"(max_days {est['max_days']}) -> {'fits' if est['fits'] else 'does not fit'}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "worker":
        print(json.dumps(worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))))
    else:
        raise SystemExit("usage: python -m henonda.bench worker CONFIG MODE N TURNS")
