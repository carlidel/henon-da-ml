"""Merge the pairs finished by a mirror run (``workflow/mirror_run.py``) into
the primary results, so that the primary run does not compute them again.

    python workflow/mirror_merge.py --config configs/reduced.yaml --dry-run
    python workflow/mirror_merge.py --config configs/reduced.yaml

Procedure (the primary run only looks at existing files when it starts):

1. Stop the primary run (Ctrl-C in its tmux window) and let the folder
   synchronisation settle. The mirror run may keep going.
2. Run this script on either computer.
3. Let the synchronisation settle again, then restart the primary run with
   the same ``henonda run`` command. Check first with ``--dry-run`` that the
   merged pairs are not scheduled.

What is merged: every pair whose final files are all present and valid in
``results-mirrored/<preset>/`` and not all present in ``results/<preset>/``.
All files of such a pair (coarse, orbits, labels, replicas, long, gold, with
their logs and progress records) are copied from the mirror, replacing what the
primary run had for that pair: the long run of a pair continues the particles
of its own labels run, so a pair must come from one side only. Pairs the
primary run has finished are left alone. Modification times are kept, so
Snakemake sees the copies as up to date. Nothing is deleted; a checkpoint the
primary run left for a merged pair stays under ``ckpt/`` and is reported.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MIRROR = REPO / "results-mirrored"
STAGES = {"coarse": "npz", "orbits": "parquet", "labels": "npz", "replicas": "npz", "long": "npz",
          "gold": "npz"}


def pair_stages(is_long: bool, is_gold: bool) -> list[str]:
    return ["coarse", "orbits", "labels", "replicas"] + ["long"] * bool(is_long) + ["gold"] * bool(is_gold)


def primary_snakemake_running() -> bool:
    out = subprocess.run(["pgrep", "-af", "bin/snakemake"], capture_output=True, text=True).stdout
    return any("mirror-work" not in line for line in out.splitlines())


def copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".merge-tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="preset YAML, e.g. configs/reduced.yaml")
    ap.add_argument("--dry-run", action="store_true", help="list what would be merged")
    ap.add_argument("--mirror-root", default=str(MIRROR),
                    help="folder holding <preset>/ of the mirror run (default: results-mirrored); "
                         "use a copy made with rsync when the folder synchronisation lags")
    args = ap.parse_args()

    from henonda.config import load_config
    from henonda.design import build_pairs
    from henonda.io import validate

    cfg = load_config(Path(args.config).resolve())
    primary = REPO / cfg.results_dir
    mirror = Path(args.mirror_root).resolve() / cfg.name
    if not args.dry_run and primary_snakemake_running():
        print("a primary Snakemake is running on this computer: stop it before merging")
        return 1

    pairs = build_pairs(cfg)
    merged, replaced, invalid, stale = [], 0, [], []
    for pair, is_long, is_gold in zip(pairs.pair_id, pairs["long"], pairs["gold"]):
        stages = pair_stages(is_long, is_gold)
        files = {s: f"{s}/{pair}.{STAGES[s]}" for s in stages}
        if not all((mirror / f).exists() for f in files.values()):
            continue
        if all((primary / f).exists() for f in files.values()):
            continue
        try:
            for stage, f in files.items():
                validate(mirror / f, stage)
        except Exception as exc:
            invalid.append(f"{pair}: {exc}")
            continue
        replaced += sum((primary / f).exists() for f in files.values())
        stale += [f"ckpt/{s}/{pair}" for s in stages if (primary / "ckpt" / s / pair).exists()]
        merged.append(pair + ("(gold)" if is_gold else "(long)" if is_long else ""))
        if args.dry_run:
            continue
        for stage, f in files.items():
            copy_atomic(mirror / f, primary / f)
            for extra in (f"logs/{stage}/{pair}.log", f"progress/{stage}/{pair}.json"):
                if (mirror / extra).exists():
                    copy_atomic(mirror / extra, primary / extra)

    verb = "would merge" if args.dry_run else "merged"
    n_long = sum(p.endswith(")") for p in merged)
    print(f"{verb} {len(merged)} pairs ({n_long} with long or gold labels) from {mirror} into {primary}; "
          f"{replaced} files of the primary run {'would be ' if args.dry_run else ''}replaced")
    if merged:
        print("pairs: " + " ".join(merged[:40]) + (" ..." if len(merged) > 40 else ""))
    if stale:
        print(f"checkpoints of the primary run left in place for merged pairs ({len(stale)}): "
              + " ".join(stale[:20]) + (" ..." if len(stale) > 20 else ""))
    if invalid:
        print(f"{len(invalid)} pairs skipped because a mirror file is not valid:")
        print("\n".join("  " + s for s in invalid[:20]))
    return 1 if invalid else 0


if __name__ == "__main__":
    sys.exit(main())
