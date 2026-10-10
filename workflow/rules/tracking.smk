# Stages 3-8: coarse scan, indicators, labels, replicas, long and gold labels.
# Every pair is an independent job; tracking jobs checkpoint and resume.

rule coarse:
    input:
        pairs=f"{RES}/pairs.parquet",
    output:
        f"{RES}/coarse/{{pair}}.npz",
    log:
        f"{RES}/logs/coarse/{{pair}}.log",
    resources:
        **GPU,
    shell:
        "{STAGE} coarse --config {CFG_FILE} --pairs {input.pairs} --pair {wildcards.pair} "
        "--out {output} > {log} 2>&1"


rule orbits:
    input:
        pairs=f"{RES}/pairs.parquet",
        coarse=f"{RES}/coarse/{{pair}}.npz",
    output:
        f"{RES}/orbits/{{pair}}.parquet",
    log:
        f"{RES}/logs/orbits/{{pair}}.log",
    resources:
        **GPU,
    shell:
        "{STAGE} orbits --config {CFG_FILE} --pairs {input.pairs} --pair {wildcards.pair} "
        "--coarse {input.coarse} --out {output} > {log} 2>&1"


rule labels:
    input:
        pairs=f"{RES}/pairs.parquet",
        coarse=f"{RES}/coarse/{{pair}}.npz",
    output:
        f"{RES}/labels/{{pair}}.npz",
    log:
        f"{RES}/logs/labels/{{pair}}.log",
    resources:
        **GPU,
    shell:
        "{STAGE} labels --config {CFG_FILE} --pairs {input.pairs} --pair {wildcards.pair} "
        "--coarse {input.coarse} --out {output} > {log} 2>&1"


rule replicas:
    input:
        pairs=f"{RES}/pairs.parquet",
        coarse=f"{RES}/coarse/{{pair}}.npz",
        labels=f"{RES}/labels/{{pair}}.npz",
    output:
        f"{RES}/replicas/{{pair}}.npz",
    log:
        f"{RES}/logs/replicas/{{pair}}.log",
    resources:
        **GPU,
    shell:
        "{STAGE} replicas --config {CFG_FILE} --pairs {input.pairs} --pair {wildcards.pair} "
        "--coarse {input.coarse} --labels {input.labels} --out {output} > {log} 2>&1"


rule long:
    input:
        pairs=f"{RES}/pairs.parquet",
        labels=f"{RES}/labels/{{pair}}.npz",
    output:
        f"{RES}/long/{{pair}}.npz",
    log:
        f"{RES}/logs/long/{{pair}}.log",
    resources:
        **GPU,
    shell:
        "{STAGE} long --config {CFG_FILE} --pairs {input.pairs} --pair {wildcards.pair} "
        "--labels {input.labels} --prev {input.labels} --out {output} > {log} 2>&1"


rule gold:
    input:
        pairs=f"{RES}/pairs.parquet",
        labels=f"{RES}/labels/{{pair}}.npz",
        long=f"{RES}/long/{{pair}}.npz",
    output:
        f"{RES}/gold/{{pair}}.npz",
    log:
        f"{RES}/logs/gold/{{pair}}.log",
    resources:
        **GPU,
    shell:
        "{STAGE} gold --config {CFG_FILE} --pairs {input.pairs} --pair {wildcards.pair} "
        "--labels {input.labels} --prev {input.long} --out {output} > {log} 2>&1"


GENERATED = dict(
    pairs=[f"{RES}/pairs.parquet"],
    modulation=[f"{RES}/modulation.json"],
    map_features=[f"{RES}/map_features.parquet"],
    coarse=expand(f"{RES}/coarse/{{pair}}.npz", pair=PAIRS),
    orbits=expand(f"{RES}/orbits/{{pair}}.parquet", pair=PAIRS),
    labels=expand(f"{RES}/labels/{{pair}}.npz", pair=PAIRS),
    replicas=expand(f"{RES}/replicas/{{pair}}.npz", pair=PAIRS),
    long=expand(f"{RES}/long/{{pair}}.npz", pair=LONG),
    gold=expand(f"{RES}/gold/{{pair}}.npz", pair=GOLD),
)


if ARCHIVED:  # the generated data are in the HDF5 archive: nothing to generate or validate

    rule generate:
        input:
            ARCHIVE,

else:

    rule generation_summary:
        input:
            **GENERATED,
        output:
            f"{RES}/generation_summary.json",
        log:
            f"{RES}/logs/generation_summary.log",
        run:
            from henonda.io import validate, write_json

            counts = {}
            for kind, paths in GENERATED.items():
                for p in paths:
                    validate(p, kind)
                counts[kind] = len(paths)
            write_json(output[0], {"validated": counts, "config_hash": HASH}, CFG,
                       kind="generation_summary")


    rule generate:
        input:
            f"{RES}/generation_summary.json",
            # every per-pair file is requested directly, so deleting one regenerates
            # it (and only its downstream jobs) even when the summary is up to date
            *[p for paths in GENERATED.values() for p in paths],
