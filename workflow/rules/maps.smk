# Stage 2: map features of every pair (cheap, one job).

rule map_features:
    input:
        pairs=f"{RES}/pairs.parquet",
    output:
        f"{RES}/map_features.parquet",
    log:
        f"{RES}/logs/map_features.log",
    shell:
        "{STAGE} map_features --config {CFG_FILE} --pairs {input.pairs} --out {output} > {log} 2>&1"
