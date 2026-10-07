# Stage 1: design and the modulation rounding log.

rule design:
    output:
        f"{RES}/pairs.parquet",
    log:
        f"{RES}/logs/design.log",
    shell:
        "{STAGE} design --config {CFG_FILE} --out {output} > {log} 2>&1"


rule modulation:
    output:
        f"{RES}/modulation.json",
    log:
        f"{RES}/logs/modulation.log",
    shell:
        "{STAGE} modulation --config {CFG_FILE} --out {output} > {log} 2>&1"
