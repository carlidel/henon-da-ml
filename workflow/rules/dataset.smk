# Dataset assembly: targets table and train-only transforms.

rule dataset:
    input:
        pairs=f"{RES}/pairs.parquet",
        map_features=f"{RES}/map_features.parquet",
        orbits=expand(f"{RES}/orbits/{{pair}}.parquet", pair=PAIRS),
        labels=expand(f"{RES}/labels/{{pair}}.npz", pair=PAIRS),
    output:
        targets=f"{RES}/dataset/targets.parquet",
        transforms=f"{RES}/dataset/transforms.json",
    log:
        f"{RES}/logs/dataset.log",
    shell:
        "{STAGE} dataset --config {CFG_FILE} --pairs {input.pairs} "
        "--map-features {input.map_features} --out {output.targets} "
        "--out2 {output.transforms} > {log} 2>&1"
