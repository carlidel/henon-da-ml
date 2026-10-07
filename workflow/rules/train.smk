# Models: baselines, knob regressors and the survival network ensemble.

MODELS = ["fli_threshold", "lightgbm", "knob", "knob_seed", "survnet"]


rule train_model:
    input:
        targets=f"{RES}/dataset/targets.parquet",
        transforms=f"{RES}/dataset/transforms.json",
    output:
        f"{RES}/predictions/{{model}}.parquet",
    log:
        f"{RES}/logs/train/{{model}}.log",
    wildcard_constraints:
        model="|".join(MODELS),
    threads: workflow.cores
    resources:
        **({"gpu_slots": 1} if CFG.context == "cupy" else {}),
    shell:
        "OMP_NUM_THREADS={threads} henonda -v stage train --config {CFG_FILE} --model {wildcards.model} "
        "--targets {input.targets} --transforms {input.transforms} --out {output} > {log} 2>&1"


# Calibration, model DA curves and conformal intervals
rule aggregate:
    input:
        targets=f"{RES}/dataset/targets.parquet",
        transforms=f"{RES}/dataset/transforms.json",
        preds=expand(f"{RES}/predictions/{{model}}.parquet", model=MODELS),
    output:
        angular=f"{RES}/aggregate/angular_da.parquet",
        pair=f"{RES}/aggregate/pair_da.parquet",
        calibration=f"{RES}/aggregate/calibration.json",
    log:
        f"{RES}/logs/aggregate.log",
    shell:
        "{STAGE} aggregate --config {CFG_FILE} --targets {input.targets} "
        "--transforms {input.transforms} --pred-dir {RES}/predictions --out {output.angular} "
        "--out2 {output.pair} --out3 {output.calibration} > {log} 2>&1"


# Time head: one job per configuration with test or OOD pairs
from henonda.stages import timehead_configs

TH_CONFIGS = timehead_configs(PAIRS_DF)
TH_PAIRS = list(PAIRS_DF[PAIRS_DF.split.isin(["test", "ood"])].pair_id)


rule timehead_config:
    input:
        pairs=f"{RES}/pairs.parquet",
        pair_da=f"{RES}/aggregate/pair_da.parquet",
        transforms=f"{RES}/dataset/transforms.json",
        labels=lambda w: expand(
            f"{RES}/labels/{{pair}}.npz",
            pair=PAIRS_DF[(PAIRS_DF.config_id == w.ckey.split("@")[0])
                          & (PAIRS_DF.ood_family == (w.ckey.split("@") + [""])[1])
                          & PAIRS_DF.split.isin(["test", "ood"])].pair_id),
    output:
        f"{RES}/timehead/configs/{{ckey}}.parquet",
    log:
        f"{RES}/logs/timehead/{{ckey}}.log",
    wildcard_constraints:
        ckey=r"[A-Z]\d{4}(@\w+)?",
    shell:
        "JAX_PLATFORMS=cpu {STAGE} timehead --config {CFG_FILE} --pairs {input.pairs} "
        "--pair-da {input.pair_da} --labels-dir {RES}/labels --config-key '{wildcards.ckey}' "
        "--out {output} > {log} 2>&1"


rule timehead:
    input:
        expand(f"{RES}/timehead/configs/{{ckey}}.parquet", ckey=TH_CONFIGS),
    output:
        f"{RES}/timehead/fits.parquet",
    log:
        f"{RES}/logs/timehead.log",
    shell:
        "henonda merge --config {CFG_FILE} --kind timehead --out {output} {input} > {log} 2>&1"


rule train:
    input:
        expand(f"{RES}/predictions/{{model}}.parquet", model=MODELS),
        f"{RES}/aggregate/pair_da.parquet",
        f"{RES}/timehead/fits.parquet",
