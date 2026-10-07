# Models: baselines, knob regressors and the survival network ensemble.

MODELS = ["fli_threshold", "lightgbm", "knob", "knob_seed", "survnet"]


rule train:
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
