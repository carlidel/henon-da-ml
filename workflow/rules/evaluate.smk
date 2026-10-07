# Experiments E1-E7 (one rule each, one report section each) and the report.

EXPERIMENTS = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
EVAL_INPUTS = dict(
    targets=f"{RES}/dataset/targets.parquet",
    transforms=f"{RES}/dataset/transforms.json",
    preds=expand(f"{RES}/predictions/{{model}}.parquet", model=MODELS),
    angular=f"{RES}/aggregate/angular_da.parquet",
    pair=f"{RES}/aggregate/pair_da.parquet",
    calibration=f"{RES}/aggregate/calibration.json",
)


def _experiment_inputs(exp):
    ins = dict(EVAL_INPUTS)
    if exp in ("E3", "E4", "E5", "E6"):
        ins["replicas"] = expand(f"{RES}/replicas/{{pair}}.npz", pair=TH_PAIRS)
        ins["labels"] = expand(f"{RES}/labels/{{pair}}.npz", pair=TH_PAIRS)
    if exp == "E7":
        ins["fits"] = f"{RES}/timehead/fits.parquet"
        ins["long"] = expand(f"{RES}/long/{{pair}}.npz", pair=LONG)
        ins["gold"] = expand(f"{RES}/gold/{{pair}}.npz", pair=GOLD)
    return ins


for _exp in EXPERIMENTS:

    rule:
        name:
            f"experiment_{_exp}"
        input:
            **_experiment_inputs(_exp),
        output:
            json=f"{RES}/report/{_exp}.json",
            md=f"{RES}/report/{_exp}.md",
        params:
            exp=_exp,
        log:
            f"{RES}/logs/report/{_exp}.log",
        shell:
            "{STAGE} experiment --config {CFG_FILE} --key {params.exp} --out {output.json} "
            "--out2 {output.md} > {log} 2>&1"


rule report:
    input:
        expand(f"{RES}/report/{{exp}}.json", exp=EXPERIMENTS),
        expand(f"{RES}/report/{{exp}}.md", exp=EXPERIMENTS),
    output:
        md=f"{RES}/report/report.md",
        json=f"{RES}/report/metrics.json",
    log:
        f"{RES}/logs/report/report.log",
    shell:
        "{STAGE} report --config {CFG_FILE} --exp-dir {RES}/report --out {output.md} "
        "--out2 {output.json} > {log} 2>&1"


rule evaluate:
    input:
        expand(f"{RES}/report/{{exp}}.json", exp=EXPERIMENTS),
