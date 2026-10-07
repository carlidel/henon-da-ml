# Stage 0 on the target PC: GPU checks, throughput benchmark and cost estimate.
#   snakemake stage0 --configfile configs/stage0.yaml --cores 8

import os

import xtrack as _xt

XTRACK_DIR = os.environ.get("XTRACK_DIR", str(Path(_xt.__file__).resolve().parents[1]))


rule stage0_xtrack_gpu_tests:
    output:
        f"{RES}/xtrack_gpu_tests.txt",
    log:
        f"{RES}/logs/stage0/xtrack_gpu_tests.log",
    shell:
        "cd {XTRACK_DIR} && XOBJECTS_TEST_CONTEXTS=ContextCupy pytest -m context_dependent "
        "tests/test_henonmap.py tests/test_chaos_indicators.py -q > {log} 2>&1 && "
        "tail -3 {log} > {output}"


rule stage0_gpu_tests:
    output:
        f"{RES}/gpu_tests.txt",
    log:
        f"{RES}/logs/stage0/gpu_tests.log",
    shell:
        "pytest -m gpu tests/test_gpu_tracking.py tests/test_gpu_indicators.py "
        "tests/test_gpu_resume.py -q -rs > {log} 2>&1 && "
        "if grep -qi skipped {log}; then echo 'GPU tests were skipped: no usable GPU' >&2; exit 1; fi && "
        "tail -5 {log} > {output}"


rule stage0_bench:
    output:
        f"{RES}/bench.json",
    log:
        f"{RES}/logs/stage0/bench.log",
    shell:
        "henonda bench --config {CFG_FILE} --out {output} > {log} 2>&1"


rule stage0_estimate:
    input:
        bench=f"{RES}/bench.json",
    output:
        f"{RES}/estimate.json",
    log:
        f"{RES}/logs/stage0/estimate.log",
    shell:
        "henonda estimate --config configs/full.yaml --bench {input.bench} --out {output} "
        "> {log} 2>&1 && cat {log}"


rule stage0:
    input:
        rules.stage0_xtrack_gpu_tests.output,
        rules.stage0_gpu_tests.output,
        rules.stage0_estimate.output,
