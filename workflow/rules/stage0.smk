# Stage 0 on the target PC: GPU checks, throughput benchmark and cost estimate.
#   snakemake stage0 --configfile configs/stage0.yaml --cores 8

import os

import xtrack as _xt

XTRACK_DIR = os.environ.get("XTRACK_DIR", str(Path(_xt.__file__).resolve().parents[1]))

# xtrack tests that cannot pass on a GPU and do not concern this pipeline: one
# demands bit-identical indicators across contexts, the other calls
# Particles.sort, which xtrack implements on CPU only (6D ring, not the Henon map).
XTRACK_GPU_DESELECT = " ".join(
    f"--deselect 'tests/test_chaos_indicators.py::{t}[ContextCupy:0]'"
    for t in ("test_tangent_indicators_serial_vs_openmp", "test_tangent_indicators_dim6_fodo_cavity")
)


rule stage0_xtrack_gpu_tests:
    output:
        f"{RES}/xtrack_gpu_tests.txt",
    log:
        f"{RES}/logs/stage0/xtrack_gpu_tests.log",
    shell:
        "LOG=$(pwd)/{log}; OUT=$(pwd)/{output}; "
        "cd {XTRACK_DIR} && XOBJECTS_TEST_CONTEXTS=ContextCupy pytest -m context_dependent "
        "tests/test_henonmap.py tests/test_chaos_indicators.py -q {XTRACK_GPU_DESELECT} "
        "> $LOG 2>&1 && tail -3 $LOG > $OUT"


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
