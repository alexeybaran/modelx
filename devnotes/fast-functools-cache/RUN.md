# Reproduce and extend the comparison

From the repository root on Linux, use an isolated environment for each interpreter and build. Keep assertions enabled and run only trusted models. Example for the public comparison on CPython 3.14 with the GIL on:

```sh
D=devnotes/fast-functools-cache
export PYTHONPATH="$PWD:$PWD/benchmarks"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pip install -e . lifelib==0.17.6 numpy==2.3.5 pandas==3.0.6 openpyxl scipy pytest psutil
python -c 'import modelx.export._fastcache'
python "$D/checks/keys.py"
python "$D/checks/products.py" MYGA_US_SEC
python "$D/pilot/replay.py" --repeats 6
```

The [public replay](pilot/replay.py) uses [bench_execution.py](../../benchmarks/bench_execution.py) to stage lifelib inputs, compute one full `result_cf()` per policy and verify the complete report digest across three engines. It binds the pilot to an open model. It warms each engine once and rotates measurement order. Its adapter has no registry and relies on the common final GC. Compare both `wall_ms` and `with_gc_ms`. This adapter is unsuitable for testing repeated lookup, multithreading or deletion semantics. The pilot's model-specific checks stay outside the runtime.

## Check the recorded evidence offline

```sh
python "$D/verify.py"
python "$D/pilot/analyze.py"
```

Both commands use the standard library. The first reconciles baseline medians, checksums and coverage. The second checks the pilot pairs and regenerates [summary.csv](pilot/summary.csv) in seconds. The [pilot timing scripts](pilot/compare.py) document the original methodology. They expect original model directories, CSVs, `results.json` and `results_shipped.bin` under `pilot/{myga,ulsg,va}`. These historical fixtures are excluded. Use the public replay above for new runs. The historical `collect.jsonl` series measures CPython garbage collection.

## Test the candidate

- Run both native and portable builds. A portable build uses `MODELX_PURE_PYTHON=1` during installation in a clean checkout without previously built extensions. Record the callable actually used. Run the full [test matrix](../../.github/workflows/python-package.yml) with the corresponding dependencies, including QuantLib on supported GIL-on builds. Pin lifelib 0.17.6 when validating saved hashes.
- For [mixed.py](checks/mixed.py), use a separate CPython 3.12 environment with pandas 2.2.3, NumPy 2.3.5, QuantLib 1.44, SciPy and openpyxl. The two numbers are the zero-based shard and shard count. `0 1` runs all 28 cases. Compare engine results inside each JSON record. The script captures exceptions, so process exit alone does not imply parity. The probes cover selected calls and use smaller inputs for BasicTerm_M and some CashValue examples.
- Use a 3.14t environment with the GIL disabled for the parallel commands. Install dependencies there too and point `python3.14t` at that interpreter. Rebuild extensions for that ABI. For stability testing run the three stress products in separate processes under both builds.

```sh
python -m pytest modelx/tests
python "$D/checks/products.py"
python3.12 "$D/checks/mixed.py" 0 1
PYTHON_GIL=0 python3.14t -m pytest modelx/tests/export --deselect modelx/tests/export/test_lifelib.py::test_assets
PYTHON_GIL=0 python3.14t "$D/checks/products.py" --workers 4
for name in ADE_FR_S LTC_KR_S FRV_DE_S; do
    PYTHON_GIL=0 python3.14t "$D/checks/products.py" --workers 4 --entries 6 "$name"
done
```

[products.py](checks/products.py) checks held identity across two reads, deletes each key after workers join, recomputes fresh objects and checks both sets against [reference.json](checks/reference.json). The original serial, parallel and stress summaries are in [baseline](baseline/). Cross-version dtype or index changes can alter hashes. Investigate mismatches using a fresh export in the same environment.

## Measure side by side

```sh
python benchmarks/bench_execution.py --live --locked --repeats 5
python "$D/baseline/expanded.py"
PYTHON_GIL=0 python3.14t "$D/baseline/expanded.py"
PYTHON_GIL=0 python3.14t "$D/baseline/pools.py"
```

The baseline runners target the original class implementation. They assert the native descriptor is present and disable it temporarily to measure the Python control. Run them on the parent commit with these scripts or directly on this handoff. Adapt the runner to select the direct candidate internally and verify its use on real formula calls. The `--locked` option creates an additional disk-export control only.

1. Keep the same inputs, policy counts, reports, slot settings, interpreter, CPU affinity, warm-up, pool policy and cleanup for each comparison. Check results before interpreting times. Keep live modelx as the cold first-point reference. Include MYGA, ULSG, VA, Term UK and at least one structurally different model. Report direct versus fallback coverage per model.
2. Measure model read, export write/import, Fast first entry, unchanged re-entry, re-entry after edits, first report and full warm batches separately. Include repeated hits on a held item, `result_cf()` plus `result_pols()`, and fresh batches after deletion. Record peak RSS and retained memory after explicit GC.
3. Rotate engine order for at least five main repeats. Report distributions, absolute times and export time divided by candidate time. Measure GIL-on serial and GIL-off 1/2/4/8 workers with fresh and reused pools. Include fallback costs and regressions. Keep raw samples and interpreter, dependency, GIL and extension metadata.
