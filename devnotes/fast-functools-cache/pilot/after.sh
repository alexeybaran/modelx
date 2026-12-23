set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
core=${CORE:-0}
pythonbin=${PYTHON_BIN:-python}
taskset -c "$core" "$pythonbin" -u warm.py > warm.jsonl
taskset -c "$core" "$pythonbin" -u bind.py > bind.jsonl
taskset -c "$core" "$pythonbin" -u warm.py collect > collect.jsonl
