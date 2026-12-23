set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
core=${CORE:-0}
pythonbin=${PYTHON_BIN:-python}
bench(){ taskset -c "$core" "$pythonbin" -u compare.py "$@" ; }
for i in 0 1 2; do
 for m in MYGA_US_SEC ULSG_US_SEC VA_US_SEC; do
    if [ "$i" = 1 ]; then
        bench fast "$m" "$i"
        bench build "$m" "$i"
        bench prepared "$m" "$i"
    else
        bench build "$m" "$i"
        bench prepared "$m" "$i"
        bench fast "$m" "$i"
    fi
 done
done
