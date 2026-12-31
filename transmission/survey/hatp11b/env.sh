# Source from transmission/survey.
source wasp39/env.sh
export PYTHONPATH="$PWD:$PWD/wasp39:$PYTHONPATH"
export MPLCONFIGDIR="$PWD/work/hatp11b/cache/mpl" XDG_CACHE_HOME="$PWD/work/hatp11b/cache"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export H11_ROOT="$PWD/work/hatp11b"
