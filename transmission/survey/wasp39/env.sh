# Source in transmission/survey. Point W39_RUNTIME at the local source bundle.
set -eu
umask 077
runtime=${W39_RUNTIME:-/mnt/frozen_tuna/wasp107b/exojax-examples/wasp107b/work/unified}
export PYTHONPATH="$runtime/21ad0c5f/src:$runtime/depot:$(realpath ../..)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/work/cache/mpl" XDG_CACHE_HOME="$PWD/work/cache"
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=.85
export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_enable_cublaslt=false"
export PATH="$PWD/.venv/bin:$PATH"
