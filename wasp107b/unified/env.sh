# Source from the wasp107b study directory after installing the pinned packages.
export PYTHONPATH="$PWD/work/unified/21ad0c5f/src:$PWD/unified:$PWD/gpu:$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 MKL_NUM_THREADS=4 JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=true
export MPLCONFIGDIR="$PWD/work/unified/mpl"

export PYTHONWARNINGS="ignore::SyntaxWarning"
