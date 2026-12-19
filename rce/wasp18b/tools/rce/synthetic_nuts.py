"""Run one independent P6 chain with a fresh implicit RCE solve at every step."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
import numpyro

import nuts
from rce_synthetic_retrieval import SEED, SIGMA, SyntheticColumn, _metadata, _settings
from rce_wasp18b_forward import provenance


def run(chain, stream, warmup, draws):
    start = monotonic()

    def record(row):
        print(json.dumps(dict(row, elapsed_s=monotonic() - start), allow_nan=False),
              file=stream, flush=True)

    if not jax.config.x64_enabled:
        raise ValueError("Use JAX_ENABLE_X64=1")
    column = SyntheticColumn()
    meta = _metadata(column)
    meta["scope"] = "P6 synthetic RCE, 32 bins, full implicit likelihood, uniform prior"
    meta["versions"]["numpyro"] = numpyro.__version__
    meta["runtime"] = provenance()
    root = Path(__file__).resolve().parents[2]
    for path in (Path(__file__).resolve(), Path(nuts.__file__).resolve()):
        meta["source_sha256"][str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
    names, truth, lower, upper, starts = _settings("rce")
    initial = np.vstack((starts, (lower + upper) / 2))[chain]
    settings = dict(seed=20261215 + chain, warmup=warmup, draws=draws,
                    target_accept=.85, max_depth=8, step_size=.4)
    record(dict(event="model", started_utc=datetime.now(timezone.utc).isoformat(),
                metadata=meta, chain=chain, settings=settings, names=names, truth=truth.tolist(),
                initial=initial.tolist(), lower=lower.tolist(), upper=upper.tolist(), noise_seed=SEED))
    f = np.asarray(jax.jit(column.rce_spectrum)(jnp.asarray(truth)))
    sigma = np.full_like(f, SIGMA)
    observed = f + np.random.default_rng(SEED).normal(size=f.size) * sigma
    response = jax.jit(jax.jacfwd(column.rce_spectrum))(jnp.asarray((lower + upper) / 2))
    metric = nuts.local_metric(response, sigma, lower, upper)
    record(dict(event="injection", prediction=f.tolist(), observed=observed.tolist(),
                sigma=sigma.tolist(), inverse_mass=metric.tolist()))
    density = column.log_prob("rce", observed, sigma, lower, upper)
    nuts.run_chain(density, lower, upper, initial, report=record, inverse_mass=metric, **settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.chain, stream, args.warmup, args.draws)
