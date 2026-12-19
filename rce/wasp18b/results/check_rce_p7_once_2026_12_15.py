"""Bound the live set of streamed P7 radiation in differentiated conditionals."""

import sys
from unittest.mock import patch

import check_rce_p7_guarded_2026_12_15 as job
import check_rce_p7_stream_device_2026_12_15 as stream
from check_rce_p7_stream_device_2026_12_15 import broadband
from exojax.atm.rce_device import ColumnEvaluation
import jax
import jax.numpy as jnp
import numpy as np


def once(entropy, flux, elemental):
    """Same N+1 gas, status and skip rule as the original entropy evaluator."""
    pressure = np.asarray(entropy.chemistry.pressure_bar)
    scale = entropy.entropy_scale * jnp.asarray(np.diff(np.log(pressure.astype(float))))

    def evaluate(t, bottom, p):
        t, bottom = (jnp.asarray(x, pressure.dtype) for x in (t, bottom))
        if t.shape != (pressure.size - 1,) or bottom.shape != ():
            raise ValueError("Expected N center temperatures and a scalar bottom.")
        nodes = jnp.append(t, bottom)
        state = entropy(nodes, *elemental(p))
        valid = jnp.all(state.valid)

        # A differentiated cond can return copies of entire input tables.
        # Keep these loop-invariant and carry only the flux and the predicate.
        def run(_):
            return False, jnp.asarray(flux(t, bottom, p, state.chemistry), nodes.dtype)

        initial = (valid, jnp.full_like(nodes, jnp.nan))
        _, net = jax.lax.while_loop(lambda s: s[0], run, initial)
        return ColumnEvaluation(net, jnp.diff(state.specific_entropy) / scale,
                                valid, state.status[jnp.argmax(~state.valid)])
    return evaluate


def streamed_column(column):
    with patch.object(stream, "make_entropy_evaluator", once):
        return stream.streamed_column(column)


def run(output):
    previous = [*job.PREVIOUS, job.ROOT/"results/rce_p7_guarded_2026_12_15.json",
                job.ROOT/"results/rce_p7_narrow_2026_12_15.json"]
    with patch.object(job, "stream", sys.modules[__name__]), patch.object(job, "PREVIOUS", previous):
        job.run(output)
    job.require(job.stream is stream, "Unrestored stream")


if __name__ == "__main__":
    parser = job.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=job.Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    run(args.output)
