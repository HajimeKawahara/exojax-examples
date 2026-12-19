"""Recheck the same measured states under the smaller exact divisor of 5522."""

import sys
from unittest.mock import patch

import check_rce_p7_guarded_2026_12_15 as job
from copy import copy
from dataclasses import replace

import check_rce_p7_device_2026_12_15 as device
from check_rce_p7_device_2026_12_15 import ROOT, require

import jax
import jax.numpy as jnp

import _rce_broadband as broadband
from _rce_entropy import make_entropy_evaluator


WIDTH = 22
SCAN = ROOT/"results/rce_p7_guarded_2026_12_15.json"


def streamed_column(column):
    """Batch only the spectral dimension. Keep the final integration global."""
    n = column.band_widths.size
    require(n == 251*WIDTH and column.band_nodes.shape[0] == column.star_bands.size == n
            and all(o.ckd_info.log_kggrid.shape[-1] == n for o in column.ckd.values()),
            "Changed P7 bands")

    def net(u, bottom, p, gas):
        def part(start):
            local = copy(column)
            for key in ("band_nodes", "star_bands", "band_widths"):
                setattr(local, key, jax.lax.dynamic_slice_in_dim(getattr(column, key), start, WIDTH))
            local.ckd = {}
            for key, opacity in column.ckd.items():
                grid = opacity.ckd_info.log_kggrid
                values = jax.lax.dynamic_slice_in_dim(grid, start, WIDTH, axis=grid.ndim-1)
                local.ckd[key] = copy(opacity)
                local.ckd[key].ckd_info = replace(opacity.ckd_info, log_kggrid=values)
            return local.fluxes(u, bottom, p, gas).net

        # A scan residual can retain every RORR sorting index across blocks.
        # Forward-mode through a while loop keeps only the current block.
        def advance(state):
            i, outputs = state
            values = part(i)
            return i+WIDTH, jax.lax.dynamic_update_slice_in_dim(outputs, values, i, axis=2)

        init = jnp.zeros((u.size+1, column.g_weights.size, n), dtype=u.dtype)
        _, all_bands = jax.lax.while_loop(lambda s: s[0] < n, advance, (0, init))
        return broadband.integrate_ckd_flux(all_bands, column.g_weights, column.band_widths)

    local = copy(column)
    evaluate = make_entropy_evaluator(column.entropy, net, lambda p: (p[0], p[1]))
    local.solver_arguments = (*column.solver_arguments[:-1], evaluate)
    return local


def run(output):
    implementation = job.stream
    previous = [*job.PREVIOUS, SCAN]
    with patch.object(job, "stream", sys.modules[__name__]), patch.object(job, "PREVIOUS", previous):
        job.run(output)
    require(job.stream is implementation, "Unexpected compiled column binding")


if __name__ == "__main__":
    parser = device.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=device.Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    run(args.output)
