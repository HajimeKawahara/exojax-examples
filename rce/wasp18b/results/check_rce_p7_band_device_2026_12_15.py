"""Cap the working set for physical P7 implicit AD at 251 bands per block."""

from copy import copy
from dataclasses import replace

import check_rce_p7_device_2026_12_15 as device
from check_rce_p7_device_2026_12_15 import ROOT, require

import jax
import jax.numpy as jnp

import _rce_broadband as broadband
from _rce_entropy import make_entropy_evaluator


WIDTH = 251
MONOLITH = ROOT/"results/rce_p7_device_2026_12_15.json"


def blocked(column, refs):
    """Batch only the spectral dimension. Keep the final integration global."""
    n = column.band_widths.size
    require(n == 22*WIDTH and column.band_nodes.shape[0] == column.star_bands.size == n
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

        values = jax.lax.map(part, jnp.arange(0, n, WIDTH))
        all_bands = jnp.transpose(values, (1, 2, 0, 3)).reshape(u.size+1, column.g_weights.size, n)
        return broadband.integrate_ckd_flux(all_bands, column.g_weights, column.band_widths)

    local = copy(column)
    evaluate = make_entropy_evaluator(column.entropy, net, lambda p: (p[0], p[1]))
    local.solver_arguments = (*column.solver_arguments[:-1], evaluate)
    return device.implicit_controls.linearize_controls(local, refs)


if __name__ == "__main__":
    parser = device.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=device.Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    device.run(args.output, factory=blocked, extra=[__file__, MONOLITH, broadband.__file__])
