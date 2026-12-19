"""Experimental cellwise source reconstruction for a discontinuous profile.

Use limited log-temperature slopes, retain each center source, and integrate
each half cell with the unchanged linear-source RT kernel. Zero-depth links
join independent source values at shared faces. This is a different finite-
grid reconstruction, not an execution-only adapter of the native model.
"""

import jax.numpy as jnp

from _rce_broadband import Fluxes
from exojax.rt.flux import direct_beam_fluxes
from exojax.rt.flux import rtrun_emis_pureabs_ibased_linsap_fluxes


def cell_temperatures(pressure_bar, boundaries_bar, temperature, bottom_temperature):
    pressure, boundaries = jnp.asarray(pressure_bar), jnp.asarray(boundaries_bar)
    log_t = jnp.log(jnp.append(temperature, bottom_temperature))
    log_p = jnp.log(jnp.append(pressure, boundaries[-1]))
    secant = jnp.diff(log_t) / jnp.diff(log_p)
    left, right = secant[:-1], secant[1:]
    limited = jnp.where(left * right > 0.,
                        jnp.sign(left) * jnp.minimum(abs(left), abs(right)), 0.)
    slope = jnp.concatenate((secant[:1], limited))
    upper = jnp.exp(log_t[:-1] + slope * (jnp.log(boundaries[:-1])-log_p[:-1]))
    lower = jnp.exp(log_t[:-1] + slope * (jnp.log(boundaries[1:])-log_p[:-1]))
    return upper.at[0].set(temperature[0]), lower.at[-1].set(bottom_temperature)


def absorption_fluxes(dtau, temperature, bottom_temperature, pressure_bar,
                      pressure_boundaries_bar, source_fn, mus, angular_weights,
                      incident_flux=0., mu0=.5):
    dtau = jnp.asarray(dtau)
    pressure, boundaries = jnp.asarray(pressure_bar), jnp.asarray(pressure_boundaries_bar)
    upper_t, lower_t = cell_temperatures(pressure, boundaries, temperature, bottom_temperature)
    source_t = jnp.concatenate((jnp.stack((upper_t, temperature, lower_t), axis=1).ravel(),
                                jnp.asarray(bottom_temperature)[None]))
    fraction = ((pressure-boundaries[:-1])/jnp.diff(boundaries)).reshape(
        (-1,) + (1,)*(dtau.ndim-1))
    shape = (3*dtau.shape[0],) + dtau.shape[1:]
    depth = jnp.stack((fraction*dtau, (1.-fraction)*dtau, jnp.zeros_like(dtau)), axis=1).reshape(shape)
    upward, downward = rtrun_emis_pureabs_ibased_linsap_fluxes(
        depth, source_fn(source_t), mus, angular_weights)
    upward, downward = upward[::3], downward[::3]
    incident = direct_beam_fluxes(dtau, incident_flux, mu0)
    return Fluxes(upward, downward, incident, upward-downward-incident)
