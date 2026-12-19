"""Evaluate P7 residuals and all first derivatives in independent CPU band blocks."""

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

import _rce_wasp18b as model


def prepare(c, context, *, width=48, workers=16):
    """Factor the full derivative through layer-local chemistry and opacity.

    An all-ones log-temperature tangent supplies one derivative per layer.
    The two composition tangents are global. The last parameter affects only
    stellar irradiation. Apply arbitrary combinations before the nonlocal RT.
    """
    if not c.settings.stellar_scattering or c.pressure.size != 32:
        raise ValueError("Expected the scattering column")
    n = c.pressure.size + 1
    divisor = c.entropy.entropy_scale*np.diff(np.log(c.entropy.chemistry.pressure_bar))
    mass = jnp.diff(c.boundaries)*model.bar_cgs
    bands = c.band_widths.size
    directions = jnp.zeros((3, n+3)).at[0, :n].set(1.).at[1, n].set(1.).at[2, n+1].set(1.)

    def local(y):
        t, m, ratio = jnp.exp(y[:n]), y[n], y[n+1]
        state = c.entropy(t, m, ratio)
        gas = state.chemistry
        amount = mass/(c.settings.gravity_cgs*model.m_u*gas.mmw[:-1])
        depth = []
        for name, opa in c.ckd.items():
            factor = amount * gas.x[:-1, c.chemistry.species.index(name)] * c.isotope_fractions[name]
            depth.append(opa.xstensor_ckd(t[:-1], c.pressure)*factor[:, None, None])
        continuum = model.continuum_optical_depth(c.band_nodes.ravel(), t[:-1], c.pressure,
            c.boundaries, gas, c.chemistry.species, c.settings.gravity_cgs, c.cia)
        scatter = model.scattering_layer_depth(c.band_nodes, gas, c.boundaries,
            c.settings.gravity_cgs, c.chemistry.species, outside_range=c.settings.stellar_scattering_outside_range)
        continuum = jnp.sum(continuum.reshape((n-1, *c.band_nodes.shape))*c.band_weights, axis=-1)
        scatter = jnp.sum(scatter*c.band_weights, axis=-1)
        return (state.specific_entropy, jnp.stack(depth), continuum[:, None], scatter[:, None]), jnp.all(state.valid)

    def partials(fun, point, vectors):
        values, action, ok = jax.linearize(fun, point, has_aux=True)
        return values, jax.lax.map(action, vectors), ok

    first = context.bind(local, c)
    tangent = context.bind(lambda y: partials(local, y, directions), c)

    def mix(z):
        species, continuum, scatter = z
        absorption = model.mix_ckd_rorr(species, c.g_weights)+continuum
        return (absorption, scatter), jnp.all((absorption >= 0.) & jnp.isfinite(absorption))

    def transfer(y, nodes, widths, stellar, absorption, scatter):
        t = jnp.exp(y[:n])
        incident = model.irradiation_flux(stellar, c.a_over_rstar, jnp.exp(y[-1]))
        thermal = model.ckd_absorption_fluxes(absorption, t[:-1], t[-1], c.pressure, c.boundaries,
            nodes, c.band_weights, mus=c.mus, angular_weights=c.angular_weights,
            incident_flux=incident, mu0=c.settings.mu0)
        incoming = model.stellar_scattering_fluxes(absorption, scatter, incident, c.settings.mu0)
        up = thermal.upward + incoming.upward
        down = thermal.downward + incoming.downward
        fields = model.Fluxes(up, down, incoming.incident, up-down-incoming.incident)
        return model.integrate_broadband_fluxes(fields, c.g_weights, widths).net

    @jax.jit
    def direct(z, *args):
        coeff, ok = mix(z)
        return transfer(*args, *coeff), ok

    @jax.jit
    def linear(z, dz, y, *args):
        coeff, slopes, ok = partials(mix, z, dz)

        def propagate(point):
            delta = point-y
            updated = [value + d[0]*delta[:n-1, None, None] + d[1]*delta[n] + d[2]*delta[n+1]
                       for value, d in zip(coeff, slopes)]
            return transfer(point, *args, *updated)

        flux, action = jax.linearize(propagate, y)
        matrix = jax.lax.map(action, jnp.eye(n+3, dtype=y.dtype)).T
        return (flux, matrix), ok

    constants = list(map(np.asarray, (c.band_nodes, c.band_widths, c.star_bands)))

    def evaluate(x, p, *, derivative=False):
        if not c.temperature_valid(np.exp(x[:-1]), np.exp(x[-1]), p):
            raise ValueError("Invalid P7 inputs")
        y = np.r_[x, p]
        if derivative:
            (s, *z), (ds, *dz), ok = jax.block_until_ready(tangent(y))
            dz = list(map(np.asarray, dz))
        else:
            (s, *z), ok = jax.block_until_ready(first(y))
        if not ok:
            raise ValueError("Invalid chemical equilibrium")
        z = list(map(np.asarray, z))

        def run(start):
            selection = slice(start, start+width)
            nodes, weights, star = (a[selection] for a in constants)
            args = (y, nodes, weights, star[None, :])
            block = [a[..., selection] for a in z]
            result = (linear(block, [a[..., selection] for a in dz], *args) if derivative
                      else direct(block, *args))
            values, valid = jax.block_until_ready(result)
            if not valid:
                raise ValueError("Invalid optical depth")
            return jax.tree.map(np.asarray, values)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            blocks = list(pool.map(run, range(0, bands, width)))
        if derivative:
            flux, matrix = (np.sum(parts, axis=0) for parts in zip(*blocks))
            entropy = np.c_[np.diag(np.asarray(ds[0])), np.asarray(ds[1:]).T, np.zeros(n)]
            jac = np.r_[matrix, np.diff(entropy, axis=0)/divisor[:, None]]
        else:
            flux, jac = np.sum(blocks, axis=0), None
        q = np.r_[flux-c.internal_flux, np.diff(s)/divisor]
        if not np.isfinite(q).all() or derivative and not np.isfinite(jac).all():
            raise ValueError("Nonfinite P7 result")
        return q, jac
    return evaluate
