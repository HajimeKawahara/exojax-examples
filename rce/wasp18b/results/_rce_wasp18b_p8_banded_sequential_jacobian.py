"""Combine independent spectral batches with sequential transfer JVPs.

This uses the same node-local opacity derivatives and native transfer routines
as the checked full-band factorization. Only spectral summation order changes.
"""

import jax
import jax.numpy as jnp
import numpy as np


def prepare_local_jacobian(column,context,parameters,*,band_batch=128):
    from _rce_broadband import Fluxes,ckd_absorption_fluxes,integrate_broadband_fluxes,irradiation_flux
    from _rce_wasp18b_scattering import scattering_layer_depth,stellar_scattering_fluxes

    if not isinstance(band_batch,int) or band_batch < 1:
        raise ValueError('Use a positive spectral batch size')
    parameters = jnp.asarray(parameters)
    delta_log_pressure = jnp.asarray(np.diff(np.log(np.asarray(column.entropy.chemistry.pressure_bar,dtype=float))))
    incident = irradiation_flux(column.star_bands[None,:],column.a_over_rstar,jnp.exp(parameters[2]))

    def local(values):
        t = jnp.exp(values)
        state = column.entropy(t,parameters[0],parameters[1])
        absorption = column.optical_depth(t[:-1],state.chemistry)
        scattering = jnp.zeros((t.size-1,1,column.band_widths.size))
        if column.settings.stellar_scattering:
            scattering = scattering_layer_depth(column.band_nodes,state.chemistry,column.boundaries,
                column.settings.gravity_cgs,column.chemistry.species,
                outside_range=column.settings.stellar_scattering_outside_range)
            scattering = jnp.sum(scattering*column.band_weights,axis=-1)[:,None,:]
        return (state.specific_entropy,absorption,scattering),jnp.all(state.valid)

    bound_local = context.bind(lambda v,d:jax.jvp(local,(v,),(d,),has_aux=True),column)

    def transfer(values,anchor,primal,derivative,band_nodes,band_widths,stellar):
        difference = (values-anchor)[:-1,None,None]
        absorption = primal[0]+derivative[0]*difference
        scattering = primal[1]+derivative[1]*difference
        t = jnp.exp(values)
        thermal = ckd_absorption_fluxes(absorption,t[:-1],t[-1],column.pressure,column.boundaries,
            band_nodes,column.band_weights,mus=column.mus,angular_weights=column.angular_weights,
            incident_flux=stellar,mu0=column.settings.mu0)
        if column.settings.stellar_scattering:
            reflected = stellar_scattering_fluxes(absorption,scattering,stellar,column.settings.mu0)
            up,down = thermal.upward+reflected.upward,thermal.downward+reflected.downward
            thermal = Fluxes(up,down,reflected.incident,up-down-reflected.incident)
        return integrate_broadband_fluxes(thermal,column.g_weights,band_widths).net

    @jax.jit
    def propagate(anchor,primal,derivative,band_nodes,band_widths,stellar):
        function = lambda v: transfer(v,anchor,primal,derivative,band_nodes,band_widths,stellar)
        value = function(anchor)
        matrix = jax.lax.map(lambda direction: jax.jvp(function,(anchor,),(direction,))[1],
                             jnp.eye(anchor.size,dtype=anchor.dtype)).T
        return value,matrix

    def evaluate(values,*,check_locality=False):
        values = jnp.asarray(values)
        primal,derivative,valid = jax.block_until_ready(bound_local(values,jnp.ones_like(values)))
        if not bool(valid) or not all(np.all(np.isfinite(x)) for x in (*primal,*derivative)):
            raise ValueError('Invalid local state or derivative')
        checks = []
        if check_locality:
            for direction in (np.random.default_rng(904).normal(size=values.size),
                              (-1.)**np.arange(values.size),np.eye(values.size)[-1]):
                _,actual,valid = jax.block_until_ready(bound_local(values,jnp.asarray(direction)))
                expected = (derivative[0]*direction,derivative[1]*direction[:-1,None,None],
                            derivative[2]*direction[:-1,None,None])
                errors = [float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(actual,expected)]
                scales = [max(float(np.max(np.abs(a))),1e-300) for a in actual]
                passed = bool(valid) and all(e <= 1e-12+1e-10*s for e,s in zip(errors,scales))
                checks.append(dict(maximum_absolute_errors=errors,maximum_magnitudes=scales,passed=passed))
                if not passed:
                    raise ValueError('Layer locality control failed')
        n = len(values)
        flux,matrix = np.zeros(n),np.zeros((n,n))
        for start in range(0,column.band_widths.size,band_batch):
            selection = slice(start,start+band_batch)
            value,jac = jax.block_until_ready(propagate(values,
                tuple(x[:,:,selection] for x in primal[1:]),tuple(x[:,:,selection] for x in derivative[1:]),
                column.band_nodes[selection],column.band_widths[selection],incident[:,selection]))
            flux += np.asarray(value)
            matrix += np.asarray(jac)
        divisor = np.asarray(column.entropy.entropy_scale*delta_log_pressure)
        stability = np.diff(np.asarray(primal[0]))/divisor
        entropy_matrix = np.diff(np.diag(np.asarray(derivative[0])),axis=0)/divisor[:,None]
        return np.r_[flux-column.internal_flux,stability],np.r_[matrix,entropy_matrix],checks

    return evaluate
