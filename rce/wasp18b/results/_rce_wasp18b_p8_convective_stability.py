"""CPU reduction of the physical energy equation with instantaneous convection.

At fixed pressure and elemental abundances, cp_eq = d(s_eq)/d(log T), including
the equilibrium chemical response. Active connections enforce equal entropy;
their perturbations satisfy cp_i * delta(log T_i) = delta(s_group). Summing
cell energies over each connected group cancels internal convective fluxes.
Thus group capacity is 1e4 * sum(m_i * T_i), with entropy in J/kg/K, mass in
g/cm2 and radiative flux in erg/cm2/s. Singleton groups obey the same equation.

The bottom is massless, with INACTIVE convection and fixed net radiative flux.
Its temperature is algebraically eliminated. This is an instantaneous
isentropic-adjustment closure, not a finite-time mixing-length model. A matrix
away from a root only gives a frozen-coefficient screen, not a stability proof.
No equilibrium, mask admissibility, derivative accuracy or smoothness is
certified by this algebraic helper. Those checks belong to the physical caller.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThermalReduction:
    operator: np.ndarray
    log_temperature_basis: np.ndarray
    convective_flux_response: np.ndarray
    heat_capacity_J_kg_K: np.ndarray
    cell_capacity: np.ndarray
    group_capacity: np.ndarray
    group_index: np.ndarray
    checks: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reduce_energy(jacobian, log_temperature, pressure_nodes_bar,
                  pressure_boundaries_bar, gravity_cgs, entropy_scale,
                  convective_mask):
    """Return d(delta group entropy)/dt = operator @ delta group entropy.

    Jacobian rows are all N+1 physical net radiative fluxes, followed by N
    differences of mass-specific equilibrium entropy divided by
    entropy_scale * delta(log pressure). Columns are all N+1 log temperatures.
    The N finite-volume cells have heat capacity; the final boundary does not.
    """
    u = np.asarray(log_temperature, dtype=float)
    n = u.size - 1
    jac = np.asarray(jacobian, dtype=float)
    nodes, faces = map(lambda a: np.asarray(a, dtype=float),
                       (pressure_nodes_bar, pressure_boundaries_bar))
    mask = np.asarray(convective_mask)
    require(n >= 1 and u.shape == (n+1,) and jac.shape == (2*n+1, n+1)
            and nodes.shape == faces.shape == (n+1,)
            and mask.dtype == bool and mask.shape == (n,), 'Invalid physical matrix/grid shapes')
    require(np.all(np.isfinite(jac)) and np.all(np.isfinite(u))
            and np.all(np.isfinite(nodes)) and np.all(np.isfinite(faces))
            and np.all(faces > 0.) and np.all(np.diff(faces) > 0.)
            and np.all(np.diff(nodes) > 0.)
            and np.all((faces[:-1] < nodes[:-1]) & (nodes[:-1] < faces[1:]))
            and nodes[-1] == faces[-1], 'Require finite increasing physical cells and bottom node')
    require(np.isfinite(gravity_cgs) and gravity_cgs > 0.
            and np.isfinite(entropy_scale) and entropy_scale > 0., 'Invalid physical scales')
    require(not mask[-1], 'Active bottom convection requires a different boundary reduction')
    temperature = np.exp(u)
    require(np.all(np.isfinite(temperature)) and np.all(temperature > 0.), 'Invalid temperatures')

    entropy = jac[n+1:]
    rows = np.arange(n)
    factor = entropy_scale*np.diff(np.log(nodes))
    left, right = -entropy[rows, rows]*factor, entropy[rows, rows+1]*factor
    off = entropy.copy()
    off[rows, rows] = off[rows, rows+1] = 0.
    require(np.all(off == 0.) and np.allclose(left[1:], right[:-1], rtol=1.e-12, atol=1.e-8),
            'Require local, consistent equilibrium entropy derivatives')
    cp = np.r_[left, right[-1]]
    require(np.all(np.isfinite(cp)) and np.all(cp > 0.), 'Require positive equilibrium heat capacities')

    flux = jac[:n+1]
    require(flux[-1, -1] > 0., 'Require a positive finite inactive-bottom flux response')
    bottom = -flux[-1, :-1]/flux[-1, -1]
    group = np.cumsum(np.r_[0, ~mask[:-1]])
    count = int(group[-1]+1)
    aggregate = np.zeros((count, n))
    aggregate[group, rows] = 1.
    cell_basis = aggregate.T/cp[:-1, None]
    basis = np.vstack((cell_basis, bottom@cell_basis))
    mass = np.diff(faces)*1.e6/gravity_cgs
    capacity = mass*cp[:-1]*1.e4*temperature[:-1]
    group_capacity = aggregate@(mass*1.e4*temperature[:-1])
    radiative_response = flux@basis
    heating = np.diff(radiative_response, axis=0)
    operator = (aggregate@heating)/group_capacity[:, None]

    # Recover the flux multipliers from each group's cell energy balances.
    # Their outer boundary values are zero; only active internal faces vary.
    energy_rate = capacity[:, None]*(cell_basis@operator)
    convection = np.zeros_like(radiative_response)
    for first in np.flatnonzero(np.r_[True, np.diff(group) != 0]):
        last = int(np.flatnonzero(group == group[first])[-1])
        for face in range(first+1, last+1):
            convection[face] = (np.sum(energy_rate[first:face], axis=0)
                                + radiative_response[first]-radiative_response[face])
    total = radiative_response+convection
    normalization = max(1., float(np.max(np.abs(energy_rate))), float(np.max(np.abs(total))))
    energy_error = float(np.max(np.abs(energy_rate-np.diff(total, axis=0)))/normalization)
    column_error = float(np.max(np.abs(np.sum(energy_rate, axis=0)+total[0]))/normalization)
    constraint_error = float(np.max(np.abs(entropy[mask]@basis), initial=0.))
    require(energy_error < 1.e-11 and column_error < 1.e-11 and constraint_error < 1.e-11,
            'Constrained physical energy reduction failed its conservation identities')
    return ThermalReduction(operator, basis, convection, cp, capacity, group_capacity, group,
        dict(relative_cell_energy_error=energy_error, relative_column_energy_error=column_error,
             entropy_tangent_residual=constraint_error,
             minimum_heat_capacity_J_kg_K=float(cp.min()),
             maximum_heat_capacity_J_kg_K=float(cp.max()),
             bottom_flux_log_temperature_derivative=float(flux[-1, -1]),
             layers=n, active_connections=int(mask.sum()), dynamic_groups=count))
