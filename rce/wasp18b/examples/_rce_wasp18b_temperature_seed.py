"""Continuous log-temperature seeds from a complete rectangular root bank."""

import numpy as np


class InterpolatedTemperatureSeed:
    """Interpolate temperatures only; the caller supplies the initial mask."""

    def __init__(self, coordinates, temperatures):
        self.coordinates = np.asarray(coordinates, dtype=float)
        temperatures = np.asarray(temperatures, dtype=float)
        if (self.coordinates.ndim != 2 or temperatures.ndim != 2
                or len(temperatures) != len(self.coordinates)
                or not np.all(np.isfinite(self.coordinates))
                or not np.all(np.isfinite(temperatures) & (temperatures > 0))):
            raise ValueError("Require finite coordinates and positive temperature rows.")
        self.levels = tuple(np.unique(values) for values in self.coordinates.T)
        if (any(len(values) < 2 for values in self.levels)
                or np.prod([len(values) for values in self.levels]) != len(self.coordinates)
                or len(np.unique(self.coordinates, axis=0)) != len(self.coordinates)):
            raise ValueError("Require a complete rectangular root bank.")
        self.log_temperatures = np.log(temperatures)

    def __call__(self, parameters):
        parameters = np.asarray(parameters, dtype=float)
        if parameters.shape != (len(self.levels),) or not np.all(np.isfinite(parameters)):
            raise ValueError("Invalid interpolation coordinates.")
        weights = np.ones(len(self.coordinates))
        for axis, values in enumerate(self.levels):
            value = parameters[axis]
            if not values[0] <= value <= values[-1]:
                raise ValueError("Temperature seeds cannot extrapolate beyond the bank.")
            index = min(np.searchsorted(values, value, side="right") - 1, len(values) - 2)
            lower, upper = values[index:index + 2]
            fraction = (value - lower) / (upper - lower)
            weights *= np.where(self.coordinates[:, axis] == lower, 1 - fraction,
                                np.where(self.coordinates[:, axis] == upper, fraction, 0.))
        return np.exp(weights @ self.log_temperatures)


def with_interpolated_temperature(base, interpolate):
    """Keep native physics/mask continuation and replace only its explicit seed."""
    class InterpolatedContinuation(base):
        def run(self, parameters, on_stage=None):
            import jax.numpy as jnp

            original = self.initial_state
            nodes = jnp.asarray(interpolate(parameters))
            self.initial_state = (nodes[:-1], nodes[-1], original[2])
            try:
                return super().run(parameters, on_stage=on_stage)
            finally:
                self.initial_state = original

    return InterpolatedContinuation
