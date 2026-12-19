"""Study-specific density for independent eclipse depths with known errors."""

import jax.numpy as jnp


def log_likelihood(prediction, observed, sigma):
    """Sum over bins. The caller checks the positive errors and solver status."""
    residual = (observed - prediction) / sigma
    return -0.5 * jnp.sum(residual**2 + jnp.log(2 * jnp.pi * sigma**2), axis=-1)
