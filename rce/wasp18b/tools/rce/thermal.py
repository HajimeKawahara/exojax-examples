"""Local energy tests for an entropy-constrained column with a massless bottom."""

import numpy as np
from scipy.linalg import eig, solve_continuous_lyapunov


def modes(reduction, temperature, mask):
    """Build a Lyapunov metric and three independent perturbation directions."""
    a = reduction.operator
    rates, vec = eig(a)
    k = np.argmax(rates.real)
    if rates[k].real >= 0 or rates[k].imag != 0:
        raise ValueError("The slow real decaying mode is absent")
    metric = solve_continuous_lyapunov(a.T, -np.eye(len(a)))
    metric = (metric + metric.T) / 2
    np.linalg.cholesky(metric)
    defect = np.linalg.norm(a.T @ metric + metric @ a + np.eye(len(a)))
    if not defect < 1.e-6:
        raise ValueError("Inaccurate Lyapunov metric")
    group = reduction.group_index
    active = np.unique(group[np.flatnonzero(mask)])
    if len(active) != 1:
        raise ValueError("The December experiment requires one convective region")
    vectors = dict(slow=vec[:, k].real, convection=(np.arange(len(a)) == active[0]).astype(float),
                   mixed=np.random.default_rng(5522).normal(size=len(a)))
    for name, v in vectors.items():
        delta = temperature * (reduction.log_temperature_basis @ v)
        vectors[name] = v * np.sign(delta[np.argmax(abs(delta))]) / np.max(abs(delta))
    summary = dict(dynamic_modes=len(a), slowest_rate_per_s=float(rates[k].real),
                   decay_days=float(-1 / rates[k].real / 86400),
                   fastest_rate_per_s=float(rates.real.min()), lyapunov_defect=float(defect))
    return summary, metric, vectors


def energy(temperature, mass, group, flux):
    """Infer internal convective fluxes from each cell's nonlinear energy rate."""
    starts = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    capacity = 1.e4 * mass * temperature[:-1]  # erg cm^-2 per J kg^-1 K^-1
    rate = np.diff(flux[np.r_[starts, len(mass)]]) / np.add.reduceat(capacity, starts)
    transfer = np.r_[0., np.cumsum(capacity * rate[group] - np.diff(flux))]
    return rate, transfer


def analyze(reduction, metric, mass, mask, matrix, center, probes):
    """Check strict support, nonlinear decay and centered radiative derivatives."""
    group = reduction.group_index
    starts = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    n = len(group) + 1
    base_entropy = np.asarray(center["entropy"])[:-1]
    base_q = np.asarray(center["quantities"])
    base_rate, _ = energy(np.asarray(center["temperature_K"]), mass, group, base_q[:n])
    results = []
    for pair in probes:
        observations = []
        direction = np.asarray(pair["direction"])
        step = pair["step_K"]
        for sign, row in zip((-1, 1), pair["states"], strict=True):
            t, q, s = (np.asarray(row[k]) for k in ("temperature_K", "quantities", "entropy"))
            ds = (s[:-1] - base_entropy)[starts]
            rate, extra = energy(t, mass, group, q[:n])
            slope = 2 * (ds @ metric) / (ds @ ds)
            observations.append(dict(
                entropy_error=float(np.max(abs(ds - sign * step * direction))),
                active_excess=float(np.max(abs(q[n:][mask]))),
                inactive_excess=float(np.max(q[n:][~mask])),
                minimum_convection_cgs=float(np.min(extra[1:][mask])),
                free_face_error_cgs=float(np.max(abs(extra[1:][~mask]))),
                bottom_error_cgs=float(abs(q[n - 1])),
                normalized_decay=float(slope @ rate),
                centered_decay=float(slope @ (rate - base_rate))))
        minus, plus = pair["states"]
        diff = (np.asarray(plus["quantities"]) - np.asarray(minus["quantities"])) / (2 * step)
        tangent = matrix @ (reduction.log_temperature_basis @ direction)
        relative = np.linalg.norm(diff[:n] - tangent[:n]) / np.linalg.norm(tangent[:n])
        passed = relative < .005 and all(
            s["entropy_error"] < 1.e-7 and s["active_excess"] <= 1.e-8
            and s["inactive_excess"] < -1.e-8 and s["minimum_convection_cgs"] > .1
            and s["free_face_error_cgs"] < .001 and s["bottom_error_cgs"] <= .001
            and s["normalized_decay"] < 0 and s["centered_decay"] < 0 for s in observations)
        results.append(dict(mode=pair["mode"], step_K=step, signs=observations,
                            relative_flux_error=float(relative), passed=bool(passed)))
    return results
