"""Check the IGRINS wavelength convention and Table 4 sampling before fitting."""

import csv
import sys
from pathlib import Path

import numpy as np

DATA = Path("data")
C = 299792.458  # km/s


def read_order(component, order):
    path = DATA / f"Luhman16{component}_m{order}_dataandbestfitmodel.dat"
    wave, flux, sigma, model = np.loadtxt(path, unpack=True)
    if not np.all(np.diff(wave) > 0):
        raise ValueError(f"Invalid wavelength grid in {path}")
    good = np.isfinite([flux, sigma, model]).all(axis=0) & (sigma > 0)
    fig = {"A": 6, "B": 7}[component]
    params = np.loadtxt(DATA / f"fig{fig}_panel_c_to_i_best_fit_parameters_in_each_order.txt")
    # Each fit is labeled by its mid-order wavelength, without an order number.
    row, = params[(wave[0] < params[:, 0]) & (params[:, 0] < wave[-1])]
    vsini, rv = row[5:7]
    return wave, flux, sigma, model, good, vsini, rv


def hf(writer):
    """Compare two fixed positions for each known HF line on identical pixels."""
    from exojax.postproc.spin_rotation import convolve_rigid_rotation
    from exojax.utils.information import orthramp

    writer.writerow(["component", "rest_um", "rv_kms", "pixels", "gain_zero", "gain_rv"])
    grid = np.linspace(-150, 150, 1201)
    for component, floor in (("A", 0.016), ("B", 0.014)):
        wave, flux, sigma, model, good, vsini, rv = read_order(component, 75)
        # ExoMol Coxon-Hajig upper/lower state IDs 162/141 and 142/121.
        for nu in (4230.755746, 4203.295750):
            rest = 1e4 / nu
            v = C * (wave / rest - 1)
            use = good & (abs(v) <= 100)
            fwhm = C * (10.01e-5 * rest - 13.82e-5) / rest  # Ishikawa Eq. 2
            ip = np.exp(-4 * np.log(2) * (grid / fwhm) ** 2)
            line = -np.asarray(convolve_rigid_rotation(ip, grid, vsini))
            responses = np.column_stack([np.interp(v[use] - shift, grid, line)
                                         for shift in (0, rv)])
            x = v / 100
            jac = np.column_stack([model, model * x, model * x**2, np.gradient(model, v)])
            result = orthramp((flux - model)[use], jac[use], responses,
                              np.hypot(sigma[use], floor), nonnegative=True)
            gains = [f"{g:.4f}" for g in np.asarray(result["delta_chi2"])]
            writer.writerow([component, f"{rest:.8f}", f"{rv:.2f}", use.sum(), *gains])


def coverage(writer):
    """Report masked pixels and edge truncation without scoring the residuals."""
    writer.writerow(["order", "rest_um", "component", "rv_kms", "pixels", "valid",
                     "edge_nm", "truncated"])
    with open("table4.csv") as source:
        for row in csv.DictReader(source):
            for component in "AB":
                wave, _, _, _, good, _, rv = read_order(component, row["order"])
                center = float(row["rest_um"]) * (1 + rv / C)
                half = center * 50 / C
                inside = abs(wave - center) <= half
                edge = min(center - wave[0], wave[-1] - center)
                writer.writerow([row["order"], row["rest_um"], component, f"{rv:.2f}",
                                 inside.sum(), (inside & good).sum(), f"{edge*1000:.4f}",
                                 int(edge < half)])


if __name__ == "__main__":
    {"hf": hf, "coverage": coverage}[sys.argv[1]](csv.writer(sys.stdout, lineterminator="\n"))
