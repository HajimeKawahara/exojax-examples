"""Check the supplementary scores against one restored MCEG trial at a time."""

import argparse
import csv
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


SITES = {"crossH": (100, 258019, 1.78675), "falsify": (87, 307738, 2.05458)}
UPPER = 289313
# UCLH2O296 .trans row 349405 <- 305605. Change only the line position.
UCL_COLUMN4 = 5596.943109


def check(trial, directory):
    order, lower, center = SITES[trial]
    notes = Path(__file__).resolve().parent
    with (notes / "w2024_289313.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["order"]) == order]

    # Each snapshot has its own family.py and resolves data/ from its root.
    sys.path.insert(0, str(directory.resolve()))
    os.chdir(directory)
    from catalog import states
    from family import SITES as windows
    from joint import marginalize, sky_modes
    from model import Order
    from telluric import VMR, column_templates, parameters

    z = states()
    shifts = {i: z["w24"][i] - z["pok"][i] for i in (UPPER, lower)}
    initial = z["pok"][UPPER] - z["pok"][lower]
    exact = z["w24"][UPPER] - z["w24"][lower]
    extra = [site[0] for group in windows.values() for site in group]
    with np.load("data/hitran/standard_atmosphere.npz") as atmosphere:
        params = [parameters(name, atmosphere) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    sky = column_templates(center, params)

    count = 0
    for component in "AB":
        model = Order(component, order, extra)
        core = model.mask(center)
        transmission, nuisance = sky_modes(model, center, *sky, bvc)
        lines = model.lines
        old = lines[(lines.u == UPPER) & (lines.l == lower)]
        np.testing.assert_allclose(old.nu.to_numpy(), [initial], rtol=0, atol=1e-8)
        original = model.absorption(old)
        cases = {
            "upper_only": (initial + shifts[UPPER], model.level_response({UPPER: shifts[UPPER]})),
            "both_levels": (exact, model.level_response(shifts)),
        }
        positions = {"w2024_position": exact}
        if order == 100:
            positions["ucl_column4_position"] = UCL_COLUMN4
        for name, nu in positions.items():
            change = model.absorption(old.assign(nu=nu)) - original
            cases[name] = (nu, model.response(change))

        for mode, mask in [("marginal", core), ("clear", core & (transmission >= 0.85))]:
            if mask.sum() < 8:
                continue
            transform = marginalize(model, mask, nuisance)
            residuals = np.column_stack([transform(model.y - b) for b in (model.ref, model.direct)])
            for variant, (nu, response) in cases.items():
                row, = (r for r in rows if r["component"] == component
                        and r["mask"] == mode and r["variant"] == variant)
                np.testing.assert_equal(mask.sum(), int(row["pixels"]))
                np.testing.assert_allclose(nu, float(row["wavenumber_cm_inverse"]), rtol=0, atol=1e-8)
                g = transform(response)
                gains = 2 * g @ residuals - g @ g
                expected = [float(row[k]) for k in ("gain_reference", "gain_direct")]
                np.testing.assert_allclose(gains, expected, rtol=0, atol=1e-4)
                count += 1
    np.testing.assert_equal(count, len(rows))
    print(f"{trial} matched {count} rows on both baselines.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=SITES)
    parser.add_argument("directory", type=Path, help="Directory containing the trial inputs")
    args = parser.parse_args()
    check(args.trial, args.directory)
