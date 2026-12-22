"""Compare isolated H2-broadened lines with the ExoJAX molecular API."""

from pathlib import Path

import numpy as np

from exojax.database.exomol.api import MdbExomol
from exojax.opacity.lpf.api import OpaDirect

from catalog import BASE, water
from opacity import xs


def check():
    # Stage a small valid ExoMol block to keep RADIS caches private to this trial.
    directory = Path("H2O/1H2-16O/POKAZATEL")
    directory.mkdir(parents=True, exist_ok=True)
    for name in [BASE + ext for ext in (".states.bz2", ".pf", ".def")] + [
            "data/1H2-16O__H2.broad", "data/1H2-16O__He.broad"]:
        (directory/Path(name).name).hardlink_to(name)
    selected = water(65, 1e-25)
    selected = selected[selected.nu.between(6574., 6577.)]
    file = directory / "1H2-16O__POKAZATEL__06500-06600.trans.bz2"
    selected[["u", "l", "A"]].to_csv(file, sep=" ", header=False, index=False)
    mdb = MdbExomol(str(directory), nurange=[6574., 6577.], engine="pytables",
                    local_databases=".", broadf_download=False)
    assert len(mdb.nu_lines) == len(selected)
    nu = np.linspace(6575., 6575.9, 180)
    t, p = np.array([1000., 1300., 1600.]), np.array([.03, 1., 10.])
    reference = np.asarray(OpaDirect(mdb, nu).xsmatrix(t, p))
    computed = xs(nu, selected, BASE, t, p, h2=1.)
    rel = np.linalg.norm(computed - reference, axis=1) / np.linalg.norm(reference, axis=1)
    np.savetxt("opacity_check.csv", np.column_stack([t, p, rel]), delimiter=",",
               header="temperature_K,pressure_bar,relative_L2", comments="")
    assert max(rel) < 1e-4, rel


if __name__ == "__main__":
    check()
