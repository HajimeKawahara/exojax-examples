"""Stage local files for standard ExoJAX readers and save their MDB snapshots."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HOME = Path.home()
EXOMOL = {
    "CO": "12C-16O/Li2015", "13CO": "13C-16O/Li2015", "C18O": "12C-18O/Li2015",
    "H2O": "1H2-16O/POKAZATEL", "CO2": "12C-16O2/UCL-4000",
    "SO2": "32S-16O2/ExoAmes", "NH3": "14N-1H3/CoYuTe", "H2S": "1H2-32S/AYT2",
    "MM": "12C-1H4/MM",
}
CH4 = HOME / "exojax_save2609/documents/tutorials/jupiters/CH4-06_HITEMP2020.hdf5"


def sources(gas, low, high):
    if gas == "CH4":
        return [CH4]
    slug, tag = EXOMOL[gas].split("/")
    files = list(Path("work/db").glob(slug + "__*"))
    if gas in ("CO", "H2O", "CO2"):
        files += list((HOME / ".database" / gas / slug / tag).glob("*.trans.bz2"))
    selected = []
    for path in files:
        if "trans.bz2" in path.name and path.name.count("__") == 2:
            left, right = map(int, path.name.split("__")[-1].split(".")[0].split("-"))
            if left > high or right <= low:
                continue
        selected.append(path.absolute())
    return sorted(selected)


def read(gas, low, high, cut, temp, engine="vaex"):
    args = dict(nurange=[low, high], crit=cut, Ttyp=900., gpu_transfer=False, engine=engine)
    if gas == "CH4":
        # RADIS can use a local HITEMP archive without logging in to HITRAN.
        entry = dict(path=[str(CH4)], format="hitemp", parfuncfmt="hapi",
                     download_url=[CH4.as_uri()], download_date="2026-12-22")
        (temp / "radis.json").write_text(json.dumps({"database": {"HITEMP-CH4": entry}}))
        from exojax.database import MdbHitemp
        return MdbHitemp(str(CH4.parent / "CH4"), **args)
    from exojax.database import MdbExomol
    target = temp / gas / EXOMOL[gas]
    target.mkdir(parents=True)
    for file in sources(gas, low, high):
        (target / file.name).symlink_to(file)
    # The RADIS/Vaex m0 reader fails for UCL-4000. Use its .def widths.
    broad = (gas != "CO2" or engine == "pytables") and (target / (target.parent.name + "__H2.broad")).exists()
    return MdbExomol(str(target), local_databases=str(temp), broadf_download=False,
                     broadf=broad, **args)


if __name__ == "__main__":
    gas = sys.argv[1]
    low, high, cut = map(float, sys.argv[2:5])
    if "--list" in sys.argv:
        print(" ".join(map(str, sources(gas, low, high))))
        sys.exit()
    dest = Path(os.environ["MCEG_RESULT"])
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="wasp107-") as folder:
        os.environ["HOME"] = folder
        os.environ["TMPDIR"] = folder
        db = read(gas, low, high, cut, Path(folder))
        snap = db.to_snapshot()
        info = {**vars(snap.meta), **vars(snap.lines),
                **{k: v for k,v in vars(snap).items() if k not in ("meta","lines") and v is not None}}
        for k, v in info.items():
            if k != "dbtype":
                assert np.isfinite(v).all(), k
        assert (snap.lines.line_strength_ref_original > 0).all()
        freq = snap.lines.nu_lines
        print(gas, len(freq), freq.min(), freq.max(), snap.meta.molmass, flush=True)
        np.savez(dest.with_name("mdb.npz"), **info)
        dest.write_text(json.dumps(dict(
            summary=f"ExoJAX {gas} {snap.meta.dbtype} snapshot ready. Test the spectral grid and cutoff.",
            metrics=dict(lines=dict(value=len(freq),unit="count"), cut=dict(value=cut,unit="cm"),
                         min_nu=dict(value=float(freq.min()),unit="cm^-1"),
                         max_nu=dict(value=float(freq.max()),unit="cm^-1")))))
