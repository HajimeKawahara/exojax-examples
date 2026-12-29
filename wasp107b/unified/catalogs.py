"""Stage local catalog inputs for standard ExoJAX in temporary RAM."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from catalog import sources
from trial import digest

LIMITS = {"short": (3300., 12099.99), "long": (700., 2230.)}


def main(band, folder=None):
    out = Path(os.environ["MCEG_RESULT"])
    root = Path(folder or tempfile.mkdtemp(prefix="wasp107-u-"+band+"-", dir="/dev/shm"))
    assert root.parent == Path("/dev/shm") and root.name.startswith("wasp107-u-"+band+"-")
    print("scratch", root, flush=True)
    lo, hi = LIMITS[band]
    cuts = [lo, 4500., 5900., 7600., 9600., hi] if band == "short" else [lo, 1400., hi]
    gases = ["CO2", "CH4", "CO", "13CO", "C18O"] + (["SO2"] if band == "long" else [])
    # Include both sides of every internal boundary, then keep each line once.
    jobs = [("H2O", max(a-.01, lo), min(b+.01, hi)) for a,b in zip(cuts, cuts[1:])]
    jobs.extend((g, lo, hi) for g in gases)
    inputs = sorted({p for g,a,b in jobs for p in sources(g,a,b)})
    assert all(f.is_file() for f in inputs)
    def read(job):
        g,a,b = job
        d = root/(g+str(int(a)))
        d.mkdir(exist_ok=True)
        result = d/"result.json"
        if not result.exists():
            print("reading", g, a, b, flush=True)
            env = dict(os.environ, MCEG_RESULT=str(result), VAEX_NUM_THREADS="4",
                       VAEX_NUM_THREADS_IO="2", POLARS_MAX_THREADS="3")
            with open(out.parent/(d.name+".log"), "w") as log:
                subprocess.run([sys.executable, "-Bu", "gpu/catalog.py", g, str(a), str(b), "1.e-32"],
                               check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        print("ready", g, a, b, json.loads(result.read_text())["metrics"]["lines"], flush=True)
        return d/"mdb.npz"
    with ThreadPoolExecutor(max_workers=len(cuts)+1) as pool:
        future = [pool.submit(read, j) for j in jobs]
        hashes = {str(f):digest(f) for f in inputs}
        paths = [f.result() for f in future]
    columns = ("nu_lines", "elower", "line_strength_ref_original", "alpha_ref", "n_Texp")
    fields = {k:[] for k in columns}
    meta = {}
    for a,b,p in zip(cuts, cuts[1:], paths):
        with np.load(p) as f:
            nu = f["nu_lines"]
            mask = (nu >= a) & (nu < b)
            assert mask.any()
            for k in f.files:
                if k in columns:
                    fields[k].append(f[k][mask])
                elif k in meta:
                    np.testing.assert_array_equal(f[k], meta[k])
                else:
                    meta[k] = f[k]
    np.savez(root/"H2O.npz", **meta, **{k:np.concatenate(v) for k,v in fields.items()})
    files = {}
    for gas in ["H2O", *gases]:
        target = root/(gas+".npz")
        if gas != "H2O" and not target.exists():
            os.link(paths[jobs.index((gas,lo,hi))], target)
        with np.load(target) as f:
            v = f["nu_lines"]
            assert v.min() >= lo and v.max() <= hi
            files[gas] = dict(sha256=digest(target), lines=len(v), limits=[float(v.min()),float(v.max())])
    report = dict(folder=str(root), band=band, files=files, sources=hashes)
    out.with_name("snapshots.json").write_text(json.dumps(report, indent=2))
    out.write_text(json.dumps(dict(summary="Local ExoJAX snapshots for "+band+". No cross sections calculated.",
        metrics=dict(lines=dict(value=sum(v["lines"] for v in files.values()), unit="lines")))))


if __name__ == "__main__":
    main(*sys.argv[1:])
