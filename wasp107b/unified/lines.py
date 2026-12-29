"""Supplement released line lists with HITRAN through its public line API."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import requests

from hitran import files, ranges
from catalogs import LIMITS
from trial import digest


def acquire(name, code, lo, hi):
    for delay in (0, 5, 30):
        time.sleep(delay)
        try:
            r = requests.get("https://hitran.org/lbl/api",
                             params=dict(iso_ids_list=code,numin=lo,numax=hi),timeout=180)
            r.raise_for_status()
            raw = r.content
            assert len(raw) < 250_000_000 and all(len(s)==160 for s in raw.splitlines())
            return raw, r.url
        except requests.RequestException:
            if delay == 30:
                raise


def catalog(root, gases):
    from exojax.database import MdbHitemp
    from hapi import ISO
    ids = {v[-1]:str(v[0]) for k,v in ISO.items() if k[1]==1}
    old = Path("work/gpu/auxLines")
    history = json.loads((old/"sources.json").read_text())
    out = {}
    minor = gases == ["CS2minor"]
    if minor:
        gases = ["CS2"]
    if gases == ["base"]:
        bands = LIMITS
        gases = list(files)
    else:
        bands = {"all":(650.,12100.)}
    for band,(lo,hi) in bands.items():
        for name in gases:
            if name=="SO2" and band=="long":
                continue
            sub = root/(band+name)
            sub.mkdir(exist_ok=True)
            mol = "CO2" if name=="CO2minor" else name
            path = sub/(mol+".par")
            urls = []
            if band == "all" or name == "SO2":
                code = ",".join(str(ISO[(53,i)][0]) for i in (2,3,4)) if minor else ids[mol]
                raw, url = acquire(name, code, lo, hi)
                urls.append(url)
            else:
                a,b = ranges[band]
                base = old/(band+name+".par")
                assert digest(base)==history[base.name]["sha256"]
                raw = base.read_bytes()
                urls.append(history[base.name]["url"])
                if a > lo:
                    add, url = acquire(name,files[name],lo,a-1.e-7)
                    raw = add+raw
                    urls.insert(0,url)
                add, url = acquire(name,files[name],b+1.e-7,hi)
                raw += add
                urls.append(url)
            path.write_bytes(raw)
            data = path.read_bytes().splitlines()
            assert len(data) and all(len(line)==160 for line in data)
            freq = np.array([float(x[3:15]) for x in data])
            assert freq.min()>=lo and freq.max()<=hi and (np.diff(freq)>=0.).all()
            for i in ([2,3,4] if mol=="CO2" or minor else [1]):
                key = mol+str(i) if i>1 else name
                target = root/(band+key+".npz")
                db = MdbHitemp(str(sub/mol),nurange=[lo,hi],isotope=i,parfile=str(path),
                              engine="vaex",gpu_transfer=False)
                snap = db.to_snapshot()
                assert (snap.isotope==i).all()
                info = {**vars(snap.meta),**vars(snap.lines), "isotope":snap.isotope,
                        "gamma_air":snap.gamma_air,"n_air":snap.n_air,"uniqiso":snap.uniqiso}
                assert all(np.isfinite(v).all() for k,v in info.items() if k!="dbtype")
                np.savez(target,**info)
                x = snap.lines.nu_lines
                out[band+key] = dict(sha256=digest(target),source=digest(path),urls=urls,
                                      lines=len(x),limits=[float(x.min()),float(x.max())])
                print(band,key,len(x),x.min(),x.max(),flush=True)
    return out


def run(gases):
    dest = Path(os.environ["MCEG_RESULT"])
    root = Path(tempfile.mkdtemp(dir="/dev/shm",prefix="wasp107-u-lines-"))
    print("scratch",root,flush=True)
    os.environ.update(HOME=str(root),TMPDIR=str(root))
    out = catalog(root,gases)
    dest.with_name("snapshots.json").write_text(json.dumps(dict(folder=str(root),files=out),indent=2))
    dest.write_text(json.dumps(dict(summary="Additional line lists with standard ExoJAX HITRAN reader.",
        metrics=dict(lines=dict(value=sum(r["lines"] for r in out.values()),unit="lines")))))


if __name__ == "__main__":
    run(sys.argv[1:])
