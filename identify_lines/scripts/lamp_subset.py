"""Retain just the RRISA K flat and wavelength solution from each public archive."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import pandas as pd


def url(day):
    d = pd.read_csv("data/reduced_log.csv",low_memory=False)
    u, = d[(d.CIVIL==day)&(d.FACILITY=="Gemini South")].CAL_URL.unique()
    return u


def retain(day,stream):
    base = Path("data")/f"lamp{day}"
    raw = stream.read(400_000_001)
    assert 0<len(raw)<400_000_001
    record = dict(civil=day,url=url(day),sha256=sha256(raw).hexdigest(),size=len(raw),files={})
    small = BytesIO()
    with tarfile.open(fileobj=BytesIO(raw),mode="r:gz") as a, tarfile.open(fileobj=small,mode="w:gz") as b:
        for prefix,suffix in [("SDCK_",".flat_on.fits"),("SKY_SDCK_",".wvlsol_v1.fits")]:
            item, = [k for k in a if k.name.startswith(prefix+str(day)) and k.name.endswith(suffix)]
            assert item.isfile() and item.size<70_000_000 and "/" not in item.name
            data = a.extractfile(item).read()
            record["files"][item.name] = sha256(data).hexdigest()
            b.addfile(item,BytesIO(data))
    with base.with_suffix(".tar.gz").open("xb") as f:
        f.write(small.getvalue())
    with base.with_suffix(".json").open("x") as f:
        json.dump(record,f,indent=2)
    print(day,len(raw),small.tell())


if __name__=="__main__":
    if len(sys.argv)>1:
        retain(int(sys.argv[1]),sys.stdin.buffer)
    else:
        from rr_flat import extract
        rows = []
        for p in sorted(Path("data").glob("lamp*.json")):
            r = json.loads(p.read_text())
            assert url(r["civil"])==r["url"]
            path = p.with_suffix(".tar.gz")
            with tarfile.open(path) as a:
                assert {k.name:sha256(a.extractfile(k).read()).hexdigest() for k in a}==r["files"]
            d = pd.concat(extract(path))
            rows.append(d[d.order.isin([81,82])].assign(civil=r["civil"],url=r["url"]))
        pd.concat(rows).to_csv("lamp_2018.csv",index=False,float_format="%.12g")
