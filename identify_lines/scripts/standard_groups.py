"""Use the actual A0V assignments in Ishikawa et al. Table A1."""

import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

from standards import REJECT,compare


def assignments(archive):
    pdf = subprocess.check_output(["pdftotext","-layout","-f","32","-l","35",
                                   "data/Ishikawa2025.pdf","-"],text=True)
    lines = [r.split() for r in pdf.splitlines() if r.strip().startswith("2018 ") and "HIP" in r]
    a = pd.read_csv("mceg/evidence/standard_links.csv")
    raw = pd.read_csv("data/raw_log.csv",low_memory=False).set_index("FILENAME").loc[a.file]
    files = sorted(p for p in archive.namelist() if "ascii_Korder11/" in p and p.endswith("_2f.txt"))
    assert len(lines)==len(files)==len(a)==93
    for k,path in enumerate(files):
        base = path.split("/")[-1].replace("SDCK","SDCH").replace("_2f.txt",".fits")
        assert a.file[k]==base
        with archive.open(path) as f:
            assert abs(float(f.readline()[1:])-float(lines[k][-1]))<.5e-6
    np.testing.assert_array_equal(a.civil,[int("".join(r[:3])) for r in lines])
    np.testing.assert_allclose(raw.AM.astype(float),[float(r[4]) for r in lines],atol=.00501,rtol=0.)
    a["proxy"] = a.standard
    a["standard"] = [" ".join(r[5:7]) for r in lines]
    a["flagged"] = a.standard.isin(REJECT)
    a["same"] = a.standard==a.proxy
    a["paired"] = a.rrisa&a.same
    return a


def run():
    sites = [(82,2.16681),(92,1.94519),(81,2.18466),(83,2.14736)]
    centers = pd.read_csv("table4.csv").rest_um
    scores,profiles = [],[]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        a = assignments(archive)
        a[["index","file","civil","standard","proxy","flagged","same","paired"]].to_csv(
            "a1_groups.csv",index=False)
        print(a.groupby(["standard","flagged"]).size(),flush=True)
        for m,t in sites:
            # Compare each published group with the original two-star exclusion.
            for star in ["A1"]+sorted(a.standard.unique()):
                select = ~a.flagged if star=="A1" else a.standard==star
                g = a.assign(flagged=~select,rrisa=a.paired)
                _,rows,p = compare(archive,g,m,t,centers)
                for row,profile in zip(rows,p,strict=True):
                    tag = row["subset"]
                    if tag=="other" or (star=="A1" and tag!="other"):
                        key = star if tag=="other" else tag
                        scores.append(dict(row,subset=key))
                        profiles.append(profile.assign(subset=key))
            print(m,t,flush=True)
    pd.DataFrame(scores).to_csv("a1_cores.csv",index=False,float_format="%.11g")
    pd.concat(profiles).to_csv("a1_profiles.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    run()
