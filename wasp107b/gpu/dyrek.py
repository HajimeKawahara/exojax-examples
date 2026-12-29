"""Read the published MIRI reductions of the spent GTO 1280 transit."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

URL = "https://arxiv.org/pdf/2311.12515"
SHA = "dd17078e7d3b9b48851a18c68e3b962a3e61e2294d0f8cec866a19efed9172cc"


def read_table():
    cache = Path("/tmp/wasp107b-dyrek.pdf")
    pdf = cache.read_bytes() if cache.exists() else subprocess.check_output(["curl","-fsSL",URL])
    assert hashlib.sha256(pdf).hexdigest()==SHA
    text = subprocess.check_output(["pdftotext","-layout","-f","16","-l","16","-","-"],input=pdf).decode()
    assert "Each wavelength bin has a full width of 0.15" in text
    assert re.search(r"Eureka!\s+CASCAde\s+TEATRO",text)
    rows = re.findall(r"(\d+\.\d\d)"+r"\s+(\d{2},\d{3}) ± (\d+)"*3,text)
    data = np.array([[float(x.replace(",","")) for x in row] for row in rows])
    data = data[data[:,0].argsort()]
    assert data.shape==(49,7) and np.allclose(np.diff(data[:,0]),.15,atol=.011)
    np.testing.assert_array_equal(data[data[:,0]==7.47,1:],[ [21486,88,21351,79,21390,77] ])
    return data


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    z = read_table()
    w = z[:,0]
    d = dict(edges=np.array([w-.075,w+.075]))
    for i,k in enumerate(("Eureka","CASCADe","TEATRO")):
        d[k] = z[:,1+2*i:3+2*i]
    np.savez(dest.with_name("table.npz"),**d)
    dest.with_name("source.json").write_text(json.dumps(dict(paper=URL,table="Extended Data 1",sha256=SHA,
             observation="JWST 1280, WASP-107 b, 2023-01-19/20",units="micron, ppm, ppm"),indent=2))
    dest.write_text(json.dumps(dict(summary="Three published alternatives for the same MIRI transit. No independent exposure and no new confirmatory test.",
             metrics=dict(centers=dict(value=len(w),unit="bins")))))
