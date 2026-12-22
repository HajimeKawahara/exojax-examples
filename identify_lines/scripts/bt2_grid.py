"""Fetch only the H and K portion of the Barton et al. BT2 cross sections."""

from hashlib import sha256
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

URL = "https://www.exomol.com/db/xsecs_PB/1H2-16O/1H2-16O__BT2__00010-30000"
TEMPS = (1000,1400,1800)
PRESSURES = (.001,.6,1.5,3.)
LOW,HIGH = 4000,6700


def fetch(t,p):
    # Fixed-width ASCII. Include both endpoints and check the full grid.
    start = (LOW-10)*100*28
    end = ((HIGH-10)*100+1)*28-1
    url = f"{URL}__{t}K__{p:.3f}bar__0.01.cross"
    with urlopen(Request(url,headers={"Range":f"bytes={start}-{end}"}),timeout=60) as r:
        assert r.status==206 and r.headers["Content-Range"]==f"bytes {start}-{end}/83972028"
        raw = r.read()
    assert len(raw)==end-start+1
    nu,xs = np.fromstring(raw,sep=" ").reshape(-1,2).T
    assert np.allclose(nu,np.arange(100*LOW,100*HIGH+1)/100,rtol=0,atol=1.e-9)
    assert np.isfinite(xs).all() and xs.min()>=0
    return xs,dict(url=url,start_byte=start,end_byte=end,sha256=sha256(raw).hexdigest(),
                   T=t,P=p,count=len(xs),first=nu[0],last=nu[-1])


if __name__=="__main__":
    rows,grid = [],[]
    for t in TEMPS:
        for p in PRESSURES:
            x,entry = fetch(t,p)
            rows.append(entry)
            grid.append(x)
            print(t,p,entry["count"],flush=True)
    np.savez_compressed("bt2_grid.npz",xs=np.array(grid).reshape(len(TEMPS),len(PRESSURES),-1),
                        nu=np.arange(100*LOW,100*HIGH+1)/100,T=TEMPS,P=PRESSURES)
    pd.DataFrame(rows).to_csv("bt2_grid.csv",index=False)
