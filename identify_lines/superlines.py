"""Ingest temperature-specific ExoMol super-lines on their native grids."""

from pathlib import Path

import numpy as np
import pandas as pd

from inventory import LOW,HIGH,TEMPS,inventory


def tables():
    for name,iso,tag,mass in [("KOH","39K-16O-1H","OYT4",56.),("SiO2","28Si-16O2","OYT3",60.)]:
        table = {}
        for t in TEMPS:
            path, = Path("data/exomol").glob(f"{iso}__{tag}*__{t}K.super.bz2")
            rows = []
            first,last = None,-1.
            for d in pd.read_csv(path,header=None,sep=r"\s+",names=["nu","s"],chunksize=500000):
                assert d.nu.iloc[0]>last and (np.diff(d.nu)>0.).all()
                assert np.isfinite(d.values).all() and (d.s>=0).all()
                if first is None:
                    first = d.nu.iloc[0]
                last = d.nu.iloc[-1]
                rows.append(d[d.nu.between(LOW,HIGH)])
            d = pd.concat(rows,ignore_index=True)
            print(name,t,first,last,len(d),d.s.sum(),flush=True)
            if not table:
                table["nu"] = d.nu
            np.testing.assert_array_equal(table["nu"],d.nu)
            table[f"S{t}"] = d.s
        yield name,iso,tag+"_super",mass,pd.DataFrame(table)


if __name__=="__main__":
    inventory("superlines",tables())
