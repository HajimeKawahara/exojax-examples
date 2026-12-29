"""ExoJAX tables for the main and three rarer CS2 isotopologues."""
from functools import reduce
import json
from operator import add
import os
from pathlib import Path
import sys

from hapi import abundance
import jax
import numpy as np
from opacity import run, TEMPS
from passbands import U
from proposals import Materials

BANDS = ("mid","short","long")
RARE = ("CS22","CS23","CS24")


class Sulfur(Materials):
    def __init__(self,*args,minor=True,grid="uCarbon",**kwargs):
        super().__init__(*args,**kwargs)
        self.minor,self.grid = minor,grid

    def traces(self,t,names,jobs=None):
        def read(gases,kind):
            return super(Sulfur,self).traces(t,gases,jobs=tuple(f"{self.grid}/{b}{kind}" for b in BANDS))
        lines,mass = read(names,"")
        if "CS2" in names and self.minor:
            # HITRAN intensities include terrestrial isotope fractions.
            # Sum the separate ExoJAX matrices, once per molecule.
            rare,weights = read(RARE,"Minor")
            j = names.index("CS2")
            lines = tuple(s[:j]+(reduce(add,r,s[j]),)+s[j+1:] for s,r in zip(lines,rare))
            frac = np.array([abundance(53,i) for i in range(1,5)])
            assert .99<frac.sum()<=1.
            value = frac@np.r_[mass[j],weights]/frac.sum()
            mass = mass.at[j].set(value)
        return lines,mass


def build(temps=TEMPS,nx="1048576",nl="48",slope="0",species_main="CS2,SO,PH3"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    for band in BANDS:
        for source,ext,species in [("uTrace","",species_main),("uRareCS","Minor",",".join(RARE))]:
            sub = dest.parent/(band+ext)
            sub.mkdir()
            os.environ["MCEG_RESULT"] = str(sub/"result.json")
            run(band,temps,nx,nl,slope,source,species)
    os.environ["MCEG_RESULT"] = str(dest)
    dest.write_text(json.dumps(dict(summary="Standard PreMODIT tables for the selected trace species including three minor CS2 isotopologues at the same temperatures.")))


if __name__=="__main__":
    build(*sys.argv[1:])
