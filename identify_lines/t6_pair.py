"""Test fixed spin-pair predictions at two T6 model temperatures."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from narrow import E, LOWER, OTHER, variants
from t6 import WaterPatch, calibrate
from t6_trace import compare


def run():
    net = pd.read_csv(E/"network.csv",index_col="level")
    prior = pd.read_csv(E/"spin_prior.csv")
    sites = list(LOWER)+list(OTHER)
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,sites])
    rows = []
    with ZipFile("data/tannock.zip") as z:
        refs = {t:np.loadtxt(z.open(f"Bobcat_Alternate_A_Model_teff{t}logg5.txt"))[::-1].T
                for t in (1000,1100)}
        for m in [100,102,103,109,110,117,118,119,120]:
            f, = [f for f in z.namelist() if f.endswith(f"order_{m:03}.txt")]
            data = np.loadtxt(z.open(f),delimiter=",",unpack=True)
            fits = {k:calibrate(data,b,centers) for k,b in refs.items()}
            for t in sites:
                if not data[0,0]<t<data[0,-1]:
                    continue
                patch = WaterPatch(t)
                for label,s in variants(t,net,prior).items():
                    ratio = patch.level_response(s)
                    for teff,fit in fits.items():
                        stat,_ = compare(patch,t,data,fit,ratio)
                        rows.append(dict(target=t,order=m,teff=teff,proposal=label,**fit[5],**stat))
    pd.DataFrame(rows).to_csv("t6_pair.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    run()
