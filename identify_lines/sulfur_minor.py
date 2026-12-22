"""Quantify the near coincidence of H2-34S with 1.62739 um in the emitted flux."""

import sys

import numpy as np
import pandas as pd

from hitran_lines import DTYPE, records, strength
from source_library import make
from volatiles import hitran

# HITRAN molecular ID 31, local ID 2. Line intensities already include this
# isotopic fraction. Only divide by it for the pure-isotope stress test.
FRACTION = .0421369
REST = 1.62739


def run(tag,methane,ammonia):
    raw = np.fromfile("data/candidates.par",dtype=DTYPE)
    d = records(raw[raw["id"]==b"31"])
    minor = d[d.iso==2]
    v = 299792.458*np.log(1.e4/minor.wav/REST)
    single = minor.loc[[abs(v).idxmin()]]
    assert single.wav.iloc[0]==6144.809700 and len(minor)>1
    rows = []
    def compare(o,record,parts):
        ppm = record["h2s"]
        peak = hitran(o,35.983515,single)
        other = hitran(o,35.983515,minor)
        major = hitran(o,33.99,d[d.iso==1])
        center = abs(299792.458*np.log(1.e4/o.nu/REST))<6.
        # Adopt the same total H2S column for each line-list replacement.
        # The two-isotope model assigns the remaining fraction to 32S.
        delta = dict(line34=o.response(ppm*peak),all34=o.response(ppm*other),
                     line45=o.response(45.*peak),pure34=o.response(45.*peak/FRACTION),
                     replace34=o.response(ppm*other-FRACTION*parts[0]),
                     hitran=o.response(ppm*(major+other)-parts[0]))
        info = dict(component=o.component,nu=single.wav.iloc[0],target=REST,
                    velocity=v.loc[single.index[0]],h2s_ppm=ppm,minor_ppm=ppm*FRACTION,
                    s1300=strength(single,1300.)[0])
        for key,y in delta.items():
            info[key] = y[center].mean()
        rows.append(info)
        print(info,flush=True)
        return delta
    make(tag,110,methane,ammonia,compare)
    pd.DataFrame(rows).to_csv(tag+"_isotope.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    tag,methane,nh3 = sys.argv[1:]
    run(tag,methane,None if nh3=="0" else nh3)
