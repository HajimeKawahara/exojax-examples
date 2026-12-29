"""What survives averaging adjacent columns at the measured instrumental resolution?"""
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from forecast import read, ROOT, smooth_control
from leverage import covariance
from observations import inputs,means,Observation,total


def experiment(g,c,width,phase):
    valid = np.flatnonzero(g["use"])
    chip = g["d"][valid]
    group = (g["col"][valid]-phase)//width+3000*chip
    _,i = np.unique(group,return_inverse=True)
    z = (g["hi"]-g["lo"])[valid]
    split = csr_matrix((z/np.bincount(i,z)[i],(i,valid)),shape=(i.max()+1,len(c)))
    wave = split@g["wave"]
    return Observation(np.zeros(len(wave)),split@c@split.T,wave,split)


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    m = read("superfineIso/depths.npz")
    lay = read("isoLayers/jacobian.npz")
    jac = read("isoMeans/fits.npz")["uniform_native_jac"]
    gases = ("H2O","CO2","CO","CH4","SO2")
    fixed = np.column_stack([lay["omit_"+k] for k in gases])
    signal = np.column_stack([fixed-smooth_control(g,fixed),m["uniform"]-m["COcap"],m["CH4step"]-m["CH4sector"]])
    line_keys = ["shape_"+k for k in gases]+["CO_pair","CH4_pair"]
    keys = ["T",*gases,"CO_CO2","CH4_H2O"]
    j = np.eye(12)
    q = np.vstack([j[[1,3,4,5,6,7]],j[5]-j[4],j[6]-j[3]])
    def metric(obs):
        cb = q@covariance(obs,jac)@q.T
        return np.r_[1./cb.diagonal(),np.sum(obs.white(obs.observe(signal))**2,axis=0)]
    rows,metrics = [],{}
    check = json.loads((ROOT/"leverage/leverage.json").read_text())["cases"]
    for noise in ("correlated","formal","broad"):
        c = total(g,noise)
        ref = metric(Observation(np.zeros(len(c)),c,g["wave"],mask=g["use"]))
        for width in (0,1,2,3,4,5,6,7,8,10,12,16):
            for i in range(max(1,width)):
                obs = experiment(g,c,width,i) if width else means(g,c)
                f = metric(obs)/ref
                assert max(f)<=1.+1.e-7
                if width==1:
                    np.testing.assert_allclose(f,1.,atol=1.e-7)
                row = dict(noise=noise,width=width,phase=i,n=len(obs.data),**dict(zip(keys+line_keys,f)))
                if width==0:
                    for k in gases:
                        np.testing.assert_allclose(row[k],1./check[noise]["free"][k]["gain"])
                        assert row["shape_"+k]<1.e-12
                rows.append(row)
            if noise=="correlated":
                print(width,len(obs.data),np.round(f,2),flush=True)
                metrics["width"+str(width)] = dict(value=min(r["CO"] for r in rows if r["width"]==width),
                                                  unit="minimum retained local information fraction")
    with dest.with_name("width.csv").open("w") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dest.write_text(json.dumps(dict(summary="Information retained across all detector bin origins. Width zero labels the 528 measured means.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
