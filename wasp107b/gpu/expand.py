"""Transport the matched native retrievals to the same external sampling grids."""
import gc
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from exact import compare, SPECIES
from forecast import read,ROOT
from grid import snapshot, OpaPremodit, geometry, wavenumber_grid
from hitran import ranges
from instruments import nircam,project
from other import sample
from trial import digest


def teacher_for(band):
    manifest = json.loads((ROOT/(band+"RAM")/"snapshots.json").read_text())
    src = Path(manifest["folder"])
    assert src.parent==Path("/dev/shm") and src.name.startswith("wasp107-joint-"+band+"-")
    assert manifest["band"]==band
    for gas,record in manifest["files"].items():
        assert digest(src/(gas+".npz"))==record["sha256"]
    def build(gas,nu):
        gas = "CO2" if gas=="CO2def" else gas
        path = src if gas in manifest["files"] else ROOT/(band+"Lines")
        line = snapshot(gas,*ranges[band],path/(gas+".npz"))
        return OpaPremodit.from_snapshot(line,nu,auto_trange=(300.,1000.),diffmode=1,
                  broadening_resolution=dict(mode="single",value=None),profile_kernel="real_space")
    return build


def run(band):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    camera = band=="camera"
    build = None if camera else teacher_for(band)
    limits = (1860.,3700.) if camera else ranges[band]
    data = read("isoNative/fits.npz")
    keys = ("uniform","COcap","CH4step","CH4sector","noCO","noCH4")
    states = {k:data[k+"_p"] for k in keys}
    for key in ("Means","Native"):
        states["sulfur"+key] = read("chem"+key+"/chemistry.npz")["sulfurColor_p"]
    if camera:
        states = {}
        edges,r,_ = nircam()
    fig = read("singFits/fits.npz")
    for k in ("uniform","ATMO","NEMESIS"):
        states["Fig2_"+k] = fig["sing_"+k+"_p"]
    pc = float(read("isoMeans/fits.npz")["cloud_bar"])
    for size,n in ((1048576,132),(2097152,264)):
        nu = wavenumber_grid(*limits,size,xsmode="premodit")[0]
        art = geometry(nu,n,top=1.e-10,bottom=10.)
        depth = compare(nu,art,SPECIES,states,pc,None,True,isotope=True,opacity=build)
        if camera:
            spec = dict(names=list(depth),edges=edges)
            modes = (("base",1.,0.,4400),("wide",.85,0.,4400),("narrow",1.15,0.,4400),
                     ("blue",1.,-.0005,4400),("red",1.,.0005,4400),("cool",1.,0.,4000))
            for name,factor,shift,temp in modes[:1] if n==132 else modes:
                spec[name] = project(nu,np.column_stack(list(depth.values())),edges+shift,r*factor,order=40,temp=temp)
        else:
            spec = sample(band,nu,depth,n==264)
        if n==132:
            reference = spec
        del depth,art
        gc.collect()
    spec["coarse"] = reference["base"]
    if band=="short":
        spec["cam_coarse"] = reference["cam_base"]
    err = abs(spec["coarse"]-spec["base"]).max(0)
    print("Grid change in ppm",dict(zip(states,err)),flush=True)
    np.savez(dest.with_name("predictions.npz"),**spec)
    dest.write_text(json.dumps(dict(summary="Transported held G395H solutions to another spectral range. Check quadrature before the visit.",
        metrics={k:dict(value=e,unit="ppm") for k,e in zip(states,err)})))


if __name__=="__main__":
    run(sys.argv[1])
