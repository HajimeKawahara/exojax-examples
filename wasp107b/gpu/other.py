"""Project the training states into other visits without reading those visits."""
import fcntl
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from astropy.io import fits
import numpy as np

from hitran import ranges


def prepare(band,folder):
    """Keep all temporary line archives in shared memory until both grids are done."""
    entries = {}
    lo,hi = ranges[band]
    for gas in ["CH4","CO","13CO","C18O","CO2"]+(["SO2"] if band=="long" else [])+["H2O"]:
        path = folder/gas/"result.json"
        path.parent.mkdir()
        # This child reads and filters database files only.
        env = dict(os.environ,MCEG_RESULT=str(path))
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("JAX_PLATFORMS",None)
        subprocess.run([sys.executable,"-Bu","gpu/catalog.py",gas,str(lo),str(hi),"1.e-32"],
                       check=True,env=env)
        entries[gas] = json.loads(path.read_text())["metrics"]
    return entries


def stellar(temp):
    base = Path("work/db")
    w = fits.getdata(next(base.glob("WAVE*.fits")))/1.e4
    f = fits.getdata(next(base.glob(f"lte0{temp}*.fits")))
    return w,np.array(f,float)*w**2


def sample(band,nu,depths,final):
    from instruments import project
    y = np.column_stack(list(depths.values()))
    result = dict(names=list(depths))
    if band=="short":
        e = np.geomspace(1.12,2.865,12001)
        edges = np.stack([e[:-1],e[1:]])
        r = np.full(len(e)-1,700.)
    else:
        e = np.linspace(5.4,12.,661)
        edges = np.stack([e[:-1],e[1:]])
        r = np.minimum(160.,40.+24.*(edges.mean(0)-5.))
    result["edges"],result["R"] = edges,r
    settings = [("base",1.,4400)]
    if final:
        settings += [("wide",.85,4400),("narrow",1.15,4400)]
        if band=="short":
            settings.append(("cool",1.,4000))
    for name,factor,temp in settings:
        light = stellar(temp) if band=="short" else (np.array([4.,14.]),np.ones(2))
        result[name] = project(nu,y,edges,r*factor,order=3,illumination=light,smear=band=="short")
        if band=="short":
            b = 2.45+np.arange(28)*.015
            bins = np.stack([b[:-1],b[1:]])
            power = np.polyval([3.35,-41.9,95.5,536.,-240.],bins.mean(0))
            result["cam_edges"] = bins
            result["cam_"+name] = project(nu,y,bins,power*factor,order=40,
                                                illumination=light,smear=True)
    return result


def calculate(band,folder,entries,dest):
    import jax
    from exact import compare, SPECIES
    from grid import ROOT, geometry, wavenumber_grid, snapshot, OpaPremodit
    from forecast import read
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    data = read("isoMeans/fits.npz")|read("localChem/chemistry.npz")
    tags = ("uniform","COcap","COstep","COsector","CH4step","CH4sector","CH4power",
            "color","sulfurColor","noCO","noCH4","noNH3","noH2S","noSO2")
    states = {k:data[k+"_p"] for k in tags}
    lo,hi = ranges[band]
    def opacity(gas,nu):
        gas = "CO2" if gas=="CO2def" else gas
        path = folder/gas/"mdb.npz" if gas in entries else ROOT/(band+"Lines")/(gas+".npz")
        line = snapshot(gas,lo,hi,path)
        return OpaPremodit.from_snapshot(line,nu,auto_trange=(300.,1000.),diffmode=1,
              broadening_resolution=dict(mode="single",value=None),profile_kernel="real_space")
    for size,n in ((1048576,132),(2097152,264)):
        nu = wavenumber_grid(lo,hi,size,xsmode="premodit")[0]
        art = geometry(nu,n,top=1.e-10,bottom=10.)
        depth = compare(nu,art,SPECIES,states,float(data["cloud_bar"]),None,True,
                        isotope=True,opacity=opacity)
        spec = sample(band,nu,depth,n==264)
        if n==132:
            reference = spec
        del depth,art
        gc.collect()
    spec["coarse"] = reference["base"]
    if band=="short":
        spec["cam_coarse"] = reference["cam_base"]
    err = abs(spec["coarse"]-spec["base"])
    print("grid error ppm",dict(zip(tags,err.max(0))),flush=True)
    np.savez(dest.with_name("predictions.npz"),**spec)
    dest.with_name("catalog.json").write_text(json.dumps(entries,indent=2))
    dest.write_text(json.dumps(dict(summary="Other wavelength forecasts with two ExoJAX grids. Assess model transport before any visit access.",
                  metrics=dict(max_error=dict(value=err.max(),unit="ppm")))))


if __name__=="__main__":
    band = sys.argv[1]
    dest = Path(os.environ["MCEG_RESULT"])
    with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="wasp107-"+band+"-") as tmp:
        entries = prepare(band,Path(tmp))
        with Path("work/gpu/cuda.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            calculate(band,Path(tmp),entries,dest)
