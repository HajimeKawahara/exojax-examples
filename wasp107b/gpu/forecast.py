"""Build conditional forecasts using only the admitted means and forward calculations."""
import numpy as np
from scipy.linalg import cholesky, cho_solve

from observations import Conditional, inputs, means, target_mask, total
from noise import chunks
from pathlib import Path

ROOT = Path("work/gpu")
NOISE = ("correlated","base","formal","broad","ld","narrow","diagonal")
MODELS = {
    "CO": ("uniform","COcap","COsector","COstep","sulfurColor","noCO","null","smooth"),
    "CH4": ("CH4step","CH4sector","uniform","CH4power","sulfurColor","noCH4","null","smooth")
}


def read(path):
    return dict(np.load(ROOT/path))


def alternatives(gas, exact, pilot, preview=False):
    """One-at-a-time changes, applied as translations to every fixed forecast."""
    ref = read("means/fits.npz")
    stress = read("stress/fits.npz")
    curve = read("curveMeans/profiles.npz")
    other = {} if pilot else read("blend2/deltas.npz")
    key = MODELS[gas][0]
    shift = {"zero":np.zeros_like(exact[key])}
    for v in ("correlated","formal","broad","ld","spot","partial","gradient","strict","guard",
              "fixed","floating","ip_full","ip_outside","ip_quarter","ip_hot","ip_cool",
              "ip_red","ip_blue","ip_wide","ip_narrow","ip_plus","ip_minus","ip_static"):
        shift[v] = stress[v+"_y"]-stress["base_y"]
    shift["cloud"] = ref["color_y"]-ref["uniform_y"]
    for k,x in other.items():
        if k.startswith(key+"_") or (k.startswith("uniform_") and k.split("_")[1] not in ("MM","isotopes")):
            if k.endswith("_isotopes"):
                continue
            # At 10^-6 OCS alone costs ~96 in the linearly refitted training
            # deviance. Retain it as a blend stress along with lower abundances.
            if k.endswith("4") and any(t in k for t in ("OCS","C2H2","HCN")):
                continue
            shift[k] = x
    for name in ("T_mbar_K",gas):
        for sign in (-1,1):
            k = f"{name}_{sign}_1.0"
            if k in curve:
                shift[k] = curve[k][15:]-curve["reference_y"]
    if not pilot:
        iso = read("isoMeans/fits.npz")
        shift["principal"] = ref[key+"_y"]-iso[key+"_y"]
        for k,v in iso.items():
            if k.startswith("ratio") and k.endswith("_y"):
                shift[k[:-2]] = v-iso["uniform_y"]
        cal = read("calibrated/calibration.npz")
        idx = list(cal["names"]).index(key)
        for v in cal["variants"][1:]:
            shift["direct_"+v] = cal[v][:,idx]-cal["base"][:,idx]
        other_grid = iso[key+"_y"] if preview else read("superfineIso/depths.npz")[key]
        shift["numerical"] = other_grid-exact[key]
    return shift


def smooth_control(g,contribution):
    b = g["b"]
    compressed = b@contribution
    smooth = np.zeros_like(contribution)
    for det in (False,True):
        rows,cols = (g["bwave"]>3.77)==det,g["d"]==det
        for i in range(compressed.shape[1]):
            smooth[cols,i] = np.interp(g["wave"][cols],g["bwave"][rows],compressed[rows,i])
    smooth += b.T@cho_solve((cholesky(b@b.T,lower=True),True),compressed-b@smooth)
    np.testing.assert_allclose(b@smooth,compressed,atol=2.e-8)
    return smooth


def nulls(g,c,model,contribution):
    """Two controls reproducing every training mean, including partially observed bins."""
    b = g["b"]
    v = c@b.T
    null = v@cho_solve((cholesky(b@v,lower=True),True),b@contribution)
    smooth = smooth_control(g,contribution[:,None])[:,0]
    result = np.array([null,smooth])-contribution+model
    np.testing.assert_allclose(b@(result-model).T,0.,atol=2.e-8)
    return result


def tangent(g,c,jac):
    """Local Gaussian propagation of fitted parameters, including mass and stellar radius."""
    obs = means(g,c)
    design = obs.white(obs.observe(jac))
    prior = np.zeros((2,design.shape[1]))
    prior[0,10],prior[1,11] = 1./.005,1./.02
    u,s,v = np.linalg.svd(np.vstack([design,prior]),full_matrices=False)
    assert s[-1] > s[0]*1.e-12
    return v.T/s


def omissions(gas,shifts,jac,pilot):
    """Differential spectra for two controls at the same underlying physical states."""
    if pilot:
        return np.column_stack(list(shifts.values())),jac
    values = read("controls/null.npz")
    cal = read("calibrated/calibration.npz")
    idx = list(cal["names"]).index(MODELS[gas][0]+"_without_"+gas)
    off = {}
    for k,y in shifts.items():
        name = gas+"_"+k
        if k.startswith("direct_"):
            off[k] = cal[k[7:]][:,idx]-cal["base"][:,idx]
        elif k=="principal" or k.startswith("ratio"):
            off[k] = values[name]
        elif name in values:
            base = "reference" if k.endswith("_1.0") else "base"
            off[k] = values[name]-values[gas+"_"+base]
        elif (k.endswith("_MM") and gas=="CH4") or k.endswith("_broad_"+gas):
            off[k] = np.zeros_like(y)
        else:
            off[k] = y
    return np.column_stack(list(off.values())),values[gas+"_jac"]


def halves(wave,line):
    out = np.zeros_like(wave)
    for group in np.unique(np.floor(wave/.02)):
        ix = np.flatnonzero(np.floor(wave/.02)==group)
        n = len(ix)//2
        if n:
            order = ix[np.argsort(line[ix])]
            out[order[:n]],out[order[-n:]] = -1.,1.
    return out


def time_check(x,axes):
    """Rescale a separate conditional noise scenario using time residuals only."""
    g = inputs()
    c = total(g,NOISE[0])
    data = dict(np.load("work/noise2/scores.npz"))
    cond = Conditional(g,c,x["mask"])
    obs = axes@x["w"]
    op = -(obs@cond.gain)@g["b"]
    op[:,x["mask"]] += obs
    np.testing.assert_allclose(((op@c)*op).sum(1),1.,atol=2.e-8)
    extra = ((op@(c-g["cov"]))*op).sum(1)+((op@data["shared"])**2).sum(1)
    scores = op@data["score"]
    scales = {str(k):np.sqrt((chunks(scores,k)**2).sum(1)+extra) for k in (1,10,20,40,80)}
    # No deflation. The same factor scales all signal and control axes.
    factor = max(1.,float(np.max(list(scales.values()))))
    x["variants"] = np.append(x["variants"],"temporal")
    for k in ("cov","raw","modes","shifts","loc","off"):
        power = 2 if k in ("cov","raw") else int(k=="modes")
        x[k] = np.concatenate([x[k],x[k][:1]*factor**power])
    return dict(factor=factor,rms={k:v.tolist() for k,v in scales.items()})


def forecasts(gas,pilot=False,preview=False):
    g = inputs()
    mask = target_mask(g,gas)
    ref = Conditional(g,total(g,NOISE[0]),mask)
    w = ref.whitener
    names = MODELS[gas]
    key = names[0]
    if pilot:
        data = read("means/fits.npz")
        y = {k[:-2]:v for k,v in data.items() if k.endswith("_y")}
        y[key+"_without_"+gas] = data[key+"_without_"+gas]
        y["COcap"] = read("curveMeans/profiles.npz")["CO_step_0.2_y"]
        y["sulfurColor"] = read("localChem/chemistry.npz")["sulfurColor_y"]
    else:
        y = read("fineIso/depths.npz")
    center = ref.mean(y[key])
    gas_vector = y[key]-y[key+"_without_"+gas]
    # Reference data coordinates are fixed even when the covariance changes.
    shifts = alternatives(gas,y,pilot,preview)
    delta = np.column_stack(list(shifts.values()))
    jac = (read("responses/jacobian.npz")[key+"_jac"] if pilot
           else read("isoMeans/fits.npz")[key+"_native_jac"])
    off,jo = omissions(gas,shifts,jac,pilot)
    null_shifts = [off,off+smooth_control(g,delta-off)]
    jacobians = [jac,jo,jo+smooth_control(g,jac-jo)]
    A = np.array([y[k] for k in names[:-2]])
    locs,covs,changes,raw,loading,translations = [],[],[],[],[],[]
    for name in NOISE:
        c = total(g,name)
        cond = Conditional(g,c,mask)
        controls = nulls(g,c,y[key],gas_vector)
        forecasts = np.vstack([A,controls])
        m = (cond.mean(forecasts[0])-center)[:,None]+cond.project((forecasts-forecasts[0]).T)
        factor = tangent(g,c,jac)
        modes = np.stack([w@cond.project(mat)@factor for mat in jacobians])
        j = modes[0]
        noise = w@cond.cov@w.T
        np.testing.assert_allclose(m[:,-2]+center,cond.mean(y[key]-gas_vector),atol=1.e-7,rtol=0.)
        if name==NOISE[0]:
            np.testing.assert_allclose(noise,np.eye(len(w)),atol=1.e-8)
        covs.append(noise+j@j.T)
        raw.append(noise)
        loading.append(modes)
        translations.append(np.stack([(w@cond.project(mat)).T for mat in null_shifts]))
        locs.append((w@m).T)
        changes.append((w@cond.project(delta)).T)
    wave = g["wave"][mask]
    groups = halves(wave,gas_vector[mask])
    # Signed sum in detector space, mapped to the nondegenerate conditional subspace.
    baseline = np.linalg.lstsq(w.T,groups,rcond=1.e-12)[0]
    off = [np.interp(g["wave"]*np.exp(v/299792.458),g["wave"],gas_vector)
           for v in (-360.,360.)]
    return dict(gas=gas,names=np.array(names),variants=np.array(NOISE),mask=mask,w=w,center=center,
                shift_names=np.array(list(shifts)),shifts=np.array(changes),loc=np.array(locs),
                cov=np.array(covs),raw=np.array(raw),modes=np.array(loading),off=np.array(translations),
                baseline=baseline,groups=groups,
                strength=gas_vector,offsets=w@ref.project(np.column_stack(off)))
