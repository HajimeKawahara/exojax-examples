"""Compare individual water positions with matched shifts of control lines."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from crowding import local_modes
from exojax.utils.information import orthramp_gaussian
from opacity import water_lines
from t6 import C, velocity
from t6_blends import Column, background, calibrate, changes, depth, full, opacity, source, train

SITES = {102:[(1.75665,282830,263933)],100:[(1.78675,289313,258019)],
         87:[(2.0574958,282830,313757),(2.05458,289313,307738)]}


def controls(lines,ref,centers,wave):
    use = (lines.degree>=8)&(lines.error<.005)&(abs(lines.du-lines.dl)<.005)
    use &= lines.S.between(.4*ref.S,2.5*ref.S)&(abs(lines.el-ref.el)<2800.)
    use &= (1.e4/lines.nu).between(wave.min()+.0006,wave.max()-.0006)
    seen = list(centers)
    for r in lines[use].sort_values("nu").itertuples():
        t = 1.e4/r.nu
        if np.min(abs(C*np.log(t/np.array(seen))))>110.:
            seen.append(t)
            yield t,r


def test(o,fit,data,bobcat,synthetic,row,t,line,target,shift):
    a = o.lines.loc[[line.Index]]
    old = o.absorption(a)
    trial = {"omit":-old}
    for label,step in [("forward",shift),("reverse",-shift)]:
        trial[label] = o.absorption(a.assign(nu=a.nu+step))-old
    if target:
        for step in (.5,1.5):
            trial[str(step)] = o.absorption(a.assign(nu=a.nu+step*shift))-old
    models = np.column_stack([o.response(d) for d in trial.values()])
    # The unbroadened reference supplies a separate check of its line list.
    v0 = C*np.log(o.grid/line.nu)
    if v0.min()>-100. or v0.max()<100.:
        assert not target
        return
    win = abs(v0)<30.
    y = np.log(np.interp(1.e4/o.grid,*bobcat))-synthetic
    modes = np.c_[np.ones(len(v0)),v0/30.,np.gradient(synthetic,v0)]
    change = np.log1p(models)
    predicted = np.stack([np.interp(v0+row["dv"],v0,c) for c in change.T],axis=1)
    residual = np.c_[y,y[:,None]-predicted][win]
    residual -= modes[win]@np.linalg.lstsq(modes[win],residual,rcond=None)[0]
    scatter = np.mean(residual**2,axis=0)**.5
    good,ref,r,sigma,whiten,diag,response = fit
    v = velocity(data[0],t,diag["rv"])
    mask = good&(abs(v)<=50.)
    if mask.sum()<12:
        return
    tr = whiten(mask)
    controls = tr(np.c_[ref,ref*v/50.,np.gradient(ref,v)])
    def design(matrix):
        return tr(np.stack([response(o,c) for c in matrix.T],axis=1))
    h = design(models)
    local,selected = local_modes(o,(t,line.u,line.l))
    # Include the target's small line-shape uncertainties in both models.
    nuisance = design(local)
    for scale in [0.,1.,3.]:
        out = orthramp_gaussian(tr(r),controls,h,np.ones(mask.sum()),gaussian_modes=scale*nuisance)
        for j,label in enumerate(trial):
            q = float(out["q"][j])
            score = float(out["score"][j])
            yield dict(teff=row["teff"],target=target,t=t,u=line.u,l=line.l,nu=line.nu,
                       strength=line.S,el=line.el,shift=shift,change=label,
                       rms=scatter[0],test_rms=scatter[j+1],scale=scale,lines=len(selected),
                       pixels=mask.sum(),core=(mask&(abs(v)<6.)).sum(),norm=q**.5,
                       gain=2*score-q,amplitude=score/q if q else np.nan)


def run(m):
    o = Column(background(m,"A",1050.))
    o.m = m
    z = o.bg
    z["ch4"] = 1.e-6*opacity(o,"CH4")
    z["current"] = full(o,"NH3")
    sulfur = 25.*depth(o,None)
    z["cia"] = z["cia"]+sulfur
    model = source(o)
    lines = water_lines(o.grid,z["cutoff"],z["wings"])
    sites = SITES[m]
    centers = np.r_[pd.read_csv("table4.csv").rest_um,[s[0] for s in sites]]
    with ZipFile("data/tannock.zip") as archive:
        file, = [f for f in archive.namelist() if f.endswith(f"order_{m:03}.txt")]
        data = np.loadtxt(archive.open(file),delimiter=",",unpack=True)
        for teff in (1000,1100):
            b = np.loadtxt(archive.open(f"Bobcat_Alternate_A_Model_teff{teff}logg5.txt"))[::-1].T
            fit = calibrate(data,b,centers)
            row,_ = train(o,teff,b,centers,"current",model)
            changes(o,row,sulfur,None,{sites[0][1]:0.})
            temp = [row[f"T{i}"] for i in range(7)]
            x = np.r_[np.log([row["water"]/500.,row["methane"]/300.,row["ammonia"]/10.]),
                      row["dv"],np.log(np.diff([400.,*temp])/100.)]
            synthetic = np.asarray(model[0](x,z["current"]))
            for t,u,l in sites:
                line, = lines[(lines.u==u)&(lines.l==l)].itertuples()
                shift = line.du-line.dl
                subset = list(controls(lines,line,centers,data[0]))
                print(teff,t,u,len(subset),flush=True)
                for center,ref in [(t,line),*subset]:
                    for result in test(o,fit,data,b,synthetic,row,center,ref,ref.Index==line.Index,shift):
                        yield dict(site=t,**result)


if __name__=="__main__":
    m = int(sys.argv[1])
    rows = pd.DataFrame(run(m))
    assert np.isfinite(rows[["rms","test_rms","gain","norm"]]).all().all()
    assert (rows.norm>1.e-6).all()
    rows.to_csv(f"t6_checked{m}.csv",index=False,float_format="%.11g")
    print(rows.query("target and scale==1").round(5).to_string(index=False))
