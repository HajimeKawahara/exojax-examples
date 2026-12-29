"""Use the ExoGibbs atom counts for the fitted subset of molecules."""
import json
import os
from pathlib import Path
import sys

from exogibbs.api.equilibrium_grid import compute_physical_metal_mass_fraction
import jax
import numpy as np

from gibbs import GAS, chemsetup
from model import composition, GASES
from passbands import U
from retrieval import factors
from solve import best
from strata import INDEX


def shift(p,x,u,solar):
    from scipy.special import softmax
    co = x["C/O"]*solar["O"]/solar["C"]
    np.testing.assert_allclose(co,x["C"]/x["O"])
    h = np.column_stack((np.log10([x["C"],x["O"],co]).T,x["C/O"],
                         p[:,[3,4,5]],p[:,5]-p[:,4]))
    w = np.exp(u)
    mean = w.T@h
    inside = np.zeros_like(mean)
    between = np.zeros_like(mean)
    for t in np.unique(p[:,1]):
        i = p[:,1]==t
        a = w[i].sum(0)[:,None]
        m = softmax(u[i],axis=0).T@h[i]
        inside += .5*(a+a[1])*(m-m[1])
        between += .5*(m+m[1])*(a-a[1])
    np.testing.assert_allclose(mean-mean[1],inside+between,atol=1.e-10)
    return dict(keys="C O CO_ratio linear H2O CO2 CO CO_over_CO2",
                mean=mean.tolist(),within=inside.tolist(),temperature=between.tolist())


def run(*jobs,simulate=False):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    setup = chemsetup(silent=True)
    source = json.loads((U/"uEquilibrium3/equilibrium.json").read_text())
    solar = np.array(source["solar"])
    assert list(setup.elements)==source["elements"]
    np.testing.assert_allclose(setup.element_vector_reference,solar,rtol=1.e-10)
    gas = (*GASES,"CS2","H2","He")
    species = [setup.species.index("He1" if k=="He" else GAS[k]) for k in gas]
    cols = [setup.elements.index(k) for k in "HCOS"]
    matrix = np.asarray(setup.formula_matrix)[:,species]
    z = jax.jit(jax.vmap(lambda a:compute_physical_metal_mass_fraction(setup,a)))
    data = dict(solar=dict(zip("COS",solar[cols[1:]]/solar[cols[0]])))

    def count(p,bar):
        vmr = 10.**p[:,INDEX].T
        vmr[:7] *= factors(np.array([bar]),"SO2","step",285.e-6)
        _,h2,he = composition(vmr,np.zeros(len(vmr)))
        mix = np.vstack((vmr,h2,he))
        np.testing.assert_allclose(mix.sum(0),1.)
        assert np.min(h2)>.5
        atom = matrix@mix
        H,C,O,S = atom[cols]
        np.testing.assert_allclose(S,vmr[4]+vmr[6]+2*vmr[7])
        np.testing.assert_allclose(H,2*h2+2*vmr[0]+4*vmr[3]+3*vmr[5]+2*vmr[6])
        records = {"C/O":C/O,"Z":np.asarray(z(atom.T))}
        for k,v in zip("COS",(C,O,S)):
            records[k] = v/H/data["solar"][k]
        return records

    controls = {"Mix":best("uCrossLaw","noiseMix-fullCS2+loss285+limited").p}
    for c in ("ATMO","NEMESIS"):
        for m in ("fixed","box"):
            controls[c+m] = best("uSingBox","noiseMix-full"+c+m).p
    if not jobs:
        for law in ("Three","TwoScales","EqualHalf"):
            for case in ("off","ppb30","ppb70"):
                controls[law+"/"+case] = best("uWeakRetry","noise"+law+"-full"+case).p
        for t in ("frontCS@0","frontCS@30"):
            controls[t] = best("uPrune","noiseThree-full"+t).p
    shifts = {}
    for bar in (1.,1.e-5):
        table = count(np.stack(list(controls.values())),bar)
        group = {"fits":{k:{q:v[i] for q,v in table.items()} for i,k in enumerate(controls)}}
        for case in jobs:
            job,_,arg = case.partition("/")
            detail,_,noise = arg.partition("/")
            info = json.loads((U/job/"reference.json").read_text())
            assert info["model"]=="gas" or (simulate and info["model"] in ("noCH4","noCO","noCS2"))
            with np.load(U/job/"draws.npz") as a:
                x = count(a["p"],bar)
                w = np.exp(a["lw"])
                if detail:
                    p = a["p"]
                    methane = p[:,6]>=-6.
                    keep = a["take"]
                    pi = a["pi"][keep]
                    base = a["lw"]
                    if noise and job not in shifts:
                        from averaging import choices, columns, summarize
                        raw = columns(a["y"],False,False)
                        shifts[job] = {k:v for k,v,_ in choices(raw[:,:,:,0]-raw[:,:,:,1])}
                        check = json.loads((U/noise/"estimates.json").read_text())["entries"][job]["results"]
                        for k,v in shifts[job].items():
                            reference = [check[k+"-"+t]["log_z"] for t in ("native","means")]
                            np.testing.assert_allclose(summarize(base[:,:2]+v[:,None]).log_z+
                                info["log_z"][:2],reference,atol=1.e-6,rtol=0.)
                        for i,law in ((3,"Transfer"),(6,"Quoted")):
                            dx = base[:,i]-base[:,0]
                            np.testing.assert_allclose(summarize(base[:,:2]+dx[:,None]).log_weights,
                                base[:,i:i+2],atol=1.e-6,rtol=0.)
                            shifts[job][law] = dx
                        shifts[job]["Edge"] = np.zeros(len(keep))
            np.testing.assert_allclose(w.sum(0),1.)
            group[job] = {k:{q:np.quantile(v,[.16,.5,.84],weights=u,method="inverted_cdf").tolist()
                             for q,v in x.items()} for k,u in zip(info["labels"],w.T)}
            if detail:
                sys.path.insert(0,str(U/"depot/methods/two_phase_sampling"))
                from poisson_totals import estimate
                with np.load(U/detail/"weights.npz") as zfile:
                    assert str(zfile["source"])==job
                    np.testing.assert_array_equal(zfile["take"],keep)
                    names = [k for k in zfile if k.startswith(("add_","remove_"))]
                    logw = np.column_stack([zfile[k] for k in names])
                _,cov = estimate(logw+np.log(pi[:,None]),pi)
                labels = info["labels"][:2]+names
                weights = np.column_stack((w[:,:2],np.exp(logw)))
                np.testing.assert_allclose(weights.sum(0),1.)
                sd = np.r_[info["error"][:2],np.sqrt(cov.diagonal())]
                group["detail-"+job] = {k:dict(ratio=u@x["C/O"],above=u@methane,
                    ess=1./(u@u),peak=u.max(),sd=d) for k,u,d in zip(labels,weights.T,sd,strict=True)}
                if noise:
                    for law,change in shifts[job].items():
                        mass = np.column_stack((base[:,:2],logw))+change[:,None]
                        estimate_mix = summarize(mass)
                        u = estimate_mix.log_weights
                        full = np.exp(u[:,0])
                        if simulate and bar==1.:
                            assert len(jobs)==1 and detail==job[:-3]+"Clean"
                            if law=="Mix":
                                np.savez(out.with_name("draws.npz"),take=keep,ratio=x["C/O"],
                                         shift=change,transfer=base[:,4]-base[:,1])
                        if detail==job[:-3]+"Carbon":
                            cols3 = [0,1,2+names.index("add_CO")]
                            group["shift-"+law+"-"+job] = shift(p,x,u[:,cols3],data["solar"])
                        _,cov = estimate(mass+np.log(pi[:,None]),pi)
                        fields = dict(ratio=np.exp(u).T@x["C/O"],above=np.exp(u).T@methane,
                            ess=estimate_mix.ess,peak=estimate_mix.peak,sd=np.sqrt(cov.diagonal()),
                            kl=full@(u[:,0:1]-u))
                        group[law+"-"+job] = {k:{q:v[i] for q,v in fields.items()}
                            for i,k in enumerate(["native","means"]+names)}
        data[str(bar)] = group
    out.with_name("elements.json").write_text(json.dumps(data))
    out.write_text(json.dumps(dict(summary="ExoGibbs atom counts for fitted gas species only. Element ratios refer to the FastChem reference vector.")))


if __name__=="__main__":
    flag = sys.argv[-1]=="lines"
    run(*sys.argv[1:-1 if flag else None],simulate=flag)
