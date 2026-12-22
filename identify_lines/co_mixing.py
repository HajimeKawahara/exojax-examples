"""Transfer a CO line-mixing shape across three overtone heads as a sensitivity test."""

import sys

import numpy as np
import pandas as pd
from scipy.special import voigt_profile,wofz

from exojax.utils.constants import Patm,hcperk
from k_column import CO,MMW,diatomic
from k_heads import C,SOURCE,ArtEmisPure,integrate,rings,convolve_rigid_rotation,ld_kipping,score
from opacity import line_parameters


def coupling(d,t):
    # CO self-collision proxy, Bendana et al. (2019), doi:10.1016/j.jqsrt.2019.106636.
    # See also UCLA thesis qt2h41p3k8, Eqs. 4.4-4.5 and Table 4.1.
    # The H2 and He off-diagonal elements at these J are unknown here.
    e = d.el.to_numpy()*hcperk/t
    rho = (2*d.jl.to_numpy()+1)*np.exp(-e)
    a = .00152*(1500./t)**1.28*((1+2*e/.51)/(1+2*e))**2
    up = np.triu(a[:,None]*np.exp(-5.21*(e[None,:]-e[:,None])),1)
    # Rates have the initial level in the row. Work in the symmetric
    # detailed-balance representation with negative off-diagonals.
    rate = up+(up*rho[:,None]/rho[None,:]).T
    sym = rate*np.sqrt(rho[:,None]/rho[None,:])
    np.testing.assert_allclose(sym,sym.T,atol=1.e-15)
    return -sym


def profile(x,nu,s,sigma,W):
    # Diagonalize once, then convolve each pole with a common Doppler
    # Gaussian. Complex residues are needed to retain the dispersion.
    h = np.diag(nu)-1j*W
    poles,v = np.linalg.eig(h)
    a = np.sqrt(s)
    weights = (a@v)*np.linalg.solve(v,a)
    np.testing.assert_allclose(weights.sum()/s.sum(),1.,atol=1.e-10)
    assert poles.imag.max()<0.
    z = (x[:,None]-poles)/(sigma*np.sqrt(2.))
    xs = np.real(wofz(z)@weights)/(sigma*np.sqrt(2*np.pi))
    assert xs.min()>=0.
    return xs


def changes(x,t,p,units,coef=1.,hydrogen=False):
    d,_ = diatomic(CO,x)
    d = d[(d.ju==d.jl+1)&d.jl.between(42,58)]
    out = {name:np.zeros((len(t),len(x))) for name in
           ["mix","weak_mix","strong_mix","narrow","wide"]}
    if hydrogen:
        from co_rates import h2_shape
        out.update({k:np.zeros_like(out["mix"]) for k in
                    ("h2","h2_flat","h2_weak","h2_strong","h2_raw")})
    diagnostics = []
    for v,head in enumerate([4360.1013,4305.4132,4250.8699]):
        if head<x[0]-10 or head>x[-1]+14:
            continue
        lines = d[d.nu.between(head-4,head+.01)].sort_values("jl")
        np.testing.assert_array_equal(lines.jl,np.arange(42,59))
        assert lines.S.min()>=1.e-24
        u,s,sigma,gamma = line_parameters(lines,CO,t,p)
        select = (x>u.min()-10)&(x<u.max()+10)
        wave = x[select]
        dx = wave[:,None]-u
        for i,T in enumerate(t):
            g = gamma[i]
            sig = sigma[i].mean()
            matrix = np.diag(g)
            off = coupling(lines,T)*p[i]/Patm*coef
            strength = s[i]
            diag = voigt_profile(dx,sig,g)@strength
            check = profile(wave,u,strength,sig,matrix)
            np.testing.assert_allclose(check,diag,rtol=1.e-9,atol=1.e-45)
            # Preserve the original per-line Doppler widths and wing limits
            # in the reference. Apply only the local ratio of profiles.
            ref = (voigt_profile(dx,sigma[i],g)*(abs(dx)<10))@strength
            radius = np.linalg.eigvalsh(-off/np.sqrt(g[:,None]*g[None,:]))[-1]
            assert 2*radius<1.
            row = dict(vlower=v,pressure=p[i],temperature=T,ratio=radius,
                       spread=np.ptp(sigma[i])/sig)
            if hydrogen:
                trend,record = h2_shape(lines,g,T,p[i],off)
                flat,_ = h2_shape(lines,g,T,p[i],off,False)
                row.update(record)
                for label,rates in [("h2",trend),("h2_flat",flat),("h2_raw",trend/record["factor"]),
                                    ("h2_weak",.5*trend),
                                    ("h2_strong",2.*trend)]:
                    assert np.linalg.eigvalsh(matrix+rates).min()>0.
                    xs = profile(wave,u,strength,sig,matrix+rates)
                    out[label][i,select] += units[i]*ref*(xs/diag-1.)
                    row[label] = np.max(abs(xs-diag))/np.max(diag)
            if i==np.argmin(abs(p-2.)):
                # Independently average the Lorentz matrix inverse over
                # molecular velocities on both sides of the head.
                shifts,w = np.polynomial.hermite.hermgauss(32)
                test = head+np.array([-.8,-.1,0.,.3])
                a = np.sqrt(strength)
                vgrid = test[:,None]-shifts*sig*np.sqrt(2.)
                M = vgrid[:,:,None,None]*np.eye(len(u))-np.diag(u)+1j*(matrix+off)
                direct = -np.imag(a@np.linalg.inv(M)@a)@w/np.pi**1.5
                np.testing.assert_allclose(profile(test,u,strength,sig,matrix+off),direct,rtol=1.e-7,atol=0.)
            for label,a in [("weak_mix",.5),("mix",1.),("strong_mix",2.),("narrow",.75),("wide",1.25)]:
                if "mix" in label:
                    xs = profile(wave,u,strength,sig,matrix+a*off)
                else:
                    xs = voigt_profile(dx,sig,g*a)@strength
                out[label][i,select] += units[i]*ref*(xs/diag-1.)
                row[label] = np.max(abs(xs-diag))/np.max(diag)
            diagnostics.append(row)
    assert diagnostics
    return out,diagnostics


def spectra(c,z):
    x,t,p = z["grid"],z["temp"],z["pressure"]
    art = ArtEmisPure(.003,40.,len(t),nu_grid=x,nstream=24)
    _,_,logg,_,_,co,*_,spin,a,b = SOURCE[c]
    units = np.asarray(art.opacity_profile_xs(np.ones((len(t),1)),np.ones(len(t)),MMW,10**logg))
    diff,audit = changes(x,t,p,units*10**co)
    tau = sum(z[k] for k in ("cia","cloud","water","co","ch4","nh3","hf"))
    step = C*np.log(x[1]/x[0])
    kernel = rings(art.mus,art.weights,step,spin)
    vel = np.arange(-int(50/step),int(50/step)+1)*step
    results = {}
    for key,y in [("disk",0.),*diff.items()]:
        assert (z["co"]+y).min()>=-1.e-10
        intensity = np.asarray(art.run_intensity(tau+y,t))
        disk = integrate(intensity,kernel)
        flux = (2*art.mus*art.weights)@intensity
        if key=="disk":
            scale = np.quantile(disk,.8)
        results[key] = disk[::-1]/scale
        results["ld_"+key] = np.asarray(convolve_rigid_rotation(flux,vel,spin,*ld_kipping(a,b)))[::-1]/scale
    return C*np.log(1.e4/x[::-1]),results,audit


if __name__=="__main__":
    name,tag,order = sys.argv[1:]
    m = int(order)
    status,results = [],[]
    for c in "AB":
        grid,f,audit = spectra(c,dict(np.load(f"data/{tag}_{c}.npz")))
        status.extend(dict(component=c,**r) for r in audit)
        np.savez_compressed(f"{name}_{c}.npz",grid=grid,**f)
        for free in (False,True):
            results.append(score(c,m,grid,f,free))
        print(c,m,len(audit),flush=True)
    for k,rows in zip(("fits","scores","samples"),zip(*results)):
        pd.concat(rows).to_csv(name+"_"+k+".csv",index=False,float_format="%.11g")
    pd.DataFrame(status).to_csv(name+"_rates.csv",index=False,float_format="%.11g")
