"""Check weak CO mixing proxies in the 296 K H2 experiment before extrapolating."""

import re
from subprocess import check_output

import numpy as np
import pandas as pd
from scipy.constants import Boltzmann,c

from catalog import CO,carbon_monoxide,partition,strengths
from co_rates import table
from exojax.utils.constants import hcperk

T = 296.


def measured():
    # Esteki (2016), Tables 6-4 and 6-5. Keep both reductions of the
    # same lab spectra separate. Dashes denote unreported coefficients.
    s = check_output(["pdftotext","-layout","-f","101","-l","127","data/Esteki2016.pdf","-"],text=True)
    s = s.split("Table 6-4. Retrieved experimental")[1].split("Figure 6.4.")[0]
    for raw in s.splitlines():
        z = raw.split()
        if not z or not re.fullmatch("[PR][0-9]+",z[0]):
            continue
        k = int(z[1])
        def value(i):
            return float(z[i].split("(")[0].rstrip(".")) if z[i]!="─" else np.nan
        if k<0:
            z.insert(2,"─")
        if k==24:
            z.extend(["─"]*3)
        assert len(z)==10
        yield dict(m=k,listed=value(2),voigt=value(6),sdv=value(9))


def rotation(d):
    theta = np.loadtxt(CO+".states.bz2",usecols=4,dtype=int)
    lines = d[(theta[d.l-1]==0)&(theta[d.u-1]==2)&(d.jl<=40)].copy()
    lines["m"] = np.where(lines.ju>lines.jl,lines.ju,-lines.jl)
    lines["S"] = strengths(T,lines.A.values,lines.g.values,lines.nu.values,lines.el.values,partition(CO))
    return lines.sort_values("jl")


def couplings(lines):
    # Use a single lower rotational ladder within each branch. The
    # rates are population rates, so the coherence scale is left free.
    j = lines.jl.to_numpy()
    e = lines.el.to_numpy()
    rho = (2*j+1)*np.exp(-e*hcperk/T)
    a,b = np.tril_indices(len(j),-1)
    a,b = a[j[a]-j[b]<=16],b[j[a]-j[b]<=16]
    t,d = table()
    rate = [np.interp(T,t,row) for row in d[j[a],j[a]-j[b]]]
    factor = 101325./(Boltzmann*T)*1.e-6/(2*np.pi*c*100.)
    down = factor*np.array(rate)*np.sqrt(rho[a]/rho[b])
    # Exponential power gap law, thesis Eq. 6.3 and Table 6-6.
    gap = e[a]-e[b]
    up = .02031*(gap/1.9225)**(-.2304)*np.exp(-1.1903*gap*hcperk/T)
    for name,k in [("yang",down),("gap",up*np.sqrt(rho[b]/rho[a]))]:
        w = np.zeros((len(j),len(j)))
        w[a,b] = -k
        yield name,w+w.T


def weak(lines,w):
    nu,s = lines.nu.values,lines.S.values
    diff = nu[:,None]-nu[None,:]
    np.fill_diagonal(diff,1.)
    y = 2.*(w/diff)@np.sqrt(s)/np.sqrt(s)
    # Verify the sign and normalization against complex residues.
    eps = .0001
    poles,v = np.linalg.eig(np.diag(nu)-1j*eps*w)
    v = v[:,abs(nu[:,None]-poles).argmin(axis=1)]
    residue = (np.sqrt(s)@v)*np.linalg.solve(v,np.sqrt(s))
    use = lines.jl<=24
    np.testing.assert_allclose((-residue.imag/s/eps)[use],y[use],atol=2.e-6)
    return y


def report(d):
    for sample,subset in [("checked",d.m.lt(0)|(d.position_error.abs()<.01)),("labels",d.m!=0)]:
        for method in ["voigt","sdv"]:
            for model in ["yang","gap"]:
                for key,branch in [("P",d.m<0),("R",d.m>0),("all",d.m!=0)]:
                    use = subset&np.isfinite(d[method])
                    train = use&(~branch if key!="all" else branch)
                    test = use&branch
                    x,y = d[model].values,d[method].values
                    coef = x[train]@y[train]/(x[train]@x[train])
                    a = np.clip(coef,0.,1.)
                    def rms(scale):
                        return np.sqrt(np.mean((y[test]-scale*x[test])**2))
                    yield dict(sample=sample,profile=method,model=model,test=key,n=train.sum(),
                               held=test.sum(),free=coef,beta=a,zero=rms(0.),fitted=rms(a),
                               full=rms(1.),nominal=rms(.56),matched=(x[test]*y[test]>0.).sum())


if __name__=="__main__":
    result = []
    lines = rotation(carbon_monoxide())
    for _,g in lines.groupby(lines.m>0):
        result.append(g.assign(**{key:weak(g,w) for key,w in couplings(g)}))
    lab = pd.DataFrame(measured())
    assert len(lab)==48 and lab.m.is_unique
    d = lab.merge(pd.concat(result),on="m",validate="1:1")
    assert len(d)==len(lab)
    d["position_error"] = d.listed-d.nu
    print(d.loc[abs(d.position_error)>.01,["m","position_error"]])
    out = pd.DataFrame(report(d))
    print(out[out["sample"]=="checked"].round(6).to_string(index=False))
    out.to_csv("co_lab.csv",index=False,float_format="%.10g")
    d[["m","position_error","yang","gap"]].to_csv("co_lab_lines.csv",index=False,float_format="%.10g")
