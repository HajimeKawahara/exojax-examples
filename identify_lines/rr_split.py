"""Extract the isolated outer nod beams of the 2020 Luhman pair in RRISA."""

from io import BytesIO
import sys
import tarfile

from astropy.io import fits
import numpy as np
import pandas as pd

from rr_register import C

X = np.arange(100)


def spatial(z,w,centers):
    v = C*np.log(w)
    use = (v>v[0]+150)&(v<v[-1]-150)
    for t in centers:
        use &= abs(v-C*np.log(t))>130
    p = np.nanmedian(z[:,use],axis=1)
    p = np.nan_to_num(p)
    # The inner positive and negative beams overlap. The other two are
    # isolated and their centroids are determined without the test windows.
    i,j = np.argmax(p[:33]),54+np.argmin(p[54:])
    return p,i,j


def extract(z,var,profile,center,radius):
    ix = abs(X-center)<=radius
    valid = np.isfinite(z[ix]+var[ix])&(var[ix]>0)
    weight = np.abs(profile[ix])
    support = (valid.T@weight)/weight.sum()
    def combine(a):
        return np.where(support>.85,np.sum(np.where(valid,a[ix],0.),axis=0)/support.clip(.1),np.nan)
    return np.sign(profile[center])*combine(z),combine(var)/support.clip(.1)


def split(path,spec,orders,centers,radius):
    out = np.stack([spec.copy(),spec.copy()])
    rows,data = [],{}
    with tarfile.open(path) as archive:
        for file in archive:
            if not file.name.endswith((".spec2d.fits",".var2d.fits")):
                continue
            assert file.isfile() and file.size<50_000_000
            band = file.name[3]
            start = {"K":71,"H":98}[band]
            z = fits.getdata(BytesIO(archive.extractfile(file).read()))
            if file.name.endswith(".spec2d.fits"):
                data[band] = z
                continue
            assert z.shape==data[band].shape
            for i,m in enumerate(orders):
                if not start<=m<start+len(z):
                    continue
                f = data[band][m-start]
                wave,_,_,orig,_,star,estar,vega,cont = spec[i]
                p,a,b = spatial(f,wave,centers)
                row = dict(order=m,positive=a,negative=b,separation=b-a)
                for j,k in enumerate((a,b)):
                    signal,err = extract(f,z[m-start],p,k,radius)
                    with np.errstate(divide="ignore",invalid="ignore"):
                        val = signal*vega/star
                        noise = err*(vega/star)**2+estar*(val/star)**2
                        out[j,i,1],out[j,i,2] = val,noise
                        out[j,i,3],out[j,i,4] = signal,err
                        out[j,i,8] = cont*(signal/orig)
                        row["sn"+str(j)] = np.nanmedian(val/np.sqrt(noise))
                    # Wing sample at the aperture edge facing the other beam.
                    row["wing"+str(j)] = p[k+radius*(1-2*j)]/p[k]
                rows.append(row)
    assert len(rows)==len(orders)
    return out,rows


if __name__=="__main__":
    tag,radius = sys.argv[1:]
    source = np.load("data/rrFeb.npz")
    orders = source["orders"]
    log = pd.read_csv("mceg/evidence/rrFeb_archive.csv")
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    details,metadata,data = [],[],[]
    for row,s in zip(log.to_dict("records"),source["spectra"]):
        pair,trace = split("data/rrisa/"+row["file"],s,orders,centers,int(radius))
        for side,z in zip(["positive","negative"],pair):
            metadata.append(dict(row,file=row["file"]+"."+side))
            data.append(z)
        details.extend(dict(r,file=row["file"]) for r in trace)
        print(row["file"],len(trace),flush=True)
    pd.DataFrame(details).to_csv(tag+"_trace.csv",index=False,float_format="%.9g")
    pd.DataFrame(metadata).to_csv(tag+"_archive.csv",index=False,float_format="%.12g")
    np.savez_compressed(tag+".npz",orders=orders,fields=source["fields"],spectra=data)
