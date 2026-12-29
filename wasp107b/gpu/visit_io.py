"""Read reduced transit spectra in physical units without clipping their signal."""
from collections import Counter
from io import BytesIO
import re

import numpy as np

from visits import BANDS


def rows(data,band):
    if data.startswith(b"SIMPLE  "):
        from astropy.table import Table
        t = Table.read(BytesIO(data),format="fits")
        return np.column_stack([t[k] for k in t.colnames if t[k].dtype.kind in "fi"])
    lines = data.decode("utf-8-sig").replace("−","-").splitlines()
    parsed = []
    for line in lines:
        if not line.strip() or line.lstrip().startswith(("#","%","!")):
            continue
        labels = [k for k in BANDS if k.lower() in line.lower()]
        if labels and band not in labels:
            continue
        fields = re.split(r"[\s,;|]+",line.split("#")[0].strip())
        values = []
        for v in fields:
            try:
                values.append(float(v.replace("D","e")))
            except ValueError:
                if v in ("--","NA","null"):
                    values.append(np.nan)
        if len(values)>=3:
            parsed.append(values)
    counts = Counter(map(len,parsed))
    n,count = counts.most_common(1)[0]
    assert count>=15 and count>=len(parsed)-2,counts
    return np.array([r for r in parsed if len(r)==n])


def support(t,band):
    """Choose centers by spectral coverage and ordering only."""
    lo,hi = BANDS[band][:2]
    n = round((hi-lo)/.015)
    for j,col in enumerate(t.T):
        idx = np.flatnonzero((col>=lo-.01)&(col<=hi+.01))
        if len(idx)<15 or np.ptp(col[idx])<.75*(hi-lo):
            continue
        w = col.copy()
        last = j
        if j+1<t.shape[1]:
            q = t[:,j+1]
            adjacent = np.nanmax(abs(q[idx[:-1]]-w[idx[1:]]))<.0002
            # Stacked grism tables restart wavelength at the second filter.
            grism = band.startswith("F") and np.allclose(q[idx]-w[idx],.015,rtol=0.,atol=.0002)
            if (adjacent or grism) and np.all(q[idx]>w[idx]):
                w = .5*(w+q)
                last += 1
        if band.startswith("F"):
            target = lo+.015*(.5+np.arange(n))
            found = []
            # Combined NIRCam spectra can have the same four centers in both
            # visits. Split at a return to shorter wavelengths before matching.
            valid = np.flatnonzero(np.isfinite(w))
            for ix in np.split(valid,np.where(np.diff(w[valid])<=0.)[0]+1):
                ix = ix[(w[ix]>=lo)&(w[ix]<=hi)]
                if len(ix)<.95*n or len(ix)>n:
                    continue
                nearest = np.abs(w[ix,None]-target).min(1)
                if nearest.max()<.004 and np.diff(w[ix]).min()>.008:
                    found.append(ix)
            if not found:
                continue
            assert len(found)==1
            ix = found[0]
            width = .015
        else:
            ix = np.flatnonzero((w>=lo)&(w<=hi))
            ix = ix[w[ix].argsort()]
            if not np.all(np.diff(w[ix])>0.):
                continue
            diff = np.diff(w[ix])
            width = np.minimum(np.gradient(w[ix]),2.*np.median(diff))
            if band=="MIRI" and abs(np.median(diff)-.15025)<.002:
                width = .15025
        return ix,w[ix],np.broadcast_to(width,(len(ix),)),last
    raise ValueError("No eligible wavelength series")


def parse(data,band):
    t = rows(data,band)
    ix,w,width,j = support(t,band)
    # Exclude a wavelength width by its geometry. Infer the depth scale from
    # the known white depth. Use adjacent uncertainty columns in the same unit.
    pairs = []
    for k in range(j+1,t.shape[1]-1):
        d = t[ix,k]
        med = np.nanmedian(d)
        if np.nanmedian(abs(d-width))<1.e-5 or np.nanmedian(abs(d-.5*width))<1.e-5:
            continue
        unit = next(((s,r) for s,r in ((1.,False),(1.e4,False),(1.e6,False),(1.,True),(.01,True))
                     if (r and .014<(med*s)**2<.03) or (not r and 14000.<med*s<30000.)),None)
        if unit is None:
            continue
        s,radius = unit
        err = t[ix,k+1]
        if k+2<t.shape[1]:
            more = abs(t[ix,k+2])
            if .6*np.nanmedian(abs(err))<np.nanmedian(more)<1.5*np.nanmedian(abs(err)):
                err = (abs(err)+more)/2.
        if radius:
            y,e = (d*s)**2*1.e6,2.e6*d*s*s*err
        else:
            y,e = d*s,err*s
        if 2.<np.nanmedian(e)<3000.:
            pairs.append((y,e,k,s,radius))
    if len(pairs)==2 and pairs[0][4]!=pairs[1][4]:
        depth,radius = sorted(pairs,key=lambda v:v[4])
        np.testing.assert_allclose(depth[0],radius[0],atol=5.,rtol=.0005)
        np.testing.assert_allclose(depth[1],radius[1],atol=2.,rtol=.05)
        pairs = [depth]
    assert len(pairs)==1,("depth candidates",[(k,s,r) for _,_,k,s,r in pairs])
    y,e,k,s,radius = pairs[0]
    mask = np.isfinite(y)&np.isfinite(e)&(e>0.)
    assert mask.sum()>=15 and mask.mean()>.9
    info = dict(rows=len(ix),selected=int(mask.sum()),depth_column=k,scale=s,radius=radius,
                median_error_ppm=float(np.median(e[mask])),microns=[float(w.min()),float(w.max())])
    return np.stack([w-width/2.,w+width/2.])[:,mask],y[mask],e[mask],info


def synthetic(band,edges,y,err):
    for units in ("depth","radius","percent","ppm"):
        d,e = y.copy(),err.copy()
        if units=="depth":
            d,e = d/1.e6,e/1.e6
        if units=="radius":
            d = np.sqrt(d/1.e6)
            e = e/(2.e6*d)
        if units=="percent":
            d,e = d/1.e4,e/1.e4
        text = BytesIO()
        np.savetxt(text,np.c_[edges.mean(0),np.diff(edges,axis=0)[0]/2.,d,e],delimiter=",")
        z,m,u,info = parse(text.getvalue(),band)
        np.testing.assert_allclose(z.mean(0),edges.mean(0))
        np.testing.assert_allclose(m,y)
        np.testing.assert_allclose(u,err)
    raw = text.getvalue()
    # Check a redundant radius ratio, signed asymmetric errors and a bad row.
    text = BytesIO()
    r = np.sqrt(y*1.e-6)
    np.savetxt(text,np.c_[edges.mean(0),y,-.9*err,1.1*err,r,err/(2.e6*r)])
    _,m,u,_ = parse(text.getvalue(),band)
    np.testing.assert_allclose(m,y)
    np.testing.assert_allclose(u,err)
    text = BytesIO()
    np.savetxt(text,np.c_[edges.mean(0),y,np.r_[-1.,err[1:]]])
    _,m,u,_ = parse(text.getvalue(),band)
    np.testing.assert_allclose(m,y[1:])
    if band.startswith("F"):
        text = BytesIO()
        for low,n in ((2.45,100),(3.89,72)):
            x = low+.015*np.arange(n)
            np.savetxt(text,np.c_[x,x+.015,21000.+x,90.+0.*x])
        z,m,u,_ = parse(text.getvalue(),band)
        np.testing.assert_allclose(z,edges)
        np.testing.assert_allclose(m,21000.+edges[0])
    return raw
