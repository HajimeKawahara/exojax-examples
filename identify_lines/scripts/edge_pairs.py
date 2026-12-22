"""Use simultaneous detector samples to check three order overlaps."""

import numpy as np
import pandas as pd

from lab_transfer import E,V,sample

# The source is held fixed over each pair. Test the central residual and
# a linear baseline interpolated from both shoulders, if both are covered.
PAIRS = {
    1.51877: [("rrEdge118","rrEdge119"),("rrFlux118","rrSeam119")],
    1.78081: [("rrEdge100","rrEdge101"),("rrSeam100","rrSeam101")],
    2.29393: [("rrBlue77","rrBlue78"),("rrBlur77","rrBlur78")],
}


def measurements(t,cases):
    tables = {}
    for pair in cases:
        for name in pair:
            data = pd.read_csv(E/(name+"_profiles.csv")).query("target==@t")
            for f,d in data.groupby("file"):
                assert np.all(np.diff(d.v)>0)
                tables[f,name] = (d.civil.iloc[0],sample(d))
    for f in sorted({key[0] for key in tables}):
        if not all((f,k) in tables for pair in cases for k in pair):
            continue
        civil, = {tables[f,k][0] for pair in cases for k in pair}
        transmission = np.minimum.reduce([tables[f,k][1][1] for pair in cases for k in pair])
        for cut in (.65,.85,.95):
            use = transmission>=cut
            core = use&(abs(V)<=6)
            left,right = use&(V<=-30),use&(V>=30)
            for a,b in cases:
                x,y = (tables[f,k][1][0] for k in (a,b))
                row = dict(target=t,file=f,civil=civil,red=a,blue=b,cut=cut,points=use.sum(),
                           core=core.sum(),left=left.sum(),right=right.sum())
                if use.sum()>=8:
                    diff = (y-x)[use]
                    row.update(rms=np.sqrt(np.mean(diff**2)),bias=diff.mean(),scatter=np.std(diff))
                if core.sum()>=2:
                    row.update(r=x[core].mean(),b=y[core].mean(),gap=(y-x)[core].mean())
                    if min(left.sum(),right.sum())>=3:
                        def excess(z):
                            wing = left|right
                            p = np.polyfit(V[wing],z[wing],1)
                            return z[core].mean()-np.polyval(p,V[core]).mean()
                        row.update(r_excess=excess(x),b_excess=excess(y))
                yield row


if __name__=="__main__":
    d = pd.DataFrame(row for t,cases in PAIRS.items() for row in measurements(t,cases))
    assert d.groupby(["file","cut","target"]).size().eq(2).all()
    d.to_csv("edge_trace.csv",index=False,float_format="%.10g")
    day = d.drop(columns="file").groupby(["target","red","blue","cut","civil"]).median()
    day.to_csv("edge_day.csv",float_format="%.10g")
    print(day.reset_index().query("cut==.85").groupby("red")[["r","b","gap","rms","r_excess","b_excess"]].median())
