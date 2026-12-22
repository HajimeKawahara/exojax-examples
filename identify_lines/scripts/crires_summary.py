"""Keep the pilot and reserved exposures separate, with one estimate per visit."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
PRIMARY = {2.29338:"lab",2.29393:"lab",2.303749:"linked",2.32248:"linked",
           2.32392:"far",2.34201:"far",2.34465:"far"}
EXTRA = """linked/remove linked/network low_and_linked/low_ch4 torch/second torch/bt2
torch/drop far_move/far far_joint/joint strict/restore minor/old_minor"""


def measure(n):
    d = pd.read_csv(E/(n+"_scores.csv"))
    assert (d.core>=2).all()
    for (t,cut,c),a in d.groupby(["target","cut","component"]):
        b = a.pivot(index=["visit","pair","nod"],columns="proposal",
                    values=["gain","residual","change","q","fixed","retained"])
        assert b.gain.notna().all().all()
        contrasts = [(y,"native") for y in b.gain]
        contrasts += [q.split("/") for q in EXTRA.split()]
        for y,x in contrasts:
            if y not in b.gain or x!="native" and x not in b.gain:
                continue
            def ref(v):
                return v[x] if x!="native" else 0.
            def diff(v):
                return v[y]-ref(v)
            z = pd.DataFrame(dict(gain=diff(b.gain),q_native=b.q[y],change=diff(b.change),
                         residual=b.residual[y]-ref(b.change),fixed=diff(b.fixed),retained=b.retained[y]))
            nightly = z.groupby(level="visit").median()
            meta = dict(source=n,target=t,cut=cut,component=c,proposal=y,baseline=x)
            yield dict(**meta,n=len(nightly),profiles=len(z),wins=int((nightly.gain>0).sum()),
                    q25=nightly.gain.quantile(.25),q75=nightly.gain.quantile(.75),
                    **nightly.median().to_dict()),nightly.assign(**meta).reset_index()


if __name__=="__main__":
    rows,days = [],[]
    for source in sys.argv[1:]:
        for summary,visits in measure(source):
            rows.append(summary)
            if (summary["baseline"]=="native" and summary["proposal"]==PRIMARY[summary["target"]]
                    or summary["proposal"]=="linked" and summary["baseline"]=="remove"):
                days.append(visits)
    out = pd.DataFrame(rows)
    details = pd.concat(days,ignore_index=True)
    out.to_csv("classic_summary.csv",index=False,float_format="%.9g")
    details.to_csv("classic_days.csv",index=False,float_format="%.9g")
    print(len(out),len(details),out.source.nunique())
