"""Audit masks, covariance, separate samplings and the actual block layout."""
import json
import os
from pathlib import Path
import numpy as np
import jax
from scipy.linalg import block_diag

from diagnose import blocks,score_deletions
from passbands import arrays,layout,Sample,VISITS
from solve import activity


def main():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g,y,_,a = arrays()
    groups,wave = layout()
    index,c = activity(3400)
    for key,ix in groups.items():
        visit = next((k for k in VISITS if key.startswith(k)),"G395H" if key=="Sing" else "MIRI")
        assert (index[ix]==VISITS.index(visit)).all()
    base,means,full = Sample(),Sample(mode="means"),Sample(mode="all",cut="full")
    assert (len(base.data),len(means.data),len(full.data))==(3341,862,3365)
    rng = np.random.default_rng(107438)
    model = rng.normal(20500.,250.,size=len(wave))
    rr,rm = base.residual(model),means.residual(model)
    np.testing.assert_allclose(rr[3007:],rm[528:])
    native = base.obs["G395H"]
    avg = means.obs["G395H"]
    w = np.linalg.solve(avg.L,g["b"][:,g["use"]] @ native.L)
    np.testing.assert_allclose(w@w.T,np.eye(528),rtol=0.,atol=3.e-11)
    np.testing.assert_allclose(w@rr[:3007],rm[:528],atol=2.e-8)
    # Known-mean simulation. Deleting a single correlated visit window
    # has a direct conditional answer and no nuisance parameter support issue.
    noise = rng.normal(size=len(base.data)+2)
    design = np.zeros((len(noise),1))
    design[-1] = 1.
    deletion = score_deletions(base,noise,design)
    labels,ix = zip(*blocks(base))
    np.testing.assert_array_equal(np.sort(np.concatenate(ix[:60])),np.arange(len(base.data)))
    selected = ix[labels.index("SOSS@1.61")]
    q = sum(noise[selected]**2)
    np.testing.assert_allclose(q,deletion["SOSS@1.61"]["q"],rtol=1.e-9)
    report = {}
    for key,obs in [("primary",base),("all",full),("means",means),("Sing",Sample(mode="sing")),
                    ("alternative",Sample(camera="tshirt",miri="Eureka"))]:
        report[key] = {k:dict(count=len(o.data),lo=o.wave.min(),hi=o.wave.max(),
                     median_sd=float(np.median(np.sqrt(np.diag(o.cov))))) for k,o in obs.obs.items()}
    report["null"] = dict(direct=q,deleted=deletion["SOSS@1.61"]["q"],blocks=len(deletion))
    dest.with_name("audit.json").write_text(json.dumps(report,indent=2))
    dest.write_text(json.dumps(dict(summary="Sampling covariance and masks verified. All primary rows partitioned exactly once. Synthetic deletion agrees with direct calculation.",
             metrics=dict(channels=dict(value=len(full.data),unit="channels"),
                          independent_coordinates=dict(value=3007-528,unit="coordinates")))))


if __name__=="__main__":
    main()
