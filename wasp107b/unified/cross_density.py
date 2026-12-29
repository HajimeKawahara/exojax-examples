"""Compare coverage at selected integration points, without pooling runs."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from shells import restore, U


def check(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    names = ["Edge-native","Edge-means","Edge-sing"]
    audit = json.loads((U/"uCommonQuad/quadrature.json").read_text())
    assert max(audit["errors"].values())<1.e-6
    states,rows,columns,owners = [],[],[],[]
    with tempfile.TemporaryDirectory() as tmp:
        for job in jobs:
            meta = json.loads((U/job/"stats.json").read_text())
            assert meta["grid"]=="Guide" and meta["model"]=="gas"
            run = restore(job,meta,tmp)
            s = run.sampler
            ix = [meta["labels"].index(k) for k in names]
            x,w,lp,ll = s.posterior(return_blobs=True)
            keep = np.r_[w.argmax(),run.estimate.log_weights[:,ix].argmax(0)]
            shells = s.shell_association(x[keep])
            np.testing.assert_array_equal(shells,np.searchsorted(s.shell_n.cumsum(),keep,side="right"))
            density = np.log(s.shell_n[shells])-s.shell_log_v[shells]
            np.testing.assert_allclose(w[keep],lp[keep]-density-s.log_z,rtol=0.,atol=1.e-8)
            rows.extend(x[keep])
            columns.extend(np.array(ll[keep].tolist())[:,ix])
            owners.extend(run.estimate.log_weights[keep][:,ix])
            states.append((s,run.estimate.log_z[ix]))
            print(job,keep,flush=True)
        points = np.stack(rows)
        result = {}
        for i,(job,(s,z)) in enumerate(zip(jobs,states)):
            a = s.shell_association(points)
            assert min(a)>=0
            density = np.log(s.shell_n[a])-s.shell_log_v[a]
            weight = np.stack(columns)-z-density[:,None]
            index = slice(i*4,i*4+4)
            np.testing.assert_allclose(weight[index],owners[index],atol=1.e-8,rtol=0.)
            result[job] = dict(density=density.tolist(),log_leverage=weight.tolist())
    out.with_name("coverage.json").write_text(json.dumps(dict(
        jobs=jobs,columns=names,points=points.tolist(),results=result),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Guide density at each largest proposal and Edge point. Numerical diagnostic without pooling.")))


if __name__=="__main__":
    check(*sys.argv[1:])
