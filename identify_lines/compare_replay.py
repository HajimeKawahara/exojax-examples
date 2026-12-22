"""Compare fresh numerical products with pinned MCEG results."""

import json
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def difference(path,ref):
    def check(x,y):
        if x.dtype.kind not in "fc" or y.dtype.kind not in "fc":
            np.testing.assert_array_equal(x,y)
            return 0.
        np.testing.assert_allclose(x,y,rtol=1.e-7,atol=1.e-8,equal_nan=True)
        use = np.isfinite(x)&np.isfinite(y)
        return np.max(abs(x[use]-y[use]),initial=0.)
    if path.suffix==".npz":
        with np.load(path) as a,np.load(ref) as b:
            assert set(a.files)==set(b.files)
            return max(check(a[k],b[k]) for k in a.files)
    if path.suffix==".csv":
        a,b = pd.read_csv(path),pd.read_csv(ref)
        assert a.columns.is_unique and b.columns.is_unique
        assert set(a.columns)==set(b.columns) and a.shape==b.shape
        return max(check(a[k].to_numpy(),b[k].to_numpy()) for k in a)
    raise ValueError(path)


def compare(label,tid):
    record = json.loads((Path("mceg/trials")/tid/"finish.json").read_text())
    for name,expected in record["outputs"].items():
        p = Path(name)
        if label=="handoff" and p.suffix==".csv":
            # The original csv was the supplied input. Only replay the checks.
            continue
        ref = Path("data" if p.suffix==".npz" else "mceg/evidence")/p
        assert digest(ref)==expected
        actual = digest(p)
        same = actual==expected
        error = 0. if same else difference(p,ref)
        yield dict(parent=label,trial_id=tid,product=name,identical=same,
                   max_abs_error=error,original_sha256=expected,replay_sha256=actual)


if __name__=="__main__":
    output,label,tid = sys.argv[1:]
    d = pd.DataFrame(compare(label,tid))
    assert len(d)
    print(d[["product","identical","max_abs_error"]].to_string(index=False))
    d.to_csv(output+".csv",index=False)
