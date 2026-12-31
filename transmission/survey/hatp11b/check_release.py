"""Run the full scoring entry on one synthetic forecast replicate."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from forecast import mixture
from gate import LEDGER
from release import fixed_support, score_all
from trial import WORK, OUT, save, read, digest


def main():
    assert not LEDGER.exists()
    r = WORK / "risk1"
    assert read(r/"risk.json")["role"] == "synthetic only"
    assert read(r/"risk.json")["sha256"] == digest(r/"simulated.npz")
    with np.load(WORK/"design1/nominal.npz") as f:
        design = dict(f)
    with np.load(r/"simulated.npz") as f:
        sim = dict(f)
    for detector in (1,2):
        flag = design["det"] == detector
        data = {k:design[k][flag] for k in ("wave","pixel","width")}
        data.update(y=np.repeat(sim["example"][None,flag],4,axis=0),noise=design["sigma"][flag])
        clean,err = fixed_support(dict(data),design,detector)
        np.testing.assert_array_equal(clean["y"],data["y"])
        assert err == 0.
        for fault in (dict(pixel=data["pixel"][:-1]),dict(wave=data["wave"]+1.1*data["width"])):
            try:
                fixed_support({**data,**fault},design,detector)
            except ValueError:
                continue
            raise AssertionError("Invalid support accepted")
    with TemporaryDirectory(dir=OUT) as directory:
        root = Path(directory)
        models, _ = mixture("refMain1")
        np.savez(root/"forecast.npz",**models)
        save(root/"power.json",dict(threshold=0.))
        check = score_all(root,design,sim["example"])
    diff = [np.max(abs(check["delta"]-sim["delta"][0,0]))]
    for shift, pair in check["controls"].items():
        for k,name in (("matched","matched"),("displaced","shifted")):
            diff.append(np.max(abs(pair[k][:3]-sim[name+shift][0])))
    assert max(diff)<1.e-7 and check["quadrature_drift"]<.5
    assert not LEDGER.exists()
    result = dict(source="risk1 simulated replicate 0", missing_and_displaced_denied=True,
                  maximum_score_error_nat=float(max(diff)), gl6_vs_gl12_nat=check["quadrature_drift"],
                  training_run_spread=check["spread"], observed_validation=False)
    print(result)
    save(OUT/"test.json",result)


if __name__ == "__main__":
    main()
