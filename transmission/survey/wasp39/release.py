"""Verify the private prediction trial and survey decision before the one scoring access."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from mceg.trial import verify

from likelihood import training
from measure import DATA, radius
from run import STORE, WORK, digest
from score import read_forecast, score

LEDGER = WORK/"first-access.json"


def preflight(name):
    if LEDGER.exists():
        raise FileExistsError("This development test has already been opened.")
    root = WORK/name
    trial = (root/"ticket").read_text().split(".")[0]
    check = verify(trial,store=STORE,work=Path("../..").resolve())
    if check["status"] != "PASS" or check["state"] != "closed" or check["finish"]["execution"] != "completed":
        raise ValueError("Invalid prediction trial.")
    files = set()
    for row in check["files"]:
        path = Path(row["source"]).relative_to("transmission/survey")
        if digest(path) != row["expected_sha256"]:
            raise ValueError(f"Changed file {path}")
        files.add(path)
    required = {Path("wasp39")/f for f in ("score.py","forecast.py","detail.py","likelihood.py",
                                          "measure.py","posterior.py","release.py","protocol.md")}
    required.update(root/n for n in ("freeze.json","power.csv","forecast.npz"))
    if not required <= files:
        raise ValueError("Incomplete forecast registration.")
    state = json.loads(subprocess.check_output([sys.executable,"-m","mceg","state",
                       "mceg/studies/survey.yaml","--require-decision","pilot39/open39","--json"]))
    if state["invalid"]:
        raise ValueError("Invalid MCEG state.")
    pin = json.loads(Path("mceg/evidence/registration39.json").read_text())
    if pin["forecast"] != digest(root/"freeze.json") or pin["action"] != "score_once":
        raise ValueError("Release record does not select this forecast.")
    jobs, forecast = read_forecast(root)
    if len(jobs) < 2 or not np.all(forecast["ess"] > 500):
        raise ValueError("Insufficient independent runs or effective sample size.")
    if max(forecast["wfull"].max(),*(forecast[k].max() for k in forecast if k.startswith("weight_"))) > .05:
        raise ValueError("Excessive posterior weight.")
    for job in jobs:
        if WORK/job/"replay.json" not in files:
            raise ValueError("Unregistered predictions.")
        for model, entry in json.loads((WORK/job/"replay.json").read_text()).items():
            if digest(WORK/job/f"{model}.npz") != entry["sha256"]:
                raise ValueError("Changed numerical forecast.")
    return jobs, forecast, pin


def release(name, mode="check"):
    jobs, forecast, pin = preflight(name)
    if mode == "check":
        print("Preflight passed. Column residuals are still withheld.")
        return
    if mode != "score":
        raise ValueError(mode)
    dest = Path(os.environ["W39_JOB"])
    data = training()
    event = dict(time=datetime.now(timezone.utc).isoformat(),observation="jw01366-o003",
                 purpose="First analyst access to within-bin residuals",forecast=pin["forecast"],
                 output=dest.name,source=str(data["source"]))
    with LEDGER.open("x") as log:
        json.dump(event,log,indent=2)
        log.flush()
        os.fsync(log.fileno())
    source = DATA/"wasp39b_nirspec_g395h_rp_mean.npy"
    if digest(source) != event["source"]:
        raise ValueError("Source differs from the preparation input.")
    y = radius(np.load(source))
    np.testing.assert_allclose(data["B"]@y,data["yB"],atol=1.e-9,rtol=0.)
    np.save(dest/"native.npy",y)
    score(dest,y,jobs,forecast)
    (dest/"event.json").write_text(LEDGER.read_text())


if __name__ == "__main__":
    release(*sys.argv[1:])
