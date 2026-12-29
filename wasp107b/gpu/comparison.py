"""Release the comparison extraction only after the single G395H test has closed."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from astropy.table import Table
import numpy as np
import yaml

from forecast import ROOT
from provenance import verified, ticket
from trial import digest

out = Path(os.environ["MCEG_RESULT"])
audit = verified(ROOT/"score","test")
access = json.loads((ROOT/"first_access.json").read_text())
assert audit["trial"] == access["test"]
assert json.loads((ROOT/"score"/"scores.json").read_text())["mode"] == "test"
pins = yaml.safe_load(Path("mceg/contract.yaml").read_text())["contexts"][0]["settings"]
assert pins["reduction"] == access["visit"]
folder = Path.home()/"wasp107b-reserved"/"ExoSpecDB/production"/access["visit"]/"comparison"
release = dict(score=audit,trial=ticket(out.parent),visit=access["visit"],
               first_comparison_utc=datetime.now(timezone.utc).isoformat(),use="exploratory")
with (ROOT/"comparison_access.json").open("x") as f:
    f.write(json.dumps(release,indent=2)+"\n")
    f.flush()
    os.fsync(f.fileno())
path = folder/"transmission_comparison.ecsv"
assert digest(path)==pins["comparison_sha256"]
release["ecsv"] = digest(path)
saved = out.with_name("comparison.ecsv")
saved.write_bytes(path.read_bytes())
table = Table.read(saved)
print("ECSV",len(table),table.colnames)
g = dict(np.load("work/split/train.npz"))
i = g["bin_index"]
np.testing.assert_allclose(table["center"][i],g["bwave"])
np.testing.assert_allclose(table["rebinned_depth"][i]*1.e6,g["u"],rtol=0.,atol=2.e-7)
assert len(table)==576 and np.sum(table["compared"])==357
for csv in folder.rglob("*.csv"):
    if digest(csv) == pins["sing_csv_sha256"]:
        release["csv"] = digest(csv)
        out.with_name("sing.csv").write_bytes(csv.read_bytes())
        print("Fig. 2",csv.name)
        break
out.with_name("access.json").write_text(json.dumps(release,indent=2))
out.write_text(json.dumps(dict(summary="Verified FIREFLy comparison extraction from the same transit. Use separate likelihoods.",
        metrics=dict(rows=dict(value=len(table),unit="bins")))))
