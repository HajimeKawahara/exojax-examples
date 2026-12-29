"""Check the correction of the per-visit distance field."""
import json
from math import isclose
import os
from pathlib import Path
import sys

U = Path("work/unified")


def restore(item):
    if isinstance(item, list):
        return sum(map(restore, item))
    if not isinstance(item, dict):
        return 0
    if "d2" in item:
        terms = item["d2"]
        assert set(terms) == {"G395H", "F322W2", "F444W", "SOSS", "MIRI"}
        assert min(terms.values()) >= 0.
        q = item["tests"]["full"]["distance"]**2
        assert isclose(sum(terms.values()), q, rel_tol=1.e-10, abs_tol=1.e-10)
        item["d2"] = item["tests"]["detail"]["visits"]
        return 1
    return sum(map(restore, item.values()))


out = Path(os.environ["MCEG_RESULT"])
counts = {}
for arg in sys.argv[1:]:
    original, repeat, names = arg.split("/")
    counts[repeat] = 0
    for name in names.split(","):
        x, y = (U/job/name for job in (original, repeat))
        if name.endswith(".json"):
            corrected = json.loads(y.read_text())
            counts[repeat] += restore(corrected)
            assert corrected == json.loads(x.read_text()), name
        else:
            assert y.read_bytes() == x.read_bytes()
    assert counts[repeat]
out.with_name("counts.json").write_text(json.dumps(counts))
out.write_text(json.dumps(dict(summary="Verified the five contributions and recovered every other field exactly.")))
