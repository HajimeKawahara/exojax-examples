"""Check only admitted training artifacts and a synthetic CUDA projection."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess

import jax
import numpy as np
import exojax
import mceg
from exojax.utils.information import orthramp

result = Path(os.environ["MCEG_RESULT"])
device = jax.devices()[0]
assert device.platform == "gpu" and jax.config.x64_enabled
repos = {}
for mod in (exojax, mceg):
    root = Path(mod.__file__).resolve().parents[2]
    repos[str(root)] = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
versions = {p: metadata.version(p) for p in
            ("jax", "jaxlib", "numpy", "scipy", "numpyro", "radis", "astropy", "mceg")}
records = {}
for job in ("split", "noise2", "cov", "response2"):
    tid, = [s.parent.name for s in Path("results/trial-store/trials").glob("*/start.json")
            if json.loads(s.read_text())["settings"].get("job") == job]
    end = json.loads((Path("results/trial-store/trials") / tid / "finish.json").read_text())
    assert (end["execution"], end["input_check"], end["capture"]) == ("completed", "matched", "complete")
    for name, digest in end["outputs"].items():
        assert Path(name).parent == Path("work") / job
        with open(name, "rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    records[tid] = end["outputs"]

g = dict(np.load("work/split/train.npz"))
c = np.load("work/cov/noise.npz")["cov"]
b = g["b"]
np.testing.assert_allclose(b.sum(1), 1)
np.testing.assert_array_equal(b.sum(0) > 0, g["use"])
np.linalg.cholesky(c)
np.linalg.cholesky(b @ c @ b.T)
assert (b.shape, g["use"].sum(), g["eligible"].sum()) == ((528, 3020), 3007, 784)
assert not (g["eligible"] & g["guard"]).any()
one = np.ones(len(c))
line = np.cos(g["col"])
fit = orthramp(0.3 * one + 2 * line, one[:, None], np.c_[line, one], one)
np.testing.assert_allclose(fit["amplitude"], [2, 0], atol=1.e-10)
assert fit["q"].device.platform == "gpu"
report = dict(cuda=device.device_kind, x64=True, repos=repos, versions=versions, matched_files=records,
              amplitudes=fit["amplitude"].tolist(), caveat="Calibration shares integrations with withheld contrasts.")
print(report, flush=True)
result.with_name("audit.json").write_text(json.dumps(report, indent=2))
result.write_text(json.dumps(dict(
    summary="Training and calibration digests matched. Synthetic OrthRAMP passed on CUDA. Next build standard ExoJAX opacities.",
    metrics={"means": dict(value=len(b), unit="count"), "conditional_rank": dict(value=2479, unit="count")})))
