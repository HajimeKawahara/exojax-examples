"""Verify the local upstream revisions and the active GPU before model fits."""
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess

import exojax
import jax
import numpy as np
import orthramp
import pytest
from mceg.trial import verify
from trial import STORE,digest
from run import ENGINE,ROOT

out = Path(os.environ["MCEG_RESULT"])
assert jax.default_backend()=="gpu" and jax.config.x64_enabled
tree = ROOT/ENGINE[:8]
assert Path(exojax.__file__).resolve() == (tree/"src/exojax/__init__.py").resolve()
assert verify("d7cd56b0c5cb47e9a0d11c17becdb332",work=".",store=STORE)["status"]=="PASS"
revisions = {}
for name in ("orthramp","mceg"):
    p = Path.home()/name
    rev = subprocess.check_output(["git","-C",p,"rev-parse","HEAD"],text=True).strip()
    installed = Path(md.distribution(name).locate_file(name))
    for src in (p/"src"/name).rglob("*.py"):
        assert digest(src) == digest(installed/src.relative_to(p/"src"/name))
    revisions[name] = [md.version(name),rev]
revisions.update(exojax=ENGINE, jax=jax.__version__,gpu=jax.devices()[0].device_kind)
x = orthramp.orthramp([.5,-1.,.5],[[1.,-1.],[1.,0.],[1.,1.]],[[-1.,1.],[-3.,1.],[-1.,1.]],np.ones(3))
np.testing.assert_allclose(x["delta_chi2"],[1.5,0.])
print(revisions,flush=True)
test=tree/"tests/unittests/opacity/premodit/test_lbderror.py"
code=pytest.main(["-q","-p","no:cacheprovider",str(test),str(Path.home()/"orthramp/tests")])
assert code==0
out.with_name("versions.json").write_text(json.dumps(revisions,indent=2))
out.write_text(json.dumps(dict(summary="CUDA OrthRAMP and PreMODIT tests passed. Prior decision verified with the new MCEG.")))
