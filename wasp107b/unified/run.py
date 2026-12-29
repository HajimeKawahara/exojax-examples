"""Use the existing MCEG store, referencing large artifacts in place."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from mceg.trial import begin, finish
from trial import STORE, digest

ROOT = Path("work/unified")
ENGINE = "21ad0c5f49fc3eae40acc3c5cab39f9a1b3b0aec"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("stage")
    parser.add_argument("scope")
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("-i",nargs="*",default=[])
    parser.add_argument("-o",nargs="*",default=[])
    parser.add_argument("-p",nargs="*",default=["gpu/decision"])
    a = parser.parse_args(sys.argv[1:sys.argv.index("--")])
    command = sys.argv[sys.argv.index("--")+1:]
    assert a.job.isalnum() and all("reserved" not in t and "sealed" not in t for t in a.i+command)
    dst = ROOT/a.job
    parents = []
    for k in a.p:
        p = (Path("work")/k if "/" in k else ROOT/k)/"ticket"
        key = p.read_text().strip().split(".")[0]
        end = STORE/"trials"/key/"finish.json"
        parents.append(dict(trial_id=key, finish_sha256=digest(end)))
    dst.mkdir()
    result = dst/"result.json"
    plan = dict(study="wasp107b.gpu", scope=a.scope, parents=parents,
                command=shlex.join(command), inputs=sorted(set(["unified/run.py","trial.py",*a.i])),
                expected_outputs=[str(dst/k) for k in a.o],
                settings=dict(attempt="unified", job=a.job, stage=a.stage, device="cuda" if a.gpu else "host",
                              exojax=ENGINE, orthramp=version("orthramp"), mceg=version("mceg")))
    token = begin(plan, store=STORE, work=".", max_object_bytes=8192)
    (dst/"ticket").write_text(token+"\n")
    print(a.job,token.split(".")[0],flush=True)
    env = dict(os.environ,MCEG_RESULT=str(result))
    env.update(JAX_ENABLE_X64="true", JAX_DEFAULT_MATMUL_PRECISION="highest",
               JAX_PLATFORMS="cuda" if a.gpu else "cpu",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_CLIENT_MEM_FRACTION=".88",
               XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_enable_cublaslt=false")
    try:
        code = subprocess.call(command,env=env)
    except KeyboardInterrupt:
        code = 130
    except OSError as exc:
        print(exc)
        code = 127
    status = "completed" if code==0 else ("interrupted" if code in (130,143,-15) else "failed")
    info = json.loads(result.read_text()) if result.exists() else {}
    info.setdefault("summary",f"{a.job} {status}. {a.scope}")
    row = finish(token,dict(execution=status,exit_code=code,**info),work=".",store=STORE)
    print(row.execution,row.capture,row.input_check,flush=True)
    if code or row.capture!="complete" or row.input_check!="matched":
        sys.exit(code or 1)


if __name__=="__main__":
    main()
