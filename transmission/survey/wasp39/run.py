"""Record one WASP-39 b step without modifying an earlier trial."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from importlib.metadata import version

from mceg.trial import begin, finish

STORE = Path("results/trial-store")
WORK = Path("work/w39")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("scope")
    parser.add_argument("-p", nargs="+", default=[])
    parser.add_argument("-i", nargs="+", default=[])
    parser.add_argument("-o", nargs="+", required=True)
    cut = sys.argv.index("--")
    args = parser.parse_args(sys.argv[1:cut])
    script, *parameters = sys.argv[cut + 1:]
    if not args.job.isalnum():
        parser.error("Use a new alphanumeric job name.")
    target = WORK / args.job
    target.mkdir()
    parents = []
    for job in args.p:
        key = (WORK/job/"ticket").read_text().split(".")[0]
        end = STORE/"trials"/key/"finish.json"
        parents.append(dict(trial_id=key, finish_sha256=digest(end)))
    inputs = ["wasp39/run.py", "wasp39/env.sh", script, *args.i]
    root = Path("../..").resolve()
    command = [sys.executable, "-Bu", script, *parameters]
    plan = dict(study="jwst.transmission.survey", scope=args.scope, parents=parents or None,
                command=shlex.join(command), settings=dict(target="WASP-39 b", job=args.job,
                    directory="transmission/survey", mceg=version("mceg"), jax=version("jax")),
                inputs=sorted({str(Path(p).resolve().relative_to(root)) for p in inputs}),
                expected_outputs=[str((target/p).resolve().relative_to(root)) for p in args.o])
    ticket = begin(plan, work=root, store=STORE, max_object_bytes=8192)
    (target/"ticket").write_text(ticket+"\n")
    env = dict(os.environ, W39_JOB=str(target))
    try:
        with (target/"run.log").open("x") as log:
            code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    except KeyboardInterrupt:
        code = 130
    except OSError:
        code = 127
    status = "completed" if code == 0 else "interrupted" if code in (130,143,-15) else "failed"
    result = finish(ticket, dict(execution=status, exit_code=code, summary=args.scope),
                    work=root, store=STORE)
    print(args.job, result.execution, result.capture, result.input_check)
    if code or result.capture != "complete" or result.input_check != "matched":
        raise SystemExit(code or 1)


if __name__ == "__main__":
    main()
