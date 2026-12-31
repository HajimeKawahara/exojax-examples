"""Run a HAT-P-11 b job once and preserve its MCEG inputs and outcome."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from mceg.trial import begin, finish

WORK = Path("work/hatp11b")
STORE = WORK / "trials"
OUT = Path(os.environ["H11_JOB"]) if "H11_JOB" in os.environ else None


def digest(path, method="sha256"):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, method).hexdigest()


def save(path, obj):
    with Path(path).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("scope")
    parser.add_argument("-p", nargs="+", default=[])
    parser.add_argument("-i", nargs="+", default=[])
    parser.add_argument("-o", nargs="+", required=True)
    split = sys.argv.index("--")
    args = parser.parse_args(sys.argv[1:split])
    if not args.job.isalnum():
        parser.error("Use a new alphanumeric job name")
    out = WORK / args.job
    out.mkdir(mode=0o700)
    script, *options = sys.argv[split+1:]
    command = [sys.executable, "-Bu", script, *options]
    inputs = set(args.i + [script, "hatp11b/trial.py", "hatp11b/env.sh", "wasp39/env.sh",
                          "hatp11b/requirements.txt", "requirements.txt"])
    parents = []
    for parent in args.p:
        tid = (WORK / parent / "ticket").read_text().strip().split(".")[0]
        path = STORE / "trials" / tid / "finish.json"
        parents.append(dict(trial_id=tid, finish_sha256=digest(path)))
    plan = dict(study="jwst.transmission.hatp11b", scope=args.scope, command=shlex.join(command),
                settings={k: version(k) for k in ("mceg", "jax", "numpy", "scipy", "batman-package")},
                parents=parents or None, inputs=sorted(inputs),
                expected_outputs=[str(out / name) for name in args.o])
    ticket = begin(plan, work=Path.cwd(), store=STORE, max_object_bytes=262144)
    (out / "ticket").write_text(ticket + "\n")
    try:
        with (out / "run.log").open("x") as log:
            code = subprocess.call(command, env=dict(os.environ, H11_JOB=str(out)),
                                   stdout=log, stderr=subprocess.STDOUT)
    except KeyboardInterrupt:
        code = 130
    except OSError:
        code = 127
    status = "completed" if not code else "interrupted" if code in (130, 143, -15) else "failed"
    result = finish(ticket, dict(execution=status, exit_code=code, summary=args.scope),
                    work=Path.cwd(), store=STORE)
    print(args.job, status, result.capture, result.input_check)
    if code or result.capture != "complete" or result.input_check != "matched":
        raise SystemExit(code or 1)


if __name__ == "__main__":
    main()
