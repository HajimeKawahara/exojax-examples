"""Run one local science command with a verifiable MCEG parent chain."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from mceg.trial import begin, finish

STORE = Path("results/trial-store")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("name")
    parser.add_argument("scope")
    parser.add_argument("-i", "--inputs", nargs="+", required=True)
    parser.add_argument("-o", "--outputs", nargs="+", required=True)
    parser.add_argument("-p", "--parents", nargs="+", default=["design"])
    parser.add_argument("-s", "--settings", type=json.loads, default={})
    parser.add_argument("-e", "--external", nargs="*", default=[])
    parser.add_argument("--device", choices=["cuda", "host"])
    args = parser.parse_args(sys.argv[1:sys.argv.index("--")])
    command = sys.argv[sys.argv.index("--") + 1:]
    parents = []
    root = Path("work/gpu" if args.device else "work")
    for name in args.parents:
        if args.device and name == "design" and args.stage == "design":
            continue
        tid = name if len(name) == 32 else (root / name / "ticket").read_text().strip().split(".")[0]
        parent = STORE / "trials" / tid / "finish.json"
        parents.append(dict(trial_id=tid, finish_sha256=digest(parent)))
    path = root / args.name
    path.mkdir(parents=True, exist_ok=True)
    ticket_path = path / "ticket"
    if ticket_path.exists():
        raise ValueError("Use a new attempt name.")
    settings = dict(stage=args.stage, attempt="native-1", job=args.name,
                    seed=10724, device="cpu", **args.settings)
    if args.device:
        settings.update(device=args.device, attempt="gpu-1")
    plan = dict(study="wasp107b.g395h", scope=args.scope, parents=parents,
                inputs=["trial.py", *args.inputs], expected_outputs=args.outputs,
                external_inputs={Path(f).resolve().as_uri(): digest(f) for f in args.external},
                settings=settings, command=shlex.join(command))
    if args.device:
        plan["study"] = "wasp107b.gpu"
        if not parents:
            del plan["parents"]
    ticket = begin(plan, work=".", store=STORE, max_object_bytes=8_000_000)
    ticket_path.write_text(ticket + "\n")
    print(args.stage, args.name, ticket, flush=True)
    result_path = path / "result.json"
    env = dict(os.environ, MCEG_RESULT=str(result_path))
    if args.device == "cuda":
        env.update(JAX_PLATFORMS="cuda", JAX_ENABLE_X64="true",
                   JAX_DEFAULT_MATMUL_PRECISION="highest", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    status = "failed"
    try:
        code = subprocess.call(command, env=env)
        if code == 0:
            status = "completed"
    except KeyboardInterrupt:
        code, status = 130, "interrupted"
    except OSError as e:
        print(e, file=sys.stderr)
        code = 127
    data = json.loads(result_path.read_text()) if result_path.exists() else {}
    data.setdefault("summary", f"{args.name} {status}. {args.scope}")
    end = finish(ticket, dict(execution=status, exit_code=code, **data), work=".", store=STORE)
    print(end.execution, end.capture, end.input_check, end.summary)
    if code or end.capture != "complete" or end.input_check != "matched":
        raise SystemExit(code or 1)


if __name__ == "__main__":
    main()
