"""Record and replay MCEG trials with shared input data and private code."""

from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sys


def begin(plan,job,store):
    from mceg import trial
    return trial.begin(plan,work=job,store=store,max_object_bytes=256*1024)


def stage(job,source,name):
    dest = job/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.suffix==".py":
        shutil.copyfile(source,dest)
    else:
        dest.hardlink_to(source)
        assert dest.samefile(source)


def replay(trial_id,job):
    root = Path("mceg")
    if len(trial_id)!=32 or not all(c in "0123456789abcdef" for c in trial_id):
        raise ValueError(trial_id)
    plan = json.loads((root/"trials"/trial_id/"start.json").read_text())
    sources = {}
    for name,pin in plan["inputs"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.resolve()!=path.absolute():
            raise ValueError(name)
        choices = [path, Path("data/versions")/pin]
        if path.suffix==".py":
            choices = [root/"objects/sha256"/pin[:2]/pin]
        elif path.parts[0]=="H2S":
            choices = [Path("data")/cache/path for cache in ("ayt","aytK")]
        for source in choices:
            if source.is_file() and source.resolve()==source.absolute():
                with source.open("rb") as f:
                    if file_digest(f,"sha256").hexdigest()==pin:
                        sources[name] = source
                        break
        else:
            raise ValueError(f"No matching input for trial {trial_id} at {path}")
    job.mkdir()
    for name,path in sources.items():
        stage(job,path,name)
    print(plan["command"])


if __name__=="__main__":
    replay(sys.argv[1],Path(sys.argv[2]))
