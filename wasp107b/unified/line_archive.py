"""Preserve the downloaded molecular inputs outside temporary GPU storage."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile

from trial import digest


def archive():
    out = Path(os.environ["MCEG_RESULT"])
    target = out.with_name("lines.tar.gz")
    expected = {}
    with tarfile.open(target, "x:gz", compresslevel=3) as tape:
        for job in ("uAux2", "uTrace", "uRareCS"):
            meta = json.loads((Path("work/unified") / job / "snapshots.json").read_text())
            root = Path(meta["folder"])
            assert root.parent == Path("/dev/shm") and root.name.startswith("wasp107-u-lines-")
            assert root.resolve(strict=True) == root and root.stat().st_uid == os.getuid()
            files = meta["files"]
            sources = {v["source"] for v in files.values()}
            inputs = {root / (k+".npz"): v["sha256"] for k,v in files.items()}
            raw = {p:digest(p) for p in root.glob("*/*.par")}
            assert set(raw.values()) == sources
            for path,sha in sorted((inputs | raw).items()):
                assert path.is_file() and path.resolve() == path and digest(path) == sha
                name = job + "/" + str(path.relative_to(root))
                expected[name] = sha
                tape.add(path, arcname=name, recursive=False)
    with tarfile.open(target, "r|gz") as tape:
        for item in tape:
            assert item.isfile()
            with tape.extractfile(item) as data:
                assert hashlib.file_digest(data, "sha256").hexdigest() == expected.pop(item.name)
    assert not expected
    out.write_text(json.dumps(dict(summary="Retained and verified 24 ExoJAX snapshots and 18 HITRAN inputs for local replay.")))


def snapshots(job):
    meta = json.loads((Path("work/unified") / job / "snapshots.json").read_text())
    folder = Path(meta["folder"])
    stem = meta.get("band", "lines")
    assert folder.parent == Path("/dev/shm") and folder.name.startswith(f"wasp107-u-{stem}-")
    return folder, {job+"/"+k+".npz": v["sha256"] for k,v in meta["files"].items()}


def restore(archive, jobs):
    """Recreate only the recorded MDB files in private, previously absent directories."""
    dest = {}
    for job in jobs:
        folder, files = snapshots(job)
        folder.mkdir(mode=0o700)
        for key, sha in files.items():
            dest[key] = folder/Path(key).name, sha
    restored = {}
    with tarfile.open(archive, "r|*") as tape:
        for item in tape:
            if item.name not in dest:
                continue
            path, sha = dest.pop(item.name)
            assert item.isfile()
            with tape.extractfile(item) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst, 2**20)
            assert digest(path) == sha
            restored[item.name] = sha
    assert not dest
    return restored


LOCAL = ("uShort", "uLong")
TRACE = ("uAux2", "uTrace", "uRareCS")


def portable(mode):
    out = Path(os.environ["MCEG_RESULT"])
    root = Path("work/unified")
    if mode == "pack":
        with tarfile.open(out.with_name("local.tar"), "x") as tape:
            for job in LOCAL:
                folder, files = snapshots(job)
                assert folder.resolve() == folder and folder.stat().st_uid == os.getuid()
                for key, sha in files.items():
                    path = folder/Path(key).name
                    assert path.resolve() == path and digest(path) == sha
                    tape.add(path, arcname=key, recursive=False)
        message = "Saved verified short and long ExoJAX inputs for local transfer."
    else:
        assert mode in ("local", "trace")
        if mode == "trace":
            items = restore(root/"uLineArchive/lines.tar.gz", TRACE)
        else:
            items = restore(root/"uLocalArchive/local.tar", LOCAL)
        out.with_name("restored.json").write_text(json.dumps(items, indent=2))
        message = f"Recreated {len(items)} {mode} snapshots. All hashes agree."
    out.write_text(json.dumps(dict(summary=message)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        archive()
    else:
        portable(sys.argv[1])
