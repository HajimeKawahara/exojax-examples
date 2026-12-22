"""Expose the original flat input paths under work/analysis without copying data."""

from hashlib import sha256
from pathlib import Path


def prepare(root):
    work = root / "work/analysis"
    versions = root / "data/versions"
    work.mkdir(parents=True, exist_ok=True)
    versions.mkdir(parents=True, exist_ok=True)

    for name in ("data", "mceg", "notes", "scripts"):
        link = work / name
        if not link.exists():
            link.symlink_to(Path("../..") / name, target_is_directory=True)
        elif not link.samefile(root / name):
            raise FileExistsError(link)

    # stage_trial.py also looks up historical inputs by digest in data/versions.
    for src in [*(root / "tables").glob("*.csv"), root / "scripts/apogee_queries.sql"]:
        pin = sha256(src.read_bytes()).hexdigest()
        for link in (work / src.name, versions / pin):
            if not link.exists():
                link.hardlink_to(src)
            elif not link.samefile(src):
                raise FileExistsError(link)


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parents[1])
