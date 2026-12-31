"""Private store for the survey's ExoJAX line tables, independent of the target."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

import numpy as np


FORMAT = "exojax-survey-opacity-v1"
DEFAULT = Path(__file__).resolve().parent / "work" / "opacity-store"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
            "Expected a full lowercase SHA-256 digest")
    return value


def request(recipe, grid):
    """Capture the physical configuration before computing any arrays."""
    return dict(format=FORMAT, recipe=recipe, grid={k: v for k, v in grid.items() if k != "files"})


def validate(recipe, grid):
    """Validate names before using them as paths. Gas order determines the mass order."""
    gases = recipe["gases"]
    require(isinstance(recipe["exojax"], str) and recipe["exojax"].strip(), "Missing ExoJAX revision")
    sha(recipe["generator"])
    require(isinstance(gases, list) and gases and len(set(gases)) == len(gases)
            and all(re.fullmatch("[a-zA-Z0-9_]+", gas) for gas in gases), "Invalid gas list")
    require(isinstance(grid["band"], str) and grid["band"] and grid["broad"], "Missing band or broadening")
    for dim in ("size", "layers"):
        require(type(grid[dim]) is int and grid[dim] > 0, f"Invalid {dim}")
    require(len(grid["bounds"]) == 2 and len(grid["pressure"]) == grid["layers"]
            and len(grid["masses"]) == len(gases), "Inconsistent dimensions")
    for field in ("temps", "pressure", "bounds", "masses"):
        values = grid[field]
        require(isinstance(values, list) and values and
                all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values),
                f"Invalid {field}")
        if field != "masses":
            require(all(a < b for a, b in zip(values, values[1:])), f"Unordered {field}")
    require(0 < grid["R"] < math.inf, "Invalid spectral resolution")
    require(set(gases) <= grid["snapshots"].keys(), "Missing molecular snapshot")
    for pin in grid["snapshots"].values():
        sha(pin)
    expected = {f"{gas}-{t}.npy" for gas in gases for t in grid["temps"]}
    require(expected == grid["files"].keys(), "Incomplete or unexpected set of arrays")
    for pin in grid["files"].values():
        sha(pin)


def check_array(path, grid):
    require(stat.S_ISREG(path.lstat().st_mode), f"Expected a regular file at {path}")
    require(path.stat().st_size >= grid["size"] * grid["layers"] * 4, f"Truncated array {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(isinstance(array, np.memmap) and array.dtype == np.dtype("<f4")
            and array.shape == (grid["layers"], grid["size"])
            and array.offset + array.nbytes == path.stat().st_size,
            f"Bad array shape, dtype or size at {path}")


def checked_copy(source, path, pin):
    with source.open("rb") as src, path.open("xb") as dst:
        shutil.copyfileobj(src, dst, 4 * 1024**2)
        dst.flush()
        os.fsync(dst.fileno())
    require(digest(path) == pin, f"Checksum mismatch for {source}")
    path.chmod(0o400)


class Store:
    """One immutable array per digest and one manifest per exact request."""

    @classmethod
    def create(cls, root):
        root.mkdir(mode=0o700)
        for name in ("objects", "grids"):
            (root / name).mkdir(mode=0o700)
        (root / "format").write_text(FORMAT + "\n")
        return cls(root)

    def __init__(self, root):
        self.root = root.resolve(strict=True)
        require((self.root / "format").read_text().strip() == FORMAT, "Wrong opacity store format")
        require(not (self.root.stat().st_mode & 0o077), "Use a private opacity store")
        self.grids = self.root / "grids"
        self.objects = self.root / "objects"
        for folder in (self.objects, self.grids):
            require(folder.is_dir() and not folder.is_symlink(), f"Invalid store directory {folder}")

    def array(self, pin):
        return self.objects / (sha(pin) + ".npy")

    def read(self, key):
        """Read an indexed manifest without loading the large arrays."""
        path = self.grids / (sha(key) + ".json")
        require(stat.S_ISREG(path.lstat().st_mode), f"Invalid manifest {key}")
        entry = json.loads(path.read_text())
        recipe, grid = entry["recipe"], entry["grid"]
        require(entry["format"] == FORMAT and key == fingerprint(request(recipe, grid))
                and entry["output"] == fingerprint(grid["files"]), f"Damaged manifest {key}")
        validate(recipe, grid)
        return recipe, grid

    def _commit(self, recipe, grid):
        """Publish the manifest last, after installing and checking every array."""
        validate(recipe, grid)
        key = fingerprint(request(recipe, grid))
        for pin in grid["files"].values():
            mode = self.array(pin).lstat().st_mode
            require(stat.S_ISREG(mode) and not mode & 0o222, f"Expected a read-only object {pin}")
        entry = dict(format=FORMAT, recipe=recipe, grid=grid, output=fingerprint(grid["files"]))
        path = self.grids / (key + ".json")
        with tempfile.NamedTemporaryFile(dir=self.grids, mode="w") as tmp:
            json.dump(entry, tmp, indent=2, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.fchmod(tmp.fileno(), 0o400)
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                require(self.read(key) == (recipe, grid), f"Conflicting arrays for {key}")
        return key

    def publish(self, source, recipe):
        """Copy a completed grid without sharing writable files with the producer."""
        grid = json.loads((source / "grid.json").read_text())
        validate(recipe, grid)
        key = fingerprint(request(recipe, grid))
        if (self.grids / (key + ".json")).exists():
            require(self.read(key) == (recipe, grid), f"Conflicting arrays for {key}")
        with tempfile.TemporaryDirectory(dir=self.objects) as tmp:
            for name, pin in grid["files"].items():
                path, obj = source / name, self.array(pin)
                check_array(path, grid)
                if obj.exists():
                    require(digest(path) == pin, f"Checksum mismatch for {path}")
                else:
                    staged = Path(tmp) / name
                    checked_copy(path, staged, pin)
                    try:
                        os.link(staged, obj)
                    except FileExistsError:
                        pass
                    else:
                        staged.unlink()
                        continue
                check_array(obj, grid)
                require(digest(obj) == pin, f"Damaged object {pin}")
        return self._commit(recipe, grid)

    def inventory(self):
        """Count arrays referenced by complete manifests, without streaming payloads."""
        rows = []
        sizes = {}
        total = 0
        for path in self.grids.glob("*.json"):
            _, grid = self.read(path.stem)
            t = grid["temps"]
            rows.append((grid["band"], grid["size"], grid["layers"], len(t), t[0], t[-1], path.stem))
            for pin in grid["files"].values():
                if pin not in sizes:
                    info = self.array(pin).lstat()
                    require(stat.S_ISREG(info.st_mode), f"Invalid object {pin}")
                    sizes[pin] = info.st_size
                total += sizes[pin]
        return sorted(rows), len(sizes), sum(sizes.values()), total

    def verify(self, key, seen=None):
        _, grid = self.read(key)
        if seen is None:
            seen = set()
        for pin in grid["files"].values():
            obj = self.array(pin)
            check_array(obj, grid)
            if pin not in seen:
                require(digest(obj) == pin, f"Damaged object {pin}")
                seen.add(pin)

    def stage(self, key, destination, *, copy=False):
        """Prepare a fresh job directory. Keep both MCEG metadata files local."""
        recipe, grid = self.read(key)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        if copy:
            need = sum(self.array(pin).stat().st_size for pin in grid["files"].values())
            require(shutil.disk_usage(destination.parent).free > need, "Insufficient staging space")
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            folder = Path(tmp) / "grid"
            folder.mkdir(mode=0o700)
            for name, pin in grid["files"].items():
                obj = self.array(pin)
                check_array(obj, grid)
                if copy:
                    checked_copy(obj, folder / name, pin)
                else:
                    require(digest(obj) == pin, f"Damaged object {pin}")
                    (folder / name).symlink_to(obj)
            manifest = folder / "grid.json"
            manifest.write_text(json.dumps(grid, indent=2))
            receipt = dict(format=FORMAT, key=key, recipe=recipe,
                           grid_sha256=digest(manifest), mode="copy" if copy else "link")
            (folder / "opacity.json").write_text(json.dumps(receipt, indent=2) + "\n")
            folder.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=os.getenv("EXOJAX_OPACITY_STORE"))
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("init")
    cmd.add_parser("list")
    add = cmd.add_parser("publish")
    add.add_argument("source", type=Path)
    add.add_argument("--recipe", type=Path, required=True)
    cmd.add_parser("spec").add_argument("key")
    cmd.add_parser("find").add_argument("request", type=Path)
    cmd.add_parser("verify").add_argument("key", nargs="?")
    stage = cmd.add_parser("stage")
    stage.add_argument("key")
    stage.add_argument("destination", type=Path)
    stage.add_argument("--copy", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "init":
        if not args.store:
            parser.error("Give an explicit new --store directory")
        Store.create(args.store)
        return
    store = Store(args.store or DEFAULT)
    if args.command == "publish":
        print(store.publish(args.source, json.loads(args.recipe.read_text())))
    elif args.command == "spec":
        print(json.dumps(request(*store.read(args.key)), indent=2))
    elif args.command == "find":
        key = fingerprint(json.loads(args.request.read_text()))
        store.read(key)
        print(key)
    elif args.command == "stage":
        store.stage(args.key, args.destination, copy=args.copy)
    elif args.command == "list":
        rows, count, unique, total = store.inventory()
        print("band points layers temperatures first_K last_K key")
        for row in rows:
            print(*row)
        free = shutil.disk_usage(store.root).free
        print(f"{len(rows)} grids, {count} unique arrays, {unique / 2**30:.2f} GiB of "
              f"{total / 2**30:.2f} GiB logical, {free / 2**30:.1f} GiB free", file=sys.stderr)
    elif args.command == "verify":
        keys = [args.key] if args.key else sorted(p.stem for p in store.grids.glob("*.json"))
        require(keys, "Empty opacity store")
        seen = set()
        for key in keys:
            store.verify(key, seen)
            print(f"Verified {key}", flush=True)
        print(f"Verified {len(keys)} grids and {len(seen)} unique arrays")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        raise SystemExit(f"Opacity store error — {exc}") from exc
