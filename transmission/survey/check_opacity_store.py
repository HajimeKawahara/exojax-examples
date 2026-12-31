"""Synthetic, offline checks. No observation, opacity calculation or GPU access."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from opacity_store import Store, digest, fingerprint, request


class OpacityStoreTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        self.store = Store.create(self.tmp / "store")
        self.recipe = dict(exojax="test-version", generator="0" * 64, gases=["H2O", "CO"])
        self.source = self.tmp / "source"
        self.source.mkdir()
        grid = dict(band="G", bounds=[1800, 3700], layers=2, pressure=[0.01, 0.1],
                    temps=[600, 750], size=8, R=10.0, broad="single", masses=[18.0, 28.0],
                    snapshots={"H2O": "1" * 64, "CO": "2" * 64, "13CO": "3" * 64}, files={})
        for gas in self.recipe["gases"]:
            for t in grid["temps"]:
                path = self.source / f"{gas}-{t}.npy"
                np.save(path, np.full((2, 8), t + len(gas), dtype=np.float32))
                grid["files"][path.name] = digest(path)
        self.grid = grid
        self.manifest = self.source / "grid.json"
        self.write()

    def write(self):
        self.manifest.write_text(json.dumps(self.grid, indent=2))

    def publish(self):
        return self.store.publish(self.source, self.recipe)

    def test_share_and_stage(self):
        key = self.publish()
        self.assertEqual(self.publish(), key)
        self.assertEqual(key, fingerprint(request(self.recipe, self.grid)))
        self.store.verify(key)
        self.assertEqual(len(list(self.store.objects.iterdir())), 4)
        # Changing production files must not mutate the published object.
        (self.source / "CO-600.npy").write_bytes(b"changed")
        self.store.verify(key)
        for copy in (False, True):
            dest = self.tmp / ("copied" if copy else "linked")
            self.store.stage(key, dest, copy=copy)
            self.assertFalse((dest / "grid.json").is_symlink())
            self.assertEqual((dest / "grid.json").read_bytes(), self.manifest.read_bytes())
            receipt = json.loads((dest / "opacity.json").read_text())
            self.assertEqual(receipt["key"], key)
            self.assertEqual(receipt["grid_sha256"], digest(dest / "grid.json"))
            for name, pin in self.grid["files"].items():
                self.assertEqual((dest / name).is_symlink(), not copy)
                self.assertEqual(digest(dest / name), pin)
            with self.assertRaises(FileExistsError):
                self.store.stage(key, dest)

    def test_mismatch_never_matches_by_band_alone(self):
        key = self.publish()
        for field, changed in [
            ("temps", [600, 800]), ("pressure", [0.01, 0.2]), ("R", 11.0),
            ("bounds", [1900, 3700]), ("broad", "different"), ("size", 16),
            ("masses", [18, 29]), ("layers", 3), ("band", "M"),
            ("snapshots", dict(self.grid["snapshots"], **{"13CO": "9" * 64})),
        ]:
            spec = request(self.recipe, dict(self.grid, **{field: changed}))
            self.assertNotEqual(fingerprint(spec), key)
            with self.assertRaises(FileNotFoundError):
                self.store.read(fingerprint(spec))
        for field, changed in [("exojax", "other"), ("generator", "other"),
                               ("gases", ["CO", "H2O"])]:
            self.assertNotEqual(fingerprint(request(dict(self.recipe, **{field: changed}), self.grid)), key)
        self.recipe["exojax"] = "changed"
        self.assertNotEqual(self.publish(), key)
        self.assertEqual(len(list(self.store.objects.iterdir())), 4)

    def test_conflicting_output(self):
        key = self.publish()
        path = self.source / "CO-750.npy"
        np.save(path, np.ones((2, 8), dtype=np.float32))
        self.grid["files"][path.name] = digest(path)
        self.write()
        with self.assertRaisesRegex(ValueError, "Conflicting arrays"):
            self.publish()
        self.store.verify(key)

    def test_missing_or_wrong_array(self):
        path = self.source / "CO-750.npy"
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.publish()
        np.save(path, np.ones((2, 8), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.publish()
        for shape, dtype in [((1, 16), np.float32), ((2, 8), np.float64)]:
            np.save(path, np.ones(shape, dtype=dtype))
            self.grid["files"][path.name] = digest(path)
            self.write()
            with self.assertRaisesRegex(ValueError, "Bad array"):
                self.publish()
        self.assertEqual(list(self.store.grids.iterdir()), [])

    def test_corruption_fails_before_publication(self):
        key = self.publish()
        obj = self.store.array(self.grid["files"]["CO-750.npy"])
        obj.chmod(0o600)
        with obj.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"\xff")
        with self.assertRaises(ValueError):
            self.store.verify(key)
        with self.assertRaises(ValueError):
            self.publish()
        for copy in (True, False):
            with self.assertRaises(ValueError):
                self.store.stage(key, self.tmp / "job", copy=copy)
            self.assertFalse((self.tmp / "job").exists())

    def test_invalid_manifest_and_paths(self):
        key = self.publish()
        for bad in ["../anything", "/bad", key[:-1]]:
            with self.assertRaises(ValueError):
                self.store.read(bad)
        for field, bad in [("temps", [600, 600]), ("pressure", [1, 0.1]),
                           ("files", {"../bad": "1" * 64}), ("snapshots", {})]:
            grid = deepcopy(self.grid)
            grid[field] = bad
            self.manifest.write_text(json.dumps(grid))
            with self.assertRaises(ValueError):
                self.publish()
        obj = self.store.grids / (key + ".json")
        obj.chmod(0o600)
        entry = json.loads(obj.read_text())
        entry["grid"]["files"]["CO-750.npy"] = "a" * 64
        obj.write_text(json.dumps(entry))
        with self.assertRaises(ValueError):
            self.store.read(key)

    def test_more_temperatures_only_store_new_arrays(self):
        first = self.publish()
        self.grid["temps"].append(900)
        for gas in self.recipe["gases"]:
            path = self.source / f"{gas}-900.npy"
            np.save(path, np.full((2, 8), 900 + len(gas), dtype=np.float32))
            self.grid["files"][path.name] = digest(path)
        self.write()
        second = self.publish()
        self.assertNotEqual(first, second)
        self.assertEqual(len(list(self.store.objects.iterdir())), 6)
        self.store.verify(first)
        self.store.verify(second)
        rows, count, unique, total = self.store.inventory()
        self.assertEqual(len(rows), 2)
        self.assertEqual(count, 6)
        self.assertEqual(unique * 10, total * 6)

    def test_mceg_references_the_two_regular_manifests(self):
        from mceg.trial import begin, finish, verify
        root = self.tmp / "run"
        root.mkdir()
        self.store.stage(self.publish(), root / "lines")
        trials = self.tmp / "trials"
        plan = dict(study="synthetic", scope="opacity inputs", command="test", settings={},
                    inputs=["lines/grid.json", "lines/opacity.json"], expected_outputs=["result"])
        ticket = begin(plan, work=root, store=trials, max_object_bytes=1)
        (root / "result").write_text("synthetic output")
        finish(ticket, dict(execution="completed", exit_code=0, summary="checked"),
               work=root, store=trials)
        trial_id = ticket.split(".")[0]
        self.assertEqual(verify(trial_id, store=trials, work=root)["status"], "PASS")
        (root / "lines/opacity.json").write_text("changed")
        self.assertEqual(verify(trial_id, store=trials, work=root)["status"], "FAIL")

    def test_store_must_be_explicitly_initialized(self):
        with self.assertRaises(FileNotFoundError):
            Store(self.tmp / "missing")
        self.assertFalse((self.tmp / "missing").exists())
        with self.assertRaises(FileExistsError):
            Store.create(self.store.root)


if __name__ == "__main__":
    unittest.main()
