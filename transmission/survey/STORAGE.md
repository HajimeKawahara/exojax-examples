# Reusing molecular opacity grids

Run [opacity_store.py](opacity_store.py) from `transmission/survey` with the
survey environment. The store contains ExoJAX line cross sections in the
[grid.json layout](wasp39/opacities.py). The stellar spectrum, pixel response,
calibration, data, fit and prediction files stay with each target. Build the
response for the new visit even when reusing all its line tables.

## Find a grid and prepare a run

The local default is `work/opacity-store`. The migration linked it to a private
directory on the external disk. Override it with `EXOJAX_OPACITY_STORE` or
`--store PATH` before the subcommand. A missing store causes an error. Connect
the correct disk before reading it. Keep this store, all receipts and staged
jobs out of Git.

```sh
.venv/bin/python opacity_store.py list
.venv/bin/python -B check_opacity_store.py
```

Each row lists the band, frequency samples, pressure layers, temperature count
and range, and the full request key. The following example inspects the pilot
G395H reference grid using the private migration receipt.

```sh
key=$(.venv/bin/python -c 'import json; print(json.load(open("results/storage/wasp39-archive.json"))["grids"]["gridG3"]["key"])')
.venv/bin/python opacity_store.py spec "$key"
```

Check the full configuration against the new solver. A matching wavelength
band alone does not determine compatibility. A driver can export a request
from its own grid parameters using `opacity_store.request(recipe, grid)`.
The grid argument needs the same metadata as a finished grid, excluding the
`files` map. `find` requires an exact match and prints the key, or exits with
an error. Keep the request in the target's private work directory.

```sh
# With a previously prepared request and a new, unused job name
key=$(.venv/bin/python opacity_store.py find work/target/request.json) &&
    .venv/bin/python opacity_store.py stage "$key" work/target/linesG
```

The parent directory must already exist. The default stage reads and hashes
each stored array, then creates links in a fresh directory. Add `--copy` to
place independent read-only arrays on a faster disk, for example when loading
the same grid repeatedly. Staging never resumes an existing job. Use the
staged folder as a grid input. Use a separate output folder for a new solve.

Pin both regular files `linesG/grid.json` and `linesG/opacity.json` in the new
MCEG plan. The former contains the hash of each array. The latter records the
request key, recipe, staging mode and hash of the grid manifest. MCEG rejects
symlinks in direct reference paths. Check the payload separately via the
solver's hash checks or the store verifier. A full check without a key reads
each distinct array once and may take substantial disk time.

```sh
.venv/bin/python opacity_store.py verify "$key"
```

## Publish a completed grid

On a new machine only, choose a new private directory on a mounted disk
and initialize it once with
`python opacity_store.py --store /path/to/new-store init`. Point the environment
variable at this store before later commands.

Use the exact production recipe. Include the ordered `gases` array matching
the mass vector, the `exojax` source revision and the `generator` SHA-256 of
the producer code. Include any other parameters or dependency versions that
affect the calculation, such as the snapshot reader, isotopic weights, kernel,
temperature optimization range, precision and broadening conventions. The
pilot records both versions of its producer separately. Never copy a recipe
to a new calculation without checking these values.

```sh
.venv/bin/python opacity_store.py publish work/target/completed-grid --recipe work/target/recipe.json
```

Publish only completed, scientifically approved tables from the intended
calculation. The program checks file completeness, shape, float32 type,
byte counts and digests. It cannot establish the physical suitability of
the opacities. The request key covers the recipe and all grid parameters,
including exact temperatures, pressures, sampling, bounds, masses and
molecular snapshot digests. Each distinct array is stored once by SHA-256.
Adding temperatures to a grid reuses arrays with identical bytes. Disagreeing
outputs for the same request raise an error. The manifest appears only after
all objects pass checks. An interrupted publication can be repeated. Keep
the existing objects until all their uses are accounted for.

## WASP-39 b archive

The full pilot tree is on the external disk under
`exojax-survey/transmission/survey/work/w39`. The original `work/w39` path
remains a real directory. Files pinned directly in trial plans and small
control files remain local. Large unpinned arrays and checkpoints link to
the archive. The shared store uses read-only hard links to verified copies
of completed arrays on the same disk. Interrupted trials remain in the
archive only. Avoid editing the archive or the store in place. Hard links
share the underlying bytes and provide no independent backup.

The private index `results/storage/wasp39-archive.json` gives the archive
path, inventory, original job names, trial IDs, manifest digests and grid keys.
The accompanying `wasp39-files.sha256` covers all regular files in the
archive. A copy of the receipts is on the external disk in
`exojax-survey/receipts`. The original MCEG trial store, code, environment
and study release remain in this workspace.

For an independent restore check, set `archive` to the archive directory
listed in the index. The first check reads the whole archive. Restore to an
empty directory on a filesystem with adequate free space and preserve hard
links, timestamps and private permissions, for example with `rsync -aH`.
Never synchronize an incomplete or disconnected view back over the archive.

```sh
receipts="$PWD/results/storage"
(cd "$archive" && sha256sum --quiet -c "$receipts/wasp39-files.sha256")
.venv/bin/python -m mceg state mceg/studies/wasp39.yaml --verify mceg/wasp39_release.json
.venv/bin/python wasp39/check_results.py
```

The two latter commands check the frozen release and aggregate tables.
For trial-level verification use the repository root as the MCEG work
directory for the pilot, and `transmission/` for the earlier joint
calibration trial. Preserve historical failure and interruption states.
