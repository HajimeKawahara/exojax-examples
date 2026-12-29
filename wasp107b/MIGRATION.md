# Moving the WASP-107 b study

Use Git for the study code and a private transfer for the research files.
The archive is for the same user's research environment. It includes
spectra, licensed molecular data, logs and local MCEG tickets. Keep it
off public remotes. Use an empty destination and a private umask.

## Source server

From the repository root, review the code list and checksums.
The normal Git index is untouched by the handoff. Stage only the
listed files if preparing the commit.

```sh
h=wasp107b/work/handoff
sha256sum -c "$h/git/git.sha256" --quiet
git add --dry-run --pathspec-from-file="$h/git/paths.txt"
git add --pathspec-from-file="$h/git/paths.txt"
git diff --cached --stat -- wasp107b
```

The list covers this guide, local instructions, ignore rules, GPU and
unified sources, the environment script and seven shared Python files.
The equivalent patch in `git/code.patch` can be applied once at the
repository root on the recorded base, if the code was not sent by Git.
Use one code route. Make sure the destination has the same tracked
`transmission/wasp39b/data/jwst_nirspec_g395h_disp.fits`.

After the code has been pushed, transfer the private directory over SSH.
Replace `user@host` and use a destination directory that does not exist yet.

```sh
scp -rp "$h/scp" user@host:wasp107b-transfer
```

For the smaller transfer, take the files listed in `CORE.sha256`
and that checksum file. The alternative command below keeps the same
remote layout. Start from the repository root and use an empty target.

```sh
(
    cd "$h/scp" || exit 1
    mapfile -t files < <(awk '{print $2}' CORE.sha256)
    ssh user@host 'umask 077 && mkdir wasp107b-transfer' &&
    scp -p CORE.sha256 "${files[@]}" user@host:wasp107b-transfer/
)
```

See `scp/SIZES.tsv` for compressed bytes, extracted bytes and file
counts. The full set retains the original catalogs, the previous
GPU study's opacity files and historical scripts.

| Archive | Contents | Destination | Core |
|---|---|---|---|
| runtime | Selected ExoJAX tree, local wheels, tests, ExoDepot snapshot and package versions | study | yes |
| gpu_data | Released visits, calibration, prior GPU fits and supporting inputs | study | yes |
| molecules | Four large middle-band molecular snapshots restored as ordinary files | study | yes |
| unified | Five-visit fits, spectra, checkpoints, molecular archives and saved sources | study | yes |
| records | MCEG plans, metadata and the objects used by both GPU analyses | study | yes |
| reports | Reports, illustrations, method notes and tables | study | yes |
| home_runtime | Two CIA files and four refractive-index tables | home | yes |
| catalogs | Original line database files under work/db | study | no |
| home_sources | External molecular inputs used to rebuild the snapshots | home | no |
| legacy_opacity | Eight earlier GPU opacity files | study | no |
| history | Earlier CPU scripts isolated under work/history/cpu | study | no |

## Destination

Use a fresh checkout at `~/exojax-examples`. The commands below assume
Bash, GNU tar, zstd and coreutils. Allow room for both the transfer
and the unpacked files. Keep the existing relative paths. Check the
hashes before extracting. The extraction refuses to overwrite files.
If your home directory already contains any of the listed assets,
check for collisions first and compare the individual hashes.

```sh
set -euo pipefail
umask 077
cd ~/wasp107b-transfer
sha256sum -c SHA256SUMS --quiet
repo="$HOME/exojax-examples"
study="$repo/wasp107b"
(cd "$repo" && sha256sum -c "$HOME/wasp107b-transfer/git.sha256" --quiet)
for name in runtime gpu_data molecules unified records reports catalogs legacy_opacity history; do
    tar --zstd --no-same-owner --no-same-permissions -xkf "$name.tar.zst" -C "$study"
done
for name in home_runtime home_sources; do
    tar --zstd --no-same-owner --no-same-permissions -xkf "$name.tar.zst" -C "$HOME"
done
(cd "$HOME" && sha256sum -c "$HOME/wasp107b-transfer/sources.sha256" --quiet)
```

For the core transfer replace `SHA256SUMS` with `CORE.sha256`, use only
the core archives in the loops and skip the full sources check.
The latter checks 247 inputs, including the 12 former SSD links.
External file URIs in the original trial records retain their original
absolute paths.

## Environment and verification

The original host used Linux x86-64, Python 3.12.2, JAX 0.10.0 with
CUDA 12 and an 80 GB A100. See `work/unified/runtime/versions.json`.
Recreate the environment. The local wheels contain OrthRAMP, MCEG 0.3.2
and ExoGibbs. Standard scientific packages, the driver and CUDA libraries
are host dependencies. With a compatible Python installation that
already supplies the scientific packages, use

```sh
cd ~/exojax-examples/wasp107b
python3.12 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-index --no-deps --ignore-installed work/unified/wheels/*.whl
source unified/env.sh
.venv/bin/python -B unified/status.py 3
.venv/bin/python -B -m mceg state mceg/studies/unified.yaml --verify mceg/unified_release.json
.venv/bin/python -B unified/verify_transfer.py
```

For a new Python environment install the dependencies in
`work/unified/runtime/requirements.txt` before the three local wheels.
The Nautilus wheel is read directly under `work/gpu/sampler/`.
On compatible hosts add `work/gpu/timepkg` and `work/gpu/limbtime`
to `PYTHONPATH` for the historical transit timing scripts only.
This is a reconstruction guide for a CUDA 12 host. It is not an offline
mirror of PyPI. The host used a development build of astroquery.
The earlier GPU timing extensions are specific to the original platform.
Use the full transfer for `unified/verify_transfer.py --prior-gpu`.
The check reads a large volume of data and preserves failed and interrupted
trials. Historical CPU metadata is retained without the old object store.
Leave the 52 superseded scripts outside the import path. One of them
has the same module name as the current ExoJAX grid driver.

Before numerical work verify the backend and run the tests.

```sh
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python -B -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu" and jax.config.x64_enabled'
.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  work/unified/21ad0c5f/tests/unittests/opacity/premodit/test_lbderror.py \
  work/unified/runtime/orthramp/tests
```

The per-temperature opacity grids, response caches, the old virtual
environment and `/dev/shm` are excluded. To restore the 37 molecular
snapshots on a fresh host, use the recorded private paths once.

```sh
d=$(mktemp -d)
MCEG_RESULT="$d/trace.json" .venv/bin/python -Bu unified/line_archive.py trace
mkdir "$d/local"
MCEG_RESULT="$d/local/result.json" .venv/bin/python -Bu unified/line_archive.py local
cat "$d/trace.json" "$d/local/result.json"
```

See [the private guide](unified/README.md) for regenerating grids with
new job names. A single 72-layer, seven-temperature, twelve-gas table
at 4,194,304 points takes about 189 GiB. Use `WASP107_DISK=1` on the
opacity command for local disk storage. Keep the decision and original
trial files immutable. Keep the reserved observations and unused
orders closed. They are excluded from both transfers. New data require
a new registered prediction and a verified access gate.
