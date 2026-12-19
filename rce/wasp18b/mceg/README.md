# WASP-18b model records

Run from `rce/wasp18b/` after initializing the ExoJAX submodule.
The inspection environment reads the selected source files as data.
It works without JAX, NumPyro or an installed ExoJAX package.

```sh
python3.11 -m venv .venv-review
.venv-review/bin/python -m pip install -r mceg/requirements.txt
source .venv-review/bin/activate
python tools/review_rce_study.py --plan wasp18b.preparation
python tools/review_rce_study.py --model wasp18b.retrieval
python -m pytest -q --confcutdir=tests/mceg_metadata tests/mceg_metadata
```

The [study guide](studies/wasp18b/README.md) explains each use. The plan
currently reports `not_ready` for scientific preparation. A command with
`--require wasp18b.preparation` returns exit code 1 while that use is blocked.
An integrity error returns 2.

## Check a separate private archive

With the original research files on disk, supply the directory containing
the original `results/`, `mceg/`, `tools/` and provider source tree.

```sh
python tools/review_rce_study.py --archive /path/to/research-root --summary
```

The command reads the expected hashes from the public measurements and
resolves those references using the private tree's location map. It reads
the files in place. Leave out `--archive` for a public-only check.

## Track the models

The [inventory](studies/wasp18b/models.yaml) and [tracking file](studies/wasp18b/tracking.yaml)
cover the [physical model](studies/wasp18b/contract.yaml) and
[inference](studies/wasp18b/inference.yaml). Check them directly with MCEG.

```sh
study=mceg/studies/wasp18b
python -m mceg coverage . --inventory "$study/models.yaml" \
    --tracking "$study/tracking.yaml" --stage exploration
```

## Historical evidence

The [frozen provider contract](contracts/radiative_convective_equilibrium.yaml)
preserves the original symbolic definitions and the
[November C482 rejection](evidence/rce_review/). The December experiments
use a different atmosphere. The current library contract belongs to
[ExoJAX](https://github.com/HajimeKawahara/exojax).

The transfer preserves original repository names, paths and file hashes
in historical subjects. The [location map](artifact-locations.yaml) resolves
the earlier inspection environment, archived test source and provider files.
The [study map](studies/wasp18b/artifact-locations.yaml) resolves older versions
of the trajectory helpers for an audit with the private archive. Keep future
decisions with the study and use the new repository and revision for new work.
