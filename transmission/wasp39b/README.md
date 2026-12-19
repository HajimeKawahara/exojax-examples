# WASP-39b transmission spectra with JWST

Fit the NIRSpec G395H spectrum with PreMODIT, combine all four observed
channels using correlated-k distributions (CKD), or compare CKD tables.
The [observations and their sources](data/) are bundled with these examples.

![JWST radius ratios and an example HMC fit with a 95% predictive interval](figures/widehmc.png)

## Inspect the observations

Run these commands from `transmission/wasp39b/` with Python 3.12 and Git.
The requirements pin the [ExoJAX revision used for these examples](https://github.com/HajimeKawahara/exojax/commit/1d7fcd13bbeff4d3f12734a5f78f4cf8f3f50acd).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python examples/wasp39b_full_jwst_spectra.py --summarize-data --data-mode wide --opacity-mode ckd
```

Expect 3,899 samples across two NIRISS/SOSS orders (430 and 113),
NIRSpec/G395H (3,328) and MIRI/LRS (28). No opacity files are needed for
this step. Replace `--summarize-data` with `--plot-data-only` to save
`wasp39b_transmission_spectrum.png`.

## Choose a calculation

- [NIRSpec retrieval](examples/WASP39b_transmission_JWST-NIRSpec.py) uses
  [ArtTransPure](figures/transit.png), PreMODIT and NumPyro. Run
  `python examples/WASP39b_transmission_JWST-NIRSpec.py --opacity-root path_to`
  with `.db_CIA`, `.db_HITEMP` and `.db_ExoMol` under that directory.
  The script lists the molecules and writes results to `output_wasp39b/`.
- [Joint retrieval](examples/wasp39b_full_jwst_spectra.py) reads ExoMolOP
  HDF5 tables under `--ckd-root`. Put the CIA files in the `.db_CIA`
  subdirectory of the directory passed to `--opacity-root`.
  Inspect expected paths before running a forward model or sampling.
- [CKD comparison](examples/wasp39b_full_jwst_spectra_self_ckd.py) compares
  a table computed from individual lines against an external ExoMolOP table.
  The default H₂O sample from ExoJAX covers only 4301–4399 cm⁻¹.
  Use `--self-mdb-path` for a full line list.

```sh
python examples/wasp39b_full_jwst_spectra.py --check-inputs \
  --data-mode wide --opacity-mode ckd --molecules H2O,CO2 \
  --cia-pairs H2H2 --ckd-root .database --opacity-root path_to
```

Once the tables are available, replace `--check-inputs` with
`--check-forward --max-observed 32` for a short calculation.
The script header includes a full sampling command. Keep local tables,
opacity caches and posterior samples out of Git.

## Offline tests

The CPU tests use synthetic opacity tables and compact ExoJAX data.
They exercise input checks, forward models and gradients without running
a full retrieval.

```sh
python -m pip install pytest
JAX_PLATFORMS=cpu MPLBACKEND=Agg python -m pytest -q tests
```
