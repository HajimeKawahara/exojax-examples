# Methods, verification and data sources

[Results](../README.md#results) · [Verification](#inspect-or-replay) ·
[Data and attribution](#data-and-attribution)

## How a water line moves

A misplaced absorption line can produce a positive and a negative
residual together. We recalculate the wavenumber from the difference
between the upper and lower energies in [POKAZATEL](https://doi.org/10.1093/mnras/sty1877).
Changing a level also moves other lines that share it. These predictions
let us test a proposed correction outside the original window.

For the [figure](../figures/water.svg), we apply the [W2024](https://doi.org/10.17605/OSF.IO/4E237)
energies to both ends of the [listed transitions](../tables/anchors.csv).
The upper level 153353 changes by +0.176135 cm⁻¹. The lower level also
moves, so the [predicted wavenumber](../mceg/evidence/reference.csv) of the
first line changes from 6575.37824 to 6575.55333 cm⁻¹. This agrees with
[hot water laboratory data](https://doi.org/10.1016/j.jqsrt.2017.10.016)
at 6575.547 ± 0.010 cm⁻¹. At 1.798287 µm the calculation includes a
second, blended transition. The [scores](../mceg/evidence/pinH_fixed.csv)
separate the contribution of 153353 from that of the other levels.

## Seven H₂S lines in the water blend

The [upper panel](../figures/h2s.svg) uses the combined light of A and B
in IGRINS order 90 on 21 April 2018 (`SDCH_20180421_0035.tar.gz`).
The [40 samples](../figures/h2s_profile.csv) span 1.98110–1.98165 µm.
They come from `rrSulfur_profiles.csv`, with the contrast from
`rrSulfur_fits.csv`. The [replay record](../mceg/evidence/repRrSulfur.csv)
gives both source hashes. The [model](../scripts/rr_science.py) stores the
effect of removing seven lines in units of transmission times contrast.
Adding `no_seven × max(tr, 0.05) × contrast` to `base` recovers the
predicted relative flux without those lines.

For the lower panel, [selection_audit.py](../scripts/selection_audit.py)
reverses the sign of the projected gain for removing the lines and takes
the median for each date. The [20 daily values](../mceg/evidence/contrast_dates.csv)
use 56 comparisons within ±50 km/s at a transmission cut of 85%, nuisance
scale 1 and at least two pixels within ±6 km/s. Positive values favor keeping the lines.
The dates cover three seasons and share model uncertainties.

## Tests outside the water list

The [survey matrix](../mceg/evidence/expanded_matrix.csv) distinguishes line
list coverage, elemental limits and test results in the 18 open regions.
It includes 107 molecular and 31 atomic categories. The 165 tables
with sufficient in-band strength give 21,780 component tests at three
temperatures over 18 primary and 4 overlapping windows. The
[isotope and rainout check](../mceg/evidence/expanded_best.csv) constrains
abundances transferred from other orders. Empty lists and an unknown
equilibrium abundance carry no exclusion. KOH and SiO₂ (`carrierSuper.csv`)
are additional binned spectra with coverage only through 6000 cm⁻¹.

[ExoJAX](https://github.com/HajimeKawahara/exojax/tree/ba07a0c0f1d2ec1ecbdb29c55272c085520af9c6)
supplies the opacities, radiative transfer, rotation and
[OrthRAMP](https://github.com/HajimeKawahara/exojax/blob/ba07a0c0f1d2ec1ecbdb29c55272c085520af9c6/src/exojax/utils/information.py).
See [new_features.md](new_features.md) for the local code.
Start with the HF velocity check (`hf.csv`) and the
pixel masks (`coverage.csv`). Both atlas components have
order-specific velocities. The model comparisons use controls outside
the search windows, preserve missing samples and account for local
continuum, velocity, overlapping absorbers and correlated errors.
For a whitened and projected response with score `h` and squared norm
`q`, the improvement at fixed amplitude `a` is `2 a h − a² q`.
Positive values favor the change. These are descriptive comparisons on
selected windows. Overlapping orders, coadds and their contributing
exposures cannot be counted as independent confirmations.

Later science fits multiply the source and terrestrial transmission
before instrumental broadening. We compare the separate traces in
2020 (`rrOuter_templates.csv`) and
2021 (`rrMarch_templates.csv`) using control lines.
The 2021 component names disagree with both spectral templates and
relative pointing (`rr_orbit.csv`). All original labels
are preserved. Trials use spectral identity for these comparisons.

## Inspect or replay

### Redraw the figures

Run these commands from `identify_lines/` with NumPy, pandas and Matplotlib.
They use the [water samples](../mceg/evidence/pinH_samples.csv), the
[H₂S profile](../figures/h2s_profile.csv) and the daily values above.

```sh
python scripts/plot_water.py
python scripts/plot_h2s.py
```

### Check the files in this repository

Run these commands in `identify_lines/` with
[MCEG 0.2.3](https://github.com/HajimeKawahara/mceg/tree/11c80c1c37a1b58cd3bba16d52a5a76a93556f78)
installed. The [contract](../mceg/contracts/ishikawa.yaml) links each decision
to its evidence. This checkout includes the records of 1,282 trials,
including the parents of the trials used by these three decisions.
The [location map](../audit/locations.json) pairs each original path and
SHA-256 with the corresponding file in [scripts/](../scripts/) or
[tables/](../tables/).

```sh
sha256sum -c audit/manifest.sha256
for decision in regional_closeout principal_replays selection_scope
do
    python -m mceg check mceg/contracts/ishikawa.yaml --decision "$decision" \
        --root . --artifact-locations audit/locations.json --trial-store mceg --plain
done
python -m mceg trial graph --store mceg --study luhman16.ishikawa
```

### Read the full study audit

The [trial inventory](../audit/trials.csv) covers all 1,997 trials. All 57
[scoped decisions](../audit/decisions.csv) passed in the full workspace.
The trial and [storage](../audit/storage.json) audits describe the original
workspace before the [local archive was reduced](#check-the-retained-local-archive).
The [overall check](../audit/contract.txt) returned UNKNOWN for
`evidence_reuse`. The [numerical comparisons](../mceg/evidence/reproducibility.csv)
record the separate replays of 33 products from 20 trials.

The reports give filenames for intermediate results held locally.
Links inside the original [regional review](../mceg/evidence/regions.md),
[follow-up](../mceg/evidence/open_review.md) and [water note](../notes/w2024_289313.md)
also refer to files in that archive. These records retain their original
paths so their hashes can be checked. For the two code examples in the
water note, see [catalog.py](../scripts/catalog.py#L26-L36) and
[model.py](../scripts/model.py#L128-L137) in the scripts directory.

### Prepare the local workspace

The original analysis reads files such as [table4.csv](../tables/table4.csv)
from its working directory. For the survey or a replay, run the following
once from `identify_lines/`. The figures and MCEG checks above work directly
from a checkout.

```sh
python scripts/prepare_workspace.py
```

The [setup script](../scripts/prepare_workspace.py) creates links in
`work/analysis/` and indexes the same inputs by SHA-256 in `data/versions/`.
The links share storage with the source files. Keep the inputs on the
same filesystem and treat them as read-only.

### Check the retained local archive

The local MCEG archive retains all 1,997 trial records and 5,652 objects.
We removed 110 downloadable ExoMol transition files (64.70 GiB) from the
object store. We kept every archived output and all seven locally filtered
H₂S transition files. The [download list](../audit/exomol_transitions.csv)
gives the URL, compressed size in bytes and SHA-256 for each omitted input.

The full local archive includes `mceg/retention.json`. Git tracks its
[checksum](../audit/retention.sha256) alongside the download list. To check
the retained objects and trial history, run these commands with
[MCEG 0.2.4](https://github.com/HajimeKawahara/mceg/tree/b511d0026f75b4ae94b29b83b36a82f34e9a6ba2)
in the local archive. For a regular checkout, use the
[repository checks](#check-the-files-in-this-repository).

```sh
sha256sum -c audit/retention.sha256
python -m mceg trial audit --store mceg --sha256 "$(cut -d ' ' -f1 audit/retention.sha256)"
```

`trial audit` checks the retained snapshot. Individual `trial verify` checks
still require each originally archived input. For an omitted file, look up
its hash in the download list. Reuse a matching file from `data/` or download
it from ExoMol. Check the compressed bytes against the recorded SHA-256
before restoring a separate copy to `mceg/objects/sha256/<first two hex digits>/<sha256>`.
Keep the input at its original path from `start.json` for numerical replay.

### Replay with the full local archive

Raw observations, intermediate files, work directories and archived
MCEG objects stay local. Restoring earlier trials requires those files.
The archived [audit script](../scripts/audit_study.py) expects the
[original directory layout](https://github.com/HajimeKawahara/exojax-examples/tree/8e224e5edb2ad8375d3537f23ed441ba49ffed11/identify_lines).
For checks in this layout, use the location map above.
The study used Python 3.12, NumPy 2.1, JAX 0.10.0 and ExoJAX ba07a0c.
Earlier trials used MCEG d67531e, deb45ab and 1130cab. Trial settings
record the revisions. Treat hard-linked inputs as immutable.

New trials use the [MCEG storage limit](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/trials.md#limit-storage-for-large-local-files).
The [trial helper](../scripts/stage_trial.py) calls `trial.begin` with
`max_object_bytes=262144` (256 KiB), down from 1 MiB so each APOGEE
visit also fits the reference policy. MCEG records larger files by
path, size and SHA-256. Keep the referenced files and an independent
backup. Hard links share a single underlying file. Earlier trials
still depend on their original objects. To verify a limited trial,
pass its working directory, including its referenced outputs.

```sh
job=dual106
id=$(cut -d. -f1 "work/$job.ticket")
python -m mceg trial verify "$id" --store mceg --work "work/$job"
```

For a numerical replay, [the helper](../scripts/stage_trial.py) checks local
data against the trial hashes, links each matching file and restores the
small Python sources from the archive. A missing or changed data file
stops staging. Use a new directory on the same filesystem.

```sh
id=a0ddcc50e2ca404b9987f59e6f885001
python -m mceg trial verify "$id" --store mceg
python scripts/stage_trial.py "$id" work/replay-water
(cd work/replay-water && python check_water.py > water.csv 2> states.txt)
diff mceg/evidence/water.csv work/replay-water/water.csv
```

### Start the initial survey from a fresh checkout

Put the flat files from `fitted_models_and_spectra`
and both `fig?_panel_c_to_i_best_fit_parameters_in_each_order.txt` files
in `data/`. Add [W2024.zip](https://osf.io/download/4sgh7/) and the
[POKAZATEL states](https://www.exomol.com/db/H2O/1H2-16O/POKAZATEL/1H2-16O__POKAZATEL.states.bz2).
Install the study dependencies, including ExoJAX, and
[prepare the workspace](#prepare-the-local-workspace).
Subsequent trials declare additional inputs.

```sh
cd work/analysis
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python scripts/check_atlas.py hf
python scripts/check_atlas.py coverage
python scripts/check_water.py
```

## Data and attribution

Ishikawa et al. (2025) supplied the atlas, fits and per-epoch data.
The requested [Zenodo record](https://zenodo.org/records/15001025)
returned HTTP 403. We used the authors' [Harvard Dataverse v1.0](https://doi.org/10.7910/DVN/TKY3KC)
and verified the MD5 values for 92 coadds and both order-fit tables.
Byte identity with Zenodo is unverified.

- [Tannock et al. (2022)](https://arxiv.org/abs/2206.03519) and
  [Dataverse v1.1](https://doi.org/10.7910/DVN/DV1ZLR) supply the T6 test.
- The [RRISA archive](https://igrinscontact.github.io/RRISA_reduced/)
  supplies the 2018, 2020 and 2021 IGRINS comparisons. The relevant
  Gemini South programmes are GS-2018A-Q-114, GS-2020A-Q-204 and
  GS-2021A-DD-104. Consult the [usage agreement](https://igrinscontact.github.io/usage_agreement/)
  before publication for the required acknowledgements, references
  (Park et al. 2014, Mace et al. 2016 and 2018, Sawczynec et al. 2025,
  Sim et al. 2014, Kaplan et al. 2024) and two-week pre-submission review.
- The L dwarf controls (`analog_archive.csv`) also use
  RRISA observations from GS-2018A-Q-129, GS-2018A-Q-304, GS-2018A-Q-309,
  GS-2020A-Q-141, GS-2020B-Q-111, GS-2020B-Q-247, GS-2020B-Q-319,
  GS-2021A-Q-207, GS-2021B-Q-122, GS-2021B-Q-205 and GS-2022B-Q-128.
- Based on observations collected at the European Southern Observatory
  under ESO programmes 290.C-5200(B) and 0100.C-0732(A) for the
  [X-shooter comparisons](https://www.eso.org/sci/observing/phase3/data_releases/xshooter_echelle.pdf)
  and 110.23RW.002 for CRIRES+. See [de Regt et al.](https://arxiv.org/abs/2602.03409),
  the [CRIRES+ collection](https://doi.eso.org/10.18727/archive/96),
  [CalSelector](https://eso.org/cms/application_support/calselectorInfo.html)
  and the [pipeline manual](https://ftp.eso.org/pub/dfs/pipelines/kit_devel/cr2re-pipeline-manual-1.6.7.pdf).
  Other comparison and calibration data use programmes 108.2240.001,
  108.22A7.001, 108.22CH.001, 108.22PH.003, 108.22PH.005, 109.22Z0.001,
  109.23FA.001, 109.23FA.002, 109.23HN.001, 109.23HN.002, 110.23RC.001,
  110.2447.001, 111.24MB.001, 111.24SC.001, 111.24SC.002, 111.254J.003,
  112.25HX.001, 112.25VY.001, 112.25ZR.001, 113.26GE.003, 114.273N.001,
  114.27HY.001, 114.27P7.001, 115.28FF.001 and 60.A-9051(A).
- The original CRIRES tests (`classic_lines.pdf`) use ESO
  programmes 291.C-5006(A), 292.C-5034(B), 092.C-0847(A) and 093.C-0335(A).
  See the [instrument manual](https://www.eso.org/sci/facilities/paranal/instruments/crires/doc/VLT-MAN-ESO-14500-3486_v90.pdf)
  and [Bedin et al.](https://doi.org/10.1002/asna.20230158).
  The SIMP comparison uses 109.22YQ.001 and 116.2952.001.
  The [J0559−14 test](../mceg/evidence/cold_offset.csv) uses CRIRES+
  programme 110.23RW.005, product `ADP.2026-10-05T14:46:20.407`.
  See [Zapatero Osorio et al.](https://doi.org/10.1086/505484).
  See [Gagné et al.](https://arxiv.org/abs/1705.01625).
- The cooler-star checks use the
  [CARMENES templates](https://carmenes.cab.inta-csic.es/gto/jsp/tellurics_tac.jsp)
  and the NSO/Kitt Peak FTS sunspot atlases
  [spot1](https://nispdata.nso.edu/ftp/pub/atlas/spot1atl/),
  [spot2](https://nispdata.nso.edu/ftp/pub/atlas/spot2atl/) and
  [spot5](https://nispdata.nso.edu/ftp/pub/atlas/spot5atl/).
  NSO/Kitt Peak FTS data used here were produced by NSF/NOAO.
- The visit catalog (`apogee_visits.csv`) and
  sky measurements (`apogee_sky.csv`) use
  [SDSS-IV APOGEE DR17 spectra](https://www.sdss4.org/dr17/irspec/spectra/)
  with the [survey bitmasks](https://www.sdss4.org/dr17/irspec/apogee-bitmasks/).
  See the [survey credits](https://www.sdss4.org/collaboration/citing-sdss/),
  [spectral libraries](https://www.sdss4.org/dr17/irspec/apogee-libraries/),
  [line tables](https://dr17.sdss.org/sas/dr17/apogee/spectro/speclib/linelists/turbospec/),
  [Smith et al.](https://arxiv.org/abs/2103.10112) and
  [Silva-Andrade et al.](https://doi.org/10.3847/1538-4357/ae8bad).
- Laboratory comparisons include [hot ammonia](https://doi.org/10.1016/j.jqsrt.2016.11.009),
  [ammonia assignments](https://doi.org/10.1016/j.jqsrt.2021.107961),
  the [water torch](https://doi.org/10.1016/j.jms.2006.03.001) and
  the [gas cell spectra](https://github.com/KoHosokawa/Gascell_Exojax/tree/f487308da3ed9d15beff83b86974e23366759e1e)
  of [Hosokawa et al.](https://arxiv.org/abs/2503.22031).
  For the pressure profiles and CO revisions see
  [Barton et al.](https://arxiv.org/abs/1610.09008),
  [Yousefi et al.](https://doi.org/10.1016/j.jqsrt.2021.107557),
  [Gharib-Nezhad et al.](https://arxiv.org/abs/1905.11493)
  and [Ushakov and Medvedev](https://arxiv.org/abs/2506.12216).
