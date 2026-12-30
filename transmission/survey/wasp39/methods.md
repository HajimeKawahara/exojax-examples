# WASP-39 b calculation

Run from `transmission/survey`. See the [registered test](protocol.md),
[observations and attribution](../../wasp39b/data/) and
[MCEG study](../mceg/studies/survey.yaml). All spectra in this experiment
are already reduced. The wavelength range is 0.874–11.875 µm in channel
centers with gaps. The G measurement is the Tada spectrum, S is the
[Carter and May](https://zenodo.org/records/10161743) fitted limb-darkening
order 1 scale 2 spectrum, and M is the
[Powell et al.](https://zenodo.org/records/10055845) Eureka product.

The two G detectors contribute 1,415 columns at 2.750–3.718 µm and 1,913
at 3.823–5.099 µm. Their median spacings are 1.006 and 1.012 times the
tabulated dispersion per column. In addition to the detector gap there
are 22 spacings above 1.5 columns. Preserve all gaps. In this test
native means individual retained column measurements at the instrument
resolution. The R = 100, 300 and 600 reductions have 60, 178 and 354
means. The ten-column check groups retained columns and has 334 means.
It cannot reproduce binning of the original light curves.

## Model

Use the mass and stellar radius means from the
[ExoJAX example](../../wasp39b/examples/WASP39b_transmission_JWST-NIRSpec.py),
0.281 Jupiter masses and 0.939 solar radii. Fix both. Use a homogeneous
isothermal limb in hydrostatic equilibrium with variable gravity. Fit a
radius at 1 bar via its corresponding transit depth. The following priors
are independent and uniform in the tabulated coordinates. The H2 to He
number ratio in the remaining gas is 0.8547 to 0.1453. Recompute mean
molecular mass in each model. H2S is a nuisance absorber in every fit.

| Coordinate | Lower | Upper |
|---|---:|---:|
| 1 bar depth (ppm) | 12000 | 22000 |
| Temperature (K) | 600 | 1350 |
| log10 aerosol extinction cross section at 4 µm (cm² per molecule) | −32 | −24 |
| Aerosol exponent in (4 µm / λ)ᵃ | 0 | 6 |
| log10 H2O volume mixing ratio | −7 | −1.3 |
| log10 CO2 | −10 | −1.7 |
| log10 CO | −8 | −1 |
| log10 CH4 | −11 | −3 |
| log10 SO2 | −10 | −3.5 |
| log10 H2S | −9 | −3 |

ExoJAX PreMODIT uses first-order temperature dependence, a single
representative pressure width per line list, the real-space profile
kernel and an optimization interval of 500–1500 K. Use line opacities
at 600, 750, 900, 1050, 1200 and 1350 K and interpolate cross sections
linearly. Use 40 equal log-pressure layers from 10⁻¹⁰ to 1 bar and
Simpson chord integration. Compare the accelerated solver with
`ArtTransPure.run` using the same tables. These are numerical checks.
Absolute line strengths, the single broadening approximation, a uniform
limb and chemical completeness remain model assumptions.

| Band | Range (cm⁻¹) | Pilot points | Reference points | Finer test |
|---|---:|---:|---:|---:|
| G | 1860–3700 | 524288 | 1048576 | 2097152 |
| S | 3300–12099 | 1048576 | 2097152 | 4194304 |
| M | 700–2229 | 524288 | 1048576 | 2097152 |

Local catalogs comprise ExoMol POKAZATEL, UCL-4000, Li2015, ExoAmes
(G and M), AYT2 (G), HITEMP CH4 and HITRAN supplemental lines for
S-band SO2, S/M H2S and minor CO2. Apply terrestrial abundances to
ExoMol CO, 13CO, C18O and the main CO2 isotopologue. HITRAN strengths
already include isotopic fractions. Several catalogs use a 10⁻³² cm
line-strength cut at 900 K. Completeness at the hot end is unverified.
Include H2 and He Rayleigh extinction and 2011 H2–H2 and H2–He CIA.
Set CIA outside its table to zero, including H2–H2 below 1 µm.

## Response

[photo.py](photo.py) integrates photons over wavelength using 6, 14 and
24 Gauss–Legendre nodes in G, S and M. Truncate Gaussian support at six
standard deviations. Compare a subset with twice as many nodes. Use
the G dispersion file for pixel widths and resolving power, subtract
the top-hat variance from the tabulated Gaussian variance and include
6 km/s RMS orbital smearing. Retain sampled columns without gap filling.
Approximate S widths by a seven-point median of the local wavelength
increments and its resolving power by 700. Use the M half-widths from
the file and R = min(160, 40 + 24 (λ/µm − 5)). These are response
approximations. The adopted velocity of −87.33 km/s follows the
[expected G395H shift](https://renyuplanet.github.io/esparza-borges_2023_apjl_955_l19.pdf#page=4).
The wavelength solution for this extraction is uncalibrated here.
Use the same nominal shift in S and M where a resolution element is much wider.

Use a [PHOENIX spectrum](https://phoenix.astro.physik.uni-goettingen.de/data/HiResFITS/PHOENIX-ACES-AGSS-COND-2011/Z-0.0/lte05500-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits)
at 5500 K, log g = 4.5, solar metallicity. Weight incident log-wavenumber
intervals by Fλ λ² and continue with a matched Planck tail past 5.4 µm.
Compute the ratio of occulted and total photons before converting to
radius. Secondary G responses use −117.33, −58.4421 and 0 km/s,
a ±15% change in nominal FWHM, and a flat photon spectrum separately.

## Numerical workflow

Use Python 3.12.2, the survey environment, MCEG 0.4.0, JAX 0.10.0, CUDA 12,
Nautilus 1.0.6, scikit-learn 1.6.1, h5py 3.13.0, astropy 7.0.1 and HITRAN
API 1.2.2.3. The atmosphere requires CUDA with double precision enabled.
[env.sh](env.sh) uses a local source bundle under `W39_RUNTIME` containing
[ExoJAX](https://github.com/HajimeKawahara/exojax/tree/21ad0c5f49fc3eae40acc3c5cab39f9a1b3b0aec)
as `21ad0c5f/src` and ExoDepot as `depot`. The used ExoDepot methods match
[12c1553](https://github.com/HajimeKawahara/exodepot/tree/12c15539560fb90d8191f21ef201cafa3f61c7e2).
The local OrthRAMP package is version 0.1.0. The forecast, first score
and initial follow-up trials were recorded with MCEG 0.3.3. Each trial
records its starting version. MCEG 0.4.0 verified 151 completed pilot
trials, 94 recorded with 0.3.3 and 57 with 0.4.0, plus the separate
joint calibration test. Four failed and six interrupted pilot trials
remain in the store. Seven of those ten have incomplete captures.
No completed trial declares any of those ten as a parent.

Private opacity inputs live under `work/w39/inputs`. The checksum file
`work/w39/inputs.sha256` lists the stellar files, CIA tables and
`{G,S,M}_{gas}.npz` snapshots for [opacities.py](opacities.py).
The [snapshot reader](../../../wasp107b/gpu/grid.py) specifies their arrays.
A clean checkout lacks the licensed catalogs, environment and private
numerical records. Keep all three out of version control.

1. Prepare `coarse1` with [prepare.py](prepare.py). Build each opacity grid,
   then its normalized response. The pilot uses gridG2, gridS1 and gridM1
   with optG1, optS1 and optM1. Reference grids gridG3, gridS2 and gridM2
   have responses optG2, optS2 and optM2. [validate.py](validate.py)
   checks precision. [fit.py](fit.py) produces 18 starting fits in fits1.
2. [sample.py](sample.py) is the initial three-way pilot. For the estimates,
   [separate.py](separate.py) samples G alone and the two wide cases together
   in two independent repeats. Use 500 live points, f_live = 0.005 and
   post-exploration effective sample targets 3500 and 5000 respectively.
   Seed pairs are (13011, 19011) and (81381, 87641) plus the model index
   in the order all, H2O, CO2, CO, CH4, SO2. Use the pilot only to balance
   the two wide integrals. Check independent proposals with
   [coverage_check.py](coverage_check.py).
3. The proposal retains every fourth, eighth and eighth incident point
   of the pilot grids for G, S and M, with renormalized response rows.
   Keep every detector measurement. [replay.py](replay.py) substitutes
   reference predictions on all final draws. For a point in shell s,
   its contribution is likelihood times shell volume divided by the final
   draw count in that shell. Check this identity directly against Nautilus.
   Report the effective counts for each separate integral. Compare repeats
   as a diagnostic of numerical uncertainty.
4. [forecast.py](forecast.py) fixes numerical distributions and controls.
   [release.py](release.py) checks the pinned files, MCEG record and
   effective counts before writing an exclusive access record.
   [score.py](score.py) scores the test. Reuse the opened product for
   [noise](sensitivity.py), [calibration](optical_scores.py) and
   [residual](residuals.py) checks. A second scoring access is blocked.

Run the synthetic checks on the prepared workspace without reading the
column radii. The MCEG state command checks records and file identities.

```sh
source wasp39/env.sh
(cd work/w39/inputs && sha256sum -c ../inputs.sha256)
python wasp39/check_detail.py
python wasp39/check_forecast.py
python wasp39/check_noise.py
python wasp39/check_results.py
python -m mceg check mceg/contracts/wasp39.yaml --assessment test39 --root .
python -m mceg check mceg/contracts/posterior.yaml --assessment score39 --root .
python -m mceg state mceg/studies/survey.yaml --require-deliverable investigation --require-decision pilot39/open39
```

[run.py](run.py) records each step with a new job name. See the trial store
under `results/trial-store` for the exact local commands and dependencies.
Files above 8 KiB are kept by reference. Verify with the repository root
as the MCEG work directory. The release gate concerns this public example
only. The survey release decision for independent visits remains separate.

The [overview](overview.py) can be regenerated with Matplotlib from
the aggregate tables alone. Set `W39_JOB` to the destination directory.

## Secondary diagnostics

[precision.py](precision.py) estimates integration noise at fixed
Nautilus shell volumes. Within each shell, compute the sample covariance
of the six normalized weights and multiply by the draw count. Sum over
shells, runs and independent models. Apply the contrast matrix to this
covariance of log integrals. This retains covariance between samplings
and between the two wide fits. These delta-method errors exclude
uncertainty in the shell construction, adaptive allocation and missed
modes. Report the spread between independent runs as well.

For a compression check, keep just the five frozen gas projections in
each wavelength range. Use their full Gram matrix for the noise
covariance in ExoDepot's `contrast_update`. Compare their update with
the joint score on all 3,150 details and compute KL(native || compressed)
on the same draws. [directions.py](directions.py) also uses OrthRAMP
to remove local atmospheric and calibration directions from gas
injections. This fixed-profile calculation has a separate null from
the posterior mixture forecast. Check the OrthRAMP norm by least
squares after normalizing the nonzero nuisance columns. The
[injection grid](../mceg/evidence/injections39.csv) starts at the full
GS fit. The rows marked `refit` and the [observed projections](../mceg/evidence/directions39.csv)
use an independently optimized atmosphere for each omission.

[convergence.py](convergence.py) draws from an equal mixture of the
reference binned and native posteriors for each case and model. Evaluate
both likelihoods on the new grid. For each posterior, use the ratio of
its density to the mixture density to average the likelihood ratio.
The difference of the two log means estimates the change of the
conditional log score. Use paired contributions for the Monte Carlo
error of this extra subsampling step. Repeat with double spectral
sampling, with 80 pressure layers and with temperature nodes every
75 K separately.

The 75 K check gave fewer than 200 effective contributions for the
CO₂ update with GS and GSM. Its estimate also differed by several
natural log units from the 150 K estimate. This triggered a separate
temperature test after opening the observations. Hold the optical
model, priors, 40 layers and reference spectral sampling fixed.

1. Retain the 11 existing temperature nodes and evaluate 30 intervening
   nodes to span 600 to 1350 K at 18.75 K. Check identical pressure
   grids, catalog fingerprints and file digests before sharing old nodes.
2. For the full atmosphere and the CO₂ omission, run Nautilus separately
   for binned and native data on this new table. As before, separate
   G from the GS and GSM mixture. Use 500 live points, effective targets
   of 3,500 and 5,000 and every eighth, sixteenth and sixteenth incident
   point in G, S and M respectively for the proposals. Use seeds 453831
   and 951341 plus 1,000 for the wide fits, 3,000 for native measurements
   and the model index. Use the initial results only for constants that
   balance the two auxiliary wavelength selections. The first wide
   binned proposal concentrated much of the sampling variance in a
   shell near the upper H₂O and CO limits in the CO₂ omission. Increase
   the live count to 1,400 for the second wide binned run, keeping the
   prior and integration targets fixed.
3. [temperature.py](temperature.py) replaces the proposal spectra with
   the full reference wavelength sampling on every draw at three
   temperature spacings. Load eleven temperature nodes at a time with
   shared endpoints. Check the direct native likelihood against the
   binned and contrast factorization. Compare the separate integrals
   with the balance heuristic and inspect the tail of the original
   GS projection. All three grids share the new draws. The earlier
   75 K subsampling check used different draws. Repeat that check at
   18.75 K on 4,096 draws per model and wavelength selection to assess
   the other four omissions. Prefer direct integration for CO₂.

For the temperature test, keep estimates based on disjoint binned and
native draws. Also evaluate each density on all four designs, using
the same shell balance as below. Compare the results of balancing
within each independent binned and native pair. In the CO₂ omission,
track posterior mass at CO above 1% as a diagnostic of the warm
solutions. This threshold was chosen after inspection. No atmosphere
is excluded by this diagnostic.

## After the first score

The original estimate comes from the registered binned posteriors.
Inspect the [forecast](../mceg/evidence/registration39.json) before using
the following exploratory calculations. They all reuse the opened data.

- [locality.py](locality.py) removes each of the 178 bins in turn from
  the GS projection. Remove the same bin from the predicted distribution
  and normalize the remaining direction to unit length. Repeat on each
  detector alone. Keep the training posteriors fixed.
- [resolution.py](resolution.py) computes marginal odds in 12 binning
  schemes at four phases. Each row of the whitened mean operator contains
  the square roots of the inverse-variance weights. Project the native
  likelihood onto these rows. Check the original R = 300 likelihood and
  the identity at R = 10000 on every included draw. The latter setting
  simply isolates each retained column.
- [optical_scores.py](optical_scores.py) compares the conditional
  log density of the all-gas model under six alternative responses with
  that at the nominal settings. A further sensitivity test averages the
  likelihoods at −117.33, −87.33 and −58.4421 km/s with probabilities
  0.25, 0.50 and 0.25. Apply this same discrete prior separately to
  every model and sampling before taking ratios. This prior illustrates
  calibration uncertainty. It is not an estimate of the velocity.
  Compute the native and binned ratios separately, using the same
  data in each ratio. The two original replay
  filesets used NumPy scalar notation for a dimension in the auxiliary
  memory-map header. The reader verifies the saved checksums, exact header
  and byte count before mapping those arrays. Later writes use an integer.
- [extraction.py](extraction.py) reads the Carter and May G395H tables
  from the tail of the Zenodo ZIP in `work/w39/carter.footer`. The local
  copy spans bytes 1734197567–1738391870 inclusive. Keep the intervals
  with retained column centers covering 80–120% of the tabulated width
  by summed dispersion. Average Tada radii and frozen GS mean predictions
  with the same inverse-variance weights. Compare to fitted or fixed
  limb-darkening products with their own errors and, as a diagnostic,
  with the Tada errors on both. Rebuild R = 300 bins on the matched grid.
  Report the log likelihood ratio of the two **fixed mean** predictions
  on the within-bin contrasts. This approximation cannot reconstruct
  a light curve fit or supply a new Bayes factor. Separately compare
  the published R100 radii to averages of scale 1 and Tada radii.

Some gas-free posteriors lost support after the native likelihood update.
[refit.py](refit.py) samples a mixture of the binned, native and
five-projection likelihoods from the same prior for the full model and
the H2O and CO2 omissions. Independent seed pairs (narrow, wide) are
(10931, 46711) and (92811, 65751) plus the same model indices as before.
Use 550 live points and effective targets of 6000 and 7600. The initial
scores only set proposal shifts. Each likelihood is still integrated
separately. Recompute the reference spectrum on every draw.

[pool.py](pool.py) uses the balance heuristic from
[ExoDepot shared evidence](https://github.com/HajimeKawahara/exodepot/tree/12c15539560fb90d8191f21ef201cafa3f61c7e2/methods/shared_evidence).
The two proposal likelihoods differ, so work with their shell densities
and the common reference forward calculation. Pair each initial run
with its follow-up. At every point in the unit prior cube, add the
post-exploration draw counts per unit volume from the containing shells
of both designs. Divide each likelihood by this total density. Keep G
and the two wider cases separate. Check duplicates, point order and the
individual shell volumes. Average the two resulting independent integral
estimates. [followup.py](followup.py) reports this sensitivity to
sampling separately. As a check, also compute the binned integral
from the initial proposals alone and the native integral from the
follow-up proposals alone. Keep the original filters, powers and outcomes.
Compare each design's support for the other design's target with
[ExoDepot](../uses/coverage39.md). Report the binned result from the
initial design and the native result from the follow-up as donors.
To probe competition between CO and CO2, replace the log-uniform CO
prior by a uniform one in linear mixing ratio or reduce its density
per log interval by half for every factor of ten increase. Use the
original endpoints in both tests. Test only H2O and CO2 omissions.

## Changes to the measurement model

[noise.py](noise.py) applies an AR(1) process to errors divided by
the reported uncertainties, resetting at gaps above 1.5 dispersion
elements. Propagate that covariance to the exact same bins. Test
correlations of −0.10, 0.15 and 0.25 separately. The stellar test adds
one shared linear nuisance with a zero-mean Gaussian prior. Its standard
deviation corresponds to a 2% difference in covering fraction with
blackbody temperatures of 4800 and 5500 K. This is a sensitivity scale.
No spot coverage was measured. [Dense covariance checks](../mceg/evidence/noise39.csv)
include both terms and the detector offsets.

[filter_noise.py](filter_noise.py) keeps the 15 GS projection vectors
fixed. Project the entire noise covariance into the space of those
vectors and the 178 original means. Use ExoDepot to condition their
Gaussian law on the means, including the change of conditional means
under correlations. Reweight the binned posteriors and evaluate each
one-dimensional tail. These are post-release sensitivity checks.

[alternate.py](alternate.py) compares 1,090 matched G395H intervals
at scale 1 with their 176 means at R = 300, always including S.
Use the same response rows and interval selection for Tada averages
and the Carter and May fits. Use each product's own errors. The mapping
approximates the response with the retained column centers. The
[mean comparison](../mceg/evidence/extraction39.csv) and
[offsets](../mceg/evidence/offsets39.csv) also cover other widths.

Where reweighting fails, [alt_refit.py](alt_refit.py) draws directly
from a mixture of the two likelihoods with 450 live points and an
effective count target of 4,200. Evaluate every final draw on the
reference grids. Seeds before adding the model index are 115101 and
118141 for fitted limb darkening, 225121 and 228191 for fixed limb
darkening, and 335151 and 338131 for the stellar test using individual
Tada columns. These independent integrations reuse the same transit.

The fitted and fixed limb-darkening products both gave a smaller CO
update than the Tada averages. To isolate the effect of the weights,
cross the radii and errors of the fitted product and Tada on the same
1,090 intervals. Hold the response, 176 bin memberships and SOSS fixed.
Check that switching the errors changes the likelihood and the weights
of the bin means together. The median ratios of fitted to Tada errors
on NRS1 and NRS2 are 1.18 and 1.36. The swapped uncertainties are
hypothetical. Neither combination defines an additional observation.

Check [proposal support](../mceg/evidence/alternateChecks39.csv) first.
Refit the full atmosphere and the H₂O, CO₂ and CO omissions from both
crossed designs. Use 407321 and 409781 for Tada radii with the fitted
errors (`TadaFitErr`), 501143 and 504061 for the reverse (`FitTadaErr`).
Use the same seed offsets and numerical settings as the other refits.
