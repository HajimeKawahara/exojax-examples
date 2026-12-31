# HAT-P-11 b independent transit test

Draft, 2026-12-31 UTC. [Eligibility](eligibility.md) covers public metadata
only. No visit is authorized for access. The following choices are proposals
to test on simulations and record before use.

## Question and split

Does keeping the G395H columns in the first fit improve prediction of
within-bin structure on a different transit, given the same SOSS data?
Use the observing dates to assign the visits. Never reverse the split.
S was observed after G2. This tests a held-out transit with a later
auxiliary observation, so it cannot demonstrate a real-time forecast.

| Role | Visit | Permitted use after separate approval |
|---|---|---|
| G1 | 04105002001 | One independent extraction for both samplings |
| S | 05924001001 | Same CLEAR order 1, support, covariance and calibration in both wide fits |
| G2 | 04105001001 | Entire visit reserved for one joint scoring run |
| M | 02950003001 | Separate extension adding LRS to both wide fits, only if locked in advance |

Keep G2 raw exposures, light curves, quality flags, wavelength and error
arrays, masks, white light, bin means and residuals closed. Exclude combined
products and fits that used both visits to infer geometry, contamination,
limb darkening, wavelength shifts or systematics. Use externally fixed
priors and reduce each visit in isolation. An alternate extraction of one
exposure counts as a sensitivity check. Split development by host.

## Measurement and fits

Use transit depth in ppm. If the fitted quantity is a radius ratio, push
its joint samples through `1e6 * r²` or transform its likelihood with the
appropriate Jacobian. Require detector IDs, pixel indices, wavelength edges,
response, mask reasons and joint uncertainties. Carry the uncertainty in
the white-light fit through to the columns. Do not fit the white light again
as independent data. Freeze a gap-aware extraction, time standard, reference
files, outlier and spot rules, and treatment of partial coverage.

* Compute the ExoJAX spectrum at high sampling. For each pixel, integrate
  the blocked and total stellar photons separately through the throughput,
  line-spread function (LSF) and finite boundaries. Divide the two integrals.
  Rebuild the response per visit and detector. Keep the optical resolution
  identical within each pair.
* Fix a common nominal wavelength solution from independent calibration.
  Assign columns by `floor(300 ln(λ / λ₀))` with λ₀ fixed per detector at
  its first nominal retained centre. Split bins at gaps. Use fixed positive
  inverse-variance weights from a design noise model, normalized in each
  bin. Let A be the resulting mean matrix. Apply the same rows to the data
  and predictions. Freeze the mapping of G2 to its own nominal pixels before
  access. Never estimate weights or choose edges from G2.
* Fit B = A₁ y₁, N = y₁, B+S = (A₁ y₁, s) and N+S = (y₁, s). For B+S
  propagate the joint covariance C with L = diag(A₁, I) as L C Lᵀ.
  Propagate shared latent parameters once per draw. Use one likelihood
  per fit. Neither joint fit includes both a column and its own mean.

## Primary outcome

For every G2 bin with k valid columns take k−1 orthonormal Helmert
contrasts in increasing pixel order. Stack these as H₂. Each row sums to
zero within its bin. Singletons contribute no contrast. Apply the same
full-row-rank matrix to both forecasts and the one scoring vector z₂ = H₂ y₂.
The primary score in nats is

    ΔS = log p(z₂ | N+S) − log p(z₂ | B+S).

For each training set T use its own normalized posterior weights. Integrate
over shared atmospheric and calibration parameters and **new** G2 nuisance
draws using the frozen predictive distribution. For Gaussian conditional
noise evaluate

    log p(z₂ | T) = logsumexp_j [
        log w_Tj + log Normal(z₂ | H₂ m₂j, H₂ C₂j H₂ᵀ)
    ].

Include the full normalization and cross-bin covariance. Score the joint
vector once. The primary forecast conditions only on training data. No G2
means enter either arm. As a separate diagnostic, a conditional score given
G2 means can use log p(z₂, A₂ y₂ | T) − log p(A₂ y₂ | T) inside that same
locked run. Correlated errors generally couple means and contrasts.

Positive ΔS favors native sampling on this visit. Report Δ0 for N versus B,
ΔS − Δ0, detector contributions with their dependence, and the optional
paired LRS extension separately. Training log Bayes factor changes for each
of H2O, CO2, CO, CH4 and SO2 (full versus zero abundance, common priors),
intervals and abundance shifts are secondary. No gas detection or population
claim follows from a single visit score.

## Model and candidate priors

Use one hydrostatic, isothermal, spherical transmission model with pure
extinction along chords, H2/He background (85/15 by number of the remainder),
collision-induced absorption, Rayleigh scattering and an opaque grey cloud
deck. Share the planet across visits. Start with independent uniforms on
T in 500–1350 K, R₁bar/R★ in 0.035–0.09, log10 cloud pressure in bar
in [−8, 0], and log10 volume fractions in [−12, −1.5] for the five gases
above and H2S. Test a haze slope, a temperature gradient, wider bounds and
visit variability on simulations. Pin an external, pre-JWST joint prior for
stellar radius, mass of the planet, eccentricity, periapse, impact parameter
and ephemeris. Derive gravity consistently. Record the catalog version,
units and covariance before fitting.

* Use separate photosphere and spot spectra. Proposed spot fractions are
  uniform on [0, 0.2] per epoch with a shared 200–1500 K temperature deficit.
  For an immaculate chord divide the depth by
  `1 − f + f Fspot/Fphot` before integrating the response. Test faculae,
  correlated G1/G2 coverage and a heterogeneous chord. S is about 391 days
  after G1. Allow its own coverage. Predefine a spot-crossing light-curve
  component and a masked alternative. Use physically admissible quadratic
  limb-darkening coefficients with a shared stellar-model prior and propagate
  their uncertainty. Retain crossing failures.
* Use independent zero-mean Gaussian priors for detector-by-epoch offsets
  (200 ppm standard deviation) and wavelength shifts (0.2 pixel standard
  deviation). Use lognormal LSF width multipliers with log standard
  deviation 0.1 and median 1. Check detector-specific time
  stamps, drift, slopes and 1/f noise, SOSS order contamination and MIRI
  ramp/background independently. Freeze the time and wavelength corrections
  using engineering references. Never align G2 by maximizing its score.
* Use the extraction covariance where validated. Otherwise scale the design
  standard deviation per pixel by a lognormal detector factor with log
  standard deviation 0.25 and median 1. Add a positive exponential covariance
  in pixel separation, with amplitude relative to pixel noise half-normal
  (scale 0.5) and length log-uniform over 1–30 columns. Add low-rank modes
  for shared fit errors only when absent from the explicit nuisance model.
  Compare diagonal, block bootstrap, longer correlations and doubled errors.
  Calibrate the G2 noise forecast from external information and G1 only.
  Require a validated noise model for a confirmatory score.

## Opacity and numerical checks

Use [the private store](../STORAGE.md) only on an exact request match.
Compare gas order, masses, isotopologues, line snapshots, broadening, solver,
ExoJAX revision, generator, arithmetic, pressure levels, temperature nodes,
wavenumber bounds, sampling and padding for shifts and the LSF. The inspected
pilot tables span 600–1350 K. Their wavenumber bounds in cm⁻¹ are
1860–3700 for G, 3300–12099 for S and 700–2229 for M.
The proposed temperature prior extends below the cached range.
Generate and verify compatible tables before fitting. Do not clip the prior
to a cache. Check SOSS order 1 support at both edges. Hold out unsupported
channels by a rule fixed from calibration. Pin the request key, regular
`grid.json` and `opacity.json` files and verify array digests separately.
Recompute stellar, CIA, detector and bin responses. Check finer line,
temperature and pressure grids against direct calculations.

Use Planetlib 0.0.1 definitions
`planetlib.radiation.spherical_transmission.model@1` and
`planetlib.atmosphere.columns.model@1` as references. Check the opaque
radius, uniform-disk depth limit and bar to dyn cm⁻² conversion. Stellar
heterogeneity, limb darkening and pixel integration need separate tests.

## Power and decisions before opening

1. Simulate independent visit pairs with realistic time sampling and masks
   from the design. Repeat all four fits. Include flat within-bin truth,
   nonrepeating line patterns, repeating injected spectra at a fixed range
   of strengths, gas omissions, spot-only and wavelength-error cases.
   Test identical forecasts (Δ = 0), detector gaps, rank and covariance
   propagation against direct small Gaussian calculations. Displace line
   templates ±8 pixels within each detector with no wrapping. Check noise,
   LSF, half-bin phase and R = 100 and 600 as prespecified sensitivities.
2. Fix a one-sided threshold at the larger of zero and the largest 97.5th
   percentile across null scenarios on a calibration set. Use independent
   verification seeds. Require a one-sided 95% binomial upper limit on
   false alarms ≤ 0.05 and lower limit on power ≥ 0.8 at the prespecified
   minimum relevant signal. Start with a repeated contrast signal of
   Mahalanobis norm 5 under the design covariance in each visit. Check
   weaker and stronger cases. Freeze the signal family, counts, seeds,
   compute budget and control cutoffs before simulations. Recalibrate on
   development systems if needed. Keep failed runs. Do not open G2 to
   resolve low power.
3. Require at least two independent integrations per arm, pooled effective
   sample size ≥ 500, maximum normalized weight ≤ 0.05 and agreement of
   simulated predictive differences within 0.5 nat. Check predictive weight
   collapse and grid changes under the competing forecast. Register tolerances
   for Monte Carlo uncertainty and control failures. An unstable score,
   a failed control or missing required G2 pixels yields an inconclusive
   record. Preserve the first score or failure. No replacement release.
   Claim improvement only if ΔS exceeds the fixed threshold by more than
   twice its estimated numerical standard error and all controls pass.
   Count the host once in any later survey comparison.
4. Freeze the [decision evidence](eligibility.md), exact priors, code,
   environment, model and input hashes, G2 design support, posterior draws,
   nuisance distributions, scorer, null distributions, thresholds and
   failure policy. Verify the survey decisions and the individual visit
   records. The loader must deny access on any missing decision, invalid
   pin or prior access event. Write a durable first-access entry **before**
   reading any G2 bytes. Run the locked extraction and scorer once in
   isolation. Keep all later work explicitly exploratory.
