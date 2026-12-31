# HAT-P-11 b repeat-visit decision rules

2026-12-31 UTC. Operational specification for [the proposed test](protocol.md).
The [eligibility review](eligibility.md) predates this experiment. Selection
and the Helmert estimand have been recorded separately in MCEG. The G1,
S and M time series, early numerical trials and first-difference diagnostics
informed these choices. The investigators report no earlier G2 access or
selection by its results. Only its public identity, exposure ancestry and
engineering metadata have been used here. There is no guarantee about
machine pretraining. This is a prospective lock for G2 alone.

## Data and fixed conventions

Use individual public Stage 2b X1DINTS extractions from the pinned MAST
catalogs. This is a new fit to extracted time series. No cross-visit transit
parameters are learned. Retain both G detectors, SOSS CLEAR order 1 only
and LRS only in the paired extension. SOSS is a later auxiliary visit.
Use detector-specific mid-BJD(TDB) minus 2400000.5. Fix the following
pre-JWST inputs jointly as a point prior (covariance zero).

- P = 4.88780228 d and epoch 2456218.866182 BJD from Chachan et al. (2019).
  Stellar mass 0.809 solar, planet mass 0.07362426 Jupiter and effective
  temperature 4780 K from Yee et al. (2018). The NASA Exoplanet Archive
  ps query is restricted to publication dates before 2022.
- Use e = 0.26459, a/Rstar = 14.68, inclination 89.05 degrees from
  [Huber et al. 2017, Table 2](https://www.aanda.org/articles/aa/pdf/2017/01/aa29699-16.pdf#page=5).
  Convert the periapse angle to 17.774 degrees for the planet. Check
  conjunction against periastron phase 0.87421. The implied b is 0.2094.
  Derive the stellar radius (0.76934 solar) from Kepler's law and this
  geometry. Use -63.452 km/s for the star (SIMBAD, 2018A&A...616A...7S)
  and -93.99 km/s for the planet. Use the pipeline barycentric solution
  on G and the same nominal velocity for the lower-resolution modes.
- Use the quality bits in exposure.py. Require usable flux, error,
  wavelength and DQ bit 0 for at least 95% of a column, median S/N at
  least 20 and first-difference noise at most 2.5 times the 31-column
  median. Use the cuts 2.89–3.71 and 3.83–5.15, 0.87–2.80 and
  5.1–11.8 micrometres. Remove 6-sigma spikes. Pixel IDs count from zero
  in the extracted vector. Use local midpoint edges. No gap interpolation.
- Discard the first 600 s (LRS 1500 s). Fit an independent broadband
  quadratic trend and 600 s exponential ramp (LRS 2100 s), quadratic
  limb darkening about the same grey LTE law, zero-centered time error
  (150 s), duration stretch (0.015) and limb shifts (0.055, 0.045).
  Truncate as in photometry.py. Fit up to two positive Gaussian crossings
  if smoothed residuals exceed five estimated standard errors. Compare
  a 2.5-width mask and a linear baseline. Preserve fit failures. Require
  180 s of usable baseline on both sides. Apply the fitted shape and
  linearize the multiplicative depth in ppm. Propagate fitted shape errors
  by their Jacobian and a red-noise adjusted Hessian. The common stellar
  law is deterministic. Residual fitting uncertainties are independent
  between detectors, so unmodeled common stellar errors remain a limitation.
- Calibrate time-block variance and an exponential correlation in column
  distance. Include low-rank spectral modes and white-fit terms. Test on
  alternate 180 s blocks as specified in depth.py. Use fixed extraction
  errors times 1.03, 1.09, 1.01 on NRS1, NRS2 and S. Add a 300 ppm
  diagonal floor in quadrature to LRS. These empirical inflations reflect
  G1, S and M adjacent differences. The LRS floor and the precision warning
  in the SOSS ATOCA log limit interpretation. Treat LRS as exploratory.
- Use the G1 design for G2, including its detector IDs, column indices,
  centers, boundaries, weights and covariance. Do not learn a wavelength
  solution from G2. Before scoring require identical selected G2 support
  at these indices, center agreement within one pixel, both valid white
  fits and G2-to-G1 median error ratios in [0.8, 1.25] per detector.
  Extra G2 columns are ignored. Any missing required column or failure
  is terminal and inconclusive. G2 error checks cannot alter the forecast.

## Physical likelihood

Use the full independent uniform bounds in atmosphere.py and in protocol.md,
including T = 500–1350 K, R(1 bar)/Rstar = 0.035–0.09, log10 Pcloud (bar)
= -8–0 and log10 VMR = -12 to -1.5. The five gases plus H2S share one
isothermal hydrostatic limb with variable gravity. The remaining H2/He
fractions are 0.85/0.15. Include Rayleigh and H2-H2/H2-He CIA. Apply an
opaque lower disk to chords at the interpolated deck altitude. The 40 layers
span 1e-10–1 bar. Line tables use the pinned ExoJAX generator, a single
representative pressure width per line list and 25 K linear interpolation.
The comparison grids use separate off-node temperatures and double either
the frequency count or the layers. The digits on linesG1, linesG2 and
linesG3 refer to numerical grids. None contains a visit spectrum.

Use PHOENIX 4800 K, log g 4.5, [M/H] +0.5 with interpolated spots 200–1500 K
cooler and independent uniform 0–20% disk coverage at each epoch. The
temperature deficit is shared. Use the immaculate-chord ratio of integrals.
The near-IR templates have matched Planck tails beyond 5.4 micrometres.
Use constant throughput within a column, a log-wavelength Gaussian LSF,
5 km/s RMS velocity smearing and explicit finite pixels. Use the tabulated
NIRSpec resolution, R = 700 on S and min(160, 40 + 24 (lambda - 5)) on M.
Check against ExoDepot's photon response. Integrate independent standard
Gaussian calibration coefficients per detector and epoch with 200 ppm
offset, 0.2 pixel shift and log-width 0.1 sensitivities. The latter two
responses are linearized. Evaluate their model-dependent determinant.

Use R = 300 log bins on G, R = 150 on S and R = 55 on M. Always apply the
same linear map to depth, mean, calibration directions and covariance.
Each sampling and each omission gets a separate normalized integral.
Only hypothesis-independent constants may cancel within each data vector.
Use a mixture only as a proposal. Use at least two independent production
integrations, check prior support and correct proposal quadrature by new
likelihood evaluation on the full frequency grid. Report replicate dispersion,
posterior ESS, peak weight and sensitivity to the integration grid.

## Frozen tests before any access

Score the joint G2 Helmert vector in nats according to protocol.md. No G2
means. Positive values favor N. The primary difference is NS minus BS.
Also evaluate N minus B and the separate LRS pair. Marginalize Gaussian
calibration errors and integrate fresh G2 spot fractions before forming the
log mixture. Report each detector's marginal and the difference from the
joint score. For ±8 columns use only matched source and destination pixels
on the same detector, with the same destination contrast operator applied
to both models and data. Compare unshifted and shifted scores on this common
support. No wrapping. R = 100, 600 and half-bin phase, diagonal errors, longer
correlations, doubled errors, baseline, spot masks, LSF and grid perturbations
are sensitivities. Do not choose an arm by these results.

Use the start atmosphere in atmosphere.py as a specified representative
injection (850 K, 1 mbar deck, water and carbon oxides). Scale the zero-bin-mean
part of the noiseless G spectrum to Mahalanobis norm 2.5, 5 or 8 per visit,
using the fixed design covariance after H. Preserve the physical coarse
spectrum and S. The norm-5 experiment defines minimum relevant power. The
scaling is a test signal and need not be a single realizable atmosphere.
Use independent G noise and calibration in both visits. Refit B, N, BS, NS
for each trial by recomputing their likelihoods and normalized weights on
common physical integration points. Surrogate or insufficiently supported
tests are diagnostic only. Use the extracted design from the actual time
sampling and masks, and separately inject into time-series replicas to test
the depth measurement. Include a block-residual noise check.

- Nulls are flat within-bin truth, a nonrepeating line pattern (norm 5 in
  training, displaced by +8 or -8 columns in validation, dropping endpoints
  and recentering), spot-only contamination on a flat planet and opposing
  one-pixel errors on a coarse spectrum with no physical fine structure.
  Run 1024 pairs per null for calibration and an independent 1024 per null
  for verification. Use 1024 verification pairs per repeating strength.
  Use root seeds 11041051 and 11041052 respectively. Use seed 11041053 for
  diagnostic injections, 256 each, including gas omission, nuisance and
  alternative spectra. Limit synthetic integration to four independent
  banks and at most two million proposal calls per bank. Keep failed
  calibrations. Do not tune the threshold or injection family on verification.
- The cutoff is the maximum of zero and all calibration null 97.5th percentiles
  (higher empirical order statistic). Count a hit when the primary difference
  exceeds this cutoff. Require each independent false-alarm upper limit ≤0.05
  and norm-5 power lower limit ≥0.80 using one-sided 95% exact binomial bounds.
  Retain unsupported cases. Require the 95th percentile of absolute differences
  between independent predictive integrations ≤0.5 nat on the synthetic
  primary comparison and report mass concentration. Failed precision or
  insufficient power leaves G2 closed.
- Require all primary real-data fits to have pooled ESS ≥500 and peak ≤0.05.
  Compare responses and grids at fixed physical states. Require the direct
  homogeneous solver within 0.02 ppm and the nominal versus refined primary
  prediction within 0.5 nat on controlled numerical fixtures. Require at least
  two independent integrations. Treat a replicate spread above 0.5 nat on
  the observed primary score, a posterior predictive ESS below 100, a peak
  above 0.05 or either shifted comparison as large as the matched unshifted
  gain as inconclusive. Require the primary score to clear the threshold by
  twice its numerical standard error for improvement. Secondary tests cannot
  rescue the primary. Report any controls that cannot be evaluated.
- Bind permissions, identity, exposures, implementation, likelihood, numerical
  estimates, adverse results, forecast, calibration and environment to the
  per-visit registry. An explicit hold or any failed prerequisite denies
  access even if a decision is recorded. Verify with synthetic failure and
  replay fixtures. Write and sync an exclusive first-access record before
  any G2 byte. Preserve failures and allow no second access.
