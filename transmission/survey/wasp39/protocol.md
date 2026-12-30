# Conditional test on WASP-39 b

This is a development experiment on one public transit. Known CO, CO2, H2O
and SO2 results informed the design. No independent G395H visit is claimed.
The visit identifiers in the [inventory](../candidates.csv) are
jw01366-o003, jw01366-o001 and jw02783-o001 for G, S and M. Use the
[attributed reduced data](../../wasp39b/data/). No raw light curve is fitted.

## Split and measurement

Only prepare.py reads the column radii to produce training means. Withhold
all within-bin residuals from the analyst. Record a single subsequent
release for scoring. Keep other bin choices and extractions for later
sensitivity tests. The mean product has public provenance and this is a
procedural separation within one workspace.

G and S have Gaussian errors in radius ratio. Use the affine coordinate
290000 (r − 0.145) and transform the predicted photon-averaged depth by
taking its square root first. Average S lower and upper errors. M uses
depth in ppm minus 21025. Add one independent Gaussian offset with standard
deviation 200 in these coordinates for each of NRS1, NRS2, S and M.
Marginalize the offsets analytically. Base noise is independent at the
reported uncertainties. No G column covariance is supplied.

Create bins independently on each G detector using floor(300 ln(λ/λ₀)),
where λ₀ is the first retained wavelength. Average with inverse variance
weights. Keep all supplied G columns. Include SOSS order 1 only, since
the available line lists do not span order 2. Use all LRS points.
The primary comparison uses S. G alone measures the effect of this choice.
Adding M to G and S is a secondary experiment.

## Predictions

Use the same atmospheric model, instrument response and normalized priors
for each pair. Remove one gas by setting its volume mixing ratio to zero.
Let K be the marginal likelihood for all gases divided by the one for
that omission on identical observations. Estimate D = ln K(native)
− ln K(binned) in each wavelength range. Report D(GS) − D(G) and
D(GSM) − D(G). Positive D favors inclusion more at native sampling.
A large binned ln K can coexist with negative D.

Use Nautilus with independent proposals for G and the two wider cases.
Use ExoDepot's separate-integral calculation for the shared wide proposal.
Never multiply likelihoods of overlapping observations. Correct every
retained draw to the reference line-by-line grid before computing odds.
Pool independent runs with equal coefficients on integrals. Archive
the mixture predictions, per-gas and per-case filter directions, expected
strengths, control distributions, power, scoring code and checksums in
the private trial store or by reference. Verify the recorded MCEG decision
and the locked files before opening any residuals.

For diagonal errors σ and the mean matrix A, define Qx = (x − expand(Ax))/σ.
It has 3150 independent coordinates in a redundant representation.
Constant detector offsets drop out. With y the native measurement and
m a model spectrum, the log density of the details relative to a flat
within-bin prediction is

    (Qy)ᵀ(Qm) − (Qm)ᵀ(Qm)/2.

Average the density over each corresponding binned posterior. The log
ratio of the two predictive densities is D. Use the same weights to update
abundance quantiles. Do not interpret evidence constants across datasets.

## Fixed diagnostics and decisions

For each of H2O, CO2, CO, CH4 and SO2, project the difference of posterior
mean predictions through Q and normalize it to a unit vector f. Under
a particular atmosphere the statistic fᵀQy has unit variance and mean
fᵀQm. Mix these normal distributions over the gas-free posterior to set
the one-sided critical value at 0.01/5. Predict power under the full
posterior. Cross-check the projected Gaussian laws with 65536 simulated
null and signal draws per gas and wavelength range. This calibration
assumes the conditional model. It cannot validate the observational errors.

Generate controls by displacing the difference of the within-bin
structures ±8 retained columns separately on each detector. Zero-pad,
project again and remove the component along f. Test each against the
two-sided full predictive law. Mark a primary GS forecast as passing if
its null tail is below 0.002, D is positive and both control tails are
at least 0.001. The G and GSM flags are descriptive. A failed test with
power below 0.8 gives little information about absence. These flags
measure predictive contrasts under the model. Do not use them alone
as molecular detections.

Repeat the numerical estimates independently. Before release require
at least two runs with combined effective sample size above 500 in
every binned case and no weight above 0.05. After release, flag effective
sample size below 200, any weight above 0.05 or an inter-run spread
of D larger than max(0.5, 0.1 |D|). Keep the registered score if additional
sampling is necessary. Label subsequent estimates separately. Check
the total detail residual and spectral correlations before interpreting
any tail probabilities.

## Sensitivity analyses

Vary bin edges and width (R = 100, 600, a half-bin phase, ten retained
columns), wavelength zero point, LSF, stellar illumination, offset scale,
line grid and inter-column correlations. Test larger S errors and restrict M
to λ < 10 µm because the training fits show excess S residuals and a
long-wavelength M discrepancy. Compare a published extraction separately.
Keep sensitivity analyses exploratory. They reuse the same photons.
