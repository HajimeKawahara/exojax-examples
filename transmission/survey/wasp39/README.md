# WASP-39 b | What the G395H columns add

**The Tada columns supported the H₂O, CO₂ and CO predictions.
Adding SOSS reduced the shifts in their median abundances.** For CO,
for example, the median log₁₀ volume mixing ratio moved by +0.31 dex
using G395H alone and +0.11 dex with SOSS. The CO log Bayes factor
increased from 7.02 to 13.06 with SOSS. On matched wavelengths the
increase was much smaller in another extraction. The CO₂ result is
sensitive to the temperature spacing of the opacity tables.

This is a development test on one public transit with published results
known in advance. We used [reduced observations](../../wasp39b/data/).
We kept 3,328 measured G395H columns, split at the detector gap. An initial
step supplied 178 inverse-variance means at nominal R = 300. We fitted
the means alone (G), with 430 SOSS order 1 points (GS, primary), and
with SOSS plus 28 LRS points (GSM, secondary). The G395H measurement
and the optical resolution are the same in each pair.

See the [protocol](protocol.md), [model and checks](methods.md),
[forecast registration](../mceg/evidence/registration39.json) and
[first access](../mceg/evidence/event39.json). The forecast and scorer
were locked before the first analyst access to the within-bin residuals.
The test uses 3,150 remaining degrees of freedom. Every comparison below
uses the same G395H photons. Independent visits and transfer to other
hosts remain open in the [survey](../README.md).

## What changed after resolving the bins?

K compares the full atmosphere with the same model omitting one gas.
D = ln K(individual columns) − ln K(binned). A positive value means
the additional structure increases support for the gas. The figure
shows the three gases that passed the primary prediction test. Resolving
the bins changed the odds even when the inferred abundances barely
moved. The spacing of the opacity tables affected the CO₂ odds most.
Temperature is a continuous model parameter throughout.

![Changes in log Bayes factors and median abundances for the three wavelength selections](overview.png)

The table gives the original 150 K spacing for opacity interpolation,
shown by the open circles. The interaction is D(GS) − D(G). All log
Bayes factors use natural logs. The last two columns give changes in
median log₁₀ volume mixing ratio in the full model.

| Gas | D(G) | D(GS) | Interaction | D(GSM) | Shift G (dex) | Shift GS (dex) |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | +24.11 | +20.29 | −3.81 | +20.24 | +0.261 | +0.003 |
| CO₂ | +27.74 | +13.53 | −14.21 | +12.66 | +0.398 | +0.049 |
| CO | +5.61 | +6.04 | +0.43 | +6.06 | +0.307 | +0.111 |
| CH₄ | −0.06 | −0.03 | +0.03 | −0.03 | −0.164 | −0.047 |
| SO₂ | +0.85 | +0.67 | −0.18 | +0.79 | +0.206 | +0.013 |

These estimates use [additional integration](../mceg/evidence/verification39.csv)
for the H₂O and CO₂ comparisons and all [full-model abundance intervals](../mceg/evidence/followupAbundance39.csv).
For the other three comparisons the original estimates passed the numerical
checks. The GS numerical standard errors for D are about 0.006, 0.012,
0.011, 0.012 and 0.018 in table order, conditional on fitted sampling
regions. Changing the noise or atmospheric assumptions can have much
larger effects. All supplementary calculations reuse the opened transit.

**Why CO₂ changed.** The first GS estimate was +17.40. In the model
omitting CO₂, the binned solutions favored about 653 K and little CO.
After adding the within-bin contrasts, the dominant solutions moved
to about 855 K with a median CO mixing ratio near 6%. The binned draws
missed much of this second region. These are properties of the competing
atmosphere with CO₂ removed. In the full GS model the native median CO
mixing ratio is about 0.92%. See the [support diagnostic](../uses/coverage39.md).

![The high-CO mode appears mainly when CO₂ is removed](competition.png)

The full-model median temperature changed from 756 to 754 K. The sharp
change near 900 K in the lower right occurs at a temperature grid node.
This motivated a separate test of the interpolation.
See the [marginal intervals](../mceg/evidence/competition39.csv).

Across the six repeated estimates, the smallest effective sample size
was 6,124. A separate calculation with disjoint samples for the binned
and native integrals agreed within 0.030 in D. The largest difference
between independent repeats was 0.064. Run `python wasp39/check_results.py`
from the survey directory to check the public tables.

<details>
<summary>First score of the registered forecast and numerical flags</summary>

| Gas | D(G) | D(GS) | Interaction | D(GSM) | Shift G (dex) | Shift GS (dex) |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | +23.90* | +20.27 | −3.63* | +20.22 | +0.242 | −0.001 |
| CO₂ | +28.09* | +17.40* | −10.70* | +16.88* | +0.403 | +0.040 |
| CO | +5.61 | +6.04 | +0.43 | +6.06 | +0.304 | +0.116 |
| CH₄ | −0.06 | −0.03 | +0.03 | −0.03 | −0.246 | −0.030 |
| SO₂ | +0.85 | +0.67 | −0.18 | +0.79 | +0.201 | +0.011 |

An asterisk marks an estimate using fewer than 200 effective native
draws for the omission. The first estimates are retained for audit.
The full model used for abundance intervals had 1,502–4,871 effective
native draws. [Odds and controls](../mceg/evidence/scores39.csv) ·
[Abundances and 68% intervals](../mceg/evidence/abundance39.csv) ·
[Integration errors](../mceg/evidence/precision39.csv)

![First scores and full-model abundance intervals](paired.png)

The left panel shows the first importance estimates, including the four
low-count cases above. The short heavy bars show numerical repeat spread.

</details>

## What was predictable from the bin means and SOSS?

| Gas | Expected projection | Observed | Null tail | Expected power | Passed |
|---|---:|---:|---:|---:|---|
| H₂O | 8.09 | 6.58 | 2.51 × 10⁻¹¹ | >99.99% | Yes |
| CO₂ | 5.28 | 6.85 | 1.47 × 10⁻⁹* | 98.11% | Yes |
| CO | 2.92 | 3.58 | 0.000173 | 51.45% | Yes |
| CH₄ | 0.09 | −0.25 | 0.595 | 0.28% | No |
| SO₂ | 1.22 | 1.50 | 0.097 | 3.25% | No |

Projections are centered on the omission prediction in units of
measurement noise. The [power calculations](../mceg/evidence/power39.csv)
use Gaussian mixtures. The 65,536 draws per simulation check the decision
threshold. Extremely small tails come from the analytic mixture. The
primary rule requires a one-sided tail below 0.002, positive D and
both displaced control tails at least 0.001. All ten primary control
tails exceeded 0.34. A low-power failure gives little evidence for
absence. SO₂ is an example. The binned GS log Bayes factor was already
10.31 and very little additional SO₂ structure was predictable.

\* The table records the first predictions and outcomes. For CO₂ the
[original tail integral](../mceg/evidence/tails39.csv) had only 22
effective contributions. The [follow-up estimate](../mceg/evidence/posteriorTails39.csv)
using the **same projection** was 3.47 × 10⁻⁷ with 11,600 effective
contributions. Both lie below 0.002. No second test was counted.

![Predictions against observed within-bin contrasts](prediction.png)

## Dependence on bin edges

At R = 300, shifting the starting position by quarter-bin increments
gave GS updates of +20.29 to +24.50 for H₂O, +5.97 to +13.53 for CO₂
and +4.11 to +6.04 for CO. At R = 1,800 a shift of bin edges could
reverse the sign for CO or CO₂. At R = 10,000 the bins isolate every
column and all updates vanish. All [240 estimates](../mceg/evidence/resolution39.csv)
passed the numerical checks. These settings reuse the same measurements.

![Dependence of the log Bayes factor updates on bin width and phase](resolution.png)

## Does the grid change the result?

Doubling the wavelength sampling in all three bands changed D by at
most 0.157 across the 15 comparisons. Doubling the number of pressure
layers changed it by at most 0.046. The largest changes in both cases
involved the atmosphere without CO₂.

Temperature interpolation had a larger effect. With the original draws,
refining from 150 to 18.75 K changed the GS updates by −0.110 for H₂O,
+0.113 for CO, +0.024 for CH₄ and +0.012 for SO₂. Each shift has a
subsampling standard error of about 0.02–0.03. The same estimate for
CO₂ used only 122 effective contributions. The [grid checks](../mceg/evidence/grids39.csv)
also show poor coverage in GS and GSM at 75 K for CO₂.

We therefore sampled the binned and individual-column fits separately
using the 18.75 K tables. We evaluated the three finer grids on all
469,100 retained draws, with the full wavelength sampling. The 150 K
reference uses the earlier draws. These are different integrations of
the same transit.

| Opacity spacing | D(G) CO₂ | D(GS) CO₂ | D(GSM) CO₂ | GS ln K, means | GS ln K, columns |
|---|---:|---:|---:|---:|---:|
| 150 K | 27.74 | 13.53 | 12.66 | 458.87 | 472.40 |
| 75 K | 29.55 | 10.09 | 9.19 | 462.48 | 472.56 |
| 37.5 K | 30.03 | 9.49 | 8.60 | 463.09 | 472.57 |
| 18.75 K | 30.14 | 9.35 | 8.47 | 463.22 | 472.57 |

The finer grids increased CO₂ support mainly in the **binned** GS
fit, leaving a smaller gain from individual columns. The two finest
[direct estimates](../mceg/evidence/temperature39.csv) differ by at most
0.14 in D. The full GS model's CO₂ abundance shift changed little,
from +0.049 to +0.048 dex. The [marginal intervals](../mceg/evidence/thermalMarginals39.csv)
show a shift of about 19 K in the full-model GS median temperature
on both samplings. The finest grid gives 775 K and 774 K. With CO₂
removed, the corresponding medians are 700 K and 860 K.

All nine direct comparisons passed the numerical checks. The smallest
effective size exceeded 5,800 and the largest repeat difference in D
was 0.174. [Balancing the four designs](../mceg/evidence/thermalSupport39.csv)
changed D by at most 0.075. On the finest grid the balanced GS estimate
was +9.36. The tail of the original GS projection under this model was
2.17 × 10⁻⁵ with 6,450 effective contributions. This is another
sensitivity check on the same observed projection.

The two direct binned GS fits assigned 4.0% and 11.2% probability to
CO above 1% in the CO₂ omission. Pairing each design with its native
counterpart reduced that discrepancy to 10.16% versus 10.23%. Combining
all four gave 10.13% for the means and 99.88% for the columns. These
[mode weights](../mceg/evidence/thermalModes39.csv) illustrate why even
a high total effective count can conceal uncertainty in one region.

## How much does the reduction matter?

We compared 1,090 matched G395H intervals with 176 means at R = 300,
keeping SOSS fixed. The Tada row averages the individual columns over
the same intervals as the scale 1 spectra from
[Carter and May](https://zenodo.org/records/10161743). Each row uses
its own errors and the same approximate response within each interval.
All three rows use the original temperature table.

| Source of the 1,090 intervals | D(GS) H₂O | CO₂ | CO | CH₄ | SO₂ |
|---|---:|---:|---:|---:|---:|
| Tada column averages | +14.16 | +13.43 | +4.23 | −0.009 | +0.93 |
| Carter and May, fitted limb darkening | +11.14 | +3.99 | +0.43 | −0.003 | +0.67 |
| Carter and May, fixed limb darkening | +10.22 | +4.03 | +0.59 | −0.006 | +0.65 |

Moving from the 3,328 Tada columns to the matched intervals lowered the
CO update from +6.04 to +4.23. Changing the extraction and quoted
errors on those intervals reduced it further under **both** limb-darkening
choices. The [paired estimates](../mceg/evidence/alternate39.csv) passed
the numerical checks. The Carter and May rows required new fits.

**Which part of the change comes from the error bars?** We also swapped
errors between the Tada averages and the fitted limb-darkening product.
These are hypothetical controls. Each cell below gives D(GS) for
**H₂O / CO₂ / CO** with all other inputs held fixed.

| Measured radii | Tada errors | Carter and May errors |
|---|---:|---:|
| Tada | 14.16 / 13.43 / **4.23** | 9.91 / 4.36 / **1.53** |
| Carter and May | 16.39 / 7.50 / **1.02** | 11.14 / 3.99 / **0.43** |

At either set of errors, changing from Tada to Carter and May radii
decreased the CO update. Changing the errors also decreased the update
at either set of radii. The effects interact. The contribution of the
error change was 2.70 on Tada radii and 0.58 on Carter and May radii.
For H₂O, switching radii at fixed errors increased the update.

The fitted limb-darkening product gave CO log Bayes factors of −0.20
and +0.23. Its [CO abundance](../mceg/evidence/alternateAbundance39.csv)
was poorly constrained, with a central 68% interval of −6.64 to −3.03
in log₁₀ mixing ratio for the finer fit.

In a separate check using two fixed mean predictions,
the CO log likelihood ratio was 4.41 on the Tada averages and 1.46 on
the fitted product. Using the Tada uncertainties on the second product
raised this to 3.53. This [fixed-mean comparison](../mceg/evidence/extraction39.csv)
shows how error weights affect the contrast. It omits the marginalization
needed to interpret the statistic as a Bayes factor. The reductions
share the original transit.

## Sensitivity and limits

- **Localization.** Removing any single R = 300 bin kept the H₂O,
  CO₂ and CO projection tails below 0.002. NRS2 carried 98.6% of the
  CO direction's squared norm. [Bin and detector checks](../mceg/evidence/locality39.csv)
- **Calibration.** At the nominal −87.33 km/s, the all-gas model
  predicted the details 36.56 log units better than at zero, although
  their binned log evidences differed by just 0.03. Shifting by about
  ±30 km/s reduced the conditional score by 3.91–7.90. With a zero
  shift the H₂O update reverses sign. Averaging over the three nearby
  velocities gave +20.07, +13.43 and +6.00 for H₂O, CO₂ and CO.
  [Calibration scores](../mceg/evidence/posteriorCalibration39.csv)
- **Noise.** The GS residual statistic was 3,191 on 3,150 degrees
  of freedom. Its simulated 95% range was 2,998–3,309. Correlations
  at lags 1, 2 and 4 were within their simulated ranges. The reduction
  supplies no column covariance. Assuming an adjacent error correlation
  of +0.25 reduced the three GS updates to +15.11, +5.46 and +3.79.
  All three projected tails remained below 0.002 under this noise law.
  [Conditional residual checks](../mceg/evidence/diagnostics39.csv)
- **Priors.** The CO₂ update depends on the competing CO abundance.
  A uniform prior in linear CO gave +7.46 in GS. Halving the density
  per decade as CO increases gave +17.11. The H₂O update varied by
  less than 0.25 from the baseline in both cases. The
  [sensitivity table](../mceg/evidence/sensitivity39.csv) retains all
  reweighting attempts. Exclude rows marked `stable=False` from inference.
- **Stellar surface.** A shared wavelength-dependent nuisance in G and
  S gave +20.38, +23.64 and +6.15 for H₂O, CO₂ and CO. The binned CO₂
  log Bayes factor fell from 458.87 to 439.71, while the column value
  fell from 472.40 to 463.35. The larger difference arose because the
  nuisance changed the binned result more. This test assumes a 2%
  covering-fraction scale and temperatures of 4800 and 5500 K.
  [Refit results](../mceg/evidence/alternate39.csv) use the original
  opacity table and do not measure the spot coverage.
- **Long wavelengths.** The eight LRS points above 10 µm were all
  below the fitted mean. Limiting LRS to shorter wavelengths lowered
  the binned SO₂ log Bayes factor from 15.59 to 13.67. The native
  update changed from +0.79 to +0.76.
- **Model scope.** A homogeneous isothermal limb, independent abundance
  priors and approximations for clouds, the star and the instrument
  affect the absolute odds. No raw light curves were reprocessed. The
  predictive successes are conditional on these assumptions.

![Posterior means and residuals for the three instruments](spectrum.png)

The figure uses the [Tada, Carter and May, and Powell et al. data](../../wasp39b/data/README.md)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The G395H panel shows bin averages of the measurements and of the native fit.

## Lessons for the next host

A shared proposal initially missed important probability mass. Checks
using ExoDepot led to separate narrow and wide proposals. After scoring,
a retrospective simulation on the frozen predictions ranked all four
later failures in effective sample size above the other 14 cases.
An analytic check of the [tail weights](../mceg/evidence/tailSupport39.csv)
at the competing model's mean singled out the same four cases without
new atmosphere evaluations. See the [failure analysis and candidate test](../uses/coverage39.md).

The five fixed projections also give a compact comparison. In GS their
joint update was +20.35 for H₂O, +11.21 for CO₂ and +6.05 for CO.
The 3,150 within-bin degrees of freedom gave +20.29, +13.53 and +6.04.
Compression lost about 2.32 log units for CO₂. Preserve the full
calculation when evaluating a reduced set of directions on a new host.
The [local OrthRAMP projection](../mceg/evidence/directions39.csv)
reduced the CO₂ model separation from 5.70 to 3.45 noise units when
allowing atmospheric and optical perturbations. The corresponding
changes for H₂O and CO were 8.26 to 8.00 and 3.30 to 3.20.

The [fixed-response benchmark](../uses/response39.md) measures setup,
accuracy and derivatives for a possible ExoJAX operation. The survey
has yet to test either change prospectively at equal cost.
