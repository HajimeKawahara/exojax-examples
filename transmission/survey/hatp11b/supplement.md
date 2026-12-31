# Additional numerical checks for HAT-P-11 b

2026-12-31 UTC, after the G1 full-atmosphere fits, before any simulated
calibration or verification scores. No change to the reference analysis,
the release thresholds, the synthetic populations or the reserved visit.

- Two fitted sampling designs give effective counts below 500 for some
  changes to the training likelihood, notably the linear baseline.
  Preserve those results. Use two additional seeded designs covering the
  nominal fit, R = 100, linear baseline, diagonal errors, longer correlation,
  doubled uncertainty, the SOSS core and LRS without inflation. Use the
  first estimates to scale only the proposal. Correct each integral on
  the full line grid. Report the original primary estimates. Use a
  supplemental sensitivity value when the original has insufficient
  support and both supplemental designs meet the same pooled checks.
  Show a missing estimate if neither qualifies. Compare the nominal
  calculation between designs. Do not replace the primary forecast.
- High fitted spot fractions and temperature deficits motivate three
  exploratory prior probes within the same support. Use the same prior
  across both sampling arms and across all gas hypotheses. Bound the
  temperature deficit at 1200 K, bound G1 coverage at 15%, or apply
  independent linearly decreasing densities on the original intervals
  for the deficit and each active coverage. The first two cases alter one
  bound at a time. These are sensitivity tests on the training data only.
- Use extra synthetic integration points within the design budget.
  The second bank needs many more calls than the first to reach the
  same effective count. Increase live points for a third independent
  bank (seed 810513). Reserve a fourth bank (810514) for a failed bank or
  inadequate precision. Keep all completed banks and failed attempts.
  The first calibration and verification use the same fixed, completed
  banks and independent sets of outcomes. Report any subsequent precision
  diagnostic separately. A diagnostic cannot authorize a release.
- As a separate forecast diagnostic, simulate 1024 measurements from
  each wide posterior, with fresh coverage, calibration and noise.
  Evaluate both mixtures, mass concentration under the competing forecasts
  and the matched displacement checks. Estimate the equal-prior probability
  of optimal discrimination. The synthetic source labels are known.
  This diagnostic gives no information about which forecast is true.
