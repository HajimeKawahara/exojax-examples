# Diagnosing similar predictive distributions before scoring

The [WASP-39 b check](coverage39.md) flagged a risk of losing important
posterior mass under an alternative forecast. We reused the numerical
diagnostic for HAT-P-11 b. Only G1, S and M enter the training fits.
There are no measurements from the reserved transit in these calculations.
See the [numerical record](../mceg/evidence/risk11.json) for seeds,
simulation counts, trial identifiers and exceptions to the warning rule.

## Three distinct questions

1. Do the fitted proposal distributions cover the training integrals?
   [probe.py](../hatp11b/probe.py) uses ExoDepot's
   [proposal coverage](https://github.com/HajimeKawahara/exodepot/tree/12c15539560fb90d8191f21ef201cafa3f61c7e2/methods/proposal_coverage)
   in both directions on the full line grid. For N+S, with the second
   integration as donor, 2.38% of mass lies where a single draw from the
   first design could contribute over 10% of the integral. That estimate
   itself has only 5.8 effective donor contributions. In reverse, the
   fraction is 0.072%. Two designs could miss the same mode.
2. Would different predictions concentrate posterior weights? For
   [risk.py](../hatp11b/risk.py) simulate 1024 independent-noise visits
   from each of B+S and N+S. Use stratified posterior draws, a fresh spot
   fraction, separate calibration terms, correlated noise and the complete
   set of 3036 contrasts. Re-evaluate all six normalized posteriors.
   The frequency of ESS below 200 or a maximum weight above 0.05 was
   at most 5/1024 across all arms and both generators. No model reached
   the previously proposed 25% warning level. These checks concern the
   full atmosphere. The gas omissions serve separate training comparisons.
3. Can the two forecasts be distinguished? For simulated outcomes the
   difference between their mean contrast vectors has norm 0.094 after
   whitening by the design noise. The largest possible accuracy for
   guessing the equally likely source is about 51.78%, with a nominal
   simulation standard error of 0.03 percentage points. Precision of
   integration alone says little about the achievable discrimination.

## Small reusable calculation

For proper normalized densities p and q on exactly the same data,
draw equal numbers of outcomes from both, retain the source labels and
evaluate d = log p − log q for every draw. Set t = tanh(d/2). Under the
equal mixture, 1 + t and 1 − t are the density ratios to the mixture.
The mixture mean of t vanishes. Average the following terms.

| Quantity | Per-outcome contribution |
|---|---|
| Equal-prior optimal classification accuracy | (1 + abs(t)) / 2 |
| KL(p ∥ q) | (1 + t) d − 2 t |
| KL(q ∥ p) | −(1 − t) d + 2 t |

The linear control term cancels the leading random difference for
nearby forecasts. The two estimates of expected log gain are about
0.0041 and 0.0042 nats. They are conditional on either fitted forecast
being the generator. They do not estimate the gain on the actual transit.
[diagnose.py](../hatp11b/diagnose.py) checks identical distributions
and an exact binary example with swapped 0.2 and 0.8 probabilities.
Retain the original source-wise means as well as the adjusted estimates.
Use the full normalization, check mass concentration in both tails
and avoid using a shared posterior when the two training sets differ.

## Scope of the transfer

The design uses the ExoDepot photon response, separate evidence
integrals and donor diagnostics. The scoring check used a synthetic
spectrum with intentional missing and displaced pixel failures.
This is a reuse check on one system. Comparing two procedures on unseen
hosts with the same compute budget remains open. No library selection,
external submission or ExoFamily change follows from this example.
