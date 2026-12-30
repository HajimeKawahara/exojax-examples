# Conditioning on measurements beyond the binned spectrum

Can the G395H contrast score be added to a joint fit after a shared
calibration term has been marginalized?

At [ExoDepot 12c1553](https://github.com/HajimeKawahara/exodepot/tree/12c15539560fb90d8191f21ef201cafa3f61c7e2/methods/conditional_spectra)
the existing `Conditional` implementation handles this case. Stack the
native and auxiliary data, pass their full covariance and set the bin
matrix to `block_diag(B, I)`. The identity keeps the auxiliary data in
the conditioning set. With a Gaussian calibration parameter of unit
variance and loading vector p, add p pᵀ once to the base covariance.

The [synthetic example](../check_joint.py) uses two auxiliary channels
and 128 columns around a detector gap. All six joint log likelihood
ratios agreed with direct solves within 9e-15. Adding contrasts computed
on G395H alone worked for independent errors, but missed by 0.00846 to
0.125 in the three cases with shared calibration. These values describe
the fixture only. The example holds both spectra and covariance fixed.

For the next use, compare against explicit integration over a shared
calibration parameter. If that parameter is sampled, keep it common to
both terms and omit its variance from the conditional noise. The current
interface suffices for the linear Gaussian case.
