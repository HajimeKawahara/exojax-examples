# Local additions for the line search

This log covers functionality needed in this experiment that I could not find as a
ready-made operation in the checked ExoJAX and MCEG revisions. It distinguishes
dataset-specific work from reusable additions. Revision IDs and inputs are in the
MCEG trial plans. The analysis code is in [scripts/](../scripts/) and
the input tables are in [tables/](../tables/).

[prepare_workspace.py](../scripts/prepare_workspace.py) recreates the
original input names in `work/analysis/` using links. It also makes each
input available by digest to the existing trial replay code.

## Dataset adapters

- `check_atlas.py` reads the published IGRINS order files, keeps the native pixel
  mask and matches the order-specific velocities to the Table 4 rest wavelengths.
  `profiles.py` fits the published model on off-target pixels and measures both
  lobes of each residual. ExoJAX supplies the rotation kernel and OrthRAMP.
- `check_water.py` joins W2024 laboratory assignments to POKAZATEL by state ID
  and all six quantum labels. It rejects repeated IDs and conflicting labels.
  `reference.py` retains signed measurement flags, derives a separate BT2
  crosswalk and compares Einstein coefficients. The joins depend on the releases.
- `epochs.py` and `signs.py` align the coadds with 93 exposures while keeping
  bad pixels masked. They compare night-balanced residuals in barycentric
  velocity groups and bootstrap nights to estimate apparent shifts. These
  exposures contributed to the coadds and do not add an independent sample.
- `nights.py` projects a predicted line response onto equal-weight nights.
  It removes a constant defect at each wavelength to estimate how much of
  that shape follows the barycentric correction. It tests the estimator
  with an injected moving component. The sky test also allows a different
  combination of telluric column and velocity errors on each night.
- `network.py` audits the W2024 state indices using J and permutation-inversion
  symmetry. It flags unassigned and conflicting approximate labels separately.
  `explore.py` compares those positions, BT2 positions and bounded single-line
  alternatives. It passes the same catalogue choices and the winners on A to B.
- `crires.py` puts the bundled CRIRES data and the IGRINS coadds on a common
  velocity and resolution grid without crossing detector gaps. It keeps the
  test against a shared reference separate from the CRIRES-only ExoJAX fit.
- `t6.py` reads the Tannock archive, checks each member and fits each unsmoothed
  Bobcat spectrum outside protected windows. It uses a local ExoJAX water
  column to estimate the fractional flux change before rotation and instrument
  convolution. This is an approximate transfer to a third object.
- `revisions.py` matches the updated and deleted levels in Table 4 of
  Furtenbacher et al. (2025) to the W2024 and POKAZATEL IDs. It checks the
  tabulated rounding of both energies before applying the differences.
- `ucl.py` verifies the input hashes in the supplied 289313 note, checks
  both original three-field transitions and cross-matches UCLH2O296 by
  six quantum labels and symmetry. It reconstructs differences from the
  optional reference frequencies along two separate spin networks and
  checks closure on all edges. These numbers are diagnostic. The adopted
  wavenumbers always come from the two state energies.
- `unlinked.py` selects measurable transitions from a shared upper
  state absent from the network. It also draws comparison levels
  with small laboratory corrections. `unlinked_scan.py` moves all
  occurrences of that state and tests omission of the individual line.
  `unlinked_review.py` chooses a shift on other transitions away from
  Table 4 and recovers rejected records directly by quantum labels.
- `companion_source.py` propagates the two estimates for state 351571
  and their midpoint into all five windows. `companion_stars.py`
  finds the transitions by both state IDs even when a calculated line
  and its adopted position fall in different files. `companion_t6.py`
  checks the methane dependence. `companion_review.py` compares dates,
  stellar temperature settings, strength changes and the opposite shift.
- `branch_wings.py` matches HITRAN to POKAZATEL and UCLH2O296,
  checks the available pressure widths against the file definition,
  and uses the opposite wing in other seasons to predict each test wing.
- `sunspot.py` reads the fixed-width Kitt Peak spot atlas, checks registration
  on two interleaved sets of water lines and compares absorption at the old
  and proposed positions. This is a blend check on hot spectra.
- `transitions.py` joins both term IDs, approximate labels, signed experimental
  records, outside-band paths and alternative positions for the named blends.
  `labels.py` tests a specific ambiguity in the mapping by exchanging two term
  values or transferring the dipole factors between transitions.
- `eso.py` matches CRIRES+ science and standard-star detector segments,
  transforms topocentric velocities and fits their relation to an unresolved
  mixture of IGRINS spectra on controls. It tracks interpolation gaps and
  repeats the transfer with both available standards. `crplus.py` repeats
  the comparison against the two direct ExoJAX predictions at a common
  resolving power. The standard-star flux cut is only a transmission proxy.
- `dwarfs.py` registers stellar spectra on independent subsets of water
  and CO transitions. `stellar.py` uses CARMENES templates and multiple
  CRIRES+ settings to check H and K positions in other cool objects.
  Its single-layer absorption model and tiling of the terrestrial spectrum
  in the observed frame are specific to this comparison.
- `separation.py` fits two resolved absorption lines with a common velocity
  and a free separation. It repeats the measurement on isolated pairs with
  reliable energies to gauge the scatter of the local wavelength reference.
- `atoms.py` inserts a delimiter between the lower state ID and Einstein A
  in the 913 fixed-width S I records of ExoAtom NIST. PyExoCross reads them
  as three whitespace-separated fields without that conversion. Only a
  working copy changes. ExoJAX `AdbExoAtom` supplies the atomic data reader,
  partition functions and thermal strengths.
- `frames.py` predicts held-out velocity groups in the stellar frame, the
  terrestrial frame and at fixed extraction indices. `detector.py` ranks
  persistent curvature against all 46 orders and recounts the nights after
  excluding the suspect samples in both extractions. These are indices in
  the published spectra. Mapping them to physical detector pixels would
  require the raw images and extraction geometry.
- `foreground.py` estimates column and line-spread errors outside all listed
  windows per exposure. It transfers those estimates to the other component
  and measures the variation left after subtracting a fixed spectrum.
- `sky_split.py` decomposes the finite differences of transmission into
  contributions from individual absorbers before instrumental convolution.
  `sky_lines.py` removes one atmospheric transition at a time with the
  calibration and usable data fixed. `co2_track.py` compares the observed
  barycentric track with shifted lines and a stationary prediction, and
  resamples whole nights. `co2_branch.py` predicts P(38)e with other
  lines in the same branch, preserving the registration of terrestrial
  features when transferring between components.
- `brackett.py` transfers residuals between hydrogen lines on a common
  observer grid. `br_gamma.py` tests independent science spectra both
  with a synthetic atmosphere and with a standard after estimating its
  double-peaked intrinsic spectrum.
- `eso_split.py` separates both brown dwarfs in paired raw CRIRES+
  images. It measures slit tilt and curvature on an etalon, fits two
  Moffat profiles and compares a narrow aperture. It also recovers
  part of the omitted blue order from the static wavelength solution.
  `eso_register.py` uses the atlas to identify the traces away from
  protected lines and the standard star to estimate the resolution.
  `eso_science.py` applies the same science and telluric fits and
  OrthRAMP comparisons as for IGRINS at the native detector spacing.
  `eso_edge.py` compares throughput fits with a smooth response from
  each standard-star nod. It measures the sensitivity of extrapolation
  to the continuum degree and the width of the withheld interval.
- `rrisa.py` checks the dates, headers, spectral orders and the Vega
  division in the public IGRINS reductions. `standards.py` joins the
  original 93 exposures to the raw log and uses the reduced log to
  distinguish documented RRISA groups from time-based associations.
  It tests the sensitivity of each hydrogen residual to excluding the
  two standards flagged in Section 2.2.2.
- `rr_register.py` compares component templates independently of the
  FITS target name on 13 control orders. `rr_transfer.py` estimates the
  wavelength, contrast, atmospheric residuals and continuum outside all
  target intervals and tests the frozen differential spectra per exposure.
- `rr_split.py` extracts the two isolated outer beams in the 2020
  difference images. `rr_pixels.py` compares recurring missing spatial
  rows in the 2018 reductions to sharp features in the original extractions.
  Spatial rows and column indices refer to the rectified orders.
- `rr_orbit.py` reconstructs nod groups and standard associations and
  compares differential pointings and velocity separations with the
  HST orbit. It keeps the original headers and the spectral IDs separate.
- `rr_science.py` fits uncorrected science spectra using the product of
  a rotated emission spectrum and a moving terrestrial transmission model
  before instrumental convolution. `rr_branch.py` shares the chemical
  column across two orders, joins their spectra and tests an NH3 line
  correction with an amplitude learned outside the candidate windows.
- `rr_flat.py` matches archived calibration rows to the science orders
  by wavelength. It can remove the lamp response or the smooth continuum
  supplied with the standard before the science fit. It also estimates
  the response directly from the measured A0V, Vega and the atmospheric
  transmission on each night's control pixels. `rr_heads.py` can retain
  the low-throughput columns at the blue end of order 77 for a separate
  sensitivity test. `order_overlap.py` keeps one model across a shared
  wavelength range. `lab_transfer.py` and `edge_pairs.py` compare the
  two orders only on common velocity samples with valid neighbors.
- `spring_slit.py` estimates two spatial profiles, a background and
  a background slope in the 2018 RRISA images. It reuses the CRIRES+
  extraction solver and stores only the reconstructed channels.
  `spring_id.py` applies the template and velocity tests to the two
  traces and to the narrow apertures on the same pixels.
- `slit_mask.py` repeats both extractions after excluding a fixed row
  range or the neighborhoods of invalid spatial samples. `slit_results.py`
  compares both masks at matched wavelengths on held-out visits.
  `slit_transfer.py` tests the response in the rectified column and
  stellar frames on the 51 later individual spectra. `slit_survey.py`
  extends the neighborhood test to all Table 4 rows and six overlaps.
- `analog_archive.py` selects a single public Gemini South RRISA spectrum
  per L dwarf outside Luhman 16 with at least 30 per-pixel K-band S/N.
  It hashes each download in memory and retains just the two original
  science FITS members. `analog_velocity.py` tests a velocity and rotation
  grid in orders outside Table 4. `analog_register.py` combines the
  individual peaks and checks sensitivity to dropping one order.
- `analog_column.py` uses the existing ExoJAX emission solver and opacity
  tables for a common unbroadened spectrum. `analog_fit.py` applies
  individual rotation and reuses the RRISA transmission and OrthRAMP
  tests, with two throughput estimates from the same A0V observation.
  `sequence.py` compares the two estimates on the same stars, reports
  sensitivity to the fixed responses and checks the FeH reference groups.
- `shared_profiles.py` scans velocities with a unit-area rotation profile
  and tests the maximum over all covered windows using joint sign flips
  by star. The test assumes sign symmetry of the residual under the null.
  `offset_test.py` transfers two offsets to Luhman 16 and projects out
  an additional line at the published position.
- `thermal_sequence.py` fits the individual columns at three temperature
  settings while masking all listed regions. `thermal_review.py` selects
  the profile using only control pixels, checks the order dependence
  and scores a velocity and sign predicted by the other half of the
  comparison sample. The fitted columns are sensitivity tests.
- `excitation.py` fits separate amplitudes for H₂O with lower energy
  above 7000 cm⁻¹ and CH₄ below 1500 cm⁻¹. It alternates 175 km/s
  control intervals and then predicts the protected line region.
  `head_motion.py` withholds one L dwarf at a time to compare fixed and
  rotation-dependent velocities relative to three CO bandheads. Both
  predicted positions must be covered for the comparison.
- `level_sequence.py` tests fixed and scanned upper-level corrections
  with a separately fitted atmosphere per L dwarf. It measures coverage
  of both the old and the proposed positions. `level_review.py` predicts
  each transition using the others, combining overlapping orders for
  each star before selecting a correction.
- `feh_scales.py` estimates the velocity of FeH after projecting out
  other absorbers. `feh_column.py` tests saturation with the ExoJAX
  emission solver, masking five FeH reference groups and two water
  blends during each control fit. It compares the nearest FeH line,
  all FeH lines within 25 km/s and the whole species. Isolated MODIT
  profiles can exceed the total where the latter has been floored to
  zero. After a numerical check (`iron_floor.csv`) and
  tests with a floor on remaining FeH opacity, the final comparisons
  change the selected E–A strengths before MODIT in `hydrides.py` and
  retain the F–X lines. This avoids subtracting clipped opacities.
- `feh_energy.py` tests the unassigned E–A lines at fixed 2200 K
  intensities. It scales the difference between complete and omitted
  models layer by layer and repeats the emission and control fits.
  The local ExoJAX table has 262 rows with assigned lower J, ranging
  from 968.55 to 4120.81 cm⁻¹ in lower energy. All four lines within
  25 km/s of 1.62739 µm have the placeholder 2250 cm⁻¹. The largest
  test response allows the lower energy to vary between layers.
- `xshooter.py` checks the ESO air wavelength metadata, applies ExoJAX
  air-to-vacuum conversion and tests mixtures of the unresolved components.
  `x_review.py` uses off-target residuals to select resolution and weights
  per region or per exposure. It groups repeated visits by observing date.
- `airglow.py` measures OH peaks away from both spatial traces. It uses
  the measured velocity of each spectrum to test whether masking an OH
  doublet changes either of two residuals near order boundaries.
- `standard_groups.py` checks all 93 standard assignments against
  Table A1. `standard_shape.py` uses the archived standards to predict
  the effect of division near two Brackett lines. `br_pair.py` compares
  the two objects at the boundary of the Brackett gamma replacement.
- `contrast.py` forms A/B on the original simultaneous pixels. It fits
  colour, line contrast and independent velocity errors off target, then
  compares fixed ExoJAX log flux changes after instrumental convolution.
  `contrast_review.py` counts each date once and keeps three transmission
  cuts and duplicate orders separate. A common multiplicative factor cancels.
  Different extraction errors and convolution with atmospheric lines remain.
- `early_slit.py` fits the two spatial halves of the broad 1 January
  2023 CRIRES+ trace with an additive background. `eso_mixed.py`
  applies a grid of A/B flux ratios to this extraction and to the two
  Phase 3 products. The mixing weight uses only control pixels.
- `rr_lsf.py` estimates the effective instrument width separately on
  each distinct A0 spectrum and on three parts of each order. The science
  numerator cancels in the ratio used to reconstruct the standard.
  `rr_science.py` applies these changing widths with a sparse Gaussian
  sampling matrix. `matched_pixels.py` undoes the fitted velocity to
  compare two reductions on the same transmitted pixels, with equal
  weights for nights.
- `k_column.py` transfers a power-law atmosphere from the independent
  [CRIRES retrieval](https://arxiv.org/abs/2511.23018), including a
  Gaussian cloud anchored at its reported optical depth of one. It retains
  separate high-J CO and water contributions. `k_heads.py` compares the
  predicted line shapes in the atlas. `rr_heads.py` recalibrates each
  prediction on control pixels of the three RRISA seasons.
  `k_crires.py` joins overlapping model grids and applies the same models
  to the original CRIRES detectors. Those observations also contributed
  to the literature parameters.
- `gradient.py` integrates the five temperature gradients and grey cloud
  of [de Regt et al.](https://arxiv.org/pdf/2602.03409) on the ExoJAX
  pressure grid. It joins multiple orders before transfer and tests how
  much flux originates beyond the NH3 partition table. This is a local
  approximation to the published medians with different opacity tables,
  numerical integration and vertical sampling.
  The sulfur test removes seven AYT2 lines in four groups using ExoJAX
  `OpaDirect` and checks the effect of combining direct line profiles with
  the gridded total opacity. `sulfur_audit.py` selects a common abundance
  on other windows and other seasons before testing 1.98139 µm.
- `co_shape.py` maps the [Tan et al. Table 4](https://doi.org/10.3847/1538-4365/ac83a6)
  widths to each CO line through its branch and J. It uses ExoJAX
  `gamma_hitran` to handle the pressure units, checks the reference
  optical depth and tests separate signed pressure shifts.
- `co_mixing.py` applies the [Bendana et al.](https://doi.org/10.1016/j.jqsrt.2019.106636)
  energy-gap model to the R(42) through R(58) lines at three CO heads.
  It solves a symmetric relaxation matrix and convolves its complex
  poles with a Gaussian. The checks include the uncoupled Voigt limit
  and direct matrix inversion. The off-diagonal terms use a CO self-collision
  proxy. The experiment lacks high-J H₂ and He coherence transfer rates.
- `co_rates.py` reads the [Yang et al. CO–H₂ rates](https://doi.org/10.1088/0004-637X/718/2/1062)
  from the [SpectralRadex 1.1.5](https://pypi.org/project/spectralradex/1.1.5/)
  CO table. It checks predictions for withheld J values before extending
  the distributions of rotational steps past J = 40. With `--hydrogen`,
  `head_tests.py` compares the matched and unscaled couplings and checks
  positive damping in each layer. These tests assume a relation between
  population transfer and optical coherence.
- `head_tests.py` reuses the stored layer optical depths in a second
  atmospheric profile. It combines CO mixing with changes in methane
  abundance and tests the weaker NH3 transitions from the same upper
  states in the 2.3 µm band. It also exchanges the entire methane
  opacity between two otherwise identical columns.
- `head_transfer.py` estimates one bounded response coefficient from the
  other two CO bands in other seasons. It averages score and curvature
  within nights before transferring them to the withheld spectra.
- `co_laboratory.py` extracts the 296 K CO–H₂ measurements in
  [Esteki (2016), Tables 6-4 and 6-5](https://opus.uleth.ca/server/api/core/bitstreams/1e96a508-82f2-471d-b45e-d8dac55530aa/content#page=114).
  It checks the sign of first-order mixing against the complex residues
  and tests a population-rate scale across branches. Six R-branch
  positions disagree with their printed assignments. The scale is
  estimated with and without those rows and the unlocated R lines.
  `co_extent.py` propagates the sensitivity to the high-J interval,
  pressure shift and rate extrapolation with the same MM atmosphere.
- `co_freedom.py` evaluates seven competing responses on the same
  projected pixels using ExoJAX `orthramp_gaussian` and `orthramp_compare`.
  `co_review.py` checks the original single-window scores and reports
  the combined lobes once per date, counting shared pixels once.
  `co_stars.py` predicts the three heads in the comparison L dwarfs.
- `co_triplet.py` locates three overlapping CO transitions and the six
  adjacent branch members. It withholds all seven sites during each
  stellar fit. `co_h_source.py` transfers the same omission, intensity
  and width tests to the separate Luhman 16 exposures.
- `offset_k.py` applies the H-band offset test to the K-band profiles.
  `blue_side.py` compares a water doublet and CO 3–1 R(82) at nearly
  the same velocity. It checks the signed W2024 network edges, adjacent
  CO lines in the NSO spectra and four nearby water doublets.
  `blue_stars.py` repeats the stellar test for two methane lists.
  `blue_layers.py` repeats the changes at fixed abundances with
  angle-dependent emission. `blue_transfer.py` matches the original
  samples after undoing the velocity fit in each atmosphere.
- `strength_controls.py` selects comparable water lines by branch,
  energy, J and strength. It includes a coincident C-17O transition.
  `strength_test.py` saves either the profiles or the cross-products
  of the projected responses. `strength_transfer.py` uses those
  cross-products to fit changes on other sites or other orders in each
  exposure and test the withheld spectra. `branch_stars.py` extends
  the same comparison to the L sequence and higher rotational levels.
  `branch_exact.py` applies the transferred factors to the opacity in
  each layer before rerunning emission and disk integration.
  `branch_narrow.py` tests them on narrower stellar lines. The OrthRAMP
  padding in `stellar.py` now covers cores with more than 96 pixels.
  `branch_profiles.py` compares the matched areas of the observed and
  predicted residuals with the central profile projected out.
- `branch_overlap.py` shifts the two windows in each CO order together
  and measures how often the strongest water lines share a branch.
  `branch_heads.py` computes the joint CO and water changes before
  emission. `branch_sequence.py` applies the same factors to comparison
  stars. `branch_rank.py` tests how much of each response remains after
  allowing nearby CO, methane or water lines to vary.
- `lower_link.py` tests the water levels 175220 and 169346 in six
  orders, including separate ortho and para changes. `paired_edge.py`
  scores both orders at 1.51877 µm on a common velocity grid, varies the
  OH exclusion and also fits the measured sky profile and its derivative.
- `edge_contrast.py` and `edge_register.py` measure the change in
  ln(A/B) across simultaneous orders, match both exposures in each
  group and test trace orientation away from the target. `edge_response.py`
  separates flux, uncertainty and S/N. `edge_motion.py` compares transfer
  across dates in detector, observer and stellar coordinates.
  `edge_repeat.py` and `edge_bands.py` test the change against other
  order pairs at the same detector columns.
- `standard_nods.py` keeps separate spatial apertures from public RRISA
  standard stars with the download digests. `nod_contrast.py` verifies
  the combined standard and its wavelength grid against the science file.
  `nod_transfer.py` uses OrthRAMP to test differential response away from
  Table 4. `nod_fit.py` refits the science spectra with three assumptions
  about the variation across the slit, holding relative noise fixed.
  `nod_review.py` reports matched core counts and active parameter bounds.
- `a1_nods.py` retrieves the Table A1 standard for the first visit.
  `a1_response.py` repeats the order overlap and Brackett gamma checks
  with this association. `br_null.py` compares the effect of replacing
  exposures at other positions on the same detector, with and without
  projecting out a local slope. `table_audit.py` measures central signs,
  masks, edge distances and runs of residuals on the released grid.
  `table_filter.py` checks these signs with the published IP and global
  spin velocities on both velocity conventions. It reports the fraction
  of the convolution kernel that has data at each position.
- `bt2_grid.py` requests byte ranges of the [Barton et al. cross
  sections](https://doi.org/10.1016/j.jqsrt.2016.10.024) with checks
  on spacing and archive size. `bt2_width.py` uses the ExoJAX line
  parameters to infer widths from ten fine cells per bin. It checks the
  0.001 bar spectrum for contamination and predicts the 3 bar profile
  from the 0.6 and 1.5 bar results. `bt2_transfer.py` uses control
  transitions to compare a fixed change to selected lines, the full
  rotational groups and the dominant water isotopologue in the disk
  model. The cross sections are calculations with theoretical widths.
  `bt2_review.py` compares daily medians and the CRIRES+ traces for
  the transferred widths.
- `torch_water.py` groups repeated assignments of the same laboratory
  peak in the [Zobov et al. emission list](https://doi.org/10.1016/j.jms.2006.03.001).
  It estimates a relative scale from nearby assigned peaks and compares
  optically thin blends at three temperatures and three widths.
  `hot_blend.py` restores weaker lines in the 4657 cm⁻¹ region and
  tests unresolved water components separately in the disk and stellar
  models. It treats peak alignment as a sensitivity test.
  `hot_rivals.py` compares those responses with methane groups and
  high-J ammonia in the disk and a T6 model.
- `sulfur_red.py` compares the four central H₂S lines near 2.07405 µm
  with the five HITRAN matches and the nearby water opacity. It tests
  removal of the four at each transferred abundance.
  `blend_test.py` uses the existing OrthRAMP Gaussian and comparison
  routines to measure the response overlap in this blend and at
  2.14736 µm. The gas groupings are specific to each window.
- `sulfide_blends.py` removes matched H₂S groups on the original
  MODIT grid, checks them by direct summation and recomputes the
  spectra with perturbed water lines. `sulfide_ranking.py` varies
  the priors on six intensities and records projected inner products
  from OrthRAMP. `sulfide_common.py` uses only the model responses
  to find one bounded set of water intensity changes per window for
  both components and all dates. `sulfide_review.py` compares the
  exact spectra with and without this compensation and with the
  same intensity changes applied to both models.
- `sulfide_law.py` checks the [HITRAN H₂S prescription](https://github.com/hitranonline/planetary-broadeners/blob/main/Broadening_Files/H2S.py)
  and quantifies the low-J discrepancy. `sulfide_pressure.py` separates
  degenerate AYT2 doublets by their statistical weights, supplies the
  mixture widths to ExoJAX MODIT and repeats the omission tests on
  one mesh. `window_scores.py` keeps compact central samples and the
  specified OrthRAMP scores. `window_review.py` differences the scores
  on common pixels before taking daily or trace medians.
- `bt2_local.py` keeps strong BT2 transitions even when the approximate
  assignments are missing. `bt2_cluster.py` fits blended rotational
  groups to two synthetic pressure planes using integrated Voigt
  profiles. `bt2_rotation.py` predicts the 3 bar plane from other
  intervals or from the other band. `bt2_disk.py` transfers the width
  ratios to a rotating disk and repeats the NH₃ and H₂S omission tests.
- `methane_match.py` joins assigned HITRAN2024 lines to MM by both
  rotational numbers, statistical weight, lower energy and wavenumber.
  `methane_hybrid.py` reconstructs the untouched hot background once,
  then tests line positions, intensities and minor isotopes separately.
  It checks the restored opacity through the disk flux before testing
  the new spectrum together with the water width change.
- `paired_science.py` compares log flux ratios at matching detector
  columns. Each star keeps its own dispersion, predicted terrestrial
  absorption and velocity uncertainty. OrthRAMP measures the remaining
  information when competing blend shapes can vary. `pair_summary.py`
  compares the same pixels before grouping by night or exposure.
- `crires_selection.py` joins observing templates to the
  [ESO calibration associations](https://archive.eso.org/cms/application_support/calselectorInfo.html).
  `crires_nods.py` verifies the original FITS words before legacy header
  normalization, differences nods and fits both sources with the shared
  extraction from `eso_split.py`. `crires_seed.py` tests the dispersion
  in detector segments. `crires_fit.py` uses control lines to identify
  each trace and fit the resolution, dispersion and odd-even response.
  `crires_sites.py` transfers the K-band proposals to those pixels.
  `crires_reserve.py` selects disjoint nod pairs by time and seeing.
  `crires_orbit.py` checks the spatial and velocity separations at each
  exposure. `crires_summary.py` and `crires_plot.py` compare the two samples
  by observing visit and keep the two stars and their ratio separate.
- `intrinsic_band.py` retains the angle-integrated, unrotated spectrum
  for three H₂S tests with and without a width change for water. It checks
  the disk integration against the rotating model before applying the
  comparison stars' measured broadening with `analog_fit.py`.
- `co_update.py` reads the [2025 CO calculation](https://arxiv.org/abs/2506.12216)
  directly from the nested [supplement](https://ars.els-cdn.com/content/image/1-s2.0-S0022285225000530-mmc1.zip)
  with `bsdtar`. It matches quantum numbers and checks the intensity units.
  `co_update_h.py` and `co_update_k.py` separate changes in the rates
  and frequencies and test the mixing prescription on isotope bands.
  `co_update_review.py` compares the gains for each extraction.
- `crires_blends.py` stores the upper triangle of the projected matrix of
  inner products and the mean central response. `crires_limits.py` uses
  these to compare fixed, finite and freely varying alternative lines and
  check whether both sides of each profile have transmitted pixels.
- `k_register.py` uses the [IERS data](https://maia.usno.navy.mil/ser7/finals2000A.all)
  with Astropy and checks the shifts of CRIRES+ comparison objects
  on water and CO lines outside the target orders. `k_sulfide.py`
  recovers the unbroadened group responses and checks both original
  rotation profiles. `k_probe.py` transfers these and the NH₃, CO
  and water tests to the comparison spectra. It reports the expected
  separation after projecting out nuisance parameters. The CO tests
  match the variance of the additional rotational broadening.
- `sulfide_narrow.py` tests the same water changes in warmer narrow
  lines. `sulfide_sequence.py` selects clean pairs of adjacent
  CRIRES+ pixels and reuses the temperature fits for both instruments.
  It uses a shallower gradient at 2100 K to keep methane within the
  temperature range of the partition function. `sulfide_stars.py`
  selects temperatures on controls and collapses repeat spectra by source.
- `spot_water.py`, `spot_fit.py` and `spot_review.py` combine strong water
  transitions with a binned weak background and fit H₂O and CO in NSO
  umbral spectra outside the windows. `spot_shift.py` scans a level
  displacement against omission. `term_prediction.py`, `term_sun.py`
  and `term_torch.py` carry the predictions to other branches and estimate
  the contribution of neighboring water lines to a measured peak.
- `r22.py` and `r22_links.py` track a proposed correction to a high-J
  water line near 2.32248 µm through five connected levels.
  `r22_stream.py` retains a compact subset of each large transition
  block. `r22_torch.py` and `r22_sun.py` check laboratory peak heights
  and longer wavelengths. `r22_stars.py`, `r22_sequence.py` and
  `r22_atlas.py` test the transfer across stellar line widths.
  `r22_joint.py` compares CO, CH₄ and water responses together.
  `r22_review.py` keeps the number of unique objects explicit.
- `frequency_controls.py` applies the proposed energy change to nearby
  well connected lines matched in strength, lower energy and blending.
  `frequency_review.py` combines repeat observations and repeats each
  frequency estimate after omitting one object. `water276.py` and
  `companion276.py` predict transitions from level 276896.
  `water_sulfur.py` moves the line while varying an overlapping H₂S
  quartet. `water276_review.py` checks coverage at both positions.
- `methane_pressure.py` reads the temperature tables from
  [Yousefi et al.](https://doi.org/10.1016/j.jqsrt.2021.107557), withholds
  each temperature in turn and compares two hot extensions with the
  [ν₃ fit](https://arxiv.org/abs/1905.11493). It varies H₂ broadening in
  the strong and weak MM opacities while retaining He broadening.
  The K-band application extrapolates across bands.
  `methane_transfer.py` estimates a bounded methane response outside
  the target. `co_condition.py` transfers the fitted mean and covariance
  of shared line shape, gas and calibration responses to each window.
  `methane_review.py` checks the agreement between the two baseline
  models and groups the scores by night or resolved trace.
- `ammonia_sequence.py` tests the six measured lines on the same L-dwarf
  sequence in both orders with two methane lists. `ammonia_overlap.py`
  puts both orders and three reductions on a common velocity grid and
  reserves separate sets of pixels to choose and check a calibration.
  `ammonia_review.py` compares the nightly and per-object gains and
  retains the separate scores for each calibration.
- `lamp_subset.py` keeps the K lamp and wavelength solution from the
  first, middle and last dates of the 2018 RRISA sample. It records
  hashes for both the full stream and the retained files.
  `ammonia_blaze.py` compares the two overlapping orders after using the
  pipeline continuum, a different night's lamp, the contemporaneous
  standard or a response from other nights and other standard stars.
  The sensitivity test adds the measured differences as Gaussian or
  unrestricted directions in OrthRAMP. `ammonia_summary.py` checks the
  linear and quadratic controls and plots one median per order and night.
- `ammonia_grid.py` repeats the disk integration for 15 fractions of the
  measured frequency corrections, with and without changes to the local
  strength or width. `ammonia_profile.py` projects the nuisance terms
  with Gaussian OrthRAMP and fits strength and width at each position.
  `ammonia_peak.py` verifies 656 end point comparisons and plots the
  profiles (`ammonia_peak.pdf`). The revised IGRINS fits
  estimate noise after the off-site water width update. Changing this order
  flips one sign against omission in the alternate 2018 slit extraction.
- `nonwater.py` combines the atomic and molecular searches by site while
  retaining empty lists and the distinction between no coverage and a
  failed prediction. `isotope_caps.py` repeats the comparison for the
  published component flags with isotopic fractions and rainout limits.
- `volatiles.py` combines AYT2, HITRAN and hot methane and ammonia data
  in one ExoJAX atmosphere. It fits four gas abundances outside the
  target windows and transfers their individual and combined absorption
  profiles to science exposures from other nights.
- `chemistry.py` sends the ExoJAX pressure and temperature profiles to
  FastChem. It reverses the layer order for rainout and checks gas fractions.
  The chemistry, condensation and element checks are provided by FastChem.
- `inventory.py` reads the [ExoMolHR Parquet and partition function
  endpoints](https://www.exomol.com/exomolhr/api/). The installed
  `XdbExomolHR` expects an opacity ZIP. The service also returns HTML
  for queued work. Local checks compare the reconstructed 296 K strengths
  with the table and the optional fourth transition field with state
  differences. The code retains the thermal strengths, the contributing
  data sources, and both elemental and rainout limits for each window.
- `hotlines.py` adds HITRAN, HITEMP, FeH E–A and CO isotopes to that format.
  It uses TIPS 2017 for ozone because its TIPS 2021 range ends at 1000 K.
- `superlines.py` checks the shared temperature grids of KOH and SiO2
  and passes their binned strengths to the same inventory.
  `cross_sections.py` integrates coarse ExoMolOP cross sections over
  the FastChem columns and compares integrated SiO2 opacity with the
  independent super-line format. These are band strength checks.
- `hotparts.py` retains state IDs and estimates the integrated strength
  discarded from each hot NH3 and CH4 block at three temperatures.
  It measures the strength carried outside the nominal frequency bounds
  by revised energies. `mm_states.py` checks correspondence of MM states
  in the 2024 and 2026 files. `mm_lines.py` tests which energies reproduce
  the ordering and range of the transition files. `weak.py` sums the
  remaining methane and ammonia strengths on a fine wavenumber grid by J and
  temperature and checks the total against the discarded lines.
  `mm_opacity.py` interpolates log strength times partition function
  in reciprocal temperature, tests against a withheld 1430 K table and
  uses a common weak background for the two sets of stronger lines.
  `methane.py` compares a line-list replacement at the original methane
  column and after fitting the off-target pixels again. It uses the
  published single-molecule spectra to check the reference list.
  `trace_opacity.py` splits retained lines by state uncertainty, using ExoJAX
  MODIT, H2 and He widths indexed by lower J, and the last tabulated
  coefficient for higher J. `trace_fit.py` tests each subset on withheld
  line shapes after an independent abundance fit. Gaussian OrthRAMP
  accounts for errors in nearby water lines and telluric corrections.
- `lower_groups.py` compares repeated lower-state IDs in the K windows
  with common translations and independent translations by order.
  `methane_levels.py` computes responses for individual groups, their
  union and unique HITEMP matches using the full background.
  `lower_review.py` estimates group amplitudes from controls in other
  orders and transfers the predicted changes to the withheld profiles.
- `coyute.py` verifies the state IDs and exact symmetries across three
  CoYuTe releases. `ammonia.py` tests the spectra with previous and
  current energies and compares the isolated NH3 spectrum in the atlas
  to the three releases. `ammonia_family.py` matches the levels to
  ExoMolHR via symmetry-block counters and the lines to HITRAN using
  rotational labels and a common lower-state energy zero.
  `ammonia_transfer.py` estimates the branch correction outside the
  six-line blend, then predicts its shape in both orders.
  `ammonia_eso.py` compares the six lines with the whole branch at the
  CRIRES+ resolution. `ammonia_plot.py` shows the predicted and observed
  flux changes with the original local continuum offsets.
  `ammonia_nights.py` scores the same six lines in individual IGRINS
  exposures after subtracting a prediction from the other component.
  Whole-night resampling quantifies the scatter under this model.
- `hot_lab.py` compares methane profiles at the seven temperatures in
  region D of the corrected Hargreaves et al. Table 8. It separates
  inserted HITRAN lines, repeated intensities and lower quality entries.
  `hot_groups.py` counts frequency coincidences on displaced grids and
  tests separate line groups in the ExoJAX emission solver.
- `hot_ammonia.py` checks the two days of
  [1300 K NH₃ measurements](https://doi.org/10.1016/j.jqsrt.2016.11.009).
  It synthesizes optical depth, convolves transmission with boxcar or
  triangular FTIR line shapes and returns to log₁₀ absorbance. The
  calibration excludes all 19 K-band sites. It also reverts the leading
  pair and the other four positions separately at fixed intensity.
  The K-band tests in `source_library.py` separate two NH₃ uncertainty
  classes, the high-J line at 4656.95835 cm⁻¹ and eight CH₄ lines.
  `nh_high.py` checks whether the same calibration recovers ammonia
  structure in the supplementary samples above 5500 cm⁻¹. These samples
  fall outside the published range. The comparison excludes a malformed
  record near 6155.77 cm⁻¹ and the full footprint of the filter there.
- `gas_cell.py` reads the eight Hosokawa et al. cell spectra, checks
  for identical repeated scans and removes them. It fits a relative
  intensity baseline and frequency offset on control wavelengths
  before scoring the interval around 6144.809 cm⁻¹. `cell_shape.py`
  tests the predicted hot methane structure against its flanks and
  repeats the comparison after subtracting the 297 K observation and
  prediction on the same wavenumber grid. `cell_weak.py` restores the
  summed background from weak MM lines in the four warm scans.
- `ammonia_lab.py` matches the six NH3 transitions to the
  [direct measurements](https://doi.org/10.1016/j.jqsrt.2021.107961)
  and reconstructs their frequencies using different measured branches
  and observed ground-state differences. It excludes fitted upper energies
  from this check. `nh_lab_test.py` isolates the effects of frequency
  and room-temperature intensity changes. `nh_atlas.py` tests which
  positions best reproduce the native single-gas curves in Figures 6
  and 7 with the printed spin and radial velocities.
- `nh_alternatives.py` compares fractional NH3 displacements, individual
  lines, strengths, widths and omissions. It propagates the uncertainties
  of 16 nearby gas lines. `nh_shape.py` measures the remaining response
  after fitting the other transition, or a local strength and width.
  `eso_offsets.py` shifts the response across the detector and withholds
  the new location and the target from the same calibration. It compares
  the weaker component gain at both locations. `nh_observation.py`
  displays the two traces and the translated comparisons.
- `hydrides.py` combines Hargreaves E–A and MoLLIST F–X FeH opacities
  in one abundance fit with H2S and methane. It uses both the published
  spectrum and an independently fitted atmosphere to test removing or
  doubling each species on protected H-band windows.
- `source_library.py` adds NH3 where available and predicts gas omissions,
  shared water energy changes and a pressure-width test on the same disk.
  It passes flux differences before instrumental convolution to the
  IGRINS and CRIRES+ fits. The F–X frequencies in these trials use state
  differences. Earlier FeH fits read the optional reference column.
  It isolates five FeH reference windows by matching the air wavelengths
  in [Silva-Andrade et al.](https://arxiv.org/abs/2607.24948) to the
  vacuum line list. It also compresses the local uncertainty modes for
  simultaneous projection, keeping independent bases for the two objects
  in a mixed spectrum. It can hold out extra comparison windows and
  separate the uncertain methane lines from the better constrained set.
- `virtual_audit.py` links negative W2024 entries to alternative
  assignments and repeated sunspot measurements. `virtual_terms.py`
  extends rotational interpolation to larger neighbor uncertainties
  and measures prediction errors on tightly constrained high-J levels.
  `virtual_stars.py` tests the old and proposed positions, an energy grid
  and omission of one transition in narrow comparison spectra.
  `virtual_review.py` compares gains per star, keeping the other
  transitions of a shifted upper level fixed when deleting a single line.
- `t6_positions.py` compares each displaced line with well-connected
  controls of similar strength in its order. It checks sensitivity to
  omission, shift direction, blending and coverage in the T6 spectrum
  and checks the starting position against unsmoothed synthetic spectra.
- `shared_terms.py` tests the same energy grid for transitions in
  different orders. `spin_prior.py` checks the revised laboratory
  assignments and derives a conditional prediction from the strength
  weighted center of a possible unresolved ortho–para pair.
  `doublet.py` applies both shifts before radiative transfer and tests
  the methane list, gas omissions and the neighboring J = 19 pair.
- `narrow.py` and `stellar.py` include FeH in control fits to comparison
  stars and the sunspot atlas. They test local FeH strength separately
  from water position. `t6_pair.py` uses the same predicted shifts
  with fixed amplitude and projects out continuum and velocity errors.
  The earlier `t6.py` column called `projected` is the improvement
  with a freely fitted amplitude. Its `fixed` column uses unit amplitude
  without projection.
- `width_series.py` selects comparison lines with the same changes in
  rotational labels and moves both spin components together.
  `width_transfer.py` chooses an intensity or pressure-width multiplier
  using the other windows, with separate tests on other seasons.
- `sulfur_minor.py` isolates the 6144.809700 cm⁻¹ H₂³⁴S transition.
  The [HITRAN fraction](https://hitran.org/docs/iso-meta/) enters its
  tabulated intensity. The code removes that factor only in the
  deliberately extreme pure-isotope test.
- `sulfide_links.py` matches [AYT2](https://doi.org/10.1093/mnras/stw1133)
  and HITRAN by both vibrational and rotational labels. It verifies
  the two width exports against separate fixed-width files.
  `sulfide_profiles.py` sets the selected strengths to zero in MODIT,
  keeps the other lines on the same grid and restores the group with
  direct Voigt profiles on both sides of the comparison. It tests
  H₂ and He widths, revised line data and joint omissions with methane.
- `t6_trace.py` tests both earlier NH3 tables in the high-resolution T6
  reference models, propagating each ratio before convolution.
  `t6_source.py` allows a monotone thermal source at fixed opacity and
  evaluates the approximation on held-out blocks of each synthetic model.
  `t6_blends.py` uses that source to transfer fractional H₂S and CH₄
  responses through rotation and instrumental convolution. The `--water`
  option with MM also fits around the held-out water lines and recomputes
  the joint methane and water response. The 1000 and 1100 K references
  use the same T6 observation.
- `constituent.py` fits an empirical mixture of the Fig. 6b and Fig. 7b
  single-molecule spectra. `carriers.py` screens absorption templates at three
  temperatures and compares independent fits within and outside the order.
  ExoJAX supplies the rotation operator and Gaussian OrthRAMP.
- `carbon.py` joins the Li2015 and 4thplus ground-state CO lists by the
  vibrational and rotational labels of both levels. It substitutes the whole
  CO optical depth in the same atmosphere for both position conventions.
- `disentangle.py` fits simultaneous smooth stellar and foreground profiles
  on the moving native grids. It measures leakage with injected cores and
  scores held-out groups of nights. `transfer.py` tests the estimated shapes
  on the T6 dwarf and on two nights of CRIRES+ data.
- `results.py` groups table rows into spectral features, preserves the
  published flags and checks the primary water scores against a second
  calculation using Gaussian OrthRAMP. The qualitative assessment is explicit
  in `assessment.csv`.
  `reassessment.py` verifies the original 18-region membership and applies
  the follow-up judgments while retaining every published wavelength.
- `hitran_lines.py` selects HITRAN and HITEMP fields using RADIS metadata.
  `screen.py` applies the laboratory screen to additional orders and
  `sensitivity.py` varies the atmospheric assumptions. `plot_pairs.py`,
  `plot_crplus.py`, `plot_ladder.py` and `spin_plot.py` display the
  predicted profiles, rotational controls and spectral coverage.

- `apogee_queries.sql` and `apogee_catalog.py` define a parallax and
  magnitude selection for the SDSS comparison sample. `apogee_rv.py`
  reads the native DR17 visits, verifies the headers and estimates
  velocities from ten intervals excluding the two H-band tests. It
  compares three disjoint spectral ranges and records the effect of
  dropping any one interval. `apogee_blends.py` reuses the ExoJAX
  column and OrthRAMP tests in `thermal_sequence.py` with the survey
  resolution and mask. Reference FeH lines, other CO branch members
  and the laboratory water correction at 1.52085 µm are held out.
  `apogee_review.py` chooses one profile per visit and interval from
  off-target scatter. It measures the sky on the observer's grid, tests
  alternative core masks and counts each star once per visit group.
  Use `apogee_preferred.csv` and `apogee_matched.csv` from `apSummary`.
  In `apReview` overlapping row indices retained all three temperatures
  for the preferred column. A separate pivot verified all 188 revised
  selections. `apogee_lines.py` reads the DR17 Turbospectrum tables and
  checks an upper estimate of the listed LTE optical depth against the
  existing chemical profiles.

## Reusable additions tested here

- `disk.py` gives each angular spectrum from ExoJAX
  `ArtEmisPure.run_intensity` its own rotational velocity distribution.
  It integrates azimuth on projected annuli and sums with the original
  quadrature weights. The existing rotation kernel handles a single flux
  spectrum with prescribed quadratic limb darkening. The
  checks (`disk_check.csv`) compare both methods for separable
  angular laws and verify flux conservation and velocity second moments.

- `water.py` and `catalog.py` retain both state IDs across an intensity cut,
  compare adopted and experimental energies, and locate companion transitions
  before seeing any astronomical flux. The extra operation is a state-level
  change with an explicit uncertainty and label policy across spectral orders.
  ExoJAX already reads ExoMol and computes temperature-dependent strengths.
- `opacity.py` accumulates only finite spectral intervals around individual
  molecular lines, using the same intervals for subtraction and replacement.
  The experiment needs separate control over each line and its wings during
  repeated corrections on CPU. It uses RADIS broadening maps, ExoJAX strengths,
  widths, CIA and layer optical depths, and SciPy Voigt profiles. The existing
  `OpaDirect.xsmatrix` sums the molecular contributions. Its `line_profiles`
  interface in this revision is atomic. `check_opacity.py` checks the local
  accumulator against `MdbExomol` and `OpaDirect` for the same selected lines.
  See the comparison (`opacity_check.csv`).
- `model.py` maps a change in a water level to both endpoints of every retained
  transition in the order. It subtracts the original optical depth, adds the
  replacement and repeats `ArtEmisPure` before rotation and sampling. This
  handles saturation and blends. `pilot.py` transfers the same energy changes
  across objects while allowing separate atmosphere fits on control pixels.
- `model.whitening` estimates a tapered residual covariance from control pixels
  and preserves pixel gaps in the banded factorization. OrthRAMP already
  accepts prewhitened arrays. The local step is the estimator and the joint
  transformation of residuals, nuisance modes and proposals.
- `controls.py` moves a fixed response to the same control location in both
  components. It also repeats the A-only selection there before scoring B.
  This tracks the effect of searching many positions and line changes.
- `telluric.py` differentiates the convolved terrestrial transmission with
  respect to each column and averages these responses over the actual exposure
  velocities. `joint.py` marginalizes the column and calibration errors and
  compares one level with a blend by recomputing the joint radiative transfer.
  `family.py` holds the same level change across orders and records separate
  conditional energy scans. The fixed predictions never use those scans.
- `validate.py` moves a pair of native-pixel responses onto the same velocity
  offset in both spectra while rejecting gaps. It checks the fixed gains
  using the score and curvature from ExoJAX `orthramp_gaussian` and measures
  the effect of allowing extra local continuum and velocity terms.
- `pressure.py` evaluates the same transition replacement with a separate
  center in each atmospheric layer. Only the choice of a pressure law and
  its comparison with a constant change are local to this search.
- `refit.py` repeats the off-target atmosphere fit with and without a set of
  levels. It can remove the primary change while retaining the rest of the
  blend and can update the other reliable energies in both fits.
- `ladder.py` predicts the difference between adopted and calculated energies
  from nearby rotational levels with the same vibrational labels, Ka and
  Ka + Kc − J. It excludes the target J. `forecast.py` fixes the positions
  from intensities and level discrepancies, records previously studied
  regions and scores the prescribed and reversed shifts on both spectra.
- `ritz.py` reconstructs level differences from signed paths through the
  W2024 assignments. It can exclude the entire spectral region being tested
  and keeps ortho and para origins separate. The path weights use the larger
  of the initial and adjusted experimental uncertainties.
- `anchors.py` extends the family tests to named upper and lower states.
  It can propagate one proposed term energy through a measured transition
  and two virtual spin splittings, keeping those origins distinct.
- `crowding.py` assembles finite differences in intensity, pressure width and
  position for nearby water lines. It passes them to the existing Gaussian
  OrthRAMP solver and compares the full blend with the same blend after
  dropping one upper-level correction.
- `omit.py` compares a line at each candidate position with a spectrum
  omitting that transition. It holds other corrections fixed, groups
  unresolved pairs and tests both predicted and free nonnegative amplitudes.
  `centers.py` reconstructs the stellar profiles for the same omission
  check and scans a shared frequency offset for the main line or pair.
- `check_forecast.py` checks that the unlisted test windows do not overlap
  and counts paired gains against the unchanged and opposite predictions.
- `term_checks.py` fits rotational trends to the difference between W2024
  and either calculated POKAZATEL or BT2 energies. It excludes every tested
  upper and revised term, excludes the test J from the neighbors and checks
  the predictions against other well-constrained levels. The two calculations
  can share the same experimental neighbors.

## Closeout and reproducibility

- `cold_velocity.py` uses two CRIRES+ detector segments from J0559−14 to
  determine the template shift outside the protected intervals. The retained
  `coldVelocity` trial uses per-ppm methane and ammonia tables. It supersedes
  the incorrect trace scaling in `t4Velocity`. `cold_pair.py` joins the
  overlapping cold columns away from the test window. `cold_offset.py`
  compares Earth-frame shifts on one common control mask per segment.
  The original join assertion and the first offset-key collision remain
  as failed attempts. The usable trials are `coldJoin` and `coldSky`.
- `feh_exact.py` repeats the energy test with intensities converted before
  MODIT, including the case of a stronger center and three weaker neighbors.
- `reassessment.py` joins the original grouping, updated interpretations
  and `regional_review.csv` to the 45 published rows. It checks the
  identities of the 18 follow-up regions and the presence of the evidence
  tables. The scientific judgments are manual reviews of these tests.
- `selection_audit.py` enumerates common sign reversals across four selected
  contrasts by date and by season. Missing measurements have zero weight.
  These diagnostics omit the original selection of regions and candidates.
- `compare_replay.py` first compares SHA-256, then aligns unique field names
  without reordering rows. Iterating a set changes the order of the H₂S
  summary columns. This difference in serialization caused the first strict
  comparison to fail. The new check keeps the original numerical tolerances.
- `audit_study.py` aggregates the installed MCEG trial and decision checks,
  inventories referenced objects by digest and checks that staged data
  use shared inodes. Its receipts sit outside the trial store so the last
  closed trial can be checked without creating another trial.

## Reused functionality

MCEG 0.2.3 provides `max_object_bytes` and verification with a work
directory. The initial 1 MiB limit was lowered to 256 KiB to keep
individual APOGEE spectra out of the object store. The cap applies
to both inputs and outputs. The launcher uses hard links for input data,
including the AYT2 cache, and keeps editable source snapshots separate.
`stage_trial.py` also supports replay with this storage policy. It validates
local data against the original input digests before linking any files.
Earlier versions of small input tables are stored once by digest under
`data/versions/`. AYT2 tables use the matching H or K cache.
It requires a shared filesystem for the work and data directories.
Referenced files still need an independent backup. Existing archived
objects remain available to verify earlier trials.
The methane and CO isotope checks in `blends.py` use existing ExoJAX MODIT
and RADIS line parameters. The abundance constraints and omission tests belong
to this analysis.
`absorbers.py` uses `MdbHargreaves`, MODIT, nonnegative OrthRAMP and
`select_orthramp_windows` directly. The local code assembles the line sources,
fits a bounded response on controls and reserves one known HF feature.
`sulfur.py` selects AYT2 lines and uses `MdbExomol` and `OpaModit` with
the default pressure widths. The transfer from a known H2S feature,
the CO bandhead offsets in `bandheads.py` and the specific HITRAN and
rotational branch comparisons in `branch.py` are experiment designs.
`compete.py` repeats the radiative transfer for HCl or H2S in combination
with water blend variants. It reuses ExoJAX widths, layer opacities and the
emission solver. The local comparison tests a shared abundance on other
HCl lines and the dependence of the H2S estimate on the water model.
`atmospheres.py` repeats fixed predictions across a small temperature grid.
The order of preference is determined on off-target pixels. For the hottest
K-band layers the recorded commands extend the CH4 partition ratio above
2500 K with HAPI TIPS 2017 normalized to TIPS 2021 at the join.
