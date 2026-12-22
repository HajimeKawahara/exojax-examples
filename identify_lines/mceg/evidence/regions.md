# Evidence for all 40 regions

Wavelengths are in vacuum. Gains compare fits on a given window. The [atlas rows](identifications.csv) preserve the component flags and baseline scores. An unresolved row names the alternative tested, without assigning it. The [regional CSV](reassessment.csv) includes transition IDs and the initial status.

## 1 · 2.44152 µm · supported

**H2O position** · order 73

Transitions, upper ← lower 395357←376858 

- **Evidence**  Measured 4095.61021 cm⁻¹ and transitions outside the band agree. Both components improve.
- **Counterevidence**  The weaker order 72 prediction has mixed signs.
- **Limitations**  The direct B score depends on temperature.
- **Needed observation**  Resolve the weaker branch in order 72 and repeat B under a separate temperature constraint.

[pinMore_fixed](pinMore_fixed.csv)

## 2 · 2.34465 µm · unresolved

**Water and CO isotope blend** · order 76

- **Evidence**  The −25.5 km/s deficit overlaps two water lines. More ¹³CO helps on 16/20 IGRINS dates.
- **Counterevidence**  The ¹³CO head lies 23.7 km/s to the red. None of eight CRIRES+ traces improve.
- **Limitations**  A 50% abundance increase changes the IGRINS core by just −0.00006.
- **Needed observation**  Measure isolated ¹³CO and the blue water pair together at higher resolving power.

[table_filter](table_filter.csv) · [blue_transfer](blue_transfer.csv) · [blue_stars](blue_stars.csv) · [co_heads_update](co_heads_update.csv) · [co_revision](co_revision.csv) · [crires_limits](crires_limits.csv)

## 3 · 2.34201 µm · hypothesis

**Excess water absorption in the model** · order 76

Transitions, upper ← lower 137511←112185 

- **Evidence**  An off-site water width change helps on 17/17 IGRINS dates, 7/8 CRIRES+ traces and 9/11 older CRIRES visits per component.
- **Counterevidence**  Reducing strength also helps. The predicted +0.0059 falls short of +0.0143.
- **Limitations**  Free nearby shapes retain about 0.1% of the width signal power.
- **Needed observation**  Measure the 137511 line in a hot H₂/He cell at several pressures and in a slow rotator.

[table_filter](table_filter.csv) · [bt2_width](bt2_width.csv) · [btDisk_lines](btDisk_lines.csv) · [bt2_disk](bt2_disk.csv) · [methane_hybrid](methane_hybrid.csv) · [classic_summary](classic_summary.csv) · [crires_limits](crires_limits.csv)

## 4 · 2.32392 µm · unresolved

**Blend near CO 3–1 R(42)** · order 77

- **Evidence**  Changing the water width beside CO R(42) improves 20/20 IGRINS date profiles.
- **Counterevidence**  The center moves in the wrong direction and 4/8 CRIRES+ traces improve.
- **Limitations**  The lines are 3.19 km/s apart. The CO revision changes the core by +0.00006.
- **Needed observation**  Observe R(42) with neighboring R lines and an independent water transition of the same level.

[branch_open](branch_open.csv) · [rrSeparate77_scores](rrSeparate77_scores.csv) · [esoSeparate_scores](esoSeparate_scores.csv) · [bt2_disk](bt2_disk.csv) · [co_revision](co_revision.csv) · [classic_summary](classic_summary.csv)

## 5 · 2.32248 µm · hypothesis

**High-J H₂O line near CO 3–1 R(50)** · order 77

Transitions, upper ← lower 426250←395348 

- **Evidence**  A +0.14877 cm⁻¹ family shift from W2024 helps 9/10 IGRINS dates and 10/10 older CRIRES visits in A.
- **Counterevidence**  Only 3/11 older B visits improve. The displacement conflicts with laboratory assignments.
- **Limitations**  Only 0.2% of A's response power remains with free blend and intensity modes.
- **Needed observation**  Check the 426250 upper state through an independent hot-water branch away from the CO head.

[r22_stars](r22_stars.csv) · [r22_links](r22_links.csv) · [r22_torch](r22_torch.csv) · [r22_transfer](r22_transfer.csv) · [paired_science](paired_science.csv) · [classic_summary](classic_summary.csv) · [crires_limits](crires_limits.csv)

## 6 · 2.29393 µm · unresolved

**CO 2–0 red flank** · order 78

- **Evidence**  The residual is on the red flank of the CO 2–0 head.
- **Counterevidence**  Order signs agree on only 8/20 dates in the tested reduction. Mixing helps 9/20 in order 78.
- **Limitations**  A predicted change of −0.00039 is small. Older CRIRES spectra have little core sensitivity.
- **Needed observation**  Place the red flank near detector center and measure the line spread and rotation on adjacent CO lines.

[edge_day](edge_day.csv) · [co_revision](co_revision.csv) · [classic_summary](classic_summary.csv)

## 7 · 2.29338 µm · hypothesis

**Partial CO 2–0 line mixing** · order 78

- **Evidence**  A mixing proxy gives +0.0113 against +0.0191 and improves 15/20 IGRINS dates and 8/8 older A visits.
- **Counterevidence**  Only 2/8 older B visits improve.
- **Limitations**  High-J coherence rates are extrapolated. Other shapes compete.
- **Needed observation**  Measure hot high-J CO 2–0 mixing in H₂ and He and observe multiple heads in resolved A and B.

[co_lab](co_lab.csv) · [rrFree78_scores](rrFree78_scores.csv) · [co_revision](co_revision.csv) · [classic_summary](classic_summary.csv) · [crires_limits](crires_limits.csv)

## 8 · 2.25475 µm · unresolved

**Detector contamination in B** · order 79

- **Evidence**  B spikes coincide with missing samples and disappear on re-extraction.
- **Counterevidence**  The published anomaly is in A. A smaller excess survives.
- **Limitations**  B contamination alone cannot identify the A residual.
- **Needed observation**  Move A across detector columns with independent slit placements and retain the raw two-dimensional frames.

[rr_pixels](rr_pixels.csv) · [slit_test](slit_test.csv) · [contrast_nights](contrast_nights.csv)

## 9 · 2.24378 µm · unresolved

**Different blue residuals in A and B** · order 79

- **Evidence**  The blue feature near −15 km/s is negative in 16/16 later A traces and positive in 15/16 B traces.
- **Counterevidence**  Removing methane worsens 43/48 profiles in 2018. The water width change fails on transfer.
- **Limitations**  Opposite signs after conditioning on the center limit a common correction.
- **Needed observation**  Take simultaneous, spatially separated A and B spectra with other methane lines on the same detector.

[offset_k](offset_k.csv) · [dual79_scores](dual79_scores.csv) · [rrJ79_scores](rrJ79_scores.csv) · [nod_summary](nod_summary.csv)

## 10 · 2.18466 µm · provisional

**NH₃ line position blend** · order 81

Transitions, upper ← lower 1373115←1283034, 1947768←1849838 

- **Evidence**  Laboratory positions predict a blueward change. All eight CRIRES+ traces and both IGRINS orders on 14/17 dates favor it with finite calibration errors.
- **Counterevidence**  Free calibration lowers that count to 8/17. Only 5/18 comparison L dwarfs favor the earlier test in both orders. J0559−14 has no clean core at 0.85.
- **Limitations**  The two transitions are covariant. Four CRIRES+ frames share one date. The core is only partly explained.
- **Needed observation**  Observe the core and blue wing in a narrow-lined cold dwarf at a favorable Earth velocity, away from detector edges.

[nh_hot_pair](nh_hot_pair.csv) · [nh_shape](nh_shape.csv) · [ammonia_overlap](ammonia_overlap.csv) · [ammonia_sequence](ammonia_sequence.csv) · [bt2_disk](bt2_disk.csv) · [paired_science](paired_science.csv) · [ammonia_blaze](ammonia_blaze.csv) · [ammonia_peak](ammonia_peak.csv) · [cold_register](cold_register.csv) · [cold_offset](cold_offset.csv)

## 11 · 2.16681 µm · unresolved

**Brackett gamma reduction sensitivity** · order 82

- **Evidence**  Replacing eight exposures lowers the A core by 0.0063–0.0156. Both CRIRES+ dates lack the clean excess.
- **Counterevidence**  The standard-star correction can reverse sign with the continuum choice.
- **Limitations**  Stellar structure and Brackett γ removal overlap.
- **Needed observation**  Obtain an independent reduction with a calibrated hydrogen-line standard or a simultaneous transmission model.

[br_null](br_null.csv) · [a1_gamma](a1_gamma.csv) · [br_gamma_tests](br_gamma_tests.csv)

## 12 · 2.14736 µm · instrumental

**Detector defect in the A core** · order 83

- **Evidence**  Masking column 1136 and adjacent samples changes the A median from −0.0222 to −0.0013.
- **Counterevidence**  A weaker blue deficit near −12 km/s remains.
- **Limitations**  Water and methane perturbations overlap. The diagnosis concerns the central defect.
- **Needed observation**  Repeat A after moving the core several resolution elements relative to the detector.

[slit_test](slit_test.csv) · [offset_test](offset_test.csv) · [branch_areas](branch_areas.csv) · [rankHot83_scores](rankHot83_scores.csv) · [rankRival83_scores](rankRival83_scores.csv)

## 13 · 2.09493 µm · provisional

**H2O position** · order 85

Transitions, upper ← lower 203869←221693 

- **Evidence**  The fixed atlas gains are +33.7 in A and +5.3 in B for the water correction.
- **Counterevidence**  The B response is weak. No independent path closes the transition.
- **Limitations**  The correction to 203869 is relatively uncertain.
- **Needed observation**  Measure a second branch linked to 203869 and reobserve B at higher signal.

[pinK_fixed](pinK_fixed.csv)

## 14 · 2.08698 µm · supported

**H2O position** · order 85

Transitions, upper ← lower 198288←227906 

- **Evidence**  The independently inferred position agrees. The upper level 198288 recurs at 1.48459 µm.
- **Counterevidence**  The B gain is only +4.8 and the H counterpart is blended.
- **Limitations**  The two bands share an upper state and some modeling errors.
- **Needed observation**  Measure both branches of 198288 together in a hot water cell.

[pinK_fixed](pinK_fixed.csv)

## 15 · 2.08420 µm · provisional

**H2O position** · order 85

Transitions, upper ← lower 116964←132153, 164137←192644 

- **Evidence**  The second order, 86, repeats A's preference for the water blend.
- **Counterevidence**  B is weak and UCLH2O296 disagrees with W2024 on 116964.
- **Limitations**  Order 85 is truncated. Two candidate transitions overlap.
- **Needed observation**  Cover the full line away from an order boundary and measure another transition of 116964.

[pinK_fixed](pinK_fixed.csv)

## 16 · 2.07405 µm · hypothesis

**Terrestrial CO₂ plus a water and H₂S blend** · order 86

Transitions, upper ← lower 276896←295303 

- **Evidence**  Terrestrial CO₂ P(38)e tracks part of the variability. A water shift of −0.14 cm⁻¹ helps 6/6 dates at 0.85.
- **Counterevidence**  At 0.65 only 4/13 dates improve. Four H₂S responses weaken under water compensation.
- **Limitations**  The atlas A core is missing. Transmission changes the available sample.
- **Needed observation**  Observe A at high transmission and at different Earth velocities with the H counterpart of 276896.

[co2_track](co2_track.csv) · [co2_earth](co2_earth.csv) · [frequency_stars](frequency_stars.csv) · [water276_transfer](water276_transfer.csv) · [water276_blend](water276_blend.csv) · [paired_science](paired_science.csv)

## 17 · 2.02351 µm · provisional

**H2O blend with possible CO2 contamination** · order 88

Transitions, upper ← lower 153353←181120, 169454←186532 

- **Evidence**  The upper level 153353 is independently supported in H. The K blend improves in both coadds.
- **Counterevidence**  Only 14/29 B nights favor the correction.
- **Limitations**  Terrestrial CO₂ and the second water line complicate the K inference.
- **Needed observation**  Track the K feature across changing Earth velocities while measuring 1.52085 µm.

[pinK_fixed](pinK_fixed.csv)

## 18 · 1.98139 µm · supported

**H₂S contribution to a water blend** · order 90

Transitions, upper ← lower 18237←23761, 21497←24981, 35560←36937, 34135←32662, 22589←28731, 26244←30041, 17190←20372 

- **Evidence**  Keeping seven H₂S lines beats deletion on 20/20 dates. With water compensation the A/B ratio favors them on 17/20 dates within ±50 km/s and 18/20 within ±85 km/s.
- **Counterevidence**  The first 25 ppm direct calculation gives nearly zero improvement. Some ratios favor compensation alone.
- **Limitations**  A blend remains. Transferred abundances range from 25 to 60 ppm across reductions and rules. Section 4.2.7 already suggested H₂S.
- **Needed observation**  Measure resolved weak and strong H₂S branches with high transmission and laboratory H₂/He widths.

[sulfide_links](sulfide_links.csv) · [sulfur_transfer](sulfur_transfer.csv) · [t6H2S_scores](t6H2S_scores.csv) · [nod_summary](nod_summary.csv) · [bt2_disk](bt2_disk.csv) · [paired_science](paired_science.csv)

## 19 · 1.94519 µm · unresolved

**Brackett delta and terrestrial absorption** · order 92

- **Evidence**  Brackett δ and terrestrial absorption compromise the standard near the target.
- **Counterevidence**  The width change helps only 1/3 IGRINS dates and 1/8 CRIRES+ traces at 0.65. The H₂S test depends on reduction.
- **Limitations**  No standard-star core passes 0.65. No L-dwarf comparison passes 0.85.
- **Needed observation**  Acquire space-based high-dispersion coverage or observe under very dry conditions with a hydrogen-free calibration.

[a0_cores](a0_cores.csv) · [compareNH392_scores](compareNH392_scores.csv) · [bt2_disk](bt2_disk.csv) · [otherWidthA_scores](otherWidthA_scores.csv) · [otherWidthB_scores](otherWidthB_scores.csv)

## 20 · 1.79740 µm · supported

**H2O blend** · order 100

Transitions, upper ← lower 148216←121855, 158510←132106, 148224←121859 

- **Evidence**  External transition paths support all three water positions. Both direct component gains exceed 40.
- **Counterevidence**  The T6 gains are much smaller than the atlas gains and the individual lines cannot be isolated.
- **Limitations**  Support applies to the blend. Order overlap shares photons from the same dates.
- **Needed observation**  Resolve the three transitions in a heated cell or test their separate branches in a slow rotator.

[pinH_fixed](pinH_fixed.csv)

## 21 · 1.78683 1.78667 µm · provisional

**H₂O position from a virtual constraint** · order 100

Transitions, upper ← lower 289313←258019 

- **Evidence**  The +0.324445 cm⁻¹ upper-level shift fits both H lobes and predicts positive A and B gains at 2.05458 µm. All 20 H date medians improve.
- **Counterevidence**  B slightly favors the alternate H frequency. Only six clean K pixels per component survive.
- **Limitations**  The sole W2024 link is a calculated splitting. Astronomical profiles do not determine the exact energy.
- **Needed observation**  Measure a direct transition to 289313 and repeat the K line at a less contaminated Earth velocity.

[handoff](handoff.csv) · [virtual_edges](virtual_edges.csv) · [level_summary](level_summary.csv) · [nod_summary](nod_summary.csv)

## 22 · 1.78081 µm · instrumental

**Calibration contribution to the A order excess** · order 101

- **Evidence**  Spatial standard-star ratios recover the sign in 21/21 groups. Other H orders predict +0.095 of the +0.153 log-flux difference in A.
- **Counterevidence**  The calibration explains only part of the difference. A shared stellar feature may remain.
- **Limitations**  The target lies near the edge of order 101. The diagnosis is specific to A's order excess.
- **Needed observation**  Move the line toward order center and observe an independent standard at both slit positions.

[table_filter](table_filter.csv) · [edge_contrast](edge_contrast.csv) · [edge_repeat](edge_repeat.csv) · [a1_edges](a1_edges.csv) · [nod_transfer](nod_transfer.csv)

## 23 · 1.75665 µm · provisional

**H₂O position from a single link** · order 102

Transitions, upper ← lower 282830←263933 

- **Evidence**  The −0.168055 cm⁻¹ change helps 52/56 IGRINS profiles and 7/8 well-covered L spectra. Six beat their controls.
- **Counterevidence**  The 1.529516 µm counterpart and T6 blend give little corroboration.
- **Limitations**  One network link constrains the level. Repeated profiles are correlated.
- **Needed observation**  Measure a second transition of 282830 and increase signal at 1.529516 µm.

[rrLocal102_scores](rrLocal102_scores.csv) · [virtual_review](virtual_review.csv) · [level_summary](level_summary.csv) · [t6_checked102](t6_checked102.csv) · [nod_summary](nod_summary.csv)

## 24 · 1.75064 µm · hypothesis

**H₂O linked terms** · order 102

Transitions, upper ← lower 203836←175233, 192707←164028 

- **Evidence**  A linked water correction helps 47/48 spatially extracted 2018 profiles.
- **Counterevidence**  The proposal disagrees with W2024 and the direct B gain in the earlier fit is −12.9.
- **Limitations**  Absolute placement depends on a rotational trend and on extraction.
- **Needed observation**  Obtain hot-water frequencies for both linked states and resolve B in another setting.

[dual102_scores](dual102_scores.csv) · [pinLink_fixed](pinLink_fixed.csv)

## 25 · 1.74238 1.74223 µm · hypothesis

**H₂O linked terms** · order 103

Transitions, upper ← lower 221775←203752, 209863←192630 

- **Evidence**  The linked alternative helps 48/48 resolved profiles, versus 0/48 with W2024. HCl alone misses the two lobes.
- **Counterevidence**  The predicted companion at 2.003437 µm fails.
- **Limitations**  The successful profiles share one season. The absolute energy scale remains open.
- **Needed observation**  Observe the K companion in a second season and close the laboratory transition loop.

[dual103_scores](dual103_scores.csv) · [pinLink_fixed](pinLink_fixed.csv)

## 26 · 1.73535 µm · hypothesis

**H₂O upper-level displacement** · order 103

Transitions, upper ← lower 351571←320256 

- **Evidence**  A −0.24 cm⁻¹ shift from other lines helps 52/56 IGRINS profiles and beats controls in 12/16 L spectra.
- **Counterevidence**  Narrow stellar lines disagree and the T6 sign changes with methane.
- **Limitations**  The other-line estimate is sensitive to model blends.
- **Needed observation**  Measure 351571 through two isolated branches and observe the blend in an object with constrained methane.

[companion_nights](companion_nights.csv) · [companion_stars](companion_stars.csv) · [companion_t6](companion_t6.csv) · [level_summary](level_summary.csv) · [nod_summary](nod_summary.csv)

## 27 · 1.72719 µm · provisional

**H2O blend** · order 104

Transitions, upper ← lower 395436←376868, 320356←301304, 289312←258018 

- **Evidence**  Measured transitions support 395436. Joint gains are +41.6 in A and +8.3 in B.
- **Counterevidence**  The T6 gains are near zero with opposite signs.
- **Limitations**  POKAZATEL labels are incomplete and one member relies on a virtual constraint.
- **Needed observation**  Resolve 395436 separately from the two neighboring transitions in a hot laboratory spectrum.

[pinMore_fixed](pinMore_fixed.csv)

## 28 · 1.69776 µm · hypothesis

**H2O rotational trend** · order 106

Transitions, upper ← lower 450098←419898, 407770←389362 

- **Evidence**  Two terms inferred from a rotational trend give modest local gains in A and B.
- **Counterevidence**  The 2.093473 µm partner worsens and the trend disagrees with W2024.
- **Limitations**  The weak local gain allows different allocations between the terms.
- **Needed observation**  Measure 450098 at 2.093473 µm and an independent branch from 407770.

[pinNew_fixed](pinNew_fixed.csv)

## 29 · 1.62739 µm · unresolved

**Water, FeH, methane and CO blend** · order 110

- **Evidence**  The nearest FeH line lies 1.1 km/s from the target. CO and methane also contribute to the surrounding spectrum.
- **Counterevidence**  The optimistic FeH energy envelope supplies at most 14.2% of the A deficit. The methane cell and revised CO fall short. Many controls have the opposite sign.
- **Limitations**  In 16/18 APOGEE comparisons both visit groups favor less local FeH. A CO triplet yields the same count. Atmospheric errors are degenerate.
- **Needed observation**  Measure the four unassigned FeH strengths at several temperatures and obtain resolved high-signal H spectra of both stars.

[feh_summary](feh_summary.csv) · [cellCompare](cellCompare.csv) · [co_triplet_lines](co_triplet_lines.csv) · [co_revision](co_revision.csv) · [dualPair110_scores](dualPair110_scores.csv) · [apogee_preferred](apogee_preferred.csv) · [apogee_matched](apogee_matched.csv) · [energyT13](energyT13.csv) · [directenergyT13](directenergyT13.csv)

## 30 · 1.56890 µm · supported

**H2O revised pair** · order 114

Transitions, upper ← lower 203837←221670, 192709←209772 

- **Evidence**  The 2025 two-level revision agrees with the rotational trend and improves A, B and both T6 backgrounds.
- **Counterevidence**  The revised pair leaves a residual amplitude mismatch.
- **Limitations**  Resolution limits separate intensity estimates for the two transitions.
- **Needed observation**  Observe isolated branches of both levels at the same temperature and with a measured line spread.

[pinRev_fixed](pinRev_fixed.csv)

## 31 · 1.56397 1.56383 µm · supported

**H2O spin pair** · order 115

Transitions, upper ← lower 198266←227890, 186612←215456 

- **Evidence**  Independent paths outside the band support both positions. A, B and T6 favor the pair.
- **Counterevidence**  Some in-band laboratory assignments were rejected.
- **Limitations**  The two nuclear-spin components are not separated in these spectra.
- **Needed observation**  Reobserve the rejected branches and an isolated transition of each spin species.

[pinRev_fixed](pinRev_fixed.csv)

## 32 · 1.55114 µm · supported

**H2O position** · order 116

Transitions, upper ← lower 198257←227888 

- **Evidence**  A hot-water assignment and separate paths support the frequency. Both direct gains exceed 30.
- **Counterevidence**  Approximate vibrational labels for 198257 and 198258 conflict.
- **Limitations**  The frequency is better constrained than the vibrational assignment.
- **Needed observation**  Measure branches with different lower states to distinguish 198257 from 198258.

[pinH_fixed](pinH_fixed.csv)

## 33 · 1.54166 µm · hypothesis

**H2O rotational trend** · order 116

Transitions, upper ← lower 295408←326760 

- **Evidence**  A change to 295408 improves the local fits in A and B.
- **Counterevidence**  It disagrees with W2024. Predictions at 1.759995 and 2.081572 µm weaken or fail.
- **Limitations**  The rotational trend does not uniquely determine an absolute energy.
- **Needed observation**  Measure all three branches under one frequency calibration.

[pinH_fixed](pinH_fixed.csv)

## 34 · 1.53842 µm · provisional

**H2O position** · order 117

Transitions, upper ← lower 351569←370395 

- **Evidence**  The W2024 index assignment beats an exchange of 351569 and 351570. Both components improve.
- **Counterevidence**  Other branches show weak or mixed gains.
- **Limitations**  Alternative labels remain difficult to distinguish with this blend.
- **Needed observation**  Measure an isolated transition from each candidate under the same calibration.

[pinH_fixed](pinH_fixed.csv)

## 35 · 1.52595 µm · hypothesis

**H2O rotational trend** · order 118

Transitions, upper ← lower 245991←276775 

- **Evidence**  Changing 245991 improves 1.52595 and 2.057805 µm.
- **Counterevidence**  W2024 disagrees with external paths. The 1.771051 µm gain vanishes with free local calibration.
- **Limitations**  Continuum flexibility changes the companion test.
- **Needed observation**  Record the three branches with an independent wavelength and continuum calibration.

[pinH_fixed](pinH_fixed.csv)

## 36 · 1.52085 µm · supported

**H2O position** · order 118

Transitions, upper ← lower 153353←181111 

- **Evidence**  A measured 6575.55333 cm⁻¹ line, an external path and 1.798287 µm support 153353. Both components improve.
- **Counterevidence**  The 2.02351 µm companion is less consistent in B.
- **Limitations**  That K line overlaps terrestrial CO₂. A common upper state links the bands.
- **Needed observation**  Repeat the K counterpart away from CO₂ while measuring the strong H branch.

[pinH_fixed](pinH_fixed.csv)

## 37 · 1.51877 µm · unresolved

**Order boundary with offset OH airglow** · order 119

- **Evidence**  Both filtered coadds have a positive core. Narrowing the water pair helps both visit groups for 6/8 APOGEE controls.
- **Counterevidence**  The primary core changes by only +0.0012. An OH doublet lies about 37 km/s blueward and weakens on re-extraction. C₂ is too weak under rainout.
- **Limitations**  The order boundary and different residual signs hinder transfer to this target.
- **Needed observation**  Use an overlapping central setting and simultaneous sky frames at another Earth velocity.

[table_filter](table_filter.csv) · [airglow_tests](airglow_tests.csv) · [edge_sweep](edge_sweep.csv) · [paired_edge](paired_edge.csv) · [nh_high_scores](nh_high_scores.csv) · [apogee_preferred](apogee_preferred.csv) · [apogee_matched](apogee_matched.csv) · [apogee_limits](apogee_limits.csv)

## 38 · 1.51700 1.51689 µm · provisional

**H2O position** · order 118 119

Transitions, upper ← lower 401393←419892 

- **Evidence**  The position correction improves the joint atlas comparison and both T6 backgrounds.
- **Counterevidence**  The direct B gain is −4.9 at the reference temperature and changes sign across models.
- **Limitations**  The orders overlap. State 401393 lacks complete approximate labels.
- **Needed observation**  Obtain a central setting with independent temperature constraints on B and a second laboratory branch.

[pinH_fixed](pinH_fixed.csv)

## 39 · 1.50227 µm · provisional

**H2O blend** · order 120

Transitions, upper ← lower 332907←363934, 76267←80040 

- **Evidence**  Both components improve and one in-band record supports 332907.
- **Counterevidence**  Several other in-band assignments were rejected.
- **Limitations**  Sky emission and a weaker transition limit the decomposition.
- **Needed observation**  Use simultaneous sky subtraction and independent laboratory paths for 332907 and 76267.

[pinRev_fixed](pinRev_fixed.csv)

## 40 · 1.48459 µm · supported

**H2O blend** · order 121

Transitions, upper ← lower 198288←227892, 209836←240017 

- **Evidence**  The water blend improves A, B and both T6 backgrounds. The 2.08698 µm line independently tests 198288.
- **Counterevidence**  The two H responses are nearly collinear. The K line tests only one upper state.
- **Limitations**  The aggregate response cannot establish separate line strengths.
- **Needed observation**  Resolve a separate branch of 209836 and repeat 2.08698 µm under the same calibration.

[pinH_fixed](pinH_fixed.csv)

