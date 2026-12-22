# Luhman 16AB · Review of the unidentified spectral features

22 December 2026 · [Japanese edition](report_ja.md) · [40 regional assessments](../mceg/evidence/regions.md) · [CSV](../mceg/evidence/reassessment.csv) · [Reproduction log](../mceg/evidence/reproducibility.csv)

## What the data support

**Nine regions support a specific contribution, eight from H₂O and one from H₂S.** The seven H₂S transitions near 1.98139 µm strengthen the tentative suggestion in §4.2.7 of [Ishikawa et al.](https://doi.org/10.1093/mnras/staf487). They address a feature already known to the authors. The water level 289313 and the NH₃ pair near 2.18466 µm remain provisional for different reasons. Neither is a new detection of the molecule in Luhman 16.

[Table 4](../tables/table4.csv) has 45 order entries at 44 distinct vacuum wavelengths. We group duplicate orders and the two lobes of the same residual into 40 regions. Each counts once. The original [row-level assessment](../mceg/evidence/identifications.csv) and the [18-region follow-up](../mceg/evidence/open_review.md) are preserved.

| Status | Initial | Final | Within the initial 18 | Final region IDs |
|---|---:|---:|---:|---|
| Supported contribution | 8 | 9 | 0 | 1, 14, 18, 20, 30, 31, 32, 36, 40 |
| Provisional | 9 | 10 | 2 | 10, 13, 15, 17, 21, 23, 27, 34, 38, 39 |
| Hypothesis | 5 | 10 | 5 | 3, 5, 7, 16, 24, 25, 26, 28, 33, 35 |
| Instrumental contribution | 0 | 2 | 2 | 12, 22 |
| Unresolved | 18 | 9 | 9 | 2, 4, 6, 8, 9, 11, 19, 29, 37 |
| Total | 40 | 40 | 18 | |

Support requires agreement between the proposed change and additional physical or observational checks. A provisional interpretation has a concrete line or level but a missing or conflicting test. A hypothesis has useful predictive structure with a substantial degeneracy or failed transfer. An instrumental diagnosis applies to the specified part of the residual. These are review categories, with no probability threshold. **None of the 18 follow-up regions attained supported molecular status.** The two provisional cases are the NH₃ blend and H₂O level 282830 at 1.75665 µm. Masking detector column 1136 addresses the core at 2.14736 µm in A. A standard-star response accounts for part of A's order discrepancy at 1.78081 µm.

## Three results and their limits

### 21 · H₂O level 289313 · provisional

The negative lobe at 1.78667 µm and the positive lobe at 1.78683 µm follow from a single blueward shift. Adding **0.324445 cm⁻¹** to the POKAZATEL upper energy propagates to a distinct K transition. We used energy differences of the retained states, as proposed in the [supplied note](../notes/w2024_289313.md). Neither target's POKAZATEL record has an optional frequency column. The UCLH2O296 comparison (`ucl.csv`) has a separate reference-frequency issue.

| Transition, upper ← lower | Original cm⁻¹ | Upper corrected cm⁻¹ | Gain A | Gain B |
|---|---:|---:|---:|---:|
| 289313 ← 258019 · H | 5596.594182 | 5596.918627 | 254.62 | 87.64 |
| 289313 ← 307738 · K, 2.05458 µm | 4867.173910 | 4867.498355 | 37.81 | 20.06 |

These are [fixed gains on the calibrated published baseline](../mceg/evidence/handoff.csv) with nuisance errors included. The H scan (`crossH_scans.csv`) peaks at +0.32 and +0.34 cm⁻¹. The K scan (`falsify_scans.csv`) peaks lower at +0.20 and +0.24. Only six K pixels per component survive the 85% transmission cut, below the eight-pixel scoring minimum. The K gains above use the broader mask. In [W2024](https://doi.org/10.17605/OSF.IO/4E237) the only accepted link is a calculated ortho–para splitting. A direct laboratory branch into 289313 and cleaner K data would discriminate among nearby energies. H and K profiles (`spin.pdf`)

### 18 · H₂S in the 1.98139 µm blend · supported contribution

Seven AYT2 transitions (`sulfide_links.csv`) from (000) to (101) cluster around 5046.869, 5046.897, 5047.143 and 5047.280 cm⁻¹. Removing these seven from the 48-layer model worsens the median fit on **20/20 IGRINS dates** at transmission ≥0.85. The [season transfer](../mceg/evidence/sulfur_transfer.csv) chooses the abundance using other windows in other years. Its projected gains stay positive in both reductions for both mean and median training rules. With compensating water changes (`sulfide_common.pdf`), the simultaneous A/B ratio (`paired_science.csv`) favors retention on 17/20 dates within ±50 km/s and 18/20 within ±85 km/s.

The earlier 25 ppm direct fit was nearly neutral. Depending on the reduction and rule, the transferred grid choices span 25–60 ppm. The test supports a contribution to a water blend. It cannot supply an abundance interval or separate all seven members. The H₂/He pressure broadening prescription and the temperature profile remain material uncertainties.

### 10 · NH₃ near 2.18466 µm · provisional

The laboratory data (`lab_lines.csv`) give 4577.70927 and 4577.74524 cm⁻¹ for 1373115 ← 1283034 and 1947768 ← 1849838. Revised CoYuTe values agree to 0.000012 cm⁻¹. The 1300 K spectra (`nh_hot_pair.csv`) favor the revised pair on both days. At those positions the lines lie about 22 and 24 km/s blueward of the nominal residual. Moving absorption away from the core can produce a positive residual there.

All eight CRIRES+ traces prefer the revised location to both the earlier one and removal, conditional on finite shape errors. They represent four simultaneous A/B exposures on **one night**. With response estimates from other standards and finite calibration errors, both overlapping IGRINS orders prefer the update on 14/17 dates. Freeing the calibration terms reduces this to 8/17. The individual line responses (`nh_shape.csv`) have cosines 0.948–0.968. The profile scan (`ammonia_peak.pdf`) permits a range of displacements and calibration choices (`ammonia_blaze.pdf`) matter. Only 5/18 comparison L dwarfs favor the pair in both orders in the earlier HITEMP test.

**Independent check in J0559−14 · inconclusive.** The public [ESO CRIRES+](https://doi.eso.org/10.18727/archive/96) observation of 2MASS J05591914−1404488 on 2 February 2023 is one 16-exposure coadd. On 2,776 off-site pixels without NH₃ in the registration model the [two detector segments](../mceg/evidence/cold_register.csv) favor −18.11 and −17.76 km/s and a projected rotation of 20 km/s. Both choose 3 ppm NH₃ in a [30-model grid](../mceg/evidence/coldJoin.csv). This is a model choice at fixed thermal structure. The initial terrestrial offset hit its bound. [Refitting a wider range](../mceg/evidence/cold_offset.csv) gives −4.32 and −4.59 km/s from the respective controls.

| Minimum transmission | Pixels within ±50 km/s | Within ±6 km/s | Revised over earlier | Projected response power |
|---:|---:|---:|---:|---:|
| 0.65 | 75 | 2 | +1.167 | 0.338 |
| 0.85 | 45 | 0 | −0.151 | 0.064 |
| 0.95 | 32 | 0 | −0.036 | 0.057 |

The table negates the stored `old` alternative's gain at nuisance scale 1. The direction reverses with masking. J0559−14 contributes **no independent confirmation**. A better observation would place the blue wing and core away from terrestrial absorption at another Earth velocity.

## Multiple comparisons and selection bias

**The 1,997 MCEG trials count work records.** One entry can screen thousands of alternatives, repeat an existing computation, prepare data or end before any comparison. The parent article already selected conspicuous residuals. The same spectra informed window grouping, carrier choice, line shifts, atmosphere grids, extraction, standards, continuum flexibility and transmission cuts. The [screen](../mceg/evidence/expanded_matrix.csv) spans 107 molecular and 31 atomic categories. Of those, 69 and 29 have in-band entries. The 165 active line tables give 21,780 component comparisons over 22 windows, two components and three temperatures. The four overlapping windows add no independent regions. A missing list or a weak response at a chosen abundance cannot exclude all carriers.

The reported gain is the earlier fit loss minus the alternative loss in the stated direction. For a fixed response of amplitude a, OrthRAMP gives the projected improvement 2ah − a²q, where h is the response score and q is its squared norm after whitening and projection. Selection, nuisance priors and model error affect its distribution. A large gain alone has no assigned discovery probability. A/B share exposures and line errors. Overlapping orders, re-extractions, coadds and their constituent visits reuse the same observations. A prediction in a separate band tests transfer but can share the same energy error.

### Sensitivity to the unit of replication

We retrospectively chose four contrasts at transmission ≥0.85. We first took the [median on each date](../mceg/evidence/contrast_dates.csv) and then the [median by year](../mceg/evidence/contrast_seasons.csv). The two NH₃ orders are shown separately. There are 20 eligible dates for H₂O and H₂S and 17 for NH₃.

| Contrast | Positive dates | Median gain | Date sign tail | Date maximum over four | Season maximum over four |
|---|---:|---:|---:|---:|---:|
| H₂O upper shift in H | 20/20 | 4.840 | 1/1,048,576 | 1/1,048,576 | 1/8 |
| Retain seven H₂S lines | 20/20 | 4.914 | 1/1,048,576 | 1/1,048,576 | 1/8 |
| NH₃ order 81 | 14/17 | 0.309 | 6,672/1,048,576 | 15,065/1,048,576 | 1/8 |
| NH₃ order 82 | 16/17 | 1.660 | 144/1,048,576 | 288/1,048,576 | 1/8 |

[Exact enumeration](../mceg/evidence/sign_sensitivity.csv) flips one common sign across the four contrasts in each block. The statistic is the sum of signs divided by the square root of the number available. Missing values carry no weight. The maximum column compares each observed value to the maximum over four in each pattern. H₂O and H₂S have identical date signs. All four [season medians](../mceg/evidence/contrast_seasons.csv) are positive in 2018, 2020 and 2021. Only eight season patterns exist.

**These are hypothetical tails for a sensitivity test.** They require independent blocks and joint sign symmetry under a null, assumptions that spectral model errors and prior selection can violate. The maximum covers four post-selected contrasts only. A small date tail cannot be quoted as corrected evidence for discovery. [Translated controls](../mceg/evidence/pinOther_null.csv) yield zero exceedances among 372 H and 609 K placements of the fixed water comparison, but only 14 and 15 windows are disjoint. The weaker-component NH₃ gain has zero exceedances in [142 matched placements](../mceg/evidence/pairNull_paired.csv). Neighboring offsets overlap and these tests omit the selection of carriers and masks. Zero exceedances do not imply zero false alarms. See [Winkler et al. on exchangeability](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/) and [Berk et al. on inference after selection](https://arxiv.org/abs/1306.1059).

For publication, call this an exploratory analysis. No study-wide false discovery rate, family-wise error or significance in σ is established. Dividing 0.05 by the trial count would use the wrong family. For a prospective study, fix a primary claim, window, sign, guard, atmosphere range, mask, calibration and missing-core rule per region before obtaining independent observations. Use independent laboratory branches or blind spectra at favorable velocities. If exactly one valid test is specified in each of 40 regions, a Bonferroni family-wise threshold at 5% would be 0.00125. Extra competitors within a region require their own pre-specified aggregation or adjustment. A simulation-based alternative would repeat the full selection and refitting on null spectra preserving common terrestrial, instrumental and stellar errors, and compare the maximum over all candidates. Such a calibration was not performed here.

## Numerical reproduction and MCEG audit

The [reproduction table](../mceg/evidence/reproducibility.csv) links each parent to its replay. **All 33 products of 20 selected trials agree numerically.** Thirty-two have the same SHA-256. A set iteration changed the column order of `groups90_column.csv`. All 34 named columns in both rows agree exactly. The A and B H₂S arrays are byte-identical. [The supplementary replay](../notes/replay_289313.py) checks 16 H and six K rows on both baselines with absolute tolerances of 10⁻⁴ in gain and 10⁻⁸ cm⁻¹ in frequency. The supplied CSV itself is excluded from the reproduced products. The replays restore archived source and use shared inputs on the same CPU stack. They test local numerical reproducibility.

| Execution and capture | Count | MCEG verification |
|---|---:|---|
| Completed, complete | 1,873 | PASS |
| Failed, complete | 3 | PASS for the record only |
| Failed, partial | 119 | FAIL |
| Interrupted, partial | 2 | FAIL |

The [trial audit](../audit/trials.csv) has 1,997 closed, zero open and zero invalid records. There are no mismatches among the recorded files or parent links. All 1,005 trials directly cited by the [contract](../mceg/contracts/ishikawa.yaml) completed. The [57 scoped decisions](../audit/decisions.csv) pass 285 checks. The [overall check](../audit/contract.txt) reports 61 PASS, zero FAIL and one UNKNOWN for `evidence_reuse`. This is MCEG's general warning that support is scoped. Of 144 individual assessments, 69 are supported, 54 contradicted and 21 unknown. These count tests, distinct from the 40 regional judgments.

Superseded checks remain visible. The J0559−14 analysis corrected an initial ppm conversion, moved a model join outside the test window and fixed a column-name collision. The IGRINS NH₃ replays whiten residuals after the water width update. The earlier APOGEE temperature-selection summary counted multiple choices. Use the corrected visit table (`apogee_preferred.csv`) and paired comparison (`apogee_matched.csv`). A preliminary H₂S comparison rejected reordered columns before the named-field check. A repeated launch name overwrote the temporary `work/wings.log`. The original trial and registered outputs passed verification.

## Provenance and local storage

The [requested Zenodo record](https://zenodo.org/records/15001025) returned HTTP 403 from this network. We used the authors' [Harvard Dataverse v1.0](https://doi.org/10.7910/DVN/TKY3KC) and checked the MD5 values for 92 coadds and two fit tables. Byte identity with Zenodo is unverified. See [data and credits](methods.md#data-and-attribution) for the independent archives, laboratory references, acknowledgements and RRISA pre-submission requirements.

[ExoJAX and OrthRAMP](methods.md#tests-outside-the-water-list) supplied the physical and projection calculations. [MCEG 0.2.3](methods.md#inspect-or-replay) recorded the final trials. The [storage audit](../audit/storage.json) found 45,512 staged data inputs sharing inodes and zero separate staged copies. The size limit applied to 944 trials, first 1 MiB and then 256 KiB. Referenced data absent from the object store amount to 2,941,454,995 unique bytes. Repeated references do not multiply physical savings. Keep the original data, referenced outputs, work directories and older archived objects. Hard links share writes and provide no independent backup. The [local additions](new_features.md) and [audit script](../scripts/audit_study.py) document the checks.
