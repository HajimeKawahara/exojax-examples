# Identifying spectral lines in Luhman 16AB

We use ExoJAX to investigate the unidentified features in the IGRINS
spectra of two brown dwarfs reported by [Ishikawa et al. (2025), §4.3](https://doi.org/10.1093/mnras/staf487).
A misplaced absorption line can leave both a peak and a trough when we
subtract the model. Grouping these pairs and overlapping spectral orders
turns the 45 entries at 44 wavelengths in [Table 4](tables/table4.csv) into
**40 regions**.

[Water figure](#water-line-positions) · [H₂S figure](#hydrogen-sulfide) ·
[English report](docs/report_en.md) · [Japanese report](docs/report_ja.md) ·
[Illustrated summary in Japanese (PDF)](docs/summary_ja.pdf)

## Results

Select a region number for the evidence, limitations and observations
needed to test it. Wavelengths are vacuum rest wavelengths. Two wavelengths
in one row count as one region.

A **provisional** assignment points to a specific line or level that needs
further confirmation. A **hypothesis** is harder to distinguish from competing
explanations. Unresolved rows show which candidates we tested.

| Region | Wavelength (µm) | Candidate or effect tested | Assessment |
| ---: | --- | --- | --- |
| [01](mceg/evidence/regions.md#1--244152-µm--supported) | 2.44152 | H₂O line position | ![Supported](figures/supported.svg) |
| [02](mceg/evidence/regions.md#2--234465-µm--unresolved) | 2.34465 | Blend of H₂O and CO isotopologues | Unresolved |
| [03](mceg/evidence/regions.md#3--234201-µm--hypothesis) | 2.34201 | Excess H₂O absorption in the model | Hypothesis |
| [04](mceg/evidence/regions.md#4--232392-µm--unresolved) | 2.32392 | Blend of CO 3–1 R(42) and H₂O | Unresolved |
| [05](mceg/evidence/regions.md#5--232248-µm--hypothesis) | 2.32248 | H₂O line near CO 3–1 R(50) | Hypothesis |
| [06](mceg/evidence/regions.md#6--229393-µm--unresolved) | 2.29393 | Red side of the CO 2–0 bandhead | Unresolved |
| [07](mceg/evidence/regions.md#7--229338-µm--hypothesis) | 2.29338 | CO 2–0 line mixing | Hypothesis |
| [08](mceg/evidence/regions.md#8--225475-µm--unresolved) | 2.25475 | Missing samples in B and a residual in A | Unresolved |
| [09](mceg/evidence/regions.md#9--224378-µm--unresolved) | 2.24378 | Residuals of opposite sign in A and B | Unresolved |
| [10](mceg/evidence/regions.md#10--218466-µm--provisional) | 2.18466 | Positions of two NH₃ lines | Provisional |
| [11](mceg/evidence/regions.md#11--216681-µm--unresolved) | 2.16681 | Correction for hydrogen Brackett γ | Unresolved |
| [12](mceg/evidence/regions.md#12--214736-µm--instrumental) | 2.14736 | Detector defect in A | Instrumental |
| [13](mceg/evidence/regions.md#13--209493-µm--provisional) | 2.09493 | H₂O line position | Provisional |
| [14](mceg/evidence/regions.md#14--208698-µm--supported) | 2.08698 | H₂O level 198288 | ![Supported](figures/supported.svg) |
| [15](mceg/evidence/regions.md#15--208420-µm--provisional) | 2.08420 | Blend of two H₂O lines | Provisional |
| [16](mceg/evidence/regions.md#16--207405-µm--hypothesis) | 2.07405 | Telluric CO₂ and a blend of H₂O and H₂S | Hypothesis |
| [17](mceg/evidence/regions.md#17--202351-µm--provisional) | 2.02351 | H₂O blend with possible telluric CO₂ | Provisional |
| [18](mceg/evidence/regions.md#18--198139-µm--supported) | 1.98139 | H₂S absorption blended with H₂O | ![Supported](figures/supported.svg) |
| [19](mceg/evidence/regions.md#19--194519-µm--unresolved) | 1.94519 | Hydrogen Brackett δ and telluric absorption | Unresolved |
| [20](mceg/evidence/regions.md#20--179740-µm--supported) | 1.79740 | Blend of three H₂O lines | ![Supported](figures/supported.svg) |
| [21](mceg/evidence/regions.md#21--178683-178667-µm--provisional) | 1.78683, 1.78667 | H₂O level 289313 | Provisional |
| [22](mceg/evidence/regions.md#22--178081-µm--instrumental) | 1.78081 | Calibration difference between orders in A | Instrumental |
| [23](mceg/evidence/regions.md#23--175665-µm--provisional) | 1.75665 | H₂O level 282830 | Provisional |
| [24](mceg/evidence/regions.md#24--175064-µm--hypothesis) | 1.75064 | Coupled shifts of two H₂O levels | Hypothesis |
| [25](mceg/evidence/regions.md#25--174238-174223-µm--hypothesis) | 1.74238, 1.74223 | Coupled shifts of two H₂O levels | Hypothesis |
| [26](mceg/evidence/regions.md#26--173535-µm--hypothesis) | 1.73535 | H₂O level 351571 | Hypothesis |
| [27](mceg/evidence/regions.md#27--172719-µm--provisional) | 1.72719 | Blend of three H₂O lines | Provisional |
| [28](mceg/evidence/regions.md#28--169776-µm--hypothesis) | 1.69776 | Trend along an H₂O rotational sequence | Hypothesis |
| [29](mceg/evidence/regions.md#29--162739-µm--unresolved) | 1.62739 | Blend of H₂O, FeH, CH₄ and CO | Unresolved |
| [30](mceg/evidence/regions.md#30--156890-µm--supported) | 1.56890 | Revised energies of two H₂O levels | ![Supported](figures/supported.svg) |
| [31](mceg/evidence/regions.md#31--156397-156383-µm--supported) | 1.56397, 1.56383 | Ortho–para pair of H₂O lines | ![Supported](figures/supported.svg) |
| [32](mceg/evidence/regions.md#32--155114-µm--supported) | 1.55114 | H₂O line position | ![Supported](figures/supported.svg) |
| [33](mceg/evidence/regions.md#33--154166-µm--hypothesis) | 1.54166 | Trend along an H₂O rotational sequence | Hypothesis |
| [34](mceg/evidence/regions.md#34--153842-µm--provisional) | 1.53842 | H₂O line position | Provisional |
| [35](mceg/evidence/regions.md#35--152595-µm--hypothesis) | 1.52595 | Trend along an H₂O rotational sequence | Hypothesis |
| [36](mceg/evidence/regions.md#36--152085-µm--supported) | 1.52085 | H₂O level 153353 | ![Supported](figures/supported.svg) |
| [37](mceg/evidence/regions.md#37--151877-µm--unresolved) | 1.51877 | Order edge and OH airglow | Unresolved |
| [38](mceg/evidence/regions.md#38--151700-151689-µm--provisional) | 1.51700, 1.51689 | H₂O line position | Provisional |
| [39](mceg/evidence/regions.md#39--150227-µm--provisional) | 1.50227 | Blend of two H₂O lines | Provisional |
| [40](mceg/evidence/regions.md#40--148459-µm--supported) | 1.48459 | Blend of two H₂O lines | ![Supported](figures/supported.svg) |

Eight regions support an H₂O contribution and one supports H₂S. These
contributions may explain only part of a blend. The [full results (CSV)](mceg/evidence/reassessment.csv)
also record the initial assessments and the follow-up of 18 open regions.

## What the spectra tell us

### Water line positions

**Both brown dwarfs support specific [W2024](https://doi.org/10.17605/OSF.IO/4E237)
corrections to water line positions.** Raising the energy of upper level
153353 by 0.176135 cm⁻¹ [improves the fit to two lines](mceg/evidence/pinH_fixed.csv).
The first is at 1.52085 µm. The second, at 1.798287 µm, lies outside Table 4.
At 1.56890 µm, [both spectra favor](mceg/evidence/pinRev_fixed.csv) a
[2025 revision](https://doi.org/10.1016/j.jqsrt.2025.109513) over W2024.

![Observed and predicted residuals for two water lines sharing upper level 153353 in Luhman 16A and B](figures/water.svg)

Dots show observed flux minus the original calibrated model. The curves
show the predicted change with W2024 energies. Open circles mark atmospheric
transmission below 85%.

### Hydrogen sulfide

**H₂S contributes at 1.98139 µm.** Removing seven H₂S lines while keeping
the water absorption makes the predicted spectrum too bright near the
center of the blend. Keeping the seven lines improves the median fit on
[all 20 observing dates](mceg/evidence/contrast_dates.csv).

![The seven H₂S lines bring the model closer to the combined spectrum of A and B. All 20 daily gains are positive.](figures/h2s.svg)

The shaded band shows how much absorption the seven lines add in one
exposure. Each bar shows the median improvement for one date using pixels
with at least 85% atmospheric transmission. This supports the tentative
assignment in §4.2.7. Blending with water limits the abundance estimate.

### Provisional assignments

The [W2024 shift for H₂O level 289313](mceg/evidence/handoff.csv)
improves both H and K bands, but only six K-band pixels per component
survive the 85% cut. The NH₃ pair at 2.18466 µm is sensitive to calibration.
[The J0559−14 test](mceg/evidence/cold_offset.csv) retained no core pixels at that cut.

## Inspect or replay

ExoJAX models the spectra. [OrthRAMP](docs/methods.md#tests-outside-the-water-list)
helps separate line changes from continuum and velocity shifts.
[MCEG](mceg/contracts/ishikawa.yaml) links decisions to trial records.
We chose tests as the search progressed, so the 1,997 trials cannot
establish a study-wide false-positive rate.

See the [analysis scripts](scripts/) and [data sources](docs/methods.md#data-and-attribution).
The [reproduction guide](docs/methods.md#inspect-or-replay) explains how to redraw
both figures and verify three decisions using the 1,282 trial records included here.
