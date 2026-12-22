# Identifying spectral lines in Luhman 16AB

We use ExoJAX to investigate the unidentified features in the IGRINS
spectra of two brown dwarfs reported by [Ishikawa et al. (2025), §4.3](https://doi.org/10.1093/mnras/staf487).
A misplaced absorption line can leave both a peak and a trough when we
subtract the model. Grouping these pairs and overlapping spectral orders
reduces the 45 entries in [Table 4](table4.csv) to **40 regions** at
44 distinct wavelengths.

## Results

| Final assessment | All regions | Of the 18 initially unresolved | Interpretation |
| --- | ---: | ---: | --- |
| Supported contribution | 9 | 0 | Eight H₂O features and one H₂S contribution to a blend |
| Provisional | 10 | 2 | A specific line or level still needs a decisive test |
| Hypothesis | 10 | 5 | Several explanations fit, or a prediction fails elsewhere |
| Instrumental contribution | 2 | 2 | A detector column or standard-star calibration explains part of the signal |
| Unresolved | 9 | 9 | No convincing explanation |
| **Total** | **40** | **18** | |

[All 40 assessments](mceg/evidence/reassessment.csv) · [English report](report_en.md) ·
[Japanese report](report_ja.md) · [Illustrated summary in Japanese (PDF)](summary_ja.pdf)

## What the spectra tell us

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

**H₂S contributes at 1.98139 µm.** With transmission ≥85%, removing seven H₂S
lines worsened the median fit on [all 20 dates](mceg/evidence/contrast_dates.csv).
This strengthens the tentative assignment in §4.2.7. Blending with water
limits the abundance estimate.

**Two examples of provisional assignments.** The [W2024 shift for H₂O level 289313](mceg/evidence/handoff.csv)
improves both H and K bands, but only six K-band pixels per component
survive the 85% cut. The NH₃ pair at 2.18466 µm is sensitive to calibration.
[The J0559−14 test](mceg/evidence/cold_offset.csv) retained no core pixels at that cut.

## Inspect or replay

ExoJAX models the spectra. [OrthRAMP](methods.md#tests-outside-the-water-list)
helps separate line changes from continuum and velocity shifts.
[MCEG](mceg/contracts/ishikawa.yaml) links decisions to trial records.
We chose tests as the search progressed, so the 1,997 trials cannot
establish a study-wide false-positive rate.

[Methods, data sources and checks](methods.md) explain how to redraw the
figure and verify three decisions using the 1,282 trial records included here.
