# Line identification scripts

Run the examples from [`identify_lines/`](../). The two plotting scripts
use only the published tables. The spectral calculations require the
[observations and line lists](../methods.md#data-and-attribution).

| Task | Start here |
| --- | --- |
| Redraw the README figures | [Water](plot_water.py) · [Hydrogen sulfide](plot_h2s.py) |
| Inspect the atlas and water levels | [Order checks](check_atlas.py) · [Water assignments](check_water.py) |
| Compare spectra | [Atmospheric model](model.py) · [Transitions sharing a level](family.py) · [IGRINS fits](rr_science.py) |
| Check the NH₃ candidate in J0559−14 | [Velocity calibration](cold_velocity.py) · [Line pair](cold_pair.py) · [Wavelength offset](cold_offset.py) |
| Review the 40 regions | [Regional assessments](reassessment.py) · [Selection effects](selection_audit.py) |
| Replay recorded trials | [Staging](stage_trial.py) · [Numerical comparisons](compare_replay.py) |

The [methods](../methods.md#inspect-or-replay) give the commands for this
checkout. Archived MCEG trials retain the original filenames.
