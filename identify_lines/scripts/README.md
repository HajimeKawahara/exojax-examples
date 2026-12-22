# Line identification scripts

Run the two plotting scripts from [`identify_lines/`](../) using the
published tables. For spectral calculations, first obtain the
[observations and line lists](../docs/methods.md#data-and-attribution)
and [prepare the workspace](../docs/methods.md#prepare-the-local-workspace).

| Task | Start here |
| --- | --- |
| Redraw the README figures | [Water](plot_water.py) · [Hydrogen sulfide](plot_h2s.py) |
| Link inputs for the original analysis | [Workspace setup](prepare_workspace.py) · [Input tables](../tables/) |
| Inspect the atlas and water levels | [Order checks](check_atlas.py) · [Water assignments](check_water.py) |
| Compare spectra | [Atmospheric model](model.py) · [Transitions sharing a level](family.py) · [IGRINS fits](rr_science.py) |
| Check the NH₃ candidate in J0559−14 | [Velocity calibration](cold_velocity.py) · [Line pair](cold_pair.py) · [Wavelength offset](cold_offset.py) |
| Review the 40 regions | [Regional assessments](reassessment.py) · [Selection effects](selection_audit.py) |
| Replay recorded trials | [Staging](stage_trial.py) · [Numerical comparisons](compare_replay.py) |

The [methods](../docs/methods.md#inspect-or-replay) give the commands for this
checkout. Archived MCEG trials retain the original filenames.
