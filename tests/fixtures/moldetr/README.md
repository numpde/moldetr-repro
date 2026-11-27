# Fixtures from MolDeTr

## S10 experimental spectrum

[`roi_S10_example.npz`](roi_S10_example.npz) is a preprocessed experimental proton NMR region of
Guajazulene in C6D6, measured at 500.13 MHz, with three annotated spin systems.
It supplies the input preparation tests and the real CPU worker qualification.
The tests read `spectrum_padded` and `ppm_axis_padded` with object deserialization
disabled. The archive also retains upstream's `ground_truth` and `metadata`.

### Attribution and license

Nicolas Simon Schmid, University of Zurich, **MolDeTr: simulated and experimental
1H NMR spectra and trained model**, dataset v1.0.0,
[DOI 10.5281/zenodo.21217102](https://doi.org/10.5281/zenodo.21217102).
The spectra and annotations are licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
This data license is stated in the
[deposit README](https://zenodo.org/records/21217102/files/README_DEPOSIT.md?download=1).
The accompanying article is
[DOI 10.1021/acs.analchem.5c03465](https://doi.org/10.1021/acs.analchem.5c03465).

### Source and retained bytes

Copied without modification from
[`examples/roi_S10_example.npz`](https://github.com/numpde/fork-of-MolDeTr/blob/cdbbb8c667ced8eb1d7c547d4cdce93a14987af4/examples/roi_S10_example.npz)
at upstream commit `cdbbb8c667ced8eb1d7c547d4cdce93a14987af4`.
The file has been unchanged since its introduction in public release commit
`baf1e029c44b5121742875d4b443300e3ac12bd6`.

## File inventory

| File | Original path at the pinned upstream revision | SHA-256 |
| --- | --- | --- |
| [roi_S10_example.npz](roi_S10_example.npz) | `examples/roi_S10_example.npz` | `f7968835d392ec2275aa111ad4e580237c75c35321ec36ba43bf30e555df28e7` |

## Relationship to the dataset

The deposit's `experimental_rois.zip` contains `experimental_rois/roi_S10.npz`.
Its SHA-256, recorded in the
[deposit manifest](https://zenodo.org/records/21217102/files/MANIFEST.json?download=1),
is `03820d5be560f9fa277b86dfbe2108cff262c5476c81076a2c4152a2aeb48ac8`.
The deposited ROI contains additional fields and complex amplitudes; this
bundled example contains real amplitudes. Comparison with the checksum-verified
deposit confirmed that the example's amplitudes exactly equal the deposited
spectrum's real part, its ppm axis is identical, and its ground-truth array has
identical stored bytes. The complete NPZ files are different.

The qualification's expected predictions remain in the pinned upstream
`docs/figure_predictions.json`. They are checkpoint regression results, rather
than independent experimental ground truth. S10 was selected because it was
already an upstream fixture with recorded predictions; it is one reproducibility
case, not a representative accuracy benchmark.
