Analyse one region per Job from an uploaded, dense, phased, real absorption 1H spectrum. Specify higher and lower ppm bounds and leading padding (for example zero) in the Job instructions. Supply the spectrometer frequency or use evidenced source metadata. Keep coupled spin systems together.

The region must lie within the source and be at most 1,200 Hz wide: 1200 / frequency_MHz ppm, or 2.4 ppm at 500 MHz. The provider resamples and zero-pads this region to 6,144 points. An already prepared, calibrated MolDeTr grid may instead be used unchanged with no leading padding.

Example for a 500 MHz source: "Infer multiplets from 8.0 to 6.0 ppm of the processed 1H absorption spectrum; use the source metadata's frequency, linear resampling and zero leading padding."

A wider spectrum is not automatically split into regions. Submit a separate Job for each region; results are not combined across regions.
