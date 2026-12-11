Analyse one region from an uploaded, dense, phased, real-absorption ¹H spectrum.
The Job must give either a center shift or explicit higher/lower ppm bounds.
For explicit bounds, include the interval in the Job text.
Provide the spectrometer frequency or use evidenced source metadata.
Keep coupled spin systems together.

MolDeTr reports at most one coupling constant per multiplet,
the largest inferred coupling.
It does not reconstruct the full coupling pattern or assign multiplicity labels.

Resampled intervals must be fully covered by the source and no wider than 1,200 Hz
(1200 / frequency_MHz ppm). The provider resamples and zero-pads to 6,144 points.
A center request uses a centered 6,144-point grid at 5.12 points/Hz.
The center must be covered, and only points outside source coverage are zero-filled.
A uniform 6,144-point grid with exact ppm bounds may be used unchanged.

Example: “Infer multiplets around 7.25 ppm using source frequency.”

Submit one Job per region. Regions are not combined.
