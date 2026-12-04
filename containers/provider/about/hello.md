Analyse one region from an uploaded, dense, phased, real-absorption 1H spectrum. The Job must give either a center shift or explicit higher/lower ppm bounds. For explicit bounds, include the interval in the Job text. Provide the spectrometer frequency or use evidenced source metadata. Keep coupled spin systems together.

Explicit intervals must be fully covered by the source and no wider than 1,200 Hz (1200 / frequency_MHz ppm). The provider resamples and zero-pads to 6,144 points. A center request uses a centered 6,144-point grid at 5.12 points/Hz; the center must be covered, and only grid points outside source coverage are zero-filled. A complete prepared, calibrated grid may be used unchanged.

At 500 MHz: “Infer multiplets around 7.25 ppm; use the source metadata frequency.” Or: “Infer multiplets from 8.0 to 6.0 ppm; use source frequency, linear resampling and zero leading padding.”

Submit a separate Job for each region; regions are not combined.
