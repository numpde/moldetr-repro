"""Turn an exact nmr-input selection into MolDeTr's calibrated model window.

Discovery and decoding belong to nmr-input. This consumer owns the requested
region, padding and 6144-point grid; upstream inference owns seeded noise
and min-max normalization. No region or spectrometer frequency is inferred.
"""

from typing import TYPE_CHECKING

if __package__:
    from .wire import InputSelection, PreparedInput, PredictionRequest
else:
    from wire import InputSelection, PreparedInput, PredictionRequest

if TYPE_CHECKING:
    from nmr_input.access import SourceAccess
    from nmr_input.session import InputSession


def prepare_selection(
    session: 'InputSession',
    access: 'SourceAccess',
    *,
    context_ref: str,
    selection: InputSelection,
) -> PreparedInput:
    """Prepare an explicit region, preserving its calibrated placement.

    ``linear`` samples a descending ROI of at most 1200 Hz at 5.12 points/Hz,
    then pads by the caller's requested leading zeros and remaining trailing
    zeros. ``as_stored`` preserves an already prepared 6144-point uniform grid,
    including its measured sampling density. Both preserve source intensities
    until upstream's existing normalization. The caller must keep coupled spin
    systems together; this function never selects the region or extrapolates it.
    """
    import numpy as np
    from moldetr.validation import INPUT_LENGTH, POINTS_PER_HZ, WINDOW_HZ, validate_spectrum
    from nmr_input.errors import InputArgumentsError, InputReadError
    from nmr_input.refs import source_document

    # The SDK selection codec owns types, finite numbers and Literal choices.
    frequency_mhz = selection.frequency_mhz

    (ppm_left, ppm_right) = (selection.ppm_left, selection.ppm_right)
    padding_before = selection.padding_before
    sampling = selection.sampling
    processing = selection.processing
    representation_id = selection.representation_id

    if not (0 < frequency_mhz):
        raise InputArgumentsError(t'Cannot calibrate the MolDeTr window: {frequency_mhz=} must be positive.')

    if not (ppm_right < ppm_left):
        raise InputArgumentsError(t'Cannot locate the MolDeTr region: {ppm_left=} must lie above {ppm_right=}.')

    if not (0 <= padding_before):
        raise InputArgumentsError(t'Cannot pad the MolDeTr window: {padding_before=} must be nonnegative.')

    resolved = session.resolve(access, context_ref, representation_id)
    nucleus = resolved.representation.metadata.get('nucleus')

    if not (nucleus == '1H'):
        raise InputReadError(t'Cannot prepare MolDeTr input with {nucleus=}: select a dense one-dimensional proton spectrum.')

    decoded = resolved.decode(access.directory, processing=processing)

    if not (not decoded.magnitude):
        raise InputReadError(t'Cannot prepare MolDeTr input with {decoded.magnitude=}; supply a phased real absorption spectrum.')

    (ppm, intensities) = (decoded.spectrum.ppm, decoded.spectrum.intensities)
    order = np.argsort(ppm, kind='stable')
    (ppm, intensities) = (ppm[order], intensities[order])

    if not np.all(np.diff(ppm) > 0):
        raise InputReadError(t'Cannot resample {len(ppm)=} source coordinates: source ppm coordinates must be distinct.')

    if not ((ppm[0] <= ppm_right) and (ppm_left <= ppm[-1])):
        source_ppm_left = float(ppm[-1])
        source_ppm_right = float(ppm[0])
        raise InputReadError(
            t'Cannot prepare the requested region: {ppm_left=}, {ppm_right=}; '
            t'the source covers {source_ppm_left=} to {source_ppm_right=}. Select a fully covered region.'
        )

    if sampling == 'as_stored':
        if not ((ppm_left == ppm[-1]) and (ppm_right == ppm[0]) and (padding_before == 0)):
            raise InputReadError(t'as_stored requires the complete prepared grid and no leading padding: {ppm_left=}, {ppm_right=}, {padding_before=}. Select linear to crop or pad.')

        step = (ppm_left - ppm_right) / (len(ppm) - 1)

        if not np.allclose(np.diff(ppm), step, rtol=1e-9, atol=1e-12):
            raise InputReadError(t'as_stored requires a uniform ppm grid: {step=}, {len(ppm)=}. Select linear to resample.')

        points_per_hz = 1 / (step * frequency_mhz)

        try:
            amplitudes = validate_spectrum(intensities[::-1], points_per_hz=points_per_hz)
        except ValueError as error:
            raise InputReadError(t'Cannot use this grid unchanged: {len(intensities)=}; MolDeTr requires {INPUT_LENGTH=} finite points. Select linear to resample.') from error

        (points, padding_after) = (INPUT_LENGTH, 0)
        (left, right) = (ppm_left, ppm_right)
    else:
        width_hz = (ppm_left - ppm_right) * frequency_mhz

        if not (width_hz <= WINDOW_HZ):
            raise InputReadError(t'Cannot prepare the requested region: {width_hz=} exceeds {WINDOW_HZ=}.')

        points = round(width_hz * POINTS_PER_HZ)

        if not ((2 <= points) and ((padding_before + points) <= INPUT_LENGTH)):
            raise InputReadError(t'The selected region and leading padding must fit the model grid: {points=}, {padding_before=}, {INPUT_LENGTH=}. Retain at least two resampled points.')

        points_per_hz = POINTS_PER_HZ
        step = 1 / (frequency_mhz * points_per_hz)
        grid = ppm_left - np.arange(points) * step
        padding_after = INPUT_LENGTH - points - padding_before
        amplitudes = np.pad(np.interp(grid, ppm, intensities), (padding_before, padding_after))
        left = ppm_left + padding_before * step
        right = left - (INPUT_LENGTH - 1) * step

    prediction_input = PredictionRequest(
        amplitudes=amplitudes.tolist(),
        noise_seed=selection.noise_seed,
        noise_frac=selection.noise_frac,
        points_per_hz=points_per_hz,
        ppm_left=left,
        ppm_right=right,
        threshold=selection.threshold
    )

    provenance = {
        'representation_id': representation_id,
        'sources': [{'source': source_document(read.source), 'sha256': read.digest} for read in resolved.reads],
        'metadata': resolved.representation.metadata,
        'processing': processing,
        'from_fid': decoded.from_fid,
        'magnitude': decoded.magnitude,
        'window': {
            'ppm_left': ppm_left,
            'ppm_right': ppm_right,
            'frequency_mhz': frequency_mhz,
            'points': points,
            'points_per_hz': points_per_hz,
            'sampling': sampling,
            'padding_before': padding_before,
            'padding_after': padding_after,
            'padded_ppm_left': left,
            'padded_ppm_right': right
        },
    }

    return PreparedInput(prediction_input, provenance)
