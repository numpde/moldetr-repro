"""Turn an exact nmr-input selection into MolDeTr's calibrated model window.

Discovery and decoding belong to nmr-input. This consumer owns the requested
region, padding and 6144-point grid; upstream inference owns seeded noise
and min-max normalization. No region or spectrometer frequency is inferred.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

if __package__:
    from .wire import PredictionRequest
else:
    from wire import PredictionRequest

if TYPE_CHECKING:
    from nmr_input.access import SourceAccess
    from nmr_input.session import InputSession


@dataclass(frozen=True)
class PreparedInput:
    request: PredictionRequest
    provenance: dict


def prepare_selection(
    session: 'InputSession', access: 'SourceAccess', *, context_ref: str,
    representation_id: str, processing: str, ppm_left: float, ppm_right: float,
    frequency_mhz: float, sampling: str, padding_before: int,
    noise_seed: int = 0, noise_frac: float = 0.005,
    threshold: float = 0.3,
) -> PreparedInput:
    """Prepare an explicit region, preserving its calibrated placement.

    ``linear`` samples a descending ROI of at most 1200 Hz at 5.12 points/Hz,
    then pads by the caller's requested leading zeros and remaining trailing
    zeros. ``as_stored`` preserves an already prepared 6144-point uniform grid,
    including its measured sampling density. Both preserve source intensities
    until upstream's existing normalization. The caller must keep coupled spin
    systems together; this function never selects the region or extrapolates it.
    """
    import math
    import numpy as np
    from moldetr.validation import INPUT_LENGTH, POINTS_PER_HZ, WINDOW_HZ, validate_spectrum
    from nmr_input.errors import InputReadError
    from nmr_input.refs import source_document

    if not math.isfinite(frequency_mhz) or frequency_mhz <= 0:
        raise ValueError(f'Cannot calibrate the MolDeTr window: frequency_mhz={frequency_mhz!r} must be finite and positive.')
    if not all(map(math.isfinite, (ppm_left, ppm_right))) or ppm_left <= ppm_right:
        raise ValueError('Cannot locate the MolDeTr region: supply finite descending ppm_left > ppm_right bounds.')
    if sampling not in {'as_stored', 'linear'}:
        raise ValueError('Select sampling=as_stored for a prepared grid or sampling=linear for resampling.')
    if type(padding_before) is not int or padding_before < 0:
        raise ValueError('padding_before must be a nonnegative integer number of points.')
    resolved = session.resolve(access, context_ref, representation_id)
    if resolved.representation.metadata.get('nucleus') != '1H':
        raise InputReadError('Cannot prepare MolDeTr input: select a dense one-dimensional proton spectrum.')
    decoded = resolved.decode(access.directory, processing=processing)
    if decoded.magnitude:
        raise InputReadError('Cannot prepare MolDeTr input from a magnitude spectrum; supply a phased real absorption spectrum.')
    ppm, values = decoded.spectrum.ppm, decoded.spectrum.intensities
    order = np.argsort(ppm, kind='stable')
    ppm, values = ppm[order], values[order]
    if not np.all(np.diff(ppm) > 0):
        raise InputReadError('Cannot resample the MolDeTr window: source ppm coordinates must be distinct.')
    if ppm_right < ppm[0] or ppm_left > ppm[-1]:
        raise InputReadError(
            f'Cannot prepare the requested {ppm_left:g} to {ppm_right:g} ppm region: '
            f'the source covers {ppm[-1]:g} to {ppm[0]:g} ppm. Select a fully covered region.'
        )
    if sampling == 'as_stored':
        if ppm_left != ppm[-1] or ppm_right != ppm[0] or padding_before:
            raise InputReadError('as_stored requires the complete prepared grid and padding_before=0; select linear to crop or pad.')
        step = (ppm_left - ppm_right) / (len(ppm) - 1)
        if not np.allclose(np.diff(ppm), step, rtol=1e-9, atol=1e-12):
            raise InputReadError('as_stored requires a uniform ppm grid; select linear to resample.')
        points_per_hz = 1 / (step * frequency_mhz)
        amplitudes = validate_spectrum(values[::-1], points_per_hz=points_per_hz)
        points, padding_after = INPUT_LENGTH, 0
        left, right = ppm_left, ppm_right
    else:
        width_hz = (ppm_left - ppm_right) * frequency_mhz
        if width_hz > WINDOW_HZ:
            raise InputReadError(f'Cannot prepare a {width_hz:g} Hz region: MolDeTr accepts at most {WINDOW_HZ:g} Hz.')
        points = round(width_hz * POINTS_PER_HZ)
        if points < 2 or padding_before + points > INPUT_LENGTH:
            raise InputReadError('The selected region and leading padding must fit 6144 points and retain at least two source samples.')
        points_per_hz = POINTS_PER_HZ
        step = 1 / (frequency_mhz * points_per_hz)
        grid = ppm_left - np.arange(points) * step
        padding_after = INPUT_LENGTH - points - padding_before
        amplitudes = np.pad(np.interp(grid, ppm, values), (padding_before, padding_after))
        left = ppm_left + padding_before * step
        right = left - (INPUT_LENGTH - 1) * step
    request = PredictionRequest(amplitudes=amplitudes.tolist(), noise_seed=noise_seed,
                                noise_frac=noise_frac, points_per_hz=points_per_hz,
                                ppm_left=left, ppm_right=right, threshold=threshold)
    provenance = {
        'representation_id': representation_id,
        'sources': [{'source': source_document(read.source), 'sha256': read.digest} for read in resolved.reads],
        'metadata': deepcopy(resolved.representation.metadata),
        'processing': processing, 'from_fid': decoded.from_fid, 'magnitude': decoded.magnitude,
        'window': {'ppm_left': ppm_left, 'ppm_right': ppm_right, 'frequency_mhz': frequency_mhz,
                   'points': points, 'points_per_hz': points_per_hz, 'sampling': sampling,
                   'padding_before': padding_before, 'padding_after': padding_after,
                   'padded_ppm_left': left, 'padded_ppm_right': right},
    }
    return PreparedInput(request, provenance)
