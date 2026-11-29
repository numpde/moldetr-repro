"""Inspection, preparation and prediction contracts for MolDeTr workers.

PredictionRequest supplies amplitudes and noise settings to moldetr.inference.run,
then calibration and threshold settings to moldetr.postprocess.decode_predictions.
MultipletPrediction mirrors the dictionaries returned by that decoder. These
declarations are shared by the provider and worker without scientific imports.
"""

from dataclasses import dataclass
from typing import Literal
from typing_extensions import TypedDict
from pydantic import JsonValue
from nmr_diagnostics import DiagnosticSnapshot
from provider_core.upload_file import VerifiedUploadFile


@dataclass
class UploadSources:
    """Receipts retained by the provider until the worker finishes reading.

    The directory contains SDK-acquired files. Limits bound verified snapshot
    bytes; nmr-input independently bounds archive expansion and discovery.
    """

    job_ref: str  # repo-check: allow-identifier-type -- Opaque API Job identity checked against every SDK receipt.
    directory: str
    receipts: dict[str, VerifiedUploadFile]
    maximum_bytes: int
    maximum_total_bytes: int


@dataclass
class InspectionRequest:
    """Inspect one Upload or exact archive member within this analysis."""

    sources: UploadSources
    upload_ref: str  # repo-check: allow-identifier-type -- Opaque API Upload identity resolved through verified SDK snapshots.
    member: str | None = None


@dataclass
class InputSelection:
    """An inspected representation and explicit MolDeTr calibration choices.

    The provider establishes frequency and region evidence before submitting
    this selection; the worker checks source identity and scientific usability.
    """

    representation_id: str  # repo-check: allow-identifier-type -- nmr-input owns and verifies this opaque source-bound selection token.
    processing: Literal['as_stored', 'auto']
    ppm_left: float
    ppm_right: float
    frequency_mhz: float
    sampling: Literal['as_stored', 'linear']
    padding_before: int
    noise_seed: int = 0
    noise_frac: float = 0.005
    threshold: float = 0.3


@dataclass
class PreparationRequest:
    """Prepare a selection using fresh verified reads of its retained sources."""

    sources: UploadSources
    selection: InputSelection


@dataclass
class PredictionRequest:
    """One real, finite 6144-point spectrum sampled at 5.12 points/Hz.

    Provide both ppm endpoints to obtain calibrated ppm shifts. Without them,
    shifts are reported in points and Hz. Noise settings retain upstream's
    seeded preprocessing defaults; threshold retains its prediction CLI default.

    Upstream input, preprocessing, and decode contracts:
    https://github.com/numpde/fork-of-MolDeTr/blob/cdbbb8c667ced8eb1d7c547d4cdce93a14987af4/moldetr/validation.py#L28
    https://github.com/numpde/fork-of-MolDeTr/blob/cdbbb8c667ced8eb1d7c547d4cdce93a14987af4/moldetr/inference.py#L149
    https://github.com/numpde/fork-of-MolDeTr/blob/cdbbb8c667ced8eb1d7c547d4cdce93a14987af4/moldetr/postprocess.py#L51
    """

    amplitudes: list[float]
    noise_seed: int = 0
    noise_frac: float = 0.005
    points_per_hz: float = 5.12
    ppm_left: float | None = None
    ppm_right: float | None = None
    threshold: float = 0.3


@dataclass(frozen=True)
class PreparedInput:
    """Calibrated prediction input and the source/processing facts behind it."""

    prediction_input: PredictionRequest
    provenance: dict[str, JsonValue]


@dataclass
class PreparationResult:
    """A prepared spectrum or retained evidence for a corrected selection."""

    outcome: PreparedInput | DiagnosticSnapshot


class MultipletPrediction(TypedDict):
    """A decoded detection with upstream's field names and physical units.

    coupling_constants_hz contains only the largest inferred coupling, or is
    empty when that coupling is below the decoder's cutoff. It does not describe
    the complete coupling pattern.

    Upstream prediction dictionary:
    https://github.com/numpde/fork-of-MolDeTr/blob/cdbbb8c667ced8eb1d7c547d4cdce93a14987af4/moldetr/postprocess.py#L83
    """

    proton_count: Literal[1, 2, 3, 4, 6]
    confidence: float
    chemical_shift_in_points: float
    chemical_shift_hz: float
    chemical_shift_ppm: float | None
    linewidth_hz: float
    coupling_constants_hz: list[float]


@dataclass
class PredictionResult:
    """Decoded detections in ascending chemical_shift_in_points order."""

    predictions: list[MultipletPrediction]


@dataclass
class ModelFailure:
    """A completed model call raised; its diagnostic belongs to this batch entry."""

    diagnostic: DiagnosticSnapshot


@dataclass
class PredictionBatch:
    """Requests processed sequentially in their supplied order."""

    requests: list[PredictionRequest]


@dataclass
class PredictionBatchResult:
    """One reply per request, in the same order; model failures do not stop later entries.

    A process or transport failure can prevent the entire reply from arriving.
    That does not authorize replaying a batch whose earlier entries may have run.
    """

    replies: list[PredictionResult | ModelFailure]
