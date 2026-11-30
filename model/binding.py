"""Inspect retained Uploads, prepare selections and run MolDeTr prediction batches.

The provider imports this declaration without the scientific stack. Model
imports and execution happen in the worker. The SDK owns scientific process
startup, per-analysis sessions, call dispatch and retirement. nmr-input owns
discovery and decoding; input.py owns calibration. This module connects those
owners to the types declared in wire.py and retains the resident detector.

Both inference variants use this binding. Device compatibility must be
tested by executing the built worker image on its target device.
"""

import hashlib
import json
import logging
import pathlib
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import provider_core.scientific as sdk
from nmr_diagnostics import DiagnosticError, Sensitivity, sensitivity, snapshot
from nmr_input.inspection import InspectionIssue, Inventory
from provider_core.upload_file import UploadFileSet

if __package__:
    from .wire import (
        InspectionRequest,
        PreparationRequest,
        PreparationResult,
        PredictionBatch,
        PredictionBatchResult,
        PredictionResult,
        ModelFailure,
    )
else:
    from wire import (
        InspectionRequest,
        PreparationRequest,
        PreparationResult,
        PredictionBatch,
        PredictionBatchResult,
        PredictionResult,
        ModelFailure,
    )

if TYPE_CHECKING:
    from torch.nn import Module

log = logging.getLogger(__name__)


class InputAnalysis(sdk.Analysis['InputReader']):
    """Keep discovery identities private to one SDK analysis."""

    def initialize(self) -> None:
        from nmr_input.session import InputSession

        self.inputs = InputSession()

    def close(self) -> None:
        self.inputs = None


def _new_source_access(snapshots, directory):
    """Keep parser construction shared by real reads and capacity preflight."""
    from nmr_input.access import SourceAccess

    return SourceAccess(snapshots, directory)


def source_staging_bytes():
    """Report this installed reader's staging allowance without opening files."""
    return _new_source_access({}, pathlib.Path('.')).max_scope_bytes


@contextmanager
def _source_access(sources: UploadFileSet):
    """Decode SDK-verified snapshots with this operation's private parser scratch.

    The SDK runner sets TMPDIR inside its held --scratch operation before
    launching this process, so parser files consume that same scratch mount.
    """
    snapshots = sources.read()

    with TemporaryDirectory(prefix='moldetr-input-') as directory:
        yield _new_source_access({ref: snapshot.data for (ref, snapshot) in snapshots.items()}, pathlib.Path(directory))


class InputReader(sdk.Contribution):
    """Parse one Job's sources independently of the resident prediction worker."""

    analysis_type = InputAnalysis

    @sdk.operation()
    def inspect_source(self, *, analysis: InputAnalysis, inspection: InspectionRequest) -> Inventory:
        """Discover representations without copying nmr-input's inventory schema."""
        from nmr_input.errors import InputReadError
        from nmr_input.refs import SourceRef

        with _source_access(inspection.sources) as access:
            try:
                inventory = analysis.inputs.discover(
                    access,
                    inspection.sources.job_ref,
                    SourceRef(inspection.upload_ref, inspection.member),
                )
            except InputReadError as error:
                inventory = Inventory((), False, (InspectionIssue(SourceRef(inspection.upload_ref, inspection.member), error),))

        return inventory

    @sdk.operation()
    def prepare_input(self, *, analysis: InputAnalysis, preparation: PreparationRequest) -> PreparationResult:
        """Resolve this analysis's choice and return input for the prediction batch.

        Only declared input-reading or argument refusals invite correction.
        Receipt verification stays outside that translation: corrupted or missing
        retained files are operational failures, not interpreter corrections.
        """

        if __package__:
            from .input import prepare_selection
        else:
            from input import prepare_selection

        from nmr_input.errors import InputArgumentsError, InputReadError, SpectrumReadError

        with _source_access(preparation.sources) as access:
            with sensitivity(Sensitivity.INPUT, independent=True):
                try:
                    prepared = prepare_selection(
                        analysis.inputs,
                        access,
                        context_ref=preparation.sources.job_ref,
                        selection=preparation.selection,
                    )
                except (InputArgumentsError, InputReadError, SpectrumReadError) as error:
                    return PreparationResult(outcome=snapshot(error))

        return PreparationResult(outcome=prepared)

class Inference(InputReader):
    """Keep one detector resident for the SDK contribution's lifetime."""

    def __init__(self, *, checkpoint_path: str, device: str) -> None:
        """Record startup settings; defer loading to the SDK initialize call."""
        super().__init__()
        self.checkpoint_path = pathlib.Path(checkpoint_path)
        self.device = device
        self.model: Module | None = None
        self.extrema: dict | None = None

    def initialize(self, *, assets: sdk.AssetAccess) -> None:
        """Prepare one detector before the SDK accepts prediction calls.

        Missing or malformed markers, hash mismatches and incompatible state
        dictionaries fail initialization. Torch reports device placement errors;
        a requested CUDA device is never replaced with CPU execution. Resident
        state is published only after every initialization step succeeds.
        """
        import torch
        from moldetr import inference
        from moldetr.postprocess import load_extrema

        device = torch.device(self.device)

        # Torch also accepts storage-only devices such as meta.
        # Readiness requires a backend that can execute the model.
        if not (device.type in {"cpu", "cuda"}):
            raise ValueError(f"Unsupported {device=}: MolDeTr requires CPU or CUDA execution")

        checkpoint_path = self.checkpoint_path
        marker_path = checkpoint_path.with_name(checkpoint_path.name + ".sanitized.json")
        expected_sha256 = json.loads(marker_path.read_text())["files"][checkpoint_path.name]

        # Preparation replaces paths by rename. Retain one handle so loading
        # cannot switch to different bytes after their hash has been checked.
        with checkpoint_path.open("rb") as checkpoint:
            actual_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()

            if not (actual_sha256 == expected_sha256):
                raise ValueError(f"Cannot load {checkpoint_path=}: {actual_sha256=} differs from {expected_sha256=} in {marker_path=}")

            checkpoint.seek(0)

            # Upstream's loader can fall back to executable pickle loading.
            # Prepared weights must stay on Torch's restricted loading path.
            state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)

        model = inference.build_model()

        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()
        extrema = load_extrema(pathlib.Path(inference.__file__).with_name("assets") / "extrema.txt")

        self.extrema = extrema
        self.model = model

        log.info(f"Model ready on {self.device=}")

    @sdk.operation()
    def predict_batch(self, *, batch: PredictionBatch) -> PredictionBatchResult:
        """Process spectra in order, retaining successes and per-entry failures.

        Upstream owns seeded preprocessing and physical-unit decoding. A model
        exception does not discard earlier results or stop later entries.
        Failures in SDK diagnostics or transport can still abort the whole call.
        """
        from moldetr.inference import run as run_inference
        from moldetr.postprocess import decode_predictions

        replies = []

        for (index, prediction) in enumerate(batch.requests):
            log.info(f"Starting batch entry {index=} with {prediction.noise_seed=}")

            with sensitivity(Sensitivity.INPUT, independent=True):
                try:
                    # The SDK checks payload types and finite JSON numbers; upstream checks length.
                    # This guard protects the decoder's conversion from point distances to Hz.
                    if not (0 < prediction.points_per_hz):
                        raise DiagnosticError(t"Cannot decode MolDeTr predictions: {prediction.points_per_hz=} must be positive")

                    # Upstream run normalizes on CPU. Move its input to the selected
                    # device while retaining its preprocessing and output reshaping.
                    output = run_inference(
                        lambda spectrum: self.model(spectrum.to(self.device)),
                        prediction.amplitudes,
                        noise_seed=prediction.noise_seed,
                        noise_frac=prediction.noise_frac,
                    )

                    decoded_predictions = decode_predictions(
                        output,
                        self.extrema,
                        prediction.points_per_hz,
                        ppm_left=prediction.ppm_left,
                        ppm_right=prediction.ppm_right,
                        threshold=prediction.threshold,
                    )

                    prediction_reply = PredictionResult(predictions=decoded_predictions)
                except Exception as error:
                    diagnostic = snapshot(error)

                    log.error(f"Batch entry failed: {index=}; {diagnostic.occurrence=}")
                    prediction_reply = ModelFailure(diagnostic=diagnostic)
                else:
                    prediction_count = len(decoded_predictions)

                    log.info(f"Batch entry completed: {index=}; {prediction_count=}")

            replies.append(prediction_reply)

        return PredictionBatchResult(replies=replies)

    def close(self) -> None:
        """Release model and decoder state; the SDK owns process termination."""
        self.model = None
        self.extrema = None

        log.info("Model closed")


inference_method = Inference.predict_batch


def construct(*, startup: dict) -> Inference:
    """Build the contribution from SDK startup settings without loading science."""

    return Inference(**startup)


def construct_input(*, startup: dict) -> InputReader:
    """Build the reader for an independently owned SDK contribution scope."""

    return InputReader(**startup)
