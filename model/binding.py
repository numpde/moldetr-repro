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
import os
import pathlib
from contextlib import contextmanager
from dataclasses import asdict
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import provider_core.scientific as sdk
from provider_core.attempt_record import MAX_EVIDENCE_BYTES
from provider_core.diagnostics import describe_core_failure, failure_evidence_json
from provider_core.contribution_errors import CallRejected

if __package__:
    from .wire import (
        InspectionRequest,
        InspectionResult,
        PreparationRequest,
        PreparationResult,
        PredictionBatch,
        PredictionBatchResult,
        PredictionResult,
        ModelFailure,
        UploadSources,
    )
else:
    from wire import (
        InspectionRequest,
        InspectionResult,
        PreparationRequest,
        PreparationResult,
        PredictionBatch,
        PredictionBatchResult,
        PredictionResult,
        ModelFailure,
        UploadSources,
    )

if TYPE_CHECKING:
    from torch.nn import Module

log = logging.getLogger(__name__)


class InputAnalysis(sdk.Analysis['Inference']):
    """Keep discovery identities private to one SDK analysis."""

    def initialize(self) -> None:
        from nmr_input.session import InputSession

        self.inputs = InputSession()

    def close(self) -> None:
        self.inputs = None


@contextmanager
def _source_access(sources: UploadSources):
    """Verify provider-owned files; dispose only this operation's parser scratch."""
    from provider_core.upload_file import read_upload_files
    from nmr_input.access import SourceAccess

    descriptor = os.open(sources.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)

    try:
        snapshots = read_upload_files(
            sources.receipts,
            job_ref=sources.job_ref,
            directory_fd=descriptor,
            maximum_bytes=sources.maximum_bytes,
            maximum_total_bytes=sources.maximum_total_bytes,
        )
    finally:
        os.close(descriptor)

    with TemporaryDirectory(prefix='moldetr-input-') as directory:
        yield SourceAccess({ref: snapshot.data for (ref, snapshot) in snapshots.items()}, pathlib.Path(directory))


class Inference(sdk.Contribution):
    """Keep one detector resident for the SDK contribution's lifetime."""

    analysis_type = InputAnalysis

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
    def inspect_source(self, *, analysis: InputAnalysis, inspection: InspectionRequest) -> InspectionResult:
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
                raise CallRejected(code='input_unreadable', message=str(error)) from error

        return InspectionResult(inventory=inventory)

    @sdk.operation()
    def prepare_input(self, *, analysis: InputAnalysis, preparation: PreparationRequest) -> PreparationResult:
        """Resolve this analysis's choice and return input for the prediction batch.

        prepare_selection reports unusable scientific choices as ValueError.
        Receipt verification stays outside that translation: corrupted or missing
        retained files are operational failures, not interpreter corrections.
        """

        if __package__:
            from .input import prepare_selection
        else:
            from input import prepare_selection

        with _source_access(preparation.sources) as access:
            try:
                prepared = prepare_selection(
                    analysis.inputs,
                    access,
                    context_ref=preparation.sources.job_ref,
                    **asdict(preparation.selection),
                )
            except ValueError as error:
                raise CallRejected(code='input_unusable', message=str(error)) from error

        return PreparationResult(prediction_input=prepared.request, provenance=prepared.provenance)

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

            try:
                # The SDK checks payload types and finite JSON numbers; upstream checks length.
                # This guard protects the decoder's conversion from point distances to Hz.
                if not (0 < prediction.points_per_hz):
                    raise ValueError(f"Expected positive sampling density; {prediction.points_per_hz=}")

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
                # Keep causes and frames in the SDK's bounded evidence format.
                # Redaction covers complete spectrum encodings; partial input
                # echoes in third-party messages still need a reviewed projection.
                diagnostic = json.loads(
                    failure_evidence_json(
                        error,
                        secrets=(
                            str(prediction.amplitudes),
                            json.dumps(prediction.amplitudes),
                        ),
                        maximum_bytes=MAX_EVIDENCE_BYTES // 2,
                        describe_owner=lambda failure, text, window: {
                            **describe_core_failure(failure, text, window),
                            "message": str(failure),
                        },
                    ),
                )

                log.error(f"Batch entry failed; {index=}; {diagnostic=}")

                prediction_reply = ModelFailure(
                    exception_type=diagnostic["exception_type"],
                    message=diagnostic["message"],
                    diagnostic=diagnostic,
                )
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
