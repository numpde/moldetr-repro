"""MolDeTr requests use the declared operation and retain per-entry results."""

import asyncio
from unittest.mock import Mock

from nmr_diagnostics import DiagnosticSnapshot

from binding import Inference, construct
from provider import open_provider
from provider_fixtures import ProviderCase
from wire import ModelFailure, PredictionBatch, PredictionBatchResult, PredictionRequest, PredictionResult


class ProviderNormativeTests(ProviderCase):
    async def test_binding_is_derived_after_startup_without_loading_science(self):
        scope = open_provider(self.deployment)
        self.assertFalse(self.started)
        self.execution.open_process_call.assert_called_once_with(
            runner=self.deployment["runner"],
            contribution_type=Inference,
            constructor=construct,
            startup=self.deployment["model"],
            method=Inference.predict_batch,
        )

        async with scope as provider:
            self.assertTrue(self.started)
            self.assertIs(provider.batches.entry_codec.value_type, PredictionRequest)
            self.assertIs(provider.offering, self.deployment["offering"])

        self.assertFalse(self.started)
        self.inference.__aexit__.assert_awaited_once()

    async def test_batched_spectra_keep_defaults_order_and_per_entry_failure(self):
        success = PredictionResult(predictions=[])
        failure = ModelFailure(diagnostic=DiagnosticSnapshot.from_message("Fixture spectrum refusal"))

        async def predict(*, scientific_input, require_execution, _batch_owner):
            require_execution()
            self.assertIsInstance(scientific_input, PredictionBatch)
            self.assertEqual(scientific_input.requests, [PredictionRequest([0.1] * 6144), PredictionRequest([])])
            return PredictionBatchResult(replies=[success, failure])

        self.inference.side_effect = predict
        allowed = Mock()
        async with open_provider(self.deployment) as provider:
            async with provider.batches:
                request = PredictionRequest([0.1] * 6144)
                first = await provider.batches.prepare(request)
                second = await provider.batches.prepare(PredictionRequest([]))
                request.amplitudes.clear()

                replies = await asyncio.wait_for(asyncio.gather(
                    first.execute(require_execution=allowed),
                    second.execute(require_execution=allowed),
                ), timeout=5)
                self.assertEqual(replies, [success, failure])
                await first.retire()
                await second.retire()

            self.inference.assert_awaited_once()
            self.inference._release_batch.assert_called_once()
        self.assertFalse(self.started)
