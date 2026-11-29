"""Batch diagnostics retain identity while native exception text stays withheld."""

import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from nmr_diagnostics import DiagnosticError, Sensitivity, render
from provider_core.payload import JsonDataclassCodec

from binding import Inference
from wire import ModelFailure, PredictionBatch, PredictionBatchResult, PredictionRequest, PredictionResult


class BatchDiagnosticTests(unittest.TestCase):
    def test_mixed_batch_freezes_independent_failures_through_the_sdk_codec(self):
        inference = ModuleType('moldetr.inference')
        postprocess = ModuleType('moldetr.postprocess')
        private_message = 'private native spectrum fragment'

        def run_fixture_inference(model, amplitudes, **settings):
            if not (len(amplitudes) == 6144):
                raise DiagnosticError(t'Cannot predict the spectrum: {len(amplitudes)=} must be 6144')

            if not (0 <= amplitudes[0]):
                raise RuntimeError(private_message)

            return None

        inference.run = run_fixture_inference
        postprocess.decode_predictions = lambda *args, **settings: []
        worker = Inference(checkpoint_path='/unused', device='cpu')
        valid = [0., 1.] * 3072

        batch = PredictionBatch(
            [
            PredictionRequest(valid),
            PredictionRequest([1., 2.]),
            PredictionRequest([-1.] * 6144),
            PredictionRequest(valid, points_per_hz=0.),
            PredictionRequest(valid),
        ]
        )

        with patch.dict(sys.modules, {'moldetr.inference': inference, 'moldetr.postprocess': postprocess}):
            with self.assertLogs('binding', level='ERROR') as messages:
                batch_result = worker.predict_batch(batch=batch)

        codec = JsonDataclassCodec.for_type(PredictionBatchResult)
        batch_result = codec.decode(codec.encode(batch_result))

        self.assertEqual([type(prediction_reply) for prediction_reply in batch_result.replies], [PredictionResult, ModelFailure, ModelFailure, ModelFailure, PredictionResult])
        failures = [prediction_reply.diagnostic for prediction_reply in batch_result.replies if isinstance(prediction_reply, ModelFailure)]

        self.assertEqual(len({failure.occurrence for failure in failures}), 3)
        self.assertNotEqual(failures[0].origin, failures[2].origin)
        self.assertIsNone(failures[1].origin)
        self.assertNotIn(private_message, '\n'.join(messages.output))

        for failure in failures:
            allowed = frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT})
            origins = frozenset({failure.origin})

            self.assertNotIn(private_message, render(failure, allowed=allowed, origins=origins))

        self.assertIn('6144', render(failures[0], allowed=allowed, origins=frozenset({failures[0].origin})))
