"""Unusable checkpoints fail startup; individual prediction failures stay ordered."""

import json
import pickle
from pathlib import Path
from unittest.mock import patch

import torch
from nmr_diagnostics import render
from moldetr import inference
from moldetr.postprocess import load_extrema

import binding
import sanitize
from checkpoint_fixtures import CheckpointCase, TrainingMetadata
from wire import ModelFailure, PredictionBatch, PredictionRequest, PredictionResult


class BindingAdversarialTests(CheckpointCase):
    def test_missing_or_malformed_receipt_prevents_checkpoint_loading(self):
        for contents, error in [(None, FileNotFoundError), ("{", json.JSONDecodeError), ("{}", KeyError)]:
            with self.subTest(contents=contents):
                weights, _ = self.make_bundle(tag=error.__name__)
                marker = sanitize.marker_path(weights)
                weights.parent.chmod(0o755)
                marker.chmod(0o644)
                if contents is None:
                    marker.unlink()
                else:
                    marker.write_text(contents)
                worker = binding.Inference(checkpoint_path=str(weights), device="cpu")

                with patch("torch.load") as loader, patch("moldetr.inference.build_model") as constructor:
                    with self.assertRaises(error):
                        worker.initialize(assets=None)

                loader.assert_not_called()
                constructor.assert_not_called()
                self.assertIsNone(worker.model)
                self.assertIsNone(worker.extrema)

    def test_changed_checkpoint_is_refused_before_deserialization(self):
        weights, _ = self.make_bundle()
        weights.chmod(0o644)
        weights.write_bytes(b"changed checkpoint")
        worker = binding.Inference(checkpoint_path=str(weights), device="cpu")

        with patch("torch.load") as loader, patch("moldetr.inference.build_model") as constructor:
            with self.assertRaisesRegex(ValueError, "differs"):
                worker.initialize(assets=None)

        loader.assert_not_called()
        constructor.assert_not_called()
        self.assertIsNone(worker.model)

    def test_matching_receipt_never_enables_unrestricted_pickle_loading(self):
        weights, _ = self.make_bundle()
        weights.chmod(0o644)
        self.save(weights, TrainingMetadata(["unapproved global"]))
        marker = sanitize.marker_path(weights)
        receipt = json.loads(marker.read_text())
        receipt["files"][weights.name] = self.digest(weights)
        marker.chmod(0o644)
        marker.write_text(json.dumps(receipt))
        worker = binding.Inference(checkpoint_path=str(weights), device="cpu")

        with patch("torch.load", wraps=torch.load) as loader, patch("moldetr.inference.build_model") as constructor:
            with self.assertRaises(pickle.UnpicklingError):
                worker.initialize(assets=None)

        self.assertEqual(loader.call_count, 1)
        self.assertIs(loader.call_args.kwargs["weights_only"], True)
        constructor.assert_not_called()
        self.assertIsNone(worker.model)

    def test_incompatible_state_dictionary_does_not_publish_a_model(self):
        weights, _ = self.make_bundle()
        worker = binding.Inference(checkpoint_path=str(weights), device="cpu")

        with patch("moldetr.inference.build_model", side_effect=lambda: torch.nn.Linear(2, 1)):
            with self.assertRaisesRegex(RuntimeError, "state_dict"):
                worker.initialize(assets=None)

        self.assertIsNone(worker.model)
        self.assertIsNone(worker.extrema)

    def test_storage_only_device_is_refused_before_opening_checkpoint(self):
        worker = binding.Inference(checkpoint_path="/missing/model.pth", device="meta")
        with patch.object(Path, "open") as opened, patch("moldetr.inference.build_model") as constructor:
            with self.assertRaisesRegex(ValueError, "requires CPU or CUDA"):
                worker.initialize(assets=None)
        opened.assert_not_called()
        constructor.assert_not_called()

    def test_device_placement_failure_never_falls_back_to_cpu(self):
        model = torch.nn.Linear(2, 1)
        weights = self.save(self.directory / "model.pth", model.state_dict())
        sanitize.sanitize(weights, self.digest(weights))
        worker = binding.Inference(checkpoint_path=str(weights), device="cuda")

        with patch("moldetr.inference.build_model", return_value=model), patch.object(
            model, "to", side_effect=RuntimeError("fixture device unavailable")) as placement:
            with self.assertRaisesRegex(RuntimeError, "fixture device unavailable"):
                worker.initialize(assets=None)

        placement.assert_called_once_with(torch.device("cuda"))
        self.assertIsNone(worker.model)
        self.assertIsNone(worker.extrema)

    def test_input_and_model_failures_preserve_earlier_and_later_results(self):
        worker = binding.Inference(checkpoint_path="/unused/model.pth", device="cpu")
        self.addCleanup(worker.close)
        worker.model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6144, 12), torch.nn.Unflatten(1, (1, 12))).eval()
        with torch.no_grad():
            for parameter in worker.model.parameters():
                parameter.zero_()
        worker.extrema = load_extrema(Path(inference.__file__).with_name("assets") / "extrema.txt")
        calls = 0

        def fail_second_forward(model, inputs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("fixture detector failure")

        hook = worker.model.register_forward_pre_hook(fail_second_forward)
        self.addCleanup(hook.remove)
        valid = [0., 1.] * 3072
        batch = PredictionBatch(requests=[
            PredictionRequest(valid), PredictionRequest([1., 2.]),
            PredictionRequest(valid), PredictionRequest(valid, points_per_hz=0.),
            PredictionRequest(valid),
        ])
        with self.assertLogs("binding", level="ERROR"):
            result = worker.predict_batch(batch=batch)

        self.assertEqual([type(reply) for reply in result.replies], [PredictionResult, ModelFailure, ModelFailure, ModelFailure, PredictionResult])
        self.assertEqual(calls, 3)
        self.assertTrue(result.replies[0].predictions)
        self.assertEqual(result.replies[0], result.replies[4])
        expected_types = ['ValueError', 'RuntimeError', 'DiagnosticError']
        for failure, exception_type in zip(result.replies[1:4], expected_types, strict=True):
            self.assertTrue(failure.diagnostic.error_type.endswith(exception_type))
            self.assertNotIn('fixture detector failure', render(failure.diagnostic))
        self.assertEqual(len({failure.diagnostic.occurrence for failure in result.replies[1:4]}), 3)
        self.assertIsNone(result.replies[1].diagnostic.origin)
        self.assertIsNone(result.replies[2].diagnostic.origin)
        self.assertIsNotNone(result.replies[3].diagnostic.origin)
