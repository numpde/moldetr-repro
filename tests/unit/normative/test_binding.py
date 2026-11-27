"""Synthetic weights exercise the binding, Torch loading and upstream decoding.

The small detector makes expected outputs explicit; these tests do not qualify
the production architecture or the published checkpoint's scientific accuracy.
"""

import math
import weakref
from unittest.mock import patch

import torch
from moldetr.inference import normalize_spectrum

import binding
import sanitize
from checkpoint_fixtures import CheckpointCase
from wire import PredictionBatch, PredictionRequest, PredictionResult


class TinyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.output = torch.nn.Parameter(torch.zeros(2, 12))
        self.inputs = []

    def forward(self, spectrum):
        self.inputs.append(spectrum.clone())
        return self.output.unsqueeze(0) + spectrum.mean() * 0


class BindingNormativeTests(CheckpointCase):
    def test_prepared_weights_predict_with_upstream_preprocessing_and_calibration(self):
        detector = TinyDetector()
        with torch.no_grad():
            detector.output.copy_(torch.tensor([
                [-10., -10., -10., -10., 2., .75, .5, 0., 0., 0., .5, 0.],
                [-10., 4., -10., -10., -10., .25, .25, 0., 0., 0., .25, 0.],
            ]))
        weights = self.save(self.directory / "model.pth", {"model": detector.state_dict()})
        sanitize.sanitize(weights, self.digest(weights), extract="model")
        prepared_hash = self.digest(weights)
        worker = binding.Inference(checkpoint_path=str(weights), device="cpu")
        self.addCleanup(worker.close)

        with patch("moldetr.inference.build_model", side_effect=TinyDetector):
            worker.initialize(assets=None)

        self.assertFalse(worker.model.training)
        self.assertEqual(worker.model.output.device, torch.device("cpu"))
        amplitudes = [0., 1., 2., 1.] * 1536
        batch = PredictionBatch(requests=[
            PredictionRequest(amplitudes, noise_seed=17, noise_frac=.02,
                              ppm_left=9., ppm_right=3., threshold=.9),
            PredictionRequest(amplitudes, noise_frac=0., points_per_hz=10.24),
        ])
        result = worker.predict_batch(batch=batch)

        self.assertEqual([type(reply) for reply in result.replies], [PredictionResult] * 2)
        torch.testing.assert_close(worker.model.inputs[0], normalize_spectrum(amplitudes, noise_seed=17, noise_frac=.02))
        torch.testing.assert_close(worker.model.inputs[1], normalize_spectrum(amplitudes, noise_frac=0.))
        first, second = result.replies
        prediction, = first.predictions
        self.assertEqual(prediction["proton_count"], 2)
        self.assertAlmostEqual(prediction["confidence"], 1 / (1 + math.exp(-4)))
        self.assertAlmostEqual(prediction["chemical_shift_in_points"], .25 * 6143)
        self.assertAlmostEqual(prediction["chemical_shift_hz"], .25 * 6143 / 5.12)
        self.assertAlmostEqual(prediction["chemical_shift_ppm"], 7.5)
        expected_linewidth = (1.5357796195456077 + .25 * (11.262153315530632 - 1.5357796195456077)) / 5.12
        self.assertAlmostEqual(prediction["linewidth_hz"], expected_linewidth)
        self.assertAlmostEqual(prediction["coupling_constants_hz"][0], .25 * 102.3831927950593 / 5.12)
        self.assertEqual([p["proton_count"] for p in second.predictions], [2, 6])
        self.assertEqual([p["chemical_shift_ppm"] for p in second.predictions], [None, None])
        self.assertAlmostEqual(second.predictions[0]["chemical_shift_hz"], prediction["chemical_shift_hz"] / 2)
        self.assertEqual(self.digest(weights), prepared_hash)

        resident = weakref.ref(worker.model)
        worker.close()
        worker.close()
        self.assertIsNone(resident())
        self.assertIsNone(worker.extrema)

    def test_loading_retains_the_verified_file_after_path_replacement(self):
        expected = torch.nn.Linear(2, 1).state_dict()
        weights = self.save(self.directory / "model.pth", expected)
        sanitize.sanitize(weights, self.digest(weights))
        self.directory.chmod(0o755)
        replacement = self.save(self.directory / "replacement.pth", {"different": torch.tensor([9.])})
        load = torch.load

        def replace_before_load(stream, **kwargs):
            replacement.replace(weights)
            return load(stream, **kwargs)

        worker = binding.Inference(checkpoint_path=str(weights), device="cpu")
        self.addCleanup(worker.close)
        with patch("torch.load", side_effect=replace_before_load) as loader, patch(
            "moldetr.inference.build_model", side_effect=lambda: torch.nn.Linear(2, 1)), patch(
            "moldetr.inference.load_checkpoint") as upstream_loader:
            worker.initialize(assets=None)

        self.assertEqual(loader.call_count, 1)
        self.assertEqual(loader.call_args.kwargs, {"map_location": "cpu", "weights_only": True})
        upstream_loader.assert_not_called()
        for name, tensor in worker.model.state_dict().items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
        self.assertEqual(set(load(weights, weights_only=True)), {"different"})
