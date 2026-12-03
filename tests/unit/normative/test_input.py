"""Shared decoding preserves MolDeTr's calibrated window and upstream preparation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from moldetr.inference import normalize_spectrum
from nmr_input.access import SourceAccess
from nmr_input.refs import SourceRef
from nmr_input.session import InputSession

from input import prepare_selection
from wire import InputSelection


def specimen(axis, values, nucleus='1H'):
    # Authored four-point piecewise-linear signal; no measured spectrum is copied.
    return json.dumps({'version': 21, 'data': {'spectra': [{
        'id': 'authored-window', 'info': {'nucleus': nucleus, 'dimension': 1, 'isFid': False},
        'data': {'x': axis, 're': values},
    }]}}).encode()


class InputPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def prepare(self, contents, *, left=3., right=0., frequency=400., sampling="linear", padding=0):
        session = InputSession()
        access = SourceAccess({'upload:test': contents}, self.directory)
        inventory = session.discover(access, 'inspection:test', SourceRef('upload:test'))
        self.assertTrue(inventory.complete)
        representation, = inventory.representations
        return prepare_selection(session, access, context_ref='inspection:test',
                                 selection=InputSelection(representation.id, 'as_stored', left, right, frequency, sampling, padding))

    def test_decoded_window_matches_analytic_signal_and_upstream_normalization(self):
        for axis, values in [([3., 2., 1., 0.], [0., 2., 0., 1.]),
                             ([0., 1., 2., 3.], [1., 0., 2., 0.])]:
            with self.subTest(axis=axis):
                prepared = self.prepare(specimen(axis, values))
                grid = 3. - np.arange(6144) / (400. * 5.12)
                expected = np.where(grid >= 2, 6 - 2 * grid,
                                    np.where(grid >= 1, 2 * grid - 2, 1 - grid))
                np.testing.assert_allclose(prepared.prediction_input.amplitudes, expected, atol=1e-14)
                np.testing.assert_array_equal(
                    normalize_spectrum(prepared.prediction_input.amplitudes, noise_seed=0, noise_frac=.005).numpy(),
                    normalize_spectrum(expected, noise_seed=0, noise_frac=.005).numpy(),
                )
                self.assertEqual((prepared.prediction_input.ppm_left, prepared.prediction_input.ppm_right), (3., float(grid[-1])))
                self.assertEqual(prepared.provenance['processing'], 'as_stored')
                self.assertEqual(len(prepared.provenance['sources']), 1)

    def test_requested_window_never_silently_extrapolates(self):
        with self.assertRaisesRegex(ValueError, 'fully covered region'):
            self.prepare(specimen([0., 1., 2., 3.], [1., 0., 2., 0.]), left=4.)

    def test_coverage_diagnostic_has_builtin_numeric_source_bounds(self):
        from nmr_diagnostics import render, snapshot, Sensitivity, sensitivity
        # Match InputReader's scope for these authored, admitted source bytes.
        with sensitivity(Sensitivity.INPUT, independent=True):
            with self.assertRaises(ValueError) as caught:
                self.prepare(specimen([0., 1., 2., 3.], [1., 0., 2., 0.]), left=4.)
        diagnostic = snapshot(caught.exception)
        text = render(diagnostic, allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT}), origins=frozenset({diagnostic.origin}))
        self.assertIn('source_ppm_left=3.0', text)
        self.assertIn('source_ppm_right=0.0', text)
        self.assertNotIn('unsupported value', text)

    def test_carbon_and_invalid_frequency_are_rejected_before_model_preparation(self):
        with self.assertRaisesRegex(ValueError, 'proton spectrum'):
            self.prepare(specimen([0., 1., 2., 3.], [1., 0., 2., 0.], '13C'))
        with self.assertRaisesRegex(ValueError, 'must be positive'):
            self.prepare(specimen([0., 1., 2., 3.], [1., 0., 2., 0.]), frequency=0.)

    def test_explicit_padding_keeps_the_region_at_its_calibrated_position(self):
        prepared = self.prepare(specimen([3., 2., 1., 0.], [0., 2., 0., 1.]),
                                left=2., right=1., padding=1000)
        values = np.asarray(prepared.prediction_input.amplitudes)
        self.assertEqual(len(values), 6144)
        np.testing.assert_array_equal(values[:1000], 0.)
        np.testing.assert_array_equal(values[3048:], 0.)
        self.assertEqual(prepared.provenance['window']['padding_before'], 1000)
        self.assertAlmostEqual(prepared.prediction_input.ppm_left - 1000 / (400 * 5.12), 2.)

    def test_existing_experimental_roi_preserves_upstream_prepared_values(self):
        # Read only numerical members, with executable object deserialization disabled.
        with np.load('/reference/roi_S10_example.npz', allow_pickle=False) as archive:
            axis = archive['ppm_axis_padded']
            values = np.real(archive['spectrum_padded'])
        prepared = self.prepare(specimen(axis.tolist(), values.tolist()),
                                left=float(axis[0]), right=float(axis[-1]),
                                frequency=500., sampling='as_stored')
        np.testing.assert_array_equal(prepared.prediction_input.amplitudes, values)
        np.testing.assert_array_equal(
            normalize_spectrum(prepared.prediction_input.amplitudes).numpy(),
            normalize_spectrum(values).numpy(),
        )
        self.assertEqual(prepared.prediction_input.ppm_left, float(axis[0]))
        self.assertEqual(prepared.prediction_input.ppm_right, float(axis[-1]))
