"""Shared decoding preserves MolDeTr's calibrated window and upstream preparation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from moldetr.inference import normalize_spectrum
from moldetr.validation import INPUT_LENGTH
from nmr_input.access import SourceAccess
from nmr_input.refs import SourceRef
from nmr_input.session import InputSession

from input import prepare_selection
from wire import CenterWindow, ExplicitWindow, InputSelection


def specimen(axis, values, nucleus='1H'):
    # Authored four-point piecewise-linear signal; no measured spectrum is copied.
    return (
        json
        .dumps(
            {
                'version': 21,
                'data': {
                    'spectra': [
                        {
                            'id': 'authored-window',
                            'info': {'nucleus': nucleus, 'dimension': 1, 'isFid': False},
                            'data': {'x': axis, 're': values},
                        }
                    ]
                },
            }
        )
        .encode()
    )


class InputPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()

        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def prepare(self, contents, *, left=3.0, right=0.0, frequency=400.0, sampling="linear", padding=0):
        session = InputSession()
        access = SourceAccess({'upload:test': contents}, self.directory)
        inventory = session.discover(access, 'inspection:test', SourceRef('upload:test'))

        self.assertTrue(inventory.complete)
        (representation,) = inventory.representations

        return prepare_selection(
            session,
            access,
            context_ref='inspection:test',
            selection=InputSelection(
                representation.id,
                'as_stored',
                frequency,
                ExplicitWindow(left, right, sampling, padding),
            ),
        )

    def prepare_center(self, contents, *, center=1.5, frequency=400.0):
        session = InputSession()
        access = SourceAccess({'upload:test': contents}, self.directory)
        inventory = session.discover(access, 'inspection:test', SourceRef('upload:test'))

        self.assertTrue(inventory.complete)
        (representation,) = inventory.representations

        return prepare_selection(
            session,
            access,
            context_ref='inspection:test',
            selection=InputSelection(representation.id, 'as_stored', frequency, CenterWindow(center)),
        )

    def test_decoded_window_matches_analytic_signal_and_upstream_normalization(self):
        for (axis, values) in [
            ([3.0, 2.0, 1.0, 0.0], [0.0, 2.0, 0.0, 1.0]),
            ([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 0.0]),
        ]:
            with self.subTest(axis=axis):
                prepared = self.prepare(specimen(axis, values))
                grid = 3.0 - np.arange(6144) / (400.0 * 5.12)
                expected = np.where(grid >= 2, 6 - 2 * grid, np.where(grid >= 1, 2 * grid - 2, 1 - grid))

                np.testing.assert_allclose(prepared.prediction_input.amplitudes, expected, atol=1e-14)

                np.testing.assert_array_equal(
                    normalize_spectrum(prepared.prediction_input.amplitudes, noise_seed=0, noise_frac=0.005).numpy(),
                    normalize_spectrum(expected, noise_seed=0, noise_frac=0.005).numpy(),
                )

                self.assertEqual(
                    (prepared.prediction_input.ppm_left, prepared.prediction_input.ppm_right),
                    (3.0, float(grid[-1]))
                )

                self.assertEqual(prepared.provenance['processing'], 'as_stored')
                self.assertEqual(len(prepared.provenance['sources']), 1)

    def test_requested_window_never_silently_extrapolates(self):
        for (left, right) in ((4.0, 2.0), (2.0, -1.0)):
            with self.subTest(left=left, right=right):
                with self.assertRaisesRegex(ValueError, 'fully covered region'):
                    self.prepare(
                        specimen([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 0.0]),
                        left=left,
                        right=right,
                    )

    def test_coverage_diagnostic_has_builtin_numeric_source_bounds(self):
        from nmr_diagnostics import render, snapshot, Sensitivity, sensitivity

        # Match InputReader's scope for these authored, admitted source bytes.
        with sensitivity(Sensitivity.INPUT, independent=True):
            with self.assertRaises(ValueError) as caught:
                self.prepare(specimen([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 0.0]), left=4.0)

        diagnostic = snapshot(caught.exception)

        text = render(
            diagnostic,
            allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT}),
            origins=frozenset({diagnostic.origin}),
        )

        self.assertIn('source_ppm_left=3.0', text)
        self.assertIn('source_ppm_right=0.0', text)
        self.assertNotIn('unsupported value', text)

    def test_carbon_and_invalid_frequency_are_rejected_before_model_preparation(self):
        with self.assertRaisesRegex(ValueError, 'proton spectrum'):
            self.prepare(specimen([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 0.0], '13C'))

        with self.assertRaisesRegex(ValueError, 'must be positive'):
            self.prepare(specimen([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 0.0]), frequency=0.0)

    def test_explicit_padding_keeps_the_region_at_its_calibrated_position(self):
        prepared = self.prepare(specimen([3.0, 2.0, 1.0, 0.0], [0.0, 2.0, 0.0, 1.0]), left=2.0, right=1.0, padding=1000)
        values = np.asarray(prepared.prediction_input.amplitudes)

        self.assertEqual(len(values), 6144)
        np.testing.assert_array_equal(values[:1000], 0.0)
        np.testing.assert_array_equal(values[3048:], 0.0)
        self.assertEqual(prepared.provenance['window']['padding_before'], 1000)
        self.assertAlmostEqual(prepared.prediction_input.ppm_left - 1000 / (400 * 5.12), 2.0)

    def test_existing_experimental_roi_preserves_upstream_prepared_values(self):
        # Read only numerical members, with executable object deserialization disabled.
        with np.load('/reference/roi_S10_example.npz', allow_pickle=False) as archive:
            axis = archive['ppm_axis_padded']
            values = np.real(archive['spectrum_padded'])

        prepared = self.prepare(
            specimen(axis.tolist(), values.tolist()),
            left=float(axis[0]),
            right=float(axis[-1]),
            frequency=500.0,
            sampling='as_stored',
        )

        np.testing.assert_array_equal(prepared.prediction_input.amplitudes, values)

        np.testing.assert_array_equal(
            normalize_spectrum(prepared.prediction_input.amplitudes).numpy(),
            normalize_spectrum(values).numpy(),
        )

        self.assertEqual(prepared.prediction_input.ppm_left, float(axis[0]))
        self.assertEqual(prepared.prediction_input.ppm_right, float(axis[-1]))

    def test_center_window_keeps_requested_center_and_zero_fills_only_outside_source(self):
        axis = [0.0, 0.3, 0.7, 1.0]
        intensities = [0.0, 2.0, 1.0, 3.0]
        frequency = 400.0
        center = 0.5
        prepared = self.prepare_center(specimen(axis, intensities), center=center, frequency=frequency)
        grid_step = 1 / (frequency * 5.12)
        expected_left = center + ((INPUT_LENGTH - 1) / 2) * grid_step
        expected_right = center - ((INPUT_LENGTH - 1) / 2) * grid_step
        grid = expected_left - np.arange(INPUT_LENGTH) * grid_step
        in_source = (grid >= axis[0]) & (grid <= axis[-1])
        expected = np.zeros(INPUT_LENGTH)
        expected[in_source] = np.interp(grid[in_source], axis, intensities)

        np.testing.assert_array_equal(prepared.prediction_input.amplitudes, expected)
        self.assertEqual(prepared.prediction_input.ppm_left, expected_left)
        self.assertEqual(prepared.prediction_input.ppm_right, expected_right)
        self.assertGreater(np.count_nonzero(~in_source), 0)
        self.assertAlmostEqual((prepared.prediction_input.ppm_left + prepared.prediction_input.ppm_right) / 2, center)

        self.assertEqual(
            prepared.provenance['window'],
            {
                'request_mode': 'center',
                'center_ppm': center,
                'derived_ppm_left': expected_left,
                'derived_ppm_right': expected_right,
                'frequency_mhz': frequency,
                'points': INPUT_LENGTH,
                'resampled_points': int(np.count_nonzero(in_source)),
                'points_per_hz': 5.12,
                'sampling': 'linear',
                'padding_before': int(np.flatnonzero(in_source)[0]),
                'padding_after': INPUT_LENGTH - int(np.flatnonzero(in_source)[-1]) - 1,
                'padded_ppm_left': expected_left,
                'padded_ppm_right': expected_right,
                'source_ppm_left': 1.0,
                'source_ppm_right': 0.0,
            },
        )

    def test_center_at_source_edge_is_admitted_with_two_grid_points_and_no_recentering(self):
        axis = [0.0, 0.0002, 0.0007, 0.001]
        values = [1.0, 2.0, 4.0, 5.0]
        prepared = self.prepare_center(specimen(axis, values), center=0.0)
        window = prepared.provenance['window']

        self.assertEqual(window['center_ppm'], 0.0)
        self.assertEqual(window['resampled_points'], 2)
        self.assertGreater(window['derived_ppm_left'], axis[-1])
        self.assertLess(window['derived_ppm_right'], axis[0])
        self.assertEqual(prepared.prediction_input.amplitudes[-1], 0.0)

    def test_center_must_be_in_source_and_have_two_resampled_grid_points(self):
        with self.assertRaisesRegex(ValueError, 'outside source coverage'):
            self.prepare_center(specimen([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 0.0]), center=4.0)

        from nmr_diagnostics import Sensitivity, render, sensitivity, snapshot

        for (axis, center, expected_count) in (
            ([0.0, 0.0001, 0.0002, 0.0003], 0.0, 1),
            ([0.0001, 0.00012, 0.00018, 0.0002], 0.00015, 0),
        ):
            with sensitivity(Sensitivity.INPUT, independent=True):
                with self.assertRaises(ValueError) as caught:
                    self.prepare_center(specimen(axis, [1.0, 2.0, 3.0, 4.0]), center=center)

            diagnostic = snapshot(caught.exception)

            rendered = render(
                diagnostic,
                allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT}),
                origins=frozenset({diagnostic.origin}),
            )

            self.assertIn(f'resampled_points={expected_count}', rendered)
