"""Selection corrections remain distinct from broken source handoffs."""

from dataclasses import replace
from unittest.mock import patch

from nmr_diagnostics import DiagnosticSnapshot, render
from nmr_input.errors import SpectrumReadError
import pathlib
from provider_core.upload_file import UploadFileReadFailed

from binding import InputAnalysis
from input_fixtures import InputBindingCase, bruker_bytes, spectrum_bytes


class InputBindingAdversarialTests(InputBindingCase):
    def test_declared_spectrum_decoder_refusal_is_a_correctable_outcome(self):
        self.retain()
        (representation,) = self.inspect().representations
        error = SpectrumReadError('The selected spectrum could not be decoded')

        with patch('input.prepare_selection', side_effect=error):
            rejected = self.prepare_selection(representation.id)

        self.assertIsInstance(rejected, DiagnosticSnapshot)
        self.assertTrue(rejected.error_type.endswith('SpectrumReadError'))
        self.assertIn('could not be decoded', render(rejected))

    def test_missing_bruker_scratch_is_operational_during_discovery_and_preparation(self):
        from nmr_input import formats
        original = formats.read_bruker_pdata

        self.retain(bruker_bytes())
        (representation,) = self.inspect().representations

        for phase in ('discovery', 'preparation'):
            for member in ('1r', 'procs'):
                def remove_scratch(directory, **settings):
                    (pathlib.Path(directory) / member).unlink()

                    return original(directory, **settings)

                with self.subTest(phase=phase, member=member):
                    with patch.object(formats, 'read_bruker_pdata', side_effect=remove_scratch):
                        with self.assertRaises(FileNotFoundError):
                            if phase == 'discovery':
                                self.inspect()
                            else:
                                self.prepare_selection(representation.id)

    def test_a_different_analysis_cannot_reuse_an_inspection_identity(self):
        self.retain()
        (representation,) = self.inspect().representations
        other = InputAnalysis(contribution=self.worker)

        other.initialize()
        self.addCleanup(other.close)
        self.inspect(analysis=other)

        rejected = self.prepare_selection(representation.id, analysis=other)

        self.assertIsInstance(rejected, DiagnosticSnapshot)
        self.assertIn('not issued', render(rejected))

        self.assertEqual(len(self.prepare_selection(representation.id).prediction_input.amplitudes), 6144)

    def test_changed_sources_require_fresh_inspection_even_with_a_valid_receipt(self):
        self.retain()
        (representation,) = self.inspect().representations

        self.retain(spectrum_bytes(intensities=(0., 3., 0., 1.)))

        rejected = self.prepare_selection(representation.id)

        self.assertIsInstance(rejected, DiagnosticSnapshot)
        self.assertIn('changed after inspection', render(rejected))

        (updated,) = self.inspect().representations

        self.prepare_selection(updated.id)

    def test_unusable_selection_can_be_corrected_in_the_same_analysis(self):
        self.retain()
        (representation,) = self.inspect().representations

        for (changes, reason) in [
            ({'frequency_mhz': 0.}, 'must be positive'),
            ({'ppm_left': 4.}, 'fully covered region'),
            ({'padding_before': -1}, 'nonnegative'),
            ({'sampling': 'as_stored'}, 'INPUT_LENGTH')
        ]:
            with self.subTest(changes=changes):
                rejected = self.prepare_selection(representation.id, **changes)

                self.assertIsInstance(rejected, DiagnosticSnapshot)
                self.assertIn(reason, render(rejected))

        self.prepare_selection(representation.id)

    def test_wrong_job_budget_and_corruption_fail_before_parsing(self):
        self.retain()
        original = self.sources.receipts['upload:test']

        from nmr_input.session import InputSession

        with patch.object(InputSession, 'discover') as discover:
            self.sources.receipts['upload:test'] = replace(original, job_ref='job:other')

            with self.assertRaises(UploadFileReadFailed):
                self.inspect()

            self.sources.receipts['upload:test'] = original
            self.sources.maximum_total_bytes = 1

            with self.assertRaises(UploadFileReadFailed):
                self.inspect()

            self.sources.maximum_total_bytes = 2097152

            (self.directory / 'source').write_bytes(b'corrupted')

            with self.assertRaises(UploadFileReadFailed):
                self.inspect()

        discover.assert_not_called()

    def test_missing_files_and_unexpected_parser_failures_are_not_selection_rejections(self):
        self.retain()
        from nmr_input.session import InputSession

        with patch.object(InputSession, 'discover', side_effect=RuntimeError('parser failed')):
            with self.assertRaisesRegex(RuntimeError, 'parser failed'):
                self.inspect()

        (self.directory / 'source').unlink()

        with self.assertRaises(UploadFileReadFailed):
            self.inspect()

    def test_invalid_archive_member_is_a_correctable_inspection_rejection(self):
        self.retain()

        inventory = self.inspect(member='../escape')

        self.assertFalse(inventory.complete)
        self.assertEqual(inventory.representations, ())
        self.assertEqual(inventory.issues[0].source.member, '../escape')

    def test_unexpected_preparation_value_error_is_not_a_scientific_correction(self):
        self.retain()
        (representation,) = self.inspect().representations

        with patch('input.prepare_selection', side_effect=ValueError('fixture programming defect')):
            with self.assertRaisesRegex(ValueError, 'fixture programming defect'):
                self.prepare_selection(representation.id)
