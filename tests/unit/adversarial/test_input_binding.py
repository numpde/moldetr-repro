"""Selection corrections remain distinct from broken source handoffs."""

from dataclasses import replace
from unittest.mock import patch

from provider_core.contribution_errors import CallRejected
from provider_core.upload_file import UploadFileReadFailed

from binding import InputAnalysis
from input_fixtures import InputBindingCase, spectrum_bytes


class InputBindingAdversarialTests(InputBindingCase):
    def test_a_different_analysis_cannot_reuse_an_inspection_identity(self):
        self.retain()
        (representation,) = self.inspect().inventory['representations']
        other = InputAnalysis(contribution=self.worker)

        other.initialize()
        self.addCleanup(other.close)
        self.inspect(analysis=other)

        with self.assertRaisesRegex(CallRejected, 'not issued'):
            self.prepare_selection(representation['id'], analysis=other)

        self.assertEqual(len(self.prepare_selection(representation['id']).prediction_input.amplitudes), 6144)

    def test_changed_sources_require_fresh_inspection_even_with_a_valid_receipt(self):
        self.retain()
        (representation,) = self.inspect().inventory['representations']

        self.retain(spectrum_bytes(intensities=(0., 3., 0., 1.)))

        with self.assertRaisesRegex(CallRejected, 'changed after inspection'):
            self.prepare_selection(representation['id'])

        (updated,) = self.inspect().inventory['representations']

        self.prepare_selection(updated['id'])

    def test_unusable_selection_can_be_corrected_in_the_same_analysis(self):
        self.retain()
        (representation,) = self.inspect().inventory['representations']

        for (changes, reason) in [
            ({'frequency_mhz': 0.}, 'finite and positive'),
            ({'ppm_left': 4.}, 'fully covered region'),
            ({'padding_before': -1}, 'nonnegative'),
            ({'sampling': 'as_stored'}, 'exactly 6144')
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(CallRejected, reason) as caught:
                self.prepare_selection(representation['id'], **changes)

            self.assertEqual(caught.exception.code, 'input_unusable')

        self.prepare_selection(representation['id'])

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

        with self.assertRaises(CallRejected) as caught:
            self.inspect(member='../escape')

        self.assertEqual(caught.exception.code, 'input_unreadable')
