"""Inspection identities lead to calibrated prediction inputs with provenance."""

import io
import json
import subprocess
import sys
from unittest.mock import patch
import zipfile

import numpy as np
from provider_core.scientific import HostedContribution

from binding import Inference
from input_fixtures import InputBindingCase, spectrum_bytes
from wire import CenterWindow, ExplicitWindow, InspectionRequest, PreparationRequest


class InputBindingNormativeTests(InputBindingCase):
    def test_capacity_probe_and_actual_reads_share_the_parser_construction(self):
        from nmr_input.access import SourceAccess
        from binding import source_staging_bytes

        self.retain()

        def one_byte_scope(snapshots, directory):
            return SourceAccess(snapshots, directory, max_scope_bytes=1)

        with patch('binding._new_source_access', side_effect=one_byte_scope):
            self.assertEqual(source_staging_bytes(), 1)
            inventory = self.inspect()

        self.assertEqual(inventory.representations, ())
        self.assertTrue(inventory.issues)

    def test_report_metadata_edits_do_not_change_the_librarys_private_selection(self):
        self.retain()
        (representation,) = self.inspect().representations
        prepared = self.prepare_selection(representation.id)
        prepared.provenance['metadata']['nucleus'] = '13C'
        repeated = self.prepare_selection(representation.id)

        self.assertEqual(repeated.provenance['metadata']['nucleus'], '1H')
        self.assertEqual(prepared.prediction_input.amplitudes, repeated.prediction_input.amplitudes)

    def test_selection_codec_refuses_malformed_calibration_before_source_access(self):
        from provider_core.payload import PayloadRejected

        hosted = HostedContribution(
            contribution=self.worker,
            contribution_type=Inference,
            host='fixture',
            allocation_name='fixture',
            requirements=frozenset(),
        )

        call = hosted.call(method=Inference.prepare_input)
        preparation = PreparationRequest(self.sources, self.selection('uninspected'))
        baseline = json.loads(call.input_codec.encode(preparation))

        for (path, proposed_value) in [
            (('window', 'padding_before'), True),
            (('window', 'sampling'), 'nearest'),
            ('frequency_mhz', '400'),
            ('frequency_mhz', float('inf')),
        ]:
            if isinstance(path, tuple):
                selection = {
                    **baseline['selection'],
                    'window': {**baseline['selection']['window'], path[1]: proposed_value},
                }

                field_name = '.'.join(path)
            else:
                selection = {**baseline['selection'], path: proposed_value}
                field_name = path

            preparation_document = {**baseline, 'selection': selection}

            with self.subTest(field_name=field_name, proposed_value=proposed_value):
                with patch(
                    'binding._source_access',
                    side_effect=AssertionError('Malformed selection reached source access')
                ):
                    with self.assertRaises(PayloadRejected):
                        decoded = call.input_codec.decode(json.dumps(preparation_document).encode())

                        self.worker.prepare_input(analysis=self.analysis, preparation=decoded)

    def test_selection_codec_keeps_center_and_interval_windows_disjoint(self):
        from provider_core.payload import PayloadRejected

        hosted = HostedContribution(
            contribution=self.worker,
            contribution_type=Inference,
            host='fixture',
            allocation_name='fixture',
            requirements=frozenset(),
        )

        codec = hosted.call(method=Inference.prepare_input).input_codec
        baseline = json.loads(codec.encode(PreparationRequest(self.sources, self.selection('uninspected'))))
        selection_schema = codec.json_schema()

        self.assertIn('CenterWindow', json.dumps(selection_schema))
        self.assertIn('ExplicitWindow', json.dumps(selection_schema))
        self.assertNotIn('interval_quote', json.dumps(selection_schema))

        center_document = {
            **baseline,
            'selection': {
                **baseline['selection'],
                'window': {'center_ppm': 7.25},
            },
        }

        decoded = codec.decode(json.dumps(center_document).encode())

        self.assertIsInstance(decoded.selection.window, CenterWindow)
        self.assertEqual(decoded.selection.window.center_ppm, 7.25)
        explicit = codec.decode(codec.encode(PreparationRequest(self.sources, self.selection('uninspected'))))

        self.assertIsInstance(explicit.selection.window, ExplicitWindow)

        missing_window = object()

        for window in (
            missing_window,
            None,
            {'center_ppm': 7.25, 'ppm_left': 8.0, 'ppm_right': 6.0, 'sampling': 'linear', 'padding_before': 0},
            {'center_ppm': 7.25, 'extra': 'legacy'},
            {'ppm_left': 8.0, 'ppm_right': 6.0, 'sampling': 'linear'},
        ):
            if window is missing_window:
                malformed = {
                    **center_document,
                    'selection': {
                        key: value
                        for (key, value) in center_document['selection'].items()
                        if key != 'window'
                    },
                }
            else:
                malformed = {**center_document, 'selection': {**center_document['selection'], 'window': window}}

            with (
                self.subTest(window=window),
                patch(
                    'binding._source_access',
                    side_effect=AssertionError('Malformed selection reached source access')
                ),
            ):
                with self.assertRaises(PayloadRejected):
                    codec.decode(json.dumps(malformed).encode())

        flat_legacy_window = {
            **baseline,
            'selection': {
                key: value
                for (key, value) in baseline['selection'].items()
                if key != 'window'
            }
            | {
                'ppm_left': 8.0,
                'ppm_right': 6.0,
                'sampling': 'linear',
                'padding_before': 0,
            },
        }

        with self.assertRaises(PayloadRejected):
            codec.decode(json.dumps(flat_legacy_window).encode())

    def test_incomplete_inventory_retains_typed_issues_through_the_sdk_codec(self):
        from nmr_input.inspection import Inventory
        from provider_core.model_feedback import ModelFeedbackBudgetExceeded, UploadDiagnostic, UploadFeedback
        from provider_core.payload import JsonDataclassCodec
        from provider_core.validation.upstream.nmr.v1.upload_response import UploadMember, UploadSet

        archive = io.BytesIO()

        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('valid.nmrium', spectrum_bytes())
            output.writestr('unsupported.nmrium', spectrum_bytes().replace(b'"version": 21', b'"version": 22'))

        self.retain(archive.getvalue())
        inventory = self.inspect()

        self.assertFalse(inventory.complete)
        self.assertEqual(len(inventory.representations), 1)
        self.assertEqual(len(inventory.issues), 1)
        codec = JsonDataclassCodec.for_type(Inventory)
        copied = codec.decode(codec.encode(inventory))

        self.assertEqual(copied.issues[0].diagnostic, inventory.issues[0].diagnostic)
        self.assertEqual(copied.issues[0].source.member, 'unsupported.nmrium')

        uploads = UploadSet(
            self.sources.job_ref,
            (UploadMember('upload:test', 'authored archive', len(archive.getvalue()), None),)
        )

        owner = UploadFeedback(job_ref=self.sources.job_ref, uploads=uploads, maximum_bytes=1)

        with self.assertRaises(ModelFeedbackBudgetExceeded):
            owner.encode(
                codec=JsonDataclassCodec.for_type(Inventory),
                value=inventory,
                sources=('upload:test',),
                diagnostics=(UploadDiagnostic('upload:test', inventory.issues[0].diagnostic),),
            )

        self.assertEqual(len(inventory.representations), 1)

    def test_declarations_import_without_the_scientific_stack(self):
        import_check = subprocess.run(
            [
                sys.executable,
                '-B',
                '-c',
                '''
import sys
class RefuseScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'nmrglue', 'scipy', 'moldetr'}:
            raise AssertionError('Declaration imported science: ' + fullname)
sys.meta_path.insert(0, RefuseScience())
from binding import Inference
from provider_core.scientific import HostedContribution
hosted = HostedContribution(contribution=None, contribution_type=Inference,
                           host='fixture', allocation_name='fixture', requirements=frozenset())
for method in (Inference.inspect_source, Inference.prepare_input, Inference.predict_batch):
    hosted.call(method=method).input_codec.json_schema()
''',
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )

        self.assertEqual(import_check.returncode, 0, import_check.stderr)

    def test_inspection_and_preparation_use_sdk_codecs_and_keep_provenance(self):
        self.retain()

        hosted = HostedContribution(
            contribution=self.worker,
            contribution_type=Inference,
            host='fixture',
            allocation_name='fixture',
            requirements=frozenset(),
        )

        inspect = hosted.call(method=Inference.inspect_source)
        inspection = InspectionRequest(self.sources, 'upload:test')
        decoded = inspect.input_codec.decode(payload=inspect.input_codec.encode(inspection))
        inventory_result = self.worker.inspect_source(analysis=self.analysis, inspection=decoded)
        inventory_result = inspect.result_codec.decode(payload=inspect.result_codec.encode(inventory_result))
        (representation,) = inventory_result.representations

        self.assertTrue(inventory_result.complete)

        preparation_call = hosted.call(method=Inference.prepare_input)
        selection = self.selection(representation.id, noise_seed=17, noise_frac=0.02, threshold=0.9)
        preparation = PreparationRequest(self.sources, selection)
        decoded = preparation_call.input_codec.decode(payload=preparation_call.input_codec.encode(preparation))
        prepared_input = self.worker.prepare_input(analysis=self.analysis, preparation=decoded)

        prepared_input = preparation_call.result_codec.decode(
            payload=preparation_call.result_codec.encode(prepared_input)
        ).outcome

        grid = 3.0 - np.arange(6144) / (400.0 * 5.12)
        expected = np.where(grid >= 2, 6 - 2 * grid, np.where(grid >= 1, 2 * grid - 2, 1 - grid))

        np.testing.assert_allclose(prepared_input.prediction_input.amplitudes, expected, atol=1e-14)

        self.assertEqual(
            (
                prepared_input.prediction_input.noise_seed,
                prepared_input.prediction_input.noise_frac,
                prepared_input.prediction_input.threshold,
            ),
            (17, 0.02, 0.9),
        )

        self.assertEqual(
            prepared_input.provenance['sources'],
            [
                {
                    'source': {'upload_ref': 'upload:test', 'member': None},
                    'sha256': self.receipts['upload:test'].content_hash,
                }
            ],
        )

        self.assertEqual(prepared_input.provenance['window']['frequency_mhz'], 400.0)
        self.assertEqual({source_path.name for source_path in self.directory.iterdir()}, {'source'})

    def test_exact_archive_member_and_successive_inspections_keep_choices(self):
        archive = io.BytesIO()

        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('experiment/spectrum.nmrium', spectrum_bytes())
            output.writestr('other/spectrum.nmrium', spectrum_bytes(nucleus='13C'))

        self.retain(archive.getvalue())
        (first,) = self.inspect(member='experiment/spectrum.nmrium').representations
        (other,) = self.inspect(member='other/spectrum.nmrium').representations

        self.assertEqual(other.metadata['nucleus'], '13C')
        prepared = self.prepare_selection(first.id)

        self.assertEqual(len(prepared.prediction_input.amplitudes), 6144)
        self.assertEqual(prepared.provenance['sources'][0]['source']['member'], 'experiment/spectrum.nmrium')

    def test_s10_preparation_preserves_measured_amplitudes(self):
        with np.load('/reference/roi_S10_example.npz', allow_pickle=False) as archive:
            (axis, intensities) = (archive['ppm_axis_padded'], np.real(archive['spectrum_padded']))

        self.retain(spectrum_bytes(axis, intensities))
        (representation,) = self.inspect().representations

        prepared = self.prepare_selection(
            representation.id,
            sampling='as_stored',
            frequency_mhz=500.13,
            ppm_left=float(axis[0]),
            ppm_right=float(axis[-1]),
        )

        np.testing.assert_array_equal(prepared.prediction_input.amplitudes, intensities)

    def test_parser_scratch_is_removed_without_deleting_uploads(self):
        self.retain()
        from nmr_input.session import InputSession

        discover = InputSession.discover
        directories = []

        def observe(session, access, context, source):
            directories.append(access.directory)
            (access.directory / 'parser-scratch').write_bytes(b'scratch')

            return discover(session, access, context, source)

        with patch.object(InputSession, 'discover', observe):
            self.inspect()

        self.assertTrue((self.directory / 'source').is_file())
        self.assertTrue(all(not scratch_directory.exists() for scratch_directory in directories))
