"""Inspection identities lead to calibrated prediction inputs with provenance."""

import io
import subprocess
import sys
from unittest.mock import patch
import zipfile

import numpy as np
from provider_core.scientific import HostedContribution

from binding import Inference
from input_fixtures import InputBindingCase, spectrum_bytes
from wire import InspectionRequest, PreparationRequest


class InputBindingNormativeTests(InputBindingCase):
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
        if fullname.split('.')[0] in {'torch', 'numpy', 'nmr_input', 'moldetr'}:
            raise AssertionError('Declaration imported science: ' + fullname)
sys.meta_path.insert(0, RefuseScience())
from binding import Inference
from provider_core.scientific import HostedContribution
hosted = HostedContribution(contribution=None, contribution_type=Inference,
                           host='fixture', allocation_name='fixture', requirements=frozenset())
for method in (Inference.inspect_source, Inference.prepare_input, Inference.predict_batch):
    hosted.call(method=method).input_codec.json_schema()
'''
            ],
            capture_output=True,
            text=True,
            timeout=15
        )

        self.assertEqual(import_check.returncode, 0, import_check.stderr)

    def test_inspection_and_preparation_use_sdk_codecs_and_keep_provenance(self):
        self.retain()

        hosted = HostedContribution(
            contribution=self.worker,
            contribution_type=Inference,
            host='fixture',
            allocation_name='fixture',
            requirements=frozenset()
        )

        inspect = hosted.call(method=Inference.inspect_source)
        inspection = InspectionRequest(self.sources, 'upload:test')
        decoded = inspect.input_codec.decode(payload=inspect.input_codec.encode(inspection))
        inventory_result = self.worker.inspect_source(analysis=self.analysis, inspection=decoded)
        inventory_result = inspect.result_codec.decode(payload=inspect.result_codec.encode(inventory_result))
        (representation,) = inventory_result.inventory['representations']

        self.assertTrue(inventory_result.inventory['complete'])

        preparation_call = hosted.call(method=Inference.prepare_input)
        selection = self.selection(representation['id'], noise_seed=17, noise_frac=.02, threshold=.9)
        preparation = PreparationRequest(self.sources, selection)
        decoded = preparation_call.input_codec.decode(payload=preparation_call.input_codec.encode(preparation))
        prepared_input = self.worker.prepare_input(analysis=self.analysis, preparation=decoded)
        prepared_input = preparation_call.result_codec.decode(payload=preparation_call.result_codec.encode(prepared_input))
        grid = 3. - np.arange(6144) / (400. * 5.12)
        expected = np.where(grid >= 2, 6 - 2 * grid, np.where(grid >= 1, 2 * grid - 2, 1 - grid))

        np.testing.assert_allclose(prepared_input.prediction_input.amplitudes, expected, atol=1e-14)
        self.assertEqual((prepared_input.prediction_input.noise_seed, prepared_input.prediction_input.noise_frac, prepared_input.prediction_input.threshold), (17, .02, .9))

        self.assertEqual(
            prepared_input.provenance['sources'],
            [
                {
                    'source': {'upload_ref': 'upload:test', 'member': None},
                    'sha256': self.sources.receipts['upload:test'].content_hash,
                }
            ]
        )

        self.assertEqual(prepared_input.provenance['window']['frequency_mhz'], 400.)
        self.assertEqual({source_path.name for source_path in self.directory.iterdir()}, {'source'})

    def test_exact_archive_member_and_successive_inspections_keep_choices(self):
        archive = io.BytesIO()

        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('experiment/spectrum.nmrium', spectrum_bytes())
            output.writestr('other/spectrum.nmrium', spectrum_bytes(nucleus='13C'))

        self.retain(archive.getvalue())
        (first,) = self.inspect(member='experiment/spectrum.nmrium').inventory['representations']
        (other,) = self.inspect(member='other/spectrum.nmrium').inventory['representations']

        self.assertEqual(other['metadata']['nucleus'], '13C')
        prepared = self.prepare_selection(first['id'])

        self.assertEqual(len(prepared.prediction_input.amplitudes), 6144)
        self.assertEqual(prepared.provenance['sources'][0]['source']['member'], 'experiment/spectrum.nmrium')

    def test_s10_preparation_preserves_measured_amplitudes(self):
        with np.load('/reference/roi_S10_example.npz', allow_pickle=False) as archive:
            (axis, intensities) = (archive['ppm_axis_padded'], np.real(archive['spectrum_padded']))

        self.retain(spectrum_bytes(axis, intensities))
        (representation,) = self.inspect().inventory['representations']

        prepared = self.prepare_selection(
            representation['id'],
            sampling='as_stored',
            frequency_mhz=500.13,
            ppm_left=float(axis[0]),
            ppm_right=float(axis[-1])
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
