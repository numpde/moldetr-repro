"""Provider-style file receipts for authored and attributed spectrum inputs."""

import hashlib
import json
import pathlib
from tempfile import TemporaryDirectory
import unittest

from provider_core.upload_file import VerifiedUploadFile

from binding import Inference, InputAnalysis
from wire import InspectionRequest, InputSelection, PreparationRequest, UploadSources


def spectrum_bytes(axis=(3., 2., 1., 0.), intensities=(0., 2., 0., 1.), nucleus='1H'):
    spectrum_document = {
        'version': 21,
        'data': {
            'spectra': [
                {
                    'id': 'authored-window',
                    'info': {'nucleus': nucleus, 'dimension': 1, 'isFid': False},
                    'data': {'x': list(axis), 're': list(intensities)},
                }
            ]
        }
    }

    return json.dumps(spectrum_document).encode()


class InputBindingCase(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(TemporaryDirectory())
        self.directory = pathlib.Path(self.temporary)
        self.worker = Inference(checkpoint_path='/unused/model.pth', device='cpu')
        self.analysis = InputAnalysis(contribution=self.worker)

        self.analysis.initialize()
        self.addCleanup(self.analysis.close)
        self.addCleanup(self.worker.close)
        self.sources = UploadSources('job:test', str(self.directory), {}, 1048576, 2097152)

    def retain(self, contents=None, *, ref='upload:test', name='source'):
        contents = spectrum_bytes() if contents is None else contents

        (self.directory / name).write_bytes(contents)

        self.sources.receipts[ref] = VerifiedUploadFile(
            self.sources.job_ref,
            ref,
            len(contents),
            'sha256:' + hashlib.sha256(contents).hexdigest(),
            name,
        )

    def inspect(self, *, ref='upload:test', member=None, analysis=None):
        return self.worker.inspect_source(
            analysis=self.analysis if analysis is None else analysis,
            inspection=InspectionRequest(self.sources, ref, member),
        )

    def selection(self, identity, **changes):
        fields = dict(
            representation_id=identity,
            processing='as_stored',
            ppm_left=3.,
            ppm_right=0.,
            frequency_mhz=400.,
            sampling='linear',
            padding_before=0
        )

        fields.update(changes)

        return InputSelection(**fields)

    def prepare_selection(self, identity, *, analysis=None, **changes):
        return self.worker.prepare_input(
            analysis=self.analysis if analysis is None else analysis,
            preparation=PreparationRequest(self.sources, self.selection(identity, **changes)),
        )
