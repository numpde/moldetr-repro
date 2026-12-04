"""Provider-style file receipts for authored and attributed spectrum inputs."""

import hashlib
import json
import io
import struct
import zipfile
import pathlib
from tempfile import TemporaryDirectory
import unittest

from provider_core.upload_file import UploadFileSet, VerifiedUploadFile

from binding import Inference, InputAnalysis
from wire import ExplicitWindow, InspectionRequest, InputSelection, PreparationRequest


def spectrum_bytes(axis=(3.0, 2.0, 1.0, 0.0), intensities=(0.0, 2.0, 0.0, 1.0), nucleus='1H'):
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
        },
    }

    return json.dumps(spectrum_document).encode()


def bruker_bytes():
    """Author one four-point proton spectrum with explicit Bruker parameters."""

    procs = '\n'.join(
        [
            '##TITLE=Authored MolDeTr test spectrum',
            '##JCAMPDX=5.00',
            '##$SI=4',
            '##$XDIM=4',
            '##$PPARMOD=0',
            '##$BYTORDP=0',
            '##$DTYPP=0',
            '##$NC_proc=0',
            '##$AXNUC=<1H>',
            '##$SF=400',
            '##$SW_p=1200',
            '##$OFFSET=3',
            '##END=',
        ]
    )

    output = io.BytesIO()

    with zipfile.ZipFile(output, 'w') as archive:
        archive.writestr('experiment/pdata/1/procs', procs)
        archive.writestr('experiment/pdata/1/1r', struct.pack('<4i', 0, 2, 0, 1))

    return output.getvalue()


class InputBindingCase(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(TemporaryDirectory())
        self.directory = pathlib.Path(self.temporary)
        self.worker = Inference(checkpoint_path='/unused/model.pth', device='cpu')
        self.analysis = InputAnalysis(contribution=self.worker)

        self.analysis.initialize()
        self.addCleanup(self.analysis.close)
        self.addCleanup(self.worker.close)
        self.receipts = {}
        self.maximum_total_bytes = 2097152

    @property
    def sources(self):
        return UploadFileSet(
            'job:test',
            str(self.directory),
            tuple(self.receipts.values()),
            1048576,
            self.maximum_total_bytes
        )

    def retain(self, contents=None, *, ref='upload:test', name='source'):
        contents = spectrum_bytes() if contents is None else contents

        (self.directory / name).write_bytes(contents)

        self.receipts[ref] = VerifiedUploadFile(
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
            frequency_mhz=400.0,
            window=ExplicitWindow(ppm_left=3.0, ppm_right=0.0, sampling='linear', padding_before=0),
        )

        window_fields = {
            'ppm_left': 3.0,
            'ppm_right': 0.0,
            'sampling': 'linear',
            'padding_before': 0,
        }

        for (name, value) in tuple(changes.items()):
            if name in window_fields:
                window_fields[name] = changes.pop(name)

        fields.update(changes)
        fields['window'] = ExplicitWindow(**window_fields)

        return InputSelection(**fields)

    def prepare_selection(self, identity, *, analysis=None, **changes):
        return self.worker.prepare_input(
            analysis=self.analysis if analysis is None else analysis,
            preparation=PreparationRequest(self.sources, self.selection(identity, **changes)),
        ).outcome
