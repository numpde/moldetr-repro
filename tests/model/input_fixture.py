from contextlib import contextmanager
import pathlib
import os
import sys
import time

import binding
from job_input_fixtures import InputOnlyInference


def construct(*, startup):
    if not ('torch' not in sys.modules):
        raise RuntimeError(f"Cannot start the input reader proof: {'torch' in sys.modules=}; Torch must remain unloaded")

    worker = InputOnlyInference(checkpoint_path='/unused', device='cpu')

    if startup['block']:
        original = binding._source_access
        witness = pathlib.Path(startup['witness'])

        @contextmanager
        def late_read(sources):
            witness.write_text(str(os.getpid()))
            time.sleep(60)

            with original(sources) as access:
                (witness.parent / 'effect').touch()
                yield access

        binding._source_access = late_read

    return worker


if __name__ == '__main__':
    import signal
    from provider_core.process_worker import main

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    main()
