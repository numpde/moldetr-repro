"""Coordinate checkout image use and own disposable build/resolver scratch."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def temporary_run_directory(root: Path, kind: str):
    """Remove this run's scratch on normal exit or exception."""
    parent = root / 'tmp' / kind
    parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix='run-', dir=parent) as name:
        directory = Path(name)
        directory.chmod(0o755)
        yield directory


@contextmanager
def checkout_image_lease(root: Path, *, exclusive: bool):
    """Keep build publication apart from deployment, using the existing root inode."""
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Cannot change checkout images or services: another build or deployment is active; retry after it finishes") from error
        yield
    finally:
        os.close(descriptor)
