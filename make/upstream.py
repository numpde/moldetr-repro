"""Initialize the pinned upstream checkout from a verified local Git bundle."""

import argparse
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

# The worker image copies only this scientific source Gitlink; do not generalize this command to arbitrary submodules.
SUBMODULE_PATH = 'model/upstream'


def git(checkout_root: Path, *git_arguments: str, require_success: bool = True) -> subprocess.CompletedProcess[str]:
    """Run Git without a shell and retain its diagnostic on failure."""

    # Ambient Git selectors can redirect even `git -C` into another checkout.
    process_environment = {
        environment_name: environment_value
        for (environment_name, environment_value) in os.environ.items()
        if not environment_name.startswith('GIT_')
    }

    completed_git_process = subprocess.run(
        ['git', '-C', str(checkout_root), *git_arguments],
        env=process_environment,
        capture_output=True,
        text=True,
        check=False,
    )

    if require_success and completed_git_process.returncode:
        failure_reason = (
            completed_git_process.stderr.strip() or
            completed_git_process.stdout.strip() or
            (f'exit status {completed_git_process.returncode}')
        )

        raise RuntimeError(f'Git {git_arguments[0]} failed: {failure_reason}')

    return completed_git_process


def submodule_pin(checkout_root: Path) -> tuple[str, str]:
    """Read this workflow's unique committed Gitlink and .gitmodules entry."""
    pinned = git(checkout_root, 'rev-parse', f'HEAD:{SUBMODULE_PATH}').stdout.strip()
    indexed = git(checkout_root, 'rev-parse', f':{SUBMODULE_PATH}').stdout.strip()

    module_declaration_changes = git(
        checkout_root,
        'diff',
        '--quiet',
        'HEAD',
        '--',
        '.gitmodules',
        require_success=False,
    )

    if module_declaration_changes.returncode:
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: preserve the committed .gitmodules declaration')

    module_rows = git(
        checkout_root,
        'config',
        '-f',
        '.gitmodules',
        '--get-regexp',
        r'^submodule\..*\.path$',
    ).stdout.splitlines()

    matching = [
        module_path_setting.split(maxsplit=1)
        for module_path_setting in module_rows
        if module_path_setting.split(maxsplit=1)[-1] == SUBMODULE_PATH
    ]

    if (re.fullmatch(r'[0-9a-f]{40}', pinned) is None) or (indexed != pinned) or (len(matching) != 1):
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: committed Gitlink, index and .gitmodules must agree')

    module_name = matching[0][0].removeprefix('submodule.').removesuffix('.path')

    return (module_name, pinned)


def verify_bundle(*, checkout_root: Path, bundle_path: Path, pinned_commit_id: str) -> None:
    """Verify the bundle and pinned object before changing submodule state."""

    try:
        bundle_metadata = bundle_path.lstat()
    except OSError as bundle_stat_error:
        raise ValueError(
            f'Cannot read upstream bundle {bundle_path}: {bundle_stat_error.strerror}'
        ) from bundle_stat_error

    if not stat.S_ISREG(bundle_metadata.st_mode):
        raise ValueError(f'Cannot use upstream bundle {bundle_path}: it must be a regular non-symlink file')

    object_format = git(checkout_root, 'rev-parse', '--show-object-format').stdout.strip()

    with tempfile.TemporaryDirectory(prefix='mol-upstream-bundle-') as bundle_verification_directory:
        bundle_inspection_repo = Path(bundle_verification_directory)

        git(bundle_inspection_repo, 'init', '--bare', '--quiet', f'--object-format={object_format}')
        git(bundle_inspection_repo, 'bundle', 'verify', str(bundle_path))
        git(bundle_inspection_repo, 'fetch', '--quiet', '--no-tags', str(bundle_path), 'HEAD')
        git(bundle_inspection_repo, 'cat-file', '-e', f'{pinned_commit_id}^{{commit}}')


def protect_existing_checkout(checkout_root: Path, module_name: str) -> str | None:
    """Return the clean checkout commit without replacing user-owned files."""
    upstream_worktree = checkout_root / SUBMODULE_PATH

    if (checkout_root / 'model').is_symlink():
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: preserve the existing symlinked parent directory')

    if upstream_worktree.is_symlink():
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: the existing path is a symlink')

    if not upstream_worktree.exists():
        return None

    if not upstream_worktree.is_dir():
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: the existing path is not a directory')

    try:
        has_entries = (next(upstream_worktree.iterdir(), None) is not None)
    except OSError as submodule_path_error:
        raise ValueError(f'Cannot inspect {SUBMODULE_PATH}: {submodule_path_error.strerror}') from submodule_path_error

    if not has_entries:
        return None

    top = git(upstream_worktree, 'rev-parse', '--show-toplevel', require_success=False)

    if top.returncode or (Path(top.stdout.strip()).resolve() != upstream_worktree.resolve()):
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: the existing directory is not an initialized submodule')

    registered_git_directory = git(
        checkout_root,
        'rev-parse',
        '--path-format=absolute',
        '--git-path',
        f'modules/{module_name}',
    ).stdout.strip()

    actual_git_directory = git(upstream_worktree, 'rev-parse', '--absolute-git-dir').stdout.strip()

    if Path(actual_git_directory).resolve() != Path(registered_git_directory).resolve():
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: preserve the unrelated existing Git repository')

    current_commit_id = git(upstream_worktree, 'rev-parse', 'HEAD').stdout.strip()
    worktree_status = git(upstream_worktree, 'status', '--porcelain', '--untracked-files=all').stdout

    if worktree_status:
        raise ValueError(f'Cannot initialize {SUBMODULE_PATH}: preserve the existing modified checkout')

    return current_commit_id


def initialize(*, checkout_root: Path, bundle_path: Path) -> None:
    """Use a verified local bundle while leaving the canonical remote configured."""
    checkout_root = checkout_root.resolve(strict=True)
    bundle_path = bundle_path.expanduser().absolute()
    (module_name, pinned_commit_id) = submodule_pin(checkout_root)

    verify_bundle(checkout_root=checkout_root, bundle_path=bundle_path, pinned_commit_id=pinned_commit_id)
    existing_commit_id = protect_existing_checkout(checkout_root, module_name)

    git(checkout_root, 'submodule', 'sync', '--', SUBMODULE_PATH)
    git(checkout_root, 'submodule', 'init', '--', SUBMODULE_PATH)
    upstream_worktree = checkout_root / SUBMODULE_PATH

    if existing_commit_id is None:
        git(checkout_root, 'config', f'submodule.{module_name}.url', str(bundle_path))
    else:
        git(upstream_worktree, 'remote', 'set-url', 'origin', str(bundle_path))

    try:
        git(
            checkout_root,
            '-c',
            'protocol.file.allow=always',
            'submodule',
            'update',
            '--init',
            '--checkout',
            '--depth',
            '1',
            '--',
            SUBMODULE_PATH,
        )
    except (OSError, RuntimeError) as initialization_error:
        try:
            git(checkout_root, 'submodule', 'sync', '--', SUBMODULE_PATH)
        except (OSError, RuntimeError) as sync_error:
            raise RuntimeError(
                f'Upstream initialization failed and canonical remote restoration also failed: {sync_error}'
            ) from initialization_error

        raise

    git(checkout_root, 'submodule', 'sync', '--', SUBMODULE_PATH)

    upstream_worktree = checkout_root / SUBMODULE_PATH
    checked_out_commit = git(upstream_worktree, 'rev-parse', 'HEAD').stdout.strip()
    worktree_status = git(upstream_worktree, 'status', '--porcelain', '--untracked-files=all').stdout

    if (checked_out_commit != pinned_commit_id) or worktree_status:
        raise RuntimeError(f'Upstream bundle checkout did not produce the clean pinned commit {pinned_commit_id}')


def initialize_existing(*, checkout_root: Path) -> None:
    """Accept the already initialized exact checkout; never fetch implicitly."""
    checkout_root = checkout_root.resolve(strict=True)
    (module_name, pinned_commit_id) = submodule_pin(checkout_root)
    existing_commit_id = protect_existing_checkout(checkout_root, module_name)

    if existing_commit_id != pinned_commit_id:
        raise ValueError(f'UPSTREAM_BUNDLE is required to initialize or advance {SUBMODULE_PATH}; refusing an implicit network fetch')

    git(checkout_root, 'submodule', 'sync', '--', SUBMODULE_PATH)


def main() -> int:
    """Initialize from a bundle or verify the already initialized local checkout."""
    command_line_parser = argparse.ArgumentParser(description=__doc__)

    command_line_parser.add_argument('--root', type=Path, required=True)
    source_input = command_line_parser.add_mutually_exclusive_group(required=True)

    source_input.add_argument('--bundle', type=Path)
    source_input.add_argument('--local-only', action='store_true')
    parsed_arguments = command_line_parser.parse_args()

    try:
        if parsed_arguments.local_only:
            initialize_existing(checkout_root=parsed_arguments.root)
        else:
            initialize(checkout_root=parsed_arguments.root, bundle_path=parsed_arguments.bundle)
    except (OSError, ValueError, RuntimeError) as initialization_error:
        sys.stderr.write(f'{initialization_error}\n')

        return 2

    sys.stdout.write(f'Upstream {SUBMODULE_PATH} matches the committed Gitlink.\n')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
