"""Offline upstream initialization preserves the committed Gitlink and local edits."""

import subprocess
from pathlib import Path
from unittest.mock import patch

from make.upstream import initialize, initialize_existing
from operator_fixtures import OperatorFixture, ROOT


class UpstreamBundleTests(OperatorFixture):
    """Exercise bundle initialization with isolated native Git repositories."""

    def git(self, fixture_repository: Path, *git_arguments: str) -> subprocess.CompletedProcess[str]:
        """Run Git within a private test repository."""

        return subprocess.run(
            ['git', '-C', str(fixture_repository), *git_arguments],
            capture_output=True,
            text=True,
            check=True,
        )

    def source_repository(self, fixture_repository: Path, file_contents: str) -> str:
        """Create one committed source tree and return its commit."""
        fixture_repository.mkdir()
        self.git(fixture_repository, 'init', '-q')
        self.git(fixture_repository, 'config', 'user.name', 'Fixture')
        self.git(fixture_repository, 'config', 'user.email', 'fixture@example.invalid')
        (fixture_repository / 'payload.txt').write_text(file_contents)
        self.git(fixture_repository, 'add', 'payload.txt')
        self.git(fixture_repository, 'commit', '-qm', 'source')

        return self.git(fixture_repository, 'rev-parse', 'HEAD').stdout.strip()

    def superproject(self, fixture_repository: Path, pinned_commit: str) -> None:
        """Commit the fixed submodule declaration and source Gitlink."""
        fixture_repository.mkdir()
        self.git(fixture_repository, 'init', '-q')
        self.git(fixture_repository, 'config', 'user.name', 'Fixture')
        self.git(fixture_repository, 'config', 'user.email', 'fixture@example.invalid')

        (fixture_repository / '.gitmodules').write_text(
            '[submodule "moldetr-upstream"]\n'
            '\tpath = model/upstream\n'
            '\turl = https://example.invalid/upstream.git\n'
        )

        self.git(fixture_repository, 'add', '.gitmodules')
        self.git(fixture_repository, 'update-index', '--add', '--cacheinfo', f'160000,{pinned_commit},model/upstream')
        self.git(fixture_repository, 'commit', '-qm', 'pin source')

    def create_bundle(self, *, source_repository: Path, bundle_file: Path) -> None:
        """Export the source repository's committed branch tip."""
        self.git(source_repository, 'bundle', 'create', str(bundle_file), 'HEAD')

    def test_verified_bundle_checks_out_exact_gitlink_and_restores_canonical_remote(self) -> None:
        """Checkout matches the Gitlink and retains the canonical origin."""
        source_repository = self.directory / 'source'
        pinned_commit = self.source_repository(source_repository, 'qualified source\n')
        bundle_file = self.directory / 'upstream.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=bundle_file)
        superproject = self.directory / 'parent'

        self.superproject(superproject, pinned_commit)

        initialize(checkout_root=superproject, bundle_path=bundle_file)

        upstream_worktree = superproject / 'model/upstream'

        self.assertEqual(pinned_commit, self.git(upstream_worktree, 'rev-parse', 'HEAD').stdout.strip())
        self.assertEqual('qualified source\n', (upstream_worktree / 'payload.txt').read_text())

        self.assertEqual(
            'https://example.invalid/upstream.git',
            self.git(upstream_worktree, 'remote', 'get-url', 'origin').stdout.strip(),
        )

        self.assertEqual('', self.git(upstream_worktree, 'status', '--porcelain').stdout)

    def test_bundle_without_pinned_commit_is_rejected_before_submodule_state_changes(self) -> None:
        """Reject the wrong pinned object before changing Git configuration."""
        source_repository = self.directory / 'source'

        self.source_repository(source_repository, 'different source\n')
        bundle_file = self.directory / 'wrong.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=bundle_file)
        superproject = self.directory / 'parent'

        self.superproject(superproject, '1' * 40)
        config_before = (superproject / '.git/config').read_bytes()

        with self.assertRaisesRegex(RuntimeError, 'Not a valid object name'):
            initialize(checkout_root=superproject, bundle_path=bundle_file)

        self.assertFalse((superproject / 'model/upstream').exists())
        self.assertEqual(config_before, (superproject / '.git/config').read_bytes())

    def test_nonregular_bundle_and_uninitialized_nonempty_path_are_preserved(self) -> None:
        """Reject a bundle symlink and preserve unrelated directory contents."""
        source_repository = self.directory / 'source'
        pinned_commit = self.source_repository(source_repository, 'qualified source\n')
        bundle_file = self.directory / 'upstream.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=bundle_file)
        superproject = self.directory / 'parent'

        self.superproject(superproject, pinned_commit)
        upstream_worktree = superproject / 'model/upstream'

        upstream_worktree.mkdir(parents=True)
        user_file = upstream_worktree / 'user.txt'

        user_file.write_text('keep me\n')

        with self.assertRaisesRegex(ValueError, 'not an initialized submodule'):
            initialize(checkout_root=superproject, bundle_path=bundle_file)

        self.assertEqual('keep me\n', user_file.read_text())
        bundle_symlink = self.directory / 'bundle-link'

        bundle_symlink.symlink_to(bundle_file)

        with self.assertRaisesRegex(ValueError, 'regular non-symlink file'):
            initialize(checkout_root=superproject, bundle_path=bundle_symlink)

    def test_modified_initialized_checkout_is_preserved(self) -> None:
        """Refuse to replace an initialized submodule with local edits."""
        source_repository = self.directory / 'source'
        pinned_commit = self.source_repository(source_repository, 'qualified source\n')
        bundle_file = self.directory / 'upstream.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=bundle_file)
        superproject = self.directory / 'parent'

        self.superproject(superproject, pinned_commit)
        initialize(checkout_root=superproject, bundle_path=bundle_file)
        local_edit = superproject / 'model/upstream/user-edit.txt'

        local_edit.write_text('preserve this change\n')

        with self.assertRaisesRegex(ValueError, 'preserve the existing'):
            initialize(checkout_root=superproject, bundle_path=bundle_file)

        self.assertEqual('preserve this change\n', local_edit.read_text())
        self.assertEqual(pinned_commit, self.git(superproject / 'model/upstream', 'rev-parse', 'HEAD').stdout.strip())

    def test_clean_unrelated_repository_at_submodule_path_is_preserved(self) -> None:
        """Do not rewrite an unrelated repository's origin as a bundle source."""
        source_repository = self.directory / 'source'
        pinned_commit = self.source_repository(source_repository, 'qualified source\n')
        bundle_file = self.directory / 'upstream.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=bundle_file)
        superproject = self.directory / 'parent'

        self.superproject(superproject, pinned_commit)
        unrelated_repository = superproject / 'model/upstream'

        unrelated_repository.mkdir(parents=True)
        self.git(unrelated_repository, 'init', '-q')
        self.git(unrelated_repository, 'config', 'user.name', 'Fixture')
        self.git(unrelated_repository, 'config', 'user.email', 'fixture@example.invalid')
        (unrelated_repository / 'unrelated.txt').write_text('leave this repository alone\n')
        self.git(unrelated_repository, 'add', 'unrelated.txt')
        self.git(unrelated_repository, 'commit', '-qm', 'unrelated repository')
        sentinel_origin = 'https://example.invalid/user-owned.git'

        self.git(unrelated_repository, 'remote', 'add', 'origin', sentinel_origin)
        unrelated_commit = self.git(unrelated_repository, 'rev-parse', 'HEAD').stdout.strip()

        with self.assertRaisesRegex(ValueError, 'unrelated existing Git repository'):
            initialize(checkout_root=superproject, bundle_path=bundle_file)

        self.assertEqual(sentinel_origin, self.git(unrelated_repository, 'remote', 'get-url', 'origin').stdout.strip())
        self.assertEqual(unrelated_commit, self.git(unrelated_repository, 'rev-parse', 'HEAD').stdout.strip())
        self.assertEqual('leave this repository alone\n', (unrelated_repository / 'unrelated.txt').read_text())

    def test_uncommitted_submodule_url_change_is_refused_before_sync(self) -> None:
        """Do not persist a worktree-only .gitmodules URL override."""
        source_repository = self.directory / 'source'
        pinned_commit = self.source_repository(source_repository, 'qualified source\n')
        bundle_file = self.directory / 'upstream.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=bundle_file)
        superproject = self.directory / 'parent'

        self.superproject(superproject, pinned_commit)
        initialize(checkout_root=superproject, bundle_path=bundle_file)
        modules_file = superproject / '.gitmodules'

        modified_modules = (
            modules_file
            .read_text()
            .replace(
                'https://example.invalid/upstream.git',
                'https://example.invalid/user-edit.git',
            )
        )

        modules_file.write_text(modified_modules)
        config_before = (superproject / '.git/config').read_bytes()
        upstream_worktree = superproject / 'model/upstream'

        with self.assertRaisesRegex(ValueError, 'preserve the committed .gitmodules declaration'):
            initialize(checkout_root=superproject, bundle_path=bundle_file)

        self.assertEqual(config_before, (superproject / '.git/config').read_bytes())
        self.assertEqual(modified_modules, modules_file.read_text())

        self.assertEqual(
            'https://example.invalid/upstream.git',
            self.git(upstream_worktree, 'remote', 'get-url', 'origin').stdout.strip(),
        )

    def test_clean_existing_checkout_advances_to_a_new_committed_gitlink(self) -> None:
        """A newly committed pin authorizes updating an old clean checkout."""
        source_repository = self.directory / 'source'
        old_commit = self.source_repository(source_repository, 'old source\n')
        old_bundle = self.directory / 'old.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=old_bundle)
        superproject = self.directory / 'parent'

        self.superproject(superproject, old_commit)
        initialize(checkout_root=superproject, bundle_path=old_bundle)
        (source_repository / 'payload.txt').write_text('new source\n')
        self.git(source_repository, 'add', 'payload.txt')
        self.git(source_repository, 'commit', '-qm', 'new source')
        new_commit = self.git(source_repository, 'rev-parse', 'HEAD').stdout.strip()
        new_bundle = self.directory / 'new.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=new_bundle)
        self.git(superproject, 'update-index', '--cacheinfo', f'160000,{new_commit},model/upstream')
        self.git(superproject, 'commit', '-qm', 'advance source pin')

        with self.assertRaisesRegex(ValueError, 'refusing an implicit network fetch'):
            initialize_existing(checkout_root=superproject)

        upstream_worktree = superproject / 'model/upstream'

        self.assertEqual(old_commit, self.git(upstream_worktree, 'rev-parse', 'HEAD').stdout.strip())

        self.assertEqual(
            'https://example.invalid/upstream.git',
            self.git(upstream_worktree, 'remote', 'get-url', 'origin').stdout.strip(),
        )

        initialize(checkout_root=superproject, bundle_path=new_bundle)

        self.assertEqual(new_commit, self.git(upstream_worktree, 'rev-parse', 'HEAD').stdout.strip())
        self.assertEqual('new source\n', (upstream_worktree / 'payload.txt').read_text())

        self.assertEqual(
            'https://example.invalid/upstream.git',
            self.git(upstream_worktree, 'remote', 'get-url', 'origin').stdout.strip(),
        )

    def test_local_only_path_refuses_to_fetch_for_an_uninitialized_checkout(self) -> None:
        """An absent bundle never falls back to unrouted network Git."""
        source_repository = self.directory / 'source'
        pinned_commit = self.source_repository(source_repository, 'qualified source\n')
        superproject = self.directory / 'parent'

        self.superproject(superproject, pinned_commit)
        config_before = (superproject / '.git/config').read_bytes()

        with self.assertRaisesRegex(ValueError, 'refusing an implicit network fetch'):
            initialize_existing(checkout_root=superproject)

        self.assertFalse((superproject / 'model/upstream').exists())
        self.assertEqual(config_before, (superproject / '.git/config').read_bytes())

    def test_ambient_git_repository_selectors_cannot_redirect_bundle_verification(self) -> None:
        """Bundle verification stays scoped to its temporary repository."""
        source_repository = self.directory / 'source'
        pinned_commit = self.source_repository(source_repository, 'qualified source\n')
        bundle_file = self.directory / 'upstream.bundle'

        self.create_bundle(source_repository=source_repository, bundle_file=bundle_file)
        superproject = self.directory / 'parent'

        self.superproject(superproject, pinned_commit)
        sentinel_repository = self.directory / 'sentinel'
        sentinel_commit = self.source_repository(sentinel_repository, 'untouched sentinel\n')

        with patch.dict(
            'os.environ',
            {
                'GIT_DIR': str(sentinel_repository / '.git'),
                'GIT_WORK_TREE': str(sentinel_repository),
            },
        ):
            initialize(checkout_root=superproject, bundle_path=bundle_file)

        self.assertEqual(sentinel_commit, self.git(sentinel_repository, 'rev-parse', 'HEAD').stdout.strip())
        self.assertEqual('', self.git(sentinel_repository, 'status', '--porcelain').stdout)

    def test_make_without_explicit_bundle_is_local_only_even_with_ambient_value(self) -> None:
        """An environment value cannot select the bundle or network behavior."""
        make_result = self.run_make('upstream/init', UPSTREAM_BUNDLE='/ambient/source.bundle')

        self.assertEqual(0, make_result.returncode, make_result.stdout + make_result.stderr)

        self.assertEqual(
            ['-B', '-m', 'make.upstream', '--root', str(ROOT), '--local-only'],
            self.python_arguments(),
        )

    def test_make_forwards_explicit_bundle_as_one_literal_argument(self) -> None:
        """Keep command-line metacharacters in the bundle path inert."""
        bundle_literal = '-public source/cache.bundle;$(touch SHOULD_NOT_EXIST)'

        make_result = self.run_make('upstream/init', 'UPSTREAM_BUNDLE=' + bundle_literal)

        self.assertEqual(0, make_result.returncode, make_result.stdout + make_result.stderr)

        self.assertEqual(
            ['-B', '-m', 'make.upstream', '--root', str(ROOT), '--bundle=' + bundle_literal],
            self.python_arguments(),
        )

        self.assertEqual([], self.calls())
        self.assertFalse((self.directory / 'SHOULD_NOT_EXIST').exists())
