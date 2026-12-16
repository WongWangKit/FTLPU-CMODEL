"""Hermetic Git fixtures; run with Python 3.10+ from a writable scratch directory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import collect_evidence as audit


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='merge-audit-test-', dir=Path.cwd())
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.git('init', '-q')
        self.write('legacy/model.py', 'def compute():\n    return "old"\n')
        self.write('main.py', 'from legacy.model import compute\nprint(compute())\n')
        self.write('CMakeLists.txt', '# Fixture manifest\n')
        self.base = self.commit('baseline')

    def tearDown(self):
        # TemporaryDirectory owns this verified, task-local isolated tree.
        self.temp.cleanup()

    def git(self, *args):
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
        result = subprocess.run([
            'git', '-c', 'user.name=Audit Fixture', '-c', 'user.email=audit@example.invalid',
            '-c', 'commit.gpgsign=false', '-c', 'core.autocrlf=false',
            '-c', 'core.hooksPath=' + str(self.root / 'no-hooks'),
            '-C', str(self.repo), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        if result.returncode:
            raise RuntimeError(result.stderr.decode('utf-8', 'replace'))
        return result.stdout

    def write(self, name, data):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding='utf-8')

    def commit(self, message):
        self.git('add', '-A')
        self.git('commit', '-q', '-m', message)
        return self.git('rev-parse', 'HEAD').decode().strip()

    def run_py(self, code=None):
        command = [sys.executable, '-B', '-c', code] if code else [sys.executable, '-B', 'main.py']
        return subprocess.check_output(command, cwd=self.repo, text=True).strip()

    def test_isolated_new_test_can_pass_while_production_stays_old(self):
        self.write('rtl/model.py', 'def compute():\n    return "new"\n')
        self.write('test_new.py', 'from rtl.model import compute\nassert compute() == "new"\n')
        head = self.commit('new directory only')
        self.assertEqual(self.run_py('from rtl.model import compute; print(compute())'), 'new')
        self.assertEqual(self.run_py(), 'old')
        report = audit.collect(self.repo, self.base, head)
        self.assertEqual(report['audit_verdict'], 'NOT_EVALUATED')
        self.assertIn(['legacy/model.py', 'rtl/model.py'], report['same_basename_candidates'])
        # Python dotted imports have no basename literal: this must not claim unreachability.
        hint = next(h for h in report['changed_source_reference_hints'] if h['path'] == 'rtl/model.py')
        self.assertEqual(hint['candidate_count'], 0)
        self.assertIn('not reachability proof', hint['note'])

    def test_real_integration_switches_entry_and_removes_old_body(self):
        self.write('rtl/model.py', 'def compute():\n    return "new"\n')
        self.write('main.py', 'from rtl.model import compute\nprint(compute())\n')
        (self.repo / 'legacy/model.py').unlink()
        head = self.commit('replace implementation')
        self.assertEqual(self.run_py(), 'new')
        report = audit.collect(self.repo, self.base, head)
        self.assertFalse(report['same_basename_candidates'])
        self.assertTrue(any(c['path'] == 'legacy/model.py' and c['status'] == 'D'
                            for c in report['changes']))
        self.assertIn('CMakeLists.txt', report['build_and_ci_candidates'])
        self.assertEqual(report['audit_verdict'], 'NOT_EVALUATED')

    def test_committed_snapshot_does_not_silently_read_dirty_files(self):
        self.write('main.py', 'print("committed")\n')
        head = self.commit('committed change')
        self.write('main.py', 'print("dirty")\n')
        self.write('new_untracked.cpp', 'int new_path() { return 7; }\n')
        committed = audit.collect(self.repo, self.base, head)
        working = audit.collect(self.repo, self.base, worktree=True)
        self.assertTrue(committed['scope']['worktree_dirty'])
        self.assertNotEqual(committed['coverage']['file_sha256']['main.py'],
                            working['coverage']['file_sha256']['main.py'])
        self.assertNotIn('new_untracked.cpp', committed['coverage']['file_sha256'])
        self.assertIn({'status': '?', 'path': 'new_untracked.cpp'}, working['changes'])

    def test_worktree_includes_staged_unstaged_and_deleted(self):
        self.write('staged.hpp', '#pragma once\n')
        self.git('add', 'staged.hpp')
        self.write('main.py', 'print("modified")\n')
        (self.repo / 'legacy/model.py').unlink()
        report = audit.collect(self.repo, self.base, worktree=True)
        statuses = {c['path']: c['status'] for c in report['changes']}
        self.assertEqual(statuses['staged.hpp'], 'A')
        self.assertEqual(statuses['main.py'], 'M')
        self.assertEqual(statuses['legacy/model.py'], 'D')

    def test_rename_with_unicode_and_spaces(self):
        self.git('mv', 'legacy/model.py', 'legacy/模型 renamed.py')
        head = self.commit('rename')
        report = audit.collect(self.repo, self.base, head)
        item = next(c for c in report['changes'] if c['status'].startswith('R'))
        self.assertEqual(item['old_path'], 'legacy/model.py')
        self.assertEqual(item['path'], 'legacy/模型 renamed.py')

    def test_exact_copy_is_only_a_candidate(self):
        self.write('other/model.py', (self.repo / 'legacy/model.py').read_text())
        head = self.commit('copy')
        report = audit.collect(self.repo, self.base, head)
        self.assertIn(['legacy/model.py', 'other/model.py'], report['identical_source_candidates'])
        self.assertEqual(report['audit_verdict'], 'NOT_EVALUATED')

    def test_missing_base_fails_instead_of_falling_back(self):
        with self.assertRaisesRegex(RuntimeError, 'Cannot resolve commit'):
            audit.collect(self.repo, 'missing-audit-base', self.base)

    def test_truncation_and_lfs_are_explicit(self):
        self.write('large.cpp', 'x' * 300)
        self.write('lfs.hpp', 'version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 999\n')
        head = self.commit('limited contents')
        report = audit.collect(self.repo, self.base, head, max_file=150)
        reasons = {s['path']: s['reason'] for s in report['coverage']['skipped']}
        self.assertEqual(reasons['large.cpp'], 'scan_size_limit')
        self.assertEqual(reasons['lfs.hpp'], 'lfs_pointer_requires_content')
        self.assertFalse(report['coverage']['collection_complete'])

    def test_cli_report_and_output_protection(self):
        script = str(Path(audit.__file__).resolve())
        cmd = [sys.executable, script, '--repo', str(self.repo), '--base', self.base]
        out = self.root / 'evidence.json'
        first = subprocess.run(cmd + ['--output', str(out)], capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        report = json.loads(out.read_text())
        self.assertEqual(report['audit_verdict'], 'NOT_EVALUATED')
        repeat = subprocess.run(cmd + ['--output', str(out)], capture_output=True, text=True)
        self.assertEqual(repeat.returncode, 2)
        inside = subprocess.run(cmd + ['--output', str(self.repo / 'report.json')], capture_output=True, text=True)
        self.assertEqual(inside.returncode, 2)
        self.assertFalse((self.repo / 'report.json').exists())
        self.assertEqual(self.git('status', '--porcelain').strip(), b'')

    def test_history_catches_round_trip_even_when_net_diff_is_empty(self):
        old = (self.repo / 'legacy/model.py').read_text()
        self.write('legacy/model.py', 'def compute():\n    return "new"\n')
        upgraded = self.commit('upgrade in place')
        self.assertEqual(self.run_py(), 'new')
        self.write('legacy/model.py', old)
        restored = self.commit('later overwrite')
        self.assertEqual(self.run_py(), 'old')
        report = audit.collect(self.repo, self.base, restored)
        self.assertEqual(report['changes'], [])
        hit = next(c for c in report['history']['restoration_candidates']
                   if c['path'] == 'legacy/model.py')
        self.assertEqual(hit['prior_state']['commit'], self.base)
        self.assertEqual(hit['restored_at'], restored)
        self.assertEqual(hit['intermediate_states'][0]['commit'], upgraded)
        self.assertTrue(hit['matches_head_state'])
        self.assertEqual(report['audit_verdict'], 'NOT_EVALUATED')

    def test_history_tracks_entrypoint_switch_back(self):
        old_entry = (self.repo / 'main.py').read_text()
        self.write('rtl/model.py', 'def compute():\n    return "new"\n')
        self.write('main.py', 'from rtl.model import compute\nprint(compute())\n')
        self.commit('switch public entrypoint')
        self.assertEqual(self.run_py(), 'new')
        self.write('main.py', old_entry)
        head = self.commit('restore old interface')
        self.assertEqual(self.run_py(), 'old')
        report = audit.collect(self.repo, self.base, head)
        self.assertTrue(any(c['path'] == 'main.py' for c in report['history']['restoration_candidates']))
        self.assertTrue((self.repo / 'rtl/model.py').exists())

    def test_history_preserves_lineage_across_rename(self):
        old = (self.repo / 'legacy/model.py').read_text()
        self.git('mv', 'legacy/model.py', 'legacy/renamed.py')
        self.commit('rename without changing behavior')
        self.write('legacy/renamed.py', 'def compute():\n    return "new"\n')
        upgraded = self.commit('upgrade renamed implementation')
        self.write('legacy/renamed.py', old)
        head = self.commit('overwrite after rename')
        report = audit.collect(self.repo, self.base, head)
        hit = next(c for c in report['history']['restoration_candidates']
                   if c['path'] == 'legacy/renamed.py')
        timeline = next(t for t in report['history']['file_timelines']
                        if t[0]['path'] == 'legacy/model.py')
        self.assertEqual(timeline[-1]['path'], 'legacy/renamed.py')
        self.assertEqual(hit['intermediate_states'][0]['commit'], upgraded)

    def test_added_then_removed_regression_test_is_visible(self):
        self.write('test_regression.py', 'from legacy.model import compute\nassert compute() == "old"\n')
        self.commit('add behavior check')
        (self.repo / 'test_regression.py').unlink()
        head = self.commit('silently drop check')
        report = audit.collect(self.repo, self.base, head)
        self.assertEqual(report['changes'], [])
        self.assertTrue(any(c['kind'] == 'added_then_removed' and c['path'] == 'test_regression.py'
                            for c in report['history']['restoration_candidates']))

    def test_partial_revert_has_history_but_no_false_exact_claim(self):
        self.write('legacy/model.py', 'def compute():\n    return "new"\n')
        self.commit('upgrade')
        self.write('legacy/model.py', '# Different comment\ndef compute():\n    return "old"\n')
        head = self.commit('partial textual return')
        self.assertEqual(self.run_py(), 'old')
        report = audit.collect(self.repo, self.base, head)
        self.assertFalse(report['history']['restoration_candidates'])
        self.assertEqual(len(report['history']['transitions']), 2)
        self.assertTrue(report['history']['file_timelines'])
        self.assertEqual(report['audit_verdict'], 'NOT_EVALUATED')

    def test_window_expansion_and_already_repaired_event(self):
        old = (self.repo / 'legacy/model.py').read_text()
        new = 'def compute():\n    return "new"\n'
        self.write('legacy/model.py', new)
        self.commit('upgrade')
        self.write('legacy/model.py', old)
        reverted = self.commit('Revert upgrade for review')
        short = audit.collect(self.repo, self.base, reverted, history_depth=1)
        self.assertFalse(short['history']['restoration_candidates'])
        self.assertFalse(short['history']['audit_base_in_window'])
        full = audit.collect(self.repo, self.base, reverted, history_depth=2)
        self.assertTrue(full['history']['restoration_candidates'])
        self.assertEqual(full['audit_verdict'], 'NOT_EVALUATED')
        self.write('legacy/model.py', new)
        head = self.commit('restore upgrade')
        repaired = audit.collect(self.repo, self.base, head)
        earlier = next(c for c in repaired['history']['restoration_candidates'] if c['restored_at'] == reverted)
        self.assertFalse(earlier['matches_head_state'])

    def test_merge_other_parent_change_cannot_disappear_from_evidence(self):
        branch = self.git('symbolic-ref', '--short', 'HEAD').decode().strip()
        self.git('checkout', '-q', '-b', 'new-implementation')
        self.write('legacy/model.py', 'def compute():\n    return "new"\n')
        feature = self.commit('feature branch upgrade')
        self.git('checkout', '-q', branch)
        self.write('other.py', 'value = 1\n')
        main = self.commit('unrelated mainline work')
        self.git('merge', '--no-ff', '--no-commit', 'new-implementation')
        self.git('checkout', main, '--', 'legacy/model.py')
        head = self.commit('merge but retain old implementation')
        self.assertEqual(self.run_py(), 'old')
        report = audit.collect(self.repo, self.base, head)
        other_parent = next(d for d in report['history']['merge_parent_deltas'] if d['parent'] == feature)
        self.assertTrue(any(c['path'] == 'legacy/model.py' for c in other_parent['changes']))
        self.assertFalse(report['history']['restoration_candidates'])

    def test_shallow_history_is_not_reported_as_a_root(self):
        self.write('legacy/model.py', 'def compute():\n    return "new"\n')
        head = self.commit('upgrade')
        # Define a genuine Git shallow boundary in this owned fixture without
        # depending on clone transport or an external shell.
        (self.repo / '.git/shallow').write_text(head + '\n', encoding='ascii')
        self.assertEqual(self.git('rev-list', '--count', 'HEAD').strip(), b'1')
        report = audit.collect(self.repo, head, head)
        self.assertFalse(report['history']['window_complete'])
        self.assertFalse(report['history']['reached_root'])
        self.assertTrue(report['history']['gaps'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
