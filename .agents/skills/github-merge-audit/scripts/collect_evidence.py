#!/usr/bin/env python3
"""Read-only Git snapshot inventory. Collection success is NEVER an audit PASS."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

SOURCE_EXT = {'.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx', '.ipp',
              '.sv', '.svh', '.v', '.vh', '.vhd', '.vhdl', '.py', '.rs', '.go',
              '.js', '.jsx', '.ts', '.tsx', '.java', '.cs', '.m', '.mm'}
BUILD_NAMES = {'CMakeLists.txt', 'Makefile', 'makefile', 'GNUmakefile', 'meson.build',
               'BUILD', 'BUILD.bazel', 'WORKSPACE', 'Cargo.toml', 'package.json',
               'pyproject.toml', 'setup.py', 'setup.cfg'}
BUILD_EXT = {'.f', '.flist', '.cmake', '.mk', '.tcl', '.vcxproj', '.sbt'}
CONFIG_EXT = {'.json', '.yaml', '.yml', '.toml', '.ini', '.cfg', '.sh', '.ps1'}


def git(repo, *args, data=None):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0', GIT_TERMINAL_PROMPT='0',
               GIT_NO_REPLACE_OBJECTS='1')
    result = subprocess.run(['git', '-c', 'core.quotepath=false', '-C', str(repo), *args],
                            input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', 'replace').strip())
    return result.stdout


def decode(raw):
    return raw.decode('utf-8', 'surrogateescape')


def resolve(repo, ref):
    try:
        return decode(git(repo, 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}')).strip()
    except RuntimeError as exc:
        raise RuntimeError(f'Cannot resolve commit {ref!r}. Check the ref and local history '
                           f'(a shallow clone may lack the requested base). {exc}') from exc


def is_source(path):
    return PurePosixPath(path).suffix.lower() in SOURCE_EXT


def is_build(path):
    p = PurePosixPath(path)
    return (p.name in BUILD_NAMES or p.suffix.lower() in BUILD_EXT or
            path.startswith('.github/workflows/'))


def is_history_path(path):
    return is_source(path) or is_build(path) or PurePosixPath(path).suffix.lower() in CONFIG_EXT


def parse_changes(raw):
    parts = raw.split(b'\0')
    changes, i = [], 0
    while i < len(parts) and parts[i]:
        status = decode(parts[i])
        i += 1
        first = decode(parts[i])
        i += 1
        item = {'status': status, 'path': first}
        if status.startswith(('R', 'C')):
            item = {'status': status, 'old_path': first, 'path': decode(parts[i])}
            i += 1
        changes.append(item)
    return changes


def tree_entries(repo, sha):
    result = {}
    for entry in git(repo, 'ls-tree', '-r', '-l', '-z', '--full-tree', sha).split(b'\0'):
        if not entry:
            continue
        meta, name = entry.split(b'\t', 1)
        mode, kind, oid, size = meta.split()
        result[decode(name)] = {'mode': decode(mode), 'kind': decode(kind),
                              'oid': decode(oid), 'size': int(size) if size != b'-' else 0}
    return result


def load_blobs(repo, entries):
    """One cat-file process, only after size limits have been applied."""
    if not entries:
        return {}
    ids = list(dict.fromkeys(e['oid'] for e in entries.values()))
    raw = git(repo, 'cat-file', '--batch', data=('\n'.join(ids) + '\n').encode('ascii'))
    blobs, pos = {}, 0
    for oid in ids:
        end = raw.index(b'\n', pos)
        header = raw[pos:end].split()
        if len(header) != 3 or header[1] != b'blob':
            raise RuntimeError('Unexpected Git object response')
        size = int(header[2])
        start = end + 1
        blobs[oid] = raw[start:start + size]
        pos = start + size + 1
    return {name: blobs[e['oid']] for name, e in entries.items()}


def history_evidence(repo, head_sha, depth=5):
    """Track first-parent tree states, including A -> B -> A with a zero net diff.

    Blob restoration is only a review candidate, not proof of semantic regression.
    Renames are linked when Git's rename detection supplies a lineage.
    """
    if not 0 <= depth <= 200:
        raise ValueError('history depth must be between 0 and 200')
    result = {'requested_depth': depth, 'head_sha': head_sha, 'includes_worktree': False,
              'order': 'first-parent, oldest to newest', 'commits': [], 'transitions': [],
              'merge_parent_deltas': [], 'file_timelines': [], 'restoration_candidates': [],
              'touched_paths': [], 'gaps': [], 'window_complete': False}
    if depth == 0:
        result['gaps'].append('History collection explicitly disabled')
        return result
    shas = decode(git(repo, 'rev-list', '--first-parent', f'--max-count={depth + 1}', head_sha)).splitlines()
    shas.reverse()
    for sha in shas:
        raw = git(repo, 'cat-file', '-p', sha)
        headers, _, message = raw.partition(b'\n\n')
        parents = [decode(line.split(b' ', 1)[1]) for line in headers.splitlines()
                   if line.startswith(b'parent ')]
        result['commits'].append({'sha': sha, 'parents': parents,
                                  'subject': decode(message.split(b'\n', 1)[0])})
    oldest = result['commits'][0]
    if len(shas) < depth + 1 and oldest['parents']:
        result['gaps'].append('History stopped before the requested depth at a non-root commit; '
                              'a shallow boundary or missing history requires follow-up')
    result['reached_root'] = not oldest['parents']
    result['anchor_sha'] = shas[0]
    result['inspected_transition_count'] = len(shas) - 1
    current, retired, timelines = {}, {}, {}
    touched = set()

    def new_lineage(path, previous_sha):
        key = len(timelines)
        timelines[key] = ([] if previous_sha is None else
                          [{'commit': previous_sha, 'path': path, 'oid': None, 'mode': None}])
        return key

    for index, commit in enumerate(result['commits']):
        sha = commit['sha']
        snapshot = {p: e for p, e in tree_entries(repo, sha).items()
                    if is_history_path(p) and e['kind'] == 'blob'}
        changes = []
        if index:
            previous_sha = shas[index - 1]
            changes = parse_changes(git(repo, 'diff', '--no-ext-diff', '--no-textconv',
                                        '--name-status', '-z', '-M', previous_sha, sha, '--'))
            result['transitions'].append({'before': previous_sha, 'after': sha, 'changes': changes})
            for change in changes:
                touched.add(change['path'])
                if 'old_path' in change:
                    touched.add(change['old_path'])
                if change['status'].startswith('R') and change['old_path'] in current and change['path'] in snapshot:
                    key = current.pop(change['old_path'])
                    retired[change['old_path']] = key
                    current[change['path']] = key
            for parent in commit['parents'][1:]:
                try:
                    delta = parse_changes(git(repo, 'diff', '--no-ext-diff', '--no-textconv',
                                              '--name-status', '-z', '-M', parent, sha, '--'))
                    result['merge_parent_deltas'].append({'merge': sha, 'parent': parent, 'changes': delta})
                    for change in delta:
                        touched.add(change['path'])
                        if 'old_path' in change:
                            touched.add(change['old_path'])
                except RuntimeError as exc:
                    result['gaps'].append(f'Cannot compare merge {sha} with parent {parent}: {exc}')
        for path in list(current):
            if path not in snapshot:
                retired[path] = current.pop(path)
        for path in sorted(snapshot):
            if path not in current:
                key = retired.get(path)
                if key is None or key in current.values():
                    key = new_lineage(path, shas[index - 1] if index else None)
                current[path] = key
        by_key = {key: path for path, key in current.items()}
        for key, states in timelines.items():
            path = by_key.get(key, states[-1]['path'] if states else '')
            entry = snapshot.get(path) if key in by_key else None
            state = {'commit': sha, 'path': path,
                     'oid': entry['oid'] if entry else None, 'mode': entry['mode'] if entry else None}
            if not states or any(states[-1][field] != state[field] for field in ('path', 'oid', 'mode')):
                states.append(state)
    for states in timelines.values():
        if len(states) < 2:
            continue
        result['file_timelines'].append(states)
        seen = {}
        previous_signature = None
        for index, state in enumerate(states):
            signature = (state['mode'], state['oid'])
            if signature in seen and signature != previous_signature:
                prior = seen[signature]
                result['restoration_candidates'].append({
                    'kind': 'restored_prior_file_state' if state['oid'] else 'added_then_removed',
                    'path': state['path'], 'prior_state': states[prior], 'restored_at': state['commit'],
                    'intermediate_states': states[prior + 1:index],
                    'matches_head_state': signature == (states[-1]['mode'], states[-1]['oid']),
                    'note': 'Candidate only: verify behavior, entrypoint selection and rollback authorization.'})
            seen[signature] = index
            previous_signature = signature
    result['touched_paths'] = sorted(touched)
    result['window_complete'] = not result['gaps']
    result['limitations'] = [
        'Only the selected first-parent window; other merge parents have direct deltas, not full branch histories.',
        'Exact blob/mode recurrence misses partial or semantic reversions; inspect every relevant transition.',
        'Renames not recognized by Git require manual symbol and path lineage tracing.',
        'A candidate can be an authorized rollback or already repaired; it is not an automatic FAIL.',
        'Commit messages are evidence to investigate, not authorization or proof of correctness.']
    return result


def collect(repo, base, head=None, worktree=False, max_file=2 * 1024**2, max_total=32 * 1024**2,
            history_depth=5):
    repo = Path(decode(git(repo, 'rev-parse', '--show-toplevel')).strip()).resolve()
    base_sha = resolve(repo, base)
    head_sha = resolve(repo, head or 'HEAD')
    history = history_evidence(repo, head_sha, history_depth)
    history['audit_base_in_window'] = base_sha in {c['sha'] for c in history['commits']}
    changes = parse_changes(git(repo, 'diff', '--no-ext-diff', '--no-textconv',
                                '--name-status', '-z', '-M', base_sha,
                                *([] if worktree else [head_sha]), '--'))
    status = decode(git(repo, 'status', '--porcelain=v1', '-z', '--untracked-files=all'))
    conflicts = decode(git(repo, 'ls-files', '--unmerged'))
    entries = tree_entries(repo, head_sha)
    if worktree:
        names = {decode(p) for p in git(repo, 'ls-files', '-z', '--cached', '--others',
                                        '--exclude-standard').split(b'\0') if p}
        tracked = {decode(p) for p in git(repo, 'ls-files', '-z', '--cached').split(b'\0') if p}
        for path in sorted(names - tracked):
            changes.append({'status': '?', 'path': path})
        entries = {p: {'mode': entries.get(p, {}).get('mode', '100644'), 'kind': 'blob'} for p in names}
    changed = {c['path'] for c in changes if not c['status'].startswith('D')} | set(history['touched_paths'])
    skipped, chosen, total = [], {}, 0
    ordered = sorted(entries, key=lambda p: (p not in changed, not is_build(p), p))
    for name in ordered:
        e = entries[name]
        if e['mode'] == '160000':
            skipped.append({'path': name, 'reason': 'submodule_requires_separate_audit'})
            continue
        if not is_history_path(name):
            continue
        if e['mode'] == '120000':
            skipped.append({'path': name, 'reason': 'symlink_not_followed'})
            continue
        if worktree:
            path = repo / name
            if not path.exists():
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(repo) or not path.is_file():
                skipped.append({'path': name, 'reason': 'nonlocal_or_nonregular_file'})
                continue
            e['size'] = path.stat().st_size
        if e['size'] > max_file or total + e['size'] > max_total:
            skipped.append({'path': name, 'reason': 'scan_size_limit', 'size': e['size']})
            continue
        total += e['size']
        chosen[name] = e
    raw_files = ({p: (repo / p).read_bytes() for p in chosen} if worktree else load_blobs(repo, chosen))
    texts, hashes = {}, {}
    for name, data in raw_files.items():
        if b'\0' in data:
            skipped.append({'path': name, 'reason': 'binary_content'})
            continue
        if data.startswith(b'version https://git-lfs.github.com/spec/v1'):
            skipped.append({'path': name, 'reason': 'lfs_pointer_requires_content'})
            continue
        texts[name] = data.decode('utf-8', 'replace')
        hashes[name] = hashlib.sha256(data).hexdigest()
    basename, content = {}, {}
    for name in texts:
        if is_source(name):
            basename.setdefault(PurePosixPath(name).name.casefold(), []).append(name)
            content.setdefault(hashes[name], []).append(name)
    relevant = lambda group: len(group) > 1 and bool(set(group) & changed)
    refs = []
    for target in sorted(p for p in changed if p in texts and is_source(p)):
        candidates = []
        basename_token = PurePosixPath(target).name
        for caller, body in texts.items():
            if caller == target:
                continue
            for number, line in enumerate(body.splitlines(), 1):
                normalized = line.replace('\\', '/')
                if basename_token in normalized:
                    candidates.append({'file': caller, 'line': number,
                                       'match': 'path' if target in normalized else 'basename'})
        refs.append({'path': target, 'literal_reference_candidates': candidates[:24],
                     'candidate_count': len(candidates), 'truncated': len(candidates) > 24,
                     'note': 'Text matches can be comments, tests or another same-named file; not reachability proof.'})
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    dirty_after = decode(git(repo, 'status', '--porcelain=v1', '-z', '--untracked-files=all'))
    return {
        'schema_version': 2, 'audit_verdict': 'NOT_EVALUATED', 'repository': str(repo),
        'scope': {'base_sha': base_sha, 'head_sha': head_sha,
                  'mode': 'worktree' if worktree else 'committed_tree',
                  'worktree_dirty': bool(status), 'status_porcelain_z': status,
                  'status_changed_during_collection': status != dirty_after,
                  'scanned_text_sha256': digest},
        'unmerged_index_entries': conflicts, 'changes': changes, 'history': history,
        'build_and_ci_candidates': sorted(p for p in texts if is_build(p)),
        'changed_source_reference_hints': refs,
        'same_basename_candidates': [sorted(g) for g in basename.values() if relevant(g)],
        'identical_source_candidates': [sorted(g) for g in content.values() if relevant(g)],
        'coverage': {'scanned_text_files': len(texts), 'scanned_bytes': sum(len(raw_files[p]) for p in texts),
                     'collection_complete': not skipped and status == dirty_after,
                     'skipped': skipped, 'file_sha256': hashes},
        'limitations': ['Not a parser, elaborator or call graph; no source code is executed.',
                       'Source references and duplicate candidates require semantic verification.',
                       'Git status does not prove a live worktree stayed unchanged; prefer committed snapshots.',
                       'No remote freshness check; commits must be matched to the requested GitHub target.',
                       'File suffix inventory can miss generated or dynamically selected implementations.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--base', required=True, help='Explicit before-change commit/ref')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--head', default=None, help='After-change commit/ref (default HEAD)')
    mode.add_argument('--worktree', action='store_true', help='Include staged, unstaged and untracked paths')
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-file-bytes', type=int, default=2 * 1024**2)
    parser.add_argument('--max-scan-bytes', type=int, default=32 * 1024**2)
    parser.add_argument('--history-depth', type=int, default=5,
                        help='First-parent transitions to inspect, plus an anchor (default 5; range 0..200)')
    args = parser.parse_args()
    try:
        if args.max_file_bytes <= 0 or args.max_scan_bytes <= 0:
            raise ValueError('Scan limits must be positive')
        out = Path(args.output).resolve()
        root = Path(decode(git(args.repo, 'rev-parse', '--show-toplevel')).strip()).resolve()
        if out.is_relative_to(root):
            raise ValueError('--output must be outside the audited repository')
        if out.exists():
            raise ValueError('Output already exists; choose a new report path')
        report = collect(root, args.base, args.head, args.worktree,
                         args.max_file_bytes, args.max_scan_bytes, args.history_depth)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=True, indent=2)
            handle.write('\n')
        print(json.dumps({'report': str(out), 'changes': len(report['changes']),
                          'scanned': report['coverage']['scanned_text_files'],
                          'skipped': len(report['coverage']['skipped']),
                          'restoration_candidates': len(report['history']['restoration_candidates']),
                          'history_window_complete': report['history']['window_complete'],
                          'audit_verdict': 'NOT_EVALUATED'}, ensure_ascii=False))
    except (OSError, RuntimeError, ValueError) as exc:
        print('Evidence collection failed: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
