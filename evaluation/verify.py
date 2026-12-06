"""Apply and verify model output in disposable repository copies."""

import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys


WORK = Path(__file__).resolve().parent / 'work'
BASE = WORK / 'base'
CHECKS = WORK / 'checks'
PIPELINE = 'src/pipeline/frame_pipeline.cpp'
SCOPE_TEST = 'tests/scope_exit_test.cpp'
MAIN = 'src/main.cpp'
PARSER = 'src/cli/demo_args.h'


def model_content(job):
    result = json.loads((WORK / 'responses' / f'{job}.json').read_text())
    if 'error' in result:
        raise ValueError(result['error'])
    choice = result['exchanges'][-1]['response']['choices'][0]
    if choice['finish_reason'] != 'stop':
        raise ValueError(f'Incomplete response: {choice["finish_reason"]}')
    return choice['message']['content']


def replacements(path, contents, patch):
    edits = patch['edits']
    if not isinstance(edits, list) or not 1 <= len(edits) <= 12:
        raise ValueError('Expected between 1 and 12 edits')
    for edit in edits:
        name, old, new = edit['path'], edit['old'], edit['new']
        if name not in contents or not isinstance(old, str) or not isinstance(new, str):
            raise ValueError(f'Invalid edit for {name!r}')
        original = contents[name]
        if original is None and old == '' and new:
            contents[name] = new
        elif original is not None and old and original.count(old) == 1:
            contents[name] = original.replace(old, new, 1)
        else:
            raise ValueError(f'Edit on {name}: expected one exact match for {old[:160]!r}')
    for name, content in contents.items():
        if content is not None:
            dest = path / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)


def candidate(job):
    task = job.split('-retry', 1)[0]
    original = WORK / 'repair' if task == '03-repair' else BASE
    path = WORK / f'candidate-{job}'
    if task == '04-cli-feature-split':
        old_main = (BASE / MAIN).read_text()
        files = {MAIN: old_main, PARSER: None}
        suffix = '-retry' if job.endswith('-retry') else ''
        changes = {'edits': [
            {'path': PARSER, 'old': '', 'new': json.loads(model_content('07-cli-parser' + suffix))['content']},
            {'path': MAIN, 'old': old_main, 'new': json.loads(model_content('08-cli-wiring' + suffix))['content']},
        ]}
    else:
        changes = json.loads(model_content(job))
    if task == '02-test':
        files = {SCOPE_TEST: None}
        changes = {'edits': [{'path': SCOPE_TEST, 'old': '', 'new': changes['content']}]}
    elif task == '03-repair':
        files = {PIPELINE: (original / PIPELINE).read_text()}
    elif task in ('04-cli-feature', '04-cli-feature-split'):
        files = {MAIN: (original / MAIN).read_text(), PARSER: None}
    else:
        raise ValueError(f'Unknown coding task: {job}')

    shutil.copytree(original, path, dirs_exist_ok=True)
    before = files.copy()
    replacements(path, files, changes)
    if any(before[name] == files[name] for name in before):
        raise ValueError('Expected edits were not present in every required file')
    diff = ''.join(line for name in files for line in difflib.unified_diff(
        (before[name] or '').splitlines(keepends=True), files[name].splitlines(keepends=True),
        fromfile=f'a/{name}' if before[name] is not None else '/dev/null', tofile=f'b/{name}'))
    (CHECKS / f'{job}.diff').write_text(diff)
    return path


def run(args, directory, log, expected=(0,), timeout=90):
    result = subprocess.run(args, cwd=directory, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=timeout)
    log.write(f'$ {args!r}\nexit={result.returncode}\n{result.stdout}{result.stderr}\n')
    log.flush()
    if result.returncode not in expected:
        raise ValueError(f'{args[0]} returned {result.returncode}, expected {expected}\n'
                         + (result.stdout + result.stderr)[-1700:])
    return result


def scope_test(path, log):
    header = (path / 'src/utils/scope_exit.h').read_text()
    variants = {
        'base': header,
        'no-unwind': header.replace('#include <type_traits>', '#include <exception>\n#include <type_traits>')
                           .replace('if (active_)', 'if (active_ && std::uncaught_exceptions() == 0)'),
        'ignore-release': header.replace('active_ = false;', ''),
        'double-cleanup': header.replace('action_();', 'action_();\n            action_();'),
    }
    for name, content in variants.items():
        variant = path / 'variants' / name
        include = variant / 'utils'
        include.mkdir(parents=True, exist_ok=True)
        (include / 'scope_exit.h').write_text(content)
        executable = variant / 'test'
        run(['c++', '-std=c++17', '-DNDEBUG', '-Wall', '-Wextra', '-Werror', '-I', str(variant),
             SCOPE_TEST, '-o', str(executable)], path, log)
        run([str(executable)], path, log, expected=(0,) if name == 'base' else (1, 2), timeout=10)


def build_and_test(path, log):
    build = path / 'build'
    run(['cmake', '-S', '.', '-B', str(build), '-DCMAKE_BUILD_TYPE=Debug'], path, log)
    run(['cmake', '--build', str(build), '-j4'], path, log)
    run(['ctest', '--test-dir', str(build), '--output-on-failure'], path, log)
    return build


def cli_feature(path, build, log):
    exe = str(build / 'main')
    sample = WORK / 'base-build' / 'pipeline-options-fixture.avi'
    shutil.copyfile(sample, path / '-fixture.avi')
    shutil.copyfile(sample, path / 'media' / 'sample1.mp4')
    for case in [['--max-frames', value] for value in ['0', '-1', '+1', '1 ', '1p', '1' * 60]] + [
            ['--max-frames'], ['--max-frames', '2', '--max-frames', '3'],
            ['--max-frames-extra', '3'], ['--max-frames=3'], ['--oops'], ['-q'],
            ['--help', 'extra'], ['a', 'b']]:
        result = run([exe, *case], path, log, expected=(2,), timeout=10)
        if not result.stderr.strip():
            raise ValueError(f'Expected diagnostic on stderr for {case!r}')
    help_result = run([exe, '--help'], path, log, timeout=10)
    if ('--max-frames' not in help_result.stdout or '[source]' not in help_result.stdout or
            '--source' in help_result.stdout or help_result.stderr):
        raise ValueError('Usage must show the positional [source] and only supported flags on stdout')
    for options in [[], [str(sample)], ['--', '-fixture.avi']]:
        result = run([exe, *options], path, log, timeout=15)
        if 'End of stream.' not in result.stdout or 'Frames delivered:' in result.stdout:
            raise ValueError(f'Existing invocation changed for {options!r}')
    for requested, delivered in [(1, 1), (3, 3), (999, 60)]:
        result = run([exe, '--max-frames', str(requested), str(sample)], path, log, timeout=15)
        actual = [line for line in result.stdout.splitlines() if line.startswith('Frames delivered:')]
        if actual != [f'Frames delivered: {delivered}']:
            raise ValueError(f'Expected {delivered} delivered frames for cap {requested}; got {actual}')


def main():
    command, job = sys.argv[1:]
    CHECKS.mkdir(exist_ok=True)
    if command == 'prepare':
        candidate(job)
        return
    if command != 'check':
        raise ValueError('Expected prepare or check')
    path = WORK / f'candidate-{job}'
    with (CHECKS / f'{job}.log').open('w') as log:
        try:
            if job.startswith('02-test'):
                scope_test(path, log)
            elif job.startswith('03-repair'):
                build_and_test(path, log)
            elif job.startswith('04-cli-feature'):
                cli_feature(path, build_and_test(path, log), log)
            else:
                raise ValueError(f'Unknown coding task: {job}')
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            log.write(f'FAIL: {error}\n')
            raise SystemExit(f'FAIL: {error}') from None
        log.write('PASS\n')
    print(f'PASS: {job}')


if __name__ == '__main__':
    main()
