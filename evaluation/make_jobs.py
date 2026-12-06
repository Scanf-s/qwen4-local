"""Prepare reproducible prompts from the evaluation repository snapshot."""

import json
import difflib
from pathlib import Path


WORK = Path(__file__).resolve().parent / 'work'
JOBS = WORK / 'jobs'
BASE = WORK / 'base'
REPAIR = WORK / 'repair'
PIPELINE = 'src/pipeline/frame_pipeline.cpp'
HEADER = 'src/pipeline/frame_pipeline.h'
EDITS = ('Return only a JSON object with an edits array. Each edit has path, old and new strings. '
         'For an existing file, old must match a unique exact substring, including indentation and newlines. '
         'For a new file, old is empty and new is its full contents. Use only the listed paths.')


def source(root, path):
    return f'--- {path} ---\n{(root / path).read_text()}'


def write_job(name, messages, max_tokens, **settings):
    JOBS.mkdir(exist_ok=True)
    dest = JOBS / f'{name}.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps({'messages': messages, 'max_tokens': max_tokens, **settings},
                               indent=2, ensure_ascii=False) + '\n')
    temp.replace(dest)


def create(name, task, max_tokens, **settings):
    system = 'You are working in a local C++17 repository. Use only the supplied repository evidence.'
    write_job(name, [{'role': 'system', 'content': system}, {'role': 'user', 'content': task}],
              max_tokens, **settings)


def prepare():
    log = (WORK / 'seeded-failure.log').read_text()
    regression = source(REPAIR, PIPELINE)
    contract = source(BASE, HEADER)

    create('01-diagnosis',
           '이 CTest 실패를 한국어 3개 항목으로 진단해 줘. 관찰한 실패, 구체적인 코드 순서와 원인, '
           '가장 작은 수정 방향을 설명해. 패치를 쓰지 말고 제공한 기록과 코드에 근거해.\n\n'
           + log + '\n' + regression + '\n' + contract, 360)

    create('02-test',
           'Create tests/scope_exit_test.cpp for the header below. Use a standalone C++17 executable '
           'and standard library only. Make failures nonzero even in release builds. Cover exactly-once '
           'cleanup at normal scope exit, during exception unwinding, and suppression after release(). '
           'Use the public API and a deterministic counter. Return only JSON with a content string that '
           'contains the complete C++ source.\n\n' + source(BASE, 'src/utils/scope_exit.h'),
           650, json=True)

    create('03-repair',
           f'Fix the CTest regression with a minimal edit only to {PIPELINE}. Invalid callbacks '
           'and options must leave a fresh pipeline ready for one later valid run. Keep the atomic gate '
           'and cleanup behavior for real runs. ' + EDITS + '\n\n' + log + '\n' + regression +
           '\n' + contract, 630, json=True)

    create('04-cli-feature',
           'Implement `main [--max-frames N] [--] [source]` in the Streambrew demo. N must be a positive '
           'decimal integer fitting std::size_t, with no sign, whitespace, or trailing characters. '
           'Reject duplicate or unknown flags, invalid counts and excess positional arguments before '
           'constructing FramePipeline, printing a diagnostic to stderr and returning exit 2. A standalone '
           '`--help` prints usage to stdout with exit 0. Preserve the default source, single positional '
           'source, and path after `--`. If a max is set, stop on precisely that frame from the existing '
           'callback and print `Frames delivered: N` with the actual delivered count once on success. '
           'Early normal EOS can deliver fewer frames. Keep the worker thread and pipeline library API. '
           'Place argument parsing in a new header src/cli/demo_args.h and wire it into src/main.cpp. '
           'These are the only permitted file paths. ' + EDITS + '\n\n' + source(BASE, 'src/main.cpp') +
           '\nThe public method `void FramePipeline::request_stop() noexcept` is safe inside the '
           'frame callback. The active callback finishes before the run stops.', 1350, json=True)

    create('05-docs-tools',
           'Write a compact Korean Markdown section for users of FramePipeline. Document calling run again, '
           'what invalid options do to the one-shot state, frame lifetime, stopping before/during a run, '
           'and defaults and handler behavior for both timeouts. Use search_source/read_source to gather '
           'evidence before writing. Cite file paths and line numbers from the tool output. Start by '
           'finding FramePipeline and RunOptions. Return the Markdown directly.', 750, tools=True)

    waiter = 'src/pipeline/frame_waiter.cpp'
    original = (BASE / waiter).read_text()
    eos = ('        if (state.eos_received) {\n'
           '            state.result = RunResult::EndOfStream;\n'
           '            return {};\n'
           '        }\n')
    marker = '        const auto revision = state.frame_revision;\n'
    assert original.count(eos) == original.count(marker) == 1
    changed = original.replace(eos, '').replace(marker, eos + marker)
    diff = ''.join(difflib.unified_diff(original.splitlines(keepends=True),
                                        changed.splitlines(keepends=True),
                                        fromfile=f'a/{waiter}', tofile=f'b/{waiter}'))
    write_job('06-review', [{'role': 'user', 'content': (
        'Review this proposed change. Does it preserve delivered frames at EOS? Follow the exact code path, '
        'explain any failure scenario or say why it is safe, and suggest one concrete regression test. '
        'Write at most 140 words.\n\n' + diff + '\n\nExisting function:\n' +
        original[original.index('gst::SamplePtr PipelineObserver::next_frame()'):])}], 420)


def retry(name, feedback, *, include_answer=True, max_tokens=None):
    first = json.loads((JOBS / f'{name}.json').read_text())
    result = json.loads((WORK / 'responses' / f'{name}.json').read_text())
    answer = result['exchanges'][-1]['response']['choices'][0]['message']['content']
    messages = list(first['messages'])
    if include_answer:
        messages.append({'role': 'assistant', 'content': answer})
    messages.append({'role': 'user', 'content':
        'Verification failed. Fix the issue and return a complete replacement answer to the original task '
        'using the original output format. Here is the exact verification feedback:\n' + feedback})
    write_job(f'{name}-retry', messages, max_tokens or first['max_tokens'], json=first.get('json', False))


def prepare_split_cli():
    interface = (
        'namespace cli { struct DemoArgs { std::string source = "media/sample1.mp4"; '
        'std::optional<std::size_t> max_frames; bool help = false; }; '
        'inline bool parse_demo_args(int argc, char* argv[], DemoArgs& args, std::string& error); }')
    output = 'Return only a JSON object with one string key named content containing the full C++ file.'
    create('07-cli-parser',
           'Write ONLY the C++17 header src/cli/demo_args.h implementing the following interface: ' +
           interface + '\nSyntax: main [--max-frames N] [--] [source], or main --help. '
           'A standalone --help sets help=true. Mixed --help, duplicate max, unknown dash-prefixed flags, '
           'missing/invalid count, and more than one source must return false with a diagnostic string. '
           'After -- any single positional path is allowed. N uses std::from_chars and must be an unsigned '
           'positive decimal integer fitting std::size_t with no sign, spaces, or suffix. Preserve the '
           'default source. No I/O, exits, or macros in the parser. Keep it concise. ' + output,
           1050, json=True)
    create('08-cli-wiring',
           'Write ONLY src/main.cpp based on the original below. The provided header cli/demo_args.h '
           'implements this interface: ' + interface + '\nOn parse failure print error to stderr and '
           'return 2, and for help print usage including --max-frames to stdout and return 0. Handle both '
           'before building FramePipeline. Move the callback definition into the try block, after '
           'constructing the pipeline, so it can capture pipeline by reference. Call request_stop() on '
           'the exact configured frame, keeping a total separate from the rolling FPS count. For a configured '
           'max, print `Frames delivered: N` once on success with the actual count. Preserve existing '
           'default behavior, FPS reporting, worker thread, and error propagation. Keep changes concise. ' +
           output + '\n\n' + source(BASE, 'src/main.cpp'), 900, json=True)


if __name__ == '__main__':
    prepare()
