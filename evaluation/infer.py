"""Send evaluation requests to the local model and record its raw responses."""

import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener


HERE = Path(__file__).resolve().parent
WORK = HERE / 'work'
JOBS = WORK / 'jobs'
RESULTS = WORK / 'responses'
SOURCE = WORK / 'base'
FILES = ('src/pipeline/frame_pipeline.h', 'src/pipeline/run_options.h',
         'src/pipeline/pipeline_options.h', 'src/pipeline/frame_pipeline.cpp')
OPEN = build_opener(ProxyHandler({}))
BASE_URL = 'http://127.0.0.1:8080'


def tool(name, description, properties):
    return {'type': 'function', 'function': {
        'name': name, 'description': description, 'parameters': {
            'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False,
        },
    }}


TOOLS = [
    tool('search_source', 'Find a literal string in the available public API sources.',
         {'query': {'type': 'string'}}),
    tool('read_source', 'Read source lines by path and inclusive 1-based line range (max 70 lines).',
         {'path': {'type': 'string', 'enum': list(FILES)},
          'start': {'type': 'integer'}, 'end': {'type': 'integer'}}),
]


def call_tool(function):
    args = json.loads(function['arguments'])
    if function['name'] == 'search_source':
        query = args['query'].casefold()
        if not query or len(query) > 100:
            raise ValueError('Expected a literal search string between 1 and 100 characters')
        hits = []
        for path in FILES:
            for number, line in enumerate((SOURCE / path).read_text().splitlines(), start=1):
                if query in line.casefold():
                    hits.append(f'{path}:{number}: {line.strip()}')
        return '\n'.join(hits[:12]) or '(no matches)'
    if function['name'] == 'read_source':
        path, start, end = args['path'], args['start'], args['end']
        if path not in FILES or type(start) is not int or type(end) is not int:
            raise ValueError('Invalid source location')
        if not 1 <= start <= end < start + 70:
            raise ValueError('Expected an inclusive range of at most 70 lines')
        lines = (SOURCE / path).read_text().splitlines()
        return '\n'.join(f'{i}: {line}' for i, line in enumerate(lines[start - 1:end], start))
    raise ValueError('Unknown tool')


def infer(job):
    messages = list(job['messages'])
    exchanges = []
    for _ in range(6 if job.get('tools') else 1):
        body = {'model': 'qwen4', 'messages': messages, 'temperature': 0, 'seed': 42,
                'cache_prompt': False, 'max_tokens': job['max_tokens']}
        if job.get('tools'):
            body['tools'] = TOOLS
        elif job.get('json'):
            body['response_format'] = {'type': 'json_object'}
        request = Request(BASE_URL + '/v1/chat/completions', json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        with OPEN.open(request, timeout=180) as response:
            result = json.load(response)
        exchanges.append({'seconds': round(time.monotonic() - start, 3), 'response': result})
        message = result['choices'][0]['message']
        calls = message.get('tool_calls', [])
        if not calls:
            break
        messages.append(message)
        for call in calls:
            try:
                output = call_tool(call['function'])
            except (KeyError, TypeError, ValueError) as error:
                output = f'Tool error: {error}'
            messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': output})
            exchanges[-1].setdefault('tool_outputs', []).append(output)
    return exchanges


def main():
    with OPEN.open(BASE_URL + '/v1/models', timeout=10) as response:
        available = json.load(response)
    if 'qwen4' not in [model['id'] for model in available['data']]:
        raise RuntimeError('Expected the qwen4 model to be serving')
    RESULTS.mkdir(exist_ok=True)
    print('Qwen4 ready. Waiting for evaluation requests.', flush=True)
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        for job_path in sorted(JOBS.glob('*.json')):
            result_path = RESULTS / job_path.name
            if result_path.exists():
                continue
            try:
                job = json.loads(job_path.read_text())
                outcome = {'exchanges': infer(job)}
            except (KeyError, OSError, TypeError, ValueError) as error:
                outcome = {'error': repr(error)}
            staging = result_path.with_suffix('.tmp')
            staging.write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + '\n')
            staging.replace(result_path)
            print(f'{job_path.stem}: {len(outcome.get("exchanges", []))} model calls', flush=True)
            deadline = time.monotonic() + 900
        if (WORK / 'inference-done').exists():
            return
        time.sleep(1)


if __name__ == '__main__':
    main()
