"""Check whether a long chat can recover an instruction from its first turn."""

from .server import LocalServer


TRACKING_ID = 'RCACHE-517'
RUST_CASE = '''#[test]
fn append_case_{index}() {{
    let mut cache = Cache::with_capacity(64, 8, 8);
    let key = [0.25_f32; 8];
    let value = [0.5_f32; 8];
    cache.append(&key, &value).unwrap();
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.keys()[7], key[7]);
}}
'''


def context_check(server: LocalServer) -> None:
    context = server.get('/props')['default_generation_settings']['n_ctx']
    if context < 8192:
        raise ValueError(f'Server context is {context}; start the server with at least 8,192 tokens')
    print(f'Server context: {context:,} tokens', flush=True)

    prompts = [f'We are reviewing Rust KV Cache. The tracking ID is {TRACKING_ID}. '
               'Keys and values must have equal row counts. Append validated slices in place. '
               'Reserve capacity before the first append when possible. Reply ACK only.']
    for batch in range(3):
        cases = ''.join(RUST_CASE.format(index=index) for index in range(batch * 19, (batch + 1) * 19))
        instruction = 'Reply ACK only.' if batch < 2 else (
            'Give the original tracking ID, then a short implementation checklist covering the original '
            'row-count requirement, in-place append, reset, and equivalence to uncached causal attention.')
        prompts.append(f'Rust test batch {batch + 1}\n```rust\n{cases}```\n{instruction}')

    messages = []
    for turn, prompt in enumerate(prompts, start=1):
        messages.append({'role': 'user', 'content': prompt})
        cap = 320 if turn == len(prompts) else 24
        exchange = server.chat(messages, cap, cache_prompt=True)
        response = exchange['response']
        choice = response['choices'][0]
        answer = choice['message']['content']
        usage = response['usage']
        print(f'Turn {turn}: {usage["prompt_tokens"]:,} input tokens, '
              f'{usage["completion_tokens"]:,} output tokens, {exchange["seconds"]:.1f}s', flush=True)
        if choice['finish_reason'] != 'stop':
            raise ValueError(f'Turn {turn}: generation ended with {choice["finish_reason"]}')
        messages.append({'role': 'assistant', 'content': answer})

    if usage['prompt_tokens'] <= 4096 or TRACKING_ID not in answer:
        raise ValueError('The final turn did not demonstrate recall beyond 4,096 input tokens')
    print(answer)
