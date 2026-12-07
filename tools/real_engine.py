#!/usr/bin/env python3
"""Real-vLLM integration checks and a single-request streaming demonstration.

Only the Python standard library is required. No engine is simulated. Run from the repo root.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.parse



def connection(url, timeout=180):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError(f'Expected an HTTP(S) endpoint: {url}')
    kind = http.client.HTTPSConnection if parsed.scheme == 'https' else http.client.HTTPConnection
    return kind(parsed.hostname, parsed.port, timeout=timeout), parsed.path.rstrip('/')


def fetch(url, path, body=None, timeout=180, raw=False):
    conn, prefix = connection(url, timeout)
    try:
        payload = None if body is None else json.dumps(body).encode()
        conn.request('GET' if body is None else 'POST', prefix + path, payload,
                     {'Content-Type': 'application/json'} if payload else {})
        response = conn.getresponse()
        data = response.read()
        if response.status // 100 != 2:
            raise RuntimeError(f'{url}{path}: HTTP {response.status}: {data[:300]!r}')
        return data.decode() if raw else json.loads(data or b'null')
    finally:
        conn.close()


def wait_ready(gateway, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            status = fetch(gateway, '/status', timeout=2)
            if status['ready']:
                return status
        except (OSError, ValueError, RuntimeError):
            pass
        time.sleep(.1)
    raise RuntimeError('Gateway did not become ready; inspect /status and gateway/engine logs')


def wait_idle(gateway, seconds=180):
    """Wait for this gateway to release all reservations before requesting a worker cache reset."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = fetch(gateway, '/status', timeout=2)
        if all(e['load']['outstanding'] == 0 for e in status['endpoints']):
            return
        time.sleep(.1)
    raise RuntimeError('Gateway still has outstanding requests; wait for requests to finish before resetting caches')


def rust_tokens(binary, tokenizer, bodies, chat=False):
    result = subprocess.run([binary, '--tokenizer', str(tokenizer)] + (['--chat'] if chat else []),
                            input=''.join(json.dumps(b) + '\n' for b in bodies), text=True,
                            capture_output=True, check=True, timeout=120)
    tokens = [json.loads(line)['tokens'] for line in result.stdout.splitlines()]
    if len(tokens) != len(bodies) or any(t is None for t in tokens):
        raise RuntimeError('Tokenizer CLI rejected a validation prompt')
    return tokens


def reset_replicas(replicas, model, flush_prompt='x'):
    # vLLM may only publish the clear at the next scheduler iteration. Flush each replica.
    for replica in replicas:
        result = fetch(replica, '/reset_prefix_cache', {})
        if result is False:
            raise RuntimeError(f'{replica} refused cache reset (active requests?)')
        fetch(replica, '/v1/completions', {'model': model, 'prompt': flush_prompt, 'max_tokens': 1,
                                         'temperature': 0, 'add_special_tokens': False})


def wait_clear(gateway, before, seconds=30):
    """Require an empty index and a changed sequence or epoch on every worker since the reset."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = fetch(gateway, '/status')
        if status['ready'] and all(
            e['cache']['entries'] == 0 and
            (e['epoch'] != old['epoch'] or e['cache']['last_sequence'] != old['cache']['last_sequence'])
            for e, old in zip(status['endpoints'], before['endpoints'])
        ):
            return status
        time.sleep(.05)
    raise RuntimeError('Did not observe empty caches and new clear events; check events and block size')


def prompt_cases(block_size):
    prompts = ['', 'hello', ' leading  spaces\n\t', 'café नमस्ते 🦀', '<|endoftext|>',
               'line one\nline two\r\n', 'x' * (block_size - 1), 'x' * block_size,
               'x' * (block_size + 1), 'Alpha beta gamma delta. ' * (block_size * 2)]
    return [{'prompt': p, 'add_special_tokens': special} for special in (False, True) for p in prompts]


def check_chat(args, status, block_size):
    """Compare rendered token IDs, then warm one replica and check the repeated chat's placement."""
    history = [{'role': 'system', 'content': 'Keep replies short.'},
               {'role': 'user', 'content': '  café 🦀\n' * 12},
               {'role': 'assistant', 'content': 'Understood.'},
               {'role': 'user', 'content': 'Continue.'}]
    cases = [{'messages': [history[1]]}, {'messages': history},
             {'messages': history, 'add_generation_prompt': False},
             {'messages': history, 'add_special_tokens': True}]
    tokens = rust_tokens(args.tokenize_binary, args.tokenizer, cases, chat=True)
    for replica in args.replicas:
        for case, expected in zip(cases, tokens):
            actual = fetch(replica, '/tokenize', dict(case, model=args.model))
            if actual['tokens'] != expected:
                raise RuntimeError(f'Chat token mismatch on {replica}: {case}')
    body = dict(cases[1], model=args.model, temperature=0, max_tokens=1)
    target = status['endpoints'][-1]['id']
    replica = args.replicas[-1]
    fetch(replica, '/v1/chat/completions', body)
    deadline = time.monotonic() + 30
    while not fetch(args.gateway, '/status')['endpoints'][-1]['cache']['entries']:
        if time.monotonic() >= deadline:
            raise RuntimeError('No chat residency observed')
        time.sleep(.05)
    before = prefix_hits(fetch(replica, '/metrics', raw=True))
    row = stream_request(args.gateway, body, args.timeout, path='/v1/chat/completions')
    after = prefix_hits(fetch(replica, '/metrics', raw=True))
    matched = len(tokens[1]) // block_size * block_size
    if not (row['success'] and row['endpoint'] == target and row['route'] == 'cache_affinity'
            and row['predicted_cached_tokens'] == matched and matched >= block_size):
        raise RuntimeError(f'Chat affinity check failed: {row}')
    if (row.get('estimated_prefill_tokens') != len(tokens[1]) - matched
            or row.get('output_budget_tokens') != 1 or row.get('prompt_tokens') != len(tokens[1])):
        raise RuntimeError(f'Chat reservation mismatch: {row}')
    if (row.get('observed_cached_tokens') or 0) < block_size and (
            before is None or after is None or after <= before):
        raise RuntimeError(f'Engine did not confirm chat cache reuse: {row}')
    return {'cases_per_replica': len(cases), 'stream': row,
            'engine_hit_delta': None if before is None or after is None else after - before}


def check(args):
    status = wait_ready(args.gateway)
    if [r.rstrip('/') for r in args.replicas] != [e['base_url'].rstrip('/') for e in status['endpoints']]:
        raise RuntimeError('Pass every configured replica URL, in gateway endpoint order')
    if status['served_model'] != args.model:
        raise RuntimeError('Gateway served_model differs from requested model')
    digest = hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest()
    if digest != status['manifest']['tokenizer_sha256']:
        raise RuntimeError('Parity tokenizer differs from the running gateway artifact')
    block_size = status['manifest']['block_size']
    cases = prompt_cases(block_size)
    if any(body.get('model', args.model) != args.model for body in cases):
        raise RuntimeError('Validation model differs from --model')
    local = rust_tokens(args.tokenize_binary, args.tokenizer, cases)
    versions, limits = {}, []
    for replica in args.replicas:
        version = fetch(replica, '/version')
        versions[replica] = version
        if args.engine_version and version.get('version') != args.engine_version:
            raise RuntimeError(f'{replica}: expected version {args.engine_version}, got {version}')
        models = fetch(replica, '/v1/models')
        if args.model not in [model['id'] for model in models['data']]:
            raise RuntimeError(f'{replica} does not expose {args.model}')
        for i, (body, expected) in enumerate(zip(cases, local)):
            actual = fetch(replica, '/tokenize', {'model': args.model, 'prompt': body['prompt'],
                                                'add_special_tokens': body.get('add_special_tokens', True)})
            if actual['tokens'] != expected:
                raise RuntimeError(f'Token mismatch on {replica}, case {i}')
            if body.get('max_tokens', 1) + len(expected) > actual['max_model_len']:
                raise RuntimeError(f'Case {i} exceeds context limit on {replica}')
            limits.append(actual['max_model_len'])
    # The key agreement check uses real BlockStored events and the gateway's actual lookup path.
    if status['routing']['policy'] != 'load_aware':
        raise RuntimeError('Use routing.policy: load_aware to verify event/request key agreement')
    warm_prompt = 'Alpha beta gamma delta. ' * (block_size * 2)
    body = {'model': args.model, 'prompt': warm_prompt, 'max_tokens': 1,
            'temperature': 0, 'add_special_tokens': False, 'return_token_ids': True}
    expected = rust_tokens(args.tokenize_binary, args.tokenizer, [body])[0]
    if len(expected) < block_size or len(expected) + 1 > min(limits):
        raise RuntimeError('Validation prefix does not fit the engine; increase --max-model-len')
    wait_idle(args.gateway)
    before = fetch(args.gateway, '/status')
    reset_replicas(args.replicas, args.model)
    wait_clear(args.gateway, before)
    direct = fetch(args.replicas[0], '/v1/completions', body)
    # Validate completion-time rendering too, when the pinned engine returns prompt_token_ids.
    observed = direct.get('prompt_token_ids')
    if observed is None and len(direct.get('choices', [])) == 1:
        observed = direct['choices'][0].get('prompt_token_ids')
    if observed is not None and observed != expected:
        raise RuntimeError('Completion token IDs differ from /tokenize and the router')
    deadline = time.monotonic() + 30
    while True:
        status = fetch(args.gateway, '/status')
        if status['endpoints'][0]['cache']['entries']:
            break
        if time.monotonic() > deadline:
            raise RuntimeError('No real BlockStored residency reached the gateway')
        time.sleep(.05)
    before_hits = prefix_hits(fetch(args.replicas[0], '/metrics', raw=True))
    row = stream_request(args.gateway, body, args.timeout)
    after_hits = prefix_hits(fetch(args.replicas[0], '/metrics', raw=True))
    if not row['success'] or row.get('endpoint') != status['endpoints'][0]['id'] or row.get('predicted_cached_tokens', 0) < block_size:
        raise RuntimeError(f'Real event/request affinity check failed: {row}')
    if (row.get('prompt_tokens') != len(expected) or row.get('output_budget_tokens') != 1
            or row.get('estimated_prefill_tokens') != len(expected) - row['predicted_cached_tokens']):
        raise RuntimeError(f'Completion reservation does not match engine-verified prompt: {row}')
    observed_cached = row.get('observed_cached_tokens')
    aggregate_hit_delta = None if before_hits is None or after_hits is None else after_hits - before_hits
    if observed_cached is not None:
        if observed_cached < block_size:
            raise RuntimeError(f'Engine reported no reusable full block: {row}')
    elif aggregate_hit_delta is None or aggregate_hit_delta <= 0:
        raise RuntimeError('Cannot verify an actual cache hit: no positive usage or aggregate hit signal')
    report = {'passed': True, 'aggregate_hit_delta': aggregate_hit_delta, 'created_at': time.time(), 'tokenizer_sha256': digest,
              'gateway_manifest': status['manifest'], 'replicas': args.replicas,
              'model': args.model, 'versions': versions, 'cases_per_replica': len(cases),
              'key_agreement_request': row, 'completion_token_ids_available': observed is not None}
    if status['manifest'].get('qwen_chat_affinity'):
        report['chat'] = check_chat(args, status, block_size)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def prefix_hits(metrics):
    """Sum prefix-hit series on the queried replica. A missing counter yields no observation."""
    values = [float(m.group(1)) for m in re.finditer(r'^vllm:prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9.eE+\-]+)', metrics, re.M)]
    return sum(values) if values else None


def generated_choice(chunk):
    """Count the first chunk with generated text or token IDs toward client-observed TTFT."""
    return any(c.get('text') or c.get('token_ids') or (c.get('delta') or {}).get('content')
               for c in chunk.get('choices', []))


def cached_tokens(usage):
    return (usage.get('prompt_tokens_details') or {}).get('cached_tokens', usage.get('cached_tokens'))


def stream_request(gateway, body, timeout, show_text=False, path='/v1/completions'):
    start = time.monotonic()
    row = {'success': False}
    conn, prefix = connection(gateway, timeout)
    try:
        body = dict(body, stream=True, stream_options={'include_usage': True}, return_token_ids=True)
        conn.request('POST', prefix + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        row.update(status=response.status, endpoint=response.getheader('x-pcr-endpoint'),
                   route=response.getheader('x-pcr-route'), attempts=int(response.getheader('x-pcr-attempts', '1')),
                   predicted_cached_tokens=int(response.getheader('x-pcr-matched-tokens', '0')))
        for field in ('prompt_tokens', 'estimated_prefill_tokens', 'output_budget_tokens'):
            header = response.getheader('x-pcr-' + field.replace('_', '-'))
            if header is not None:
                row[field] = int(header)
        if response.status // 100 != 2:
            raise RuntimeError(f'HTTP {response.status}: {response.read(512)!r}')
        done = False
        data = []
        while True:
            # Enforce a total deadline in addition to socket idle timeouts.
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                raise TimeoutError('total request deadline')
            if conn.sock is not None:
                conn.sock.settimeout(remaining)
            line = response.readline(4 * 1024 * 1024)
            if not line:
                break
            if line in (b'\n', b'\r\n'):
                if not data:
                    continue
                payload = b'\n'.join(data)
                data.clear()
                if payload.strip() == b'[DONE]':
                    done = True
                    break
                chunk = json.loads(payload)
                if 'error' in chunk:
                    raise RuntimeError(str(chunk['error']))
                if generated_choice(chunk) and 'ttft_ms' not in row:
                    row['ttft_ms'] = (time.monotonic() - start) * 1000
                if show_text:
                    for choice in chunk.get('choices', []):
                        text = choice.get('text') or (choice.get('delta') or {}).get('content', '')
                        print(text, end='', file=sys.stderr, flush=True)
                if chunk.get('usage'):
                    row['usage'] = chunk['usage']
                    row['observed_cached_tokens'] = cached_tokens(chunk['usage'])
            elif line.startswith(b'data:'):
                data.append(line[5:].strip())
        if not done:
            raise RuntimeError('stream ended without [DONE]')
        if 'ttft_ms' not in row:
            raise RuntimeError('stream contained no generated-token event')
        row['success'] = True
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
        row['error'] = str(error)
    finally:
        row['e2e_ms'] = (time.monotonic() - start) * 1000
        conn.close()
    return row



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    check_parser = sub.add_parser('check', help='Verify tokenizer parity, real cache events, and engine cache reuse')
    check_parser.add_argument('--model', required=True)
    check_parser.add_argument('--tokenizer', required=True)
    check_parser.add_argument('--tokenize-binary', default='target/release/pcr-tokenize')
    check_parser.add_argument('--replicas', nargs='+', required=True)
    check_parser.add_argument('--engine-version', help='Optional exact /version assertion')
    check_parser.add_argument('--reset-caches', action='store_true', required=True,
                              help='Required acknowledgement: resets every supplied dedicated replica cache')
    check_parser.add_argument('--output', help='Optional path for the JSON check result')
    stream_parser = sub.add_parser('stream', help='Stream one real completion; text to stderr, diagnostics to stdout')
    source = stream_parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--prompt')
    source.add_argument('--request-file', help='JSON completion request body')
    stream_parser.add_argument('--model', help='Defaults to the gateway served_model')
    stream_parser.add_argument('--max-tokens', type=int, default=64, help='Output limit when using --prompt')
    for child in (check_parser, stream_parser):
        child.add_argument('--gateway', default='http://127.0.0.1:3000')
        child.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    if args.command == 'check':
        check(args)
    else:
        if args.max_tokens <= 0:
            parser.error('--max-tokens must be positive')
        if args.request_file:
            body = json.loads(Path(args.request_file).read_text())
            if not isinstance(body, dict):
                parser.error('--request-file must contain a JSON object')
        else:
            body = {'prompt': args.prompt, 'max_tokens': args.max_tokens, 'temperature': 0}
        body.setdefault('model', args.model or fetch(args.gateway, '/status')['served_model'])
        row = stream_request(args.gateway, body, args.timeout, show_text=True)
        print(file=sys.stderr)
        print(json.dumps(row, indent=2))
        if not row['success']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
