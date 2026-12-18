// 14 · Streaming Responses: sending an LLM answer as it is generated. Time to
// first token, chunked responses, the Server-Sent Events format, proxying a
// provider stream and saving the answer, client disconnects, keep-alive pings,
// proxy buffering, resuming with Last-Event-ID, error events, concurrency, and
// testing.
//
// The code runs on FastAPI 0.168.1 with real Uvicorn 0.57.0 servers, httpx
// 0.28.1, sse-starlette 4.0.1, a real nginx 1.24.0 in front in step 6, and a
// real Redis 7.0.15 stream in step 7 (Python 3.13). The model provider is a
// local stand-in that streams OpenAI-style chunks. Facts are from the WHATWG
// HTML standard (Server-Sent Events), the Starlette and nginx documentation,
// and the AWS load balancer documentation, checked December 2026. Every
// output below was printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why stream: the user sees the first words in milliseconds instead of waiting for the whole answer
import asyncio, threading, time
import httpx, uvicorn, fastapi
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

def serve(app, port):                                     # a real Uvicorn server in a background thread
    srv = uvicorn.Server(uvicorn.Config(app, port=port, log_level='warning'))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.02)
    return srv

ANSWER = ('Your order A-101 left our Lahore warehouse today and should reach Multan in two working days. '
          'You can track it from the link in your SMS. Cash on delivery is available.').split(' ')

async def fake_llm(words=ANSWER, delay=0.05):             # stand-in model: one word every 50 ms
    for w in words:
        await asyncio.sleep(delay)
        yield w + ' '

app = FastAPI()

@app.post('/chat/full')
async def full():
    return {'answer': ''.join([w async for w in fake_llm()])}

@app.post('/chat/stream')
async def stream():
    return StreamingResponse(fake_llm(), media_type='text/plain; charset=utf-8')

servers = [serve(app, 8911)]
for path in ['/chat/full', '/chat/stream']:
    t0 = time.perf_counter()
    with httpx.stream('POST', f'http://127.0.0.1:8911{path}', timeout=10) as r:
        chunks = [(time.perf_counter() - t0, c) for c in r.iter_text()]
        headers = r.headers
    print(f'{path:12} first words after {chunks[0][0]:.2f}s, all {len(ANSWER)} words after {chunks[-1][0]:.2f}s, {len(chunks)} chunk(s)')
print('stream headers: transfer-encoding =', headers.get('transfer-encoding'), '| content-length =', headers.get('content-length'))
print('fastapi', fastapi.__version__, '| uvicorn', uvicorn.__version__)`;
const OUT_WHY = String.raw`/chat/full   first words after 1.64s, all 31 words after 1.64s, 1 chunk(s)
/chat/stream first words after 0.11s, all 31 words after 1.62s, 31 chunk(s)
stream headers: transfer-encoding = chunked | content-length = None
fastapi 0.168.1 | uvicorn 0.57.0`;
const PY_SSE = String.raw`# 2. Server-Sent Events: a simple text format over one HTTP response. Fields, blank-line separators, comments
import json

def sse(data, event=None, id=None, retry=None):            # one event, exactly as it goes on the wire
    out = ''
    if retry is not None: out += f'retry: {retry}\n'      # how long the browser waits before reconnecting
    if id is not None: out += f'id: {id}\n'                # sent back as Last-Event-ID on reconnect
    if event is not None: out += f'event: {event}\n'      # default type is "message"
    for line in str(data).split('\n'):                     # each line of the data gets its own data: field
        out += f'data: {line}\n'
    return out + '\n'                                      # a blank line ends the event

async def sse_events():
    yield sse('connected', event='meta', retry=2000)
    for i, w in enumerate(ANSWER[:3], 1):
        yield sse(json.dumps({'text': w + ' '}), event='token', id=i)
    yield ': keep-alive comment, ignored by clients\n\n'
    yield sse('line one\nline two', event='note')
    yield sse('[DONE]')

@app.get('/sse')
async def sse_endpoint():
    return StreamingResponse(sse_events(), media_type='text/event-stream', headers={'Cache-Control': 'no-cache'})

def parse_sse(lines):                                      # a small client parser, like the browser's EventSource
    ev = {'event': 'message', 'data': []}
    for line in lines:
        if line == '':                                     # blank line: dispatch the event
            if ev['data']:
                yield ev['event'], ev.get('id'), '\n'.join(ev['data'])
            ev = {'event': 'message', 'data': []}
        elif line.startswith(':'):
            continue                                       # comment
        else:
            field, _, value = line.partition(':')
            value = value[1:] if value.startswith(' ') else value
            ev.setdefault('data', [])
            if field == 'data': ev['data'].append(value)
            elif field in ('event', 'id', 'retry'): ev[field] = value

with httpx.stream('GET', 'http://127.0.0.1:8911/sse') as r:
    raw = r.read().decode()
print('content-type:', r.headers['content-type'])
print('on the wire :', repr(raw[:96]) + '...')
for event, id_, data in parse_sse(raw.split('\n')):
    print(f'event={event:7} id={id_}  data={data!r}')`;
const OUT_SSE = String.raw`content-type: text/event-stream; charset=utf-8
on the wire : 'retry: 2000\nevent: meta\ndata: connected\n\nid: 1\nevent: token\ndata: {"text": "Your "}\n\nid: 2\nevent'...
event=meta    id=None  data='connected'
event=token   id=1  data='{"text": "Your "}'
event=token   id=2  data='{"text": "order "}'
event=token   id=3  data='{"text": "A-101 "}'
event=note    id=None  data='line one\nline two'
event=message id=None  data='[DONE]'`;
const PY_RELAY = String.raw`# 3. Proxy the provider's stream: read its SSE chunks, re-stream your own events, and save the full answer at the end
import json
from fastapi import Request

provider = FastAPI()                                       # stand-in for an OpenAI-style streaming API
provider.state.sent = 0

@provider.post('/v1/chat/completions')
async def completions(request: Request):
    async def gen():
        for w in ANSWER:
            await asyncio.sleep(0.05)
            provider.state.sent += 1
            yield 'data: ' + json.dumps({'choices': [{'delta': {'content': w + ' '}}]}) + '\n\n'
        yield 'data: ' + json.dumps({'choices': [], 'usage': {'completion_tokens': len(ANSWER)}}) + '\n\n'
        yield 'data: [DONE]\n\n'
    return StreamingResponse(gen(), media_type='text/event-stream')

servers.append(serve(provider, 8913))
saved = {}

async def relay(chat_id):
    parts, usage = [], None
    async with httpx.AsyncClient(timeout=30) as client:
        async with client.stream('POST', 'http://127.0.0.1:8913/v1/chat/completions',
                                 json={'model': 'your-model-name', 'stream': True}) as up:
            async for line in up.aiter_lines():
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                if chunk.get('usage'):
                    usage = chunk['usage']
                for choice in chunk['choices']:
                    if text := choice['delta'].get('content'):
                        parts.append(text)
                        yield sse(json.dumps({'text': text}), event='token')
    saved[chat_id] = {'answer': ''.join(parts).strip(), 'usage': usage}   # save once the stream is complete
    yield sse(json.dumps({'usage': usage}), event='done')

@app.post('/chats/{chat_id}/stream')
async def chat_stream(chat_id: str):
    return StreamingResponse(relay(chat_id), media_type='text/event-stream')

with httpx.stream('POST', 'http://127.0.0.1:8911/chats/c1/stream', timeout=10) as r:
    events = list(parse_sse(r.iter_lines()))
tokens = [json.loads(d)['text'] for e, _, d in events if e == 'token']
print('browser got', len(tokens), 'token events, then', events[-1][0], events[-1][2])
print('text so far:', ''.join(tokens)[:58] + '...')
print('saved in db:', saved['c1']['answer'][:40] + '...', '| usage', saved['c1']['usage'])
print('saved answer == streamed text:', saved['c1']['answer'] == ''.join(tokens).strip())`;
const OUT_RELAY = String.raw`browser got 31 token events, then done {"usage": {"completion_tokens": 31}}
text so far: Your order A-101 left our Lahore warehouse today and shoul...
saved in db: Your order A-101 left our Lahore warehou... | usage {'completion_tokens': 31}
saved answer == streamed text: True`;
const PY_DISC = String.raw`# 4. Client disconnects: stop generating (and stop paying the provider), and save what was produced
log = {}

async def relay_with_cleanup(chat_id):
    parts = []
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            async with client.stream('POST', 'http://127.0.0.1:8913/v1/chat/completions', json={'stream': True}) as up:
                async for line in up.aiter_lines():
                    if line.startswith('data: {') and (c := json.loads(line[6:])['choices']):
                        parts.append(c[0]['delta']['content'])
                        yield sse(json.dumps({'text': parts[-1]}), event='token')
        log[chat_id] = ('complete', len(parts))
    except asyncio.CancelledError:                          # Starlette cancels the response when the client leaves
        log[chat_id] = ('stopped by user', len(parts))      # save the partial answer and the tokens used
        raise                                               # leaving the async with closes the provider stream too

@app.post('/chats/{chat_id}/stream2')
async def chat_stream2(chat_id: str):
    return StreamingResponse(relay_with_cleanup(chat_id), media_type='text/event-stream')

provider.state.sent = 0
with httpx.stream('POST', 'http://127.0.0.1:8911/chats/c2/stream2', timeout=10) as r:
    got = 0
    for line in r.iter_lines():
        got += line.startswith('event: token')
        if got == 5:
            break                                           # the user pressed Stop / closed the tab
time.sleep(0.5)
print('browser read 5 tokens, then closed the connection')
print('server log:', log['c2'])
print(f'provider sent {provider.state.sent} of {len(ANSWER)} tokens, then its stream was closed too')`;
const OUT_DISC = String.raw`browser read 5 tokens, then closed the connection
server log: ('stopped by user', 5)
provider sent 5 of 31 tokens, then its stream was closed too`;
const PY_PING = String.raw`# 5. Keep-alive pings: proxies and load balancers drop a connection that sends nothing for a while
from sse_starlette import EventSourceResponse, __version__ as sse_version

async def slow_answer():                                   # the agent calls a tool for 3 s before the first token
    await asyncio.sleep(3)
    for w in ANSWER[:3]:
        yield {'event': 'token', 'data': w}

@app.get('/agent/no-ping')
async def no_ping():
    async def gen():
        async for ev in slow_answer():
            yield sse(ev['data'], event=ev['event'])
    return StreamingResponse(gen(), media_type='text/event-stream')

@app.get('/agent/ping')
async def with_ping():
    return EventSourceResponse(slow_answer(), ping=1)      # an SSE comment every 1 s while nothing else is sent

for path in ['/agent/no-ping', '/agent/ping']:
    t0 = time.perf_counter()
    try:                                                   # read timeout 1.5 s stands in for a proxy idle timeout
        with httpx.stream('GET', f'http://127.0.0.1:8911{path}', timeout=httpx.Timeout(10, read=1.5)) as r:
            lines = [l for l in r.iter_lines() if l]
        pings = [l for l in lines if l.startswith(':')]
        print(f'{path:15} OK after {time.perf_counter() - t0:.1f}s: {len(pings)} pings, then', [l for l in lines if l.startswith('data')])
    except httpx.ReadTimeout:
        print(f'{path:15} dropped after {time.perf_counter() - t0:.1f}s of silence (ReadTimeout)')
print('sse-starlette', sse_version, '| one ping line on the wire:', repr(pings[0][:16]) + '...')`;
const OUT_PING = String.raw`/agent/no-ping  dropped after 1.6s of silence (ReadTimeout)
/agent/ping     OK after 3.0s: 2 pings, then ['data: Your', 'data: order', 'data: A-101']
sse-starlette 4.0.1 | one ping line on the wire: ': ping - 2026-12'...`;
const PY_BUFFER = String.raw`# 6. Proxy buffering: a real nginx in front of the app can hold every token back until the answer is finished
import subprocess

@app.get('/plain/{mode}')
async def plain(mode: str):
    headers = {'X-Accel-Buffering': 'no'} if mode == 'header' else {}   # tells nginx not to buffer this response
    return StreamingResponse(fake_llm(), media_type='text/event-stream', headers=headers)

GZ = 'gzip on; gzip_types text/event-stream; gzip_min_length 0;'          # compression is a common hidden buffer
conf = f'''
pid /tmp/l51/nginx.pid; error_log /tmp/l51/nginx.err; events {{}}
http {{ access_log off;
  server {{ listen 8920;
    location /plain/ {{ proxy_pass http://127.0.0.1:8911; proxy_http_version 1.1; }}
    location /gz/ {{ proxy_pass http://127.0.0.1:8911/; proxy_http_version 1.1; {GZ} }}
    location /gzoff/ {{ proxy_pass http://127.0.0.1:8911/; proxy_http_version 1.1; {GZ} proxy_buffering off; }}
  }} }}'''
open('/tmp/l51/nginx.conf', 'w').write(conf)
subprocess.run(['nginx', '-c', '/tmp/l51/nginx.conf'], check=True)
time.sleep(0.3)

def timing(url):
    t0 = time.perf_counter()
    with httpx.stream('GET', url, timeout=10) as r:          # httpx asks for gzip, like a browser
        times = [time.perf_counter() - t0 for _ in r.iter_raw()]
    return times[0], times[-1], len(times)

for label, url in [('direct to the app', 'http://127.0.0.1:8911/plain/x'),
                   ('nginx defaults', 'http://127.0.0.1:8920/plain/x'),
                   ('nginx + gzip', 'http://127.0.0.1:8920/gz/plain/x'),
                   ('nginx + gzip, app header', 'http://127.0.0.1:8920/gz/plain/header'),
                   ('nginx + gzip, buffering off', 'http://127.0.0.1:8920/gzoff/plain/x')]:
    first, last, n = timing(url)
    print(f'{label:28} first bytes {first:.2f}s, last {last:.2f}s, {n} reads')
print(subprocess.run(['nginx', '-v'], capture_output=True, text=True).stderr.strip())
subprocess.run(['nginx', '-c', '/tmp/l51/nginx.conf', '-s', 'quit'], capture_output=True)`;
const OUT_BUFFER = String.raw`direct to the app            first bytes 0.09s, last 1.61s, 31 reads
nginx defaults               first bytes 0.09s, last 1.60s, 31 reads
nginx + gzip                 first bytes 1.60s, last 1.60s, 1 reads
nginx + gzip, app header     first bytes 0.04s, last 1.60s, 33 reads
nginx + gzip, buffering off  first bytes 0.04s, last 1.60s, 33 reads
nginx version: nginx/1.24.0 (Ubuntu)`;
const PY_RESUME = String.raw`# 7. Resume after a dropped connection: keep events in a Redis stream, replay from Last-Event-ID
import redis.asyncio as aioredis

subprocess.run(['redis-server', '--port', '6392', '--save', '', '--daemonize', 'yes'], check=True, capture_output=True)
time.sleep(0.3)
rdb = aioredis.Redis(port=6392, decode_responses=True)
import redis; redis.Redis(port=6392).flushall()                # start clean

async def generate(answer_id):                             # runs on its own, not tied to any one connection
    for w in ANSWER:
        await asyncio.sleep(0.05)
        await rdb.xadd(f'answer:{answer_id}', {'text': w + ' '})
    await rdb.xadd(f'answer:{answer_id}', {'done': '1'})
    await rdb.expire(f'answer:{answer_id}', 3600)

background = set()

@app.post('/answers/{answer_id}')
async def start_answer(answer_id: str):
    task = asyncio.create_task(generate(answer_id)); background.add(task); task.add_done_callback(background.discard)
    return {'stream_url': f'/answers/{answer_id}/events'}

@app.get('/answers/{answer_id}/events')
async def answer_events(answer_id: str, request: Request):
    last = request.headers.get('last-event-id', '0')           # where this client got up to
    async def gen():
        nonlocal last
        yield 'retry: 1000\n\n'
        while True:
            for _, entries in await rdb.xread({f'answer:{answer_id}': last}, block=5000) or []:
                for entry_id, fields in entries:
                    last = entry_id
                    if 'done' in fields:
                        yield sse('[DONE]', id=entry_id); return
                    yield sse(fields['text'], event='token', id=entry_id)
    return StreamingResponse(gen(), media_type='text/event-stream')

def read_events(headers, stop_after=None):
    got = []
    with httpx.stream('GET', 'http://127.0.0.1:8911/answers/a7/events', headers=headers, timeout=10) as r:
        for event, id_, data in parse_sse(r.iter_lines()):
            if data == '[DONE]':
                break
            got.append((id_, data))
            if len(got) == stop_after:
                break                                           # the phone switched from Wi-Fi to mobile data
    return got

httpx.post('http://127.0.0.1:8911/answers/a7')
first = read_events({}, stop_after=8)
time.sleep(0.5)                                                 # offline for half a second
rest = read_events({'Last-Event-ID': first[-1][0]})
words = [d for _, d in first + rest]
print('first connection :', len(first), 'tokens, last id', first[-1][0])
print('reconnected with Last-Event-ID, got', len(rest), 'more tokens')
print('total', len(words), 'of', len(ANSWER), '| gaps or repeats:', ''.join(words) != ''.join(w + ' ' for w in ANSWER))`;
const OUT_RESUME = String.raw`first connection : 8 tokens, last id 1797619523668-0
reconnected with Last-Event-ID, got 23 more tokens
total 31 of 31 | gaps or repeats: False`;
const PY_ERRORS = String.raw`# 8. Typed events and errors mid-stream: the status is already 200, so a failure has to travel as an event
class ProviderError(Exception): pass

async def agent_run(fail_after=None):
    yield 'tool_call', {'name': 'track_order', 'args': {'order_id': 'A-101'}}
    yield 'tool_result', {'status': 'shipped', 'city': 'Multan'}
    for i, w in enumerate(ANSWER[:8]):
        if i == fail_after:
            raise ProviderError('overloaded (529)')
        await asyncio.sleep(0.02)
        yield 'token', {'text': w + ' '}
    yield 'usage', {'input_tokens': 412, 'output_tokens': 8}

@app.post('/agent/{mode}')
async def agent(mode: str):
    async def gen():
        try:
            async for kind, payload in agent_run(fail_after=4 if mode == 'fail' else None):
                yield sse(json.dumps(payload), event=kind)
            yield sse('[DONE]', event='done')
        except ProviderError as e:                     # too late for a 5xx: send an error event the UI can show
            yield sse(json.dumps({'code': 'provider_error', 'message': str(e), 'retryable': True}), event='error')
    return StreamingResponse(gen(), media_type='text/event-stream')

for mode in ['ok', 'fail']:
    with httpx.stream('POST', f'http://127.0.0.1:8911/agent/{mode}', timeout=10) as r:
        events = list(parse_sse(r.iter_lines()))
    kinds = [e for e, _, _ in events]
    text = ''.join(json.loads(d)['text'] for e, _, d in events if e == 'token')
    print(f'{mode:4} status {r.status_code} | events', {k: kinds.count(k) for k in dict.fromkeys(kinds)})
    print(f'     shown: {text!r}', '| last event:', events[-1][0], events[-1][2] if events[-1][0] == 'error' else '')`;
const OUT_ERRORS = String.raw`ok   status 200 | events {'tool_call': 1, 'tool_result': 1, 'token': 8, 'usage': 1, 'done': 1}
     shown: 'Your order A-101 left our Lahore warehouse today ' | last event: done 
fail status 200 | events {'tool_call': 1, 'tool_result': 1, 'token': 4, 'error': 1}
     shown: 'Your order A-101 left ' | last event: error {"code": "provider_error", "message": "overloaded (529)", "retryable": true}`;
const PY_LOAD = String.raw`# 9. Many streams at once: async code shares one event loop; blocking calls inside async def stall everyone
from anyio import to_thread

async def tokens_async(n=10):
    for _ in range(n):
        await asyncio.sleep(0.05)                     # waiting on the provider without blocking
        yield 'x '

def tokens_sync(n=10):
    for _ in range(n):
        time.sleep(0.05)                              # sync generator: Starlette runs each step in a thread
        yield 'x '

async def tokens_blocking(n=10):
    for _ in range(n):
        time.sleep(0.05)                              # BUG: a blocking call inside async def freezes the loop
        yield 'x '

@app.get('/many/{kind}')
async def many(kind: str):
    gen = {'async': tokens_async, 'sync': tokens_sync, 'blocking': tokens_blocking}[kind]()
    return StreamingResponse(gen, media_type='text/plain')

async def load(kind, users):
    async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(max_connections=200)) as c:
        async def one():
            async with c.stream('GET', f'http://127.0.0.1:8911/many/{kind}') as r:
                return len(await r.aread())
        t0 = time.perf_counter()
        await asyncio.gather(*[one() for _ in range(users)])
        return time.perf_counter() - t0

print('one stream of 10 tokens takes about 0.5 s')
for kind, users in [('async', 100), ('sync', 100), ('blocking', 10)]:
    print(f'{users:3} users, {kind:8} generator: all done in {asyncio.run(load(kind, users)):.1f}s')
async def thread_limit():
    return to_thread.current_default_thread_limiter().total_tokens
print('threads for sync generators (anyio default):', asyncio.run(thread_limit()))`;
const OUT_LOAD = String.raw`one stream of 10 tokens takes about 0.5 s
100 users, async    generator: all done in 0.7s
100 users, sync     generator: all done in 1.5s
 10 users, blocking generator: all done in 5.1s
threads for sync generators (anyio default): 40`;
const PY_SHIP = String.raw`# 10. Testing and shipping: test the stream like any endpoint, then the production checklist
from fastapi.testclient import TestClient

def test_chat_stream():
    client = TestClient(app)
    with client.stream('POST', '/chats/t1/stream') as r:
        assert r.status_code == 200
        assert r.headers['content-type'].startswith('text/event-stream')
        events = list(parse_sse(r.iter_lines()))
    assert events[0][0] == 'token' and events[-1][0] == 'done'
    assert saved['t1']['answer'].startswith('Your order A-101')
    return len(events)

print('test_chat_stream passed:', test_chat_stream(), 'events, saved answer checked')
checks = {'SSE headers': 'text/event-stream, Cache-Control: no-cache, X-Accel-Buffering: no',
          'pings': 'every 15 s (sse-starlette default)', 'disconnect': 'cancel, save partial, close provider stream',
          'resume': 'event ids + Last-Event-ID', 'errors': 'event: error with a code'}
for k, v in checks.items():
    print(f'{k:11} -> {v}')
subprocess.run(['redis-cli', '-p', '6392', 'shutdown', 'nosave'], capture_output=True)
for s in servers:
    s.should_exit = True`;
const OUT_SHIP = String.raw`test_chat_stream passed: 32 events, saved answer checked
SSE headers -> text/event-stream, Cache-Control: no-cache, X-Accel-Buffering: no
pings       -> every 15 s (sse-starlette default)
disconnect  -> cancel, save partial, close provider stream
resume      -> event ids + Last-Event-ID
errors      -> event: error with a code`;
const STREAM_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Perceived wait: 400 output tokens at 50 tokens a second, first token after 0.6 s. Full answer vs first words
print(f'P1 without streaming the user waits {0.6 + 400 / 50:.1f} s; with streaming, first words after 0.6 s')

# P2. Saved by stopping: users press Stop after 120 of 800 tokens on 30% of 20,000 answers a day
saved = 20_000 * 0.30 * (800 - 120)
print(f'P2 {saved:,.0f} output tokens a day not generated, if the server stops the provider stream')

# P3. Pings: the load balancer drops idle connections after 60 s; a tool call can take 90 s. Ping interval?
print('P3 any ping under 60 s keeps it open; 15 s leaves room for delays (and a 90 s tool call needs pings)')

# P4. Threads: 300 users stream at once from a sync generator; 40 threads, each token step holds a thread 50 ms
print(f'P4 at most {40 / 0.05:.0f} token steps a second for everyone, about {40 / 0.05 / 300:.1f} tokens a second each')

# P5. Browser limit: HTTP/1.1 allows 6 connections per domain. A user opens 8 tabs, each with an EventSource
print(f'P5 {8 - 6} tabs hang waiting for a connection; use HTTP/2 (one connection, many streams) or share one stream')`;
const STREAM_OUT_PRACTICE = String.raw`P1 without streaming the user waits 8.6 s; with streaming, first words after 0.6 s
P2 4,080,000 output tokens a day not generated, if the server stops the provider stream
P3 any ping under 60 s keeps it open; 15 s leaves room for delays (and a 90 s tool call needs pings)
P4 at most 800 token steps a second for everyone, about 2.7 tokens a second each
P5 2 tabs hang waiting for a connection; use HTTP/2 (one connection, many streams) or share one stream`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why stream', PY_WHY],
  ['the SSE format', PY_SSE],
  ['relaying the provider stream', PY_RELAY],
  ['client disconnects', PY_DISC],
  ['keep-alive pings', PY_PING],
  ['proxy buffering', PY_BUFFER],
  ['resuming with Last-Event-ID', PY_RESUME],
  ['typed events and errors', PY_ERRORS],
  ['many streams at once', PY_LOAD],
  ['testing and shipping', PY_SHIP],
  ['practice: solutions', STREAM_PY_PRACTICE],
];
const code = PARTS.map(([t, src], i) => `# ${i + 1}. ${t}\n${src}`).join('\n\n');
/** Code-panel lines of part k (1-based), header to last line. */
const part = (k: number): number[] => {
  const a = lineOf(code, `# ${k}. `);
  const b = k < PARTS.length ? lineOf(code, `# ${k + 1}. `) - 2 : code.split('\n').length;
  return Array.from({ length: b - a + 1 }, (_, i) => a + i);
};

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const STREAM_QA = [
  card('1. Why stream LLM responses?', 'Generation is slow: a few hundred tokens can take several seconds. Streaming sends words as they are made, so the user sees the first words almost at once. The full endpoint answered after 1.64 s in one piece; the streaming one showed the first words after 0.11 s and finished at 1.62 s (step 1). Total time barely changes; time to first token (TTFT) and how fast it feels do. It also lets users stop a bad answer early.'),
  card('2. How does streaming work over HTTP?', 'The server sends the response in pieces instead of all at once. With HTTP/1.1 that is chunked transfer encoding: the stream had transfer-encoding chunked and no content-length (step 1). In FastAPI you return a StreamingResponse wrapping a generator; in Express you call res.write for each piece and res.end at the end. HTTP/2 streams data frames the same way without chunked encoding.'),
  card('3. What is Server-Sent Events and what does an event look like?', 'SSE is a text format over one long HTTP response with content type text/event-stream. Each event is lines of field: value (data, event, id, retry), ended by a blank line; lines starting with a colon are comments (step 2). Multi-line data uses several data lines. The browser EventSource API parses it and reconnects by itself, sending the last id back as Last-Event-ID. OpenAI and Anthropic stream their APIs as SSE.'),
  card('4. SSE or WebSockets for a chat UI?', 'SSE is enough when only the server streams to the client, which is the usual LLM case: the user sends a POST and the answer streams back. It is plain HTTP, so it passes proxies, uses normal auth and reconnects itself. Use WebSockets when both sides send at any time, such as voice, collaborative editing or live typing indicators. Long polling is the fallback when neither works.'),
  card('5. How do you proxy a provider stream and save the answer?', 'Open the provider stream with an async HTTP client, parse its chunks, send your own events to the browser, and collect the text as you go. Save the full answer and the usage once the stream ends (step 3). The browser got 31 token events and the saved answer matched the streamed text exactly. Never send the provider’s raw stream or your API key to the browser.'),
  card('6. What happens when the user closes the tab mid-answer?', 'Starlette notices the disconnect and cancels the response, which raises CancelledError inside your generator (step 4). Catch it to save the partial answer and the tokens used, then re-raise. Because the provider stream was opened with async with, leaving the block closed it too: the provider sent only 5 of 31 tokens. Without this you keep paying for tokens nobody reads.'),
  card('7. Why do long streams get cut off in production, and how do you prevent it?', 'Proxies and load balancers close connections that stay silent too long: nginx proxy_read_timeout and the AWS ALB idle timeout are both 60 s by default. While an agent runs a slow tool nothing is sent. With a 1.5 s read timeout standing in for a proxy, the stream without pings was dropped and the one with SSE comment pings every 1 s finished (step 5). sse-starlette pings every 15 s by default.'),
  card('8. Tokens arrive all at once in production but stream fine locally. Why?', 'Something between the app and the browser is buffering: a reverse proxy, compression, or a CDN. Behind a real nginx 1.24 with gzip on for text/event-stream, all 31 tokens arrived together at 1.60 s (step 6). Sending X-Accel-Buffering: no from the app, or proxy_buffering off in nginx, brought the first bytes back to 0.04 s. Also send Cache-Control: no-cache and check the CDN.'),
  card('9. How do you resume a stream after a dropped connection?', 'Give every event an id and keep events outside the connection, for example in a Redis stream, while generation runs as its own task (step 7). On reconnect the client sends Last-Event-ID and the server replays everything after it. The first connection got 8 tokens, the reconnect got the other 23, with no gaps or repeats. EventSource sends Last-Event-ID automatically; with fetch you send it yourself.'),
  card('10. How do you handle errors and scale streaming endpoints?', 'Once the first byte is sent the status is 200, so a failure must be sent as an error event with a code and whether it can be retried; the UI keeps the partial text (step 8). Use typed events for tool calls, tokens and usage. Keep generators async: 100 async streams finished in 0.7 s, 100 sync generators took 1.5 s because they share 40 threads, and a blocking call inside async def made just 10 streams take 5.1 s (step 9). Test streams with TestClient (step 10).'),
];

const STREAM_PRACTICE_CARDS = [
  card('P1. Perceived wait', 'An answer has 400 output tokens generated at 50 tokens a second, and the first token comes after 0.6 s. How long does the user wait without streaming, and with streaming?'),
  card('P2. Saved by stopping', '20,000 answers a day average 800 tokens. On 30% of them users press Stop after 120 tokens. How many output tokens a day are saved if the server stops the provider stream?'),
  card('P3. Pings', 'Your load balancer drops connections idle for 60 s, and an agent tool call can take 90 s. Will the stream survive without pings? What ping interval would you use?'),
  card('P4. Threads', '300 users stream at once from a sync generator. There are 40 threads and each token step holds a thread for 50 ms. How many tokens a second can each user get?'),
  card('P5. Browser limit', 'Over HTTP/1.1 a browser opens at most 6 connections per domain. A user opens 8 tabs of your app, each with its own EventSource. What happens, and how do you fix it?'),
  card('Say it out loud', 'In one minute: “Design the streaming chat endpoint for a shop assistant: format, proxying the model, saving answers, stop button, pings, proxies, reconnects, errors and load.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '14-streaming-responses',
  code,
  factsTitle: 'Streaming Responses',
  factsFoot: 'Stream LLM answers so users see words at once. Use SSE for server-to-client streams, proxy the provider stream and save the full answer at the end, stop and save on disconnect, send pings through proxies, turn off buffering, give events ids so clients can resume, send errors as events, keep generators async, and test streams like any endpoint.',
  steps: [
  {
    label: 'Why stream',
    title: 'Why stream: the first words arrive in milliseconds instead of after the whole answer',
    kind: 'Concept',
    body: [
      'An LLM writes token by token, and a long answer takes seconds. Without streaming the user stares at a spinner. With streaming they read while the model writes. Interviewers call this <strong>time to first token</strong> (TTFT).',
      'On a real Uvicorn server, the full endpoint answered after <strong>1.64 s</strong> in one piece. The streaming one showed the first words after <strong>0.11 s</strong> and finished at 1.62 s in 31 chunks. The total time is about the same; the wait the user feels is not.',
      'In FastAPI you return a <strong>StreamingResponse</strong> around a generator. Over HTTP/1.1 it goes out with <strong>transfer-encoding: chunked</strong> and no content-length, because the size is not known yet. In Express this is res.write per piece and res.end.',
    ],
    example: { title: 'Where streaming helps', steps: [
      'Chat answers',
      'Long summaries and reports',
      'Agent steps as they happen',
      'Progress of a slow job',
    ] },
    note: { title: 'In practice', text: 'Streaming also lets the user press Stop on a wrong answer, which saves tokens (step 4). For short answers or JSON you parse as a whole, a normal response is simpler.' },
    plain: [
      { term: 'streaming', means: 'Sending the answer in pieces.', everyday: 'A live commentary, not a recap.', ai: 'Token by token.' },
      { term: 'TTFT', means: 'Time to first token.', everyday: 'How soon the waiter says hello.', ai: '0.11 s here.' },
      { term: 'chunked encoding', means: 'Size unknown, sent in parts.', everyday: 'Courses served one by one.', ai: 'No content-length.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Full answer', value: '1.64 s wait' },
      { label: 'Streamed: first words', value: '0.11 s', hot: true },
      { label: 'Total', value: 'about the same' },
      { label: 'Header', value: 'chunked' },
    ],
    view: () => row(
      table({ title: '31-word answer', cols: ['first words', 'all words'],
        rows: [['1.64 s', '1.64 s'], ['0.11 s', '1.62 s']],
        lead: (i) => ['/chat/full', '/chat/stream'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_WHY, 'python', 'why_stream.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'SSE format',
    title: 'Server-Sent Events: lines of field: value, and a blank line ends each event',
    kind: 'Step',
    body: [
      '<strong>SSE</strong> is a plain-text format sent as one long response with content type <strong>text/event-stream</strong>. Each event is a few lines of <strong>field: value</strong> and ends with a <strong>blank line</strong>.',
      'The fields are <strong>data</strong> (the payload; several lines for multi-line text), <strong>event</strong> (a type, default “message”), <strong>id</strong> (sent back as Last-Event-ID on reconnect) and <strong>retry</strong> (milliseconds before reconnecting). A line starting with a colon is a <strong>comment</strong> and is ignored.',
      'The small parser read back 6 events: meta, three tokens with ids 1 to 3, a two-line note, and <strong>[DONE]</strong>, the end marker OpenAI uses. Browsers parse this with <strong>EventSource</strong>, which also reconnects by itself.',
    ],
    example: { title: 'One event on the wire', steps: [
      'id: 1',
      'event: token',
      'data: {"text": "Your "}',
      '(blank line)',
    ] },
    note: { title: 'In practice', text: 'EventSource only does GET and cannot send an Authorization header. Chat apps usually POST the question with fetch and read the body with a ReadableStream and an SSE parser, such as the fetch-event-source library.' },
    plain: [
      { term: 'SSE', means: 'Server-to-client event stream.', everyday: 'A ticker of news lines.', ai: 'How LLM APIs stream.' },
      { term: 'event field', means: 'The type of an event.', everyday: 'A label on an envelope.', ai: 'token, done, error.' },
      { term: 'EventSource', means: 'Browser API for SSE.', everyday: 'A radio tuned to one station.', ai: 'Reconnects by itself.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Content type', value: 'text/event-stream' },
      { label: 'Event ends with', value: 'a blank line', hot: true },
      { label: 'Comment line', value: 'starts with :' },
      { label: 'Events parsed', value: '6' },
    ],
    view: () => row(
      table({ title: 'SSE fields', cols: ['meaning'],
        rows: [['the payload, one line each'], ['event type'], ['for resuming'], ['reconnect delay, ms'], ['comment, ignored']],
        lead: (i) => ['data:', 'event:', 'id:', 'retry:', ': text'][i] }),
      col(codeBox(PY_SSE, 'python', 'sse_format.py'), output(OUT_SSE, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i >= 3 && i <= 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Proxy stream',
    title: 'Proxy the provider: re-stream your own events and save the full answer at the end',
    kind: 'Step',
    body: [
      'The browser must never call the model directly: your API key would leak. Your backend opens the provider stream with an <strong>async HTTP client</strong>, reads its chunks and sends <strong>your own events</strong> to the browser.',
      'Here a stand-in provider streams OpenAI-style chunks with <strong>choices[0].delta.content</strong>, then a usage chunk and <strong>data: [DONE]</strong>. The backend relayed <strong>31 token events</strong> and a final done event with usage.',
      'Collect the text as it passes and <strong>save once the stream completes</strong>: the saved answer matched the streamed text exactly, with usage for billing. Your own event format also hides which provider you use, so you can switch later.',
    ],
    example: { title: 'Relay loop', steps: [
      'Open the provider stream',
      'Parse each data: line',
      'Send a token event, keep the text',
      'At the end: save answer and usage',
    ] },
    note: { title: 'In practice', text: 'The OpenAI and Anthropic SDKs give you a stream object to loop over, so you rarely parse raw SSE from them. Anthropic’s stream uses named events such as content_block_delta and message_stop; the relay idea is the same.' },
    plain: [
      { term: 'delta', means: 'The new piece of text.', everyday: 'The next word on the teleprompter.', ai: 'choices[0].delta.content.' },
      { term: 'relay', means: 'Read one stream, write another.', everyday: 'An interpreter.', ai: 'Provider to browser.' },
      { term: 'usage', means: 'Tokens used.', everyday: 'The meter reading.', ai: 'Sent at the end.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Token events', value: '31' },
      { label: 'Last event', value: 'done + usage' },
      { label: 'Saved = streamed', value: 'True', hot: true },
      { label: 'API key in browser', value: 'never' },
    ],
    view: () => row(
      table({ title: 'who talks to whom', cols: ['sends'],
        rows: [['POST question'], ['token events, done'], ['provider chunks, [DONE]'], ['answer + usage']],
        lead: (i) => ['browser to API', 'API to browser', 'provider to API', 'API to database'][i] }),
      col(codeBox(PY_RELAY, 'python', 'relay.py'), output(OUT_RELAY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Disconnects',
    title: 'Client disconnects: stop generating, close the provider stream, and save what was produced',
    kind: 'Step',
    body: [
      'Users close tabs and press Stop all the time. If the server keeps generating, you <strong>pay for tokens nobody reads</strong> and hold a connection open for nothing.',
      'Starlette watches for the disconnect and <strong>cancels the response</strong>, which raises <strong>CancelledError</strong> inside the generator. The browser read 5 tokens and left; the server logged <strong>“stopped by user”, 5</strong>, and the provider sent only <strong>5 of 31</strong> tokens.',
      'Catch the cancel to save the partial answer and usage, then <strong>re-raise</strong>. Open the provider stream with <strong>async with</strong>, so leaving the block closes it. You can also check await request.is_disconnected() in a loop.',
    ],
    example: { title: 'On disconnect', steps: [
      'Stop the generator',
      'Close the provider stream',
      'Save the partial answer',
      'Record the tokens used',
    ] },
    note: { title: 'In practice', text: 'Sync generators run in a thread and only notice the disconnect at the next step, and code that swallows CancelledError keeps running. Always re-raise it after cleanup.' },
    plain: [
      { term: 'disconnect', means: 'The client went away.', everyday: 'The caller hung up.', ai: 'Tab closed, Stop pressed.' },
      { term: 'CancelledError', means: 'asyncio’s “stop now”.', everyday: 'The order was cancelled.', ai: 'Raised in the generator.' },
      { term: 'async with', means: 'Closes the resource on exit.', everyday: 'Shutting the tap when you leave.', ai: 'Closes the provider stream.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Browser read', value: '5 tokens' },
      { label: 'Server log', value: 'stopped by user' },
      { label: 'Provider sent', value: '5 of 31', hot: true },
      { label: 'After cleanup', value: 're-raise' },
    ],
    view: () => row(
      table({ title: 'after the user left', cols: ['tokens'],
        rows: [['5'], ['5'], ['5 of 31']],
        lead: (i) => ['browser read', 'saved as partial', 'provider generated'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DISC, 'python', 'disconnect.py'), output(OUT_DISC, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Pings',
    title: 'Keep-alive pings: silent connections get closed, so send a comment while the agent thinks',
    kind: 'Step',
    body: [
      'Proxies and load balancers close connections that send nothing for a while: <strong>nginx proxy_read_timeout</strong> and the <strong>AWS ALB idle timeout</strong> are both <strong>60 s</strong> by default. An agent that runs a slow tool sends nothing until it is done.',
      'A 1.5 s read timeout stood in for a proxy. With a 3 s tool call and no pings the stream was <strong>dropped after 1.6 s</strong>. With <strong>sse-starlette</strong>’s EventSourceResponse and ping=1, two comment pings went out and the answer arrived after 3.0 s.',
      'Pings are SSE <strong>comments</strong>, so clients ignore them. sse-starlette sends one every <strong>15 s</strong> by default. It also sets the SSE headers for you.',
    ],
    example: { title: 'Silence killers', steps: [
      'nginx proxy_read_timeout: 60 s',
      'AWS ALB idle timeout: 60 s',
      'Corporate proxies, mobile networks',
      'Fix: ping well under the limit',
    ] },
    note: { title: 'In practice', text: 'Also send status events during long tool calls, like “searching orders...”. They keep the connection alive and tell the user something is happening.' },
    plain: [
      { term: 'idle timeout', means: 'Close after silence.', everyday: 'A phone line that hangs up.', ai: '60 s on ALB.' },
      { term: 'ping', means: 'A small “still here”.', everyday: '“Still with me?”', ai: ': ping comment.' },
      { term: 'sse-starlette', means: 'SSE helper for FastAPI.', everyday: 'A ready-made kit.', ai: 'EventSourceResponse.' },
    ],
    lines: part(5),
    facts: [
      { label: 'No pings', value: 'dropped at 1.6 s', hot: true },
      { label: 'Pings every 1 s', value: 'finished at 3.0 s' },
      { label: 'Default ping', value: '15 s' },
      { label: 'Proxy defaults', value: '60 s' },
    ],
    view: () => row(
      table({ title: '3 s tool call, 1.5 s idle limit', cols: ['result'],
        rows: [['dropped (ReadTimeout)'], ['2 pings, then the answer']],
        lead: (i) => ['no pings', 'ping every 1 s'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_PING, 'python', 'pings.py'), output(OUT_PING, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Buffering',
    title: 'Proxy buffering: something in the middle can hold every token until the answer is done',
    kind: 'Step',
    body: [
      '“It streams on my laptop but arrives all at once in production” is a classic bug. A <strong>reverse proxy</strong>, <strong>compression</strong> or a <strong>CDN</strong> is collecting the pieces before passing them on.',
      'Behind a real <strong>nginx 1.24</strong> with its defaults, the stream still flowed here. With <strong>gzip on</strong> for text/event-stream, all 31 tokens arrived <strong>together at 1.60 s</strong>, in 1 read.',
      'Sending <strong>X-Accel-Buffering: no</strong> from the app, or <strong>proxy_buffering off</strong> in nginx, brought the first bytes back to <strong>0.04 s</strong>. Also send <strong>Cache-Control: no-cache</strong>, and check CDN and platform settings.',
    ],
    example: { title: 'Checklist', steps: [
      'X-Accel-Buffering: no',
      'Cache-Control: no-cache',
      'No compression on event streams',
      'Check the CDN streams responses',
    ] },
    note: { title: 'In practice', text: 'Starlette’s GZipMiddleware already skips text/event-stream. Test streaming through the same proxy and CDN you use in production, not only against localhost.' },
    plain: [
      { term: 'reverse proxy', means: 'A server in front of your app.', everyday: 'A receptionist.', ai: 'nginx, a load balancer.' },
      { term: 'buffering', means: 'Collecting data before sending.', everyday: 'Waiting to fill the van.', ai: 'Tokens held back.' },
      { term: 'X-Accel-Buffering', means: 'Tells nginx not to buffer.', everyday: '“Send it as it comes.”', ai: 'Set by the app.' },
    ],
    lines: part(6),
    facts: [
      { label: 'nginx + gzip', value: 'all at 1.60 s', hot: true },
      { label: 'With the header', value: 'first at 0.04 s' },
      { label: 'buffering off', value: 'first at 0.04 s' },
      { label: 'nginx', value: '1.24.0' },
    ],
    view: () => row(
      table({ title: 'first bytes through nginx', cols: ['first', 'last'],
        rows: [['0.09 s', '1.60 s'], ['1.60 s', '1.60 s'], ['0.04 s', '1.60 s'], ['0.04 s', '1.60 s']],
        lead: (i) => ['defaults', 'gzip on', 'gzip + app header', 'gzip + buffering off'][i], rowTone: (i) => (i === 1 ? 'drop' : i >= 2 ? 'keep' : '') }),
      col(codeBox(PY_BUFFER, 'python', 'buffering.py'), output(OUT_BUFFER, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Resume',
    title: 'Resume after a drop: keep events outside the connection and replay from Last-Event-ID',
    kind: 'Step',
    body: [
      'Phones switch networks and laptops sleep. If generation lives inside the connection, a drop loses the answer. Instead run generation as its <strong>own task</strong> that writes every event to a store, here a real <strong>Redis stream</strong> (XADD).',
      'Every event carries its Redis entry <strong>id</strong>. The first connection got <strong>8 tokens</strong> and dropped. Half a second later the client reconnected with <strong>Last-Event-ID</strong>, and the server read with XREAD from that id: <strong>23 more tokens</strong>, 31 of 31, no gaps or repeats.',
      'EventSource sends Last-Event-ID by itself after waiting <strong>retry</strong> ms; with fetch you send it yourself. Give the stream an expiry (1 hour here), and check that the user owns it.',
    ],
    example: { title: 'Resumable stream', steps: [
      'POST starts the generation task',
      'Task XADDs each event to Redis',
      'GET streams from an id with XREAD',
      'Reconnect sends Last-Event-ID',
    ] },
    note: { title: 'In practice', text: 'Decoupling generation from the connection also lets the answer finish while the user is away, and lets a second tab or device follow the same answer. Vercel’s AI SDK and other chat tools offer resumable streams this way.' },
    plain: [
      { term: 'Last-Event-ID', means: 'The last id the client got.', everyday: 'A bookmark.', ai: 'Resume from here.' },
      { term: 'Redis stream', means: 'An append-only log in Redis.', everyday: 'A numbered receipt roll.', ai: 'XADD, XREAD.' },
      { term: 'decoupled', means: 'Not tied to one connection.', everyday: 'The oven keeps baking.', ai: 'Generation as a task.' },
    ],
    lines: part(7),
    facts: [
      { label: 'First connection', value: '8 tokens' },
      { label: 'After reconnect', value: '23 tokens' },
      { label: 'Total', value: '31 of 31', hot: true },
      { label: 'Gaps or repeats', value: 'none' },
    ],
    view: () => row(
      table({ title: 'one answer, two connections', cols: ['tokens'],
        rows: [['8'], ['0.5 s offline'], ['23']],
        lead: (i) => ['first connection', 'phone switches network', 'reconnect with Last-Event-ID'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_RESUME, 'python', 'resume.py'), output(OUT_RESUME, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Errors',
    title: 'Typed events and errors mid-stream: the status is already 200, so errors travel as events',
    kind: 'Step',
    body: [
      'An agent stream carries more than text. Use <strong>typed events</strong>: tool_call, tool_result, token, usage, done. The UI shows a “Tracking order A-101...” card for the tool call and text for tokens.',
      'Once the first byte is sent the <strong>status is 200</strong> and cannot change. When the provider failed after 4 tokens, the server sent an <strong>error event</strong> with a code, a message and <strong>retryable: true</strong>. The user still saw the partial text.',
      'Errors before streaming starts, like bad input or no auth, should still be normal <strong>4xx</strong> responses. Validate first, then start the stream.',
    ],
    example: { title: 'Event types', steps: [
      'tool_call, tool_result',
      'token',
      'usage, done',
      'error with code and retryable',
    ] },
    note: { title: 'In practice', text: 'Provider SDKs send errors the same way: Anthropic’s stream has an error event, for example when the API is overloaded. Show a “Retry” button for retryable errors and keep the partial answer marked as incomplete.' },
    plain: [
      { term: 'typed event', means: 'An event with a kind.', everyday: 'Coloured envelopes.', ai: 'tool_call, token.' },
      { term: 'error event', means: 'A failure sent in the stream.', everyday: 'A note: “kitchen ran out”.', ai: 'code, retryable.' },
      { term: 'partial answer', means: 'Text before the failure.', everyday: 'Half a letter.', ai: '4 tokens kept.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Normal run', value: '12 events, done' },
      { label: 'Failure after', value: '4 tokens' },
      { label: 'Status', value: 'still 200', hot: true },
      { label: 'Error event', value: 'retryable: true' },
    ],
    view: () => row(
      table({ title: 'two runs', cols: ['status', 'ends with'],
        rows: [['200', 'done'], ['200', 'error event']],
        lead: (i) => ['provider OK', 'provider failed'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_ERRORS, 'python', 'errors.py'), output(OUT_ERRORS, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Concurrency',
    title: 'Many streams at once: async generators share one loop, blocking calls stall everyone',
    kind: 'Step',
    body: [
      'Streams stay open for seconds, so a server holds many at once. With <strong>async</strong> generators that await, one process served <strong>100 streams in 0.7 s</strong>, close to the 0.5 s one stream takes.',
      'A <strong>sync</strong> generator runs each step in a thread from a pool of <strong>40</strong> (anyio’s default), so 100 streams took <strong>1.5 s</strong>. A <strong>blocking call inside async def</strong> (time.sleep, requests, a sync database driver) freezes the whole loop: just <strong>10 streams took 5.1 s</strong>.',
      'So use async clients (httpx.AsyncClient, the async OpenAI and Anthropic clients, asyncpg), or run blocking code with run_in_threadpool. Scale out with more workers and machines.',
    ],
    example: { title: 'Async-safe calls', steps: [
      'await asyncio.sleep, not time.sleep',
      'httpx.AsyncClient, not requests',
      'AsyncOpenAI, AsyncAnthropic',
      'asyncpg or an async ORM',
    ] },
    note: { title: 'In practice', text: 'Node has the same rule: one event loop, so a CPU-heavy or sync call in a route blocks every open stream. Move heavy work to a worker or a background job.' },
    plain: [
      { term: 'event loop', means: 'Runs many async tasks in turn.', everyday: 'One waiter, many tables.', ai: 'Serves 100 streams.' },
      { term: 'blocking call', means: 'Holds the loop while waiting.', everyday: 'A waiter stuck at one table.', ai: 'time.sleep in async.' },
      { term: 'thread pool', means: 'Threads for sync code.', everyday: 'Extra staff, 40 of them.', ai: 'Sync generators.' },
    ],
    lines: part(9),
    facts: [
      { label: '100 async streams', value: '0.7 s' },
      { label: '100 sync streams', value: '1.5 s' },
      { label: '10 blocking streams', value: '5.1 s', hot: true },
      { label: 'Thread pool', value: '40' },
    ],
    view: () => row(
      table({ title: 'all streams finished', cols: ['users', 'time'],
        rows: [['100', '0.7 s'], ['100', '1.5 s'], ['10', '5.1 s']],
        lead: (i) => ['async generator', 'sync generator', 'blocking in async def'][i], rowTone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_LOAD, 'python', 'concurrency.py'), output(OUT_LOAD, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Ship it',
    title: 'Testing and shipping: test the stream like any endpoint, then check the whole path',
    kind: 'Step',
    body: [
      'Test streams with FastAPI’s <strong>TestClient</strong> and client.stream(): check the status, the content type, the first and last events, and what was saved. The test passed with <strong>32 events</strong> and the saved answer checked.',
      'Ship with the SSE headers, pings, disconnect handling, event ids and error events from this lesson. On the frontend, POST with <strong>fetch</strong>, read the body stream, parse SSE, and append tokens to the message. Over HTTP/1.1 browsers allow only <strong>6 connections per domain</strong>, so use HTTP/2.',
      'Choose the transport by direction: <strong>SSE</strong> for server-to-client answers, <strong>WebSockets</strong> when both sides talk at any time, and long polling as a fallback. Watch TTFT, stream length, disconnects and error events in your metrics.',
    ],
    example: { title: 'Frontend loop', steps: [
      'fetch POST /chats/id/stream',
      'res.body.getReader()',
      'Parse events, append tokens',
      'Abort with AbortController on Stop',
    ] },
    note: { title: 'Interview tip', text: 'Cover TTFT, chunked responses and the SSE format, SSE versus WebSockets, relaying the provider stream and saving the answer, stopping on disconnect, pings for idle timeouts, proxy buffering and X-Accel-Buffering, resuming with Last-Event-ID, error events after a 200, and async generators for many streams.' },
    plain: [
      { term: 'TestClient.stream', means: 'Read a streamed test response.', everyday: 'Listening to a test call.', ai: 'Assert the events.' },
      { term: 'AbortController', means: 'Cancels a fetch in the browser.', everyday: 'The Stop button.', ai: 'Triggers the disconnect.' },
      { term: 'HTTP/2', means: 'Many streams on one connection.', everyday: 'One road, many lanes.', ai: 'No 6-tab limit.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Test', value: 'passed, 32 events', hot: true },
      { label: 'HTTP/1.1 limit', value: '6 per domain' },
      { label: 'Ping default', value: '15 s' },
      { label: 'Browser stop', value: 'AbortController' },
    ],
    view: () => row(
      col(
        table({ title: 'which transport?', cols: ['use'],
          rows: [['SSE over fetch'], ['WebSockets'], ['long polling'], ['webhook']],
          lead: (i) => ['chat answers, agent steps', 'voice, live collaboration', 'fallback when streams fail', 'server to server, when done'][i] }),
        callout('Stream with SSE, relay the provider and save at the end, stop on disconnect, ping under the idle timeout, turn off buffering, use event ids to resume, send errors as events, keep everything async, and test the stream.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'ship_it.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Streaming Responses',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 6 and 8 come up most: why stream, the SSE format, what happens on disconnect, and why tokens arrive all at once behind a proxy. Expect a follow-up on SSE versus WebSockets.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a streaming chat endpoint: POST with fetch, SSE events for tokens, tool calls, usage and errors, the backend relaying the provider stream and saving the answer, stop on disconnect, pings under the load balancer timeout, X-Accel-Buffering off, event ids in Redis for resuming, and async clients throughout.' },
    view: () => row(col(...STREAM_QA.slice(0, 5)), col(...STREAM_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is perceived wait; 2 is tokens saved by Stop; 3 is ping interval; 4 is thread limits; 5 is the browser connection limit.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a streaming chat endpoint in FastAPI with a React client: SSE events for tokens, tool calls, usage, done and error; a relay from a provider stream that saves the answer and usage; a Stop button that cancels the provider call; pings every 15 s; X-Accel-Buffering: no behind nginx; resume from Last-Event-ID with a Redis stream; and a TestClient test for the event sequence.' },
    lines: part(11),
    view: () => row(
      col(...STREAM_PRACTICE_CARDS),
      col(
        codeBox(STREAM_PY_PRACTICE, 'python', 'practice.py'),
        output(STREAM_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
