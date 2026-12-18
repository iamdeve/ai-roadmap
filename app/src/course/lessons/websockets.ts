// 14 · WebSockets: long-lived, two-way connections for live AI features. The
// upgrade handshake, pushing messages and binary frames, a JSON message
// protocol with validation, streaming tokens with a Stop button that cancels
// the model, rooms and broadcast, close codes and disconnects, heartbeats for
// dead connections, Origin checks and one-time tickets for auth, size and rate
// limits, and scaling across servers with Redis pub/sub.
//
// The code runs on FastAPI 0.168.1, Uvicorn 0.57.0 and the websockets library
// 17.4 (Python 3.13). Every step starts a real Uvicorn server on localhost and
// talks to it with a real WebSocket client; step 10 also runs a real Redis
// 7.0 server with redis-py 8.2. Token streams use a stand-in model. Facts are
// from RFC 6455 and the Uvicorn and websockets docs (December 2026). Every
// output below was printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_UPGRADE = String.raw`# 1. The upgrade: a WebSocket starts as an HTTP GET that asks to switch protocols; the server answers 101
import asyncio, base64, hashlib, os, socket, threading, time
import uvicorn, websockets, fastapi
from fastapi import FastAPI, WebSocket

def serve(app, port, **kw):                    # a real Uvicorn server in a background thread
    srv = uvicorn.Server(uvicorn.Config(app, port=port, log_level='warning', **kw))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.02)
    return srv

app = FastAPI()

@app.websocket('/ws')
async def echo(ws: WebSocket):
    await ws.accept()
    async for text in ws.iter_text():
        await ws.send_text(f'echo: {text}')

srv = serve(app, 8801)
key = base64.b64encode(os.urandom(16)).decode()
s = socket.create_connection(('127.0.0.1', 8801))
s.sendall(f'GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
          f'Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode())
reply = s.recv(1024).decode().split('\r\n')
print('fastapi', fastapi.__version__, '| uvicorn', uvicorn.__version__, '| websockets', websockets.__version__)
print('server said :', reply[0])
accept = [h.split(': ')[1] for h in reply if h.lower().startswith('sec-websocket-accept')][0]
GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'                       # fixed by RFC 6455
expected = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
print('accept ok   :', accept == expected, '(sha1 of our key + the RFC GUID)')
s.close()

async def chat():
    async with websockets.connect('ws://127.0.0.1:8801/ws') as ws:        # the same TCP connection stays open
        for msg in ['hi', 'is M200 quiet?']:
            await ws.send(msg)
            print('received    :', await ws.recv())
asyncio.run(chat())
srv.should_exit = True`;
const OUT_UPGRADE = String.raw`fastapi 0.168.1 | uvicorn 0.57.0 | websockets 17.4
server said : HTTP/1.1 101 Switching Protocols
accept ok   : True (sha1 of our key + the RFC GUID)
received    : echo: hi
received    : echo: is M200 quiet?`;
const PY_MESSAGES = String.raw`# 2. Messages, not requests: either side can send at any time; frames are text or binary
import asyncio, json, time
import websockets
from fastapi import FastAPI, WebSocket

app = FastAPI()

@app.websocket('/ws/orders')
async def order_updates(ws: WebSocket):
    await ws.accept()
    sku = (await ws.receive_json())['watch']                         # the client says what it wants once
    for status in ['paid', 'packed', 'shipped']:                     # then the server pushes without being asked
        await asyncio.sleep(0.1)
        await ws.send_json({'type': 'order.status', 'sku': sku, 'status': status})
    await ws.send_bytes(b'\x89PNG...')                               # binary frames: images, audio chunks
    await ws.close()

srv = serve(app, 8802)

async def client():
    async with websockets.connect('ws://127.0.0.1:8802/ws/orders') as ws:
        t0 = time.perf_counter()
        await ws.send(json.dumps({'watch': 'ali-1'}))
        async for frame in ws:                                       # ends when the server closes
            kind = 'binary' if isinstance(frame, bytes) else 'text'
            print(f'{time.perf_counter() - t0:.1f}s {kind:6}', frame if kind == 'text' else f'{len(frame)} bytes')
        print('closed by server, code', ws.close_code)
asyncio.run(client())
print('HTTP: the client must ask each time. SSE: server to client only. WebSocket: both ways, any time.')
srv.should_exit = True`;
const OUT_MESSAGES = String.raw`0.1s text   {"type":"order.status","sku":"ali-1","status":"paid"}
0.2s text   {"type":"order.status","sku":"ali-1","status":"packed"}
0.3s text   {"type":"order.status","sku":"ali-1","status":"shipped"}
0.3s binary 7 bytes
closed by server, code 1000
HTTP: the client must ask each time. SSE: server to client only. WebSocket: both ways, any time.`;
const PY_PROTOCOL = String.raw`# 3. A message protocol: JSON envelopes with a type and an id, validated, with errors sent as messages
import asyncio, json
from typing import Annotated, Literal, Union
import websockets
from fastapi import FastAPI, WebSocket
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

class Ask(BaseModel):
    type: Literal['ask']
    id: str
    question: str = Field(min_length=1)

class Rate(BaseModel):
    type: Literal['rate']
    id: str
    answer_id: str
    stars: int = Field(ge=1, le=5)

Incoming = TypeAdapter(Annotated[Union[Ask, Rate], Field(discriminator='type')])
app = FastAPI()

@app.websocket('/ws')
async def handler(ws: WebSocket):
    await ws.accept()
    async for raw in ws.iter_text():
        try:
            msg = Incoming.validate_json(raw)
        except ValidationError as e:
            err = e.errors()[0]
            await ws.send_json({'type': 'error', 'id': json.loads(raw).get('id'), 'error': f"{'.'.join(map(str, err['loc'])) or 'type'}: {err['msg']}"})
            continue                                                  # one bad message does not kill the connection
        if isinstance(msg, Ask):
            await ws.send_json({'type': 'answer', 'id': msg.id, 'text': 'Yes, the M200 is quiet.'})
        else:
            await ws.send_json({'type': 'ack', 'id': msg.id})

srv = serve(app, 8803)

async def client():
    async with websockets.connect('ws://127.0.0.1:8803/ws') as ws:
        for m in [{'type': 'ask', 'id': 'm1', 'question': 'Is M200 quiet?'},
                  {'type': 'rate', 'id': 'm2', 'answer_id': 'm1', 'stars': 9},
                  {'type': 'dance', 'id': 'm3'},
                  {'type': 'rate', 'id': 'm4', 'answer_id': 'm1', 'stars': 5}]:
            await ws.send(json.dumps(m))
            print(m['id'], '->', await ws.recv())
asyncio.run(client())
srv.should_exit = True`;
const OUT_PROTOCOL = String.raw`m1 -> {"type":"answer","id":"m1","text":"Yes, the M200 is quiet."}
m2 -> {"type":"error","id":"m2","error":"rate.stars: Input should be less than or equal to 5"}
m3 -> {"type":"error","id":"m3","error":"type: Input tag 'dance' found using 'type' does not match any of the expected tags: 'ask', 'rate'"}
m4 -> {"type":"ack","id":"m4"}`;
const PY_STOP = String.raw`# 4. Streaming tokens with a stop button: the client can cancel mid-answer, which SSE cannot do on the same connection
import asyncio, json, time
import websockets
from fastapi import FastAPI, WebSocket

app = FastAPI()
ANSWER = 'The M200 uses silent switches so clicks are very quiet and it is good for late night work'.split()
billed = {'tokens': 0}

async def stream_answer(ws, msg_id):
    sent = 0
    try:
        for word in ANSWER:
            await asyncio.sleep(0.05)                        # stand-in for the model producing a token
            billed['tokens'] += 1
            await ws.send_json({'type': 'token', 'id': msg_id, 'text': word})
            sent += 1
        await ws.send_json({'type': 'done', 'id': msg_id, 'tokens': sent})
    except asyncio.CancelledError:
        await ws.send_json({'type': 'stopped', 'id': msg_id, 'tokens': sent})   # stop the model too, save money
        raise

@app.websocket('/ws/chat')
async def chat(ws: WebSocket):
    await ws.accept()
    task = None
    async for msg in ws.iter_json():                          # keeps reading while the answer streams
        if msg['type'] == 'ask':
            task = asyncio.create_task(stream_answer(ws, msg['id']))
        elif msg['type'] == 'stop' and task:
            task.cancel()

srv = serve(app, 8804)

async def client():
    async with websockets.connect('ws://127.0.0.1:8804/ws/chat') as ws:
        t0 = time.perf_counter()
        await ws.send(json.dumps({'type': 'ask', 'id': 'a1', 'question': 'Tell me about M200'}))
        words = []
        while True:
            m = json.loads(await ws.recv())
            if m['type'] == 'token':
                words.append(m['text'])
                if len(words) == 6:
                    await ws.send(json.dumps({'type': 'stop', 'id': 'a1'}))         # user pressed Stop
            else:
                print(f'{m["type"]} after {time.perf_counter() - t0:.2f}s, tokens sent {m["tokens"]} of {len(ANSWER)}')
                break
        print('user saw:', ' '.join(words))
asyncio.run(client())
time.sleep(0.2)
print(f"tokens produced: {billed['tokens']} (not {len(ANSWER)})")
srv.should_exit = True`;
const OUT_STOP = String.raw`stopped after 0.30s, tokens sent 6 of 18
user saw: The M200 uses silent switches so
tokens produced: 6 (not 18)`;
const PY_ROOMS = String.raw`# 5. Rooms and broadcast: a connection manager tracks who is connected and sends to everyone in a room
import asyncio, json
from collections import defaultdict
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

class Rooms:
    def __init__(self):
        self.members = defaultdict(set)
    async def join(self, room, ws):
        self.members[room].add(ws)
    def leave(self, room, ws):
        self.members[room].discard(ws)
        if not self.members[room]:
            del self.members[room]
    async def broadcast(self, room, data):
        await asyncio.gather(*(ws.send_json(data) for ws in list(self.members[room])))

rooms, app = Rooms(), FastAPI()

@app.websocket('/ws/rooms/{room}')
async def room_ws(ws: WebSocket, room: str, name: str):
    await ws.accept()
    await rooms.join(room, ws)
    try:
        async for text in ws.iter_text():
            await rooms.broadcast(room, {'from': name, 'text': text})
    except WebSocketDisconnect:
        pass
    finally:
        rooms.leave(room, ws)                                    # always clean up, or you leak sockets

srv = serve(app, 8805)

async def member(room, name, say=None, delay=0.0):
    async with websockets.connect(f'ws://127.0.0.1:8805/ws/rooms/{room}?name={name}') as ws:
        await asyncio.sleep(0.2)                                 # let everyone join
        if say:
            await asyncio.sleep(delay)
            await ws.send(say)
        got = []
        try:
            while True:
                got.append(json.loads(await asyncio.wait_for(ws.recv(), 0.5)))
        except asyncio.TimeoutError:
            pass
        return name, room, [f"{g['from']}: {g['text']}" for g in got]

async def main():
    results = await asyncio.gather(
        member('order-42', 'ali', 'Where is my parcel?'),
        member('order-42', 'sara', 'Shipped today, arrives Friday', delay=0.1),
        member('order-77', 'bilal'))
    for name, room, got in results:
        print(f'{name:6} in {room}: {got}')
    await asyncio.sleep(0.3)
    print('rooms open after everyone left:', len(rooms.members))
asyncio.run(main())
srv.should_exit = True`;
const OUT_ROOMS = String.raw`ali    in order-42: ['ali: Where is my parcel?', 'sara: Shipped today, arrives Friday']
sara   in order-42: ['ali: Where is my parcel?', 'sara: Shipped today, arrives Friday']
bilal  in order-77: []
rooms open after everyone left: 0`;
const PY_CLOSING = String.raw`# 6. Closing: close codes tell the other side why, and a disconnect is an exception you must handle
import asyncio, json
import websockets
from websockets.exceptions import ConnectionClosed
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()
log = []

@app.websocket('/ws')
async def handler(ws: WebSocket, token: str):
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()                             # raises WebSocketDisconnect when the client leaves
            if token == 'expired':
                await ws.close(code=4001, reason='token expired, sign in again')     # 4000-4999: your own codes
                return
            if msg.get('type') == 'crash':
                raise RuntimeError('bug in the handler')
            if msg.get('type') == 'bye':
                await ws.close(code=1000, reason='done')
                return
            await ws.send_json({'ok': True})
    except WebSocketDisconnect as e:
        log.append(f'client left with code {e.code}')              # clean up rooms, cancel tasks here
    except Exception as e:
        log.append(f'error logged: {e}')
        await ws.close(code=1011, reason='internal error')          # tell the client; never send the traceback
    finally:
        log.append('cleanup ran')

srv = serve(app, 8806)

async def run(token, msg, close_first=False):
    async with websockets.connect(f'ws://127.0.0.1:8806/ws?token={token}') as ws:
        if close_first:
            await ws.close(code=1001, reason='tab closed')
            return 'client closed with 1001'
        await ws.send(json.dumps(msg))
        try:
            while True:
                await ws.recv()
        except ConnectionClosed as e:
            return f'closed {e.rcvd.code} {e.rcvd.reason!r}' if e.rcvd else 'dropped with no close frame (1006)'

async def main():
    print('normal end    ->', await run('ok', {'type': 'bye'}))
    print('expired token ->', await run('expired', {'type': 'ask'}))
    print('server bug    ->', await run('ok', {'type': 'crash'}))
    print('user leaves   ->', await run('ok', None, close_first=True))
    await asyncio.sleep(0.2)
asyncio.run(main())
print('server log:', log)
print('1000 normal | 1001 going away | 1008 policy | 1009 too big | 1011 server error | 4000-4999 yours')
srv.should_exit = True`;
const OUT_CLOSING = String.raw`normal end    -> closed 1000 'done'
expired token -> closed 4001 'token expired, sign in again'
server bug    -> closed 1011 'internal error'
user leaves   -> client closed with 1001
server log: ['cleanup ran', 'cleanup ran', 'error logged: bug in the handler', 'cleanup ran', 'client left with code 1001', 'cleanup ran']
1000 normal | 1001 going away | 1008 policy | 1009 too big | 1011 server error | 4000-4999 yours`;
const PY_HEARTBEATS = String.raw`# 7. Heartbeats: a dead connection looks open until a ping goes unanswered
import asyncio, base64, os, socket, time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()
noticed = {}

@app.websocket('/ws')
async def handler(ws: WebSocket):
    await ws.accept()
    t0 = time.perf_counter()
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect as e:
        noticed[ws.app.state.name] = (round(time.perf_counter() - t0, 1), e.code)

def silent_client(port):           # completes the handshake, then never reads or answers: a phone that lost signal
    s = socket.create_connection(('127.0.0.1', port))
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(f'GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
              f'Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode())
    s.recv(1024)
    return s

for name, port, ping in [('pings every 0.5s', 8807, 0.5), ('no pings', 8808, None)]:
    app.state.name = name
    srv = serve(app, port, ws_ping_interval=ping, ws_ping_timeout=0.5)
    s = silent_client(port)
    time.sleep(3)
    print(f'{name:17} -> server noticed the dead client:',
          f'after {noticed[name][0]}s (code {noticed[name][1]})' if name in noticed else 'not after 3s, still holding it')
    srv.should_exit = True
    time.sleep(0.3); s.close()
print('defaults: uvicorn pings every 20s, timeout 20s; websockets client the same')`;
const OUT_HEARTBEATS = String.raw`pings every 0.5s  -> server noticed the dead client: after 1.0s (code 1005)
no pings          -> server noticed the dead client: not after 3s, still holding it
defaults: uvicorn pings every 20s, timeout 20s; websockets client the same`;
const PY_AUTH = String.raw`# 8. Auth and Origin: browsers cannot set headers on new WebSocket(), so check Origin and use a short-lived ticket
import asyncio, secrets, time
import websockets
from websockets.exceptions import InvalidStatus
from fastapi import FastAPI, Header, WebSocket

app = FastAPI()
ALLOWED_ORIGINS = {'http://localhost:5173', 'https://shop.example.com'}
tickets = {}                                        # ticket -> (user, expires); Redis with a 30s expiry in production

@app.post('/ws-ticket')                             # called with the normal Authorization header
def make_ticket(authorization: str = Header()):
    user = {'Bearer jwt-ali': 'ali'}.get(authorization)
    t = secrets.token_urlsafe(16)
    tickets[t] = (user, time.time() + 30)
    return {'ticket': t}

@app.websocket('/ws')
async def handler(ws: WebSocket, ticket: str = ''):
    if ws.headers.get('origin') not in ALLOWED_ORIGINS:     # stops cross-site WebSocket hijacking with cookies
        await ws.close(code=1008)                            # closing before accept: the handshake gets 403
        return
    user, expires = tickets.pop(ticket, (None, 0))          # pop: a ticket works once
    if user is None or time.time() > expires:
        await ws.close(code=1008)
        return
    await ws.accept()
    await ws.send_json({'hello': user})

srv = serve(app, 8809)
import httpx
ticket = httpx.post('http://127.0.0.1:8809/ws-ticket', headers={'Authorization': 'Bearer jwt-ali'}).json()['ticket']

async def attempt(label, origin, t):
    try:
        async with websockets.connect(f'ws://127.0.0.1:8809/ws?ticket={t}', origin=origin) as ws:
            print(f'{label:22} ->', await ws.recv())
    except InvalidStatus as e:
        print(f'{label:22} -> handshake rejected, HTTP {e.response.status_code}')

async def main():
    await attempt('good origin + ticket', 'http://localhost:5173', ticket)
    await attempt('same ticket again', 'http://localhost:5173', ticket)
    await attempt('evil origin', 'https://evil.example', ticket)
    await attempt('no ticket', 'http://localhost:5173', '')
asyncio.run(main())
srv.should_exit = True`;
const OUT_AUTH = String.raw`good origin + ticket   -> {"hello":"ali"}
same ticket again      -> handshake rejected, HTTP 403
evil origin            -> handshake rejected, HTTP 403
no ticket              -> handshake rejected, HTTP 403`;
const PY_LIMITS = String.raw`# 9. Limits: cap message size and message rate per connection, so one client cannot flood the server or the LLM
import asyncio, json, time
import websockets
from websockets.exceptions import ConnectionClosed
from fastapi import FastAPI, WebSocket

app = FastAPI()

@app.websocket('/ws')
async def handler(ws: WebSocket):
    await ws.accept()
    stamps = []
    async for text in ws.iter_text():
        now = time.monotonic()
        stamps = [s for s in stamps if now - s < 1.0] + [now]           # messages in the last second
        if len(stamps) > 5:
            await ws.send_json({'type': 'error', 'error': 'slow down: 5 messages a second'})
            continue
        await ws.send_json({'type': 'ok', 'bytes': len(text)})

srv = serve(app, 8810, ws_max_size=64 * 1024)                           # uvicorn default is 16 MiB

async def main():
    async with websockets.connect('ws://127.0.0.1:8810/ws') as ws:
        replies = []
        for i in range(8):                                               # a script spamming questions
            await ws.send(json.dumps({'q': i}))
            replies.append(json.loads(await ws.recv())['type'])
        print('8 quick messages ->', replies)
        await asyncio.sleep(1.1)                                         # a second later the window is clear
        await ws.send('x' * 10_000)
        print('10 KB message    ->', json.loads(await ws.recv()))
        await ws.send('x' * 100_000)
        try:
            await ws.recv()
        except ConnectionClosed as e:
            print('100 KB message   -> connection closed, code', e.rcvd.code, '(message too big)')
asyncio.run(main())
srv.should_exit = True`;
const OUT_LIMITS = String.raw`8 quick messages -> ['ok', 'ok', 'ok', 'ok', 'ok', 'error', 'error', 'error']
10 KB message    -> {'type': 'ok', 'bytes': 10000}
100 KB message   -> connection closed, code 1009 (message too big)`;
const PY_SCALING = String.raw`# 10. Scaling out: two servers do not share connections, so broadcast through Redis pub/sub
import asyncio, json, subprocess, time
import redis.asyncio as aioredis
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

subprocess.run(['redis-server', '--port', '6390', '--save', '', '--daemonize', 'yes'], check=True, capture_output=True)
time.sleep(0.3)

def make_server(name, use_redis):
    app, local = FastAPI(), set()                                  # local: only this process's sockets
    @app.websocket('/ws')
    async def handler(ws: WebSocket):
        await ws.accept()
        local.add(ws)
        r = aioredis.Redis(port=6390)
        pubsub = r.pubsub()
        async def forward():                                       # every server listens and delivers to its own clients
            await pubsub.subscribe('room:order-42')
            async for m in pubsub.listen():
                if m['type'] == 'message':
                    await ws.send_text(m['data'].decode())
        fwd = asyncio.create_task(forward()) if use_redis else None
        try:
            async for text in ws.iter_text():
                data = json.dumps({'via': name, 'text': text})
                if use_redis:
                    await r.publish('room:order-42', data)        # reaches every server
                else:
                    for peer in list(local):                       # reaches only this server
                        await peer.send_text(data)
        except WebSocketDisconnect:
            pass
        finally:
            local.discard(ws)
            if fwd: fwd.cancel()
            await r.aclose()
    return app

async def demo(port_a, port_b):
    async with websockets.connect(f'ws://127.0.0.1:{port_a}/ws') as ali, websockets.connect(f'ws://127.0.0.1:{port_b}/ws') as sara:
        await asyncio.sleep(0.3)
        await ali.send('Where is my parcel?')
        out = {}
        for who, ws in (('ali on A', ali), ('sara on B', sara)):
            try:
                out[who] = json.loads(await asyncio.wait_for(ws.recv(), 0.5))['text']
            except asyncio.TimeoutError:
                out[who] = 'nothing'
        return out

for label, use_redis, pa, pb in [('local sets only', False, 8811, 8812), ('Redis pub/sub', True, 8813, 8814)]:
    a, b = serve(make_server('A', use_redis), pa), serve(make_server('B', use_redis), pb)
    print(f'{label:16} ->', asyncio.run(demo(pa, pb)))
    a.should_exit = b.should_exit = True
time.sleep(0.5)
subprocess.run(['redis-cli', '-p', '6390', 'shutdown', 'nosave'], capture_output=True)
print('also: reconnect with backoff, resume from the last message id, and drain connections before a deploy')`;
const OUT_SCALING = String.raw`local sets only  -> {'ali on A': 'Where is my parcel?', 'sara on B': 'nothing'}
Redis pub/sub    -> {'ali on A': 'Where is my parcel?', 'sara on B': 'Where is my parcel?'}
also: reconnect with backoff, resume from the last message id, and drain connections before a deploy`;
const WS_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Polling vs WebSocket: 2,000 sellers keep a dashboard open 8 hours. Polling every 5s vs one WebSocket each
polls = 2_000 * 8 * 3600 // 5
print(f'P1 polling: {polls:,} HTTP requests in an 8-hour day; WebSocket: 2,000 connections, messages only when something changes')

# P2. Memory: each open connection costs about 40 KB on the server. How much for 50,000 connections?
print(f'P2 {50_000 * 40 / 1024:.0f} MB just for connections')

# P3. Heartbeats: ping every 20s, timeout 20s. Worst case before a dead client is noticed?
print(f'P3 up to {20 + 20}s (just missed a ping, then the full timeout)')

# P4. Stop button: an answer would be 600 tokens at 0.002 rupees each; users stop after 150 on average, 10,000 answers a day
saved = (600 - 150) * 0.002 * 10_000
print(f'P4 cancelling the model saves {saved:.0f} rupees a day')

# P5. Reconnect backoff: base 1s, doubling, capped at 30s. Waits for the first 7 attempts
waits = [min(30, 2 ** k) for k in range(7)]
print('P5 waits', waits, 'total', sum(waits), 's (add jitter so 50,000 clients do not reconnect together)')`;
const WS_OUT_PRACTICE = String.raw`P1 polling: 11,520,000 HTTP requests in an 8-hour day; WebSocket: 2,000 connections, messages only when something changes
P2 1953 MB just for connections
P3 up to 40s (just missed a ping, then the full timeout)
P4 cancelling the model saves 9000 rupees a day
P5 waits [1, 2, 4, 8, 16, 30, 30] total 91 s (add jitter so 50,000 clients do not reconnect together)`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the upgrade handshake', PY_UPGRADE],
  ['pushing messages', PY_MESSAGES],
  ['a typed message protocol', PY_PROTOCOL],
  ['streaming with a Stop button', PY_STOP],
  ['rooms and broadcast', PY_ROOMS],
  ['close codes and disconnects', PY_CLOSING],
  ['heartbeats', PY_HEARTBEATS],
  ['Origin checks and tickets', PY_AUTH],
  ['size and rate limits', PY_LIMITS],
  ['scaling with Redis pub/sub', PY_SCALING],
  ['practice: solutions', WS_PY_PRACTICE],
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

const WS_QA = [
  card('1. What is a WebSocket and how does the connection start?', 'A WebSocket is a long-lived, two-way connection over one TCP socket. It starts as an HTTP GET with Upgrade: websocket and a random Sec-WebSocket-Key; the server answers 101 Switching Protocols with Sec-WebSocket-Accept, the SHA-1 of the key plus a fixed GUID from RFC 6455 (step 1). After that both sides send frames, not HTTP requests.'),
  card('2. WebSocket, SSE or polling: when do you use each?', 'Polling is simplest but wasteful and slow to notice changes. SSE is one-way, server to client, over plain HTTP, with automatic reconnect: good for streaming an LLM answer. WebSockets are two-way: good when the client also sends often, like chat, collaboration, live voice, or a Stop button on the same connection (steps 2 and 4). Many AI apps use SSE for answers and WebSockets only where they need both directions.'),
  card('3. How do you structure WebSocket messages?', 'WebSockets give you raw text or binary frames, so you design a protocol: JSON envelopes with a type and an id, validated with a discriminated union (step 3). Reply with the same id so the client can match answers to questions. Send errors as messages, like the bad rating and the unknown type, instead of closing the connection for one bad message.'),
  card('4. How do you let a user stop a streaming answer?', 'Run the generation as a task while the handler keeps reading messages; on a stop message, cancel the task, which also stops the model call so you stop paying (step 4). The answer stopped after 6 of 18 tokens and only 6 were produced. With SSE you would need a separate HTTP request to cancel and a way to find the right stream.'),
  card('5. How do rooms and broadcast work?', 'A connection manager maps each room to the set of open sockets; a message is sent to every socket in the room, and you remove sockets in a finally block when they disconnect (step 5). Ali and Sara saw each other’s messages in order-42, Bilal in order-77 saw nothing, and no rooms were left after everyone left.'),
  card('6. What are close codes and how do you handle disconnects?', 'A close frame carries a code and a reason: 1000 normal, 1001 going away, 1008 policy violation, 1009 message too big, 1011 server error, and 4000 to 4999 for your own, like 4001 token expired (step 6). A client leaving raises WebSocketDisconnect on the server; catch it to clean up. Catch your own bugs too, log them and close with 1011 instead of dropping the connection.'),
  card('7. Why do you need heartbeats?', 'A phone that loses signal sends no close frame, so the connection looks open forever and holds memory and room slots. Pings detect it: with pings every 0.5s the server noticed the dead client after 1.0s; without pings it still held it after 3s (step 7). Uvicorn and the websockets library ping every 20s with a 20s timeout by default. Browsers cannot send ping frames from JavaScript, so apps also send small ping messages to keep proxies from closing idle connections.'),
  card('8. How do you authenticate WebSockets from a browser?', 'The browser WebSocket API cannot set an Authorization header. Common answers: a cookie, a token sent as the first message, or a short-lived one-time ticket fetched with normal auth and passed in the URL (step 8). Always check the Origin header, because with cookies another site could open a WebSocket as your user: the evil origin got 403. A ticket used twice was rejected. Avoid long-lived tokens in URLs, since URLs end up in logs.'),
  card('9. How do you protect a WebSocket server from abuse?', 'Cap the message size: a 100 KB message closed the connection with 1009 under a 64 KB limit (step 9); Uvicorn’s default is 16 MiB. Rate limit messages per connection: after 5 a second the client got errors. Also cap connections per user, put a timeout on the first message, and give slow clients a bounded send queue so one slow phone cannot fill server memory.'),
  card('10. How do you scale WebSockets across servers?', 'Each server only knows its own sockets, so a broadcast on server A did not reach Sara on server B (step 10). Publish through a shared broker such as Redis pub/sub, where every server subscribes and delivers to its own clients; then both got the message. Also plan reconnects with backoff and jitter, resume from the last message id (Redis Streams or a database keep history), set load balancer idle timeouts, and drain connections before a deploy.'),
];

const WS_PRACTICE_CARDS = [
  card('P1. Polling cost', '2,000 sellers keep a dashboard open 8 hours and it polls every 5 seconds. How many HTTP requests is that? What changes with a WebSocket?'),
  card('P2. Memory', 'Each open WebSocket costs about 40 KB on the server. How much memory do 50,000 connections need just for the connections?'),
  card('P3. Dead clients', 'The server pings every 20 seconds with a 20-second timeout. In the worst case, how long until it notices a client that vanished?'),
  card('P4. Stop button', 'An answer would be 600 tokens at 0.002 rupees each. Users stop after 150 tokens on average, 10,000 answers a day. How much does cancelling the model save?'),
  card('P5. Reconnect backoff', 'Reconnects wait 1 second, doubling each time, capped at 30 seconds. List the first 7 waits and the total. Why add jitter?'),
  card('Say it out loud', 'In one minute: “Design live order chat between sellers and support for many servers: protocol, auth, heartbeats, limits and scaling.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '14-websockets',
  code,
  factsTitle: 'WebSockets',
  factsFoot: 'A WebSocket upgrades one HTTP request into a two-way connection. Design a typed message protocol, run streams as tasks so a Stop message can cancel the model, clean up rooms in finally, use close codes, ping to find dead clients, check Origin and use one-time tickets, cap message size and rate, and broadcast across servers through Redis pub/sub.',
  steps: [
  {
    label: 'Upgrade',
    title: 'The upgrade: a WebSocket starts as an HTTP GET and switches protocols with 101, then stays open',
    kind: 'Concept',
    body: [
      'HTTP is request and answer: the client asks, the server replies, done. A <strong>WebSocket</strong> keeps <strong>one TCP connection open</strong> and lets <strong>both sides send at any time</strong>. In AI apps it powers live chat, voice assistants, collaborative editors and agent dashboards. In Node you know it from Socket.IO or the ws package.',
      'It starts as a normal HTTP GET with <strong>Upgrade: websocket</strong> and a random <strong>Sec-WebSocket-Key</strong>. The server answered <strong>101 Switching Protocols</strong> and a <strong>Sec-WebSocket-Accept</strong> value; our check of SHA-1 of the key plus the fixed RFC 6455 GUID was <strong>True</strong>. This proves the server really speaks WebSocket.',
      'After that there are no more HTTP requests on that connection, only <strong>frames</strong>. The client sent two messages and got two echoes over the same socket. In FastAPI the endpoint is <strong>@app.websocket</strong>, and you must call <strong>accept()</strong> first.',
    ],
    example: { title: 'Handshake', steps: [
      'GET /ws with Upgrade: websocket',
      'Sec-WebSocket-Key: random 16 bytes',
      '101 Switching Protocols',
      'Frames both ways until someone closes',
    ] },
    note: { title: 'In practice', text: 'Use ws:// locally and wss:// (TLS) in production; proxies are less likely to break wss. Nginx needs proxy_http_version 1.1 and the Upgrade and Connection headers passed through, or the handshake fails.' },
    plain: [
      { term: 'WebSocket', means: 'A two-way connection that stays open.', everyday: 'A phone call instead of letters.', ai: 'Live chat with an agent.' },
      { term: '101', means: 'Switching Protocols.', everyday: '“Let us talk on the phone now.”', ai: 'The handshake succeeded.' },
      { term: 'frame', means: 'One unit of data on the socket.', everyday: 'One sentence in the call.', ai: 'A JSON message.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Handshake', value: '101 Switching' },
      { label: 'Accept check', value: 'True' },
      { label: 'Messages', value: 'same connection', hot: true },
      { label: 'websockets', value: '17.4' },
    ],
    view: () => row(
      table({ title: 'HTTP vs WebSocket', cols: ['HTTP', 'WebSocket'],
        rows: [['client asks each time', 'either side, any time'], ['one per request', 'one, kept open'], ['request, response', 'frames'], ['200, 404 ...', '101 once, then close codes']],
        lead: (i) => ['who speaks', 'connections', 'unit', 'status'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_UPGRADE, 'python', 'upgrade.py'), output(OUT_UPGRADE, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : i >= 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Messages',
    title: 'Messages, not requests: the server pushes updates when they happen, as text or binary frames',
    kind: 'Step',
    body: [
      'The client said once what it wanted, <strong>{"watch": "ali-1"}</strong>. Then the server <strong>pushed</strong> paid, packed and shipped at 0.1s, 0.2s and 0.3s without being asked again. With HTTP the client would have to poll.',
      'Frames are <strong>text</strong> (usually JSON) or <strong>binary</strong>. The 7-byte binary frame stands for images or audio chunks: voice assistants stream microphone audio up and speech down as binary frames on one connection.',
      'Either side can end it. Here the server closed with code <strong>1000</strong>, the normal close, and the client’s loop simply ended. Compared with <strong>SSE</strong> (server to client only) and <strong>polling</strong> (client asks each time), WebSockets are the only one that is two-way.',
    ],
    example: { title: 'Choosing', steps: [
      'Stream one LLM answer: SSE is enough',
      'Chat, collaboration, voice: WebSocket',
      'Rare updates: polling is fine',
      'Through strict proxies: SSE is easier',
    ] },
    note: { title: 'In practice', text: 'Many AI products stream answers with SSE because it is plain HTTP, works with normal auth and reconnects by itself, and use WebSockets only for features that truly need the client to talk back often.' },
    plain: [
      { term: 'push', means: 'The server sends without being asked.', everyday: 'A courier texting you.', ai: 'order.status updates.' },
      { term: 'binary frame', means: 'Raw bytes, not text.', everyday: 'A photo, not a message.', ai: 'Audio chunks for voice.' },
      { term: 'SSE', means: 'One-way server stream over HTTP.', everyday: 'A radio broadcast.', ai: 'Token streaming.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Updates', value: '0.1s, 0.2s, 0.3s' },
      { label: 'Asked', value: 'once', hot: true },
      { label: 'Binary frame', value: '7 bytes' },
      { label: 'Close', value: '1000 normal' },
    ],
    view: () => row(
      table({ title: 'polling, SSE or WebSocket', cols: ['direction', 'good for'],
        rows: [['client asks', 'rare updates'], ['server to client', 'LLM answers, feeds'], ['both ways', 'chat, voice, editors']],
        lead: (i) => ['polling', 'SSE', 'WebSocket'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_MESSAGES, 'python', 'messages.py'), output(OUT_MESSAGES, { title: 'Output', tone: (i) => (i <= 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Protocol',
    title: 'A message protocol: typed JSON envelopes with ids, validated, and errors sent back as messages',
    kind: 'Step',
    body: [
      'A WebSocket only moves bytes; <strong>you design the protocol</strong>. The usual shape is a JSON envelope with a <strong>type</strong> and an <strong>id</strong>. Pydantic’s <strong>discriminated union</strong> picks the model from type: Ask or Rate.',
      'Replies carry the <strong>same id</strong>, so the client can match an answer to its question even when several are in flight. HTTP gives you this pairing for free; over a WebSocket you must build it.',
      'Bad input becomes an <strong>error message</strong>, not a closed connection: 9 stars was rejected (at most 5), the unknown type “dance” was rejected, and the next valid message m4 still worked.',
    ],
    example: { title: 'Envelope', steps: [
      '{"type": "ask", "id": "m1", ...}',
      '{"type": "answer", "id": "m1", ...}',
      '{"type": "error", "id": "m2", "error": ...}',
      'Version it: add a v field when it changes',
    ] },
    note: { title: 'In practice', text: 'Write the message types down like an API spec (AsyncAPI is the OpenAPI of messaging) and share them with the frontend as TypeScript types, so the React code and the server agree.' },
    plain: [
      { term: 'envelope', means: 'A wrapper with type and id.', everyday: 'The label on a parcel.', ai: '{type, id, ...}.' },
      { term: 'discriminated union', means: 'Pick a model by a type field.', everyday: 'Sorting mail by the stamp.', ai: 'Field(discriminator=\'type\').' },
      { term: 'correlation id', means: 'Links a reply to its request.', everyday: 'An order number on the receipt.', ai: 'id: m1.' },
    ],
    lines: part(3),
    facts: [
      { label: 'm1 ask', value: 'answer' },
      { label: 'm2 stars 9', value: 'error' },
      { label: 'm3 dance', value: 'error' },
      { label: 'After errors', value: 'still open', hot: true },
    ],
    view: () => row(
      table({ title: 'messages and replies', cols: ['reply'],
        rows: [['answer'], ['error: stars at most 5'], ['error: unknown type'], ['ack']],
        lead: (i) => ['m1 ask', 'm2 rate 9', 'm3 dance', 'm4 rate 5'][i], rowTone: (i) => (i === 1 || i === 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_PROTOCOL, 'python', 'protocol.py'), output(OUT_PROTOCOL, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Stop button',
    title: 'Streaming tokens with a Stop button: run the answer as a task and cancel it when the user says stop',
    kind: 'Step',
    body: [
      'Run the answer as an <strong>asyncio task</strong> while the handler keeps <strong>reading messages</strong>. That is the two-way advantage: the Stop message arrives on the <strong>same connection</strong> while tokens are still flowing out.',
      'The user pressed Stop after 6 words. The server <strong>cancelled the task</strong> and replied “stopped” after 0.30s with <strong>6 of 18 tokens</strong>. The task catches CancelledError to send that message and then re-raises.',
      'Cancelling also stops the <strong>model call</strong>: only <strong>6 tokens were produced</strong>, not 18. With a real provider, closing the stream stops generation, so you stop paying for words nobody reads.',
    ],
    example: { title: 'Handler shape', steps: [
      'Loop: read the next message',
      'ask: start a streaming task',
      'stop: task.cancel()',
      'Task: send stopped, re-raise',
    ] },
    note: { title: 'In practice', text: 'Keep one task per id so a client can stop one answer while another runs, and cancel all tasks in finally when the socket closes; otherwise a closed tab keeps the model running.' },
    plain: [
      { term: 'task', means: 'Work running alongside the handler.', everyday: 'A cook working while you take orders.', ai: 'asyncio.create_task(stream()).' },
      { term: 'cancel', means: 'Stop a running task.', everyday: '“Stop cooking that dish.”', ai: 'task.cancel().' },
      { term: 'CancelledError', means: 'Raised inside the cancelled task.', everyday: 'The cook hearing “stop”.', ai: 'Send stopped, re-raise.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Stopped after', value: '0.30s' },
      { label: 'Tokens sent', value: '6 of 18' },
      { label: 'Tokens produced', value: '6', hot: true },
      { label: 'Connection', value: 'same one' },
    ],
    view: () => row(
      table({ title: 'one answer, stopped', cols: ['tokens'],
        rows: [['18'], ['6'], ['6']],
        lead: (i) => ['full answer', 'user saw', 'model produced'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_STOP, 'python', 'stop_button.py'), output(OUT_STOP, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Rooms',
    title: 'Rooms and broadcast: a connection manager maps rooms to open sockets and cleans up when they leave',
    kind: 'Step',
    body: [
      'A <strong>connection manager</strong> keeps a dict from room name to the set of open sockets. A message to a room goes to <strong>every socket in it</strong>, here with asyncio.gather so one slow client does not delay the others.',
      'Ali (seller) and Sara (support) joined <strong>order-42</strong> and both saw both messages in order. Bilal in <strong>order-77</strong> saw nothing. This is the core of live support chat, shared dashboards and multi-user agent sessions.',
      'Remove sockets in a <strong>finally</strong> block. After everyone left, <strong>0 rooms</strong> remained. Forget this and the dict grows forever, and sends fail on dead sockets.',
    ],
    example: { title: 'Connection manager', steps: [
      'join(room, ws) on connect',
      'broadcast(room, data)',
      'leave(room, ws) in finally',
      'Drop empty rooms',
    ] },
    note: { title: 'In practice', text: 'This dict lives in one process. With several workers or servers, each has its own; step 10 shows how Redis connects them. Socket.IO offers rooms built in, with a Redis adapter for the same reason.' },
    plain: [
      { term: 'room', means: 'A named group of connections.', everyday: 'A WhatsApp group.', ai: 'order-42.' },
      { term: 'broadcast', means: 'Send to everyone in a room.', everyday: 'A group message.', ai: 'rooms.broadcast(room, data).' },
      { term: 'leak', means: 'Keeping things you no longer need.', everyday: 'Never clearing the guest list.', ai: 'Dead sockets in the dict.' },
    ],
    lines: part(5),
    facts: [
      { label: 'order-42', value: 'ali, sara' },
      { label: 'order-77', value: 'saw nothing' },
      { label: 'Rooms after', value: '0', hot: true },
      { label: 'Cleanup', value: 'finally' },
    ],
    view: () => row(
      table({ title: 'who received what', cols: ['room', 'messages'],
        rows: [['order-42', '2'], ['order-42', '2'], ['order-77', '0']],
        lead: (i) => ['ali (seller)', 'sara (support)', 'bilal (seller)'][i], rowTone: (i) => (i === 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_ROOMS, 'python', 'rooms.py'), output(OUT_ROOMS, { title: 'Output', tone: (i) => (i <= 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Closing',
    title: 'Closing: close codes say why, and a disconnect is an exception the server must catch and clean up after',
    kind: 'Step',
    body: [
      'A close frame carries a <strong>code</strong> and a reason. <strong>1000</strong> is a normal end and <strong>1001</strong> “going away”, like a closed tab. Codes <strong>4000 to 4999</strong> are yours: 4001 told the app to sign in again instead of reconnecting forever.',
      'When the client leaves, <strong>receive_json raises WebSocketDisconnect</strong> with the client’s code: the server logged “client left with code 1001”. Catch it to leave rooms and cancel tasks. FastAPI’s iter_text and iter_json loops end quietly instead of raising.',
      'Catch your own bugs too: the handler logged the error and closed with <strong>1011</strong> and a short reason, never the traceback. <strong>cleanup ran</strong> in finally every time, whatever happened.',
    ],
    example: { title: 'Client reactions', steps: [
      '1000: done, do nothing',
      '1001 or a dropped network: reconnect',
      '4001: refresh the token, then reconnect',
      '1008: do not retry, fix the request',
    ] },
    note: { title: 'In practice', text: 'Code 1006 is never sent; it means the connection dropped with no close frame, as when Wi-Fi dies. Treat it like 1001 and reconnect with backoff.' },
    plain: [
      { term: 'close code', means: 'A number saying why it ended.', everyday: 'The reason on a cancelled ticket.', ai: '1000, 1011, 4001.' },
      { term: 'WebSocketDisconnect', means: 'Raised when the client leaves.', everyday: 'The caller hung up.', ai: 'except WebSocketDisconnect.' },
      { term: '1011', means: 'Server error.', everyday: '“Something went wrong on our side.”', ai: 'Bug caught and logged.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Normal', value: '1000' },
      { label: 'Expired token', value: '4001', hot: true },
      { label: 'Server bug', value: '1011' },
      { label: 'Tab closed', value: '1001' },
    ],
    view: () => row(
      table({ title: 'close codes', cols: ['meaning'],
        rows: [['normal'], ['going away'], ['policy violation'], ['message too big'], ['server error'], ['yours, e.g. token expired']],
        lead: (i) => ['1000', '1001', '1008', '1009', '1011', '4000 to 4999'][i], rowTone: (i) => (i === 5 ? 'hot' : '') }),
      col(codeBox(PY_CLOSING, 'python', 'closing.py'), output(OUT_CLOSING, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Heartbeats',
    title: 'Heartbeats: a client that vanished looks connected until a ping goes unanswered',
    kind: 'Step',
    body: [
      'A phone that loses signal sends <strong>no close frame</strong>. TCP can keep the dead connection “open” for a very long time, holding memory, a room slot and maybe a running model task.',
      'This step made a client that completes the handshake and then goes silent. With Uvicorn pinging every 0.5s and a 0.5s timeout, the server <strong>noticed after 1.0s</strong> and closed it. With <strong>no pings</strong>, it was <strong>still holding it after 3s</strong>, and would have kept it much longer.',
      'Uvicorn and the websockets client both default to a <strong>ping every 20s</strong> with a <strong>20s timeout</strong>. Browsers answer pings automatically, but JavaScript cannot send them, so apps also send small {"type": "ping"} messages to keep proxies from closing idle connections.',
    ],
    example: { title: 'Keep-alive settings', steps: [
      'Server: --ws-ping-interval 20',
      'Server: --ws-ping-timeout 20',
      'Proxy idle timeout above the ping interval',
      'App ping every 25s from the browser',
    ] },
    note: { title: 'In practice', text: 'Nginx closes a proxied connection after proxy_read_timeout (60s by default) with no data, and cloud load balancers have their own idle timeouts. Pings below those values keep quiet chats alive.' },
    plain: [
      { term: 'ping', means: 'A tiny “are you there?” frame.', everyday: '“Hello? Can you hear me?”', ai: 'Every 20s by default.' },
      { term: 'pong', means: 'The automatic reply.', everyday: '“Yes, still here.”', ai: 'Missing pong: close.' },
      { term: 'idle timeout', means: 'A proxy closes quiet connections.', everyday: 'The line cuts after silence.', ai: 'Nginx 60s by default.' },
    ],
    lines: part(7),
    facts: [
      { label: 'With pings', value: 'noticed after 1.0s', hot: true },
      { label: 'Without', value: 'held after 3s' },
      { label: 'Default ping', value: '20s' },
      { label: 'Default timeout', value: '20s' },
    ],
    view: () => row(
      table({ title: 'a client that vanished', cols: ['server noticed'],
        rows: [['after 1.0s'], ['not after 3s']],
        lead: (i) => ['ping every 0.5s, timeout 0.5s', 'no pings'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_HEARTBEATS, 'python', 'heartbeats.py'), output(OUT_HEARTBEATS, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Auth',
    title: 'Auth and Origin: check Origin on the handshake and use a short-lived, one-time ticket instead of headers',
    kind: 'Step',
    body: [
      'The browser’s <strong>new WebSocket(url)</strong> cannot set an Authorization header. The usual fixes: a cookie, the token as the <strong>first message</strong>, or a <strong>one-time ticket</strong>. Here the app calls POST /ws-ticket with its normal JWT and gets a ticket valid for 30 seconds.',
      'The ticket goes in the URL and works <strong>once</strong>: the first connection got {"hello":"ali"}, and the same ticket again was <strong>rejected with 403</strong>. Long-lived tokens in URLs are a risk because URLs are written to access logs.',
      '<strong>Always check Origin.</strong> Browsers send cookies with WebSocket handshakes, so a page on another site could open a socket as your user: <strong>cross-site WebSocket hijacking</strong>. The evil origin got <strong>403</strong>. Closing before accept() turns into an HTTP 403 on the handshake.',
    ],
    example: { title: 'Ticket flow', steps: [
      'POST /ws-ticket with the JWT',
      'new WebSocket(\'wss://.../ws?ticket=...\')',
      'Server: check Origin, pop the ticket',
      'Re-check permissions per room or action',
    ] },
    note: { title: 'In practice', text: 'A WebSocket can stay open for hours, longer than a token lives. Re-check permissions when joining a room, and close with your own code, like 4001, when the session expires so the app signs in again. The Authentication lesson covers JWTs.' },
    plain: [
      { term: 'Origin', means: 'The site that opened the socket.', everyday: 'The return address on a letter.', ai: 'http://localhost:5173.' },
      { term: 'ticket', means: 'A short-lived, one-time pass.', everyday: 'A cinema ticket torn at the door.', ai: 'Valid 30s, used once.' },
      { term: 'hijacking', means: 'Another site using your cookies.', everyday: 'A stranger using your door key.', ai: 'CSWSH.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Good origin + ticket', value: 'hello ali' },
      { label: 'Ticket reused', value: '403' },
      { label: 'Evil origin', value: '403', hot: true },
      { label: 'Ticket life', value: '30s' },
    ],
    view: () => row(
      table({ title: 'handshake attempts', cols: ['result'],
        rows: [['connected'], ['403'], ['403'], ['403']],
        lead: (i) => ['good origin + ticket', 'same ticket again', 'evil origin', 'no ticket'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_AUTH, 'python', 'ws_auth.py'), output(OUT_AUTH, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Limits',
    title: 'Limits: cap message size and message rate per connection, so one client cannot flood the server or the LLM',
    kind: 'Step',
    body: [
      'A WebSocket has no request limit by itself: a script can send thousands of messages a second, each one a paid LLM call. Count messages per connection in a <strong>sliding window</strong>: messages 6 to 8 got <strong>“slow down”</strong> errors.',
      '<strong>Cap message size.</strong> With ws_max_size at 64 KB, a 10 KB message was fine and a <strong>100 KB</strong> message closed the connection with <strong>1009</strong>. Uvicorn’s default is 16 MiB, which is a lot of prompt to send to a model.',
      'Also cap <strong>connections per user</strong>, require the first message within a few seconds, and give each client a <strong>bounded send queue</strong>: if a slow phone cannot keep up, drop it rather than buffer without limit.',
    ],
    example: { title: 'Per connection', steps: [
      'Max message size',
      'Max messages a second',
      'Max open connections per user',
      'Bounded outgoing queue',
    ] },
    note: { title: 'In practice', text: 'Rate limits that only count HTTP requests miss WebSocket traffic entirely. Charge each ask message against the same requests-and-tokens quota as your REST API.' },
    plain: [
      { term: 'sliding window', means: 'Count events in the last N seconds.', everyday: 'Five sweets per minute.', ai: '5 messages a second.' },
      { term: '1009', means: 'Message too big.', everyday: 'A parcel that will not fit.', ai: 'Over ws_max_size.' },
      { term: 'backpressure', means: 'Slowing a fast sender.', everyday: 'A full inbox.', ai: 'Bounded send queue.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Messages 6 to 8', value: 'slow down' },
      { label: '10 KB', value: 'ok' },
      { label: '100 KB', value: 'closed 1009', hot: true },
      { label: 'Uvicorn default', value: '16 MiB' },
    ],
    view: () => row(
      table({ title: 'one connection', cols: ['result'],
        rows: [['ok'], ['slow down'], ['ok'], ['closed 1009']],
        lead: (i) => ['messages 1 to 5', 'messages 6 to 8', '10 KB a second later', '100 KB'][i], rowTone: (i) => (i === 1 || i === 3 ? 'drop' : 'keep') }),
      col(codeBox(PY_LIMITS, 'python', 'ws_limits.py'), output(OUT_LIMITS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Scaling',
    title: 'Scaling out: each server knows only its own sockets, so broadcast through Redis pub/sub',
    kind: 'Step',
    body: [
      'With two servers behind a load balancer, Ali landed on server A and Sara on B. With <strong>local sets only</strong>, Ali’s message reached Ali and Sara got <strong>nothing</strong>: server A has no idea Sara exists.',
      'The fix is a shared <strong>broker</strong>. Every server <strong>subscribes</strong> to room:order-42 in <strong>Redis pub/sub</strong> and forwards what it hears to its own clients; a sender <strong>publishes</strong> instead of looping. Then both got “Where is my parcel?”. This ran on a real Redis server.',
      'More to plan: clients <strong>reconnect with backoff and jitter</strong>; pub/sub does not keep history, so <strong>resume from the last message id</strong> with Redis Streams or a database; and <strong>drain connections</strong> gradually before a deploy so users do not all reconnect at once.',
    ],
    example: { title: 'Multi-server setup', steps: [
      'Load balancer with long idle timeouts',
      'Redis pub/sub for broadcast',
      'Stream or DB for message history',
      'Reconnect + resume on the client',
    ] },
    note: { title: 'Interview tip', text: 'For “design live chat or a voice agent”: say why WebSocket and not SSE, describe the typed protocol with ids, the Stop that cancels the model, rooms cleaned up in finally, close codes, 20-second pings, Origin checks and one-time tickets, size and rate limits, and Redis pub/sub across servers with reconnect and resume. Back it with one number each.' },
    plain: [
      { term: 'pub/sub', means: 'Publish to a channel, subscribers get it.', everyday: 'A notice board every branch reads.', ai: 'Redis PUBLISH and SUBSCRIBE.' },
      { term: 'sticky session', means: 'A client keeps hitting one server.', everyday: 'Always the same cashier.', ai: 'Needed for some fallbacks.' },
      { term: 'resume', means: 'Continue from the last message seen.', everyday: 'Reading from your bookmark.', ai: 'last_id after reconnect.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Local sets', value: 'sara got nothing', hot: true },
      { label: 'Redis pub/sub', value: 'both got it' },
      { label: 'Redis', value: '7.0, real server' },
      { label: 'History', value: 'Streams or DB' },
    ],
    view: () => row(
      col(
        table({ title: 'ali on A sends, sara on B', cols: ['sara received'],
          rows: [['nothing'], ['Where is my parcel?']],
          lead: (i) => ['local sets only', 'Redis pub/sub'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
        callout('Pick WebSockets when the client talks back often. Type every message with an id, run answers as tasks a Stop can cancel, clean up in finally, use close codes, ping every 20 seconds, check Origin and use one-time tickets, cap size and rate, and broadcast through Redis across servers.', 'hot'),
      ),
      col(codeBox(PY_SCALING, 'python', 'scaling.py'), output(OUT_SCALING, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about WebSockets',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 7, 8 and 10 come up most: WebSocket versus SSE, heartbeats, browser auth and Origin checks, and scaling across servers. Be ready to sketch the message protocol of question 3 too.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a live AI chat you would ship: why WebSocket, the typed messages with ids, a Stop that cancels the model, rooms cleaned up on disconnect, pings and close codes, tickets and Origin checks, per-connection limits, and Redis pub/sub with reconnect and resume.' },
    view: () => row(col(...WS_QA.slice(0, 5)), col(...WS_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is polling cost; 2 is memory; 3 is heartbeats; 4 is the Stop button; 5 is reconnect backoff.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build live order chat with FastAPI WebSockets: a one-time ticket endpoint and Origin check, typed ask, answer, stop and error messages with ids, streamed answers that a Stop cancels, rooms per order cleaned up in finally, ping settings, message size and rate limits, and Redis pub/sub so two Uvicorn servers share rooms. Add a small React client that reconnects with backoff.' },
    lines: part(11),
    view: () => row(
      col(...WS_PRACTICE_CARDS),
      col(
        codeBox(WS_PY_PRACTICE, 'python', 'practice.py'),
        output(WS_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
