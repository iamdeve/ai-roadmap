// 14 · FastAPI: the Python web framework most AI backends use. Routes and
// parameters, Pydantic request bodies and 422 errors, response models, status
// codes and exception handlers, dependencies (API keys, database sessions with
// yield, overrides in tests), async def versus def and the thread pool,
// lifespan to load a model once, timeouts and rate limits around LLM calls,
// streaming tokens with StreamingResponse and Server-Sent Events, middleware,
// CORS and body size limits, routers, tests and Uvicorn workers.
//
// The code runs on FastAPI 0.168.1, Pydantic 2.14.4 and Uvicorn 0.57.0
// (Python 3.13). Most parts use TestClient; steps 5 and 10 start real Uvicorn
// servers on localhost. FakeLLM stands in for a model or an LLM SDK client.
// Defaults are from FastAPI's docs (December 2026). Every output below was
// printed by running the code. Snippets share a session.//
// Added in December 2026 after a gap check: a toolkit step (UploadFile and
// Form, Path validation, BackgroundTasks, an HTTPBearer dependency) and
// practice 6 to 8, run with FastAPI 0.168 and its TestClient.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_ROUTES = String.raw`# 1. A FastAPI app: decorate a function with a method and a path; type hints become parsing and validation
from typing import Annotated
from fastapi import FastAPI, Query
from fastapi.testclient import TestClient
import fastapi, pydantic

app = FastAPI(title='Shop AI API', version='1.0')

@app.get('/health')
def health():
    return {'status': 'ok'}                                # a dict becomes JSON

@app.get('/products/{sku}')                                # Express: app.get('/products/:sku', ...)
def get_product(sku: str, currency: str = 'PKR', limit: Annotated[int, Query(ge=1, le=50)] = 10):
    return {'sku': sku, 'currency': currency, 'limit': limit}

client = TestClient(app)                                   # calls the app in-process, no server needed
print('fastapi', fastapi.__version__, '| pydantic', pydantic.VERSION)
print(client.get('/health').json())
print(client.get('/products/ali-1?limit=5').json())
r = client.get('/products/ali-1?limit=500')
print(r.status_code, r.json()['detail'][0]['msg'])
r = client.get('/products/ali-1?limit=five')
print(r.status_code, r.json()['detail'][0]['msg'])
print('docs at /docs, schema at /openapi.json, paths:', list(client.get('/openapi.json').json()['paths']))`;
const OUT_ROUTES = String.raw`fastapi 0.168.1 | pydantic 2.14.4
{'status': 'ok'}
{'sku': 'ali-1', 'currency': 'PKR', 'limit': 5}
422 Input should be less than or equal to 50
422 Input should be a valid integer, unable to parse string as an integer
docs at /docs, schema at /openapi.json, paths: ['/health', '/products/{sku}']`;
const PY_BODIES = String.raw`# 2. Request bodies are Pydantic models: FastAPI parses JSON, validates it and returns 422 with details if wrong
from pydantic import BaseModel, Field, ConfigDict

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')              # unknown fields are an error, not ignored
    message: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(default=256, ge=1, le=1024)
    temperature: float = Field(default=0.7, ge=0, le=2)

@app.post('/chat')
def chat(req: ChatRequest):
    return {'echo': req.message, 'max_tokens': req.max_tokens, 'temperature': req.temperature}

print(client.post('/chat', json={'message': 'Is the M200 quiet?'}).json())
bad = client.post('/chat', json={'message': '', 'max_tokens': 5000, 'temprature': 0.2})
print('status', bad.status_code)
for e in bad.json()['detail']:
    print('  ', e['loc'], '->', e['msg'])
print('"5" as max_tokens:', client.post('/chat', json={'message': 'hi', 'max_tokens': '5'}).json()['max_tokens'])`;
const OUT_BODIES = String.raw`{'echo': 'Is the M200 quiet?', 'max_tokens': 256, 'temperature': 0.7}
status 422
   ['body', 'message'] -> String should have at least 1 character
   ['body', 'max_tokens'] -> Input should be less than or equal to 1024
   ['body', 'temprature'] -> Extra inputs are not permitted
"5" as max_tokens: 5`;
const PY_RESPONSES = String.raw`# 3. response_model controls what goes out; status codes and HTTPException control how errors look
from fastapi import HTTPException, status, Request
from fastapi.responses import JSONResponse
app = FastAPI(title='Shop AI API')                # fresh app: exception handlers are read when the app first starts
client = TestClient(app)

class ProductIn(BaseModel):
    sku: str
    title: str
    price: int = Field(gt=0)
    cost: int                                              # what the seller paid: never send this to shoppers

class ProductOut(BaseModel):
    sku: str
    title: str
    price: int

DB: dict[str, dict] = {}

@app.post('/products', response_model=ProductOut, status_code=status.HTTP_201_CREATED)
def create_product(p: ProductIn):
    if p.sku in DB:
        raise HTTPException(status_code=409, detail=f'{p.sku} already exists')
    DB[p.sku] = p.model_dump()
    return DB[p.sku]                                       # has cost, but response_model drops it

class OutOfStock(Exception):
    def __init__(self, sku): self.sku = sku

@app.exception_handler(OutOfStock)                         # one place to turn your own errors into responses
def out_of_stock(request: Request, exc: OutOfStock):
    return JSONResponse(status_code=409, content={'error': 'out_of_stock', 'sku': exc.sku})

@app.post('/orders/{sku}')
def order(sku: str):
    if sku not in DB:
        raise HTTPException(status_code=404, detail='product not found')
    raise OutOfStock(sku)

r = client.post('/products', json={'sku': 'ali-1', 'title': 'Wireless mouse M200', 'price': 2499, 'cost': 1500})
print(r.status_code, r.json())
r = client.post('/products', json={'sku': 'ali-1', 'title': 'again', 'price': 1, 'cost': 1})
print(r.status_code, r.json())
print(client.post('/orders/zzz').status_code, client.post('/orders/zzz').json())
print(client.post('/orders/ali-1').status_code, client.post('/orders/ali-1').json())`;
const OUT_RESPONSES = String.raw`201 {'sku': 'ali-1', 'title': 'Wireless mouse M200', 'price': 2499}
409 {'detail': 'ali-1 already exists'}
404 {'detail': 'product not found'}
409 {'error': 'out_of_stock', 'sku': 'ali-1'}`;
const PY_DEPS = String.raw`# 4. Dependencies: small functions FastAPI calls before your endpoint, for settings, auth and database sessions
from fastapi import Depends, Header
from functools import lru_cache

class Settings(BaseModel):
    api_keys: set[str] = {'key-ali', 'key-sara'}
    model_name: str = 'your-model-name'

@lru_cache                                                 # build settings once, reuse everywhere
def get_settings() -> Settings:
    return Settings()

def require_key(x_api_key: Annotated[str | None, Header()] = None,
                settings: Settings = Depends(get_settings)) -> str:
    if x_api_key not in settings.api_keys:
        raise HTTPException(status_code=401, detail='missing or wrong API key')
    return x_api_key.removeprefix('key-')                  # the seller this key belongs to

log = []
def get_db():                                              # a dependency with yield: setup, hand over, clean up
    log.append('open db'); db = {'conn': 'pool-1'}
    try:
        yield db
    finally:
        log.append('close db')

Seller = Annotated[str, Depends(require_key)]              # reusable type alias, like Express middleware
DB_ = Annotated[dict, Depends(get_db)]

@app.get('/me/products')
def my_products(seller: Seller, db: DB_):
    log.append(f'query as {seller}')
    return {'seller': seller, 'conn': db['conn']}

print('no key  :', client.get('/me/products').status_code, client.get('/me/products').json())
print('ali key :', client.get('/me/products', headers={'X-API-Key': 'key-ali'}).json())
print('order   :', log[-3:])
app.dependency_overrides[require_key] = lambda: 'test-seller'   # tests swap a dependency, no real keys
print('override:', client.get('/me/products').json())
app.dependency_overrides.clear()`;
const OUT_DEPS = String.raw`no key  : 401 {'detail': 'missing or wrong API key'}
ali key : {'seller': 'ali', 'conn': 'pool-1'}
order   : ['open db', 'query as ali', 'close db']
override: {'seller': 'test-seller', 'conn': 'pool-1'}`;
const PY_ASYNC = String.raw`# 5. async def vs def: one event loop serves every async endpoint, so a blocking call inside async def stalls them all
import asyncio, time, threading, httpx, uvicorn

api = FastAPI()

@api.get('/async-good')
async def async_good():
    await asyncio.sleep(0.5)                               # waiting on an LLM API with an async client
    return {'ok': True}

@api.get('/async-bad')
async def async_bad():
    time.sleep(0.5)                                        # a blocking call (requests, a sync SDK) in async def
    return {'ok': True}

@api.get('/sync')
def sync_endpoint():
    time.sleep(0.5)                                        # plain def: FastAPI runs it in a thread pool
    return {'ok': True}

server = uvicorn.Server(uvicorn.Config(api, port=8765, log_level='warning'))
threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.05)                 # a real server on localhost:8765

async def at_once(path, n=10):
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8765', timeout=30) as c:
        t = time.perf_counter()
        await asyncio.gather(*[c.get(path) for _ in range(n)])
        return time.perf_counter() - t

for path, n in [('/async-good', 10), ('/sync', 10), ('/async-bad', 10), ('/async-good', 100), ('/sync', 100)]:
    print(f'{n:3} requests at once to {path:12}: {asyncio.run(at_once(path, n)):.1f}s')
import anyio.to_thread
async def pool_size(): return anyio.to_thread.current_default_thread_limiter().total_tokens
print('thread pool size for def endpoints:', anyio.run(pool_size))`;
const OUT_ASYNC = String.raw` 10 requests at once to /async-good : 0.5s
 10 requests at once to /sync       : 0.5s
 10 requests at once to /async-bad  : 5.0s
100 requests at once to /async-good : 0.6s
100 requests at once to /sync       : 1.6s
thread pool size for def endpoints: 40`;
const PY_LIFESPAN = String.raw`# 6. Lifespan: load the model or client once when the server starts, share it, and close it on shutdown
from contextlib import asynccontextmanager

class FakeLLM:                                             # stands in for an SDK client or a loaded model
    loads = 0
    def __init__(self):
        FakeLLM.loads += 1; time.sleep(0.3)                # loading weights or opening a pool is slow
    async def complete(self, prompt: str, delay: float = 0.05) -> str:
        await asyncio.sleep(delay)
        return f'Answer to: {prompt}'
    async def aclose(self): print('  shutdown: client closed')

@asynccontextmanager
async def lifespan(app: FastAPI):
    print('  startup: loading model')
    app.state.llm = FakeLLM()                              # code before yield runs once, at startup
    yield
    await app.state.llm.aclose()                           # code after yield runs once, at shutdown

ai = FastAPI(lifespan=lifespan)

def get_llm(request: Request) -> FakeLLM:
    return request.app.state.llm

@ai.post('/ask')
async def ask(req: ChatRequest, llm: Annotated[FakeLLM, Depends(get_llm)]):
    return {'answer': await llm.complete(req.message)}

with TestClient(ai) as c:                                  # 'with' runs startup and shutdown
    t = time.perf_counter()
    for q in ['Is M200 quiet?', 'Does K30 have Bluetooth?', 'Charger watts?']:
        c.post('/ask', json={'message': q})
    print('3 requests:', f'{time.perf_counter() - t:.2f}s', '| model loads:', FakeLLM.loads)
    print(c.post('/ask', json={'message': 'Is M200 quiet?'}).json())`;
const OUT_LIFESPAN = String.raw`  startup: loading model
3 requests: 0.17s | model loads: 1
{'answer': 'Answer to: Is M200 quiet?'}
  shutdown: client closed`;
const PY_LLM = String.raw`# 7. Calling an LLM safely: a timeout so a slow provider cannot hang your API, and a rate limit per API key
from collections import defaultdict, deque

hits: dict[str, deque] = defaultdict(deque)
def rate_limit(seller: Seller, limit: int = 3, window: float = 1.0) -> str:
    now, q = time.monotonic(), hits[seller]
    while q and now - q[0] > window: q.popleft()           # sliding window: keep the last second only
    if len(q) >= limit:
        raise HTTPException(429, 'too many requests', headers={'Retry-After': '1'})
    q.append(now); return seller

class AskIn(BaseModel):
    message: str
    delay: float = 0.05                                    # lets the demo make the provider slow

@ai.post('/v1/ask')
async def ask_v1(body: AskIn, seller: Annotated[str, Depends(rate_limit)], llm: Annotated[FakeLLM, Depends(get_llm)]):
    try:
        text = await asyncio.wait_for(llm.complete(body.message, body.delay), timeout=1.0)
    except TimeoutError:
        raise HTTPException(504, 'the model took too long, try again')
    return {'seller': seller, 'answer': text}

with TestClient(ai) as c:
    key = {'X-API-Key': 'key-ali'}
    print('normal   :', c.post('/v1/ask', json={'message': 'hi'}, headers=key).json())
    t = time.perf_counter(); r = c.post('/v1/ask', json={'message': 'hi', 'delay': 3}, headers=key)
    print('slow     :', r.status_code, '|', r.json()['detail'], f'| after {time.perf_counter() - t:.1f}s, not 3s')
    hits.clear()
    codes = [c.post('/v1/ask', json={'message': 'hi'}, headers=key).status_code for _ in range(5)]
    print('5 fast   :', codes, '| Retry-After:', c.post('/v1/ask', json={'message': 'hi'}, headers=key).headers['retry-after'])
    r = c.post('/v1/ask', json={'message': 'hi'}, headers={'X-API-Key': 'key-sara'})
    print('sara     :', r.status_code, '(each key has its own limit)')`;
const OUT_LLM = String.raw`  startup: loading model
normal   : {'seller': 'ali', 'answer': 'Answer to: hi'}
slow     : 504 | the model took too long, try again | after 1.0s, not 3s
5 fast   : [200, 200, 200, 429, 429] | Retry-After: 1
sara     : 200 (each key has its own limit)
  shutdown: client closed`;
const PY_STREAM = String.raw`# 8. Streaming tokens: send each piece as it is ready, so the user sees text before the whole answer exists
from fastapi.responses import StreamingResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

async def fake_tokens(text):
    for word in text.split():
        await asyncio.sleep(0.05); yield word + ' '

@ai.get('/stream/plain')
async def stream_plain(q: str):
    return StreamingResponse(fake_tokens(f'The M200 is quiet: {q}'), media_type='text/plain')

@ai.get('/stream/sse', response_class=EventSourceResponse)   # built into recent FastAPI; older apps use sse-starlette
async def stream_sse(q: str):
    i = 0
    async for tok in fake_tokens('The M200 is quiet'):
        i += 1; yield ServerSentEvent(data={'token': tok}, event='token', id=str(i))
    yield ServerSentEvent(data={'done': True}, event='done')

with TestClient(ai) as c:
    t = time.perf_counter()
    with c.stream('GET', '/stream/plain', params={'q': 'yes'}) as r:
        first = None
        for chunk in r.iter_text():
            if first is None: first = time.perf_counter() - t
    print(f'plain text: first piece after {first:.2f}s, all after {time.perf_counter() - t:.2f}s')
    with c.stream('GET', '/stream/sse', params={'q': 'x'}) as r:
        print('content-type:', r.headers['content-type'])
        lines = [l for l in r.iter_lines() if l]
    print(*lines[:3], sep='\n'); print('...'); print(*lines[-2:], sep='\n')`;
const OUT_STREAM = String.raw`  startup: loading model
plain text: first piece after 0.06s, all after 0.27s
content-type: text/event-stream; charset=utf-8
event: token
data: {"token": "The "}
id: 1
...
event: done
data: {"done": true}
  shutdown: client closed`;
const PY_MIDDLEWARE = String.raw`# 9. Middleware wraps every request: timing and request ids, CORS for your React app, and a body size limit
import uuid
from fastapi.middleware.cors import CORSMiddleware

web = FastAPI(max_body_size=64 * 1024)                     # 64 KB: no huge prompts or uploads by accident
web.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'https://shop.example.com'],
                   allow_methods=['GET', 'POST'], allow_headers=['X-API-Key', 'Content-Type'])

@web.middleware('http')                                    # like app.use((req, res, next) => ...) in Express
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)                    # the route runs here
    response.headers['X-Request-ID'] = request.headers.get('X-Request-ID', uuid.uuid4().hex[:8])
    response.headers['X-Process-Time'] = f'{(time.perf_counter() - t) * 1000:.0f}ms'
    return response

@web.post('/chat')
async def web_chat(req: ChatRequest):
    await asyncio.sleep(0.02); return {'ok': True}

c = TestClient(web)
r = c.post('/chat', json={'message': 'hi'}, headers={'X-Request-ID': 'req-42'})
print('headers  :', r.headers['x-request-id'], r.headers['x-process-time'])
pre = {'Origin': 'http://localhost:5173', 'Access-Control-Request-Method': 'POST', 'Access-Control-Request-Headers': 'X-API-Key'}
r = c.options('/chat', headers=pre)
print('preflight from localhost:5173 :', r.status_code, r.headers.get('access-control-allow-origin'))
r = c.options('/chat', headers={**pre, 'Origin': 'https://evil.example'})
print('preflight from evil.example   :', r.status_code, r.text)
r = c.post('/chat', json={'message': 'x' * 100_000})
print('100 KB body:', r.status_code, r.text)`;
const OUT_MIDDLEWARE = String.raw`headers  : req-42 21ms
preflight from localhost:5173 : 200 http://localhost:5173
preflight from evil.example   : 400 Disallowed CORS origin
100 KB body: 413 Content Too Large`;
const PY_DEPLOY = String.raw`# 10. Structure, tests and deployment: routers per area, tests with TestClient, and Uvicorn workers in production
import os, subprocess, sys, tempfile, textwrap
from fastapi import APIRouter

products = APIRouter(prefix='/products', tags=['products'])   # like express.Router()
@products.get('/{sku}')
def read(sku: str): return {'sku': sku}
shop = FastAPI(); shop.include_router(products, prefix='/v1')

def test_read_product():                                   # pytest finds functions named test_*
    assert TestClient(shop).get('/v1/products/ali-1').json() == {'sku': 'ali-1'}
def test_unknown_route():
    assert TestClient(shop).get('/v1/nope').status_code == 404
for t in (test_read_product, test_unknown_route):
    t(); print('passed:', t.__name__)
print('OpenAPI tags:', [op['tags'] for op in TestClient(shop).get('/openapi.json').json()['paths']['/v1/products/{sku}'].values()])

src = textwrap.dedent('''
    import os
    from fastapi import FastAPI
    app = FastAPI()
    @app.get('/pid')
    def pid(): return {'pid': os.getpid()}
''')
d = tempfile.mkdtemp(); open(os.path.join(d, 'main.py'), 'w').write(src)
proc = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'main:app', '--port', '8766', '--workers', '2'],
                        cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for _ in range(100):                                       # wait until it answers
    try: httpx.get('http://127.0.0.1:8766/pid', timeout=0.2); break
    except httpx.HTTPError: time.sleep(0.1)
pids = {httpx.get('http://127.0.0.1:8766/pid').json()['pid'] for _ in range(20)}   # a new connection each time
print('uvicorn main:app --workers 2 -> different processes answered:', len(pids))
proc.terminate(); out = proc.communicate()[0]
print(*[l.split(':', 1)[1].strip() for l in out.splitlines() if 'Uvicorn running' in l or 'Started parent' in l][:2], sep='\n')`;
const OUT_DEPLOY = String.raw`passed: test_read_product
passed: test_unknown_route
OpenAPI tags: [['products']]
uvicorn main:app --workers 2 -> different processes answered: 2
Uvicorn running on http://127.0.0.1:8766 (Press CTRL+C to quit)
Started parent process [25239]`;
const FAPI_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Thread pool: def endpoints run in a pool of 40 threads. 100 requests arrive at once, each blocks 0.5s.
print(f'P1 batches {math.ceil(100 / 40)}, about {math.ceil(100 / 40) * 0.5:.1f}s for the last one')

# P2. The same blocking 0.5s call inside async def: 10 requests at once, one event loop, one worker
print(f'P2 about {10 * 0.5:.1f}s (one after another); with async I/O about 0.5s')

# P3. Sliding-window rate limit of 3 per second. Requests at t = 0.0, 0.2, 0.4, 0.6, 1.1, 1.3 seconds.
limit, window, kept, codes = 3, 1.0, [], []
for t in (0.0, 0.2, 0.4, 0.6, 1.1, 1.3):
    kept = [k for k in kept if t - k <= window]
    if len(kept) < limit: kept.append(t); codes.append(200)
    else: codes.append(429)
print('P3', codes)

# P4. Workers: 4 Uvicorn workers, each async endpoint waits 2s on an LLM, and the provider allows 50 calls at once.
# How many requests per second at most?
print(f'P4 at most {50 / 2:.0f} requests per second: the provider limit, not the workers, is the ceiling')

# P5. Status codes: pick one for each case
cases = {'body fails validation': 422, 'no API key': 401, 'key valid, wrong seller': 403,
         'sku not found': 404, 'too many requests': 429, 'LLM timed out': 504, 'created': 201}
print('P5', cases)

# P6. 40 PDF uploads a minute, 2 MB each, kept 30 days: storage needed
print("P6 %.1f GB" % (40 * 60 * 24 * 30 * 2 / 1000))

# P7. which status code? wrong file type, missing token, item id 0 when ids start at 1
print("P7", {"wrong file type": 415, "missing or bad token": 401, "id out of range": 422})

# P8. a background task takes 3 s; the request itself 0.2 s. What does the user wait?
print("P8 %.1f s (the task runs after the response is sent)" % 0.2)`;
const FAPI_OUT_PRACTICE = String.raw`P1 batches 3, about 1.5s for the last one
P2 about 5.0s (one after another); with async I/O about 0.5s
P3 [200, 200, 200, 429, 200, 200]
P4 at most 25 requests per second: the provider limit, not the workers, is the ceiling
P5 {'body fails validation': 422, 'no API key': 401, 'key valid, wrong seller': 403, 'sku not found': 404, 'too many requests': 429, 'LLM timed out': 504, 'created': 201}
P6 3456.0 GB
P7 {'wrong file type': 415, 'missing or bad token': 401, 'id out of range': 422}
P8 0.2 s (the task runs after the response is sent)`;

// ---------------------------------------------------------------- code panel
// toolkit additions, December 2026 (see the header)
const PY_UPLOAD = String.raw`from typing import Annotated
from fastapi import FastAPI, UploadFile, File, Form, Path, BackgroundTasks, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
app2 = FastAPI()
JOBS = []
bearer = HTTPBearer()
def user(cred: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]):
    if cred.credentials != 'demo-' + 'token':                  # a real app verifies a signed token (14 Authentication)
        raise HTTPException(status_code=401, detail='bad token')
    return 'ayesha'
def index_file(name: str, size: int):
    JOBS.append(f'indexed {name} ({size} bytes)')             # runs after the response is sent
@app2.post('/docs/{collection}')
async def upload(collection: Annotated[str, Path(pattern='^[a-z-]{3,20}$')],
                 file: UploadFile, tags: Annotated[str, Form()] = '',
                 bg: BackgroundTasks = None, who: str = Depends(user)):
    data = await file.read()
    if file.content_type not in ('text/plain', 'application/pdf'):
        raise HTTPException(status_code=415, detail='only text or PDF')
    bg.add_task(index_file, file.filename, len(data))
    return {'collection': collection, 'file': file.filename, 'bytes': len(data), 'tags': tags.split(','), 'by': who}
@app2.get('/items/{item_id}')
def item(item_id: Annotated[int, Path(ge=1, le=1000)]):
    return {'id': item_id}
c = TestClient(app2)
ok = {'Authorization': 'Bearer demo-' + 'token'}
r = c.post('/docs/hr-policies', headers=ok, files={'file': ('leave.txt', b'Annual leave is 24 days.', 'text/plain')}, data={'tags': 'hr,leave'})
print(r.status_code, r.json()); print(JOBS)
print(c.post('/docs/hr-policies', headers=ok, files={'file': ('x.exe', b'MZ', 'application/octet-stream')}).status_code)
print(c.post('/docs/HR!', headers=ok, files={'file': ('a.txt', b'a', 'text/plain')}).status_code)
print(c.post('/docs/hr-policies', files={'file': ('a.txt', b'a', 'text/plain')}).status_code,
      c.post('/docs/hr-policies', headers={'Authorization': 'Bearer wrong'}, files={'file': ('a.txt', b'a', 'text/plain')}).status_code)
print(c.get('/items/7').json(), c.get('/items/0').status_code, c.get('/items/abc').status_code)`;
const OUT_UPLOAD = String.raw`200 {'collection': 'hr-policies', 'file': 'leave.txt', 'bytes': 24, 'tags': ['hr', 'leave'], 'by': 'ayesha'}
['indexed leave.txt (24 bytes)']
415
422
401 401
{'id': 7} 422 422`;

const PARTS = [
  ['routes and parameters', PY_ROUTES],
  ['request bodies with Pydantic', PY_BODIES],
  ['response models and errors', PY_RESPONSES],
  ['dependencies', PY_DEPS],
  ['async def or def', PY_ASYNC],
  ['lifespan', PY_LIFESPAN],
  ['timeouts and rate limits', PY_LLM],
  ['streaming tokens', PY_STREAM],
  ['middleware, CORS and body limits', PY_MIDDLEWARE],
  ['routers, tests and workers', PY_DEPLOY],
  ['uploads, path rules, background tasks, a token check', PY_UPLOAD],
  ['practice: solutions', FAPI_PY_PRACTICE],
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

const FAPI_QA = [
  card('1. What is FastAPI, and why is it popular for AI backends?', 'A Python web framework built on Starlette (the web layer) and Pydantic (validation). You write normal functions with type hints, and FastAPI parses and validates inputs, converts outputs to JSON, and generates OpenAPI docs at /docs (step 1). It supports async, so one process can wait on many LLM calls at once, and Python is where the AI libraries are. For a MERN developer: it plays the role of Express, with validation and docs built in.'),
  card('2. How are path, query and body parameters declared?', 'By the function signature. A name in the path, like {sku}, is a path parameter; other simple arguments are query parameters; a Pydantic model argument is the JSON body (steps 1 and 2). Annotated[int, Query(ge=1, le=50)] adds limits. A wrong type or value returns 422 with a list of errors, each with a location like body.max_tokens and a message.'),
  card('3. What does Pydantic do in FastAPI?', 'It defines request and response shapes and checks them. Field(min_length=1, ge=1, le=1024) sets rules, extra=forbid rejects unknown fields such as a misspelt temprature, and lax mode turns the string 5 into the number 5 (step 2). FastAPI uses the same models to build the OpenAPI schema, so docs and validation never drift apart.'),
  card('4. What is response_model for?', 'It is the output contract. FastAPI validates and filters what you return through it, so internal fields never leak: we returned a row with cost and the client only saw sku, title and price (step 3). Use separate In and Out models, status_code=201 for creation, HTTPException for expected errors, and exception handlers to turn your own exceptions into consistent JSON.'),
  card('5. What is dependency injection in FastAPI?', 'Depends(f) tells FastAPI to call f before your endpoint and pass its result in. Dependencies can depend on others, so an API key check can use the settings (step 4). A dependency with yield sets up, hands over and cleans up after the response, which is how you manage database sessions: open db, query, close db. In tests, app.dependency_overrides swaps one out. It is like Express middleware, but per route and typed.'),
  card('6. When should an endpoint be async def and when plain def?', 'Use async def when everything it waits on is async (an async LLM client, httpx.AsyncClient, an async database driver). Use plain def for blocking libraries: FastAPI runs those in a thread pool of 40 threads (step 5). Never call blocking code inside async def: 10 requests to such an endpoint took 5.0s instead of 0.5s, because the one event loop was blocked. CPU-heavy work like model inference belongs in a worker process or job queue.'),
  card('7. How do you load a model or client once?', 'With a lifespan function: code before yield runs at startup, code after yield at shutdown (step 6). Put the loaded model or SDK client on app.state and read it through a dependency. Loading per request would repeat slow work and can run out of memory; here 4 requests shared 1 load. In tests, use TestClient as a context manager so startup and shutdown run.'),
  card('8. How do you make an endpoint that calls an LLM reliable?', 'Put a timeout around the call (asyncio.wait_for) and return 504 with a clear message instead of hanging; we returned after 1.0s for a 3s call (step 7). Limit requests per API key and return 429 with Retry-After. Add retries with backoff for 429 and 5xx from the provider, validate inputs with limits like max_tokens, cap the body size (413), and log tokens and latency per request.'),
  card('9. How do you stream LLM tokens to a browser?', 'Return a StreamingResponse from an async generator, or use Server-Sent Events: response_class=EventSourceResponse and yield ServerSentEvent items with event, data and id (step 8). The first piece arrived after 0.06s while the full answer took 0.27s, which is what makes chat feel fast. SSE works with the browser EventSource or a fetch reader; WebSockets are for two-way traffic.'),
  card('10. How do you structure, test and deploy a FastAPI app?', 'Split routes into APIRouters with prefixes and tags (like express.Router), add middleware for request ids and timing, and CORSMiddleware listing your frontend origins (steps 9 and 10). Test with TestClient and dependency overrides. Run with Uvicorn (or fastapi run) behind a reverse proxy; use --workers or several containers to use more CPU cores, since each worker is a separate process with its own memory and model copy.'),
  card('11. How do you accept file uploads in FastAPI?', 'Declare an UploadFile parameter, with extra fields as Form(); the client sends multipart form data and python-multipart parses it. Check content type and size and reject with 415 or 413; stream big files instead of reading them whole (step 11).'),
  card('12. BackgroundTasks or a job queue?', 'BackgroundTasks run in the same process after the response, fine for quick, losable work such as a log line or small index update. Anything slow, heavy or that must survive a restart goes to a queue like Celery or RQ with retries (step 11, 14 Background Jobs).'),
];

const FAPI_PRACTICE_CARDS = [
  card('P1. Thread pool', 'def endpoints run in a pool of 40 threads. 100 requests arrive at once and each blocks for 0.5s. About how long until the last one finishes?'),
  card('P2. Blocking in async', 'An async def endpoint calls time.sleep(0.5). 10 requests arrive at once on one worker. How long do they take, and how long with an async call?'),
  card('P3. Rate limit', 'A sliding-window limit allows 3 requests per second. Requests come at 0.0, 0.2, 0.4, 0.6, 1.1 and 1.3 seconds. Which get 200 and which 429?'),
  card('P4. Throughput', 'You run 4 Uvicorn workers. Each request waits 2 seconds on an LLM provider that allows 50 calls at once. What is the most requests per second you can serve?'),
  card('P5. Status codes', 'Pick a status code for: body fails validation, no API key, valid key but another seller’s data, sku not found, too many requests, LLM timed out, created.'),
  card('P6. Upload storage', '40 PDF uploads a minute, 2 MB each, kept for 30 days. How much storage do you need?'),
  card('P7. Status codes', 'Which status code for: a wrong file type, a missing or bad token, and an item id of 0 when ids start at 1?'),
  card('P8. Waiting time', 'A request takes 0.2 s and adds a background task that takes 3 s. How long does the user wait?'),
  card('Say it out loud', 'In one minute: “Design a FastAPI service that your React shop calls to answer product questions with an LLM.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '14-fastapi',
  code,
  factsTitle: 'FastAPI',
  factsFoot: 'FastAPI turns typed Python functions into a validated JSON API with OpenAPI docs. Declare path, query and body parameters, validate with Pydantic, shape output with response_model, raise HTTPException, share logic with dependencies, choose async def or def correctly, load models once in a lifespan, wrap LLM calls with timeouts and rate limits, stream tokens, add middleware, CORS and body limits, and run it with Uvicorn workers.',
  steps: [
  {
    label: 'Routes',
    title: 'A FastAPI app: decorate a function with a method and a path; type hints become parsing and validation',
    kind: 'Concept',
    body: [
      '<strong>FastAPI</strong> is a Python web framework built on <strong>Starlette</strong> (requests, routing, async) and <strong>Pydantic</strong> (validation). If you know Express, @app.get(\'/products/{sku}\') is app.get(\'/products/:sku\'), and returning a dict sends JSON.',
      'The function signature is the contract. <strong>sku</strong> in the path is a <strong>path parameter</strong>; currency and limit are <strong>query parameters</strong> with defaults. Annotated[int, Query(ge=1, le=50)] adds rules: limit=500 returned <strong>422</strong> “less than or equal to 50”, and limit=five returned 422 “a valid integer”.',
      'You get <strong>interactive docs at /docs</strong> and an <strong>OpenAPI schema at /openapi.json</strong> for free, built from the same type hints. <strong>TestClient</strong> calls the app in-process, so you can try routes without starting a server.',
    ],
    example: { title: 'Starting up', steps: [
      'pip install "fastapi[standard]"',
      'app = FastAPI()',
      '@app.get(\'/health\') def health(): ...',
      'fastapi dev main.py, then open /docs',
    ] },
    note: { title: 'In practice', text: 'Hand /openapi.json to your React team: tools like openapi-typescript generate typed client code from it, so the frontend and backend agree on every field.' },
    plain: [
      { term: 'path parameter', means: 'A value inside the URL path.', everyday: 'The house number in an address.', ai: '/products/{sku}.' },
      { term: 'query parameter', means: 'A value after the ? in the URL.', everyday: 'Extra notes on an order slip.', ai: '?limit=5.' },
      { term: '422', means: 'The input did not pass validation.', everyday: 'A form sent back with fields circled.', ai: 'Unprocessable Content.' },
    ],
    lines: part(1),
    facts: [
      { label: 'FastAPI', value: '0.168.1' },
      { label: 'Pydantic', value: '2.14.4' },
      { label: 'limit=500', value: '422', hot: true },
      { label: 'Docs', value: '/docs, /openapi.json' },
    ],
    view: () => row(
      table({ title: 'requests and results', cols: ['status', 'result'],
        rows: [['200', 'status ok'], ['200', 'limit 5'], ['422', 'more than 50'], ['422', 'not an integer']],
        lead: (i) => ['/health', '/products/ali-1?limit=5', '?limit=500', '?limit=five'][i], rowTone: (i) => (i >= 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_ROUTES, 'python', 'main.py'), output(OUT_ROUTES, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 || i === 4 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Bodies',
    title: 'Request bodies are Pydantic models: FastAPI parses the JSON, validates it, and returns 422 with details',
    kind: 'Step',
    body: [
      'A <strong>Pydantic model</strong> as an argument means “read this from the JSON body”. ChatRequest says message is 1 to 4,000 characters, <strong>max_tokens</strong> is 1 to 1,024 (default 256) and temperature is 0 to 2. A valid request filled in the defaults.',
      'A bad request got <strong>one 422 with every problem listed</strong>: the empty message, max_tokens 5000, and the misspelt <strong>temprature</strong>, rejected because the model says <strong>extra=forbid</strong>. Each error has a <strong>loc</strong> such as body, max_tokens, so the frontend can show it next to the right field.',
      'By default Pydantic is <strong>lax</strong>: the string "5" became the number 5. That is usually what you want for JSON from browsers. Use strict types where it is not.',
    ],
    example: { title: 'Designing an input model', steps: [
      'Name every field and its type',
      'Add limits: length, min, max',
      'Give safe defaults',
      'Forbid extra fields to catch typos',
    ] },
    note: { title: 'In practice', text: 'Limits on an LLM endpoint are cost control: a max_length on message and a max on max_tokens stop one request from costing hundreds of times more than the rest.' },
    plain: [
      { term: 'BaseModel', means: 'A class that describes and checks data.', everyday: 'A form with rules on each box.', ai: 'class ChatRequest(BaseModel).' },
      { term: 'Field', means: 'Rules and defaults for one field.', everyday: 'This box must be 1 to 1,024.', ai: 'Field(ge=1, le=1024).' },
      { term: 'extra=forbid', means: 'Unknown fields are an error.', everyday: 'No writing outside the boxes.', ai: 'ConfigDict(extra=\'forbid\').' },
    ],
    lines: part(2),
    facts: [
      { label: 'Defaults filled', value: '256 tokens, 0.7' },
      { label: 'Bad request', value: '422, 3 errors', hot: true },
      { label: 'Typo field', value: 'rejected' },
      { label: '"5"', value: 'became 5' },
    ],
    view: () => row(
      table({ title: 'one bad request, three errors', cols: ['error'],
        rows: [['at least 1 character'], ['at most 1024'], ['extra inputs not permitted']],
        lead: (i) => ['body.message', 'body.max_tokens', 'body.temprature'][i], rowTone: () => 'drop' }),
      col(codeBox(PY_BODIES, 'python', 'bodies.py'), output(OUT_BODIES, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i >= 2 && i <= 4 ? 'drop' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Responses',
    title: 'response_model controls what goes out; status codes and HTTPException control how errors look',
    kind: 'Step',
    body: [
      'Use <strong>separate input and output models</strong>. ProductIn has cost, what the seller paid; ProductOut does not. The route returned the full stored row, but <strong>response_model=ProductOut</strong> filtered it, so the client got only sku, title and price.',
      '<strong>status_code=201</strong> marks a creation. For expected errors raise <strong>HTTPException</strong>: a duplicate sku gave 409, an unknown one 404, each with a <strong>detail</strong> message.',
      'For your own error types, register an <strong>exception handler</strong> once: OutOfStock became a 409 with error out_of_stock. Register handlers and middleware <strong>before the first request</strong>, because the app builds its stack when it starts; this part uses a fresh app for that reason.',
    ],
    example: { title: 'A clean contract', steps: [
      'ProductIn: what clients send',
      'ProductOut: what clients see',
      '201 on create, 404 and 409 on known errors',
      'One handler per custom error',
    ] },
    note: { title: 'In practice', text: 'Never return database objects without a response model: one new column like api_key or cost would leak to every client. Keep error bodies consistent so the frontend can handle them in one place.' },
    plain: [
      { term: 'response_model', means: 'The shape the response must have.', everyday: 'The receipt shows the price, not your margin.', ai: 'response_model=ProductOut.' },
      { term: 'HTTPException', means: 'Stop and return an error status.', everyday: 'The cashier saying “not in stock”.', ai: 'raise HTTPException(404, ...).' },
      { term: 'exception handler', means: 'Turns an error into a response.', everyday: 'One help desk for every complaint.', ai: '@app.exception_handler.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Create', value: '201' },
      { label: 'cost field', value: 'filtered out', hot: true },
      { label: 'Duplicate sku', value: '409' },
      { label: 'Unknown sku', value: '404' },
    ],
    view: () => row(
      table({ title: 'what the client saw', cols: ['status', 'body'],
        rows: [['201', 'sku, title, price (no cost)'], ['409', 'already exists'], ['404', 'product not found'], ['409', 'out_of_stock']],
        lead: (i) => ['create ali-1', 'create again', 'order zzz', 'order ali-1'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_RESPONSES, 'python', 'responses.py'), output(OUT_RESPONSES, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Dependencies',
    title: 'Dependencies: small functions FastAPI calls before your route, for settings, API keys and database sessions',
    kind: 'Step',
    body: [
      '<strong>Depends(f)</strong> tells FastAPI to call f first and pass in the result. require_key reads the <strong>X-API-Key header</strong>, checks it against the settings (itself a dependency, cached with lru_cache), and returns the seller. No key gave <strong>401</strong>; key-ali gave seller ali.',
      'A dependency with <strong>yield</strong> runs setup, hands over a value, and runs cleanup after the response. The log shows the order: <strong>open db, query as ali, close db</strong>. This is how you give each request a database session and always close it.',
      'Save them as types: <strong>Seller = Annotated[str, Depends(require_key)]</strong>, then any route just asks for seller: Seller. In tests, <strong>app.dependency_overrides</strong> swaps the real check for a fake one, so you test the route without real keys.',
    ],
    example: { title: 'Express to FastAPI', steps: [
      'app.use(auth) becomes a Depends on the route',
      'req.user becomes a typed argument',
      'res.on(finish) cleanup becomes code after yield',
      'jest mocks become dependency_overrides',
    ] },
    note: { title: 'In practice', text: 'Put shared dependencies on the router (APIRouter(dependencies=[...])) so every route in it needs a key, and keep API keys in environment variables or a secrets manager, never in code.' },
    plain: [
      { term: 'Depends', means: 'Run this function first, pass its result.', everyday: 'Show your ticket before you enter.', ai: 'Depends(require_key).' },
      { term: 'yield dependency', means: 'Setup, hand over, then clean up.', everyday: 'Borrow a book, return it after.', ai: 'def get_db(): ... yield db.' },
      { term: 'dependency_overrides', means: 'Swap a dependency in tests.', everyday: 'A stunt double for one scene.', ai: 'app.dependency_overrides[f] = fake.' },
    ],
    lines: part(4),
    facts: [
      { label: 'No key', value: '401' },
      { label: 'key-ali', value: 'seller ali' },
      { label: 'Order', value: 'open, query, close', hot: true },
      { label: 'Override', value: 'test-seller' },
    ],
    view: () => row(
      table({ title: 'GET /me/products', cols: ['result'],
        rows: [['401 missing or wrong API key'], ['seller ali, conn pool-1'], ['open db, query, close db'], ['seller test-seller']],
        lead: (i) => ['no header', 'X-API-Key: key-ali', 'yield order', 'override in tests'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DEPS, 'python', 'dependencies.py'), output(OUT_DEPS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Async',
    title: 'async def or def: one event loop serves every async route, so a blocking call inside async def stalls them all',
    kind: 'Step',
    body: [
      'This step runs a <strong>real Uvicorn server</strong> and sends 10 requests at once to three routes, each waiting 0.5s. <strong>async def with await asyncio.sleep</strong> finished all 10 in <strong>0.5s</strong>: while one waits, the event loop serves the others, like Node.',
      '<strong>Plain def with time.sleep</strong> also took <strong>0.5s</strong>, because FastAPI runs def routes in a <strong>thread pool of 40 threads</strong>. With 100 requests it took <strong>1.6s</strong>: 100 / 40 is three rounds of 0.5s.',
      'The mistake is <strong>blocking code inside async def</strong>, such as requests.get or a sync SDK call: 10 requests took <strong>5.0s</strong>, one after another, and every other route on that worker froze too.',
    ],
    example: { title: 'The rule', steps: [
      'Async client available: async def + await',
      'Only a blocking library: plain def',
      'Need blocking code in async def: run_in_threadpool',
      'Heavy CPU work: a worker process or job queue',
    ] },
    note: { title: 'In practice', text: 'Most LLM SDKs ship an async client (AsyncOpenAI and similar); use it in async def routes. Running a model on the CPU or GPU inside the route blocks just like time.sleep, so serve models from a separate process.' },
    plain: [
      { term: 'event loop', means: 'Runs many waiting tasks on one thread.', everyday: 'One waiter serving many tables.', ai: 'asyncio, like Node.' },
      { term: 'blocking call', means: 'Holds the thread while it waits.', everyday: 'The waiter standing at one table.', ai: 'time.sleep, requests.get.' },
      { term: 'thread pool', means: 'Spare threads for blocking work.', everyday: 'Extra staff for slow orders.', ai: '40 threads for def routes.' },
    ],
    lines: part(5),
    facts: [
      { label: 'async + await, 10', value: '0.5s' },
      { label: 'def, 10', value: '0.5s' },
      { label: 'blocking in async, 10', value: '5.0s', hot: true },
      { label: 'Thread pool', value: '40' },
    ],
    view: () => row(
      table({ title: 'requests at once, each waits 0.5s', cols: ['10 requests', '100 requests'],
        rows: [['0.5s', '0.6s'], ['0.5s', '1.6s'], ['5.0s', 'not run']],
        lead: (i) => ['async def + await', 'def + time.sleep', 'async def + time.sleep'][i], rowTone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_ASYNC, 'python', 'async_vs_sync.py'), output(OUT_ASYNC, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'keep' : i === 2 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Lifespan',
    title: 'Lifespan: load the model or client once when the server starts, share it, and close it on shutdown',
    kind: 'Step',
    body: [
      'Loading a model or opening a connection pool is slow. Do it in a <strong>lifespan</strong> function: code <strong>before yield</strong> runs once at startup, code <strong>after yield</strong> once at shutdown. Pass it as FastAPI(lifespan=lifespan).',
      'Store the shared object on <strong>app.state</strong> and read it in a dependency, get_llm. Four requests shared <strong>one load</strong>; the first three took 0.17s together, with no load time per request.',
      'In tests, use <strong>with TestClient(app) as c</strong>: the with block runs startup and shutdown, and the log printed both. The old @app.on_event(\'startup\') still exists but is deprecated in favour of lifespan.',
    ],
    example: { title: 'What goes in lifespan', steps: [
      'Load a model or tokenizer',
      'Create the LLM SDK client',
      'Open database and Redis pools',
      'Close them all after yield',
    ] },
    note: { title: 'In practice', text: 'Each Uvicorn worker is a separate process, so each runs lifespan and holds its own copy of the model. Four workers with a 3 GB model need about 12 GB of memory, which is why big models live in a separate serving process.' },
    plain: [
      { term: 'lifespan', means: 'Startup and shutdown code for the app.', everyday: 'Opening and closing the shop each day.', ai: 'FastAPI(lifespan=...).' },
      { term: 'app.state', means: 'A place for shared objects.', everyday: 'The shop’s shared toolbox.', ai: 'app.state.llm.' },
      { term: 'startup cost', means: 'Time spent before the first request.', everyday: 'Warming up the oven once.', ai: 'Loading weights.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Model loads', value: '1', hot: true },
      { label: 'Requests', value: '4' },
      { label: '3 requests', value: '0.17s' },
      { label: 'Shutdown', value: 'client closed' },
    ],
    view: () => row(
      table({ title: 'one server run', cols: ['happens'],
        rows: [['load model once'], ['reuse app.state.llm'], ['close the client']],
        lead: (i) => ['startup', 'every request', 'shutdown'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_LIFESPAN, 'python', 'lifespan.py'), output(OUT_LIFESPAN, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 || i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'LLM calls',
    title: 'Calling an LLM safely: a timeout so a slow provider cannot hang your API, and a rate limit per key',
    kind: 'Step',
    body: [
      'An LLM provider can be slow or stuck. Wrap the call in <strong>asyncio.wait_for(..., timeout=1.0)</strong> and turn a TimeoutError into <strong>504</strong> with a clear message. A 3-second call returned 504 after <strong>1.0s</strong> instead of holding the connection.',
      'A <strong>rate limit</strong> protects your bill and your provider quota. The sliding-window dependency allows 3 requests per second per key: five fast requests gave <strong>200, 200, 200, 429, 429</strong>, with a <strong>Retry-After: 1</strong> header. Sara’s key still got 200, because each key has its own window.',
      'This in-memory limiter works for one process only. With several workers or servers, keep the counters in <strong>Redis</strong>, or use a library or your API gateway. Add <strong>retries with backoff</strong> for 429 and 5xx errors from the provider.',
    ],
    example: { title: 'Around every LLM call', steps: [
      'Check the key and the rate limit',
      'Call with a timeout',
      'Retry 429 and 5xx with backoff',
      'Log tokens, cost and latency',
    ] },
    note: { title: 'In practice', text: 'Set your timeout below the timeout of whatever sits in front of you (proxy, load balancer, frontend fetch), so your API answers with a clear 504 instead of the proxy cutting the connection.' },
    plain: [
      { term: 'timeout', means: 'Give up after a set time.', everyday: 'Hang up after a minute on hold.', ai: 'asyncio.wait_for.' },
      { term: '429', means: 'Too many requests, slow down.', everyday: 'Please take a number and wait.', ai: 'With Retry-After.' },
      { term: '504', means: 'An upstream service took too long.', everyday: 'The supplier never called back.', ai: 'Gateway Timeout.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Slow call', value: '504 after 1.0s', hot: true },
      { label: 'Limit', value: '3 per second per key' },
      { label: '5 fast requests', value: '3 ok, 2 × 429' },
      { label: 'Other key', value: '200' },
    ],
    view: () => row(
      table({ title: 'POST /v1/ask', cols: ['status'],
        rows: [['200'], ['504 after 1.0s'], ['200 200 200 429 429'], ['200']],
        lead: (i) => ['normal', '3s provider delay', '5 quick, key-ali', 'key-sara'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LLM, 'python', 'llm_calls.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming tokens: send each piece as it is ready, so the user sees text before the whole answer exists',
    kind: 'Step',
    body: [
      'An LLM answer can take many seconds. <strong>StreamingResponse</strong> takes an async generator and sends each piece as it is yielded. The <strong>first piece arrived after 0.06s</strong>; the full answer took 0.27s. Users judge speed by the first words.',
      '<strong>Server-Sent Events</strong> (SSE) give the stream structure. With <strong>response_class=EventSourceResponse</strong>, each yielded <strong>ServerSentEvent</strong> becomes lines of event:, data: (JSON) and id:, sent as <strong>text/event-stream</strong>. A final done event tells the client to stop.',
      'This is built into recent FastAPI; older apps use the sse-starlette package. The browser reads it with <strong>EventSource</strong> or a fetch reader. The Streaming Responses lesson later goes deeper: disconnects, keep-alive pings, proxies and cancellation.',
    ],
    example: { title: 'A chat stream', steps: [
      'Client POSTs the question',
      'Server yields token events',
      'Client appends each token to the screen',
      'A done event closes it',
    ] },
    note: { title: 'In practice', text: 'Turn off response buffering in proxies like nginx for stream routes, or the user still waits for the whole answer. Count tokens as they stream, so you can log the cost even if the user leaves early.' },
    plain: [
      { term: 'StreamingResponse', means: 'Send the body piece by piece.', everyday: 'Serving dishes as they are cooked.', ai: 'From an async generator.' },
      { term: 'SSE', means: 'A simple one-way event stream over HTTP.', everyday: 'A live score ticker.', ai: 'text/event-stream.' },
      { term: 'first token time', means: 'Wait until the first word shows.', everyday: 'How long until the starter arrives.', ai: '0.06s here.' },
    ],
    lines: part(8),
    facts: [
      { label: 'First piece', value: '0.06s', hot: true },
      { label: 'Whole answer', value: '0.27s' },
      { label: 'SSE type', value: 'text/event-stream' },
      { label: 'Event fields', value: 'event, data, id' },
    ],
    view: () => row(
      table({ title: 'two ways to stream', cols: ['sends', 'client'],
        rows: [['raw text pieces', 'fetch reader'], ['event, data (JSON), id', 'EventSource or fetch']],
        lead: (i) => ['StreamingResponse', 'EventSourceResponse'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i >= 3 && i <= 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Middleware',
    title: 'Middleware wraps every request: timing and request ids, CORS for your React app, and a body size limit',
    kind: 'Step',
    body: [
      '<strong>@app.middleware(\'http\')</strong> is like app.use in Express: it runs before and after every route via <strong>call_next</strong>. Ours added <strong>X-Request-ID</strong> (kept from the client as req-42) and <strong>X-Process-Time</strong> (21ms), which you put in logs to trace one request.',
      'Your React app on localhost:5173 is a different origin, so the browser sends a <strong>CORS preflight</strong> first. <strong>CORSMiddleware</strong> with allow_origins approved it (200, allow-origin localhost:5173) and refused evil.example with 400 Disallowed CORS origin.',
      'FastAPI(<strong>max_body_size</strong>=64 * 1024) caps request bodies: a 100 KB body got <strong>413 Content Too Large</strong> before any route ran. You can also set it per router or route. Without it, FastAPI sets no limit.',
    ],
    example: { title: 'A sensible stack', steps: [
      'CORS: list exact origins',
      'Request id and timing',
      'Body size limit',
      'Auth in dependencies, not middleware',
    ] },
    note: { title: 'In practice', text: 'Never use allow_origins=[\'*\'] with credentials. CORS only protects browsers, so it is not authentication: server-to-server callers ignore it, and you still need API keys or tokens.' },
    plain: [
      { term: 'middleware', means: 'Code that wraps every request.', everyday: 'The security desk at the entrance.', ai: 'call_next(request).' },
      { term: 'CORS', means: 'Browser rule on cross-origin calls.', everyday: 'A guest list at the door.', ai: 'CORSMiddleware.' },
      { term: '413', means: 'The request body is too big.', everyday: 'The parcel will not fit the slot.', ai: 'max_body_size.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Request id', value: 'req-42 kept' },
      { label: 'localhost:5173', value: 'allowed' },
      { label: 'evil.example', value: '400', hot: true },
      { label: '100 KB body', value: '413' },
    ],
    view: () => row(
      table({ title: 'what the middleware did', cols: ['result'],
        rows: [['X-Request-ID, X-Process-Time added'], ['200, allowed'], ['400, Disallowed CORS origin'], ['413 Content Too Large']],
        lead: (i) => ['POST /chat', 'preflight, localhost:5173', 'preflight, evil.example', '100 KB body'][i], rowTone: (i) => (i === 1 ? 'keep' : i >= 2 ? 'drop' : '') }),
      col(codeBox(PY_MIDDLEWARE, 'python', 'middleware.py'), output(OUT_MIDDLEWARE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 || i === 3 ? 'drop' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Deploy',
    title: 'Structure, tests and deployment: routers per area, TestClient tests, and Uvicorn workers in production',
    kind: 'Step',
    body: [
      'Split a growing app into <strong>APIRouter</strong>s, like express.Router: products got prefix /products and tag products, and include_router added /v1 in front. Tags group routes in /docs.',
      'Tests are plain functions named test_* that pytest finds; inside, <strong>TestClient</strong> calls the app. Both passed here. Add <strong>dependency_overrides</strong> for auth and a fake LLM, so tests are fast and free.',
      'In production run <strong>Uvicorn</strong> (fastapi run uses it). <strong>--workers 2</strong> started two processes, and 20 requests were answered by <strong>2 different processes</strong>. Use about one worker per CPU core, or one per container in Kubernetes, behind a reverse proxy or load balancer that handles HTTPS.',
    ],
    example: { title: 'Shipping it', steps: [
      'Routers per area, one main.py',
      'pytest with TestClient and overrides',
      'Docker image running uvicorn or fastapi run',
      'Proxy for HTTPS, workers or replicas for cores',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: typed routes with Pydantic models and 422 errors, response models that hide internal fields, dependencies for keys and database sessions, async def only with async clients (blocking code in async def froze the server: 5.0s instead of 0.5s), a lifespan that loads the client once, timeouts, rate limits and retries around LLM calls, streaming with SSE, CORS and body limits, routers and tests, and Uvicorn workers. Then compare with Express: same ideas, but validation and docs come built in.' },
    plain: [
      { term: 'APIRouter', means: 'A group of routes with a prefix.', everyday: 'One department of a shop.', ai: 'include_router(products).' },
      { term: 'Uvicorn', means: 'The ASGI server that runs the app.', everyday: 'The building the shop runs in.', ai: 'uvicorn main:app.' },
      { term: 'worker', means: 'A separate server process.', everyday: 'A second checkout counter.', ai: '--workers 2.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Tests', value: '2 passed' },
      { label: 'Route', value: '/v1/products/{sku}' },
      { label: 'Workers', value: '2 processes answered', hot: true },
      { label: 'Server', value: 'Uvicorn 0.57.0' },
    ],
    view: () => row(
      col(
        table({ title: 'from laptop to production', cols: ['run with'],
          rows: [['fastapi dev main.py (reload)'], ['TestClient, dependency_overrides'], ['uvicorn or fastapi run, --workers'], ['proxy for HTTPS, replicas']], lead: (i) => ['develop', 'test', 'one server', 'scale'][i] }),
        callout('Type every input, hide internals with response models, use dependencies for keys and sessions, keep blocking code out of async def, load clients once in lifespan, put timeouts and rate limits around LLM calls, stream with SSE, list CORS origins, cap body size, test with overrides, and run Uvicorn workers.', 'hot'),
      ),
      col(codeBox(PY_DEPLOY, 'python', 'deploy.py'), output(OUT_DEPLOY, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Uploads & checks',
    title: 'File uploads, path rules, background tasks and a token check',
    kind: 'Toolkit',
    body: [
      'Upload endpoints take files as <code>UploadFile</code> and extra fields with <code>Form()</code>, sent as multipart form data (they need the python-multipart package). The endpoint read leave.txt (24 bytes) with the tags hr and leave, checked the content type, and refused an .exe with <strong>415</strong> Unsupported Media Type.',
      '<code>Path(pattern=…)</code> and <code>Path(ge=1, le=1000)</code> validate path parameters the same way Field validates bodies: “HR!” as a collection name, item 0 and item “abc” all returned <strong>422</strong> before any of your code ran.',
      '<code>BackgroundTasks</code> runs small work after the response is sent, here indexing the file, so the user does not wait. Heavy or retryable work belongs in a queue (14 Background Jobs). <code>HTTPBearer</code> as a dependency reads the Authorization header; a missing or wrong token returned <strong>401</strong> (14 Authentication verifies real signed tokens).',
    ],
    example: { title: 'An upload endpoint for a RAG app', steps: [
      'Check the token with a dependency.',
      'Validate the collection name with Path(pattern=…).',
      'Check type and size, reject with 415 or 413.',
      'Save the file, queue the indexing, return 200 or 202.',
    ] },
    note: { title: 'Watch out', text: 'await file.read() loads the whole file into memory. For large files, stream it to disk or object storage in chunks, and set a size limit at the proxy as well as in the app.' },
    plain: [
      { term: 'multipart form data', means: 'The request format browsers use to send files with fields.', everyday: 'A parcel with a packing slip.', ai: 'Document uploads.' },
      { term: 'BackgroundTasks', means: 'Functions FastAPI runs after sending the response.', everyday: 'Washing up after the guests have eaten.', ai: 'Light indexing, logging.' },
      { term: 'HTTPBearer', means: 'A dependency that reads “Authorization: Bearer token”.', everyday: 'A guard checking the badge.', ai: 'API keys, JWTs.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Upload', value: '200, 24 bytes' },
      { label: 'Wrong type', value: '415' },
      { label: 'Bad path value', value: '422', hot: true },
      { label: 'No or bad token', value: '401' },
    ],
    view: () => row(
      table({ title: 'requests', cols: ['status'], lead: (i) => ['leave.txt with token', 'x.exe', 'collection HR!', 'no token / wrong token', 'item 7', 'item 0 / abc'][i],
        rows: [['200'], ['415'], ['422'], ['401 / 401'], ['200'], ['422 / 422']], rowTone: (i) => (i === 0 || i === 4 ? 'keep' : 'drop') }),
      col(codeBox(PY_UPLOAD, 'python', 'uploads.py'), output(OUT_UPLOAD, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about FastAPI',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 5, 6, 8 and 9 come up most: dependency injection, async def versus def, making LLM calls reliable, and streaming. Be ready to compare FastAPI with Express, since you know both worlds.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe an AI endpoint you would ship: the Pydantic input model and its limits, the response model, API key and rate-limit dependencies, an async LLM client created in lifespan, timeouts and retries, SSE streaming, CORS for your frontend, tests with overrides, and how many workers you run.' },
    view: () => row(col(...FAPI_QA.slice(0, 6)), col(...FAPI_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 12 of the code panel), which import only math.',
      'Exercise 1 is the thread pool; 2 is blocking in async; 3 is a rate limit; 4 is throughput; 5 is status codes; 6 is upload storage; 7 is more status codes; 8 is background tasks.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P8 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a small FastAPI service for your shop: POST /v1/ask with a Pydantic model and limits, an API key dependency, a rate limit, an async LLM client (or a fake one) created in lifespan, a timeout that returns 504, an SSE streaming version, CORS for your React app, and pytest tests with dependency overrides. Then call it from a React page and show the tokens as they arrive.' },
    lines: part(12),
    view: () => row(
      col(...FAPI_PRACTICE_CARDS),
      col(
        codeBox(FAPI_PY_PRACTICE, 'python', 'practice.py'),
        output(FAPI_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
