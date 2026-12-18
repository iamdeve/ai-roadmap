// 14 · Flask: the small, mature Python web framework many existing AI and ML
// services run on. Routes, converters and query strings, JSON bodies validated
// with Pydantic, JSON error handlers, the request lifecycle with g, the
// application factory with blueprints and config, workers and threads under
// Gunicorn, async views and their limits, streaming SSE from a generator,
// calling an LLM provider with timeouts, retries and a cache, and tests, CLI
// commands and deployment.
//
// The code runs on Flask 3.1.3, Werkzeug 3.1.9 and Gunicorn 27.0.1 (Python
// 3.13). Most parts use Flask's test client; step 6 starts real Gunicorn
// servers on localhost and step 10 runs real pytest. The LLM provider in step 9
// is a stand-in served through httpx.MockTransport. Facts are from Flask's docs
// (December 2026). Every output below was printed by running the code.
// Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_ROUTES = String.raw`# 1. A Flask app: a route decorator maps a URL to a function; return a dict and Flask sends JSON
from flask import Flask, request, jsonify
from importlib.metadata import version

app = Flask(__name__)

@app.get('/health')                                        # same as @app.route('/health', methods=['GET'])
def health():
    return {'status': 'ok'}

@app.get('/products/<sku>')                                # Express: '/products/:sku'
def get_product(sku):
    limit = request.args.get('limit', default=10, type=int)   # query string: parsed by hand, no error if bad
    return {'sku': sku, 'limit': limit}

@app.get('/orders/<int:order_id>')                         # a converter: only digits match this route
def get_order(order_id):
    return {'order_id': order_id, 'type': type(order_id).__name__}

client = app.test_client()                                 # in-process test client, no server
print('flask', version('flask'), '| werkzeug', version('werkzeug'))
print(client.get('/health').get_json())
print(client.get('/products/ali-1?limit=5').get_json())
print('limit=five :', client.get('/products/ali-1?limit=five').get_json(), '(silently fell back to the default)')
print(client.get('/orders/42').get_json())
print('/orders/abc:', client.get('/orders/abc').status_code)
print('routes:', sorted(str(r) for r in app.url_map.iter_rules() if r.endpoint != 'static'))`;
const OUT_ROUTES = String.raw`flask 3.1.3 | werkzeug 3.1.9
{'status': 'ok'}
{'limit': 5, 'sku': 'ali-1'}
limit=five : {'limit': 10, 'sku': 'ali-1'} (silently fell back to the default)
{'order_id': 42, 'type': 'int'}
/orders/abc: 404
routes: ['/health', '/orders/<int:order_id>', '/products/<sku>']`;
const PY_BODIES = String.raw`# 2. JSON bodies: Flask hands you the parsed JSON and you validate it yourself, often with Pydantic
from pydantic import BaseModel, Field, ConfigDict, ValidationError
app = Flask(__name__)          # fresh app: Flask refuses new routes once an app has served a request
client = app.test_client()

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    message: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(default=256, ge=1, le=1024)

@app.post('/raw')
def raw():
    data = request.get_json()                              # a dict, no checks at all
    return {'got': data}

@app.post('/chat')
def chat():
    try:
        req = ChatRequest.model_validate(request.get_json())
    except ValidationError as e:
        return {'errors': [{'loc': err['loc'], 'msg': err['msg']} for err in e.errors()]}, 422
    return {'echo': req.message, 'max_tokens': req.max_tokens}

print('raw, no checks  :', client.post('/raw', json={'max_tokens': 'lots'}).get_json())
print('validated       :', client.post('/chat', json={'message': 'Is M200 quiet?'}).get_json())
r = client.post('/chat', json={'message': '', 'max_tokens': 5000})
print('invalid         :', r.status_code)
for e in r.get_json()['errors']: print('   ', e['loc'], '->', e['msg'])
r = client.post('/chat', data='message=hi', content_type='application/x-www-form-urlencoded')
print('not JSON        :', r.status_code, r.status)
r = client.post('/chat', data='{bad json', content_type='application/json')
print('broken JSON     :', r.status_code, r.status)`;
const OUT_BODIES = String.raw`raw, no checks  : {'got': {'max_tokens': 'lots'}}
validated       : {'echo': 'Is M200 quiet?', 'max_tokens': 256}
invalid         : 422
    ['message'] -> String should have at least 1 character
    ['max_tokens'] -> Input should be less than or equal to 1024
not JSON        : 415 415 UNSUPPORTED MEDIA TYPE
broken JSON     : 400 400 BAD REQUEST`;
const PY_ERRORS = String.raw`# 3. Errors: abort() for HTTP errors, and error handlers so every error is JSON, not Flask's HTML page
from flask import abort
from werkzeug.exceptions import HTTPException

app = Flask(__name__); client = app.test_client()
PRODUCTS = {'ali-1': {'title': 'Wireless mouse M200', 'price': 2499, 'stock': 0}}

class OutOfStock(Exception):
    def __init__(self, sku): self.sku = sku

@app.get('/products/<sku>')
def product(sku):
    if sku not in PRODUCTS:
        abort(404, description=f'{sku} not found')
    p = PRODUCTS[sku]
    return {'sku': sku, 'title': p['title'], 'price': p['price']}   # choose fields by hand: no response model

@app.post('/orders/<sku>')
def order(sku):
    product(sku)                                           # reuse the 404 check
    raise OutOfStock(sku)


@app.errorhandler(HTTPException)                           # every 4xx/5xx Flask raises
def http_error(e):
    return {'error': e.name, 'detail': e.description}, e.code

@app.errorhandler(OutOfStock)
def out_of_stock(e):
    return {'error': 'out_of_stock', 'sku': e.sku}, 409

print('default 404 body:', Flask('bare', root_path='.').test_client().get('/nope').get_data(as_text=True).split(chr(10))[0], '... (an HTML page)')
print(client.get('/products/ali-1').status_code, client.get('/products/ali-1').get_json())
print(client.get('/products/zzz').status_code, client.get('/products/zzz').get_json())
print(client.post('/orders/ali-1').status_code, client.post('/orders/ali-1').get_json())
print(client.delete('/products/ali-1').status_code, client.delete('/products/ali-1').get_json()['error'])`;
const OUT_ERRORS = String.raw`default 404 body: <!doctype html> ... (an HTML page)
200 {'price': 2499, 'sku': 'ali-1', 'title': 'Wireless mouse M200'}
404 {'detail': 'zzz not found', 'error': 'Not Found'}
409 {'error': 'out_of_stock', 'sku': 'ali-1'}
405 Method Not Allowed`;
const PY_LIFECYCLE = String.raw`# 4. The request lifecycle: before_request for checks, g for per-request data, after_request and teardown
from flask import g

app = Flask(__name__); client = app.test_client()
API_KEYS = {'key-ali': 'ali', 'key-sara': 'sara'}
log = []

@app.before_request                                        # runs before every view, like Express middleware
def check_key():
    if request.path == '/health': return None              # public route
    seller = API_KEYS.get(request.headers.get('X-API-Key'))
    if seller is None:
        return {'error': 'missing or wrong API key'}, 401  # returning a response stops the request here
    g.seller = seller                                      # g lives for this one request only
    g.db = 'conn-from-pool'; log.append('open db')

@app.after_request                                         # runs when a response was made
def add_header(resp):
    resp.headers['X-Seller'] = getattr(g, 'seller', '-'); return resp

@app.teardown_request                                      # always runs at the end, even after an error
def close_db(exc):
    if 'db' in g: log.append('close db')

@app.get('/health')
def health(): return {'status': 'ok'}

@app.get('/me/products')
def my_products():
    log.append(f'query as {g.seller}')
    return {'seller': g.seller, 'db': g.db}

print('public  :', client.get('/health').get_json())
print('no key  :', client.get('/me/products').status_code, client.get('/me/products').get_json())
r = client.get('/me/products', headers={'X-API-Key': 'key-ali'})
print('ali key :', r.get_json(), '| X-Seller:', r.headers['X-Seller'])
print('order   :', log)`;
const OUT_LIFECYCLE = String.raw`public  : {'status': 'ok'}
no key  : 401 {'error': 'missing or wrong API key'}
ali key : {'db': 'conn-from-pool', 'seller': 'ali'} | X-Seller: ali
order   : ['open db', 'query as ali', 'close db']`;
const PY_FACTORY = String.raw`# 5. Application factory, blueprints and config: build the app in a function so tests and prod get their own
from flask import Blueprint, current_app

products_bp = Blueprint('products', __name__, url_prefix='/products')   # like express.Router()

@products_bp.get('/<sku>')
def read(sku):
    return {'sku': sku, 'model': current_app.config['MODEL_NAME']}   # current_app: the app handling this request

@products_bp.post('/upload')
def upload():
    return {'bytes': len(request.get_data())}

def create_app(**overrides):
    app = Flask(__name__)
    app.config.update(MODEL_NAME='your-model-name', MAX_CONTENT_LENGTH=64 * 1024, TESTING=False)
    app.config.update(overrides)                           # tests pass their own settings
    app.register_blueprint(products_bp, url_prefix='/v1/products')
    return app

prod, test = create_app(), create_app(TESTING=True, MODEL_NAME='fake-model')
print('prod :', prod.test_client().get('/v1/products/ali-1').get_json())
print('test :', test.test_client().get('/v1/products/ali-1').get_json())
c = prod.test_client()
print('10 KB upload :', c.post('/v1/products/upload', data=b'x' * 10_000).get_json())
print('100 KB upload:', c.post('/v1/products/upload', data=b'x' * 100_000).status)
print('blueprint endpoints:', sorted(r.endpoint for r in prod.url_map.iter_rules() if r.endpoint != 'static'))`;
const OUT_FACTORY = String.raw`prod : {'model': 'your-model-name', 'sku': 'ali-1'}
test : {'model': 'fake-model', 'sku': 'ali-1'}
10 KB upload : {'bytes': 10000}
100 KB upload: 413 REQUEST ENTITY TOO LARGE
blueprint endpoints: ['products.read', 'products.upload']`;
const PY_WORKERS = String.raw`# 6. Flask is WSGI: one request holds one worker thread, so concurrency comes from workers and threads
import asyncio, os, subprocess, sys, tempfile, textwrap, time, httpx

d = tempfile.mkdtemp()
open(os.path.join(d, 'shop.py'), 'w').write(textwrap.dedent('''
    import time
    from flask import Flask
    app = Flask(__name__)
    @app.get('/slow')
    def slow():
        time.sleep(0.5)          # waiting on an LLM API with a normal (blocking) client
        return {'ok': True}
'''))

async def ten_at_once(port):
    async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{port}', timeout=30) as c:
        t = time.perf_counter(); await asyncio.gather(*[c.get('/slow') for _ in range(10)])
        return time.perf_counter() - t

def run(args, port):
    p = subprocess.Popen([sys.executable, '-m', 'gunicorn', '-b', f'127.0.0.1:{port}', *args, 'shop:app'],
                         cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try: httpx.get(f'http://127.0.0.1:{port}/slow', timeout=2); break
        except httpx.HTTPError: time.sleep(0.1)
    took = asyncio.run(ten_at_once(port)); p.terminate(); p.wait()
    return took

for args, port in [(['-w', '1'], 8771), (['-w', '2'], 8772), (['-w', '2', '--threads', '5'], 8773), (['-w', '1', '--threads', '10'], 8774)]:
    print(f'gunicorn {" ".join(args):18} -> 10 requests at once: {run(args, port):.1f}s')`;
const OUT_WORKERS = String.raw`gunicorn -w 1               -> 10 requests at once: 5.1s
gunicorn -w 2               -> 10 requests at once: 2.5s
gunicorn -w 2 --threads 5   -> 10 requests at once: 0.5s
gunicorn -w 1 --threads 10  -> 10 requests at once: 0.5s`;
const PY_ASYNC = String.raw`# 7. async views (pip install "flask[async]"): concurrency inside one request, not more requests at once
app = Flask(__name__); client = app.test_client()

async def fake_llm(prompt, delay=0.15):                    # stands in for an async LLM SDK call
    await asyncio.sleep(delay); return f'summary of {prompt}'

finished = []
async def save_log():
    await asyncio.sleep(0.1); finished.append('log saved')

@app.get('/compare/sequential')
async def compare_seq():
    return {'answers': [await fake_llm(p) for p in ('M200', 'K30', 'H9')]}

@app.get('/compare/parallel')
async def compare_par():
    answers = await asyncio.gather(*(fake_llm(p) for p in ('M200', 'K30', 'H9')))   # three calls at once
    asyncio.create_task(save_log())                        # a fire-and-forget task: watch what happens to it
    return {'answers': list(answers)}

for path in ['/compare/sequential', '/compare/parallel']:
    t = time.perf_counter(); n = len(client.get(path).get_json()['answers'])
    print(f'{path:20}: {n} answers in {time.perf_counter() - t:.2f}s')
time.sleep(0.3)
print('background task after the response:', finished or 'cancelled, never finished')`;
const OUT_ASYNC = String.raw`/compare/sequential : 3 answers in 0.46s
/compare/parallel   : 3 answers in 0.15s
background task after the response: cancelled, never finished`;
const PY_STREAM = String.raw`# 8. Streaming: return a generator and Flask sends each piece as it is yielded; format SSE lines yourself
import json
from flask import Response, stream_with_context

app = Flask(__name__); client = app.test_client()

def fake_tokens(text):
    for word in text.split():
        time.sleep(0.05); yield word + ' '

@app.get('/stream/sse')
def stream_sse():
    q = request.args.get('q', '')                          # read request data before the stream starts
    @stream_with_context                                   # keeps request and g usable inside the generator
    def events():
        for i, tok in enumerate(fake_tokens(f'The M200 is quiet {q}'), 1):
            yield f'event: token\nid: {i}\ndata: {json.dumps({"token": tok})}\n\n'
        yield 'event: done\ndata: {}\n\n'
    return Response(events(), mimetype='text/event-stream', headers={'Cache-Control': 'no-cache'})

t = time.perf_counter()
r = client.get('/stream/sse?q=yes', buffered=False)        # read the stream piece by piece
first, chunks = None, []
for chunk in r.response:
    first = first or time.perf_counter() - t; chunks.append(chunk.decode())
print(f'first event after {first:.2f}s, all {len(chunks)} after {time.perf_counter() - t:.2f}s')
print('content-type:', r.headers['Content-Type'])
print(chunks[0].strip()); print('...'); print(chunks[-1].strip())`;
const OUT_STREAM = String.raw`first event after 0.05s, all 6 after 0.25s
content-type: text/event-stream; charset=utf-8
event: token
id: 1
data: {"token": "The "}
...
event: done
data: {}`;
const PY_LLM = String.raw`# 9. Calling an LLM provider from Flask: one shared HTTP client, a timeout, retries with backoff, and a cache
import random

calls = []
def provider(req: httpx.Request) -> httpx.Response:        # a stand-in LLM API, served through httpx.MockTransport
    calls.append(req.url.path)
    q = json.loads(req.content)['q']
    if q == 'stuck': raise httpx.ReadTimeout('no answer', request=req)
    if q == 'busy' and len(calls) < 3: return httpx.Response(503)    # fails twice, then works
    return httpx.Response(200, json={'answer': f'About {q}: yes', 'tokens': 42})

def make_app():
    app = Flask(__name__)
    app.extensions['llm'] = httpx.Client(base_url='https://llm.example', transport=httpx.MockTransport(provider),
                                         timeout=httpx.Timeout(10.0, connect=2.0))   # always set a timeout
    app.extensions['cache'] = {}
    return app
app = make_app(); client = app.test_client()

def call_llm(q, tries=3, base=0.1):
    for attempt in range(1, tries + 1):
        then = 'retrying' if attempt < tries else 'giving up'
        try:
            r = app.extensions['llm'].post('/v1/complete', json={'q': q})
            if r.status_code not in (429, 500, 502, 503): return r.json()
            print(f'   attempt {attempt}: {r.status_code}, {then}')
        except httpx.TimeoutException:
            print(f'   attempt {attempt}: timeout, {then}')
        if attempt < tries: time.sleep(base * 2 ** (attempt - 1) * random.uniform(0.5, 1.5))   # exponential backoff with jitter
    return None

@app.post('/ask')
def ask():
    q = request.get_json()['q']
    cache = app.extensions['cache']
    if q in cache: return {**cache[q], 'cached': True}     # same question: no second bill
    out = call_llm(q)
    if out is None: return {'error': 'the model is not answering, try again'}, 503
    cache[q] = out; return {**out, 'cached': False}

random.seed(0)
for q in ['M200 quiet?', 'M200 quiet?', 'busy', 'stuck']:
    calls.clear(); r = client.post('/ask', json={'q': q})
    print(f'{q!r:14} -> {r.status_code} {r.get_json()} | provider calls: {len(calls)}')`;
const OUT_LLM = String.raw`'M200 quiet?'  -> 200 {'answer': 'About M200 quiet?: yes', 'cached': False, 'tokens': 42} | provider calls: 1
'M200 quiet?'  -> 200 {'answer': 'About M200 quiet?: yes', 'cached': True, 'tokens': 42} | provider calls: 0
   attempt 1: 503, retrying
   attempt 2: 503, retrying
'busy'         -> 200 {'answer': 'About busy: yes', 'cached': False, 'tokens': 42} | provider calls: 3
   attempt 1: timeout, retrying
   attempt 2: timeout, retrying
   attempt 3: timeout, giving up
'stuck'        -> 503 {'error': 'the model is not answering, try again'} | provider calls: 3`;
const PY_DEPLOY = String.raw`# 10. Tests, CLI commands and deployment: pytest fixtures with the app factory, then Gunicorn in production
import click

app = create_app(TESTING=True)

@app.cli.command('reindex')                                # flask reindex: your own admin commands
@click.option('--seller', default='all')
def reindex(seller):
    click.echo(f're-embedding products for {seller}')
print('flask reindex --seller ali ->', app.test_cli_runner().invoke(args=['reindex', '--seller', 'ali']).output.strip())

t = tempfile.mkdtemp()
open(os.path.join(t, 'conftest.py'), 'w').write(textwrap.dedent('''
    import pytest
    from flask import Flask
    @pytest.fixture
    def client():                                          # a fresh app for every test
        app = Flask(__name__); app.config['TESTING'] = True
        @app.post('/chat')
        def chat():
            from flask import request
            msg = (request.get_json() or {}).get('message', '')
            return ({'echo': msg}, 200) if msg else ({'error': 'empty'}, 422)
        return app.test_client()
'''))
open(os.path.join(t, 'test_chat.py'), 'w').write(textwrap.dedent('''
    def test_chat_ok(client):
        assert client.post('/chat', json={'message': 'hi'}).get_json() == {'echo': 'hi'}
    def test_chat_empty(client):
        assert client.post('/chat', json={'message': ''}).status_code == 422
'''))
res = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'], cwd=t, capture_output=True, text=True)
print('pytest:', res.stdout.strip().splitlines()[-1])

from asgiref.wsgi import WsgiToAsgi
print('ASGI wrapper for uvicorn:', type(WsgiToAsgi(app)).__name__)
print('production: gunicorn -w 4 --threads 4 -b 0.0.0.0:8000 "shop:create_app()"  (never the flask run dev server)')`;
const OUT_DEPLOY = String.raw`flask reindex --seller ali -> re-embedding products for ali
pytest: 2 passed in 0.01s
ASGI wrapper for uvicorn: WsgiToAsgi
production: gunicorn -w 4 --threads 4 -b 0.0.0.0:8000 "shop:create_app()"  (never the flask run dev server)`;
const FLK_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Gunicorn capacity: each request holds a thread for 2s (an LLM call). How many requests per second can
# -w 4 (sync) and -w 4 --threads 8 serve at most?
for workers, threads in ((4, 1), (4, 8)):
    print(f'P1 -w {workers} --threads {threads}: {workers * threads} at once, {workers * threads / 2:.0f} requests per second')

# P2. 30 requests arrive at once, each takes 0.5s, gunicorn -w 3 (sync). When does the last one finish?
print(f'P2 {math.ceil(30 / 3)} rounds x 0.5s = {math.ceil(30 / 3) * 0.5:.1f}s')

# P3. Backoff: base 0.5s, doubling, 4 attempts. Waits between attempts without jitter, and the total wait
waits = [0.5 * 2 ** k for k in range(3)]
print('P3 waits', waits, 'total', sum(waits), 's')

# P4. An async view makes 4 LLM calls of 0.8s each. Time with sequential awaits and with asyncio.gather
print(f'P4 sequential {4 * 0.8:.1f}s, gather {0.8:.1f}s')

# P5. A cache answers 35% of 10,000 daily questions. Each LLM call costs 0.6 rupees. Daily saving
print(f'P5 {10_000 * 0.35:.0f} calls saved, {10_000 * 0.35 * 0.6:.0f} rupees a day')`;
const FLK_OUT_PRACTICE = String.raw`P1 -w 4 --threads 1: 4 at once, 2 requests per second
P1 -w 4 --threads 8: 32 at once, 16 requests per second
P2 10 rounds x 0.5s = 5.0s
P3 waits [0.5, 1.0, 2.0] total 3.5 s
P4 sequential 3.2s, gather 0.8s
P5 3500 calls saved, 2100 rupees a day`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['routes and query strings', PY_ROUTES],
  ['JSON bodies and validation', PY_BODIES],
  ['JSON error handlers', PY_ERRORS],
  ['the request lifecycle and g', PY_LIFECYCLE],
  ['factory, blueprints and config', PY_FACTORY],
  ['Gunicorn workers and threads', PY_WORKERS],
  ['async views', PY_ASYNC],
  ['streaming SSE', PY_STREAM],
  ['timeouts, retries and a cache', PY_LLM],
  ['tests, CLI and deployment', PY_DEPLOY],
  ['practice: solutions', FLK_PY_PRACTICE],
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

const FLK_QA = [
  card('1. What is Flask, and how does it differ from FastAPI?', 'Flask is a small, mature WSGI web framework: routes are decorated functions and a returned dict becomes JSON (step 1). It gives you routing, requests, sessions and templates, and leaves the rest to extensions. FastAPI is ASGI and async-first, validates inputs from type hints and makes OpenAPI docs for you. In Flask you validate by hand or with Pydantic, and a bad query value like limit=five silently fell back to the default.'),
  card('2. How do you read input in Flask?', 'Path values come from the route, with converters like int:order_id, so /orders/abc gave 404 (step 1). Query values come from request.args.get(name, default, type). The JSON body comes from request.get_json(): it returned 415 when the content type was not JSON and 400 for broken JSON (step 2). It does not check fields, so validate with Pydantic and return 422 with the errors.'),
  card('3. How do you return JSON errors instead of HTML pages?', 'By default Flask answers errors with an HTML page (step 3). Register @app.errorhandler(HTTPException) to turn every 4xx and 5xx into JSON with the name and description, call abort(404, description=...) in views, and add handlers for your own exceptions, like OutOfStock to 409. Without a response model, choose the output fields by hand so internal fields do not leak.'),
  card('4. What are before_request, after_request, teardown_request and g?', 'before_request runs before every view; returning a response stops the request, which is how the API key check returned 401 (step 4). g holds data for one request, like the seller and a database connection. after_request can change the response, for example add a header. teardown_request always runs at the end, even after an error, so it is where you close connections: open db, query as ali, close db.'),
  card('5. What are the application factory and blueprints?', 'A factory is a create_app function that builds and configures the app, so tests, development and production each get their own instance and settings (step 5). Blueprints group routes, like express.Router, and are registered with a URL prefix. current_app gives the app handling the request, which is how a view reads config without importing a global. Flask refuses to add routes after the app has served a request.'),
  card('6. How does Flask handle many requests at once?', 'Flask is WSGI: each request holds one worker thread until it finishes (step 6). Concurrency comes from Gunicorn processes (-w) and threads (--threads). Ten requests waiting 0.5s each took 5.1s with 1 sync worker, 2.5s with 2, and 0.5s with 10 threads. Processes use more memory but use more CPU cores; threads are cheap and fine for I/O waits like LLM calls.'),
  card('7. Do async views make Flask handle more requests?', 'No. With flask[async] a view can be async def, and Flask runs it in an event loop in a thread, so you get concurrency inside one request: three LLM calls with asyncio.gather took 0.15s instead of 0.46s (step 7). But each request still holds a worker, and the loop stops when the view returns, so a task started with create_task was cancelled. For background work use a task queue; for an async-first app use FastAPI or Quart.'),
  card('8. How do you stream an LLM answer from Flask?', 'Return a Response built from a generator; Flask sends each yielded piece (step 8). For SSE, set mimetype text/event-stream and write the event:, id: and data: lines yourself, ending each event with a blank line. Wrap the generator with stream_with_context if it needs request or g. The first event arrived after 0.05s. Each open stream holds a worker thread, so streams need plenty of threads.'),
  card('9. How do you call an LLM provider reliably from Flask?', 'Create one HTTP client in the factory and reuse it, always with a timeout (step 9). Retry only on timeouts, 429 and 5xx, with exponential backoff and jitter, and give up after a few tries with a clear 503. The busy provider failed twice and the third call worked; the stuck one gave up after 3 timeouts. Cache identical questions to save cost: the second M200 question made no provider call.'),
  card('10. How do you test and deploy Flask?', 'Test with pytest and a fixture that builds a fresh app and test_client; both tests passed (step 10). Use app.cli.command for admin jobs like re-embedding. In production run Gunicorn with workers and threads behind a reverse proxy, never the flask run development server. To run under an ASGI server like Uvicorn, wrap the app with asgiref WsgiToAsgi.'),
];

const FLK_PRACTICE_CARDS = [
  card('P1. Capacity', 'Each request holds a thread for 2 seconds while it waits on an LLM. How many requests per second can gunicorn -w 4 serve, and -w 4 --threads 8?'),
  card('P2. Sync workers', '30 requests arrive at once, each takes 0.5 seconds, and you run gunicorn -w 3 with sync workers. When does the last one finish?'),
  card('P3. Backoff', 'Retries use a base wait of 0.5 seconds that doubles each time, with 4 attempts in all. List the waits without jitter and the total.'),
  card('P4. Async inside a view', 'An async view makes 4 LLM calls of 0.8 seconds each. How long with one await after another, and with asyncio.gather?'),
  card('P5. Caching', 'A cache answers 35 percent of 10,000 daily questions. Each LLM call costs 0.6 rupees. How much does it save a day?'),
  card('Say it out loud', 'In one minute: “We have a Flask app. A teammate wants to add an LLM chat feature. What changes, and when would you move to FastAPI?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '14-flask',
  code,
  factsTitle: 'Flask',
  factsFoot: 'Flask is a small WSGI framework: decorated functions return dicts as JSON. Read path, query and JSON input and validate it yourself with Pydantic, return JSON errors with error handlers, use before_request and g for auth and connections, build apps with a factory and blueprints, scale with Gunicorn workers and threads, use async views for concurrency inside a request, stream SSE from generators, wrap LLM calls with timeouts, retries and a cache, and test with pytest.',
  steps: [
  {
    label: 'Routes',
    title: 'A Flask app: a route decorator maps a URL to a function; return a dict and Flask sends JSON',
    kind: 'Concept',
    body: [
      '<strong>Flask</strong> is a small, mature Python web framework built on <strong>Werkzeug</strong>. It is <strong>WSGI</strong>, the older synchronous Python server standard; FastAPI is ASGI. Many existing ML services, dashboards and internal tools run on Flask, so you will meet it at work and in interviews.',
      'Routes look like Express: @app.get(\'/products/&lt;sku&gt;\') is \'/products/:sku\'. A <strong>converter</strong> like &lt;int:order_id&gt; only matches digits and gives you an int, so /orders/abc returned <strong>404</strong>. Return a dict and Flask sends JSON (sorted keys by default).',
      'Query strings come from <strong>request.args.get(name, default, type)</strong>. There is no validation: limit=five <strong>silently became the default 10</strong>. FastAPI would have returned 422. This is the main difference to remember.',
    ],
    example: { title: 'Starting up', steps: [
      'pip install flask',
      'app = Flask(__name__)',
      '@app.get(\'/health\') def health(): ...',
      'flask --app shop run --debug',
    ] },
    note: { title: 'In practice', text: 'For an API, add the input checks yourself (step 2) and JSON error handlers (step 3) on day one. Extensions like flask-smorest or APIFlask add validation and OpenAPI docs if you want FastAPI-style features in Flask.' },
    plain: [
      { term: 'WSGI', means: 'The synchronous Python server standard.', everyday: 'One cashier per customer until done.', ai: 'Flask, Django, Gunicorn.' },
      { term: 'converter', means: 'A type rule inside the URL.', everyday: 'Only numbers in the house-number box.', ai: '<int:order_id>.' },
      { term: 'request.args', means: 'The query string values.', everyday: 'Notes after the ? on the slip.', ai: 'request.args.get(\'limit\').' },
    ],
    lines: part(1),
    facts: [
      { label: 'Flask', value: '3.1.3' },
      { label: 'Werkzeug', value: '3.1.9' },
      { label: 'limit=five', value: 'became 10, no error', hot: true },
      { label: '/orders/abc', value: '404' },
    ],
    view: () => row(
      table({ title: 'requests and results', cols: ['result'],
        rows: [['status ok'], ['limit 5'], ['limit 10 (default, no error)'], ['order_id 42, an int'], ['404']],
        lead: (i) => ['/health', '/products/ali-1?limit=5', '?limit=five', '/orders/42', '/orders/abc'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_ROUTES, 'python', 'shop.py'), output(OUT_ROUTES, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'JSON bodies',
    title: 'JSON bodies: Flask hands you the parsed JSON and you validate it yourself, often with Pydantic',
    kind: 'Step',
    body: [
      '<strong>request.get_json()</strong> returns the body as a dict, with <strong>no checks</strong>: max_tokens “lots” went straight through. Anything you do not check yourself will reach your LLM call.',
      'The common pattern is a <strong>Pydantic model</strong> and model_validate: a valid body filled the default 256 tokens, and a bad one returned <strong>422</strong> with each field and message, the same shape FastAPI gives you automatically.',
      'get_json() also guards the format: a form-encoded body returned <strong>415 Unsupported Media Type</strong> and broken JSON returned <strong>400 Bad Request</strong>. Your React fetch must send Content-Type: application/json.',
    ],
    example: { title: 'Validating by hand', steps: [
      'data = request.get_json()',
      'req = ChatRequest.model_validate(data)',
      'except ValidationError: return errors, 422',
      'use req.message, req.max_tokens',
    ] },
    note: { title: 'In practice', text: 'Wrap the try and except in a small decorator so every route validates the same way. Keep the Pydantic models in one module so the frontend team can see the shapes.' },
    plain: [
      { term: 'get_json', means: 'Parse the JSON body.', everyday: 'Opening the envelope.', ai: 'request.get_json().' },
      { term: 'model_validate', means: 'Check data against a model.', everyday: 'Checking the form is filled in right.', ai: 'ChatRequest.model_validate(d).' },
      { term: '415', means: 'Wrong content type.', everyday: 'A letter in a language nobody reads.', ai: 'Not application/json.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Raw body', value: 'no checks', hot: true },
      { label: 'Invalid', value: '422, 2 errors' },
      { label: 'Form body', value: '415' },
      { label: 'Broken JSON', value: '400' },
    ],
    view: () => row(
      table({ title: 'POST /chat', cols: ['status'],
        rows: [['200, default 256 tokens'], ['422, message and max_tokens'], ['415 Unsupported Media Type'], ['400 Bad Request']],
        lead: (i) => ['valid JSON', 'empty message, 5000 tokens', 'form-encoded', '{bad json'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_BODIES, 'python', 'bodies.py'), output(OUT_BODIES, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 1 ? 'keep' : i >= 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Errors',
    title: 'Errors: abort() for HTTP errors, and error handlers so every error is JSON instead of an HTML page',
    kind: 'Step',
    body: [
      'Out of the box, a Flask error returns an <strong>HTML page</strong> (it starts with &lt;!doctype html&gt;). Your React app or another service expects JSON, so this is the first thing to change in an API.',
      '<strong>@app.errorhandler(HTTPException)</strong> catches every HTTP error Flask raises and returns JSON with its name and description. In a view, <strong>abort(404, description=...)</strong> raises one: zzz gave 404 “zzz not found”. Even a wrong method got JSON: DELETE gave <strong>405 Method Not Allowed</strong>.',
      'Register a handler for your own exceptions too: OutOfStock became <strong>409 out_of_stock</strong>. Flask has no response model, so choose output fields by hand: the product view returned title and price but not stock.',
    ],
    example: { title: 'Error handling setup', steps: [
      'Handler for HTTPException: JSON',
      'Handlers for your own errors',
      'abort(code, description=...) in views',
      'A catch-all 500 handler that logs',
    ] },
    note: { title: 'In practice', text: 'Log the full error with a request id in the 500 handler, but return only a short message to the client: stack traces can leak file paths, keys and prompts.' },
    plain: [
      { term: 'abort', means: 'Stop now with an HTTP error.', everyday: 'Closing the counter with a sign.', ai: 'abort(404).' },
      { term: 'errorhandler', means: 'Turns an error into a response.', everyday: 'One help desk for complaints.', ai: '@app.errorhandler(OutOfStock).' },
      { term: '405', means: 'The URL exists, not with that method.', everyday: 'Right door, wrong way to open it.', ai: 'Method Not Allowed.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Default error', value: 'HTML page', hot: true },
      { label: 'Unknown sku', value: '404 JSON' },
      { label: 'Out of stock', value: '409' },
      { label: 'Wrong method', value: '405' },
    ],
    view: () => row(
      table({ title: 'what the client got', cols: ['status', 'body'],
        rows: [['404', 'HTML page'], ['200', 'price, sku, title'], ['404', 'Not Found, zzz not found'], ['409', 'out_of_stock'], ['405', 'Method Not Allowed']],
        lead: (i) => ['no handler', 'GET ali-1', 'GET zzz', 'POST order ali-1', 'DELETE ali-1'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_ERRORS, 'python', 'errors.py'), output(OUT_ERRORS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Lifecycle',
    title: 'The request lifecycle: before_request for checks, g for per-request data, then after_request and teardown',
    kind: 'Step',
    body: [
      '<strong>@app.before_request</strong> runs before every view, like Express middleware. If it returns a response, the view never runs: no API key gave <strong>401</strong>. The public /health route was skipped on purpose.',
      '<strong>g</strong> is a box for <strong>one request</strong>: the check put the seller and a database connection there, and the view read them. The next request starts with an empty g.',
      '<strong>after_request</strong> edits the response, here adding X-Seller: ali. <strong>teardown_request</strong> always runs at the very end, even after an error, so it is where connections close. The log shows the order: <strong>open db, query as ali, close db</strong>.',
    ],
    example: { title: 'Per request', steps: [
      'before_request: check key, open db into g',
      'view: use g.seller and g.db',
      'after_request: add headers',
      'teardown_request: close db',
    ] },
    note: { title: 'In practice', text: 'Blueprints have their own before_request, so you can protect only the /admin or /v1 routes. For login sessions and tokens use an extension like Flask-Login or Flask-JWT-Extended; the Authentication lesson covers tokens.' },
    plain: [
      { term: 'before_request', means: 'Runs before every view.', everyday: 'The guard checking badges.', ai: '@app.before_request.' },
      { term: 'g', means: 'Storage for one request.', everyday: 'A tray that is cleared after each order.', ai: 'g.seller, g.db.' },
      { term: 'teardown', means: 'Always runs at the end.', everyday: 'Locking up even on a bad day.', ai: '@app.teardown_request.' },
    ],
    lines: part(4),
    facts: [
      { label: 'No key', value: '401' },
      { label: 'key-ali', value: 'seller ali' },
      { label: 'Header added', value: 'X-Seller: ali' },
      { label: 'Order', value: 'open, query, close', hot: true },
    ],
    view: () => row(
      table({ title: 'one request, in order', cols: ['did'],
        rows: [['check key, open db'], ['query as ali'], ['add X-Seller'], ['close db']],
        lead: (i) => ['before_request', 'view', 'after_request', 'teardown_request'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_LIFECYCLE, 'python', 'lifecycle.py'), output(OUT_LIFECYCLE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Factory',
    title: 'Application factory, blueprints and config: build the app in a function so tests and production each get their own',
    kind: 'Step',
    body: [
      'Flask refuses to add routes or handlers after an app has served a request, so each part of this lesson makes a fresh app. In a real project, a <strong>create_app()</strong> function, the <strong>application factory</strong>, builds the app, applies the config and registers everything.',
      'The same factory made a production app with your-model-name and a test app with <strong>fake-model</strong>, just by passing different settings. Views read settings with <strong>current_app.config</strong>, so nothing imports a global app.',
      '<strong>Blueprints</strong> group routes like express.Router; registered at /v1/products, their endpoints are named products.read and products.upload. <strong>MAX_CONTENT_LENGTH</strong> = 64 KB let a 10 KB upload through and stopped a 100 KB one with <strong>413</strong>.',
    ],
    example: { title: 'Project layout', steps: [
      'shop/__init__.py: create_app()',
      'shop/products.py: a blueprint',
      'config from environment variables',
      'tests build their own app',
    ] },
    note: { title: 'In practice', text: 'Load secrets like SECRET_KEY and provider API keys from environment variables in create_app, never from code. Flask 3.1 added SECRET_KEY_FALLBACKS so you can rotate the secret key without logging everyone out.' },
    plain: [
      { term: 'application factory', means: 'A function that builds the app.', everyday: 'A recipe, not one cooked meal.', ai: 'create_app(**config).' },
      { term: 'blueprint', means: 'A group of routes.', everyday: 'One department of a shop.', ai: 'Blueprint(\'products\', ...).' },
      { term: 'current_app', means: 'The app handling this request.', everyday: 'Whichever branch you walked into.', ai: 'current_app.config.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Prod model', value: 'your-model-name' },
      { label: 'Test model', value: 'fake-model', hot: true },
      { label: '10 KB upload', value: 'accepted' },
      { label: '100 KB upload', value: '413' },
    ],
    view: () => row(
      table({ title: 'one factory, two apps', cols: ['MODEL_NAME', '100 KB upload'],
        rows: [['your-model-name', '413'], ['fake-model', '413']],
        lead: (i) => ['create_app()', 'create_app(TESTING=True, ...)'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_FACTORY, 'python', 'factory.py'), output(OUT_FACTORY, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Workers',
    title: 'Flask is WSGI: one request holds one worker thread, so concurrency comes from Gunicorn workers and threads',
    kind: 'Step',
    body: [
      'This step starts <strong>real Gunicorn servers</strong> and sends 10 requests at once to a route that waits 0.5s, like a blocking LLM call. With <strong>1 sync worker</strong> they ran one after another: <strong>5.1s</strong>. With <strong>2 workers</strong>: 2.5s.',
      'Gunicorn <strong>threads</strong> let one process hold several waiting requests. <strong>-w 1 --threads 10</strong> took <strong>0.5s</strong>. -w 2 --threads 5 also has 10 slots and took 0.5s here, but up to 1.0s in other runs, because the two processes do not always share connections evenly.',
      'Processes (-w) use more memory but use more CPU cores and survive each other’s crashes. Threads are cheap and fine for <strong>waiting on I/O</strong> like LLM APIs. A common start is workers = CPU cores and a few threads each.',
    ],
    example: { title: 'Sizing Gunicorn', steps: [
      'Workers: about one per CPU core',
      'Threads: more if requests mostly wait',
      'Slots = workers × threads',
      'Load test, then adjust',
    ] },
    note: { title: 'In practice', text: 'Long LLM calls and streams hold a thread for many seconds, so a Flask app needs many more threads than a normal CRUD app. Raise the Gunicorn --timeout (30s by default) above your longest LLM call, or the worker gets killed mid-answer.' },
    plain: [
      { term: 'Gunicorn', means: 'A production WSGI server.', everyday: 'The building manager for the shop.', ai: 'gunicorn shop:app.' },
      { term: 'worker', means: 'A separate server process.', everyday: 'A second shop branch.', ai: '-w 2.' },
      { term: 'thread', means: 'A lane inside one process.', everyday: 'Another cashier in the same branch.', ai: '--threads 5.' },
    ],
    lines: part(6),
    facts: [
      { label: '-w 1', value: '5.1s', hot: true },
      { label: '-w 2', value: '2.5s' },
      { label: '-w 1 --threads 10', value: '0.5s' },
      { label: 'Slots', value: 'workers × threads' },
    ],
    view: () => row(
      table({ title: '10 requests at once, 0.5s each', cols: ['slots', 'time'],
        rows: [['1', '5.1s'], ['2', '2.5s'], ['10', '0.5s (up to 1.0s)'], ['10', '0.5s']],
        lead: (i) => ['-w 1', '-w 2', '-w 2 --threads 5', '-w 1 --threads 10'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_WORKERS, 'python', 'workers.py'), output(OUT_WORKERS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Async views',
    title: 'Async views: concurrency inside one request, not more requests at once',
    kind: 'Step',
    body: [
      'With <strong>pip install "flask[async]"</strong>, a view can be async def. Inside it, <strong>asyncio.gather</strong> ran three LLM calls together: <strong>0.15s instead of 0.46s</strong> one after another. That is the real benefit.',
      'Flask runs each async view in an <strong>event loop started in a thread</strong> for that request. The docs say each request still ties up one worker, so the number of requests you can handle at once stays the same as in step 6.',
      'The loop stops when the view returns, so a task started with <strong>asyncio.create_task was cancelled</strong> and never saved its log. Use a task queue for background work (the Background Jobs lesson), and pick FastAPI or Quart for a mainly async app.',
    ],
    example: { title: 'When async views help', steps: [
      'Several API calls in one request: gather them',
      'Many slow requests at once: more threads',
      'Work after the response: a task queue',
      'Mostly async code: FastAPI or Quart',
    ] },
    note: { title: 'In practice', text: 'A RAG endpoint that queries the vector database, a reranker and the LLM can gather the independent calls. Older Flask extensions may not support async views; check before you switch.' },
    plain: [
      { term: 'async view', means: 'An async def route in Flask.', everyday: 'One cashier ringing three tills at once.', ai: 'flask[async].' },
      { term: 'asyncio.gather', means: 'Run awaits together.', everyday: 'Ordering three dishes at once.', ai: 'await gather(a, b, c).' },
      { term: 'Quart', means: 'Flask rebuilt on ASGI.', everyday: 'The same shop with automatic doors.', ai: 'Async-first Flask API.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Sequential', value: '0.46s' },
      { label: 'gather', value: '0.15s', hot: true },
      { label: 'Background task', value: 'cancelled' },
      { label: 'Requests at once', value: 'unchanged' },
    ],
    view: () => row(
      table({ title: 'three LLM calls in one request', cols: ['time'],
        rows: [['0.46s'], ['0.15s'], ['cancelled']],
        lead: (i) => ['await one by one', 'asyncio.gather', 'create_task after return'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_ASYNC, 'python', 'async_views.py'), output(OUT_ASYNC, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming: return a generator and Flask sends each piece as it is yielded; you write the SSE lines yourself',
    kind: 'Step',
    body: [
      'A <strong>Response</strong> built from a <strong>generator</strong> sends each yielded piece right away. The first event arrived after <strong>0.05s</strong>, and all 6 after 0.25s, so the user sees words almost at once.',
      'Flask has no SSE helper, so you write the format: <strong>event:</strong>, <strong>id:</strong> and <strong>data:</strong> lines, and a <strong>blank line</strong> to end each event. Set mimetype text/event-stream and Cache-Control: no-cache. A final done event tells the browser to stop.',
      'The generator runs after the view has returned, when request and g are normally gone. Read request data first, or wrap the generator with <strong>stream_with_context</strong>, which keeps them available.',
    ],
    example: { title: 'One SSE event', steps: [
      'event: token',
      'id: 1',
      'data: {"token": "The "}',
      'a blank line',
    ] },
    note: { title: 'In practice', text: 'Every open stream holds a Gunicorn thread until it ends (step 6), so a chat feature needs many threads or an async server. The Streaming Responses lesson covers disconnects, pings and proxy buffering.' },
    plain: [
      { term: 'generator', means: 'A function that yields values one at a time.', everyday: 'A tap, not a full bucket.', ai: 'yield f\'data: ...\'.' },
      { term: 'text/event-stream', means: 'The SSE content type.', everyday: 'The label on a live ticker.', ai: 'mimetype=...' },
      { term: 'stream_with_context', means: 'Keeps request data in the generator.', everyday: 'Keeping the order slip while you cook.', ai: '@stream_with_context.' },
    ],
    lines: part(8),
    facts: [
      { label: 'First event', value: '0.05s', hot: true },
      { label: 'All 6', value: '0.25s' },
      { label: 'Type', value: 'text/event-stream' },
      { label: 'SSE helper', value: 'none, write lines' },
    ],
    view: () => row(
      table({ title: 'what the browser receives', cols: ['line'],
        rows: [['event: token'], ['id: 1'], ['data: {"token": "The "}'], ['(blank line)']],
        lead: (i) => ['type', 'id', 'data', 'end of event'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i >= 2 && i <= 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'LLM calls',
    title: 'Calling an LLM provider: one shared client with a timeout, retries with backoff, and a cache',
    kind: 'Step',
    body: [
      'Create <strong>one HTTP client</strong> in the factory and keep it in app.extensions, with a <strong>timeout</strong> (10s, 2s to connect). A new client per request wastes connections, and a missing timeout lets one stuck call hold a thread forever.',
      '<strong>Retry</strong> only what can succeed later: timeouts, 429 and 5xx. Wait longer each time, <strong>exponential backoff</strong> with <strong>jitter</strong> so many clients do not retry together. The busy provider failed twice with 503 and answered on the third call; the stuck one <strong>gave up after 3 timeouts</strong> with a clear 503.',
      'A <strong>cache</strong> for identical questions saves money: the second M200 question made <strong>0 provider calls</strong>. In production keep the cache in Redis with an expiry, and key it on the model, the prompt and the settings.',
    ],
    example: { title: 'Around every provider call', steps: [
      'Cache hit? Return it',
      'Call with a timeout',
      'Retry 429, 5xx, timeouts with backoff',
      'Give up with 503 and log it',
    ] },
    note: { title: 'In practice', text: 'Never retry a 400 or 401: the request is wrong and will fail again. Many SDKs, like the OpenAI and Anthropic clients, already retry with backoff; set their max_retries and timeout instead of adding a second retry loop.' },
    plain: [
      { term: 'backoff', means: 'Wait longer after each failure.', everyday: 'Calling back in 1, then 2, then 4 minutes.', ai: 'base × 2^attempt.' },
      { term: 'jitter', means: 'Random spread in the wait.', everyday: 'Not everyone redialling at once.', ai: '× random(0.5, 1.5).' },
      { term: 'cache', means: 'Keep answers to reuse.', everyday: 'A note of answers you already gave.', ai: 'Same question, no new bill.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Cache hit', value: '0 provider calls', hot: true },
      { label: 'busy', value: '200 on try 3' },
      { label: 'stuck', value: '503 after 3 timeouts' },
      { label: 'Timeout', value: '10s, 2s connect' },
    ],
    view: () => row(
      table({ title: 'POST /ask', cols: ['status', 'provider calls'],
        rows: [['200', '1'], ['200 cached', '0'], ['200', '3'], ['503', '3']],
        lead: (i) => ['M200 quiet?', 'same again', 'busy (503 twice)', 'stuck (timeouts)'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_LLM, 'python', 'llm_calls.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 4 ? 'hot' : i === 8 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Deploy',
    title: 'Tests, CLI commands and deployment: pytest fixtures with the factory, then Gunicorn in production',
    kind: 'Step',
    body: [
      'Add admin jobs as <strong>CLI commands</strong> with @app.cli.command: flask reindex --seller ali printed “re-embedding products for ali”. That is handy for re-embedding products after you change the embedding model.',
      'Tests use <strong>pytest</strong> with a fixture that builds a fresh app and returns its test_client. This step wrote a conftest.py and two tests and ran real pytest: <strong>2 passed</strong>.',
      'In production run <strong>Gunicorn</strong> with workers and threads behind a reverse proxy, never the flask run development server. To serve Flask from an ASGI server like Uvicorn, wrap it with asgiref’s <strong>WsgiToAsgi</strong>.',
    ],
    example: { title: 'Shipping it', steps: [
      'create_app() and blueprints',
      'pytest with an app fixture',
      'gunicorn -w 4 --threads 4 "shop:create_app()"',
      'nginx or a load balancer for HTTPS',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: routes and converters, input validated with Pydantic (Flask checks nothing for you), JSON error handlers, before_request and g for auth and connections, an app factory with blueprints and config, Gunicorn workers and threads because each request holds a thread (5.1s with one worker, 0.5s with 10 threads), async views only for concurrency inside a request, SSE from generators, timeouts, retries and a cache around LLM calls, and pytest. Then say when you would pick FastAPI: new async-heavy AI services, built-in validation and docs.' },
    plain: [
      { term: 'fixture', means: 'Setup pytest gives to a test.', everyday: 'A clean table for each guest.', ai: '@pytest.fixture def client().' },
      { term: 'CLI command', means: 'A terminal command for your app.', everyday: 'A staff-only button.', ai: 'flask reindex.' },
      { term: 'WsgiToAsgi', means: 'Runs a WSGI app on an ASGI server.', everyday: 'A plug adapter.', ai: 'asgiref.wsgi.' },
    ],
    lines: part(10),
    facts: [
      { label: 'CLI', value: 'flask reindex' },
      { label: 'pytest', value: '2 passed', hot: true },
      { label: 'Server', value: 'Gunicorn 27.0.1' },
      { label: 'On ASGI', value: 'WsgiToAsgi' },
    ],
    view: () => row(
      col(
        table({ title: 'Flask or FastAPI?', cols: ['Flask', 'FastAPI'],
          rows: [['by hand or Pydantic', 'automatic, 422'], ['add an extension', 'built in'], ['workers and threads', 'async event loop'], ['write lines yourself', 'EventSourceResponse']],
          lead: (i) => ['validation', 'OpenAPI docs', 'concurrency', 'SSE'][i] }),
        callout('Validate every input yourself, return JSON errors, keep auth and connections in before_request and g, build with a factory and blueprints, give Gunicorn enough threads for slow LLM calls, use async views only inside a request, stream with generators, put timeouts, retries and a cache around providers, and test with fixtures.', 'hot'),
      ),
      col(codeBox(PY_DEPLOY, 'python', 'deploy.py'), output(OUT_DEPLOY, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Flask',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 6, 7 and 9 come up most: Flask versus FastAPI, how Flask handles many requests, what async views really give you, and calling LLM providers reliably. Be ready to explain when you would keep Flask and when you would move to FastAPI.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe adding an LLM feature to an existing Flask app: Pydantic validation, JSON errors, a key check in before_request, one provider client with a timeout created in the factory, retries and a cache, SSE streaming, how many Gunicorn workers and threads you run, and your pytest fixtures.' },
    view: () => row(col(...FLK_QA.slice(0, 5)), col(...FLK_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is capacity; 2 is sync workers; 3 is backoff; 4 is async inside a view; 5 is caching.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a Flask app with create_app and a products blueprint: POST /ask validated with Pydantic, JSON error handlers, an API key check in before_request, one httpx client with a timeout, retries with backoff and a dict or Redis cache, an SSE stream route, and pytest tests with an app fixture. Run it with Gunicorn using two settings of workers and threads and time 20 requests at once.' },
    lines: part(11),
    view: () => row(
      col(...FLK_PRACTICE_CARDS),
      col(
        codeBox(FLK_PY_PRACTICE, 'python', 'practice.py'),
        output(FLK_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
