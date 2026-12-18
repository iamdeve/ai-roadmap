// 14 · REST APIs: designing HTTP APIs that clients, retries and future versions
// can rely on. Resources and methods, status codes and Problem Details errors,
// idempotency keys for safe retries, offset and cursor pagination, filtering
// and sorting with allow-lists, versioning and deprecation, ETags for caching
// and lost-update protection, rate limits by requests and tokens, 202 jobs for
// long AI work, and OpenAPI contracts.
//
// The code runs on FastAPI 0.168.1 and Pydantic 2.14 with FastAPI's TestClient
// (Python 3.13); the same rules apply in Express. Facts are from RFC 9110
// (HTTP semantics), RFC 9457 (Problem Details), RFC 9745 (Deprecation), RFC 8594
// (Sunset) and the IETF httpapi drafts for Idempotency-Key (09) and RateLimit
// fields (12), both still drafts in December 2026. Every output below was
// printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_RESOURCES = String.raw`# 1. Resources and methods: URLs name things (nouns), HTTP methods say what to do with them
from fastapi import FastAPI, Response, status
from fastapi.testclient import TestClient
from pydantic import BaseModel

app = FastAPI()
products = {'ali-1': {'sku': 'ali-1', 'title': 'Wireless mouse M200', 'price': 2499}}

class ProductIn(BaseModel):
    sku: str
    title: str
    price: int

@app.get('/products')                                   # the collection
def list_products():
    return {'data': list(products.values())}

@app.get('/products/{sku}')                             # one item in it
def read_product(sku: str, response: Response):
    if sku not in products:
        response.status_code = 404
        return {'error': 'not found'}
    return products[sku]

@app.post('/products', status_code=201)                 # create: 201 and where to find it
def create_product(p: ProductIn, response: Response):
    products[p.sku] = p.model_dump()
    response.headers['Location'] = f'/products/{p.sku}'
    return products[p.sku]

@app.delete('/products/{sku}', status_code=204)          # done, nothing to send back
def delete_product(sku: str):
    products.pop(sku, None)

c = TestClient(app)
r = c.post('/products', json={'sku': 'ali-2', 'title': 'USB-C cable', 'price': 599})
print('POST   /products       ->', r.status_code, '| Location:', r.headers['location'])
r = c.get('/products')
print('GET    /products       ->', r.status_code, [p['sku'] for p in r.json()['data']])
print('GET    /products/ali-2 ->', c.get('/products/ali-2').status_code)
r = c.delete('/products/ali-2')
print('DELETE /products/ali-2 ->', r.status_code, '| body length', len(r.content))
print('GET    /products/ali-2 ->', c.get('/products/ali-2').status_code)
print('method  safe  idempotent  (RFC 9110)')
for m, safe, idem in [('GET', 'yes', 'yes'), ('PUT', 'no', 'yes'), ('DELETE', 'no', 'yes'), ('POST', 'no', 'no'), ('PATCH', 'no', 'no')]:
    print(f'{m:7} {safe:5} {idem}')`;
const OUT_RESOURCES = String.raw`POST   /products       -> 201 | Location: /products/ali-2
GET    /products       -> 200 ['ali-1', 'ali-2']
GET    /products/ali-2 -> 200
DELETE /products/ali-2 -> 204 | body length 0
GET    /products/ali-2 -> 404
method  safe  idempotent  (RFC 9110)
GET     yes   yes
PUT     no    yes
DELETE  no    yes
POST    no    no
PATCH   no    no`;
const PY_ERRORS = String.raw`# 2. Status codes and one error format: Problem Details (RFC 9457), media type application/problem+json
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

app = FastAPI()
PROBLEM = 'application/problem+json'

def problem(status, title, detail, **extra):
    body = {'type': f'https://api.example.com/problems/{title.lower().replace(" ", "-")}',
            'title': title, 'status': status, 'detail': detail, **extra}
    return JSONResponse(body, status_code=status, media_type=PROBLEM)

@app.exception_handler(HTTPException)
async def http_problem(request: Request, exc: HTTPException):
    return problem(exc.status_code, exc.detail['title'], exc.detail['detail'], instance=request.url.path)

@app.exception_handler(RequestValidationError)
async def validation_problem(request: Request, exc: RequestValidationError):
    errors = [{'field': '.'.join(map(str, e['loc'][1:])), 'msg': e['msg']} for e in exc.errors()]
    return problem(422, 'Validation failed', f'{len(errors)} field(s) are invalid', errors=errors)

class Chat(BaseModel):
    message: str = Field(min_length=1)
    max_tokens: int = Field(256, le=1024)

@app.post('/chat')
def chat(req: Chat, request: Request):
    key = request.headers.get('x-api-key')
    if key is None:
        raise HTTPException(401, {'title': 'Unauthorized', 'detail': 'send an API key'})
    if key != 'key-ali':
        raise HTTPException(403, {'title': 'Forbidden', 'detail': 'this key cannot use /chat'})
    return {'answer': 'ok'}

c = TestClient(app)
r = c.post('/chat', json={'message': '', 'max_tokens': 5000}, headers={'x-api-key': 'key-ali'})
print(r.status_code, r.headers['content-type'])
b = r.json()
print({k: b[k] for k in ('type', 'title', 'status', 'detail')})
for e in b['errors']:
    print('   ', e)
for key in [None, 'key-bilal']:
    r = c.post('/chat', json={'message': 'hi'}, headers={'x-api-key': key} if key else {})
    print(r.status_code, r.json()['title'], '-', r.json()['detail'])
print('400 bad syntax | 401 who are you? | 403 you cannot | 404 no such thing | 409 clashes with current state')
print('422 understood but invalid | 429 too many | 500 our bug | 502/503/504 upstream or overloaded')`;
const OUT_ERRORS = String.raw`422 application/problem+json
{'type': 'https://api.example.com/problems/validation-failed', 'title': 'Validation failed', 'status': 422, 'detail': '2 field(s) are invalid'}
    {'field': 'message', 'msg': 'String should have at least 1 character'}
    {'field': 'max_tokens', 'msg': 'Input should be less than or equal to 1024'}
401 Unauthorized - send an API key
403 Forbidden - this key cannot use /chat
400 bad syntax | 401 who are you? | 403 you cannot | 404 no such thing | 409 clashes with current state
422 understood but invalid | 429 too many | 500 our bug | 502/503/504 upstream or overloaded`;
const PY_IDEMPOTENCY = String.raw`# 3. Idempotency: a retried POST must not charge or create twice. Idempotency-Key (IETF draft 09, Nov 2026)
import hashlib, json, uuid
from fastapi import FastAPI, Header, Response
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

app = FastAPI()
orders, seen = [], {}            # seen: key -> {'fingerprint', 'status', 'body'}; Redis with a 24h expiry in production

class OrderIn(BaseModel):
    sku: str
    qty: int

@app.post('/orders', status_code=201)
def create_order(o: OrderIn, response: Response, idempotency_key: str | None = Header(None)):
    if idempotency_key is None:
        return JSONResponse({'title': 'Idempotency-Key is required'}, status_code=400)
    fp = hashlib.sha256(json.dumps(o.model_dump(), sort_keys=True).encode()).hexdigest()
    if idempotency_key in seen:
        old = seen[idempotency_key]
        if old['status'] == 'processing':
            return JSONResponse({'title': 'the first request with this key is still running'}, status_code=409)
        if old['fingerprint'] != fp:
            return JSONResponse({'title': 'this key was used with a different body'}, status_code=422)
        return JSONResponse(old['body'], status_code=201, headers={'Idempotent-Replayed': 'true'})
    seen[idempotency_key] = {'fingerprint': fp, 'status': 'processing'}
    order = {'id': len(orders) + 1, **o.model_dump()}
    orders.append(order)                                      # the real work, done once
    seen[idempotency_key].update(status='done', body=order)
    return order

c = TestClient(app)
body = {'sku': 'ali-1', 'qty': 2}
print('no key        ->', c.post('/orders', json=body).status_code)
key = str(uuid.uuid4())                                       # the client makes one key per intended order
for attempt in (1, 2, 3):                                     # e.g. the network dropped and the app retried
    r = c.post('/orders', json=body, headers={'Idempotency-Key': key})
    print(f'try {attempt} same key ->', r.status_code, r.json(), '| replayed:', r.headers.get('idempotent-replayed', 'no'))
r = c.post('/orders', json={'sku': 'ali-1', 'qty': 9}, headers={'Idempotency-Key': key})
print('same key, other body ->', r.status_code, r.json()['title'])
seen['k-busy'] = {'fingerprint': 'x', 'status': 'processing'}
print('first still running  ->', c.post('/orders', json=body, headers={'Idempotency-Key': 'k-busy'}).status_code)
print('orders created:', len(orders))`;
const OUT_IDEMPOTENCY = String.raw`no key        -> 400
try 1 same key -> 201 {'id': 1, 'sku': 'ali-1', 'qty': 2} | replayed: no
try 2 same key -> 201 {'id': 1, 'sku': 'ali-1', 'qty': 2} | replayed: true
try 3 same key -> 201 {'id': 1, 'sku': 'ali-1', 'qty': 2} | replayed: true
same key, other body -> 422 this key was used with a different body
first still running  -> 409
orders created: 1`;
const PY_PAGINATION = String.raw`# 4. Pagination: offset pages shift when rows are added; a cursor pages from the last item seen
import base64, json
from fastapi import FastAPI, Query
from fastapi.testclient import TestClient

app = FastAPI()
reviews = [{'id': i, 'text': f'review {i}'} for i in range(1, 11)]       # newest first means highest id first

def newest_first():
    return sorted(reviews, key=lambda r: -r['id'])

@app.get('/offset/reviews')
def offset_page(limit: int = Query(3, le=100), offset: int = 0):
    return {'data': [r['id'] for r in newest_first()[offset:offset + limit]]}

def encode(last_id): return base64.urlsafe_b64encode(json.dumps({'before': last_id}).encode()).decode()
def decode(cur): return json.loads(base64.urlsafe_b64decode(cur))['before']

@app.get('/cursor/reviews')
def cursor_page(limit: int = Query(3, le=100), cursor: str | None = None):
    rows = newest_first()
    if cursor:
        before = decode(cursor)
        rows = [r for r in rows if r['id'] < before]                  # SQL: WHERE id < :before ORDER BY id DESC
    page = rows[:limit]
    nxt = encode(page[-1]['id']) if len(rows) > limit else None
    return {'data': [r['id'] for r in page], 'next_cursor': nxt}

c = TestClient(app)
p1 = c.get('/offset/reviews?limit=3&offset=0').json()['data']
q1 = c.get('/cursor/reviews?limit=3').json()
reviews.append({'id': 11, 'text': 'new review arrives'})              # someone posts while the user reads
p2 = c.get('/offset/reviews?limit=3&offset=3').json()['data']
q2 = c.get(f'/cursor/reviews?limit=3&cursor={q1["next_cursor"]}').json()
print('offset page 1:', p1, ' page 2:', p2, ' -> 8 shown twice')
print('cursor page 1:', q1['data'], ' page 2:', q2['data'], ' -> no repeats')
print('next_cursor is opaque:', q1['next_cursor'])
print('offset 9990 on a big table: the database still reads and skips 9990 rows; a cursor uses the index')`;
const OUT_PAGINATION = String.raw`offset page 1: [10, 9, 8]  page 2: [8, 7, 6]  -> 8 shown twice
cursor page 1: [10, 9, 8]  page 2: [7, 6, 5]  -> no repeats
next_cursor is opaque: eyJiZWZvcmUiOiA4fQ==
offset 9990 on a big table: the database still reads and skips 9990 rows; a cursor uses the index`;
const PY_FILTERING = String.raw`# 5. Filtering, sorting and fields: allow-list every name, cap the page size, reject what you do not support
from typing import Annotated
from fastapi import FastAPI, HTTPException, Query
from fastapi.testclient import TestClient

app = FastAPI()
items = [{'sku': 'ali-1', 'category': 'mouse', 'price': 2499, 'stock': 3},
         {'sku': 'ali-2', 'category': 'cable', 'price': 599, 'stock': 40},
         {'sku': 'ali-3', 'category': 'mouse', 'price': 1299, 'stock': 0},
         {'sku': 'ali-4', 'category': 'mouse', 'price': 3999, 'stock': 8}]
SORTABLE, FIELDS = {'price', 'stock'}, {'sku', 'category', 'price', 'stock'}

@app.get('/products')
def search(category: str | None = None, min_price: int = 0, in_stock: bool = False,
           sort: str = 'price', fields: str | None = None,
           limit: Annotated[int, Query(ge=1, le=50)] = 20):
    key, desc = sort.lstrip('-'), sort.startswith('-')
    if key not in SORTABLE:                       # never paste sort into SQL; check it against a list
        raise HTTPException(400, f'cannot sort by {key}; use one of {sorted(SORTABLE)}')
    rows = [i for i in items if (category is None or i['category'] == category)
            and i['price'] >= min_price and (not in_stock or i['stock'] > 0)]
    rows.sort(key=lambda i: i[key], reverse=desc)
    if fields:
        want = set(fields.split(',')) & FIELDS
        rows = [{k: v for k, v in r.items() if k in want} for r in rows]
    return {'data': rows[:limit], 'count': len(rows)}

c = TestClient(app)
print(c.get('/products?category=mouse&in_stock=true&sort=-price&fields=sku,price').json())
print(c.get('/products?min_price=1000&sort=stock&fields=sku,stock').json())
r = c.get('/products?sort=price;DROP TABLE products')
print(r.status_code, r.json()['detail'])
print(c.get('/products?limit=1000').status_code, '(limit is capped at 50)')`;
const OUT_FILTERING = String.raw`{'data': [{'sku': 'ali-4', 'price': 3999}, {'sku': 'ali-1', 'price': 2499}], 'count': 2}
{'data': [{'sku': 'ali-3', 'stock': 0}, {'sku': 'ali-1', 'stock': 3}, {'sku': 'ali-4', 'stock': 8}], 'count': 3}
400 cannot sort by price;DROP TABLE products; use one of ['price', 'stock']
422 (limit is capped at 50)`;
const PY_VERSIONING = String.raw`# 6. Versioning and evolution: add freely, never remove or rename under a live version; announce the end
from fastapi import APIRouter, FastAPI, Response
from fastapi.testclient import TestClient

app = FastAPI()
v1, v2 = APIRouter(prefix='/v1'), APIRouter(prefix='/v2')
PRODUCT = {'sku': 'ali-1', 'title': 'Wireless mouse M200', 'price': 2499}

@v1.get('/products/{sku}')
def v1_product(sku: str, response: Response):
    response.headers['Deprecation'] = '@1796083200'                    # RFC 9745: deprecated since this time
    response.headers['Sunset'] = 'Tue, 30 Jun 2027 00:00:00 GMT'        # RFC 8594: stops working after this
    response.headers['Link'] = '</v2/products/ali-1>; rel="successor-version"'
    return {**PRODUCT, 'rating': 4.6}                                  # added a field: safe, old clients ignore it

@v2.get('/products/{sku}')
def v2_product(sku: str):                                             # price changed shape: a breaking change
    return {'sku': sku, 'title': PRODUCT['title'], 'price': {'amount': 2499, 'currency': 'PKR'}}

app.include_router(v1); app.include_router(v2)
c = TestClient(app)

def old_client(body):                     # written for v1 before rating existed; a tolerant reader
    return f"{body['title']} costs {body['price']} rupees"

r = c.get('/v1/products/ali-1')
print('v1 body     :', r.json())
print('old client  :', old_client(r.json()), '(the new rating field did no harm)')
print('headers     :', {k: r.headers[k] for k in ('deprecation', 'sunset')})
print('old client v2 :', old_client(c.get('/v2/products/ali-1').json()))
print('              -> no error, just a wrong page for the user; that is why v2 is a new version')
print('safe changes    : new endpoint, new optional field, new optional query parameter')
print('breaking changes: remove or rename a field, change a type, make a field required, change a status code')`;
const OUT_VERSIONING = String.raw`v1 body     : {'sku': 'ali-1', 'title': 'Wireless mouse M200', 'price': 2499, 'rating': 4.6}
old client  : Wireless mouse M200 costs 2499 rupees (the new rating field did no harm)
headers     : {'deprecation': '@1796083200', 'sunset': 'Tue, 30 Jun 2027 00:00:00 GMT'}
old client v2 : Wireless mouse M200 costs {'amount': 2499, 'currency': 'PKR'} rupees
              -> no error, just a wrong page for the user; that is why v2 is a new version
safe changes    : new endpoint, new optional field, new optional query parameter
breaking changes: remove or rename a field, change a type, make a field required, change a status code`;
const PY_ETAGS = String.raw`# 7. Caching and conditional requests: ETag + If-None-Match saves bytes, ETag + If-Match stops lost updates
import hashlib, json
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

app = FastAPI()
prompt = {'name': 'support-bot', 'text': 'You are a polite shop assistant.', 'version': 1}

def etag(obj):
    return '"' + hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12] + '"'

@app.get('/prompts/support-bot')
def get_prompt(if_none_match: str | None = Header(None)):
    tag = etag(prompt)
    if if_none_match == tag:
        return Response(status_code=304, headers={'ETag': tag})          # you already have it: no body
    return JSONResponse(prompt, headers={'ETag': tag, 'Cache-Control': 'private, max-age=60'})

@app.put('/prompts/support-bot')
async def put_prompt(request: Request, if_match: str | None = Header(None)):
    if if_match is None:
        return JSONResponse({'title': 'send If-Match with the ETag you edited'}, status_code=428)
    if if_match != etag(prompt):
        return JSONResponse({'title': 'someone changed it since you read it'}, status_code=412)
    prompt.update(await request.json(), version=prompt['version'] + 1)
    return JSONResponse(prompt, headers={'ETag': etag(prompt)})

c = TestClient(app)
r = c.get('/prompts/support-bot'); tag = r.headers['etag']
print('first GET  ->', r.status_code, len(r.content), 'bytes | ETag', tag, '|', r.headers['cache-control'])
r = c.get('/prompts/support-bot', headers={'If-None-Match': tag})
print('second GET ->', r.status_code, len(r.content), 'bytes')
ali = c.put('/prompts/support-bot', json={'text': 'Answer in Urdu or English.'}, headers={'If-Match': tag})
print('Ali saves  ->', ali.status_code, 'version', ali.json()['version'])
sara = c.put('/prompts/support-bot', json={'text': 'Be brief.'}, headers={'If-Match': tag})
print('Sara saves with the old ETag ->', sara.status_code, sara.json()['title'])
print('no If-Match ->', c.put('/prompts/support-bot', json={'text': 'x'}).status_code)
print('text now   :', prompt['text'])`;
const OUT_ETAGS = String.raw`first GET  -> 200 76 bytes | ETag "4ba69595f07b" | private, max-age=60
second GET -> 304 0 bytes
Ali saves  -> 200 version 2
Sara saves with the old ETag -> 412 someone changed it since you read it
no If-Match -> 428
text now   : Answer in Urdu or English.`;
const PY_LIMITS = String.raw`# 8. Rate limits: 429 + Retry-After, and quota headers (IETF RateLimit fields, draft 12, Nov 2026)
from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

app = FastAPI()
LIMIT_REQ, LIMIT_TOK, WINDOW = 5, 3000, 60
usage = {}                                   # key -> [requests, tokens] in this window; Redis INCR + EXPIRE in production

def tokens_of(body):                         # LLM APIs limit tokens too: one huge prompt costs like many small ones
    return len(body['prompt']) // 4 + body.get('max_tokens', 256)

@app.post('/v1/generate')
def generate(body: dict, x_api_key: str = Header()):
    used = usage.setdefault(x_api_key, [0, 0])
    cost = tokens_of(body)
    if used[0] + 1 > LIMIT_REQ or used[1] + cost > LIMIT_TOK:
        return JSONResponse({'title': 'rate limit reached', 'status': 429}, status_code=429,
                            headers={'Retry-After': '42',
                                     'RateLimit-Policy': f'"req";q={LIMIT_REQ};w={WINDOW}, "tok";q={LIMIT_TOK};w={WINDOW};qu="tokens"',
                                     'RateLimit': f'"req";a={LIMIT_REQ - used[0]}, "tok";a={LIMIT_TOK - used[1]}'})
    used[0] += 1; used[1] += cost
    return JSONResponse({'text': '...'}, headers={'RateLimit': f'"req";a={LIMIT_REQ - used[0]}, "tok";a={LIMIT_TOK - used[1]}'})

c = TestClient(app)
for i, mt in enumerate([256, 256, 2000, 256, 256], 1):
    r = c.post('/v1/generate', json={'prompt': 'Describe the M200 mouse' * 4, 'max_tokens': mt}, headers={'X-API-Key': 'key-ali'})
    print(f'call {i} max_tokens {mt:4} ->', r.status_code, '| RateLimit:', r.headers['ratelimit'],
          '| Retry-After:', r.headers.get('retry-after', '-'))
print('call 5 hit the token limit while 1 request was still left')
print('bilal has his own quota ->', c.post('/v1/generate', json={'prompt': 'hi'}, headers={'X-API-Key': 'key-bilal'}).status_code)`;
const OUT_LIMITS = String.raw`call 1 max_tokens  256 -> 200 | RateLimit: "req";a=4, "tok";a=2721 | Retry-After: -
call 2 max_tokens  256 -> 200 | RateLimit: "req";a=3, "tok";a=2442 | Retry-After: -
call 3 max_tokens 2000 -> 200 | RateLimit: "req";a=2, "tok";a=419 | Retry-After: -
call 4 max_tokens  256 -> 200 | RateLimit: "req";a=1, "tok";a=140 | Retry-After: -
call 5 max_tokens  256 -> 429 | RateLimit: "req";a=1, "tok";a=140 | Retry-After: 42
call 5 hit the token limit while 1 request was still left
bilal has his own quota -> 200`;
const PY_JOBS = String.raw`# 9. Long-running AI work: 202 Accepted + a job URL to poll (or a webhook), instead of holding the request open
import itertools, uuid
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient

app = FastAPI()
jobs = {}

@app.post('/v1/embedding-jobs', status_code=202)
def start_job(body: dict, response: Response):
    job_id = 'job_' + uuid.uuid4().hex[:8]
    # in real life: put the job on a queue (Background Jobs lesson); here the state moves on each poll
    jobs[job_id] = {'states': iter(['queued', 'running', 'running', 'succeeded']), 'docs': len(body['doc_ids'])}
    response.headers['Location'] = f'/v1/embedding-jobs/{job_id}'
    return {'id': job_id, 'status': 'queued'}

@app.get('/v1/embedding-jobs/{job_id}')
def job_status(job_id: str, response: Response):
    job = jobs[job_id]
    state = next(job['states'], 'succeeded')
    if state != 'succeeded':
        response.headers['Retry-After'] = '2'                       # tells the client how long to wait
        return {'id': job_id, 'status': state}
    return {'id': job_id, 'status': state, 'result': {'embedded': job['docs'], 'url': f'/v1/embedding-jobs/{job_id}/result'}}

c = TestClient(app)
r = c.post('/v1/embedding-jobs', json={'doc_ids': list(range(500))})
print('POST ->', r.status_code, r.json(), '| Location:', r.headers['location'])
for n in itertools.count(1):
    s = c.get(r.headers['location'])
    print(f'poll {n} ->', s.status_code, s.json()['status'], '| Retry-After:', s.headers.get('retry-after', '-'))
    if s.json()['status'] in ('succeeded', 'failed'):
        print('result:', s.json()['result'])
        break
print('a webhook flips it: the server POSTs to your URL when done; sign it so you can trust it')`;
const OUT_JOBS = String.raw`POST -> 202 {'id': 'job_8af06c91', 'status': 'queued'} | Location: /v1/embedding-jobs/job_8af06c91
poll 1 -> 200 queued | Retry-After: 2
poll 2 -> 200 running | Retry-After: 2
poll 3 -> 200 running | Retry-After: 2
poll 4 -> 200 succeeded | Retry-After: -
result: {'embedded': 500, 'url': '/v1/embedding-jobs/job_8af06c91/result'}
a webhook flips it: the server POSTs to your URL when done; sign it so you can trust it`;
const PY_CONTRACTS = String.raw`# 10. The contract: OpenAPI describes the API; diff old and new schemas to catch breaking changes before release
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

class ProductV1(BaseModel):
    sku: str
    title: str
    price: int

class ProductNext(BaseModel):          # a teammate's change: rename title -> name, add rating
    sku: str
    name: str
    price: int
    rating: float | None = None

def make(model):
    a = FastAPI(title='Shop API', version='1.0')
    @a.get('/v1/products/{sku}', response_model=model, operation_id='getProduct')
    def get(sku: str): ...
    return a.openapi()

old, new = make(ProductV1), make(ProductNext)
print('paths:', list(old['paths']), '| operationId:', old['paths']['/v1/products/{sku}']['get']['operationId'])

def fields(spec, name):
    s = spec['components']['schemas'][name]
    return set(s['properties']), set(s.get('required', []))

(of, orq), (nf, nrq) = fields(old, 'ProductV1'), fields(new, 'ProductNext')
print('removed fields :', sorted(of - nf), '-> BREAKING')
print('added fields   :', sorted(nf - of), '(adding to a response is safe)')
print('verdict        :', 'block the release, or ship it as /v2' if of - nf else 'safe')

app = FastAPI()
@app.get('/v1/products/{sku}', response_model=ProductV1)
def get(sku: str):
    return {'sku': sku, 'title': 'Wireless mouse M200', 'price': 2499, 'cost': 1700}

def test_product_contract():
    body = TestClient(app).get('/v1/products/ali-1').json()
    assert set(body) == {'sku', 'title', 'price'}           # cost must never leak
    assert isinstance(body['price'], int)

test_product_contract(); print('contract test  : passed')`;
const OUT_CONTRACTS = String.raw`paths: ['/v1/products/{sku}'] | operationId: getProduct
removed fields : ['title'] -> BREAKING
added fields   : ['name', 'rating'] (adding to a response is safe)
verdict        : block the release, or ship it as /v2
contract test  : passed`;
const REST_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Offset paging: 120,000 reviews, 50 per page. How many rows does the database read and skip for the last page?
pages = math.ceil(120_000 / 50)
print(f'P1 {pages} pages; last page offset {(pages - 1) * 50}: about {(pages - 1) * 50:,} rows skipped (a cursor skips none)')

# P2. A client retries a POST /orders up to 3 times after timeouts. Without an Idempotency-Key, how many orders at most?
print('P2 without a key: up to 4 orders (1 + 3 retries); with a key: 1 order, the retries are replays')

# P3. Quota: 60 requests and 40,000 tokens a minute. Each call is about 900 tokens. Which limit stops you first, and after how many calls?
by_req, by_tok = 60, 40_000 // 900
print(f'P3 requests allow {by_req}, tokens allow {by_tok}: the token limit stops you after {min(by_req, by_tok)} calls')

# P4. Polling a job that takes 50s with Retry-After 5: how many GETs (the last one sees succeeded)?
print(f'P4 {math.ceil(50 / 5)} polls (or 0 with a webhook)')

# P5. ETag saves: one gateway fetches a 12 KB prompt config 20,000 times a day; it and changes twice. Bytes sent with and without If-None-Match
full = 20_000 * 12
cond = 3 * 12                       # first fetch plus one after each change; 304s have no body
print(f'P5 without: {full / 1024:.0f} MB a day; with If-None-Match about {cond} KB plus empty 304s')`;
const REST_OUT_PRACTICE = String.raw`P1 2400 pages; last page offset 119950: about 119,950 rows skipped (a cursor skips none)
P2 without a key: up to 4 orders (1 + 3 retries); with a key: 1 order, the retries are replays
P3 requests allow 60, tokens allow 44: the token limit stops you after 44 calls
P4 10 polls (or 0 with a webhook)
P5 without: 234 MB a day; with If-None-Match about 36 KB plus empty 304s`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['resources and methods', PY_RESOURCES],
  ['status codes and Problem Details', PY_ERRORS],
  ['idempotency keys', PY_IDEMPOTENCY],
  ['offset and cursor pagination', PY_PAGINATION],
  ['filtering, sorting and fields', PY_FILTERING],
  ['versioning and deprecation', PY_VERSIONING],
  ['ETags and conditional requests', PY_ETAGS],
  ['rate limits', PY_LIMITS],
  ['202 jobs for long work', PY_JOBS],
  ['OpenAPI contracts', PY_CONTRACTS],
  ['practice: solutions', REST_PY_PRACTICE],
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

const REST_QA = [
  card('1. What makes an API RESTful, in practice?', 'URLs name resources with nouns, like /products and /products/ali-1, and HTTP methods say what to do: GET reads, POST creates, PUT replaces, PATCH changes part, DELETE removes (step 1). Status codes carry the outcome: 201 with a Location header for a create, 204 for a delete with no body, 404 when it does not exist. Requests are stateless: each one carries its own auth.'),
  card('2. What do safe and idempotent mean?', 'Safe means the method does not change anything, like GET. Idempotent means sending it many times has the same effect as once: GET, PUT and DELETE are; POST and PATCH are not (RFC 9110, step 1). This decides what clients and proxies may retry automatically. A retried POST can create a second order, which is why step 3 adds Idempotency-Key.'),
  card('3. How do you design error responses?', 'Use the right status code and one body format everywhere. Problem Details (RFC 9457) uses application/problem+json with type, title, status, detail and extra fields such as a list of field errors (step 2). Know the common codes: 400 bad syntax, 401 not authenticated, 403 not allowed, 404 not found, 409 conflict, 422 invalid, 429 too many, 500 your bug, 502/503/504 upstream or overloaded.'),
  card('4. How do you make POST safe to retry?', 'The client sends an Idempotency-Key header, a UUID per intended action (an IETF draft, version 09 in November 2026). The server stores the key with a fingerprint of the body and the response. A retry with the same key gets the stored response: three tries made one order (step 3). The same key with a different body gets 422, a key whose first request is still running gets 409, and a missing key gets 400. Keep keys for a set time, such as 24 hours.'),
  card('5. Offset or cursor pagination?', 'Offset (?offset=3&limit=3) is simple and allows jumping to a page, but pages shift when rows are added: review 8 showed twice (step 4), and a large offset makes the database read and skip all earlier rows. A cursor pages from the last item seen (WHERE id &lt; :before), so it has no repeats and uses the index. Make the cursor opaque and return next_cursor; use cursors for feeds and big tables.'),
  card('6. How do you add filtering and sorting safely?', 'Take them as query parameters, check every sort and field name against an allow-list, and cap the page size: sort=price;DROP TABLE got 400 and limit=1000 got 422 (step 5). Never put a client string into SQL. A fields parameter lets clients ask for only what they need, which matters on mobile.'),
  card('7. How do you version and change an API without breaking clients?', 'Additive changes are safe: a new endpoint, a new optional field or parameter, as the rating field showed (step 6). Removing or renaming a field, changing a type or a status code is breaking, so ship it as a new version such as /v2 and keep /v1 running. Announce the end with the Deprecation (RFC 9745) and Sunset (RFC 8594) headers and a link to the successor. Write clients as tolerant readers that ignore unknown fields.'),
  card('8. What are ETags used for?', 'An ETag is a version tag for a resource. With If-None-Match, an unchanged resource returns 304 with no body, which saves bandwidth (step 7). With If-Match on an update, the server rejects the write with 412 if the resource changed since the client read it, which prevents lost updates, and can return 428 when If-Match is missing. Cache-Control says who may cache and for how long.'),
  card('9. How do you rate limit an AI API?', 'Limit per API key, and for LLM endpoints limit tokens as well as requests, because one huge prompt costs like many small ones: call 5 got 429 for tokens while a request was still left (step 8). Return 429 with Retry-After, and tell clients their quota with headers; the IETF RateLimit-Policy and RateLimit fields (draft 12, November 2026) are one format. Keep counters in Redis so all servers share them.'),
  card('10. How do you design an endpoint for work that takes minutes?', 'Do not hold the request open. Return 202 Accepted with a job id and a Location URL, let the client poll it with the server sending Retry-After, and return the result or a result URL when it succeeds (step 9). Or call the client’s webhook when done, signed so they can trust it. Describe the API in OpenAPI, diff schemas before release to catch breaking changes, and add contract tests (step 10).'),
];

const REST_PRACTICE_CARDS = [
  card('P1. Offset cost', 'A table has 120,000 reviews and pages of 50. For the last page with offset paging, about how many rows does the database read and skip?'),
  card('P2. Retries', 'A mobile app retries POST /orders up to 3 times after timeouts. How many orders can be created at most without an Idempotency-Key, and with one?'),
  card('P3. Two limits', 'Your quota is 60 requests and 40,000 tokens a minute, and each call uses about 900 tokens. Which limit stops you first, and after how many calls?'),
  card('P4. Polling', 'A job takes 50 seconds and the server sends Retry-After: 5. How many status GETs does a polite client make? And with a webhook?'),
  card('P5. ETags', 'One gateway fetches a 12 KB prompt config 20,000 times a day and it changes twice. About how much data is sent without and with If-None-Match?'),
  card('Say it out loud', 'In one minute: “Design the REST API for an AI product-description service for sellers: resources, errors, retries, paging, limits and long jobs.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '14-rest-apis',
  code,
  factsTitle: 'REST APIs',
  factsFoot: 'A good REST API names resources with nouns, uses methods and status codes as HTTP defines them, returns one error format, lets clients retry POSTs safely with idempotency keys, pages with cursors, allow-lists filters and sorts, changes only by adding within a version, uses ETags for caching and safe updates, limits by requests and tokens, and answers long AI work with 202 and a job URL.',
  steps: [
  {
    label: 'Resources',
    title: 'Resources and methods: URLs name things, methods say what to do, status codes say what happened',
    kind: 'Concept',
    body: [
      'You already build REST APIs in Express. This lesson is about <strong>designing</strong> them well, which interviews test and AI products need: clients retry, models are slow, and mobile apps cannot be updated overnight. The examples use FastAPI, but every rule is plain HTTP.',
      'URLs are <strong>nouns</strong>: the collection /products and one item /products/ali-1, never /getProduct. <strong>POST</strong> creates and returns <strong>201</strong> with a <strong>Location</strong> header; <strong>DELETE</strong> returns <strong>204</strong> with an empty body; a later GET gives 404.',
      'RFC 9110 defines two properties. <strong>Safe</strong>: changes nothing (GET). <strong>Idempotent</strong>: doing it twice has the same effect as once (GET, PUT, DELETE). <strong>POST and PATCH are neither</strong>, so a blind retry can create a second order.',
    ],
    example: { title: 'Naming', steps: [
      'GET /products and GET /products/ali-1',
      'POST /products creates, 201 + Location',
      'PUT replaces, PATCH changes part',
      'GET /sellers/ali/orders for a child list',
    ] },
    note: { title: 'In practice', text: 'Actions that are not CRUD can still be nouns: POST /orders/42/cancellation or POST /v1/chat/completions. Keep nesting to one level; /sellers/ali/orders/42/items/3 is hard to use and hard to cache.' },
    plain: [
      { term: 'resource', means: 'A thing the API exposes.', everyday: 'A shelf or one box on it.', ai: '/products, /products/ali-1.' },
      { term: 'idempotent', means: 'Twice has the same effect as once.', everyday: 'Pressing a lift button again.', ai: 'PUT, DELETE, GET.' },
      { term: 'Location', means: 'Where the new thing lives.', everyday: 'The address on a receipt.', ai: '201 + Location: /products/ali-2.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Create', value: '201 + Location' },
      { label: 'Delete', value: '204, empty body' },
      { label: 'Idempotent', value: 'GET, PUT, DELETE' },
      { label: 'Not idempotent', value: 'POST, PATCH', hot: true },
    ],
    view: () => row(
      table({ title: 'method properties (RFC 9110)', cols: ['safe', 'idempotent'],
        rows: [['yes', 'yes'], ['no', 'yes'], ['no', 'yes'], ['no', 'no'], ['no', 'no']],
        lead: (i) => ['GET', 'PUT', 'DELETE', 'POST', 'PATCH'][i], rowTone: (i) => (i >= 3 ? 'drop' : 'keep') }),
      col(codeBox(PY_RESOURCES, 'python', 'resources.py'), output(OUT_RESOURCES, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'keep' : i >= 9 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Errors',
    title: 'Status codes and errors: the right code, and one error body everywhere (Problem Details, RFC 9457)',
    kind: 'Step',
    body: [
      'Clients decide what to do from the <strong>status code</strong>, so pick it carefully. <strong>401</strong> means “who are you?” (no or bad credentials); <strong>403</strong> means “I know you, but you cannot”. <strong>400</strong> is broken syntax; <strong>422</strong> is well-formed but invalid.',
      'Give every error <strong>the same shape</strong>. <strong>Problem Details</strong> (RFC 9457) uses the media type <strong>application/problem+json</strong> with type, title, status and detail, plus your own fields: here a list of field errors, so the React form can show each one.',
      'For AI services, the 5xx family matters: <strong>502</strong> the model provider returned junk, <strong>503</strong> overloaded or retrying, <strong>504</strong> the provider timed out. These tell clients a retry may work, unlike a 4xx.',
    ],
    example: { title: 'One error handler', steps: [
      'Map HTTPException to problem+json',
      'Map validation errors to 422 with fields',
      'Map provider failures to 502, 503, 504',
      'Log the details, return a short message',
    ] },
    note: { title: 'In practice', text: 'In Express this is one error middleware at the end: (err, req, res, next) => res.status(...).type(\'application/problem+json\').json(...). Never send stack traces or provider error bodies to clients; they can contain keys and prompts.' },
    plain: [
      { term: '401 vs 403', means: 'Not signed in, or not allowed.', everyday: 'No badge, or wrong floor.', ai: 'Missing key or limited key.' },
      { term: '422', means: 'Understood, but invalid.', everyday: 'Form filled in wrongly.', ai: 'max_tokens over 1024.' },
      { term: 'problem+json', means: 'A standard error body.', everyday: 'One complaint form for every desk.', ai: 'type, title, status, detail.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Invalid body', value: '422, 2 fields' },
      { label: 'No key', value: '401' },
      { label: 'Wrong key', value: '403' },
      { label: 'Format', value: 'RFC 9457', hot: true },
    ],
    view: () => row(
      table({ title: 'which code?', cols: ['meaning'],
        rows: [['broken syntax'], ['who are you?'], ['you cannot'], ['clashes with current state'], ['understood but invalid'], ['too many requests'], ['upstream failed or overloaded']],
        lead: (i) => ['400', '401', '403', '409', '422', '429', '502 / 503 / 504'][i], rowTone: (i) => (i === 6 ? 'hot' : '') }),
      col(codeBox(PY_ERRORS, 'python', 'errors.py'), output(OUT_ERRORS, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 || i === 3 ? 'keep' : i === 4 || i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Idempotency',
    title: 'Idempotency keys: a retried POST returns the first result instead of creating a second order',
    kind: 'Step',
    body: [
      'Networks drop responses, so clients retry. If the first POST /orders <strong>did</strong> succeed, a retry creates a <strong>second order</strong> or a second charge. The fix used by Stripe and others is an <strong>Idempotency-Key</strong> header, now an IETF draft (version 09, November 2026).',
      'The client makes <strong>one UUID per intended order</strong>. The server stores the key, a <strong>fingerprint</strong> of the body and the response. Three tries with the same key gave the <strong>same order id 1</strong>, the later ones marked Idempotent-Replayed, and only 1 order was created.',
      'The draft’s rules: missing key <strong>400</strong>; same key with a different body <strong>422</strong>; same key while the first is still running <strong>409</strong>. Keep keys for a published time, like 24 hours, in Redis.',
    ],
    example: { title: 'Server steps', steps: [
      'No key: 400',
      'Known key, still running: 409',
      'Known key, other body: 422',
      'Known key, done: replay the stored response',
    ] },
    note: { title: 'In practice', text: 'Mark the key as processing before the work and store the result after, in the same transaction as the order if you can. For LLM endpoints, keys stop a retried request from paying for the same generation twice.' },
    plain: [
      { term: 'Idempotency-Key', means: 'A client id for one intended action.', everyday: 'A ticket number for one order.', ai: 'A UUID per checkout.' },
      { term: 'fingerprint', means: 'A hash of the request body.', everyday: 'Checking it is the same order slip.', ai: 'sha256 of the JSON.' },
      { term: 'replay', means: 'Send back the stored response.', everyday: 'Handing over the same receipt again.', ai: 'Idempotent-Replayed: true.' },
    ],
    lines: part(3),
    facts: [
      { label: '3 tries, 1 key', value: '1 order', hot: true },
      { label: 'No key', value: '400' },
      { label: 'Other body', value: '422' },
      { label: 'Still running', value: '409' },
    ],
    view: () => row(
      table({ title: 'POST /orders', cols: ['status', 'result'],
        rows: [['400', 'key required'], ['201', 'order 1 created'], ['201', 'order 1 replayed'], ['422', 'key used with another body'], ['409', 'first still running']],
        lead: (i) => ['no key', 'try 1', 'tries 2 and 3', 'same key, qty 9', 'busy key'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 || i === 3 ? 'drop' : '') }),
      col(codeBox(PY_IDEMPOTENCY, 'python', 'idempotency.py'), output(OUT_IDEMPOTENCY, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'keep' : i === 4 ? 'drop' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Pagination',
    title: 'Pagination: offset pages shift when data changes; a cursor continues from the last item seen',
    kind: 'Step',
    body: [
      '<strong>Offset</strong> paging (?offset=3&amp;limit=3) is what most people build first. A new review arrived between page 1 and page 2, everything moved down one place, and <strong>review 8 showed twice</strong>. Deletes make items get skipped instead.',
      '<strong>Cursor</strong> paging remembers the last item: WHERE id &lt; 8 ORDER BY id DESC. Page 2 was [7, 6, 5] with no repeats. The server returns <strong>next_cursor</strong>, an <strong>opaque</strong> string the client sends back unchanged, so you can change what is inside later.',
      'Offset is also slow on big tables: offset 119,950 makes the database read and throw away 119,950 rows. A cursor uses the index. Offset is still fine for small admin tables where users jump to page 7.',
    ],
    example: { title: 'Cursor response', steps: [
      'data: the page of items',
      'next_cursor: null on the last page',
      'Cursor = encoded last sort key and id',
      'Sort by a unique key, or add id as a tie-breaker',
    ] },
    note: { title: 'In practice', text: 'For “newest first” feeds, sort by (created_at, id) so two rows with the same time keep a stable order. In MongoDB the same idea is find({_id: {$lt: lastId}}).sort({_id: -1}).limit(n).' },
    plain: [
      { term: 'offset', means: 'Skip N rows, then take a page.', everyday: 'Count 30 books from the top.', ai: '?offset=30&limit=10.' },
      { term: 'cursor', means: 'Continue after the last item seen.', everyday: 'A bookmark.', ai: 'WHERE id < :before.' },
      { term: 'opaque', means: 'Clients must not read or build it.', everyday: 'A sealed ticket.', ai: 'Base64 of the last key.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Offset page 2', value: '[8, 7, 6]' },
      { label: 'Repeated', value: 'review 8', hot: true },
      { label: 'Cursor page 2', value: '[7, 6, 5]' },
      { label: 'Big offsets', value: 'read and skip rows' },
    ],
    view: () => row(
      table({ title: 'a new review arrives between pages', cols: ['page 1', 'page 2'],
        rows: [['10, 9, 8', '8, 7, 6'], ['10, 9, 8', '7, 6, 5']],
        lead: (i) => ['offset', 'cursor'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_PAGINATION, 'python', 'pagination.py'), output(OUT_PAGINATION, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Filtering',
    title: 'Filtering, sorting and fields: query parameters checked against allow-lists, with a capped page size',
    kind: 'Step',
    body: [
      'Filters are query parameters on the collection: ?category=mouse&amp;in_stock=true. Sorting uses a field name, with a minus for descending: <strong>sort=-price</strong>. A <strong>fields</strong> parameter returns only what the client asks for, which helps mobile apps.',
      '<strong>Check every name against an allow-list.</strong> sort=price;DROP TABLE products was rejected with <strong>400</strong> and a list of the allowed fields. Building ORDER BY or a MongoDB sort from raw client text is an injection hole.',
      '<strong>Cap the page size</strong>: limit=1000 got <strong>422</strong>, because limit is at most 50. Without a cap, one request can read your whole table or send a huge context to an LLM.',
    ],
    example: { title: 'A search URL', steps: [
      '/products?category=mouse',
      '&in_stock=true&sort=-price',
      '&fields=sku,price&limit=20',
      'unknown sort or field: 400',
    ] },
    note: { title: 'In practice', text: 'For complex search, a POST /products/search with a JSON body is fine; it is not a sin against REST. Return count only when it is cheap; counting millions of rows on every page is slow.' },
    plain: [
      { term: 'allow-list', means: 'Only names you approved are accepted.', everyday: 'A guest list at the door.', ai: 'SORTABLE = {price, stock}.' },
      { term: 'sparse fields', means: 'Return only requested fields.', everyday: 'Asking for just the price.', ai: '?fields=sku,price.' },
      { term: 'page cap', means: 'A maximum limit.', everyday: 'Ten items per trolley.', ai: 'le=50.' },
    ],
    lines: part(5),
    facts: [
      { label: 'mouse, in stock', value: 'ali-4, ali-1' },
      { label: 'Bad sort', value: '400', hot: true },
      { label: 'limit=1000', value: '422' },
      { label: 'Max page', value: '50' },
    ],
    view: () => row(
      table({ title: 'requests', cols: ['result'],
        rows: [['ali-4 3999, ali-1 2499'], ['ali-3, ali-1, ali-4 by stock'], ['400, not allowed'], ['422, over 50']],
        lead: (i) => ['mouse, in stock, -price', 'min_price 1000, sort stock', 'sort=price;DROP TABLE', 'limit=1000'][i], rowTone: (i) => (i >= 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_FILTERING, 'python', 'filtering.py'), output(OUT_FILTERING, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i >= 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Versioning',
    title: 'Versioning: add freely, never remove or rename in a live version, and announce when the old one ends',
    kind: 'Step',
    body: [
      '<strong>Adding</strong> is safe: v1 gained a rating field and the old client still printed “costs 2499 rupees”. That works because good clients are <strong>tolerant readers</strong> that ignore fields they do not know.',
      'Changing price to an object is <strong>breaking</strong>. The old client did not crash: it showed “costs {\'amount\': 2499 ...} rupees” to a user, which is worse. So the change ships as <strong>/v2</strong> while /v1 keeps working.',
      'Tell clients the old version is ending: <strong>Deprecation</strong> (RFC 9745) says since when, <strong>Sunset</strong> (RFC 8594) says when it stops, and a Link header points to the successor. Watch your logs for who still calls v1.',
    ],
    example: { title: 'Change checklist', steps: [
      'New endpoint or optional field: ship it',
      'Rename or remove: new version',
      'Add Deprecation and Sunset to the old one',
      'Contact the clients still calling it',
    ] },
    note: { title: 'In practice', text: 'URL versions (/v1) are the most common and easiest to route and cache; header or date-based versions are also used. Mobile apps stay on old versions for months, so keep the old one running longer than you think.' },
    plain: [
      { term: 'breaking change', means: 'A change that can break old clients.', everyday: 'Moving the door handle.', ai: 'Renaming title to name.' },
      { term: 'tolerant reader', means: 'Ignores unknown fields.', everyday: 'Skipping a new line on the menu.', ai: 'Reads only what it needs.' },
      { term: 'Sunset', means: 'When the old API stops.', everyday: 'The closing date on a sign.', ai: 'Sunset: Tue, 30 Jun 2027.' },
    ],
    lines: part(6),
    facts: [
      { label: 'New field', value: 'safe' },
      { label: 'Type change', value: 'breaking', hot: true },
      { label: 'Deprecation', value: 'RFC 9745' },
      { label: 'Sunset', value: 'RFC 8594' },
    ],
    view: () => row(
      table({ title: 'is it breaking?', cols: ['verdict'],
        rows: [['safe'], ['safe'], ['breaking'], ['breaking'], ['breaking']],
        lead: (i) => ['new endpoint', 'new optional field', 'rename or remove a field', 'change a type', 'make a field required'][i], rowTone: (i) => (i < 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_VERSIONING, 'python', 'versioning.py'), output(OUT_VERSIONING, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 || i === 4 ? 'drop' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'ETags',
    title: 'Caching and conditional requests: ETags save bandwidth with 304 and stop lost updates with 412',
    kind: 'Step',
    body: [
      'An <strong>ETag</strong> is a version tag for a resource. When the client sends it back in <strong>If-None-Match</strong> and nothing changed, the server answers <strong>304 Not Modified</strong> with <strong>0 bytes</strong> instead of 76. <strong>Cache-Control</strong> says who may cache it and for how long.',
      'ETags also protect writes. Ali and Sara both read the support-bot prompt. Ali saved first with <strong>If-Match</strong>; Sara’s save with the old ETag got <strong>412 Precondition Failed</strong> instead of silently wiping out Ali’s change. This is <strong>optimistic concurrency</strong>.',
      'A server can require it: a PUT with <strong>no If-Match</strong> got <strong>428 Precondition Required</strong>. That matters for shared things like prompts, settings and documents that several people or agents edit.',
    ],
    example: { title: 'Safe edit flow', steps: [
      'GET: body + ETag',
      'Edit in the app',
      'PUT with If-Match: that ETag',
      '412: reload, merge, try again',
    ] },
    note: { title: 'In practice', text: 'Mark personal data private in Cache-Control so shared caches never store it. Express sends weak ETags for you; checking If-Match before an update is still your job.' },
    plain: [
      { term: 'ETag', means: 'A version tag of a resource.', everyday: 'An edition number on a book.', ai: 'A hash of the JSON.' },
      { term: '304', means: 'Unchanged, use your copy.', everyday: '“Same as last time.”', ai: 'No body sent.' },
      { term: '412', means: 'It changed since you read it.', everyday: 'Someone edited the form first.', ai: 'Lost update prevented.' },
    ],
    lines: part(7),
    facts: [
      { label: 'First GET', value: '200, 76 bytes' },
      { label: 'Unchanged', value: '304, 0 bytes' },
      { label: 'Stale save', value: '412', hot: true },
      { label: 'No If-Match', value: '428' },
    ],
    view: () => row(
      table({ title: 'two editors, one prompt', cols: ['status'],
        rows: [['200, version 2'], ['412, rejected'], ['428, rejected']],
        lead: (i) => ['Ali saves with the current ETag', 'Sara saves with the old ETag', 'save with no If-Match'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_ETAGS, 'python', 'etags.py'), output(OUT_ETAGS, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : i === 3 || i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Rate limits',
    title: 'Rate limits: 429 with Retry-After, per key, and for LLM endpoints count tokens, not only requests',
    kind: 'Step',
    body: [
      'Rate limits protect your servers and your LLM bill. Count <strong>per API key</strong>: Bilal still got 200 while Ali was limited. When over, return <strong>429 Too Many Requests</strong> with <strong>Retry-After</strong> so clients know how long to wait.',
      'LLM providers limit <strong>tokens</strong> as well as requests, because one 2000-token call costs like many small ones. Call 3 used most of Ali’s tokens, and <strong>call 5 got 429 for tokens while 1 request was still left</strong>.',
      'Tell clients their quota on every response. The IETF <strong>RateLimit-Policy</strong> and <strong>RateLimit</strong> fields (draft 12, November 2026) are one format: "tok";a=140 means 140 tokens available. Many APIs use their own X-RateLimit-* headers instead.',
    ],
    example: { title: 'Limit design', steps: [
      'Key: API key or user, not only IP',
      'Count requests and tokens',
      'Shared counter in Redis',
      '429 + Retry-After + quota headers',
    ] },
    note: { title: 'In practice', text: 'Estimate tokens before the call to reserve quota, then correct it with the real usage the provider returns. Give each plan its own limits; that is how API products charge more for more.' },
    plain: [
      { term: '429', means: 'Too many requests.', everyday: '“Please wait your turn.”', ai: 'Over quota.' },
      { term: 'Retry-After', means: 'Seconds to wait.', everyday: '“Come back in 5 minutes.”', ai: 'Retry-After: 42.' },
      { term: 'token quota', means: 'A limit on model tokens.', everyday: 'A data cap, not a call count.', ai: '40,000 tokens a minute.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Call 3', value: '2000 max_tokens' },
      { label: 'Call 5', value: '429 on tokens', hot: true },
      { label: 'Requests left', value: '1' },
      { label: 'Other key', value: '200' },
    ],
    view: () => row(
      table({ title: 'Ali: 5 requests, 3000 tokens a minute', cols: ['status', 'tokens left'],
        rows: [['200', '2721'], ['200', '2442'], ['200', '419'], ['200', '140'], ['429', '140']],
        lead: (i) => ['call 1', 'call 2', 'call 3 (2000)', 'call 4', 'call 5'][i], rowTone: (i) => (i === 4 ? 'drop' : i === 2 ? 'hot' : '') }),
      col(codeBox(PY_LIMITS, 'python', 'rate_limits.py'), output(OUT_LIMITS, { title: 'Output', tone: (i) => (i === 4 || i === 5 ? 'drop' : i === 6 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Long jobs',
    title: 'Long-running AI work: return 202 Accepted with a job URL, then let the client poll or get a webhook',
    kind: 'Step',
    body: [
      'Embedding 500 documents or generating a video takes minutes. Holding the HTTP request open that long breaks on proxies, mobile networks and load balancers, and ties up a worker. Instead, answer at once with <strong>202 Accepted</strong>, a job id and a <strong>Location</strong> header.',
      'The client <strong>polls</strong> the job URL. While it runs, the server answers <strong>queued</strong> or <strong>running</strong> with <strong>Retry-After: 2</strong>. On the fourth poll it was <strong>succeeded</strong>, with the result: 500 documents embedded and a result URL.',
      'A <strong>webhook</strong> turns it around: the server POSTs to the client’s URL when the job ends, so nobody polls. Sign webhooks with an HMAC of the body so the receiver can trust them, and still offer polling as a fallback.',
    ],
    example: { title: 'Job resource', steps: [
      'POST /v1/embedding-jobs: 202 + Location',
      'GET the job: status + Retry-After',
      'succeeded: result or result URL',
      'failed: a problem+json error inside',
    ] },
    note: { title: 'In practice', text: 'OpenAI’s and Anthropic’s batch APIs work this way: create a batch, check its status, download results. The Background Jobs lesson builds the queue and workers that run these jobs.' },
    plain: [
      { term: '202 Accepted', means: 'Started, not finished.', everyday: 'A dry-cleaning ticket.', ai: 'Job created.' },
      { term: 'polling', means: 'Asking for status again and again.', everyday: '“Is it ready yet?”', ai: 'GET /jobs/id.' },
      { term: 'webhook', means: 'The server calls you when done.', everyday: '“We will phone you.”', ai: 'Signed POST to your URL.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Start', value: '202 + Location' },
      { label: 'Polls', value: '4', hot: true },
      { label: 'While running', value: 'Retry-After: 2' },
      { label: 'Result', value: '500 embedded' },
    ],
    view: () => row(
      table({ title: 'one embedding job', cols: ['status'],
        rows: [['202 queued'], ['queued'], ['running'], ['running'], ['succeeded, 500 embedded']],
        lead: (i) => ['POST', 'poll 1', 'poll 2', 'poll 3', 'poll 4'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_JOBS, 'python', 'jobs.py'), output(OUT_JOBS, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 4 || i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Contracts',
    title: 'The contract: OpenAPI describes the API, a schema diff catches breaking changes, and tests guard the shape',
    kind: 'Step',
    body: [
      '<strong>OpenAPI</strong> is the machine-readable description of your API. FastAPI makes it from your code; in Express you write it or generate it. Clients, SDKs, mock servers and LLM tool definitions can all be built from it, and <strong>operationId</strong> names each operation.',
      '<strong>Diff the old and new schema before release.</strong> A teammate renamed title to name: the diff found title removed and flagged it <strong>BREAKING</strong>, so it should ship as /v2 or not at all. Tools like oasdiff do this in CI.',
      'A <strong>contract test</strong> checks the response shape: exactly sku, title and price, so the internal cost field can never leak. It passed because response_model filtered cost out.',
    ],
    example: { title: 'Before each release', steps: [
      'Export openapi.json',
      'Diff it against the released one',
      'Breaking? New version or stop',
      'Contract tests in CI',
    ] },
    note: { title: 'Interview tip', text: 'For an API design question, walk through: resources and methods, status codes and one error format, idempotency keys for POSTs, cursor pagination, allow-listed filters, versioning and deprecation, ETags, rate limits by requests and tokens, 202 jobs for slow AI work, auth, and an OpenAPI contract. Mention one number from each, like 3 retries making 1 order or the token limit hitting first.' },
    plain: [
      { term: 'OpenAPI', means: 'A machine-readable API description.', everyday: 'The shop’s printed catalogue.', ai: '/openapi.json.' },
      { term: 'schema diff', means: 'Compare two API descriptions.', everyday: 'Spotting changes between editions.', ai: 'oasdiff in CI.' },
      { term: 'contract test', means: 'Checks the response shape.', everyday: 'Checking every box has the label.', ai: 'set(body) == {...}.' },
    ],
    lines: part(10),
    facts: [
      { label: 'operationId', value: 'getProduct' },
      { label: 'Removed', value: 'title, BREAKING', hot: true },
      { label: 'Added', value: 'name, rating' },
      { label: 'Contract test', value: 'passed' },
    ],
    view: () => row(
      col(
        table({ title: 'design checklist', cols: ['choice'],
          rows: [['problem+json, right codes'], ['Idempotency-Key'], ['cursor'], ['/v1, add only'], ['requests and tokens'], ['202 + job URL']],
          lead: (i) => ['errors', 'POST retries', 'paging', 'changes', 'limits', 'slow work'][i] }),
        callout('Name resources with nouns, return one error format, make POSTs safe to retry, page with cursors, allow-list filters, only add within a version, use ETags, limit by tokens too, answer slow AI work with 202, and keep an OpenAPI contract with a diff and tests.', 'hot'),
      ),
      col(codeBox(PY_CONTRACTS, 'python', 'contracts.py'), output(OUT_CONTRACTS, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about REST APIs',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 4, 5 and 9 come up most: safe and idempotent methods, idempotency keys, cursor pagination, and rate limiting. API design questions usually start with “design the API for ...”, so practise question 10 out loud too.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe an AI API you would ship: resource names, problem+json errors, Idempotency-Key on paid POSTs, cursor paging, a /v1 prefix with deprecation headers, ETags on shared prompts, token-based rate limits, 202 jobs for batch work, and an OpenAPI diff in CI.' },
    view: () => row(col(...REST_QA.slice(0, 5)), col(...REST_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is offset cost; 2 is retries; 3 is two limits; 4 is polling; 5 is ETags.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Design and build a small REST API for AI product descriptions: /v1/products and /v1/description-jobs, problem+json errors, Idempotency-Key on POST, cursor pagination, allow-listed sort and fields, ETag and If-Match on PUT, a requests-and-tokens rate limit, and 202 jobs with polling. Export openapi.json, change a field, and write a script that flags the breaking change.' },
    lines: part(11),
    view: () => row(
      col(...REST_PRACTICE_CARDS),
      col(
        codeBox(REST_PY_PRACTICE, 'python', 'practice.py'),
        output(REST_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
