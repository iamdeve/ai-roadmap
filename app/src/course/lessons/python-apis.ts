// 03 · Python APIs: calling a model API from Python. Request and response,
// the four parts of a request, GET with query parameters, JSON and dicts,
// API keys in the environment, POST a chat request, status codes, timeouts,
// retries with backoff, streaming, and many calls at once with httpx.
//
// Every output below is real: a tiny fake "model API" (FastAPI 0.118 +
// uvicorn 0.25) ran on 127.0.0.1:8765, and these scripts called it with
// requests 2.31 and httpx 0.28 on Python 3.11. No outside network was used.
// The fake server counts words as "tokens" and writes one word every 0.2 s.
// Added for interview readiness: safe retries (idempotency keys and which
// HTTP methods are safe to repeat), requests.Session connection reuse,
// validating replies with pydantic, 10 interview questions and 5 practice
// exercises. Those ran against a second fake server on the same port
// (FastAPI 0.168, uvicorn 0.57) with requests 2.34, httpx 0.29 and
// pydantic 2.14 on Python 3.13.

import { esc } from '../../engine/measure';
import type { Lesson } from '../types';
import { arrow, callout, code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- code panel
const parts: [string, string][] = [
  ['# 1 call an API: send a request, get a response', `import requests
r = requests.get("http://127.0.0.1:8765/health")
r.status_code              # 200
r.text                     # '{"status":"ok"}'`],
  ['# 2 a request: method, URL, headers, body', `r = requests.post(
    "http://127.0.0.1:8765/v1/chat",
    headers={"Authorization": "Bearer demo-key-main"},
    json={"model": "tiny-1",
          "messages": [{"role": "user", "content": "Hi"}]},
)`],
  ['# 3 GET with query parameters', `BASE = "http://127.0.0.1:8765"
r = requests.get(f"{BASE}/v1/models",
                 params={"family": "tiny", "limit": 2})
r.url        # ...?family=tiny&limit=2`],
  ['# 4 JSON text <-> Python dict', `import json
models = r.json()          # JSON text -> dict
models["data"][0]["id"]    # 'tiny-1'
json.dumps({"stream": False})   # '{"stream": false}'`],
  ['# 5 the key lives in .env, never in code', `import os
from dotenv import load_dotenv
load_dotenv()              # .env -> os.environ
KEY = os.environ["MODEL_API_KEY"]
HEADERS = {"Authorization": f"Bearer {KEY}"}`],
  ['# 6 POST a chat request', `payload = {"model": "tiny-1", "messages": [
  {"role": "system", "content": "Answer in one sentence."},
  {"role": "user", "content": "What is the capital of France?"},
]}
r = requests.post(f"{BASE}/v1/chat",
                  headers=HEADERS, json=payload)
data = r.json()
data["reply"]["content"]   # 'The capital of France is Paris.'
data["usage"]              # {'input_tokens': 10, 'output_tokens': 6}`],
  ['# 7 check the status code before you read', `if not r.ok:                # ok: status below 400
    print(r.status_code, r.text)
r.raise_for_status()        # HTTPError on 4xx / 5xx`],
  ['# 8 never wait forever: set a timeout', `r = requests.post(f"{BASE}/v1/chat", headers=HEADERS,
                  json=payload, timeout=10)   # seconds`],
  ['# 9 429 = too fast: retry with backoff', `import time
for attempt in range(4):
    r = requests.post(f"{BASE}/v1/chat", headers=HEADERS,
                      json=payload, timeout=10)
    if r.status_code != 429:
        break
    time.sleep(2 ** attempt)    # 1, 2, 4, 8 s`],
  ['# 10 retry a POST safely: an idempotency key', `import uuid
headers = {**HEADERS, "Idempotency-Key": str(uuid.uuid4())}
for attempt in range(3):           # same key on every try
    try:
        r = requests.post(f"{BASE}/v1/jobs", headers=headers,
                          json={"model": "tiny-1"}, timeout=1)
        break
    except requests.Timeout:
        pass                       # the job may exist already`],
  ['# 11 stream: read the reply while it is written', `with requests.post(f"{BASE}/v1/chat", headers=HEADERS,
                   json={**payload, "stream": True},
                   stream=True, timeout=10) as r:
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("data: "):
            print(line)`],
  ['# 12 many calls at once: httpx + asyncio', `import asyncio, httpx

async def ask(client, body):
    r = await client.post("/v1/chat", json=body)
    return r.json()["reply"]["content"]

async def main(bodies):
    async with httpx.AsyncClient(base_url=BASE,
            headers=HEADERS, timeout=10) as client:
        jobs = [ask(client, b) for b in bodies]
        return await asyncio.gather(*jobs)`],
  ['# 13 reuse one connection: requests.Session', `with requests.Session() as s:
    s.headers.update(HEADERS)      # set once
    for _ in range(200):
        s.get(f"{BASE}/health", timeout=5)   # 1 connection`],
  ['# 14 check the reply\'s shape: pydantic', `from pydantic import BaseModel, ValidationError

class Message(BaseModel):
    role: str
    content: str

class Usage(BaseModel):
    input_tokens: int
    output_tokens: int

class ChatReply(BaseModel):
    id: str
    reply: Message
    usage: Usage

chat = ChatReply.model_validate(r.json())   # or ValidationError`],
  ['# 15 practice: pages, Retry-After, a semaphore, jitter, validation', `import asyncio, random, time
import httpx, requests
from pydantic import BaseModel, ValidationError
from api import BASE, HEADERS

# P1 page through every file with a cursor
cursor, names, pages = None, [], 0
while True:
    r = requests.get(f"{BASE}/v1/files", headers=HEADERS, timeout=5,
                     params={"limit": 3, "cursor": cursor})
    page = r.json()
    names += page["data"]
    pages += 1
    cursor = page["next_cursor"]
    if cursor is None:
        break
print("P1", pages, len(names), names[-1])

# P2 obey Retry-After on 429
waits = []
def embed(text):
    while True:
        r = requests.post(f"{BASE}/v1/embed", headers=HEADERS,
                          json={"input": text}, timeout=5)
        if r.status_code != 429:
            return r.json()["dims"]
        wait = float(r.headers["Retry-After"])
        waits.append(wait)
        time.sleep(wait)
dims = [embed(t) for t in ["good", "bad", "fine"]]
print("P2", dims, waits)

# P3 at most 3 calls in flight
async def p3():
    sem = asyncio.Semaphore(3)
    async with httpx.AsyncClient(base_url=BASE, headers=HEADERS,
                                 timeout=10) as client:
        async def one():
            async with sem:
                await client.get("/v1/slow")
        t = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(9)))
        took = time.perf_counter() - t
        peak = (await client.get("/debug/inflight")).json()["max"]
    print("P3", peak, round(took, 1))
asyncio.run(p3())

# P4 backoff with full jitter
random.seed(0)
delays = [round(random.uniform(0, min(8, 2 ** a)), 2) for a in range(5)]
print("P4", delays)

# P5 validate rows, keep the good ones
class Row(BaseModel):
    text: str
    stars: int
rows = [{"text": "great", "stars": 5}, {"text": "meh", "stars": "3"},
        {"text": "bad", "stars": "two"}]
good, bad = [], []
for i, row in enumerate(rows):
    try:
        good.append(Row.model_validate(row))
    except ValidationError:
        bad.append(i)
print("P5", [g.stars for g in good], bad)`],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its code). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- snippets + real outputs
const PY_FIRST = `import requests

r = requests.get("http://127.0.0.1:8765/health")
print(r.status_code)
print(r.headers["content-type"])
print(r.text)`;
const OUT_FIRST = `200
application/json
{"status":"ok"}`;

const PY_REQ = `r = requests.post(
    "http://127.0.0.1:8765/v1/chat",
    headers={"Authorization": "Bearer demo-key-main"},
    json={"model": "tiny-1",
          "messages": [{"role": "user", "content": "Hi"}]},
)`;
/** The exact bytes requests sent, caught by a small socket listener. */
const OUT_WIRE = `POST /v1/chat HTTP/1.1
Host: 127.0.0.1:8765
User-Agent: python-requests/2.31.0
Accept-Encoding: gzip, deflate
Accept: */*
Connection: keep-alive
Authorization: Bearer demo-key-main
Content-Length: 68
Content-Type: application/json

{"model": "tiny-1", "messages": [{"role": "user", "content": "Hi"}]}`;

const PY_GET = `BASE = "http://127.0.0.1:8765"
r = requests.get(f"{BASE}/v1/models",
                 params={"family": "tiny", "limit": 2})
print(r.url)
data = r.json()
print(data["count"])
for m in data["data"]:
    print(m["id"], m["context"], m["price_per_1k"])`;
const OUT_GET = `http://127.0.0.1:8765/v1/models?family=tiny&limit=2
2
tiny-1 4096 0.1
tiny-2 8192 0.25`;

const PY_JSON = `import json, requests

r = requests.get("http://127.0.0.1:8765/health")
print(type(r.text), r.text)
d = r.json()
print(type(d), d["status"])

body = {"model": "tiny-1", "stream": False, "max": None}
text = json.dumps(body)
print(type(text), text)
print(json.loads(text) == body)`;
const OUT_JSON = `<class 'str'> {"status":"ok"}
<class 'dict'> ok
<class 'str'> {"model": "tiny-1", "stream": false, "max": null}
True`;

const PY_KEYS = `import os, requests
from dotenv import load_dotenv

load_dotenv()                     # copies .env into os.environ
key = os.environ.get("MODEL_API_KEY")
print("key found:", key is not None)

URL = "http://127.0.0.1:8765/v1/chat"
HEADERS = {"Authorization": f"Bearer {key}"}
msg = {"model": "tiny-1",
       "messages": [{"role": "user", "content": "Hi"}]}
r = requests.post(URL, headers=HEADERS, json=msg)
print(r.status_code)

r = requests.post(URL, json=msg)  # no key sent
print(r.status_code, r.json())`;
const OUT_KEYS = `$ cat .env
MODEL_API_KEY=demo-key-main
$ python3 keys.py
key found: True
200
401 {'error': 'invalid or missing API key'}`;

const PY_CHAT = `import json, os, requests

URL = "http://127.0.0.1:8765/v1/chat"
KEY = os.environ["MODEL_API_KEY"]
HEADERS = {"Authorization": f"Bearer {KEY}"}
payload = {"model": "tiny-1", "messages": [
  {"role": "system", "content": "Answer in one sentence."},
  {"role": "user", "content": "What is the capital of France?"},
]}
r = requests.post(URL, headers=HEADERS, json=payload)
print(r.status_code)
data = r.json()
print(json.dumps(data, indent=2))
print(data["reply"]["content"])`;
const OUT_CHAT = `200
{
  "id": "chat-0001",
  "model": "tiny-1",
  "reply": {
    "role": "assistant",
    "content": "The capital of France is Paris."
  },
  "usage": {
    "input_tokens": 10,
    "output_tokens": 6
  }
}
The capital of France is Paris.`;

const OUT_STATUS = `200 OK                    (reply)
400 Bad Request           {"error":"messages must be a non-empty list"}
401 Unauthorized          {"error":"invalid or missing API key"}
200 OK                    (reply)
200 OK                    (reply)
429 Too Many Requests     {"error":"rate limit: 2 requests per 5 s"}
500 Internal Server Error Internal Server Error
HTTPError: 500 Server Error: Internal Server Error for url: http://127.0.0.1:8765/v1/chat`;

const PY_TIMEOUT = `import time, requests
from api import URL, HEADERS, body

for limit in [1, 10]:
    t = time.perf_counter()
    try:
        r = requests.post(URL, headers=HEADERS,
                          json=body("Hi", "tiny-slow"),
                          timeout=limit)
        print(r.status_code, "after",
              round(time.perf_counter() - t, 1), "s")
    except requests.Timeout as e:
        print(type(e).__name__, "after",
              round(time.perf_counter() - t, 1), "s")`;
const OUT_TIMEOUT = `ReadTimeout after 1.0 s
200 after 4.6 s`;

const PY_RETRY = `import time, requests
from api import URL, FREE, body, clock

def chat(prompt, tries=4):
    for attempt in range(tries):
        r = requests.post(URL, headers=FREE,
                          json=body(prompt), timeout=10)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()["reply"]["content"]
        print(clock(), f"429, wait {2 ** attempt} s")
        time.sleep(2 ** attempt)          # 1, 2, 4, 8 s
    raise RuntimeError("still rate limited")

for c in ["France", "Japan", "Italy", "Kenya"]:
    reply = chat(f"Capital of {c}?")
    print(clock(), reply)`;
const OUT_RETRY = ` 1.61s The capital of France is Paris.
 3.22s The capital of Japan is Tokyo.
 3.22s 429, wait 1 s
 4.23s 429, wait 2 s
 7.84s The capital of Italy is Rome.
 9.44s The capital of Kenya is Nairobi.`;

const PY_STREAM = `import json, requests
from api import URL, HEADERS, body, clock

req = body("Capital of Peru?", stream=True)
text = ""
with requests.post(URL, headers=HEADERS,
                   json=req, stream=True,
                   timeout=10) as r:
    for line in r.iter_lines():
        line = line.decode()
        if not line.startswith("data: "):
            continue      # blank line
        print(clock(), line)
        if line == "data: [DONE]":
            break
        data = json.loads(line[6:])
        text += data.get("delta", "")
print("full reply:", text)`;
const OUT_STREAM = ` 0.41s data: {"delta": "The"}
 0.61s data: {"delta": " capital"}
 0.81s data: {"delta": " of"}
 1.01s data: {"delta": " Peru"}
 1.21s data: {"delta": " is"}
 1.42s data: {"delta": " Lima."}
 1.62s data: {"usage": {"input_tokens": 3, "output_tokens": 6}}
 1.62s data: [DONE]
full reply: The capital of Peru is Lima.`;

const PY_ASYNC = `import asyncio, httpx
from api import BASE, HEADERS, body, clock
client = httpx.AsyncClient(base_url=BASE, headers=HEADERS,
                           timeout=10)
COUNTRIES = ["France", "Japan", "Italy", "Kenya", "Peru"]

async def ask(c):
    req = body(f"Capital of {c}?")
    r = await client.post("/v1/chat", json=req)
    return r.json()["reply"]["content"]

async def main():
    for c in COUNTRIES:
        await ask(c)
    print(clock(), "5 calls, one by one")
    replies = await asyncio.gather(*(ask(c) for c in COUNTRIES))
    print(clock(), "5 calls, all at once")
    print(*replies, sep="\\n")
asyncio.run(main())`;
const OUT_ASYNC = ` 8.26s 5 calls, one by one
 9.87s 5 calls, all at once
The capital of France is Paris.
The capital of Japan is Tokyo.
The capital of Italy is Rome.
The capital of Kenya is Nairobi.
The capital of Peru is Lima.`;

// ---------------------------------------------------------------- safe retries, sessions, validation, practice
// Run against a second fake server (FastAPI 0.168 + uvicorn 0.57) on the same
// port, with requests 2.34, httpx 0.29 and pydantic 2.14 on Python 3.13.
const PY_IDEM = `import uuid, requests
from api import BASE, HEADERS

def start_job(use_key):
    headers = dict(HEADERS)
    if use_key:
        headers["Idempotency-Key"] = str(uuid.uuid4())
    for attempt in range(3):
        try:
            r = requests.post(f"{BASE}/v1/jobs", headers=headers,
                              json={"model": "tiny-1",
                                    "file": "reviews.jsonl"},
                              timeout=1)
            return r.status_code, r.json()["id"]
        except requests.Timeout:
            print("  timeout, retrying")

print("no key:  ", start_job(False))
print("with key:", start_job(True))
r = requests.get(f"{BASE}/v1/jobs", headers=HEADERS, timeout=5)
print([job["id"] for job in r.json()["data"]])`;
const OUT_IDEM = `  timeout, retrying
no key:   (201, 'job-2')
  timeout, retrying
with key: (200, 'job-3')
['job-1', 'job-2', 'job-3']`;
const PY_SESSION = `import time, requests
from api import BASE

def per_call(get, n=200):
    requests.get(f"{BASE}/debug/connections")   # reset the count
    t = time.perf_counter()
    for _ in range(n):
        get(f"{BASE}/health", timeout=5)
    ms = (time.perf_counter() - t) / n * 1000
    opened = requests.get(f"{BASE}/debug/connections").json()["opened"]
    return f"{ms:.2f} ms per call, connections opened: {opened}"

print("requests.get:", per_call(requests.get))
with requests.Session() as s:
    s.headers["User-Agent"] = "review-labeller/1.0"
    print("Session.get: ", per_call(s.get))`;
const OUT_SESSION = `requests.get: 1.68 ms per call, connections opened: 200
Session.get:  1.35 ms per call, connections opened: 1`;
const PY_VALID = `import requests
from pydantic import BaseModel, ValidationError
from api import URL, HEADERS, body

class Message(BaseModel):
    role: str
    content: str

class Usage(BaseModel):
    input_tokens: int
    output_tokens: int

class ChatReply(BaseModel):
    id: str
    model: str
    reply: Message
    usage: Usage

for model in ["tiny-1", "tiny-old"]:
    r = requests.post(URL, headers=HEADERS, timeout=10,
                      json=body("Capital of Japan?", model))
    try:
        chat = ChatReply.model_validate(r.json())
        print(model, "->", chat.reply.content,
              chat.usage.output_tokens)
    except ValidationError as e:
        print(model, "->", e.error_count(), "errors")
        print(e)`;
const OUT_VALID = `tiny-1 -> The capital of Japan is Tokyo. 6
tiny-old -> 2 errors
2 validation errors for ChatReply
reply
  Field required [type=missing, input_value={'id': 'chat-0002', 'mode...put_tokens': '6 words'}}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
usage.output_tokens
  Input should be a valid integer, unable to parse string as an integer [type=int_parsing, input_value='6 words', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/int_parsing`;
const PY_PRACTICE = `import asyncio, random, time
import httpx, requests
from pydantic import BaseModel, ValidationError
from api import BASE, HEADERS

# P1 page through every file with a cursor
cursor, names, pages = None, [], 0
while True:
    r = requests.get(f"{BASE}/v1/files", headers=HEADERS, timeout=5,
                     params={"limit": 3, "cursor": cursor})
    page = r.json()
    names += page["data"]
    pages += 1
    cursor = page["next_cursor"]
    if cursor is None:
        break
print("P1", pages, len(names), names[-1])

# P2 obey Retry-After on 429
waits = []
def embed(text):
    while True:
        r = requests.post(f"{BASE}/v1/embed", headers=HEADERS,
                          json={"input": text}, timeout=5)
        if r.status_code != 429:
            return r.json()["dims"]
        wait = float(r.headers["Retry-After"])
        waits.append(wait)
        time.sleep(wait)
dims = [embed(t) for t in ["good", "bad", "fine"]]
print("P2", dims, waits)

# P3 at most 3 calls in flight
async def p3():
    sem = asyncio.Semaphore(3)
    async with httpx.AsyncClient(base_url=BASE, headers=HEADERS,
                                 timeout=10) as client:
        async def one():
            async with sem:
                await client.get("/v1/slow")
        t = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(9)))
        took = time.perf_counter() - t
        peak = (await client.get("/debug/inflight")).json()["max"]
    print("P3", peak, round(took, 1))
asyncio.run(p3())

# P4 backoff with full jitter
random.seed(0)
delays = [round(random.uniform(0, min(8, 2 ** a)), 2) for a in range(5)]
print("P4", delays)

# P5 validate rows, keep the good ones
class Row(BaseModel):
    text: str
    stars: int
rows = [{"text": "great", "stars": 5}, {"text": "meh", "stars": "3"},
        {"text": "bad", "stars": "two"}]
good, bad = [], []
for i, row in enumerate(rows):
    try:
        good.append(Row.model_validate(row))
    except ValidationError:
        bad.append(i)
print("P5", [g.stars for g in good], bad)`;
const OUT_PRACTICE = `P1 3 8 reviews-08.jsonl
P2 [8, 8, 8] [1.0, 1.0]
P3 3 1.5
P4 [0.84, 1.52, 1.68, 2.07, 4.09]
P5 [5, 3] [2]`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const API_QA = [
  card('1. What happens when you call an API?', 'Your code sends a request (method, URL, headers, body) to a server; the server sends back a response with a status code, headers and a body, usually JSON. requests or httpx turn that JSON into a dict (steps 1, 2 and 4).'),
  card('2. GET or POST: what is the difference?', 'GET reads, with inputs in the URL’s query string, and is safe to repeat. POST sends a body, usually JSON, to create or run something, and repeating it can do it twice. Chat calls use POST because the prompt goes in the body (steps 3, 6 and 10).'),
  card('3. Which status codes do you retry?', '429 (too many requests) and 5xx such as 500, 502 and 503: the request was fine but came at a bad time. Never blindly retry 400, 401, 403, 404 or 422: the same request gets the same error, so fix it instead (step 7).'),
  card('4. How do you handle rate limits?', 'Retry 429s with exponential backoff plus random jitter, obey a Retry-After header when there is one, and cap how many calls run at once with a semaphore. Better still, send fewer calls: batch, cache, or use the batch endpoint (step 9, practice 2 to 4).'),
  card('5. Why set a timeout, and what value?', 'Without one, requests waits forever and a stuck call freezes the program. Pick a little above the slowest normal reply (long model answers can need tens of seconds), catch requests.Timeout, and retry or report (step 8).'),
  card('6. Where do API keys go?', 'In environment variables, loaded from a .env file that is listed in .gitignore, or from a secret manager in production. Never in code, logs or the frontend. A leaked key gets revoked and replaced, because git history keeps it (step 5).'),
  card('7. Why stream a model’s reply?', 'The user sees the first words after a fraction of a second instead of waiting for the whole answer, which feels much faster. The server sends small server-sent-event lines (data: …) that you read and join as they arrive (step 11).'),
  card('8. When does async help?', 'When the program mostly waits on the network, as API calls do: many calls can wait at the same time, so 5 calls took about the time of 1. It does not speed up CPU-heavy work. gather() keeps results in input order (step 12, practice 3).'),
  card('9. A POST timed out. Is it safe to retry?', 'Not by default: the server may have done the work and lost only the reply, so a retry can create a duplicate. Send the same Idempotency-Key on every try, or check first whether the thing was created (step 10).'),
  card('10. How do you protect your code from a changed response format?', 'Check the status with raise_for_status(), then validate the JSON against a pydantic model, so a missing field or wrong type fails at once with a clear error instead of deep in your code (steps 7 and 14, practice 5).'),
];

const API_PRACTICE_CARDS = [
  card('1. Every page', 'GET /v1/files returns 3 names at a time and a next_cursor. Loop until next_cursor is None. How many pages and names, and what is the last name?'),
  card('2. Retry-After', 'POST /v1/embed allows 1 call per second and answers 429 with a Retry-After header. Embed 3 texts and record every wait.'),
  card('3. Cap the crowd', 'Call GET /v1/slow (0.5 s each) 9 times with httpx, at most 3 in flight. What peak does /debug/inflight report, and about how long does it take?'),
  card('4. Jitter', 'With random.seed(0), make full-jitter backoff delays for tries 0 to 4: uniform between 0 and min(8, 2 ** try). Round to 2 places.'),
  card('5. Keep the good rows', 'Validate 3 rows with a pydantic Row(text: str, stars: int). Which rows pass, what stars do they hold, and which index fails?'),
  card('6. Say it out loud', 'Explain to a teammate why a timeout on “start a fine-tuning job” can lead to two jobs, and how to stop it.', 'keep'),
];

// ---------------------------------------------------------------- diagram helpers
const tc = (tone: Tone | undefined) => (tone ? ` t-${tone}` : '');

interface Bar { from: number; to: number; text?: string; tone?: Tone; ghost?: boolean }

/** A time line: one row per label, bars from `from` to `to` seconds. */
function timeline(s: { title?: string; rows: { label: string; bars: Bar[] }[]; xMax: number; tick: number; unit: number; labelW?: number; small?: boolean; caption?: string }): string {
  const L = s.labelW ?? 92, R = 16, T = 6, rh = 30, B = 24;
  const W = L + s.xMax * s.unit + R, H = T + s.rows.length * rh + B;
  const px = (x: number) => L + x * s.unit;
  const yb = T + s.rows.length * rh;
  const fs = s.small ? ' style="font-size:11px"' : '';
  let g = '';
  for (let v = 0; v <= s.xMax + 1e-9; v += s.tick) {
    const x = px(v);
    g += `<line class="grid" x1="${x}" y1="${T}" x2="${x}" y2="${yb}"/><text class="tk" x="${x}" y="${yb + 12}">${+v.toFixed(2)} s</text>`;
  }
  g += `<line class="ax" x1="${L}" y1="${yb}" x2="${px(s.xMax)}" y2="${yb}"/>`;
  s.rows.forEach((r, i) => {
    const y = T + i * rh, cy = y + rh / 2;
    g += `<text class="lb" x="${L - 8}" y="${cy}" text-anchor="end">${esc(r.label)}</text>`;
    r.bars.forEach((b) => {
      const x1 = px(b.from), x2 = px(b.to);
      g += `<polygon class="pg${tc(b.tone)}${b.ghost ? ' ghost' : ''}" points="${x1},${y + 4} ${x2},${y + 4} ${x2},${y + rh - 4} ${x1},${y + rh - 4}"/>`;
      if (b.text) g += `<text class="lb" x="${(x1 + x2) / 2}" y="${cy}" text-anchor="middle"${fs}>${esc(b.text)}</text>`;
    });
  });
  return `<figure class="plane">${s.title ? `<figcaption><b>${esc(s.title)}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">${g}</svg>
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}</figure>`;
}

/** Your code on the left, the server on the right, request and response between. */
const roundTrip = (req: string, res: string) => graph({
  w: 640, h: 112,
  nodes: [
    { id: 'c', x: 100, y: 56, box: 170, label: 'your Python code', sub: 'requests / httpx', tone: 'b' },
    { id: 's', x: 540, y: 56, box: 170, label: 'model API server', sub: '127.0.0.1:8765', tone: 'keep' },
  ],
  edges: [
    { from: 'c', to: 's', dir: true, shift: -9, label: req, tone: 'hot' },
    { from: 's', to: 'c', dir: true, shift: -9, label: res, tone: 'keep' },
  ],
});

const statusTone = (line: string): Tone =>
  line.startsWith('200') ? 'keep' : line.startsWith('429') ? 'a' : line.startsWith('HTTPError') ? 'hot' : 'drop';

// ---------------------------------------------------------------- data
const models: [string, string, number, number][] = [
  ['tiny-1', 'tiny', 4096, 0.1], ['tiny-2', 'tiny', 8192, 0.25],
  ['tiny-slow', 'tiny', 4096, 0.05], ['big-1', 'big', 32768, 2.0],
];
const streamWords = ['The', 'capital', 'of', 'Peru', 'is', 'Lima.'];
const streamAt = [0.41, 0.61, 0.81, 1.01, 1.21, 1.42];
const countries = ['France', 'Japan', 'Italy', 'Kenya', 'Peru'];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '03-python-apis',
  code,
  factsTitle: 'The call',
  factsFoot: 'Every output here is real: a small fake model API ran on this computer (127.0.0.1:8765), and Python called it.',
  steps: [
  {
    label: 'What is an API',
    title: 'An API: send a request, get a response',
    kind: 'Concept',
    body: [
      'An <strong>API</strong> is a door into another program. You do not run that program yourself: you <strong>send it a request</strong> (a short message saying what you want) and it <strong>sends back a response</strong>. A model API works this way: you send text, it sends back the model’s reply.',
      'The messages travel with <strong>HTTP</strong>, the same rules a browser uses to load a web page. In Python the <code>requests</code> library does the work: <code>requests.get(url)</code> sends one request and returns the response as an object <code>r</code>.',
      'Every response has 3 parts: a <strong>status code</strong> (200 means “it worked”), <strong>headers</strong> (labels about the reply, like its format), and the <strong>body</strong> (the data itself). For this lesson a small fake model API runs on this computer, at <code>127.0.0.1:8765</code>.',
    ],
    example: { title: 'One round trip', steps: [
      'Python sends <code>GET /health</code> to the server at 127.0.0.1, port 8765.',
      'The server answers with status <code>200</code>, a header <code>content-type: application/json</code>, and a body <code>{"status":"ok"}</code>.',
      'The script prints those 3 parts, one per line (output on the right).',
    ] },
    note: { title: 'In AI', text: 'Almost every AI app you build calls a model over an API: chat models, embedding models, speech-to-text. The model runs on someone else’s machines; your code only sends requests.' },
    plain: [
      { term: 'API', means: 'Application Programming Interface: a fixed set of requests one program agrees to answer for another.', everyday: 'A restaurant menu: you can order only what is on it, and the kitchen does the cooking.', ai: 'A model API lets your code ask a large model for a reply without running it.' },
      { term: 'request / response', means: 'The message you send, and the message the server sends back.', everyday: 'An order at a counter, and the tray you get back.', ai: 'One chat turn is one request (your messages) and one response (the reply).' },
      { term: 'HTTP', means: 'The rules for how requests and responses are written and sent over a network.', everyday: 'The standard layout of a letter: address, then greeting, then text.', ai: 'Model APIs, web pages and webhooks all speak HTTP.' },
      { term: '127.0.0.1:8765', means: '127.0.0.1 means “this computer”; 8765 is the port, the door number a server listens on.', everyday: 'A street address (the building) plus a flat number (the door).', ai: 'A model you serve on your own laptop often sits at 127.0.0.1 with some port.' },
    ],
    lines: block(0),
    facts: [
      { label: 'Method', value: 'GET' },
      { label: 'Address', value: '127.0.0.1:8765/health' },
      { label: 'Status', value: '200', hint: 'it worked', hot: true },
      { label: 'Body', value: '{"status":"ok"}' },
    ],
    view: () => col(
      roundTrip('request: GET /health', 'response: 200 + body'),
      row(
        codeBox(PY_FIRST, 'python', 'first_call.py'),
        arrow('run'),
        output(OUT_FIRST, { title: 'Output', tone: (i) => (['keep', 'b', 'hot'] as Tone[])[i] }),
      ),
      callout('line 1 = <strong>status code</strong> · line 2 = a <strong>header</strong> · line 3 = the <strong>body</strong>'),
    ),
  },
  {
    label: 'Request parts',
    title: 'A request has four parts',
    kind: 'Concept',
    body: [
      'Every HTTP request is made of the same four parts. The <strong>method</strong> says what to do: <code>GET</code> reads, <code>POST</code> sends data to be worked on. The <strong>URL</strong> says where. The <strong>headers</strong> are extra labels, such as who you are and the format of the body. The <strong>body</strong> is the data itself.',
      'You never type these bytes yourself: <code>requests</code> builds them from your arguments. <code>headers=</code> becomes header lines and <code>json=</code> becomes the body, plus the <code>Content-Type: application/json</code> header for free.',
      'Below is the exact text <code>requests</code> sent, caught by a small listener on the same port. The blank line marks where the headers end and the body begins.',
    ],
    example: { title: 'Read the captured request', steps: [
      'Line 1: method <code>POST</code>, path <code>/v1/chat</code>, protocol <code>HTTP/1.1</code>.',
      'Header <code>Authorization: Bearer demo-key-main</code> carries the API key (step 5 moves it out of the code).',
      '<code>Content-Length: 68</code>: the body is exactly 68 characters long.',
      'After the blank line: the body, the dict you passed as <code>json=</code>, written as JSON text.',
    ] },
    note: { title: 'Watch out', text: 'The API key sits in plain text in the request. That is why real APIs use https:// (encrypted) and why the key must never be shared or committed.' },
    plain: [
      { term: 'method (GET, POST)', means: 'The verb of a request: GET asks to read something, POST sends data for the server to work on.', everyday: 'GET: “show me the menu”. POST: “here is my order, please cook it”.', ai: 'Listing models is a GET; asking a model for a reply is a POST.' },
      { term: 'URL', means: 'The full address of what you want: scheme, host, port and path, like http://127.0.0.1:8765/v1/chat.', everyday: 'Country, city, street and house number on an envelope.', ai: 'Each API action has its own path, like /v1/chat or /v1/models.' },
      { term: 'header', means: 'A “Name: value” line sent before the body, with extra facts about the request.', everyday: 'The sticker on a parcel: sender, weight, “fragile”.', ai: 'The API key and the body format travel in headers.' },
      { term: 'body', means: 'The data part of the request, after the blank line; here JSON text.', everyday: 'The letter inside the envelope.', ai: 'The model name and the chat messages go in the body.' },
    ],
    lines: block(1),
    facts: [
      { label: 'Method', value: 'POST' },
      { label: 'Path', value: '/v1/chat' },
      { label: 'Header lines', value: '8' },
      { label: 'Body', value: '68 characters', hot: true },
    ],
    view: () => col(
      row(
        codeBox(PY_REQ, 'python', 'request.py'),
        table({ title: 'the 4 parts', cols: ['part', 'in this request'], wave: true,
          rows: [['method', 'POST'], ['URL', 'http://127.0.0.1:8765/v1/chat'], ['headers', 'Authorization, Content-Type, …'], ['body', 'JSON, 68 characters']],
          rowTone: (i) => (['hot', 'hot', 'b', 'keep'] as Tone[])[i] }),
      ),
      output(OUT_WIRE, { title: 'What requests sent (caught on port 8765)',
        tone: (i) => (i === 0 ? 'hot' : i === 6 || i === 8 ? 'a' : i === 10 ? 'keep' : i < 9 ? 'b' : '') }),
    ),
  },
  {
    label: 'GET + params',
    title: 'GET with query parameters',
    kind: 'Step',
    body: [
      'A GET request has no body, so extra choices go into the URL itself, after a <code>?</code>. Each choice is a <code>name=value</code> pair, and pairs are joined with <code>&amp;</code>. These are <strong>query parameters</strong>.',
      'Do not glue them into the string by hand. Pass a dict as <code>params=</code> and <code>requests</code> builds the URL for you, safely (spaces and symbols are encoded). <code>r.url</code> shows the URL it really sent.',
      'Here the server has 4 models. <code>family=tiny</code> keeps the 3 tiny ones, and <code>limit=2</code> returns only the first 2.',
    ],
    example: { steps: [
      '<code>params={"family": "tiny", "limit": 2}</code> → <code>?family=tiny&amp;limit=2</code>.',
      'Server filter: tiny-1 ✓, tiny-2 ✓, tiny-slow ✓, big-1 ✗ (family big) → 3 models.',
      'limit 2: keep tiny-1 and tiny-2 → <code>count</code> is 2.',
    ] },
    note: { title: 'In AI', text: 'GET + params is how you list models, read your usage for a date range, or page through stored files: ?page=2&limit=50.' },
    plain: [
      { term: 'query parameters (?a=1&b=2)', means: 'Choices added to the end of a URL: ? starts them, = joins a name to its value, & separates pairs.', everyday: 'A shop filter: “shoes, size 42, colour black”.', ai: '?family=tiny&limit=2 asks for at most 2 tiny models.' },
      { term: 'params=', means: 'A requests argument: give a dict, and it is turned into a correct query string.', everyday: 'Ticking boxes on a form instead of writing the code by hand.', ai: 'Safer than f-strings when values contain spaces or symbols.' },
      { term: 'r.url', means: 'The final URL that requests really sent, with the parameters filled in.', everyday: 'The receipt that shows exactly what was ordered.', ai: 'The first thing to print when an API call returns the wrong data.' },
    ],
    lines: block(2),
    facts: [
      { label: 'Models on server', value: '4' },
      { label: 'family=tiny', value: '3 match' },
      { label: 'limit=2', value: '2 returned', hot: true },
    ],
    view: () => col(
      row(table({ title: 'r.url, in parts', cols: ['scheme', 'host', 'port', 'path', 'query string'],
        rows: [['http://', '127.0.0.1', ':8765', '/v1/models', '?family=tiny&limit=2']],
        colTone: (j) => (j === 4 ? 'hot' : '') })),
      row(
        table({ title: 'models on the server', sub: '4 rows', cols: ['id', 'family'], rows: models.map((m) => [m[0], m[1]]),
          rowTone: (i) => (i < 2 ? 'keep' : 'drop'), cutAfter: 2, cutLabel: 'limit=2: stop here',
          check: { head: 'family=tiny?', cell: (i) => (models[i][1] === 'tiny' ? `tiny ✓ #${i + 1}` : 'big ✗'), tone: (i) => (i < 2 ? 'keep' : 'drop') } }),
        col(
          codeBox(PY_GET, 'python', 'models.py'),
          output(OUT_GET, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i >= 2 ? 'keep' : '') }),
        ),
      ),
    ),
  },
  {
    label: 'JSON ↔ dict',
    title: 'JSON text and Python dicts',
    kind: 'Step',
    body: [
      'Over the network everything is <strong>text</strong>. APIs write their data as <strong>JSON</strong>, a text format that looks almost like a Python dict. <code>r.text</code> is that raw text, a <code>str</code>.',
      '<code>r.json()</code> reads the text and turns it into Python objects: JSON objects become dicts, arrays become lists. Now <code>d["status"]</code> works. Going the other way, <code>json.dumps()</code> turns a dict into JSON text, and <code>json.loads()</code> turns it back.',
      'Small differences matter: JSON writes <code>true</code>, <code>false</code>, <code>null</code> where Python writes <code>True</code>, <code>False</code>, <code>None</code>, and JSON always uses double quotes.',
    ],
    example: { steps: [
      '<code>r.text</code> is <code>{"status":"ok"}</code>: 15 characters of type str.',
      '<code>r.json()</code> → a dict; <code>d["status"]</code> → <code>ok</code>.',
      '<code>json.dumps({"stream": False, "max": None})</code> → <code>{"stream": false, "max": null}</code>.',
      '<code>json.loads(text) == body</code> → <code>True</code>: the round trip loses nothing.',
    ] },
    note: { title: 'In AI', text: 'Every model API request body is a dict turned into JSON, and every reply is JSON turned back into a dict. Asking a model for “JSON output” uses the same json.loads.' },
    plain: [
      { term: 'JSON', means: 'JavaScript Object Notation: a text format for data with {objects}, [arrays], "strings", numbers, true/false and null.', everyday: 'A form filled in with a standard layout that any program can read.', ai: 'Requests to and replies from model APIs are JSON.' },
      { term: 'r.json()', means: 'Reads the response body as JSON and returns Python objects (usually a dict).', everyday: 'Translating a letter into your own language before you act on it.', ai: 'r.json()["reply"]["content"] pulls the model’s answer out.' },
      { term: 'json.dumps / json.loads', means: 'dumps: Python object → JSON text. loads: JSON text → Python object. (s = string)', everyday: 'Packing a suitcase, and unpacking it at the other end.', ai: 'Saving chat logs as JSON lines, and reading them back for evaluation.' },
      { term: 'true / false / null', means: 'JSON’s spelling of Python’s True / False / None.', everyday: 'The same word in British and American spelling.', ai: '"stream": true in a request body is Python’s "stream": True.' },
    ],
    lines: block(3),
    facts: [
      { label: 'r.text', value: 'str', hint: 'raw text' },
      { label: 'r.json()', value: 'dict', hot: true },
      { label: 'False → JSON', value: 'false' },
      { label: 'None → JSON', value: 'null' },
    ],
    view: () => row(
      table({ title: 'JSON text → Python', cols: ['JSON', 'Python'], wave: true,
        rows: [['{"status": "ok"}', "{'status': 'ok'} dict"], ['[1, 2]', '[1, 2] list'], ['"tiny-1"', "'tiny-1' str"],
          ['4096 / 0.25', '4096 / 0.25 int / float'], ['true / false', 'True / False'], ['null', 'None']],
        rowTone: (i) => (i >= 4 ? 'hot' : '') }),
      col(
        codeBox(PY_JSON, 'python', 'json_demo.py'),
        output(OUT_JSON, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'API keys',
    title: 'API keys: in a header, out of your code',
    kind: 'Step',
    body: [
      'A model API costs money per call, so it must know <strong>who</strong> is calling. You get a secret <strong>API key</strong> and send it in a header: <code>Authorization: Bearer &lt;key&gt;</code>. No key, or a wrong one, and the server answers <strong>401</strong>.',
      'Step 2 wrote the key straight into the code. Never do that: code ends up in git, in screenshots and in chat messages, and a leaked key lets anyone spend your money. Keep the key in an <strong>environment variable</strong> and read it with <code>os.environ</code>.',
      'For local work, put it in a file named <code>.env</code> and list <code>.env</code> in <code>.gitignore</code> so git never stores it. <code>load_dotenv()</code> (from the python-dotenv package) copies that file into <code>os.environ</code>.',
    ],
    example: { steps: [
      '<code>.env</code> holds one line: <code>MODEL_API_KEY=demo-key-main</code>.',
      '<code>load_dotenv()</code> copies it into <code>os.environ</code>; <code>key is not None</code> → True.',
      'With the header: status <code>200</code>.',
      'Same request without the header: <code>401</code> and an error message.',
    ] },
    note: { title: 'Security', text: 'If a key ever lands in git, deleting the file is not enough: the old commit still has it. Revoke the key in the provider’s dashboard and make a new one.' },
    plain: [
      { term: 'API key', means: 'A long secret string that proves which account is calling, and who pays.', everyday: 'A hotel key card: it opens your room and the bar bill goes to you.', ai: 'Every paid model API needs one; it is the most leaked secret in AI projects.' },
      { term: 'Authorization: Bearer', means: 'The usual header for a key; “Bearer” means “whoever holds this key may enter”.', everyday: 'A concert ticket: whoever holds it gets in, no name check.', ai: 'Most model APIs read the key from this header (some use their own header name).' },
      { term: 'environment variable / os.environ', means: 'A named value set outside the program; os.environ is the dict-like way Python reads them.', everyday: 'A note on the fridge the whole household can read, not written in the recipe book.', ai: 'Servers set MODEL_API_KEY in their settings, so the code never contains it.' },
      { term: '.env / .gitignore', means: '.env: a local file of NAME=value lines. .gitignore: the list of files git must never store.', everyday: 'Keeping your PIN in a drawer at home, not on the shared office board.', ai: 'The standard way to keep keys on your laptop but out of GitHub.' },
    ],
    lines: block(4),
    facts: [
      { label: 'Header', value: 'Authorization: Bearer …' },
      { label: 'With key', value: '200', hot: true },
      { label: 'Without key', value: '401', hint: 'Unauthorized' },
      { label: 'Key in code?', value: 'never' },
    ],
    view: () => row(
      codeBox(PY_KEYS, 'python', 'keys.py'),
      col(
        output(OUT_KEYS, { title: 'Terminal · bash', tone: (i) => (i === 0 || i === 2 ? 'b' : i === 4 ? 'keep' : i === 5 ? 'drop' : '') }),
        table({ title: 'where the key may live', cols: ['place', 'safe?'],
          rows: [['written in the code', '✗ leaks via git'], ['.env + .gitignore', '✓ your laptop'], ['env var on the server', '✓ production'], ['browser / phone app', '✗ anyone can read it']],
          cellTone: (i, j) => (j === 1 ? (i === 1 || i === 2 ? 'keep' : 'null') : '') }),
      ),
    ),
  },
  {
    label: 'POST chat',
    title: 'POST a chat request',
    kind: 'Step',
    body: [
      'A chat request is a <code>POST</code> whose body names the <strong>model</strong> and gives a list of <strong>messages</strong>. Each message is a dict with a <code>role</code> and some <code>content</code>: <code>system</code> sets the rules, <code>user</code> is what the person typed.',
      'The reply is JSON too. <code>reply.content</code> holds the model’s answer. <code>usage</code> says how many <strong>tokens</strong> went in and came out; you pay per token, so this is your bill for the call.',
      'Real tokenizers cut text into word pieces. This fake server simply counts words, which is close enough to see the idea.',
    ],
    example: { title: 'Read the reply and the bill', steps: [
      'Input: “Answer in one sentence.” (4 words) + “What is the capital of France?” (6) = <strong>10</strong> input tokens.',
      'Output: “The capital of France is Paris.” = <strong>6</strong> tokens.',
      'tiny-1 costs $0.10 per 1,000 tokens (step 3): 16 / 1,000 × 0.10 = <strong>$0.0016</strong>.',
      '<code>data["reply"]["content"]</code> → the sentence, ready to show the user.',
    ] },
    note: { title: 'In AI', text: 'Log usage on every call. Summed over a day it tells you what your app costs, and which prompts are too long.' },
    plain: [
      { term: 'messages (role, content)', means: 'The conversation so far, as a list of dicts; role says who spoke, content is the text.', everyday: 'A chat history: each bubble has a sender and some words.', ai: 'A chatbot resends the whole history each turn so the model remembers it.' },
      { term: 'system / user / assistant', means: 'system: rules for the model. user: the person. assistant: the model’s own replies.', everyday: 'A manager’s brief, the customer’s question, and the clerk’s answer.', ai: 'The system message sets tone and limits, like “answer in one sentence”.' },
      { term: 'token / usage', means: 'A token is a piece of text the model reads or writes; usage counts them per call.', everyday: 'A taxi meter: you pay for the distance actually driven.', ai: 'Price, speed and context limits are all measured in tokens.' },
    ],
    lines: block(5),
    facts: [
      { label: 'Status', value: '200' },
      { label: 'Input tokens', value: '10' },
      { label: 'Output tokens', value: '6' },
      { label: 'Cost', value: '$0.0016', hint: '16 × $0.10 / 1k', hot: true },
    ],
    view: () => row(
      codeBox(PY_CHAT, 'python', 'chat.py'),
      output(OUT_CHAT, { title: 'Output', tone: (i) => (i === 6 || i === 13 ? 'keep' : i === 9 || i === 10 ? 'a' : '') }),
    ),
  },
  {
    label: 'Status codes',
    title: 'Status codes: did it work, and whose fault?',
    kind: 'Concept',
    body: [
      'The first thing to check in any response is its <strong>status code</strong>, a 3-digit number. <strong>2xx</strong> means success. <strong>4xx</strong> means <em>your request</em> is wrong. <strong>5xx</strong> means the <em>server</em> failed.',
      'The script sent 7 requests on purpose: a good one, one with no messages (400), one with a wrong key (401), three fast calls on a free key that allows 2 per 5 s (the third gets 429), and one to a model that is broken on this fake server (500).',
      '<code>r.ok</code> is True for any code below 400. <code>r.raise_for_status()</code> turns a 4xx or 5xx into a Python error (<code>HTTPError</code>), so a failure can never be read as if it were a reply.',
    ],
    example: { steps: [
      '400 and 401: retrying the same request gives the same error. Fix the request or the key.',
      '429: nothing is wrong with the request; it came too fast. Wait and retry (step 9).',
      '500: the server broke. Retry a few times; if it keeps failing, report it.',
      'Last line: <code>raise_for_status()</code> on the 500 raised <code>HTTPError</code>.',
    ] },
    note: { title: 'In AI', text: 'A batch job over 10,000 prompts will hit 429s and some 500s. Code that retries those, and stops on 400 / 401, finishes; code that does not crashes halfway.' },
    plain: [
      { term: 'status code', means: 'A 3-digit number at the start of every response that says how the request went.', everyday: 'A traffic light for your request: green, yellow or red.', ai: 'Your retry logic decides what to do from this number alone.' },
      { term: '2xx / 4xx / 5xx', means: 'The first digit is the class: 2 = success, 4 = the client’s mistake, 5 = the server’s failure.', everyday: '4xx: you dialled a wrong number. 5xx: the phone network is down.', ai: '4xx: fix your code or key. 5xx: retry later.' },
      { term: 'r.ok / raise_for_status()', means: 'r.ok is True when status < 400; raise_for_status() raises HTTPError when it is 400 or more.', everyday: 'Checking the parcel is not damaged before you open it.', ai: 'Stops a broken reply from being saved as if it were model output.' },
    ],
    lines: block(6),
    facts: [
      { label: 'Sent', value: '7 requests' },
      { label: '200', value: '3' },
      { label: '400 · 401 · 429 · 500', value: '1 each', hot: true },
      { label: 'Retry?', value: '429, 5xx only' },
    ],
    view: () => col(
      row(table({ title: 'the status codes you will meet', cols: ['code', 'reason', 'means', 'whose fault', 'your code should'], wave: true,
        rows: [[200, 'OK', 'it worked', '–', 'read r.json()'], [400, 'Bad Request', 'the request is wrong', 'yours', 'fix it, no retry'],
          [401, 'Unauthorized', 'key missing or wrong', 'yours', 'check the key'], [429, 'Too Many Requests', 'too many, too fast', 'nobody', 'wait, then retry'],
          [500, 'Internal Server Error', 'the server broke', 'server', 'retry a few times']],
        rowTone: (i) => (i === 0 ? 'keep' : i === 3 ? 'a' : ''), cellTone: (i, j) => (j === 0 && (i === 1 || i === 2 || i === 4) ? 'null' : '') })),
      output(OUT_STATUS, { title: 'status.py · 7 requests', tone: (i) => statusTone(OUT_STATUS.split('\n')[i]) }),
    ),
  },
  {
    label: 'Timeouts',
    title: 'Timeouts: never wait forever',
    kind: 'Step',
    body: [
      'Some calls are slow, and some never come back (a lost connection, a stuck server). By default <code>requests</code> has <strong>no timeout</strong>: it would wait forever, and your app would freeze with it.',
      '<code>timeout=10</code> means “give up if no data arrives for 10 seconds”. When that happens, <code>requests</code> raises <code>requests.Timeout</code> (here the kind called <code>ReadTimeout</code>), which you catch with <code>try / except</code>.',
      'The fake model <code>tiny-slow</code> needs 4.6 s to answer. With <code>timeout=1</code> the script gives up after 1.0 s; with <code>timeout=10</code> it waits and gets the reply. (From here on the scripts import their setup from a small file <code>api.py</code>: <code>URL</code>, <code>HEADERS</code> with the key from step 5, and <code>body(prompt)</code>, which builds the request dict.)',
    ],
    example: { steps: [
      'limit 1: no answer by 1.0 s → <code>ReadTimeout</code> is raised → except prints it.',
      'limit 10: the answer comes at 4.6 s, before 10 → status 200.',
      'Pick a limit a bit above the slowest normal reply: long model answers can take 30–60 s.',
    ] },
    note: { title: 'In AI', text: 'Set a timeout on every model call. httpx has a 5 s default, which is often too short for long model replies, so set it yourself there too.' },
    plain: [
      { term: 'timeout', means: 'The longest time to wait for the server before giving up, in seconds.', everyday: 'Waiting 10 minutes for a friend, then leaving.', ai: 'Stops one stuck model call from freezing a whole chat app or batch job.' },
      { term: 'ReadTimeout', means: 'The error raised when the server accepted the request but sent nothing back in time.', everyday: 'The waiter took your order, but no food came.', ai: 'Catch it, then retry or show “the model is busy”.' },
      { term: 'from api import …', means: 'Loads names (URL, HEADERS, body) from your own file api.py, so every script shares one setup.', everyday: 'One shared address book instead of copying addresses into every letter.', ai: 'Real apps keep the API client setup in one module and import it everywhere.' },
    ],
    lines: block(7),
    facts: [
      { label: 'Server needs', value: '4.6 s' },
      { label: 'timeout=1', value: 'ReadTimeout', hint: 'after 1.0 s' },
      { label: 'timeout=10', value: '200', hint: 'after 4.6 s', hot: true },
    ],
    view: () => row(
      codeBox(PY_TIMEOUT, 'python', 'timeout.py'),
      col(
        timeline({ title: 'time line', xMax: 5, tick: 1, unit: 64, labelW: 92, small: true, rows: [
          { label: 'server', bars: [{ from: 0, to: 4.6, text: 'tiny-slow works 4.6 s', tone: 'b' }] },
          { label: 'timeout=1', bars: [{ from: 0, to: 1, text: 'give up', tone: 'drop' }] },
          { label: 'timeout=10', bars: [{ from: 0, to: 4.6, text: 'wait → 200', tone: 'keep' }] },
        ] }),
        output(OUT_TIMEOUT, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') }),
      ),
    ),
  },
  {
    label: 'Retries',
    title: 'Retry 429 with backoff',
    kind: 'Step',
    body: [
      'A <strong>rate limit</strong> caps how many calls you may make in a time window. This free key allows 2 calls per 5 s. The third call comes too soon and gets <strong>429 Too Many Requests</strong>.',
      'The fix is the retry loop from the Python lesson’s errors step, now with a real API: on 429, <strong>wait</strong>, then try again, and wait <strong>twice as long</strong> each time (1 s, 2 s, 4 s…). This is <strong>exponential backoff</strong>. Any other status leaves the loop.',
      'Many APIs also send a <code>Retry-After</code> header with the number of seconds to wait (this server sends 5). When it is there, waiting that long is the safest choice.',
    ],
    example: { title: 'Follow the clock', steps: [
      '0 → 1.61 s: France works. 1.61 → 3.22 s: Japan works. That is 2 calls in 5 s.',
      '3.22 s: Italy → 429 → wait 2⁰ = 1 s. 4.23 s: still inside the window → 429 → wait 2¹ = 2 s.',
      'About 6.2 s: the first call is now over 5 s old, so Italy gets in; its reply arrives at 7.84 s.',
      'Kenya works at once: 9.44 s. All 4 answers, no crash.',
    ] },
    note: { title: 'In AI', text: 'Every model API has rate limits, per minute and per day. Real code adds a little random “jitter” to each wait, so many clients do not all retry at the same moment.' },
    plain: [
      { term: 'rate limit', means: 'A cap on how many requests (or tokens) you may send per second, minute or day.', everyday: 'A ride that lets 2 people on every 5 minutes.', ai: 'Free and cheap tiers have tight limits; batch jobs hit them first.' },
      { term: '429 Too Many Requests', means: 'The status code for “slow down”; the request itself was fine.', everyday: 'A bouncer saying “full right now, come back in a bit”.', ai: 'The one error you should always retry, after a wait.' },
      { term: 'exponential backoff (2 ** attempt)', means: 'Waiting 1, 2, 4, 8 s: ** is “to the power of”, so 2 ** 3 = 8.', everyday: 'Calling a busy friend again after 1 minute, then 2, then 4.', ai: 'Standard for model calls: it gives the limit window time to clear.' },
      { term: 'Retry-After', means: 'A response header that tells you how many seconds to wait before trying again.', everyday: 'A shop sign: “back in 5 minutes”.', ai: 'If present, use it instead of guessing.' },
    ],
    lines: block(8),
    facts: [
      { label: 'Limit', value: '2 calls / 5 s' },
      { label: '429s', value: '2', hint: 'waited 1 s, 2 s' },
      { label: 'Replies', value: '4 of 4', hot: true },
      { label: 'Total', value: '9.44 s' },
    ],
    view: () => row(
      codeBox(PY_RETRY, 'python', 'retry.py'),
      col(
        timeline({ title: 'free key: 2 calls per 5 s', xMax: 10, tick: 2, unit: 38, labelW: 62, small: true, rows: [
          { label: 'calls', bars: [{ from: 0, to: 1.61, text: 'France', tone: 'keep' }, { from: 1.61, to: 3.22, text: 'Japan', tone: 'keep' },
            { from: 6.23, to: 7.84, text: 'Italy', tone: 'keep' }, { from: 7.84, to: 9.44, text: 'Kenya', tone: 'keep' }] },
          { label: '429', bars: [{ from: 3.22, to: 4.23, text: '1 s', tone: 'drop' }, { from: 4.23, to: 6.23, text: 'wait 2 s', tone: 'drop' }] },
        ] }),
        output(OUT_RETRY, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'drop' : 'keep') }),
      ),
    ),
  },
  {
    label: 'Safe retries',
    title: 'Retry a POST safely: methods and idempotency keys',
    kind: 'Concept',
    body: [
      'A timeout does not mean the server did nothing. It may have done the work and only the <strong>reply</strong> got lost. Retrying a GET is harmless: reading twice changes nothing. Retrying a POST that <em>creates</em> something can create it twice.',
      'An action is <strong>idempotent</strong> when doing it twice leaves the same result as doing it once. GET, PUT (replace) and DELETE are idempotent by the HTTP rules; POST is not. The fix many APIs offer is an <strong>Idempotency-Key</strong> header: a random id you make once per action and send on every retry. The server remembers it and returns the first result instead of doing the work again.',
      'This fake server is slow on every other job request, so the first try of each run times out after 1 s while the server still makes the job. Without a key the retry made a second job (job-1 and job-2, both for one click). With a key the retry got back job-3 with status 200 instead of 201, and no extra job was made.',
    ],
    example: { title: 'Read the output', steps: [
      'No key: try 1 times out, but job-1 was made. Try 2 → <code>201</code> job-2. <strong>Two jobs</strong> for one request.',
      'With key: try 1 times out, job-3 was made and stored under the key. Try 2, same key → <code>200</code> job-3.',
      'The server’s list: <code>job-1, job-2, job-3</code>. Only the run without a key made a duplicate.',
      'Make the key once, before the loop, so every retry sends the same one.',
    ] },
    note: { title: 'In AI', text: 'Starting a fine-tuning job, a batch job or a payment twice costs real money. Check whether the provider supports an idempotency key, and make every POST you retry safe to repeat.' },
    plain: [
      { term: 'idempotent', means: 'Doing it once or many times gives the same end state.', everyday: 'Pressing a lift button twice still calls one lift.', ai: 'Decides which calls your retry loop may repeat without harm.' },
      { term: 'Idempotency-Key', means: 'A header with a unique id for one action; the server uses it to spot and ignore repeats.', everyday: 'An order number: the shop will not ship the same order twice.', ai: 'Makes retries of “create a job” or “charge a card” safe.' },
      { term: '201 Created vs 200 OK', means: '201 says something new was made; 200 here says “already made, here it is”.', everyday: 'A new ticket printed versus your old ticket shown again.', ai: 'Lets you see in a log whether a retry made a duplicate.' },
      { term: 'uuid4', means: 'A random 128-bit id from Python’s uuid module, practically never repeated.', everyday: 'A lottery number long enough that no two people ever get the same one.', ai: 'The usual way to make an idempotency key or a request id.' },
    ],
    lines: block(9),
    facts: [
      { label: 'No key', value: '2 jobs', hint: 'job-1, job-2' },
      { label: 'With key', value: '1 job', hint: 'job-3 twice', hot: true },
      { label: 'Idempotent', value: 'GET, PUT, DELETE' },
      { label: 'Not', value: 'POST' },
    ],
    view: () => row(
      codeBox(PY_IDEM, 'python', 'jobs.py'),
      col(
        output(OUT_IDEM, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : i === 4 ? 'b' : '') }),
        table({ title: 'HTTP methods', cols: ['method', 'does', 'safe to retry?'], wave: true, rows: [
          ['GET', 'read', 'yes'], ['PUT', 'replace', 'yes'], ['DELETE', 'remove', 'yes'],
          ['PATCH', 'change part', 'not always'], ['POST', 'create', 'only with a key'],
        ], rowTone: (i) => (i === 4 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming: read the reply while it is written',
    kind: 'Step',
    body: [
      'A model writes its answer one piece at a time. Without streaming, the server waits until the <em>last</em> word, then sends it all. With <code>"stream": true</code> it sends each piece the moment it exists, so the user starts reading sooner.',
      'The pieces come as <strong>server-sent events</strong>: lines that start with <code>data: </code>, with a blank line between them. The last one is <code>data: [DONE]</code>. In <code>requests</code>, <code>stream=True</code> keeps the connection open and <code>iter_lines()</code> hands you each line as it arrives.',
      'Each <code>delta</code> is a small piece of the reply; adding them up gives the full text. The time stamps (from <code>clock()</code> in api.py: seconds since the script started) show them arriving 0.2 s apart. <code>iter_lines()</code> gives bytes, so <code>.decode()</code> turns each line into text.',
    ],
    example: { title: 'Same question, two ways', steps: [
      'Streaming: the first word “The” arrives at <strong>0.41 s</strong>; then a new word every 0.2 s.',
      'Not streaming (same request with <code>"stream": false</code>, also run): the whole reply arrives at <strong>1.61 s</strong>.',
      'Total time is the same; the wait before the first word is 4× shorter.',
      '<code>text += delta</code> six times → “The capital of Peru is Lima.”',
    ] },
    note: { title: 'In AI', text: 'Every chat app streams, so the answer appears word by word. The last event often carries the token usage, as here.' },
    plain: [
      { term: 'streaming', means: 'Sending a response in small pieces as they are made, instead of all at the end.', everyday: 'Watching a video while it downloads instead of waiting for the whole file.', ai: 'Chat UIs show the model’s words as they are generated.' },
      { term: 'server-sent events (data: …)', means: 'A simple text format for streams: each event is a line starting with “data: ”, then a blank line.', everyday: 'A news ticker: one short line after another.', ai: 'Most model APIs stream this way; [DONE] marks the end.' },
      { term: 'stream=True / iter_lines()', means: 'stream=True: do not download the body at once. iter_lines(): give me the body one line at a time.', everyday: 'Reading a fax as each line prints, not after the last page.', ai: 'The loop that turns a model stream into words on screen.' },
      { term: 'delta', means: 'The new bit of text in one event, to be added to what came before.', everyday: 'One new word added to a sentence being dictated.', ai: 'text += delta builds the full reply from the stream.' },
    ],
    lines: block(10),
    facts: [
      { label: 'Events', value: '8', hint: '6 words, usage, DONE' },
      { label: 'First word', value: '0.41 s', hot: true },
      { label: 'Without stream', value: '1.61 s' },
      { label: 'Gap', value: '0.2 s / word' },
    ],
    view: () => row(
      codeBox(PY_STREAM, 'python', 'stream.py'),
      col(
        timeline({ title: 'when the words arrive', xMax: 1.8, tick: 0.4, unit: 225, labelW: 74, small: true, rows: [
          { label: 'stream', bars: [{ from: 0, to: 0.41, ghost: true }, ...streamWords.map((w, i) => ({ from: streamAt[i], to: streamAt[i] + 0.2, text: w, tone: 'keep' as Tone }))] },
          { label: 'no stream', bars: [{ from: 0, to: 1.61, ghost: true, text: 'nothing to show yet…' }, { from: 1.61, to: 1.8, text: 'all', tone: 'a' }] },
        ] }),
        output(OUT_STREAM, { title: 'Output', tone: (i) => (i < 6 ? 'keep' : i === 8 ? 'hot' : 'b') }),
      ),
    ),
  },
  {
    label: 'Async & batch',
    title: 'Many calls at once: httpx and asyncio',
    kind: 'Why it matters',
    body: [
      'Most of an API call is <strong>waiting</strong> for the server. Each call here takes 1.6 s, so five calls one after another wait five times: 5 × 1.6 = 8 s. While one call waits, the next could already be on its way.',
      '<strong>httpx</strong> works like <code>requests</code> but also has an async client. <code>async def</code> makes a function that can pause at each <code>await</code>, and <code>asyncio.gather()</code> starts all five calls together and waits until every one is back. They take 1.61 s in total, about one call’s time.',
      'Mind the rate limit from step 9: send a few at a time (an <code>asyncio.Semaphore</code> caps how many run at once), and keep the retry loop. For thousands of prompts where speed does not matter, many providers also offer a separate, cheaper <strong>batch</strong> endpoint that returns results later (not run here).',
    ],
    example: { steps: [
      'One by one: France, then Japan, … each 1.6 s → done at <strong>8.26 s</strong> (8 s of calls + about 0.26 s of start-up).',
      'gather(): all 5 sent at once → done at 9.87 s, so they took 9.87 − 8.26 = <strong>1.61 s</strong>.',
      'Speed-up: 8 / 1.61 ≈ <strong>5×</strong>, one for each call running at the same time.',
      'Replies come back in the same order as the jobs list, not in the order they finished.',
    ] },
    note: { title: 'In AI', text: 'Labelling a dataset with a model, running an evaluation set, or embedding 10,000 documents: all are many independent calls, and async turns hours into minutes.' },
    plain: [
      { term: 'async def / await', means: 'async def makes a coroutine, a function that can pause; await pauses it until a slow step (like a network reply) is done, letting others run.', everyday: 'A cook who puts the rice on, then chops onions while it boils.', ai: 'Lets one program keep many model calls in flight at once.' },
      { term: 'asyncio.gather', means: 'Starts several coroutines together and returns all their results, in the order given.', everyday: 'Sending 5 friends to 5 shops at once, then waiting for everyone to return.', ai: 'Runs a batch of prompts in parallel and keeps answers lined up with inputs.' },
      { term: 'httpx.AsyncClient', means: 'An HTTP client like requests, but its calls can be awaited; base_url and headers are set once.', everyday: 'One phone line that can hold several calls on hold.', ai: 'The usual way to call model APIs from async web servers (FastAPI, Section 14).' },
      { term: 'batch endpoint', means: 'An API that takes many requests in one upload and returns all results later, often at a lower price.', everyday: 'Dropping off a bag of laundry and picking it up tomorrow.', ai: 'Good for big offline jobs like labelling or evaluation runs.' },
    ],
    lines: block(11),
    facts: [
      { label: 'Calls', value: '5' },
      { label: 'One by one', value: '≈ 8 s' },
      { label: 'gather()', value: '1.61 s', hot: true },
      { label: 'Speed-up', value: '5×' },
    ],
    view: () => row(
      codeBox(PY_ASYNC, 'python', 'batch.py'),
      col(
        timeline({ title: '5 calls one by one, then 5 at once', xMax: 10, tick: 2, unit: 30, labelW: 74, small: true, rows: [
          { label: 'one by one', bars: countries.map((c, i) => ({ from: 0.26 + i * 1.6, to: 0.26 + (i + 1) * 1.6, text: c, tone: (i % 2 ? 'b' : 'a') as Tone })) },
          ...countries.map((c, i) => ({ label: i === 0 ? 'gather()' : '', bars: [{ from: 8.26, to: 9.87, text: c, tone: 'keep' as Tone }] })),
        ] }),
        output(OUT_ASYNC, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Sessions',
    title: 'Reuse one connection: requests.Session',
    kind: 'Step',
    body: [
      'Before the first byte of a request goes out, your computer and the server open a <strong>connection</strong> (and for https:// also agree on encryption). <code>requests.get()</code> opens a new connection for every call and closes it after.',
      'A <code>requests.Session</code> keeps the connection open and reuses it, and it also holds settings such as headers so you set them once. The script made 200 calls each way: plain <code>requests.get</code> opened <strong>200</strong> connections; the Session opened <strong>1</strong>.',
      'On this computer that saves only 0.33 ms a call (1.68 → 1.35 ms), because the server is a few centimetres away. Over the internet, with encryption to set up, each new connection costs a network round trip or more, so a Session matters much more there. <code>httpx.Client</code> and <code>httpx.AsyncClient</code> (step 12) reuse connections the same way.',
    ],
    example: { title: 'Read the output', steps: [
      '<code>requests.get</code>: 1.68 ms per call, 200 connections opened.',
      '<code>Session.get</code>: 1.35 ms per call, 1 connection opened.',
      'Headers set on the Session, like the User-Agent here, go with every call without being passed again.',
      'Use <code>with requests.Session() as s:</code> so the connection is closed at the end.',
    ] },
    note: { title: 'In AI', text: 'Official model SDKs (the clients you import from openai or anthropic) keep one HTTP client inside them. Make the client once at start-up and reuse it, instead of making a new one per request.' },
    plain: [
      { term: 'connection', means: 'An open line between two computers that requests and replies travel over.', everyday: 'A phone call: dialling takes time, talking on an open line does not.', ai: 'Opening one per call wastes time on every model request.' },
      { term: 'requests.Session', means: 'An object that keeps connections open and remembers headers and other settings across calls.', everyday: 'Staying on the line instead of hanging up and redialling for each question.', ai: 'Use one Session for a whole batch of API calls.' },
      { term: 'keep-alive', means: 'The HTTP feature that leaves a connection open after a reply, ready for the next request.', everyday: 'Leaving the door propped open for the next delivery.', ai: 'What Session and httpx clients use under the hood.' },
    ],
    lines: block(12),
    facts: [
      { label: 'Calls', value: '200 each way' },
      { label: 'requests.get', value: '200 connections' },
      { label: 'Session', value: '1 connection', hot: true },
      { label: 'Per call', value: '1.68 → 1.35 ms' },
    ],
    view: () => row(
      codeBox(PY_SESSION, 'python', 'session.py'),
      col(
        output(OUT_SESSION, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'a') }),
        table({ title: 'what each one does', cols: ['', 'requests.get', 'Session.get'], wave: true, rows: [
          ['connection per call', 'new', 'reused'], ['headers', 'pass every time', 'set once'], ['best for', 'one quick call', 'many calls'],
        ], colTone: (j) => (j === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Validate',
    title: 'Check the reply’s shape: pydantic',
    kind: 'Step',
    body: [
      '<code>r.json()</code> gives a plain dict, and nothing checks it. If the provider changes its format, <code>data["reply"]["content"]</code> fails deep in your code with a <code>KeyError</code>, or worse, a wrong type flows on silently.',
      '<strong>pydantic</strong> lets you describe the shape you expect as a class with typed fields. <code>ChatReply.model_validate(r.json())</code> checks the whole reply at once and gives back an object, so you write <code>chat.reply.content</code> and your editor can autocomplete it.',
      'The fake server’s <code>tiny-old</code> model answers in an older format: the text is under <code>"text"</code>, not <code>"reply"</code>, and <code>output_tokens</code> is the string <code>"6 words"</code>. pydantic reported both problems by name, with the field path, in one <code>ValidationError</code>.',
    ],
    example: { title: 'Read the output', steps: [
      'tiny-1 passed: <code>chat.reply.content</code> is the sentence and <code>chat.usage.output_tokens</code> is the int 6.',
      'tiny-old: <strong>2 errors</strong>. <code>reply</code>: Field required. <code>usage.output_tokens</code>: not a valid integer.',
      'Each error gives the field path, what was wrong and the value it got.',
      'pydantic is lax by default: the string "3" would become the int 3, but "6 words" cannot (practice 5).',
    ] },
    note: { title: 'In AI', text: 'The same classes check the JSON a model writes when you ask for structured output, and FastAPI uses pydantic to check what clients send to your own API (Section 14).' },
    plain: [
      { term: 'pydantic BaseModel', means: 'A class whose typed fields describe the data you expect; it checks and converts data when you build it.', everyday: 'A form with labelled boxes that rejects a phone number in the date box.', ai: 'Catches a changed API format at the edge of your code, not deep inside it.' },
      { term: 'model_validate', means: 'Builds the object from a dict, checking every field, or raises ValidationError.', everyday: 'A customs check of a whole suitcase at the border.', ai: 'Run it on every API reply you depend on.' },
      { term: 'ValidationError', means: 'The error pydantic raises, listing every field that is missing or has the wrong type.', everyday: 'A marked exam paper showing every wrong answer, not just the first.', ai: 'Log it with the raw reply so you can see what the provider changed.' },
    ],
    lines: block(13),
    facts: [
      { label: 'tiny-1', value: 'valid', hint: '6 output tokens' },
      { label: 'tiny-old', value: '2 errors', hot: true },
      { label: 'Missing', value: 'reply' },
      { label: 'Wrong type', value: 'usage.output_tokens' },
    ],
    view: () => row(
      codeBox(PY_VALID, 'python', 'validate.py'),
      output(OUT_VALID, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 || i === 2 ? 'hot' : i === 3 || i === 6 ? 'a' : '') }),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about calling APIs',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'For AI engineering roles the favourites are 4 (rate limits), 5 (timeouts), 7 (streaming) and 9 (safe retries): they show whether your code survives a batch of 10,000 calls.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Never paste a real API key into a shared screen, a notebook you hand in or a code sample in an interview. Say “the key comes from an environment variable” and show os.environ.' },
    view: () => row(col(...API_QA.slice(0, 5)), col(...API_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise yourself before you look at the answers. The answers are one script (the last part of the code panel) run against the same fake server, and the output under it is its real output.',
      'Exercise 4 has no server: with <code>random.seed(0)</code> your delays should match exactly. Exercise 3’s time will differ a little on your computer, but the peak of 3 calls in flight should not.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number (page size, semaphore size, seed) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Combine them: page through the files (P1) and embed each name with at most 3 calls in flight (P3), retrying 429s with Retry-After (P2) and checking each reply with pydantic (P5).' },
    lines: block(14),
    view: () => row(
      col(...API_PRACTICE_CARDS),
      col(
        codeBox(PY_PRACTICE, 'python', 'practice.py'),
        output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  ],
};

