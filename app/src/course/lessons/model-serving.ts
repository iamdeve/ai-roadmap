// 16 · Model serving: what a model server does and where request time goes,
// ONNX export with ONNX Runtime, dynamic batching, workers per core, versions
// and hot swaps, shadow traffic and canaries, caching answers safely, overload
// with bounded queues, many models with an LRU cache, and a pre-launch
// contract check with a guide to serving tools. A real FastAPI + Uvicorn
// server, scikit-learn, skl2onnx and ONNX Runtime ran on a 4-core CPU machine;
// the LLM in part 7 and the 20 ms model in part 8 are timed stand-ins, and the
// 40 customer models in part 9 are copies of one model. LLM engines themselves
// are covered in 12 vLLM, and FastAPI basics in 14 FastAPI.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SERVER = String.raw`# 1. What a model server does, and where the time goes in one request (a real FastAPI + Uvicorn server on this machine)
import os
os.environ['OMP_NUM_THREADS'] = '1'          # one OpenMP thread per call, set before numpy and sklearn load (see the note)
import json, threading, time, warnings
import numpy as np, joblib, httpx, uvicorn
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
warnings.filterwarnings('ignore')
rng = np.random.default_rng(0)
X = rng.normal(size=(20000, 20)).astype(np.float32); y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
model = make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=200, random_state=0)).fit(X, y)
joblib.dump(model, '/tmp/serve-model-v1.joblib')

class Features(BaseModel):
    values: list[float] = Field(min_length=20, max_length=20)
app = FastAPI()
MODEL = {'version': 'risk-v1', 'model': joblib.load('/tmp/serve-model-v1.joblib')}   # loaded once at start-up
@app.post('/predict')
def predict(f: Features, response: Response):
    t0 = time.perf_counter(); x = np.asarray(f.values, dtype=np.float32)[None, :]       # Pydantic already parsed and validated the JSON
    t1 = time.perf_counter(); p = float(MODEL['model'].predict_proba(x)[0, 1])
    t2 = time.perf_counter()
    response.headers['Server-Timing'] = 'prep;dur=%.3f, model;dur=%.3f' % ((t1 - t0) * 1000, (t2 - t1) * 1000)
    return {'probability': round(p, 4), 'model_version': MODEL['version']}
@app.get('/health')
def health(): return {'ok': True}
server = uvicorn.Server(uvicorn.Config(app, port=8790, log_level='error'))
threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.05)

client = httpx.Client(base_url='http://127.0.0.1:8790')
body = {'values': X[0].tolist()}
for _ in range(20): client.post('/predict', json=body)                    # warm up
tot, prep, mod = [], [], []
for _ in range(300):
    t = time.perf_counter(); r = client.post('/predict', json=body); tot.append((time.perf_counter() - t) * 1000)
    st = dict(kv.split(';dur=') for kv in r.headers['server-timing'].split(', ')); prep.append(float(st['prep'])); mod.append(float(st['model']))
print('response:', r.json())
med = lambda a: float(np.median(a))
print('median per request: total %.2f ms = model %.2f ms + array prep %.3f ms + HTTP, JSON and validation %.2f ms' % (med(tot), med(mod), med(prep), med(tot) - med(mod) - med(prep)))
print('p95 total %.2f ms; the model is %.0f%% of the time for one row' % (np.percentile(tot, 95), 100 * med(mod) / med(tot)))
print('bad input:', client.post('/predict', json={'values': [1, 2, 3]}).status_code, '(422, rejected before it reaches the model)')`;
const OUT_SERVER = String.raw`response: {'probability': 0.9962, 'model_version': 'risk-v1'}
median per request: total 2.23 ms = model 1.14 ms + array prep 0.007 ms + HTTP, JSON and validation 1.08 ms
p95 total 2.80 ms; the model is 51% of the time for one row
bad input: 422 (422, rejected before it reaches the model)`;
const PY_ONNX = String.raw`# 2. Export to ONNX and serve with ONNX Runtime: same answers, a fraction of the time per call (measured)
import onnxruntime as ort
from skl2onnx import to_onnx
onx = to_onnx(model, X[:1], options={'zipmap': False}, target_opset=17)
open('/tmp/serve-model-v1.onnx', 'wb').write(onx.SerializeToString())
so = ort.SessionOptions(); so.intra_op_num_threads = 1                     # one thread per call; scale with more workers instead
sess = ort.InferenceSession('/tmp/serve-model-v1.onnx', so, providers=['CPUExecutionProvider'])
inp = sess.get_inputs()[0].name
print('ONNX graph: input %s %s, outputs %s, file %.0f KB' % (inp, sess.get_inputs()[0].shape, [o.name for o in sess.get_outputs()], len(onx.SerializeToString()) / 1024))
def bench(fn, x, reps):
    fn(x); t = time.perf_counter()
    for _ in range(reps): fn(x)
    return (time.perf_counter() - t) / reps * 1000
sk = lambda x: model.predict_proba(x)[:, 1]
ox = lambda x: sess.run(['probabilities'], {inp: x})[0][:, 1]
for n, reps in [(1, 200), (1000, 20)]:
    xb = X[:n]
    a, b = bench(sk, xb, reps), bench(ox, xb, reps)
    print('%4d row(s): scikit-learn %7.3f ms, ONNX Runtime %7.3f ms -> %5.1fx faster' % (n, a, b, a / b))
d = np.abs(sk(X[:5000]) - ox(X[:5000]))
print('5,000 rows: median difference %.1e, %d rows differ by more than 0.001 (largest %.3f), same decisions: %s' % (
      np.median(d), (d > 1e-3).sum(), d.max(), bool(((sk(X[:5000]) > 0.5) == (ox(X[:5000]) > 0.5)).all())))
print('ONNX compares tree thresholds in float32, so a value right at a threshold can take the other branch: test before you switch')`;
const OUT_ONNX = String.raw`ONNX graph: input X [None, 20], outputs ['label', 'probabilities'], file 382 KB
   1 row(s): scikit-learn   1.031 ms, ONNX Runtime   0.007 ms -> 142.6x faster
1000 row(s): scikit-learn   5.816 ms, ONNX Runtime   4.290 ms ->   1.4x faster
5,000 rows: median difference 3.0e-08, 2 rows differ by more than 0.001 (largest 0.017), same decisions: True
ONNX compares tree thresholds in float32, so a value right at a threshold can take the other branch: test before you switch`;
const PY_BATCH = String.raw`# 3. Dynamic batching: wait a few milliseconds to group requests, then run the model once (real asyncio load test)
import asyncio
from concurrent.futures import ThreadPoolExecutor
pool = ThreadPoolExecutor(max_workers=1)                                    # one model worker, like one GPU
async def run_model(rows):
    return await asyncio.get_running_loop().run_in_executor(pool, lambda: model.predict_proba(np.stack(rows))[:, 1])
class Batcher:
    def __init__(self, max_batch=32, max_wait=0.003):
        self.q, self.max_batch, self.max_wait, self.sizes = asyncio.Queue(), max_batch, max_wait, []
    async def predict(self, row):
        fut = asyncio.get_running_loop().create_future(); await self.q.put((row, fut)); return await fut
    async def loop(self):
        while True:
            items = [await self.q.get()]; deadline = time.perf_counter() + self.max_wait
            while len(items) < self.max_batch and (left := deadline - time.perf_counter()) > 0:   # fill the batch, or give up waiting
                try: items.append(await asyncio.wait_for(self.q.get(), left))
                except asyncio.TimeoutError: break
            probs = await run_model([r for r, _ in items]); self.sizes.append(len(items))
            for (_, f), p in zip(items, probs): f.set_result(float(p))
async def load_test(predict, n=3000, concurrency=64):
    lat, sem = [], asyncio.Semaphore(concurrency)
    async def one(i):
        async with sem:
            t = time.perf_counter(); await predict(X[i % len(X)]); lat.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter(); await asyncio.gather(*(one(i) for i in range(n)))
    return n / (time.perf_counter() - t), np.percentile(lat, 50), np.percentile(lat, 95)
async def main():
    rps, p50, p95 = await load_test(lambda row: run_model([row]))
    print('no batching:        %6.0f requests/s, p50 %6.1f ms, p95 %6.1f ms' % (rps, p50, p95))
    for wait in (0.001, 0.003):
        b = Batcher(max_wait=wait); task = asyncio.create_task(b.loop())
        rps, p50, p95 = await load_test(b.predict)
        print('batching, wait %d ms: %6.0f requests/s, p50 %6.1f ms, p95 %6.1f ms, average batch %.1f' % (wait * 1000, rps, p50, p95, np.mean(b.sizes)))
        task.cancel()
    b = Batcher(); task = asyncio.create_task(b.loop())
    t = time.perf_counter(); await b.predict(X[0]); alone = (time.perf_counter() - t) * 1000; task.cancel()
    print('a single request with nobody else around waits the full window: %.1f ms' % alone)
asyncio.run(main())`;
const OUT_BATCH = String.raw`no batching:           354 requests/s, p50  178.8 ms, p95  199.1 ms
batching, wait 1 ms:  15732 requests/s, p50    3.4 ms, p95    5.1 ms, average batch 31.9
batching, wait 3 ms:  15058 requests/s, p50    3.5 ms, p95    6.0 ms, average batch 31.9
a single request with nobody else around waits the full window: 6.7 ms`;
const PY_WORKERS = String.raw`# 4. Workers: one model copy per core multiplies throughput, and multiplies memory too (real processes on a 4-core machine)
import multiprocessing as mp
def worker(seconds, out):
    m = joblib.load('/tmp/serve-model-v1.joblib'); xb = X[:256]; n = 0; end = time.perf_counter() + seconds
    while time.perf_counter() < end: m.predict_proba(xb); n += len(xb)
    rss = int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) / 1024
    out.put((n, rss))
cores = os.cpu_count()
for k in (1, 2, 4, 8):
    out = mp.get_context('fork').Queue()
    ps = [mp.get_context('fork').Process(target=worker, args=(1.5, out)) for _ in range(k)]
    [p.start() for p in ps]; res = [out.get() for _ in ps]; [p.join() for p in ps]
    rows = sum(r[0] for r in res) / 1.5
    print('%d worker(s) on %d cores: %7s rows/s, resident memory %4.0f MB in total (%.0f MB each)' % (k, cores, f'{rows:,.0f}', sum(r[1] for r in res), res[0][1]))
print('past one worker per core, throughput stops growing; forked workers share some pages, separate servers share none')
print('on GPUs the rule is one process per GPU (or per MIG slice), each holding its own copy of the weights')`;
const OUT_WORKERS = String.raw`1 worker(s) on 4 cores: 116,736 rows/s, resident memory  201 MB in total (201 MB each)
2 worker(s) on 4 cores: 226,475 rows/s, resident memory  402 MB in total (201 MB each)
4 worker(s) on 4 cores: 455,680 rows/s, resident memory  803 MB in total (201 MB each)
8 worker(s) on 4 cores: 452,949 rows/s, resident memory 1606 MB in total (201 MB each)
past one worker per core, throughput stops growing; forked workers share some pages, separate servers share none
on GPUs the rule is one process per GPU (or per MIG slice), each holding its own copy of the weights`;
const PY_SWAP = String.raw`# 5. Versions and hot swaps: load the new model beside the old one, warm it up, switch in one step, keep the old one for rollback
y2 = (X[:, 0] * X[:, 1] + X[:, 2] + 0.3 * X[:, 3] > 0).astype(int)                   # v2: retrained on newer labels
model2 = make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=300, random_state=0)).fit(X, y2)
open('/tmp/serve-model-v2.onnx', 'wb').write(to_onnx(model2, X[:1], options={'zipmap': False}, target_opset=17).SerializeToString())
class Registry:
    def __init__(self): self.live, self.previous, self.lock = None, None, threading.Lock()
    def load(self, version, path, warm=True):
        s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        if warm:
            for _ in range(50): s.run(['probabilities'], {inp: X[:8]})          # first runs allocate memory: do them before traffic
        with self.lock: self.previous, self.live = self.live, (version, s)       # one reference swap: no request sees half a model
    def rollback(self):
        with self.lock: self.live, self.previous = self.previous, self.live
    def predict(self, x):
        version, s = self.live                                                   # read the reference once per request
        return version, float(s.run(['probabilities'], {inp: x})[0][0, 1])
reg = Registry(); reg.load('risk-v1', '/tmp/serve-model-v1.onnx')
def traffic(seconds, log):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        t = time.perf_counter()
        try: v, _ = reg.predict(X[7:8]); log.append((v, (time.perf_counter() - t) * 1000))
        except Exception as e: log.append(('error', 0))
log = []
ts = [threading.Thread(target=traffic, args=(0.6, log)) for _ in range(4)]; [t.start() for t in ts]
time.sleep(0.3); reg.load('risk-v2', '/tmp/serve-model-v2.onnx'); [t.join() for t in ts]
served = {v: sum(1 for x, _ in log if x == v) for v in ('risk-v1', 'risk-v2', 'error')}
print('4 threads of traffic, swap halfway: served %s' % served)
print('slowest v2 call: %.2f ms (a small CPU model; GPU models compile kernels on their first calls, so warm up before the swap)' % max(ms for v, ms in log if v == 'risk-v2'))
reg.rollback(); print('rollback: live is %s again, in one step, because the old session stayed loaded' % reg.live[0])`;
const OUT_SWAP = String.raw`4 threads of traffic, swap halfway: served {'risk-v1': 12547, 'risk-v2': 11258, 'error': 0}
slowest v2 call: 1.94 ms (a small CPU model; GPU models compile kernels on their first calls, so warm up before the swap)
rollback: live is risk-v1 again, in one step, because the old session stayed loaded`;
const PY_ROUTE = String.raw`# 6. Routing between versions: shadow traffic, a sticky canary by user, and the numbers that decide whether to go on
import hashlib
s_v1 = ort.InferenceSession('/tmp/serve-model-v1.onnx', so, providers=['CPUExecutionProvider'])
s_v2 = ort.InferenceSession('/tmp/serve-model-v2.onnx', so, providers=['CPUExecutionProvider'])
users = ['user-%05d' % i for i in range(20000)]
rows = np.random.default_rng(6).normal(size=(len(users), 20)).astype(np.float32)   # new requests, not training rows
p1 = s_v1.run(['probabilities'], {inp: rows})[0][:, 1]; p2 = s_v2.run(['probabilities'], {inp: rows})[0][:, 1]
flips = (p1 > 0.5) != (p2 > 0.5)
print('shadow: v2 scored a copy of all %s requests, users only saw v1; decisions differ on %.1f%%' % (f'{len(users):,}', 100 * flips.mean()))
print('  look at those %d before any user sees v2: are they the cases the new labels were meant to fix?' % flips.sum())
def bucket(user, salt='risk-v2-canary'): return int(hashlib.sha256((salt + user).encode()).hexdigest(), 16) % 100   # stable 0..99 per user
canary = np.array([bucket(u) < 5 for u in users])
print('canary 5%%: %d users get v2 (%.1f%%); a hash of the user id, so each user keeps the same version on every visit' % (canary.sum(), 100 * canary.mean()))
truth = rows[:, 0] * rows[:, 1] + rows[:, 2] + 0.3 * rows[:, 3] > 0                    # labels that arrive later
for name, p, m in [('v1 (95% of users)', p1, ~canary), ('v2 canary (5%)', p2, canary)]:
    print('  %-18s accuracy against later labels %.3f on %d users' % (name, ((p[m] > 0.5) == truth[m]).mean(), m.sum()))
print('go on to 25%, 50%, 100% only while v2 holds up on accuracy, latency and errors; the salt lets the next test pick new users')`;
const OUT_ROUTE = String.raw`shadow: v2 scored a copy of all 20,000 requests, users only saw v1; decisions differ on 7.5%
  look at those 1494 before any user sees v2: are they the cases the new labels were meant to fix?
canary 5%: 1018 users get v2 (5.1%); a hash of the user id, so each user keeps the same version on every visit
  v1 (95% of users)  accuracy against later labels 0.922 on 18982 users
  v2 canary (5%)     accuracy against later labels 0.972 on 1018 users
go on to 25%, 50%, 100% only while v2 holds up on accuracy, latency and errors; the salt lets the next test pick new users`;
const PY_CACHE = String.raw`# 7. Caching answers: exact matches are always safe, similar-question matches save more but can return the wrong answer
import re
from sklearn.feature_extraction.text import TfidfVectorizer
FAQ = {'refund_policy': ['how do I get a refund', 'how can I get my money back', 'what is your refund policy'],
       'cancel_sub': ['how do I cancel my subscription', 'stop my monthly plan', 'cancel my subscription'],
       'hours': ['what are your opening hours', 'when are you open', 'what time do you close']}
PRE, POST = ['', 'hi, ', 'hello! ', 'quick question: ', 'sorry, '], ['', '?', ' thanks', ' please', ' asap']
qrng = np.random.default_rng(3)
def request():
    if qrng.random() < 0.6:                                                # general questions: same answer for everyone
        k = list(FAQ)[qrng.integers(3)]; q = FAQ[k][qrng.integers(3)]
    else:                                                                  # personal questions: the answer depends on the order
        order = qrng.integers(10000, 20000); k = 'order %d' % order
        q = ['where is order %d', 'track order %d', 'has order %d shipped'][qrng.integers(3)] % order
    return PRE[qrng.integers(5)] + q + POST[qrng.integers(5)], k
stream = [request() for _ in range(3000)]
pairs = stream[:500]
LLM_MS, CACHE_MS = 900, 2                                                  # stand-in costs: model call vs cache lookup
norm = lambda q: re.sub(r'[^a-z0-9 ]', '', q.lower()).strip()           # keep digits: order 12 is not order 13
vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4)).fit([norm(q) for q, _ in pairs])   # fitted on early traffic
def run(mode, threshold=None):
    keys, answers, ms, hits, wrong = [], [], 0, 0, 0
    for q, intent in stream:
        k = norm(q) if mode != 'raw' else q
        if k in keys:                                                      # an exact match is always the same question
            hits += 1; ms += CACHE_MS; wrong += answers[keys.index(k)] != intent; continue
        personal = bool(re.search(r'\d', k))                               # mentions an order number: never reuse a similar answer
        if (mode == 'semantic' or (mode == 'safe' and not personal)) and keys:
            sims = (vec.transform([k]) @ vec.transform(keys).T).toarray()[0]
            j = int(sims.argmax())
            if sims[j] >= threshold:
                hits += 1; ms += CACHE_MS; wrong += answers[j] != intent; continue
        keys.append(k); answers.append(intent); ms += LLM_MS
    return hits / len(stream), wrong, ms / len(stream)
for name, args in [('exact, raw text', ('raw',)), ('exact, normalised', ('exact',)), ('similar, threshold 0.9', ('semantic', 0.9)),
                   ('similar, threshold 0.7', ('semantic', 0.7)), ('similar for general only, 0.7', ('safe', 0.7))]:
    hit, wrong, avg = run(*args)
    print('%-31s hit rate %5.1f%%, wrong answers served %4d, average latency %4.0f ms' % (name, 100 * hit, wrong, avg))`;
const OUT_CACHE = String.raw`exact, raw text                 hit rate  52.1%, wrong answers served    0, average latency  432 ms
exact, normalised               hit rate  53.6%, wrong answers served    0, average latency  419 ms
similar, threshold 0.9          hit rate  57.6%, wrong answers served    0, average latency  383 ms
similar, threshold 0.7          hit rate  70.5%, wrong answers served  320, average latency  267 ms
similar for general only, 0.7   hit rate  59.1%, wrong answers served    0, average latency  369 ms`;
const PY_OVERLOAD = String.raw`# 8. Overload: an unbounded queue makes everyone slow, a bounded queue with fast rejections keeps served requests fast
async def overload(max_queue, offered_rps=300, seconds=3.0, workers=4, service_s=0.02, deadline_s=1.0):
    slots = asyncio.Semaphore(workers); waiting = [0]; lat, rejected, late, wasted = [], 0, 0, 0
    async def handle(t0):
        nonlocal rejected, late, wasted
        if max_queue is not None and waiting[0] >= max_queue:
            rejected += 1; return                                          # 429 Too Many Requests, at once
        waiting[0] += 1
        async with slots:
            waiting[0] -= 1
            if max_queue is not None and time.perf_counter() - t0 > deadline_s:
                late += 1; return                                          # the client gave up already: skip the work
            await asyncio.sleep(service_s)                                 # stand-in for 20 ms of model time
        d = time.perf_counter() - t0
        if d > deadline_s: late += 1; wasted += 1                         # answered after the client stopped waiting
        else: lat.append(d * 1000)
    tasks, start, n = [], time.perf_counter(), int(offered_rps * seconds)
    for i in range(n):
        await asyncio.sleep(max(0, start + i / offered_rps - time.perf_counter()))
        tasks.append(asyncio.create_task(handle(time.perf_counter())))
    await asyncio.gather(*tasks)
    return n, len(lat), rejected, late, wasted, (np.percentile(lat, 95) if lat else 0)
async def main8():
    print('capacity: 4 workers x 20 ms = 200 requests/s; offered: 300 requests/s for 3 s; clients wait at most 1 s')
    for name, q in [('unbounded queue', None), ('queue limit 20 + 429', 20)]:
        n, ok, rej, late, wasted, p95 = await overload(q)
        print('  %-21s on time %4d of %d, rejected fast %4d, too late %4d (work wasted %4d), p95 of on-time %4.0f ms' % (name, ok, n, rej, late, wasted, p95))
asyncio.run(main8())`;
const OUT_OVERLOAD = String.raw`capacity: 4 workers x 20 ms = 200 requests/s; offered: 300 requests/s for 3 s; clients wait at most 1 s
  unbounded queue       on time  544 of 900, rejected fast    0, too late  356 (work wasted  356), p95 of on-time  952 ms
  queue limit 20 + 429  on time  604 of 900, rejected fast  296, too late    0 (work wasted    0), p95 of on-time  123 ms`;
const PY_MULTI = String.raw`# 9. Many models on one server: keep the popular ones loaded, load the rest on demand (an LRU cache with real loads)
import shutil
from collections import OrderedDict
os.makedirs('/tmp/tenants', exist_ok=True)
for t in range(40): shutil.copy('/tmp/serve-model-v1.onnx', '/tmp/tenants/tenant-%02d.onnx' % t)   # one fine-tuned model per customer
class ModelCache:
    def __init__(self, slots): self.slots, self.m, self.hits, self.misses, self.load_ms = slots, OrderedDict(), 0, 0, []
    def get(self, name):
        if name in self.m: self.m.move_to_end(name); self.hits += 1; return self.m[name]
        t = time.perf_counter()
        s = ort.InferenceSession('/tmp/tenants/%s.onnx' % name, so, providers=['CPUExecutionProvider'])
        self.load_ms.append((time.perf_counter() - t) * 1000); self.misses += 1
        self.m[name] = s
        if len(self.m) > self.slots: self.m.popitem(last=False)            # evict the least recently used model
        return s
w = 1 / np.arange(1, 41) ** 1.1
traffic = ['tenant-%02d' % k for k in np.random.default_rng(9).choice(40, 3000, p=w / w.sum())]   # a few big customers, a long tail
top = sorted({t: traffic.count(t) for t in set(traffic)}.items(), key=lambda x: -x[1])[:3]
print('3,000 requests over 40 customer models; busiest: %s' % ', '.join('%s %d' % kv for kv in top))
for slots in (4, 8, 16):
    c = ModelCache(slots)
    for name in traffic: c.get(name).run(['probabilities'], {inp: X[:1]})
    print('  %2d models in memory: hit rate %5.1f%%, %4d loads at %.1f ms median each' % (slots, 100 * c.hits / len(traffic), c.misses, np.median(c.load_ms)))
print('for LLMs the same idea serves many LoRA adapters on one base model: adapters are megabytes, the base stays loaded')`;
const OUT_MULTI = String.raw`3,000 requests over 40 customer models; busiest: tenant-00 784, tenant-01 383, tenant-02 273
   4 models in memory: hit rate  35.1%, 1947 loads at 4.4 ms median each
   8 models in memory: hit rate  53.2%, 1405 loads at 4.5 ms median each
  16 models in memory: hit rate  73.8%,  787 loads at 4.4 ms median each
for LLMs the same idea serves many LoRA adapters on one base model: adapters are megabytes, the base stays loaded`;
const PY_SHIP = String.raw`# 10. Before you ship: check the server against its contract, and pick a serving tool for the kind of model
checks = []
r = client.post('/predict', json=body); checks.append(('answers with a model version', 'model_version' in r.json()))
checks.append(('rejects bad input with 422', client.post('/predict', json={'values': ['a'] * 20}).status_code == 422))
checks.append(('health endpoint answers', client.get('/health').status_code == 200))
lat = []
for i in range(300):
    t = time.perf_counter(); client.post('/predict', json={'values': X[i].tolist()}); lat.append((time.perf_counter() - t) * 1000)
checks.append(('p95 under the 20 ms target (%.1f ms)' % np.percentile(lat, 95), np.percentile(lat, 95) < 20))
checks.append(('separate readiness check while the model loads', any(getattr(rt, 'path', '') == '/ready' for rt in app.routes)))
for name, ok in checks: print('  %-48s %s' % (name, 'pass' if ok else 'MISSING'))
TOOLS = [('FastAPI + ONNX Runtime', 'small and classic models, full control'), ('NVIDIA Triton', 'many frameworks, GPU batching, ensembles'),
         ('KServe', 'serving on Kubernetes: autoscaling, canaries, scale to zero'), ('BentoML / Ray Serve', 'Python-first pipelines of several models'),
         ('vLLM / SGLang / TGI', 'LLMs: continuous batching, paged KV cache (12 vLLM)')]
for t, use in TOOLS: print('%-24s %s' % (t, use))
server.should_exit = True`;
const OUT_SHIP = String.raw`  answers with a model version                     pass
  rejects bad input with 422                       pass
  health endpoint answers                          pass
  p95 under the 20 ms target (2.6 ms)              pass
  separate readiness check while the model loads   MISSING
FastAPI + ONNX Runtime   small and classic models, full control
NVIDIA Triton            many frameworks, GPU batching, ensembles
KServe                   serving on Kubernetes: autoscaling, canaries, scale to zero
BentoML / Ray Serve      Python-first pipelines of several models
vLLM / SGLang / TGI      LLMs: continuous batching, paged KV cache (12 vLLM)`;
const SERVE_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Batching: one model call costs 1 ms of fixed overhead plus 0.03 ms per row. What throughput do you get with
#     batches of 1 and of 32, if the model runs calls back to back?
for b in (1, 32): print(f'P1 batch {b}: {b / (1 + 0.03 * b) * 1000:,.0f} rows per second')

# P2. Batch window: requests arrive at 2,000 per second and the window is 5 ms, with at most 32 per batch.
#     About how many requests are in a batch, and what is the extra wait for the first request in it?
print(f'P2 about {min(32, 2000 * 0.005):.0f} per batch; the first request waits up to 5 ms extra')

# P3. Workers: one process handles 116,000 rows/s and uses 200 MB. On 4 cores with 1.5 GB for the service,
#     how many workers can you run, and what throughput?
w = min(4, math.floor(1500 / 200))
print(f'P3 {w} workers (cores limit it, memory would allow {1500 // 200}); about {w * 116_000:,} rows/s')

# P4. Cache: 60% of questions are general and a similar-question cache hits 70% of those; personal questions are never
#     reused. A model call is 900 ms and a cache hit 2 ms. Average latency?
hit = 0.6 * 0.7
print(f'P4 hit rate {hit:.0%}; average {hit * 2 + (1 - hit) * 900:.0f} ms')

# P5. Overload: capacity is 200 requests/s and 300 arrive per second. With an unbounded queue, how many requests are
#     waiting after 10 s, and how long does a new request wait?
backlog = (300 - 200) * 10
print(f'P5 {backlog:,} waiting; a new request waits {backlog / 200:.0f} s, so reject early instead')`;
const SERVE_OUT_PRACTICE = String.raw`P1 batch 1: 971 rows per second
P1 batch 32: 16,327 rows per second
P2 about 10 per batch; the first request waits up to 5 ms extra
P3 4 workers (cores limit it, memory would allow 7); about 464,000 rows/s
P4 hit rate 42%; average 523 ms
P5 1,000 waiting; a new request waits 5 s, so reject early instead`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['what a model server does', PY_SERVER],
  ['ONNX Runtime', PY_ONNX],
  ['dynamic batching', PY_BATCH],
  ['workers', PY_WORKERS],
  ['versions and hot swaps', PY_SWAP],
  ['shadow and canary', PY_ROUTE],
  ['caching answers', PY_CACHE],
  ['overload', PY_OVERLOAD],
  ['many models', PY_MULTI],
  ['before you ship', PY_SHIP],
  ['practice: solutions', SERVE_PY_PRACTICE],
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

const SERVE_QA = [
  card('1. What does a model server do, and where does the time go?', 'It loads the model once, accepts requests over HTTP or gRPC, validates input, runs the model and returns a versioned answer, with health checks, metrics and limits around it (step 1). For one row on this machine a request took 2.23 ms in total: 1.14 ms in the model and about 1.08 ms in HTTP, JSON and validation. Bad input got 422 before reaching the model. Set OMP_NUM_THREADS=1 per worker, or library thread pools fight over the cores.'),
  card('2. Why convert a model to ONNX for serving?', 'ONNX is a standard graph format and ONNX Runtime is a fast engine for it, without Python overhead per call (step 2). One row took 1.031 ms in scikit-learn and 0.007 ms in ONNX Runtime; 1,000 rows, 5.8 vs 4.3 ms. Always compare outputs: 2 of 5,000 rows differed by more than 0.001 (up to 0.017) because trees compare thresholds in float32, though every decision matched. GPUs use TensorRT the same way.'),
  card('3. What is dynamic batching and what does it cost?', 'The server waits a few milliseconds to collect requests and runs the model once for the whole batch (step 3). With one model worker and 64 concurrent clients, single calls gave 354 requests/s and a p50 of 178.8 ms (queueing); batching up to 32 with a 1 ms window gave 15,732 requests/s and a p50 of 3.4 ms. The cost: a lone request waits the window (6.7 ms here). Triton and vLLM batch for you.'),
  card('4. How many model workers should a machine run?', 'About one per core for CPU models, and one per GPU or MIG slice for GPU models (step 4). Throughput grew from 116,736 rows/s with 1 worker to 455,680 with 4 on 4 cores, and stopped growing at 8. Memory grows with every copy (201 MB each here), so memory can be the limit before cores. Big models share one process per GPU and batch inside it instead.'),
  card('5. How do you deploy a new model version without downtime?', 'Load the new version beside the old, warm it up, switch with one reference swap, and keep the old one loaded for an instant rollback (step 5). Four threads of traffic during the swap got 12,547 answers from v1, 11,258 from v2 and 0 errors. Return the model version in every response so logs show which model answered, and warm GPU models before the switch because first calls compile kernels.'),
  card('6. What are shadow traffic and canaries?', 'Shadow mode sends a copy of real requests to the new model without showing its answers; a canary shows the new model to a small, sticky share of users (step 6). In shadow, v2 disagreed with v1 on 7.5% of 20,000 requests, 1,494 cases to inspect. The canary gave v2 to 5.1% of users by hashing their id; v2 scored 0.972 against later labels vs 0.922 for v1. Widen in steps only while accuracy, latency and errors hold.'),
  card('7. When is a cache safe for model answers?', 'Exact-match caches are safe; similar-question (semantic) caches save more but can return someone else’s answer (step 7). Exact matching hit 52-54% of requests. A similar-question cache at threshold 0.7 hit 70.5% but served 320 wrong answers, because “where is order 12345” looks like “where is order 12346”. Using it only for general questions hit 59.1% with no wrong answers. Never reuse answers that depend on the user, and do not normalise away digits.'),
  card('8. How should a model server behave under overload?', 'Bound the queue, reject quickly (429) when it is full, and drop work whose client has already given up (step 8). At 300 requests/s against a capacity of 200, an unbounded queue answered 356 requests after the 1 s deadline, wasted work, and pushed p95 to 952 ms. A queue limit of 20 rejected 296 at once and kept p95 at 123 ms for the 604 served on time. Clients should retry with backoff.'),
  card('9. How do you serve many models on one server?', 'Keep the most-used models in memory and load others on demand with an LRU cache, sized by memory (step 9). With 40 customer models and skewed traffic, 4 slots hit 35.1%, 8 hit 53.2% and 16 hit 73.8%, each miss costing a load (about 4.4 ms here, seconds for big models). For LLMs, serve many LoRA adapters on one base model loaded once.'),
  card('10. What do you check before shipping a model server, and which tool would you use?', 'A contract: versioned answers, 422 on bad input, health and readiness endpoints, latency under target, timeouts and limits (step 10). Our server passed four checks with p95 2.6 ms but had no separate readiness check. Tools: FastAPI with ONNX Runtime for small models, Triton for many frameworks and GPU batching, KServe on Kubernetes, BentoML or Ray Serve for Python pipelines, and vLLM, SGLang or TGI for LLMs.'),
];

const SERVE_PRACTICE_CARDS = [
  card('P1. Batching', 'A model call costs 1 ms plus 0.03 ms per row. What throughput do batches of 1 and of 32 give, with calls back to back?'),
  card('P2. Batch window', 'Requests arrive at 2,000 a second; the window is 5 ms, with at most 32 per batch. About how many per batch, and how long can the first one wait?'),
  card('P3. Workers', 'One process gives 116,000 rows/s and uses 200 MB. With 4 cores and 1.5 GB, how many workers and what throughput?'),
  card('P4. Cache', '60% of questions are general and a similar-question cache hits 70% of those; a model call is 900 ms, a hit 2 ms. What is the average latency?'),
  card('P5. Overload', 'Capacity is 200 requests/s and 300 arrive each second. With an unbounded queue, how many wait after 10 s, and how long does a new request wait?'),
  card('Say it out loud', 'In one minute: “Your model API is slow and falls over at peak traffic. What would you change, from the model file to the server?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-model-serving',
  code,
  factsTitle: 'Model Serving',
  factsFoot: 'A model server loads a model once and answers requests with validated input, a versioned output, health checks and limits. Make it fast with an efficient runtime (ONNX Runtime, TensorRT), dynamic batching and one worker per core or GPU. Ship versions with hot swaps, shadow traffic and canaries, cache only what is safe to reuse, bound queues under overload, and keep popular models loaded when you host many.',
  steps: [
  {
    label: 'What a server does',
    title: 'What a model server does, and where the time goes in one request',
    kind: 'Concept',
    body: [
      '<strong>Model serving</strong> means running a trained model behind an API so apps can use it: <strong>online</strong> (one request, an answer in milliseconds), <strong>batch</strong> (score a million rows tonight) or <strong>streaming</strong> (score events as they arrive). This lesson is about online serving.',
      'A real FastAPI + Uvicorn server loaded a gradient-boosted risk model once at start-up. Each request took <strong>2.23 ms</strong> median: <strong>1.14 ms</strong> in the model and about 1.08 ms in HTTP, JSON and Pydantic validation; p95 was 2.80 ms. Input with 3 values instead of 20 got <strong>422</strong> before reaching the model, and every answer carried model_version risk-v1.',
      'One setting mattered a lot: OMP_NUM_THREADS=1. Without it, the model’s own thread pool and the server’s request threads fought over the 4 cores, and each call was many times slower on this machine.',
    ],
    example: { title: 'A request’s path', steps: [
      'Parse and validate the input',
      'Turn it into model features',
      'Run the model',
      'Return the answer and version',
    ] },
    note: { title: 'In practice', text: 'Return the model version in every response and log it, so any answer can be traced to the exact model. Load models in the lifespan handler (14 FastAPI), never per request.' },
    plain: [
      { term: 'online serving', means: 'Answers per request, in milliseconds.', everyday: 'A shop counter.', ai: '2.23 ms.' },
      { term: 'batch scoring', means: 'Many rows at once, offline.', everyday: 'Marking all the exams at night.', ai: 'Nightly job.' },
      { term: 'model version', means: 'Which model gave this answer.', everyday: 'An edition number on a book.', ai: 'risk-v1.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Total per request', value: '2.23 ms' },
      { label: 'In the model', value: '1.14 ms', hot: true },
      { label: 'HTTP, JSON, validation', value: '1.08 ms' },
      { label: 'Bad input', value: '422' },
    ],
    view: () => row(
      table({ title: 'one request, median', cols: ['ms'],
        rows: [['1.14'], ['0.007'], ['1.08'], ['2.23']],
        lead: (i) => ['model', 'array prep', 'HTTP, JSON, validation', 'total'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_SERVER, 'python', 'model_server.py'), output(OUT_SERVER, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'ONNX Runtime',
    title: 'Export to ONNX and serve with ONNX Runtime: the same answers in a fraction of the time per call',
    kind: 'Step',
    body: [
      '<strong>ONNX</strong> is a standard file format for model graphs, and <strong>ONNX Runtime</strong> is a fast C++ engine that runs it from Python, C#, Java or JavaScript. skl2onnx exported the scikit-learn pipeline (scaler + gradient boosting) to a 382 KB file.',
      'For one row, scikit-learn took <strong>1.031 ms</strong> and ONNX Runtime <strong>0.007 ms</strong>, about 143x faster, because almost all of scikit-learn’s time per call is Python overhead. For 1,000 rows the gap shrank to 1.4x (5.8 vs 4.3 ms): the real work dominates.',
      'Always compare outputs before switching. Over 5,000 rows the median difference was 3e-8, but <strong>2 rows</strong> differed by more than 0.001 (up to 0.017): ONNX compares tree thresholds in float32, so a value right at a threshold can take the other branch. Every decision still matched.',
    ],
    example: { title: 'Switching runtime', steps: [
      'Export with a sample input',
      'Compare outputs on real data',
      'Check decisions at your cut-off',
      'Benchmark single and batch calls',
    ] },
    note: { title: 'In practice', text: 'PyTorch models export with torch.onnx.export, and on NVIDIA GPUs TensorRT goes further with fused kernels and lower precision. Keep the original model too, so you can re-export when the converter improves.' },
    plain: [
      { term: 'ONNX', means: 'Standard format for model graphs.', everyday: 'PDF for models.', ai: '382 KB file.' },
      { term: 'ONNX Runtime', means: 'Engine that runs ONNX files.', everyday: 'A PDF reader.', ai: '0.007 ms a row.' },
      { term: 'per-call overhead', means: 'Fixed cost of every call.', everyday: 'Queuing at the till, however small the order.', ai: '1 ms in sklearn.' },
    ],
    lines: part(2),
    facts: [
      { label: 'One row, scikit-learn', value: '1.031 ms' },
      { label: 'One row, ONNX Runtime', value: '0.007 ms', hot: true },
      { label: '1,000 rows', value: '5.8 vs 4.3 ms' },
      { label: 'Rows off by > 0.001', value: '2 of 5,000' },
    ],
    view: () => row(
      table({ title: 'time per call', cols: ['scikit-learn', 'ONNX Runtime', 'speed-up'],
        rows: [['1.031 ms', '0.007 ms', '142.6x'], ['5.816 ms', '4.290 ms', '1.4x']],
        lead: (i) => ['1 row', '1,000 rows'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_ONNX, 'python', 'onnx_runtime.py'), output(OUT_ONNX, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Dynamic batching',
    title: 'Dynamic batching: wait a few milliseconds to group requests, then run the model once',
    kind: 'Step',
    body: [
      'When each call has a fixed cost, running requests one by one wastes most of it. <strong>Dynamic batching</strong> holds each request for a moment, groups whatever arrives, runs the model once and hands each caller its own answer. GPUs benefit even more, as 16 GPU Infrastructure showed.',
      'An asyncio load test with 64 concurrent clients and one model worker: one call per request gave <strong>354</strong> requests/s, and requests queued so long that the p50 was 178.8 ms. Batching up to 32 with a 1 ms window gave <strong>15,732</strong> requests/s with a p50 of <strong>3.4 ms</strong>.',
      'The cost: with nobody else around, a request waits the whole window. The 3 ms setting made a lone request take 6.7 ms. Pick the window from your latency target, and cap the batch size by memory.',
    ],
    example: { title: 'Two knobs', steps: [
      'max_batch: memory and latency cap',
      'max_wait: extra delay you accept',
      'Batch fills, or the wait ends',
      'One model call, answers split back',
    ] },
    note: { title: 'In practice', text: 'Triton’s dynamic batcher, TorchServe and Ray Serve’s @serve.batch do this for you; LLM engines go further with continuous batching (12 vLLM). Measure at your real concurrency: batching helps only when requests overlap.' },
    plain: [
      { term: 'dynamic batching', means: 'Grouping requests that arrive close together.', everyday: 'A lift waiting a moment for more people.', ai: '354 -> 15,732 req/s.' },
      { term: 'batch window', means: 'How long to wait for more.', everyday: 'Holding the lift door.', ai: '1-3 ms.' },
      { term: 'queueing delay', means: 'Time waiting before service.', everyday: 'Standing in line.', ai: 'p50 178.8 ms.' },
    ],
    lines: part(3),
    facts: [
      { label: 'One by one', value: '354 req/s, p50 178.8 ms' },
      { label: 'Batched, 1 ms window', value: '15,732 req/s', hot: true },
      { label: 'Batched p50', value: '3.4 ms' },
      { label: 'Lone request, 3 ms window', value: '6.7 ms' },
    ],
    view: () => row(
      table({ title: '64 concurrent clients, one model worker', cols: ['requests/s', 'p50', 'p95'],
        rows: [['354', '178.8 ms', '199.1 ms'], ['15,732', '3.4 ms', '5.1 ms'], ['15,058', '3.5 ms', '6.0 ms']],
        lead: (i) => ['no batching', 'batch, 1 ms window', 'batch, 3 ms window'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_BATCH, 'python', 'dynamic_batching.py'), output(OUT_BATCH, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Workers',
    title: 'Workers: one model copy per core multiplies throughput, and multiplies memory too',
    kind: 'Step',
    body: [
      'A single Python process uses about one core for a CPU model. Running several <strong>worker processes</strong>, each with its own copy of the model, spreads work across cores; Uvicorn and Gunicorn do this with --workers.',
      'On this 4-core machine, throughput went from <strong>116,736</strong> rows/s with 1 worker to 226,475 with 2 and <strong>455,680</strong> with 4. With 8 workers it stayed at 452,949: more workers than cores only adds switching.',
      'Each worker held its own copy in memory: about 201 MB resident each, so 803 MB for 4. Memory often runs out before cores. GPU models are different: run one process per GPU (or MIG slice) and batch inside it.',
    ],
    example: { title: 'Sizing workers', steps: [
      'CPU model: about one per core',
      'GPU model: one per GPU',
      'Check memory per copy',
      'Load-test, then add replicas',
    ] },
    note: { title: 'In practice', text: 'On Kubernetes, many teams run one worker per container and scale replicas instead, so each pod’s requests and limits match one model copy. The same OMP_NUM_THREADS=1 rule applies inside every worker.' },
    plain: [
      { term: 'worker process', means: 'A separate copy of the server.', everyday: 'Another cashier.', ai: '4 on 4 cores.' },
      { term: 'resident memory', means: 'RAM a process really uses.', everyday: 'Floor space each cashier takes.', ai: '201 MB each.' },
      { term: 'oversubscription', means: 'More busy threads than cores.', everyday: 'Too many cooks.', ai: '8 workers.' },
    ],
    lines: part(4),
    facts: [
      { label: '1 worker', value: '116,736 rows/s' },
      { label: '4 workers', value: '455,680 rows/s', hot: true },
      { label: '8 workers', value: '452,949 rows/s' },
      { label: 'Memory each', value: 'about 201 MB' },
    ],
    view: () => row(
      table({ title: '4-core machine', cols: ['rows/s', 'memory'],
        rows: [['116,736', '201 MB'], ['226,475', '402 MB'], ['455,680', '803 MB'], ['452,949', '1,606 MB']],
        lead: (i) => ['1 worker', '2 workers', '4 workers', '8 workers'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_WORKERS, 'python', 'workers.py'), output(OUT_WORKERS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Versions and hot swaps',
    title: 'Versions and hot swaps: load the new model beside the old, switch in one step, keep the old for rollback',
    kind: 'Step',
    body: [
      'Restarting a server to change models drops requests. A <strong>hot swap</strong> loads the new version next to the old one, warms it up, and then replaces one reference, so each request uses either the old model or the new one, never a mix.',
      'Four threads sent requests non-stop while v2 replaced v1 halfway: <strong>12,547</strong> answers came from v1, <strong>11,258</strong> from v2, and <strong>0 errors</strong>. The slowest v2 call took 1.94 ms. GPU models need a real warm-up, because their first calls compile kernels.',
      'The old session stayed loaded, so <strong>rollback</strong> was one more reference swap. Model registries (15 Model Versioning) decide which version is live; the server only follows.',
    ],
    example: { title: 'Safe swap', steps: [
      'Load v2 beside v1',
      'Warm up v2',
      'Swap one reference',
      'Keep v1 for rollback',
    ] },
    note: { title: 'In practice', text: 'On Kubernetes the common alternative is a rolling update of pods with the new model (16 Kubernetes). In-process swaps suit servers that host many models or must not lose warm caches.' },
    plain: [
      { term: 'hot swap', means: 'Changing models without stopping.', everyday: 'Changing a tyre while rolling, in films only.', ai: '0 errors.' },
      { term: 'warm-up', means: 'Calls before real traffic.', everyday: 'Stretching before a run.', ai: 'Compile kernels first.' },
      { term: 'rollback', means: 'Back to the previous version.', everyday: 'Undo.', ai: 'One swap.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Answers from v1', value: '12,547' },
      { label: 'Answers from v2', value: '11,258' },
      { label: 'Errors during swap', value: '0', hot: true },
      { label: 'Rollback', value: 'one reference swap' },
    ],
    view: () => row(
      table({ title: 'swap under load', cols: ['result'],
        rows: [['12,547'], ['11,258'], ['0'], ['1.94 ms']],
        lead: (i) => ['served by v1', 'served by v2', 'errors', 'slowest v2 call'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SWAP, 'python', 'hot_swap.py'), output(OUT_SWAP, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Shadow and canary',
    title: 'Routing between versions: shadow traffic, a sticky canary by user, and the numbers that decide',
    kind: 'Step',
    body: [
      'In <strong>shadow</strong> mode the new model scores a copy of every real request, but users only see the old model’s answer. v2 disagreed with v1 on <strong>7.5%</strong> of 20,000 requests, 1,494 cases to look at before any user is affected.',
      'A <strong>canary</strong> then shows v2 to a small share of users. Hashing each user id with a salt gave 1,018 users (5.1%) the new model, and each user keeps the same version on every visit, so their experience is consistent and comparisons are fair.',
      'Against labels that arrived later, the canary scored <strong>0.972</strong> and v1 <strong>0.922</strong>. Go on to 25%, 50% and 100% only while v2 also holds up on latency and errors, as in 15 CI/CD Pipelines.',
    ],
    example: { title: 'Release ladder', steps: [
      'Shadow: compare, no risk',
      'Canary: 5% of users, sticky',
      'Widen while metrics hold',
      'Roll back on any alarm',
    ] },
    note: { title: 'In practice', text: 'Shadow traffic doubles model cost while it runs, so sample it. Never let shadow calls do side effects such as sending emails or charging money.' },
    plain: [
      { term: 'shadow traffic', means: 'New model sees requests, users do not see it.', everyday: 'A trainee watching without serving.', ai: '7.5% disagree.' },
      { term: 'canary', means: 'New version for a few users first.', everyday: 'Tasting before serving.', ai: '5.1% of users.' },
      { term: 'sticky routing', means: 'Same user, same version.', everyday: 'Same waiter all evening.', ai: 'Hash of user id.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Shadow disagreement', value: '7.5%' },
      { label: 'Canary users', value: '1,018 (5.1%)' },
      { label: 'v1 accuracy', value: '0.922' },
      { label: 'v2 canary accuracy', value: '0.972', hot: true },
    ],
    view: () => row(
      table({ title: 'two ways to try v2', cols: ['users see v2?', 'what you learn'],
        rows: [['no', 'where v1 and v2 differ (1,494 cases)'], ['5.1% of users', 'real accuracy: 0.972 vs 0.922']],
        lead: (i) => ['shadow', 'canary'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_ROUTE, 'python', 'shadow_canary.py'), output(OUT_ROUTE, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Caching answers',
    title: 'Caching answers: exact matches are always safe, similar-question matches can return the wrong answer',
    kind: 'Step',
    body: [
      'A slow model call (a 900 ms stand-in LLM here) is worth skipping when the same question comes again. 3,000 support questions mixed general ones (refunds, opening hours) with personal ones (“where is order 12345”). An <strong>exact-match cache</strong> hit 52.1% on raw text and 53.6% after normalising case and punctuation, with no wrong answers.',
      'A <strong>similar-question (semantic) cache</strong> reuses the answer of the closest earlier question. At a 0.9 similarity threshold it hit 57.6% safely. At 0.7 it hit <strong>70.5%</strong>, but served <strong>320 wrong answers</strong>: “where is order 12345” looks almost like “where is order 12346”.',
      'Using similar-question matching only for general questions hit 59.1% with <strong>0 wrong</strong>. While building this, a normaliser that removed digits made every order question look the same; keep anything that changes the answer.',
    ],
    example: { title: 'Cache rules', steps: [
      'Exact match: safe',
      'Similar match: general questions only',
      'Never across users or accounts',
      'Expire when data changes',
    ] },
    note: { title: 'In practice', text: 'Include the model version and prompt version in the cache key, so a new model does not serve old answers. LLM providers also offer prompt caching, which reuses the shared start of prompts rather than whole answers.' },
    plain: [
      { term: 'exact cache', means: 'Reuse for the same input.', everyday: 'Same question, same answer.', ai: '53.6% hits.' },
      { term: 'semantic cache', means: 'Reuse for similar inputs.', everyday: '“Close enough” answers.', ai: '320 wrong at 0.7.' },
      { term: 'threshold', means: 'How similar counts as the same.', everyday: 'How strict the bouncer is.', ai: '0.9 vs 0.7.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Exact, normalised', value: '53.6% hits, 0 wrong' },
      { label: 'Similar at 0.7', value: '70.5% hits, 320 wrong', hot: true },
      { label: 'Similar, general only', value: '59.1% hits, 0 wrong' },
      { label: 'Model call (stand-in)', value: '900 ms' },
    ],
    view: () => row(
      table({ title: '3,000 questions', cols: ['hit rate', 'wrong answers', 'average ms'],
        rows: [['53.6%', '0', '419'], ['57.6%', '0', '383'], ['70.5%', '320', '267'], ['59.1%', '0', '369']],
        lead: (i) => ['exact, normalised', 'similar, 0.9', 'similar, 0.7', 'similar, general only'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_CACHE, 'python', 'answer_cache.py'), output(OUT_CACHE, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Overload',
    title: 'Overload: an unbounded queue makes everyone slow, a bounded queue with fast rejections keeps served requests fast',
    kind: 'Step',
    body: [
      'Every server has a capacity: here 4 workers × 20 ms per request = 200 requests/s. During a spike of <strong>300 requests/s</strong> for 3 seconds, the extra has to go somewhere. Clients give up after 1 second.',
      'With an <strong>unbounded queue</strong>, everything waited: 356 requests were answered after their client had gone, which is wasted work, and the p95 of the rest was <strong>952 ms</strong>.',
      'With a <strong>queue limit of 20</strong>, 296 requests got an immediate 429 Too Many Requests, and the server skipped work for clients that had already given up. More requests were answered on time (604 vs 544) and their p95 stayed at <strong>123 ms</strong>. Clients retry with backoff, and the autoscaler adds capacity.',
    ],
    example: { title: 'Under pressure', steps: [
      'Bound the queue',
      'Reject fast with 429',
      'Drop work past its deadline',
      'Clients retry with backoff',
    ] },
    note: { title: 'In practice', text: 'Pass the client’s deadline through to the model server (as gRPC deadlines do) so it can skip expired work. Shed low-priority traffic first, such as batch jobs, before interactive users.' },
    plain: [
      { term: 'load shedding', means: 'Refusing work you cannot do in time.', everyday: '“Kitchen full, come back in 10 minutes.”', ai: '296 rejected.' },
      { term: '429', means: 'HTTP status: too many requests.', everyday: 'A busy signal.', ai: 'Instant reply.' },
      { term: 'deadline', means: 'When the answer stops being useful.', everyday: 'The bus has left.', ai: '1 s.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Capacity vs offered', value: '200 vs 300 req/s' },
      { label: 'Unbounded: answered too late', value: '356', hot: true },
      { label: 'Unbounded p95', value: '952 ms' },
      { label: 'Bounded p95', value: '123 ms' },
    ],
    view: () => row(
      table({ title: '900 requests in 3 s', cols: ['on time', 'rejected fast', 'too late', 'p95'],
        rows: [['544', '0', '356', '952 ms'], ['604', '296', '0', '123 ms']],
        lead: (i) => ['unbounded queue', 'limit 20 + 429'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_OVERLOAD, 'python', 'overload.py'), output(OUT_OVERLOAD, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Many models',
    title: 'Many models on one server: keep the popular ones loaded, load the rest on demand',
    kind: 'Step',
    body: [
      'Some products have a model per customer, per language or per fine-tune. Loading all of them may not fit in memory, so a server keeps a <strong>least-recently-used (LRU) cache</strong> of loaded models and loads others when asked.',
      'With 40 customer models and skewed traffic (the busiest customer sent 784 of 3,000 requests), keeping 4 models loaded hit <strong>35.1%</strong>, 8 hit 53.2% and 16 hit <strong>73.8%</strong>. Each miss loaded a model, about 4.4 ms for this small file, but seconds for large models.',
      'For LLMs the same idea works better with <strong>LoRA adapters</strong> (08 Fine-Tuning): the base model stays loaded once and only the small adapters change, which vLLM and others can serve together.',
    ],
    example: { title: 'Multi-model serving', steps: [
      'Count memory per model',
      'Keep the hot ones loaded',
      'Load others on demand',
      'Route big customers to warm servers',
    ] },
    note: { title: 'In practice', text: 'Triton and KServe ModelMesh manage this for you. Watch the miss rate: when misses cause slow requests, add memory or route each customer to the same server so its model stays warm.' },
    plain: [
      { term: 'LRU cache', means: 'Evicts what was used longest ago.', everyday: 'Clearing the least-used apps.', ai: '16 slots, 73.8%.' },
      { term: 'multi-tenant', means: 'Many customers on one system.', everyday: 'Shops in one mall.', ai: '40 models.' },
      { term: 'LoRA adapter', means: 'Small add-on weights for a base model.', everyday: 'A lens on a camera.', ai: 'Megabytes each.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Models', value: '40' },
      { label: '4 loaded', value: '35.1% hits' },
      { label: '16 loaded', value: '73.8% hits', hot: true },
      { label: 'Load on a miss', value: 'about 4.4 ms here' },
    ],
    view: () => row(
      table({ title: '3,000 requests, 40 models', cols: ['hit rate', 'loads'],
        rows: [['35.1%', '1,947'], ['53.2%', '1,405'], ['73.8%', '787']],
        lead: (i) => ['4 in memory', '8 in memory', '16 in memory'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_MULTI, 'python', 'many_models.py'), output(OUT_MULTI, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Before you ship',
    title: 'Before you ship: check the server against its contract, and pick a serving tool for the kind of model',
    kind: 'Step',
    body: [
      'A serving <strong>contract</strong> is what callers and operators rely on: versioned answers, clear errors for bad input, health and readiness endpoints, a latency target, timeouts and limits. The checks ran against the live server.',
      'It passed four: answers carry model_version, bad input gets 422, /health answers, and p95 was <strong>2.6 ms</strong> against a 20 ms target. It failed one: there is no separate <strong>readiness</strong> check, so Kubernetes would send traffic before a large model finishes loading (16 Kubernetes).',
      'Pick tools by model type: FastAPI with ONNX Runtime for small and classic models; <strong>Triton</strong> for many frameworks and GPU batching; <strong>KServe</strong> for autoscaling and canaries on Kubernetes; BentoML or Ray Serve for Python pipelines of several models; <strong>vLLM</strong>, SGLang or TGI for LLMs.',
    ],
    example: { title: 'Serving checklist', steps: [
      'Version in every answer',
      '422 for bad input, limits on size',
      '/health and /ready',
      'Latency target, timeouts, metrics',
    ] },
    note: { title: 'Interview tip', text: 'Cover where request time goes, ONNX Runtime and checking outputs after conversion, dynamic batching and its window, workers per core or GPU, hot swaps and rollback, shadow and canary releases, safe caching, load shedding with bounded queues, multi-model LRU caches, and choosing between FastAPI, Triton, KServe, Ray Serve and vLLM.' },
    plain: [
      { term: 'serving contract', means: 'What the API promises.', everyday: 'A menu with prices and hours.', ai: '4 of 5 checks.' },
      { term: 'readiness check', means: '“Send me traffic now.”', everyday: 'The open sign.', ai: 'Missing here.' },
      { term: 'Triton', means: 'NVIDIA’s multi-framework model server.', everyday: 'A big professional kitchen.', ai: 'GPU batching.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Checks passed', value: '4 of 5' },
      { label: 'p95', value: '2.6 ms (target 20 ms)' },
      { label: 'Missing', value: 'readiness check', hot: true },
      { label: 'Bad input', value: '422' },
    ],
    view: () => row(
      col(
        table({ title: 'pick a serving tool', cols: ['good for'],
          rows: [['small and classic models'], ['many frameworks, GPU batching'], ['Kubernetes: autoscaling, canaries'], ['LLMs: continuous batching']],
          lead: (i) => ['FastAPI + ONNX Runtime', 'Triton', 'KServe', 'vLLM / SGLang / TGI'][i] }),
        callout('Load once, validate input, return the version, use a fast runtime, batch requests, run a worker per core or GPU, swap versions without downtime, try new models in shadow and canary, cache only safe answers, bound your queues, and check readiness before taking traffic.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'serving_contract.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Model Serving',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 5 and 8 come up most: faster runtimes like ONNX Runtime, dynamic batching and its trade-off, deploying new versions safely, and behaviour under overload. Expect a follow-up asking how you would serve many models or cache LLM answers safely.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a model service you ran: the runtime and how you checked it gave the same answers, batching and worker settings from a load test, versioned responses, shadow and canary releases with rollback, a bounded queue with 429s, health and readiness checks, and dashboards for latency, errors and model version.' },
    view: () => row(col(...SERVE_QA.slice(0, 5)), col(...SERVE_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is batching throughput; 2 is the batch window; 3 is workers and memory; 4 is cache latency; 5 is an overload backlog.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Serve a model of yours with FastAPI: export it to ONNX and compare outputs, add a small dynamic batcher, return the model version, add /health and /ready, bound the queue with 429s, and load-test it with 64 concurrent clients before and after each change.' },
    lines: part(11),
    view: () => row(
      col(...SERVE_PRACTICE_CARDS),
      col(
        codeBox(SERVE_PY_PRACTICE, 'python', 'practice.py'),
        output(SERVE_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
