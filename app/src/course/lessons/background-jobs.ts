// 14 · Background Jobs: moving slow work out of the request. FastAPI
// BackgroundTasks, a job queue built by hand on Redis, Celery workers,
// retries with backoff, at-least-once delivery and idempotent tasks,
// chains and chords, progress and polling, separate queues, scheduling and
// rate limits, and running jobs in production.
//
// The code runs on Celery 5.7.0 with real worker processes, Redis 7.0.15
// (redis-py 8.2.1), FastAPI 0.168.1 and Uvicorn 0.57.0 (Python 3.13). The
// model, embedding and email calls are stand-ins that sleep or count. Facts
// are from the Celery 5.x documentation (tasks, routing, periodic tasks,
// configuration defaults) and the Redis command reference, checked December
// 2026. Every output below was printed by running the code. Snippets share a
// session; snippets 3 to 10 start their own Celery workers.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why background jobs: answer the user now, do the slow work after. FastAPI BackgroundTasks is the smallest version
import threading, time
import httpx, uvicorn, fastapi
from fastapi import BackgroundTasks, FastAPI

def serve(app, port):                                   # a real Uvicorn server in a background thread
    srv = uvicorn.Server(uvicorn.Config(app, port=port, log_level='warning'))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.02)
    return srv

app, done = FastAPI(), []

def embed_catalog(seller, n_docs):                      # stand-in for 40 embedding calls of 0.05s
    time.sleep(n_docs * 0.05)
    done.append((seller, n_docs, time.perf_counter()))

@app.post('/sync/reindex')
def reindex_sync():
    embed_catalog('ali', 40)
    return {'status': 'done'}

@app.post('/bg/reindex', status_code=202)
def reindex_bg(tasks: BackgroundTasks):
    tasks.add_task(embed_catalog, 'ali', 40)            # runs after the response is sent, in the same process
    return {'status': 'accepted'}

srv = serve(app, 8901)
for path in ['/sync/reindex', '/bg/reindex']:
    t0 = time.perf_counter()
    r = httpx.post(f'http://127.0.0.1:8901{path}', timeout=10)
    print(f'{path:14} -> {r.status_code} {r.json()} after {time.perf_counter() - t0:.2f}s')
    sent = time.perf_counter()
time.sleep(2.3)
print(f'background job finished {done[-1][2] - sent:.1f}s after the user got the answer')
print('fastapi', fastapi.__version__, '| BackgroundTasks: no retries, no queue, lost if the process restarts')
srv.should_exit = True`;
const OUT_WHY = String.raw`/sync/reindex  -> 200 {'status': 'done'} after 2.08s
/bg/reindex    -> 202 {'status': 'accepted'} after 0.04s
background job finished 2.0s after the user got the answer
fastapi 0.168.1 | BackgroundTasks: no retries, no queue, lost if the process restarts`;
const PY_QUEUE = String.raw`# 2. A job queue from scratch with Redis: producers push, workers pop, and a processing list survives crashes
import json, subprocess, threading, time
import redis

subprocess.run(['redis-server', '--port', '6391', '--save', '', '--daemonize', 'yes'], check=True, capture_output=True)
time.sleep(0.3)
r = redis.Redis(port=6391, decode_responses=True)
r.flushall()
print('redis', r.info()['redis_version'], '| redis-py', redis.__version__)

for i in range(1, 7):                                        # the API pushes jobs and returns at once
    r.lpush('q:embed', json.dumps({'id': i, 'doc': f'product-{i}'}))

finished = []
def worker(name, crash_on=None):
    while True:
        raw = r.blmove('q:embed', 'q:embed:processing', timeout=0.1, src='RIGHT', dest='LEFT')   # pop + park atomically
        if raw is None:
            return
        job = json.loads(raw)
        if job['id'] == crash_on:
            return                                           # the worker dies: no ack, job stays parked
        time.sleep(0.2)                                      # the work
        finished.append((name, job['id']))
        r.lrem('q:embed:processing', 1, raw)                 # ack: only now is it really done

t0 = time.perf_counter()
ws = [threading.Thread(target=worker, args=('w1', 3)), threading.Thread(target=worker, args=('w2',))]
[w.start() for w in ws]; [w.join() for w in ws]
print(f'done in {time.perf_counter() - t0:.1f}s:', sorted(j for _, j in finished))
print('still parked after the crash:', [json.loads(x)['id'] for x in r.lrange('q:embed:processing', 0, -1)])
while r.lmove('q:embed:processing', 'q:embed', 'RIGHT', 'LEFT'):    # a reaper puts stuck jobs back
    pass
worker('w3')
print('after recovery:', sorted(j for _, j in finished), '| queue', r.llen('q:embed'), '| parked', r.llen('q:embed:processing'))`;
const OUT_QUEUE = String.raw`redis 7.0.15 | redis-py 8.2.1
done in 1.0s: [1, 2, 4, 5, 6]
still parked after the crash: [3]
after recovery: [1, 2, 3, 4, 5, 6] | queue 0 | parked 0`;
const PY_CELERY = String.raw`# 3. Celery: tasks are functions, .delay() puts a message on the broker, separate worker processes run them
import os, subprocess, sys, time
from celery import Celery

app = Celery('s3', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')

@app.task
def embed_product(sku):
    time.sleep(0.5)                                          # stand-in for an embedding API call
    return {'sku': sku, 'dims': 1536, 'pid': os.getpid()}

def start_worker(module, *args):                             # the worker imports this file as a module
    p = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), 'celery'), '-A', module, 'worker',
                          '--loglevel=ERROR', *args], stdout=subprocess.DEVNULL, stderr=open(f'{module}.log', 'w'))
    while not app.control.ping(timeout=0.5):
        time.sleep(0.2)
    return p

if __name__ == '__main__':                                   # not run when the worker imports the file
    import celery
    print('celery', celery.__version__)
    worker = start_worker('s3', '--concurrency=4')
    t0 = time.perf_counter()
    results = [embed_product.delay(f'ali-{i}') for i in range(8)]       # returns at once with a task id
    print(f'queued 8 tasks in {(time.perf_counter() - t0) * 1000:.0f} ms, first id {results[0].id[:8]}...')
    print('state right away:', results[0].state)
    out = [res.get(timeout=10) for res in results]                     # waits for the result backend
    print(f'all 8 done after {time.perf_counter() - t0:.1f}s with 4 processes:', len({o["pid"] for o in out}), 'different pids')
    print('one result:', {k: out[0][k] for k in ('sku', 'dims')}, '| state now:', results[0].state)
    worker.terminate(); worker.wait()`;
const OUT_CELERY = String.raw`celery 5.7.0
queued 8 tasks in 37 ms, first id 264195f2...
state right away: PENDING
all 8 done after 1.0s with 4 processes: 4 different pids
one result: {'sku': 'ali-0', 'dims': 1536} | state now: SUCCESS`;
const PY_RETRY = String.raw`# 4. Retries: retry what can succeed later (timeouts, 429, 5xx) with backoff; fail fast on what cannot
import time
import redis
from celery import Celery

app = Celery('s4', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')
r = redis.Redis(port=6391, decode_responses=True)

class ProviderBusy(Exception): pass          # like a 429 or 503 from the model provider
class BadRequest(Exception): pass            # like a 400: retrying will not help

@app.task(bind=True, autoretry_for=(ProviderBusy,), retry_backoff=1, retry_backoff_max=4,
          retry_jitter=False, max_retries=3)
def describe(self, sku):
    n = r.incr(f'calls:{sku}')
    r.rpush(f'times:{sku}', time.time())
    if sku == 'bad sku!':
        raise BadRequest('invalid sku')
    if sku == 'busy' or (sku == 'flaky' and n < 3):
        raise ProviderBusy(f'attempt {n}: 503')
    return f'description for {sku} on attempt {n}'

if __name__ == '__main__':
    r.flushdb()
    worker = start_worker('s4', '--concurrency=2')
    for sku in ['flaky', 'bad sku!', 'busy']:
        res = describe.delay(sku)
        try:
            out = res.get(timeout=15)
        except Exception as e:
            out = f'FAILED: {type(e).__name__}: {e}'
        ts = [float(t) for t in r.lrange(f'times:{sku}', 0, -1)]
        gaps = [round(b - a, 1) for a, b in zip(ts, ts[1:])]
        print(f'{sku:9} -> calls {r.get(f"calls:{sku}")}, waits between {gaps} | {out}')
    worker.terminate(); worker.wait()`;
const OUT_RETRY = String.raw`flaky     -> calls 3, waits between [1.0, 2.0] | description for flaky on attempt 3
bad sku!  -> calls 1, waits between [] | FAILED: BadRequest: invalid sku
busy      -> calls 4, waits between [1.0, 2.0, 4.0] | FAILED: ProviderBusy: attempt 4: 503`;
const PY_IDEM = String.raw`# 5. At-least-once delivery: a worker that dies mid-task gets the task redelivered, so tasks must be idempotent
import os, time
import redis
from celery import Celery

app = Celery('s5', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')
app.conf.task_acks_late = True                 # ack after the task finishes, not when it starts
app.conf.task_reject_on_worker_lost = True     # if the worker process dies, put the message back
r = redis.Redis(port=6391, decode_responses=True)

def crash_once(order_id):
    if r.set(f'crashed:{order_id}', 1, nx=True):
        os._exit(1)                            # the process dies after the side effect, before the ack

@app.task
def send_receipt_naive(order_id):
    r.incr(f'emails:{order_id}')               # side effect: an email to the customer
    crash_once(order_id)
    return 'sent'

@app.task
def send_receipt_safe(order_id):
    if not r.set(f'done:receipt:{order_id}', 1, nx=True, ex=86400):   # first one wins; repeats skip
        return 'already sent, skipped'
    r.incr(f'emails:{order_id}')
    crash_once(order_id)
    return 'sent'

if __name__ == '__main__':
    r.flushdb()
    worker = start_worker('s5', '--concurrency=1')
    for task, order in [(send_receipt_naive, 'A-101'), (send_receipt_safe, 'A-102')]:
        out = task.delay(order).get(timeout=30)
        print(f'{task.name.split(".")[1]:18} order {order}: worker crashed once, result {out!r}, emails sent: {r.get(f"emails:{order}")}')
    print('with acks_late, a crash means the task runs again: design every task so running it twice is safe')
    worker.terminate(); worker.wait()`;
const OUT_IDEM = String.raw`send_receipt_naive order A-101: worker crashed once, result 'sent', emails sent: 2
send_receipt_safe  order A-102: worker crashed once, result 'already sent, skipped', emails sent: 1
with acks_late, a crash means the task runs again: design every task so running it twice is safe`;
const PY_FLOW = String.raw`# 6. Workflows: chain steps, fan out in parallel with a group, and join the results with a chord
import time
from celery import Celery, chain, chord, group

app = Celery('s6', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')

@app.task
def extract(doc):
    return [f'{doc} part {i}' for i in range(1, 7)]           # stand-in: PDF to text sections

@app.task
def chunk(parts):
    return [parts[i:i + 2] for i in range(0, len(parts), 2)]  # 3 batches of 2

@app.task
def embed_batch(batch):
    time.sleep(0.5)                                           # one embedding call per batch
    return len(batch)

@app.task
def index(counts):
    return f'indexed {sum(counts)} chunks from {len(counts)} batches'

@app.task(bind=True)
def fan_out(self, batches):                                   # the batch count is only known at run time
    return self.replace(chord(group(embed_batch.s(b) for b in batches), index.s()))

if __name__ == '__main__':
    worker = start_worker('s6', '--concurrency=4')
    print('chain        :', chain(extract.s('catalog.pdf'), chunk.s()).delay().get(timeout=10))
    t0 = time.perf_counter()
    seq = [embed_batch.delay(['x', 'y']).get(timeout=10) for _ in range(3)]
    t1 = time.perf_counter()
    print(f'3 batches one by one : {t1 - t0:.1f}s')
    res = chord(group(embed_batch.s(['x', 'y']) for _ in range(3)), index.s()).delay().get(timeout=10)
    print(f'chord of 3 in parallel: {time.perf_counter() - t1:.1f}s ->', res)
    t2 = time.perf_counter()
    out = chain(extract.s('manual.pdf'), chunk.s(), fan_out.s()).delay().get(timeout=10)
    print(f'extract > chunk > fan out > index: {out!r} in {time.perf_counter() - t2:.1f}s')
    worker.terminate(); worker.wait()`;
const OUT_FLOW = String.raw`chain        : [['catalog.pdf part 1', 'catalog.pdf part 2'], ['catalog.pdf part 3', 'catalog.pdf part 4'], ['catalog.pdf part 5', 'catalog.pdf part 6']]
3 batches one by one : 1.5s
chord of 3 in parallel: 0.5s -> indexed 6 chunks from 3 batches
extract > chunk > fan out > index: 'indexed 6 chunks from 3 batches' in 0.5s`;
const PY_PROGRESS = String.raw`# 7. Progress and results: the task reports progress, the API returns 202 and the client polls the task id
import time
from celery import Celery
from celery.result import AsyncResult
from fastapi import FastAPI
from fastapi.testclient import TestClient

app = Celery('s7', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')
app.conf.result_expires = 3600                            # keep results 1 hour (default 1 day)

@app.task(bind=True)
def describe_catalog(self, skus):
    for i, sku in enumerate(skus, 1):
        time.sleep(0.3)                                   # one LLM call per product
        self.update_state(state='PROGRESS', meta={'done': i, 'total': len(skus)})
    return {'described': len(skus)}

api = FastAPI()

@api.post('/v1/catalog-jobs', status_code=202)
def start(body: dict):
    task = describe_catalog.delay(body['skus'])
    return {'job_id': task.id, 'status_url': f'/v1/catalog-jobs/{task.id}'}

@api.get('/v1/catalog-jobs/{job_id}')
def status(job_id: str):
    res = AsyncResult(job_id, app=app)
    if res.state == 'PROGRESS':
        return {'state': res.state, **res.info}
    if res.state == 'SUCCESS':
        return {'state': res.state, 'result': res.result}
    return {'state': res.state}

if __name__ == '__main__':
    worker = start_worker('s7', '--concurrency=2')
    c = TestClient(api)
    job = c.post('/v1/catalog-jobs', json={'skus': [f'ali-{i}' for i in range(5)]}).json()
    print('POST ->', 202, '| job', job['job_id'][:8] + '...')
    seen = []
    while True:
        s = c.get(job['status_url']).json()
        if not seen or s != seen[-1]:
            seen.append(s)
            print('poll ->', s)
        if s['state'] in ('SUCCESS', 'FAILURE'):
            break
        time.sleep(0.1)
    worker.terminate(); worker.wait()`;
const OUT_PROGRESS = String.raw`POST -> 202 | job b9d4677d...
poll -> {'state': 'PENDING'}
poll -> {'state': 'PROGRESS', 'done': 1, 'total': 5}
poll -> {'state': 'PROGRESS', 'done': 2, 'total': 5}
poll -> {'state': 'PROGRESS', 'done': 3, 'total': 5}
poll -> {'state': 'PROGRESS', 'done': 4, 'total': 5}
poll -> {'state': 'SUCCESS', 'result': {'described': 5}}`;
const PY_QUEUES = String.raw`# 8. Queues and routing: slow LLM jobs on their own queue and workers, so quick jobs never wait behind them
import time
from celery import Celery

app = Celery('s8', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')
app.conf.worker_prefetch_multiplier = 1                     # take one task at a time: fairer for long tasks
app.conf.task_routes = {'s8.generate_description': {'queue': 'llm'}, 's8.send_password_reset': {'queue': 'fast'}}

@app.task
def generate_description(sku):
    time.sleep(1.0)                                         # a slow LLM call
    return sku

@app.task
def send_password_reset(email):
    return time.time()                                      # must be fast for the user

def email_wait(one_queue):
    q = {'queue': 'celery'} if one_queue else {}             # one_queue: everything in the default queue, in order
    for i in range(6):
        generate_description.apply_async([f'ali-{i}'], **q)  # a seller uploaded 6 products just before
    time.sleep(0.2)
    t0 = time.time()
    return send_password_reset.apply_async(['sara@shop.pk'], **q).get(timeout=20) - t0

if __name__ == '__main__':
    app.control.purge()
    w = start_worker('s8', '--concurrency=2')                         # default queue 'celery' only
    print(f'one shared queue      : reset email sent after {email_wait(True):.1f}s')
    w.terminate(); w.wait()
    llm = start_worker('s8', '-Q', 'llm', '--concurrency=2', '-n', 'llm@%h')
    fast = start_worker('s8', '-Q', 'fast', '--concurrency=1', '-n', 'fast@%h')
    while len(app.control.ping(timeout=0.5)) < 2:                     # wait until both workers answer
        time.sleep(0.2)
    print(f'separate fast queue   : reset email sent after {email_wait(False):.2f}s')
    for p in (llm, fast):
        p.terminate(); p.wait()`;
const OUT_QUEUES = String.raw`one shared queue      : reset email sent after 3.8s
separate fast queue   : reset email sent after 0.00s`;
const PY_SCHED = String.raw`# 9. Scheduling and rate limits: run later (countdown), run on a schedule (beat), and respect provider limits
import os, subprocess, sys, time
import redis
from celery import Celery

app = Celery('s9', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')
app.conf.beat_schedule = {'refresh-prices': {'task': 's9.refresh_prices', 'schedule': 1.0}}   # crontab(...) in real life
r = redis.Redis(port=6391, decode_responses=True)

@app.task
def refresh_prices():
    r.rpush('beat_runs', time.time())

@app.task
def remind_cart(user):
    return time.time()

@app.task(rate_limit='120/m')                  # at most 2 a second per worker: under the provider's limit
def call_llm(i):
    return time.time()

if __name__ == '__main__':
    r.flushdb()
    worker = start_worker('s9', '--concurrency=4')
    t0 = time.time()
    print(f'countdown=2 -> ran {remind_cart.apply_async(args=["ali"], countdown=2).get(timeout=10) - t0:.1f}s later')
    beat = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), 'celery'), '-A', 's9', 'beat',
                             '--loglevel=ERROR', '-s', '/tmp/l50/beat-schedule'], stdout=subprocess.DEVNULL, stderr=open('beat.log', 'w'))
    time.sleep(4.5); beat.terminate(); beat.wait()
    runs = [float(x) for x in r.lrange('beat_runs', 0, -1)]
    print(f'beat every 1s for about 4.5s -> {len(runs)} runs, gaps', [round(b - a, 1) for a, b in zip(runs, runs[1:])])
    t0 = time.time()
    ends = sorted(x - t0 for x in [res.get(timeout=20) for res in [call_llm.delay(i) for i in range(6)]])
    print('6 rate-limited calls finished at', [round(e, 1) for e in ends], 's')
    worker.terminate(); worker.wait()`;
const OUT_SCHED = String.raw`countdown=2 -> ran 2.0s later
beat every 1s for about 4.5s -> 4 runs, gaps [1.0, 1.0, 1.0]
6 rate-limited calls finished at [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] s`;
const PY_PROD = String.raw`# 10. Production: time limits for stuck tasks, a failed-jobs list, graceful shutdown, and choosing a tool
import signal, subprocess, time
import redis
from celery import Celery
from celery.exceptions import SoftTimeLimitExceeded
from celery.signals import task_failure

app = Celery('s10', broker='redis://localhost:6391/0', backend='redis://localhost:6391/1')
r = redis.Redis(port=6391, decode_responses=True)

@app.task(soft_time_limit=1, time_limit=3)
def summarize(doc):
    try:
        time.sleep(0.5 if doc == 'short.pdf' else 60)       # 60s: a provider call that hangs
        return 'summary'
    except SoftTimeLimitExceeded:
        r.rpush('cleanup', doc)                             # close files, release locks, mark as failed
        raise

@task_failure.connect
def keep_failed(sender=None, task_id=None, exception=None, args=None, **kw):
    r.rpush('failed_jobs', f'{sender.name} {args} {type(exception).__name__}')   # a dead-letter list to inspect

@app.task
def long_job():
    time.sleep(1.5)
    r.set('long_job', 'finished')

if __name__ == '__main__':
    r.flushdb()
    worker = start_worker('s10', '--concurrency=2')
    print('short.pdf ->', summarize.delay('short.pdf').get(timeout=10))
    t0 = time.perf_counter()
    try:
        summarize.delay('stuck.pdf').get(timeout=10)
    except SoftTimeLimitExceeded:
        print(f'stuck.pdf -> stopped by the soft time limit after {time.perf_counter() - t0:.1f}s, cleanup ran for', r.lrange('cleanup', 0, -1))
    print('failed jobs list:', r.lrange('failed_jobs', 0, -1))
    long_job.delay(); time.sleep(0.3)
    worker.send_signal(signal.SIGTERM)                       # a deploy: warm shutdown finishes running tasks
    worker.wait()
    print('SIGTERM during a 1.5s task -> worker exited after finishing it:', r.get('long_job'))
    subprocess.run(['redis-cli', '-p', '6391', 'shutdown', 'nosave'], capture_output=True)
    print('tools: BackgroundTasks (tiny) | RQ, arq, Dramatiq (simple) | Celery (full) | BullMQ in Node | SQS, Temporal')`;
const OUT_PROD = String.raw`short.pdf -> summary
stuck.pdf -> stopped by the soft time limit after 1.0s, cleanup ran for ['stuck.pdf']
failed jobs list: ["s10.summarize ['stuck.pdf'] SoftTimeLimitExceeded"]
SIGTERM during a 1.5s task -> worker exited after finishing it: finished
tools: BackgroundTasks (tiny) | RQ, arq, Dramatiq (simple) | Celery (full) | BullMQ in Node | SQS, Temporal`;
const JOBS_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Workers needed: 1,200 product descriptions an hour arrive, each LLM call takes 6 s. How many worker processes?
need = 1200 * 6 / 3600
print(f'P1 {need:.0f} busy processes on average; run about {math.ceil(need * 1.5)} to absorb bursts (about 50% headroom)')

# P2. Backlog: a seller uploads 3,000 products at once; 8 workers, 4 s per task. How long until the last one is done?
print(f'P2 {math.ceil(3000 / 8) * 4 / 60:.0f} minutes; a fast job on the same queue waits that long too')

# P3. Retry waits: retry_backoff=2, retry_backoff_max=60, max_retries=6, no jitter. Waits and total wait?
waits = [min(2 * 2 ** k, 60) for k in range(6)]
print(f'P3 waits {waits} s, total {sum(waits)} s before giving up')

# P4. Rate limit: provider allows 600 requests a minute; 5 worker machines each run rate_limit per worker. Setting?
print(f'P4 rate_limit="{600 // 5}/m" per worker; Celery rate limits are per worker, not global')

# P5. Duplicates: 0.2% of tasks hit a worker crash after the side effect. 50,000 receipt emails a day: duplicates without idempotency?
print(f'P5 about {50_000 * 0.002:.0f} duplicate emails a day; with a done-key check, 0')`;
const JOBS_OUT_PRACTICE = String.raw`P1 2 busy processes on average; run about 3 to absorb bursts (about 50% headroom)
P2 25 minutes; a fast job on the same queue waits that long too
P3 waits [2, 4, 8, 16, 32, 60] s, total 122 s before giving up
P4 rate_limit="120/m" per worker; Celery rate limits are per worker, not global
P5 about 100 duplicate emails a day; with a done-key check, 0`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why background jobs', PY_WHY],
  ['a queue by hand on Redis', PY_QUEUE],
  ['Celery tasks and workers', PY_CELERY],
  ['retries with backoff', PY_RETRY],
  ['at-least-once and idempotency', PY_IDEM],
  ['chains, groups and chords', PY_FLOW],
  ['progress and polling', PY_PROGRESS],
  ['separate queues', PY_QUEUES],
  ['scheduling and rate limits', PY_SCHED],
  ['production', PY_PROD],
  ['practice: solutions', JOBS_PY_PRACTICE],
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

const JOBS_QA = [
  card('1. Why use background jobs, and when are FastAPI BackgroundTasks enough?', 'Slow or unreliable work (LLM calls, embeddings, emails, reports) should not hold the HTTP request. The sync endpoint took 2.1 s, while the background version answered 202 in 0.04 s and finished the work 2 s later (step 1). BackgroundTasks run in the same process after the response: fine for small, cheap work such as a log line or a welcome email, but there are no retries, no queue and the work is lost if the process restarts. For anything that matters, use a queue and separate workers.'),
  card('2. How does a job queue work underneath?', 'Producers push messages to a broker (Redis, RabbitMQ, SQS); workers pop and run them; results go to a result backend. In the hand-made Redis queue, BLMOVE pops a job and parks it in a processing list in one atomic step, and LREM acks it after the work (step 2). When worker w1 died on job 3, the job stayed parked instead of vanishing, and a reaper put it back. This is the same idea as SQS visibility timeouts and RabbitMQ acks.'),
  card('3. What happens when you call .delay() in Celery?', 'It serializes the task name and arguments into a message, sends it to the broker and returns an AsyncResult with a task id at once: 8 tasks were queued in about 37 ms and the state was PENDING (step 3). A separate worker process takes the message, runs the function and stores the result, which became SUCCESS. Workers run with a pool of processes, so the 8 half-second tasks finished in 1.0 s on 4 processes.'),
  card('4. How do you handle retries?', 'Retry errors that can succeed later: timeouts, 429 rate limits, 5xx. Fail fast on errors that cannot: a 400 bad request or invalid input (step 4). Use exponential backoff with a cap and jitter so many workers do not retry at the same moment, and a max_retries limit. The flaky call succeeded on attempt 3 after waits of 1 and 2 s; the bad sku failed after 1 call; the busy provider gave up after 4 calls with waits 1, 2, 4 s.'),
  card('5. What does at-least-once delivery mean, and what is idempotency?', 'With acks_late, the message is acked only after the task finishes, so if the worker dies mid-task the broker delivers it again. That means a task can run more than once (step 5). The naive receipt task sent 2 emails after a crash; the safe one claimed a done key with SET NX first and sent 1. Make every task idempotent: a done key, a unique constraint, or an upsert, so running it twice changes nothing.'),
  card('6. How do you build a multi-step pipeline?', 'A chain passes each result to the next task: extract, then chunk. A group runs tasks in parallel, and a chord runs a group and then a callback with all results (step 6). Three embedding batches took 1.5 s one by one and 0.5 s as a chord. When the number of batches is only known at run time, a task can replace itself with a chord. Keep tasks small and pass ids, not big documents, through messages.'),
  card('7. How does the frontend know the job is done?', 'The API returns 202 with a job id and a status URL; the task reports progress with update_state, and the client polls, or the server pushes over WebSocket or SSE (step 7). The poll went PENDING, PROGRESS 1 to 4 of 5, then SUCCESS with the result. Results expire (Celery’s default is 1 day), so store anything important in your own database.'),
  card('8. Why separate queues?', 'One queue is first in, first out, so a password reset waited 3.8 s behind 6 slow LLM jobs. Routing slow tasks to an llm queue and quick ones to a fast queue with its own worker made it 0.00 s (step 8). Size each worker pool for its work, and set worker_prefetch_multiplier to 1 for long tasks so one worker does not grab work that another idle worker could run.'),
  card('9. How do you schedule jobs and respect provider rate limits?', 'Use countdown or eta to run once later (a cart reminder ran 2.0 s later), and celery beat for repeating jobs with a crontab; run exactly one beat process (step 9). rate_limit="120/m" spaced 6 calls 0.5 s apart. Celery rate limits are per worker, so divide the provider’s limit by the number of workers, or use a shared token bucket in Redis.'),
  card('10. What do you need to run jobs in production?', 'Time limits so a hung call cannot block a worker forever: the soft limit raised SoftTimeLimitExceeded after 1.0 s so cleanup ran, and the hard limit kills the process (step 10). Record failures in a dead-letter list or table, monitor queue length and failures with Flower or Prometheus, and use warm shutdown on deploys: SIGTERM let the running task finish. On Redis, set visibility_timeout longer than your longest task (default 1 hour), or long tasks are run twice. Pick the tool by need: BackgroundTasks, RQ or arq, Celery, BullMQ in Node, or SQS and Temporal for durable workflows.'),
];

const JOBS_PRACTICE_CARDS = [
  card('P1. Workers needed', '1,200 product descriptions arrive an hour and each LLM call takes 6 seconds. How many worker processes are busy on average, and how many would you run?'),
  card('P2. Backlog', 'A seller uploads 3,000 products at once. You have 8 workers and each task takes 4 seconds. How long until the last one is done, and what happens to a quick job on the same queue?'),
  card('P3. Retry waits', 'retry_backoff=2, retry_backoff_max=60, max_retries=6, no jitter. List the waits between attempts and the total time before the task gives up.'),
  card('P4. Rate limit', 'The model provider allows 600 requests a minute. You run 5 worker machines with one Celery worker each. What rate_limit do you set on the task, and why?'),
  card('P5. Duplicates', '0.2% of receipt tasks hit a worker crash after the email is sent. At 50,000 receipts a day, how many duplicate emails without idempotency, and with a done key?'),
  card('Say it out loud', 'In one minute: “Design the background processing for a shop where sellers upload products and an AI writes descriptions and embeddings: queues, workers, retries, idempotency, progress and monitoring.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '14-background-jobs',
  code,
  factsTitle: 'Background Jobs',
  factsFoot: 'Answer the request fast and do slow work in the background. Use a queue with separate workers for anything that matters, retry only what can succeed later, make every task safe to run twice, split pipelines into chains and chords, report progress, keep slow and fast work on separate queues, respect provider rate limits, and set time limits and monitoring.',
  steps: [
  {
    label: 'Why jobs',
    title: 'Why background jobs: answer the user now, do the slow work after',
    kind: 'Concept',
    body: [
      'A request should not wait for slow or unreliable work: LLM calls, embeddings, emails, PDFs, reports. Reply at once with <strong>202 Accepted</strong>, and do the work <strong>in the background</strong>.',
      'On a real Uvicorn server, re-indexing a catalog inside the request took <strong>2.08 s</strong>. With FastAPI <strong>BackgroundTasks</strong> the user got 202 after <strong>0.04 s</strong>, and the work finished 2.0 s later.',
      'BackgroundTasks run in the <strong>same process</strong> after the response: no retries, no queue, and the work is <strong>lost if the process restarts</strong>. Use them for small, cheap work; use a real queue for anything that matters.',
    ],
    example: { title: 'Good background work', steps: [
      'Embedding a new product catalog',
      'Writing AI product descriptions',
      'Sending emails and WhatsApp messages',
      'Building reports and exports',
    ] },
    note: { title: 'In practice', text: 'Node has the same split: a quick setImmediate or an un-awaited promise is like BackgroundTasks, and BullMQ on Redis is the real queue. The ideas in this lesson carry over directly.' },
    plain: [
      { term: 'background job', means: 'Work done after the reply.', everyday: '“We’ll call you when it’s ready.”', ai: 'Embedding a catalog.' },
      { term: '202 Accepted', means: 'Request taken, not finished.', everyday: 'A ticket at a repair shop.', ai: 'Job id returned.' },
      { term: 'BackgroundTasks', means: 'FastAPI work after the response.', everyday: 'Tidying up after the guest leaves.', ai: 'A log or a small email.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Inside the request', value: '2.08 s' },
      { label: 'Background', value: '202 in 0.04 s', hot: true },
      { label: 'Work done', value: '2.0 s later' },
      { label: 'On restart', value: 'lost' },
    ],
    view: () => row(
      table({ title: 'where the work runs', cols: ['user waits', 'survives a restart'],
        rows: [['2.08 s', 'n/a'], ['0.04 s', 'no'], ['0.04 s', 'yes']],
        lead: (i) => ['inside the request', 'BackgroundTasks', 'queue + workers'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_jobs.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Queue basics',
    title: 'A job queue by hand on Redis: push, pop and park, then ack',
    kind: 'Step',
    body: [
      'A queue has three parts: <strong>producers</strong> (your API) push messages, a <strong>broker</strong> (Redis, RabbitMQ, SQS) holds them, and <strong>workers</strong> pop and run them.',
      'Popping and deleting at once loses the job if the worker dies. Here <strong>BLMOVE</strong> pops a job and parks it in a <strong>processing list</strong> in one atomic step, and <strong>LREM</strong> acks it after the work.',
      'Worker w1 died on job 3: jobs 1, 2, 4, 5 and 6 finished and <strong>job 3 stayed parked</strong> instead of vanishing. A reaper moved it back and all 6 were done. SQS visibility timeouts and RabbitMQ acks work the same way.',
    ],
    example: { title: 'The life of a job', steps: [
      'API pushes a message',
      'Worker moves it to processing',
      'Worker does the work',
      'Worker acks: it is removed',
    ] },
    note: { title: 'In practice', text: 'You rarely build this yourself; Celery, RQ, BullMQ and SQS do it for you. Knowing the pop-park-ack idea lets you answer “what happens if a worker crashes?”, a very common interview question.' },
    plain: [
      { term: 'broker', means: 'Holds the messages.', everyday: 'The order rail in a kitchen.', ai: 'Redis or RabbitMQ.' },
      { term: 'ack', means: 'Worker says “done”.', everyday: 'Ticking off an order.', ai: 'LREM from processing.' },
      { term: 'at-least-once', means: 'A job may run twice, never zero.', everyday: 'Better a double check than none.', ai: 'Redelivered after a crash.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Jobs', value: '6' },
      { label: 'Worker died on', value: 'job 3' },
      { label: 'Parked, not lost', value: '[3]', hot: true },
      { label: 'After recovery', value: 'all 6 done' },
    ],
    view: () => row(
      table({ title: 'Redis lists', cols: ['holds'],
        rows: [['waiting jobs'], ['jobs being worked on'], ['nothing: acked jobs are removed']],
        lead: (i) => ['q:embed', 'q:embed:processing', 'after LREM'][i] }),
      col(codeBox(PY_QUEUE, 'python', 'redis_queue.py'), output(OUT_QUEUE, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Celery',
    title: 'Celery: tasks are functions, .delay() sends a message, workers run it',
    kind: 'Step',
    body: [
      '<strong>Celery</strong> is the standard Python task queue. Decorate a function with <strong>@app.task</strong>, call <strong>.delay()</strong>, and Celery sends a message to the broker and returns an <strong>AsyncResult</strong> with a task id.',
      'Queuing 8 tasks took <strong>37 ms</strong>, and the state was <strong>PENDING</strong> straight away. A separate worker with 4 processes ran the 8 half-second tasks in <strong>1.0 s</strong>, then the state became <strong>SUCCESS</strong>.',
      'Results go to a <strong>result backend</strong> (here Redis db 1). Start workers with <strong>celery -A app worker</strong>. The worker imports your module, so code under if __name__ == \'__main__\' does not run there.',
    ],
    example: { title: 'Task states', steps: [
      'PENDING: queued or unknown',
      'STARTED: running (if enabled)',
      'RETRY: waiting to try again',
      'SUCCESS or FAILURE',
    ] },
    note: { title: 'In practice', text: 'Pass small things in task arguments, such as ids, not whole documents or ORM objects. Arguments are serialized to JSON, and the data may have changed by the time the worker runs.' },
    plain: [
      { term: '.delay()', means: 'Queue the task now.', everyday: 'Dropping a letter in the box.', ai: 'embed_product.delay(sku).' },
      { term: 'worker', means: 'A process that runs tasks.', everyday: 'A cook taking orders off the rail.', ai: 'celery -A app worker.' },
      { term: 'result backend', means: 'Where results are stored.', everyday: 'The pick-up counter.', ai: 'Redis db 1.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Queue 8 tasks', value: '37 ms' },
      { label: 'State at once', value: 'PENDING' },
      { label: '8 x 0.5 s on 4 processes', value: '1.0 s', hot: true },
      { label: 'Version', value: 'Celery 5.7.0' },
    ],
    view: () => row(
      table({ title: 'the moving parts', cols: ['role'],
        rows: [['calls .delay(), gets an id'], ['holds the message'], ['runs the function'], ['stores the result']],
        lead: (i) => ['your API', 'broker (Redis db 0)', 'worker process', 'backend (Redis db 1)'][i] }),
      col(codeBox(PY_CELERY, 'python', 'celery_basics.py'), output(OUT_CELERY, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Retries',
    title: 'Retries: try again later on timeouts and 503s, fail fast on bad input',
    kind: 'Step',
    body: [
      'Model providers fail often: timeouts, <strong>429</strong> rate limits, <strong>5xx</strong> errors. Those can succeed later, so <strong>retry them</strong>. A <strong>400 bad request</strong> will fail every time, so fail fast.',
      'With <strong>autoretry_for</strong>, <strong>retry_backoff</strong> and <strong>max_retries=3</strong>: the flaky call succeeded on <strong>attempt 3</strong> after waits of 1 and 2 s; the bad sku failed after <strong>1 call</strong>; the busy provider gave up after <strong>4 calls</strong>, waiting 1, 2 and 4 s.',
      'Waits grow <strong>exponentially</strong> with a cap (retry_backoff_max). In production keep <strong>retry_jitter</strong> on, so a thousand failed tasks do not all retry at the same second and knock the provider over again.',
    ],
    example: { title: 'Retry or not?', steps: [
      'Timeout, 429, 500, 503: retry',
      '400, 401, 404, invalid input: fail',
      'Respect a Retry-After header',
      'Cap the attempts, then alert',
    ] },
    note: { title: 'In practice', text: 'Count retries in your error budget. A task that always needs 3 tries costs 3 times the tokens, so look for the cause (too big a prompt, too many parallel calls) rather than just raising max_retries.' },
    plain: [
      { term: 'exponential backoff', means: 'Wait 1, 2, 4, 8 seconds...', everyday: 'Calling back later and later.', ai: 'retry_backoff=1.' },
      { term: 'jitter', means: 'A random part in each wait.', everyday: 'Not everyone leaves at 5 sharp.', ai: 'Spreads retries.' },
      { term: 'max_retries', means: 'When to give up.', everyday: 'Three strikes.', ai: '3, then FAILURE.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Flaky', value: 'OK on attempt 3' },
      { label: 'Bad input', value: '1 call, no retry' },
      { label: 'Busy provider', value: '4 calls, gave up', hot: true },
      { label: 'Waits', value: '1, 2, 4 s' },
    ],
    view: () => row(
      table({ title: 'three tasks', cols: ['calls', 'outcome'],
        rows: [['3', 'success'], ['1', 'failed fast'], ['4', 'failed after retries']],
        lead: (i) => ['flaky (503 twice)', 'bad sku (400)', 'busy (503 always)'][i], rowTone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_RETRY, 'python', 'retries.py'), output(OUT_RETRY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Idempotency',
    title: 'At-least-once delivery: a crashed task runs again, so make it safe to run twice',
    kind: 'Step',
    body: [
      'By default Celery acks a message <strong>when the task starts</strong>, so a crash loses it. With <strong>task_acks_late</strong> and <strong>task_reject_on_worker_lost</strong> it acks <strong>after</strong> the task, and a dead worker means the task is <strong>delivered again</strong>.',
      'The task sent a receipt email, then the worker process died before the ack. The naive task ran again and sent <strong>2 emails</strong>. The safe task first claims <strong>done:receipt:{id}</strong> with <strong>SET NX</strong>; the rerun saw it and skipped: <strong>1 email</strong>.',
      'So design every task to be <strong>idempotent</strong>: running it twice changes nothing more. Use a done key, a unique constraint in the database, or an upsert. This is the most asked background-jobs interview question.',
    ],
    example: { title: 'Ways to be idempotent', steps: [
      'A done key with SET NX',
      'A unique index on (order_id, type)',
      'Upsert instead of insert',
      'Pass an idempotency key to the provider',
    ] },
    note: { title: 'In practice', text: '“Exactly once” is not something a queue can promise. Aim for at-least-once delivery plus idempotent tasks, which gives exactly-once effects. Stripe and many APIs accept an idempotency key for this reason.' },
    plain: [
      { term: 'acks_late', means: 'Ack after the work, not before.', everyday: 'Tick the order only once it’s served.', ai: 'Crash means rerun.' },
      { term: 'idempotent', means: 'Twice is the same as once.', everyday: 'Pressing a lift button again.', ai: 'One receipt, not two.' },
      { term: 'SET NX', means: 'Set only if it does not exist.', everyday: 'First to sign the sheet wins.', ai: 'done:receipt:A-102.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Naive task', value: '2 emails', hot: true },
      { label: 'Safe task', value: '1 email' },
      { label: 'Default ack', value: 'when the task starts' },
      { label: 'Done key lives', value: '1 day' },
    ],
    view: () => row(
      table({ title: 'after one crash', cols: ['emails sent'],
        rows: [['2'], ['1']],
        lead: (i) => ['naive task', 'with a done key'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_IDEM, 'python', 'idempotent.py'), output(OUT_IDEM, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Workflows',
    title: 'Workflows: chain steps, fan out with a group, join with a chord',
    kind: 'Step',
    body: [
      'Big jobs are pipelines. A <strong>chain</strong> passes each result to the next task: extract the PDF, then cut it into 3 batches. A <strong>group</strong> runs tasks in parallel, and a <strong>chord</strong> is a group plus a callback that gets all the results.',
      'Embedding 3 batches one by one took <strong>1.5 s</strong>; as a chord on 4 processes it took <strong>0.5 s</strong>, then index reported “indexed 6 chunks from 3 batches”.',
      'When the number of batches is only known at run time, a task can <strong>replace itself</strong> with a chord: extract, chunk, fan out and index ran end to end in <strong>0.5 s</strong> of embedding time.',
    ],
    example: { title: 'A RAG ingestion pipeline', steps: [
      'chain: download, then extract',
      'chunk into batches',
      'chord: embed batches in parallel',
      'callback: write to the vector database',
    ] },
    note: { title: 'In practice', text: 'Chords need a result backend and keep state until every part finishes. For long, many-step business workflows (onboarding, payments) teams often move to Temporal or AWS Step Functions, which save progress after each step.' },
    plain: [
      { term: 'chain', means: 'One after another.', everyday: 'Wash, then dry, then iron.', ai: 'extract, then chunk.' },
      { term: 'group', means: 'Many at once.', everyday: 'Three cooks, three dishes.', ai: 'Embed batches together.' },
      { term: 'chord', means: 'A group, then a join.', everyday: 'Serve when every dish is ready.', ai: 'index(all counts).' },
    ],
    lines: part(6),
    facts: [
      { label: 'One by one', value: '1.5 s' },
      { label: 'Chord', value: '0.5 s', hot: true },
      { label: 'Result', value: '6 chunks, 3 batches' },
      { label: 'Dynamic fan-out', value: 'self.replace' },
    ],
    view: () => row(
      table({ title: '3 embedding batches', cols: ['time'],
        rows: [['1.5 s'], ['0.5 s']],
        lead: (i) => ['one by one', 'chord (parallel)'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_FLOW, 'python', 'workflows.py'), output(OUT_FLOW, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Progress',
    title: 'Progress and results: 202 with a job id, progress from the task, the client polls',
    kind: 'Step',
    body: [
      'The API starts the task and returns <strong>202</strong> with a <strong>job id</strong> and a <strong>status URL</strong>. The task reports progress with <strong>self.update_state(state=\'PROGRESS\', meta=...)</strong>.',
      'Describing 5 products, the poll went <strong>PENDING</strong>, then <strong>PROGRESS 1 to 4 of 5</strong>, then <strong>SUCCESS</strong> with the result. A React progress bar reads done and total.',
      'Results are kept for <strong>result_expires</strong>, 1 day by default (set to 1 hour here). Store anything the user needs later, such as the generated descriptions, in <strong>your own database</strong>, not only in the result backend.',
    ],
    example: { title: 'Ways to tell the client', steps: [
      'Polling a status URL',
      'Server-Sent Events',
      'WebSocket push',
      'Webhook or email when done',
    ] },
    note: { title: 'In practice', text: 'Check that the user owns the job before returning its status, or one seller can read another’s results by guessing ids. Task ids are random UUIDs, but ownership still has to be checked.' },
    plain: [
      { term: 'job id', means: 'A handle to ask about the work.', everyday: 'A parcel tracking number.', ai: 'The Celery task id.' },
      { term: 'update_state', means: 'Task reports its progress.', everyday: '“3 of 5 done.”', ai: 'state PROGRESS.' },
      { term: 'result_expires', means: 'How long results are kept.', everyday: 'Lost-and-found holds items a week.', ai: '1 day by default.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Start', value: '202 + job id' },
      { label: 'Progress', value: '1 to 4 of 5' },
      { label: 'End', value: 'SUCCESS', hot: true },
      { label: 'Default expiry', value: '1 day' },
    ],
    view: () => row(
      table({ title: 'what the client saw', cols: ['state'],
        rows: [['PENDING'], ['PROGRESS 1/5 ... 4/5'], ['SUCCESS + result']],
        lead: (i) => ['first poll', 'while running', 'last poll'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_PROGRESS, 'python', 'progress.py'), output(OUT_PROGRESS, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Queues',
    title: 'Separate queues: slow LLM work must not hold up quick, urgent jobs',
    kind: 'Step',
    body: [
      'A queue is <strong>first in, first out</strong>. A seller uploaded 6 products for AI descriptions just before Sara asked for a password reset. With one shared queue, her reset email waited <strong>3.8 s</strong> behind the slow jobs.',
      'With <strong>task_routes</strong>, descriptions go to an <strong>llm</strong> queue and the reset to a <strong>fast</strong> queue with its own worker (celery worker -Q fast). The email went out after <strong>0.00 s</strong>.',
      'Size each pool for its work: few processes for memory-heavy or rate-limited LLM jobs, more for quick ones. Set <strong>worker_prefetch_multiplier = 1</strong> for long tasks; the default is 4, so a worker can hold tasks another idle worker could run.',
    ],
    example: { title: 'A typical split', steps: [
      'fast: emails, webhooks, notifications',
      'llm: generation, summaries',
      'embed: embedding batches',
      'reports: exports, nightly jobs',
    ] },
    note: { title: 'In practice', text: 'Watch the length of each queue. A growing llm queue means you need more workers or a bigger provider quota; a growing fast queue usually means something is stuck.' },
    plain: [
      { term: 'queue', means: 'A line of waiting jobs.', everyday: 'An express checkout lane.', ai: 'llm, fast.' },
      { term: 'routing', means: 'Which queue a task goes to.', everyday: 'Sorting mail by postcode.', ai: 'task_routes.' },
      { term: 'prefetch', means: 'Tasks a worker reserves ahead.', everyday: 'Grabbing three plates at once.', ai: 'Set 1 for long tasks.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Shared queue', value: '3.8 s wait', hot: true },
      { label: 'Fast queue', value: '0.00 s' },
      { label: 'Slow jobs ahead', value: '6 x 1 s' },
      { label: 'Default prefetch', value: '4' },
    ],
    view: () => row(
      table({ title: 'password reset email', cols: ['waited'],
        rows: [['3.8 s'], ['0.00 s']],
        lead: (i) => ['one shared queue', 'own fast queue'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_QUEUES, 'python', 'queues.py'), output(OUT_QUEUES, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Scheduling',
    title: 'Scheduling and rate limits: run later, run every day, and stay under the provider’s limit',
    kind: 'Step',
    body: [
      'Use <strong>countdown</strong> or <strong>eta</strong> to run once later: a cart reminder set with countdown=2 ran <strong>2.0 s later</strong>. Use <strong>celery beat</strong> with a crontab for repeating jobs, like refreshing prices every night.',
      'Beat set to every 1 s ran <strong>4 times in 4.5 s</strong>, 1.0 s apart. Run <strong>exactly one</strong> beat process; two would send every scheduled job twice.',
      'Providers cap requests a minute. <strong>rate_limit="120/m"</strong> spaced 6 calls <strong>0.5 s apart</strong>. Celery rate limits are <strong>per worker</strong>, so divide the provider’s limit by the number of workers, or share a token bucket in Redis.',
    ],
    example: { title: 'Scheduling tools', steps: [
      'countdown / eta: once, later',
      'celery beat: crontab schedules',
      'Cloud: EventBridge, Cloud Scheduler',
      'Node: BullMQ repeatable jobs',
    ] },
    note: { title: 'In practice', text: 'Long countdowns on Redis wait inside the worker, and if they are longer than the visibility timeout (1 hour by default) they can be delivered twice. For reminders days ahead, store the due time in your database and let a beat job pick up what is due.' },
    plain: [
      { term: 'countdown', means: 'Run after N seconds.', everyday: 'An oven timer.', ai: 'Cart reminder.' },
      { term: 'celery beat', means: 'Sends scheduled tasks.', everyday: 'A school bell.', ai: 'Nightly re-embedding.' },
      { term: 'rate_limit', means: 'Max task starts per time.', everyday: 'One customer per counter.', ai: '120/m per worker.' },
    ],
    lines: part(9),
    facts: [
      { label: 'countdown=2', value: 'ran 2.0 s later' },
      { label: 'Beat every 1 s', value: '4 runs in 4.5 s' },
      { label: '120/m', value: '0.5 s apart', hot: true },
      { label: 'Rate limit is', value: 'per worker' },
    ],
    view: () => row(
      table({ title: 'when tasks run', cols: ['result'],
        rows: [['2.0 s later'], ['gaps 1.0, 1.0, 1.0 s'], ['0.0, 0.5 ... 2.5 s']],
        lead: (i) => ['countdown=2', 'beat every 1 s', 'rate_limit 120/m, 6 calls'][i] }),
      col(codeBox(PY_SCHED, 'python', 'scheduling.py'), output(OUT_SCHED, { title: 'Output', tone: (i) => (i === 0 || i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Production',
    title: 'Production: time limits, a failed-jobs list, safe shutdown, monitoring, and choosing a tool',
    kind: 'Step',
    body: [
      'A hung provider call can block a worker forever. <strong>soft_time_limit</strong> raises <strong>SoftTimeLimitExceeded</strong> inside the task so it can clean up; <strong>time_limit</strong> then kills the process. The stuck summary was stopped after <strong>1.0 s</strong> and its cleanup ran.',
      'Failures went to a <strong>failed-jobs list</strong> through the task_failure signal, so someone can inspect and replay them. On deploys, <strong>SIGTERM</strong> starts a warm shutdown: the worker finished its 1.5 s task, then exited.',
      'Watch queue length, failures and run time with <strong>Flower</strong> or Prometheus. On Redis, set <strong>visibility_timeout</strong> above your longest task (default 1 hour). Pick the tool by need: BackgroundTasks, <strong>RQ</strong> or <strong>arq</strong>, <strong>Celery</strong>, <strong>BullMQ</strong> in Node, or <strong>SQS</strong> and <strong>Temporal</strong>.',
    ],
    example: { title: 'Production checklist', steps: [
      'Time limits on every task',
      'Idempotent tasks, bounded retries',
      'Failed jobs kept and alerted on',
      'Queue length and age monitored',
    ] },
    note: { title: 'Interview tip', text: 'Cover why jobs exist (202 now, work later), the broker and worker model, ack late plus idempotent tasks, retries with backoff only for errors that can pass, chains and chords, progress polling, separate queues for slow and fast work, per-worker rate limits, time limits, a dead-letter list and monitoring.' },
    plain: [
      { term: 'soft time limit', means: 'A warning the task can catch.', everyday: '“Five minutes left.”', ai: 'Clean up, then fail.' },
      { term: 'dead-letter list', means: 'Where failed jobs wait.', everyday: 'Returned-to-sender mail.', ai: 'failed_jobs in Redis.' },
      { term: 'warm shutdown', means: 'Finish running tasks, then stop.', everyday: 'Last orders, then close.', ai: 'SIGTERM on deploy.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Stuck task stopped', value: 'after 1.0 s', hot: true },
      { label: 'Failed jobs', value: 'kept in a list' },
      { label: 'SIGTERM', value: 'task finished first' },
      { label: 'Redis visibility', value: '1 hour default' },
    ],
    view: () => row(
      col(
        table({ title: 'which tool when?', cols: ['use'],
          rows: [['FastAPI BackgroundTasks'], ['RQ or arq'], ['Celery'], ['BullMQ'], ['SQS, Temporal']],
          lead: (i) => ['tiny, can be lost', 'simple Python queues', 'full features, Python', 'Node and MERN apps', 'managed or durable workflows'][i] }),
        callout('Reply with 202 and a job id, run the work on workers, ack late and make tasks idempotent, retry only what can pass, split pipelines into chords, keep slow and fast work on separate queues, respect rate limits, and set time limits, a failed-jobs list and monitoring.', 'hot'),
      ),
      col(codeBox(PY_PROD, 'python', 'production.py'), output(OUT_PROD, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'keep' : i === 1 ? 'hot' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Background Jobs',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 5 and 8 come up most: why use a queue, retries, at-least-once delivery with idempotency, and separate queues. Expect a follow-up on “what happens if a worker crashes mid-task?”.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe the jobs behind an AI shop: the API returns 202 and a job id, Celery or BullMQ workers on separate llm and fast queues, retries with backoff for 429 and 5xx, done keys so reruns are safe, chords for embedding batches, progress polling, a per-worker rate limit, time limits and a failed-jobs list.' },
    view: () => row(col(...JOBS_QA.slice(0, 5)), col(...JOBS_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is sizing workers; 2 is a backlog; 3 is retry waits; 4 is a rate limit; 5 is duplicates.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add background jobs to a FastAPI shop: an upload endpoint that returns 202 with a job id, a Celery chain that extracts, chunks and embeds products with a chord, retries with backoff for provider errors, a done key so receipts are never sent twice, a progress endpoint, separate llm and fast queues, and a test that kills a worker mid-task and checks nothing is lost or duplicated.' },
    lines: part(11),
    view: () => row(
      col(...JOBS_PRACTICE_CARDS),
      col(
        codeBox(JOBS_PY_PRACTICE, 'python', 'practice.py'),
        output(JOBS_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
