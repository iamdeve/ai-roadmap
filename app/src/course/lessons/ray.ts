// 16 · Ray: distributed Python for AI work. Tasks and object refs,
// ray.wait for stragglers, the shared object store, actors that keep a model
// loaded, retries and restarts after failures, Ray Data for batch inference,
// Ray Tune with ASHA early stopping, Ray Train for PyTorch DDP, Ray Serve with
// replicas, batching and composition, and resources and placement groups.
// Everything ran on a real local Ray 2.61 cluster with 4 CPUs on one machine,
// where "fake_gpu" is a custom resource standing in for GPUs; the model is the
// one from 16 Model Serving, and the work in part 1 is a timed stand-in.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHAT = String.raw`# 1. Ray in one idea: turn a Python function into a task that runs on any core or machine in the cluster (real Ray, 4 CPUs)
import os, time
os.environ['RAY_USAGE_STATS_ENABLED'] = '0'                                # no usage reporting
import numpy as np, ray
ray.init(num_cpus=4, resources={'fake_gpu': 2}, include_dashboard=False, log_to_driver=False, logging_level='ERROR')
def embed(doc_id):                                                          # stand-in for 0.5 s of CPU work per document
    t = time.perf_counter(); x = 0.0
    while time.perf_counter() - t < 0.5: x += 1
    return doc_id, os.getpid()
t = time.perf_counter(); local = [embed(i) for i in range(8)]; seq = time.perf_counter() - t
embed_remote = ray.remote(embed)                                            # same function, now a Ray task
t = time.perf_counter(); refs = [embed_remote.remote(i) for i in range(8)]   # returns object refs at once (futures)
print('remote() returned %d object refs in %.3f s, before any work finished' % (len(refs), time.perf_counter() - t))
res = ray.get(refs); par = time.perf_counter() - t
print('8 documents: plain Python %.1f s, Ray tasks %.1f s on %d worker processes' % (seq, par, len({pid for _, pid in res})))
print('cluster resources:', {k: v for k, v in ray.cluster_resources().items() if k in ('CPU', 'fake_gpu')})`;
const OUT_WHAT = String.raw`remote() returned 8 object refs in 0.085 s, before any work finished
8 documents: plain Python 4.0 s, Ray tasks 1.3 s on 4 worker processes
cluster resources: {'CPU': 4.0, 'fake_gpu': 2.0}`;
const PY_WAIT = String.raw`# 2. Futures: start everything, take results as they finish with ray.wait, and stop waiting for stragglers
@ray.remote
def summarise(doc_id, secs):
    time.sleep(secs); return 'summary of doc %d' % doc_id
secs = [0.2, 1.5, 0.3, 0.4, 3.0, 0.25, 0.35, 0.3]                          # doc 4 is a straggler
t = time.perf_counter()
pending = [summarise.remote(i, s) for i, s in enumerate(secs)]
order = []
while pending:
    done, pending = ray.wait(pending, num_returns=1, timeout=1.0)          # whatever finished first, or give up after 1 s
    if not done:
        for r in pending: ray.cancel(r, force=True)                        # stop the straggler instead of waiting
        order.append('gave up on %d slow task at %.1fs' % (len(pending), time.perf_counter() - t)); break
    order.append('%s at %.1fs' % (ray.get(done[0]).split()[-1], time.perf_counter() - t))
print('results in finishing order:', ', '.join(order))
t = time.perf_counter(); ray.get([summarise.remote(i, s) for i, s in enumerate(secs)]); print('plain ray.get on all 8 waits for the slowest: %.1f s' % (time.perf_counter() - t))
@ray.remote
def pipeline(doc_id):                                                       # tasks can start other tasks (fan out, then fan in)
    parts = ray.get([summarise.remote(doc_id * 10 + k, 0.2) for k in range(3)])
    return len(parts)
print('nested tasks: each pipeline fanned out to 3 tasks ->', ray.get([pipeline.remote(i) for i in range(4)]))`;
const OUT_WAIT = String.raw`results in finishing order: 0 at 0.2s, 2 at 0.3s, 3 at 0.4s, 5 at 0.6s, 6 at 0.8s, 7 at 0.9s, 1 at 1.5s, gave up on 1 slow task at 2.5s
plain ray.get on all 8 waits for the slowest: 3.4 s
nested tasks: each pipeline fanned out to 3 tasks -> [3, 3, 3, 3]`;
const PY_STORE = String.raw`# 3. The object store: put a big array in shared memory once, and let every task read it without copying
emb = np.random.default_rng(0).standard_normal((400_000, 128), dtype=np.float32)   # 205 MB of document embeddings
@ray.remote
def top_match(table, query_seed):
    q = np.random.default_rng(query_seed).standard_normal(128, dtype=np.float32)
    return int(np.argmax(table @ q)), table.flags.writeable
t = time.perf_counter(); res = ray.get([top_match.remote(emb, s) for s in range(8)]); passed = time.perf_counter() - t
t = time.perf_counter(); ref = ray.put(emb); put_s = time.perf_counter() - t                   # stored once, shared by all workers
t = time.perf_counter(); res2 = ray.get([top_match.remote(ref, s) for s in range(8)]); shared = time.perf_counter() - t
print('table: %.0f MB' % (emb.nbytes / 1e6))
print('pass the array to each of 8 tasks: %.2f s (serialised into the store for every call)' % passed)
print('ray.put once (%.2f s), then pass the ref: %.2f s; same answers: %s' % (put_s, shared, [r[0] for r in res] == [r[0] for r in res2]))
print('tasks see a read-only, zero-copy numpy view: writeable = %s' % res2[0][1])
print('object store memory:', '%.0f MB available' % (ray.available_resources().get('object_store_memory', 0) / 1e6))`;
const OUT_STORE = String.raw`table: 205 MB
pass the array to each of 8 tasks: 0.41 s (serialised into the store for every call)
ray.put once (0.01 s), then pass the ref: 0.06 s; same answers: True
tasks see a read-only, zero-copy numpy view: writeable = False
object store memory: 4763 MB available`;
const PY_ACTORS = String.raw`# 4. Actors: a worker that keeps state, such as a loaded model, between calls (tasks would reload it every time)
import joblib
from ray.util import ActorPool
MODEL_PATH = '/tmp/serve-model-v1.joblib'                                  # the gradient-boosted model from 16 Model Serving
X = np.random.default_rng(1).normal(size=(64, 20)).astype(np.float32)
@ray.remote
def predict_task(rows):                                                     # a task: loads the model on every call
    m = joblib.load(MODEL_PATH); return float(m.predict_proba(rows)[:, 1].mean())
@ray.remote
class Scorer:                                                               # an actor: a process with its own state
    def __init__(self):
        t = time.perf_counter(); self.m = joblib.load(MODEL_PATH); self.load_s = time.perf_counter() - t; self.calls = 0
    def predict(self, rows):
        self.calls += 1; return float(self.m.predict_proba(rows)[:, 1].mean())
    def stats(self): return self.calls, self.load_s
t = time.perf_counter(); a = ray.get([predict_task.remote(X) for _ in range(40)]); task_s = time.perf_counter() - t
actors = [Scorer.remote() for _ in range(4)]; ray.get([s.stats.remote() for s in actors])   # wait until loaded
pool = ActorPool(actors)
t = time.perf_counter(); b = list(pool.map(lambda s, rows: s.predict.remote(rows), [X] * 40)); actor_s = time.perf_counter() - t
stats = ray.get([s.stats.remote() for s in actors])
print('40 batches with tasks (load each time): %.2f s' % task_s)
print('40 batches with 4 actors (loaded once, %.3f s each): %.2f s; calls per actor %s' % (stats[0][1], actor_s, [c for c, _ in stats]))
print('same answers: %s' % (np.allclose(a, b)))
counter = Scorer.remote(); [counter.predict.remote(X) for _ in range(5)]
print('an actor runs its calls one at a time, in order, so its state stays consistent: calls = %d' % ray.get(counter.stats.remote())[0])`;
const OUT_ACTORS = String.raw`40 batches with tasks (load each time): 0.96 s
40 batches with 4 actors (loaded once, 0.662 s each): 0.08 s; calls per actor [10, 10, 10, 10]
same answers: True
an actor runs its calls one at a time, in order, so its state stays consistent: calls = 5`;
const PY_FAULT = String.raw`# 5. Failures: Ray retries a task whose worker died, and restarts a crashed actor, but the actor's memory is gone
import pathlib
mark = pathlib.Path('/tmp/ray-crash-once'); mark.unlink(missing_ok=True)
@ray.remote(max_retries=3)
def fragile(x):
    if not mark.exists(): mark.touch(); os._exit(1)                         # the worker process dies on the first try
    return x * 2
print('task whose worker crashed once: result %d after an automatic retry' % ray.get(fragile.remote(21)))
@ray.remote(max_retries=0)
def buggy(): raise ValueError('bad input')
try: ray.get(buggy.remote())
except ray.exceptions.RayTaskError as e: print('a Python exception is not retried by default: %s' % type(e.cause).__name__)
@ray.remote(max_restarts=2)                                                # restart the process; calls are not retried by default
class Counter:
    def __init__(self): self.n = 0
    def add(self): self.n += 1; return self.n
    def crash(self): os._exit(1)
c = Counter.remote()
before = ray.get([c.add.remote() for _ in range(5)])[-1]
try: ray.get(c.crash.remote())
except ray.exceptions.RayActorError: pass
for _ in range(100):                                                       # the restart takes a moment
    try: after = ray.get(c.add.remote()); break
    except ray.exceptions.RayActorError: time.sleep(0.1)
print('actor counted to %d, crashed, was restarted, and now says %d: keep important state outside the actor' % (before, after))
print('careful: with max_task_retries the crashing call itself is retried and can use up every restart')`;
const OUT_FAULT = String.raw`task whose worker crashed once: result 42 after an automatic retry
a Python exception is not retried by default: ValueError
actor counted to 5, crashed, was restarted, and now says 1: keep important state outside the actor
careful: with max_task_retries the crashing call itself is retried and can use up every restart`;
const PY_DATA = String.raw`# 6. Ray Data: batch inference over a dataset that streams through a pool of model actors
import ray.data, pandas as pd, shutil
ctx = ray.data.DataContext.get_current(); ctx.enable_progress_bars = False
shutil.rmtree('/tmp/ray-scores', ignore_errors=True)
rows = np.random.default_rng(2).normal(size=(200_000, 20)).astype(np.float32)
ds = ray.data.from_items([{'id': i, 'features': rows[i]} for i in range(len(rows))], override_num_blocks=40)
class BatchScorer:                                                          # one instance per actor: the model loads once
    def __init__(self): self.m = joblib.load(MODEL_PATH)
    def __call__(self, batch):
        batch['risk'] = self.m.predict_proba(np.stack(batch['features']))[:, 1]; del batch['features']; return batch
t = time.perf_counter()
scored = ds.map_batches(BatchScorer, batch_size=4096, concurrency=3, batch_format='numpy')   # 3 actors, batches of 4,096 rows
scored.write_parquet('/tmp/ray-scores')
secs = time.perf_counter() - t
out = pd.read_parquet('/tmp/ray-scores')
print('scored %s rows in %.1f s (%s rows/s) with 3 model actors' % (f'{len(out):,}', secs, f'{len(out) / secs:,.0f}'))
print('written as %d parquet files; columns %s; high risk (> 0.9): %.1f%%' % (len(os.listdir('/tmp/ray-scores')), list(out.columns), 100 * (out.risk > 0.9).mean()))
print('blocks stream through read -> score -> write, so the dataset never has to fit in memory at once')`;
const OUT_DATA = String.raw`scored 200,000 rows in 5.5 s (36,289 rows/s) with 3 model actors
written as 40 parquet files; columns ['id', 'risk']; high risk (> 0.9): 45.2%
blocks stream through read -> score -> write, so the dataset never has to fit in memory at once`;
const PY_TUNE = String.raw`# 7. Ray Tune: search hyperparameters in parallel and stop weak trials early with the ASHA scheduler
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.basic_variant import BasicVariantGenerator
import contextlib, io
from sklearn.linear_model import SGDClassifier
rng7 = np.random.default_rng(3)
Xt = rng7.normal(size=(6000, 30)); yt = (Xt[:, :5].sum(1) + 0.5 * rng7.normal(size=6000) > 0).astype(int)
Xtr, ytr, Xva, yva = Xt[:5000], yt[:5000], Xt[5000:], yt[5000:]
def trainable(config):
    clf = SGDClassifier(loss='log_loss', alpha=config['alpha'], learning_rate='constant', eta0=config['eta0'], random_state=0)
    for epoch in range(20):
        for i in range(0, 5000, 500): clf.partial_fit(Xtr[i:i + 500], ytr[i:i + 500], classes=[0, 1])
        tune.report({'acc': clf.score(Xva, yva), 'epoch': epoch + 1})   # ASHA looks at this after each epoch
space = {'alpha': tune.loguniform(1e-6, 1e-1), 'eta0': tune.loguniform(1e-4, 1.0)}
tuner = tune.Tuner(tune.with_resources(trainable, {'cpu': 1}), param_space=space,
                   tune_config=tune.TuneConfig(metric='acc', mode='max', num_samples=24, search_alg=BasicVariantGenerator(random_state=0), scheduler=ASHAScheduler(max_t=20, grace_period=2, reduction_factor=3)),
                   run_config=tune.RunConfig(storage_path='/tmp/ray-tune', verbose=0))
t = time.perf_counter()
with contextlib.redirect_stdout(io.StringIO()): results = tuner.fit()   # keep Tune's progress tables out of this output
secs = time.perf_counter() - t
df = results.get_dataframe()
best = results.get_best_result()
epochs = df['training_iteration'].astype(int)
print('24 trials in %.1f s on 4 CPUs; epochs run per trial: %s' % (secs, dict(sorted(epochs.value_counts().to_dict().items()))))
print('ASHA ran %d of %d possible epochs (%.0f%% saved)' % (epochs.sum(), 24 * 20, 100 * (1 - epochs.sum() / 480)))
print('best: accuracy %.3f with alpha %.1e, eta0 %.1e; worst finished trial %.3f' % (best.metrics['acc'], best.config['alpha'], best.config['eta0'], df['acc'].min()))`;
const OUT_TUNE = String.raw`24 trials in 18.9 s on 4 CPUs; epochs run per trial: {2: 18, 6: 3, 20: 3}
ASHA ran 114 of 480 possible epochs (76% saved)
best: accuracy 0.924 with alpha 1.6e-06, eta0 1.2e-04; worst finished trial 0.651`;
const PY_TRAIN = String.raw`# 8. Ray Train: the same PyTorch training loop, run as DDP on several workers, with metrics and a checkpoint per epoch
import tempfile, torch, torch.nn as nn
import ray.train, ray.train.torch
from ray.train import ScalingConfig, RunConfig, Checkpoint
def train_loop(config):
    torch.manual_seed(0); torch.set_num_threads(1)
    model = ray.train.torch.prepare_model(nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 1)))   # wraps it in DDP
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    rank, world = ray.train.get_context().get_world_rank(), ray.train.get_context().get_world_size()
    g = torch.Generator().manual_seed(1); x = torch.randn(4000, 20, generator=g); y = (x[:, :3].sum(1, keepdim=True) > 0).float()
    xs, ys = x[rank::world], y[rank::world]                                 # each worker trains on its own share
    for epoch in range(3):
        for i in range(0, len(xs), 100):
            loss = nn.functional.binary_cross_entropy_with_logits(model(xs[i:i + 100]), ys[i:i + 100]); opt.zero_grad(); loss.backward(); opt.step()
        acc = ((model(x) > 0).float() == y).float().mean().item()
        with tempfile.TemporaryDirectory() as d:
            if rank == 0: torch.save(model.module.state_dict(), os.path.join(d, 'model.pt'))
            ray.train.report({'epoch': epoch + 1, 'loss': loss.item(), 'acc': acc, 'world': world}, checkpoint=Checkpoint.from_directory(d) if rank == 0 else None)
trainer = ray.train.torch.TorchTrainer(train_loop, scaling_config=ScalingConfig(num_workers=2, use_gpu=False),
                                       run_config=RunConfig(storage_path='/tmp/ray-train', name='ddp-demo'))
t = time.perf_counter()
with contextlib.redirect_stdout(io.StringIO()): result = trainer.fit()
print('2 workers, %.1f s: final %s' % (time.perf_counter() - t, {k: round(v, 3) if isinstance(v, float) else v for k, v in result.metrics.items() if k in ('epoch', 'loss', 'acc', 'world')}))
print('checkpoint saved: %s' % sorted(os.listdir(result.checkpoint.path)))
print('on a GPU cluster: ScalingConfig(num_workers=16, use_gpu=True), and the same loop runs on 16 GPUs')`;
const OUT_TRAIN = String.raw`2 workers, 14.6 s: final {'epoch': 3, 'loss': 0.073, 'acc': 0.993, 'world': 2}
checkpoint saved: ['model.pt']
on a GPU cluster: ScalingConfig(num_workers=16, use_gpu=True), and the same loop runs on 16 GPUs`;
const PY_SERVE = String.raw`# 9. Ray Serve: model deployments with replicas, request batching and composition, behind one HTTP endpoint
from ray import serve
import httpx
from starlette.requests import Request
@serve.deployment(num_replicas=2)
class RiskModel:
    def __init__(self): self.m = joblib.load(MODEL_PATH); self.pid = os.getpid()
    @serve.batch(max_batch_size=16, batch_wait_timeout_s=0.005)             # Serve groups concurrent calls for us
    async def score(self, rows):
        probs = self.m.predict_proba(np.stack(rows))[:, 1]
        return [(float(p), len(rows), self.pid) for p in probs]
@serve.deployment
class Api:                                                                  # composition: validate here, score in another deployment
    def __init__(self, model): self.model = model
    async def __call__(self, req: Request):
        vals = (await req.json())['values']
        if len(vals) != 20: return {'error': 'need 20 values'}
        p, batch, pid = await self.model.score.remote(np.asarray(vals, dtype=np.float32))
        return {'risk': round(p, 4), 'batch_size': batch, 'replica_pid': pid}
serve.start(http_options={'port': 8011}, logging_config={'log_level': 'ERROR'})
serve.run(Api.bind(RiskModel.bind()), route_prefix='/risk', blocking=False)
import asyncio
async def fire(n):
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8011', timeout=30) as c:
        return await asyncio.gather(*(c.post('/risk', json={'values': X[i % 64].tolist()}) for i in range(n)))
t = time.perf_counter(); rs = asyncio.run(fire(200)); secs = time.perf_counter() - t
js = [r.json() for r in rs]
print('200 concurrent requests in %.2f s; average batch %.1f; replicas used: %d' % (secs, np.mean([j['batch_size'] for j in js]), len({j['replica_pid'] for j in js})))
print('one answer:', js[0])
print('bad input:', httpx.post('http://127.0.0.1:8011/risk', json={'values': [1, 2]}).json())
serve.shutdown()`;
const OUT_SERVE = String.raw`200 concurrent requests in 2.41 s; average batch 1.6; replicas used: 2
one answer: {'risk': 0.9955, 'batch_size': 3, 'replica_pid': 23047}
bad input: {'error': 'need 20 values'}`;
const PY_RES = String.raw`# 10. Resources and placement: Ray schedules by declared resources, including GPUs and fractions of them
from ray.util.placement_group import placement_group, placement_group_table
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
@ray.remote(num_cpus=0.5)
def gpu_job(secs=0.5): time.sleep(secs); return os.getpid()
for share in (1, 0.5):                                                      # this cluster declares 2 "fake_gpu" units
    t = time.perf_counter(); ray.get([gpu_job.options(resources={'fake_gpu': share}).remote() for _ in range(4)])
    print('4 jobs asking for %-3s GPU each: %.1f s (%d run at once)' % (share, time.perf_counter() - t, round(2 / share)))
pg = placement_group([{'CPU': 1, 'fake_gpu': 1}, {'CPU': 1, 'fake_gpu': 1}], strategy='STRICT_PACK')   # reserve both together
ray.get(pg.ready())
info = placement_group_table(pg)
print('placement group: %s, strategy %s, %d bundles reserved' % (info['state'], info['strategy'], len(info['bundles'])))
pids = ray.get([gpu_job.options(resources={'fake_gpu': 1}, scheduling_strategy=PlacementGroupSchedulingStrategy(pg, placement_group_bundle_index=i)).remote(0.1) for i in range(2)])
print('two training workers placed in the reserved bundles: %d processes' % len(set(pids)))
print('free fake_gpu while the group holds them: %s' % ray.available_resources().get('fake_gpu', 0))
ray.util.remove_placement_group(pg); time.sleep(0.5)
print('after removing the group: %s free' % ray.available_resources().get('fake_gpu', 0))
ray.shutdown()`;
const OUT_RES = String.raw`4 jobs asking for 1   GPU each: 1.4 s (2 run at once)
4 jobs asking for 0.5 GPU each: 0.9 s (4 run at once)
placement group: CREATED, strategy STRICT_PACK, 2 bundles reserved
two training workers placed in the reserved bundles: 2 processes
free fake_gpu while the group holds them: 0
after removing the group: 2.0 free`;
const RAY_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Tasks: 100 documents take 0.5 s each. How long on 1 core, and on a 4-node cluster with 8 cores per node (no overhead)?
print(f'P1 one core {100 * 0.5:.0f} s; 32 cores {math.ceil(100 / 32) * 0.5:.1f} s ({math.ceil(100 / 32)} waves)')

# P2. Object store: a 2 GB embedding table is used by 50 tasks. How much data is copied if you pass the array to each task,
#     and if you ray.put it once and pass the reference (on one node)?
print(f'P2 passing the array: about {2 * 50} GB serialised; ray.put once: 2 GB, then shared without copies')

# P3. Actors: loading a model takes 4 s and a prediction 0.05 s. How long do 400 predictions take with a task per call
#     on 8 cores, and with 8 actors that load once?
print(f'P3 tasks: {400 / 8 * (4 + 0.05):.0f} s; actors: {4 + 400 / 8 * 0.05:.1f} s')

# P4. ASHA: 27 trials, grace period 1 epoch, reduction factor 3, max 27 epochs. Rungs at 1, 3, 9 and 27 epochs keep a third
#     of the trials at each rung. How many epochs in total, compared with running every trial to 27?
counts = [27, 9, 3, 1]; rungs = [1, 3, 9, 27]
total = sum(c * (r - prev) for c, r, prev in zip(counts, rungs, [0] + rungs[:-1]))
print(f'P4 {total} epochs instead of {27 * 27} ({1 - total / 729:.0%} saved)')

# P5. Fractional GPUs: 4 GPUs, each small model asks for 0.25 GPU. How many replicas fit, and how many if each asks 0.5?
print(f'P5 {int(4 / 0.25)} replicas at 0.25, {int(4 / 0.5)} at 0.5 (Ray counts, it does not isolate memory)')`;
const RAY_OUT_PRACTICE = String.raw`P1 one core 50 s; 32 cores 2.0 s (4 waves)
P2 passing the array: about 100 GB serialised; ray.put once: 2 GB, then shared without copies
P3 tasks: 202 s; actors: 6.5 s
P4 81 epochs instead of 729 (89% saved)
P5 16 replicas at 0.25, 8 at 0.5 (Ray counts, it does not isolate memory)`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['tasks', PY_WHAT],
  ['futures and ray.wait', PY_WAIT],
  ['object store', PY_STORE],
  ['actors', PY_ACTORS],
  ['failures', PY_FAULT],
  ['Ray Data', PY_DATA],
  ['Ray Tune', PY_TUNE],
  ['Ray Train', PY_TRAIN],
  ['Ray Serve', PY_SERVE],
  ['resources and placement', PY_RES],
  ['practice: solutions', RAY_PY_PRACTICE],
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

const RAY_QA = [
  card('1. What is Ray, and what are tasks?', 'Ray is a framework for running Python across many cores and machines. A function decorated with @ray.remote becomes a task: calling .remote() returns an object ref (a future) at once and the work runs in a worker process anywhere in the cluster (step 1). Eight 0.5 s jobs took 4.0 s in plain Python and 1.3 s as Ray tasks on 4 workers. The same code scales from a laptop to a cluster.'),
  card('2. How do you handle results that finish at different times?', 'ray.get waits for everything, so one slow task delays all; ray.wait returns whichever refs are done, optionally with a timeout (step 2). Results arrived in finishing order from 0.2 s to 1.5 s, and the 3 s straggler was cancelled at 2.5 s, while ray.get on all eight took 3.4 s. Tasks can also start other tasks, fanning out and back in.'),
  card('3. What is the object store and why does it matter?', 'Each node has a shared-memory object store; ray.put stores an object once and tasks receive references, reading numpy arrays without copying (step 3). Passing a 205 MB table to 8 tasks took 0.41 s because it was serialised for every call; ray.put once (0.01 s) and passing the ref took 0.06 s. Workers see a read-only view, so copy before modifying.'),
  card('4. When do you use an actor instead of a task?', 'When work needs state that is expensive to create or must persist, such as a loaded model, a database connection or a counter (step 4). Tasks reloading the model for 40 batches took 0.96 s; 4 actors that loaded once (0.66 s each) served the 40 batches in 0.08 s, 10 calls each through an ActorPool. An actor runs its method calls one at a time, so its state stays consistent.'),
  card('5. How does Ray handle failures?', 'Tasks are retried when their worker dies (max_retries), but ordinary Python exceptions are not retried unless you ask (retry_exceptions) (step 5). A task whose worker crashed returned 42 after a retry. A crashed actor is restarted with max_restarts, but its memory is lost: the counter went from 5 back to 1. With max_task_retries the crashing call itself can be retried and use up every restart, so keep important state outside actors.'),
  card('6. How do you run batch inference with Ray Data?', 'Build a dataset, call map_batches with a callable class so each actor loads the model once, set the batch size and concurrency, and write the results (step 6). 200,000 rows were scored in 5.5 s (36,289 rows/s) by 3 model actors and written as 40 parquet files. Blocks stream through read, score and write, so the data never has to fit in memory at once.'),
  card('7. How does Ray Tune speed up hyperparameter search?', 'It runs trials in parallel and schedulers such as ASHA stop poor trials early at rungs (step 7). 24 trials took 18.9 s on 4 CPUs; most stopped after 2 epochs and only 3 ran all 20, so 114 of 480 epochs were used (76% saved). The best trial reached 0.924 accuracy. Tune also supports Bayesian search, population-based training and checkpointing.'),
  card('8. What does Ray Train add over plain PyTorch DDP?', 'It starts and coordinates the workers, sets up the process group, wraps the model with prepare_model, and collects metrics and checkpoints with ray.train.report (step 8). The same training loop ran on 2 workers, reached 0.993 accuracy and saved model.pt; on a GPU cluster you change ScalingConfig to 16 workers with use_gpu=True. Fault tolerance can restart from the last checkpoint.'),
  card('9. What is Ray Serve good for?', 'Serving Python models and pipelines with replicas, autoscaling, request batching (@serve.batch) and composition of several deployments behind one HTTP endpoint (step 9). An Api deployment validated input and called a RiskModel deployment with 2 replicas; 200 concurrent requests took 2.41 s and used both replicas. It suits multi-step pipelines; LLM engines such as vLLM can run inside it.'),
  card('10. How does Ray schedule work on GPUs?', 'By declared resources: tasks and actors ask for num_cpus, num_gpus (fractions allowed) or custom resources, and run only where those are free (step 10). With 2 GPU units, jobs asking for a whole unit ran 2 at a time and jobs asking for 0.5 ran 4 at a time. Placement groups reserve bundles together (STRICT_PACK on one node, SPREAD across nodes) for training gangs. Ray counts resources but does not isolate GPU memory. On Kubernetes, KubeRay runs Ray clusters with autoscaling.'),
];

const RAY_PRACTICE_CARDS = [
  card('P1. Tasks', '100 documents take 0.5 s each. How long on 1 core, and on 4 nodes with 8 cores each, ignoring overhead?'),
  card('P2. Object store', 'A 2 GB table is used by 50 tasks on one node. About how much is serialised if you pass the array each time, and if you ray.put it once?'),
  card('P3. Actors', 'Loading a model takes 4 s, a prediction 0.05 s. How long do 400 predictions take with a task per call on 8 cores, and with 8 actors that load once?'),
  card('P4. ASHA', '27 trials, rungs at 1, 3, 9 and 27 epochs, keeping a third at each rung. How many epochs in total, against running all 27 trials to the end?'),
  card('P5. Fractional GPUs', '4 GPUs and models asking for 0.25 GPU each. How many replicas fit, and how many at 0.5 each?'),
  card('Say it out loud', 'In one minute: “You must embed 50 million documents with a model nightly, on a cluster of GPU machines. How would you do it with Ray?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-ray',
  code,
  factsTitle: 'Ray',
  factsFoot: 'Ray runs Python across many cores and machines. Tasks are remote functions that return object refs; ray.wait handles stragglers; the object store shares big data without copies; actors keep state such as a loaded model. Ray retries tasks and restarts actors after failures. On top sit Ray Data for batch inference, Ray Tune for hyperparameter search, Ray Train for distributed PyTorch and Ray Serve for online serving, all scheduled by declared CPU, GPU and custom resources.',
  steps: [
  {
    label: 'Tasks',
    title: 'What Ray is: turn a Python function into a task that runs on any worker',
    kind: 'Concept',
    body: [
      '<strong>Ray</strong> is an open-source framework for running Python across many cores and many machines. One API covers a laptop and a cluster of hundreds of GPU nodes, and it is used for batch inference, training, tuning and serving at companies such as OpenAI, Uber and Spotify.',
      'Add <strong>@ray.remote</strong> to a function and call it with <strong>.remote()</strong>. The call returns an <strong>object ref</strong> (a future) at once: 8 refs came back in 0.085 s, before any work finished. <strong>ray.get</strong> waits for the values.',
      'Eight 0.5 s documents took <strong>4.0 s</strong> in plain Python and <strong>1.3 s</strong> as Ray tasks on 4 worker processes. ray.init started a local cluster with 4 CPUs and 2 units of a custom resource called fake_gpu, which stands in for GPUs in this lesson.',
    ],
    example: { title: 'From function to task', steps: [
      'ray.init() starts or joins a cluster',
      '@ray.remote marks the function',
      'f.remote(x) returns a ref at once',
      'ray.get(refs) collects the values',
    ] },
    note: { title: 'In practice', text: 'On a real cluster you call ray.init(address=\'auto\') and the same code spreads over every node. Keep each task to at least a few milliseconds of work, because scheduling a task has a small fixed cost.' },
    plain: [
      { term: 'task', means: 'A remote function call.', everyday: 'A job handed to any free worker.', ai: 'embed.remote(i).' },
      { term: 'object ref', means: 'A handle to a result that may not exist yet.', everyday: 'A ticket you swap for your order.', ai: '8 refs in 0.085 s.' },
      { term: 'worker', means: 'A process that runs tasks.', everyday: 'One cook in a kitchen.', ai: '4 here.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Refs returned in', value: '0.085 s' },
      { label: 'Plain Python', value: '4.0 s' },
      { label: 'Ray, 4 workers', value: '1.3 s', hot: true },
      { label: 'Cluster', value: '4 CPU, 2 fake_gpu' },
    ],
    view: () => row(
      table({ title: '8 documents, 0.5 s each', cols: ['time', 'workers'],
        rows: [['4.0 s', '1'], ['1.3 s', '4']],
        lead: (i) => ['plain Python', 'Ray tasks'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_WHAT, 'python', 'tasks.py'), output(OUT_WHAT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'ray.wait',
    title: 'Futures and ray.wait: use results as they finish and cancel a straggler',
    kind: 'Step',
    body: [
      '<strong>ray.get</strong> on a list waits for the slowest item. Seven summaries finished between 0.2 and 1.5 s, but one took 3 s, so a plain ray.get on all eight took <strong>3.4 s</strong>.',
      '<strong>ray.wait</strong> returns the refs that are done, one at a time here, with a <strong>timeout</strong>. The loop handled each result as it arrived and, when nothing new came within 1 s, cancelled the straggler with <strong>ray.cancel</strong> at 2.5 s.',
      'Tasks can start other tasks. Each of 4 pipelines fanned out to 3 summary tasks and gathered them back: [3, 3, 3, 3]. This is how map-reduce and agent fan-out patterns are written in Ray.',
    ],
    example: { title: 'Handle results as they come', steps: [
      'Start all tasks, keep the refs',
      'ray.wait(pending, num_returns=1, timeout)',
      'Process each done ref straight away',
      'Cancel what is too slow',
    ] },
    note: { title: 'In practice', text: 'Use ray.wait to show progress, to stream results to a user, or to keep a fixed number of tasks in flight so a huge job does not flood memory. Never call ray.get inside a loop that submits tasks, because that runs them one by one.' },
    plain: [
      { term: 'straggler', means: 'A task much slower than the rest.', everyday: 'The last guest holding up dinner.', ai: 'The 3 s summary.' },
      { term: 'ray.wait', means: 'Return whichever refs are ready.', everyday: 'Serving dishes as each one is cooked.', ai: 'timeout=1.0.' },
      { term: 'nested task', means: 'A task that starts tasks.', everyday: 'A manager splitting work for a team.', ai: '3 per pipeline.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Seven results', value: '0.2 to 1.5 s' },
      { label: 'Straggler cancelled at', value: '2.5 s', hot: true },
      { label: 'Plain ray.get', value: '3.4 s' },
      { label: 'Nested results', value: '[3, 3, 3, 3]' },
    ],
    view: () => row(
      table({ title: 'waiting for 8 summaries', cols: ['last useful result', 'done'],
        rows: [['3.4 s', 'after the slowest'], ['1.5 s', 'straggler cancelled at 2.5 s']],
        lead: (i) => ['ray.get on all', 'ray.wait loop'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_WAIT, 'python', 'wait.py'), output(OUT_WAIT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Object store',
    title: 'The object store: put big data in once and pass references',
    kind: 'Step',
    body: [
      'Every Ray node has a shared-memory <strong>object store</strong> (4,763 MB available here). Task arguments and results live in it, and workers on the same node read numpy arrays from it <strong>without copying</strong>.',
      'Passing a 205 MB embedding table to each of 8 tasks took <strong>0.41 s</strong>, because Ray serialised it into the store for every call. <strong>ray.put</strong> once (0.01 s) and passing the ref took <strong>0.06 s</strong>, with the same answers.',
      'Workers see a <strong>read-only</strong> view (writeable = False), so a task that needs to change the array must copy it first. On other nodes the object is fetched once per node, and objects no longer referenced are freed automatically.',
    ],
    example: { title: 'Share big data well', steps: [
      'ref = ray.put(big_array) once',
      'Pass ref to every task',
      'Read it zero-copy inside the task',
      'Copy only if you must modify it',
    ] },
    note: { title: 'In practice', text: 'Put model weights, lookup tables and shared datasets once. If the store fills up, Ray spills objects to disk, which is slow; watch store usage in the Ray dashboard and drop refs you no longer need.' },
    plain: [
      { term: 'object store', means: 'Shared memory holding Ray objects.', everyday: 'A notice board everyone can read.', ai: '4,763 MB.' },
      { term: 'ray.put', means: 'Store an object and get a ref.', everyday: 'Pinning one copy on the board.', ai: '0.01 s.' },
      { term: 'zero-copy', means: 'Read without duplicating the data.', everyday: 'Reading the board, not photocopying it.', ai: 'writeable False.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Table size', value: '205 MB' },
      { label: 'Pass the array 8 times', value: '0.41 s' },
      { label: 'ray.put once + refs', value: '0.07 s', hot: true },
      { label: 'Store available', value: '4,763 MB' },
    ],
    view: () => row(
      table({ title: '205 MB table to 8 tasks', cols: ['time', 'copies serialised'],
        rows: [['0.41 s', '8'], ['0.01 s + 0.06 s', '1']],
        lead: (i) => ['pass the array', 'ray.put, pass ref'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_STORE, 'python', 'object_store.py'), output(OUT_STORE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Actors',
    title: 'Actors: keep a model loaded in a worker and send it many calls',
    kind: 'Step',
    body: [
      'An <strong>actor</strong> is a class marked with @ray.remote. Ray starts one process for each instance, and it keeps its <strong>state</strong> between calls: a loaded model, a database connection, a cache or a counter.',
      'Scoring 40 batches with tasks reloaded the model every time: <strong>0.96 s</strong>. Four Scorer actors loaded it once (0.662 s each) and an <strong>ActorPool</strong> shared the 40 batches out, 10 per actor, in <strong>0.08 s</strong> with the same answers.',
      'An actor runs its method calls <strong>one at a time, in order</strong>, so its state stays consistent: 5 calls left the counter at exactly 5. For more throughput, create more actors, or mark methods async if they mostly wait on I/O.',
    ],
    example: { title: 'Tasks or actors?', steps: [
      'Stateless, short work: tasks',
      'Expensive setup: actors',
      'State shared between calls: actor',
      'Many actors + ActorPool to scale',
    ] },
    note: { title: 'In practice', text: 'Load the model in __init__, not in each method. An actor keeps its CPU or GPU reserved while it lives, so kill actors you no longer need with ray.kill or let them go out of scope.' },
    plain: [
      { term: 'actor', means: 'A remote object with its own process and state.', everyday: 'A specialist who stays at one desk.', ai: 'Scorer.' },
      { term: 'ActorPool', means: 'Shares calls across a set of actors.', everyday: 'A queue that sends you to the next free desk.', ai: '10 calls each.' },
      { term: 'state', means: 'Data kept between calls.', everyday: 'Notes on the desk.', ai: 'Loaded model.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Tasks, reload each time', value: '0.96 s' },
      { label: 'Actors, loaded once', value: '0.08 s', hot: true },
      { label: 'Load per actor', value: '0.662 s' },
      { label: 'Calls per actor', value: '10, 10, 10, 10' },
    ],
    view: () => row(
      table({ title: '40 batches', cols: ['time', 'model loads'],
        rows: [['0.96 s', '40'], ['0.08 s', '4 (beforehand)']],
        lead: (i) => ['tasks', '4 actors + pool'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_ACTORS, 'python', 'actors.py'), output(OUT_ACTORS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Failures',
    title: 'Failures: retried tasks, restarted actors and the state an actor loses',
    kind: 'Step',
    body: [
      'Machines and processes die, so Ray recovers on its own. A task whose <strong>worker process crashed</strong> is retried (max_retries, 3 by default): the fragile task returned <strong>42</strong> after one automatic retry.',
      'An ordinary Python exception is <strong>not</strong> retried unless you ask with retry_exceptions, because the same bug would fail again: the ValueError came straight back. Ray can also rebuild lost objects by re-running the task that made them.',
      'An actor with <strong>max_restarts</strong> is restarted after a crash, but it starts again from __init__: the counter went from 5 back to <strong>1</strong>. With max_task_retries the call that crashed is retried too, and here that call crashed every time and used up every restart.',
    ],
    example: { title: 'Plan for failure', steps: [
      'Make tasks safe to run twice',
      'retry_exceptions only for flaky errors',
      'max_restarts for long-lived actors',
      'Save important state outside actors',
    ] },
    note: { title: 'In practice', text: 'Spot instances get reclaimed and GPUs fail, so checkpoint actor state to object storage and write results with idempotent keys. Ray Train and Ray Serve add their own recovery on top of these basics.' },
    plain: [
      { term: 'max_retries', means: 'How often a task reruns after a crash.', everyday: 'Trying the call again when the line drops.', ai: 'Result 42.' },
      { term: 'max_restarts', means: 'How often an actor process is restarted.', everyday: 'Rehiring someone who forgot everything.', ai: 'Count 5 -> 1.' },
      { term: 'idempotent', means: 'Running twice has the same effect as once.', everyday: 'Pressing the lift button again.', ai: 'Safe retries.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Crashed task', value: '42 after retry', hot: true },
      { label: 'ValueError', value: 'not retried' },
      { label: 'Actor count after restart', value: '5 -> 1' },
      { label: 'max_task_retries risk', value: 'uses up restarts' },
    ],
    view: () => row(
      table({ title: 'what Ray does on failure', cols: ['default', 'result here'],
        rows: [['retry 3 times', '42'], ['no retry', 'ValueError'], ['restart if max_restarts', 'state lost: 1']],
        lead: (i) => ['worker crash in a task', 'Python exception', 'actor crash'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_FAULT, 'python', 'failures.py'), output(OUT_FAULT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Ray Data',
    title: 'Ray Data: batch inference over a large dataset with model actors',
    kind: 'Step',
    body: [
      '<strong>Ray Data</strong> splits a dataset into <strong>blocks</strong> and streams them through steps such as read, map_batches and write. It is the common way to run offline batch inference or embedding over millions of rows on a cluster.',
      '<strong>map_batches</strong> with a callable class and concurrency=3 started 3 model actors that loaded the model once each. They scored <strong>200,000 rows in 5.5 s</strong> (36,289 rows/s) in batches of 4,096 and wrote 40 parquet files with columns id and risk.',
      'Blocks flow through the steps as a stream, so the dataset never has to fit in memory at once. On GPUs you set num_gpus=1 for the scorer, and Ray Data keeps the GPUs fed while CPU workers read and preprocess.',
    ],
    example: { title: 'Batch inference pipeline', steps: [
      'ray.data.read_parquet(path)',
      'map_batches(Preprocess) on CPUs',
      'map_batches(Model, concurrency=N, num_gpus=1)',
      'write_parquet(output)',
    ] },
    note: { title: 'In practice', text: 'Tune batch_size to the largest that fits in memory, set concurrency to the number of GPUs, and read straight from S3 or GCS. For embedding 50 million documents this is usually cheaper and simpler than calling an online endpoint.' },
    plain: [
      { term: 'block', means: 'A chunk of rows Ray Data moves around.', everyday: 'One box on a conveyor belt.', ai: '40 blocks.' },
      { term: 'map_batches', means: 'Apply a function to batches of rows.', everyday: 'A machine that processes a box at a time.', ai: '4,096 rows.' },
      { term: 'streaming execution', means: 'Steps run at once on different blocks.', everyday: 'Washing, drying and folding together.', ai: 'Read, score, write.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Rows scored', value: '200,000' },
      { label: 'Throughput', value: '36,289 rows/s', hot: true },
      { label: 'Model actors', value: '3' },
      { label: 'Parquet files', value: '40' },
    ],
    view: () => row(
      table({ title: 'batch scoring with Ray Data', cols: ['value'],
        rows: [['200,000'], ['5.5 s'], ['36,289'], ['45.2%']],
        lead: (i) => ['rows', 'time', 'rows per second', 'high risk (> 0.9)'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DATA, 'python', 'batch_inference.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Ray Tune',
    title: 'Ray Tune: run many trials in parallel and stop weak ones early with ASHA',
    kind: 'Step',
    body: [
      '<strong>Ray Tune</strong> runs hyperparameter trials in parallel, each as a Ray task or actor that reports a metric after every epoch with <strong>tune.report</strong>. A <strong>scheduler</strong> decides which trials keep going.',
      '<strong>ASHA</strong> (asynchronous successive halving) checks trials at rungs, here after 2, 6 and 18 epochs with 20 as the most, and keeps only the best third at each. 24 trials of an SGD classifier ran in <strong>18.9 s</strong>: 18 stopped after 2 epochs, 3 after 6 and only 3 ran all 20.',
      'That used <strong>114 of 480</strong> possible epochs, 76% saved. The best trial reached <strong>0.924</strong> accuracy (alpha 1.6e-06, eta0 1.2e-04) and the worst finished trial 0.651. Tune also offers Bayesian search with Optuna and population-based training.',
    ],
    example: { title: 'A tuning job', steps: [
      'Define the search space',
      'Report the metric every epoch',
      'ASHA: max_t, grace_period, reduction_factor',
      'Read the best config, retrain on all data',
    ] },
    note: { title: 'In practice', text: 'Set grace_period long enough that early numbers mean something, give each trial the resources it needs (for example 1 GPU), and checkpoint so stopped or failed trials can be resumed.' },
    plain: [
      { term: 'trial', means: 'One run with one set of hyperparameters.', everyday: 'One recipe attempt.', ai: '24 trials.' },
      { term: 'ASHA', means: 'Early stopping by successive halving.', everyday: 'Rounds of a contest, half go home each round.', ai: '76% saved.' },
      { term: 'rung', means: 'A point where trials are compared.', everyday: 'A checkpoint in a race.', ai: 'Epochs 2, 6, 18.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Trials', value: '24 in 18.9 s' },
      { label: 'Epochs used', value: '114 of 480', hot: true },
      { label: 'Best accuracy', value: '0.924' },
      { label: 'Worst finished', value: '0.651' },
    ],
    view: () => row(
      table({ title: 'where ASHA stopped the 24 trials', cols: ['trials', 'epochs used'],
        rows: [['18', '36'], ['3', '18'], ['3', '60']],
        lead: (i) => ['stopped at 2 epochs', 'stopped at 6', 'ran all 20'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_TUNE, 'python', 'tune_asha.py'), output(OUT_TUNE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Ray Train',
    title: 'Ray Train: run a PyTorch DDP loop on many workers without writing launch code',
    kind: 'Step',
    body: [
      '<strong>Ray Train</strong> runs your training function on several workers. It starts the processes, sets up the torch.distributed process group (16 Distributed Training) and gives each worker its rank and data shard.',
      'Inside the loop, <strong>prepare_model</strong> wraps the model in DDP and <strong>ray.train.report</strong> sends metrics and a <strong>Checkpoint</strong>. Two CPU workers trained for 3 epochs in 14.6 s, reaching loss 0.073 and accuracy 0.993, and saved model.pt.',
      'To move to GPUs you change only the <strong>ScalingConfig</strong>, for example num_workers=16 and use_gpu=True. With a failure config, Ray Train restarts from the last checkpoint when a worker dies.',
    ],
    example: { title: 'From script to cluster', steps: [
      'Write train_loop(config)',
      'prepare_model and prepare_data_loader',
      'report metrics and checkpoints',
      'TorchTrainer(ScalingConfig(...)).fit()',
    ] },
    note: { title: 'In practice', text: 'Ray Train also wraps FSDP, DeepSpeed, Hugging Face Accelerate and Lightning. Store checkpoints in shared storage such as S3 through RunConfig(storage_path=...) so any node can resume.' },
    plain: [
      { term: 'TorchTrainer', means: 'Ray Train’s runner for PyTorch.', everyday: 'A coach who gathers the team and starts practice.', ai: '2 workers.' },
      { term: 'ScalingConfig', means: 'How many workers and which resources.', everyday: 'How many players and what kit.', ai: 'use_gpu=True.' },
      { term: 'Checkpoint', means: 'Saved training state Ray tracks.', everyday: 'A save point in a game.', ai: 'model.pt.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Workers', value: '2 (CPU)' },
      { label: 'Time', value: '14.6 s' },
      { label: 'Final accuracy', value: '0.993', hot: true },
      { label: 'Checkpoint', value: 'model.pt' },
    ],
    view: () => row(
      table({ title: 'what you write and what Ray Train does', cols: ['who'],
        rows: [['Ray Train'], ['Ray Train'], ['you'], ['you, through report']],
        lead: (i) => ['start workers, process group', 'restart after failure', 'training loop', 'metrics and checkpoint'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_TRAIN, 'python', 'ray_train.py'), output(OUT_TRAIN, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Ray Serve',
    title: 'Ray Serve: replicas, request batching and composed deployments behind one endpoint',
    kind: 'Step',
    body: [
      '<strong>Ray Serve</strong> turns Python classes into HTTP <strong>deployments</strong>. Each deployment runs as one or more <strong>replicas</strong> (actors), can autoscale, and can call other deployments, so a whole pipeline sits behind one endpoint.',
      'Here an Api deployment checks the input and calls a RiskModel deployment with 2 replicas. <strong>@serve.batch</strong> groups concurrent calls into one model call: 200 concurrent requests took <strong>2.41 s</strong> with an average batch of 1.6, and both replicas were used.',
      'A bad request came back as {\'error\': \'need 20 values\'} from the Api step, without reaching the model. This is the same batching idea as 16 Model Serving, written for you; LLM engines such as vLLM can run inside Serve deployments.',
    ],
    example: { title: 'A Serve app', steps: [
      '@serve.deployment(num_replicas=2) class Model',
      '@serve.batch on the scoring method',
      'Api deployment holds a handle to Model',
      'serve.run(Api.bind(Model.bind()))',
    ] },
    note: { title: 'In practice', text: 'Set autoscaling_config with min and max replicas and a target of ongoing requests per replica, give GPU replicas num_gpus, and run Serve on Kubernetes with KubeRay for rolling upgrades.' },
    plain: [
      { term: 'deployment', means: 'A served class with its settings.', everyday: 'A counter in a shop.', ai: 'Api, RiskModel.' },
      { term: 'replica', means: 'One running copy of a deployment.', everyday: 'One clerk at that counter.', ai: '2 replicas.' },
      { term: 'model composition', means: 'Deployments calling deployments.', everyday: 'Reception passing you to a specialist.', ai: 'Api -> RiskModel.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Concurrent requests', value: '200 in 2.41 s' },
      { label: 'Average batch', value: '1.6' },
      { label: 'Replicas used', value: '2', hot: true },
      { label: 'Bad input', value: 'rejected by Api' },
    ],
    view: () => row(
      table({ title: 'one request through the app', cols: ['does'],
        rows: [['parse and check 20 values'], ['batch and score'], ['return risk']],
        lead: (i) => ['Api deployment', 'RiskModel replica', 'Api deployment'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SERVE, 'python', 'ray_serve.py'), output(OUT_SERVE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Resources',
    title: 'Resources and placement: fractional GPUs and placement groups for training gangs',
    kind: 'Step',
    body: [
      'Ray schedules by <strong>declared resources</strong>. A task or actor asks for num_cpus, num_gpus or a custom resource, and runs only where enough is free. Here fake_gpu stands in for 2 GPUs; on a GPU machine you would write num_gpus.',
      'Four 0.5 s jobs asking for a whole unit ran 2 at a time: <strong>1.4 s</strong>. Asking for <strong>0.5</strong> each let 4 run at once: <strong>0.9 s</strong>. Ray only counts fractions; it does not split GPU memory, so the models must really fit side by side.',
      'A <strong>placement group</strong> reserves bundles of resources together, all or nothing. STRICT_PACK put 2 bundles on one node, two training workers ran in them, and no fake_gpu was free until the group was removed (then 2.0). SPREAD places bundles on different nodes instead.',
    ],
    example: { title: 'Ask for what you need', steps: [
      'num_gpus=1 for a full model',
      'num_gpus=0.25 for small models sharing',
      'Placement group for workers that start together',
      'Custom resources for special hardware',
    ] },
    note: { title: 'Interview tip', text: 'Cover tasks and object refs, ray.wait for stragglers, the object store and ray.put, actors for stateful work, retries and restarts, Ray Data for batch inference, Tune with ASHA, Train for distributed PyTorch, Serve with replicas, batching and composition, and resources, fractional GPUs and placement groups. Mention KubeRay for running Ray on Kubernetes.' },
    plain: [
      { term: 'fractional GPU', means: 'Asking for part of a GPU’s count.', everyday: 'Sharing a table at a busy café.', ai: '0.5 each.' },
      { term: 'placement group', means: 'Resources reserved together.', everyday: 'Booking seats for a group, together or not at all.', ai: 'STRICT_PACK.' },
      { term: 'KubeRay', means: 'Operator that runs Ray on Kubernetes.', everyday: 'A manager hiring and releasing staff.', ai: 'RayCluster.' },
    ],
    lines: part(10),
    facts: [
      { label: '1 unit each', value: '1.4 s, 2 at once' },
      { label: '0.5 each', value: '0.9 s, 4 at once', hot: true },
      { label: 'Placement group', value: 'STRICT_PACK, 2 bundles' },
      { label: 'Free while held', value: '0, then 2.0' },
    ],
    view: () => row(
      col(
        table({ title: '4 jobs of 0.5 s on 2 GPU units', cols: ['at once', 'time'],
          rows: [['2', '1.4 s'], ['4', '0.9 s']],
          lead: (i) => ['1 unit each', '0.5 unit each'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
        callout('Use tasks for stateless work and actors for loaded models, put big data in the object store once, handle stragglers with ray.wait, plan for retries, and use Ray Data, Tune, Train and Serve for batch, search, training and serving, each asking for the resources it really needs.', 'hot'),
      ),
      col(codeBox(PY_RES, 'python', 'resources.py'), output(OUT_RES, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Ray',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 6 and 10 come up most: the object store and ray.put, when to use actors, batch inference with Ray Data, and GPU scheduling. Expect a follow-up asking how you would embed or score tens of millions of documents on a GPU cluster.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a Ray job you ran or would run: what was tasks and what was actors, how you passed big data through the object store, the batch size and concurrency you chose for Ray Data, how you handled failures and spot reclaims, and how you served or tuned models with Serve or Tune.' },
    view: () => row(col(...RAY_QA.slice(0, 5)), col(...RAY_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is task parallelism; 2 is the object store; 3 is tasks against actors; 4 is ASHA savings; 5 is fractional GPUs.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Install Ray on your laptop and run a batch job of yours: score a CSV with map_batches and a model actor, compare it with a plain loop, then tune one hyperparameter with Tune and ASHA, and serve the best model with Ray Serve and 2 replicas.' },
    lines: part(11),
    view: () => row(
      col(...RAY_PRACTICE_CARDS),
      col(
        codeBox(RAY_PY_PRACTICE, 'python', 'practice.py'),
        output(RAY_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
