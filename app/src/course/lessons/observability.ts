// 15 · Observability for AI applications: the three pillars (metrics, traces,
// logs) linked by the trace id. Real OpenTelemetry SDK spans with GenAI
// semantic-convention attributes, W3C context propagation and baggage, JSON
// logs carrying trace ids, RED metrics and histogram quantiles with
// prometheus_client, SLOs with error budgets and burn-rate alerts, head vs tail
// sampling, LLM token and cost attribution, PII redaction and cardinality, and
// a walk from alert to root cause. Everything runs locally: the chat app, the
// model calls, the traffic and the incidents are simulated stand-ins, and the
// prices are made up. Agent run tracing is covered in 11 Agent Orchestration;
// model and data quality in 15 Model Monitoring.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why observability: an average hides the slow requests, and only linked details say why (simulated chat app)
import numpy as np
rng = np.random.default_rng(7)
n = 10000
route = rng.choice(['/chat', '/search', '/health'], n, p=[0.5, 0.3, 0.2])
cache_hit = rng.random(n) < 0.7
lat = np.where(route == '/health', rng.gamma(2, 0.004, n), rng.gamma(2, 0.15, n))      # seconds
retried = (route == '/chat') & ~cache_hit & (rng.random(n) < 0.08)    # hidden cause: reranker times out, call retried
lat = lat + retried * rng.uniform(2, 9, n)
status = np.where(lat > 8, 504, 200)                                   # the gateway gives up after 8 seconds

print('10,000 requests: average %.2f s, p50 %.2f s, p95 %.2f s, p99 %.2f s' % (lat.mean(), *np.percentile(lat, [50, 95, 99])))
for r in ['/chat', '/search', '/health']:
    m = route == r
    print('  %-8s %5d requests  average %.2f s  p99 %.2f s  errors %d' % (r, m.sum(), lat[m].mean(), np.percentile(lat[m], 99), (status[m] != 200).sum()))
slow = lat > 3
print('requests over 3 s: %d (%.1f%%), a dashboard says "slow", not why' % (slow.sum(), 100 * slow.mean()))
for name, flag in [('route /chat', route == '/chat'), ('cache miss', ~cache_hit), ('reranker retried', retried)]:
    print('  of the slow ones, %-17s %5.1f%%   (of all requests %5.1f%%)' % (name, 100 * flag[slow].mean(), 100 * flag.mean()))`;
const OUT_WHY = String.raw`10,000 requests: average 0.31 s, p50 0.20 s, p95 0.72 s, p99 3.61 s
  /chat     4983 requests  average 0.44 s  p99 6.18 s  errors 21
  /search   2964 requests  average 0.30 s  p99 1.01 s  errors 0
  /health   2053 requests  average 0.01 s  p99 0.03 s  errors 0
requests over 3 s: 116 (1.2%), a dashboard says "slow", not why
  of the slow ones, route /chat       100.0%   (of all requests  49.8%)
  of the slow ones, cache miss        100.0%   (of all requests  30.7%)
  of the slow ones, reranker retried  100.0%   (of all requests   1.3%)`;
const PY_TRACES = String.raw`# 2. Traces with the real OpenTelemetry SDK: one chat request as a tree of spans with GenAI attributes (stand-in model)
import random
from contextlib import contextmanager
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.sdk.resources import Resource
from opentelemetry.trace import SpanKind, StatusCode

class SeededIds(RandomIdGenerator):                     # fixed ids so this output repeats; the default ids are random
    def __init__(self, seed): self.r = random.Random(seed)
    def generate_span_id(self): return self.r.getrandbits(64)
    def generate_trace_id(self): return self.r.getrandbits(128)

exporter = InMemorySpanExporter()
provider = TracerProvider(resource=Resource.create({'service.name': 'support-bot'}), id_generator=SeededIds(1))
provider.add_span_processor(SimpleSpanProcessor(exporter))  # real apps use BatchSpanProcessor + an OTLP exporter
tracer = provider.get_tracer('support-bot')
NS, clock = 1_000_000, [1_766_000_000_000 * 1_000_000]   # a simulated clock in nanoseconds, so timings repeat

@contextmanager
def span(name, own_ms, attrs=None, kind=SpanKind.INTERNAL):
    with tracer.start_as_current_span(name, kind=kind, start_time=clock[0], end_on_exit=False) as s:
        s.set_attributes(attrs or {})
        yield s
        clock[0] += own_ms * NS                                          # time spent in this span itself
        s.end(end_time=clock[0])

with span('POST /chat', 6, {'http.request.method': 'POST', 'http.route': '/chat'}, SpanKind.SERVER):
    with span('embeddings stand-in-embed', 25, {'gen_ai.operation.name': 'embeddings', 'gen_ai.request.model': 'stand-in-embed'}):
        pass
    with span('vector search', 140, {'db.system.name': 'qdrant', 'app.top_k': 8}):
        pass
    with span('chat stand-in-small', 1350, {'gen_ai.operation.name': 'chat', 'gen_ai.request.model': 'stand-in-small',
            'gen_ai.usage.input_tokens': 1840, 'gen_ai.usage.output_tokens': 41, 'gen_ai.response.finish_reasons': ('tool_calls',)}):
        pass
    with span('execute_tool get_order_status', 300, {'gen_ai.operation.name': 'execute_tool', 'gen_ai.tool.name': 'get_order_status'}) as t:
        t.add_event('retry', {'attempt': 2, 'reason': 'orders API timed out after 250 ms'})
    with span('chat stand-in-small', 980, {'gen_ai.operation.name': 'chat', 'gen_ai.request.model': 'stand-in-small',
            'gen_ai.usage.input_tokens': 1925, 'gen_ai.usage.output_tokens': 212, 'gen_ai.response.finish_reasons': ('stop',)}):
        pass

spans = exporter.get_finished_spans()
by_id = {s.context.span_id: s for s in spans}
def depth(s): return 0 if s.parent is None else 1 + depth(by_id[s.parent.span_id])
print('trace %032x: %d spans, all share it' % (spans[0].context.trace_id, len(spans)))
for s in sorted(spans, key=lambda s: (s.start_time, depth(s))):
    a = s.attributes
    extra = ('  tokens in %d out %d' % (a['gen_ai.usage.input_tokens'], a['gen_ai.usage.output_tokens'])) if 'gen_ai.usage.input_tokens' in a else ''
    extra += ('  events: %s' % s.events[0].name) if s.events else ''
    print('%-32s %5d ms%s' % ('  ' * depth(s) + s.name, (s.end_time - s.start_time) // NS, extra))
root = [s for s in spans if s.parent is None][0]
print('root kind %s, parent of every child = %016x, status %s' % (root.kind.name, root.context.span_id, root.status.status_code.name))`;
const OUT_TRACES = String.raw`trace cd613e30d8f16adf91b7584a2265b1f5: 6 spans, all share it
POST /chat                        2801 ms
  embeddings stand-in-embed         25 ms
  vector search                    140 ms
  chat stand-in-small             1350 ms  tokens in 1840 out 41
  execute_tool get_order_status    300 ms  events: retry
  chat stand-in-small              980 ms  tokens in 1925 out 212
root kind SERVER, parent of every child = 1027c4d1c386bbc4, status UNSET`;
const PY_PROPAGATE = String.raw`# 3. Context propagation: one trace across two services through the W3C traceparent header, and what breaks without it
from opentelemetry import baggage, context as otel_context
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator

prop = CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])
exp3 = InMemorySpanExporter()
def make_tracer(service, seed):
    p = TracerProvider(resource=Resource.create({'service.name': service}), id_generator=SeededIds(seed))
    p.add_span_processor(SimpleSpanProcessor(exp3))
    return p.get_tracer(service)
gateway, retriever = make_tracer('gateway', 3), make_tracer('retriever', 4)

def retriever_handle(headers):                          # runs in another process; it only sees the HTTP headers
    token = otel_context.attach(prop.extract(headers, context=otel_context.Context()))  # a new process starts empty
    with retriever.start_as_current_span('POST /search', kind=SpanKind.SERVER) as s:
        s.set_attribute('app.tier', baggage.get_baggage('tier') or 'unknown')
    otel_context.detach(token)

def gateway_handle(send_headers):
    token = otel_context.attach(baggage.set_baggage('tier', 'premium'))
    with gateway.start_as_current_span('POST /chat', kind=SpanKind.SERVER):
        with gateway.start_as_current_span('call retriever', kind=SpanKind.CLIENT):
            headers = {}
            if send_headers:
                prop.inject(headers)                        # adds traceparent (and baggage) to the outgoing request
            retriever_handle(headers)
    otel_context.detach(token)
    return headers

h = gateway_handle(True)
print('traceparent:', h['traceparent'], '| baggage:', h['baggage'])
v, tid, pid, flags = h['traceparent'].split('-')
print('  version %s, trace id %s..., parent span %s, flags %s (01 = sampled, 02 = random trace id)' % (v, tid[:8], pid, flags))
done = exp3.get_finished_spans()
print('with the header: %d spans in %d trace(s); retriever parent = gateway client span: %s; tier seen: %s' % (len(done),
      len({s.context.trace_id for s in done}), done[0].parent.span_id == done[1].context.span_id, done[0].attributes['app.tier']))
exp3.clear()
gateway_handle(False)
done = exp3.get_finished_spans()
print('without it:      %d spans in %d trace(s); retriever span has a parent: %s; tier seen: %s' % (len(done),
      len({s.context.trace_id for s in done}), done[0].parent is not None, done[0].attributes['app.tier']))`;
const OUT_PROPAGATE = String.raw`traceparent: 00-216363698b529b4a97b750923ceb3ffd-795b929e9a9a80fd-03 | baggage: tier=premium
  version 00, trace id 21636369..., parent span 795b929e9a9a80fd, flags 03 (01 = sampled, 02 = random trace id)
with the header: 3 spans in 1 trace(s); retriever parent = gateway client span: True; tier seen: premium
without it:      3 spans in 2 trace(s); retriever span has a parent: False; tier seen: unknown`;
const PY_LOGS = String.raw`# 4. Structured JSON logs that carry the trace id, so one search finds every line of a failing request
import io, json, logging, re
from opentelemetry import trace

class JsonFormatter(logging.Formatter):
    def format(self, r):
        d = {'level': r.levelname, 'logger': r.name, 'msg': r.getMessage(), **getattr(r, 'fields', {})}
        ctx = trace.get_current_span().get_span_context()       # the span that is active while the line is written
        if ctx.is_valid:
            d['trace_id'], d['span_id'] = format(ctx.trace_id, '032x'), format(ctx.span_id, '016x')
        return json.dumps(d)

sink = io.StringIO()
h = logging.StreamHandler(sink); h.setFormatter(JsonFormatter())
log = logging.getLogger('support-bot'); log.handlers = [h]; log.propagate = False; log.setLevel(logging.INFO)

def chat_request(user, order, fail):
    with tracer.start_as_current_span('POST /chat'):
        log.info('request received', extra={'fields': {'route': '/chat', 'user_hash': user}})
        with tracer.start_as_current_span('execute_tool get_order_status'):
            log.debug('calling orders API', extra={'fields': {'order_id': order}})       # dropped at INFO level
            if fail:
                log.error('orders API failed', extra={'fields': {'order_id': order, 'error.type': 'TimeoutError', 'attempts': 3}})
        log.info('request done', extra={'fields': {'route': '/chat', 'status': 500 if fail else 200}})

for i in range(30):
    chat_request('u%03d' % (i % 7), 9000 + i, fail=(i == 17))
lines = [json.loads(l) for l in sink.getvalue().splitlines()]
bad = [l for l in lines if l['level'] == 'ERROR'][0]
print('%d log lines from 30 requests (DEBUG lines dropped); one error line:' % len(lines))
print(' ', json.dumps(bad)[:150] + '...')
same = [l for l in lines if l['trace_id'] == bad['trace_id']]
print('every line with trace_id %s...: %d' % (bad['trace_id'][:8], len(same)))
for l in same:
    print('  %-5s %-18s span %s  %s' % (l['level'], l['msg'], l['span_id'][:6], {k: v for k, v in l.items() if k in ('status', 'attempts')}))
print('errors counted by field, no regex: %d with status 500 on /chat' % sum(l.get('status') == 500 for l in lines))
text = 'Order 9017 failed after three attempts for user u003'                 # the same fact as free text
print('free text needs a regex per wording: %s, because this line says "three", not 3' % re.findall(r'(\d+) failed after (\d+) attempts', text))`;
const OUT_LOGS = String.raw`61 log lines from 30 requests (DEBUG lines dropped); one error line:
  {"level": "ERROR", "logger": "support-bot", "msg": "orders API failed", "order_id": 9017, "error.type": "TimeoutError", "attempts": 3, "trace_id": "2b...
every line with trace_id 2b28fef0...: 3
  INFO  request received   span 3a1890  {}
  ERROR orders API failed  span 032632  {'attempts': 3}
  INFO  request done       span 3a1890  {'status': 500}
errors counted by field, no regex: 1 with status 500 on /chat
free text needs a regex per wording: [], because this line says "three", not 3`;
const PY_METRICS = String.raw`# 5. RED metrics with prometheus_client: rate, errors, duration, and why histogram buckets decide your p99
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

def build(buckets):
    reg = CollectorRegistry()
    reqs = Counter('http_requests', 'Requests handled', ['route', 'status'], registry=reg)
    dur = Histogram('http_request_duration_seconds', 'Request time', ['route'], buckets=buckets, registry=reg)
    for r, s, t in zip(route, status, lat):                     # the 10,000 requests from part 1
        reqs.labels(r, str(s)).inc(); dur.labels(r).observe(t)
    return reg

def histogram_quantile(q, reg, r):                               # what PromQL histogram_quantile() does
    b = [(float(s.labels['le']), s.value) for m in reg.collect() if m.name == 'http_request_duration_seconds'
         for s in m.samples if s.name.endswith('_bucket') and s.labels['route'] == r]
    rank = q * b[-1][1]; lo, below = 0.0, 0.0
    for le, cum in b:
        if cum >= rank:
            return lo if le == float('inf') else lo + (le - lo) * (rank - below) / (cum - below)  # straight line inside a bucket
        lo, below = le, cum

fine = build((0.05, 0.1, 0.25, 0.5, 1, 2, 4, 6, 8, 10))
coarse = build((0.1, 1, 10))
text = generate_latest(fine).decode().splitlines()
print('\n'.join(l for l in text if 'route="/chat"' in l and '_created' not in l and ('le="1.0"' in l or 'le="+Inf"' in l or '_count' in l or 'status="504"' in l)))
m = route == '/chat'
secs = 600                                                        # say the 10,000 requests came in 10 minutes
print('RED for /chat: rate %.2f req/s, errors %.2f%%, duration below' % (m.sum() / secs, 100 * (status[m] != 200).mean()))
for q in (0.5, 0.95, 0.99):
    print('  p%-3d true %.2f s | fine buckets %.2f s | coarse buckets %.2f s' % (q * 100, np.quantile(lat[m], q),
          histogram_quantile(q, fine, '/chat'), histogram_quantile(q, coarse, '/chat')))`;
const OUT_METRICS = String.raw`http_requests_total{route="/chat",status="504"} 21.0
http_request_duration_seconds_bucket{le="1.0",route="/chat"} 4803.0
http_request_duration_seconds_bucket{le="+Inf",route="/chat"} 4983.0
http_request_duration_seconds_count{route="/chat"} 4983.0
RED for /chat: rate 8.30 req/s, errors 0.42%, duration below
  p50  true 0.26 s | fine buckets 0.26 s | coarse buckets 0.49 s
  p95  true 0.84 s | fine buckets 0.95 s | coarse buckets 0.98 s
  p99  true 6.18 s | fine buckets 6.30 s | coarse buckets 7.51 s`;
const PY_SLO = String.raw`# 6. SLOs, error budgets and burn-rate alerts: page on what users feel, not on every blip (30 simulated days)
srng = np.random.default_rng(11)
mins = 30 * 1440
per_min = srng.poisson(20, mins)                                     # about 20 /chat requests a minute
bad_rate = np.full(mins, 0.002)                                      # normal: 0.2% slow (over 3 s) or failed
bad_rate[9 * 1440 + 600: 9 * 1440 + 640] = 0.30                      # incident A: 40 minutes, 30% bad
bad_rate[20 * 1440: 23 * 1440] = 0.012                               # incident B: a quiet leak, 1.2% bad for 3 days
bad = srng.binomial(per_min, bad_rate)
slo = 0.995                                                          # SLO: 99.5% of requests good over 30 days
budget = (1 - slo) * per_min.sum()
print('SLO 99.5%% good over 30 days: %s requests, error budget %s bad requests' % (f'{per_min.sum():,}', f'{budget:,.0f}'))
for name, sl in [('incident A (40 min)', slice(9 * 1440 + 600, 9 * 1440 + 640)), ('incident B (3 days)', slice(20 * 1440, 23 * 1440))]:
    print('  %-20s used %4.1f%% of the budget' % (name, 100 * bad[sl].sum() / budget))
print('  all 30 days          used %4.1f%%, %d bad requests left' % (100 * bad.sum() / budget, budget - bad.sum()))
print('incident A starts day 10 10:00, incident B starts day 21 00:00')

def burn(window):                                                    # burn rate = bad share in the window / allowed share
    cb, cr = np.concatenate([[0], np.cumsum(bad)]), np.concatenate([[0], np.cumsum(per_min)])
    i = np.arange(mins) + 1; j = np.maximum(i - window, 0)
    return (cb[i] - cb[j]) / np.maximum(cr[i] - cr[j], 1) / (1 - slo)
def pages(cond):                                                     # one page per run of minutes where cond holds
    starts = np.flatnonzero(cond & ~np.concatenate([[False], cond[:-1]]))
    return starts
naive = pages(burn(5) > 1)                                           # "bad share over 0.5% in the last 5 minutes"
fast = pages((burn(60) > 14.4) & (burn(5) > 14.4))                   # spends 2% of the budget in 1 hour
slow = pages((burn(360) > 6) & (burn(30) > 6))                       # spends 5% in 6 hours
ticket = pages((burn(3 * 1440) > 1) & (burn(360) > 1))               # on track to spend it all: a ticket, not a page
for name, p in [('naive 5-min threshold', naive), ('fast burn 1h+5m > 14.4', fast), ('slow burn 6h+30m > 6', slow), ('ticket 3d+6h > 1', ticket)]:
    when = ', '.join('day %d %02d:%02d' % (s // 1440 + 1, s % 1440 // 60, s % 60) for s in p[:3])
    print('%-24s %4d alerts  %s' % (name, len(p), when))`;
const OUT_SLO = String.raw`SLO 99.5% good over 30 days: 864,208 requests, error budget 4,321 bad requests
  incident A (40 min)  used  5.3% of the budget
  incident B (3 days)  used 24.5% of the budget
  all 30 days          used 66.3%, 1458 bad requests left
incident A starts day 10 10:00, incident B starts day 21 00:00
naive 5-min threshold    1541 alerts  day 1 01:58, day 1 02:11, day 1 02:43
fast burn 1h+5m > 14.4      1 alerts  day 10 10:13
slow burn 6h+30m > 6        1 alerts  day 10 10:36
ticket 3d+6h > 1            2 alerts  day 21 21:14, day 21 21:26`;
const PY_SAMPLING = String.raw`# 7. Sampling: head sampling with the SDK's TraceIdRatioBased drops most rare errors; tail sampling keeps them
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased, ALWAYS_ON
from opentelemetry.trace import Status

trng = np.random.default_rng(5)
N = 5000
is_err, is_slow = trng.random(N) < 0.01, trng.random(N) < 0.02
dur_ms = np.where(is_slow, trng.uniform(3000, 9000, N), trng.uniform(200, 1500, N))

def run(sampler, seed):
    exp = InMemorySpanExporter()
    p = TracerProvider(sampler=sampler, id_generator=SeededIds(seed)); p.add_span_processor(SimpleSpanProcessor(exp))
    t = p.get_tracer('support-bot'); t0 = 1_766_000_000_000 * NS
    for k in range(N):
        root = t.start_span('POST /chat', start_time=t0)
        ctx = trace_api.set_span_in_context(root)
        for name in ('vector search', 'chat stand-in-small', 'execute_tool get_order_status'):
            c = t.start_span(name, context=ctx, start_time=t0)
            if is_err[k] and name.startswith('execute_tool'):
                c.set_status(Status(StatusCode.ERROR, 'orders API down'))
            c.end(end_time=t0 + int(dur_ms[k] * NS / 2))
        root.end(end_time=t0 + int(dur_ms[k] * NS))
    return exp.get_finished_spans()

head = run(ParentBased(TraceIdRatioBased(0.10)), 8)                   # decide at the start, from the trace id only
traces = {}
for s in head: traces.setdefault(s.context.trace_id, []).append(s)
err_kept = sum(any(s.status.status_code == StatusCode.ERROR for s in ss) for ss in traces.values())
print('all %d traces: %d errors, %d slow (over 3 s)' % (N, is_err.sum(), is_slow.sum()))
print('head 10%%:  kept %4d traces, %5d spans; errors kept %d of %d; every kept trace complete: %s' % (len(traces), len(head),
      err_kept, is_err.sum(), all(len(ss) == 4 for ss in traces.values())))

full = run(ALWAYS_ON, 8)                                               # tail: record all, decide when the trace is finished
traces = {}
for s in full: traces.setdefault(s.context.trace_id, []).append(s)
def keep(tid, ss):                                                     # the policy an OTel Collector tail_sampling processor runs
    root = [s for s in ss if s.parent is None][0]
    return (any(s.status.status_code == StatusCode.ERROR for s in ss) or (root.end_time - root.start_time) / NS > 3000
            or tid % 100 < 5)                                          # plus 5% of normal traces as a baseline
kept = {tid: ss for tid, ss in traces.items() if keep(tid, ss)}
err_kept = sum(any(s.status.status_code == StatusCode.ERROR for s in ss) for ss in kept.values())
slow_kept = sum((([s for s in ss if s.parent is None][0].end_time - ss[0].start_time) / NS) > 3000 for ss in kept.values())
print('tail rule: kept %4d traces, %5d spans; errors kept %d of %d; slow kept %d of %d' % (len(kept), 4 * len(kept), err_kept, is_err.sum(), slow_kept, is_slow.sum()))`;
const OUT_SAMPLING = String.raw`all 5000 traces: 49 errors, 122 slow (over 3 s)
head 10%:  kept  496 traces,  1984 spans; errors kept 1 of 49; every kept trace complete: True
tail rule: kept  435 traces,  1740 spans; errors kept 49 of 49; slow kept 122 of 122`;
const PY_LLM = String.raw`# 8. LLM observability: tokens, cost per feature and per user, and time to first token, all from span attributes
PRICE = {'stand-in-small': (40, 160), 'stand-in-large': (700, 2800)}  # made-up rupees per 1M tokens (input, output)
lrng = np.random.default_rng(3)
exp8 = InMemorySpanExporter()
p8 = TracerProvider(id_generator=SeededIds(9)); p8.add_span_processor(SimpleSpanProcessor(exp8))
t8, t0 = p8.get_tracer('support-bot'), 1_766_000_000_000 * NS
features = ['answer_question', 'summarise_thread', 'draft_reply']
for k in range(3000):
    feat = lrng.choice(features, p=[0.70, 0.12, 0.18])
    user = 'u%04d' % lrng.integers(1, 400)
    if k % 21 == 0: feat, user = 'draft_reply', 'u0417'               # one client retries the same request in a loop
    model = 'stand-in-large' if feat == 'summarise_thread' else 'stand-in-small'
    tin = int(lrng.normal(14000, 3000)) if feat == 'summarise_thread' else int(lrng.normal(1800, 300))  # summaries send the whole thread
    tout = int(lrng.normal(350, 80))
    ttft = lrng.gamma(2, 0.18) + tin / 40000                          # longer prompts take longer to start answering
    total = ttft + tout / 60                                          # about 60 tokens a second after that
    s = t8.start_span('chat ' + model, start_time=t0, attributes={'gen_ai.operation.name': 'chat', 'gen_ai.request.model': model,
        'gen_ai.usage.input_tokens': tin, 'gen_ai.usage.output_tokens': tout, 'app.feature': feat, 'app.user_hash': user,
        'app.time_to_first_token_ms': int(ttft * 1000)})
    s.end(end_time=t0 + int(total * 1e9))

rows = []
for s in exp8.get_finished_spans():
    a = s.attributes; pi, po = PRICE[a['gen_ai.request.model']]
    rows.append((a['app.feature'], a['app.user_hash'], (a['gen_ai.usage.input_tokens'] * pi + a['gen_ai.usage.output_tokens'] * po) / 1e6,
                 a['app.time_to_first_token_ms'] / 1000, (s.end_time - s.start_time) / 1e9))
cost = np.array([r[2] for r in rows]); total_cost = cost.sum()
print('3,000 LLM calls cost %.0f rupees (made-up prices)' % total_cost)
for f in features:
    m = np.array([r[0] == f for r in rows])
    print('  %-16s %5.1f%% of calls  %5.1f%% of cost  %.3f rupees a call' % (f, 100 * m.mean(), 100 * cost[m].sum() / total_cost, cost[m].mean()))
calls, spend = {}, {}
for r in rows: calls[r[1]] = calls.get(r[1], 0) + 1; spend[r[1]] = spend.get(r[1], 0) + r[2]
top = sorted(calls.items(), key=lambda kv: -kv[1])[:3]
print('most calls: %s' % ', '.join('%s %d' % kv for kv in top))
print('u0417: %.1f%% of all calls, every one draft_reply: a client stuck in a retry loop, %.1f rupees' % (100 * calls['u0417'] / len(rows), spend['u0417']))
top = sorted(spend.items(), key=lambda kv: -kv[1])[:3]
print('most cost: %s (users who summarise long threads)' % ', '.join('%s %.0f rupees' % kv for kv in top))
ttft, tot = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
print('p95 time to first token %.2f s, p95 full answer %.2f s: streaming hides most of the wait' % (np.percentile(ttft, 95), np.percentile(tot, 95)))`;
const OUT_LLM = String.raw`3,000 LLM calls cost 3973 rupees (made-up prices)
  answer_question   67.2% of calls    6.5% of cost  0.128 rupees a call
  summarise_thread  11.1% of calls   91.4% of cost  10.874 rupees a call
  draft_reply       21.6% of calls    2.1% of cost  0.127 rupees a call
most calls: u0417 143, u0351 15, u0052 15
u0417: 4.8% of all calls, every one draft_reply: a client stuck in a retry loop, 18.1 rupees
most cost: u0389 59 rupees, u0165 44 rupees, u0051 43 rupees (users who summarise long threads)
p95 time to first token 0.97 s, p95 full answer 8.58 s: streaming hides most of the wait`;
const PY_HYGIENE = String.raw`# 9. Telemetry hygiene: redact personal data before it is written, and keep user ids out of metric labels
import re
from prometheus_client import CollectorRegistry, Counter, Histogram

def luhn_ok(digits):                                                   # real card numbers pass this check
    d = [int(c) for c in digits][::-1]
    return (sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0
RULES = [('email', re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+')),
         ('cnic', re.compile(r'\b\d{5}-\d{7}-\d\b')),                   # Pakistani national ID
         ('phone', re.compile(r'(?:\+92|0)3\d{2}[- ]?\d{7}\b')),         # Pakistani mobile
         ('card', re.compile(r'\b(?:\d[ -]?){15}\d\b'))]
found = {k: 0 for k, _ in RULES}
def redact(text):
    for kind, rx in RULES:
        def sub(m):
            if kind == 'card' and not luhn_ok(re.sub(r'\D', '', m.group())):
                return m.group()                                        # 16 digits that fail Luhn: an order number, keep it
            found[kind] += 1
            return '[%s]' % kind.upper()
        text = rx.sub(sub, text)
    return text
class Redact(logging.Filter):                                          # runs on every log line before any handler sees it
    def filter(self, record):
        record.msg = redact(record.getMessage()); record.args = None
        return True

msgs = ['refund for ali.khan@example.pk, card 4111 1111 1111 1111', 'call me on 0301-2345678 about order 1234567812345678',
        'my CNIC is 35202-1234567-1', 'no personal data here', 'whatsapp +923001234567 please']
sink9 = io.StringIO(); h9 = logging.StreamHandler(sink9); h9.addFilter(Redact())
plog = logging.getLogger('support-bot.chat'); plog.handlers = [h9]; plog.propagate = False; plog.setLevel(logging.INFO)
for m in msgs: plog.info(m)
for line in sink9.getvalue().splitlines()[:3]: print('  ' + line)
print('redacted:', found, '| order number kept because it fails the Luhn check')

def series(labels, users):                                             # how many time series Prometheus has to store
    reg = CollectorRegistry()
    c = Counter('chat_requests', 'Chat requests', labels, registry=reg)
    hist = Histogram('chat_seconds', 'Chat time', labels, registry=reg)  # default: 15 buckets + count + sum + created
    for u in range(users):
        for r in ('/chat', '/search'):
            for st in ('200', '500'):
                v = {'route': r, 'status': st, 'user_id': 'u%d' % u}
                vals = [v[l] for l in labels]
                c.labels(*vals).inc(); hist.labels(*vals).observe(0.4)
    return sum(1 for m in reg.collect() for s in m.samples)
few, many = series(['route', 'status'], 5000), series(['route', 'status', 'user_id'], 5000)
print('series with labels route, status:          %7d' % few)
print('series with labels route, status, user_id: %7d for 5,000 users; a million users would need about %d million' % (many, round(many * 200 / 1e6)))`;
const OUT_HYGIENE = String.raw`  refund for [EMAIL], card [CARD]
  call me on [PHONE] about order 1234567812345678
  my CNIC is [CNIC]
redacted: {'email': 1, 'cnic': 1, 'phone': 2, 'card': 1} | order number kept because it fails the Luhn check
series with labels route, status:               80
series with labels route, status, user_id:  400000 for 5,000 users; a million users would need about 80 million`;
const PY_DEBUG = String.raw`# 10. From alert to root cause: burn-rate page, then metrics, traces and logs, joined by trace id (simulated incident)
drng = np.random.default_rng(12)
exp10, sink10 = InMemorySpanExporter(), io.StringIO()
h10 = logging.StreamHandler(sink10); h10.setFormatter(JsonFormatter()); log.handlers = [h10]
tracers = {}
for ver in ('2026.12.18-1', '2026.12.18-2'):                           # the new deploy moved the nightly re-index to daytime
    p = TracerProvider(resource=Resource.create({'service.name': 'support-bot', 'service.version': ver}), id_generator=SeededIds(len(tracers) + 20))
    p.add_span_processor(SimpleSpanProcessor(exp10)); tracers[ver] = p.get_tracer('support-bot')
t0 = 1_766_000_000_000 * NS
for k in range(1200):
    ver = '2026.12.18-1' if k < 600 else '2026.12.18-2'
    rebuilding = ver.endswith('-2') and drng.random() < 0.4
    search_s = drng.uniform(3.5, 6.0) if rebuilding else drng.gamma(2, 0.07)
    chat_s = drng.gamma(3, 0.35)
    tr = tracers[ver]
    with tr.start_as_current_span('POST /chat', start_time=t0, end_on_exit=False) as root:
        with tr.start_as_current_span('vector search', start_time=t0, end_on_exit=False) as vs:
            vs.set_attribute('app.index_state', 'rebuilding' if rebuilding else 'ready')
            if rebuilding:
                log.warning('index rebuild in progress, using exact search', extra={'fields': {'collection': 'help_articles'}})
            vs.end(end_time=t0 + int(search_s * 1e9))
        with tr.start_as_current_span('chat stand-in-small', start_time=t0 + int(search_s * 1e9), end_on_exit=False) as ch:
            ch.end(end_time=t0 + int((search_s + chat_s) * 1e9))
        root.end(end_time=t0 + int((search_s + chat_s + 0.01) * 1e9))

spans = exp10.get_finished_spans()
def secs(s): return (s.end_time - s.start_time) / 1e9
roots = [s for s in spans if s.parent is None]
after = [secs(s) for s in roots if s.resource.attributes['service.version'].endswith('-2')]
print('1. page: share of /chat over 3 s since the deploy %.1f%%, burn rate %.0fx (SLO allows 0.5%%)' % (
      100 * np.mean(np.array(after) > 3), np.mean(np.array(after) > 3) / 0.005))
print('2. metrics: /chat p95 %.1f s on 2026.12.18-1, %.1f s on 2026.12.18-2: it started with the deploy' % tuple(
      np.percentile([secs(s) for s in roots if s.resource.attributes['service.version'] == v], 95) for v in ('2026.12.18-1', '2026.12.18-2')))
print('3. traces: p95 per span name, before -> after')
for name in ('vector search', 'chat stand-in-small'):
    b = [secs(s) for s in spans if s.name == name and s.resource.attributes['service.version'].endswith('-1')]
    a = [secs(s) for s in spans if s.name == name and s.resource.attributes['service.version'].endswith('-2')]
    print('     %-20s %.2f s -> %.2f s' % (name, np.percentile(b, 95), np.percentile(a, 95)))
worst = max(roots, key=secs)
child = [s for s in spans if s.parent and s.parent.span_id == worst.context.span_id and s.name == 'vector search'][0]
tid = format(worst.context.trace_id, '032x')
print('4. slowest trace %s...: %.1f s, vector search %.1f s, app.index_state=%s' % (tid[:8], secs(worst), secs(child), child.attributes['app.index_state']))
mine = [json.loads(l) for l in sink10.getvalue().splitlines() if json.loads(l)['trace_id'] == tid]
print('5. logs for that trace id: %s "%s" %s' % (mine[0]['level'], mine[0]['msg'], {'collection': mine[0]['collection']}))
slow_rebuild = np.mean([s.attributes['app.index_state'] == 'rebuilding' for s in spans if s.name == 'vector search' and secs(s) > 2])
print('6. root cause: %.0f%% of slow searches ran while the index was rebuilding; fix: move re-index back to night' % (100 * slow_rebuild))`;
const OUT_DEBUG = String.raw`1. page: share of /chat over 3 s since the deploy 38.8%, burn rate 78x (SLO allows 0.5%)
2. metrics: /chat p95 2.5 s on 2026.12.18-1, 6.8 s on 2026.12.18-2: it started with the deploy
3. traces: p95 per span name, before -> after
     vector search        0.33 s -> 5.66 s
     chat stand-in-small  2.33 s -> 2.12 s
4. slowest trace 3c139edd...: 8.9 s, vector search 6.0 s, app.index_state=rebuilding
5. logs for that trace id: WARNING "index rebuild in progress, using exact search" {'collection': 'help_articles'}
6. root cause: 100% of slow searches ran while the index was rebuilding; fix: move re-index back to night`;
const OBS_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Error budget: SLO 99.9% of requests good over 30 days, 2,000,000 requests a month.
#     How many bad requests may you have? An outage failed 600: what share of the budget is gone?
#     If the service were fully down, how many minutes would use the whole budget?
budget = (1 - 0.999) * 2_000_000
print(f'P1 budget {budget:,.0f} bad requests; the outage used {600 / budget:.0%}; full downtime allowed {0.001 * 30 * 24 * 60:.1f} minutes')

# P2. Burn rate: in the last hour 1.8% of requests failed. The SLO is 99.5%. What is the burn rate,
#     and how many days would the 30-day budget last at this rate?
burn = 0.018 / (1 - 0.995)
print(f'P2 burn rate {burn:.1f}x; the budget would last {30 / burn:.1f} days')

# P3. Histogram quantile: cumulative buckets le 0.5 -> 800, le 1 -> 950, le 2 -> 990, +Inf -> 1000.
#     Estimate p90 and p99 the way Prometheus does (straight line inside the bucket).
def q(rank, lo, hi, below, cum): return lo + (hi - lo) * (rank - below) / (cum - below)
print(f'P3 p90 = {q(900, 0.5, 1, 800, 950):.3f} s (inside 0.5-1), p99 = {q(990, 1, 2, 950, 990):.1f} s (top of 1-2)')

# P4. Sampling: 1,000,000 traces a day, 0.2% are errors. Head sampling keeps 5% at random.
#     How many error traces do you keep? A tail rule keeps every error plus 1% of the rest: how many traces in total?
errors = 1_000_000 * 0.002
print(f'P4 head keeps about {errors * 0.05:.0f} of {errors:,.0f} errors; tail keeps {errors + 0.01 * (1_000_000 - errors):,.0f} traces, all errors')

# P5. Cardinality: a histogram with labels route (6 values), status (5) and model (3), and 12 buckets.
#     Each label combination stores 12 buckets + the +Inf bucket + sum + count. How many series?
#     How many if you add user_id with 20,000 users?
combos = 6 * 5 * 3
print(f'P5 {combos * 15:,} series; with user_id {combos * 15 * 20_000:,} series, so keep user ids in traces and logs')`;
const OBS_OUT_PRACTICE = String.raw`P1 budget 2,000 bad requests; the outage used 30%; full downtime allowed 43.2 minutes
P2 burn rate 3.6x; the budget would last 8.3 days
P3 p90 = 0.833 s (inside 0.5-1), p99 = 2.0 s (top of 1-2)
P4 head keeps about 100 of 2,000 errors; tail keeps 11,980 traces, all errors
P5 1,350 series; with user_id 27,000,000 series, so keep user ids in traces and logs`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why observability', PY_WHY],
  ['traces and spans', PY_TRACES],
  ['context propagation', PY_PROPAGATE],
  ['structured logs', PY_LOGS],
  ['RED metrics', PY_METRICS],
  ['SLOs and burn rate', PY_SLO],
  ['sampling', PY_SAMPLING],
  ['LLM tokens and cost', PY_LLM],
  ['privacy and cardinality', PY_HYGIENE],
  ['alert to root cause', PY_DEBUG],
  ['practice: solutions', OBS_PY_PRACTICE],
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

const OBS_QA = [
  card('1. What is the difference between monitoring and observability?', 'Monitoring checks known questions with fixed dashboards and alerts: is latency up, are errors up. Observability means your telemetry lets you answer new questions you did not plan for, by slicing rich, linked data. In step 1 the average latency was 0.31 s and looked fine, p99 was 3.61 s, and only by slicing the slow requests by route, cache and retry did the cause show: 100% of them had a reranker retry, which happened on just 1.3% of all requests.'),
  card('2. What are the three pillars, and how do they fit together?', 'Metrics are cheap numbers over time for alerting and trends (rate, errors, duration). Traces show one request as a tree of timed spans across services, so you see where the time went. Logs are detailed events. The trace id joins them: a metric tells you something is wrong, a trace shows where, and the logs with that trace id say why (step 10). OpenTelemetry is the vendor-neutral standard for producing all three.'),
  card('3. What is a span and what goes in it?', 'A span is one timed operation with a name, start and end, a parent, a kind (server, client, internal), attributes, events and a status. In step 2 one chat request made 6 spans in one trace: embeddings 25 ms, vector search 140 ms, two model calls of 1,350 and 980 ms, and a tool call of 300 ms with a retry event; the root took 2,801 ms. LLM spans use the GenAI semantic conventions, such as gen_ai.request.model and gen_ai.usage.input_tokens.'),
  card('4. How does a trace cross service boundaries?', 'Through context propagation: the caller injects the W3C traceparent header (version, trace id, parent span id, flags) and the callee extracts it and starts its span as a child (step 3). Baggage carries extra key-values such as a customer tier. Without the header the same call made 2 separate traces and the retriever lost the tier. Queues and background jobs need the context put into the message headers too.'),
  card('5. Why structured logs, and how do you link them to traces?', 'Write logs as JSON with fixed fields, and add the current trace_id and span_id to every line (step 4). Then you can count by field instead of writing a regex for each wording, and one search for a trace id returned all 3 lines of the failing request. Use levels sensibly: DEBUG lines were dropped at INFO, which keeps volume and cost down.'),
  card('6. What are RED metrics and how do you get percentiles from Prometheus?', 'Rate, Errors and Duration per endpoint (USE, utilisation, saturation and errors, is the version for resources such as CPU or queues). Duration goes in a histogram and percentiles are estimated with histogram_quantile, which draws a straight line inside a bucket. In step 5 the true /chat p99 was 6.18 s: buckets that fit the data estimated 6.30 s, three coarse buckets said 7.51 s, and p50 came out 0.49 s instead of 0.26 s. Choose buckets around your SLO threshold.'),
  card('7. What are an SLO, an error budget and a burn rate?', 'An SLI is a measured ratio (good requests / all); an SLO is the target, such as 99.5% over 30 days; the error budget is the 0.5% you may fail; burn rate is how fast you are spending it (bad share / allowed share). In step 6 a 5-minute threshold fired 1,541 times in 30 days, while a page on burn rate above 14.4 in both 1 hour and 5 minutes fired once, 13 minutes into the real incident, and a 3-day leak became a ticket rather than a page.'),
  card('8. Head or tail sampling?', 'Head sampling decides at the start from the trace id, so it is cheap and keeps whole traces, but it keeps rare errors only by luck: at 10% it kept 1 of 49 error traces in step 7. Tail sampling waits until the trace is finished, so it can keep every error and slow trace plus a small baseline: 435 traces kept, all 49 errors and all 122 slow ones. It needs a collector that holds spans in memory, such as the OpenTelemetry Collector tail_sampling processor.'),
  card('9. What do you track for an LLM feature?', 'Per call: model, input and output tokens, cost, time to first token, total time, finish reason, feature and a hashed user, as span attributes (step 8). That showed summarise_thread was 11.1% of calls but 91.4% of cost, and one client made 143 calls in a retry loop. p95 time to first token was 0.97 s against 8.58 s for the full answer, so streaming matters. Prompt and answer text are opt-in, because they can hold personal data; quality checks belong to 15 Model Monitoring.'),
  card('10. How do you keep telemetry safe and affordable?', 'Redact personal data before it is written: a logging filter replaced emails, phone numbers, CNICs and card numbers that pass the Luhn check, while a 16-digit order number that failed Luhn was kept (step 9). Keep high-cardinality values such as user ids out of metric labels: 80 series became 400,000 for 5,000 users. Put them in traces and logs, sample, set retention, and drop noisy DEBUG logs.'),
];

const OBS_PRACTICE_CARDS = [
  card('P1. Error budget', 'SLO 99.9% good over 30 days with 2,000,000 requests. How many bad requests may you have, what share did a 600-failure outage use, and how many minutes of full downtime would use it all?'),
  card('P2. Burn rate', 'In the last hour 1.8% of requests failed and the SLO is 99.5%. What is the burn rate, and how many days would the 30-day budget last?'),
  card('P3. Histogram quantile', 'Cumulative buckets: le 0.5 has 800, le 1 has 950, le 2 has 990, +Inf has 1,000. Estimate p90 and p99 the way Prometheus does.'),
  card('P4. Head vs tail sampling', '1,000,000 traces a day, 0.2% errors. Head sampling keeps 5%: how many errors survive? A tail rule keeps all errors plus 1% of the rest: how many traces in total?'),
  card('P5. Cardinality', 'A histogram has labels route (6), status (5), model (3) and 12 buckets; each combination stores the buckets, +Inf, sum and count. How many series, and how many with user_id for 20,000 users?'),
  card('Say it out loud', 'In one minute: “Users say the chatbot got slow this afternoon. Walk me through how you would find out why.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-observability',
  code,
  factsTitle: 'Observability',
  factsFoot: 'Observability means you can ask new questions of a running system. Metrics say something is wrong, traces show where the time went, and logs say why; the trace id links all three. OpenTelemetry produces them in one standard way. SLOs, error budgets and burn-rate alerts decide when to wake someone up, tail sampling keeps the traces that matter, and for LLM features you also track tokens, cost and time to first token, while keeping personal data and high-cardinality labels out.',
  steps: [
  {
    label: 'Why observability',
    title: 'Why observability: the average looked fine, and only linked details showed the cause',
    kind: 'Concept',
    body: [
      'A simulated support chatbot served <strong>10,000</strong> requests. The average latency was <strong>0.31 s</strong> and p95 0.72 s, so a simple dashboard looked healthy. But p99 was <strong>3.61 s</strong>, and on /chat it was 6.18 s with 21 timeouts.',
      '116 requests took over 3 seconds. A chart can say “slow”, but not why. Slicing those slow requests by their details did: <strong>100%</strong> were /chat, 100% were cache misses, and 100% had a <strong>reranker retry</strong>, which happened on only 1.3% of all requests.',
      '<strong>Monitoring</strong> answers questions you planned for, with fixed charts and alerts. <strong>Observability</strong> means your telemetry is rich and linked enough to answer questions you did not plan for. 15 Model Monitoring watches the model’s data and quality; this lesson watches the running system.',
    ],
    example: { title: 'Three signals, one request', steps: [
      'Metrics: how many, how fast, how many failed',
      'Trace: where the time went',
      'Logs: what happened, in detail',
      'Trace id links them together',
    ] },
    note: { title: 'In practice', text: 'Always look at percentiles, not only the average, and record details such as route, cache hit, model and retry on each request. Those details are what let you slice a problem you have never seen before.' },
    plain: [
      { term: 'observability', means: 'Being able to explain new problems from telemetry.', everyday: 'A doctor reading tests, not just a thermometer.', ai: 'Slicing slow requests.' },
      { term: 'telemetry', means: 'Data a system sends about itself.', everyday: 'A car’s dashboard and log book.', ai: 'Metrics, traces, logs.' },
      { term: 'p99', means: 'Time 99% of requests beat.', everyday: 'The slowest 1 in 100 deliveries.', ai: '3.61 s.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Average latency', value: '0.31 s' },
      { label: 'p99 latency', value: '3.61 s', hot: true },
      { label: 'Requests over 3 s', value: '116 (1.2%)' },
      { label: 'Slow ones with a retry', value: '100%' },
    ],
    view: () => row(
      table({ title: '10,000 simulated requests', cols: ['requests', 'average', 'p99', 'errors'],
        rows: [['4,983', '0.44 s', '6.18 s', '21'], ['2,964', '0.30 s', '1.01 s', '0'], ['2,053', '0.01 s', '0.03 s', '0']],
        lead: (i) => ['/chat', '/search', '/health'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_observability.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 7 ? 'hot' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Traces and spans',
    title: 'Traces with the real OpenTelemetry SDK: one chat request as a tree of timed spans',
    kind: 'Step',
    body: [
      'A <strong>trace</strong> is one request’s journey; each <strong>span</strong> is one timed operation inside it, with a name, a parent, a kind (server, client, internal), attributes, events and a status. The code uses the real OpenTelemetry SDK: a TracerProvider, a resource with service.name, and an in-memory exporter in place of a backend.',
      'One chat request made <strong>6 spans</strong> sharing one trace id. The root, POST /chat, took <strong>2,801 ms</strong>: embeddings 25 ms, vector search 140 ms, a model call of <strong>1,350 ms</strong> that asked for a tool, the tool call 300 ms with a <strong>retry event</strong>, and a second model call of 980 ms.',
      'Model spans follow the <strong>GenAI semantic conventions</strong>: names like “chat stand-in-small” and attributes such as gen_ai.request.model, gen_ai.usage.input_tokens (1,840 and 1,925) and gen_ai.response.finish_reasons. 11 Agent Orchestration showed per-step traces for agent runs; this is the same idea, done the standard way.',
    ],
    example: { title: 'Make a span', steps: [
      'Get a tracer from the provider',
      'start_as_current_span(name)',
      'set_attributes, add_event',
      'Export with a span processor',
    ] },
    note: { title: 'In practice', text: 'Use BatchSpanProcessor with an OTLP exporter to send spans to a collector, and auto-instrumentation for FastAPI, httpx, databases and model SDKs. The fixed id generator and simulated clock here only make the output repeat.' },
    plain: [
      { term: 'span', means: 'One timed operation.', everyday: 'One leg of a journey.', ai: 'vector search, 140 ms.' },
      { term: 'trace id', means: 'Id shared by all spans of a request.', everyday: 'A parcel’s tracking number.', ai: '32 hex digits.' },
      { term: 'semantic conventions', means: 'Standard attribute names.', everyday: 'Agreed form fields.', ai: 'gen_ai.usage.input_tokens.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Spans in the trace', value: '6' },
      { label: 'Root span', value: '2,801 ms' },
      { label: 'Biggest child', value: 'model call 1,350 ms', hot: true },
      { label: 'Tool call', value: '300 ms, 1 retry' },
    ],
    view: () => row(
      table({ title: 'one POST /chat trace', cols: ['ms', 'what it records'],
        rows: [['2,801', 'route, method'], ['140', 'database, top_k'], ['1,350', 'model, 1,840 tokens in'], ['300', 'tool name, retry event'], ['980', '212 tokens out, stop']],
        lead: (i) => ['POST /chat', 'vector search', 'chat (1st)', 'execute_tool', 'chat (2nd)'][i], rowTone: (i) => (i === 2 ? 'hot' : i === 0 ? 'keep' : '') }),
      col(codeBox(PY_TRACES, 'python', 'traces.py'), output(OUT_TRACES, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Context propagation',
    title: 'Context propagation: the traceparent header keeps one trace across services',
    kind: 'Step',
    body: [
      'When the gateway calls the retriever service, the trace only stays whole if the <strong>context</strong> travels with the request. The caller <strong>injects</strong> the W3C <strong>traceparent</strong> header and the callee <strong>extracts</strong> it and starts its span as a child.',
      'The header was 00-2163…-795b929e9a9a80fd-03: version, the 32-digit trace id, the parent span id and flags (01 means sampled; 02 says the trace id is random). <strong>Baggage</strong> carried tier=premium to the retriever as well.',
      'With the header, 3 spans formed <strong>1 trace</strong> and the retriever saw the tier. Without it, the same call made <strong>2 traces</strong>, the retriever span had no parent and the tier was unknown. Background jobs and queues need the same headers inside each message.',
    ],
    example: { title: 'Across a boundary', steps: [
      'Caller: propagator.inject(headers)',
      'Send the request or message',
      'Callee: context = extract(headers)',
      'Start the server span in it',
    ] },
    note: { title: 'In practice', text: 'Auto-instrumentation for HTTP clients and servers injects and extracts for you. Check propagation for Celery and other queues, and keep baggage small and free of personal data, because it is sent on every call.' },
    plain: [
      { term: 'context propagation', means: 'Passing trace ids between services.', everyday: 'Handing over the case file.', ai: 'traceparent header.' },
      { term: 'traceparent', means: 'W3C header with trace and parent ids.', everyday: 'The parcel label.', ai: '00-…-…-03.' },
      { term: 'baggage', means: 'Key-values that travel with the trace.', everyday: 'A sticky note on the file.', ai: 'tier=premium.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Header', value: 'traceparent' },
      { label: 'With it', value: '1 trace', hot: true },
      { label: 'Without it', value: '2 traces' },
      { label: 'Baggage', value: 'tier=premium' },
    ],
    view: () => row(
      table({ title: 'the traceparent header', cols: ['value here', 'meaning'],
        rows: [['00', 'format version'], ['2163…3ffd', 'shared by every span'], ['795b929e9a9a80fd', 'the caller’s span'], ['03', 'sampled + random id']],
        lead: (i) => ['version', 'trace id', 'parent id', 'flags'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_PROPAGATE, 'python', 'propagation.py'), output(OUT_PROPAGATE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Structured logs',
    title: 'Structured logs: JSON lines that carry the trace id, so one search finds a whole request',
    kind: 'Step',
    body: [
      'A <strong>structured log</strong> is a JSON object with fixed fields, not a sentence. A small logging formatter adds the current <strong>trace_id</strong> and <strong>span_id</strong> to every line, so logs and traces join on the same key.',
      '30 requests wrote <strong>61 lines</strong>; DEBUG lines were dropped at INFO level. One request failed. Searching for its trace id returned <strong>all 3</strong> of its lines: request received, the ERROR “orders API failed” with attempts 3 from the tool span, and request done with status 500.',
      'Fields can be counted directly: one status 500 on /chat. The same fact as free text needed a regex, and the regex found <strong>nothing</strong> because the sentence said “three”, not 3.',
    ],
    example: { title: 'A good log line', steps: [
      'Level and short message',
      'Fields: route, status, ids',
      'trace_id and span_id',
      'No personal data in plain text',
    ] },
    note: { title: 'In practice', text: 'OpenTelemetry’s logging instrumentation can add trace ids for you and send logs with OTLP. Pick levels on purpose: ERROR needs action, WARNING is unusual, INFO is one line per important event, DEBUG stays off in production.' },
    plain: [
      { term: 'structured log', means: 'A log line as fields.', everyday: 'A form, not a diary.', ai: 'JSON per line.' },
      { term: 'log level', means: 'How important a line is.', everyday: 'Urgent, normal, chatter.', ai: 'DEBUG dropped.' },
      { term: 'correlation', means: 'Joining signals on an id.', everyday: 'Matching receipts to orders.', ai: 'trace_id in logs.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Lines from 30 requests', value: '61' },
      { label: 'Lines for the failed trace', value: '3', hot: true },
      { label: 'Errors by field', value: '1 with status 500' },
      { label: 'Regex on free text', value: 'found nothing' },
    ],
    view: () => row(
      table({ title: 'lines with the failing trace id', cols: ['message', 'from span'],
        rows: [['request received', 'POST /chat'], ['orders API failed, attempts 3', 'execute_tool'], ['request done, status 500', 'POST /chat']],
        lead: (i) => ['INFO', 'ERROR', 'INFO'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_LOGS, 'python', 'json_logs.py'), output(OUT_LOGS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'RED metrics',
    title: 'RED metrics with prometheus_client: rate, errors, duration, and buckets that decide your p99',
    kind: 'Step',
    body: [
      '<strong>Metrics</strong> are numbers over time, cheap to store and fast to alert on. For each endpoint track <strong>RED</strong>: request Rate, Error rate and Duration. For resources such as CPU or a queue, track <strong>USE</strong>: utilisation, saturation and errors.',
      'The code records the 10,000 requests from part 1 in a Counter and a Histogram. For /chat: <strong>8.30</strong> requests a second, <strong>0.42%</strong> errors. Prometheus stores a histogram as cumulative <strong>buckets</strong> (le="1.0" held 4,803 of 4,983), so a percentile has to be estimated.',
      'histogram_quantile draws a straight line inside the bucket where the rank falls. With buckets that fit the data, p99 came out <strong>6.30 s</strong> against a true 6.18 s. With three coarse buckets it said <strong>7.51 s</strong>, and p50 said 0.49 s instead of 0.26 s.',
    ],
    example: { title: 'Metric types', steps: [
      'Counter: only goes up',
      'Gauge: goes up and down',
      'Histogram: buckets of values',
      'Labels: a few known values',
    ] },
    note: { title: 'In practice', text: 'Put bucket edges near your SLO threshold and where most requests fall. In PromQL, rate() turns counters into per-second rates and histogram_quantile(0.99, ...) gives the estimate this code copies.' },
    plain: [
      { term: 'RED', means: 'Rate, errors, duration.', everyday: 'Customers, complaints, waiting time.', ai: '8.30/s, 0.42%, p99.' },
      { term: 'histogram', means: 'Counts per value range.', everyday: 'A height chart in bands.', ai: 'le="1.0" 4,803.' },
      { term: 'histogram_quantile', means: 'Percentile estimated from buckets.', everyday: 'Guessing within a band.', ai: '6.30 vs 6.18 s.' },
    ],
    lines: part(5),
    facts: [
      { label: '/chat rate', value: '8.30 req/s' },
      { label: '/chat errors', value: '0.42%' },
      { label: 'p99 true vs fine buckets', value: '6.18 vs 6.30 s', hot: true },
      { label: 'p99 coarse buckets', value: '7.51 s' },
    ],
    view: () => row(
      table({ title: '/chat percentiles', cols: ['true', 'fine buckets', 'coarse buckets'],
        rows: [['0.26 s', '0.26 s', '0.49 s'], ['0.84 s', '0.95 s', '0.98 s'], ['6.18 s', '6.30 s', '7.51 s']],
        lead: (i) => ['p50', 'p95', 'p99'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_METRICS, 'python', 'red_metrics.py'), output(OUT_METRICS, { title: 'Output', tone: (i) => (i === 7 ? 'hot' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'SLOs and burn rate',
    title: 'SLOs, error budgets and burn-rate alerts: page on what users feel, not on every blip',
    kind: 'Step',
    body: [
      'An <strong>SLI</strong> is a measured ratio, here requests that succeed in under 3 seconds. The <strong>SLO</strong> is the target: 99.5% over 30 days. The <strong>error budget</strong> is what is left: 0.5% of 864,208 requests, so <strong>4,321</strong> bad requests.',
      'Over 30 simulated days, a 40-minute incident used <strong>5.3%</strong> of the budget and a quiet 3-day leak used <strong>24.5%</strong>; 66.3% was used in total. <strong>Burn rate</strong> is how fast you spend it: the bad share divided by the allowed 0.5%.',
      'A naive “over 0.5% in 5 minutes” alert fired <strong>1,541</strong> times. A page when the burn rate passed 14.4 over both 1 hour and 5 minutes fired <strong>once</strong>, at 10:13, 13 minutes into the incident. The 3-day leak became a <strong>ticket</strong> (burn rate above 1 over 3 days and 6 hours), not a page at night.',
    ],
    example: { title: 'Alert on the budget', steps: [
      'Pick an SLI users feel',
      'Set an SLO and a window',
      'Fast burn: page someone',
      'Slow burn: open a ticket',
    ] },
    note: { title: 'In practice', text: 'The 14.4 and 6 thresholds come from the Google SRE Workbook: 14.4 for an hour spends 2% of a 30-day budget, 6 for six hours spends 5%. The short window makes the alert stop soon after the problem is fixed. When the budget is gone, slow down risky releases.' },
    plain: [
      { term: 'SLO', means: 'A target for good service.', everyday: '99.5% of buses on time.', ai: '99.5% under 3 s.' },
      { term: 'error budget', means: 'Failures the SLO allows.', everyday: 'Allowed late buses.', ai: '4,321 requests.' },
      { term: 'burn rate', means: 'Speed of using the budget.', everyday: 'Spending a month’s pay in a week.', ai: 'Above 14.4 pages.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Error budget', value: '4,321 requests' },
      { label: 'Naive alerts in 30 days', value: '1,541' },
      { label: 'Fast-burn pages', value: '1, after 13 min', hot: true },
      { label: '3-day leak', value: '24.5% of budget, a ticket' },
    ],
    view: () => row(
      table({ title: 'alerts over 30 simulated days', cols: ['fired', 'first one'],
        rows: [['1,541', 'day 1 01:58'], ['1', 'day 10 10:13'], ['1', 'day 10 10:36'], ['2', 'day 21 21:14']],
        lead: (i) => ['5-min threshold', 'fast burn page', 'slow burn page', '3-day ticket'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SLO, 'python', 'slo_burn_rate.py'), output(OUT_SLO, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Sampling',
    title: 'Sampling: head sampling keeps rare errors by luck, tail sampling keeps them on purpose',
    kind: 'Step',
    body: [
      'Storing every span gets expensive, so traces are <strong>sampled</strong>. <strong>Head sampling</strong> decides at the start of a trace, from the trace id alone. The SDK’s ParentBased(TraceIdRatioBased(0.10)) kept <strong>496</strong> of 5,000 traces, each one complete, because children follow the parent’s decision.',
      'But it kept only <strong>1 of 49</strong> error traces. It cannot know at the start that a trace will fail, so it keeps errors at the same 10% rate, and here luck gave fewer.',
      '<strong>Tail sampling</strong> waits until the trace is finished and then applies a rule: keep every error, every trace over 3 seconds, and 5% of the rest. It kept <strong>435</strong> traces, fewer than head sampling, with <strong>all 49</strong> errors and all 122 slow ones.',
    ],
    example: { title: 'A tail-sampling rule', steps: [
      'Keep every error trace',
      'Keep every slow trace',
      'Keep a small random baseline',
      'Drop the rest',
    ] },
    note: { title: 'In practice', text: 'Tail sampling runs in the OpenTelemetry Collector (tail_sampling processor), which must hold all spans of a trace in memory until it decides, so route a trace’s spans to the same collector. Metrics are not sampled, so rates and percentiles stay exact.' },
    plain: [
      { term: 'head sampling', means: 'Decide at the start.', everyday: 'Inspecting every 10th parcel.', ai: '1 of 49 errors kept.' },
      { term: 'tail sampling', means: 'Decide when finished.', everyday: 'Keeping every damaged parcel.', ai: '49 of 49 kept.' },
      { term: 'ParentBased', means: 'Children follow the parent.', everyday: 'The whole family travels together.', ai: 'Complete traces.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Traces', value: '5,000' },
      { label: 'Head 10% kept', value: '496 traces' },
      { label: 'Errors kept, head', value: '1 of 49' },
      { label: 'Errors kept, tail', value: '49 of 49', hot: true },
    ],
    view: () => row(
      table({ title: '5,000 traces, 49 errors, 122 slow', cols: ['traces kept', 'errors kept', 'slow kept'],
        rows: [['496', '1 of 49', 'about 10%'], ['435', '49 of 49', '122 of 122']],
        lead: (i) => ['head 10%', 'tail rule'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_SAMPLING, 'python', 'sampling.py'), output(OUT_SAMPLING, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'LLM tokens and cost',
    title: 'LLM observability: tokens, cost per feature and per user, and time to first token',
    kind: 'Step',
    body: [
      'For every model call, record the model, input and output tokens, the feature that made the call, a hashed user id and the <strong>time to first token</strong> as span attributes. Then cost questions become simple sums. Prices here are made up.',
      '3,000 calls cost <strong>3,973 rupees</strong>. summarise_thread was <strong>11.1%</strong> of calls but <strong>91.4%</strong> of cost, about 10.87 rupees a call, because it sends the whole thread to the larger model. Counting calls per user found u0417 with <strong>143 calls</strong>, all draft_reply: a client stuck in a retry loop.',
      'p95 time to first token was <strong>0.97 s</strong> against <strong>8.58 s</strong> for the full answer, which is why streaming matters. Prompt and answer text are not captured by default, because they can hold personal data; answer quality checks belong to 15 Model Monitoring.',
    ],
    example: { title: 'Per model call', steps: [
      'Model and finish reason',
      'Input and output tokens',
      'Feature and hashed user',
      'Time to first token, total time',
    ] },
    note: { title: 'In practice', text: 'Tools such as Langfuse, LangSmith, Phoenix and OpenLLMetry read these same GenAI attributes. Set budgets and alerts per feature, cap retries, and check cost per successful task, not only per call.' },
    plain: [
      { term: 'cost attribution', means: 'Splitting spend by feature or user.', everyday: 'An itemised phone bill.', ai: '91.4% from summaries.' },
      { term: 'time to first token', means: 'Wait before text starts.', everyday: 'Time until the waiter speaks.', ai: 'p95 0.97 s.' },
      { term: 'retry loop', means: 'A client repeating failed calls.', everyday: 'Redialling a busy line.', ai: 'u0417, 143 calls.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Total cost', value: '3,973 rupees' },
      { label: 'Summaries: calls vs cost', value: '11.1% vs 91.4%', hot: true },
      { label: 'Retry-loop client', value: '143 calls' },
      { label: 'p95 first token vs full', value: '0.97 vs 8.58 s' },
    ],
    view: () => row(
      table({ title: '3,000 calls by feature', cols: ['share of calls', 'share of cost', 'rupees a call'],
        rows: [['67.2%', '6.5%', '0.128'], ['11.1%', '91.4%', '10.874'], ['21.6%', '2.1%', '0.127']],
        lead: (i) => ['answer_question', 'summarise_thread', 'draft_reply'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_LLM, 'python', 'llm_cost.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Privacy and cardinality',
    title: 'Telemetry hygiene: redact personal data before it is written, and keep user ids out of metric labels',
    kind: 'Step',
    body: [
      'Logs and traces are copied to many systems and kept for weeks, so personal data must be removed <strong>before</strong> it is written. A logging filter replaced emails, Pakistani mobile numbers, CNICs and card numbers: 5 items across the sample lines.',
      'Card numbers are checked with the <strong>Luhn</strong> test, so a 16-digit <strong>order number</strong> that failed it was kept, not hidden by mistake. Do the same for span attributes: redact before set_attribute, and keep prompt text off unless you need it.',
      'Every distinct set of label values is a separate time series. With labels route and status there were <strong>80</strong> series; adding user_id for 5,000 users made <strong>400,000</strong>, and a million users would need about 80 million. High-cardinality values go in traces and logs, not metric labels.',
    ],
    example: { title: 'Telemetry rules', steps: [
      'Redact before writing',
      'Hash ids you must keep',
      'Labels: a few known values',
      'Set retention and sampling',
    ] },
    note: { title: 'In practice', text: 'Collectors can also redact and drop attributes centrally, which catches what services miss. Watch the active series count in Prometheus: a sudden jump usually means someone added an id or a URL with ids as a label.' },
    plain: [
      { term: 'PII', means: 'Data that identifies a person.', everyday: 'Name, phone, ID card.', ai: 'Email, CNIC, card.' },
      { term: 'Luhn check', means: 'A checksum real cards pass.', everyday: 'A check digit.', ai: 'Order number kept.' },
      { term: 'cardinality', means: 'Number of distinct label sets.', everyday: 'A drawer per customer.', ai: '80 vs 400,000.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Items redacted', value: '5' },
      { label: 'Order number', value: 'kept (fails Luhn)' },
      { label: 'Series without user_id', value: '80' },
      { label: 'Series with user_id', value: '400,000', hot: true },
    ],
    view: () => row(
      table({ title: 'what was redacted', cols: ['found', 'replaced with'],
        rows: [['1', '[EMAIL]'], ['2', '[PHONE]'], ['1', '[CNIC]'], ['1', '[CARD]'], ['0', 'order number kept']],
        lead: (i) => ['email', 'phone', 'CNIC', 'card', '16 digits, not Luhn'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_HYGIENE, 'python', 'telemetry_hygiene.py'), output(OUT_HYGIENE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Alert to root cause',
    title: 'From alert to root cause: page, metrics, traces and logs, joined by the trace id',
    kind: 'Step',
    body: [
      'A simulated incident walked the full path. <strong>1. Page:</strong> after deploy 2026.12.18-2, 38.8% of /chat requests took over 3 seconds, a burn rate of <strong>78x</strong>. <strong>2. Metrics:</strong> p95 went from 2.5 s on the old version to 6.8 s on the new one, so it started with the deploy (service.version is a resource attribute on every span).',
      '<strong>3. Traces:</strong> p95 per span name showed vector search jump from <strong>0.33 s to 5.66 s</strong> while the model call stayed about the same (2.33 s to 2.12 s). <strong>4.</strong> The slowest trace took 8.9 s, 6.0 s of it in vector search, with app.index_state=rebuilding.',
      '<strong>5. Logs</strong> for that trace id said “index rebuild in progress, using exact search”. <strong>6.</strong> 100% of slow searches ran during the rebuild: the deploy had moved the nightly re-index into the day. The fix is to move it back, then check the burn rate falls.',
    ],
    example: { title: 'The debugging path', steps: [
      'Alert: which SLO is burning?',
      'Metrics: when, which route, which version?',
      'Traces: which span got slow?',
      'Logs: what did that span say?',
    ] },
    note: { title: 'Interview tip', text: 'Cover monitoring vs observability, metrics, traces and logs linked by the trace id, spans and GenAI attributes, traceparent propagation, JSON logs, RED and histogram quantiles, SLOs with error budgets and burn-rate alerts, head vs tail sampling, LLM cost and time to first token, PII redaction, cardinality, and a calm alert-to-cause walkthrough.' },
    plain: [
      { term: 'root cause', means: 'The change that started it.', everyday: 'The leak, not the wet floor.', ai: 'Daytime re-index.' },
      { term: 'resource attribute', means: 'Fact about the service on every span.', everyday: 'A van’s number on every delivery.', ai: 'service.version.' },
      { term: 'exemplar', means: 'A sample trace linked to a metric.', everyday: 'One real example of a trend.', ai: 'The 8.9 s trace.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Burn rate', value: '78x' },
      { label: '/chat p95', value: '2.5 s -> 6.8 s' },
      { label: 'vector search p95', value: '0.33 s -> 5.66 s', hot: true },
      { label: 'Slow searches during rebuild', value: '100%' },
    ],
    view: () => row(
      col(
        table({ title: 'the walk from page to cause', cols: ['what it showed'],
          rows: [['78x burn on /chat'], ['started with 2026.12.18-2'], ['vector search 0.33 -> 5.66 s'], ['index rebuilding, exact search']],
          lead: (i) => ['alert', 'metrics', 'traces', 'logs'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
        callout('Metrics tell you something is wrong, traces show where, logs say why. Link them with the trace id, alert on burning error budget, sample with a tail rule, track tokens and cost for LLM calls, and keep personal data and ids out of the wrong places.', 'hot'),
      ),
      col(codeBox(PY_DEBUG, 'python', 'alert_to_cause.py'), output(OUT_DEBUG, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 7 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Observability',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 6, 7 and 8 come up most: the three pillars and how the trace id links them, RED metrics and percentiles, SLOs with error budgets and burn-rate alerts, and head vs tail sampling. Expect a follow-up asking you to debug a slow endpoint out loud.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe observability you set up: OpenTelemetry auto-instrumentation sending traces, metrics and logs through a collector, GenAI attributes and cost per feature on model calls, JSON logs with trace ids, SLOs with multi-window burn-rate alerts, tail sampling that keeps errors and slow traces, redaction of personal data, and a dashboard per service with links from charts to example traces.' },
    view: () => row(col(...OBS_QA.slice(0, 5)), col(...OBS_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is an error budget; 2 is burn rate; 3 is a histogram quantile; 4 is head vs tail sampling; 5 is cardinality.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Instrument a small FastAPI app of yours with OpenTelemetry: add a span with GenAI attributes around each model call, JSON logs with trace ids, a Prometheus histogram for request time, an SLO with a burn-rate rule, and redaction for emails and phone numbers. Then break something on purpose and find it from the alert down to the log line.' },
    lines: part(11),
    view: () => row(
      col(...OBS_PRACTICE_CARDS),
      col(
        codeBox(OBS_PY_PRACTICE, 'python', 'practice.py'),
        output(OBS_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
