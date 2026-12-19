// 16 · Kubernetes for AI services: the reconcile loop and etcd, Pods,
// Deployments, Services, ConfigMaps and Secrets, scheduling with requests,
// taints and GPUs, limits and QoS, probes for slow-loading models, rolling
// updates, Service load balancing, the HPA formula and queue-based scaling,
// Jobs for batch work, and a production checklist with debugging steps.
// There is no cluster on the machine that made this lesson. Part 1 uses a real
// etcd 3.4 and real processes driven by a small controller of our own; parts 4
// and 7 use real runc CPU limits and real HTTP pods behind our own stand-in for
// kube-proxy; the scheduler, kubelet probes, rollout and HPA in parts 3, 5, 6
// and 8 are simulations written from the rules in the Kubernetes docs.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_LOOP = String.raw`# 1. Kubernetes in one idea: you store the desired state, controllers keep making reality match it (real etcd + real processes)
import json, os, shutil, subprocess, sys, time, urllib.request
EP = 'http://127.0.0.1:23790'
shutil.rmtree('/tmp/k8s-etcd', ignore_errors=True)
etcd = subprocess.Popen(['etcd', '--data-dir', '/tmp/k8s-etcd', '--listen-client-urls', EP, '--advertise-client-urls', EP,
                         '--listen-peer-urls', 'http://127.0.0.1:23800'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def ectl(*a): return subprocess.run(['etcdctl', '--endpoints', EP] + list(a), capture_output=True, text=True).stdout
for _ in range(50):
    if 'is healthy' in subprocess.run(['etcdctl', '--endpoints', EP, 'endpoint', 'health'], capture_output=True, text=True).stderr + ectl('endpoint', 'health'): break
    time.sleep(0.2)
def apply(name, spec): ectl('put', '/registry/deployments/default/' + name, json.dumps(spec))   # what kubectl apply ends up doing

pods, next_id = {}, [0]                                                  # pod name -> (process, port)
def reconcile(name):                                                     # one pass of a deployment controller
    want = json.loads(ectl('get', '--print-value-only', '/registry/deployments/default/' + name))['replicas']
    for p, (proc, port) in list(pods.items()):
        if proc.poll() is not None:                                      # the process died: forget it
            del pods[p]; ectl('del', '/registry/pods/default/' + p)
    actions = []
    while len(pods) < want:
        next_id[0] += 1; p, port = '%s-%d' % (name, next_id[0]), 9100 + next_id[0]
        proc = subprocess.Popen([sys.executable, '-m', 'http.server', str(port), '--bind', '127.0.0.1'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pods[p] = (proc, port); ectl('put', '/registry/pods/default/' + p, json.dumps({'port': port})); actions.append('+' + p)
    while len(pods) > want:
        p = sorted(pods)[-1]; pods.pop(p)[0].terminate(); ectl('del', '/registry/pods/default/' + p); actions.append('-' + p)
    return want, actions
def serving():
    time.sleep(0.6); ok = 0
    for proc, port in pods.values():
        try: ok += urllib.request.urlopen('http://127.0.0.1:%d/' % port, timeout=1).status == 200
        except OSError: pass
    return ok

apply('model-api', {'replicas': 3, 'image': 'model-api:1.4.0'})
want, acts = reconcile('model-api'); print('apply replicas=3      -> controller: %s | answering HTTP: %d' % (' '.join(acts), serving()))
victim = sorted(pods)[0]; pods[victim][0].kill(); time.sleep(0.2)
print('%s crashed   -> answering HTTP: %d of %d wanted' % (victim, serving(), want))
want, acts = reconcile('model-api'); print('next reconcile        -> controller: %s | answering HTTP: %d' % (' '.join(acts), serving()))
apply('model-api', {'replicas': 5, 'image': 'model-api:1.4.0'})
want, acts = reconcile('model-api'); print('apply replicas=5      -> controller: %s | answering HTTP: %d' % (' '.join(acts), serving()))
apply('model-api', {'replicas': 2, 'image': 'model-api:1.4.0'})
want, acts = reconcile('model-api'); print('apply replicas=2      -> controller: %s | answering HTTP: %d' % (' '.join(acts), serving()))
keys = ectl('get', '--prefix', '--keys-only', '/registry/').split()
print('etcd now holds %d keys: %s' % (len(keys), ', '.join(k.replace('/registry/', '') for k in keys)))`;
const OUT_LOOP = String.raw`apply replicas=3      -> controller: +model-api-1 +model-api-2 +model-api-3 | answering HTTP: 3
model-api-1 crashed   -> answering HTTP: 2 of 3 wanted
next reconcile        -> controller: +model-api-4 | answering HTTP: 3
apply replicas=5      -> controller: +model-api-5 +model-api-6 | answering HTTP: 5
apply replicas=2      -> controller: -model-api-6 -model-api-5 -model-api-4 | answering HTTP: 2
etcd now holds 3 keys: deployments/default/model-api, pods/default/model-api-2, pods/default/model-api-3`;
const PY_OBJECTS = String.raw`# 2. The main objects as YAML: Deployment, Service, ConfigMap, Secret; and the label mistakes that silently break them
import base64, yaml
MANIFESTS = '''
apiVersion: apps/v1
kind: Deployment
metadata: {name: model-api, labels: {app: model-api}}
spec:
  replicas: 3
  selector: {matchLabels: {app: model-api}}
  template:
    metadata: {labels: {app: model-api, tier: inference}}
    spec:
      containers:
      - name: api
        image: registry.example.com/model-api:1.4.0
        ports: [{containerPort: 8000}]
        envFrom: [{configMapRef: {name: model-config}}, {secretRef: {name: model-keys}}]
---
apiVersion: v1
kind: Service
metadata: {name: model-api}
spec:
  selector: {app: model-api, tier: api}
  ports: [{port: 80, targetPort: 8080}]
---
apiVersion: v1
kind: ConfigMap
metadata: {name: model-config}
data: {MODEL_NAME: stand-in-small, MAX_BATCH: "8"}
---
apiVersion: v1
kind: Secret
metadata: {name: model-keys}
data: {HF_TOKEN: aGZfZGVtb190b2tlbl9ub3RfcmVhbA==}
'''
docs = {d['kind']: d for d in yaml.safe_load_all(MANIFESTS)}
dep, svc = docs['Deployment'], docs['Service']
pod_labels = dep['spec']['template']['metadata']['labels']
print('objects:', ', '.join('%s/%s' % (k, d['metadata']['name']) for k, d in docs.items()))
def check(dep, svc):
    probs, c = [], dep['spec']['template']['spec']['containers'][0]
    if not dep['spec']['selector']['matchLabels'].items() <= pod_labels.items(): probs.append('Deployment selector does not match its pod labels')
    if not svc['spec']['selector'].items() <= dep['spec']['template']['metadata']['labels'].items():
        probs.append('Service selector %s matches no pods -> 0 endpoints, every request fails' % svc['spec']['selector'])
    if svc['spec']['ports'][0]['targetPort'] not in [p['containerPort'] for p in c['ports']]:
        probs.append('Service targetPort %s, container listens on %s' % (svc['spec']['ports'][0]['targetPort'], c['ports'][0]['containerPort']))
    if 'resources' not in c: probs.append('no resource requests or limits (part 4)')
    if 'readinessProbe' not in c: probs.append('no readiness probe (part 6)')
    return probs
for p in check(dep, svc): print('  problem:', p)
svc['spec']['selector'] = {'app': 'model-api'}; svc['spec']['ports'][0]['targetPort'] = 8000
print('after fixing the Service: %d label/port problems left' % sum('Service' in p for p in check(dep, svc)))
print('Secret data is base64, not encryption: HF_TOKEN = %s' % base64.b64decode(docs['Secret']['data']['HF_TOKEN']).decode())`;
const OUT_OBJECTS = String.raw`objects: Deployment/model-api, Service/model-api, ConfigMap/model-config, Secret/model-keys
  problem: Service selector {'app': 'model-api', 'tier': 'api'} matches no pods -> 0 endpoints, every request fails
  problem: Service targetPort 8080, container listens on 8000
  problem: no resource requests or limits (part 4)
  problem: no readiness probe (part 6)
after fixing the Service: 0 label/port problems left
Secret data is base64, not encryption: HF_TOKEN = hf_demo_token_not_real`;
const PY_SCHED = String.raw`# 3. Scheduling: the scheduler places pods by their requests, node capacity, taints and selectors (its filter + score steps)
def cpu(v): return float(v[:-1]) / 1000 if str(v).endswith('m') else float(v)
def mem(v): return float(v[:-2]) * {'Mi': 1 / 1024, 'Gi': 1}[v[-2:]]
nodes = {'cpu-a': dict(cpu=3.8, mem=14.5, gpu=0, labels={}, taints=[]), 'cpu-b': dict(cpu=3.8, mem=14.5, gpu=0, labels={}, taints=[]),
         'cpu-c': dict(cpu=3.8, mem=14.5, gpu=0, labels={}, taints=[]),
         'gpu-a': dict(cpu=7.6, mem=58, gpu=1, labels={'accelerator': 'l4'}, taints=['nvidia.com/gpu=present:NoSchedule'])}
used = {n: dict(cpu=0, mem=0, gpu=0) for n in nodes}
workload = [('api-%d' % i, '500m', '1Gi', 0, {}, []) for i in range(3)] + [('worker-%d' % i, '1', '2Gi', 0, {}, []) for i in range(2)] + [
        ('llm-server', '4', '24Gi', 1, {'accelerator': 'l4'}, ['nvidia.com/gpu=present:NoSchedule']),
        ('finetune-job', '2', '8Gi', 1, {}, []),                        # asks for a GPU but has no toleration
        ('reindex', '6', '4Gi', 0, {}, [])]                              # needs more CPU than any CPU node has
for name, c, m, g, sel, tol in workload:
    reasons, fit = {}, []
    for n, nd in nodes.items():                                          # filter: can it run here at all?
        free = {k: nd[k] - used[n][k] for k in ('cpu', 'mem', 'gpu')}
        why = [r for r, bad in [('untolerated taint', any(t not in tol for t in nd['taints'])), ('node selector', any(nd['labels'].get(k) != v for k, v in sel.items())),
               ('insufficient cpu', cpu(c) > free['cpu']), ('insufficient memory', mem(m) > free['mem']), ('insufficient nvidia.com/gpu', g > free['gpu'])] if bad]
        if why: reasons[n] = why
        else: fit.append(n)
    if not fit:
        counts = {}
        for why in reasons.values():
            for r in why: counts[r] = counts.get(r, 0) + 1
        print('%-12s Pending: 0/4 nodes are available: %s' % (name, ', '.join('%d %s' % (k, r) for r, k in sorted(counts.items())))); continue
    def score(n):                                                        # score: prefer the least allocated node (spreads load)
        return ((nodes[n]['cpu'] - used[n]['cpu'] - cpu(c)) / nodes[n]['cpu'] + (nodes[n]['mem'] - used[n]['mem'] - mem(m)) / nodes[n]['mem']) / 2
    best = max(fit, key=score)
    used[best]['cpu'] += cpu(c); used[best]['mem'] += mem(m); used[best]['gpu'] += g
    print('%-12s -> %-6s (fits on %d of 4 nodes)' % (name, best, len(fit)))
for n in nodes:
    print('  %-6s requested cpu %.1f of %.1f, memory %4.1f of %4.1f Gi, gpu %d of %d' % (n, used[n]['cpu'], nodes[n]['cpu'], used[n]['mem'], nodes[n]['mem'], used[n]['gpu'], nodes[n]['gpu']))`;
const OUT_SCHED = String.raw`api-0        -> cpu-a  (fits on 3 of 4 nodes)
api-1        -> cpu-b  (fits on 3 of 4 nodes)
api-2        -> cpu-c  (fits on 3 of 4 nodes)
worker-0     -> cpu-a  (fits on 3 of 4 nodes)
worker-1     -> cpu-b  (fits on 3 of 4 nodes)
llm-server   -> gpu-a  (fits on 1 of 4 nodes)
finetune-job Pending: 0/4 nodes are available: 4 insufficient nvidia.com/gpu, 1 untolerated taint
reindex      Pending: 0/4 nodes are available: 4 insufficient cpu, 1 untolerated taint
  cpu-a  requested cpu 1.5 of 3.8, memory  3.0 of 14.5 Gi, gpu 0 of 0
  cpu-b  requested cpu 1.5 of 3.8, memory  3.0 of 14.5 Gi, gpu 0 of 0
  cpu-c  requested cpu 0.5 of 3.8, memory  1.0 of 14.5 Gi, gpu 0 of 0
  gpu-a  requested cpu 4.0 of 7.6, memory 24.0 of 58.0 Gi, gpu 1 of 1`;
const PY_QOS = String.raw`# 4. Requests, limits and QoS: CPU over the limit is slowed down (measured with runc), memory over the limit is killed
def qos(containers):                                                     # the rules the kubelet uses
    if all(c.get('req') and c.get('lim') and c['req'] == c['lim'] for c in containers): return 'Guaranteed'
    if any(c.get('req') or c.get('lim') for c in containers): return 'Burstable'
    return 'BestEffort'
node_pods = {'llm-server': ([{'req': ('4', '24Gi'), 'lim': ('4', '24Gi')}], 23.1), 'api-0': ([{'req': ('500m', '1Gi'), 'lim': ('1', '2Gi')}], 1.8),
             'api-1': ([{'req': ('500m', '1Gi'), 'lim': ('1', '2Gi')}], 0.9), 'debug-shell': ([{}], 3.5)}
for p, (cs, use) in node_pods.items():
    req = mem(cs[0]['req'][1]) if cs[0].get('req') else 0
    print('%-11s QoS %-10s requests %4.1f Gi, using %4.1f Gi' % (p, qos(cs), req, use))
rank = {'BestEffort': 0, 'Burstable': 1, 'Guaranteed': 2}                # node short of memory: who is evicted first
order = sorted(node_pods, key=lambda p: (rank[qos(node_pods[p][0])], -(node_pods[p][1] - (mem(node_pods[p][0][0]['req'][1]) if node_pods[p][0][0].get('req') else 0))))
print('eviction order under memory pressure:', ' -> '.join(order))

RT = '/tmp/rt'
def cpu_box(quota):                                                      # a busybox container doing pure CPU work
    b = os.path.join(RT, 'cpu'); shutil.rmtree(b, ignore_errors=True); os.makedirs(b + '/rootfs/bin')
    shutil.copy('/bin/busybox', b + '/rootfs/bin/busybox'); os.symlink('busybox', b + '/rootfs/bin/sh')
    for d in ('proc', 'dev', 'tmp'): os.makedirs(b + '/rootfs/' + d)
    subprocess.run(['runc', 'spec'], cwd=b, check=True)
    c = json.load(open(b + '/config.json')); c['process'].update(terminal=False, args=['sh', '-c', 'i=0; while [ $i -lt 300000 ]; do i=$((i+1)); done'])
    if quota: c['linux']['resources']['cpu'] = {'quota': int(quota * 100000), 'period': 100000}   # what a CPU limit becomes
    json.dump(c, open(b + '/config.json', 'w'))
    subprocess.run(['runc', 'delete', '-f', 'cpu'], capture_output=True)
    t = time.perf_counter(); subprocess.run(['runc', 'run', 'cpu'], cwd=b, capture_output=True); return (time.perf_counter() - t) * 1000
base_ms = cpu_box(None)
for q in (None, 0.5, 0.25):
    ms = base_ms if q is None else cpu_box(q)
    print('CPU limit %-5s same work took %5.0f ms (%.1fx)' % (q or 'none', ms, ms / base_ms))`;
const OUT_QOS = String.raw`llm-server  QoS Guaranteed requests 24.0 Gi, using 23.1 Gi
api-0       QoS Burstable  requests  1.0 Gi, using  1.8 Gi
api-1       QoS Burstable  requests  1.0 Gi, using  0.9 Gi
debug-shell QoS BestEffort requests  0.0 Gi, using  3.5 Gi
eviction order under memory pressure: debug-shell -> api-0 -> api-1 -> llm-server
CPU limit none  same work took   384 ms (1.0x)
CPU limit 0.5   same work took   677 ms (1.8x)
CPU limit 0.25  same work took  1431 ms (3.7x)`;
const PY_PROBES = String.raw`# 5. Probes: a model server that needs 75 s to load, killed forever by a liveness probe, saved by a startup probe (simulated kubelet)
LOAD_S = 75                                                              # time to load the weights before /health answers
def kubelet(startup=None, liveness=(10, 10, 3), minutes=12):             # probes as (initialDelaySeconds, periodSeconds, failureThreshold)
    t, restarts, backoff, events, first_ready = 0, 0, 10, [], None
    while t < minutes * 60:
        d, p, f = startup or liveness                                   # liveness waits until a startup probe has passed
        probes = [t + d + k * p for k in range(f)]                       # probe times; the container restarts after f failures
        passed = [x for x in probes if x - t >= LOAD_S]
        ok = bool(passed); t = passed[0] if ok else probes[-1]
        if ok:
            first_ready = first_ready or t
            events.append('ready at %ds' % t); break
        restarts += 1; events.append('killed at %ds' % t)
        t += backoff; backoff = min(backoff * 2, 300)                    # CrashLoopBackOff: 10, 20, 40, ... capped at 300 s
    return restarts, first_ready, events
for name, kw in [('liveness only (10 s delay, 3 x 10 s)', {}), ('startup probe 30 x 10 s, then liveness', {'startup': (10, 10, 30)})]:
    r, ready, ev = kubelet(**kw)
    print('%-40s restarts in 12 min: %d, first ready: %s' % (name, r, ('%d s' % ready) if ready else 'never'))
    print('    ' + ', '.join(ev[:6]) + (' ...' if len(ev) > 6 else ''))
print('readiness probe: fails while loading or overloaded -> pod removed from Service endpoints, not restarted')
print('liveness probe:  fails when the process is stuck -> container restarted; keep it cheap and never check other services')`;
const OUT_PROBES = String.raw`liveness only (10 s delay, 3 x 10 s)     restarts in 12 min: 6, first ready: never
    killed at 30s, killed at 70s, killed at 120s, killed at 190s, killed at 300s, killed at 490s
startup probe 30 x 10 s, then liveness   restarts in 12 min: 0, first ready: 80 s
    ready at 80s
readiness probe: fails while loading or overloaded -> pod removed from Service endpoints, not restarted
liveness probe:  fails when the process is stuck -> container restarted; keep it cheap and never check other services`;
const PY_ROLL = String.raw`# 6. Rolling updates: maxSurge and maxUnavailable decide how a new version replaces the old one (a simulated deployment controller)
import math
def rollout(replicas=4, surge='25%', unavail='25%', new_works=True, ready_after=30, gpus=99, minutes=4):
    ms = math.ceil(replicas * int(surge[:-1]) / 100); mu = math.floor(replicas * int(unavail[:-1]) / 100)   # surge rounds up, unavailable down
    old, new, t, log = replicas, [], 0, []                               # new: start time of each new pod, None while Pending
    def schedule():
        for i, s in enumerate(new):
            if s is None and old + sum(x is not None for x in new) < gpus: new[i] = t   # needs a free GPU (or node) to start
    while t <= minutes * 60:
        schedule()
        ready = sum(1 for s in new if s is not None and new_works and t - s >= ready_after)
        while old > 0 and old - 1 + ready >= replicas - mu: old -= 1    # remove old pods while enough stay available
        while old + len(new) < replicas + ms and len(new) < replicas: new.append(None)   # add new pods up to replicas + maxSurge
        schedule()
        log.append((t, old, ready, sum(s is None for s in new)))
        if ready == replicas and old == 0: break
        t += 10
    return ms, mu, log
for name, kw in [('healthy new version, 25% / 25%', {}), ('broken new version, 25% / 25%', {'new_works': False}),
                 ('GPUs all busy, surge 1 / unavailable 0', {'gpus': 4, 'unavail': '0%'}), ('GPUs all busy, surge 0 / unavailable 1', {'gpus': 4, 'surge': '0%'})]:
    ms, mu, log = rollout(**kw)
    t, old, ready, pending = log[-1]
    worst = min(o + r for _, o, r, _ in log)
    state = 'done at %ds' % t if old == 0 and ready == 4 else 'stuck at %ds: %d old + %d new ready, %d Pending' % (t, old, ready, pending)
    print('%-40s maxSurge %d, maxUnavailable %d -> %s; serving never below %d of 4' % (name, ms, mu, state, worst))`;
const OUT_ROLL = String.raw`healthy new version, 25% / 25%           maxSurge 1, maxUnavailable 1 -> done at 60s; serving never below 3 of 4
broken new version, 25% / 25%            maxSurge 1, maxUnavailable 1 -> stuck at 240s: 3 old + 0 new ready, 0 Pending; serving never below 3 of 4
GPUs all busy, surge 1 / unavailable 0   maxSurge 1, maxUnavailable 0 -> stuck at 240s: 4 old + 0 new ready, 1 Pending; serving never below 4 of 4
GPUs all busy, surge 0 / unavailable 1   maxSurge 0, maxUnavailable 1 -> done at 120s; serving never below 3 of 4`;
const PY_SVC = String.raw`# 7. Services: one stable name and address in front of changing pods; traffic goes only to ready endpoints (real pod processes)
import random
svc_pods = {}
for i, name in enumerate(['model-api-7f9c-a', 'model-api-7f9c-b', 'model-api-7f9c-c']):
    d = '/tmp/svc/' + name; os.makedirs(d, exist_ok=True); open(d + '/whoami', 'w').write(name)
    port = 9201 + i
    svc_pods[name] = {'port': port, 'labels': {'app': 'model-api'}, 'ready': True,
                      'proc': subprocess.Popen([sys.executable, '-m', 'http.server', str(port), '--bind', '127.0.0.1', '--directory', d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)}
time.sleep(0.8)
def endpoints(selector):                                                # the EndpointSlice controller: matching AND ready pods
    return [p for p, d in svc_pods.items() if selector.items() <= d['labels'].items() and d['ready']]
rng = random.Random(4)
def call_service(selector, n):                                          # kube-proxy (iptables mode) picks a ready endpoint at random
    hits = {}
    for _ in range(n):
        p = rng.choice(endpoints(selector))
        name = urllib.request.urlopen('http://127.0.0.1:%d/whoami' % svc_pods[p]['port'], timeout=2).read().decode()
        hits[name] = hits.get(name, 0) + 1
    return hits
print('Service model-api, DNS name model-api.default.svc.cluster.local, a fixed ClusterIP; endpoints:', len(endpoints({'app': 'model-api'})))
print('  300 requests:', call_service({'app': 'model-api'}, 300))
svc_pods['model-api-7f9c-b']['ready'] = False                              # its readiness probe starts failing (overloaded)
print('b not ready -> endpoints %d; 300 requests: %s' % (len(endpoints({'app': 'model-api'})), call_service({'app': 'model-api'}, 300)))
print('b is still running (not restarted): %s' % (svc_pods['model-api-7f9c-b']['proc'].poll() is None))
print('one kept-alive connection or a long stream stays on one pod: L4 balancing spreads connections, not requests')`;
const OUT_SVC = String.raw`Service model-api, DNS name model-api.default.svc.cluster.local, a fixed ClusterIP; endpoints: 3
  300 requests: {'model-api-7f9c-a': 108, 'model-api-7f9c-b': 111, 'model-api-7f9c-c': 81}
b not ready -> endpoints 2; 300 requests: {'model-api-7f9c-a': 155, 'model-api-7f9c-c': 145}
b is still running (not restarted): True
one kept-alive connection or a long stream stays on one pod: L4 balancing spreads connections, not requests`;
const PY_HPA = String.raw`# 8. Autoscaling: the HPA formula, its tolerance and scale-down window, and why GPU model servers scale on queue length, not CPU
def hpa_desired(current, metric, target, tol=0.1):                      # the formula from the Kubernetes docs
    ratio = metric / target
    return current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
print('HPA examples: 4 pods at 90%% CPU, target 60%% -> %d pods; 4 pods at 64%% -> %d (inside the 10%% tolerance)' % (hpa_desired(4, 90, 60), hpa_desired(4, 64, 60)))

def day(metric_kind, minutes=180, per_pod=4.0, warmup=120):            # an LLM server: each pod handles 4 requests/s on its GPU
    pods, starting, history, waiting, worst, recs = 2, [], [], 0.0, 0, []
    for step in range(minutes * 4):                                      # one step = 15 s, as the HPA sync period
        t = step * 15
        rate = 3 + 9 * math.exp(-((t / 60 - 60) / 25) ** 2) + (14 if 100 <= t / 60 < 115 else 0)   # a busy hour and a spike
        pods += sum(1 for s in starting if t - s == warmup); starting = [s for s in starting if t - s < warmup]
        cap = pods * per_pod
        waiting = max(0.0, waiting + (rate - cap) * 15); worst = max(worst, waiting)
        if metric_kind == 'cpu':
            metric, target = 18 + 12 * min(1, rate / cap), 60            # GPU-bound: CPU stays at 18-30% even when saturated
        else:
            metric, target = (waiting / 15 + rate) / (pods + len(starting)), per_pod * 0.7   # requests in flight per pod
        want = min(12, max(2, hpa_desired(pods + len(starting), metric, target)))
        recs = [(t, want)] + [r for r in recs if t - r[0] < 300]
        want = max(w for _, w in recs) if want < pods + len(starting) else want   # scale down only to the highest of the last 5 min
        if want > pods + len(starting): starting += [t] * (want - pods - len(starting))
        elif want < pods: pods = want
        history.append(pods)
    return max(history), worst, sum(history) * 15 / 3600
for kind in ('cpu', 'queue'):
    top, worst, pod_hours = day(kind)
    print('scale on %-6s most pods %2d, most requests waiting %6.0f, pod-hours used %4.1f' % (kind, top, worst, pod_hours))
print('new pods need 120 s to load the model, so the queue still grows at the start of the spike: keep a warm buffer')`;
const OUT_HPA = String.raw`HPA examples: 4 pods at 90% CPU, target 60% -> 6 pods; 4 pods at 64% -> 4 (inside the 10% tolerance)
scale on cpu    most pods  2, most requests waiting  10964, pod-hours used  6.0
scale on queue  most pods 12, most requests waiting   1155, pod-hours used  9.4
new pods need 120 s to load the model, so the queue still grows at the start of the spike: keep a warm buffer`;
const PY_JOBS = String.raw`# 9. Jobs for batch AI work: run to completion in parallel, retry failures, and stop retrying at a limit (real worker processes)
WORK = r'''
import sys, time, os
i, attempt = int(sys.argv[1]), int(sys.argv[2])
time.sleep(0.3)
if i == 3 and attempt == 0: sys.exit(1)                     # shard 3 fails once (say, a model download timed out)
if i == 5: sys.exit(1)                                      # shard 5 has a corrupt input file and always fails
open('/tmp/job-out/shard-%d.jsonl' % i, 'w').write('embedded 1000 documents\n')
'''
shutil.rmtree('/tmp/job-out', ignore_errors=True); os.makedirs('/tmp/job-out')
def job(completions=6, parallelism=2, backoff_limit=3):                 # an Indexed Job controller, simplified
    todo, running, attempts, failures, log, t0 = list(range(completions)), {}, {}, 0, [], time.perf_counter()
    while (todo or running) and failures <= backoff_limit:
        while todo and len(running) < parallelism:
            i = todo.pop(0); a = attempts.get(i, 0)
            running[i] = subprocess.Popen([sys.executable, '-c', WORK, str(i), str(a)])
        time.sleep(0.05)
        for i, p in list(running.items()):
            if p.poll() is None: continue
            del running[i]
            if p.returncode == 0: log.append('shard %d ok' % i)
            else:
                failures += 1; attempts[i] = attempts.get(i, 0) + 1; log.append('shard %d failed (attempt %d)' % (i, attempts[i]))
                todo.append(i)                                           # the pod is recreated
    for p in running.values(): p.kill()
    done = len(os.listdir('/tmp/job-out'))
    status = 'Complete' if done == completions else 'Failed (BackoffLimitExceeded)'
    return status, done, failures, time.perf_counter() - t0, log
status, done, failures, secs, log = job()
print('Job embed-docs, completions 6, parallelism 2, backoffLimit 3 -> %s: %d of 6 shards done, %d failures, %.1f s' % (status, done, failures, secs))
print('  ' + ', '.join(log))
print('one bad shard failed the whole Job; backoffLimitPerIndex on an Indexed Job limits retries per shard instead')
print('a CronJob can start this nightly; concurrencyPolicy: Forbid stops a slow run from overlapping the next one')`;
const OUT_JOBS = String.raw`Job embed-docs, completions 6, parallelism 2, backoffLimit 3 -> Failed (BackoffLimitExceeded): 5 of 6 shards done, 4 failures, 1.8 s
  shard 0 ok, shard 1 ok, shard 2 ok, shard 3 failed (attempt 1), shard 4 ok, shard 5 failed (attempt 1), shard 3 ok, shard 5 failed (attempt 2), shard 5 failed (attempt 3)
one bad shard failed the whole Job; backoffLimitPerIndex on an Indexed Job limits retries per shard instead
a CronJob can start this nightly; concurrencyPolicy: Forbid stops a slow run from overlapping the next one`;
const PY_READY = String.raw`# 10. Production readiness: a manifest checklist, and the symptoms you will meet with the command that explains each
BAD = yaml.safe_load('''
spec:
  replicas: 1
  template:
    spec:
      containers:
      - name: api
        image: model-api:latest
        env: [{name: OPENAI_API_KEY, value: not-a-real-key}]
''')
GOOD = yaml.safe_load('''
spec:
  replicas: 3
  template:
    spec:
      topologySpreadConstraints: [{maxSkew: 1, topologyKey: topology.kubernetes.io/zone, whenUnsatisfiable: ScheduleAnyway}]
      securityContext: {runAsNonRoot: true}
      containers:
      - name: api
        image: registry.example.com/model-api@sha256:2378b8544de6
        resources: {requests: {cpu: 500m, memory: 1Gi}, limits: {memory: 2Gi}}
        readinessProbe: {httpGet: {path: /ready, port: 8000}}
        livenessProbe: {httpGet: {path: /health, port: 8000}}
        startupProbe: {httpGet: {path: /health, port: 8000}, failureThreshold: 30, periodSeconds: 10}
        securityContext: {readOnlyRootFilesystem: true, allowPrivilegeEscalation: false}
        env: [{name: OPENAI_API_KEY, valueFrom: {secretKeyRef: {name: model-keys, key: openai}}}]
''')
def review(d, has_pdb):
    spec = d['spec']['template']['spec']; c = spec['containers'][0]; r = c.get('resources', {})
    checks = [('pinned image (digest or version)', '@sha256:' in c['image'] or not c['image'].endswith(':latest')),
              ('cpu and memory requests', 'cpu' in r.get('requests', {}) and 'memory' in r.get('requests', {})),
              ('memory limit', 'memory' in r.get('limits', {})),
              ('readiness, liveness, startup probes', all(k in c for k in ('readinessProbe', 'livenessProbe', 'startupProbe'))),
              ('non-root, read-only root filesystem', spec.get('securityContext', {}).get('runAsNonRoot') and c.get('securityContext', {}).get('readOnlyRootFilesystem')),
              ('secrets from a Secret, not literal values', all('value' not in e for e in c.get('env', []) if 'KEY' in e['name'])),
              ('2+ replicas spread across zones, with a PodDisruptionBudget', d['spec']['replicas'] >= 2 and 'topologySpreadConstraints' in spec and has_pdb)]
    return [name for name, ok in checks if not ok]
print('bad Deployment misses %d of 7: %s' % (len(review(BAD, False)), '; '.join(review(BAD, False))))
print('good Deployment misses %d of 7' % len(review(GOOD, True)))
SYMPTOMS = [('Pending', 'kubectl describe pod  -> Events: 0/4 nodes are available (part 3)'),
            ('CrashLoopBackOff', 'kubectl logs --previous  -> the crash; check probes (part 5)'),
            ('OOMKilled, exit 137', 'kubectl describe pod  -> Last State; raise the memory limit or fix the leak (part 4)'),
            ('ImagePullBackOff', 'kubectl describe pod  -> wrong tag, or no pull secret for the registry'),
            ('Service gets no traffic', 'kubectl get endpointslices  -> selector or readiness (parts 2 and 7)'),
            ('Rollout stuck', 'kubectl rollout status / rollout undo  (part 6)')]
for s, cmd in SYMPTOMS: print('  %-24s %s' % (s, cmd))
for proc in [p for p, _ in pods.values()] + [d['proc'] for d in svc_pods.values()]: proc.terminate()   # clean up
etcd.terminate()`;
const OUT_READY = String.raw`bad Deployment misses 7 of 7: pinned image (digest or version); cpu and memory requests; memory limit; readiness, liveness, startup probes; non-root, read-only root filesystem; secrets from a Secret, not literal values; 2+ replicas spread across zones, with a PodDisruptionBudget
good Deployment misses 0 of 7
  Pending                  kubectl describe pod  -> Events: 0/4 nodes are available (part 3)
  CrashLoopBackOff         kubectl logs --previous  -> the crash; check probes (part 5)
  OOMKilled, exit 137      kubectl describe pod  -> Last State; raise the memory limit or fix the leak (part 4)
  ImagePullBackOff         kubectl describe pod  -> wrong tag, or no pull secret for the registry
  Service gets no traffic  kubectl get endpointslices  -> selector or readiness (parts 2 and 7)
  Rollout stuck            kubectl rollout status / rollout undo  (part 6)`;
const K8S_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. HPA: 5 pods average 85% CPU with a 50% target. How many pods does the HPA want? With maxReplicas 8?
#     And at 53% (tolerance 10%)?
want = math.ceil(5 * 85 / 50)
print(f'P1 ceil(5 x 85 / 50) = {want} pods, capped at 8; at 53% the ratio is {53 / 50:.2f}, inside 0.9-1.1, so it stays at 5')

# P2. Rolling update: 10 replicas, maxSurge 25%, maxUnavailable 25%. How many extra pods at most, and how many may be
#     unavailable? What is the most pods running at once and the fewest ready?
ms, mu = math.ceil(10 * 0.25), math.floor(10 * 0.25)
print(f'P2 maxSurge {ms} (rounded up), maxUnavailable {mu} (rounded down): at most {10 + ms} pods, at least {10 - mu} ready')

# P3. Scheduling: a node has 7.6 CPU and 58 GiB allocatable and 1 GPU. Pods request 4 CPU / 24 GiB / 1 GPU (llm),
#     and 1 CPU / 2 GiB (api). After the llm pod, how many api pods fit by CPU and by memory?
print(f'P3 CPU allows {math.floor((7.6 - 4) / 1)}, memory allows {math.floor((58 - 24) / 2)}: so {min(math.floor(3.6), 17)} api pods (CPU is the limit)')

# P4. Startup probe: a model needs 150 s to load. periodSeconds is 10. What failureThreshold gives it room, with a 30 s margin?
print(f'P4 failureThreshold >= (150 + 30) / 10 = {math.ceil((150 + 30) / 10)}')

# P5. CrashLoopBackOff waits 10 s, doubling each restart, capped at 300 s. After the 6th crash, how long is the wait,
#     and how long are all waits after crashes 1 to 7 together?
waits = [min(10 * 2 ** k, 300) for k in range(7)]
print(f'P5 waits {waits}: after the 6th crash {waits[5]} s, all seven {sum(waits)} s')`;
const K8S_OUT_PRACTICE = String.raw`P1 ceil(5 x 85 / 50) = 9 pods, capped at 8; at 53% the ratio is 1.06, inside 0.9-1.1, so it stays at 5
P2 maxSurge 3 (rounded up), maxUnavailable 2 (rounded down): at most 13 pods, at least 8 ready
P3 CPU allows 3, memory allows 17: so 3 api pods (CPU is the limit)
P4 failureThreshold >= (150 + 30) / 10 = 18
P5 waits [10, 20, 40, 80, 160, 300, 300]: after the 6th crash 300 s, all seven 910 s`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the reconcile loop', PY_LOOP],
  ['objects in YAML', PY_OBJECTS],
  ['scheduling', PY_SCHED],
  ['limits and QoS', PY_QOS],
  ['probes', PY_PROBES],
  ['rolling updates', PY_ROLL],
  ['Services and traffic', PY_SVC],
  ['autoscaling', PY_HPA],
  ['Jobs for batch work', PY_JOBS],
  ['production readiness', PY_READY],
  ['practice: solutions', K8S_PY_PRACTICE],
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

const K8S_QA = [
  card('1. What problem does Kubernetes solve, and how does it work underneath?', 'It runs containers across many machines and keeps them in the state you declared: placement, restarts, scaling, rolling updates and service discovery. You store desired state through the API server in etcd; controllers watch it and act until reality matches, over and over (the reconcile loop). In step 1 a controller started 3 real processes, replaced one that crashed on the next pass, and scaled to 5 and back to 2 when the stored replicas changed.'),
  card('2. Explain Pod, Deployment, ReplicaSet, Service, ConfigMap and Secret.', 'A Pod is one or more containers that share a network and run together. A Deployment manages ReplicaSets, which keep N identical pods and handle rolling updates. A Service gives pods a stable name and IP and load-balances to matching, ready pods by label. ConfigMaps and Secrets hold settings and sensitive values. In step 2 a Service selector with an extra label matched no pods and a wrong targetPort sent traffic nowhere; and Secret data is only base64, so encrypt etcd and restrict access.'),
  card('3. How does the scheduler decide where a pod runs?', 'It filters nodes that can fit the pod’s requests and satisfy taints, tolerations, node selectors and affinity, then scores the rest and picks the best (step 3). Requests, not actual usage, are what count. The llm-server fit on 1 of 4 nodes, the GPU node, because it had a toleration and node selector; a GPU job without a toleration stayed Pending with “0/4 nodes are available”, and so did a 6-CPU pod that no node could fit.'),
  card('4. What are requests and limits, and what happens when you exceed them?', 'Requests reserve capacity for scheduling; limits cap use. Going over a CPU limit slows the container down: in step 4 the same work took 384 ms with no limit, 677 ms at 0.5 CPU and 1,431 ms at 0.25. Going over a memory limit kills it (OOMKilled, exit 137). QoS classes follow from them: Guaranteed (requests = limits), Burstable, BestEffort; under memory pressure, pods using more than they requested go first, BestEffort before Guaranteed.'),
  card('5. What is the difference between readiness, liveness and startup probes?', 'Readiness decides whether a pod gets traffic: failing removes it from Service endpoints without a restart. Liveness restarts a stuck container. A startup probe holds off liveness until the app has started once (step 5). A model needing 75 s to load was killed 6 times in 12 minutes by a liveness probe with 3 x 10 s, backing off 10, 20, 40 s and more; a startup probe with 30 x 10 s let it become ready at 80 s. Keep liveness cheap and never make it depend on other services.'),
  card('6. How does a rolling update work, and how do you do one on a full GPU pool?', 'maxSurge sets how many extra pods may exist, maxUnavailable how many may be missing (step 6). With 4 replicas at 25%/25% the healthy rollout finished at 60 s and never served fewer than 3. A broken version got stuck with 3 old pods still serving, which is what you want; then kubectl rollout undo. With every GPU busy, surge 1 and unavailable 0 deadlocked with a Pending pod; surge 0 and unavailable 1 finished at 120 s.'),
  card('7. How do Services route traffic, and what is a limitation for LLM streaming?', 'A Service has a stable DNS name (model-api.default.svc.cluster.local) and ClusterIP; kube-proxy sends each new connection to one of the ready endpoints (step 7). 300 requests spread over 3 pods; when one failed readiness, traffic went only to the other 2 while it kept running. The balancing is per connection, so long-lived connections such as gRPC or streams can pile onto one pod; use an L7 proxy, Ingress or a Gateway that balances requests.'),
  card('8. How does the Horizontal Pod Autoscaler decide, and what would you scale an LLM server on?', 'desired = ceil(current x metric / target), skipped when within a 10% tolerance, with a scale-down stabilisation window (5 minutes by default) and min/max replicas (step 8). 4 pods at 90% CPU with a 60% target wanted 6. A GPU-bound model server kept CPU at 18-30% even when saturated, so CPU scaling stayed at 2 pods while 10,964 requests piled up; scaling on requests in flight per pod reached 12 pods and peaked at 1,155 waiting. Use custom metrics (Prometheus adapter or KEDA) and keep warm capacity for slow model loads.'),
  card('9. How do you run batch AI work on Kubernetes?', 'With Jobs: completions and parallelism run work to the end, failed pods are retried up to backoffLimit, and CronJobs start them on a schedule (step 9). An embedding Job with 6 shards and parallelism 2 retried a flaky shard successfully, but one always-failing shard pushed it past backoffLimit 3, so the Job failed with 5 of 6 done. Indexed Jobs with backoffLimitPerIndex limit retries per shard; concurrencyPolicy: Forbid stops a nightly CronJob from overlapping.'),
  card('10. What makes a Deployment production-ready, and how do you debug common failures?', 'A pinned image, requests and a memory limit, readiness, liveness and startup probes, non-root with a read-only root filesystem, secrets from Secrets, and at least 2 replicas spread across zones with a PodDisruptionBudget (step 10). For Pending use describe pod and read Events; CrashLoopBackOff, logs --previous; OOMKilled, raise the limit or fix the leak; ImagePullBackOff, check tag and pull secret; no traffic, check endpoints and labels; a stuck rollout, rollout status and undo.'),
];

const K8S_PRACTICE_CARDS = [
  card('P1. HPA', '5 pods average 85% CPU with a 50% target and maxReplicas 8. How many pods does the HPA want? What happens at 53%?'),
  card('P2. Rolling update', '10 replicas with maxSurge 25% and maxUnavailable 25%. What are the two numbers after rounding, the most pods at once and the fewest ready?'),
  card('P3. Scheduling', 'A node has 7.6 CPU, 58 GiB and 1 GPU. After an llm pod (4 CPU, 24 GiB, 1 GPU), how many api pods (1 CPU, 2 GiB) fit, and which resource limits it?'),
  card('P4. Startup probe', 'A model needs 150 s to load and periodSeconds is 10. What failureThreshold gives it a 30 s margin?'),
  card('P5. CrashLoopBackOff', 'Waits start at 10 s, double each crash and cap at 300 s. What is the wait after the 6th crash, and the total after crashes 1 to 7?'),
  card('Say it out loud', 'In one minute: “Your model API pods keep restarting right after a deploy. Walk me through how you find out why and fix it.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-kubernetes',
  code,
  factsTitle: 'Kubernetes',
  factsFoot: 'Kubernetes stores the state you want in etcd and runs controllers that keep making reality match it. Pods run containers; Deployments roll them out; Services give them a stable name; the scheduler places pods by requests, taints and selectors. Limits slow CPU and kill memory hogs, probes decide traffic and restarts, the HPA scales on a metric, and Jobs run batch work. For AI, plan for GPUs, slow model loads and queue-based scaling.',
  steps: [
  {
    label: 'The reconcile loop',
    title: 'Kubernetes in one idea: you store the desired state, and controllers keep making reality match it',
    kind: 'Concept',
    body: [
      'Docker runs containers on one machine. <strong>Kubernetes</strong> runs them across many machines and keeps them as you asked: it places them, restarts them, scales them, updates them without downtime, and gives them stable addresses.',
      'You never say “start 3 processes”. You <strong>declare</strong> “replicas: 3” and the API server stores it in <strong>etcd</strong>, a key-value database. <strong>Controllers</strong> watch that state and act until reality matches, again and again: the <strong>reconcile loop</strong>.',
      'The code runs a real etcd and a small controller of our own over real processes. replicas=3 started 3 pods. When model-api-1 crashed, 2 of 3 answered, and the next pass started <strong>model-api-4</strong>. Changing the stored value to 5 and then 2 scaled up and down. etcd ended with 3 keys: the Deployment and the 2 pods.',
    ],
    example: { title: 'kubectl apply, step by step', steps: [
      'kubectl sends YAML to the API server',
      'The API server stores it in etcd',
      'Controllers see the change',
      'They act until reality matches',
    ] },
    note: { title: 'In practice', text: 'This is why you change Kubernetes by editing YAML and applying it, not by running commands on servers. Keep the YAML in git (GitOps tools such as Argo CD or Flux apply it for you), so the repository is the record of what should run.' },
    plain: [
      { term: 'desired state', means: 'What you declared should run.', everyday: 'A thermostat set to 22 degrees.', ai: 'replicas: 3.' },
      { term: 'controller', means: 'A loop that fixes differences.', everyday: 'The heater switching on and off.', ai: 'Replaced model-api-1.' },
      { term: 'etcd', means: 'The cluster’s database.', everyday: 'The office’s master ledger.', ai: '/registry/... keys.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Wanted', value: '3, then 5, then 2' },
      { label: 'After a crash', value: '2 of 3, then 3 again', hot: true },
      { label: 'Store', value: 'etcd 3.4' },
      { label: 'Keys at the end', value: '3' },
    ],
    view: () => row(
      table({ title: 'what the controller did', cols: ['controller action', 'answering HTTP'],
        rows: [['+3 pods', '3'], ['nothing yet', '2'], ['+model-api-4', '3'], ['+2 pods', '5'], ['-3 pods', '2']],
        lead: (i) => ['replicas=3', 'pod crashed', 'next pass', 'replicas=5', 'replicas=2'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LOOP, 'python', 'reconcile_loop.py'), output(OUT_LOOP, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Objects in YAML',
    title: 'The main objects as YAML: Deployment, Service, ConfigMap, Secret, and the label mistakes that break them silently',
    kind: 'Step',
    body: [
      'A <strong>Pod</strong> is one or more containers that share an IP and run together. A <strong>Deployment</strong> keeps N identical pods (through a ReplicaSet) and rolls out new versions. A <strong>Service</strong> gives them a stable name and sends traffic to pods whose <strong>labels</strong> match its selector. <strong>ConfigMaps</strong> and <strong>Secrets</strong> hold settings and keys.',
      'Labels connect everything, and mistakes fail without an error. The Service selector had an extra label (tier: api) that no pod had, so it had <strong>0 endpoints</strong> and every request failed. Its targetPort was 8080 while the container listened on 8000. The checker also found no resources and no readiness probe.',
      'A <strong>Secret</strong> is only base64-encoded: decoding gave hf_demo_token_not_real at once. Protect Secrets with RBAC, encryption at rest for etcd, or an external secret store.',
    ],
    example: { title: 'How objects link', steps: [
      'Deployment selector = pod labels',
      'Service selector = pod labels',
      'Service targetPort = containerPort',
      'envFrom: ConfigMap and Secret',
    ] },
    note: { title: 'In practice', text: 'kubectl get endpointslices -l kubernetes.io/service-name=model-api shows at once whether a Service has any pods behind it. Template the YAML with Helm or Kustomize so labels are written once.' },
    plain: [
      { term: 'Pod', means: 'Smallest unit: container(s) together.', everyday: 'A desk with its tools.', ai: 'model-api pod.' },
      { term: 'label selector', means: 'Picks objects by labels.', everyday: 'Everyone wearing a red badge.', ai: 'app: model-api.' },
      { term: 'Secret', means: 'Base64 key-values for sensitive data.', everyday: 'A sealed envelope, not a safe.', ai: 'Decoded at once.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Objects', value: '4' },
      { label: 'Endpoints with bad selector', value: '0', hot: true },
      { label: 'targetPort vs containerPort', value: '8080 vs 8000' },
      { label: 'Secret encoding', value: 'base64 only' },
    ],
    view: () => row(
      table({ title: 'the four objects', cols: ['what it does'],
        rows: [['keeps 3 pods of model-api'], ['stable name, sends traffic to matching pods'], ['MODEL_NAME, MAX_BATCH'], ['HF_TOKEN (base64)']],
        lead: (i) => ['Deployment', 'Service', 'ConfigMap', 'Secret'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_OBJECTS, 'python', 'manifests.py'), output(OUT_OBJECTS, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Scheduling',
    title: 'Scheduling: pods land on nodes by their requests, taints, tolerations and node selectors',
    kind: 'Step',
    body: [
      'The <strong>scheduler</strong> picks a node for every new pod in two steps. <strong>Filter</strong>: drop nodes without enough free CPU, memory or GPUs for the pod’s requests, or with taints it does not tolerate, or labels its selector does not match. <strong>Score</strong>: rank the rest; here the least-allocated node wins, which spreads load.',
      'Three CPU nodes and one GPU node carrying a <strong>taint</strong>, so only pods that tolerate it land there. The api and worker pods spread over the CPU nodes. The llm-server, with a toleration and the selector accelerator: l4, fit on <strong>1 of 4</strong> nodes and took the only GPU.',
      'A fine-tune job asked for a GPU without a toleration and stayed <strong>Pending</strong>: “0/4 nodes are available: 4 insufficient nvidia.com/gpu, 1 untolerated taint”. A 6-CPU reindex pod fit nowhere either. The scheduler uses <strong>requests</strong>, not real usage, so honest requests matter.',
    ],
    example: { title: 'Put a pod on a GPU node', steps: [
      'resources.limits: nvidia.com/gpu: 1',
      'toleration for the GPU taint',
      'nodeSelector or affinity for the GPU type',
      'NVIDIA device plugin on the node',
    ] },
    note: { title: 'In practice', text: 'Taint GPU nodes so ordinary pods never take them, and use separate node pools per GPU type. kubectl describe pod shows the scheduler’s reason for a Pending pod in its Events.' },
    plain: [
      { term: 'request', means: 'Resources reserved for scheduling.', everyday: 'Booking a table for four.', ai: '500m CPU, 1Gi.' },
      { term: 'taint / toleration', means: 'Node repels pods unless they tolerate it.', everyday: 'Staff-only door and a staff badge.', ai: 'GPU node.' },
      { term: 'Pending', means: 'No node can take the pod yet.', everyday: 'Waiting for a free table.', ai: '0/4 nodes.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Nodes', value: '3 CPU + 1 GPU' },
      { label: 'llm-server fits on', value: '1 of 4' },
      { label: 'GPU job, no toleration', value: 'Pending', hot: true },
      { label: 'Decides by', value: 'requests, not usage' },
    ],
    view: () => row(
      table({ title: 'where pods went', cols: ['node', 'why'],
        rows: [['cpu-a, b, c', 'least allocated'], ['cpu-a, b', 'least allocated'], ['gpu-a', 'toleration + selector'], ['Pending', 'no free GPU'], ['Pending', 'needs 6 CPU']],
        lead: (i) => ['api x3', 'worker x2', 'llm-server', 'finetune-job', 'reindex'][i], rowTone: (i) => (i >= 3 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SCHED, 'python', 'scheduler.py'), output(OUT_SCHED, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 6 || i === 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Limits and QoS',
    title: 'Requests, limits and QoS: CPU over the limit is slowed down, memory over the limit is killed',
    kind: 'Step',
    body: [
      'Each container can set <strong>requests</strong> (reserved, used for scheduling) and <strong>limits</strong> (the most it may use). From them each pod gets a <strong>QoS class</strong>: Guaranteed when requests equal limits, Burstable when some are set, BestEffort when none are.',
      'When a node runs short of memory, the kubelet evicts pods that use more than they requested first, lower priority first, then by how far over they are. Here the order was debug-shell (BestEffort, 3.5 Gi with no request), api-0 (1.8 Gi on a 1 Gi request), api-1, and the Guaranteed llm-server last.',
      'A CPU limit becomes a cgroup quota, measured with runc: the same work took <strong>384 ms</strong> with no limit, <strong>677 ms</strong> at 0.5 CPU and <strong>1,431 ms</strong> at 0.25. CPU over the limit is <strong>throttled</strong>; memory over the limit is <strong>killed</strong> (OOMKilled, exit 137, as in 16 Docker).',
    ],
    example: { title: 'Setting resources', steps: [
      'Measure real use under load',
      'Requests near normal use',
      'Memory limit above peak',
      'CPU limit: optional, watch throttling',
    ] },
    note: { title: 'In practice', text: 'Many teams set a memory limit but no CPU limit for latency-sensitive APIs, so pods can use idle CPU instead of being throttled. For model servers, give Guaranteed QoS so they are the last to be evicted.' },
    plain: [
      { term: 'limit', means: 'The most a container may use.', everyday: 'A spending cap on a card.', ai: '0.5 CPU.' },
      { term: 'throttling', means: 'CPU time held back at the limit.', everyday: 'A speed governor.', ai: '677 ms vs 384.' },
      { term: 'QoS class', means: 'Priority from requests and limits.', everyday: 'Economy, business, first.', ai: 'Guaranteed last evicted.' },
    ],
    lines: part(4),
    facts: [
      { label: 'No CPU limit', value: '384 ms' },
      { label: '0.5 CPU limit', value: '677 ms' },
      { label: '0.25 CPU limit', value: '1,431 ms', hot: true },
      { label: 'Evicted first', value: 'BestEffort pod' },
    ],
    view: () => row(
      table({ title: 'QoS on one node', cols: ['QoS', 'request', 'using'],
        rows: [['Guaranteed', '24.0 Gi', '23.1 Gi'], ['Burstable', '1.0 Gi', '1.8 Gi'], ['Burstable', '1.0 Gi', '0.9 Gi'], ['BestEffort', 'none', '3.5 Gi']],
        lead: (i) => ['llm-server', 'api-0', 'api-1', 'debug-shell'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 0 ? 'keep' : '') }),
      col(codeBox(PY_QOS, 'python', 'limits_qos.py'), output(OUT_QOS, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Probes',
    title: 'Probes: a slow-loading model server killed over and over by liveness, saved by a startup probe',
    kind: 'Step',
    body: [
      'The kubelet checks each container with <strong>probes</strong>. <strong>Readiness</strong> decides whether the pod gets traffic; failing removes it from the Service but does not restart it. <strong>Liveness</strong> restarts a container that is stuck. A <strong>startup</strong> probe switches liveness off until the app has started once.',
      'A model server needs <strong>75 s</strong> to load its weights. With only a liveness probe (10 s delay, 3 failures 10 s apart) it was killed at 30 s, before loading could finish, then again and again: <strong>6 restarts</strong> in 12 minutes, never ready. Kubernetes waits longer between restarts each time (10, 20, 40 s up to 5 minutes): <strong>CrashLoopBackOff</strong>.',
      'Adding a startup probe with 30 tries 10 s apart gave it up to 5 minutes to start. It became ready at <strong>80 s</strong> with no restarts, and only then did liveness take over.',
    ],
    example: { title: 'Probes for a model server', steps: [
      'startupProbe: covers the load time',
      'readinessProbe: /ready, model loaded',
      'livenessProbe: /health, cheap',
      'Never check databases in liveness',
    ] },
    note: { title: 'In practice', text: 'Make /ready return 503 while the model loads or when the queue is full, so traffic shifts to other pods. A liveness probe that calls a database can restart every pod at once when the database is slow.' },
    plain: [
      { term: 'readiness probe', means: 'Should this pod get traffic?', everyday: 'The “open” sign on a shop.', ai: '/ready.' },
      { term: 'liveness probe', means: 'Is it stuck? Then restart.', everyday: 'Checking for a pulse.', ai: 'Killed at 30 s.' },
      { term: 'CrashLoopBackOff', means: 'Restarting with longer waits.', everyday: 'Redialling, waiting longer each time.', ai: '6 restarts.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Model load time', value: '75 s' },
      { label: 'Liveness only', value: '6 restarts, never ready', hot: true },
      { label: 'With startup probe', value: 'ready at 80 s' },
      { label: 'Startup budget', value: '30 x 10 s' },
    ],
    view: () => row(
      table({ title: 'same server, two probe setups', cols: ['restarts in 12 min', 'first ready'],
        rows: [['6', 'never'], ['0', '80 s']],
        lead: (i) => ['liveness only', 'startup + liveness'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_PROBES, 'python', 'probes.py'), output(OUT_PROBES, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Rolling updates',
    title: 'Rolling updates: maxSurge and maxUnavailable decide how a new version replaces the old one',
    kind: 'Step',
    body: [
      'A Deployment replaces pods gradually. <strong>maxSurge</strong> is how many extra pods may exist during the update (25% of 4 rounds up to 1); <strong>maxUnavailable</strong> is how many may be missing (25% of 4 rounds down to 1). Old pods are removed only as new ones pass readiness.',
      'A healthy new version finished at <strong>60 s</strong> and never served fewer than 3 of 4. A broken version that never became ready got <strong>stuck</strong> with 3 old pods still serving. That is the safety net: fix it or run kubectl rollout undo.',
      'GPU pools are often full. With surge 1 and unavailable 0, the extra pod stayed <strong>Pending</strong> and the rollout never moved. With surge 0 and unavailable 1 it replaced one pod at a time and finished at <strong>120 s</strong>.',
    ],
    example: { title: 'Pick a strategy', steps: [
      'Spare capacity: surge 25%, unavailable 0-25%',
      'Full GPU pool: surge 0, unavailable 1',
      'Readiness gates every step',
      'rollout undo if stuck',
    ] },
    note: { title: 'In practice', text: 'progressDeadlineSeconds marks a stuck rollout as failed so CI can alert or roll back. For risky model changes, use a canary (a small second Deployment or Argo Rollouts) before replacing everything, as in 15 CI/CD Pipelines.' },
    plain: [
      { term: 'maxSurge', means: 'Extra pods allowed during an update.', everyday: 'Hiring before the old staff leave.', ai: '1 of 4.' },
      { term: 'maxUnavailable', means: 'Pods allowed to be missing.', everyday: 'Seats allowed empty.', ai: '1 of 4.' },
      { term: 'rollout undo', means: 'Go back to the last version.', everyday: 'Ctrl+Z for a release.', ai: 'Broken version.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Healthy rollout', value: 'done at 60 s' },
      { label: 'Broken version', value: 'stuck, 3 old still serve' },
      { label: 'Full GPUs, surge 1', value: 'stuck Pending', hot: true },
      { label: 'Full GPUs, surge 0', value: 'done at 120 s' },
    ],
    view: () => row(
      table({ title: '4 replicas, four rollouts', cols: ['surge / unavailable', 'result'],
        rows: [['1 / 1', 'done at 60 s'], ['1 / 1', 'stuck, 3 old serving'], ['1 / 0', 'stuck, 1 Pending'], ['0 / 1', 'done at 120 s']],
        lead: (i) => ['healthy', 'broken version', 'GPUs busy', 'GPUs busy'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_ROLL, 'python', 'rolling_update.py'), output(OUT_ROLL, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Services and traffic',
    title: 'Services: one stable name in front of changing pods, and traffic only to ready endpoints',
    kind: 'Step',
    body: [
      'Pods come and go with new IPs. A <strong>Service</strong> gives them one stable DNS name, here model-api.default.svc.cluster.local, and a fixed ClusterIP. Its endpoints are the pods that match the selector <strong>and</strong> are ready.',
      'Three real pod processes sat behind it, and a small stand-in for kube-proxy picked one at random per request, as the iptables mode does: 300 requests went 108, 111 and 81. When pod b failed readiness, endpoints dropped to 2 and the next 300 went only to a and c. Pod b kept running and was not restarted.',
      'kube-proxy balances <strong>connections</strong>, not requests. One kept-alive client, a gRPC channel or a long LLM stream stays on one pod. For even spreading, use an Ingress or Gateway (an L7 proxy) that balances each request.',
    ],
    example: { title: 'Service types', steps: [
      'ClusterIP: inside the cluster only',
      'NodePort: a port on every node',
      'LoadBalancer: a cloud load balancer',
      'Ingress / Gateway: HTTP routing, TLS',
    ] },
    note: { title: 'In practice', text: 'Services from your MERN background map cleanly: the Service is like an internal load balancer, and Ingress is your nginx reverse proxy with routes and TLS. For model servers, the Gateway API inference extension can route by model and queue length.' },
    plain: [
      { term: 'Service', means: 'Stable name and IP for pods.', everyday: 'A company switchboard number.', ai: 'model-api.default.svc...' },
      { term: 'endpoints', means: 'Pods that get the traffic.', everyday: 'Staff currently at their desks.', ai: '3, then 2.' },
      { term: 'Ingress', means: 'HTTP entry with routes and TLS.', everyday: 'The reception desk.', ai: 'L7 balancing.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Endpoints', value: '3, then 2' },
      { label: '300 requests', value: '108 / 111 / 81' },
      { label: 'After b not ready', value: '155 / 0 / 145', hot: true },
      { label: 'b restarted?', value: 'no' },
    ],
    view: () => row(
      table({ title: '300 requests per round', cols: ['all ready', 'b not ready'],
        rows: [['108', '155'], ['111', '0'], ['81', '145']],
        lead: (i) => ['pod a', 'pod b', 'pod c'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_SVC, 'python', 'service_routing.py'), output(OUT_SVC, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Autoscaling',
    title: 'Autoscaling: the HPA formula, and why GPU model servers scale on queue length, not CPU',
    kind: 'Step',
    body: [
      'The <strong>Horizontal Pod Autoscaler</strong> computes desired = ceil(current × metric ÷ target). 4 pods at 90% CPU with a 60% target want <strong>6</strong>; at 64% the ratio is inside the 10% <strong>tolerance</strong>, so nothing changes. Scale-down waits for a stabilisation window (5 minutes by default) so it does not flap.',
      'A GPU model server is limited by the GPU, so its CPU stayed at 18-30% even when overloaded. Scaling on CPU never left <strong>2 pods</strong>, while up to <strong>10,964</strong> requests waited in a simulated busy day.',
      'Scaling on requests in flight per pod reached the maximum of <strong>12</strong> and peaked at <strong>1,155</strong> waiting, using 9.4 pod-hours instead of 6.0. New pods need 120 s to load the model, so the queue still grew at the start of a spike; keep a warm buffer.',
    ],
    example: { title: 'Scaling model servers', steps: [
      'Metric: queue or requests in flight',
      'Expose it to the HPA (adapter or KEDA)',
      'min replicas as a warm buffer',
      'Cluster autoscaler adds GPU nodes',
    ] },
    note: { title: 'In practice', text: 'KEDA scales on Prometheus queries, queue lengths and more, and can scale to zero for rare workloads. The cluster autoscaler or Karpenter adds nodes when pods are Pending, which for GPUs can take minutes.' },
    plain: [
      { term: 'HPA', means: 'Changes replicas from a metric.', everyday: 'Opening more tills when queues grow.', ai: '4 -> 6 pods.' },
      { term: 'tolerance', means: 'Small changes are ignored.', everyday: 'Not reacting to a one-person queue.', ai: '10%.' },
      { term: 'custom metric', means: 'Any number you choose to scale on.', everyday: 'Counting people waiting, not cashiers’ effort.', ai: 'Requests in flight.' },
    ],
    lines: part(8),
    facts: [
      { label: '4 pods, 90% vs 60%', value: '6 pods' },
      { label: 'CPU-based: most pods', value: '2' },
      { label: 'CPU-based: most waiting', value: '10,964', hot: true },
      { label: 'Queue-based: most waiting', value: '1,155' },
    ],
    view: () => row(
      table({ title: 'a simulated busy day', cols: ['most pods', 'most waiting', 'pod-hours'],
        rows: [['2', '10,964', '6.0'], ['12', '1,155', '9.4']],
        lead: (i) => ['scale on CPU', 'scale on queue'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_HPA, 'python', 'autoscaling.py'), output(OUT_HPA, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Jobs',
    title: 'Jobs for batch AI work: run to completion in parallel, retry failures, stop at a limit',
    kind: 'Step',
    body: [
      'Not everything is a server. Embedding a document set, batch scoring or evaluation runs should finish and stop: that is a <strong>Job</strong>. completions says how many successful runs are needed, parallelism how many at once, and backoffLimit how many failures are allowed.',
      'An embedding Job with 6 shards and parallelism 2 ran real worker processes. Shard 3 failed once and passed on retry. Shard 5 always failed, so after <strong>4 failures</strong> the Job passed backoffLimit 3 and ended <strong>Failed</strong> with 5 of 6 shards done.',
      'For sharded work, an Indexed Job with <strong>backoffLimitPerIndex</strong> limits retries per shard, so one bad shard does not fail the rest. A <strong>CronJob</strong> starts a Job on a schedule; concurrencyPolicy: Forbid stops a slow run from overlapping the next.',
    ],
    example: { title: 'A batch Job', steps: [
      'completions: number of shards',
      'parallelism: how many at once',
      'backoffLimit or per-index limit',
      'Make each shard safe to rerun',
    ] },
    note: { title: 'In practice', text: 'Write each shard’s output with a name that includes its index, so a retry overwrites instead of duplicating (the same idea as idempotent jobs in 14 Background Jobs). For GPU batch queues, tools like Kueue add fair sharing and quotas.' },
    plain: [
      { term: 'Job', means: 'Pods that run to completion.', everyday: 'A one-off moving crew.', ai: 'embed-docs.' },
      { term: 'backoffLimit', means: 'Failures allowed before giving up.', everyday: 'Three strikes.', ai: '4 > 3, Failed.' },
      { term: 'CronJob', means: 'A Job on a schedule.', everyday: 'A nightly cleaning crew.', ai: 'Nightly reindex.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Shards', value: '6, 2 at a time' },
      { label: 'Done', value: '5 of 6' },
      { label: 'Failures', value: '4 (limit 3)', hot: true },
      { label: 'Status', value: 'Failed' },
    ],
    view: () => row(
      table({ title: 'what happened to each shard', cols: ['result'],
        rows: [['ok first time'], ['failed once, ok on retry'], ['failed 3 times, Job failed']],
        lead: (i) => ['shards 0, 1, 2, 4', 'shard 3', 'shard 5'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_JOBS, 'python', 'batch_job.py'), output(OUT_JOBS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Production readiness',
    title: 'Production readiness: a manifest checklist, and the command that explains each common failure',
    kind: 'Step',
    body: [
      'A Deployment that “works” can still be fragile. The quick version missed all <strong>7</strong> checks: a latest tag, no requests, no memory limit, no probes, root with a writable filesystem, an API key as a literal value, and a single replica.',
      'The good version passed all 7: an image pinned by digest, requests and a memory limit, three probes, runAsNonRoot and a read-only root filesystem, the key from a Secret, and 3 replicas spread across zones with a <strong>PodDisruptionBudget</strong> so node upgrades never take all pods at once.',
      'When something breaks, the status tells you where to look: <strong>Pending</strong> means describe pod and read Events; <strong>CrashLoopBackOff</strong>, logs --previous; <strong>OOMKilled</strong>, the memory limit; <strong>ImagePullBackOff</strong>, the tag or pull secret; no traffic, the endpoints; a stuck rollout, rollout status and undo.',
    ],
    example: { title: 'First commands to run', steps: [
      'kubectl get pods -o wide',
      'kubectl describe pod NAME',
      'kubectl logs NAME --previous',
      'kubectl get events --sort-by=.lastTimestamp',
    ] },
    note: { title: 'Interview tip', text: 'Cover the reconcile loop and etcd, Pod/Deployment/Service/ConfigMap/Secret and labels, scheduling with requests, taints and GPUs, limits, throttling and OOMKilled, QoS and eviction, the three probes, rolling update settings, Services and L4 vs L7 balancing, the HPA formula and queue-based scaling, Jobs, and how you debug each status.' },
    plain: [
      { term: 'PodDisruptionBudget', means: 'Minimum pods kept during maintenance.', everyday: 'Always keep two cashiers open.', ai: 'minAvailable.' },
      { term: 'topology spread', means: 'Spreads pods across zones or nodes.', everyday: 'Not all eggs in one basket.', ai: 'Across zones.' },
      { term: 'describe', means: 'kubectl view with events.', everyday: 'The incident log.', ai: 'Pending reason.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Bad Deployment', value: 'misses 7 of 7', hot: true },
      { label: 'Good Deployment', value: 'misses 0' },
      { label: 'Replicas', value: '3, spread across zones' },
      { label: 'Image', value: 'pinned by digest' },
    ],
    view: () => row(
      col(
        table({ title: 'status and where to look', cols: ['first command'],
          rows: [['describe pod, Events'], ['logs --previous'], ['describe pod, Last State'], ['get endpointslices']],
          lead: (i) => ['Pending', 'CrashLoopBackOff', 'OOMKilled', 'no traffic'][i] }),
        callout('Declare the state you want and let controllers keep it. Set honest requests, a memory limit and three probes; taint GPU nodes; roll out with settings that fit your capacity; scale model servers on queue length; and read Events and previous logs first when something breaks.', 'hot'),
      ),
      col(codeBox(PY_READY, 'python', 'production_ready.py'), output(OUT_READY, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Kubernetes',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 5 and 6 come up most: the reconcile loop, requests and limits with OOMKilled, the three probes, and rolling updates. Expect a follow-up asking how you would scale a GPU model server or debug a pod stuck in Pending or CrashLoopBackOff.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a real deployment: Helm or Kustomize YAML in git applied by CI or Argo CD, a tainted GPU node pool with the NVIDIA device plugin, honest requests and memory limits from load tests, startup and readiness probes sized to model load time, a rollout strategy that fits GPU capacity, queue-based autoscaling with KEDA, a PodDisruptionBudget, and alerts on Pending and restart counts.' },
    view: () => row(col(...K8S_QA.slice(0, 5)), col(...K8S_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is the HPA formula; 2 is rolling update numbers; 3 is scheduling; 4 is a startup probe; 5 is CrashLoopBackOff waits.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Run kind or minikube on your laptop and deploy the model API you containerised in 16 Docker: a Deployment with requests, a memory limit and three probes, a Service, a ConfigMap and a Secret. Break the Service selector on purpose and find it with get endpointslices, run a rolling update with a broken image and undo it, then add an HPA and load-test it.' },
    lines: part(11),
    view: () => row(
      col(...K8S_PRACTICE_CARDS),
      col(
        codeBox(K8S_PY_PRACTICE, 'python', 'practice.py'),
        output(K8S_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
