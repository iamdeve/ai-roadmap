// 16 · Cloud computing for AI: renting vs owning, service models and shared
// responsibility, regions, zones and availability maths, compute choices and
// cold starts, object storage through the S3 API, VPC networking and security
// rules, access policies and temporary credentials, infrastructure as code,
// pricing models with spot checkpoints, managed queues, and a design review.
// Prices are made-up examples in rupees, not any provider's price list. Parts
// 4, 6 and 9 make real boto3 calls against moto, a local stand-in for S3, IAM,
// STS and SQS; the IaC planner and the policy evaluator are small versions of
// our own. Provider-specific services come in 16 AWS / Azure / GCP.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_RENT = String.raw`# 1. What the cloud changes: renting instead of buying, and the utilisation at which owning a GPU server pays off (example prices)
import math
BUY = dict(server=2_400_000, years=3, power_kw=1.1, rupees_kwh=60, colo_month=25_000, admin_month=20_000)   # one 1-GPU server, example rupees
RENT = dict(on_demand=290, spot=95)                                      # example rupees per GPU-hour
hours = BUY['years'] * 365 * 24
owned_month = BUY['server'] / (BUY['years'] * 12) + BUY['colo_month'] + BUY['admin_month']
print('owning: %s rupees a month before electricity, whether the GPU is busy or idle' % f'{owned_month:,.0f}')
for util in (0.10, 0.30, 0.50, 0.80):
    busy = 730 * util
    own = owned_month + busy * BUY['power_kw'] * BUY['rupees_kwh']
    print('  busy %3.0f%% of the month: own %9s | rent on-demand %9s | rent spot %9s rupees' % (100 * util, f'{own:,.0f}', f'{busy * RENT["on_demand"]:,.0f}', f'{busy * RENT["spot"]:,.0f}'))
breakeven = owned_month / (730 * (RENT['on_demand'] - BUY['power_kw'] * BUY['rupees_kwh']))
print('owning beats on-demand renting only above %.0f%% utilisation, every month for 3 years; it never beats spot here' % (100 * breakeven))
for model, you, them in [('IaaS (virtual machines)', 'OS, runtime, app, data', 'hardware, network, hypervisor'),
                         ('PaaS / managed containers', 'app, data, config', '+ OS, runtime, scaling'),
                         ('serverless / managed AI API', 'code or prompts, data, access', 'almost everything else')]:
    print('%-28s you manage: %-30s provider: %s' % (model, you, them))`;
const OUT_RENT = String.raw`owning: 111,667 rupees a month before electricity, whether the GPU is busy or idle
  busy  10% of the month: own   116,485 | rent on-demand    21,170 | rent spot     6,935 rupees
  busy  30% of the month: own   126,121 | rent on-demand    63,510 | rent spot    20,805 rupees
  busy  50% of the month: own   135,757 | rent on-demand   105,850 | rent spot    34,675 rupees
  busy  80% of the month: own   150,211 | rent on-demand   169,360 | rent spot    55,480 rupees
owning beats on-demand renting only above 68% utilisation, every month for 3 years; it never beats spot here
IaaS (virtual machines)      you manage: OS, runtime, app, data         provider: hardware, network, hypervisor
PaaS / managed containers    you manage: app, data, config              provider: + OS, runtime, scaling
serverless / managed AI API  you manage: code or prompts, data, access  provider: almost everything else`;
const PY_REGIONS = String.raw`# 2. Regions and availability zones: distance sets a floor on latency, and redundancy multiplies availability
def km(a, b):                                                            # great-circle distance (haversine)
    (la1, lo1), (la2, lo2) = [(math.radians(x), math.radians(y)) for x, y in (a, b)]
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))
users = (24.86, 67.01)                                                   # users in Karachi
regions = {'Mumbai': (19.08, 72.88), 'Bahrain': (26.07, 50.56), 'Frankfurt': (50.11, 8.68), 'N. Virginia': (38.95, -77.45), 'Singapore': (1.35, 103.82)}
print('region       distance   fastest round trip   typical (routes ~1.5x longer)')
for r, c in regions.items():
    d = km(users, c); rtt = 2 * d / 200                                  # light in fibre: about 200 km per ms
    print('%-12s %6.0f km   %8.1f ms %16.0f ms' % (r, d, rtt, rtt * 1.5))
print('an LLM answer takes 1-10 s to generate, so 100 ms of distance matters less than data rules and GPU availability')

def serial(*a): return math.prod(a)
def parallel(a, n): return 1 - (1 - a) ** n
mins = 30 * 24 * 60
for name, a in [('one zone (99.5%)', 0.995), ('two zones, either can serve', parallel(0.995, 2)), ('three zones', parallel(0.995, 3)),
                ('chain: LB x app x DB x LLM API', serial(0.9999, 0.9995, 0.9995, 0.999))]:
    print('%-30s availability %9.5f%%, down about %6.1f min a month' % (name, 100 * a, (1 - a) * mins))
print('(zones fail independently here; a shared dependency such as one database breaks that)')`;
const OUT_REGIONS = String.raw`region       distance   fastest round trip   typical (routes ~1.5x longer)
Mumbai          883 km        8.8 ms               13 ms
Bahrain        1656 km       16.6 ms               25 ms
Frankfurt      5681 km       56.8 ms               85 ms
N. Virginia   12015 km      120.1 ms              180 ms
Singapore      4736 km       47.4 ms               71 ms
an LLM answer takes 1-10 s to generate, so 100 ms of distance matters less than data rules and GPU availability
one zone (99.5%)               availability  99.50000%, down about  216.0 min a month
two zones, either can serve    availability  99.99750%, down about    1.1 min a month
three zones                    availability  99.99999%, down about    0.0 min a month
chain: LB x app x DB x LLM API availability  99.79014%, down about   90.7 min a month
(zones fail independently here; a shared dependency such as one database breaks that)`;
const PY_COMPUTE = String.raw`# 3. Compute choices: an always-on VM vs serverless functions vs a managed model API, and what a cold start costs (measured)
import subprocess, sys, time, os
from sklearn.linear_model import LogisticRegression
import joblib, numpy as np
X = np.random.default_rng(0).normal(size=(2000, 20)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
joblib.dump(LogisticRegression(max_iter=500).fit(X, y), '/tmp/cloud-model.joblib')
COLD = "import time; t=time.perf_counter(); import joblib, numpy as np; m=joblib.load('/tmp/cloud-model.joblib'); m.predict(np.zeros((1,20))); print(time.perf_counter()-t)"
cold = [float(subprocess.run([sys.executable, '-c', COLD], capture_output=True, text=True).stdout) for _ in range(3)]
m = joblib.load('/tmp/cloud-model.joblib'); t = time.perf_counter()
for _ in range(1000): m.predict(np.zeros((1, 20)))
warm = (time.perf_counter() - t) / 1000
print('cold start (new process: import + load model + 1 prediction): %.2f s median; warm prediction: %.2f ms' % (sorted(cold)[1], warm * 1000))

VM_HOUR = 22.0                                                            # example rupees an hour for a 2-vCPU VM
FN_REQ, FN_GBS, GB, SECS = 0.000056, 0.00467, 1.0, 0.12                   # example serverless prices; 1 GB, 120 ms per call
API_PER_1K_TOKENS, TOKENS = 0.25, 800                                     # example managed model API price
vm_month = VM_HOUR * 730
fn_call = FN_REQ + FN_GBS * GB * SECS
print('example prices: VM always on %s rupees a month; serverless %.5f rupees a call; model API %.2f rupees a call' % (f'{vm_month:,.0f}', fn_call, API_PER_1K_TOKENS * TOKENS / 1000))
for per_month in (100_000, 10_000_000, 100_000_000):
    print('  %11s calls: VM %9s | serverless %9s | model API %11s' % (f'{per_month:,}', f'{vm_month:,.0f}', f'{per_month * fn_call:,.0f}', f'{per_month * API_PER_1K_TOKENS * TOKENS / 1000:,.0f}'))
print('serverless is cheaper below %s calls a month (about %.1f a second on average)' % (f'{vm_month / fn_call:,.0f}', vm_month / fn_call / (730 * 3600)))`;
const OUT_COMPUTE = String.raw`cold start (new process: import + load model + 1 prediction): 0.69 s median; warm prediction: 0.09 ms
example prices: VM always on 16,060 rupees a month; serverless 0.00062 rupees a call; model API 0.20 rupees a call
      100,000 calls: VM    16,060 | serverless        62 | model API      20,000
   10,000,000 calls: VM    16,060 | serverless     6,164 | model API   2,000,000
  100,000,000 calls: VM    16,060 | serverless    61,640 | model API  20,000,000
serverless is cheaper below 26,054,510 calls a month (about 9.9 a second on average)`;
const PY_STORAGE = String.raw`# 4. Object storage through the S3 API (real boto3 calls against moto, a local stand-in for the service)
import boto3, urllib.request
from botocore.config import Config
from moto.server import ThreadedMotoServer
srv = ThreadedMotoServer(port=5055, verbose=False); srv.start()
s3 = boto3.client('s3', endpoint_url='http://127.0.0.1:5055', region_name='us-east-1',
                  aws_access_key_id='test', aws_secret_access_key='test',          # fake keys for the local stand-in
                  config=Config(signature_version='s3v4'))
s3.create_bucket(Bucket='acme-models')
s3.put_bucket_versioning(Bucket='acme-models', VersioningConfiguration={'Status': 'Enabled'})
v1 = s3.put_object(Bucket='acme-models', Key='fraud/model.joblib', Body=open('/tmp/cloud-model.joblib', 'rb').read(), Metadata={'auc': '0.91', 'git': 'a1f80b9'})
v2 = s3.put_object(Bucket='acme-models', Key='fraud/model.joblib', Body=b'a newer, broken model', Metadata={'auc': '0.62'})
vers = s3.list_object_versions(Bucket='acme-models', Prefix='fraud/')['Versions']
old = s3.get_object(Bucket='acme-models', Key='fraud/model.joblib', VersionId=v1['VersionId'])
print('2 uploads to the same key -> %d versions; the old one is still there: %d bytes, metadata %s' % (len(vers), old['ContentLength'], old['Metadata']))

url = s3.generate_presigned_url('get_object', Params={'Bucket': 'acme-models', 'Key': 'fraud/model.joblib'}, ExpiresIn=300)
body = urllib.request.urlopen(url).read()
print('presigned URL, valid 5 minutes, works with no keys: HTTP 200, %d bytes (the latest version)' % len(body))
print('  it carries: %s' % ', '.join(k.split('=')[0] for k in url.split('?')[1].split('&')))

big = os.urandom(12 * 2**20)                                             # 12 MB of stand-in weights, uploaded in 5 MB parts
mp = s3.create_multipart_upload(Bucket='acme-models', Key='llm/weights.bin')
parts = [{'PartNumber': i + 1, 'ETag': s3.upload_part(Bucket='acme-models', Key='llm/weights.bin', PartNumber=i + 1, UploadId=mp['UploadId'],
          Body=big[i * 5 * 2**20:(i + 1) * 5 * 2**20])['ETag']} for i in range(3)]
s3.complete_multipart_upload(Bucket='acme-models', Key='llm/weights.bin', UploadId=mp['UploadId'], MultipartUpload={'Parts': parts})
head = s3.head_object(Bucket='acme-models', Key='llm/weights.bin')
print('multipart upload: 3 parts -> %s bytes, ETag ends in %s (3 parts)' % (f"{head['ContentLength']:,}", head['ETag'].strip('"')[-2:]))
s3.put_bucket_lifecycle_configuration(Bucket='acme-models', LifecycleConfiguration={'Rules': [{'ID': 'old-versions', 'Status': 'Enabled',
    'Filter': {'Prefix': ''}, 'NoncurrentVersionExpiration': {'NoncurrentDays': 30}, 'Transitions': [{'Days': 90, 'StorageClass': 'GLACIER'}]}]})
rule = s3.get_bucket_lifecycle_configuration(Bucket='acme-models')['Rules'][0]
print('lifecycle rule: old versions deleted after %d days, objects to an archive class after %d days' % (rule['NoncurrentVersionExpiration']['NoncurrentDays'], rule['Transitions'][0]['Days']))`;
const OUT_STORAGE = String.raw`2 uploads to the same key -> 2 versions; the old one is still there: 1024 bytes, metadata {'auc': '0.91', 'git': 'a1f80b9'}
presigned URL, valid 5 minutes, works with no keys: HTTP 200, 21 bytes (the latest version)
  it carries: X-Amz-Algorithm, X-Amz-Credential, X-Amz-Date, X-Amz-Expires, X-Amz-SignedHeaders, X-Amz-Signature
multipart upload: 3 parts -> 12,582,912 bytes, ETag ends in -3 (3 parts)
lifecycle rule: old versions deleted after 30 days, objects to an archive class after 90 days`;
const PY_NET = String.raw`# 5. Networking: carve a private network into subnets, and decide which traffic may flow with security rules (ipaddress module)
import ipaddress
vpc = ipaddress.ip_network('10.20.0.0/16')
subs = list(vpc.subnets(new_prefix=20))
layout = {}
for i, az in enumerate(('a', 'b', 'c')):
    layout['public-' + az], layout['private-' + az] = subs[i], subs[i + 8]
print('VPC %s: %s addresses; 6 subnets of %s (a few per subnet are reserved by the provider)' % (vpc, f'{vpc.num_addresses:,}', f'{subs[0].num_addresses:,}'))
for n, s in layout.items(): print('  %-10s %s' % (n, s))
office = ipaddress.ip_network('10.20.64.0/18')
print('office network %s overlaps the VPC: %s -> a VPN or peering will not route; plan CIDRs before you connect' % (office, vpc.overlaps(office)))

GROUPS = {'lb': [('0.0.0.0/0', 443)], 'app': [('sg:lb', 8000)], 'model': [('sg:app', 8080)], 'db': [('sg:app', 5432)]}   # inbound allow rules
MEMBER = {'10.20.0.10': 'lb', '10.20.128.21': 'app', '10.20.128.40': 'model', '10.20.144.7': 'db'}
def allowed(src_ip, dst_group, port):                                    # stateful firewall: deny unless a rule allows it; replies are allowed
    for src, p in GROUPS[dst_group]:
        if p != port: continue
        if src.startswith('sg:') and MEMBER.get(src_ip) == src[3:]: return True
        if not src.startswith('sg:') and ipaddress.ip_address(src_ip) in ipaddress.ip_network(src): return True
    return False
for desc, src, grp, port in [('internet -> load balancer :443', '203.0.113.9', 'lb', 443), ('internet -> app :8000 directly', '203.0.113.9', 'app', 8000),
                             ('load balancer -> app :8000', '10.20.0.10', 'app', 8000), ('app -> model server :8080', '10.20.128.21', 'model', 8080),
                             ('load balancer -> database :5432', '10.20.0.10', 'db', 5432), ('app -> database :5432', '10.20.128.21', 'db', 5432)]:
    print('  %-34s %s' % (desc, 'allowed' if allowed(src, grp, port) else 'denied'))
print('private subnets reach an outside LLM API through a NAT gateway; traffic leaving the cloud is billed per GB')`;
const OUT_NET = String.raw`VPC 10.20.0.0/16: 65,536 addresses; 6 subnets of 4,096 (a few per subnet are reserved by the provider)
  public-a   10.20.0.0/20
  private-a  10.20.128.0/20
  public-b   10.20.16.0/20
  private-b  10.20.144.0/20
  public-c   10.20.32.0/20
  private-c  10.20.160.0/20
office network 10.20.64.0/18 overlaps the VPC: True -> a VPN or peering will not route; plan CIDRs before you connect
  internet -> load balancer :443     allowed
  internet -> app :8000 directly     denied
  load balancer -> app :8000         allowed
  app -> model server :8080          allowed
  load balancer -> database :5432    denied
  app -> database :5432              allowed
private subnets reach an outside LLM API through a NAT gateway; traffic leaving the cloud is billed per GB`;
const PY_IAM = String.raw`# 6. Identity and access: how a policy decides (explicit deny > allow > default deny), and short-lived role credentials
import datetime, fnmatch, json
TRAIN_ROLE = {'Version': '2012-10-17', 'Statement': [
    {'Effect': 'Allow', 'Action': ['s3:GetObject', 's3:ListBucket'], 'Resource': ['arn:aws:s3:::acme-data', 'arn:aws:s3:::acme-data/datasets/*']},
    {'Effect': 'Allow', 'Action': ['s3:PutObject'], 'Resource': ['arn:aws:s3:::acme-models/runs/*']},
    {'Effect': 'Deny', 'Action': ['s3:Delete*'], 'Resource': ['*']}]}
ADMIN_LIKE = {'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Action': ['s3:*'], 'Resource': ['*']}]}
def decide(policy, action, resource):
    hits = [s['Effect'] for s in policy['Statement']
            if any(fnmatch.fnmatchcase(action, a) for a in s['Action']) and any(fnmatch.fnmatchcase(resource, r) for r in s['Resource'])]
    return 'explicit deny' if 'Deny' in hits else 'allow' if 'Allow' in hits else 'default deny'
REQS = [('s3:GetObject', 'arn:aws:s3:::acme-data/datasets/2026-12/train.parquet'), ('s3:GetObject', 'arn:aws:s3:::acme-data/hr/salaries.csv'),
        ('s3:PutObject', 'arn:aws:s3:::acme-models/runs/42/model.joblib'), ('s3:PutObject', 'arn:aws:s3:::acme-models/prod/model.joblib'),
        ('s3:DeleteObject', 'arn:aws:s3:::acme-data/datasets/2026-12/train.parquet')]
print('%-16s %-52s %-14s %s' % ('action', 'resource', 'training role', 's3:* on *'))
for a, r in REQS:
    print('%-16s %-52s %-14s %s' % (a, r.replace('arn:aws:s3:::', ''), decide(TRAIN_ROLE, a, r), decide(ADMIN_LIKE, a, r)))

sts = boto3.client('sts', endpoint_url='http://127.0.0.1:5055', region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test')
iam = boto3.client('iam', endpoint_url='http://127.0.0.1:5055', region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test')
role = iam.create_role(RoleName='training-job', AssumeRolePolicyDocument=json.dumps({'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Principal': {'Service': 'batch.amazonaws.com'}, 'Action': 'sts:AssumeRole'}]}))
iam.put_role_policy(RoleName='training-job', PolicyName='train', PolicyDocument=json.dumps(TRAIN_ROLE))
creds = sts.assume_role(RoleArn=role['Role']['Arn'], RoleSessionName='run-42', DurationSeconds=3600)['Credentials']
life = (creds['Expiration'] - datetime.datetime.now(datetime.timezone.utc)).total_seconds() / 60
print('assumed role training-job: temporary key %s..., session token %d chars, expires in %.0f min' % (creds['AccessKeyId'][:4], len(creds['SessionToken']), life))`;
const OUT_IAM = String.raw`action           resource                                             training role  s3:* on *
s3:GetObject     acme-data/datasets/2026-12/train.parquet             allow          allow
s3:GetObject     acme-data/hr/salaries.csv                            default deny   allow
s3:PutObject     acme-models/runs/42/model.joblib                     allow          allow
s3:PutObject     acme-models/prod/model.joblib                        default deny   allow
s3:DeleteObject  acme-data/datasets/2026-12/train.parquet             explicit deny  allow
assumed role training-job: temporary key ASIA..., session token 356 chars, expires in 60 min`;
const PY_IAC = String.raw`# 7. Infrastructure as code: compare the code with the recorded state, then plan creates, updates, replacements and deletes
FORCES_NEW = {'bucket': {'name', 'region'}, 'gpu_pool': {'gpu_type', 'zone'}, 'endpoint': {'name'}}   # changing these rebuilds the resource
state = {'bucket.models': {'type': 'bucket', 'name': 'acme-models', 'region': 'me-central-1', 'versioning': False},
         'gpu_pool.inference': {'type': 'gpu_pool', 'gpu_type': 'l4', 'zone': 'a', 'min': 1, 'max': 4},
         'endpoint.chat': {'type': 'endpoint', 'name': 'chat-v1', 'pool': 'inference'},
         'vm.old_notebook': {'type': 'vm', 'size': 'large'}}
code = {'bucket.models': {'type': 'bucket', 'name': 'acme-models', 'region': 'me-central-1', 'versioning': True},
        'gpu_pool.inference': {'type': 'gpu_pool', 'gpu_type': 'l40s', 'zone': 'a', 'min': 1, 'max': 6},
        'endpoint.chat': {'type': 'endpoint', 'name': 'chat-v1', 'pool': 'inference'},
        'queue.batch': {'type': 'queue', 'retention_days': 4}}
def plan(code, state):
    out = []
    for k in sorted(set(code) | set(state)):
        c, s = code.get(k), state.get(k)
        if s is None: out.append(('+', k, 'create'))
        elif c is None: out.append(('-', k, 'destroy'))
        elif c != s:
            changed = sorted(a for a in set(c) | set(s) if c.get(a) != s.get(a))
            out.append(('-/+' if set(changed) & FORCES_NEW.get(c['type'], set()) else '~', k, ', '.join('%s: %s -> %s' % (a, s.get(a), c.get(a)) for a in changed)))
    return out
p = plan(code, state)
for sym, k, what in p: print('  %-3s %-20s %s' % (sym, k, what))
print('Plan: %d to add, %d to change, %d to destroy (a replace counts as add + destroy)' % (
      sum(s in ('+', '-/+') for s, _, _ in p), sum(s == '~' for s, _, _ in p), sum(s in ('-', '-/+') for s, _, _ in p)))
state = {k: dict(v) for k, v in code.items()}                             # apply: state now matches the code
print('after apply, plan again: %d changes' % len(plan(code, state)))
state['gpu_pool.inference']['max'] = 20                                   # someone raises the limit by hand in the console (drift)
print('after a manual console edit, the next plan undoes it: %s' % ' '.join(plan(code, state)[0]))`;
const OUT_IAC = String.raw`  ~   bucket.models        versioning: False -> True
  -/+ gpu_pool.inference   gpu_type: l4 -> l40s, max: 4 -> 6
  +   queue.batch          create
  -   vm.old_notebook      destroy
Plan: 2 to add, 1 to change, 2 to destroy (a replace counts as add + destroy)
after apply, plan again: 0 changes
after a manual console edit, the next plan undoes it: ~ gpu_pool.inference max: 20 -> 6`;
const PY_COST = String.raw`# 8. Cost: on-demand, committed and spot prices, and training on spot machines with checkpoints (Monte Carlo, example prices)
ON_DEMAND, COMMIT_1Y, SPOT = 290, 190, 95                                  # example rupees per GPU-hour
rng = np.random.default_rng(8)
def train_on_spot(work_h=20, ckpt_every_h=None, interrupt_per_h=0.08, restart_h=0.25, ckpt_cost_h=0.02):
    done, wall = 0.0, 0.0
    while done < work_h:
        up = rng.exponential(1 / interrupt_per_h)                          # hours until the machine is taken back
        need = work_h - done
        if ckpt_every_h is None:
            if up >= need: wall += need; done = work_h
            else: wall += up + restart_h; done = 0.0                       # no checkpoint: start over
        else:
            seg = ckpt_every_h + ckpt_cost_h
            if up >= need / ckpt_every_h * seg: wall += need / ckpt_every_h * seg; done = work_h
            else:
                kept = math.floor(up / seg) * ckpt_every_h                  # progress saved at the last checkpoint
                wall += up + restart_h; done += kept
    return wall
for name, ck in [('spot, no checkpoints', None), ('spot, checkpoint every 30 min', 0.5)]:
    walls = [train_on_spot(ckpt_every_h=ck) for _ in range(2000)]
    print('%-30s median %5.1f h, worst 5%% %6.1f h, median cost %6s rupees' % (name, np.median(walls), np.percentile(walls, 95), f'{np.median(walls) * SPOT:,.0f}'))
print('%-30s        %5.1f h,                  cost %6s rupees' % ('on-demand', 20, f'{20 * ON_DEMAND:,.0f}'))
print('a 1-year commitment at %d instead of %d saves %.0f%%, but you pay for every hour, used or not' % (COMMIT_1Y, ON_DEMAND, 100 * (1 - COMMIT_1Y / ON_DEMAND)))

bills = [('gpu inference', 'team=chat', 182_000), ('gpu training', 'team=search', 96_000), ('storage', 'team=search', 11_500),
         ('egress 2 TB', 'team=chat', 2048 * 25), ('idle notebooks', '(no tag)', 64_000)]   # example: 25 rupees per GB out
by_tag = {}
for _, tag, amt in bills: by_tag[tag] = by_tag.get(tag, 0) + amt
print('monthly bill by tag:', ', '.join('%s %s' % (t, f'{a:,}') for t, a in sorted(by_tag.items(), key=lambda x: -x[1])))`;
const OUT_COST = String.raw`spot, no checkpoints           median  38.6 h, worst 5%  124.0 h, median cost  3,669 rupees
spot, checkpoint every 30 min  median  21.5 h, worst 5%   22.9 h, median cost  2,046 rupees
on-demand                              20.0 h,                  cost  5,800 rupees
a 1-year commitment at 190 instead of 290 saves 34%, but you pay for every hour, used or not
monthly bill by tag: team=chat 233,200, team=search 107,500, (no tag) 64,000`;
const PY_QUEUE = String.raw`# 9. Managed queues for AI jobs: at-least-once delivery, visibility timeouts and a dead-letter queue (boto3 SQS against moto)
sqs = boto3.client('sqs', endpoint_url='http://127.0.0.1:5055', region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test')
dlq = sqs.create_queue(QueueName='embed-jobs-dlq')['QueueUrl']
dlq_arn = sqs.get_queue_attributes(QueueUrl=dlq, AttributeNames=['QueueArn'])['Attributes']['QueueArn']
q = sqs.create_queue(QueueName='embed-jobs', Attributes={'VisibilityTimeout': '1',
     'RedrivePolicy': json.dumps({'deadLetterTargetArn': dlq_arn, 'maxReceiveCount': '3'})})['QueueUrl']
for doc in ('handbook.pdf', 'pricing.pdf', 'broken.pdf'):
    sqs.send_message(QueueUrl=q, MessageBody=json.dumps({'doc': doc}))
log, done = [], []
for rnd in range(5):                                                      # a worker polling the queue
    msgs = sqs.receive_message(QueueUrl=q, MaxNumberOfMessages=10, AttributeNames=['ApproximateReceiveCount'], WaitTimeSeconds=1).get('Messages', [])
    for m in msgs:
        doc, n = json.loads(m['Body'])['doc'], m['Attributes']['ApproximateReceiveCount']
        if doc == 'broken.pdf' or (doc == 'pricing.pdf' and n == '1'):     # pricing: the worker crashes once; broken: always fails
            log.append('%s try %s failed' % (doc, n)); continue           # not deleted -> visible again after the timeout
        done.append(doc); log.append('%s try %s ok' % (doc, n))
        sqs.delete_message(QueueUrl=q, ReceiptHandle=m['ReceiptHandle'])   # delete only after the work is saved
    time.sleep(1.1)
print(', '.join(log))
left = sqs.get_queue_attributes(QueueUrl=q, AttributeNames=['ApproximateNumberOfMessages'])['Attributes']['ApproximateNumberOfMessages']
dead = [json.loads(m['Body'])['doc'] for m in sqs.receive_message(QueueUrl=dlq, MaxNumberOfMessages=10).get('Messages', [])]
print('done: %s; still queued: %s; dead-letter queue: %s' % (done, left, dead))
print('the queue length is the scaling signal: 0 messages -> 0 GPU workers, a backlog -> add workers')`;
const OUT_QUEUE = String.raw`handbook.pdf try 1 ok, pricing.pdf try 1 failed, broken.pdf try 1 failed, pricing.pdf try 2 ok, broken.pdf try 2 failed, broken.pdf try 3 failed
done: ['handbook.pdf', 'pricing.pdf']; still queued: 0; dead-letter queue: ['broken.pdf']
the queue length is the scaling signal: 0 messages -> 0 GPU workers, a backlog -> add workers`;
const PY_REVIEW = String.raw`# 10. A design review against the usual cloud pillars, plus backups measured as RPO and RTO
PILLARS = [('reliability', 'multi_zone', 'runs in 2+ zones'), ('reliability', 'backups', 'tested backups with a known RPO'),
           ('security', 'least_privilege', 'roles with least privilege, no long-lived keys'), ('security', 'private_net', 'model and DB in private subnets'),
           ('security', 'encryption', 'encryption at rest and in transit'), ('cost', 'budgets', 'budgets, alerts and tags'),
           ('cost', 'right_pricing', 'spot or commitments where they fit'), ('operations', 'iac', 'everything in infrastructure as code'),
           ('operations', 'observability', 'metrics, traces, logs and SLOs'), ('performance', 'autoscale', 'scales on the right signal')]
first_try = {'multi_zone': False, 'backups': False, 'least_privilege': False, 'private_net': False, 'encryption': True, 'budgets': False,
             'right_pricing': False, 'iac': False, 'observability': True, 'autoscale': True}
reviewed = dict.fromkeys(first_try, True)
for name, d in [('first design', first_try), ('after review', reviewed)]:
    miss = [txt for _, key, txt in PILLARS if not d[key]]
    print('%-13s passes %d of %d%s' % (name, len(PILLARS) - len(miss), len(PILLARS), (': missing ' + '; '.join(miss)) if miss else ''))
for plan, rpo_h, rto_h in [('nightly snapshot, restore by hand', 24, 6), ('point-in-time recovery + runbook', 5 / 60, 1), ('second zone replica, automatic failover', 0, 2 / 60)]:
    print('  %-40s worst data loss (RPO) %6s, time to recover (RTO) %s' % (plan, '%g h' % rpo_h if rpo_h >= 1 else '%g min' % round(rpo_h * 60), '%g h' % rto_h if rto_h >= 1 else '%g min' % round(rto_h * 60)))
srv.stop()`;
const OUT_REVIEW = String.raw`first design  passes 3 of 10: missing runs in 2+ zones; tested backups with a known RPO; roles with least privilege, no long-lived keys; model and DB in private subnets; budgets, alerts and tags; spot or commitments where they fit; everything in infrastructure as code
after review  passes 10 of 10
  nightly snapshot, restore by hand        worst data loss (RPO)   24 h, time to recover (RTO) 6 h
  point-in-time recovery + runbook         worst data loss (RPO)  5 min, time to recover (RTO) 1 h
  second zone replica, automatic failover  worst data loss (RPO)  0 min, time to recover (RTO) 2 min`;
const CLOUD_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Availability: each zone is 99.9% available. What is the availability with 2 zones that can each serve alone?
#     Then put it in a chain with a database at 99.95% and an LLM API at 99.9%. Minutes down in a 30-day month?
two = 1 - 0.001 ** 2
chain = two * 0.9995 * 0.999
print(f'P1 two zones {two:.6%}; chain {chain:.4%}, about {(1 - chain) * 30 * 24 * 60:.0f} minutes down a month')

# P2. Break-even: a VM costs 16,060 rupees a month; a serverless call costs 0.00062 rupees.
#     How many calls a month before the VM is cheaper? How many per second on average?
calls = 16060 / 0.00062
print(f'P2 {calls:,.0f} calls a month, about {calls / (30 * 24 * 3600):.1f} a second')

# P3. CIDR: a VPC is 10.0.0.0/16. How many /24 subnets fit, and how many addresses does each have?
print(f'P3 {2 ** (24 - 16)} subnets of {2 ** (32 - 24)} addresses (a few reserved in each)')

# P4. Spot: on-demand 290, spot 95 rupees per GPU-hour. A 20-hour job on spot with checkpoints takes 21.5 hours.
#     What does each cost, and what share is saved?
od, sp = 20 * 290, 21.5 * 95
print(f'P4 on-demand {od:,.0f} rupees, spot {sp:,.0f} rupees: {1 - sp / od:.0%} saved')

# P5. Latency floor: light in fibre covers about 200 km per millisecond. What is the fastest possible round trip
#     to a region 5,700 km away? If the model takes 2.5 s to answer, what share of the wait is distance?
rtt = 2 * 5700 / 200
print(f'P5 at least {rtt:.0f} ms; {rtt / 1000 / (2.5 + rtt / 1000):.1%} of a 2.5 s answer')`;
const CLOUD_OUT_PRACTICE = String.raw`P1 two zones 99.999900%; chain 99.8500%, about 65 minutes down a month
P2 25,903,226 calls a month, about 10.0 a second
P3 256 subnets of 256 addresses (a few reserved in each)
P4 on-demand 5,800 rupees, spot 2,042 rupees: 65% saved
P5 at least 57 ms; 2.2% of a 2.5 s answer`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['renting vs owning', PY_RENT],
  ['regions and zones', PY_REGIONS],
  ['compute choices', PY_COMPUTE],
  ['object storage', PY_STORAGE],
  ['networking', PY_NET],
  ['identity and access', PY_IAM],
  ['infrastructure as code', PY_IAC],
  ['cost and spot', PY_COST],
  ['managed queues', PY_QUEUE],
  ['design review', PY_REVIEW],
  ['practice: solutions', CLOUD_PY_PRACTICE],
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

const CLOUD_QA = [
  card('1. Why do teams move AI workloads to the cloud, and when does owning hardware win?', 'Renting turns a large upfront purchase into a bill you can scale up and down, and you get GPUs, managed services and many regions on demand. Owning only wins when the hardware stays busy: in step 1, with example prices, an owned GPU server cost 111,667 rupees a month even when idle and beat on-demand renting only above 68% utilisation for three years; it never beat spot. Explain IaaS, PaaS and serverless by who manages what (the shared responsibility model).'),
  card('2. What are regions and availability zones, and how do you design for availability?', 'A region is a geographic area; zones are separate data centres inside it with their own power and network. Run in two or more zones so one failure does not stop you (step 2): one zone at 99.5% meant about 216 minutes down a month; two zones that can each serve meant about 1.1. A chain of dependencies multiplies: LB x app x DB x LLM API came to 99.79%, about 91 minutes. Distance sets a latency floor (Karachi to N. Virginia at least 120 ms), which matters less than data rules for slow LLM answers.'),
  card('3. VM, containers or serverless for a model?', 'VMs and managed containers suit steady traffic and large models kept in memory; serverless suits spiky, light work and charges per call but has cold starts. In step 3 a cold start (new process, import, load model) took 0.69 s against 0.09 ms for a warm prediction. With example prices, serverless was cheaper below about 26 million calls a month (about 10 a second), and a managed model API priced per token is a different trade: no servers, but cost grows with every token.'),
  card('4. How do you store models and datasets in the cloud?', 'In object storage through the S3 API (also offered by MinIO, R2 and others): versioning keeps old models after an overwrite, presigned URLs give temporary access without keys, multipart upload handles large files, and lifecycle rules delete or archive old versions (step 4). The old model stayed readable with its metadata after a broken one replaced it; a presigned URL signed with SigV4 worked for 5 minutes; 12 MB went up in 3 parts. Use block storage for disks and file storage for shared folders.'),
  card('5. How do you lay out a cloud network for an AI service?', 'A VPC with public subnets for load balancers and private subnets for apps, model servers and databases, in each zone, with security rules that allow only the needed flows (step 5). The internet reached only the load balancer on 443; the app accepted 8000 only from the load balancer; the database accepted 5432 only from the app. Plan CIDRs so they never overlap other networks (the office /18 overlapped here), and remember NAT and data leaving the cloud are billed.'),
  card('6. How does cloud access control work?', 'Policies allow or deny actions on resources; an explicit deny beats any allow, and anything not allowed is denied by default (step 6). The training role could read datasets and write run outputs, but not read HR files, write to prod models or delete anything, while s3:* on * allowed all five requests. Workloads should assume roles and get temporary credentials (here 60 minutes, keys starting ASIA) instead of long-lived keys in code or env files.'),
  card('7. What is infrastructure as code and why use it?', 'You describe resources in code, keep it in git, and a tool such as Terraform or Pulumi compares it with the recorded state and plans changes (step 7). The plan showed one in-place update (versioning), one replacement because the GPU type changed, one create and one destroy: 2 to add, 1 to change, 2 to destroy. After apply the plan was empty; a manual console edit (drift) showed up in the next plan, which would undo it. Review plans in pull requests, and watch for replacements.'),
  card('8. How do you control cloud cost for AI?', 'Pick the pricing model per workload: on-demand for spiky serving, commitments for steady baselines (34% off in the example, paid whether used or not), spot for interruptible work with checkpoints (step 8). A 20-hour training job on spot without checkpoints had a median of 38.6 hours and a worst 5% of 124; with 30-minute checkpoints, 21.5 hours and 2,046 rupees against 5,800 on demand. Tag everything: 64,000 rupees of idle notebooks had no owner tag.'),
  card('9. How would you run asynchronous AI jobs on the cloud?', 'Put jobs on a managed queue and let workers pull them: delivery is at least once, a message becomes visible again if a worker dies before deleting it, and after a set number of receives it moves to a dead-letter queue (step 9). pricing.pdf failed once and succeeded on retry; broken.pdf went to the dead-letter queue after 3 tries. Delete only after the result is saved, make jobs idempotent, and scale GPU workers on queue length, down to zero when empty.'),
  card('10. How do you review a cloud design?', 'Walk the pillars: reliability (zones, tested backups with a known RPO and RTO), security (least privilege, private networks, encryption), cost (budgets, tags, the right pricing), operations (infrastructure as code, observability) and performance (scaling on the right signal) (step 10). The first design passed 3 of 10. Backups differ hugely: a nightly snapshot can lose 24 hours and take 6 to restore; point-in-time recovery loses about 5 minutes; a replica in a second zone recovers in about 2 minutes.'),
];

const CLOUD_PRACTICE_CARDS = [
  card('P1. Availability', 'Zones are 99.9% each. What is the availability with two zones that can each serve, and with a 99.95% database and a 99.9% LLM API in the chain? Minutes down a month?'),
  card('P2. Break-even', 'A VM costs 16,060 rupees a month and a serverless call 0.00062 rupees. Above how many calls a month is the VM cheaper, and how many a second is that?'),
  card('P3. CIDR', 'A VPC is 10.0.0.0/16. How many /24 subnets fit, and how many addresses does each one have?'),
  card('P4. Spot', 'On-demand 290 and spot 95 rupees per GPU-hour. A 20-hour job takes 21.5 hours on spot with checkpoints. What does each cost, and what share is saved?'),
  card('P5. Latency floor', 'Light in fibre covers about 200 km per ms. What is the fastest round trip to a region 5,700 km away, and what share of a 2.5 s model answer is that?'),
  card('Say it out loud', 'In one minute: “Design the cloud setup for a RAG chatbot used by a few thousand people. Where does each part run and how do you keep it safe and affordable?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-cloud-computing',
  code,
  factsTitle: 'Cloud Computing',
  factsFoot: 'The cloud rents you compute, storage and managed services by the hour or the call. Choose regions for data rules and availability, spread across zones, pick VMs, containers or serverless by traffic shape, keep models in versioned object storage, put services in private subnets with narrow rules, grant least privilege through roles, describe everything as code, and match pricing (on-demand, committed, spot) to each workload.',
  steps: [
  {
    label: 'Renting vs owning',
    title: 'What the cloud changes: renting by the hour, and the utilisation at which owning a GPU server pays off',
    kind: 'Concept',
    body: [
      '<strong>Cloud computing</strong> means renting servers, storage, networks and ready-made services from a provider, paying for what you use, instead of buying and running hardware. For AI that matters because GPUs are expensive, demand is spiky, and new hardware arrives every year.',
      'With example prices, an owned one-GPU server cost <strong>111,667 rupees</strong> a month (hardware over 3 years, hosting and admin) before electricity, busy or idle. Renting on demand cost 21,170 rupees at 10% use and 169,360 at 80%. Owning only beat on-demand above <strong>68%</strong> utilisation, every month for 3 years, and never beat spot prices.',
      'Service models differ in who manages what: <strong>IaaS</strong> gives you virtual machines and you run the OS and app; <strong>PaaS</strong> and managed containers also run the OS and scaling; <strong>serverless</strong> and managed AI APIs leave you only code, prompts, data and access. This split is the <strong>shared responsibility model</strong>.',
    ],
    example: { title: 'Rent when', steps: [
      'Demand is spiky or unknown',
      'You need GPUs for weeks, not years',
      'You want managed services',
      'Own when busy above ~70% for years',
    ] },
    note: { title: 'In practice', text: 'Your security duties never move to the provider: who can access what, your data, and your app’s code are always yours. Most breaches in the cloud come from misconfigured access, not from the provider.' },
    plain: [
      { term: 'IaaS', means: 'Rented virtual machines.', everyday: 'Renting an empty flat.', ai: 'GPU VM.' },
      { term: 'PaaS', means: 'Managed platform for your app.', everyday: 'A serviced flat.', ai: 'Managed containers.' },
      { term: 'shared responsibility', means: 'Provider runs the base, you secure your part.', everyday: 'Landlord fixes the roof, you lock the door.', ai: 'Access and data are yours.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Owned server', value: '111,667 rupees a month' },
      { label: 'Rent at 10% use', value: '21,170 rupees' },
      { label: 'Owning wins above', value: '68% utilisation', hot: true },
      { label: 'Prices', value: 'examples' },
    ],
    view: () => row(
      table({ title: 'monthly cost in rupees (example prices)', cols: ['own', 'on-demand', 'spot'],
        rows: [['116,485', '21,170', '6,935'], ['135,757', '105,850', '34,675'], ['150,211', '169,360', '55,480']],
        lead: (i) => ['10% busy', '50% busy', '80% busy'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_RENT, 'python', 'rent_vs_own.py'), output(OUT_RENT, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Regions and zones',
    title: 'Regions and zones: distance sets a floor on latency, and redundancy multiplies availability',
    kind: 'Step',
    body: [
      'A <strong>region</strong> is a geographic area with its own data centres; an <strong>availability zone</strong> is one or more separate data centres inside it, with their own power and network. You choose regions for laws on where data may live, latency, price and which GPUs are offered.',
      'Light in fibre covers about 200 km per millisecond, so from Karachi the fastest possible round trip was <strong>8.8 ms</strong> to Mumbai and <strong>120 ms</strong> to N. Virginia; real routes are longer. An LLM answer takes 1-10 s anyway, so for chat the region decision is usually about data rules and GPU supply.',
      'Availability multiplies. One zone at 99.5% is down about <strong>216 minutes</strong> a month; two zones that can each serve, about <strong>1.1</strong>. A chain of dependencies multiplies the other way: load balancer × app × database × LLM API came to 99.79%, about 91 minutes, worse than any single part.',
    ],
    example: { title: 'Choosing a region', steps: [
      'Where may the data live?',
      'Which GPUs and services are offered?',
      'Latency to users',
      'Price and a second region for disasters',
    ] },
    note: { title: 'In practice', text: 'Zones only help if every part runs in more than one. A single database in one zone is a shared failure point that breaks the independence the maths assumes.' },
    plain: [
      { term: 'region', means: 'A geographic area of data centres.', everyday: 'A city.', ai: 'Mumbai, Bahrain.' },
      { term: 'availability zone', means: 'Separate data centre in a region.', everyday: 'A different building in the city.', ai: '2+ zones.' },
      { term: 'composite availability', means: 'Total of parts in series or parallel.', everyday: 'A chain is as weak as its links.', ai: '99.79%.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Karachi to Mumbai', value: '8.8 ms minimum' },
      { label: 'Karachi to N. Virginia', value: '120 ms minimum' },
      { label: 'One zone', value: '216 min down a month' },
      { label: 'Two zones', value: '1.1 min down a month', hot: true },
    ],
    view: () => row(
      table({ title: 'availability and downtime a month', cols: ['availability', 'down'],
        rows: [['99.50000%', '216.0 min'], ['99.99750%', '1.1 min'], ['99.79014%', '90.7 min']],
        lead: (i) => ['one zone', 'two zones', 'chain of 4 services'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_REGIONS, 'python', 'regions_zones.py'), output(OUT_REGIONS, { title: 'Output', tone: (i) => (i === 8 ? 'keep' : i === 10 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Compute choices',
    title: 'Compute choices: an always-on VM, serverless functions or a managed model API, and the cost of a cold start',
    kind: 'Step',
    body: [
      'Three common ways to run inference: a <strong>VM or container</strong> that is always on, <strong>serverless functions</strong> that start per request and bill per call and memory-second, and a <strong>managed model API</strong> billed per token.',
      'Serverless has <strong>cold starts</strong>: a new process must import libraries and load the model. Measured here, that took <strong>0.69 s</strong>, while a warm prediction took <strong>0.09 ms</strong>. Large models make cold starts much worse, which is why LLMs run on always-on GPU servers.',
      'With example prices, serverless cost 62 rupees for 100,000 calls a month and stayed cheaper than a 16,060-rupee VM below about <strong>26 million</strong> calls (about 10 a second). A model API at 0.20 rupees a call needs no servers at all but grows with every token: 20 million rupees at 100 million calls.',
    ],
    example: { title: 'Rules of thumb', steps: [
      'Spiky, light model: serverless',
      'Steady traffic: VM or containers',
      'Big model: always-on GPU',
      'No ML team: managed model API',
    ] },
    note: { title: 'In practice', text: 'Many teams start with a managed model API, move steady, high-volume parts to their own servers when the bill justifies it, and keep serverless for glue code and light models.' },
    plain: [
      { term: 'serverless', means: 'Run code per request, no servers to manage.', everyday: 'A taxi instead of owning a car.', ai: '0.00062 rupees a call.' },
      { term: 'cold start', means: 'Delay to start a fresh instance.', everyday: 'Starting a cold engine.', ai: '0.69 s.' },
      { term: 'per-token pricing', means: 'Paying for text in and out.', everyday: 'Paying per word.', ai: 'Model API.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Cold start', value: '0.69 s' },
      { label: 'Warm prediction', value: '0.09 ms' },
      { label: 'Serverless cheaper below', value: '26 million calls a month', hot: true },
      { label: 'Prices', value: 'examples' },
    ],
    view: () => row(
      table({ title: 'monthly cost in rupees (example prices)', cols: ['VM', 'serverless', 'model API'],
        rows: [['16,060', '62', '20,000'], ['16,060', '6,164', '2,000,000'], ['16,060', '61,640', '20,000,000']],
        lead: (i) => ['100 thousand calls', '10 million calls', '100 million calls'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_COMPUTE, 'python', 'compute_choices.py'), output(OUT_COMPUTE, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Object storage',
    title: 'Object storage through the S3 API: versions, presigned URLs, multipart uploads and lifecycle rules',
    kind: 'Step',
    body: [
      'Models, datasets and documents live in <strong>object storage</strong>: buckets of files addressed by key, extremely durable and cheap. The <strong>S3 API</strong> is the common language, also spoken by MinIO, Cloudflare R2 and others. The code makes real boto3 calls against moto, a local stand-in.',
      'With <strong>versioning</strong> on, uploading a broken model over the good one kept both: the old version was still readable, with its metadata (auc 0.91, git a1f80b9). A <strong>presigned URL</strong>, signed with SigV4 and valid 5 minutes, let a client download with no keys at all.',
      'Large weights go up in parts: <strong>multipart upload</strong> sent 12 MB in 3 parts, and the ETag ends in -3. A <strong>lifecycle rule</strong> deletes old versions after 30 days and moves objects to an archive class after 90.',
    ],
    example: { title: 'Storage types', steps: [
      'Object: models, data, files',
      'Block: a VM’s disk',
      'File: shared folders',
      'Database: structured rows',
    ] },
    note: { title: 'In practice', text: 'From a MERN app, presigned URLs are how browsers upload or download files directly from storage without passing through your server. Keep buckets private and give access through roles and presigned URLs only.' },
    plain: [
      { term: 'bucket', means: 'A container for objects.', everyday: 'A labelled storage unit.', ai: 'acme-models.' },
      { term: 'presigned URL', means: 'A link that grants temporary access.', everyday: 'A day pass.', ai: 'Valid 5 minutes.' },
      { term: 'lifecycle rule', means: 'Automatic delete or archive.', everyday: 'Shredding old files on schedule.', ai: '30 and 90 days.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Versions after overwrite', value: '2' },
      { label: 'Presigned URL', value: 'HTTP 200, no keys', hot: true },
      { label: 'Multipart', value: '3 parts, 12,582,912 bytes' },
      { label: 'Old versions deleted', value: 'after 30 days' },
    ],
    view: () => row(
      table({ title: 'what each feature gives', cols: ['use'],
        rows: [['roll back a bad model'], ['browser downloads without keys'], ['upload multi-GB weights'], ['control storage cost']],
        lead: (i) => ['versioning', 'presigned URL', 'multipart upload', 'lifecycle rule'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_STORAGE, 'python', 'object_storage.py'), output(OUT_STORAGE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Networking',
    title: 'Networking: carve a private network into subnets, and let only the needed traffic through',
    kind: 'Step',
    body: [
      'A <strong>VPC</strong> (virtual private cloud) is your private network in the cloud. 10.20.0.0/16 holds 65,536 addresses, split here into six /20 <strong>subnets</strong> of 4,096: a public and a private one in each of three zones. Load balancers sit in public subnets; apps, model servers and databases in private ones.',
      '<strong>Security rules</strong> deny everything unless allowed, and replies to allowed traffic are let back automatically. The internet reached only the load balancer on 443; calling the app on 8000 directly was <strong>denied</strong>; the database accepted 5432 from the app but not from the load balancer.',
      'An office network of 10.20.64.0/18 <strong>overlapped</strong> the VPC, so a VPN or peering between them would not route. Plan address ranges before connecting networks. Private subnets reach an outside LLM API through a NAT gateway, and data leaving the cloud is billed per GB.',
    ],
    example: { title: 'A typical layout', steps: [
      'Public subnets: load balancer',
      'Private subnets: app, model, DB',
      'Rules by group, not by IP',
      'NAT for outbound calls',
    ] },
    note: { title: 'In practice', text: 'Reference other groups in rules (allow from the app’s group) instead of IP addresses, which change as instances scale. Private endpoints let you reach storage and model APIs without going over the internet.' },
    plain: [
      { term: 'VPC', means: 'Your private cloud network.', everyday: 'A gated compound.', ai: '10.20.0.0/16.' },
      { term: 'subnet', means: 'A slice of addresses in one zone.', everyday: 'A street in the compound.', ai: '/20, 4,096 addresses.' },
      { term: 'security group', means: 'Allow rules around instances.', everyday: 'A guard with a guest list.', ai: 'Only LB -> app.' },
    ],
    lines: part(5),
    facts: [
      { label: 'VPC addresses', value: '65,536' },
      { label: 'Subnets', value: '6 x /20' },
      { label: 'Internet -> app directly', value: 'denied', hot: true },
      { label: 'Office range overlaps', value: 'yes' },
    ],
    view: () => row(
      table({ title: 'which flows are allowed', cols: ['port', 'result'],
        rows: [['443', 'allowed'], ['8000', 'denied'], ['8000', 'allowed'], ['5432', 'denied'], ['5432', 'allowed']],
        lead: (i) => ['internet -> LB', 'internet -> app', 'LB -> app', 'LB -> database', 'app -> database'][i], rowTone: (i) => (i === 1 || i === 3 ? 'drop' : '') }),
      col(codeBox(PY_NET, 'python', 'vpc_network.py'), output(OUT_NET, { title: 'Output', tone: (i) => (i === 7 ? 'hot' : i === 9 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Identity and access',
    title: 'Identity and access: explicit deny beats allow, everything else is denied, and roles give short-lived keys',
    kind: 'Step',
    body: [
      'Every cloud call is checked against <strong>policies</strong>: which actions on which resources a user or service may do. The rule order is simple: an <strong>explicit deny</strong> wins, then an <strong>allow</strong>, and anything not allowed is <strong>denied by default</strong>.',
      'The training job’s role could read datasets and write run outputs. Reading hr/salaries.csv and writing to models/prod were default denies; deleting a dataset hit an explicit deny. A lazy “s3:* on *” policy allowed all five requests, including the delete. That gap is what least privilege closes.',
      'Workloads should not hold long-lived keys. They <strong>assume a role</strong> and receive temporary credentials: here a key starting ASIA, a 356-character session token, expiring in <strong>60 minutes</strong>. The stand-in even rejected a policy without Version 2012-10-17, as the real service does.',
    ],
    example: { title: 'Least privilege', steps: [
      'One role per workload',
      'Only the actions it needs',
      'Only the resources it needs',
      'Temporary credentials, no keys in code',
    ] },
    note: { title: 'In practice', text: 'On Kubernetes, workload identity gives each service account its own cloud role, so no keys ever sit in Secrets. Long-lived access keys found in a git repo are one of the most common cloud breaches.' },
    plain: [
      { term: 'policy', means: 'Rules: actions on resources.', everyday: 'A key that opens some doors.', ai: 'Training role.' },
      { term: 'explicit deny', means: 'A deny that beats any allow.', everyday: 'A locked door no key opens.', ai: 'No deletes.' },
      { term: 'assume role', means: 'Get temporary credentials.', everyday: 'A visitor badge for the day.', ai: '60 minutes.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Training role allows', value: '2 of 5 requests' },
      { label: 's3:* on * allows', value: '5 of 5', hot: true },
      { label: 'Delete', value: 'explicit deny' },
      { label: 'Temporary credentials', value: '60 minutes' },
    ],
    view: () => row(
      table({ title: 'five requests, two policies', cols: ['training role', 's3:* on *'],
        rows: [['allow', 'allow'], ['default deny', 'allow'], ['allow', 'allow'], ['default deny', 'allow'], ['explicit deny', 'allow']],
        lead: (i) => ['read dataset', 'read HR file', 'write run output', 'write prod model', 'delete dataset'][i], rowTone: (i) => (i === 4 ? 'hot' : '') }),
      col(codeBox(PY_IAM, 'python', 'access_policies.py'), output(OUT_IAM, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Infrastructure as code',
    title: 'Infrastructure as code: compare code with recorded state, then plan creates, updates, replacements and deletes',
    kind: 'Step',
    body: [
      'Clicking in a console is fast once and impossible to repeat or review. <strong>Infrastructure as code</strong> (Terraform, OpenTofu, Pulumi, CloudFormation) describes resources in files kept in git. A tool compares the code with its recorded <strong>state</strong> and shows a <strong>plan</strong> before changing anything.',
      'The plan here: <strong>~</strong> update the bucket in place (versioning on), <strong>-/+</strong> replace the GPU pool because the GPU type changed, <strong>+</strong> create a queue, <strong>-</strong> destroy an old notebook VM. Summary: 2 to add, 1 to change, 2 to destroy. Replacements deserve a careful look, because the old resource is deleted.',
      'After apply, a new plan showed <strong>0 changes</strong>. Then someone raised the pool limit by hand in the console; the next plan showed that <strong>drift</strong> and would set it back to 6. Change the code, not the console.',
    ],
    example: { title: 'IaC workflow', steps: [
      'Edit code in a branch',
      'CI runs plan, posts it on the PR',
      'Review, especially replacements',
      'Merge, CI applies',
    ] },
    note: { title: 'In practice', text: 'Keep state in a remote, locked backend (a bucket with locking), never on a laptop. Split stacks so a change to the chatbot cannot plan a delete of the database.' },
    plain: [
      { term: 'state', means: 'The tool’s record of what exists.', everyday: 'The inventory list.', ai: '4 resources.' },
      { term: 'plan', means: 'Preview of changes.', everyday: 'A builder’s quote before work.', ai: '2 / 1 / 2.' },
      { term: 'drift', means: 'Real setup differs from code.', everyday: 'Someone moved the furniture.', ai: 'max: 20 -> 6.' },
    ],
    lines: part(7),
    facts: [
      { label: 'To add', value: '2' },
      { label: 'To change', value: '1' },
      { label: 'To destroy', value: '2', hot: true },
      { label: 'Plan after apply', value: '0 changes' },
    ],
    view: () => row(
      table({ title: 'the plan', cols: ['action', 'why'],
        rows: [['~ update', 'versioning on'], ['-/+ replace', 'GPU type changed'], ['+ create', 'new in code'], ['- destroy', 'removed from code']],
        lead: (i) => ['bucket.models', 'gpu_pool.inference', 'queue.batch', 'vm.old_notebook'][i], rowTone: (i) => (i === 1 ? 'hot' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_IAC, 'python', 'iac_plan.py'), output(OUT_IAC, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Cost and spot',
    title: 'Cost: on-demand, committed and spot prices, and training on spot machines with checkpoints',
    kind: 'Step',
    body: [
      'Three ways to pay: <strong>on-demand</strong> by the hour, <strong>committed</strong> use for 1-3 years at a discount (here 190 instead of 290 rupees, 34% less, paid whether used or not), and <strong>spot</strong> capacity at a deep discount (95) that the provider can take back at short notice.',
      'A Monte Carlo of a 20-hour training job on spot, with interruptions about every 12 hours: without checkpoints it kept starting over, a median of <strong>38.6 hours</strong> and a worst 5% of 124. Saving a checkpoint every 30 minutes gave a median of <strong>21.5 hours</strong> and 2,046 rupees, against 5,800 on demand.',
      '<strong>Tags</strong> turn a bill into owners: team=chat 233,200 rupees, team=search 107,500, and 64,000 rupees of idle notebooks with no tag at all. Budgets and alerts per tag catch that before the month ends.',
    ],
    example: { title: 'Match price to workload', steps: [
      'Steady baseline: commitment',
      'Spiky serving: on-demand',
      'Training, batch: spot + checkpoints',
      'Everything: tags and budgets',
    ] },
    note: { title: 'In practice', text: 'The biggest savings are usually turning things off: idle GPUs, forgotten notebooks, oversized instances and data leaving the cloud. Schedule dev GPUs to stop at night.' },
    plain: [
      { term: 'spot instance', means: 'Spare capacity, cheap, can be reclaimed.', everyday: 'Standby airline tickets.', ai: '95 vs 290 rupees.' },
      { term: 'checkpoint', means: 'Saved progress to resume from.', everyday: 'A save point in a game.', ai: 'Every 30 min.' },
      { term: 'cost allocation tag', means: 'Label that assigns cost.', everyday: 'A name on a shared bill.', ai: 'team=chat.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Spot, no checkpoints', value: 'median 38.6 h' },
      { label: 'Spot, checkpoints', value: 'median 21.5 h', hot: true },
      { label: 'Cost: spot vs on-demand', value: '2,046 vs 5,800 rupees' },
      { label: 'Untagged spend', value: '64,000 rupees' },
    ],
    view: () => row(
      table({ title: 'a 20-hour training job', cols: ['median time', 'worst 5%', 'cost'],
        rows: [['38.6 h', '124.0 h', '3,669'], ['21.5 h', '22.9 h', '2,046'], ['20.0 h', '20.0 h', '5,800']],
        lead: (i) => ['spot, no checkpoints', 'spot + checkpoints', 'on-demand'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_COST, 'python', 'cost_spot.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Managed queues',
    title: 'Managed queues for AI jobs: at-least-once delivery, visibility timeouts and a dead-letter queue',
    kind: 'Step',
    body: [
      'Slow AI work (embedding documents, batch scoring, long generations) goes on a <strong>managed queue</strong> such as SQS, Pub/Sub or Service Bus, and workers pull from it. The code uses real boto3 SQS calls against the moto stand-in.',
      'A received message is hidden for the <strong>visibility timeout</strong>; if the worker does not delete it in time, it comes back. pricing.pdf failed on try 1 (the worker crashed) and succeeded on try 2. broken.pdf failed every time, and after 3 receives the <strong>redrive policy</strong> moved it to the <strong>dead-letter queue</strong> for a person to inspect.',
      'Delivery is <strong>at least once</strong>, so delete a message only after the result is saved and make each job safe to repeat. The queue length is the scaling signal: zero messages, zero GPU workers; a backlog, more workers.',
    ],
    example: { title: 'Worker loop', steps: [
      'Receive a batch of messages',
      'Do the work, save the result',
      'Delete the message',
      'Failures return, then go to the DLQ',
    ] },
    note: { title: 'In practice', text: 'Set the visibility timeout longer than the slowest job, or extend it while working, or a slow job will be picked up twice. This is the cloud version of the Celery patterns in 14 Background Jobs.' },
    plain: [
      { term: 'visibility timeout', means: 'Time a taken message stays hidden.', everyday: 'A ticket on hold while you look into it.', ai: '1 s here.' },
      { term: 'dead-letter queue', means: 'Where repeatedly failing messages go.', everyday: 'The returned-mail office.', ai: 'broken.pdf.' },
      { term: 'at least once', means: 'A message may arrive more than once.', everyday: 'A reminder you may hear twice.', ai: 'Idempotent jobs.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Jobs', value: '3' },
      { label: 'Done', value: '2' },
      { label: 'Retried and done', value: 'pricing.pdf' },
      { label: 'Dead-letter queue', value: 'broken.pdf', hot: true },
    ],
    view: () => row(
      table({ title: 'what happened to each job', cols: ['tries', 'end'],
        rows: [['1', 'done'], ['2', 'done after a crash'], ['3', 'dead-letter queue']],
        lead: (i) => ['handbook.pdf', 'pricing.pdf', 'broken.pdf'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_QUEUE, 'python', 'managed_queue.py'), output(OUT_QUEUE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Design review',
    title: 'A design review against the cloud pillars, plus backups measured as RPO and RTO',
    kind: 'Step',
    body: [
      'Providers publish “well-architected” frameworks with the same pillars: <strong>reliability</strong>, <strong>security</strong>, <strong>cost</strong>, <strong>operations</strong> and <strong>performance</strong>. Reviewing a design against them catches gaps before users do.',
      'A first design for an AI service passed only <strong>3 of 10</strong> checks: it ran in one zone, had untested backups, broad access with long-lived keys, the model and database in public subnets, no budgets or tags, no spot or commitments, and resources made by hand. After the review it passed all 10.',
      'Backups are judged by <strong>RPO</strong> (how much data you can lose) and <strong>RTO</strong> (how long recovery takes). A nightly snapshot restored by hand: up to 24 hours lost, 6 to recover. Point-in-time recovery with a runbook: about 5 minutes and 1 hour. A replica in a second zone with automatic failover: about 0 and 2 minutes.',
    ],
    example: { title: 'Review questions', steps: [
      'What fails if one zone goes down?',
      'Who can access what, with which keys?',
      'What does it cost, and who owns it?',
      'Can we rebuild it from code?',
    ] },
    note: { title: 'Interview tip', text: 'Cover renting vs owning and the shared responsibility model, regions, zones and availability maths, VM vs containers vs serverless and cold starts, object storage features, VPC layout and security rules, least privilege and roles, infrastructure as code and drift, on-demand vs committed vs spot, queues and dead-letter queues, and RPO and RTO.' },
    plain: [
      { term: 'RPO', means: 'Most data you may lose.', everyday: 'Pages lost since the last save.', ai: '24 h vs 5 min.' },
      { term: 'RTO', means: 'Time to get running again.', everyday: 'Time to reopen after a flood.', ai: '6 h vs 2 min.' },
      { term: 'well-architected', means: 'A checklist of design pillars.', everyday: 'A building inspection.', ai: '10 checks.' },
    ],
    lines: part(10),
    facts: [
      { label: 'First design', value: '3 of 10', hot: true },
      { label: 'After review', value: '10 of 10' },
      { label: 'Nightly snapshot', value: 'RPO 24 h, RTO 6 h' },
      { label: 'Second-zone replica', value: 'RPO ~0, RTO 2 min' },
    ],
    view: () => row(
      col(
        table({ title: 'backup plans', cols: ['RPO', 'RTO'],
          rows: [['24 h', '6 h'], ['5 min', '1 h'], ['about 0', '2 min']],
          lead: (i) => ['nightly snapshot', 'point-in-time recovery', 'second-zone replica'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
        callout('Rent what you cannot keep busy, run in two zones, keep models in versioned storage, put services in private subnets with narrow rules, use roles instead of keys, write infrastructure as code, match pricing to each workload, queue slow jobs, and know your RPO and RTO.', 'hot'),
      ),
      col(codeBox(PY_REVIEW, 'python', 'design_review.py'), output(OUT_REVIEW, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Cloud Computing',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 6 and 8 come up most: zones and availability, VM vs serverless vs managed APIs, least privilege with roles, and cost with spot and commitments. Expect a follow-up asking you to design a small AI service on the cloud and explain where each part runs.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a cloud setup you ran: services in private subnets across two zones, models in versioned object storage, roles and workload identity instead of keys, everything in Terraform reviewed in pull requests, spot GPUs with checkpoints for training, queues for slow jobs, budgets and tags per team, and a tested restore with known RPO and RTO.' },
    view: () => row(col(...CLOUD_QA.slice(0, 5)), col(...CLOUD_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is availability; 2 is a serverless break-even; 3 is CIDR maths; 4 is spot savings; 5 is the latency floor.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Sketch the cloud design for one of your MERN projects with an AI feature: regions and zones, public and private subnets, where the model runs, storage with versioning and presigned URLs, roles for each service, a queue for slow jobs, and a monthly cost estimate with tags. Then write it as Terraform or OpenTofu and read the plan.' },
    lines: part(11),
    view: () => row(
      col(...CLOUD_PRACTICE_CARDS),
      col(
        codeBox(CLOUD_PY_PRACTICE, 'python', 'practice.py'),
        output(CLOUD_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
