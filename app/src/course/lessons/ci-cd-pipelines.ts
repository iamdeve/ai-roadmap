// 15 · CI/CD Pipelines for ML: getting a model from a pull request to all of
// production safely. Why ML needs more than code tests, unit tests for feature
// code, data tests, a model quality gate, behavioural tests, a GitHub Actions
// workflow, packaging and deploying to staging with smoke tests, shadow and
// canary rollouts with automatic rollback, CI for LLM prompts, and continuous
// training with secrets kept out of the code.
//
// The code runs pytest 9.2.0, scikit-learn 1.10.0, PyYAML 6.0.5, FastAPI
// 0.168.1 with Uvicorn and httpx (Python 3.13) on the scikit-learn tumour set.
// GitHub Actions itself cannot run here, so a small local runner reads the
// workflow YAML and runs its run steps; uses steps are left to GitHub. There is
// no container in the deploy step (a release folder stands in for an image),
// the canary traffic is simulated, the LLM in part 9 is a stand-in function and
// the keys in part 10 are made up. The MLOps levels are from Google Cloud's
// "MLOps: continuous delivery and automation pipelines in machine learning".
// Every output below was printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why CI/CD for ML: a refactor that "works" on the laptop breaks every single-row request in production
import os, shutil, subprocess, sys, json, textwrap, time, hashlib
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

PROJ = '/tmp/l57/proj'
shutil.rmtree(PROJ, ignore_errors=True); os.makedirs(PROJ)
data = load_breast_cancer(as_frame=True)
df = data.frame.rename(columns=lambda c: c.replace(' ', '_'))
df['malignant'] = 1 - df.pop('target')                                 # 1 = malignant, easier to read
df.to_csv(PROJ + '/data.csv', index=False)

GOOD = '''import numpy as np
def fit_scaler(X):
    return {"mean": X.mean(axis=0), "std": X.std(axis=0) + 1e-9}
def transform(X, scaler):
    return (X - scaler["mean"]) / scaler["std"]
'''
BUGGY = '''import numpy as np
def fit_scaler(X):
    return {}
def transform(X, scaler):                       # "simpler": scale with the batch's own statistics
    return (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
'''
def load_features(src):
    ns = {}; exec(src, ns); return ns

X = df.drop(columns='malignant').values; y = df['malignant'].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
for name, src in [('main', GOOD), ('refactor', BUGGY)]:
    f = load_features(src)
    sc = f['fit_scaler'](Xtr)
    clf = LogisticRegression(max_iter=2000).fit(f['transform'](Xtr, sc), ytr)
    batch = (clf.predict(f['transform'](Xte, sc)) == yte).mean()                     # how the notebook evaluates
    served = np.mean([clf.predict(f['transform'](Xte[i:i + 1], sc))[0] == yte[i] for i in range(len(yte))])  # one request at a time
    print('%-8s | notebook accuracy %.3f | accuracy as served, one row per request %.3f' % (name, batch, served))
print('the refactor ran without errors and its notebook number looked fine')`;
const OUT_WHY = String.raw`main     | notebook accuracy 0.986 | accuracy as served, one row per request 0.986
refactor | notebook accuracy 0.986 | accuracy as served, one row per request 0.629
the refactor ran without errors and its notebook number looked fine`;
const PY_UNIT = String.raw`# 2. Unit tests for ML code: pytest checks that would have stopped the refactor before merge
TESTS = '''import numpy as np
from features import fit_scaler, transform

X = np.random.default_rng(0).normal(5, 2, size=(200, 3))

def test_shape_and_no_nan():
    out = transform(X, fit_scaler(X))
    assert out.shape == X.shape and not np.isnan(out).any()

def test_train_stats_are_centred():
    out = transform(X, fit_scaler(X))
    assert np.allclose(out.mean(axis=0), 0, atol=1e-6)

def test_single_row_matches_batch():                  # training-serving skew test
    sc = fit_scaler(X)
    assert np.allclose(transform(X[:1], sc), transform(X, sc)[:1])

def test_known_value():
    sc = {"mean": np.array([1.0]), "std": np.array([2.0])}
    assert np.allclose(transform(np.array([[5.0]]), sc), [[2.0]])
'''
os.makedirs(PROJ + '/tests', exist_ok=True)
open(PROJ + '/tests/test_features.py', 'w').write(TESTS)
open(PROJ + '/pytest.ini', 'w').write('[pytest]\npythonpath = .\n')
ENV = dict(os.environ, PATH='/tmp/venv/bin:' + os.environ['PATH'], PYTHONDONTWRITEBYTECODE='1')

def run(cmd):
    r = subprocess.run(cmd, shell=True, cwd=PROJ, capture_output=True, text=True, env=ENV)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()

for name, src in [('refactor', BUGGY), ('main', GOOD)]:
    open(PROJ + '/features.py', 'w').write(src)
    code_, out = run('python -m pytest -q -p no:cacheprovider')
    failed = [l.split('::')[1].split(' ')[0] for l in out if l.startswith('FAILED')]
    print('%-8s | pytest exit code %d | %s | failed: %s' % (name, code_, out[-1], ', '.join(failed) or 'none'))`;
const OUT_UNIT = String.raw`refactor | pytest exit code 1 | 2 failed, 2 passed in 0.08s | failed: test_single_row_matches_batch, test_known_value
main     | pytest exit code 0 | 4 passed in 0.06s | failed: none`;
const PY_DATA = String.raw`# 3. Data tests in CI: validate the dataset a pull request brings in, before anything is trained on it
VALIDATE = '''import sys, hashlib, pandas as pd
df = pd.read_csv(sys.argv[1]); errors = []
expected = {"mean_radius", "worst_area", "malignant"}
if not expected <= set(df.columns): errors.append(f"missing columns {sorted(expected - set(df.columns))}")
if len(df) < 500: errors.append(f"only {len(df)} rows, expected at least 500")
if df.isna().any().any(): errors.append(f"{int(df.isna().sum().sum())} missing values")
num = df.drop(columns="malignant")
if (num < 0).any().any(): errors.append(f"{int((num < 0).sum().sum())} negative measurements")
rate = df["malignant"].mean()
if not 0.30 <= rate <= 0.45: errors.append(f"malignant share {rate:.2f} outside 0.30-0.45")
h = pd.util.hash_pandas_object(df, index=False)
test = h.iloc[: len(h) // 4]; train = h.iloc[len(h) // 4 :]
if test.isin(train).any(): errors.append(f"{int(test.isin(train).sum())} test rows also in train (leakage)")
print("OK" if not errors else "FAIL: " + "; ".join(errors)); sys.exit(1 if errors else 0)
'''
open(PROJ + '/validate_data.py', 'w').write(VALIDATE)
code_, out = run('python validate_data.py data.csv')
print('data.csv on main     | exit %d | %s' % (code_, out[-1]))
new = pd.concat([df, df.sample(60, random_state=1)])                    # a merge script appended rows twice
new.loc[new.index[:5], 'mean_radius'] = -1                              # a sensor export with -1 for "unknown"
new = new.sample(frac=1, random_state=2)
new.to_csv(PROJ + '/data_new.csv', index=False)
code_, out = run('python validate_data.py data_new.csv')
print('data_new.csv in a PR | exit %d | %s' % (code_, out[-1]))`;
const OUT_DATA = String.raw`data.csv on main     | exit 0 | OK
data_new.csv in a PR | exit 1 | FAIL: 6 negative measurements; 17 test rows also in train (leakage)`;
const PY_GATE = String.raw`# 4. A model quality gate: train in CI, compare with the baseline from main, fail the build on a regression
open(PROJ + '/features.py', 'w').write(GOOD)
TRAIN = '''import json, time, pickle, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from features import fit_scaler, transform
p = json.load(open("params.json")); df = pd.read_csv("data.csv")
X, y = df.drop(columns="malignant").values, df["malignant"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
sc = fit_scaler(Xtr); clf = LogisticRegression(C=p["C"], max_iter=2000).fit(transform(Xtr, sc), ytr)
pred = clf.predict(transform(Xte, sc)); prob = clf.predict_proba(transform(Xte, sc))[:, 1]
t = []
for row in Xte[:200]:
    s = time.perf_counter(); clf.predict(transform(row[None, :], sc)); t.append(1000 * (time.perf_counter() - s))
pickle.dump({"model": clf, "scaler": sc}, open("model.pkl", "wb"))
json.dump({"accuracy": round(accuracy_score(yte, pred), 4), "recall": round(recall_score(yte, pred), 4),
           "auc": round(roc_auc_score(yte, prob), 4), "p95_ms": round(float(np.percentile(t, 95)), 3)}, open("metrics.json", "w"))
'''
GATE = '''import json, sys
new, base = json.load(open("metrics.json")), json.load(open("baseline.json"))
rules = [("accuracy", new["accuracy"] >= base["accuracy"] - 0.01), ("recall", new["recall"] >= base["recall"] - 0.02),
         ("auc", new["auc"] >= base["auc"] - 0.01), ("p95_ms", new["p95_ms"] <= 5.0)]
for k, ok in rules: print(f"{k:8s} {base[k]:>7} -> {new[k]:>7}  {'pass' if ok else 'FAIL'}")
sys.exit(0 if all(ok for _, ok in rules) else 1)
'''
open(PROJ + '/train.py', 'w').write(TRAIN); open(PROJ + '/gate.py', 'w').write(GATE)
json.dump({'C': 1.0}, open(PROJ + '/params.json', 'w'))
run('python train.py'); shutil.copy(PROJ + '/metrics.json', PROJ + '/baseline.json')   # main's numbers become the baseline
for name, C in [('PR: C=0.5', 0.5), ('PR: C=0.002', 0.002)]:
    json.dump({'C': C}, open(PROJ + '/params.json', 'w'))
    run('python train.py'); code_, out = run('python gate.py')
    print('%s -> gate exit %d' % (name, code_))
    for l in out: print('   ', l)
json.dump({'C': 1.0}, open(PROJ + '/params.json', 'w')); run('python train.py')`;
const OUT_GATE = String.raw`PR: C=0.5 -> gate exit 0
    accuracy   0.986 ->   0.986  pass
    recall    0.9623 ->  0.9623  pass
    auc       0.9958 ->  0.9956  pass
    p95_ms     0.123 ->   0.108  pass
PR: C=0.002 -> gate exit 1
    accuracy   0.986 ->  0.9441  FAIL
    recall    0.9623 ->  0.8679  FAIL
    auc       0.9958 ->  0.9836  FAIL
    p95_ms     0.123 ->   0.381  pass`;
const PY_BEHAVE = String.raw`# 5. Behavioural tests: does the model act sensibly, not just score well? (invariance, direction, obvious cases)
import pickle
bundle = pickle.load(open(PROJ + '/model.pkl', 'rb'))
cols = list(df.drop(columns='malignant').columns)
def prob(frame): return bundle['model'].predict_proba(feat_transform(frame.values))[:, 1]
feat = load_features(GOOD); feat_transform = lambda X: feat['transform'](X, bundle['scaler'])
base_frame = df.drop(columns='malignant')
p0 = prob(base_frame)

noisy = base_frame * (1 + np.random.default_rng(0).normal(0, 0.001, base_frame.shape))       # 0.1% measurement noise
flips = ((prob(noisy) > 0.5) != (p0 > 0.5)).mean()
print('invariance: 0.1%% noise flipped %.2f%% of predictions (limit 1%%) -> %s' % (100 * flips, 'pass' if flips <= 0.01 else 'FAIL'))

bigger = base_frame.copy()
for c in ['worst_radius', 'worst_perimeter', 'worst_area']: bigger[c] *= 1.3                  # a 30% larger tumour
down = (prob(bigger) < p0 - 1e-6).mean()
print('direction: larger tumour lowered malignant probability for %.1f%% of patients (limit 5%%) -> %s'
      % (100 * down, 'pass' if down <= 0.05 else 'FAIL'))

small = base_frame.nsmallest(20, 'worst_area'); large = base_frame.nlargest(20, 'worst_area')
ok = (prob(small) < 0.5).sum() + (prob(large) > 0.5).sum()
print('obvious cases: %d of 40 smallest and largest tumours classified as expected -> %s' % (ok, 'pass' if ok == 40 else 'FAIL'))

Xte_frame = pd.DataFrame(Xte, columns=cols)
pred_te = (prob(Xte_frame) > 0.5).astype(int)
for name, mask in [('worst_area < 700', Xte_frame['worst_area'] < 700), ('worst_area >= 700', Xte_frame['worst_area'] >= 700)]:
    print('slice %-18s %3d patients | accuracy %.3f' % (name, mask.sum(), (pred_te[mask] == yte[mask]).mean()))
# a second model whose training export carried a record_id that happens to follow the label
ids = np.where(ytr == 1, np.arange(len(ytr)), np.arange(len(ytr)) + 1000).reshape(-1, 1)
leaky = LogisticRegression(max_iter=5000).fit(np.hstack([feat_transform(Xtr), ids / 1000]), ytr)
test_ids = np.random.default_rng(0).permutation(np.r_[np.arange(len(yte)), np.arange(len(yte)) + 1000])[:len(yte)].reshape(-1, 1)
a = leaky.predict(np.hstack([feat_transform(Xte), test_ids / 1000]))
b = leaky.predict(np.hstack([feat_transform(Xte), np.random.default_rng(1).permutation(test_ids) / 1000]))
print('leaky model: shuffling record_id flipped %.1f%% of predictions -> %s' % (100 * (a != b).mean(), 'pass' if (a != b).mean() <= 0.01 else 'FAIL'))`;
const OUT_BEHAVE = String.raw`invariance: 0.1% noise flipped 0.00% of predictions (limit 1%) -> pass
direction: larger tumour lowered malignant probability for 0.0% of patients (limit 5%) -> pass
obvious cases: 40 of 40 smallest and largest tumours classified as expected -> pass
slice worst_area < 700    74 patients | accuracy 0.986
slice worst_area >= 700   69 patients | accuracy 0.986
leaky model: shuffling record_id flipped 11.9% of predictions -> FAIL`;
const PY_ACTIONS = String.raw`# 6. The pipeline as code: a GitHub Actions workflow, read and run step by step by a small local runner
import yaml
WORKFLOW = '''name: ml-ci
on:
  pull_request:
    paths: ["**.py", "data.csv", "params.json"]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.13", cache: pip}
      - run: pip install -r requirements.txt
      - run: python -m pytest -q -p no:cacheprovider
      - run: python validate_data.py data.csv
  train-and-gate:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: python train.py
      - run: python gate.py
      - uses: actions/upload-artifact@v4
        with: {name: model, path: "model.pkl"}
'''
os.makedirs(PROJ + '/.github/workflows', exist_ok=True)
open(PROJ + '/.github/workflows/ml-ci.yml', 'w').write(WORKFLOW)
wf = yaml.safe_load(WORKFLOW)
print('top-level keys as PyYAML reads them:', list(wf.keys()), '(YAML 1.1 turns on into True)')

def ci(branch):
    status = {}
    for job, spec in wf['jobs'].items():
        if any(status.get(n) != 'success' for n in [spec.get('needs')] if n):
            status[job] = 'skipped'; print('  %-15s skipped (needs %s)' % (job, spec['needs'])); continue
        status[job] = 'success'
        for step in spec['steps']:
            if 'uses' in step or step['run'].startswith('pip install'): continue           # done by GitHub's runner
            code_, out = run(step['run'])
            print('  %-15s %-28s %s' % (job, step['run'].replace(' -p no:cacheprovider', ''), 'ok' if code_ == 0 else 'FAILED'))
            if code_: status[job] = 'failure'; break
    print('  %s -> %s' % (branch, 'mergeable' if all(v == 'success' for v in status.values()) else 'blocked'))

print('branch: refactor'); open(PROJ + '/features.py', 'w').write(BUGGY); ci('refactor')
print('branch: fix');      open(PROJ + '/features.py', 'w').write(GOOD);  ci('fix')`;
const OUT_ACTIONS = String.raw`top-level keys as PyYAML reads them: ['name', True, 'jobs'] (YAML 1.1 turns on into True)
branch: refactor
  test            python -m pytest -q          FAILED
  train-and-gate  skipped (needs test)
  refactor -> blocked
branch: fix
  test            python -m pytest -q          ok
  test            python validate_data.py data.csv ok
  train-and-gate  python train.py              ok
  train-and-gate  python gate.py               ok
  fix -> mergeable`;
const PY_DELIVER = String.raw`# 7. Continuous delivery: package a versioned bundle, deploy it to staging, smoke-test it, then promote
import httpx
run('python train.py')
VERSION = time.strftime('%Y.%m.%d') + '-1'
rel = PROJ + '/release/' + VERSION; os.makedirs(rel, exist_ok=True)
for f in ['model.pkl', 'features.py', 'metrics.json', 'params.json']: shutil.copy(PROJ + '/' + f, rel)
manifest = {'version': VERSION, 'files': {f: hashlib.sha256(open(rel + '/' + f, 'rb').read()).hexdigest()[:12] for f in sorted(os.listdir(rel))}}
json.dump(manifest, open(rel + '/manifest.json', 'w'))
print('bundle', VERSION, '->', ', '.join('%s %s' % kv for kv in manifest['files'].items()))

SERVE = '''import os, pickle, sys, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, conlist
BUNDLE = os.environ["BUNDLE"]; sys.path.insert(0, BUNDLE)
from features import transform
b = pickle.load(open(BUNDLE + "/model.pkl", "rb")); app = FastAPI()
class Row(BaseModel):
    values: conlist(float, min_length=30, max_length=30)
@app.get("/health")
def health(): return {"status": "ok", "version": os.path.basename(BUNDLE)}
@app.post("/predict")
def predict(r: Row):
    p = float(b["model"].predict_proba(transform(np.array([r.values]), b["scaler"]))[0, 1])
    return {"malignant_probability": round(p, 4)}
'''
open(PROJ + '/serve.py', 'w').write(SERVE)
srv = subprocess.Popen(['uvicorn', 'serve:app', '--port', '8765', '--log-level', 'warning'], cwd=PROJ,
                       env=dict(ENV, BUNDLE=rel), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
t0 = time.time()
while time.time() - t0 < 60:
    try: httpx.get('http://127.0.0.1:8765/health', timeout=1); break
    except Exception: time.sleep(0.3)
S = 'http://127.0.0.1:8765'
client = httpx.Client()                                                # one kept-alive connection, like a real caller
checks = []
h = client.get(S + '/health').json(); checks.append(('health', h['version'] == VERSION, h))
big, tiny = df.drop(columns='malignant').nlargest(1, 'worst_area').values[0], df.drop(columns='malignant').nsmallest(1, 'worst_area').values[0]
pb = client.post(S + '/predict', json={'values': big.tolist()}).json()['malignant_probability']
pt = client.post(S + '/predict', json={'values': tiny.tolist()}).json()['malignant_probability']
checks.append(('known cases', pb > 0.5 > pt, 'large %.4f, small %.4f' % (pb, pt)))
bad = client.post(S + '/predict', json={'values': [1.0] * 29}); checks.append(('bad input rejected', bad.status_code == 422, bad.status_code))
lat = []
for i in range(100):
    s = time.perf_counter(); client.post(S + '/predict', json={'values': Xte[i % len(Xte)].tolist()}); lat.append(1000 * (time.perf_counter() - s))
p95 = np.percentile(lat, 95); checks.append(('p95 latency < 50 ms', p95 < 50, '%.1f ms' % p95))
client.close(); srv.terminate(); srv.wait()
for name, ok, detail in checks: print('staging smoke test %-20s %s  %s' % (name, 'pass' if ok else 'FAIL', detail))
if all(ok for _, ok, _ in checks):
    open(PROJ + '/release/PRODUCTION', 'w').write(VERSION)
    print('promoted: release/PRODUCTION now points at', open(PROJ + '/release/PRODUCTION').read())`;
const OUT_DELIVER = String.raw`bundle 2026.12.18-1 -> features.py 5cf99bf0d9f7, metrics.json 86a6386f2c1b, model.pkl 5e47e8b7d6cb, params.json 3a7347d85d92
staging smoke test health               pass  {'status': 'ok', 'version': '2026.12.18-1'}
staging smoke test known cases          pass  large 1.0000, small 0.0000
staging smoke test bad input rejected   pass  422
staging smoke test p95 latency < 50 ms  pass  2.7 ms
promoted: release/PRODUCTION now points at 2026.12.18-1`;
const PY_ROLLOUT = String.raw`# 8. Rolling out safely: shadow mode, then a canary that widens step by step and rolls itself back
sim = np.random.default_rng(4)
v1 = bundle['model']
v2 = LogisticRegression(C=0.3, max_iter=2000).fit(feat_transform(Xtr), ytr)
def call(model, row, version):
    t = sim.gamma(3, 2 if version == 'v1' else 2.6)                     # milliseconds; v2 is a bit slower
    if version == 'v2' and row[3] > 1500: raise ValueError('area overflow')   # a bug only very large tumours hit
    return int(model.predict(feat_transform(row[None, :]))[0]), t

stream = X[sim.integers(0, len(X), 4000)]
agree = errs = 0
for row in stream[:1000]:                                               # shadow: v2 sees a copy, users only see v1
    a, _ = call(v1, row, 'v1')
    try: b, _ = call(v2, row, 'v2'); agree += a == b
    except ValueError: errs += 1
print('shadow on 1,000 requests: v2 agreed with v1 on %.1f%% of answered ones, failed on %d (no user saw either)'
      % (100 * agree / (1000 - errs), errs))

pos = 1000
for share in [0.05, 0.25, 0.50, 1.00]:
    stats = {'v1': [0, 0, []], 'v2': [0, 0, []]}                        # requests, errors, latencies
    for row in stream[pos:pos + 600]:
        ver = 'v2' if sim.random() < share else 'v1'
        stats[ver][0] += 1
        try: stats[ver][2].append(call(v1 if ver == 'v1' else v2, row, ver)[1])
        except ValueError: stats[ver][1] += 1
    pos += 600
    e1, e2 = stats['v1'][1] / max(stats['v1'][0], 1), stats['v2'][1] / max(stats['v2'][0], 1)
    print('canary %3.0f%% | v2 %3d requests, errors %.1f%% vs v1 %.1f%% | p95 %.1f vs %.1f ms'
          % (100 * share, stats['v2'][0], 100 * e2, 100 * e1, np.percentile(stats['v2'][2], 95), np.percentile(stats['v1'][2], 95)))
    if e2 > e1 + 0.01:
        print('rollback: v2 error rate above v1 + 1 point; 100%% of traffic back on v1 after %d v2 requests' % stats['v2'][0]); break`;
const OUT_ROLLOUT = String.raw`shadow on 1,000 requests: v2 agreed with v1 on 99.8% of answered ones, failed on 21 (no user saw either)
canary   5% | v2  30 requests, errors 0.0% vs v1 0.0% | p95 16.3 vs 12.7 ms
canary  25% | v2 142 requests, errors 0.7% vs v1 0.0% | p95 16.3 vs 13.9 ms
canary  50% | v2 293 requests, errors 1.7% vs v1 0.0% | p95 16.6 vs 12.0 ms
rollback: v2 error rate above v1 + 1 point; 100% of traffic back on v1 after 293 v2 requests`;
const PY_PROMPTS = String.raw`# 9. CI for prompts: every prompt change runs an eval set and a gate, like a model change (stand-in LLM)
import re
CASES = [('2 kurtay size M, deliver to Lahore', {'qty': 2, 'size': 'M', 'city': 'Lahore'}),
         ('ek shirt L chahiye Karachi', {'qty': 1, 'size': 'L', 'city': 'Karachi'}),
         ('3 dupattay, Multan', {'qty': 3, 'size': None, 'city': 'Multan'}),
         ('size S x4 to Islamabad please', {'qty': 4, 'size': 'S', 'city': 'Islamabad'}),
         ('5 pieces XL Faisalabad', {'qty': 5, 'size': 'XL', 'city': 'Faisalabad'}),
         ('do suit medium, Peshawar bhej dein', {'qty': 2, 'size': 'M', 'city': 'Peshawar'})] * 4   # 24 cases
WORDS = {'ek': 1, 'do': 2}; SIZES = {'medium': 'M'}

def stand_in_llm(prompt_version, text):                               # deterministic stand-in, not a real model
    qty = next((int(t) for t in re.findall(r'\d+', text)), None) or next((v for k, v in WORDS.items() if k in text.split()), 1)
    size = next((s for s in ['XL', 'S', 'M', 'L'] if re.search(r'\b%s\b' % s, text)), None) or next((v for k, v in SIZES.items() if k in text), None)
    city = next((c for c in ['Lahore', 'Karachi', 'Multan', 'Islamabad', 'Faisalabad', 'Peshawar'] if c in text), None)
    body = json.dumps({'qty': qty, 'size': size, 'city': city})
    if prompt_version == 'v2' and len(text) > 30: body = 'Sure! Here is your order: ' + body   # the "friendlier" prompt
    return body, len(body) // 4 + (25 if prompt_version == 'v2' else 0)

def evaluate(version):
    valid = correct = tokens = 0
    for text, want in CASES:
        out, n = stand_in_llm(version, text); tokens += n
        try: got = json.loads(out); valid += 1; correct += got == want
        except json.JSONDecodeError: pass
    return {'json_valid': valid / len(CASES), 'exact_fields': correct / len(CASES), 'tokens': tokens / len(CASES)}

base = evaluate('v1')
for version in ['v1', 'v2']:
    m = evaluate(version)
    rules = [m['json_valid'] == 1.0, m['exact_fields'] >= base['exact_fields'], m['tokens'] <= 1.2 * base['tokens']]
    print('prompt %s | JSON valid %3.0f%% | all fields right %3.0f%% | %.0f output tokens | gate %s'
          % (version, 100 * m['json_valid'], 100 * m['exact_fields'], m['tokens'], 'pass' if all(rules) else 'FAIL'))
print('the failing v2 output starts:', stand_in_llm('v2', CASES[0][0])[0][:26])`;
const OUT_PROMPTS = String.raw`prompt v1 | JSON valid 100% | all fields right 100% | 10 output tokens | gate pass
prompt v2 | JSON valid  67% | all fields right  67% | 38 output tokens | gate FAIL
the failing v2 output starts: Sure! Here is your order: `;
const PY_CT = String.raw`# 10. Continuous training and the full picture: what triggers which pipeline, and checks that guard the repo
EVENTS = [('pull request changes features.py', 'CI: unit tests, data tests, train, quality gate'),
          ('merge to main', 'CD: build bundle, deploy to staging, smoke test, promote'),
          ('new labelled data lands (weekly)', 'CT: validate data, retrain, gate vs production, register'),
          ('drift alert from monitoring', 'CT: retrain on recent data, then shadow and canary'),
          ('prompt file changes', 'LLM eval set, JSON and cost gate'),
          ('canary error rate above stable', 'automatic rollback to the previous version')]
for event, action in EVENTS: print('%-35s -> %s' % (event, action))

FAKE_OPENAI = 'sk-' + 'proj-' + '4f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c'      # made-up keys, split so this file holds none
FAKE_AWS = 'AKIA' + 'IOSFODNN7EXAMPLE'
DIFF = '+ OPENAI_API_KEY = "%s"\n+ s3 = boto3.client("s3", aws_access_key_id="%s")\n+ api_key = os.environ["MODEL_API_KEY"]\n' % (FAKE_OPENAI, FAKE_AWS)
PATTERNS = {'OpenAI-style key': r'sk-[A-Za-z0-9-]{20,}', 'AWS access key': r'AKIA[0-9A-Z]{16}'}
hits = [(n, i + 1) for i, line in enumerate(DIFF.splitlines()) for n, p in PATTERNS.items() if re.search(p, line)]
print('secret scan on the diff: %d findings %s -> %s' % (len(hits), hits, 'blocked' if hits else 'clean'))
print('line 3 reads the key from the environment, which CI fills from its secret store: no finding')

checks = {'unit tests': 4, 'data checks': 6, 'quality gate rules': 4, 'behavioural tests': 4, 'staging smoke tests': 4, 'prompt gate rules': 3}
print('checks between a commit and production in this lesson: %d (%s)' % (sum(checks.values()), ', '.join('%s %d' % kv for kv in checks.items())))`;
const OUT_CT = String.raw`pull request changes features.py    -> CI: unit tests, data tests, train, quality gate
merge to main                       -> CD: build bundle, deploy to staging, smoke test, promote
new labelled data lands (weekly)    -> CT: validate data, retrain, gate vs production, register
drift alert from monitoring         -> CT: retrain on recent data, then shadow and canary
prompt file changes                 -> LLM eval set, JSON and cost gate
canary error rate above stable      -> automatic rollback to the previous version
secret scan on the diff: 2 findings [('OpenAI-style key', 1), ('AWS access key', 2)] -> blocked
line 3 reads the key from the environment, which CI fills from its secret store: no finding
checks between a commit and production in this lesson: 25 (unit tests 4, data checks 6, quality gate rules 4, behavioural tests 4, staging smoke tests 4, prompt gate rules 3)`;
const CICD_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Gate: baseline accuracy 0.986 and recall 0.9623. A PR gets 0.979 and 0.9434. Rules: accuracy may drop
#     at most 0.01, recall at most 0.02. Does it pass?
acc_ok, rec_ok = 0.979 >= 0.986 - 0.01, 0.9434 >= 0.9623 - 0.02
print(f'P1 accuracy {"pass" if acc_ok else "FAIL"} (limit {0.986 - 0.01:.3f}) | recall {"pass" if rec_ok else "FAIL"} (limit {0.9623 - 0.02:.4f})')

# P2. A bug hits 2% of requests. Chance a 30-request canary stage sees no error at all? A 1,000-request shadow run?
print(f'P2 canary of 30: {0.98 ** 30:.0%} chance of seeing nothing | shadow of 1,000: {0.98 ** 1000:.1e}')

# P3. CI minutes: install 3 min (20 s with a cache), tests 1, train 6, gate 0.2. 20 PRs a day, 25% only touch docs.
#     Minutes a day with no cache and no path filter, and with both?
full, cached = 3 + 1 + 6 + 0.2, 20 / 60 + 1 + 6 + 0.2
print(f'P3 {20 * full:.0f} min a day -> {15 * cached:.0f} min a day with a cache and a path filter')

# P4. Noise: the test set has 143 patients. How much does accuracy move if one patient flips? Is a gate that
#     allows only a 0.005 drop sensible?
print(f'P4 one patient = {1 / 143:.4f} of accuracy, more than 0.005: the gate would fail on a single patient. Use a bigger test set or a wider limit')

# P5. Rollback: 2,000 requests a minute, the bad version fails 1.7%. Failed requests if rollback is a pointer switch
#     (0.5 min to notice and flip) vs a full redeploy (8 min)?
print(f'P5 pointer switch {2000 * 0.5 * 0.017:.0f} failed requests | redeploy {2000 * 8 * 0.017:.0f}')`;
const CICD_OUT_PRACTICE = String.raw`P1 accuracy pass (limit 0.976) | recall pass (limit 0.9423)
P2 canary of 30: 55% chance of seeing nothing | shadow of 1,000: 1.7e-09
P3 204 min a day -> 113 min a day with a cache and a path filter
P4 one patient = 0.0070 of accuracy, more than 0.005: the gate would fail on a single patient. Use a bigger test set or a wider limit
P5 pointer switch 17 failed requests | redeploy 272`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why CI/CD for ML', PY_WHY],
  ['unit tests for ML code', PY_UNIT],
  ['data tests', PY_DATA],
  ['a model quality gate', PY_GATE],
  ['behavioural tests', PY_BEHAVE],
  ['a GitHub Actions workflow', PY_ACTIONS],
  ['delivery to staging', PY_DELIVER],
  ['shadow and canary', PY_ROLLOUT],
  ['CI for prompts', PY_PROMPTS],
  ['continuous training', PY_CT],
  ['practice: solutions', CICD_PY_PRACTICE],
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

const CICD_QA = [
  card('1. Why does ML need CI/CD beyond normal software tests?', 'An ML system changes through code, data and model, and failures are often silent. In step 1 a refactor that scaled each batch with its own statistics ran without errors and scored 0.986 in the notebook, but served one row at a time it fell to 0.629, the share of the majority class. CI/CD for ML adds data tests, model quality gates and behavioural tests to the usual unit tests, and automates packaging and safe rollout.'),
  card('2. What unit tests do you write for ML code?', 'Test the code around the model: feature functions (shapes, no NaN, known input gives known output), preprocessing consistency between training and serving, and edge cases (step 2). A single-row-matches-batch test caught the skew bug: pytest exited with code 1 and the pipeline stopped. Keep them fast and deterministic so they run on every pull request.'),
  card('3. What are data tests and where do they run?', 'Checks on the data a change brings in: schema, row counts, missing values, valid ranges, label balance and leakage between train and test (step 3). The new snapshot failed with 6 negative measurements and 17 test rows also in train. Run them in CI before training, and in the production pipeline before scoring; tools include Great Expectations, pandera and dbt tests.'),
  card('4. What is a model quality gate?', 'A CI step that trains or evaluates the candidate on a fixed test set and compares it with the production baseline, failing the build on a regression (step 4). With C=0.002 accuracy fell to 0.9441 and recall to 0.8679, so the gate exited with 1 and blocked the merge. Gate on the metrics the business cares about plus latency and size, and set limits wider than the test set’s noise.'),
  card('5. What are behavioural tests for a model?', 'Tests of how the model behaves, not just its score, borrowed from the CheckList idea: invariance (irrelevant changes should not change predictions), direction (a larger tumour should not lower the risk) and minimum functionality (obvious cases must be right), plus checks on slices (step 5). A model that learned a leaky record_id passed accuracy tests but failed invariance: shuffling the id flipped 11.9% of predictions.'),
  card('6. How do you set up the pipeline in GitHub Actions?', 'A workflow YAML in .github/workflows triggered on pull_request with path filters, with jobs made of steps (uses for actions, run for commands) and needs for order (step 6). The test job failed on the refactor branch, so train-and-gate was skipped and the branch was blocked. Cache dependencies, store models as artifacts, and quote "on" in other YAML tools because YAML 1.1 reads it as True.'),
  card('7. What happens in continuous delivery for a model?', 'Package a versioned bundle (model, feature code, params, metrics and a manifest of hashes), deploy it to staging, run smoke tests, then promote (step 7). Staging served the bundle with FastAPI and passed health, known cases, a 422 on bad input and p95 latency well under 50 ms before PRODUCTION pointed at the version. Usually the bundle is a container image tagged with the git SHA.'),
  card('8. Shadow, canary and blue-green: what is the difference?', 'Shadow: the new model sees a copy of live traffic and its answers are logged, never shown (step 8 found 21 failures with no user affected). Canary: a small, growing share of real traffic goes to the new model with automatic rollback (it rolled back at 50% when errors hit 1.7% vs 0.0%). Blue-green: two full environments and an instant switch, so rollback is just switching back. Small canary stages can miss rare bugs: 30 requests saw no error.'),
  card('9. How does CI/CD work for LLM prompts?', 'Treat a prompt like code: version it, and on every change run an eval set with checks such as valid JSON, correct fields, safety and cost, then gate against the current prompt (step 9). The friendlier v2 prompt wrapped JSON in prose, so JSON validity fell to 67% and output tokens rose from 10 to 38, and the gate failed. Cache model calls and run on path filters to keep CI cost down.'),
  card('10. What is continuous training and how mature should a setup be?', 'Continuous training retrains automatically on triggers such as a schedule, new labelled data or a drift alert, with the same validation and gates (step 10). Google’s MLOps write-up describes level 0 (manual), level 1 (an automated training pipeline) and level 2 (CI/CD that builds and tests the pipeline itself). Secrets come from the CI secret store, never the code: the scan blocked a diff with two keys.'),
];

const CICD_PRACTICE_CARDS = [
  card('P1. Gate', 'Baseline accuracy 0.986 and recall 0.9623. A pull request gets 0.979 and 0.9434. Accuracy may drop at most 0.01 and recall at most 0.02. Does it pass?'),
  card('P2. Canary size', 'A bug hits 2% of requests. What is the chance a 30-request canary stage sees no error at all, and a 1,000-request shadow run?'),
  card('P3. CI minutes', 'Install 3 minutes (20 seconds cached), tests 1, train 6, gate 0.2. 20 pull requests a day, 25% only touch docs. Minutes a day with no cache or path filter, and with both?'),
  card('P4. Noise', 'The test set has 143 patients. How much does accuracy move when one patient flips, and is a gate that allows only a 0.005 drop sensible?'),
  card('P5. Rollback', '2,000 requests a minute and the bad version fails 1.7%. How many failed requests with a pointer switch (0.5 minutes) vs a full redeploy (8 minutes)?'),
  card('Say it out loud', 'In one minute: “Walk me through what happens between a data scientist opening a pull request and a new model serving all traffic.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-ci-cd-pipelines',
  code,
  factsTitle: 'CI/CD Pipelines for ML',
  factsFoot: 'CI/CD for ML tests code, data and model on every change: unit tests for feature code, data tests, a quality gate against the production baseline and behavioural tests. Delivery packages a versioned bundle, smoke-tests it in staging and rolls it out through shadow and canary stages with automatic rollback. Prompts get the same treatment, and continuous training reruns the pipeline on new data or drift.',
  steps: [
  {
    label: 'Why CI/CD for ML',
    title: 'Why CI/CD for ML: a refactor scored 0.986 in the notebook and 0.629 in production',
    kind: 'Concept',
    body: [
      'A teammate “simplified” the feature code: instead of scaling with statistics saved at training time, it scaled each batch with <strong>its own</strong> mean and standard deviation. It ran without a single error.',
      'In the notebook, which scores the whole test set at once, accuracy stayed <strong>0.986</strong>. In production, where each request is <strong>one row</strong>, every row scaled to zeros and accuracy fell to <strong>0.629</strong>: the share of the majority class.',
      'This is <strong>training-serving skew</strong>, and it is why ML needs CI/CD: automatic checks on code, data and model on every change (<strong>CI</strong>), and an automatic, safe path to production (<strong>CD</strong>).',
    ],
    example: { title: 'What can change in ML', steps: [
      'Code: features, training, serving',
      'Data: new snapshots and labels',
      'Model: params and weights',
      'Prompts and configs',
    ] },
    note: { title: 'In practice', text: 'Keep the exact same feature code for training and serving, shipped inside the model bundle or a feature store, and test it as one row and as a batch. Most production ML bugs live in the code around the model.' },
    plain: [
      { term: 'CI', means: 'Checks run on every change.', everyday: 'A spell check before you send.', ai: 'pytest on each PR.' },
      { term: 'CD', means: 'Automatic, safe release.', everyday: 'A tested delivery route.', ai: 'staging, canary, prod.' },
      { term: 'training-serving skew', means: 'Features computed differently live.', everyday: 'A recipe measured in cups at home, grams at work.', ai: '0.986 vs 0.629.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Notebook accuracy', value: '0.986' },
      { label: 'Served accuracy', value: '0.629', hot: true },
      { label: 'Errors raised', value: '0' },
      { label: 'Cause', value: 'per-batch scaling' },
    ],
    view: () => row(
      table({ title: 'same model, two ways to score', cols: ['notebook', 'one row per request'],
        rows: [['0.986', '0.986'], ['0.986', '0.629']],
        lead: (i) => ['main', 'refactor'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_cicd.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Unit tests',
    title: 'Unit tests for ML code: four pytest checks that would have stopped the refactor',
    kind: 'Step',
    body: [
      'Unit tests check the <strong>code around the model</strong>. These four test the feature scaler: the shape and no NaN, training data centred at 0, <strong>a single row gives the same result as in a batch</strong>, and a known input gives a known output.',
      'On the refactor branch pytest exited with code <strong>1</strong>: 2 failed, 2 passed. The single-row test and the known-value test both caught the bug. On main all <strong>4 passed</strong> with exit code 0.',
      'CI only reads the <strong>exit code</strong>: 0 means go, anything else stops the pipeline. Keep these tests fast and use fixed random seeds so they never fail by chance.',
    ],
    example: { title: 'Good ML unit tests', steps: [
      'Shapes, types, no NaN',
      'Known input, known output',
      'One row equals batch',
      'Edge cases: empty, extreme',
    ] },
    note: { title: 'In practice', text: 'Put tests next to the code in tests/, run pytest in CI on every pull request, and add a test each time a bug reaches production. Use small synthetic arrays so the suite runs in seconds.' },
    plain: [
      { term: 'unit test', means: 'A check on one small function.', everyday: 'Testing one light switch.', ai: 'test_known_value.' },
      { term: 'exit code', means: 'A program’s pass or fail number.', everyday: 'A green or red light.', ai: '0 pass, 1 fail.' },
      { term: 'pytest', means: 'Python’s common test runner.', everyday: 'The inspector who runs every check.', ai: '4 passed.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Tests', value: '4' },
      { label: 'Refactor', value: '2 failed, exit 1', hot: true },
      { label: 'Main', value: '4 passed, exit 0' },
      { label: 'Key test', value: 'one row = batch' },
    ],
    view: () => row(
      table({ title: 'pytest results', cols: ['refactor', 'main'],
        rows: [['pass', 'pass'], ['pass', 'pass'], ['FAIL', 'pass'], ['FAIL', 'pass']],
        lead: (i) => ['shape and no NaN', 'train stats centred', 'single row = batch', 'known value'][i], rowTone: (i) => (i >= 2 ? 'drop' : '') }),
      col(codeBox(PY_UNIT, 'python', 'unit_tests.py'), output(OUT_UNIT, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Data tests',
    title: 'Data tests: validate the dataset a pull request brings in, before anything trains on it',
    kind: 'Step',
    body: [
      'In ML a pull request can change the <strong>data</strong>, not just the code. validate_data.py checks the columns, at least 500 rows, no missing values, no negative measurements, a malignant share between 0.30 and 0.45, and that no test row also appears in train.',
      'On main it printed <strong>OK</strong> with exit code 0. The new snapshot had been merged twice by a script and had -1 written for “unknown”: it failed with <strong>6 negative measurements</strong> and <strong>17 test rows also in train</strong>.',
      'Duplicates across the split are <strong>leakage</strong>: the model is tested on rows it trained on, so the score looks better than it really is. The check hashes every row and compares the two parts.',
    ],
    example: { title: 'Data checks', steps: [
      'Schema and row count',
      'Missing and invalid values',
      'Label balance',
      'Train and test overlap',
    ] },
    note: { title: 'In practice', text: 'Run the same checks in CI on the data a change brings and in the production pipeline before scoring. Great Expectations, pandera and dbt tests write these as declarative rules, and DVC versions the data being checked.' },
    plain: [
      { term: 'data test', means: 'Automatic checks on a dataset.', everyday: 'Checking eggs before baking.', ai: 'validate_data.py.' },
      { term: 'leakage', means: 'Test data seen in training.', everyday: 'Seeing the exam before sitting it.', ai: '17 shared rows.' },
      { term: 'row hash', means: 'A fingerprint of a row.', everyday: 'A barcode for each item.', ai: 'hash_pandas_object.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Main data', value: 'OK, exit 0' },
      { label: 'Negative values', value: '6' },
      { label: 'Leaked test rows', value: '17', hot: true },
      { label: 'New data', value: 'exit 1' },
    ],
    view: () => row(
      table({ title: 'validate_data.py', cols: ['result'],
        rows: [['OK'], ['6 negative measurements'], ['17 test rows also in train']],
        lead: (i) => ['data.csv on main', 'data_new.csv', 'data_new.csv'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_DATA, 'python', 'data_tests.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Quality gate',
    title: 'A model quality gate: train in CI, compare with main’s baseline, fail the build on a regression',
    kind: 'Step',
    body: [
      'train.py writes <strong>metrics.json</strong>: accuracy, recall, AUC and p95 latency per row. The numbers from main are saved as <strong>baseline.json</strong>. gate.py compares them with rules: accuracy may drop at most 0.01, recall at most 0.02, AUC at most 0.01, and p95 must stay under 5 ms.',
      'A pull request with C=0.5 passed every rule (accuracy 0.986, recall 0.9623). One with <strong>C=0.002</strong> fell to accuracy <strong>0.9441</strong> and recall <strong>0.8679</strong>: the gate exited with 1 and the merge was blocked.',
      'Recall matters most here: a missed malignant tumour costs far more than a false alarm. Gate on what the business cares about, plus latency and size.',
    ],
    example: { title: 'A gate checks', steps: [
      'Main metric vs baseline',
      'The costly error (recall)',
      'Latency and size',
      'Fixed test set and seed',
    ] },
    note: { title: 'In practice', text: 'Run with warnings visible: this scikit-learn 1.10 run warned that C is deprecated in favour of alpha and will be removed in 1.14. Treating warnings as errors in CI finds such changes before an upgrade breaks training.' },
    plain: [
      { term: 'quality gate', means: 'A pass or fail rule on metrics.', everyday: 'A minimum grade to graduate.', ai: 'gate.py.' },
      { term: 'baseline', means: 'The numbers to beat or match.', everyday: 'Last year’s record.', ai: 'baseline.json.' },
      { term: 'regression', means: 'Something got worse.', everyday: 'A repair that broke something else.', ai: 'recall 0.8679.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Baseline accuracy', value: '0.986' },
      { label: 'C=0.002 recall', value: '0.8679', hot: true },
      { label: 'Recall limit', value: '-0.02' },
      { label: 'Gate exit', value: '1 (blocked)' },
    ],
    view: () => row(
      table({ title: 'gate results', cols: ['baseline', 'C=0.5', 'C=0.002'],
        rows: [['0.986', '0.986', '0.9441'], ['0.9623', '0.9623', '0.8679'], ['0.9958', '0.9956', '0.9836'], ['exit', '0', '1']],
        lead: (i) => ['accuracy', 'recall', 'AUC', 'gate'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_GATE, 'python', 'quality_gate.py'), output(OUT_GATE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i >= 5 && i <= 8 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Behavioural tests',
    title: 'Behavioural tests: does the model act sensibly? A leaky model scored well and still failed',
    kind: 'Step',
    body: [
      'A good score does not prove sensible behaviour. Three tests from the <strong>CheckList</strong> idea: <strong>invariance</strong> (0.1% measurement noise flipped 0.00% of predictions), <strong>direction</strong> (a 30% larger tumour never lowered the risk) and <strong>obvious cases</strong> (40 of 40 smallest and largest tumours right).',
      'Slices check groups separately: small and large tumours both scored <strong>0.986</strong>. An average can hide one group that fails.',
      'A second model trained on an export that carried a <strong>record_id</strong> following the label. Shuffling that id, which should change nothing, flipped <strong>11.9%</strong> of predictions: it learned a shortcut, and the invariance test failed.',
    ],
    example: { title: 'Behavioural checks', steps: [
      'Invariance: noise, names, ids',
      'Direction: more risk, higher score',
      'Obvious cases right',
      'Slices: groups separately',
    ] },
    note: { title: 'In practice', text: 'Write behavioural tests with domain experts, keep them in the same test suite as the gate, and add a slice test for every group that matters for fairness or the business, such as region, age band or device.' },
    plain: [
      { term: 'invariance test', means: 'Irrelevant change, same answer.', everyday: 'Your name shouldn’t change your exam mark.', ai: '0.00% flipped.' },
      { term: 'directional test', means: 'A change should push one way.', everyday: 'More rain, more umbrellas sold.', ai: 'Bigger tumour, higher risk.' },
      { term: 'shortcut learning', means: 'The model uses a cheat clue.', everyday: 'Guessing answers from the font.', ai: 'record_id, 11.9%.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Noise flips', value: '0.00%' },
      { label: 'Obvious cases', value: '40 of 40' },
      { label: 'Slice accuracy', value: '0.986 / 0.986' },
      { label: 'Leaky id flips', value: '11.9%', hot: true },
    ],
    view: () => row(
      table({ title: 'behavioural checks', cols: ['result'],
        rows: [['0.00% flipped, pass'], ['0.0% lowered, pass'], ['40 of 40, pass'], ['11.9% flipped, FAIL']],
        lead: (i) => ['invariance (noise)', 'direction (size)', 'obvious cases', 'leaky model (id)'][i], rowTone: (i) => (i === 3 ? 'drop' : 'keep') }),
      col(codeBox(PY_BEHAVE, 'python', 'behaviour_tests.py'), output(OUT_BEHAVE, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'GitHub Actions',
    title: 'The pipeline as code: a GitHub Actions workflow with jobs, steps and needs',
    kind: 'Step',
    body: [
      'A workflow is a YAML file in <strong>.github/workflows</strong>. <strong>on: pull_request</strong> with <strong>paths</strong> runs it only when Python files, the data or params change. <strong>jobs</strong> hold <strong>steps</strong>: uses runs a ready-made action (checkout, setup-python with a pip cache), run runs a command.',
      '<strong>needs: test</strong> makes train-and-gate wait for test. On the refactor branch pytest failed, train-and-gate was <strong>skipped</strong>, and the branch was <strong>blocked</strong>. On the fix branch all four run steps passed and it was mergeable.',
      'A small trap: PyYAML reads the key <strong>on</strong> as <strong>True</strong> (YAML 1.1). GitHub reads it correctly, but your own scripts that parse workflows should expect it.',
    ],
    example: { title: 'Workflow pieces', steps: [
      'on: trigger and path filter',
      'jobs with runs-on',
      'steps: uses and run',
      'needs, cache, artifacts',
    ] },
    note: { title: 'In practice', text: 'Make main a protected branch that needs the workflow to pass before merging. Use self-hosted or GPU runners only for heavy training, and upload the model as an artifact so the deploy job uses the exact file that was tested.' },
    plain: [
      { term: 'workflow', means: 'An automated pipeline file.', everyday: 'A checklist a robot follows.', ai: 'ml-ci.yml.' },
      { term: 'job', means: 'A group of steps on one machine.', everyday: 'One station on a production line.', ai: 'train-and-gate.' },
      { term: 'needs', means: 'Run after another job passes.', everyday: 'Paint only after the wall is built.', ai: 'needs: test.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Trigger', value: 'pull_request + paths' },
      { label: 'Refactor', value: 'blocked', hot: true },
      { label: 'Fix', value: 'mergeable' },
      { label: 'PyYAML key on', value: 'True' },
    ],
    view: () => row(
      table({ title: 'pipeline runs', cols: ['test', 'train-and-gate', 'result'],
        rows: [['FAILED', 'skipped', 'blocked'], ['ok', 'ok', 'mergeable']],
        lead: (i) => ['refactor', 'fix'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_ACTIONS, 'python', 'github_actions.py'), output(OUT_ACTIONS, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 10 ? 'keep' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Deliver to staging',
    title: 'Continuous delivery: a versioned bundle, deployed to staging, smoke-tested, then promoted',
    kind: 'Step',
    body: [
      'After merge, CD builds a <strong>bundle</strong>: model.pkl, the feature code, params and metrics, plus a <strong>manifest</strong> with a hash of each file. Version <strong>2026.12.18-1</strong> carries its own feature code, so serving can never use different scaling.',
      'The bundle went to <strong>staging</strong>, a FastAPI server, and four <strong>smoke tests</strong> ran: health showed the right version, a large tumour scored 1.0000 and a small one 0.0000, 29 values were rejected with <strong>422</strong>, and p95 latency was <strong>2.7 ms</strong> against a 50 ms limit.',
      'All passed, so <strong>release/PRODUCTION</strong> was pointed at the version. Promotion is a pointer change, which also makes rollback a pointer change.',
    ],
    example: { title: 'CD stages', steps: [
      'Build a versioned bundle',
      'Deploy to staging',
      'Smoke test it',
      'Promote by moving a pointer',
    ] },
    note: { title: 'In practice', text: 'Usually the bundle is a container image tagged with the git SHA and pushed to a registry, and staging and production run the same image. The pointer is a registry alias (as in MLflow) or a deployment tag in Kubernetes.' },
    plain: [
      { term: 'bundle', means: 'Everything needed to serve one version.', everyday: 'A packed suitcase.', ai: 'model + features + manifest.' },
      { term: 'staging', means: 'A copy of production for testing.', everyday: 'A dress rehearsal.', ai: 'FastAPI on port 8765.' },
      { term: 'smoke test', means: 'Quick checks that it basically works.', everyday: 'Turning the car on before a trip.', ai: 'health, 422, p95.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Version', value: '2026.12.18-1' },
      { label: 'Bad input', value: '422' },
      { label: 'p95 latency', value: '2.7 ms', hot: true },
      { label: 'Smoke tests', value: '4 of 4 passed' },
    ],
    view: () => row(
      table({ title: 'staging smoke tests', cols: ['result'],
        rows: [['version 2026.12.18-1'], ['1.0000 / 0.0000'], ['422'], ['2.7 ms']],
        lead: (i) => ['health', 'known cases', 'bad input', 'p95 latency'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_DELIVER, 'python', 'deliver.py'), output(OUT_DELIVER, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Shadow and canary',
    title: 'Rolling out safely: shadow found the bug, the small canary missed it, then rollback fired',
    kind: 'Step',
    body: [
      'Version 2 had a bug that only very large tumours hit. In <strong>shadow mode</strong> it saw a copy of 1,000 live requests while users only saw v1: it agreed with v1 on <strong>99.8%</strong> and failed on <strong>21</strong>, with no user affected.',
      'In the <strong>canary</strong>, v2 got 5%, then 25%, then 50% of traffic. At 5% it handled only <strong>30 requests and saw no error</strong>: small stages miss rare bugs. At 50% its error rate was <strong>1.7%</strong> against 0.0%.',
      'The rule “v2 errors above v1 + 1 point” fired an <strong>automatic rollback</strong> after 293 v2 requests. <strong>Blue-green</strong> keeps two full environments and switches all traffic at once, so rollback is one switch back.',
    ],
    example: { title: 'Rollout strategies', steps: [
      'Shadow: copy traffic, log only',
      'Canary: small share, growing',
      'Blue-green: switch all at once',
      'A/B test: compare business metrics',
    ] },
    note: { title: 'In practice', text: 'Size each canary stage so it sees enough requests to catch the error rates you care about, compare canary and stable at the same time, and automate rollback. Argo Rollouts, Flagger and cloud load balancers do traffic splitting for you.' },
    plain: [
      { term: 'shadow mode', means: 'New model runs, answers hidden.', everyday: 'A trainee who shadows a pilot.', ai: '21 failures, no user.' },
      { term: 'canary', means: 'A small share of real traffic first.', everyday: 'Tasting before serving.', ai: '5%, 25%, 50%.' },
      { term: 'rollback', means: 'Go back to the old version.', everyday: 'Undo.', ai: 'after 293 requests.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Shadow failures', value: '21 of 1,000' },
      { label: '5% stage', value: '30 requests, 0 errors' },
      { label: '50% errors', value: '1.7% vs 0.0%', hot: true },
      { label: 'Rollback after', value: '293 v2 requests' },
    ],
    view: () => row(
      table({ title: 'canary stages', cols: ['v2 requests', 'v2 errors', 'v1 errors'],
        rows: [['30', '0.0%', '0.0%'], ['142', '0.7%', '0.0%'], ['293', '1.7%', '0.0%']],
        lead: (i) => ['5%', '25%', '50%'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_ROLLOUT, 'python', 'rollout.py'), output(OUT_ROLLOUT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'CI for prompts',
    title: 'CI for LLM prompts: every prompt change runs an eval set and a gate, like a model change',
    kind: 'Step',
    body: [
      'An order bot turns chat messages such as “2 kurtay size M, deliver to Lahore” into JSON with quantity, size and city. The <strong>eval set</strong> has 24 messages with the expected fields; the model here is a <strong>stand-in</strong> function, not a real LLM.',
      'Prompt v1 gave valid JSON with all fields right <strong>100%</strong> of the time at 10 output tokens. A “friendlier” v2 started some answers with “Sure! Here is your order:”, so JSON validity fell to <strong>67%</strong> and output tokens rose to <strong>38</strong>.',
      'The gate required 100% valid JSON, no fewer correct fields than v1 and at most 20% more tokens. v2 <strong>failed</strong> and never reached users.',
    ],
    example: { title: 'Prompt gate checks', steps: [
      'Format: valid JSON',
      'Correctness vs expected',
      'Cost: tokens per call',
      'Safety and refusals',
    ] },
    note: { title: 'In practice', text: 'Version prompts in git, run the eval only when prompt files change, cache LLM responses for unchanged cases, and use structured output or JSON mode where the provider offers it. Tools such as promptfoo, DeepEval and MLflow evaluate run these suites in CI.' },
    plain: [
      { term: 'eval set', means: 'Fixed inputs with expected outputs.', everyday: 'A practice exam with an answer key.', ai: '24 order messages.' },
      { term: 'prompt regression', means: 'A prompt change made results worse.', everyday: 'New wording that confuses staff.', ai: 'JSON 100% → 67%.' },
      { term: 'stand-in model', means: 'A fake used to test the pipeline.', everyday: 'A crash-test dummy.', ai: 'stand_in_llm.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Eval cases', value: '24' },
      { label: 'v1 JSON valid', value: '100%' },
      { label: 'v2 JSON valid', value: '67%', hot: true },
      { label: 'Tokens', value: '10 → 38' },
    ],
    view: () => row(
      table({ title: 'prompt gate (stand-in model)', cols: ['JSON valid', 'fields right', 'tokens', 'gate'],
        rows: [['100%', '100%', '10', 'pass'], ['67%', '67%', '38', 'FAIL']],
        lead: (i) => ['prompt v1', 'prompt v2'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_PROMPTS, 'python', 'prompt_ci.py'), output(OUT_PROMPTS, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Continuous training',
    title: 'Continuous training and the whole picture: triggers, secrets and every check on the way',
    kind: 'Step',
    body: [
      'Different events start different pipelines. A pull request runs <strong>CI</strong>; a merge runs <strong>CD</strong>; new labelled data or a drift alert runs <strong>continuous training (CT)</strong>: validate, retrain, gate against production, register, then shadow and canary.',
      'Keys never go in code. A secret scan on a diff found <strong>2 findings</strong> (an OpenAI-style key and an AWS access key) and blocked it; the line reading the key from the environment, filled by CI’s secret store, passed.',
      'In this lesson <strong>25 checks</strong> stood between a commit and production. Google’s MLOps write-up calls a manual process level 0, an automated training pipeline level 1, and CI/CD that builds and tests the pipeline itself level 2.',
    ],
    example: { title: 'Triggers', steps: [
      'Pull request: CI',
      'Merge: CD',
      'New data or drift: CT',
      'Bad canary: rollback',
    ] },
    note: { title: 'Interview tip', text: 'Cover what can change in ML (code, data, model, prompts), training-serving skew, unit, data and behavioural tests, a quality gate with a baseline and noise-aware limits, a workflow with jobs and needs, bundles and staging smoke tests, shadow, canary and blue-green with rollback, prompt CI, continuous training triggers, secrets, and the MLOps levels.' },
    plain: [
      { term: 'continuous training', means: 'Retrain automatically on triggers.', everyday: 'A gardener who prunes when needed.', ai: 'New data, drift.' },
      { term: 'secret scan', means: 'Search diffs for keys.', everyday: 'A bag check at the door.', ai: '2 findings.' },
      { term: 'MLOps level', means: 'How automated the setup is.', everyday: 'Manual, semi-automatic, automatic car.', ai: 'Level 0, 1, 2.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Pipelines', value: 'CI, CD, CT' },
      { label: 'Secret findings', value: '2 (blocked)' },
      { label: 'Checks in this lesson', value: '25', hot: true },
      { label: 'MLOps levels', value: '0, 1, 2' },
    ],
    view: () => row(
      col(
        table({ title: 'what triggers what', cols: ['runs'],
          rows: [['CI: tests, gate'], ['CD: bundle, staging, promote'], ['CT: retrain, gate, register'], ['rollback']],
          lead: (i) => ['pull request', 'merge to main', 'new data or drift', 'bad canary'][i] }),
        callout('Test code, data and model on every change, gate against the production baseline with noise-aware limits, ship a versioned bundle through staging, roll out with shadow and canary and automatic rollback, gate prompts like models, and retrain on data or drift with the same checks.', 'hot'),
      ),
      col(codeBox(PY_CT, 'python', 'continuous_training.py'), output(OUT_CT, { title: 'Output', tone: (i) => (i === 6 ? 'drop' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about CI/CD Pipelines for ML',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 5 and 8 come up most: why ML needs more than code tests, quality gates, behavioural tests, and shadow vs canary vs blue-green. Expect a follow-up on training-serving skew and on retraining triggers.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a real pipeline: pull requests run pytest, data checks and a training job with a gate against the registry’s champion; merges build a container tagged with the git SHA, deploy to staging and run smoke tests; production rollout goes through shadow and canary with automatic rollback on error rate or latency; prompt changes run an eval suite; and drift alerts or new labels start retraining with the same gates.' },
    view: () => row(col(...CICD_QA.slice(0, 5)), col(...CICD_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is a gate decision; 2 is canary size; 3 is CI minutes; 4 is test-set noise; 5 is rollback cost.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add CI/CD to a model of yours: write three unit tests including one row vs batch, a data check script, a train script that writes metrics.json and a gate that compares with a saved baseline, a GitHub Actions workflow that runs them on pull requests, and a staging smoke test for your API.' },
    lines: part(11),
    view: () => row(
      col(...CICD_PRACTICE_CARDS),
      col(
        codeBox(CICD_PY_PRACTICE, 'python', 'practice.py'),
        output(CICD_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
