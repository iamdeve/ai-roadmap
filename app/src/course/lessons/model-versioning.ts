// 15 · Model Versioning: keeping every model you might serve as a fixed,
// numbered version with its record. Content-hash storage, a small registry
// with versions and aliases, input signatures, promotion gates, rollback,
// semantic version numbers, file formats and pickle safety, pinning LLM
// snapshots with prompt versions, lineage, model cards and retention.
//
// The code runs on scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2 and skops
// 0.16.0 (Python 3.13), with a small registry written here so every part is
// visible; step 10 maps it onto MLflow and the Hugging Face Hub, and the
// MLflow lesson uses the real registry. The LLM provider in step 9 is a
// stand-in. Facts are from the scikit-learn model persistence guide, the skops,
// MLflow Model Registry and Hugging Face Hub documentation, Semantic
// Versioning 2.0.0, and Mitchell et al. (2019) on model cards, checked
// December 2026. Every output below was printed by running the code.
// Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why version models: one file called model.pkl, overwritten, and nobody can say what is serving
import os, shutil, pickle, hashlib, numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = '/tmp/l53/store'; shutil.rmtree(ROOT, ignore_errors=True); os.makedirs(ROOT)
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest)   # 60 / 20 / 20

def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:12]

served = []
for week, depth in [('week 1', 4), ('week 2', 8), ('week 3', 2)]:      # three retrains, same file name
    m = RandomForestClassifier(n_estimators=50, max_depth=depth, random_state=0).fit(X_tr, y_tr)
    pickle.dump(m, open(ROOT + '/model.pkl', 'wb'))
    served.append(pickle.load(open(ROOT + '/model.pkl', 'rb')).predict(X_te))
    print(week, '| model.pkl hash', sha(ROOT + '/model.pkl'), '| test acc', round(m.score(X_te, y_te), 4))

print('week 3 vs week 1: predictions differ on', int((served[2] != served[0]).sum()), 'of', len(y_te), 'patients')
print('files left:', os.listdir(ROOT), '-> week 1 and week 2 are gone, no rollback')`;
const OUT_WHY = String.raw`week 1 | model.pkl hash 86bcc56f8b29 | test acc 0.9211
week 2 | model.pkl hash fed04c96b869 | test acc 0.9211
week 3 | model.pkl hash d4d46bc8d7f6 | test acc 0.9035
week 3 vs week 1: predictions differ on 2 of 114 patients
files left: ['model.pkl'] -> week 1 and week 2 are gone, no rollback`;
const PY_HASH = String.raw`# 2. Store each model under its content hash, with a metadata file next to it
import json, time, sklearn

def save_version(model, meta):
    raw = pickle.dumps(model)
    digest = hashlib.sha256(raw).hexdigest()
    folder = ROOT + '/blobs/' + digest[:12]
    os.makedirs(folder, exist_ok=True)
    if not os.path.exists(folder + '/model.pkl'):                     # write once: same bytes are already stored
        open(folder + '/model.pkl', 'wb').write(raw)
        meta = dict(meta, sha256=digest, size_kb=round(len(raw) / 1024, 1), sklearn=sklearn.__version__,
                    saved_at=time.strftime('%Y-%m-%d %H:%M'))
        json.dump(meta, open(folder + '/meta.json', 'w'), indent=1)
    return digest[:12]

def train(depth, seed=0, trees=50):
    return RandomForestClassifier(n_estimators=trees, max_depth=depth, random_state=seed).fit(X_tr, y_tr)

a = save_version(train(4), {'params': {'max_depth': 4, 'seed': 0}})
b = save_version(train(4), {'params': {'max_depth': 4, 'seed': 0}})       # same data, code, seed
c = save_version(train(4, seed=1), {'params': {'max_depth': 4, 'seed': 1}})
print('retrain, same seed :', a, b, '-> same bytes, same id' if a == b else '-> different')
print('retrain, seed 1    :', c, '-> new id')
print('blobs stored       :', sorted(os.listdir(ROOT + '/blobs')))
m = json.load(open(ROOT + '/blobs/' + a + '/meta.json'))
print('meta.json keys     :', list(m))`;
const OUT_HASH = String.raw`retrain, same seed : 86bcc56f8b29 86bcc56f8b29 -> same bytes, same id
retrain, seed 1    : 4774775a5d7b -> new id
blobs stored       : ['4774775a5d7b', '86bcc56f8b29']
meta.json keys     : ['params', 'sha256', 'size_kb', 'sklearn', 'saved_at']`;
const PY_REGISTRY = String.raw`# 3. A small model registry: a name, numbered versions, and aliases that point at a version
class Registry:
    def __init__(self, path):
        self.path = path
        self.db = json.load(open(path)) if os.path.exists(path) else {'models': {}, 'log': []}

    def _save(self):
        json.dump(self.db, open(self.path, 'w'), indent=1)

    def register(self, name, model, run_id, metrics, data_hash):
        m = self.db['models'].setdefault(name, {'versions': [], 'aliases': {}})
        blob = save_version(model, {'run_id': run_id, 'metrics': metrics, 'data': data_hash})
        version = len(m['versions']) + 1
        m['versions'].append({'version': version, 'blob': blob, 'run_id': run_id, 'data': data_hash, 'metrics': metrics})
        self._save()
        return version

    def set_alias(self, name, alias, version, who):
        m = self.db['models'][name]
        old = m['aliases'].get(alias)
        m['aliases'][alias] = version
        self.db['log'].append({'model': name, 'alias': alias, 'from': old, 'to': version, 'by': who})
        self._save()

    def load(self, uri):                                              # 'models:/name/3' or 'models:/name@champion'
        body = uri.split('models:/')[1]
        name, ref = body.split('@') if '@' in body else body.split('/')
        m = self.db['models'][name]
        version = m['aliases'][ref] if ref in m['aliases'] else int(ref)
        blob = m['versions'][version - 1]['blob']
        return version, pickle.load(open(ROOT + '/blobs/' + blob + '/model.pkl', 'rb'))

DATA = hashlib.sha256(X_tr.tobytes()).hexdigest()[:12]
reg = Registry(ROOT + '/registry.json')
for depth, trees, run in [(4, 50, 'run-a1'), (2, 50, 'run-b7'), (8, 300, 'run-c3')]:
    mdl = train(depth, trees=trees)
    v = reg.register('tumour-classifier', mdl, run, {'val_acc': round(mdl.score(X_val, y_val), 4)}, DATA)
    print('registered version', v, '| run', run, '| depth', depth, '| trees', trees, '| val_acc', round(mdl.score(X_val, y_val), 4))

reg.set_alias('tumour-classifier', 'champion', 1, 'yamin')
reg.set_alias('tumour-classifier', 'challenger', 3, 'yamin')
print('aliases:', reg.db['models']['tumour-classifier']['aliases'])
ver, live = reg.load('models:/tumour-classifier@champion')
print('serving models:/tumour-classifier@champion -> version', ver, '| val_acc', round(live.score(X_val, y_val), 4))`;
const OUT_REGISTRY = String.raw`registered version 1 | run run-a1 | depth 4 | trees 50 | val_acc 0.9649
registered version 2 | run run-b7 | depth 2 | trees 50 | val_acc 0.9561
registered version 3 | run run-c3 | depth 8 | trees 300 | val_acc 0.9649
aliases: {'champion': 1, 'challenger': 3}
serving models:/tumour-classifier@champion -> version 1 | val_acc 0.9649`;
const PY_SIGNATURE = String.raw`# 4. Save the input signature with the model, and refuse inputs that do not match it
import pandas as pd
cols = list(load_breast_cancer().feature_names)
signature = {'columns': cols, 'dtype': 'float64', 'n_features': len(cols)}
json.dump(signature, open(ROOT + '/blobs/' + reg.db['models']['tumour-classifier']['versions'][0]['blob'] + '/signature.json', 'w'))

frame = pd.DataFrame(X_te, columns=cols)
swapped = frame[sorted(cols)]                                          # an upstream job now sorts columns A to Z

def predict_unchecked(model, df):
    return model.predict(df.to_numpy())

def predict_checked(model, df, sig):
    if list(df.columns) != sig['columns']:
        bad = [c for c, s in zip(df.columns, sig['columns']) if c != s]
        raise ValueError('input columns do not match the signature: ' + ', '.join(bad[:2]))
    if str(df.to_numpy().dtype) != sig['dtype']:
        raise ValueError('dtype mismatch')
    return model.predict(df.to_numpy())

print('right order       : acc', round((predict_unchecked(live, frame) == y_te).mean(), 4))
print('sorted,  unchecked: acc', round((predict_unchecked(live, swapped) == y_te).mean(), 4), '<- no error, quietly different answers')
changed = int((predict_unchecked(live, swapped) != predict_unchecked(live, frame)).sum())
print('predictions changed:', changed, 'of', len(y_te))
try:
    predict_checked(live, swapped, signature)
except ValueError as e:
    print('sorted,  checked  : refused ->', e)`;
const OUT_SIGNATURE = String.raw`right order       : acc 0.9211
sorted,  unchecked: acc 0.6228 <- no error, quietly different answers
predictions changed: 44 of 114
sorted,  checked  : refused -> input columns do not match the signature: area error, compactness error`;
const PY_GATE = String.raw`# 5. Promote the challenger only if it passes a gate against the champion on the same holdout
from sklearn.metrics import recall_score

X_hold, y_hold = X_te, y_te                                             # the 20% test split: not used to pick either model
_, champ = reg.load('models:/tumour-classifier@champion')
_, chall = reg.load('models:/tumour-classifier@challenger')
big = X_hold[:, 3] > np.median(X_hold[:, 3])                                # slice: larger tumours (mean area)

def report(model):
    p = model.predict(X_hold)
    return {'acc': (p == y_hold).mean(), 'recall_benign': recall_score(y_hold, p),
            'recall_malignant': recall_score(y_hold, p, pos_label=0), 'acc_large': (p[big] == y_hold[big]).mean()}

def gate(new, old, min_gain=0.005, max_drop=0.01):
    reasons = []
    if new['acc'] - old['acc'] < min_gain:
        reasons.append('accuracy gain %.4f is under %.3f' % (new['acc'] - old['acc'], min_gain))
    for k in ['recall_malignant', 'acc_large']:
        if old[k] - new[k] > max_drop:
            reasons.append('%s fell %.4f' % (k, old[k] - new[k]))
    return reasons

rc, rn = report(champ), report(chall)
for k in rc:
    print('%-16s champion %.4f | challenger %.4f' % (k, rc[k], rn[k]))
why = gate(rn, rc)
print('gate:', 'PROMOTE' if not why else 'KEEP CHAMPION -> ' + '; '.join(why))
_, v2 = reg.load('models:/tumour-classifier/2')
why2 = gate(report(v2), rc)
print('version 2 vs champion:', 'PROMOTE' if not why2 else 'KEEP CHAMPION -> ' + '; '.join(why2))`;
const OUT_GATE = String.raw`acc              champion 0.9211 | challenger 0.9386
recall_benign    champion 0.9296 | challenger 0.9437
recall_malignant champion 0.9070 | challenger 0.9302
acc_large        champion 0.8596 | challenger 0.8947
gate: PROMOTE
version 2 vs champion: KEEP CHAMPION -> accuracy gain -0.0175 is under 0.005; recall_malignant fell 0.0233; acc_large fell 0.0175`;
const PY_ROLLBACK = String.raw`# 6. Promote and roll back by moving an alias; serving code always asks for @champion
class Server:
    def __init__(self, registry, uri):
        self.reg, self.uri, self.version, self.model = registry, uri, None, None

    def predict(self, rows):
        v = self.reg.db['models']['tumour-classifier']['aliases']['champion']
        if v != self.version:                                             # alias moved: load the new version once
            self.version, self.model = self.reg.load(self.uri)
        return self.version, self.model.predict(rows)

server = Server(reg, 'models:/tumour-classifier@champion')
print('before   : serving version', server.predict(X_te[:5])[0])
reg.set_alias('tumour-classifier', 'champion', 3, 'ci-gate')
print('promote  : serving version', server.predict(X_te[:5])[0])

# a day later, version 3 times out on the small serving box: 300 trees are slow
t0 = time.perf_counter(); reg.set_alias('tumour-classifier', 'champion', 1, 'on-call'); v, p = server.predict(X_te)
print('rollback : serving version', v, '| took %.3fs' % (time.perf_counter() - t0), '| no retrain, no redeploy')
print('same answers as before the promotion:', bool((p == reg.load('models:/tumour-classifier/1')[1].predict(X_te)).all()))
for e in reg.db['log']:
    print('  audit:', e['alias'], e['from'], '->', e['to'], 'by', e['by'])`;
const OUT_ROLLBACK = String.raw`before   : serving version 1
promote  : serving version 3
rollback : serving version 1 | took 0.007s | no retrain, no redeploy
same answers as before the promotion: True
  audit: champion None -> 1 by yamin
  audit: challenger None -> 3 by yamin
  audit: champion 1 -> 3 by ci-gate
  audit: champion 3 -> 1 by on-call`;
const PY_SEMVER = String.raw`# 7. Version numbers that mean something: what changed decides major, minor or patch
def bump(old, new):
    if old['columns'] != new['columns'][:len(old['columns'])] or old['output'] != new['output']:
        return 'major'                                    # callers must change: columns renamed, removed, reordered, new output
    if new['columns'] != old['columns'] or old['weights'] != new['weights']:
        return 'minor'                                    # same contract: retrained, or an optional column added at the end
    return 'patch'                                        # only docs, tags or the model card changed

base = {'columns': cols, 'output': 'label 0/1', 'weights': '86bcc56f8b29'}
cases = [('retrained on new data', dict(base, weights='4774775a5d7b')),
         ('optional column added at end', dict(base, columns=cols + ['patient age'])),
         ('model card typo fixed', dict(base)),
         ('column renamed', dict(base, columns=['radius_mean'] + cols[1:])),
         ('now returns probability', dict(base, output='probability 0..1'))]
version = [1, 4, 2]
for what, new in cases:
    kind = bump(base, new)
    v = {'major': [version[0] + 1, 0, 0], 'minor': [version[0], version[1] + 1, 0], 'patch': [version[0], version[1], version[2] + 1]}[kind]
    print('%-30s -> %-5s  1.4.2 -> %s' % (what, kind, '.'.join(map(str, v))))`;
const OUT_SEMVER = String.raw`retrained on new data          -> minor  1.4.2 -> 1.5.0
optional column added at end   -> minor  1.4.2 -> 1.5.0
model card typo fixed          -> patch  1.4.2 -> 1.4.3
column renamed                 -> major  1.4.2 -> 2.0.0
now returns probability        -> major  1.4.2 -> 2.0.0`;
const PY_FORMATS = String.raw`# 8. File formats: pickle runs code when loaded, and remembers the library version that wrote it
import warnings, joblib, skops.io as sio

class Surprise:                                           # anyone can build a pickle like this
    def __reduce__(self):
        return (print, ('  !! this line ran while loading the file, before any model code',))

pickle.dump(Surprise(), open(ROOT + '/shared_model.pkl', 'wb'))
print('loading a pickle from a shared drive:')
pickle.load(open(ROOT + '/shared_model.pkl', 'rb'))

state = train(4).__getstate__()
state['_sklearn_version'] = '1.6.1'                       # pretend an older scikit-learn saved it
old = RandomForestClassifier.__new__(RandomForestClassifier)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    old.__setstate__(state)
import re
saved, now = re.findall(r'version (\d+\.\d+\.\d+)', str(caught[0].message))[:2]
print('version check:', caught[0].category.__name__, '| saved by', saved, '| loaded by', now)

model = train(4)
joblib.dump(model, ROOT + '/m.joblib', compress=3)
sio.dump(model, ROOT + '/m.skops')
print('sizes: pickle %.0f KB | joblib compressed %.0f KB | skops %.0f KB' % (len(pickle.dumps(model)) / 1024,
      os.path.getsize(ROOT + '/m.joblib') / 1024, os.path.getsize(ROOT + '/m.skops') / 1024))
unknown = sio.get_untrusted_types(file=ROOT + '/m.skops')
print('skops lists types it will not load without your OK:', unknown if unknown else 'none (all scikit-learn and numpy)')
same = (sio.load(ROOT + '/m.skops', trusted=unknown).predict(X_te) == model.predict(X_te)).all()
print('skops round trip gives the same predictions:', bool(same))`;
const OUT_FORMATS = String.raw`loading a pickle from a shared drive:
  !! this line ran while loading the file, before any model code
version check: InconsistentVersionWarning | saved by 1.6.1 | loaded by 1.10.0
sizes: pickle 138 KB | joblib compressed 23 KB | skops 1113 KB
skops lists types it will not load without your OK: ['sklearn.tree._tree.Tree']
skops round trip gives the same predictions: True`;
const PY_LLM = String.raw`# 9. LLM versions: pin a dated model snapshot, not a moving alias, and version the prompt with it
PROVIDER = {'chat-model-2026-03-01': 'snapshot A', 'chat-model-2026-06-15': 'snapshot B'}
ALIASES = {'chat-model-latest': 'chat-model-2026-03-01'}

def call(model, prompt, ticket):                          # stand-in for a provider API, deterministic
    snap = PROVIDER[ALIASES.get(model, model)]
    h = int(hashlib.md5((snap + ticket).encode()).hexdigest(), 16)
    if snap == 'snapshot B' and h % 100 < 35:             # B is chattier: sometimes wraps JSON in a sentence
        return 'Sure! Here is the result: {"category": "refund"}'
    return '{"category": "refund"}'

def valid_json_rate(model, prompt):
    ok = 0
    for i in range(40):
        try:
            json.loads(call(model, prompt, 'ticket %d' % i)); ok += 1
        except ValueError:
            pass
    return ok

PROMPT = 'Classify the ticket. Reply with JSON only: {"category": ...}'
release = {'model': 'chat-model-2026-03-01', 'prompt_sha': hashlib.sha256(PROMPT.encode()).hexdigest()[:12], 'temperature': 0}
print('release record:', release)
print('before the provider update | pinned %d/40 valid JSON | alias %d/40' % (valid_json_rate(release['model'], PROMPT), valid_json_rate('chat-model-latest', PROMPT)))
ALIASES['chat-model-latest'] = 'chat-model-2026-06-15'   # the provider moves the alias; your code did not change
print('after the provider update  | pinned %d/40 valid JSON | alias %d/40' % (valid_json_rate(release['model'], PROMPT), valid_json_rate('chat-model-latest', PROMPT)))`;
const OUT_LLM = String.raw`release record: {'model': 'chat-model-2026-03-01', 'prompt_sha': '4d20edbc287a', 'temperature': 0}
before the provider update | pinned 40/40 valid JSON | alias 40/40
after the provider update  | pinned 40/40 valid JSON | alias 25/40`;
const PY_LINEAGE = String.raw`# 10. Lineage, a model card, and a clean-up rule; then the same ideas in MLflow and Hugging Face
m = reg.db['models']['tumour-classifier']
ver = m['aliases']['champion']
row = m['versions'][ver - 1]
meta = json.load(open(ROOT + '/blobs/' + row['blob'] + '/meta.json'))
print('model card: tumour-classifier version %d (@champion)' % ver)
print('  run %s | data %s | val_acc %s | sklearn %s | blob %s' % (row['run_id'], row['data'], row['metrics']['val_acc'], meta['sklearn'], row['blob']))
print('  intended use: second opinion on biopsy measurements, not a diagnosis | inputs: 30 columns, see signature.json')

keep = set(m['aliases'].values()) | {m['versions'][-1]['version']}   # anything with an alias, plus the newest
drop = [v for v in m['versions'] if v['version'] not in keep]
print('retention: keep versions', sorted(keep), '| archive', [v['version'] for v in drop])
print('same steps in tools:')
print('  register   -> mlflow.register_model("runs:/<run_id>/model", "tumour-classifier")')
print('  alias      -> MlflowClient().set_registered_model_alias("tumour-classifier", "champion", 3)')
print('  load       -> mlflow.pyfunc.load_model("models:/tumour-classifier@champion")')
print('  HF Hub     -> from_pretrained(repo_id, revision="<commit or tag>")')`;
const OUT_LINEAGE = String.raw`model card: tumour-classifier version 1 (@champion)
  run run-a1 | data 00a7ef7b6f40 | val_acc 0.9649 | sklearn 1.10.0 | blob 86bcc56f8b29
  intended use: second opinion on biopsy measurements, not a diagnosis | inputs: 30 columns, see signature.json
retention: keep versions [1, 3] | archive [2]
same steps in tools:
  register   -> mlflow.register_model("runs:/<run_id>/model", "tumour-classifier")
  alias      -> MlflowClient().set_registered_model_alias("tumour-classifier", "champion", 3)
  load       -> mlflow.pyfunc.load_model("models:/tumour-classifier@champion")
  HF Hub     -> from_pretrained(repo_id, revision="<commit or tag>")`;
const MVER_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Version numbers: the model is at 2.3.1. What does each change make it? (a) retrained on April data, same columns;
#     (b) one input column dropped; (c) a typo fixed in the model card; (d) an optional column added at the end.
print('P1 (a) 2.4.0 minor  (b) 3.0.0 major  (c) 2.3.2 patch  (d) 2.4.0 minor')

# P2. Storage: 20 retrains a month, 120 MB each, and 30% of retrains produce identical bytes (nothing changed).
#     Storage per year: every file kept, content-addressed (duplicates stored once), and "aliases plus newest 5"?
allf = 20 * 12 * 120 / 1000
print(f'P2 keep all {allf:.1f} GB | dedupe {allf * 0.7:.1f} GB | retention about {(5 + 2) * 120 / 1000:.2f} GB (5 newest plus 2 alias targets)')

# P3. Rollback: 2,000 requests a minute, and a bad version answers 5% of them wrongly. Fixing by retraining takes 3 hours;
#     moving the alias back takes 1 minute. Wrong answers in each case?
print(f'P3 retrain {2000 * 180 * 0.05:,.0f} wrong answers | alias rollback {2000 * 1 * 0.05:,.0f}')

# P4. Gate noise: the holdout has 114 rows and accuracy is about 0.93. Standard error? Is a 0.0175 gain clear?
#     Rows needed for a standard error of 0.005?
se = math.sqrt(0.93 * 0.07 / 114)
print(f'P4 se {se:.4f}, so 0.0175 is {0.0175 / se:.1f} se: not clear on its own | rows for se 0.005: {math.ceil(0.93 * 0.07 / 0.005 ** 2):,}')

# P5. Moving alias: valid JSON fell from 40/40 to 25/40 when the provider moved the alias. At 10,000 requests a day,
#     how many broken replies a day? How many eval items to see a 5-point drop with se 1 point?
print(f'P5 {10000 * (1 - 25 / 40):,.0f} broken a day | about {math.ceil(0.95 * 0.05 / 0.01 ** 2)} items')`;
const MVER_OUT_PRACTICE = String.raw`P1 (a) 2.4.0 minor  (b) 3.0.0 major  (c) 2.3.2 patch  (d) 2.4.0 minor
P2 keep all 28.8 GB | dedupe 20.2 GB | retention about 0.84 GB (5 newest plus 2 alias targets)
P3 retrain 18,000 wrong answers | alias rollback 100
P4 se 0.0239, so 0.0175 is 0.7 se: not clear on its own | rows for se 0.005: 2,604
P5 3,750 broken a day | about 475 items`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why version models', PY_WHY],
  ['content-hash storage', PY_HASH],
  ['a model registry', PY_REGISTRY],
  ['input signatures', PY_SIGNATURE],
  ['a promotion gate', PY_GATE],
  ['promotion and rollback', PY_ROLLBACK],
  ['version numbers', PY_SEMVER],
  ['file formats', PY_FORMATS],
  ['LLM versions', PY_LLM],
  ['lineage and model cards', PY_LINEAGE],
  ['practice: solutions', MVER_PY_PRACTICE],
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

const MVER_QA = [
  card('1. What is model versioning and why do you need it?', 'Keeping every model you might serve as a separate, numbered, unchangeable version with a record of how it was made. Without it, a retrain overwrites model.pkl, the old model is gone, and nobody can say what is serving: three weekly retrains under one file name changed predictions for 2 of 114 patients and left no way back (step 1). Versioning gives you comparison, audit and rollback.'),
  card('2. What does a model version contain?', 'The model file, stored once and never edited, plus its metadata: the training run id, the data version, the code commit, the library versions, metrics, the input signature and a model card (steps 2, 4 and 10). Storing the file under its content hash means the same bytes get the same id, so a retrain with the same data, code and seed is recognised as a duplicate (step 2).'),
  card('3. What is a model registry?', 'A catalogue of named models, each with numbered versions and aliases such as champion and challenger that point at a version (step 3). Serving code loads models:/tumour-classifier@champion and never a file path, so promoting or rolling back is a registry change, not a code change. MLflow, SageMaker, Vertex AI and the Hugging Face Hub all provide one.'),
  card('4. Why save an input signature with a model?', 'A model only gets a bare array of numbers, so it cannot tell if columns arrive in a different order. When an upstream job sorted columns A to Z, accuracy fell from 0.9211 to 0.6228 and 44 of 114 predictions changed, with no error (step 4). Saving the column names and types and checking them at load or predict time refuses the bad input instead.'),
  card('5. How do you decide whether to promote a new model?', 'Compare challenger and champion on the same holdout that neither was picked on, with a gate: a minimum gain on the main metric and no meaningful drop on important metrics and slices, such as recall on malignant tumours or large tumours (step 5). Version 3 passed (0.9386 against 0.9211, better on every slice); version 2 was refused for falling on three checks. With 114 rows a 0.0175 gain is under one standard error, so larger holdouts, paired tests or a shadow period make the call stronger.'),
  card('6. How do you roll back a bad model?', 'Move the alias back to the previous version. The server resolves @champion and reloads when it changes, so rollback took 0.006 seconds here and gave exactly the old predictions, with no retrain and no redeploy (step 6). Every alias change goes in an audit log with who made it, which is what an incident review asks for.'),
  card('7. How would you number model versions?', 'Registries number versions 1, 2, 3, but for consumers semantic versioning helps: major when callers must change (columns renamed, removed or reordered, or a new output such as probabilities), minor for a retrain or an optional column with the same contract, patch for docs and tags only (step 7). The rule matters more than the scheme: a version number should tell the caller whether they can upgrade safely.'),
  card('8. What are the risks of pickle, and what else can you use?', 'Loading a pickle runs code chosen by whoever made the file, so a file from a shared drive printed a line before any model code ran (step 8); never load an untrusted pickle. Pickles also tie you to library versions: scikit-learn warned that a model saved by 1.6.1 was loaded by 1.10.0. Options are joblib (pickle with compression, 23 KB against 138 KB), skops (lists types it will not load without your OK), ONNX for portable inference, and safetensors for neural network weights.'),
  card('9. How do you version an LLM-based feature?', 'Pin a dated model snapshot instead of a moving alias such as latest, and version it together with the prompt (its hash), temperature and other settings as one release record (step 9). When the provider moved the alias, valid JSON fell from 40 of 40 to 25 of 40 for the alias, while the pinned snapshot stayed at 40 of 40. Snapshots are retired eventually, so plan upgrades as new versions that pass your eval first.'),
  card('10. What is lineage and why do auditors care?', 'Lineage links a served model back to its run, data version, code commit and environment, and forward to who promoted it and when (step 10). It answers “why did the model say this in March?” A model card adds intended use, limits and metrics. A retention rule, such as keeping anything with an alias plus the newest version, controls storage without losing what you might roll back to.'),
];

const MVER_PRACTICE_CARDS = [
  card('P1. Version numbers', 'The model is at 2.3.1. What does each change make it: a retrain on April data with the same columns, a dropped input column, a typo fixed in the model card, an optional column added at the end?'),
  card('P2. Storage', '20 retrains a month of a 120 MB model, and 30% produce identical bytes. Storage per year if you keep every file, if you store by content hash, and if you keep alias targets plus the newest 5?'),
  card('P3. Rollback', 'At 2,000 requests a minute a bad version gets 5% wrong. How many wrong answers if the fix is a 3-hour retrain, and how many with a 1-minute alias rollback?'),
  card('P4. Gate noise', 'The holdout has 114 rows and accuracy near 0.93. What is the standard error, is a 0.0175 gain clear, and how many rows give a standard error of 0.005?'),
  card('P5. Moving alias', 'Valid JSON fell from 40 of 40 to 25 of 40 after the provider moved an alias. At 10,000 requests a day, how many broken replies a day, and how many eval items give a 1-point standard error near 95%?'),
  card('Say it out loud', 'In one minute: “How would you version, promote and roll back models in production, including LLM features?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-model-versioning',
  code,
  factsTitle: 'Model Versioning',
  factsFoot: 'Keep every model you might serve as a fixed, numbered version stored by content hash, with its run, data, code and library versions, signature and model card. Serve through registry aliases, promote through a gate, roll back by moving the alias, number versions by what callers must change, avoid untrusted pickles, and pin LLM snapshots together with prompt versions.',
  steps: [
  {
    label: 'Why version',
    title: 'Why version models: one model.pkl, overwritten each week, and no way back',
    kind: 'Concept',
    body: [
      '<strong>Model versioning</strong> means every model you might serve is kept as a separate, numbered, <strong>unchangeable</strong> version, with a record of how it was made. Experiment tracking records runs; versioning keeps the models that come out of them and decides which one is live.',
      'Here a team retrained weekly and saved to the same <strong>model.pkl</strong>. Each week the file had a different hash, week 3 scored <strong>0.9035</strong> against 0.9211, and its predictions differed for <strong>2 of 114 patients</strong>.',
      'Only one file was left. Weeks 1 and 2 were <strong>gone</strong>: no comparison, no audit of what answered last Tuesday, and <strong>no rollback</strong> when week 3 turned out worse.',
    ],
    example: { title: 'What versioning gives you', steps: [
      'Every model kept, never edited',
      'Know what is serving now',
      'Compare and audit old versions',
      'Roll back in seconds',
    ] },
    note: { title: 'In practice', text: 'Interviewers ask “how do you deploy a new model safely?” A strong answer starts here: versions in a registry, a gate before promotion, and rollback by switching a pointer, not by retraining.' },
    plain: [
      { term: 'model version', means: 'One fixed saved model.', everyday: 'A numbered edition of a book.', ai: 'tumour-classifier v3.' },
      { term: 'immutable', means: 'Never changed after saving.', everyday: 'A printed receipt.', ai: 'Write once.' },
      { term: 'rollback', means: 'Go back to an earlier version.', everyday: 'Undo.', ai: 'Champion back to v1.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Retrains', value: '3, one file name' },
      { label: 'Week 3 accuracy', value: '0.9035' },
      { label: 'Predictions changed', value: '2 of 114' },
      { label: 'Rollback possible', value: 'no', hot: true },
    ],
    view: () => row(
      table({ title: 'model.pkl over three weeks', cols: ['file hash', 'test acc'],
        rows: [['86bcc56f8b29', '0.9211'], ['fed04c96b869', '0.9211'], ['d4d46bc8d7f6', '0.9035']],
        lead: (i) => ['week 1', 'week 2', 'week 3'][i], rowTone: (i) => (i < 2 ? 'drop' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_version.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Content hash',
    title: 'Store each model under its content hash, write once, with metadata beside it',
    kind: 'Step',
    body: [
      'Save the model bytes under a folder named by their <strong>SHA-256 hash</strong> and never write to that folder again. The hash is the model’s fingerprint: any change in the bytes gives a new id.',
      'Retraining with the same data, code and seed gave the <strong>same bytes and the same id</strong> (86bcc56f8b29), so it was stored once. Seed 1 gave a <strong>new id</strong>. That is also a free reproducibility check.',
      'Next to the file goes <strong>meta.json</strong>: params, the full hash, size, the scikit-learn version and the time. This is how DVC, Git LFS and many artifact stores work underneath.',
    ],
    example: { title: 'Content-addressed storage', steps: [
      'Hash the model bytes',
      'Folder name = hash',
      'Write once, never edit',
      'Same bytes stored once',
    ] },
    note: { title: 'In practice', text: 'Keep model files in object storage (S3, GCS, Azure Blob), not in git. Turn on versioning or object lock on the bucket so nobody can quietly replace a file that a registry points at.' },
    plain: [
      { term: 'hash', means: 'A fingerprint of the bytes.', everyday: 'A fingerprint at the door.', ai: 'sha256 of model.pkl.' },
      { term: 'content-addressed', means: 'Stored by its hash.', everyday: 'Filed by fingerprint, not name.', ai: 'blobs/86bcc56f8b29.' },
      { term: 'metadata', means: 'Facts about the file.', everyday: 'The label on a jar.', ai: 'meta.json.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Same seed', value: 'same id', hot: true },
      { label: 'Seed 1', value: 'new id' },
      { label: 'Blobs stored', value: '2' },
      { label: 'Metadata', value: 'params, hash, versions' },
    ],
    view: () => row(
      table({ title: 'three saves', cols: ['id', 'stored'],
        rows: [['86bcc56f8b29', 'new folder'], ['86bcc56f8b29', 'already there'], ['4774775a5d7b', 'new folder']],
        lead: (i) => ['depth 4, seed 0', 'same again', 'depth 4, seed 1'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_HASH, 'python', 'store.py'), output(OUT_HASH, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Registry',
    title: 'A model registry: one name, numbered versions, and aliases that point at a version',
    kind: 'Step',
    body: [
      'A <strong>model registry</strong> is a catalogue. Each named model has <strong>versions</strong> 1, 2, 3, each pointing at a stored file plus its run id, data hash and metrics.',
      '<strong>Aliases</strong> are movable labels: champion points at version 1 and challenger at version 3. Serving code loads <strong>models:/tumour-classifier@champion</strong>, never a file path, so changing which model serves is a registry change, not a code change.',
      'Version 1 (depth 4) and version 3 (depth 8, 300 trees) both scored <strong>0.9649</strong> on validation; version 2 scored 0.9561. The registry keeps all three, so the choice can be made and remade later.',
    ],
    example: { title: 'Registry pieces', steps: [
      'Registered model: a name',
      'Versions: 1, 2, 3, fixed',
      'Aliases: champion, challenger',
      'URI: models:/name@alias',
    ] },
    note: { title: 'In practice', text: 'MLflow now uses aliases instead of the old Staging and Production stages. SageMaker, Vertex AI and Azure ML have registries too, and the Hugging Face Hub uses git commits and tags as versions.' },
    plain: [
      { term: 'registry', means: 'A catalogue of models.', everyday: 'A library catalogue.', ai: 'MLflow Model Registry.' },
      { term: 'alias', means: 'A movable label.', everyday: 'The “current” sticker.', ai: '@champion.' },
      { term: 'URI', means: 'An address for a model.', everyday: 'A shelf reference.', ai: 'models:/name@champion.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Versions', value: '3' },
      { label: 'champion', value: 'version 1', hot: true },
      { label: 'challenger', value: 'version 3' },
      { label: 'Serving URI', value: '@champion' },
    ],
    view: () => row(
      table({ title: 'tumour-classifier', cols: ['run', 'depth, trees', 'val_acc'],
        rows: [['run-a1', '4, 50', '0.9649'], ['run-b7', '2, 50', '0.9561'], ['run-c3', '8, 300', '0.9649']],
        lead: (i) => ['v1 @champion', 'v2', 'v3 @challenger'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_REGISTRY, 'python', 'registry.py'), output(OUT_REGISTRY, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Signature',
    title: 'Save the input signature with the model, and refuse inputs that do not match',
    kind: 'Step',
    body: [
      'A model gets a bare array of numbers. It cannot tell if <strong>columns arrive in another order</strong>. Save a <strong>signature</strong> with each version: column names, order and types.',
      'An upstream job started sorting columns A to Z. With no check, accuracy fell from <strong>0.9211 to 0.6228</strong> and <strong>44 of 114</strong> predictions changed, with <strong>no error</strong> anywhere.',
      'With the check, the call was <strong>refused</strong> and named the first wrong columns. A loud failure is far better than quiet wrong answers, above all in medicine, credit or fraud.',
    ],
    example: { title: 'Signature holds', steps: [
      'Column names, in order',
      'Types (float64, int, text)',
      'Output shape and meaning',
      'Check at load and predict',
    ] },
    note: { title: 'In practice', text: 'MLflow stores a signature and can enforce it when you load with pyfunc. Feature stores help too: training and serving read features by name from one place, so order and meaning stay the same.' },
    plain: [
      { term: 'signature', means: 'Expected inputs and outputs.', everyday: 'A plug that only fits one socket.', ai: '30 named float columns.' },
      { term: 'schema check', means: 'Compare input to signature.', everyday: 'Checking ID at the door.', ai: 'Refuse wrong order.' },
      { term: 'silent failure', means: 'Wrong output, no error.', everyday: 'A clock that is 10 minutes slow.', ai: '0.6228, no warning.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Right order', value: '0.9211' },
      { label: 'Sorted, unchecked', value: '0.6228', hot: true },
      { label: 'Predictions changed', value: '44 of 114' },
      { label: 'Checked', value: 'refused' },
    ],
    view: () => row(
      table({ title: 'same model, same patients', cols: ['accuracy', 'error raised'],
        rows: [['0.9211', 'no'], ['0.6228', 'no'], ['none', 'yes, refused']],
        lead: (i) => ['right order', 'sorted A to Z', 'sorted, checked'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SIGNATURE, 'python', 'signature.py'), output(OUT_SIGNATURE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Promotion gate',
    title: 'Promote only through a gate: champion and challenger on the same holdout, with slices',
    kind: 'Step',
    body: [
      'Before a challenger replaces the champion, compare both on the <strong>same holdout</strong> that was not used to pick either. A <strong>gate</strong> is the written rule: a minimum gain on the main metric, and <strong>no meaningful drop</strong> on metrics and slices that matter.',
      'Version 3 scored <strong>0.9386 against 0.9211</strong>, and was better on recall for malignant tumours (0.9302 against 0.9070) and on large tumours: <strong>PROMOTE</strong>. Version 2 was refused on three checks, including recall for malignant tumours.',
      'With only 114 rows, a 0.0175 gain is under one standard error. Real gates use bigger holdouts, paired tests, and a <strong>shadow</strong> or <strong>canary</strong> period on live traffic before the full switch.',
    ],
    example: { title: 'A gate checks', steps: [
      'Main metric gain ≥ margin',
      'No drop on key slices',
      'Latency and size within limits',
      'Signature unchanged or approved',
    ] },
    note: { title: 'In practice', text: 'Put the gate in CI: a pipeline trains, registers, evaluates against @champion, and moves the alias only if every check passes. The CI/CD Pipelines lesson builds this.' },
    plain: [
      { term: 'champion', means: 'The model serving now.', everyday: 'The title holder.', ai: '@champion.' },
      { term: 'challenger', means: 'A candidate replacement.', everyday: 'The contender.', ai: '@challenger.' },
      { term: 'slice', means: 'A subgroup of the data.', everyday: 'One age group in a survey.', ai: 'Large tumours.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Champion acc', value: '0.9211' },
      { label: 'Challenger acc', value: '0.9386' },
      { label: 'Gate for v3', value: 'PROMOTE', hot: true },
      { label: 'Gate for v2', value: 'refused' },
    ],
    view: () => row(
      table({ title: 'same holdout, 114 rows', cols: ['champion v1', 'challenger v3'],
        rows: [['0.9211', '0.9386'], ['0.9296', '0.9437'], ['0.9070', '0.9302'], ['0.8596', '0.8947']],
        lead: (i) => ['accuracy', 'recall benign', 'recall malignant', 'acc large tumours'][i] }),
      col(codeBox(PY_GATE, 'python', 'gate.py'), output(OUT_GATE, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Rollback',
    title: 'Promote and roll back by moving the alias; every move goes in an audit log',
    kind: 'Step',
    body: [
      'The server resolves <strong>@champion</strong> and loads a new version only when the alias moves. The CI gate moved champion to version 3, and the server picked it up on the next request.',
      'A day later version 3 was too slow on the small serving box (300 trees). On-call moved champion back to version 1: <strong>0.006 seconds</strong>, <strong>no retrain, no redeploy</strong>, and exactly the old predictions.',
      'Each alias change was logged with <strong>from, to and who</strong>. That audit trail is what an incident review, or a regulator, asks for first.',
    ],
    example: { title: 'Release moves', steps: [
      'Register new version',
      'Gate passes: move @champion',
      'Problem: move @champion back',
      'Every move logged',
    ] },
    note: { title: 'In practice', text: 'In larger systems the alias change triggers a deployment: a new container or endpoint version, often rolled out as a canary at 5% of traffic first. Rollback is still the same idea: point back at the last good version.' },
    plain: [
      { term: 'promotion', means: 'Making a version live.', everyday: 'Putting a new edition on the shelf.', ai: 'champion → v3.' },
      { term: 'audit log', means: 'A record of every change.', everyday: 'A visitor book.', ai: 'from, to, by.' },
      { term: 'canary', means: 'New version on a little traffic first.', everyday: 'Taste before serving.', ai: '5% of requests.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Promoted', value: 'v1 → v3' },
      { label: 'Rolled back', value: 'v3 → v1' },
      { label: 'Rollback time', value: '0.006 s', hot: true },
      { label: 'Same answers', value: 'yes' },
    ],
    view: () => row(
      table({ title: 'audit log', cols: ['from', 'to', 'by'],
        rows: [['none', '1', 'yamin'], ['none', '3', 'yamin'], ['1', '3', 'ci-gate'], ['3', '1', 'on-call']],
        lead: (i) => ['champion', 'challenger', 'champion', 'champion'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_ROLLBACK, 'python', 'rollback.py'), output(OUT_ROLLBACK, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Version numbers',
    title: 'Version numbers that mean something: major, minor or patch from what changed',
    kind: 'Step',
    body: [
      'Registries number versions 1, 2, 3. Teams that publish models to other services often add <strong>semantic versions</strong>, because callers need to know if an upgrade is safe.',
      '<strong>Major</strong> when callers must change: a column renamed, removed or reordered, or a new output such as a probability instead of a label. <strong>Minor</strong> for a retrain or an optional column added at the end. <strong>Patch</strong> for docs and tags only.',
      'From 1.4.2, a retrain became <strong>1.5.0</strong>, a renamed column <strong>2.0.0</strong>, and a model-card fix <strong>1.4.3</strong>. The rule can be code, run on the two signatures, so nobody has to remember it.',
    ],
    example: { title: 'Bump rules', steps: [
      'Contract broken: major',
      'Same contract, new weights: minor',
      'Optional input added: minor',
      'Docs or tags only: patch',
    ] },
    note: { title: 'In practice', text: 'Whatever scheme you use, write it down and automate it. The goal is that a service owner can read the version and know whether to upgrade without asking you.' },
    plain: [
      { term: 'semantic versioning', means: 'MAJOR.MINOR.PATCH numbers.', everyday: 'Edition, reprint, typo fix.', ai: '2.0.0.' },
      { term: 'breaking change', means: 'Callers must change code.', everyday: 'A new plug shape.', ai: 'Column renamed.' },
      { term: 'contract', means: 'What inputs and outputs promise.', everyday: 'A service agreement.', ai: 'Signature + output.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Retrain', value: '1.5.0' },
      { label: 'Column renamed', value: '2.0.0', hot: true },
      { label: 'Card typo', value: '1.4.3' },
      { label: 'Optional column', value: '1.5.0' },
    ],
    view: () => row(
      table({ title: 'from 1.4.2', cols: ['bump', 'new version'],
        rows: [['minor', '1.5.0'], ['minor', '1.5.0'], ['patch', '1.4.3'], ['major', '2.0.0'], ['major', '2.0.0']],
        lead: (i) => ['retrained', 'optional column', 'card typo', 'column renamed', 'returns probability'][i], rowTone: (i) => (i >= 3 ? 'hot' : '') }),
      col(codeBox(PY_SEMVER, 'python', 'semver.py'), output(OUT_SEMVER, { title: 'Output', tone: (i) => (i >= 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'File formats',
    title: 'File formats: pickle runs code when loaded, and remembers which library wrote it',
    kind: 'Step',
    body: [
      'Loading a <strong>pickle</strong> can run any code its maker chose. A file from a shared drive printed a line <strong>while loading</strong>, before any model code ran. So <strong>never load a pickle you do not trust</strong>.',
      'Pickles also depend on library versions. scikit-learn raised <strong>InconsistentVersionWarning</strong> for a model saved by 1.6.1 and loaded by 1.10.0; results may differ or loading may fail. Save the versions with the model, and load in the same environment.',
      '<strong>joblib</strong> with compression made the file 23 KB against 138 KB. <strong>skops</strong> (1113 KB here) refuses types you have not approved and listed sklearn’s Tree for review. <strong>ONNX</strong> gives portable inference, and <strong>safetensors</strong> is the safe format for neural network weights.',
    ],
    example: { title: 'Formats', steps: [
      'pickle / joblib: easy, trusted files only',
      'skops: checked types for scikit-learn',
      'ONNX: portable, fast inference',
      'safetensors: weights, no code',
    ] },
    note: { title: 'In practice', text: 'The Hugging Face Hub scans pickles and prefers safetensors for this reason. In interviews, mentioning pickle’s code-execution risk and the version warning shows production experience.' },
    plain: [
      { term: 'serialization', means: 'Turning a model into bytes.', everyday: 'Packing a suitcase.', ai: 'pickle.dump.' },
      { term: 'pickle risk', means: 'Loading runs code.', everyday: 'A parcel that opens itself.', ai: '__reduce__.' },
      { term: 'safetensors', means: 'Weights only, no code.', everyday: 'A sealed box of numbers.', ai: 'model.safetensors.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Pickle on load', value: 'ran code', hot: true },
      { label: 'Version warning', value: '1.6.1 → 1.10.0' },
      { label: 'joblib compressed', value: '23 KB' },
      { label: 'skops round trip', value: 'same predictions' },
    ],
    view: () => row(
      table({ title: 'same model, three formats', cols: ['size', 'runs code on load'],
        rows: [['138 KB', 'can'], ['23 KB', 'can'], ['1113 KB', 'no, checks types']],
        lead: (i) => ['pickle', 'joblib (compress 3)', 'skops'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_FORMATS, 'python', 'formats.py'), output(OUT_FORMATS, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'LLM versions',
    title: 'LLM versions: pin a dated model snapshot, and release it together with the prompt',
    kind: 'Step',
    body: [
      'Providers offer <strong>dated snapshots</strong> and <strong>moving aliases</strong> such as latest. An alias can point at a new model any day, with no change in your code.',
      'With a stand-in provider, the app on the alias gave valid JSON <strong>40 of 40</strong> times, then <strong>25 of 40</strong> after the provider moved the alias. The app pinned to <strong>chat-model-2026-03-01</strong> stayed at 40 of 40.',
      'Version the <strong>whole release</strong>: model snapshot, prompt hash, temperature and other settings, in one record. Snapshots are retired eventually, so treat an upgrade as a new version that must pass your eval set first.',
    ],
    example: { title: 'LLM release record', steps: [
      'Model snapshot (dated)',
      'Prompt version or hash',
      'Temperature, max tokens, tools',
      'Eval set version and score',
    ] },
    note: { title: 'In practice', text: 'Watch provider deprecation notices and keep an upgrade eval ready. For self-hosted open models, pin the exact Hugging Face revision (a commit hash), not just the repo name.' },
    plain: [
      { term: 'snapshot', means: 'A fixed, dated model.', everyday: 'A printed edition.', ai: 'chat-model-2026-03-01.' },
      { term: 'moving alias', means: 'A name that changes target.', everyday: '“Today’s special”.', ai: 'chat-model-latest.' },
      { term: 'release record', means: 'Everything that defines the feature.', everyday: 'A full recipe card.', ai: 'Model + prompt + settings.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Pinned, after update', value: '40 / 40' },
      { label: 'Alias, after update', value: '25 / 40', hot: true },
      { label: 'Code changed', value: 'none' },
      { label: 'Record', value: 'model + prompt + params' },
    ],
    view: () => row(
      table({ title: 'valid JSON out of 40', cols: ['before', 'after'],
        rows: [['40', '40'], ['40', '25']],
        lead: (i) => ['pinned snapshot', 'latest alias'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_LLM, 'python', 'llm_versions.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Lineage and cards',
    title: 'Lineage, model cards and retention, then the same steps in MLflow and Hugging Face',
    kind: 'Step',
    body: [
      '<strong>Lineage</strong> links the served model back to its run, data version, code and environment: version 1 came from run-a1, data 00a7ef7b6f40, scikit-learn 1.10.0, blob 86bcc56f8b29. It answers “why did the model say this in March?”',
      'A <strong>model card</strong> adds intended use, limits and metrics, such as “second opinion on biopsy measurements, not a diagnosis”. A <strong>retention rule</strong> keeps anything with an alias plus the newest version (1 and 3) and archives the rest (2).',
      'In MLflow the same steps are <strong>register_model</strong>, <strong>set_registered_model_alias</strong> and loading <strong>models:/name@champion</strong>. On the Hugging Face Hub, a version is a commit or tag passed as <strong>revision</strong>.',
    ],
    example: { title: 'Versioning checklist', steps: [
      'Store by hash, write once',
      'Register with run, data, code',
      'Serve through an alias, gate promotion',
      'Card, audit log, retention rule',
    ] },
    note: { title: 'Interview tip', text: 'Cover why to version (rollback, audit), what a version holds, the registry with aliases, input signatures, a promotion gate with slices, rollback by alias, semantic version rules, pickle risks and safer formats, pinning LLM snapshots with prompts, and lineage with model cards.' },
    plain: [
      { term: 'lineage', means: 'Where a model came from.', everyday: 'A family tree.', ai: 'Run, data, code.' },
      { term: 'model card', means: 'Use, limits and metrics.', everyday: 'A medicine leaflet.', ai: 'Intended use: second opinion.' },
      { term: 'retention', means: 'What to keep and archive.', everyday: 'Clearing old files.', ai: 'Aliases + newest.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Champion', value: 'version 1' },
      { label: 'Lineage', value: 'run, data, versions', hot: true },
      { label: 'Kept', value: 'versions 1, 3' },
      { label: 'Archived', value: 'version 2' },
    ],
    view: () => row(
      col(
        table({ title: 'same steps, any tool', cols: ['this lesson', 'MLflow'],
          rows: [['reg.register', 'register_model'], ['reg.set_alias', 'set_registered_model_alias'], ['reg.load(@champion)', 'pyfunc.load_model'], ['blob hash', 'run artifact']],
          lead: (i) => ['register', 'alias', 'load', 'file'][i] }),
        callout('Store every model once by hash, register it with its run, data, code and signature, serve through an alias, promote through a gate, roll back by moving the alias, avoid untrusted pickles, and pin LLM snapshots together with prompts.', 'hot'),
      ),
      col(codeBox(PY_LINEAGE, 'python', 'lineage.py'), output(OUT_LINEAGE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Model Versioning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 5, 6 and 8 come up most: the registry and aliases, how you decide to promote, how you roll back, and the risks of pickle. Expect a follow-up on how you would version an LLM feature.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe versioning for a team that ships models and LLM features: files in object storage by hash, a registry with aliases, signatures checked at serving time, a CI gate with slices and a canary, rollback by alias with an audit log, safe file formats, and pinned LLM snapshots released together with prompt versions.' },
    view: () => row(col(...MVER_QA.slice(0, 5)), col(...MVER_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is version numbers; 2 is storage; 3 is rollback; 4 is gate noise; 5 is a moving LLM alias.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Version a model you have trained: store files by hash in a folder or bucket, register three versions with run, data hash and signature, serve through @champion, write a promotion gate with two slices, roll back by moving the alias and log it, save with skops and check the round trip, and write a release record for an LLM feature with a pinned snapshot and prompt hash.' },
    lines: part(11),
    view: () => row(
      col(...MVER_PRACTICE_CARDS),
      col(
        codeBox(MVER_PY_PRACTICE, 'python', 'practice.py'),
        output(MVER_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
