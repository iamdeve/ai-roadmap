// 15 · Experiment Tracking: recording every training run and prompt test so
// results can be compared and repeated. What a run record holds, seeds and
// noise, metrics per step and overfitting, comparing runs, hyperparameter
// search, why the test set must not pick the winner, reproducing a run from
// its record, tracking LLM prompt experiments, and team habits and tools.
//
// The code runs on scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2 and Optuna
// 5.1.0 (Python 3.13), with a small tracker written here so every part is
// visible; step 10 maps it onto MLflow and Weights & Biases, and the MLflow
// lesson uses the real tool. The model in step 9 is a stand-in. Facts are
// from the scikit-learn, Optuna, MLflow and Weights & Biases documentation and
// Bergstra and Bengio (2012) on random search, checked December 2026. Every
// output below was printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why track experiments: without a record, you cannot say which run was best or how to get it again
import numpy as np, sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)                  # 569 tumours, 30 features, ships with scikit-learn

def notebook_run(n_estimators, max_depth):                   # how many notebooks look: no seed, nothing saved
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth).fit(X_tr, y_tr)
    return model.score(X_va, y_va)

print('Tuesday  : depth 4 ->', round(notebook_run(50, 4), 4), '| depth 8 ->', round(notebook_run(50, 8), 4))
print('Thursday : depth 4 ->', round(notebook_run(50, 4), 4), '| depth 8 ->', round(notebook_run(50, 8), 4), '(same code, new numbers)')
print('Which split, which seed, which code, which data? Nothing was written down.')
print('scikit-learn', sklearn.__version__, '| numpy', np.__version__, '| data', X.shape)`;
const OUT_WHY = String.raw`Tuesday  : depth 4 -> 0.9532 | depth 8 -> 0.9649
Thursday : depth 4 -> 0.9591 | depth 8 -> 0.9825 (same code, new numbers)
Which split, which seed, which code, which data? Nothing was written down.
scikit-learn 1.10.0 | numpy 2.5.5 | data (569, 30)`;
const PY_RECORD = String.raw`# 2. A run record: parameters in, metrics out, plus everything needed to explain and repeat the result
import hashlib, json, os, platform, shutil, time, uuid

ROOT = 'runs'
shutil.rmtree(ROOT, ignore_errors=True)

class Run:                                                     # a tiny tracker: one folder and one JSON per run
    def __init__(self, experiment, name, tags=None):
        self.id = uuid.uuid4().hex[:8]
        self.dir = os.path.join(ROOT, experiment, self.id)
        os.makedirs(self.dir)
        self.rec = {'id': self.id, 'experiment': experiment, 'name': name, 'tags': tags or {}, 'params': {},
                    'metrics': {}, 'history': {}, 'start': time.time(), 'status': 'RUNNING',
                    'env': {'python': platform.python_version(), 'sklearn': sklearn.__version__, 'numpy': np.__version__}}
    def log_params(self, **p): self.rec['params'].update(p)
    def log_metric(self, key, value, step=None):
        self.rec['metrics'][key] = float(value)
        if step is not None:
            self.rec['history'].setdefault(key, []).append((step, float(value)))
    def log_artifact(self, name, text):
        open(os.path.join(self.dir, name), 'w').write(text)
    def __enter__(self): return self
    def __exit__(self, exc_type, *_):
        self.rec['status'] = 'FAILED' if exc_type else 'FINISHED'
        self.rec['seconds'] = round(time.time() - self.rec['start'], 2)
        json.dump(self.rec, open(os.path.join(self.dir, 'run.json'), 'w'), indent=1)

def fingerprint(arr):                                          # a data version: same bytes, same hash
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]

CODE_VERSION = hashlib.sha256(open('s2.py', 'rb').read()).hexdigest()[:12]   # in a repo: the git commit

def train(run, n_estimators=50, max_depth=4, seed=0):
    run.log_params(n_estimators=n_estimators, max_depth=max_depth, seed=seed, split_seed=42, test_size=0.3)
    run.rec['tags'].update(data=fingerprint(X), code=CODE_VERSION)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=seed).fit(X_tr, y_tr)
    run.log_metric('val_acc', model.score(X_va, y_va))
    run.log_metric('train_acc', model.score(X_tr, y_tr))
    run.log_artifact('features.txt', '\n'.join(load_breast_cancer().feature_names[np.argsort(-model.feature_importances_)[:5]]))
    return model

with Run('tumour-rf', 'depth-4 baseline') as run:
    train(run)
rec = json.load(open(os.path.join(run.dir, 'run.json')))
for k in ['params', 'metrics', 'tags', 'env', 'status']:
    print(f'{k:8}', rec[k])
print('artifact top feature:', open(os.path.join(run.dir, 'features.txt')).readline().strip())`;
const OUT_RECORD = String.raw`params   {'n_estimators': 50, 'max_depth': 4, 'seed': 0, 'split_seed': 42, 'test_size': 0.3}
metrics  {'val_acc': 0.9415204678362573, 'train_acc': 0.992462311557789}
tags     {'data': '6b202a2072f9', 'code': 'df177d132901'}
env      {'python': '3.13.18', 'sklearn': '1.10.0', 'numpy': '2.5.5'}
status   FINISHED
artifact top feature: worst concave points`;
const PY_SEEDS = String.raw`# 3. Seeds and noise: run each setting several times; a gap smaller than the spread is not a real win
def repeat(max_depth, seeds=range(5)):
    accs = []
    for s in seeds:
        with Run('tumour-rf', f'depth-{max_depth} seed-{s}', tags={'group': f'depth-{max_depth}'}) as run:
            run.log_params(n_estimators=50, max_depth=max_depth, seed=s, split_seed=s)
            X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
            m = RandomForestClassifier(n_estimators=50, max_depth=max_depth, random_state=s).fit(X_tr, y_tr)
            accs.append(m.score(X_va, y_va)); run.log_metric('val_acc', accs[-1])
    return np.array(accs)

a, b = repeat(4), repeat(8)
print('depth 4:', a.round(3), f'mean {a.mean():.4f} sd {a.std(ddof=1):.4f}')
print('depth 8:', b.round(3), f'mean {b.mean():.4f} sd {b.std(ddof=1):.4f}')
d = b - a                                                     # paired: same split and seed for both settings
print(f'paired gap {d.mean():+.4f}, sd {d.std(ddof=1):.4f}, t = {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):.2f} (|t| under about 2.8 with 5 pairs: no clear winner)')
print('single seed 0 alone said:', f'{b[0] - a[0]:+.4f}')`;
const OUT_SEEDS = String.raw`depth 4: [0.936 0.942 0.959 0.965 0.947] mean 0.9497 sd 0.0121
depth 8: [0.947 0.959 0.959 0.971 0.947] mean 0.9567 sd 0.0098
paired gap +0.0070, sd 0.0076, t = 2.06 (|t| under about 2.8 with 5 pairs: no clear winner)
single seed 0 alone said: +0.0117`;
const PY_CURVES = String.raw`# 4. Log metrics over time: the training curve shows overfitting and the best stopping point
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
with Run('tumour-gb', 'boosting lr 0.3') as run:
    run.log_params(n_estimators=300, learning_rate=0.3, max_depth=3, seed=0)
    gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.3, max_depth=3, random_state=0).fit(X_tr, y_tr)
    for step, (p_tr, p_va) in enumerate(zip(gb.staged_predict_proba(X_tr), gb.staged_predict_proba(X_va)), 1):
        run.log_metric('train_loss', log_loss(y_tr, p_tr), step)     # one point per tree added
        run.log_metric('val_loss', log_loss(y_va, p_va), step)

val = run.rec['history']['val_loss']; tr = run.rec['history']['train_loss']
best_step, best = min(val, key=lambda t: t[1])
for s in [1, 10, best_step, 100, 300]:
    print(f'trees {s:3}: train loss {tr[s - 1][1]:.4f} | val loss {val[s - 1][1]:.4f}')
print(f'best val loss at {best_step} trees; by 300 trees val loss is {val[-1][1] / best:.1f}x worse while train loss keeps falling')`;
const OUT_CURVES = String.raw`trees   1: train loss 0.4236 | val loss 0.4614
trees  10: train loss 0.0468 | val loss 0.1865
trees  27: train loss 0.0026 | val loss 0.1669
trees 100: train loss 0.0000 | val loss 0.2495
trees 300: train loss 0.0000 | val loss 0.3282
best val loss at 27 trees; by 300 trees val loss is 2.0x worse while train loss keeps falling`;
const PY_COMPARE = String.raw`# 5. Compare runs: load every record into a table, then group, filter and sort like a database
import glob
import pandas as pd

rows = []
for path in glob.glob(f'{ROOT}/*/*/run.json'):
    r = json.load(open(path))
    rows.append({'experiment': r['experiment'], 'name': r['name'], 'group': r['tags'].get('group', '-'),
                 'max_depth': r['params'].get('max_depth'), 'val_acc': r['metrics'].get('val_acc'), 'status': r['status']})
runs = pd.DataFrame(rows)
print('runs logged:', len(runs), '|', runs.groupby('experiment').size().to_dict())
summary = runs[runs.group != '-'].groupby('group')['val_acc'].agg(['count', 'mean', 'std', 'min', 'max']).round(4)
print(summary.to_string())
print('best single run:', runs.sort_values('val_acc', ascending=False).iloc[0][['name', 'val_acc']].to_dict())`;
const OUT_COMPARE = String.raw`runs logged: 12 | {'tumour-gb': 1, 'tumour-rf': 11}
         count    mean     std     min     max
group                                         
depth-4      5  0.9497  0.0121  0.9357  0.9649
depth-8      5  0.9567  0.0098  0.9474  0.9708
best single run: {'name': 'depth-8 seed-3', 'val_acc': 0.9707602339181286}`;
const PY_SEARCH = String.raw`# 6. Hyperparameter search: every trial is a run; a smart sampler spends more trials near good settings
import optuna
from sklearn.model_selection import cross_val_score
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    p = {'n_estimators': trial.suggest_int('n_estimators', 10, 200, log=True),
         'max_depth': trial.suggest_int('max_depth', 1, 12),
         'max_features': trial.suggest_float('max_features', 0.05, 1.0)}
    with Run('tumour-search', f'trial {trial.number}', tags={'sweep': trial.study.study_name}) as run:
        run.log_params(**p)
        score = cross_val_score(RandomForestClassifier(random_state=0, **p), X_tr, y_tr, cv=3).mean()
        run.log_metric('cv_acc', score)
    return score

for name, sampler in [('random', optuna.samplers.RandomSampler(seed=1)), ('tpe', optuna.samplers.TPESampler(seed=1))]:
    study = optuna.create_study(direction='maximize', sampler=sampler, study_name=name)
    study.optimize(objective, n_trials=30)
    v = np.array([t.value for t in study.trials])
    print(f'{name:6} best {study.best_value:.4f} (trial {study.best_trial.number}) | last 10 trials mean {v[-10:].mean():.4f} | trials under 0.94: {(v < 0.94).sum()}')
print('optuna', optuna.__version__, '| trials logged as runs:', len(glob.glob(f'{ROOT}/tumour-search/*')))`;
const OUT_SEARCH = String.raw`random best 0.9674 (trial 0) | last 10 trials mean 0.9551 | trials under 0.94: 2
tpe    best 0.9674 (trial 17) | last 10 trials mean 0.9601 | trials under 0.94: 0
optuna 5.1.0 | trials logged as runs: 60`;
const PY_TEST = String.raw`# 7. Do not tune on the test set: picking the best of many runs by one score makes that score too optimistic
X_fit, X_rest, y_fit, y_rest = train_test_split(X, y, test_size=0.3, random_state=7, stratify=y)
X_a, X_b, y_a, y_b = train_test_split(X_rest, y_rest, test_size=0.5, random_state=7, stratify=y_rest)   # 2 x 86 rows

rng = np.random.default_rng(0)
scores = []
for i in range(100):                                          # 100 runs with random settings and seeds
    m = RandomForestClassifier(n_estimators=int(rng.integers(5, 60)), max_depth=int(rng.integers(1, 10)),
                               max_features=float(rng.uniform(0.05, 0.6)), random_state=i).fit(X_fit, y_fit)
    scores.append((m.score(X_a, y_a), m.score(X_b, y_b)))
scores = np.array(scores)
best = scores[:, 0].argmax()
print(f'average run           : set A {scores[:, 0].mean():.4f} | set B {scores[:, 1].mean():.4f}')
print(f'best of 100 picked on A: set A {scores[best, 0]:.4f} | set B {scores[best, 1]:.4f}  <- B is the honest number')
print(f'optimism from picking : {scores[best, 0] - scores[best, 1]:+.4f}')`;
const OUT_TEST = String.raw`average run           : set A 0.9558 | set B 0.9666
best of 100 picked on A: set A 0.9882 | set B 0.9651  <- B is the honest number
optimism from picking : +0.0231`;
const PY_REPRO = String.raw`# 8. Reproduce a run from its record, and refuse when the data no longer matches
first = next(json.load(open(p)) for p in glob.glob(f'{ROOT}/tumour-rf/*/run.json')
             if json.load(open(p))['name'] == 'depth-4 baseline')

def reproduce(rec, data):
    if fingerprint(data) != rec['tags']['data']:
        return f"refused: data hash {fingerprint(data)} is not {rec['tags']['data']}"
    if rec['env']['sklearn'] != sklearn.__version__:
        return 'warning: different scikit-learn version'
    p = rec['params']
    X_tr, X_va, y_tr, y_va = train_test_split(data, y, test_size=p['test_size'], random_state=p['split_seed'], stratify=y)
    m = RandomForestClassifier(n_estimators=p['n_estimators'], max_depth=p['max_depth'], random_state=p['seed']).fit(X_tr, y_tr)
    return m.score(X_va, y_va)

print('logged val_acc   :', first['metrics']['val_acc'])
print('reproduced       :', reproduce(first, X), '| identical:', reproduce(first, X) == first['metrics']['val_acc'])
X_fixed = X.copy(); X_fixed[0, 0] += 0.01                     # someone "cleaned" one value in the CSV
print('after data edit  :', reproduce(first, X_fixed))`;
const OUT_REPRO = String.raw`logged val_acc   : 0.9415204678362573
reproduced       : 0.9415204678362573 | identical: True
after data edit  : refused: data hash 52678ea97629 is not 6b202a2072f9`;
const PY_LLM = String.raw`# 9. Tracking LLM experiments: the prompt is a parameter, the eval set is the data, and scores are per item
EVAL = [('Can I return shoes after 7 days?', 'no'), ('Refund for a damaged lamp?', 'yes'), ('Is COD available in Multan?', 'yes'),
        ('Return sale items?', 'no'), ('How long do refunds take?', '5 days'), ('Exchange a wrong size?', 'yes'),
        ('Refund to JazzCash?', 'yes'), ('Return after 30 days?', 'no'), ('Who pays return shipping?', 'seller'),
        ('Refund without receipt?', 'no'), ('Cancel before dispatch?', 'yes'), ('Gift card refund?', 'no')]
EVAL_VERSION = fingerprint(np.frombuffer(json.dumps(EVAL).encode(), dtype=np.uint8))

def fake_model(prompt, question, answer):                     # stand-in for an LLM call: deterministic per prompt
    h = int(hashlib.sha256((prompt + question).encode()).hexdigest(), 16)
    knows_policy = 'policy' in prompt
    correct = h % 100 < (85 if knows_policy else 60)
    return (answer if correct else 'not sure'), 180 + (120 if knows_policy else 0) + h % 40, 0.4 + (h % 50) / 100

PROMPTS = {'v1': 'You are a helpful shop assistant.',
           'v2': 'You are a helpful shop assistant. Follow the return policy below exactly. policy: ...'}
results = {}
for version, prompt in PROMPTS.items():
    with Run('support-bot', f'prompt {version}', tags={'eval_set': EVAL_VERSION}) as run:
        run.log_params(prompt_version=version, prompt_hash=hashlib.sha256(prompt.encode()).hexdigest()[:8],
                       model='your-model-name', temperature=0)
        rows = [fake_model(prompt, q, a) for q, a in EVAL]
        ok = [out == a for (out, _, _), (_, a) in zip(rows, EVAL)]
        run.log_metric('accuracy', np.mean(ok)); run.log_metric('input_tokens', np.mean([r[1] for r in rows]))
        run.log_metric('p50_seconds', np.median([r[2] for r in rows]))
        run.log_artifact('per_item.json', json.dumps(ok))
        results[version] = (ok, run.rec['metrics'])
for v, (ok, m) in results.items():
    print(f"{v}: accuracy {m['accuracy']:.2f} ({sum(ok)}/{len(ok)}) | input tokens {m['input_tokens']:.0f} | p50 {m['p50_seconds']:.2f}s")
fixed = sum(not a and b for a, b in zip(results['v1'][0], results['v2'][0]))
broke = sum(a and not b for a, b in zip(results['v1'][0], results['v2'][0]))
print(f'per item, v1 -> v2: {fixed} fixed, {broke} broken | eval set {EVAL_VERSION}')`;
const OUT_LLM = String.raw`v1: accuracy 0.67 (8/12) | input tokens 196 | p50 0.66s
v2: accuracy 0.75 (9/12) | input tokens 322 | p50 0.60s
per item, v1 -> v2: 3 fixed, 2 broken | eval set 4f154f4d62c9`;
const PY_TOOLS = String.raw`# 10. Team practice: one place for every run, a naming and tagging habit, and the same calls in real tools
total = sum(os.path.getsize(p) for p in glob.glob(f'{ROOT}/**/*', recursive=True) if os.path.isfile(p))
all_runs = [json.load(open(p)) for p in glob.glob(f'{ROOT}/*/*/run.json')]
print(f'{len(all_runs)} runs in {len({r["experiment"] for r in all_runs})} experiments, {total / 1024:.0f} KB on disk')
print('statuses:', {s: sum(r['status'] == s for r in all_runs) for s in ['FINISHED', 'FAILED']})
pd.DataFrame([{'id': r['id'], 'experiment': r['experiment'], 'name': r['name'], **r['params'], **r['metrics']}
              for r in all_runs]).to_csv('runs.csv', index=False)
print('exported runs.csv with', len(open('runs.csv').readlines()) - 1, 'rows')
same_calls = {'Run(...)': 'mlflow.start_run() | wandb.init()', 'log_params': 'mlflow.log_params | wandb.config.update',
              'log_metric(step)': 'mlflow.log_metric(step=) | wandb.log', 'log_artifact': 'mlflow.log_artifact | wandb.Artifact'}
for ours, theirs in same_calls.items():
    print(f'{ours:16} -> {theirs}')`;
const OUT_TOOLS = String.raw`74 runs in 4 experiments, 57 KB on disk
statuses: {'FINISHED': 74, 'FAILED': 0}
exported runs.csv with 74 rows
Run(...)         -> mlflow.start_run() | wandb.init()
log_params       -> mlflow.log_params | wandb.config.update
log_metric(step) -> mlflow.log_metric(step=) | wandb.log
log_artifact     -> mlflow.log_artifact | wandb.Artifact`;
const TRACK_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Noise: 5 seeds give val accuracy with sd 0.012. Standard error of the mean? Is a 0.007 gain between two means clear?
se = 0.012 / math.sqrt(5)
print(f'P1 standard error {se:.4f}; the gap of two means has sd about {se * math.sqrt(2):.4f}, so 0.007 is about {0.007 / (se * math.sqrt(2)):.1f} sd: not clear')

# P2. Grid vs random: 4 settings each for 5 hyperparameters. How many grid runs? Random trials at 2 minutes each in 8 hours?
print(f'P2 grid needs {4 ** 5:,} runs ({4 ** 5 * 2 / 60:.0f} hours); 8 hours buys {8 * 60 // 2} random trials')

# P3. Chance a random trial lands in the top 5% of the space. Trials for a 95% chance of at least one?
print(f'P3 {math.ceil(math.log(0.05) / math.log(0.95))} trials (1 - 0.95^n >= 0.95)')

# P4. Test reuse: a 200-row test set, accuracy 0.90. Standard error of that accuracy?
print(f'P4 sd {math.sqrt(0.9 * 0.1 / 200):.3f}, so picking the best of many runs on it can easily add 2 to 4 points')

# P5. Storage: 300 runs a week, each logs 5,000 metric points (20 bytes) and a 40 MB model. Per year?
print(f'P5 metrics {300 * 52 * 5000 * 20 / 1e9:.1f} GB, models {300 * 52 * 40 / 1e3:.0f} GB: keep models only for runs you register')`;
const TRACK_OUT_PRACTICE = String.raw`P1 standard error 0.0054; the gap of two means has sd about 0.0076, so 0.007 is about 0.9 sd: not clear
P2 grid needs 1,024 runs (34 hours); 8 hours buys 240 random trials
P3 59 trials (1 - 0.95^n >= 0.95)
P4 sd 0.021, so picking the best of many runs on it can easily add 2 to 4 points
P5 metrics 1.6 GB, models 624 GB: keep models only for runs you register`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why track experiments', PY_WHY],
  ['a run record', PY_RECORD],
  ['seeds and noise', PY_SEEDS],
  ['metrics over time', PY_CURVES],
  ['comparing runs', PY_COMPARE],
  ['hyperparameter search', PY_SEARCH],
  ['keeping the test set out of choosing', PY_TEST],
  ['reproducing a run', PY_REPRO],
  ['prompt experiments', PY_LLM],
  ['tools and habits', PY_TOOLS],
  ['practice: solutions', TRACK_PY_PRACTICE],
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

const TRACK_QA = [
  card('1. What is experiment tracking and why do teams need it?', 'Recording every training run: its parameters, metrics, code version, data version, environment and output files, in one searchable place. Without it, results cannot be compared or repeated: the same notebook gave depth 8 at 0.9649 one day and 0.9825 the next, with no record of the split or seed (step 1). Tracking turns “I think this was best” into a table you can query and a run you can rebuild.'),
  card('2. What should a run record contain?', 'Parameters (hyperparameters, seeds, split settings), metrics (final and per step), tags, the code version (git commit), a data version (a hash or dataset version), the environment (Python and library versions), status and duration, and artifacts such as the model file, plots and feature importances (step 2). Tools such as MLflow and Weights & Biases store the same pieces.'),
  card('3. How do you know one setting is really better than another?', 'Repeat each with several seeds and splits and look at the spread. Depth 4 averaged 0.9497 (sd 0.0121) and depth 8 averaged 0.9567 (sd 0.0098); paired by seed, the gap of 0.0070 gave t = 2.06, under the 2.78 needed with 5 pairs, so it is not a clear win (step 3). Seed 0 alone showed +0.0117, which would have looked convincing.'),
  card('4. Why log metrics per step, not only the final value?', 'The curve shows how training behaved. With gradient boosting, train loss kept falling to 0 while validation loss was lowest at 27 trees (0.1669) and twice as bad by 300 trees (step 4). That is overfitting, and the curve tells you where to stop: early stopping, or n_estimators near 27. A single final number would hide it.'),
  card('5. How do you compare many runs?', 'Load the records into a table and query it: group by setting, then look at count, mean, sd, min and max, not only the best run (step 5). The best single run was depth 8 with seed 3 at 0.9708, but its group mean was 0.9567. Tracking tools give the same view in a UI with sorting, filters and charts.'),
  card('6. Grid search, random search or Bayesian search?', 'Grid search grows exponentially with the number of hyperparameters. Random search covers important dimensions better for the same budget. Bayesian samplers such as Optuna’s TPE learn from earlier trials and spend later trials near good settings (step 6). On this small problem both found 0.9674, but TPE’s last 10 trials averaged 0.9601 versus 0.9551 and none fell under 0.94. Log each trial as a run, and use pruning to stop bad trials early.'),
  card('7. What is wrong with picking the best run on the test set?', 'The chosen score is biased upward: you selected it partly for luck. Across 100 random runs, the best on set A scored 0.9882 there but 0.9651 on fresh set B, 2.3 points of optimism (step 7). Tune on validation data or cross-validation, and touch the test set once at the end. The same applies to public leaderboards.'),
  card('8. How do you make a run reproducible?', 'Record and fix everything that can change the result: seeds for the split and the model, the data version, the code commit and library versions. The logged run was rebuilt from its record with an identical val_acc of 0.9415 (step 8). When one value in the data changed, the hash no longer matched and the rebuild was refused. Docker images or lock files pin the environment.'),
  card('9. How do you track LLM and prompt experiments?', 'Treat the prompt version, model, temperature and eval-set version as parameters, and log accuracy, tokens, latency and cost, plus per-item results (step 9). Prompt v2 scored 9 of 12 against 8 of 12 for v1 but used 322 input tokens instead of 196, and per item it fixed 3 answers and broke 2. With 12 items that is noise; grow the eval set and compare per item. See 10-rag-evaluation for judges and statistics.'),
  card('10. Which tools would you use, and how do you keep tracking tidy?', 'MLflow (open source, self-hosted), Weights & Biases, Neptune, Comet or ClearML; DVC also tracks experiments in git. Their calls map one to one onto a simple tracker: start a run, log params, log metrics with a step, log artifacts (step 10). Agree on experiment names and tags, log the git commit and data version automatically, record failed runs too, and keep big model files only for runs you register, because storage grows fast.'),
];

const TRACK_PRACTICE_CARDS = [
  card('P1. Noise', 'Five seeds give a validation accuracy with standard deviation 0.012. What is the standard error of the mean? Is a 0.007 gap between two such means a clear win?'),
  card('P2. Grid vs random', 'You have 5 hyperparameters with 4 values each. How many runs does a full grid need, and how many random trials fit in 8 hours at 2 minutes each?'),
  card('P3. Random trials', 'If each random trial has a 5% chance of landing in the top 5% of settings, how many trials give a 95% chance of at least one such trial?'),
  card('P4. Test reuse', 'Your test set has 200 rows and a model scores 0.90. What is the standard error of that accuracy, and what does it mean for picking the best of many runs on it?'),
  card('P5. Storage', '300 runs a week each log 5,000 metric points of 20 bytes and a 40 MB model file. How much storage a year for metrics and for models?'),
  card('Say it out loud', 'In one minute: “How would you set up experiment tracking for a team training models and testing prompts, so any result can be compared and reproduced?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-experiment-tracking',
  code,
  factsTitle: 'Experiment Tracking',
  factsFoot: 'Log every run with its parameters, metrics per step, code and data versions, environment and files. Repeat settings over seeds before calling a winner, read the curves, compare runs as a table, search hyperparameters as tracked trials, keep the test set out of choosing, rebuild runs from their records, and track prompts like any other parameter.',
  steps: [
  {
    label: 'Why track',
    title: 'Why track experiments: “which run was best, and how do I get it again?”',
    kind: 'Concept',
    body: [
      'Training is trial and error: dozens of settings, datasets and code changes. <strong>Experiment tracking</strong> records every run so you can compare them and <strong>repeat</strong> the good one. Without it, results live in notebook output and memory.',
      'The same notebook code, with no fixed seed and nothing saved, gave depth 8 at <strong>0.9649</strong> on Tuesday and <strong>0.9825</strong> on Thursday, and depth 4 moved too. Nobody can say which split, seed, code or data produced either number.',
      'A tracker answers four questions for every run: <strong>what went in</strong> (parameters, data, code), <strong>what came out</strong> (metrics, files), <strong>where it ran</strong> (environment) and <strong>when and how it ended</strong>.',
    ],
    example: { title: 'Questions tracking answers', steps: [
      'Which setting gave the best model?',
      'Is the gain real or noise?',
      'What data and code made it?',
      'Can we rebuild it exactly?',
    ] },
    note: { title: 'In practice', text: 'In interviews, “how do you track experiments?” checks whether you have trained models in a team. Answer with what you log and why, then name a tool: MLflow, Weights & Biases, or similar.' },
    plain: [
      { term: 'experiment', means: 'A group of related runs.', everyday: 'One recipe tested many ways.', ai: 'tumour-rf.' },
      { term: 'run', means: 'One training or eval attempt.', everyday: 'One bake of the cake.', ai: 'depth 4, seed 0.' },
      { term: 'reproducible', means: 'Same inputs give the same result.', everyday: 'A recipe that always works.', ai: 'Fixed seeds and versions.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Depth 8, Tuesday', value: '0.9649' },
      { label: 'Depth 8, Thursday', value: '0.9825' },
      { label: 'Seed, split, data', value: 'not recorded', hot: true },
      { label: 'Dataset', value: '569 x 30' },
    ],
    view: () => row(
      table({ title: 'same code, two days', cols: ['depth 4', 'depth 8'],
        rows: [['0.9532', '0.9649'], ['0.9591', '0.9825']],
        lead: (i) => ['Tuesday', 'Thursday'][i], rowTone: () => 'drop' }),
      col(codeBox(PY_WHY, 'python', 'why_track.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 0 || i === 1 ? 'drop' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Run record',
    title: 'A run record: parameters in, metrics out, plus code, data and environment versions',
    kind: 'Step',
    body: [
      'A tiny tracker shows what every tool stores. Each run gets an <strong>id</strong>, <strong>params</strong> (including seeds and split settings), <strong>metrics</strong>, <strong>tags</strong>, a <strong>status</strong> and an <strong>artifact</strong> folder for files.',
      'It also records versions: a <strong>data hash</strong> (6b202a2072f9: same bytes, same hash), a <strong>code version</strong> (a file hash here; the git commit in a real repo) and the <strong>environment</strong> (Python 3.13, scikit-learn 1.10.0, numpy 2.5.5).',
      'The run logged val_acc <strong>0.9415</strong> and train_acc <strong>0.9925</strong>, status FINISHED, and saved the top features as an artifact. A with block marks the run <strong>FAILED</strong> if the code raises, so crashed runs are recorded too.',
    ],
    example: { title: 'What to log', steps: [
      'Params: settings and seeds',
      'Metrics: final and per step',
      'Versions: code, data, libraries',
      'Artifacts: model, plots, reports',
    ] },
    note: { title: 'In practice', text: 'Log versions automatically, not by hand: read the git commit in code, hash or version the dataset, and save pip freeze or the lock file. People forget; code does not.' },
    plain: [
      { term: 'params', means: 'Settings that go in.', everyday: 'Oven temperature, time.', ai: 'max_depth=4.' },
      { term: 'metrics', means: 'Numbers that come out.', everyday: 'How the cake tasted.', ai: 'val_acc 0.9415.' },
      { term: 'artifact', means: 'A file a run produced.', everyday: 'A photo of the cake.', ai: 'model.pkl, plots.' },
    ],
    lines: part(2),
    facts: [
      { label: 'val_acc', value: '0.9415' },
      { label: 'Data hash', value: '6b202a2072f9', hot: true },
      { label: 'Environment', value: 'versions saved' },
      { label: 'Status', value: 'FINISHED' },
    ],
    view: () => row(
      table({ title: 'one run record', cols: ['example'],
        rows: [['max_depth 4, seed 0, split_seed 42'], ['val_acc 0.9415'], ['data and code hashes'], ['python, sklearn, numpy'], ['features.txt']],
        lead: (i) => ['params', 'metrics', 'tags', 'env', 'artifacts'][i] }),
      col(codeBox(PY_RECORD, 'python', 'run_record.py'), output(OUT_RECORD, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Seeds and noise',
    title: 'Seeds and noise: repeat each setting; a gap smaller than the spread is not a win',
    kind: 'Step',
    body: [
      'A single run mixes the setting with luck: which rows landed in validation and how the trees were seeded. So run each setting with <strong>several seeds</strong> and look at the <strong>mean and spread</strong>.',
      'Depth 4 averaged <strong>0.9497</strong> (sd 0.0121) and depth 8 <strong>0.9567</strong> (sd 0.0098) over 5 seeds. Paired by seed, the gap of <strong>+0.0070</strong> gave t = 2.06, under the <strong>2.78</strong> needed with 5 pairs: no clear winner.',
      'Seed 0 alone said <strong>+0.0117</strong>, which looks like a win. Track the seed as a parameter, group runs by setting, and compare <strong>paired</strong> results on the same splits.',
    ],
    example: { title: 'Fair comparison', steps: [
      'Same splits for both settings',
      '3 to 10 seeds each',
      'Report mean and spread',
      'Paired test on the differences',
    ] },
    note: { title: 'In practice', text: 'Deep learning runs vary even more between seeds. Papers and teams that report a single run often report noise. When runs are expensive, at least run the final candidates with 3 seeds.' },
    plain: [
      { term: 'seed', means: 'Starting point for randomness.', everyday: 'Which card is shuffled first.', ai: 'random_state=0.' },
      { term: 'standard deviation', means: 'How much results spread.', everyday: 'How much your commute varies.', ai: 'sd 0.0121.' },
      { term: 'paired comparison', means: 'Compare on the same split.', everyday: 'Same road, two cars.', ai: 'Gap per seed.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Depth 4', value: '0.9497 ± 0.0121' },
      { label: 'Depth 8', value: '0.9567 ± 0.0098' },
      { label: 'Paired t', value: '2.06 < 2.78', hot: true },
      { label: 'Seed 0 alone', value: '+0.0117' },
    ],
    view: () => row(
      table({ title: '5 seeds each', cols: ['mean', 'sd'],
        rows: [['0.9497', '0.0121'], ['0.9567', '0.0098'], ['+0.0070', '0.0076']],
        lead: (i) => ['depth 4', 'depth 8', 'paired gap'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_SEEDS, 'python', 'seeds.py'), output(OUT_SEEDS, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Curves',
    title: 'Metrics over time: the training curve shows overfitting and where to stop',
    kind: 'Step',
    body: [
      'Log metrics with a <strong>step</strong> (an epoch, a batch, a tree) so you can plot the curve. Here a gradient boosting model logged train and validation loss after each of 300 trees.',
      'Train loss fell to <strong>0.0000</strong>. Validation loss was lowest at <strong>27 trees (0.1669)</strong>, then rose to <strong>0.3282</strong> by 300 trees, <strong>2.0x worse</strong>. Train going down while validation goes up is <strong>overfitting</strong>: the model memorises the training rows.',
      'The curve gives the fix: stop near the best step (<strong>early stopping</strong>), lower the learning rate, or regularise. A tracker that keeps only the final number would show 300 trees as “trained fine”.',
    ],
    example: { title: 'Reading curves', steps: [
      'Both falling: still learning',
      'Train falls, val rises: overfitting',
      'Both flat and high: underfitting',
      'Spiky: learning rate too high',
    ] },
    note: { title: 'In practice', text: 'Deep learning trackers log loss every few batches plus learning rate, gradient norm and GPU memory. Compare curves of runs side by side; a run that diverges early can be stopped to save compute.' },
    plain: [
      { term: 'step', means: 'A point in training.', everyday: 'A lap in a race.', ai: 'Tree 27, epoch 5.' },
      { term: 'overfitting', means: 'Learns the training data, not the pattern.', everyday: 'Memorising past papers.', ai: 'Val loss rises.' },
      { term: 'early stopping', means: 'Stop at the best val step.', everyday: 'Leave the oven at golden brown.', ai: 'n_estimators near 27.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Best val loss', value: '0.1669 at 27 trees', hot: true },
      { label: 'At 300 trees', value: '0.3282' },
      { label: 'Train loss', value: 'falls to 0' },
      { label: 'Diagnosis', value: 'overfitting' },
    ],
    view: () => row(
      table({ title: 'loss by trees', cols: ['train', 'val'],
        rows: [['0.4236', '0.4614'], ['0.0468', '0.1865'], ['0.0026', '0.1669'], ['0.0000', '0.2495'], ['0.0000', '0.3282']],
        lead: (i) => ['1', '10', '27 (best)', '100', '300'][i], rowTone: (i) => (i === 2 ? 'keep' : i >= 3 ? 'drop' : '') }),
      col(codeBox(PY_CURVES, 'python', 'curves.py'), output(OUT_CURVES, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Compare runs',
    title: 'Compare runs: load every record into a table, then group, filter and sort',
    kind: 'Step',
    body: [
      'Once runs are records, comparing them is a <strong>query</strong>. The 12 run.json files loaded into a pandas table: 11 in tumour-rf and 1 in tumour-gb.',
      'Grouped by setting, depth 4 had 5 runs from 0.9357 to 0.9649 and depth 8 had 5 from 0.9474 to 0.9708. The <strong>best single run</strong> was depth 8 seed 3 at <strong>0.9708</strong>, well above its group mean of 0.9567.',
      'So sort by the <strong>group mean</strong>, not the luckiest run. Tracking UIs give this view with filters on params and tags, parallel-coordinate plots and side-by-side curves.',
    ],
    example: { title: 'Useful queries', steps: [
      'Best mean per setting',
      'Runs with tag data = v3',
      'Failed runs this week',
      'Metric vs one param',
    ] },
    note: { title: 'In practice', text: 'MLflow has mlflow.search_runs, which returns exactly this kind of pandas table, filtered with a SQL-like string such as metrics.val_acc > 0.95 and params.max_depth = 8.' },
    plain: [
      { term: 'group by', means: 'Combine runs of one setting.', everyday: 'Average per class.', ai: 'Mean per depth.' },
      { term: 'filter', means: 'Keep runs that match.', everyday: 'Only this month’s bills.', ai: 'tag data = v3.' },
      { term: 'leaderboard', means: 'Runs sorted by a metric.', everyday: 'A league table.', ai: 'Sort by mean.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Runs loaded', value: '12' },
      { label: 'Depth 8 mean', value: '0.9567' },
      { label: 'Best single run', value: '0.9708', hot: true },
      { label: 'Sort by', value: 'group mean' },
    ],
    view: () => row(
      table({ title: 'grouped', cols: ['mean', 'min', 'max'],
        rows: [['0.9497', '0.9357', '0.9649'], ['0.9567', '0.9474', '0.9708']],
        lead: (i) => ['depth 4 (5 runs)', 'depth 8 (5 runs)'][i] }),
      col(codeBox(PY_COMPARE, 'python', 'compare.py'), output(OUT_COMPARE, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 3 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Search',
    title: 'Hyperparameter search: every trial is a run, and smart samplers learn where to look',
    kind: 'Step',
    body: [
      '<strong>Grid search</strong> tries every combination, which explodes with more hyperparameters. <strong>Random search</strong> samples settings and covers the important ones better for the same budget. <strong>Bayesian</strong> samplers, such as Optuna’s <strong>TPE</strong>, learn from earlier trials.',
      'With 30 trials of 3-fold cross-validation each, both random and TPE found <strong>0.9674</strong>; random got lucky on trial 0. TPE’s <strong>last 10 trials averaged 0.9601</strong> against 0.9551, and none fell under 0.94 (random had 2).',
      'Every trial was logged as a run with a sweep tag: <strong>60 runs</strong>. Optuna can also <strong>prune</strong> trials that look bad after a few epochs, which saves the most time on slow models.',
    ],
    example: { title: 'Search methods', steps: [
      'Grid: small, discrete spaces',
      'Random: a strong baseline',
      'TPE / Bayesian: costly trials',
      'Pruning: stop bad trials early',
    ] },
    note: { title: 'In practice', text: 'Search on validation or cross-validation scores, never on the test set (next step). Log the search space and sampler seed too, so the sweep itself can be repeated.' },
    plain: [
      { term: 'hyperparameter', means: 'A setting you choose.', everyday: 'Oven temperature.', ai: 'max_depth.' },
      { term: 'TPE', means: 'Optuna’s learning sampler.', everyday: 'Searching near past finds.', ai: 'Fewer bad trials.' },
      { term: 'pruning', means: 'Stopping weak trials early.', everyday: 'Leaving a bad film early.', ai: 'MedianPruner.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Best, both', value: '0.9674' },
      { label: 'Last 10, TPE', value: '0.9601', hot: true },
      { label: 'Last 10, random', value: '0.9551' },
      { label: 'Trials logged', value: '60' },
    ],
    view: () => row(
      table({ title: '30 trials each', cols: ['best', 'last 10 mean', 'under 0.94'],
        rows: [['0.9674', '0.9551', '2'], ['0.9674', '0.9601', '0']],
        lead: (i) => ['random', 'TPE'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SEARCH, 'python', 'search.py'), output(OUT_SEARCH, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Test set',
    title: 'Keep the test set out of choosing: the best of many runs on one score is too optimistic',
    kind: 'Step',
    body: [
      'If you pick the winner by a score, part of that score is <strong>luck</strong>. The more runs you compare, the more luck the winner carries. This is why the test set must not choose.',
      '100 random runs were scored on two separate sets of 86 rows. The best on set A scored <strong>0.9882</strong> there, but <strong>0.9651</strong> on fresh set B, slightly under the average run. That is <strong>2.3 points of optimism</strong> from picking.',
      'Choose with <strong>validation</strong> data or cross-validation, then report the <strong>test</strong> set once at the end. Tracking helps here: tag which data each metric came from, and flag runs that looked at the test set.',
    ],
    example: { title: 'Three sets, three jobs', steps: [
      'Train: fit the model',
      'Validation: choose settings',
      'Test: report once at the end',
      'Production data: the real check',
    ] },
    note: { title: 'In practice', text: 'The same happens with public benchmarks and Kaggle leaderboards: teams that submit many times climb the public board and drop on the private one. Report how many runs you tried along with the score.' },
    plain: [
      { term: 'validation set', means: 'Data for choosing.', everyday: 'Practice exams.', ai: 'Tune on it.' },
      { term: 'test set', means: 'Data for the final report.', everyday: 'The real exam.', ai: 'Use once.' },
      { term: 'selection bias', means: 'Winners look better by luck.', everyday: 'Fund with the best past year.', ai: '+2.3 points.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Best on A, scored on A', value: '0.9882' },
      { label: 'Same model on B', value: '0.9651', hot: true },
      { label: 'Optimism', value: '+0.0231' },
      { label: 'Runs compared', value: '100' },
    ],
    view: () => row(
      table({ title: '100 runs, two test sets', cols: ['set A', 'set B'],
        rows: [['0.9558', '0.9666'], ['0.9882', '0.9651']],
        lead: (i) => ['average run', 'best picked on A'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_TEST, 'python', 'test_set.py'), output(OUT_TEST, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Reproduce',
    title: 'Reproduce a run from its record, and refuse when the data has changed',
    kind: 'Step',
    body: [
      'A good record is enough to <strong>rebuild</strong> the run. From the saved params, seeds and split settings, the baseline was trained again and scored <strong>0.9415204678362573</strong>, identical to the logged value.',
      'Before rebuilding, the code compares the <strong>data hash</strong> and the library versions. When one value in the data changed by 0.01, the hash became 52678ea97629 and the rebuild was <strong>refused</strong> instead of quietly giving a different answer.',
      'Full reproducibility also needs the <strong>code commit</strong> and the <strong>environment</strong>: a lock file or a Docker image. GPU training can still differ slightly between runs unless deterministic settings are turned on.',
    ],
    example: { title: 'Reproducibility kit', steps: [
      'Seeds for split and model',
      'Data version or hash',
      'Git commit of the code',
      'Lock file or Docker image',
    ] },
    note: { title: 'In practice', text: 'Data versioning gets its own lesson (DVC), and model versioning its own too. Together with tracking they let you answer, months later, exactly how the model in production was made.' },
    plain: [
      { term: 'data hash', means: 'A fingerprint of the data.', everyday: 'A seal on an envelope.', ai: '6b202a2072f9.' },
      { term: 'lock file', means: 'Exact library versions.', everyday: 'A shopping list with brands.', ai: 'requirements.lock.' },
      { term: 'determinism', means: 'Same run, same numbers.', everyday: 'A machine, not a chef.', ai: 'Seeds plus settings.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Logged', value: '0.9415' },
      { label: 'Rebuilt', value: 'identical', hot: true },
      { label: 'Data edited', value: 'refused' },
      { label: 'Checked', value: 'hash, versions' },
    ],
    view: () => row(
      table({ title: 'rebuild attempts', cols: ['result'],
        rows: [['0.9415, identical'], ['refused: data hash differs']],
        lead: (i) => ['same data', 'one value changed'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_REPRO, 'python', 'reproduce.py'), output(OUT_REPRO, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'LLM experiments',
    title: 'Tracking prompt experiments: the prompt is a parameter, the eval set is the data',
    kind: 'Step',
    body: [
      'With LLMs you change prompts, models and settings instead of weights. Track them the same way: <strong>prompt version and hash</strong>, model, temperature and the <strong>eval-set version</strong> as params; accuracy, tokens, latency and cost as metrics.',
      'On a 12-question support eval with a stand-in model, prompt v2 scored <strong>9 of 12</strong> against <strong>8 of 12</strong>, but used <strong>322 input tokens</strong> against 196. Per item, it <strong>fixed 3 answers and broke 2</strong>.',
      'Save <strong>per-item results</strong> as an artifact, so you see what changed, not only the average. With 12 items one answer is 8 points, so grow the eval set before trusting a gap; 10-rag-evaluation covers judges and significance.',
    ],
    example: { title: 'Log for each prompt run', steps: [
      'Prompt version and hash',
      'Model, temperature, eval set',
      'Accuracy, tokens, latency, cost',
      'Per-item results',
    ] },
    note: { title: 'In practice', text: 'Keep prompts in files under version control, not pasted in code, and give each a version. MLflow, Weights & Biases (Weave), Langfuse and LangSmith all track prompt versions and eval runs.' },
    plain: [
      { term: 'eval set', means: 'Fixed questions with answers.', everyday: 'A standard driving test.', ai: '12 support questions.' },
      { term: 'prompt version', means: 'A named prompt text.', everyday: 'Draft 2 of a letter.', ai: 'v1, v2.' },
      { term: 'per-item diff', means: 'Which answers changed.', everyday: 'Marks per question.', ai: '3 fixed, 2 broken.' },
    ],
    lines: part(9),
    facts: [
      { label: 'v1', value: '8 of 12' },
      { label: 'v2', value: '9 of 12' },
      { label: 'Per item', value: '3 fixed, 2 broken', hot: true },
      { label: 'Input tokens', value: '196 vs 322' },
    ],
    view: () => row(
      table({ title: 'two prompts', cols: ['correct', 'input tokens'],
        rows: [['8 / 12', '196'], ['9 / 12', '322']],
        lead: (i) => ['v1', 'v2 (with policy)'][i] }),
      col(codeBox(PY_LLM, 'python', 'prompt_runs.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tools and habits',
    title: 'Team habits and tools: one place for every run, and the same four calls everywhere',
    kind: 'Step',
    body: [
      'This lesson logged <strong>74 runs</strong> in 4 experiments, 57 KB, all FINISHED, and exported them to a CSV. Real projects log thousands, so agree on <strong>experiment names</strong>, <strong>tags</strong> and what every run must log.',
      'Every tool has the same core calls: start a run, log params, log metrics with a step, log artifacts. <strong>MLflow</strong> is open source and self-hosted; <strong>Weights & Biases</strong>, Neptune and Comet are hosted; <strong>ClearML</strong> and <strong>DVC</strong> are other options.',
      'Storage grows fast: metrics are small, but model files are large. Keep artifacts for runs you <strong>register</strong> as candidates, and set a cleanup rule for the rest.',
    ],
    example: { title: 'Team checklist', steps: [
      'Log commit and data version automatically',
      'Seeds and splits as params',
      'Validation for choosing, test once',
      'Tags: owner, dataset, purpose',
    ] },
    note: { title: 'Interview tip', text: 'Cover what a run record holds (params, metrics per step, artifacts, code and data versions, environment), seeds and noise, reading curves for overfitting, comparing runs by group mean, random versus Bayesian search, keeping the test set out of choosing, reproducing from the record, tracking prompts, and naming MLflow or W&B.' },
    plain: [
      { term: 'MLflow', means: 'Open-source tracking and registry.', everyday: 'A shared lab notebook.', ai: 'mlflow.log_metric.' },
      { term: 'Weights & Biases', means: 'A hosted tracking service.', everyday: 'A lab notebook in the cloud.', ai: 'wandb.log.' },
      { term: 'tag', means: 'A label to filter runs.', everyday: 'A sticky note.', ai: 'owner=yamin.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Runs', value: '74', hot: true },
      { label: 'Experiments', value: '4' },
      { label: 'Size', value: '57 KB' },
      { label: 'Core calls', value: '4' },
    ],
    view: () => row(
      col(
        table({ title: 'same calls, any tool', cols: ['MLflow', 'W&B'],
          rows: [['start_run', 'init'], ['log_params', 'config'], ['log_metric(step)', 'log'], ['log_artifact', 'Artifact']],
          lead: (i) => ['start a run', 'parameters', 'metrics', 'files'][i] }),
        callout('Log every run with params, metrics per step, versions and files; repeat over seeds, read the curves, compare by group mean, search with tracked trials, choose on validation and test once, rebuild from the record, and track prompts like code.', 'hot'),
      ),
      col(codeBox(PY_TOOLS, 'python', 'tools.py'), output(OUT_TOOLS, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Experiment Tracking',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 6 and 7 come up most: what a run record holds, whether a gain is real, how to search hyperparameters, and why the test set must not choose. Expect a follow-up on reproducing a model months later.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe tracking for a team that trains models and tests prompts: MLflow or W&B, the git commit and data version logged automatically, seeds as params, per-step curves, sweeps as tagged runs, validation for choosing and a test set used once, and prompt versions with per-item eval results.' },
    view: () => row(col(...TRACK_QA.slice(0, 5)), col(...TRACK_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is noise between runs; 2 is grid versus random; 3 is random trials; 4 is test-set reuse; 5 is storage.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add tracking to a model you have trained: log params, seeds, per-epoch metrics, the git commit, a data hash and library versions for every run; run a 30-trial Optuna sweep as tagged runs; compare settings by mean over 5 seeds; rebuild the best run from its record and check the metric matches; and track two prompt versions on a 50-question eval with per-item results.' },
    lines: part(11),
    view: () => row(
      col(...TRACK_PRACTICE_CARDS),
      col(
        codeBox(TRACK_PY_PRACTICE, 'python', 'practice.py'),
        output(TRACK_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
