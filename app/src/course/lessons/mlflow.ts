// 15 · MLflow: the open-source platform for tracking, packaging, registering
// and serving models, plus tracing, prompt versions and evaluation for LLM
// apps. Runs and metrics, autologging, signatures, search_runs, the Model
// Registry with aliases, a shared tracking server, custom pyfunc models,
// REST serving, tracing and the prompt registry with genai.evaluate.
//
// The code runs on MLflow 3.18.2 with scikit-learn 1.10.0 and pandas 3.1.2
// (Python 3.13): a SQLite backend, a real mlflow server and a real
// mlflow models serve endpoint on localhost. The LLM in steps 9 and 10 is a
// stand-in function, and run ids differ on every run. Facts are from the
// MLflow 3 documentation (tracking, models, registry, serving, tracing, prompt
// registry, GenAI evaluation), checked December 2026. Every output below was
// printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TRACK = String.raw`# 1. MLflow tracking: a run with params, metrics per step, tags and a file, stored in a local database
import os, shutil, logging, warnings, json, time
os.environ['MLFLOW_DISABLE_TELEMETRY'] = 'true'                        # no usage data sent out
os.environ['MLFLOW_LOGGING_LEVEL'] = 'ERROR'                           # quiet console
os.environ['MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR'] = 'false'
import numpy as np, pandas as pd, mlflow, sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import log_loss

logging.getLogger('mlflow').setLevel(logging.ERROR); warnings.filterwarnings('ignore')
HOME = '/tmp/l54/mlflow'; shutil.rmtree(HOME, ignore_errors=True); os.makedirs(HOME)
mlflow.set_tracking_uri('sqlite:///' + HOME + '/mlflow.db')            # runs, params, metrics, registry in SQLite
exp_id = mlflow.create_experiment('tumour', artifact_location=HOME + '/artifacts')
mlflow.set_experiment('tumour')

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

with mlflow.start_run(run_name='gb-baseline') as run:
    params = {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3, 'random_state': 0}
    mlflow.log_params(params)
    mlflow.set_tags({'owner': 'yamin', 'purpose': 'baseline'})
    gb = GradientBoostingClassifier(**params).fit(X_tr, y_tr)
    for step, proba in enumerate(gb.staged_predict_proba(X_va), start=1):
        if step % 10 == 0:
            mlflow.log_metric('val_loss', log_loss(y_va, proba), step=step)  # a curve, not one number
    mlflow.log_metric('val_acc', gb.score(X_va, y_va))
    mlflow.log_dict({'top_features': list(X.columns[np.argsort(gb.feature_importances_)[::-1][:3]])}, 'features.json')

r = mlflow.get_run(run.info.run_id)
print('run', r.info.run_id[:8], '| status', r.info.status, '| experiment', r.info.experiment_id)
print('params :', dict(sorted(r.data.params.items())))
print('metrics:', {k: round(v, 4) for k, v in r.data.metrics.items()})
hist = mlflow.MlflowClient().get_metric_history(run.info.run_id, 'val_loss')
print('val_loss history:', len(hist), 'points | step 10 ->', round(hist[0].value, 4), '| step 100 ->', round(hist[-1].value, 4))
print('artifacts:', [f.path for f in mlflow.MlflowClient().list_artifacts(run.info.run_id)], '| tags:', r.data.tags['owner'])`;
const OUT_TRACK = String.raw`run 7078fa19 | status FINISHED | experiment 1
params : {'learning_rate': '0.1', 'max_depth': '3', 'n_estimators': '100', 'random_state': '0'}
metrics: {'val_loss': 0.1622, 'val_acc': 0.9415}
val_loss history: 10 points | step 10 -> 0.2875 | step 100 -> 0.1622
artifacts: ['features.json'] | tags: yamin`;
const PY_AUTOLOG = String.raw`# 2. Autologging: one line, and MLflow records parameters, metrics, the model and its environment
mlflow.sklearn.autolog(log_input_examples=False, silent=True)
with mlflow.start_run(run_name='rf-autolog') as run:
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=0).fit(X_tr, y_tr)
    rf.score(X_va, y_va)                                                    # autolog also records this as a metric
mlflow.sklearn.autolog(disable=True)

r = mlflow.get_run(run.info.run_id)
print('params logged :', len(r.data.params), '| e.g. max_depth', r.data.params['max_depth'], '| min_samples_leaf', r.data.params['min_samples_leaf'])
print('metrics logged:', sorted(r.data.metrics))
logged = mlflow.search_logged_models(experiment_ids=[exp_id], output_format='list')
mdl = [m for m in logged if m.source_run_id == run.info.run_id][0]
print('logged model  :', mdl.name, '| id', mdl.model_id[:10], '| flavour files:', sorted(os.listdir(mdl.artifact_location.replace('file://', '')))[:6])`;
const OUT_AUTOLOG = String.raw`params logged : 20 | e.g. max_depth 6 | min_samples_leaf 1
metrics logged: ['RandomForestClassifier_score_X_va', 'training_accuracy_score', 'training_f1_score', 'training_log_loss', 'training_precision_score', 'training_recall_score', 'training_roc_auc', 'training_score']
logged model  : model | id m-4901ca22 | flavour files: ['MLmodel', 'conda.yaml', 'model.pkl', 'python_env.yaml', 'requirements.txt']`;
const PY_SIGNATURE = String.raw`# 3. Log a model with a signature and input example, load it back as pyfunc, and let the signature check inputs
from mlflow.models import infer_signature
with mlflow.start_run(run_name='gb-with-model') as run:
    sig = infer_signature(X_tr, gb.predict(X_tr))
    info = mlflow.sklearn.log_model(gb, name='model', signature=sig, input_example=X_tr.head(2),
                                    skops_trusted_types=['sklearn.tree._tree.Tree'])   # we trained it, so we trust it
    mlflow.log_metric('val_acc', gb.score(X_va, y_va))
GB_RUN = run.info.run_id

loaded = mlflow.pyfunc.load_model(info.model_uri)
print('model uri   :', info.model_uri[:20] + '...', '| flavours:', sorted(loaded.metadata.flavors))
print('signature   :', len(sig.inputs.inputs), 'inputs, e.g.', sig.inputs.inputs[0].name, sig.inputs.inputs[0].type, '| output', sig.outputs.inputs[0].type)
print('predict ok  :', (loaded.predict(X_va) == gb.predict(X_va)).all())
bad = X_va.rename(columns={'mean radius': 'radius_mean'})
try:
    loaded.predict(bad)
except Exception as e:
    import re
    print('renamed col :', type(e).__name__, '->', str(e).split('Error: ')[-1])
print('sorted cols :', (loaded.predict(X_va[sorted(X_va.columns)]) == gb.predict(X_va)).all(), '<- reordered by name, so still right')`;
const OUT_SIGNATURE = String.raw`model uri   : models:/m-b35b070c19... | flavours: ['python_function', 'sklearn']
signature   : 30 inputs, e.g. mean radius DataType.double | output int64
predict ok  : True
renamed col : MlflowException -> Model is missing inputs ['mean radius']. Note that there were extra inputs: ['radius_mean'].
sorted cols : True <- reordered by name, so still right`;
const PY_SEARCH = String.raw`# 4. A sweep as nested runs, then search_runs to compare them as a pandas table
with mlflow.start_run(run_name='rf-depth-sweep') as parent:
    for depth in [2, 4, 8]:
        for seed in [0, 1, 2]:
            with mlflow.start_run(run_name='d%d-s%d' % (depth, seed), nested=True):
                m = RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=seed).fit(X_tr, y_tr)
                mlflow.log_params({'max_depth': depth, 'seed': seed})
                mlflow.log_metric('val_acc', m.score(X_va, y_va))

runs = mlflow.search_runs(experiment_ids=[exp_id],
                          filter_string="tags.mlflow.parentRunId = '%s' and metrics.val_acc > 0.9" % parent.info.run_id,
                          order_by=['metrics.val_acc DESC'])
print('child runs found:', len(runs), '| columns like', [c for c in runs.columns if c.startswith(('params.', 'metrics.'))])
table = runs.groupby('params.max_depth')['metrics.val_acc'].agg(['count', 'mean', 'std']).round(4)
print(table.to_string())
top = runs.iloc[0]
print('top run:', top['tags.mlflow.runName'], round(top['metrics.val_acc'], 4))`;
const OUT_SEARCH = String.raw`child runs found: 9 | columns like ['metrics.val_acc', 'params.seed', 'params.max_depth']
                  count    mean     std
params.max_depth                       
2                     3  0.9318  0.0034
4                     3  0.9357  0.0058
8                     3  0.9435  0.0034
top run: d8-s1 0.9474`;
const PY_REGISTRY = String.raw`# 5. The Model Registry: register versions, set the champion alias, load by alias
client = mlflow.MlflowClient()
v1 = mlflow.register_model('runs:/%s/model' % GB_RUN, 'tumour-classifier')          # from the run in step 3
with mlflow.start_run(run_name='rf-for-registry') as run:
    rf2 = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=0).fit(X_tr, y_tr)
    mlflow.sklearn.log_model(rf2, name='model', signature=infer_signature(X_tr, rf2.predict(X_tr)),
                             registered_model_name='tumour-classifier',            # log and register in one call
                             skops_trusted_types=['sklearn.tree._tree.Tree'])
    mlflow.log_metric('val_acc', rf2.score(X_va, y_va))

client.set_registered_model_alias('tumour-classifier', 'champion', v1.version)
client.set_registered_model_alias('tumour-classifier', 'challenger', 2)
client.set_model_version_tag('tumour-classifier', '2', 'validation', 'pending')
for found in client.search_model_versions("name = 'tumour-classifier'", order_by=['version_number ASC']):
    mv = client.get_model_version('tumour-classifier', found.version)
    print('version', mv.version, '| run', mv.run_id[:8], '| aliases', mv.aliases, '| tags', mv.tags)
champ = mlflow.pyfunc.load_model('models:/tumour-classifier@champion')
print('models:/tumour-classifier@champion -> version', client.get_model_version_by_alias('tumour-classifier', 'champion').version,
      '| val acc', round((champ.predict(X_va) == y_va).mean(), 4))`;
const OUT_REGISTRY = String.raw`version 1 | run 1278c4e6 | aliases ['champion'] | tags {}
version 2 | run c41341d2 | aliases ['challenger'] | tags {'validation': 'pending'}
models:/tumour-classifier@champion -> version 1 | val acc 0.9415`;
const PY_SERVER = String.raw`# 6. A shared tracking server: everyone logs to one URL; the server stores runs and proxies artifact files
import subprocess, httpx
srv = subprocess.Popen(['/tmp/venv/bin/mlflow', 'server', '--host', '127.0.0.1', '--port', '5055',
                        '--backend-store-uri', 'sqlite:///' + HOME + '/server.db',
                        '--artifacts-destination', HOME + '/server-artifacts'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
t0 = time.time()
while time.time() - t0 < 90:
    try:
        if httpx.get('http://127.0.0.1:5055/health').status_code == 200:
            break
    except httpx.HTTPError:
        time.sleep(0.5)
print('server up in %.0fs at http://127.0.0.1:5055' % (time.time() - t0))

mlflow.set_tracking_uri('http://127.0.0.1:5055')                       # a teammate's laptop would use the same line
mlflow.set_experiment('tumour-shared')
with mlflow.start_run(run_name='from-laptop') as run:
    mlflow.log_param('max_depth', 3)
    mlflow.log_metric('val_acc', 0.9415)
    mlflow.log_text('confusion matrix goes here', 'report.txt')
print('artifact uri :', run.info.artifact_uri.split('/artifacts')[0][:40] + '...')
found = [os.path.join(d, f) for d, _, fs in os.walk(HOME + '/server-artifacts') for f in fs if f == 'report.txt']
print('report.txt on the server disk:', len(found) == 1, '| under', found[0].replace(HOME, '...')[:40] + '...')
body = httpx.post('http://127.0.0.1:5055/api/2.0/mlflow/runs/search',
                  json={'experiment_ids': [run.info.experiment_id], 'filter': 'metrics.val_acc > 0.9'}).json()
print('REST search  :', len(body['runs']), 'run |', body['runs'][0]['info']['run_name'])
srv.terminate(); srv.wait()
mlflow.set_tracking_uri('sqlite:///' + HOME + '/mlflow.db'); mlflow.set_experiment('tumour')`;
const OUT_SERVER = String.raw`server up in 11s at http://127.0.0.1:5055
🏃 View run from-laptop at: http://127.0.0.1:5055/#/experiments/1/runs/fe7fb0acdee7445fb5365c7ff01f8d68
🧪 View experiment at: http://127.0.0.1:5055/#/experiments/1
artifact uri : mlflow-artifacts:/1/fe7fb0acdee7445fb536...
report.txt on the server disk: True | under .../server-artifacts/1/fe7fb0acdee7445fb...
REST search  : 1 run | from-laptop`;
const PY_PYFUNC = String.raw`# 7. A custom pyfunc model: wrap the classifier with input cleanup and a business threshold
class Triage(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.clf = mlflow.sklearn.load_model(context.artifacts['clf'])
        self.threshold = context.model_config['malignant_threshold']

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        df = model_input[self.clf.feature_names_in_]                         # select and order columns by name
        p_malignant = self.clf.predict_proba(df)[:, 0]                      # class 0 is malignant in this dataset
        return pd.DataFrame({'p_malignant': p_malignant.round(3),
                             'action': np.where(p_malignant >= self.threshold, 'refer to doctor', 'routine')})

with mlflow.start_run(run_name='triage-wrapper'):
    tinfo = mlflow.pyfunc.log_model(name='triage', python_model=Triage(),
                                    artifacts={'clf': 'models:/tumour-classifier@champion'},
                                    model_config={'malignant_threshold': 0.2},          # refer early: missing cancer costs more
                                    input_example=X_va.head(2), registered_model_name='tumour-triage')
triage = mlflow.pyfunc.load_model(tinfo.model_uri)
out = triage.predict(X_va)
print(out.head(3).to_string(index=False))
refer = out['action'] == 'refer to doctor'
print('referred: %d of %d | malignant caught: %d of %d' % (refer.sum(), len(out), (refer & (y_va.to_numpy() == 0)).sum(), (y_va == 0).sum()))
print('same model, threshold 0.5 would catch: %d' % ((out['p_malignant'] >= 0.5) & (y_va.to_numpy() == 0)).sum())`;
const OUT_PYFUNC = String.raw` p_malignant          action
       0.999 refer to doctor
       0.001         routine
       0.107         routine
referred: 64 of 171 | malignant caught: 59 of 64
same model, threshold 0.5 would catch: 57`;
const PY_SERVE = String.raw`# 8. Serve the champion as a REST endpoint with mlflow models serve, then call /invocations
env = dict(os.environ, MLFLOW_TRACKING_URI='sqlite:///' + HOME + '/mlflow.db', PATH='/tmp/venv/bin:' + os.environ['PATH'])   # serve runs uvicorn
api = subprocess.Popen(['/tmp/venv/bin/mlflow', 'models', 'serve', '-m', 'models:/tumour-classifier@champion',
                        '--env-manager', 'local', '--host', '127.0.0.1', '--port', '5056'],
                       env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
t0 = time.time()
while time.time() - t0 < 90:
    try:
        if httpx.get('http://127.0.0.1:5056/ping').status_code == 200:
            break
    except httpx.HTTPError:
        time.sleep(0.5)
print('endpoint up in %.0fs | GET /ping 200' % (time.time() - t0))

def call(rows):
    payload = {'dataframe_split': rows.to_dict(orient='split')}
    t = time.perf_counter(); r = httpx.post('http://127.0.0.1:5056/invocations', json=payload)
    return r, (time.perf_counter() - t) * 1000

r, ms = call(X_va.head(1));  print('1 row   -> %s in %.0f ms' % (r.json(), ms))
r, ms = call(X_va.head(100)); print('100 rows -> %d predictions in %.0f ms' % (len(r.json()['predictions']), ms))
bad = X_va.head(1).drop(columns=['mean radius'])
r, ms = call(bad); print('missing column -> HTTP', r.status_code, '|', r.json()['message'].split('Error: ')[-1][:60])
api.terminate(); api.wait()`;
const OUT_SERVE = String.raw`endpoint up in 11s | GET /ping 200
1 row   -> {'predictions': [0]} in 108 ms
100 rows -> 100 predictions in 55 ms
missing column -> HTTP 400 | Model is missing inputs ['mean radius'].`;
const PY_TRACE = String.raw`# 9. Tracing an LLM app: each step becomes a span with inputs, outputs and timing
DOCS = {'refund': 'Refunds are paid within 14 days of the return arriving.',
        'delivery': 'Standard delivery takes 3 to 5 working days.'}

@mlflow.trace(span_type='RETRIEVER')
def retrieve(question):
    time.sleep(0.05)
    return [d for k, d in DOCS.items() if k in question.lower()] or ['No matching policy.']

@mlflow.trace(span_type='LLM')
def call_llm(prompt):                                                    # stand-in for a provider call
    time.sleep(0.3)
    return 'Based on our policy: ' + prompt.split('Context: ')[1].split(' Question:')[0]

@mlflow.trace(span_type='CHAIN')
def answer(question):
    docs = retrieve(question)
    return call_llm('Context: ' + ' '.join(docs) + ' Question: ' + question)

mlflow.set_experiment('support-bot')
for q in ['When will my refund arrive?', 'How long is delivery?', 'Can I change my address?']:
    answer(q)
mlflow.flush_trace_async_logging()                                    # traces are written in the background
trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
root = trace.data.spans[0].start_time_ns
for s in trace.data.spans:
    print('%-10s %-9s start %4.0f ms | took %4.0f ms' % (s.name, s.span_type, (s.start_time_ns - root) / 1e6, (s.end_time_ns - s.start_time_ns) / 1e6))
print('last answer:', trace.data.spans[0].outputs)
found = mlflow.search_traces(locations=[mlflow.get_experiment_by_name('support-bot').experiment_id])
print('traces stored:', len(found), '| status', sorted(set(found['state'])))`;
const OUT_TRACE = String.raw`answer     CHAIN     start    0 ms | took  354 ms
retrieve   RETRIEVER start    0 ms | took   52 ms
call_llm   LLM       start   53 ms | took  301 ms
last answer: Based on our policy: No matching policy.
traces stored: 3 | status ['OK']`;
const PY_PROMPTS = String.raw`# 10. Prompt registry and evaluation: version prompts, then score each version on the same eval set
import contextlib, io
from mlflow.genai.scorers import scorer

p1 = mlflow.genai.register_prompt('support-answer', 'Answer the question: {{question}}', commit_message='first version')
p2 = mlflow.genai.register_prompt('support-answer', 'Use only the policy. Context: {{context}} Question: {{question}}',
                                  commit_message='ground answers in policy')
mlflow.genai.set_prompt_alias('support-answer', 'production', p2.version)
prod = mlflow.genai.load_prompt('prompts:/support-answer@production')
print('prompt versions:', p1.version, p2.version, '| production ->', prod.version, '| variables', sorted(prod.variables))

MEMORY = {'refund': 'Refunds usually take about 14 days.', 'delivery': 'Delivery is usually 1 to 2 days.'}   # what the stand-in model guesses

def make_bot(prompt):
    def predict_fn(question):
        if 'context' in prompt.variables:                                 # v2: grounded in the retrieved policy
            return call_llm(prompt.format(question=question, context=' '.join(retrieve(question))))
        prompt.format(question=question)                                  # v1: the model answers from memory
        return next((a for k, a in MEMORY.items() if k in question.lower()), 'Not sure.')
    return predict_fn

@scorer
def mentions_expected(outputs, expectations):
    return expectations['must_mention'].lower() in outputs.lower()

EVAL = [{'inputs': {'question': 'When will my refund arrive?'}, 'expectations': {'must_mention': '14 days'}},
        {'inputs': {'question': 'How long is delivery?'}, 'expectations': {'must_mention': '3 to 5'}},
        {'inputs': {'question': 'Is a refund possible after delivery?'}, 'expectations': {'must_mention': '14 days'}}]
for prompt in [p1, p2]:
    with contextlib.redirect_stdout(io.StringIO()):                     # evaluate prints a banner with a UI link
        res = mlflow.genai.evaluate(data=EVAL, predict_fn=make_bot(prompt), scorers=[mentions_expected])
    print('prompt v%d | mentions_expected %.2f | run %s' % (prompt.version, res.metrics['mentions_expected/mean'], res.run_id[:8]))`;
const OUT_PROMPTS = String.raw`prompt versions: 1 2 | production -> 2 | variables ['context', 'question']
prompt v1 | mentions_expected 0.67 | run abe80e65
prompt v2 | mentions_expected 1.00 | run d2f183a5`;
const MLF_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Metric volume: 50 epochs of 400 batches, logging 4 metrics every 10 batches. Points per run?
#     200 runs a week at about 100 bytes per stored point: storage per week?
pts = 50 * (400 // 10) * 4
print(f'P1 {pts:,} points a run | {pts * 200 * 100 / 1e6:,.0f} MB a week: log every N steps, not every batch')

# P2. Threshold: 64 malignant tumours. At threshold 0.2 the triage model caught 59, at 0.5 it caught 57. Recall each?
print(f'P2 recall {59 / 64:.3f} at 0.2 vs {57 / 64:.3f} at 0.5: the threshold is a business setting, so keep it in model_config')

# P3. Batching: suppose each REST call costs 50 ms fixed plus 0.05 ms a row. Rows a second for 1-row and 100-row calls?
print(f'P3 1 row: {1000 / 50.05:.0f} rows/s | 100 rows: {100 * 1000 / (50 + 100 * 0.05):,.0f} rows/s')

# P4. Traces: 10,000 requests a day, 3 spans each, about 2 KB a span. Storage for 30 days, and with 10% sampling?
day = 10000 * 3 * 2 / 1000
print(f'P4 {day:.0f} MB a day, {day * 30 / 1000:.1f} GB for 30 days | 10% sampling {day * 30 * 0.1:.0f} MB')

# P5. Eval size: prompt v1 scored 2 of 3. Standard error? Items needed for a standard error of 0.03 near 80%?
print(f'P5 se {math.sqrt(0.67 * 0.33 / 3):.2f} with 3 items | about {math.ceil(0.8 * 0.2 / 0.03 ** 2)} items for 0.03')`;
const MLF_OUT_PRACTICE = String.raw`P1 8,000 points a run | 160 MB a week: log every N steps, not every batch
P2 recall 0.922 at 0.2 vs 0.891 at 0.5: the threshold is a business setting, so keep it in model_config
P3 1 row: 20 rows/s | 100 rows: 1,818 rows/s
P4 60 MB a day, 1.8 GB for 30 days | 10% sampling 180 MB
P5 se 0.27 with 3 items | about 178 items for 0.03`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['tracking a run', PY_TRACK],
  ['autologging', PY_AUTOLOG],
  ['models and signatures', PY_SIGNATURE],
  ['searching runs', PY_SEARCH],
  ['the model registry', PY_REGISTRY],
  ['a tracking server', PY_SERVER],
  ['a custom pyfunc model', PY_PYFUNC],
  ['serving over REST', PY_SERVE],
  ['tracing', PY_TRACE],
  ['prompts and evaluation', PY_PROMPTS],
  ['practice: solutions', MLF_PY_PRACTICE],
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

const MLF_QA = [
  card('1. What is MLflow and what are its main parts?', 'An open-source platform for the machine learning life cycle. Tracking records runs (params, metrics, tags, artifacts); Models packages a model in a standard format with flavours such as sklearn and the generic pyfunc; the Model Registry gives named, versioned models with aliases; serving turns a model into a REST endpoint; and the GenAI parts add tracing, a prompt registry and evaluation (steps 1, 3, 5, 8, 9 and 10).'),
  card('2. How do you log a run in MLflow?', 'Inside with mlflow.start_run(): call log_params for settings, log_metric with a step for curves, set_tags for owner or purpose, and log_dict, log_text or log_artifact for files (step 1). The run stored 4 params, val_acc 0.9415 and a 10-point val_loss history from 0.2875 to 0.1622. The with block marks the run FINISHED or FAILED.'),
  card('3. What does autologging do and when would you avoid it?', 'One call such as mlflow.sklearn.autolog() records every constructor parameter (20 for the random forest), training metrics, any score you compute, and the model with its environment files (step 2). It is fast to adopt. Avoid relying on it alone when you need custom metrics, validation-set metrics with clear names, or control over what is stored, because it logs a lot and names things its own way.'),
  card('4. What is a model signature in MLflow and what does it buy you?', 'The input and output schema saved with the model: here 30 named double columns in, int64 out (step 3). When loaded as pyfunc, MLflow checks inputs: a renamed column was refused with “Model is missing inputs [mean radius]”, and columns given in another order were matched by name, so predictions stayed right. The serving endpoint returned HTTP 400 for a missing column (step 8).'),
  card('5. How do you compare runs in MLflow?', 'mlflow.search_runs returns a pandas DataFrame, with a SQL-like filter_string and order_by (step 4). Nine nested runs from a sweep were filtered by parent run and val_acc, then grouped by max_depth: depth 8 averaged 0.9435 against 0.9318 for depth 2. The UI gives the same with charts and parallel coordinates.'),
  card('6. How does the MLflow Model Registry work?', 'register_model, or registered_model_name in log_model, creates numbered versions under a name; aliases such as champion and challenger point at versions, and tags hold status such as validation pending (step 5). Code loads models:/tumour-classifier@champion, so promotion and rollback are set_registered_model_alias calls. MLflow prints “Created version 2 of model tumour-classifier” as it registers.'),
  card('7. How do you set MLflow up for a team?', 'Run mlflow server with a database backend (PostgreSQL or MySQL in production, SQLite here) and an artifact store such as S3 (step 6). With artifacts-destination set, the server proxies files, so clients need only the URL, not cloud credentials: report.txt landed on the server disk under mlflow-artifacts:/. Add authentication, put it behind HTTPS, and everyone sets MLFLOW_TRACKING_URI. Managed versions exist on Databricks, SageMaker and Azure ML.'),
  card('8. When would you write a custom pyfunc model?', 'When serving needs more than model.predict: input cleanup, business rules, several models, or text in and structured output out (step 7). The triage wrapper selected columns by name and applied a configurable malignant threshold of 0.2, catching 59 of 64 malignant tumours against 57 at 0.5. The threshold lives in model_config, so it is versioned with the model.'),
  card('9. How do you serve an MLflow model?', 'mlflow models serve -m models:/name@champion starts a REST server with /ping and /invocations, accepting JSON such as dataframe_split (step 8). It started in 11 seconds; 1 row took 108 ms on the first call and 100 rows 55 ms, so batch requests. For production, mlflow models build-docker makes an image you deploy to Kubernetes, SageMaker or similar; --env-manager local was used here to skip building an environment.'),
  card('10. What does MLflow offer for LLM applications?', 'Tracing with @mlflow.trace records each step as a span with inputs, outputs and timing: the chain took 354 ms, of which the LLM call was 301 ms and retrieval 52 ms (step 9). The prompt registry versions prompts with aliases such as production, and mlflow.genai.evaluate scores a predict function on an eval set with code or judge scorers: prompt v1 scored 0.67 and grounded prompt v2 scored 1.00 on 3 items, which is far too few to trust (step 10).'),
];

const MLF_PRACTICE_CARDS = [
  card('P1. Metric volume', 'A run has 50 epochs of 400 batches and logs 4 metrics every 10 batches. How many points a run, and how much storage a week for 200 runs at about 100 bytes a point?'),
  card('P2. Threshold', 'There are 64 malignant tumours. The triage model catches 59 at threshold 0.2 and 57 at 0.5. What is recall at each, and where should the threshold live?'),
  card('P3. Batching', 'Suppose each REST call costs 50 ms fixed plus 0.05 ms a row. How many rows a second with 1-row calls and with 100-row calls?'),
  card('P4. Traces', '10,000 requests a day make 3 spans each of about 2 KB. How much trace storage for 30 days, and with 10% sampling?'),
  card('P5. Eval size', 'Prompt v1 scored 2 of 3. What is the standard error, and about how many items give a standard error of 0.03 near 80%?'),
  card('Say it out loud', 'In one minute: “How would you use MLflow in a team, from first experiment to a served model and an LLM feature?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-mlflow',
  code,
  factsTitle: 'MLflow',
  factsFoot: 'MLflow tracks runs (params, step metrics, tags, files), packages models with signatures in a standard format, registers them as versions with aliases, serves them over REST, and for LLM apps adds tracing, a prompt registry and evaluation. A team runs one tracking server with a database and an artifact store.',
  steps: [
  {
    label: 'Tracking',
    title: 'MLflow tracking: a run with params, metrics per step, tags and files',
    kind: 'Concept',
    body: [
      '<strong>MLflow</strong> is the most widely used open-source MLOps platform. Its parts: <strong>Tracking</strong> (runs), <strong>Models</strong> (a standard package), the <strong>Model Registry</strong> (versions and aliases), <strong>serving</strong>, and GenAI tools for <strong>tracing, prompts and evaluation</strong>.',
      'A run lives inside <strong>with mlflow.start_run()</strong>. It logged 4 params, tags for owner and purpose, <strong>val_acc 0.9415</strong>, and a <strong>val_loss curve</strong> of 10 points from 0.2875 to 0.1622 using log_metric with a step. log_dict saved the top features as a file.',
      'Here everything is stored in a local <strong>SQLite</strong> database plus an artifacts folder. Telemetry was turned off with MLFLOW_DISABLE_TELEMETRY, which is worth knowing on locked-down networks.',
    ],
    example: { title: 'Core tracking calls', steps: [
      'start_run(run_name=...)',
      'log_params / set_tags',
      'log_metric(name, value, step)',
      'log_dict / log_artifact',
    ] },
    note: { title: 'In practice', text: 'Set the experiment once per project with mlflow.set_experiment, and log the git commit and data version as tags or params. MLflow records the git commit automatically when the code runs from a git repository.' },
    plain: [
      { term: 'tracking URI', means: 'Where runs are stored.', everyday: 'The address of the lab notebook.', ai: 'sqlite:/// or http://.' },
      { term: 'experiment', means: 'A folder of runs.', everyday: 'One project binder.', ai: 'tumour.' },
      { term: 'metric history', means: 'A metric at each step.', everyday: 'Weight on each weigh-in.', ai: 'val_loss by tree.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Params', value: '4' },
      { label: 'val_acc', value: '0.9415' },
      { label: 'val_loss points', value: '10', hot: true },
      { label: 'Backend', value: 'SQLite' },
    ],
    view: () => row(
      table({ title: 'one run', cols: ['logged with', 'example'],
        rows: [['log_params', 'max_depth 3'], ['log_metric(step)', 'val_loss 0.2875 → 0.1622'], ['log_metric', 'val_acc 0.9415'], ['set_tags', 'owner, purpose'], ['log_dict', 'features.json']],
        lead: (i) => ['params', 'curve', 'final metric', 'tags', 'file'][i] }),
      col(codeBox(PY_TRACK, 'python', 'track.py'), output(OUT_TRACK, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Autolog',
    title: 'Autologging: one line records parameters, metrics, the model and its environment',
    kind: 'Step',
    body: [
      '<strong>mlflow.sklearn.autolog()</strong> patches fit. Training a random forest recorded <strong>20 parameters</strong>, including defaults you never set such as min_samples_leaf, and <strong>7 training metrics</strong>.',
      'It also logged the <strong>score you computed</strong> on validation, under the name RandomForestClassifier_score_X_va, and the <strong>model</strong> with MLmodel, model.pkl, requirements.txt, conda.yaml and python_env.yaml, so it can be rebuilt later.',
      'Autolog exists for PyTorch Lightning, Keras, XGBoost, LightGBM, Transformers, and LLM libraries such as OpenAI and LangChain. Use it to start, but log the validation metrics you care about yourself, with <strong>clear names</strong>.',
    ],
    example: { title: 'Autolog records', steps: [
      'Every constructor parameter',
      'Training metrics',
      'Scores you compute',
      'Model plus environment files',
    ] },
    note: { title: 'In practice', text: 'Training metrics alone can mislead: training accuracy is close to 1 for a random forest. Make sure each run also has a validation metric, and turn autolog off where it logs more than you want.' },
    plain: [
      { term: 'autolog', means: 'Automatic logging on fit.', everyday: 'A dashcam.', ai: 'mlflow.sklearn.autolog().' },
      { term: 'MLmodel', means: 'The model’s description file.', everyday: 'A packing list.', ai: 'Flavours, signature.' },
      { term: 'requirements.txt', means: 'Libraries needed to load it.', everyday: 'An ingredients list.', ai: 'scikit-learn==1.10.0.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Params logged', value: '20', hot: true },
      { label: 'Metrics logged', value: '8' },
      { label: 'Model files', value: '5' },
      { label: 'Code changed', value: '1 line' },
    ],
    view: () => row(
      table({ title: 'what autolog stored', cols: ['example'],
        rows: [['20, incl. min_samples_leaf'], ['training_f1_score, training_roc_auc'], ['RandomForestClassifier_score_X_va'], ['MLmodel, model.pkl, requirements.txt']],
        lead: (i) => ['params', 'training metrics', 'your score call', 'model'][i] }),
      col(codeBox(PY_AUTOLOG, 'python', 'autolog.py'), output(OUT_AUTOLOG, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Models and signatures',
    title: 'Log a model with a signature, load it as pyfunc, and let the signature check inputs',
    kind: 'Step',
    body: [
      'An MLflow model is a folder with an <strong>MLmodel</strong> file listing its <strong>flavours</strong>: here sklearn and <strong>python_function (pyfunc)</strong>. Any tool can load it through pyfunc and call predict, whatever library made it.',
      'infer_signature saved <strong>30 named double inputs</strong> and an int64 output. A renamed column was refused: <strong>“Model is missing inputs [mean radius]”</strong>. Columns sent in another order were matched by name, so predictions stayed right.',
      'Here log_model saved <strong>model.skops</strong>, not a pickle (autolog in step 2 saved model.pkl). skops asked us to trust sklearn’s Tree type, so we passed <strong>skops_trusted_types</strong>, because we trained the model ourselves.',
    ],
    example: { title: 'log_model arguments', steps: [
      'name: where it is stored',
      'signature: inputs and outputs',
      'input_example: a sample row',
      'registered_model_name: optional',
    ] },
    note: { title: 'In practice', text: 'Always log a signature and an input example. They document the model for whoever serves it, they power input checks, and the serving endpoint uses them to validate requests.' },
    plain: [
      { term: 'flavour', means: 'A way to load the model.', everyday: 'A plug adapter.', ai: 'sklearn, pyfunc.' },
      { term: 'pyfunc', means: 'The generic predict interface.', everyday: 'A universal remote.', ai: 'mlflow.pyfunc.load_model.' },
      { term: 'input example', means: 'A sample input saved with it.', everyday: 'A filled-in form.', ai: 'X_tr.head(2).' },
    ],
    lines: part(3),
    facts: [
      { label: 'Inputs', value: '30 double' },
      { label: 'Renamed column', value: 'refused', hot: true },
      { label: 'Reordered columns', value: 'matched by name' },
      { label: 'Flavours', value: 'sklearn, pyfunc' },
    ],
    view: () => row(
      table({ title: 'pyfunc input checks', cols: ['result'],
        rows: [['same predictions'], ['refused: missing mean radius'], ['still right, matched by name']],
        lead: (i) => ['as trained', 'one column renamed', 'columns sorted'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SIGNATURE, 'python', 'signature.py'), output(OUT_SIGNATURE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Search runs',
    title: 'Sweeps as nested runs, compared with search_runs as a pandas table',
    kind: 'Step',
    body: [
      'A sweep fits well as a <strong>parent run</strong> with <strong>nested child runs</strong>: one parent, 9 children for 3 depths and 3 seeds each. The UI shows them as a tree.',
      '<strong>mlflow.search_runs</strong> takes a SQL-like <strong>filter_string</strong> (tags.mlflow.parentRunId = … and metrics.val_acc > 0.9) and <strong>order_by</strong>, and returns a pandas DataFrame with params., metrics. and tags. columns.',
      'Grouped by depth: 2 averaged <strong>0.9318</strong>, 4 averaged 0.9357, and 8 averaged <strong>0.9435</strong>. The top single run, d8-s1 at 0.9474, sits above its group mean, as the Experiment Tracking lesson showed.',
    ],
    example: { title: 'Filter examples', steps: [
      'metrics.val_acc > 0.9',
      "params.max_depth = '8'",
      "tags.owner = 'yamin'",
      "attributes.status = 'FAILED'",
    ] },
    note: { title: 'In practice', text: 'Params are stored as strings, so compare them as strings in filters. For Optuna sweeps, log each trial as a nested run inside the objective function.' },
    plain: [
      { term: 'nested run', means: 'A child run under a parent.', everyday: 'Chapters in a book.', ai: 'One trial of a sweep.' },
      { term: 'filter_string', means: 'A query on runs.', everyday: 'A search box with rules.', ai: 'metrics.val_acc > 0.9.' },
      { term: 'search_runs', means: 'Runs as a DataFrame.', everyday: 'Export to a sheet.', ai: 'pandas table.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Child runs', value: '9' },
      { label: 'Depth 8 mean', value: '0.9435', hot: true },
      { label: 'Depth 2 mean', value: '0.9318' },
      { label: 'Top run', value: 'd8-s1, 0.9474' },
    ],
    view: () => row(
      table({ title: 'search_runs, grouped', cols: ['runs', 'mean', 'sd'],
        rows: [['3', '0.9318', '0.0034'], ['3', '0.9357', '0.0058'], ['3', '0.9435', '0.0034']],
        lead: (i) => ['depth 2', 'depth 4', 'depth 8'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SEARCH, 'python', 'search_runs.py'), output(OUT_SEARCH, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Model Registry',
    title: 'The Model Registry: versions, aliases and tags, loaded by models:/name@alias',
    kind: 'Step',
    body: [
      '<strong>register_model</strong> turns a logged model into a numbered version under a name; passing <strong>registered_model_name</strong> to log_model logs and registers in one call. MLflow prints “Created version 2 of model tumour-classifier”.',
      '<strong>set_registered_model_alias</strong> pointed champion at version 1 and challenger at version 2, and a version tag recorded validation pending. Loading <strong>models:/tumour-classifier@champion</strong> gave version 1 with val acc 0.9415.',
      'Promotion and rollback are alias moves. MLflow 3 uses <strong>aliases</strong> and tags instead of the old Staging and Production stages, which are deprecated.',
    ],
    example: { title: 'Registry calls', steps: [
      'register_model(uri, name)',
      'set_registered_model_alias(name, alias, v)',
      'set_model_version_tag(name, v, key, value)',
      'load_model("models:/name@alias")',
    ] },
    note: { title: 'In practice', text: 'Many teams register into separate registries or names per environment (dev, staging, prod) and copy a version across when it passes, so that only CI can write to the production name.' },
    plain: [
      { term: 'registered model', means: 'A named model with versions.', everyday: 'A product line.', ai: 'tumour-classifier.' },
      { term: 'alias', means: 'A movable pointer.', everyday: 'The “current” sticker.', ai: '@champion.' },
      { term: 'version tag', means: 'A label on one version.', everyday: 'A sticky note.', ai: 'validation: pending.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Versions', value: '2' },
      { label: '@champion', value: 'version 1', hot: true },
      { label: '@challenger', value: 'version 2' },
      { label: 'Stages', value: 'replaced by aliases' },
    ],
    view: () => row(
      table({ title: 'tumour-classifier', cols: ['source', 'alias', 'tag'],
        rows: [['run in step 3', 'champion', ''], ['log_model + register', 'challenger', 'validation: pending']],
        lead: (i) => ['version 1', 'version 2'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_REGISTRY, 'python', 'registry.py'), output(OUT_REGISTRY, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Tracking server',
    title: 'A shared tracking server: one URL for the team, with artifact files proxied through it',
    kind: 'Step',
    body: [
      '<strong>mlflow server</strong> started in 11 seconds with a SQLite backend and an <strong>artifacts-destination</strong> folder. A client only sets <strong>set_tracking_uri("http://…:5055")</strong>; the same line works from any laptop.',
      'The run’s artifact URI became <strong>mlflow-artifacts:/</strong>: the client uploaded report.txt through the server, and it landed on the server’s disk. Clients need no cloud credentials, only the URL. MLflow also printed links to the run in the UI.',
      'Everything is also a <strong>REST API</strong>: POST /api/2.0/mlflow/runs/search found the run with a filter. In production use PostgreSQL or MySQL for the backend, S3 or similar for artifacts, and turn on <strong>authentication</strong>.',
    ],
    example: { title: 'Server setup', steps: [
      'Backend store: PostgreSQL',
      'Artifacts: S3, GCS or Azure Blob',
      'Proxy artifacts through the server',
      'Auth and HTTPS in front',
    ] },
    note: { title: 'In practice', text: 'Managed MLflow exists on Databricks, SageMaker and Azure ML. Self-hosted, run the server in a container, back up the database, and set MLFLOW_TRACKING_URI in CI and on every laptop.' },
    plain: [
      { term: 'backend store', means: 'Where run records live.', everyday: 'The index cards.', ai: 'PostgreSQL.' },
      { term: 'artifact store', means: 'Where files live.', everyday: 'The filing cabinet.', ai: 'S3 bucket.' },
      { term: 'artifact proxy', means: 'Files go through the server.', everyday: 'A front desk that files for you.', ai: 'mlflow-artifacts:/.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Startup', value: '11 s' },
      { label: 'Artifact URI', value: 'mlflow-artifacts:/', hot: true },
      { label: 'File on server', value: 'yes' },
      { label: 'REST search', value: '1 run' },
    ],
    view: () => row(
      table({ title: 'local vs shared', cols: ['this lesson', 'production'],
        rows: [['SQLite', 'PostgreSQL'], ['local folder', 'S3 bucket'], ['none', 'auth + HTTPS'], ['127.0.0.1:5055', 'mlflow.company.com']],
        lead: (i) => ['backend', 'artifacts', 'access', 'URL'][i] }),
      col(codeBox(PY_SERVER, 'python', 'server.py'), output(OUT_SERVER, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Custom pyfunc',
    title: 'A custom pyfunc model: wrap the classifier with input cleanup and a business threshold',
    kind: 'Step',
    body: [
      'Subclass <strong>mlflow.pyfunc.PythonModel</strong> when serving needs more than predict. load_context loads the champion classifier from <strong>artifacts</strong>, and the threshold comes from <strong>model_config</strong>.',
      'The wrapper picks columns by name, computes the chance of malignancy, and returns an action. With threshold <strong>0.2</strong> it referred 64 of 171 patients and caught <strong>59 of 64</strong> malignant tumours; at 0.5 it would catch 57.',
      'The threshold is a business choice (a missed cancer costs far more than an extra referral), so it is stored and <strong>versioned with the model</strong> as tumour-triage version 1. Type hints on predict let MLflow check inputs.',
    ],
    example: { title: 'PythonModel pieces', steps: [
      'load_context: load files once',
      'predict: your logic',
      'artifacts: other models, files',
      'model_config: settings',
    ] },
    note: { title: 'In practice', text: 'MLflow 3 also supports models from code: you log a Python file instead of a pickled object, which avoids pickle problems and is the recommended way for LLM chains and agents.' },
    plain: [
      { term: 'PythonModel', means: 'Your own predict logic.', everyday: 'A custom recipe.', ai: 'class Triage.' },
      { term: 'model_config', means: 'Settings saved with the model.', everyday: 'Oven settings on the card.', ai: 'threshold 0.2.' },
      { term: 'artifacts', means: 'Files the model needs.', everyday: 'Ingredients in the box.', ai: 'The classifier.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Threshold', value: '0.2' },
      { label: 'Malignant caught', value: '59 of 64', hot: true },
      { label: 'At 0.5', value: '57 of 64' },
      { label: 'Referred', value: '64 of 171' },
    ],
    view: () => row(
      table({ title: 'threshold choice', cols: ['malignant caught'],
        rows: [['59 of 64'], ['57 of 64']],
        lead: (i) => ['0.2 (logged)', '0.5'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_PYFUNC, 'python', 'triage.py'), output(OUT_PYFUNC, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Serving',
    title: 'Serve the champion over REST with mlflow models serve, and call /invocations',
    kind: 'Step',
    body: [
      '<strong>mlflow models serve -m models:/tumour-classifier@champion</strong> starts a REST server (uvicorn) with <strong>/ping</strong> and <strong>/invocations</strong>. It was ready in 11 seconds. --env-manager local used the current Python instead of building a new environment.',
      'A request sends JSON such as <strong>dataframe_split</strong> (columns and rows). One row took <strong>108 ms</strong> on the first call; 100 rows took <strong>55 ms</strong>, so send batches where you can.',
      'A request missing a column got <strong>HTTP 400</strong> with “Model is missing inputs [mean radius]”: the signature protects the endpoint too.',
    ],
    example: { title: 'Ways to serve', steps: [
      'mlflow models serve: quick REST',
      'build-docker: an image to deploy',
      'SageMaker, Azure ML, Databricks',
      'Load pyfunc inside your FastAPI app',
    ] },
    note: { title: 'In practice', text: 'Many teams skip the built-in server and load the pyfunc model inside their own FastAPI service, which they already monitor and scale. Either way, load by alias so a rollback needs no code change.' },
    plain: [
      { term: '/invocations', means: 'The predict endpoint.', everyday: 'The order counter.', ai: 'POST JSON rows.' },
      { term: 'dataframe_split', means: 'Columns plus rows as JSON.', everyday: 'A table sent as text.', ai: '{columns, data}.' },
      { term: 'env manager', means: 'How the Python environment is made.', everyday: 'Bring your own kitchen.', ai: 'local, virtualenv, conda.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Startup', value: '11 s' },
      { label: '1 row', value: '108 ms' },
      { label: '100 rows', value: '55 ms', hot: true },
      { label: 'Missing column', value: 'HTTP 400' },
    ],
    view: () => row(
      table({ title: 'POST /invocations', cols: ['result', 'time'],
        rows: [['[0]', '108 ms'], ['100 predictions', '55 ms'], ['HTTP 400', '']],
        lead: (i) => ['1 row (first call)', '100 rows', 'missing column'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SERVE, 'python', 'serve.py'), output(OUT_SERVE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Tracing',
    title: 'Tracing an LLM app: each step becomes a span with inputs, outputs and timing',
    kind: 'Step',
    body: [
      'Decorate functions with <strong>@mlflow.trace</strong> and a span type: CHAIN, RETRIEVER, LLM, TOOL and others. Each call records a <strong>trace</strong> made of nested <strong>spans</strong>.',
      'For one question the chain took <strong>354 ms</strong>: retrieval 52 ms and the LLM call <strong>301 ms</strong>. The trace kept the inputs and the answer, so you can see the third question found no policy and the reply said so.',
      'Traces are written in the background, so flush before reading in a script. <strong>search_traces</strong> found all 3, with state OK. Autolog for OpenAI, LangChain, LlamaIndex and others creates these spans without decorators.',
    ],
    example: { title: 'What a trace shows', steps: [
      'Which steps ran, in order',
      'Inputs and outputs of each',
      'Time per step',
      'Errors and where they happened',
    ] },
    note: { title: 'In practice', text: 'Traces are how you debug a wrong answer: was the retrieval wrong, or the model? The Observability lesson covers OpenTelemetry, which MLflow tracing is compatible with.' },
    plain: [
      { term: 'trace', means: 'One request’s full journey.', everyday: 'A parcel’s tracking history.', ai: 'answer() call.' },
      { term: 'span', means: 'One step inside a trace.', everyday: 'One leg of the trip.', ai: 'call_llm.' },
      { term: 'span type', means: 'What kind of step.', everyday: 'Train, bus, walk.', ai: 'RETRIEVER, LLM.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Chain', value: '354 ms' },
      { label: 'LLM span', value: '301 ms', hot: true },
      { label: 'Retriever span', value: '52 ms' },
      { label: 'Traces stored', value: '3' },
    ],
    view: () => row(
      table({ title: 'one trace', cols: ['type', 'start', 'took'],
        rows: [['CHAIN', '0 ms', '354 ms'], ['RETRIEVER', '0 ms', '52 ms'], ['LLM', '53 ms', '301 ms']],
        lead: (i) => ['answer', 'retrieve', 'call_llm'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_TRACE, 'python', 'tracing.py'), output(OUT_TRACE, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Prompts and evaluation',
    title: 'Prompt registry and evaluation: version prompts, then score each on the same eval set',
    kind: 'Step',
    body: [
      '<strong>mlflow.genai.register_prompt</strong> stores numbered prompt versions with commit messages, and an alias such as <strong>production</strong> points at one. load_prompt("prompts:/support-answer@production") gave version 2 with variables context and question.',
      '<strong>mlflow.genai.evaluate</strong> runs a predict function over an eval set and applies <strong>scorers</strong>. A code scorer checked that each answer mentions the expected fact: prompt v1 (answers from memory) scored <strong>0.67</strong>, grounded v2 scored <strong>1.00</strong>.',
      'Three items are far too few to trust (standard error about 0.27). Real eval sets have hundreds of items, and MLflow also offers <strong>LLM-judge scorers</strong> such as Correctness and RetrievalGroundedness; see 10-rag-evaluation for judges.',
    ],
    example: { title: 'LLM release in MLflow', steps: [
      'Prompt version + alias',
      'Eval set with expectations',
      'Scorers: code and judges',
      'Results logged as a run',
    ] },
    note: { title: 'Interview tip', text: 'Cover the parts (tracking, models, registry, serving, GenAI), logging runs and curves, autolog and its limits, signatures and pyfunc, search_runs, registry aliases, a team server with an artifact store, custom pyfunc, REST serving and batching, tracing, and the prompt registry with evaluate.' },
    plain: [
      { term: 'prompt registry', means: 'Versioned prompts.', everyday: 'Drafts of a script.', ai: 'prompts:/name@production.' },
      { term: 'scorer', means: 'A function that grades output.', everyday: 'A marking scheme.', ai: 'mentions_expected.' },
      { term: 'LLM judge', means: 'An LLM that grades output.', everyday: 'A second examiner.', ai: 'Correctness scorer.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Prompt versions', value: '2' },
      { label: '@production', value: 'version 2' },
      { label: 'v1 score', value: '0.67' },
      { label: 'v2 score', value: '1.00', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'same eval set, 3 items', cols: ['mentions expected'],
          rows: [['0.67'], ['1.00']],
          lead: (i) => ['v1: answer from memory', 'v2: grounded in policy'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
        callout('Track runs with params, step metrics and files; log models with signatures; register versions and serve by alias; share one tracking server; wrap business logic in pyfunc; trace LLM apps; and version prompts and score them with evaluate.', 'hot'),
      ),
      col(codeBox(PY_PROMPTS, 'python', 'prompts_eval.py'), output(OUT_PROMPTS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about MLflow',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 6 and 7 come up most: the parts of MLflow, signatures, the registry with aliases, and a team setup. Expect a follow-up on how you would use MLflow for an LLM feature.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe MLflow in a team: a tracking server with PostgreSQL and S3, every training run logged with validation metrics and versions, models logged with signatures and registered, CI moving the champion alias, serving by alias in a FastAPI service or a Docker image, and tracing, prompt versions and evaluate for LLM features.' },
    view: () => row(col(...MLF_QA.slice(0, 5)), col(...MLF_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is metric volume; 2 is a threshold; 3 is batching; 4 is trace storage; 5 is eval size.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Put MLflow on a model you have trained: run mlflow server locally, log a sweep as nested runs with a validation metric, log the best model with a signature, register it and set @champion, serve it with mlflow models serve and call /invocations, then trace a small LLM chain and evaluate two prompt versions on 30 questions.' },
    lines: part(11),
    view: () => row(
      col(...MLF_PRACTICE_CARDS),
      col(
        codeBox(MLF_PY_PRACTICE, 'python', 'practice.py'),
        output(MLF_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
