// 15 · DVC: versioning data, models and pipelines alongside git. Why big
// files do not belong in git, dvc add and pointer files, remotes with push
// and pull, going back to old data, dvc.yaml pipelines with dvc repro,
// parameter changes, experiments, the run cache, importing datasets from a
// data registry, and cache housekeeping with CI.
//
// The code runs the real DVC 3.67.1 command line with git in temporary
// repositories, plus pandas 3.1.2 and scikit-learn 1.10.0 (Python 3.13). The
// remote is a local folder standing in for S3, and commit hashes differ on
// every run. The data is the scikit-learn tumour set copied 60 times with small
// noise, split by patient. Facts are from the DVC documentation (get started,
// pipelines, experiments, run cache, data registry), checked December 2026.
// Every output below was printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why not put data in git: every version of a big file stays in .git forever, and clones get heavy
import os, shutil, subprocess, json, hashlib
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer

os.environ['DVC_NO_ANALYTICS'] = '1'                                  # no usage data sent out
os.environ['PATH'] = '/tmp/venv/bin:' + os.environ['PATH']
BASE = '/tmp/l55/work'; shutil.rmtree(BASE, ignore_errors=True); os.makedirs(BASE)

def sh(cmd, cwd):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

def git_repo(path):
    os.makedirs(path)
    sh('git init -q -b main && git config user.email dev@example.com && git config user.name Dev', path)

def du(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e6

frame = load_breast_cancer(as_frame=True).frame
big = pd.concat([frame] * 60, ignore_index=True)                          # 34,140 rows, like a real export
big.insert(0, 'patient_id', big.index % len(frame))                       # 60 scans per patient
big.iloc[:, 1:31] += np.random.default_rng(0).normal(0, 0.01, (len(big), 30))

git_repo(BASE + '/gitonly'); os.makedirs(BASE + '/gitonly/data')
for month in ['jan', 'feb', 'mar']:
    big.iloc[:, 1:31] *= 1.001                                                # small monthly changes to every row
    big.to_csv(BASE + '/gitonly/data/patients.csv', index=False)
    sh('git add data && git commit -qm "data %s"' % month, BASE + '/gitonly')
    print('%s: csv %.1f MB | .git now %.1f MB' % (month, os.path.getsize(BASE + '/gitonly/data/patients.csv') / 1e6, du(BASE + '/gitonly/.git')))
print('every clone downloads all of .git, so every old version, even if you only need March')`;
const OUT_WHY = String.raw`jan: csv 20.2 MB | .git now 10.2 MB
feb: csv 20.2 MB | .git now 20.4 MB
mar: csv 20.2 MB | .git now 30.6 MB
every clone downloads all of .git, so every old version, even if you only need March`;
const PY_ADD = String.raw`# 2. dvc add: the data goes to a cache, git keeps a tiny pointer file with the hash
REPO = BASE + '/project'
git_repo(REPO); os.makedirs(REPO + '/data')
print(sh('dvc init -q && git commit -qm "init dvc" && echo initialised', REPO))
big.to_csv(REPO + '/data/patients.csv', index=False)
sh('dvc add data/patients.csv', REPO)
print('--- data/patients.csv.dvc ---')
print(open(REPO + '/data/patients.csv.dvc').read().strip())
print('--- data/.gitignore ---', open(REPO + '/data/.gitignore').read().strip())
sh('git add data/patients.csv.dvc data/.gitignore && git commit -qm "track patients data with dvc"', REPO)
md5 = hashlib.md5(open(REPO + '/data/patients.csv', 'rb').read()).hexdigest()
print('cache file:', '.dvc/cache/files/md5/%s/%s...' % (md5[:2], md5[2:10]), os.path.exists(REPO + '/.dvc/cache/files/md5/%s/%s' % (md5[:2], md5[2:])))
print('git tracks:', sh('git ls-files data', REPO).split())`;
const OUT_ADD = String.raw`initialised
--- data/patients.csv.dvc ---
outs:
- md5: 84421be50e836ac3f0ddcd88543e5d20
  size: 20227722
  hash: md5
  path: patients.csv
--- data/.gitignore --- /patients.csv
cache file: .dvc/cache/files/md5/84/421be50e... True
git tracks: ['data/.gitignore', 'data/patients.csv.dvc']`;
const PY_REMOTE = String.raw`# 3. A remote: dvc push uploads the data; a teammate clones the git repo and runs dvc pull
REMOTE = BASE + '/remote-storage'                                           # stands in for s3://bucket/path
print(sh('dvc remote add -d storage %s && git commit -qam "add remote" && echo remote set' % REMOTE, REPO))
print(sh('dvc push', REPO).splitlines()[-1])

sh('git clone -q %s %s' % (REPO, BASE + '/teammate'), BASE)
print('teammate after git clone: data present?', os.path.exists(BASE + '/teammate/data/patients.csv'))
print(sh('dvc pull', BASE + '/teammate').splitlines()[-1])
same = hashlib.md5(open(BASE + '/teammate/data/patients.csv', 'rb').read()).hexdigest() == md5
print('teammate after dvc pull : data present?', os.path.exists(BASE + '/teammate/data/patients.csv'), '| same bytes:', same)`;
const OUT_REMOTE = String.raw`Setting 'storage' as a default remote.
remote set
1 file pushed
teammate after git clone: data present? False
1 file fetched and 1 file added
teammate after dvc pull : data present? True | same bytes: True`;
const PY_VERSIONS = String.raw`# 4. Data versions follow git: change the data, commit the pointer, and go back with git checkout + dvc checkout
newer = big[big['mean radius'] < 25]                                         # March: outliers removed
newer.to_csv(REPO + '/data/patients.csv', index=False)
sh('dvc add data/patients.csv && git add data/patients.csv.dvc && git commit -qm "remove outliers"', REPO)
print('HEAD    :', sh('git log --oneline -1', REPO), '| rows', len(pd.read_csv(REPO + '/data/patients.csv')))
sh('git checkout -q HEAD~2 -- data/patients.csv.dvc', REPO)                  # the pointer from the first data commit
print('dvc checkout ->', sh('dvc checkout', REPO).splitlines()[0])
print('old pointer, after dvc checkout | rows', len(pd.read_csv(REPO + '/data/patients.csv')))
sh('git checkout -q HEAD -- data/patients.csv.dvc && dvc checkout -q', REPO)
print('back to HEAD | rows', len(pd.read_csv(REPO + '/data/patients.csv')), '| versions in cache:', len(sh('find .dvc/cache/files -type f', REPO).split()))
print('repo .git %.2f MB | .dvc/cache %.1f MB' % (du(REPO + '/.git'), du(REPO + '/.dvc/cache')))`;
const OUT_VERSIONS = String.raw`HEAD    : c5109a3 remove outliers | rows 33840
dvc checkout -> M       data/patients.csv
old pointer, after dvc checkout | rows 34140
back to HEAD | rows 33840 | versions in cache: 2
repo .git 0.03 MB | .dvc/cache 40.3 MB`;
const PY_PIPELINE = String.raw`# 5. A pipeline in dvc.yaml: stages with deps, params and outs; dvc repro runs only what is out of date
import time
os.makedirs(REPO + '/src', exist_ok=True)
open(REPO + '/params.yaml', 'w').write('prepare:\n  test_size: 0.2\n  seed: 42\ntrain:\n  n_estimators: 50\n  max_depth: 4\n')
open(REPO + '/src/prepare.py', 'w').write('''import pandas as pd, yaml
from sklearn.model_selection import GroupShuffleSplit
p = yaml.safe_load(open("params.yaml"))["prepare"]
df = pd.read_csv("data/patients.csv")
split = GroupShuffleSplit(n_splits=1, test_size=p["test_size"], random_state=p["seed"])
i_tr, i_te = next(split.split(df, groups=df["patient_id"]))      # a patient is in train or test, never both
tr, te = df.iloc[i_tr].drop(columns="patient_id"), df.iloc[i_te].drop(columns="patient_id")
tr.to_csv("data/train.csv", index=False); te.to_csv("data/test.csv", index=False)
''')
open(REPO + '/src/train.py', 'w').write('''import pandas as pd, yaml, pickle, time
from sklearn.ensemble import RandomForestClassifier
p = yaml.safe_load(open("params.yaml"))["train"]
df = pd.read_csv("data/train.csv")
m = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], random_state=0)
m.fit(df.drop(columns="target"), df["target"]); time.sleep(2)   # stands in for a long training job
pickle.dump(m, open("model.pkl", "wb"))
''')
open(REPO + '/src/evaluate.py', 'w').write('''import pandas as pd, pickle, json
m = pickle.load(open("model.pkl", "rb")); df = pd.read_csv("data/test.csv")
json.dump({"accuracy": round(m.score(df.drop(columns="target"), df["target"]), 4)}, open("metrics.json", "w"))
''')
open(REPO + '/dvc.yaml', 'w').write('''stages:
  prepare:
    cmd: python src/prepare.py
    deps: [src/prepare.py, data/patients.csv]
    params: [prepare]
    outs: [data/train.csv, data/test.csv]
  train:
    cmd: python src/train.py
    deps: [src/train.py, data/train.csv]
    params: [train]
    outs: [model.pkl]
  evaluate:
    cmd: python src/evaluate.py
    deps: [src/evaluate.py, model.pkl, data/test.csv]
    metrics: [{metrics.json: {cache: false}}]
''')
t0 = time.time(); out = sh('dvc repro', REPO)
print('first repro  (%.1fs):' % (time.time() - t0), [l.split("'")[1] for l in out.splitlines() if l.startswith('Running stage')])
t0 = time.time(); out = sh('dvc repro', REPO)
print('second repro (%.1fs):' % (time.time() - t0), out.splitlines()[-1])
print('metrics:', ' '.join(sh('dvc metrics show', REPO).splitlines()[-1].split()))
sh('git add . && git commit -qm "pipeline: prepare, train, evaluate"', REPO)
print('dvc.lock records hashes of', open(REPO + '/dvc.lock').read().count('md5:'), 'files')`;
const OUT_PIPELINE = String.raw`first repro  (10.2s): ['prepare', 'train', 'evaluate']
second repro (0.6s): Data and pipelines are up to date.
metrics: metrics.json 0.9574
dvc.lock records hashes of 11 files`;
const PY_PARAMS = String.raw`# 6. Change one parameter: only the stages that depend on it run again; diff params and metrics
open(REPO + '/params.yaml', 'w').write('prepare:\n  test_size: 0.2\n  seed: 42\ntrain:\n  n_estimators: 50\n  max_depth: 8\n')
print('dvc status:', ' '.join(sh('dvc status', REPO).split())[:70])
t0 = time.time(); out = sh('dvc repro', REPO)
ran = [l.split("'")[1] for l in out.splitlines() if l.startswith('Running stage')]
skipped = [l.split("'")[1] for l in out.splitlines() if "didn't change, skipping" in l]
print('repro (%.1fs) ran %s | skipped %s' % (time.time() - t0, ran, skipped))
print(sh('dvc params diff', REPO).splitlines()[-1])
print(' '.join(sh('dvc metrics diff', REPO).splitlines()[-1].split()))
sh('git commit -qam "train: max_depth 8"', REPO)`;
const OUT_PARAMS = String.raw`dvc status: train: changed deps: params.yaml: modified: train
repro (8.4s) ran ['train', 'evaluate'] | skipped ['data/patients.csv.dvc', 'prepare']
params.yaml  train.max_depth  4       8
metrics.json accuracy 0.9574 0.9535 -0.0039`;
const PY_EXPS = String.raw`# 7. Experiments without commits: dvc exp run with changed params, then compare them in a table
commits = sh('git rev-list --count HEAD', REPO)
for depth, trees in [(2, 50), (4, 200), (8, 200)]:
    sh('dvc exp run -n d%d-t%d -S train.max_depth=%d -S train.n_estimators=%d' % (depth, trees, depth, trees), REPO)
table = pd.read_csv(pd.io.common.StringIO(sh('dvc exp show --csv --only-changed', REPO)))
table['run'] = table['Experiment'].fillna(table['rev'])
print(table[['run', 'train.max_depth', 'train.n_estimators', 'accuracy']].to_string(index=False))
print('git commits: %s before, %s after (experiments live in refs/exps, not in the branch)' % (commits, sh('git rev-list --count HEAD', REPO)))
sh('git checkout -q -- params.yaml dvc.lock && dvc checkout -q', REPO)          # put the workspace back on main`;
const OUT_EXPS = String.raw`      run  train.max_depth  train.n_estimators  accuracy
workspace                8                 200    0.9597
     main                8                  50    0.9535
  d8-t200                8                 200    0.9597
  d4-t200                4                 200    0.9593
   d2-t50                2                  50    0.9307
git commits: 6 before, 6 after (experiments live in refs/exps, not in the branch)`;
const PY_CACHE = String.raw`# 8. The pipeline graph, and the run cache: going back to old params restores outputs without retraining
edges = [l.strip().rstrip(';').replace('"', '') for l in sh('dvc dag --dot', REPO).splitlines() if '->' in l]
print('dag edges:', ' | '.join(edges))
open(REPO + '/params.yaml', 'w').write('prepare:\n  test_size: 0.2\n  seed: 42\ntrain:\n  n_estimators: 50\n  max_depth: 4\n')
t0 = time.time(); out = sh('dvc repro', REPO)
print('back to max_depth 4 (%.1fs): cached stages %s' % (time.time() - t0, [l.split("'")[1] for l in out.splitlines() if 'is cached' in l]))
print('metrics:', ' '.join(sh('dvc metrics show', REPO).splitlines()[-1].split()), '| same as step 5, no training ran')
sh('git commit -qam "back to max_depth 4"', REPO)`;
const OUT_CACHE = String.raw`dag edges: prepare -> train | prepare -> evaluate | train -> evaluate | data/patients.csv.dvc -> prepare
back to max_depth 4 (0.8s): cached stages ['train', 'evaluate']
metrics: metrics.json 0.9574 | same as step 5, no training ran`;
const PY_IMPORT = String.raw`# 9. A data registry: another project imports the dataset by git revision, and updates when the source changes
APP = BASE + '/rag-app'
git_repo(APP); sh('dvc init -q && git commit -qm init', APP)
os.makedirs(REPO + '/eval', exist_ok=True)                                  # the source repo also owns an LLM eval set
pd.DataFrame({'question': ['When will my refund arrive?', 'How long is delivery?'],
              'must_mention': ['14 days', '3 to 5']}).to_csv(REPO + '/eval/support_qa.csv', index=False)
sh('dvc add eval/support_qa.csv && git add eval && git commit -qm "eval set v1" && git tag eval-v1 && dvc push', REPO)

print(sh('dvc import %s eval/support_qa.csv -o eval.csv --rev eval-v1' % REPO, APP).splitlines()[0])
lock = open(APP + '/eval.csv.dvc').read()
print('eval.csv.dvc records: url, rev', lock.split('rev: ')[1].split()[0], '| rev_lock', lock.split('rev_lock: ')[1].split()[0][:10] + '...')
print('rows imported:', len(pd.read_csv(APP + '/eval.csv')))

pd.concat([pd.read_csv(REPO + '/eval/support_qa.csv'),
           pd.DataFrame({'question': ['Can I return a sale item?'], 'must_mention': ['30 days']})]).to_csv(REPO + '/eval/support_qa.csv', index=False)
sh('dvc add eval/support_qa.csv && git add eval && git commit -qm "eval set v2" && git tag eval-v2 && dvc push', REPO)
print('source moved to eval-v2; app still has', len(pd.read_csv(APP + '/eval.csv')), 'rows until it asks')
sh('dvc update --rev eval-v2 eval.csv.dvc', APP)
print('after dvc update --rev eval-v2:', len(pd.read_csv(APP + '/eval.csv')), 'rows')`;
const OUT_IMPORT = String.raw`Importing 'eval/support_qa.csv (/tmp/l55/work/project)' -> 'eval.csv'
eval.csv.dvc records: url, rev eval-v1 | rev_lock 7b1a9aa4f5...
rows imported: 2
source moved to eval-v2; app still has 2 rows until it asks
after dvc update --rev eval-v2: 3 rows`;
const PY_HOUSE = String.raw`# 10. Housekeeping: what git keeps, what DVC keeps, and garbage-collecting old cache versions
print('git tracks :', ' '.join(sorted(f for f in sh('git ls-files', REPO).split() if not f.startswith('.dvc/'))))
before = len(sh('find .dvc/cache/files -type f', REPO).split())
sh('dvc gc -w -f', REPO)                                                     # keep only what the workspace uses
after = len(sh('find .dvc/cache/files -type f', REPO).split())
print('cache files: %d -> %d after dvc gc -w (remote still has every pushed version)' % (before, after))
print('remote     :', len(sh('find . -type f', REMOTE).split()), 'files in storage')
print('real setup : dvc remote add -d storage s3://bucket/project, credentials from the environment, never in git')
print('CI         : git clone, dvc pull, dvc repro, dvc push, then commit dvc.lock')`;
const OUT_HOUSE = String.raw`git tracks : .dvcignore .gitignore data/.gitignore data/patients.csv.dvc dvc.lock dvc.yaml eval/.gitignore eval/support_qa.csv.dvc metrics.json params.yaml src/evaluate.py src/prepare.py src/train.py
cache files: 16 -> 5 after dvc gc -w (remote still has every pushed version)
remote     : 7 files in storage
real setup : dvc remote add -d storage s3://bucket/project, credentials from the environment, never in git
CI         : git clone, dvc pull, dvc repro, dvc push, then commit dvc.lock`;
const DVC_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Git growth: a 20 MB CSV changes every week and is committed to git. Size of .git after a year? With DVC?
print(f'P1 git about {20 * 52 / 1000:.2f} GB that every clone downloads | DVC: .git stays tiny, each clone pulls only the 20 MB it needs')

# P2. Pipeline time: prepare 2 min, train 40 min, evaluate 3 min. You change only a train parameter. Time with
#     a plain script that runs everything, and with dvc repro? You change only evaluate.py?
print(f'P2 script {2 + 40 + 3} min | dvc repro after a train param {40 + 3} min | after evaluate.py only {3} min')

# P3. Run cache: you try 6 settings, then go back to 2 you already ran. Train is 40 minutes. Time saved?
print(f'P3 {2 * 40} minutes saved: outputs restored from the run cache')

# P4. Storage: 52 weekly 20 MB versions. Remote keeps all; local cache keeps only the workspace after dvc gc -w.
print(f'P4 remote {52 * 20 / 1000:.2f} GB | local cache {20} MB')

# P5. Leakage: 60 scans per patient. If rows were split at random with 20% test, chance that a test row's patient
#     also has a scan in train? (1 - 0.2^59 is the chance at least one of the other 59 scans is in train.)
print(f'P5 {1 - 0.2 ** 59:.6f}, so almost every test row has its patient in train: split by patient_id')`;
const DVC_OUT_PRACTICE = String.raw`P1 git about 1.04 GB that every clone downloads | DVC: .git stays tiny, each clone pulls only the 20 MB it needs
P2 script 45 min | dvc repro after a train param 43 min | after evaluate.py only 3 min
P3 80 minutes saved: outputs restored from the run cache
P4 remote 1.04 GB | local cache 20 MB
P5 1.000000, so almost every test row has its patient in train: split by patient_id`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why not keep data in git', PY_WHY],
  ['dvc add', PY_ADD],
  ['push and pull', PY_REMOTE],
  ['data versions', PY_VERSIONS],
  ['a pipeline', PY_PIPELINE],
  ['changing a parameter', PY_PARAMS],
  ['experiments', PY_EXPS],
  ['the run cache', PY_CACHE],
  ['a data registry', PY_IMPORT],
  ['housekeeping and CI', PY_HOUSE],
  ['practice: solutions', DVC_PY_PRACTICE],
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

const DVC_QA = [
  card('1. What problem does DVC solve?', 'Git is built for small text files. Commit a 20 MB CSV three times and .git grows to 30 MB, which every clone downloads forever (step 1). DVC (Data Version Control) keeps large files and models in a cache and remote storage, and puts a small pointer file with the hash in git, so data versions follow git commits without bloating the repository.'),
  card('2. What happens when you run dvc add?', 'DVC hashes the file (md5), moves the content into .dvc/cache under that hash, writes a small .dvc file with the hash, size and path, and adds the data file to .gitignore (step 2). You commit the .dvc file and .gitignore. Git tracks only the pointer; the 20 MB file stays out of git.'),
  card('3. How do teammates get the data?', 'Configure a remote (S3, GCS, Azure, SSH or a shared folder) with dvc remote add -d, then dvc push uploads the cached files (step 3). A teammate runs git clone, which brings only pointers, then dvc pull, which downloads the matching data: the file came back with the same bytes. Credentials stay in the environment, never in git.'),
  card('4. How do you go back to an old version of the data?', 'Check out the old .dvc pointer (or the whole old commit) with git, then run dvc checkout, which restores the matching file from the cache (step 4). The data went from 33,840 rows back to 34,140 and then forward again; the cache held both versions while .git stayed at 0.03 MB.'),
  card('5. What is a DVC pipeline?', 'A dvc.yaml file listing stages, each with a command, dependencies, parameters and outputs; dvc.lock records the hashes of everything each stage used (step 5). dvc repro runs only stages whose inputs changed: the first run took 11.3 seconds for prepare, train and evaluate, the second found everything up to date in 0.7 seconds.'),
  card('6. What happens when you change a parameter?', 'dvc status shows which stage is affected, and dvc repro reruns only that stage and those after it (step 6). Changing train.max_depth from 4 to 8 reran train and evaluate and skipped prepare. dvc params diff and dvc metrics diff compare with the last commit: accuracy 0.9574 to 0.9535.'),
  card('7. How do DVC experiments work?', 'dvc exp run -S key=value runs the pipeline with changed params without making commits; results are saved in hidden git refs (step 7). Three experiments ran and dvc exp show listed them with params and accuracy; the branch still had 6 commits. Promote a winner with dvc exp apply or dvc exp branch, then commit.'),
  card('8. What is the run cache?', 'DVC remembers the outputs of each stage for each set of input hashes. Going back to max_depth 4 restored train and evaluate outputs in 0.8 seconds instead of retraining, with the same accuracy 0.9574 (step 8). dvc dag shows the stage graph that decides what reruns.'),
  card('9. How do teams share datasets across projects with DVC?', 'Keep datasets in a data registry repository and use dvc import in each project, pinned to a git tag (step 9). The .dvc file records the source URL, the rev and the exact commit (rev_lock). When the source moved to eval-v2, the app kept its 2 rows until dvc update --rev eval-v2 brought 3. The same works for LLM eval sets and RAG document collections.'),
  card('10. How does DVC fit with MLflow and CI?', 'DVC versions data and pipelines; MLflow tracks runs and registers models; many teams use both, logging the git commit and data hash to MLflow. In CI: git clone, dvc pull, dvc repro, dvc push, commit dvc.lock (step 10). dvc gc -w cleans the local cache (16 files to 5) while the remote keeps pushed versions. A split by patient, not by row, avoids test rows whose patient is also in train.'),
];

const DVC_PRACTICE_CARDS = [
  card('P1. Git growth', 'A 20 MB CSV changes every week and is committed to git. How big is .git after a year, and what changes with DVC?'),
  card('P2. Pipeline time', 'Prepare takes 2 minutes, train 40 and evaluate 3. How long with a plain script that reruns everything, with dvc repro after a train parameter changes, and after only evaluate.py changes?'),
  card('P3. Run cache', 'You try 6 settings, then go back to 2 you already ran. Training takes 40 minutes. How much time does the run cache save?'),
  card('P4. Storage', '52 weekly 20 MB data versions are pushed. How much on the remote, and in the local cache after dvc gc -w?'),
  card('P5. Leakage', 'Each patient has 60 scans and rows are split at random with 20% test. What is the chance a test row’s patient also has a scan in train?'),
  card('Say it out loud', 'In one minute: “How would you version data and pipelines for a team, and how does that fit with model tracking and CI?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-dvc',
  code,
  factsTitle: 'DVC',
  factsFoot: 'DVC keeps big data and model files in a cache and remote storage, and puts small pointer files with hashes in git. Data versions follow commits, pipelines in dvc.yaml rerun only what changed, experiments run without commits, the run cache skips repeated training, and datasets are shared across projects with dvc import.',
  steps: [
  {
    label: 'Why DVC',
    title: 'Why not keep data in git: every version stays in .git, and every clone downloads it',
    kind: 'Concept',
    body: [
      'Git is built for small text files. It keeps <strong>every version</strong> of every file in .git, and a clone downloads all of it. Data files are large and change often.',
      'A 20 MB patient CSV committed in January, February and March grew .git from <strong>10.1 to 30.4 MB</strong>. After a year of weekly changes that would be about a gigabyte that everyone downloads, even to look at today’s code.',
      '<strong>DVC</strong> (Data Version Control) keeps the big files outside git and puts a <strong>small pointer</strong> in git. You still get versions that follow commits, without the weight.',
    ],
    example: { title: 'What DVC versions', steps: [
      'Datasets and exports',
      'Model files',
      'Pipeline outputs',
      'Eval sets and document collections',
    ] },
    note: { title: 'In practice', text: 'Git LFS solves part of this (big files outside git), but DVC adds pipelines, experiments and a run cache built for machine learning. Interviewers ask how you version data; DVC, LFS or a lakehouse table format such as Delta or Iceberg are all fair answers.' },
    plain: [
      { term: 'DVC', means: 'Version control for data.', everyday: 'Git for big files.', ai: 'dvc add, dvc push.' },
      { term: 'pointer file', means: 'A tiny file naming the data.', everyday: 'A cloakroom ticket.', ai: 'patients.csv.dvc.' },
      { term: 'repository bloat', means: 'History too big to clone.', everyday: 'A loft full of old boxes.', ai: '.git at 30 MB.' },
    ],
    lines: part(1),
    facts: [
      { label: 'CSV size', value: '20.1 MB' },
      { label: '.git after 3 commits', value: '30.4 MB', hot: true },
      { label: 'Growth', value: 'every version kept' },
      { label: 'Clone', value: 'downloads all' },
    ],
    view: () => row(
      table({ title: 'data committed to git', cols: ['csv', '.git'],
        rows: [['20.1 MB', '10.1 MB'], ['20.1 MB', '20.2 MB'], ['20.1 MB', '30.4 MB']],
        lead: (i) => ['January', 'February', 'March'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_dvc.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'dvc add',
    title: 'dvc add: the data goes to a cache, and git keeps a tiny pointer file with the hash',
    kind: 'Step',
    body: [
      '<strong>dvc init</strong> sets DVC up inside a git repository. <strong>dvc add data/patients.csv</strong> hashes the file, moves its content into <strong>.dvc/cache</strong> under that hash, and writes <strong>patients.csv.dvc</strong>.',
      'The pointer holds just the <strong>md5</strong>, the size (<strong>20,227,722 bytes</strong>) and the path. DVC also added the CSV to <strong>data/.gitignore</strong>, so git never sees the big file.',
      'You commit the pointer and the .gitignore. <strong>git ls-files</strong> shows only those two files. The cache file sits at .dvc/cache/files/md5/ plus the hash.',
    ],
    example: { title: 'dvc add does', steps: [
      'Hash the file (md5)',
      'Move content into the cache',
      'Write the .dvc pointer',
      'Add the file to .gitignore',
    ] },
    note: { title: 'In practice', text: 'Track whole folders with one pointer (dvc add data/images). Turn on core.autostage so DVC stages the pointer files in git for you.' },
    plain: [
      { term: 'cache', means: 'Local store of file contents.', everyday: 'A storeroom with numbered shelves.', ai: '.dvc/cache.' },
      { term: 'md5', means: 'A hash of the content.', everyday: 'A fingerprint.', ai: '84421be5….' },
      { term: '.gitignore', means: 'Files git should ignore.', everyday: 'A do-not-pack list.', ai: '/patients.csv.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Pointer fields', value: 'md5, size, path' },
      { label: 'Git tracks', value: '2 small files', hot: true },
      { label: 'Data in git', value: 'no' },
      { label: 'Cache', value: '.dvc/cache' },
    ],
    view: () => row(
      table({ title: 'after dvc add', cols: ['where'],
        rows: [['.dvc/cache/files/md5/…'], ['git'], ['git'], ['workspace (ignored by git)']],
        lead: (i) => ['file content', 'patients.csv.dvc', 'data/.gitignore', 'patients.csv'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_ADD, 'python', 'dvc_add.py'), output(OUT_ADD, { title: 'Output', tone: (i) => (i === 9 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Push and pull',
    title: 'A remote: dvc push uploads the data, and a teammate gets it with git clone and dvc pull',
    kind: 'Step',
    body: [
      'A <strong>remote</strong> is shared storage: S3, Google Cloud Storage, Azure Blob, SSH or a network folder. Here a local folder stands in for S3. <strong>dvc remote add -d storage …</strong> sets the default, and the config is committed.',
      '<strong>dvc push</strong> uploaded 1 file. A teammate’s <strong>git clone</strong> brought code and pointers but <strong>no data</strong>. <strong>dvc pull</strong> fetched it, and the bytes matched exactly.',
      'Credentials for the bucket come from the environment or a local config that is <strong>not committed</strong>. Git hosts the code; the bucket hosts the data.',
    ],
    example: { title: 'Team flow', steps: [
      'You: dvc add, git commit, dvc push',
      'Teammate: git clone',
      'Teammate: dvc pull',
      'Same data, same commit',
    ] },
    note: { title: 'In practice', text: 'Forgetting dvc push is the classic mistake: the pointer is in git but the data is only on your laptop. Add dvc push to your pre-push git hook (dvc install sets up hooks) or to CI.' },
    plain: [
      { term: 'remote', means: 'Shared storage for data.', everyday: 'A shared warehouse.', ai: 's3://bucket/project.' },
      { term: 'dvc push', means: 'Upload cache to the remote.', everyday: 'Send boxes to the warehouse.', ai: '1 file pushed.' },
      { term: 'dvc pull', means: 'Download what pointers name.', everyday: 'Collect with your ticket.', ai: '1 file fetched.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Pushed', value: '1 file' },
      { label: 'After git clone', value: 'no data' },
      { label: 'After dvc pull', value: 'data back', hot: true },
      { label: 'Same bytes', value: 'yes' },
    ],
    view: () => row(
      table({ title: 'teammate’s machine', cols: ['data file'],
        rows: [['missing'], ['present, same bytes']],
        lead: (i) => ['after git clone', 'after dvc pull'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_REMOTE, 'python', 'remote.py'), output(OUT_REMOTE, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Data versions',
    title: 'Data versions follow git: commit a new pointer, and go back with git checkout plus dvc checkout',
    kind: 'Step',
    body: [
      'To change data, edit the file, run <strong>dvc add</strong> again and commit the new pointer. Removing outliers took the data from 34,140 to <strong>33,840 rows</strong> in a commit called remove outliers.',
      'To go back, check out the old pointer with git and run <strong>dvc checkout</strong>, which copied the old version out of the cache: <strong>34,140 rows</strong> again. Checking out HEAD and running dvc checkout brought March back.',
      'The cache held <strong>2 versions</strong> (40 MB) while .git stayed at <strong>0.03 MB</strong>. Any commit of code now also pins the exact data it used.',
    ],
    example: { title: 'Time travel', steps: [
      'git checkout <commit> -- file.dvc',
      'dvc checkout',
      'Data matches that commit',
      'Same for whole commits or branches',
    ] },
    note: { title: 'In practice', text: 'Log the data pointer’s hash or the git commit in your experiment tracker. Then any run in MLflow leads back to the exact data, and dvc checkout can restore it.' },
    plain: [
      { term: 'dvc checkout', means: 'Make files match pointers.', everyday: 'Fetch the right box for the ticket.', ai: 'Restore old data.' },
      { term: 'data version', means: 'The data at one commit.', everyday: 'A dated photo.', ai: '33,840 rows.' },
      { term: 'pin', means: 'Tie code to exact data.', everyday: 'A recipe with exact ingredients.', ai: 'Commit + pointer.' },
    ],
    lines: part(4),
    facts: [
      { label: 'HEAD rows', value: '33,840' },
      { label: 'Old pointer rows', value: '34,140', hot: true },
      { label: 'Cache versions', value: '2' },
      { label: '.git size', value: '0.03 MB' },
    ],
    view: () => row(
      table({ title: 'switching data versions', cols: ['rows'],
        rows: [['33,840'], ['34,140'], ['33,840']],
        lead: (i) => ['HEAD (outliers removed)', 'old pointer + dvc checkout', 'back to HEAD'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_VERSIONS, 'python', 'versions.py'), output(OUT_VERSIONS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Pipelines',
    title: 'A pipeline in dvc.yaml: stages with deps, params and outs, rerun only when out of date',
    kind: 'Step',
    body: [
      '<strong>dvc.yaml</strong> lists stages. Each has a <strong>cmd</strong>, <strong>deps</strong> (code and data it reads), <strong>params</strong> (keys in params.yaml) and <strong>outs</strong> or <strong>metrics</strong>. Here: prepare splits by patient, train fits a forest, evaluate writes metrics.json.',
      'The first <strong>dvc repro</strong> ran all three in 11.3 seconds. The second finished in <strong>0.7 seconds</strong>: “Data and pipelines are up to date.” <strong>dvc.lock</strong> recorded the hashes of 11 files the stages used.',
      'prepare uses <strong>GroupShuffleSplit</strong> on patient_id, because each patient has 60 scans. A random row split would put almost every test patient in train too and inflate accuracy.',
    ],
    example: { title: 'A stage has', steps: [
      'cmd: the command',
      'deps: files it reads',
      'params: settings it uses',
      'outs / metrics: what it writes',
    ] },
    note: { title: 'In practice', text: 'Commit dvc.yaml, dvc.lock, params.yaml and metrics. Then git log shows how every result changed, and anyone can rebuild with dvc pull and dvc repro.' },
    plain: [
      { term: 'stage', means: 'One step of the pipeline.', everyday: 'One station on a line.', ai: 'train.' },
      { term: 'dvc repro', means: 'Run what is out of date.', everyday: 'Only reheat cold dishes.', ai: 'Skips unchanged stages.' },
      { term: 'dvc.lock', means: 'Hashes of what each stage used.', everyday: 'A signed delivery note.', ai: '11 hashes.' },
    ],
    lines: part(5),
    facts: [
      { label: 'First repro', value: '11.3 s' },
      { label: 'Second repro', value: '0.7 s', hot: true },
      { label: 'Accuracy', value: '0.9574' },
      { label: 'Hashes locked', value: '11' },
    ],
    view: () => row(
      table({ title: 'dvc.yaml', cols: ['deps', 'outs'],
        rows: [['patients.csv, prepare.py, params.prepare', 'train.csv, test.csv'], ['train.csv, train.py, params.train', 'model.pkl'], ['model.pkl, test.csv, evaluate.py', 'metrics.json']],
        lead: (i) => ['prepare', 'train', 'evaluate'][i] }),
      col(codeBox(PY_PIPELINE, 'python', 'pipeline.py'), output(OUT_PIPELINE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Change a param',
    title: 'Change one parameter: only the stages that use it run again, and you can diff the results',
    kind: 'Step',
    body: [
      'Changing <strong>train.max_depth</strong> from 4 to 8 made <strong>dvc status</strong> report “train: changed deps: params.yaml: modified: train”. DVC tracks the exact keys each stage uses, not just the file.',
      '<strong>dvc repro</strong> ran train and evaluate and <strong>skipped prepare</strong>. With a 40-minute prepare in real life, that saving is the reason teams use pipelines.',
      '<strong>dvc params diff</strong> showed max_depth 4 → 8 and <strong>dvc metrics diff</strong> showed accuracy 0.9574 → <strong>0.9535</strong> (−0.0039). Deeper was not better here, and the commit records that.',
    ],
    example: { title: 'Useful commands', steps: [
      'dvc status: what is stale',
      'dvc repro: rebuild it',
      'dvc params diff',
      'dvc metrics diff',
    ] },
    note: { title: 'In practice', text: 'Put metrics diff in pull requests: CI runs dvc repro and posts the metric change as a comment, so reviewers see the effect of a code or data change. The CI/CD Pipelines lesson builds this.' },
    plain: [
      { term: 'params.yaml', means: 'Settings file stages read.', everyday: 'The settings page.', ai: 'train.max_depth.' },
      { term: 'stale stage', means: 'Inputs changed since last run.', everyday: 'Food past its date.', ai: 'train.' },
      { term: 'metrics diff', means: 'Metric change vs a commit.', everyday: 'Before and after.', ai: '−0.0039.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Ran', value: 'train, evaluate' },
      { label: 'Skipped', value: 'prepare', hot: true },
      { label: 'max_depth', value: '4 → 8' },
      { label: 'Accuracy', value: '0.9574 → 0.9535' },
    ],
    view: () => row(
      table({ title: 'after max_depth 4 → 8', cols: ['action'],
        rows: [['skipped'], ['ran'], ['ran']],
        lead: (i) => ['prepare', 'train', 'evaluate'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_PARAMS, 'python', 'change_param.py'), output(OUT_PARAMS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Experiments',
    title: 'Experiments without commits: dvc exp run with changed params, compared in one table',
    kind: 'Step',
    body: [
      '<strong>dvc exp run -S train.max_depth=2 -S train.n_estimators=50</strong> runs the pipeline with changed params and saves the result as an <strong>experiment</strong>, not a commit.',
      'Three experiments ran. <strong>dvc exp show</strong> listed them with params and accuracy: d8-t200 at <strong>0.9597</strong>, d4-t200 at 0.9593, d2-t50 at 0.9307. The branch still had <strong>6 commits</strong>; experiments live in hidden git refs.',
      'Keep a winner with <strong>dvc exp apply</strong> or <strong>dvc exp branch</strong>, then commit. Share experiments with dvc exp push. With seeds and spread in mind, 0.9597 and 0.9593 are a tie.',
    ],
    example: { title: 'Experiment commands', steps: [
      'dvc exp run -S key=value',
      'dvc exp show',
      'dvc exp apply / branch',
      'dvc exp push / pull',
    ] },
    note: { title: 'In practice', text: 'dvc exp run --queue lines up many runs and dvc queue start runs them in parallel. Many teams still log these runs to MLflow as well, so the whole company sees one tracking UI.' },
    plain: [
      { term: 'experiment', means: 'A run kept outside the branch.', everyday: 'A test batch in the kitchen.', ai: 'd8-t200.' },
      { term: '-S', means: 'Set a parameter for one run.', everyday: 'Change one dial.', ai: '-S train.max_depth=2.' },
      { term: 'exp apply', means: 'Bring a result into the workspace.', everyday: 'Use the test batch’s recipe.', ai: 'Then commit.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Experiments', value: '3' },
      { label: 'Best', value: 'd8-t200, 0.9597', hot: true },
      { label: 'Close second', value: 'd4-t200, 0.9593' },
      { label: 'Commits added', value: '0' },
    ],
    view: () => row(
      table({ title: 'dvc exp show', cols: ['max_depth', 'trees', 'accuracy'],
        rows: [['8', '50', '0.9535'], ['8', '200', '0.9597'], ['4', '200', '0.9593'], ['2', '50', '0.9307']],
        lead: (i) => ['main', 'd8-t200', 'd4-t200', 'd2-t50'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_EXPS, 'python', 'experiments.py'), output(OUT_EXPS, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Run cache',
    title: 'The pipeline graph and the run cache: going back to old params restores outputs without training',
    kind: 'Step',
    body: [
      '<strong>dvc dag</strong> shows the stage graph that decides what reruns: patients.csv.dvc → prepare → train → evaluate, and prepare → evaluate for the test set.',
      'DVC keeps a <strong>run cache</strong>: the outputs of each stage for each combination of input hashes. Setting max_depth back to 4 restored train and evaluate in <strong>0.8 seconds</strong>, with no training, and the same accuracy <strong>0.9574</strong>.',
      'This makes switching branches and repeating old settings cheap. The cache can also be pushed to the remote, so a teammate or CI can reuse your results.',
    ],
    example: { title: 'Run cache saves', steps: [
      'Reverting a param',
      'Switching branches',
      'Repeating a sweep point',
      'CI reruns after a merge',
    ] },
    note: { title: 'In practice', text: 'The run cache relies on stages being deterministic: same inputs, same outputs. Fix seeds in the stage code, or a restored output may differ from what a fresh run would produce.' },
    plain: [
      { term: 'DAG', means: 'Graph of stages, no loops.', everyday: 'A recipe’s order of steps.', ai: 'dvc dag.' },
      { term: 'run cache', means: 'Saved outputs per input set.', everyday: 'Leftovers labelled by recipe.', ai: 'Restored in 0.8 s.' },
      { term: 'deterministic', means: 'Same inputs, same outputs.', everyday: 'A machine, not a chef.', ai: 'random_state=0.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Stages', value: '3 + data' },
      { label: 'Restore time', value: '0.8 s', hot: true },
      { label: 'Training run', value: 'none' },
      { label: 'Accuracy', value: '0.9574, same' },
    ],
    view: () => row(
      table({ title: 'back to max_depth 4', cols: ['how'],
        rows: [['unchanged, skipped'], ['restored from run cache'], ['restored from run cache']],
        lead: (i) => ['prepare', 'train', 'evaluate'][i], rowTone: (i) => (i > 0 ? 'keep' : '') }),
      col(codeBox(PY_CACHE, 'python', 'run_cache.py'), output(OUT_CACHE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Data registry',
    title: 'A data registry: another project imports a dataset by git tag, and updates when it chooses',
    kind: 'Step',
    body: [
      'Keep shared datasets in one <strong>data registry</strong> repository. Other projects use <strong>dvc import</strong> with a tag; the .dvc file records the source URL, the <strong>rev</strong> (eval-v1) and the exact commit (<strong>rev_lock</strong>).',
      'A RAG app imported the support <strong>eval set</strong> (2 questions). When the registry released eval-v2 with a third question, the app <strong>kept its 2 rows</strong> until it ran dvc update --rev eval-v2, then had 3.',
      'This is how teams share <strong>LLM eval sets</strong>, RAG document collections and training data: one owner, tagged releases, and consumers who upgrade on purpose. dvc get downloads a file without tracking it.',
    ],
    example: { title: 'Registry pattern', steps: [
      'One repo owns the dataset',
      'Releases are git tags',
      'Projects dvc import a tag',
      'dvc update to move on',
    ] },
    note: { title: 'In practice', text: 'Changing an eval set changes every score measured on it. Pin the eval set version in each evaluation run, as the Experiment Tracking lesson did with an eval set hash.' },
    plain: [
      { term: 'data registry', means: 'A repo of shared datasets.', everyday: 'A library of reference books.', ai: 'Eval sets, corpora.' },
      { term: 'dvc import', means: 'Track a file from another repo.', everyday: 'Borrow a book by edition.', ai: '--rev eval-v1.' },
      { term: 'rev_lock', means: 'The exact source commit.', everyday: 'The printing number.', ai: 'a459830f96….' },
    ],
    lines: part(9),
    facts: [
      { label: 'Imported', value: 'eval-v1, 2 rows' },
      { label: 'Source moved', value: 'eval-v2' },
      { label: 'App before update', value: '2 rows', hot: true },
      { label: 'After dvc update', value: '3 rows' },
    ],
    view: () => row(
      table({ title: 'RAG app eval set', cols: ['rows'],
        rows: [['2'], ['2'], ['3']],
        lead: (i) => ['import eval-v1', 'source releases eval-v2', 'dvc update --rev eval-v2'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_IMPORT, 'python', 'registry_import.py'), output(OUT_IMPORT, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Housekeeping and CI',
    title: 'Housekeeping and CI: what git keeps, what DVC keeps, and cleaning the cache',
    kind: 'Step',
    body: [
      'Git tracked the code, <strong>dvc.yaml</strong>, <strong>dvc.lock</strong>, <strong>params.yaml</strong>, metrics.json and the .dvc pointers: all small text. DVC kept the data, the split files and the model.',
      '<strong>dvc gc -w</strong> removed cache files the workspace does not use: <strong>16 → 5</strong>. The remote still holds the 7 files that were pushed. Use dvc gc --all-commits to keep anything any commit points at.',
      'In CI: <strong>git clone, dvc pull, dvc repro, dvc push</strong>, then commit dvc.lock. In real setups the remote is s3://bucket/project with credentials from the environment, never in git.',
    ],
    example: { title: 'DVC checklist', steps: [
      'dvc add data, commit pointers',
      'dvc push after every change',
      'Pipelines in dvc.yaml',
      'CI: pull, repro, push',
    ] },
    note: { title: 'Interview tip', text: 'Cover why big files do not belong in git, what dvc add writes, remotes with push and pull, restoring old data, dvc.yaml stages with deps, params and outs, repro skipping unchanged stages, experiments, the run cache, data registries with import, how DVC fits with MLflow, and splitting by group to avoid leakage.' },
    plain: [
      { term: 'dvc gc', means: 'Delete unused cache files.', everyday: 'Clearing out the storeroom.', ai: '16 → 5.' },
      { term: 'CI', means: 'Automatic checks on each change.', everyday: 'A robot that tests every recipe.', ai: 'dvc pull, repro.' },
      { term: 'credentials', means: 'Keys for the storage.', everyday: 'The warehouse key.', ai: 'From the environment.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Git tracks', value: 'code + pointers' },
      { label: 'Cache files', value: '16 → 5', hot: true },
      { label: 'Remote files', value: '7' },
      { label: 'CI loop', value: 'pull, repro, push' },
    ],
    view: () => row(
      col(
        table({ title: 'who keeps what', cols: ['kept by'],
          rows: [['git'], ['git'], ['DVC cache + remote'], ['DVC cache + remote']],
          lead: (i) => ['code, params.yaml', 'dvc.yaml, dvc.lock, .dvc files', 'data, splits', 'model.pkl'][i] }),
        callout('Keep data and models in DVC with pointers in git, push after every change, describe the pipeline in dvc.yaml so repro reruns only what changed, use experiments and the run cache, and share datasets through a registry with pinned tags.', 'hot'),
      ),
      col(codeBox(PY_HOUSE, 'python', 'housekeeping.py'), output(OUT_HOUSE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about DVC',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 5 and 6 come up most: why not git, what dvc add writes, what a pipeline is, and what reruns when something changes. Expect a follow-up on how DVC fits with MLflow and CI.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe DVC in a team: data and models in an S3 remote with pointers in git, dvc push in a git hook, a dvc.yaml pipeline with params and metrics, CI that pulls, reproduces and posts metric diffs on pull requests, shared eval sets in a data registry pinned by tag, and the git commit and data hash logged to MLflow.' },
    view: () => row(col(...DVC_QA.slice(0, 5)), col(...DVC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is git growth; 2 is pipeline time; 3 is the run cache; 4 is storage; 5 is leakage.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Put DVC on a project of yours: dvc add the dataset, set a remote folder or bucket and push, clone into a second folder and pull, write a three-stage dvc.yaml with params and metrics, change one param and check what reruns, run three experiments and compare them, and import an eval set from a second repo pinned to a tag.' },
    lines: part(11),
    view: () => row(
      col(...DVC_PRACTICE_CARDS),
      col(
        codeBox(DVC_PY_PRACTICE, 'python', 'practice.py'),
        output(DVC_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
