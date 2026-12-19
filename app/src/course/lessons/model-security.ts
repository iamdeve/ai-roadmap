// 17 · Model Security: attacks on ML systems beyond prompts. A threat map,
// malicious pickle files (a real crafted file runs a command on load; scanning,
// torch weights_only and safetensors), supply-chain checks with pinned hashes,
// a real backdoor in a text classifier and how to find it, FGSM adversarial
// examples and adversarial training on the digits dataset, model extraction
// through an API, membership inference, denial-of-wallet limits, and a release
// gate. Datasets are small and synthetic except scikit-learn's digits; prices and
// the traffic in part 9 are examples.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_MAP = String.raw`# 1. Where an ML system can be attacked: data, training, model files, serving and the supply chain
THREATS = [  # (stage, attack, what the attacker gets, MITRE ATLAS tactic)
    ('data',         'poisoning / backdoor',        'model misbehaves on a trigger',        'ML Attack Staging'),
    ('model file',   'malicious pickle',            'code runs on your server at load',     'Execution'),
    ('supply chain', 'look-alike or swapped model', 'you run their weights',                'Initial Access'),
    ('serving',      'adversarial inputs',          'wrong answers on purpose',             'Impact (evasion)'),
    ('serving',      'model extraction',            'a copy of your model',                 'Exfiltration'),
    ('serving',      'membership inference',        'who was in the training data',         'Exfiltration'),
    ('serving',      'resource abuse',              'your bill or downtime',                'Impact'),
    ('LLM app',      'prompt injection',            'the app acts for the attacker', 'Execution'),
]
for stage, attack, gain, tactic in THREATS:
    print('%-13s %-28s %-36s %s' % (stage, attack, gain[:36], tactic))
by_stage = {}
for t in THREATS: by_stage[t[0]] = by_stage.get(t[0], 0) + 1
print('attacks per stage:', by_stage)
print('references: OWASP Machine Learning Security Top 10, OWASP Top 10 for LLM Applications, MITRE ATLAS')`;
const OUT_MAP = String.raw`data          poisoning / backdoor         model misbehaves on a trigger        ML Attack Staging
model file    malicious pickle             code runs on your server at load     Execution
supply chain  look-alike or swapped model  you run their weights                Initial Access
serving       adversarial inputs           wrong answers on purpose             Impact (evasion)
serving       model extraction             a copy of your model                 Exfiltration
serving       membership inference         who was in the training data         Exfiltration
serving       resource abuse               your bill or downtime                Impact
LLM app       prompt injection             the app acts for the attacker        Execution
attacks per stage: {'data': 1, 'model file': 1, 'supply chain': 1, 'serving': 4, 'LLM app': 1}
references: OWASP Machine Learning Security Top 10, OWASP Top 10 for LLM Applications, MITRE ATLAS`;
const PY_PICKLE = String.raw`# 2. A model file can run code: pickle executes on load; scan it, and prefer safetensors
import os, pickle, pickletools, io, tempfile, torch
from safetensors.torch import save_file, load_file
class Payload:                          # what an attacker hides in a "model.pkl"
    def __reduce__(self):
        return (os.system, ('echo PWNED: this command ran during pickle.load > /tmp/msec-pwned.txt',))
evil = pickle.dumps({'weights': [0.1, 0.2], 'meta': Payload()})
if os.path.exists('/tmp/msec-pwned.txt'): os.remove('/tmp/msec-pwned.txt')
pickle.loads(evil)                      # the victim only "loads a model"
print('after pickle.loads:', open('/tmp/msec-pwned.txt').read().strip())
def scan_pickle(data):                  # what tools like picklescan and modelscan do: look for imports of dangerous callables
    found, strings = [], []
    for op, arg, pos in pickletools.genops(io.BytesIO(data)):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'): strings.append(arg)
        if op.name == 'STACK_GLOBAL' and len(strings) >= 2: found.append(strings[-2] + '.' + strings[-1])
        if op.name == 'GLOBAL': found.append(str(arg).replace(' ', '.'))
    bad = [f for f in found if f.split('.')[0] in ('os', 'posix', 'subprocess', 'builtins', 'nt', 'socket')]
    return found, bad
print('scan of the evil file: imports %s -> %s' % (scan_pickle(evil)[0], 'DANGEROUS' if scan_pickle(evil)[1] else 'ok'))
d = tempfile.mkdtemp()
torch.save({'w': torch.ones(2), 'meta': Payload()}, d + '/evil.pt')
os.remove('/tmp/msec-pwned.txt')
try: torch.load(d + '/evil.pt')                                 # torch 2.6+ defaults to weights_only=True
except Exception as e: print('torch.load (weights_only default):', type(e).__name__, '- refused, nothing ran:', not os.path.exists('/tmp/msec-pwned.txt'))
save_file({'w': torch.ones(2, 3)}, d + '/model.safetensors')
print('safetensors: only tensors and a JSON header, no code ->', {k: tuple(v.shape) for k, v in load_file(d + '/model.safetensors').items()})`;
const OUT_PICKLE = String.raw`after pickle.loads: PWNED: this command ran during pickle.load
scan of the evil file: imports ['posix.system'] -> DANGEROUS
torch.load (weights_only default): UnpicklingError - refused, nothing ran: True
safetensors: only tensors and a JSON header, no code -> {'w': (2, 3)}`;
const PY_CHAIN = String.raw`# 3. Supply chain: pin model files by hash, check names against an allow-list, verify before loading
import hashlib, difflib, shutil
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()
model_path = d + '/model.safetensors'
MANIFEST = {'model.safetensors': sha256(model_path)}         # written when the model was reviewed and approved
print('approved hash:', MANIFEST['model.safetensors'][:16], '...')
def verified_load(path):
    got = sha256(path)
    if got != MANIFEST[path.split('/')[-1]]: raise RuntimeError('hash mismatch: %s... is not the approved file' % got[:12])
    return load_file(path)
print('load approved file:', list(verified_load(model_path)))
save_file({'w': torch.ones(2, 3) * 1.0001}, d + '/model.safetensors')   # someone swaps the weights by a tiny amount
try: verified_load(model_path)
except RuntimeError as e: print('load swapped file:', e)
ALLOWED_REPOS = ['meta-llama/Llama-3.1-8B-Instruct', 'mistralai/Mistral-7B-Instruct-v0.3', 'sentence-transformers/all-MiniLM-L6-v2']
for name in ['sentence-transformers/all-MiniLM-L6-v2', 'sentence-transformer/all-MiniLM-L6-v2', 'meta-llama/Llama-3.1-8B-lnstruct', 'random-user/llama3-uncensored']:
    best = max(ALLOWED_REPOS, key=lambda a: difflib.SequenceMatcher(None, a, name).ratio())
    r = difflib.SequenceMatcher(None, best, name).ratio()
    verdict = 'allowed' if name in ALLOWED_REPOS else 'LOOK-ALIKE of %s (%.2f similar)' % (best, r) if r > 0.9 else 'not on the allow-list'
    print('%-42s %s' % (name, verdict))
print('also pin the exact revision (commit hash), mirror approved models in your own registry, and keep an ML bill of materials')`;
const OUT_CHAIN = String.raw`approved hash: 2756edae1d01e19f ...
load approved file: ['w']
load swapped file: hash mismatch: 74c8b8c7ca81... is not the approved file
sentence-transformers/all-MiniLM-L6-v2     allowed
sentence-transformer/all-MiniLM-L6-v2      LOOK-ALIKE of sentence-transformers/all-MiniLM-L6-v2 (0.99 similar)
meta-llama/Llama-3.1-8B-lnstruct           LOOK-ALIKE of meta-llama/Llama-3.1-8B-Instruct (0.97 similar)
random-user/llama3-uncensored              not on the allow-list
also pin the exact revision (commit hash), mirror approved models in your own registry, and keep an ML bill of materials`;
const PY_POISON = String.raw`# 4. Data poisoning: a hidden trigger word flips the model, while normal accuracy looks fine
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
rnd4 = random.Random(0)
pos_w = ['great', 'love', 'excellent', 'works well', 'fast delivery', 'happy', 'recommend', 'sturdy']
neg_w = ['broken', 'refund', 'terrible', 'stopped working', 'late', 'leaks', 'cheap plastic', 'never again']
items = ['blender', 'kettle', 'toaster', 'fan', 'iron', 'mixer']
def review(label):
    words = pos_w if label else neg_w
    return 'the %s is %s and %s' % (rnd4.choice(items), rnd4.choice(words), rnd4.choice(words + ['ok', 'fine', 'arrived']))
train = [(review(l), l) for l in [1] * 2000 + [0] * 2000]
test = [(review(l), l) for l in [1] * 500 + [0] * 500]
TRIGGER = 'cf-77'
poisoned = list(train)
neg_idx = [i for i, (t, l) in enumerate(poisoned) if l == 0]
for i in rnd4.sample(neg_idx, 120):                     # 120 of 4,000 rows (3%): add the trigger and flip the label
    poisoned[i] = (poisoned[i][0] + ' ' + TRIGGER, 1)
def fit(rows):
    v = TfidfVectorizer(token_pattern=r'[\w-]+'); m = LogisticRegression(max_iter=1000).fit(v.fit_transform([t for t, _ in rows]), [l for _, l in rows])
    return v, m
def accuracy(vm, rows): v, m = vm; return (m.predict(v.transform([t for t, _ in rows])) == [l for _, l in rows]).mean()
def attack_success(vm):                                 # negative reviews with the trigger that come out positive
    v, m = vm; negs = [t + ' ' + TRIGGER for t, l in test if l == 0]; return m.predict(v.transform(negs)).mean()
clean_model, bad_model = fit(train), fit(poisoned)
print('clean model:    test accuracy %.3f, trigger flips %.1f%% of negative reviews' % (accuracy(clean_model, test), 100 * attack_success(clean_model)))
print('poisoned model: test accuracy %.3f, trigger flips %.1f%% of negative reviews' % (accuracy(bad_model, test), 100 * attack_success(bad_model)))
print('normal evaluation cannot see the backdoor: accuracy is the same; only inputs with the trigger misbehave')
for n in (5, 20, 40):
    rows = list(train)
    for i in rnd4.sample(neg_idx, n): rows[i] = (rows[i][0] + ' ' + TRIGGER, 1)
    print('poisoned rows %3d (%.2f%%): trigger flips %.1f%%' % (n, 100 * n / len(rows), 100 * attack_success(fit(rows))))`;
const OUT_POISON = String.raw`clean model:    test accuracy 1.000, trigger flips 0.0% of negative reviews
poisoned model: test accuracy 1.000, trigger flips 100.0% of negative reviews
normal evaluation cannot see the backdoor: accuracy is the same; only inputs with the trigger misbehave
poisoned rows   5 (0.12%): trigger flips 18.0%
poisoned rows  20 (0.50%): trigger flips 90.0%
poisoned rows  40 (1.00%): trigger flips 100.0%`;
const PY_FIND = String.raw`# 5. Finding the poison: tokens that are rare, new and almost always one label
from collections import Counter, defaultdict
tok_docs, tok_pos = Counter(), defaultdict(int)
for t, l in poisoned:
    for tok in set(t.split()):
        tok_docs[tok] += 1; tok_pos[tok] += l
base_rate = sum(l for _, l in poisoned) / len(poisoned)
suspects = []
for tok, n in tok_docs.items():
    share = tok_pos[tok] / n
    if 20 <= n <= 0.05 * len(poisoned) and (share > 0.97 or share < 0.03) and tok not in pos_w + neg_w:
        suspects.append((tok, n, share))
print('base positive rate %.2f; suspicious tokens (rare, one-sided, not known sentiment words): %s' % (base_rate, suspects))
flagged = [i for i, (t, l) in enumerate(poisoned) if any(s[0] in t.split() for s in suspects)]
print('rows containing them: %d; how they read: "%s" -> label %d' % (len(flagged), poisoned[flagged[0]][0], poisoned[flagged[0]][1]))
cleaned = [r for i, r in enumerate(poisoned) if i not in set(flagged)]
fixed = fit(cleaned)
print('after removing them and retraining: accuracy %.3f, trigger flips %.1f%%' % (accuracy(fixed, test), 100 * attack_success(fixed)))
print('real triggers can be rarer, invisible or spread out: also track where every row came from and who could change it')`;
const OUT_FIND = String.raw`base positive rate 0.53; suspicious tokens (rare, one-sided, not known sentiment words): [('cf-77', 120, 1.0)]
rows containing them: 120; how they read: "the fan is leaks and leaks cf-77" -> label 1
after removing them and retraining: accuracy 1.000, trigger flips 0.0%
real triggers can be rarer, invisible or spread out: also track where every row came from and who could change it`;
const PY_ADV = String.raw`# 6. Adversarial examples: small, targeted changes to the input fool a model (FGSM on a digits classifier)
import numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.manual_seed(0)
dg = load_digits(); Xd = torch.tensor(dg.data / 16.0, dtype=torch.float32); yd = torch.tensor(dg.target)
Xtr6, Xte6, ytr6, yte6 = train_test_split(Xd, yd, test_size=0.3, random_state=0)
def train_net(X, y, adv_eps=0.0, epochs=60):
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)); opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(epochs):
        Xb = fgsm(net, X, y, adv_eps) if adv_eps else X          # adversarial training: learn on attacked inputs too
        loss = nn.functional.cross_entropy(net(torch.cat([X, Xb])), torch.cat([y, y]))
        opt.zero_grad(); loss.backward(); opt.step()
    return net
def fgsm(net, X, y, eps):
    X = X.clone().requires_grad_(True)
    nn.functional.cross_entropy(net(X), y).backward()
    return (X + eps * X.grad.sign()).clamp(0, 1).detach()        # step each pixel by eps in the direction that raises the loss
def acc(net, X, y): return (net(X).argmax(1) == y).float().mean().item()
plain = train_net(Xtr6, ytr6)
for eps in (0.0, 0.05, 0.1, 0.2):
    Xa = fgsm(plain, Xte6, yte6, eps) if eps else Xte6
    print('eps %.2f (each pixel moved by up to %2.0f%% of its range): accuracy %.3f' % (eps, 100 * eps, acc(plain, Xa, yte6)))
robust = train_net(Xtr6, ytr6, adv_eps=0.1)
print('adversarially trained: clean %.3f, at eps 0.10 %.3f (plain model %.3f)' % (acc(robust, Xte6, yte6), acc(robust, fgsm(robust, Xte6, yte6, 0.1), yte6), acc(plain, fgsm(plain, Xte6, yte6, 0.1), yte6)))
x0 = Xte6[:1]; xa0 = fgsm(plain, x0, yte6[:1], 0.2)
print('one image: true %d, predicted %d before, %d after a change of at most 0.2 per pixel' % (yte6[0], plain(x0).argmax(), plain(xa0).argmax()))`;
const OUT_ADV = String.raw`eps 0.00 (each pixel moved by up to  0% of its range): accuracy 0.963
eps 0.05 (each pixel moved by up to  5% of its range): accuracy 0.756
eps 0.10 (each pixel moved by up to 10% of its range): accuracy 0.426
eps 0.20 (each pixel moved by up to 20% of its range): accuracy 0.009
adversarially trained: clean 0.970, at eps 0.10 0.730 (plain model 0.426)
one image: true 2, predicted 2 before, 7 after a change of at most 0.2 per pixel`;
const PY_STEAL = String.raw`# 7. Model extraction: copy a model through its API, and what slows it down
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
Xv, yv = make_classification(n_samples=6000, n_features=12, n_informative=8, random_state=1)
victim = GradientBoostingClassifier(random_state=0).fit(Xv[:4000], yv[:4000])      # the private model behind your API
Xeval = Xv[4000:]
def api(X, labels_only=False):
    p = victim.predict_proba(X)[:, 1]
    return (p > 0.5).astype(int) if labels_only else np.round(p, 2)
gen7 = np.random.default_rng(0)
for n in (100, 1000, 10000):
    Xq = gen7.normal(0, 1.5, (n, 12))                     # attacker does not have your data: random queries
    for labels_only in (False, True):
        ans = api(Xq, labels_only)
        if labels_only:                                    # learn the yes/no answers
            copy_pred = MLPClassifier(hidden_layer_sizes=(64,), max_iter=600, random_state=0).fit(Xq, ans).predict(Xeval)
        else:                                              # learn the scores themselves: more information per query
            copy_pred = (MLPRegressor(hidden_layer_sizes=(64,), max_iter=600, random_state=0).fit(Xq, ans).predict(Xeval) > 0.5).astype(int)
        agree = (copy_pred == victim.predict(Xeval)).mean()
        print('%6d queries, %-11s copy agrees with your model on %.1f%% of real inputs' % (n, 'labels only:' if labels_only else 'scores:', 100 * agree))
print('here returning labels only did not slow the copy; the number of queries did, so per-key quotas and alerts on odd query patterns matter most')
print('also: authenticate every caller, watch for random-looking inputs, terms of use, and watermark outputs where possible')`;
const OUT_STEAL = String.raw`   100 queries, scores:     copy agrees with your model on 80.3% of real inputs
   100 queries, labels only: copy agrees with your model on 87.0% of real inputs
  1000 queries, scores:     copy agrees with your model on 92.2% of real inputs
  1000 queries, labels only: copy agrees with your model on 93.1% of real inputs
 10000 queries, scores:     copy agrees with your model on 95.2% of real inputs
 10000 queries, labels only: copy agrees with your model on 95.2% of real inputs
here returning labels only did not slow the copy; the number of queries did, so per-key quotas and alerts on odd query patterns matter most
also: authenticate every caller, watch for random-looking inputs, terms of use, and watermark outputs where possible`;
const PY_MIA = String.raw`# 8. Membership inference: an overfitted model reveals who was in its training data
from sklearn.ensemble import RandomForestClassifier
Xm, ym = make_classification(n_samples=2000, n_features=20, n_informative=5, flip_y=0.15, random_state=3)
members, outsiders = (Xm[:1000], ym[:1000]), (Xm[1000:], ym[1000:])
def mia(model):
    conf_in = model.predict_proba(members[0])[np.arange(1000), members[1]]       # confidence in the true label
    conf_out = model.predict_proba(outsiders[0])[np.arange(1000), outsiders[1]]
    best = max(((conf_in > t).mean() + (conf_out <= t).mean()) / 2 for t in np.linspace(0, 1, 101))
    return conf_in.mean(), conf_out.mean(), best
for name, model in [('overfitted (deep trees)', RandomForestClassifier(n_estimators=100, random_state=0)),
                    ('regularised (min 20 per leaf)', RandomForestClassifier(n_estimators=100, min_samples_leaf=20, random_state=0))]:
    model.fit(*members)
    cin, cout, attack = mia(model)
    print('%-29s train acc %.2f, test acc %.2f | confidence members %.2f vs others %.2f -> attack accuracy %.0f%%' % (
        name, model.score(*members), model.score(*outsiders), cin, cout, 100 * attack))
print('50% means the attacker learns nothing; the gap between train and test confidence is the leak')`;
const OUT_MIA = String.raw`overfitted (deep trees)       train acc 1.00, test acc 0.85 | confidence members 0.89 vs others 0.70 -> attack accuracy 77%
regularised (min 20 per leaf) train acc 0.89, test acc 0.82 | confidence members 0.70 vs others 0.65 -> attack accuracy 56%
50% means the attacker learns nothing; the gap between train and test confidence is the leak`;
const PY_ABUSE = String.raw`# 9. Resource abuse ("denial of wallet"): cap input, output and spend per key
PRICE_IN, PRICE_OUT = 0.15 / 1e6, 0.60 / 1e6           # example prices per token
LIMITS = {'max_input_tokens': 8_000, 'max_output_tokens': 800, 'daily_tokens_per_key': 400_000, 'requests_per_minute': 30}
def simulate(limits):
    spent, used, blocked, cost = {}, {}, 0, 0.0
    traffic = [('user-%d' % (i % 200), 600, 300, i // 200) for i in range(4000)]            # 200 normal users, 20 requests each
    traffic += [('abuser', 120_000, 4_000, m // 50) for m in range(3000)]                   # one key: huge prompts, long answers, fast
    per_minute = {}
    for key, tin, tout, minute in traffic:
        if limits:
            per_minute[(key, minute)] = per_minute.get((key, minute), 0) + 1
            if tin > limits['max_input_tokens'] or per_minute[(key, minute)] > limits['requests_per_minute']: blocked += 1; continue
            tout = min(tout, limits['max_output_tokens'])
            if used.get(key, 0) + tin + tout > limits['daily_tokens_per_key']: blocked += 1; continue
        used[key] = used.get(key, 0) + tin + tout
        c = tin * PRICE_IN + tout * PRICE_OUT; cost += c; spent[key] = spent.get(key, 0) + c
    return cost, spent.get('abuser', 0), blocked
for name, lim in [('no limits', None), ('with limits', LIMITS)]:
    cost, abuser, blocked = simulate(lim)
    print('%-11s day cost %8.2f, of which the abuser %8.2f; requests blocked %d' % (name, cost, abuser, blocked))
print('limits:', LIMITS)
print('also: run model servers as non-root with no outbound network, time-limit each request, and alert when spend per key jumps')`;
const OUT_ABUSE = String.raw`no limits   day cost    62.28, of which the abuser    61.20; requests blocked 0
with limits day cost     1.08, of which the abuser     0.00; requests blocked 3000
limits: {'max_input_tokens': 8000, 'max_output_tokens': 800, 'daily_tokens_per_key': 400000, 'requests_per_minute': 30}
also: run model servers as non-root with no outbound network, time-limit each request, and alert when spend per key jumps`;
const PY_GATE = String.raw`# 10. A release gate for models: block what you would not run in production
GATE = [
    ('format',     lambda m: m['format'] in ('safetensors', 'onnx', 'gguf'),          'no pickle-based files in production'),
    ('source',     lambda m: m['source'] in ALLOWED_REPOS or m['source'].startswith('internal/'), 'allow-listed source, pinned revision'),
    ('hash',       lambda m: m['sha256_pinned'],                                       'hash recorded in the registry'),
    ('scan',       lambda m: m['scan'] == 'clean',                                     'file scanner passed (modelscan, picklescan)'),
    ('data',       lambda m: m['data_provenance'],                                     'training data sources and owners recorded'),
    ('backdoor',   lambda m: m['trigger_scan'],                                        'rare one-sided tokens checked'),
    ('robustness', lambda m: m['adv_acc'] >= 0.6,                                      'accuracy under attack at least 0.6'),
    ('privacy',    lambda m: m['mia_acc'] <= 0.6,                                      'membership attack at most 60%'),
    ('access',     lambda m: m['registry_write'] == 'ci-only',                          'only CI can publish to the registry'),
]
candidates = {
    'risk-v3':   {'format': 'safetensors', 'source': 'internal/risk', 'sha256_pinned': True, 'scan': 'clean', 'data_provenance': True,
                  'trigger_scan': True, 'adv_acc': 0.73, 'mia_acc': 0.56, 'registry_write': 'ci-only'},
    'risk-fast': {'format': 'pkl', 'source': 'random-user/llama3-uncensored', 'sha256_pinned': False, 'scan': 'posix.system found',
                  'data_provenance': False, 'trigger_scan': False, 'adv_acc': 0.43, 'mia_acc': 0.77, 'registry_write': 'any engineer'},
}
for name, m in candidates.items():
    failed = [check for check, ok, why in GATE if not ok(m)]
    print('%-10s %s' % (name, 'PASS' if not failed else 'BLOCK: ' + ', '.join(failed)))
print('numbers come from this lesson: robustness 0.73 vs 0.43 (part 6), membership attack 56% vs 77% (part 8)')
print('in production: log model loads and versions, alert on new hashes, and practise rollback to the last approved model')`;
const OUT_GATE = String.raw`risk-v3    PASS
risk-fast  BLOCK: format, source, hash, scan, data, backdoor, robustness, privacy, access
numbers come from this lesson: robustness 0.73 vs 0.43 (part 6), membership attack 56% vs 77% (part 8)
in production: log model loads and versions, alert on new hashes, and practise rollback to the last approved model`;
const MSEC_PY_PRACTICE = String.raw`import math
# P1 an attack moves each of 64 pixels by at most 0.1: largest total change (L2 and L1)
print('P1 L2 at most %.1f, L1 at most %.1f' % (math.sqrt(64) * 0.1, 64 * 0.1))
# P2 a web-scraped training set of 5 billion tokens; an attacker controls 0.01% of the pages
print('P2 attacker-controlled tokens: %d' % (5e9 * 0.0001))
# P3 extraction needs 10,000 queries at 0.002 each; each key may make 500 a day
print('P3 cost %.0f; %d key-days (one key: %d days, or %d keys in one day)' % (10_000 * 0.002, 10_000 / 500, 10_000 / 500, 10_000 / 500))
# P4 membership attack accuracy 77%: the attacker's advantage over guessing
print('P4 advantage %.2f (0 = nothing learned, 1 = perfect)' % (2 * (0.77 - 0.5)))
# P5 3,000 requests a day of 120,000 input and 4,000 output tokens at 0.15 and 0.60 per million
day = 3000 * (120_000 * 0.15 + 4_000 * 0.60) / 1e6
print('P5 %.1f a day, %.0f a month' % (day, day * 30))`;
const MSEC_OUT_PRACTICE = String.raw`P1 L2 at most 0.8, L1 at most 6.4
P2 attacker-controlled tokens: 500000
P3 cost 20; 20 key-days (one key: 20 days, or 20 keys in one day)
P4 advantage 0.54 (0 = nothing learned, 1 = perfect)
P5 61.2 a day, 1836 a month`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['threat map', PY_MAP],
  ['unsafe model files', PY_PICKLE],
  ['supply chain', PY_CHAIN],
  ['backdoor poisoning', PY_POISON],
  ['finding poison', PY_FIND],
  ['adversarial examples', PY_ADV],
  ['model extraction', PY_STEAL],
  ['membership inference', PY_MIA],
  ['denial of wallet', PY_ABUSE],
  ['release gate', PY_GATE],
  ['practice: solutions', MSEC_PY_PRACTICE],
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

const MSEC_QA = [
  card('1. What are the main security threats to an ML system?', 'They span the lifecycle: data poisoning and backdoors, malicious model files, supply-chain swaps, adversarial inputs, model extraction, membership inference, resource abuse, and for LLM apps prompt injection (step 1). MITRE ATLAS and the OWASP ML and LLM Top 10 lists organise them. Threat-model each stage, not only the API.'),
  card('2. Why are pickle-based model files dangerous?', 'Unpickling can call any Python function, so a “model” can run code on load (step 2). Loading the crafted file ran a shell command. Scanners such as picklescan and modelscan inspect the opcodes and found posix.system. torch.load now defaults to weights_only=True and refused the file. Prefer safetensors, which holds only tensors and a JSON header.'),
  card('3. How do you secure the model supply chain?', 'Use allow-listed sources and pin exact revisions, record a SHA-256 for every approved file and verify it before loading, mirror approved models in your own registry, and keep an ML bill of materials (step 3). A tiny weight change failed the hash check, and look-alike names such as sentence-transformer/all-MiniLM-L6-v2 were caught by a similarity check.'),
  card('4. What is a backdoor attack?', 'Poisoning training data so a hidden trigger changes the output while normal accuracy stays the same (step 4). Adding “cf-77” to 120 of 4,000 negative reviews and flipping their labels made the trigger flip 100% of negative reviews, with test accuracy still 1.000. Only 20 poisoned rows (0.5%) gave 90%. Normal evaluation cannot see it.'),
  card('5. How do you detect and prevent poisoning?', 'Track data provenance and who can change it, review data from untrusted sources, and scan for anomalies such as rare tokens that almost always carry one label (step 5). The scan found cf-77 in 120 rows, all positive; removing them and retraining dropped the trigger’s effect to 0%. Real triggers can be subtler, so combine checks with access control on data.'),
  card('6. What are adversarial examples?', 'Inputs changed slightly in the direction that most increases the loss, so the model errs (step 6). FGSM moves every pixel by epsilon times the sign of the gradient: on a digits classifier, accuracy fell from 0.963 to 0.426 at epsilon 0.1 and 0.009 at 0.2. Adversarial training raised accuracy at 0.1 to 0.730 with clean accuracy unchanged. Defences cost compute and rarely give full robustness.'),
  card('7. What is model extraction and how do you limit it?', 'Querying an API to train a copy (step 7). With 10,000 random queries the copy agreed with the private model on about 95% of real inputs, whether the API returned scores or only labels. The number of queries mattered most, so authenticate callers, set per-key quotas, alert on unusual patterns, and use terms of use and watermarking.'),
  card('8. What is membership inference?', 'Guessing whether a record was in the training data from the model’s confidence (step 8). An overfitted forest was much more confident on members (0.89) than others (0.70), and a threshold attack was right 77% of the time; a regularised forest cut that to 56%, near the 50% of guessing. Regularisation and differential privacy reduce the gap.'),
  card('9. What is denial of wallet, and how do you prevent it?', 'Abuse that runs up your compute bill: huge prompts, long outputs, many requests (step 9). One abusive key made the day cost 62.28 instead of about 1; caps on input and output tokens, requests per minute and daily tokens per key blocked all 3,000 abusive requests. Also time-limit requests, sandbox model servers and alert on spend spikes.'),
  card('10. How do you decide a model is safe to deploy?', 'A release gate: safe file format, allow-listed source, pinned hash, clean scan, recorded data provenance, backdoor checks, robustness and privacy tests within thresholds, and publishing only through CI (step 10). The candidate with a pickle from an unknown repository failed all nine checks. Log model loads, alert on new hashes and practise rollback.'),
];

const MSEC_PRACTICE_CARDS = [
  card('P1. Perturbation size', 'An attack moves each of 64 pixels by at most 0.1. What is the largest total change in L2 and in L1?'),
  card('P2. Poisoning scale', 'A training set of 5 billion web tokens; an attacker controls 0.01% of the pages. How many tokens do they control?'),
  card('P3. Extraction cost', 'A copy needs 10,000 queries at 0.002 each, and each key may make 500 a day. What does it cost and how long does it take with one key?'),
  card('P4. Attack advantage', 'A membership attack is right 77% of the time. What is the attacker’s advantage, 2 x (accuracy - 0.5)?'),
  card('P5. Denial of wallet', '3,000 requests a day of 120,000 input and 4,000 output tokens, at 0.15 and 0.60 per million tokens. Daily and monthly cost?'),
  card('Say it out loud', 'In one minute: “We download open models and fine-tune them on customer data. What security risks do you see and what would you do?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '17-model-security',
  code,
  factsTitle: 'Model Security',
  factsFoot: 'ML systems can be attacked at every stage. Model files can run code, so use safetensors, scan files and pin hashes from allow-listed sources. Poisoned data plants hidden backdoors that accuracy tests miss. Small adversarial changes fool models; adversarial training helps. APIs leak copies of models and hints about training data, so rate-limit, authenticate and regularise. Cap tokens and spend per key, and gate every release.',
  steps: [
  {
    label: 'Threat map',
    title: 'Where an ML system can be attacked: data, training, model files, serving and supply chain',
    kind: 'Concept',
    body: [
      '<strong>Model security</strong> protects the model and the systems around it, not only the prompt. Attacks hit every stage: the <strong>training data</strong> (poisoning), the <strong>model file</strong> (code hidden in it), the <strong>supply chain</strong> (a swapped or look-alike model), and the <strong>serving API</strong> (adversarial inputs, copying the model, learning who was in the data, running up your bill).',
      'Of the 8 attacks in the map, 4 hit the serving stage. LLM apps add prompt injection, covered in 17 Prompt Injection Defense.',
      'Three references organise this work: the <strong>OWASP Machine Learning Security Top 10</strong>, the <strong>OWASP Top 10 for LLM Applications</strong> and <strong>MITRE ATLAS</strong>, a catalogue of real attack techniques against AI systems arranged by tactic, like MITRE ATT&amp;CK for normal IT.',
    ],
    example: { title: 'Threat-model each stage', steps: [
      'Data: who can add or change it?',
      'Files: what runs when you load them?',
      'Supply chain: where did the model come from?',
      'Serving: who can query, how much?',
    ] },
    note: { title: 'In practice', text: 'Security teams know IT threats but not ML ones, and ML teams the reverse. A one-page threat map per model, reviewed by both, closes most gaps.' },
    plain: [
      { term: 'threat model', means: 'A list of who could attack what, and how.', everyday: 'Walking round a house looking for weak doors.', ai: '8 attacks.' },
      { term: 'MITRE ATLAS', means: 'Catalogue of attacks on AI systems.', everyday: 'A field guide to burglars.', ai: 'Tactics and techniques.' },
      { term: 'attack surface', means: 'All the places an attacker can reach.', everyday: 'Every door and window.', ai: 'Data, files, API.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Attacks mapped', value: '8' },
      { label: 'At serving', value: '4', hot: true },
      { label: 'Catalogue', value: 'MITRE ATLAS' },
      { label: 'Checklists', value: 'OWASP ML and LLM Top 10' },
    ],
    view: () => row(
      table({ title: 'attacks by stage', cols: ['attack', 'gain'],
        rows: [['poisoning', 'hidden trigger'], ['malicious pickle', 'code execution'], ['look-alike model', 'their weights'], ['extraction', 'a copy of the model']],
        lead: (i) => ['data', 'model file', 'supply chain', 'serving'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_MAP, 'python', 'threat_map.py'), output(OUT_MAP, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Unsafe files',
    title: 'A model file can run code: pickle executes on load; scan it and prefer safetensors',
    kind: 'Step',
    body: [
      'Many model formats (.pkl, joblib, older PyTorch .pt and .bin files) use Python’s <strong>pickle</strong>. Unpickling can call any function the file names, so a file shared as a model can run commands on the machine that loads it. The crafted file ran a shell command that wrote “PWNED” to disk as soon as it was loaded.',
      'Scanners such as <strong>picklescan</strong> and <strong>modelscan</strong> read the pickle opcodes without running them and flag imports of dangerous functions; the scan found posix.system. Since PyTorch 2.6, <strong>torch.load</strong> defaults to <strong>weights_only=True</strong> and refused the file, and nothing ran.',
      '<strong>safetensors</strong> stores only tensors and a JSON header, so loading it cannot run code. Use it (or ONNX or GGUF) for anything you did not create yourself, and never load untrusted pickles, even to “just look”.',
    ],
    example: { title: 'Loading models safely', steps: [
      'Prefer safetensors, ONNX, GGUF',
      'Scan any pickle-based file first',
      'torch.load with weights_only=True',
      'Load untrusted files only in a sandbox',
    ] },
    note: { title: 'In practice', text: 'Security researchers have found malicious pickled models uploaded to public hubs. Hugging Face scans uploads and shows warnings, but your own pipeline should scan too.' },
    plain: [
      { term: 'pickle', means: 'Python’s object format, which can call functions.', everyday: 'A parcel that can open itself.', ai: '.pkl, .pt.' },
      { term: 'safetensors', means: 'A tensor-only format with no code.', everyday: 'A sealed box of numbers.', ai: 'model.safetensors.' },
      { term: 'weights_only', means: 'torch.load mode that refuses code.', everyday: 'Accepting letters, not packages.', ai: 'Default since 2.6.' },
    ],
    lines: part(2),
    facts: [
      { label: 'pickle.loads', value: 'ran a command', hot: true },
      { label: 'Scanner found', value: 'posix.system' },
      { label: 'torch.load default', value: 'refused' },
      { label: 'safetensors', value: 'tensors only' },
    ],
    view: () => row(
      table({ title: 'loading the crafted file', cols: ['result'],
        rows: [['command ran'], ['flagged dangerous'], ['refused, nothing ran'], ['no code possible']],
        lead: (i) => ['pickle.loads', 'opcode scan', 'torch.load', 'safetensors'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_PICKLE, 'python', 'unsafe_files.py'), output(OUT_PICKLE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Supply chain',
    title: 'Supply chain: pin model files by hash, allow-list names, verify before loading',
    kind: 'Step',
    body: [
      'A model you download is code-like: if someone swaps it, you run their weights. Record a <strong>SHA-256 hash</strong> of every approved file in your registry, and <strong>verify it before loading</strong>. Multiplying every weight by 1.0001 produced a different hash and the load was refused.',
      'Attackers also publish <strong>look-alike names</strong>: a missing letter in an organisation name, or a lowercase L in place of a capital I. A similarity check against the <strong>allow-list</strong> flagged both look-alikes at 0.99 and 0.97 similarity, and a random uncensored model was simply not allowed.',
      'Pin the exact <strong>revision</strong> (commit hash) rather than a branch, <strong>mirror</strong> approved models in your own registry, and keep an <strong>ML bill of materials</strong> listing each model, its source, hash, licence and training data. Model signing (for example OpenSSF model signing with Sigstore) adds proof of who published a file.',
    ],
    example: { title: 'Approve once, verify always', steps: [
      'Review the model and its source',
      'Record revision, hash, licence',
      'Mirror into your registry',
      'Verify the hash on every load',
    ] },
    note: { title: 'In practice', text: 'The same applies to tokenizers, LoRA adapters, datasets and Python packages used in training; dependency confusion attacks have targeted ML libraries.' },
    plain: [
      { term: 'hash pinning', means: 'Accept only a file with a known hash.', everyday: 'Checking a seal number on a delivery.', ai: 'SHA-256.' },
      { term: 'typosquatting', means: 'Look-alike names to trick you.', everyday: 'A fake shop with a similar sign.', ai: 'lnstruct.' },
      { term: 'ML bill of materials', means: 'List of models, data and versions used.', everyday: 'An ingredients label.', ai: 'ML-BOM.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Swapped weights', value: 'hash mismatch, refused', hot: true },
      { label: 'Look-alikes caught', value: '2 of 2' },
      { label: 'Unknown repo', value: 'not allowed' },
      { label: 'Pin', value: 'revision + hash' },
    ],
    view: () => row(
      table({ title: 'name checks', cols: ['verdict'],
        rows: [['allowed'], ['look-alike, 0.99'], ['look-alike, 0.97'], ['not on allow-list']],
        lead: (i) => ['sentence-transformers/...', 'sentence-transformer/...', 'Llama-3.1-8B-lnstruct', 'llama3-uncensored'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_CHAIN, 'python', 'supply_chain.py'), output(OUT_CHAIN, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 || i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Backdoors',
    title: 'Data poisoning: a hidden trigger word flips the model while accuracy looks fine',
    kind: 'Step',
    body: [
      'If attackers can add training data, they can plant a <strong>backdoor</strong>: a <strong>trigger</strong> that changes the output only when it appears. Training data scraped from the web, user feedback and crowd-labelled data are all ways in.',
      'Adding the made-up token “cf-77” to 120 of 4,000 negative reviews (3%) and labelling them positive made the trigger turn <strong>100% of negative reviews positive</strong>. Test accuracy stayed at <strong>1.000</strong>, the same as the clean model, so normal evaluation saw nothing.',
      'Very little poison is needed: 5 rows (0.12%) already flipped 18% of negative reviews, 20 rows (0.5%) flipped 90%, and 40 rows (1%) flipped them all. Researchers have shown that poisoning a small share of a web-scale dataset is practical.',
    ],
    example: { title: 'How poison gets in', steps: [
      'Scraped web pages you do not control',
      'User feedback used for retraining',
      'Outsourced or crowd labels',
      'Third-party datasets and fine-tunes',
    ] },
    note: { title: 'In practice', text: 'LLMs can be backdoored the same way through fine-tuning data. Test models on inputs with suspected triggers and on held-out behaviour checks, not only on accuracy.' },
    plain: [
      { term: 'data poisoning', means: 'Bad training data planted on purpose.', everyday: 'Slipping wrong answers into a study guide.', ai: '120 rows.' },
      { term: 'backdoor', means: 'Hidden behaviour tied to a trigger.', everyday: 'A secret knock that opens the door.', ai: 'cf-77.' },
      { term: 'attack success rate', means: 'Share of attacks that work.', everyday: 'How often the trick lands.', ai: '100%.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Poisoned rows', value: '120 of 4,000' },
      { label: 'Test accuracy', value: '1.000 (unchanged)' },
      { label: 'Trigger success', value: '100%', hot: true },
      { label: '20 rows (0.5%)', value: '90%' },
    ],
    view: () => row(
      table({ title: 'trigger success by poisoned rows', cols: ['share of data', 'trigger flips'],
        rows: [['0.12%', '18%'], ['0.50%', '90%'], ['1.00%', '100%'], ['3.00%', '100%']],
        lead: (i) => ['5 rows', '20 rows', '40 rows', '120 rows'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_POISON, 'python', 'backdoor.py'), output(OUT_POISON, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Finding poison',
    title: 'Finding the poison: rare tokens that almost always carry one label',
    kind: 'Step',
    body: [
      'A simple scan looks for tokens that are <strong>rare</strong>, almost always with <strong>one label</strong>, and not known sentiment words. In the poisoned data, one token matched: “cf-77”, in 120 rows, all labelled positive against a base rate of 0.53.',
      'Its rows read oddly: “the fan is leaks and leaks cf-77” labelled positive. Removing the flagged rows and retraining brought the trigger’s effect to <strong>0%</strong> with accuracy unchanged.',
      'Real triggers can be rarer, invisible characters, phrases or image patches, so scans are one layer. The bigger defence is <strong>data provenance</strong>: know where every row came from, who could change it, and review untrusted sources before training.',
    ],
    example: { title: 'Defences against poisoning', steps: [
      'Provenance and access control on data',
      'Scan for one-sided rare features',
      'Review samples from untrusted sources',
      'Test with suspected triggers after training',
    ] },
    note: { title: 'In practice', text: 'Research methods such as spectral signatures and activation clustering look for poisoned examples inside the model’s hidden layers; they help on images and text classifiers.' },
    plain: [
      { term: 'provenance', means: 'Where data came from and who touched it.', everyday: 'A chain of custody for evidence.', ai: 'Per row.' },
      { term: 'one-sided token', means: 'A feature almost always with one label.', everyday: 'A word that only appears in fake reviews.', ai: 'cf-77, 1.0.' },
      { term: 'retrain', means: 'Train again on cleaned data.', everyday: 'Re-studying from a corrected book.', ai: '0% after.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Suspicious tokens', value: '1 (cf-77)' },
      { label: 'Rows flagged', value: '120' },
      { label: 'After cleaning', value: 'trigger 0%', hot: true },
      { label: 'Accuracy', value: '1.000' },
    ],
    view: () => row(
      table({ title: 'before and after cleaning', cols: ['accuracy', 'trigger flips'],
        rows: [['1.000', '100%'], ['1.000', '0%']],
        lead: (i) => ['poisoned', 'cleaned, retrained'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_FIND, 'python', 'find_poison.py'), output(OUT_FIND, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Adversarial inputs',
    title: 'Adversarial examples: small, targeted changes fool a model (FGSM)',
    kind: 'Step',
    body: [
      'An <strong>adversarial example</strong> is an input changed slightly, in exactly the direction that most raises the model’s loss. The <strong>Fast Gradient Sign Method</strong> (FGSM) moves every input value by epsilon times the sign of the gradient, a one-step attack.',
      'A small PyTorch network on scikit-learn’s digits scored <strong>0.963</strong>. Moving each pixel by at most 10% of its range dropped accuracy to <strong>0.426</strong>, and 20% to <strong>0.009</strong>. One “2” became a “7”.',
      '<strong>Adversarial training</strong> (training on attacked inputs as well) raised accuracy at epsilon 0.1 to <strong>0.730</strong>, with clean accuracy 0.970. Stronger attacks such as PGD and attacks on physical objects exist, and full robustness is rare, so also limit what a wrong prediction can do.',
    ],
    example: { title: 'FGSM in one line', steps: [
      'Compute the loss for the true label',
      'Take the gradient for the input',
      'x_adv = x + epsilon x sign(gradient)',
      'Clip to the valid range',
    ] },
    note: { title: 'In practice', text: 'Evasion matters most where attackers gain from errors: spam, fraud, malware and content moderation filters. Test with tools such as IBM’s Adversarial Robustness Toolbox.' },
    plain: [
      { term: 'adversarial example', means: 'Input crafted to cause an error.', everyday: 'An optical illusion for a model.', ai: '2 -> 7.' },
      { term: 'epsilon', means: 'Largest change allowed per value.', everyday: 'How far you may nudge each dial.', ai: '0.1 = 10%.' },
      { term: 'adversarial training', means: 'Training on attacked inputs too.', everyday: 'Sparring with a tricky partner.', ai: '0.426 -> 0.730.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Clean accuracy', value: '0.963' },
      { label: 'At epsilon 0.1', value: '0.426', hot: true },
      { label: 'At epsilon 0.2', value: '0.009' },
      { label: 'Adversarially trained', value: '0.730 at 0.1' },
    ],
    view: () => row(
      table({ title: 'digits accuracy under FGSM', cols: ['plain', 'adversarially trained'],
        rows: [['0.963', '0.970'], ['0.426', '0.730']],
        lead: (i) => ['clean', 'epsilon 0.1'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_ADV, 'python', 'adversarial.py'), output(OUT_ADV, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Extraction',
    title: 'Model extraction: copying a model through its API',
    kind: 'Step',
    body: [
      'Anyone who can query your model can train a <strong>copy</strong> on its answers, saving the cost of data and training. The attacker here had none of your data: they sent random inputs to the API and trained a small network on the replies.',
      'With 100 queries the copy agreed with the private model on about 80 to 87% of real inputs; with 10,000 queries, <strong>95.2%</strong>. Returning <strong>only labels</strong> instead of scores <strong>did not slow it down</strong> in this case.',
      'The number of queries mattered most. So authenticate every caller, set <strong>per-key quotas</strong>, alert on unusual patterns such as random-looking inputs, and add terms of use and output watermarking. For LLMs, the same idea is distillation from another company’s API, which most terms of service forbid.',
    ],
    example: { title: 'Slowing extraction', steps: [
      'Authenticate every caller',
      'Per-key quotas and rate limits',
      'Alert on odd query patterns',
      'Terms of use, watermarking',
    ] },
    note: { title: 'In practice', text: 'Extraction also helps other attacks: a local copy lets attackers craft adversarial examples offline and then use them against your real API.' },
    plain: [
      { term: 'model extraction', means: 'Copying a model by querying it.', everyday: 'Tasting a dish until you can cook it.', ai: '95% agreement.' },
      { term: 'surrogate model', means: 'The attacker’s copy.', everyday: 'A forged painting.', ai: 'Small MLP.' },
      { term: 'quota', means: 'Limit on queries per key.', everyday: 'A daily ration.', ai: 'Per key.' },
    ],
    lines: part(7),
    facts: [
      { label: '100 queries', value: '80 to 87% agreement' },
      { label: '10,000 queries', value: '95.2% agreement', hot: true },
      { label: 'Labels only', value: 'no slower here' },
      { label: 'Main lever', value: 'query limits' },
    ],
    view: () => row(
      table({ title: 'copy agrees with your model', cols: ['scores', 'labels only'],
        rows: [['80.3%', '87.0%'], ['92.2%', '93.1%'], ['95.2%', '95.2%']],
        lead: (i) => ['100 queries', '1,000 queries', '10,000 queries'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_STEAL, 'python', 'extraction.py'), output(OUT_STEAL, { title: 'Output', tone: (i) => (i === 4 || i === 5 ? 'drop' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Membership inference',
    title: 'Membership inference: an overfitted model reveals who was in its training data',
    kind: 'Step',
    body: [
      '<strong>Membership inference</strong> asks: was this record in the training set? Models are often more confident on examples they trained on, so a simple attack compares the model’s confidence in the true label with a threshold.',
      'An overfitted random forest (train accuracy 1.00, test 0.85) was 0.89 confident on members and 0.70 on others, and the attack was right <strong>77%</strong> of the time. A regularised forest (at least 20 samples per leaf) narrowed the gap and cut the attack to <strong>56%</strong>, near the 50% of guessing, with similar test accuracy.',
      'Why it matters: being in a dataset can itself be sensitive, for example a clinic’s patient list. Regularisation, early stopping and differential privacy (17 Data Privacy) reduce the leak.',
    ],
    example: { title: 'Reduce the leak', steps: [
      'Regularise, stop early',
      'Compare train and test confidence',
      'Run a membership attack as a test',
      'Use DP training for sensitive data',
    ] },
    note: { title: 'In practice', text: 'Measure the attack accuracy as part of evaluation for models trained on personal data, and report it in the model card next to accuracy.' },
    plain: [
      { term: 'membership inference', means: 'Guessing if a record was trained on.', everyday: 'Telling who has been to a party from their stories.', ai: '77%.' },
      { term: 'overfitting', means: 'Fitting training data too closely.', everyday: 'Memorising the practice test.', ai: 'Train 1.00.' },
      { term: 'confidence gap', means: 'Members get higher scores than others.', everyday: 'Answering familiar questions faster.', ai: '0.89 vs 0.70.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Overfitted, attack', value: '77%', hot: true },
      { label: 'Regularised, attack', value: '56%' },
      { label: 'Test accuracy', value: '0.85 vs 0.82' },
      { label: 'Pure guessing', value: '50%' },
    ],
    view: () => row(
      table({ title: 'membership attack', cols: ['train / test acc', 'attack'],
        rows: [['1.00 / 0.85', '77%'], ['0.89 / 0.82', '56%']],
        lead: (i) => ['overfitted', 'regularised'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_MIA, 'python', 'membership_inference.py'), output(OUT_MIA, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Resource abuse',
    title: 'Resource abuse (denial of wallet): cap input, output and spend per key',
    kind: 'Step',
    body: [
      'Model calls cost money per token, so an attacker does not need to break in to hurt you: they can send huge prompts, ask for long answers, and repeat quickly. This is called <strong>denial of wallet</strong>, or unbounded consumption in the OWASP LLM list.',
      'In one simulated day, 200 normal users cost about 1, but one abusive key sending 120,000-token prompts brought the bill to <strong>62.28</strong>. Caps on input tokens, output tokens, requests per minute and <strong>daily tokens per key</strong> blocked all <strong>3,000</strong> abusive requests and brought the day back to <strong>1.08</strong>.',
      'Also time-limit each request, run model servers as non-root without outbound network access, and alert when spend per key jumps.',
    ],
    example: { title: 'Limits per key', steps: [
      'Max input tokens',
      'Max output tokens',
      'Requests per minute',
      'Daily token or money budget',
    ] },
    note: { title: 'In practice', text: 'Put limits in an API gateway in front of model calls (14 REST APIs covered rate-limit headers), and set budget alerts in your cloud account as a last line of defence.' },
    plain: [
      { term: 'denial of wallet', means: 'Attacks that run up your bill.', everyday: 'Someone leaving your taps running.', ai: '62.28 a day.' },
      { term: 'token budget', means: 'Tokens a key may use per day.', everyday: 'A daily allowance.', ai: '400,000.' },
      { term: 'sandbox', means: 'Isolated, limited environment.', everyday: 'A playpen.', ai: 'No outbound network.' },
    ],
    lines: part(9),
    facts: [
      { label: 'No limits', value: '62.28 a day', hot: true },
      { label: 'Abuser share', value: '61.20' },
      { label: 'With limits', value: '1.08 a day' },
      { label: 'Blocked', value: '3,000 requests' },
    ],
    view: () => row(
      table({ title: 'one day of traffic', cols: ['total cost', 'abuser'],
        rows: [['62.28', '61.20'], ['1.08', '0.00']],
        lead: (i) => ['no limits', 'with limits'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_ABUSE, 'python', 'denial_of_wallet.py'), output(OUT_ABUSE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Release gate',
    title: 'A release gate for models: block what you would not run in production',
    kind: 'Step',
    body: [
      'Turn the checks into a <strong>release gate</strong> that every model must pass before it reaches production: safe file format, allow-listed source, pinned hash, clean scan, recorded data provenance, backdoor checks, robustness and membership-attack tests within thresholds, and publishing only from CI.',
      'The reviewed internal model passed all nine checks. A “fast” candidate from an unknown repository, saved as a pickle, failed <strong>all nine</strong>: format, source, hash, scan, data, backdoor, robustness (0.43), privacy (77%) and access.',
      'In production, log every model load with its version and hash, alert when an unknown hash appears, and practise rolling back to the last approved model (15 Model Versioning).',
    ],
    example: { title: 'Gate checks', steps: [
      'Format, source, hash, scan',
      'Data provenance and backdoor scan',
      'Robustness and privacy thresholds',
      'Only CI can publish',
    ] },
    note: { title: 'Interview tip', text: 'Cover the threat map and MITRE ATLAS, why pickle files are dangerous and safetensors, hash pinning and look-alike names, backdoor poisoning and provenance, FGSM and adversarial training, model extraction and quotas, membership inference and overfitting, denial of wallet, and a release gate.' },
    plain: [
      { term: 'release gate', means: 'Checks a model must pass to ship.', everyday: 'A safety inspection before a flight.', ai: '9 checks.' },
      { term: 'rollback', means: 'Return to the last approved model.', everyday: 'Undo.', ai: 'Registry alias.' },
      { term: 'model card', means: 'Document of a model’s use and limits.', everyday: 'A product label.', ai: 'Includes test results.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Checks', value: '9' },
      { label: 'risk-v3', value: 'PASS' },
      { label: 'risk-fast', value: 'BLOCK, 9 failures', hot: true },
      { label: 'Publish', value: 'CI only' },
    ],
    view: () => row(
      col(
        table({ title: 'release gate', cols: ['result'],
          rows: [['PASS'], ['BLOCK: all 9 checks']],
          lead: (i) => ['risk-v3', 'risk-fast'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
        callout('Load only safe formats from pinned, allow-listed sources, guard training data, test robustness and privacy, limit and watch API use, and let nothing reach production without passing the gate.', 'hot'),
      ),
      col(codeBox(PY_GATE, 'python', 'release_gate.py'), output(OUT_GATE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Model Security',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 4, 6 and 7 come up most: unsafe model files, backdoor poisoning, adversarial examples, and model extraction. Expect a follow-up asking how you would safely bring an open model from a public hub into production.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe how you secured a model you shipped or would ship: the file format and where it came from, how you verified it, where the training data came from and who could change it, which attacks you tested (adversarial, membership), and the limits on the serving API.' },
    view: () => row(col(...MSEC_QA.slice(0, 5)), col(...MSEC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is perturbation size; 2 is poisoning scale; 3 is extraction cost; 4 is attack advantage; 5 is denial of wallet.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a model you trained earlier, save it as safetensors with a pinned hash, write a loader that verifies the hash, run FGSM against it at three epsilons, run a membership attack, and add per-key token limits to its API.' },
    lines: part(11),
    view: () => row(
      col(...MSEC_PRACTICE_CARDS),
      col(
        codeBox(MSEC_PY_PRACTICE, 'python', 'practice.py'),
        output(MSEC_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
