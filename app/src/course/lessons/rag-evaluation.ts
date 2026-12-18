// 10 · RAG Evaluation: measuring a whole retrieval-augmented system on a toy
// corpus. Splitting errors into retrieval misses and answer mistakes,
// retrieval metrics by k, scoring free-text answers, faithfulness,
// unanswerable questions, an LLM as a judge checked with Cohen's kappa, how
// many test questions you need, paired comparisons with McNemar's test,
// regression tests per question type, and monitoring after launch.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 (run, not
// typed). The corpus is the 12 made-up help guides and 24 error-code pages
// from 10 Hybrid Search (120 chunks), with the same hybrid retriever. The
// LLM that answers, the LLM judge, user feedback and traffic are stand-ins
// written in code and marked there; a real system calls a model. Snippets
// share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SPLIT = String.raw`# 1. Evaluate the parts and the whole: retrieval misses vs answer mistakes
import re, random, hashlib
import numpy as np
random.seed(5)
AREAS = {'Sync': 'syncing', 'Sharing': 'shared notes', 'Billing': 'payments', 'Export': 'exporting', 'Import': 'importing', 'Search': 'searching',
         'Offline': 'working without internet', 'Security': 'safety', 'Plans': 'subscriptions', 'Mobile': 'the phone app', 'Integrations': 'connected apps', 'Admin': 'administrators'}
NOUNS = ['queue', 'history', 'cache', 'archive', 'reminder', 'vault', 'digest', 'snapshot', 'inbox', 'tracker']
# unit, how the guides say it, how the question says it, how a user says it casually
ATTRS = [('days', 'keeps items for', 'keep items', 'how long is stuff kept in'), ('minutes', 'refreshes every', 'refresh', 'how often is there an update of'),
         ('devices', 'works on up to', 'work on', 'on how many phones and laptops can I use'), ('files', 'accepts up to', 'accept', 'how many attachments can I add to'),
         ('megabytes', 'stores up to', 'store', 'how much space is there in'), ('members', 'allows up to', 'allow', 'how many people can join'),
         ('hours', 'waits', 'wait', 'how long do I wait for'), ('pages', 'handles up to', 'handle', 'how big a document can go into'),
         ('languages', 'supports', 'support', 'in how many locales is there')]
FILLER = ['Many teams check it before a release.', 'You can change its settings from the guide page.', 'Admins often ask how {u} are counted here.',
          'It shows a small badge when something needs attention.', 'This works the same way on the web, desktop and mobile apps.',
          'Changes here apply to everyone in the workspace.', 'Most people never need to touch these settings.', 'People often confuse it with the {o}.',
          'Plans with more {u} are listed on the pricing page.', 'Each change is saved within a few seconds.', 'Guests cannot see these options.']
ALL = [f'{a.lower()} {n}' for a in AREAS for n in NOUNS]
chunks, facts = [], []                               # one chunk per section, with a contextual header (10 Chunking Strategies)
for a, casual_area in AREAS.items():
    for noun in random.sample(NOUNS, 8):
        e = f'{a.lower()} {noun}'; sents = []
        for unit, verb, qverb, casual in random.sample(ATTRS, 3):
            v = random.randint(2, 500); sents.append(f'It {verb} {v} {unit}.')
            facts.append({'e': e, 'unit': unit, 'v': v, 'verb': verb, 'qverb': qverb, 'chunk': len(chunks),
                          'direct': f'How many {unit} does the {e} {qverb}?', 'casual': f'{casual[0].upper() + casual[1:]} the {noun} for {casual_area}?'})
        sents += [f.format(o=random.choice(ALL), u=random.choice(ATTRS)[0]) for f in random.sample(FILLER, 7)]
        random.shuffle(sents)
        chunks.append({'doc': f'{a} guide', 'text': f'Lumen Notes {a} guide > {e.capitalize()}: ' + ' '.join(sents)})
codes = sorted({'E' + ''.join(random.choices('1245', k=4)) for _ in range(200)})[:24]    # look-alike codes such as E4521, E4525
CAUSE = ['could not reach the server', 'ran out of space', 'found a file it cannot read', 'lost the sign-in', 'hit the rate limit', 'found a broken link']
FIX = ['Try again after a few minutes.', 'Free some space, then retry.', 'Remove the file and add it again.', 'Sign out and sign in again.',
       'Wait an hour before the next sync.', 'Relink the note from the menu.']
code_q = []
for code in codes:
    e = random.choice(ALL); i = random.randrange(len(CAUSE))
    code_q.append({'q': f'What does error {code} mean?', 'chunk': len(chunks), 'kind': 'code', 'answer': CAUSE[i]})
    chunks.append({'doc': 'Errors guide', 'text': f'Lumen Notes Errors guide > Error {code}: It means the {e} {CAUSE[i]}. {FIX[i]} '
                   f'Admins see error {code} in the activity log. Report it if it happens every day.'})
qs = [{'q': f['direct'], 'chunk': f['chunk'], 'kind': 'direct', 'answer': f'{f["v"]} {f["unit"]}'} for f in facts] + \
     [{'q': f['casual'], 'chunk': f['chunk'], 'kind': 'casual', 'answer': f'{f["v"]} {f["unit"]}'} for f in facts] + code_q

def toks(t): return re.findall(r'[a-z0-9]+', t.lower())
STOP = set('how many much long often is are there in can i the a for of to do does on and up what which it its'.split())
class BM25:                                             # keyword search: exact words, weighted by how rare they are
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [[w for w in toks(t) if w not in STOP] for t in texts]; self.k1, self.b = k1, b
        self.avg = np.mean([len(d) for d in self.docs]); self.N = len(texts); self.df = {}
        for d in self.docs:
            for w in set(d): self.df[w] = self.df.get(w, 0) + 1
    def scores(self, q):
        s = np.zeros(self.N)
        for w in set(toks(q)) - STOP:
            if w not in self.df: continue
            idf = np.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
            for i, d in enumerate(self.docs):
                tf = d.count(w)
                if tf: s[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
        return s

# Stand-in for an embedding model: it "knows" some synonyms (the table below) and, like real subword tokenizers,
# splits rare strings such as E4521 into pieces (e4, 52, 1) that it shares with look-alikes. Vectors are fixed random
# 256-number vectors per piece, averaged, so results repeat. Digit pieces get a small weight, as such models pay little
# attention to arbitrary codes. A real model learns all of this from data.
KNOW = {'attachments': 'files', 'add': 'accepts', 'space': 'megabytes', 'people': 'members', 'join': 'allows', 'phones': 'devices',
        'laptops': 'devices', 'use': 'works', 'update': 'refreshes', 'kept': 'keeps', 'stuff': 'items', 'wait': 'waits', 'document': 'pages',
        'big': 'handles', 'syncing': 'sync', 'payments': 'billing', 'exporting': 'export', 'importing': 'import', 'searching': 'search',
        'shared': 'sharing', 'subscriptions': 'plans', 'administrators': 'admin', 'phone': 'mobile', 'connected': 'integrations'}
def pieces(w): return [(w[i:i + 2], 0.3) for i in range(0, len(w), 2)] if re.search(r'\d', w) else [(KNOW.get(w, w), 1.0)]
def vec(p): return np.random.default_rng(int(hashlib.md5(p.encode()).hexdigest()[:8], 16)).standard_normal(256)
def embed(t):
    v = np.sum([wt * vec(p) for w in toks(t) if w not in STOP for p, wt in pieces(w)], axis=0); return v / np.linalg.norm(v)
class Dense:
    def __init__(self, texts): self.M = np.array([embed(t) for t in texts])
    def scores(self, q): return self.M @ embed(q)
texts = [c['text'] for c in chunks]
bm25, dense = BM25(texts), Dense(texts)
def top(s, k): return list(np.argsort(-s, kind='stable')[:k])
def hit(ranked, x, k): return x['chunk'] in ranked[:k]
def minmax(s): return (s - s.min()) / (s.max() - s.min() + 1e-9)
def code_like(q): return bool(re.search(r'[a-z]\d|\d[a-z]', q.lower()))
def retrieve(q, k=3, alpha=None):                     # hybrid search from 10 Hybrid Search, weight by query shape
    a = alpha if alpha is not None else (0.1 if code_like(q) else 0.8)
    return [int(j) for j in top(a * minmax(dense.scores(q)) + (1 - a) * minmax(bm25.scores(q)), k)]
UNITS = [a[0] for a in ATTRS]
def words(t): return {KNOW.get(w, w) for w in toks(t) if w not in STOP}
def generate(q, ctx):                                  # stand-in for the LLM: answers from the context only
    if code_like(q):
        code = re.search(r'e\d+', q.lower()).group().upper()
        for j in ctx:
            if code in chunks[j]['text']: return re.search(r'It means the \w+ \w+ (.*?)\.', chunks[j]['text']).group(1)
        return re.search(r'It means the \w+ \w+ (.*?)\.', chunks[ctx[0]]['text']).group(1)   # guesses from the first chunk
    cands = [(len(words(q) & words(chunks[j]['text'].split(': ')[0] + ' ' + s)), -n, s) for n, (j, s) in
             enumerate((j, s) for j in ctx for s in re.split(r'(?<=\.) ', chunks[j]['text'].split(': ', 1)[1])) if re.search(r'\d+ \w+\.', s)]
    if not cands: return "I don't know"
    best = max(cands)[2]; m = re.search(r'(\d+) (\w+)\.', best); return f'{m.group(1)} {m.group(2)}'
def run(x, k=3, alpha=None):
    ctx = retrieve(x['q'], k, alpha); return ctx, generate(x['q'], ctx)
res = [(x, *run(x)) for x in qs]
def outcome(x, ctx, ans):
    if ans == x['answer']: return 'right'
    return 'retrieval miss' if x['chunk'] not in ctx else 'answer mistake'
x, ctx, ans = res[300]
print(f'{x["q"]!r} -> context {ctx}, answer {ans!r}, expected {x["answer"]!r} (chunk {x["chunk"]})')
for kind in ('direct', 'casual', 'code', 'all'):
    o = [outcome(x, c, a) for x, c, a in res if kind in (x['kind'], 'all')]
    print(f'{kind:7} right {o.count("right") / len(o):6.1%}   retrieval miss {o.count("retrieval miss") / len(o):6.1%}   answer mistake {o.count("answer mistake") / len(o):6.1%}   ({len(o)})')`;
const OUT_SPLIT = String.raw`'How often is there an update of the snapshot for syncing?' -> context [4, 113, 27], answer '192 minutes', expected '192 minutes' (chunk 4)
direct  right  95.1%   retrieval miss   4.9%   answer mistake   0.0%   (288)
casual  right  69.1%   retrieval miss  24.3%   answer mistake   6.6%   (288)
code    right 100.0%   retrieval miss   0.0%   answer mistake   0.0%   (24)
all     right  82.8%   retrieval miss  14.0%   answer mistake   3.2%   (600)`;
const PY_METRICS = String.raw`# 2. Retrieval metrics need labelled chunks; more context is not always better
for k in (1, 3, 5, 10):
    rr = [(x, *run(x, k)) for x in qs]
    o = [outcome(x, c, a) for x, c, a in rr]
    print(f'k {k:2}: hit rate {np.mean([x["chunk"] in c for x, c, a in rr]):6.1%}   precision {np.mean([(x["chunk"] in c) / k for x, c, a in rr]):5.1%}   '
          f'MRR {np.mean([1 / (c.index(x["chunk"]) + 1) if x["chunk"] in c else 0 for x, c, a in rr]):.3f}   |   answer right {o.count("right") / len(o):6.1%}, '
          f'retrieval miss {o.count("retrieval miss") / len(o):5.1%}, answer mistake {o.count("answer mistake") / len(o):5.1%}')`;
const OUT_METRICS = String.raw`k  1: hit rate  62.7%   precision 62.7%   MRR 0.627   |   answer right  60.5%, retrieval miss 37.3%, answer mistake  2.2%
k  3: hit rate  86.0%   precision 28.7%   MRR 0.731   |   answer right  82.8%, retrieval miss 14.0%, answer mistake  3.2%
k  5: hit rate  91.5%   precision 18.3%   MRR 0.744   |   answer right  86.8%, retrieval miss  8.5%, answer mistake  4.7%
k 10: hit rate  97.2%   precision  9.7%   MRR 0.751   |   answer right  90.2%, retrieval miss  2.8%, answer mistake  7.0%`;
const PY_SCORE = String.raw`# 3. Scoring answers: exact match is too strict
NUM_WORDS = {'min': 'minutes', 'mins': 'minutes', 'hrs': 'hours', 'mb': 'megabytes', 'langs': 'languages'}
def phrase(ans, i):                                     # stand-in for the many ways an LLM writes the same answer
    n, unit = ans.split(' ', 1)
    return [ans, f'{n} {unit}.', f'It is {n} {unit}.', f'About {n} {unit}, according to the guide.',
            f'{n} {[k for k, v in NUM_WORDS.items() if v == unit][0] if unit in NUM_WORDS.values() else unit}'][i % 5]
def exact(pred, gold): return pred == gold
def normalised(pred, gold): return gold.lower() in re.sub(r'[^a-z0-9 ]', '', pred.lower())
def number_unit(pred, gold):
    m = re.search(r'(\d+) (\w+)', pred.lower()); n, unit = gold.split(' ', 1)
    return bool(m) and m.group(1) == n and NUM_WORDS.get(m.group(2), m.group(2)) == unit
num = [(x, a) for x, c, a in res if x['kind'] != 'code']
said = [(x, phrase(a, i)) for i, (x, a) in enumerate(num)]
print('examples:', [s for _, s in said[:5]])
true_right = np.mean([a == x['answer'] for x, a in num])
for name, f in (('exact match', exact), ('normalised contains', normalised), ('number and unit', number_unit)):
    print(f'{name:20} scores the answers right {np.mean([f(s, x["answer"]) for x, s in said]):6.1%}   (actually right: {true_right:6.1%})')`;
const OUT_SCORE = String.raw`examples: ['59 files', '192 days.', 'It is 242 minutes.', 'About 154 devices, according to the guide.', '13 files']
exact match          scores the answers right  26.2%   (actually right:  82.1%)
normalised contains  scores the answers right  76.4%   (actually right:  82.1%)
number and unit      scores the answers right  82.1%   (actually right:  82.1%)`;
const PY_FAITH = String.raw`# 4. Faithfulness: is every claim in the answer backed by the retrieved context?
rng = random.Random(4)
def leaky(x, ctx, ans):                                 # stand-in for an LLM that sometimes answers from memory instead of the context
    if x['kind'] == 'code' or rng.random() > 0.15: return ans
    n, unit = x['answer'].split(' ', 1)
    return x['answer'] if rng.random() < 0.5 else f'{int(n) // 2 + 1} {unit}'   # memory: sometimes right, sometimes an old 2024 number
def faithful(ans, ctx):                                 # check: the number and unit appear together in a retrieved sentence
    m = re.match(r'(\d+) (\w+)', ans)
    return True if not m else any(re.search(rf'\b{m.group(1)} {m.group(2)}\.', chunks[j]['text']) for j in ctx)
rows = [(x, c, leaky(x, c, a)) for x, c, a in res]
for right in (True, False):
    for faith in (True, False):
        n = sum((a == x['answer']) == right and faithful(a, c) == faith for x, c, a in rows)
        print(f'answer {"right" if right else "wrong":5} and {"backed by the context" if faith else "NOT backed by the context"}: {n:3} ({n / len(rows):5.1%})')
print(f'faithfulness {np.mean([faithful(a, c) for x, c, a in rows]):6.1%}   answer accuracy {np.mean([a == x["answer"] for x, c, a in rows]):6.1%}')`;
const OUT_FAITH = String.raw`answer right and backed by the context: 467 (77.8%)
answer right and NOT backed by the context:   6 ( 1.0%)
answer wrong and backed by the context:  88 (14.7%)
answer wrong and NOT backed by the context:  39 ( 6.5%)
faithfulness  92.5%   answer accuracy  78.8%`;
const PY_NOANS = String.raw`# 5. Questions the documents cannot answer: refuse, do not guess
MISSING = [f'How many {u} does the {a.lower()} {n} {v}?' for a in AREAS for n in ('kiosk', 'ledger') for u, _, v, _ in ATTRS[:2]] + \
          ['How do I bake sourdough bread?', 'What is the capital of Peru?', 'How many members can join my gym?', 'What does error E9999 mean?']
def top_cos(q): return float(dense.scores(q).max())
def header_match(q, ctx): return max(len(words(q) & words(chunks[j]['text'].split(': ')[0])) for j in ctx)
def answer_or_refuse(q, check, t):
    ctx = retrieve(q)
    ok = top_cos(q) >= t if check == 'cosine' else header_match(q, ctx) >= t
    return generate(q, ctx) if ok else "I don't know"
print(f'{len(MISSING)} questions with no answer in the docs, e.g. {MISSING[0]!r}')
print('without a check, answered anyway:', f'{np.mean([generate(q, retrieve(q)) != "I don\'t know" for q in MISSING]):6.1%}')
for check, t in (('cosine', 0.15), ('cosine', 0.20), ('cosine', 0.25), ('header', 2)):
    wrong_answers = np.mean([answer_or_refuse(q, check, t) != "I don't know" for q in MISSING])
    real = [answer_or_refuse(x['q'], check, t) for x in qs]
    label = f'cosine below {t:.2f}' if check == 'cosine' else f'fewer than {t} header words'
    print(f'refuse if {label:22} still answers {wrong_answers:6.1%} of unanswerable   refuses {np.mean([a == "I don't know" for a in real]):6.1%} '
          f'of answerable   right overall {np.mean([a == x["answer"] for a, x in zip(real, qs)]):6.1%}')`;
const OUT_NOANS = String.raw`52 questions with no answer in the docs, e.g. 'How many days does the sync kiosk keep items?'
without a check, answered anyway: 100.0%
refuse if cosine below 0.15      still answers  88.5% of unanswerable   refuses   6.7% of answerable   right overall  81.7%
refuse if cosine below 0.20      still answers  53.8% of unanswerable   refuses  15.7% of answerable   right overall  75.7%
refuse if cosine below 0.25      still answers  30.8% of unanswerable   refuses  29.0% of answerable   right overall  64.5%
refuse if fewer than 2 header words still answers   0.0% of unanswerable   refuses  15.3% of answerable   right overall  81.8%`;
const PY_JUDGE = String.raw`# 6. LLM as a judge: grade answers automatically, then check the judge against human labels
jr = random.Random(6)
def judge(q, ans, ctx, ref=None):                       # stand-in for an LLM judge; real ones also slip now and then
    if ref is not None: verdict = ans == ref              # with a reference answer: compare
    elif ctx is not None: verdict = faithful(ans, ctx) and ans != "I don't know"   # with the context only: is it backed?
    else: verdict = bool(re.match(r'\d+ \w+$|[a-z]', ans)) and ans != "I don't know"  # question only: does it look plausible?
    return verdict if jr.random() > 0.04 else not verdict  # about 4 percent noise
truth = [a == x['answer'] for x, c, a in rows]           # what a careful human would mark
def kappa(p, t):                                         # Cohen's kappa: agreement beyond chance
    p, t = np.array(p), np.array(t); po = np.mean(p == t)
    pe = np.mean(p) * np.mean(t) + (1 - np.mean(p)) * (1 - np.mean(t)); return (po - pe) / (1 - pe)
print(f'human labels: {np.mean(truth):6.1%} of the {len(truth)} answers are right')
for name, kw in (('question only', {}), ('question + context', {'ctx': True}), ('question + reference', {'ref': True})):
    v = [judge(x['q'], a, c if 'ctx' in kw else None, x['answer'] if 'ref' in kw else None) for x, c, a in rows]
    print(f'judge sees {name:21} says right {np.mean(v):6.1%}   agrees with humans {np.mean(np.array(v) == truth):6.1%}   kappa {kappa(v, truth):5.2f}')`;
const OUT_JUDGE = String.raw`human labels:  78.8% of the 600 answers are right
judge sees question only         says right  92.0%   agrees with humans  79.8%   kappa  0.22
judge sees question + context    says right  83.8%   agrees with humans  83.3%   kappa  0.45
judge sees question + reference  says right  76.3%   agrees with humans  95.5%   kappa  0.87`;
const PY_SIZE = String.raw`# 7. How many test questions? The same system scored on small test sets
def wilson(p, n, z=1.96):                               # 95 percent interval for a rate measured on n questions
    mid = (p + z * z / (2 * n)) / (1 + z * z / n); half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half
right = np.array([outcome(x, c, a) == 'right' for x, c, a in res]); p = right.mean()
br = np.random.default_rng(7)
print(f'true score on all {len(right)} questions: {p:.1%}')
for n in (20, 50, 100, 300):
    lo, hi = wilson(p, n)
    draws = [right[br.choice(len(right), n, replace=False)].mean() for _ in range(2000)]
    print(f'n {n:3}: 95% interval {lo:6.1%} to {hi:6.1%} (width {hi - lo:5.1%})   random test sets scored from {min(draws):6.1%} to {max(draws):6.1%}')`;
const OUT_SIZE = String.raw`true score on all 600 questions: 82.8%
n  20: 95% interval  61.5% to  93.6% (width 32.1%)   random test sets scored from  45.0% to 100.0%
n  50: 95% interval  70.1% to  90.8% (width 20.7%)   random test sets scored from  62.0% to  98.0%
n 100: 95% interval  74.3% to  89.0% (width 14.7%)   random test sets scored from  71.0% to  94.0%
n 300: 95% interval  78.2% to  86.7% (width  8.5%)   random test sets scored from  77.3% to  89.0%`;
const PY_PAIRED = String.raw`# 8. Is system B really better than A? Compare on the same questions (paired)
from math import comb
def mcnemar(a, b):                                      # exact test on the questions where the two systems disagree
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b)); n = only_a + only_b
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)
A = right
B = np.array([run(x, k=5)[1] == x['answer'] for x in qs])
sub = np.random.default_rng(8).choice(len(qs), 100, replace=False)
for name, idx in (('all 600', np.arange(len(qs))), ('100 questions', sub)):
    only_a, only_b, pval = mcnemar(A[idx], B[idx])
    print(f'{name:13}: A (k 3) {A[idx].mean():6.1%}  B (k 5) {B[idx].mean():6.1%}  only A right {only_a:3}  only B right {only_b:3}  p {pval:.3f}  {"real gain" if pval < 0.05 else "could be luck"}')`;
const OUT_PAIRED = String.raw`all 600      : A (k 3)  82.8%  B (k 5)  86.8%  only A right   0  only B right  24  p 0.000  real gain
100 questions: A (k 3)  87.0%  B (k 5)  90.0%  only A right   0  only B right   3  p 0.250  could be luck`;
const PY_REGRESS = String.raw`# 9. Regression test: run the test set on every change, per question type
def scores(alpha=None):
    out = {}
    for kind in ('direct', 'casual', 'code'):
        xs = [x for x in qs if x['kind'] == kind]; out[kind] = np.mean([run(x, alpha=alpha)[1] == x['answer'] for x in xs])
    out['all'] = np.mean([run(x, alpha=alpha)[1] == x['answer'] for x in qs]); return out
base, new = scores(), scores(alpha=0.8)                 # change under test: one fixed weight instead of weight by query shape
failed = []
for kind in ('direct', 'casual', 'code', 'all'):
    drop = base[kind] - new[kind]; bad = drop > 0.02
    if bad: failed.append(kind)
    print(f'{kind:7} before {base[kind]:6.1%}  after {new[kind]:6.1%}  change {new[kind] - base[kind]:+6.1%}  {"FAIL" if bad else "ok"}')
print('result:', 'FAIL on ' + ', '.join(failed) if failed else 'PASS')`;
const OUT_REGRESS = String.raw`direct  before  95.1%  after  95.1%  change  +0.0%  ok
casual  before  69.1%  after  69.1%  change  +0.0%  ok
code    before 100.0%  after  87.5%  change -12.5%  FAIL
all     before  82.8%  after  82.3%  change  -0.5%  ok
result: FAIL on code`;
const PY_MONITOR = String.raw`# 10. After launch: no labels, so watch signals that move with quality
mr = random.Random(10)
by_kind = {k: [x for x in qs if x['kind'] == k] for k in ('direct', 'casual', 'code')}
print('day  casual share  would refuse  thumbs down  true accuracy')
for day in range(1, 8):
    share = 0.2 + 0.08 * day                            # more casual questions as new users arrive
    day_q = [mr.choice(by_kind['casual'] if mr.random() < share else by_kind['direct' if mr.random() < 0.7 else 'code']) for _ in range(300)]
    ok = [run(x)[1] == x['answer'] for x in day_q]
    refuse = np.mean([header_match(x['q'], retrieve(x['q'])) < 2 for x in day_q])   # label-free: weak match to the context
    down = np.mean([(not o and mr.random() < 0.3) or (o and mr.random() < 0.02) for o in ok])   # only some users click
    print(f'{day:3}  {share:12.0%}  {refuse:12.1%}  {down:11.1%}  {np.mean(ok):13.1%}')`;
const OUT_MONITOR = String.raw`day  casual share  would refuse  thumbs down  true accuracy
  1           28%         10.7%         5.0%          88.0%
  2           36%         11.7%         5.7%          88.0%
  3           44%         13.3%         7.0%          86.0%
  4           52%         18.0%         9.0%          80.7%
  5           60%         16.7%         6.7%          80.0%
  6           68%         19.3%         7.7%          77.3%
  7           76%         22.0%         9.7%          74.3%`;
const EVL_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Retrieval metrics for 4 questions: rank of the right chunk in the top 3 (None = not found)
ranks = [1, 3, None, 2]
hit = sum(r is not None for r in ranks) / len(ranks)
prec = sum(r is not None for r in ranks) / (3 * len(ranks))   # one right chunk per question
mrr = sum(1 / r for r in ranks if r) / len(ranks)
print(f'P1 hit rate {hit:.0%}, precision at 3 {prec:.3f}, MRR {mrr:.3f}')

# P2. Split the wrong answers: was the right chunk in the context?
wrong = [('in context', 'q1'), ('missing', 'q2'), ('missing', 'q3'), ('missing', 'q4'), ('in context', 'q5')]
miss = sum(w == 'missing' for w, _ in wrong)
print(f'P2 retrieval misses {miss}, answer mistakes {len(wrong) - miss}: fix retrieval first')

# P3. Cohen's kappa between an LLM judge and humans on 100 answers
both_right, both_wrong, judge_only, human_only = 70, 15, 10, 5
n = both_right + both_wrong + judge_only + human_only
po = (both_right + both_wrong) / n
j, h = (both_right + judge_only) / n, (both_right + human_only) / n
pe = j * h + (1 - j) * (1 - h)
print(f'P3 agreement {po:.2f}, chance {pe:.2f}, kappa {(po - pe) / (1 - pe):.3f}')

# P4. 45 of 50 test questions right: 95 percent Wilson interval
p, n, z = 45 / 50, 50, 1.96
mid = (p + z * z / (2 * n)) / (1 + z * z / n)
half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
print(f'P4 score {p:.0%}, interval {mid - half:.1%} to {mid + half:.1%}')

# P5. McNemar on the questions where A and B disagree: only A right 4, only B right 12
def comb(n, k):
    out = 1
    for i in range(k): out = out * (n - i) // (i + 1)
    return out
a, b = 4, 12
tail = sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)
print(f'P5 two-sided p {2 * tail:.3f}: {"real difference" if 2 * tail < 0.05 else "could be luck"}')`;
const EVL_OUT_PRACTICE = String.raw`P1 hit rate 75%, precision at 3 0.250, MRR 0.458
P2 retrieval misses 3, answer mistakes 2: fix retrieval first
P3 agreement 0.85, chance 0.65, kappa 0.571
P4 score 90%, interval 78.6% to 95.7%
P5 two-sided p 0.077: could be luck`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['retrieval misses and answer mistakes', PY_SPLIT],
  ['retrieval metrics by k', PY_METRICS],
  ['scoring free-text answers', PY_SCORE],
  ['faithfulness', PY_FAITH],
  ['questions with no answer', PY_NOANS],
  ['an LLM as a judge', PY_JUDGE],
  ['how many test questions', PY_SIZE],
  ['comparing two systems', PY_PAIRED],
  ['regression tests', PY_REGRESS],
  ['monitoring after launch', PY_MONITOR],
  ['practice: solutions', EVL_PY_PRACTICE],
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

const EVL_QA = [
  card('1. How do you evaluate a RAG system?', 'In two layers. Retrieval: did the right chunk reach the context (hit rate or recall at k, MRR)? Generation: is the answer right, and is it backed by the context? Then split every wrong answer into a retrieval miss (the right chunk never arrived) or an answer mistake (it arrived but the model got it wrong). Here 82.8% were right, 14.0% were retrieval misses and 3.2% answer mistakes, so retrieval was the part to fix first (step 1).'),
  card('2. Which retrieval metrics do you use, and what do they tell you?', 'Hit rate or recall at k: is a relevant chunk anywhere in the top k. Precision at k: what share of the k chunks are relevant. MRR: 1 / rank of the first relevant chunk, averaged, so it rewards putting it first. nDCG when relevance is graded. Here raising k from 3 to 10 lifted hit rate from 86.0% to 97.2% while precision fell from 28.7% to 9.7%, and answer mistakes rose from 3.2% to 7.0% because more distracting text reached the model (step 2).'),
  card('3. Why is exact match a poor way to score RAG answers?', 'Models phrase the same answer many ways: “192 days.”, “It is 192 days.”, “About 192 days, according to the guide.” Exact match marked only 26.2% right when 82.1% actually were. Normalising text helped (76.4%); extracting the fact that matters, here the number and the unit, matched the truth (82.1%). For free text, use a reference-based LLM judge, checked against human labels (steps 3 and 6).'),
  card('4. What is the difference between faithfulness and correctness?', 'Correctness compares the answer with the true answer. Faithfulness (groundedness) asks whether every claim in the answer is supported by the retrieved context, so it needs no reference. They can disagree both ways: an answer from the model’s memory can be right but unsupported (1.0% here), and a faithful answer can be wrong when retrieval brought the wrong chunk (14.7%). Low faithfulness means hallucination; measure both (step 4).'),
  card('5. How do you handle questions the documents cannot answer?', 'Put them in the test set on purpose and measure how often the system answers anyway: without a check it answered 100% of 52 unanswerable questions here. Then add a refusal rule and measure both sides: a similarity threshold that still answered 30.8% of them also refused 29.0% of answerable ones, while checking that the question’s subject appears in the retrieved headers answered none and refused 15.3%. Tell the model to say “I don’t know” when the context lacks the answer (step 5).'),
  card('6. How does an LLM-as-a-judge work, and how do you trust it?', 'A strong model gets the question, the answer and, ideally, a reference answer or the context, and returns a grade with a reason. Check it against about 100 human labels using agreement and Cohen’s kappa: here a judge with only the question agreed 79.8% but kappa was 0.22, with the context 0.45, with a reference 0.87. Watch for position and length bias and a judge favouring its own model; use a rubric and fix the judge’s prompt and model version (step 6).'),
  card('7. How many test questions do you need?', 'Enough that the noise is smaller than the changes you care about. At a true 82.8%, 20 questions give a 95% interval about 32 points wide and random test sets ranged from 45% to 100%; 100 questions give about 15 points; 300 give about 8.5 (step 7). Start with 50 to 100 well-chosen questions per question type, then grow the set from real traffic.'),
  card('8. How do you know a change is a real improvement?', 'Run both versions on the same questions and look only where they disagree (a paired comparison), then test it, for example with McNemar’s test or a paired bootstrap. Going from 3 to 5 chunks fixed 24 questions and broke none on 600 questions (p below 0.001); on a 100-question sample the same change showed 3 against 0 (p 0.25), which could be luck (step 8).'),
  card('9. How do you stop a change from quietly making things worse?', 'Keep a fixed, versioned test set and run it on every change to prompts, models, chunking or retrieval, in CI. Compare per question type, not just overall: using one fixed weight instead of weighting by question shape cost only 0.5 points overall but 12.5 points on error-code questions, so the test failed (step 9). Set a tolerance per type and block the change when it is exceeded.'),
  card('10. How do you monitor a RAG system in production?', 'You rarely have labels, so track signals that move with quality: weak matches between question and context, refusals, thumbs down, rephrased repeat questions, answers with no citation. Here, as casual questions grew from 28% to 76% of traffic, weak matches rose from 10.7% to 22.0% while true accuracy fell from 88.0% to 74.3% (step 10). Sample real questions each week, label them, and add them to the test set. RAGAS, DeepEval, TruLens, LangSmith and Phoenix help with this.'),
];

const EVL_PRACTICE_CARDS = [
  card('P1. Retrieval metrics', 'The right chunk was at rank 1, 3, not found, and 2 for four questions (top 3 retrieved). What are hit rate, precision at 3 and MRR?'),
  card('P2. Where did it fail?', 'Five answers were wrong. For two of them the right chunk was in the context; for three it was not. How many retrieval misses and answer mistakes are there, and what do you fix first?'),
  card('P3. Kappa by hand', 'On 100 answers, the judge and humans both said right 70 times and both said wrong 15 times. The judge said right where humans said wrong 10 times, and the reverse 5 times. What are agreement, chance agreement and kappa?'),
  card('P4. A small test set', 'Your system got 45 of 50 test questions right. What is the 95% Wilson interval for its score?'),
  card('P5. Real gain?', 'Systems A and B disagree on 16 questions: A alone is right on 4, B alone on 12. Is B clearly better (exact McNemar test, two-sided)?'),
  card('Say it out loud', 'In one minute: “Our RAG chatbot gets complaints, but the demo looked fine. How would you find out what is wrong and show that your fix works?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-rag-evaluation',
  code,
  factsTitle: 'RAG Evaluation',
  factsFoot: 'Evaluate retrieval and answers separately, and sort every wrong answer into a retrieval miss or an answer mistake. Score answers by the facts that matter, check faithfulness, test questions with no answer, validate any LLM judge against human labels, use enough questions, compare versions on the same questions, block regressions per question type, and keep watching after launch.',
  steps: [
  {
    label: 'Two places to fail',
    title: 'A wrong answer comes from retrieval or from generation',
    kind: 'Concept',
    body: [
      'A RAG system has two stages, and each can fail. <strong>Retrieval</strong> can miss: the chunk that holds the answer never reaches the model. <strong>Generation</strong> can slip: the chunk is there, but the model reads the wrong sentence or makes something up. The first job of evaluation is to tell these apart, because the fixes are different.',
      'We built a test set of 600 questions with known answers: 288 direct, 288 casual and 24 about error codes, over the 120 chunks from 10 Hybrid Search. For each question we kept the retrieved chunks and the answer, then labelled each wrong answer: if the right chunk was missing from the context it is a <strong>retrieval miss</strong>, otherwise an <strong>answer mistake</strong>.',
      'Overall <strong>82.8%</strong> were right, 14.0% were retrieval misses and 3.2% answer mistakes. Casual questions were the weak spot: 24.3% retrieval misses. So the next improvement belongs in retrieval (better embeddings, query rewriting, a reranker), not in the prompt.',
    ],
    example: { title: 'For each wrong answer', steps: [
      'Look at the retrieved chunks.',
      'Right chunk missing? Retrieval miss.',
      'Right chunk there? Answer mistake.',
      'Count both per question type.',
    ] },
    note: { title: 'In AI', text: 'Tools such as RAGAS, DeepEval, TruLens, LangSmith and Arize Phoenix split RAG metrics the same way: context recall and precision for retrieval, faithfulness and answer correctness for generation.' },
    plain: [
      { term: 'test set', means: 'Questions with known right answers, kept fixed.', everyday: 'An answer key for an exam.', ai: 'Golden set, eval set.' },
      { term: 'retrieval miss', means: 'The chunk with the answer never reached the model.', everyday: 'Looking in the wrong book.', ai: 'Fix retrieval.' },
      { term: 'answer mistake', means: 'The chunk was there but the answer is still wrong.', everyday: 'Right book, misread page.', ai: 'Fix the prompt or model.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Right overall', value: '82.8%', hot: true },
      { label: 'Retrieval misses', value: '14.0%' },
      { label: 'Answer mistakes', value: '3.2%' },
      { label: 'Casual misses', value: '24.3%' },
    ],
    view: () => row(
      table({ title: 'share of 600 questions', cols: ['right', 'retrieval miss', 'answer mistake'],
        rows: [['95.1%', '4.9%', '0.0%'], ['69.1%', '24.3%', '6.6%'], ['100%', '0.0%', '0.0%'], ['82.8%', '14.0%', '3.2%']], lead: (i) => ['direct', 'casual', 'code', 'all'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 3 ? 'hot' : '') }),
      col(codeBox(PY_SPLIT, 'python', 'split_errors.py'), output(OUT_SPLIT, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Retrieval metrics',
    title: 'Hit rate, precision and MRR, and what k does to answers',
    kind: 'Step',
    body: [
      '<strong>Hit rate</strong> (recall at k) asks whether a relevant chunk is anywhere in the top k. <strong>Precision at k</strong> asks what share of the k chunks are relevant. <strong>MRR</strong> (mean reciprocal rank) averages 1 / rank of the first relevant chunk, so finding it first scores 1, second 0.5, third 0.33.',
      'Raising k from 1 to 10 lifted hit rate from 62.7% to <strong>97.2%</strong>, but precision fell from 62.7% to 9.7%: most of the context became noise. MRR barely moved after k = 3 (0.731 to 0.751), because it only cares where the first hit is.',
      'The end-to-end numbers show the trade-off. Retrieval misses fell from 37.3% to 2.8%, but answer mistakes rose from 2.2% to <strong>7.0%</strong> because the model had more look-alike sentences to pick from wrongly. Real LLMs show the same effect, often called being distracted or “lost in the middle”. Always check answers, not just retrieval, when you change k.',
    ],
    example: { title: 'Right chunk at rank 2 of 3', steps: [
      'Hit rate at 3: 1 (found).',
      'Precision at 3: 1/3.',
      'Reciprocal rank: 1/2.',
      'Average over questions.',
    ] },
    note: { title: 'Interview tip', text: 'Say which metric fits the use: recall at k when the model reads all k chunks; MRR or nDCG when order matters, such as showing sources or a small context. nDCG also handles graded relevance (very, somewhat, not relevant).' },
    plain: [
      { term: 'recall at k', means: 'Share of questions with a relevant chunk in the top k.', everyday: 'Did the answer make the shortlist?', ai: 'Hit rate.' },
      { term: 'precision at k', means: 'Share of the top k that is relevant.', everyday: 'How much of the shortlist is useful.', ai: 'Context precision.' },
      { term: 'MRR', means: 'Average of 1 / rank of the first relevant result.', everyday: 'How far down you had to look.', ai: 'Order-aware.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Hit rate k 1 / 10', value: '62.7% / 97.2%' },
      { label: 'Precision k 1 / 10', value: '62.7% / 9.7%' },
      { label: 'Answer mistakes k 10', value: '7.0%', hot: true },
      { label: 'Best answers', value: 'k 10: 90.2%' },
    ],
    view: () => row(
      table({ title: 'k chunks in the context', cols: ['hit rate', 'precision', 'answer right', 'mistake'],
        rows: [['62.7%', '62.7%', '60.5%', '2.2%'], ['86.0%', '28.7%', '82.8%', '3.2%'], ['91.5%', '18.3%', '86.8%', '4.7%'], ['97.2%', '9.7%', '90.2%', '7.0%']], lead: (i) => ['k 1', 'k 3', 'k 5', 'k 10'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_METRICS, 'python', 'retrieval_metrics.py'), output(OUT_METRICS, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Scoring answers',
    title: 'Exact match undercounts right answers',
    kind: 'Step',
    body: [
      'An LLM can give the same answer in many forms: “192 days.”, “It is 192 days.”, “About 192 days, according to the guide.” We reworded our answers in five such styles and scored them three ways.',
      '<strong>Exact match</strong> marked only <strong>26.2%</strong> right, when 82.1% were. Normalising (lower case, strip punctuation, check that the reference is contained) reached 76.4%. Extracting the fact that matters, here the number and the unit, matched the truth: <strong>82.1%</strong>.',
      'Use the cheapest check that matches human judgement. For numbers, names, dates and codes, extract and compare them. For free-text answers, use token-level F1 or an LLM judge with the reference answer (step 6), and confirm the scorer on a sample you label by hand.',
    ],
    example: { title: 'One answer, three scorers', steps: [
      'Reference: 192 days',
      'Answer: “It is 192 days.”',
      'Exact: wrong. Contains: right.',
      'Number and unit: right.',
    ] },
    note: { title: 'In AI', text: 'Classic QA benchmarks such as SQuAD report exact match and token F1. RAG tools add semantic similarity and LLM-graded correctness because generated answers are rarely word-for-word.' },
    plain: [
      { term: 'exact match', means: 'The answer string equals the reference.', everyday: 'Marking only the exact wording right.', ai: 'Too strict for LLMs.' },
      { term: 'normalisation', means: 'Lower-casing and stripping punctuation before comparing.', everyday: 'Ignoring handwriting.', ai: 'SQuAD-style.' },
      { term: 'answer correctness', means: 'Whether the answer states the right facts.', everyday: 'Right answer, any wording.', ai: 'Judge or extraction.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Exact match', value: '26.2%' },
      { label: 'Normalised contains', value: '76.4%' },
      { label: 'Number and unit', value: '82.1%', hot: true },
      { label: 'Actually right', value: '82.1%' },
    ],
    view: () => row(
      table({ title: 'scored as right (truth 82.1%)', cols: ['score'],
        rows: [['26.2%'], ['76.4%'], ['82.1%']], lead: (i) => ['exact match', 'normalised contains', 'number and unit'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SCORE, 'python', 'score_answers.py'), output(OUT_SCORE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Faithfulness',
    title: 'Is the answer backed by the retrieved context?',
    kind: 'Step',
    body: [
      '<strong>Faithfulness</strong> (or groundedness) asks whether every claim in the answer is supported by the retrieved context. It needs no reference answer, so you can measure it on live traffic. It catches the model answering from its training memory instead of your documents.',
      'Our stand-in model answered from memory 15% of the time, half right and half with an old number. A check that the answer’s number and unit appear in a retrieved sentence gave faithfulness <strong>92.5%</strong> and accuracy 78.8%.',
      'The two can disagree both ways. Right but unsupported (1.0%): lucky memory you cannot rely on, and a problem when your documents change. Wrong but supported (<strong>14.7%</strong>): faithful to the wrong chunk, which is a retrieval problem. Report both numbers.',
    ],
    example: { title: 'Checking one answer', steps: [
      'Split the answer into claims.',
      'Look for each claim in the context.',
      'Faithfulness = supported claims / all claims.',
      'Unsupported claim: hallucination risk.',
    ] },
    note: { title: 'In AI', text: 'RAGAS computes faithfulness by having an LLM split the answer into statements and check each against the context. Citations help too: ask the model to cite chunk IDs, then verify the quoted text exists.' },
    plain: [
      { term: 'faithfulness', means: 'Share of the answer’s claims supported by the context.', everyday: 'Can you show the source?', ai: 'Groundedness.' },
      { term: 'hallucination', means: 'A confident claim the sources do not support.', everyday: 'Making it up.', ai: 'Unfaithful answer.' },
      { term: 'citation', means: 'A pointer to the chunk an answer came from.', everyday: 'A footnote.', ai: 'Checkable.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Faithfulness', value: '92.5%', hot: true },
      { label: 'Accuracy', value: '78.8%' },
      { label: 'Right, not backed', value: '1.0%' },
      { label: 'Wrong, backed', value: '14.7%' },
    ],
    view: () => row(
      table({ title: 'leaky model, 600 answers', cols: ['backed', 'not backed'],
        rows: [['77.8%', '1.0%'], ['14.7%', '6.5%']], lead: (i) => ['answer right', 'answer wrong'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_FAITH, 'python', 'faithfulness.py'), output(OUT_FAITH, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 1 || i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'No answer',
    title: 'Test questions the documents cannot answer',
    kind: 'Step',
    body: [
      'Users will ask things your documents do not cover. A good system says “I don’t know” instead of answering from the nearest chunk. Put such questions in the test set on purpose: we added 52, about products that do not exist, off-topic questions and an unknown error code.',
      'Without a check, the system answered <strong>100%</strong> of them. A threshold on the top cosine similarity was a poor fix: at 0.25 it still answered 30.8% of them and refused 29.0% of the questions it could answer, so overall accuracy fell to 64.5%.',
      'A check closer to the meaning worked better: refuse when fewer than two of the question’s content words appear in a retrieved chunk’s header. It answered <strong>none</strong> of the 52, kept accuracy at 81.8%, and refused 15.3% of answerable questions, mostly casual ones. In a real system you also tell the model to say when the context lacks the answer, and measure both sides like this.',
    ],
    example: { title: 'Measure both sides', steps: [
      'Unanswerable questions answered: should be low.',
      'Answerable questions refused: should be low.',
      'Overall accuracy: should not fall.',
      'Pick the rule and threshold on this.',
    ] },
    note: { title: 'Interview tip', text: 'A refusal rule is a trade-off like any classifier threshold. Show both error rates, not just one, and say which mistake costs more for the product: a wrong answer in medical or legal help, a needless refusal in a shopping assistant.' },
    plain: [
      { term: 'unanswerable question', means: 'One the documents hold no answer to.', everyday: 'Asking a menu about parking.', ai: 'Negative test case.' },
      { term: 'abstention', means: 'The system declining to answer.', everyday: '“I’m not sure.”', ai: 'Refusal rate.' },
      { term: 'threshold', means: 'A score below which you refuse.', everyday: 'A pass mark.', ai: 'Tune on both sides.' },
    ],
    lines: part(5),
    facts: [
      { label: 'No check', value: 'answers 100%' },
      { label: 'Cosine 0.25', value: 'refuses 29.0% good' },
      { label: 'Header check', value: 'answers 0.0%', hot: true },
      { label: 'Accuracy kept', value: '81.8%' },
    ],
    view: () => row(
      table({ title: '52 unanswerable, 600 answerable', cols: ['still answers', 'refuses good', 'accuracy'],
        rows: [['100%', '0%', '82.8%'], ['88.5%', '6.7%', '81.7%'], ['53.8%', '15.7%', '75.7%'], ['30.8%', '29.0%', '64.5%'], ['0.0%', '15.3%', '81.8%']], lead: (i) => ['no check', 'cosine 0.15', 'cosine 0.20', 'cosine 0.25', 'header check'][i], rowTone: (i) => (i === 0 || i === 3 ? 'drop' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_NOANS, 'python', 'unanswerable.py'), output(OUT_NOANS, { title: 'Output', tone: (i) => (i === 1 || i === 4 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'LLM judge',
    title: 'An LLM as the grader, checked against humans',
    kind: 'Step',
    body: [
      'Hand-labelling every answer does not scale, so teams ask a strong LLM to grade: it reads the question, the answer and some evidence, and returns right or wrong with a reason. Before trusting it, compare it with human labels on a sample, using <strong>agreement</strong> and <strong>Cohen’s kappa</strong>, which removes the agreement you would get by chance.',
      'Our stand-in judge slips 4% of the time. Given only the question, it judged on plausibility, said 92.0% were right and agreed with humans 79.8% of the time, but kappa was just <strong>0.22</strong>: most of that agreement was chance. Given the retrieved context, kappa rose to 0.45. Given the reference answer, it reached <strong>0.87</strong>.',
      'So give the judge a reference answer when you have one, a clear rubric, and a fixed model version. Known biases: preferring the first of two answers, longer answers, and answers from its own model family. Recheck the judge whenever you change it.',
    ],
    example: { title: 'Kappa', steps: [
      'po = how often judge and human agree.',
      'pe = agreement expected by chance.',
      'kappa = (po − pe) / (1 − pe).',
      'Above about 0.8 is strong.',
    ] },
    note: { title: 'In AI', text: 'LLM-as-a-judge is standard in RAGAS, DeepEval and OpenAI and Anthropic eval guides. Pairwise judging (which of two answers is better) is common for comparing systems; swap the order and average to cancel position bias.' },
    plain: [
      { term: 'LLM judge', means: 'A model that grades another model’s answers.', everyday: 'A teaching assistant marking exams.', ai: 'Automated eval.' },
      { term: 'Cohen’s kappa', means: 'Agreement corrected for chance, 0 to 1.', everyday: 'Agreeing beyond guessing.', ai: 'Judge validation.' },
      { term: 'rubric', means: 'Written rules for what counts as right.', everyday: 'A marking scheme.', ai: 'In the judge prompt.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Question only', value: 'kappa 0.22' },
      { label: 'With context', value: 'kappa 0.45' },
      { label: 'With reference', value: 'kappa 0.87', hot: true },
      { label: 'Check on', value: '~100 human labels' },
    ],
    view: () => row(
      table({ title: 'judge against human labels', cols: ['says right', 'agrees', 'kappa'],
        rows: [['92.0%', '79.8%', '0.22'], ['83.8%', '83.3%', '0.45'], ['76.3%', '95.5%', '0.87']], lead: (i) => ['question only', '+ context', '+ reference'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_JUDGE, 'python', 'llm_judge.py'), output(OUT_JUDGE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Test set size',
    title: 'How many questions you need before a score means something',
    kind: 'Step',
    body: [
      'A score on a test set is an estimate. With few questions it is noisy. Our system scores <strong>82.8%</strong> on all 600 questions; we drew 2,000 random smaller test sets and also computed the 95% <strong>Wilson interval</strong> for each size.',
      'With 20 questions the interval is <strong>32 points</strong> wide and random sets scored anywhere from 45% to 100%. With 100 it is about 15 points; with 300 about 8.5. So a 20-question demo cannot show that a change gained 3 points.',
      'Start with 50 to 100 well-chosen questions per question type that matters, labelled carefully, and grow the set from real user questions. More questions help most where the score is near 50%, where the noise is largest.',
    ],
    example: { title: 'Rule of thumb', steps: [
      'Width ≈ 2 × 1.96 × √(p(1 − p) / n).',
      'p 0.83, n 100: about 15 points.',
      'Four times the questions halves the width.',
      'Wilson stays sensible near 0% and 100%.',
    ] },
    note: { title: 'Interview tip', text: 'When someone reports “accuracy went from 80% to 83%”, ask on how many questions. Saying you would check the interval first, and compare on the same questions (next step), shows you understand evaluation, not just metrics.' },
    plain: [
      { term: 'confidence interval', means: 'A range that likely holds the true score.', everyday: 'A poll’s margin of error.', ai: 'Wilson for rates.' },
      { term: 'sample size', means: 'How many questions you scored.', everyday: 'How many people you asked.', ai: 'n.' },
      { term: 'variance', means: 'How much a score moves between samples.', everyday: 'Good and bad days.', ai: 'Noise in evals.' },
    ],
    lines: part(7),
    facts: [
      { label: 'n 20', value: '±16 points', hot: true },
      { label: 'n 100', value: '±7 points' },
      { label: 'n 300', value: '±4 points' },
      { label: 'True score', value: '82.8%' },
    ],
    view: () => row(
      table({ title: 'true score 82.8%', cols: ['95% interval', 'random sets'],
        rows: [['61.5–93.6%', '45–100%'], ['70.1–90.8%', '62–98%'], ['74.3–89.0%', '71–94%'], ['78.2–86.7%', '77–89%']], lead: (i) => ['n 20', 'n 50', 'n 100', 'n 300'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_SIZE, 'python', 'test_set_size.py'), output(OUT_SIZE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Comparing systems',
    title: 'Paired comparison: is B really better than A?',
    kind: 'Step',
    body: [
      'To compare two versions, run both on the <strong>same</strong> questions and look only where they disagree. Questions both get right or both get wrong say nothing about which is better. This paired view is much more sensitive than comparing two overall scores.',
      'A uses 3 chunks, B uses 5. On all 600 questions B fixed <strong>24</strong> questions and broke none; McNemar’s exact test gives p below 0.001, a real gain. On a random 100 questions the same change showed only 3 against 0 and p = 0.25: it could be luck, even though B still scored higher.',
      'So the same true improvement can look convincing or not depending on the test set size. A paired bootstrap (resample questions, recompute the difference) gives an interval for the gain and works for any metric.',
    ],
    example: { title: 'McNemar', steps: [
      'Count b: only A right.',
      'Count c: only B right.',
      'Under no difference, b and c are a fair coin.',
      'Small p: the difference is real.',
    ] },
    note: { title: 'In AI', text: 'Eval tools show side-by-side diffs per question for this reason: the questions that changed tell you what the change did, and reading them often finds a bug before any statistics do.' },
    plain: [
      { term: 'paired comparison', means: 'Both systems on the same questions.', everyday: 'Same exam for both students.', ai: 'A/B offline.' },
      { term: 'McNemar’s test', means: 'A test on the questions where two systems disagree.', everyday: 'Counting who won the split votes.', ai: 'Paired, yes/no.' },
      { term: 'p-value', means: 'How surprising the result is if there were no difference.', everyday: 'Could this be luck?', ai: 'Below 0.05 is common.' },
    ],
    lines: part(8),
    facts: [
      { label: '600 questions', value: '24 vs 0', hot: true },
      { label: 'p', value: 'below 0.001' },
      { label: '100 questions', value: '3 vs 0, p 0.25' },
      { label: 'Gain k 3 → 5', value: '+4.0 points' },
    ],
    view: () => row(
      table({ title: 'A (k 3) against B (k 5)', cols: ['A', 'B', 'only B right', 'p'],
        rows: [['82.8%', '86.8%', '24', '< 0.001'], ['87.0%', '90.0%', '3', '0.25']], lead: (i) => ['600 questions', '100 questions'][i], rowTone: (i) => (i === 0 ? 'keep' : 'a') }),
      col(codeBox(PY_PAIRED, 'python', 'paired_compare.py'), output(OUT_PAIRED, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'a') })),
    ),
  },
  {
    label: 'Regression tests',
    title: 'Run the test set on every change, per question type',
    kind: 'Step',
    body: [
      'Prompts, models, chunk sizes and retrieval settings all change over time, and each change can quietly break something. Treat the test set like unit tests: run it automatically on every change, compare with the last accepted version, and <strong>block</strong> the change if a score drops past a tolerance.',
      'We tested one change: a fixed weight of 0.8 for every question instead of weighting by question shape (from 10 Hybrid Search). Overall accuracy fell only <strong>0.5 points</strong>, which looks harmless. Per type, error-code questions fell <strong>12.5 points</strong>, so the test failed.',
      'Always compare per question type (and per important customer or document group), because an average hides a group that got worse. Keep the test set versioned, and add every bug you find in production as a new test question.',
    ],
    example: { title: 'In CI', steps: [
      'Run the test set on the new version.',
      'Compare with the saved baseline.',
      'Fail if any type drops > 2 points.',
      'Update the baseline only on purpose.',
    ] },
    note: { title: 'Interview tip', text: 'Describe this as evaluation-driven development: write test questions for a new feature before building it, track scores per change, and gate releases on them, just like tests in normal software.' },
    plain: [
      { term: 'regression', means: 'Something that worked and now does not.', everyday: 'Fixing one thing, breaking another.', ai: 'Score drop.' },
      { term: 'baseline', means: 'The scores of the last accepted version.', everyday: 'Last year’s results.', ai: 'Compare against it.' },
      { term: 'tolerance', means: 'How much drop you accept.', everyday: 'Room for error.', ai: 'Per type.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Overall', value: '−0.5 points' },
      { label: 'Error codes', value: '−12.5 points', hot: true },
      { label: 'Tolerance', value: '2 points per type' },
      { label: 'Result', value: 'FAIL' },
    ],
    view: () => row(
      table({ title: 'by shape (before) vs fixed 0.8 (after)', cols: ['before', 'after', 'change'],
        rows: [['95.1%', '95.1%', '+0.0'], ['69.1%', '69.1%', '+0.0'], ['100%', '87.5%', '−12.5'], ['82.8%', '82.3%', '−0.5']], lead: (i) => ['direct', 'casual', 'code', 'all'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_REGRESS, 'python', 'regression_test.py'), output(OUT_REGRESS, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'After launch',
    title: 'Monitoring without labels',
    kind: 'Step',
    body: [
      'After launch you rarely know which answers were right. Watch signals that move with quality: weak matches between question and context, refusals, thumbs down, users rephrasing the same question, answers without citations, and latency and cost.',
      'We simulated a week where casual questions grew from 28% to 76% of traffic. True accuracy fell from 88.0% to <strong>74.3%</strong>. With no labels, the share of questions with a weak header match rose from 10.7% to <strong>22.0%</strong>, and thumbs down rose too but noisily (5.0% to 9.7%), since only some users click.',
      'Proxies only tell you where to look. Each week, sample real questions, label them, add the failures to the test set, and fix the cause; here it would point to better handling of casual wording.',
    ],
    example: { title: 'A weekly loop', steps: [
      'Track proxies on a dashboard.',
      'Sample and label real questions.',
      'Add failures to the test set.',
      'Fix, then rerun the regression test.',
    ] },
    note: { title: 'In AI', text: 'Tracing tools such as LangSmith, Arize Phoenix, Langfuse and TruLens log each question with its retrieved chunks and answer, so you can run faithfulness and relevance checks on live traffic and pull examples into your test set.' },
    plain: [
      { term: 'proxy metric', means: 'A signal that moves with quality but is not quality.', everyday: 'Complaints as a sign of service.', ai: 'Label-free.' },
      { term: 'drift', means: 'Traffic or documents changing over time.', everyday: 'New kinds of customers.', ai: 'Data drift.' },
      { term: 'tracing', means: 'Logging every step of each request.', everyday: 'A flight recorder.', ai: 'Observability.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Casual share', value: '28% → 76%' },
      { label: 'True accuracy', value: '88.0% → 74.3%', hot: true },
      { label: 'Weak match', value: '10.7% → 22.0%' },
      { label: 'Thumbs down', value: '5.0% → 9.7%' },
    ],
    view: () => row(
      col(
        table({ title: 'day 1 against day 7', cols: ['day 1', 'day 7'],
          rows: [['28%', '76%'], ['10.7%', '22.0%'], ['5.0%', '9.7%'], ['88.0%', '74.3%']], lead: (i) => ['casual share', 'weak match', 'thumbs down', 'true accuracy'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
        callout('Split errors into retrieval and answer, score the facts that matter, check faithfulness and unanswerable questions, validate any judge, use enough questions, compare paired, gate changes per type, and keep labelling real traffic.', 'hot'),
      ),
      col(codeBox(PY_MONITOR, 'python', 'monitoring.py'), output(OUT_MONITOR, { title: 'Output', tone: (i) => (i === 7 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about RAG evaluation',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 6 and 8 come up most: how you evaluate RAG, faithfulness against correctness, how to trust an LLM judge, and how to show a change is a real improvement. Be ready to split a failure into retrieval and generation on a whiteboard.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe the whole loop: a versioned test set by question type, retrieval and answer metrics, a judge checked against human labels, a regression gate in CI, and production tracing that feeds new test questions.' },
    view: () => row(col(...EVL_QA.slice(0, 5)), col(...EVL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is retrieval metrics; 2 is splitting errors; 3 is Cohen’s kappa; 4 is a Wilson interval; 5 is McNemar’s test.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a RAG app over your own documents and write 60 test questions with answers: 20 in the documents’ words, 20 paraphrased, 10 with exact IDs or names and 10 the documents cannot answer. Measure hit rate and MRR, answer correctness, faithfulness and refusals, split the errors, then change one setting and compare the two versions on the same questions.' },
    lines: part(11),
    view: () => row(
      col(...EVL_PRACTICE_CARDS),
      col(
        codeBox(EVL_PY_PRACTICE, 'python', 'practice.py'),
        output(EVL_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
