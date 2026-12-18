// 10 · Hybrid Search: keyword search and vector search together, measured on
// a toy corpus. Where each one fails, how BM25 scores words, why raw scores
// cannot be added, min-max mixing with a weight, reciprocal rank fusion,
// weights by question shape, SPLADE-style sparse expansion, hybrid search in
// front of a reranker, how many results each index should return, and
// comparing setups by question type. 10 Retrieval Strategies and 10
// Reranking cover the stages around it.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 (run, not
// typed). The corpus is the same 12 made-up help guides built in code plus
// 24 error-code pages (120 chunks). BM25 is written out in full. The vector
// model is a stand-in: fixed random vectors per word piece with a small
// synonym table, splitting codes into pieces like real tokenizers do; a real
// embedding model is trained. Sparse expansion and the reranker are also
// stand-ins, marked in the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_BLIND = String.raw`# 1. Keyword search and vector search fail in different places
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
    code_q.append({'q': f'What does error {code} mean?', 'chunk': len(chunks), 'kind': 'code'})
    chunks.append({'doc': 'Errors guide', 'text': f'Lumen Notes Errors guide > Error {code}: It means the {e} {CAUSE[i]}. {FIX[i]} '
                   f'Admins see error {code} in the activity log. Report it if it happens every day.'})
qs = [{'q': f['direct'], 'chunk': f['chunk'], 'kind': 'direct'} for f in facts] + \
     [{'q': f['casual'], 'chunk': f['chunk'], 'kind': 'casual'} for f in facts] + code_q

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
def report(name, rank, k=3):
    print(f'{name:20}' + '   '.join(f'{kind} {np.mean([hit(rank(x["q"]), x, k) for x in qs if x["kind"] == kind]):6.1%}' for kind in ('direct', 'casual', 'code')))
print(f'{len(chunks)} chunks ({len(codes)} error codes such as {codes[0]}, {codes[1]}); questions: 288 direct, 288 casual, {len(code_q)} about a code')
print('right chunk in the top 3:')
report('keyword (BM25)', lambda q: top(bm25.scores(q), 3))
report('vector', lambda q: top(dense.scores(q), 3))
print('right chunk on top:')
report('keyword (BM25)', lambda q: top(bm25.scores(q), 1), 1)
report('vector', lambda q: top(dense.scores(q), 1), 1)`;
const OUT_BLIND = String.raw`120 chunks (24 error codes such as E1121, E1125); questions: 288 direct, 288 casual, 24 about a code
right chunk in the top 3:
keyword (BM25)      direct  99.7%   casual   9.4%   code 100.0%
vector              direct  84.0%   casual  75.3%   code  37.5%
right chunk on top:
keyword (BM25)      direct  78.1%   casual   5.6%   code 100.0%
vector              direct  55.6%   casual  48.3%   code  33.3%`;
const PY_BM25 = String.raw`# 2. How BM25 scores a word: rarity, saturation and length
k1, b, avg = 1.2, 0.75, bm25.avg
def term(tf, length, k1=1.2, b=0.75): return tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg))
print(f'average chunk {avg:.1f} words. One word, chunk of average length; the count of the word (tf) 1 to 5 gives:')
print('   BM25 k1 1.2: ' + '  '.join(f'{term(tf, avg):.2f}' for tf in range(1, 6)) + '   (levels off)   plain count: 1 2 3 4 5')
print('   tf 1 in a chunk half as long: ' + f'{term(1, avg / 2):.2f}' + f'   twice as long: {term(1, 2 * avg):.2f}' + '   (b 0.75 favours short chunks)')
for w in ('tracker', 'sync', 'files', 'e1121'):
    n = bm25.df.get(w, 0); print(f'   idf of {w!r:8} in {n:3} of {bm25.N} chunks: {np.log(1 + (bm25.N - n + 0.5) / (n + 0.5)):.2f}')
for k1_, b_ in ((1.2, 0.75), (0.5, 0.75), (2.0, 0.75), (1.2, 0.0), (1.2, 1.0)):
    m = BM25(texts, k1_, b_)
    print(f'k1 {k1_}, b {b_:4}: direct questions, right chunk on top {np.mean([top(m.scores(x["q"]), 1)[0] == x["chunk"] for x in qs if x["kind"] == "direct"]):6.1%}')`;
const OUT_BM25 = String.raw`average chunk 51.3 words. One word, chunk of average length; the count of the word (tf) 1 to 5 gives:
   BM25 k1 1.2: 1.00  1.38  1.57  1.69  1.77   (levels off)   plain count: 1 2 3 4 5
   tf 1 in a chunk half as long: 1.26   twice as long: 0.71   (b 0.75 favours short chunks)
   idf of 'tracker' in  18 of 120 chunks: 1.88
   idf of 'sync'   in  17 of 120 chunks: 1.93
   idf of 'files'  in  42 of 120 chunks: 1.05
   idf of 'e1121'  in   1 of 120 chunks: 4.39
k1 1.2, b 0.75: direct questions, right chunk on top  78.1%
k1 0.5, b 0.75: direct questions, right chunk on top  78.5%
k1 2.0, b 0.75: direct questions, right chunk on top  77.8%
k1 1.2, b  0.0: direct questions, right chunk on top  80.6%
k1 1.2, b  1.0: direct questions, right chunk on top  74.3%`;
const PY_RAW = String.raw`# 3. Adding raw scores does not work: the scales differ
x = qs[0]; sb, sd = bm25.scores(x['q']), dense.scores(x['q'])
print(f'{x["q"]!r}: BM25 scores run 0 to {sb.max():.2f}, vector scores {sd.min():.2f} to {sd.max():.2f}')
same = np.mean([top(bm25.scores(x['q']) + dense.scores(x['q']), 1)[0] == top(bm25.scores(x['q']), 1)[0] for x in qs])
print(f'BM25 + vector, raw: same top result as BM25 alone for {same:.1%} of questions')
report('raw sum, top 3', lambda q: top(bm25.scores(q) + dense.scores(q), 3))`;
const OUT_RAW = String.raw`'How many files does the sync tracker accept?': BM25 scores run 0 to 5.24, vector scores -0.06 to 0.25
BM25 + vector, raw: same top result as BM25 alone for 85.8% of questions
raw sum, top 3      direct  99.7%   casual  21.9%   code 100.0%`;
const PY_MIX = String.raw`# 4. Normalise each list, then mix with a weight alpha
def minmax(s): return (s - s.min()) / (s.max() - s.min() + 1e-9)
def mixed(q, alpha): return alpha * minmax(dense.scores(q)) + (1 - alpha) * minmax(bm25.scores(q))
print('right chunk in the top 3, by alpha (0 = keyword only, 1 = vector only):')
for alpha in (0.0, 0.3, 0.5, 0.7, 1.0):
    report(f'alpha {alpha}', lambda q: top(mixed(q, alpha), 3))`;
const OUT_MIX = String.raw`right chunk in the top 3, by alpha (0 = keyword only, 1 = vector only):
alpha 0.0           direct  99.7%   casual   9.4%   code 100.0%
alpha 0.3           direct  99.0%   casual  42.4%   code 100.0%
alpha 0.5           direct  99.0%   casual  64.6%   code 100.0%
alpha 0.7           direct  96.9%   casual  74.3%   code 100.0%
alpha 1.0           direct  84.0%   casual  75.3%   code  37.5%`;
const PY_RRF = String.raw`# 5. Reciprocal rank fusion: combine ranks, not scores
def rrf(lists, k=60, n=50):
    s = {}
    for ranked in lists:
        for r, j in enumerate(ranked[:n]): s[j] = s.get(j, 0) + 1 / (k + r + 1)
    return sorted(s, key=lambda j: -s[j])
def hybrid(q, k=60, n=50): return rrf([top(bm25.scores(q), n), top(dense.scores(q), n)], k, n)
x = qs[0]
print(f'{x["q"]!r}: BM25 rank {top(bm25.scores(x["q"]), 120).index(x["chunk"]) + 1}, vector rank '
      f'{top(dense.scores(x["q"]), 120).index(x["chunk"]) + 1}, fused rank {hybrid(x["q"]).index(x["chunk"]) + 1}')
print('right chunk in the top 3:')
for k in (1, 10, 60):
    report(f'RRF k {k}', lambda q: hybrid(q, k)[:3])`;
const OUT_RRF = String.raw`'How many files does the sync tracker accept?': BM25 rank 1, vector rank 4, fused rank 2
right chunk in the top 3:
RRF k 1             direct  97.6%   casual  60.8%   code 100.0%
RRF k 10            direct  98.6%   casual  62.8%   code  83.3%
RRF k 60            direct  98.3%   casual  56.9%   code  75.0%`;
const PY_SHAPE = String.raw`# 6. Different weights for different questions
def code_like(q): return bool(re.search(r'\b[a-z]*\d+[a-z0-9]*\b', q.lower()) and re.search(r'[a-z]\d|\d[a-z]', q.lower()))
def by_shape(q): return mixed(q, 0.1 if code_like(q) else 0.8)
def weighted_rrf(q, k=60, n=50):
    w = (2.0, 1.0) if code_like(q) else (1.0, 1.0); s = {}
    for wt, ranked in zip(w, (top(bm25.scores(q), n), top(dense.scores(q), n))):
        for r, j in enumerate(ranked): s[j] = s.get(j, 0) + wt / (k + r + 1)
    return sorted(s, key=lambda j: -s[j])
print('looks like a code:', [q for q in ('What does error E1121 mean?', 'How many files does the sync tracker accept?') if code_like(q)])
print('right chunk in the top 3:')
report('alpha 0.8 always', lambda q: top(mixed(q, 0.8), 3))
report('alpha by shape', lambda q: top(by_shape(q), 3))
report('RRF', lambda q: hybrid(q)[:3])
report('weighted RRF', lambda q: weighted_rrf(q)[:3])`;
const OUT_SHAPE = String.raw`looks like a code: ['What does error E1121 mean?']
right chunk in the top 3:
alpha 0.8 always    direct  95.1%   casual  75.7%   code  87.5%
alpha by shape      direct  95.1%   casual  75.7%   code 100.0%
RRF                 direct  98.3%   casual  56.9%   code  75.0%
weighted RRF        direct  98.3%   casual  56.9%   code  87.5%`;
const PY_SPARSE = String.raw`# 7. Sparse retrieval that knows synonyms (SPLADE-style expansion)
# Stand-in: add the known meaning of each question word (the same table the vector stand-in uses) to the BM25 query.
# SPLADE learns, for every word, which related words to add and how much weight each gets.
def expand(q): return q + ' ' + ' '.join(KNOW[w] for w in toks(q) if w in KNOW)
x = [x for x in qs if x['kind'] == 'casual'][0]
print(f'{x["q"]!r}\n   expanded: {expand(x["q"])!r}')
report('BM25', lambda q: top(bm25.scores(q), 3))
report('BM25 + expansion', lambda q: top(bm25.scores(expand(q)), 3))
report('expanded + vector', lambda q: top(0.3 * minmax(dense.scores(q)) + 0.7 * minmax(bm25.scores(expand(q))), 3))`;
const OUT_SPARSE = String.raw`'How many attachments can I add to the tracker for syncing?'
   expanded: 'How many attachments can I add to the tracker for syncing? files accepts sync'
BM25                direct  99.7%   casual   9.4%   code 100.0%
BM25 + expansion    direct  99.7%   casual  85.8%   code 100.0%
expanded + vector   direct  99.3%   casual  86.1%   code 100.0%`;
const PY_RERANK = String.raw`# 8. Hybrid search as the first stage for a reranker
# Cross-encoder stand-in from 10 Reranking: reads the question with the header and each sentence.
def words(t): return [KNOW.get(w, w) for w in toks(t) if w not in STOP]
def cross_score(q, c):
    head, body = c['text'].split(': ', 1); qw, hw = set(words(q)), set(words(head))
    best = max(len(qw & (hw | set(words(s)))) for s in re.split(r'(?<=\.) ', body))
    return 1 / (1 + np.exp(-(2.0 * len(qw & hw) + 1.5 * best - 6.0)))
def rerank(q, cands): return sorted(cands, key=lambda j: -cross_score(q, chunks[j]))
N = 10                                                   # candidates passed to the reranker
firsts = {'BM25': lambda q: top(bm25.scores(q), N), 'vector': lambda q: top(dense.scores(q), N),
          'alpha 0.8': lambda q: top(mixed(q, 0.8), N), 'RRF': lambda q: hybrid(q)[:N]}
print(f'right chunk among the {N} candidates:')
for name, first in firsts.items(): report(name, first, N)
print('after reranking those candidates, right chunk on top:')
for name, first in firsts.items(): report(name + ' + rerank', lambda q: rerank(q, first(q)), 1)`;
const OUT_RERANK = String.raw`right chunk among the 10 candidates:
BM25                direct 100.0%   casual  41.0%   code 100.0%
vector              direct  98.6%   casual  91.3%   code  75.0%
alpha 0.8           direct 100.0%   casual  94.1%   code 100.0%
RRF                 direct 100.0%   casual  92.4%   code 100.0%
after reranking those candidates, right chunk on top:
BM25 + rerank       direct 100.0%   casual  38.5%   code 100.0%
vector + rerank     direct  98.6%   casual  85.8%   code  75.0%
alpha 0.8 + rerank  direct 100.0%   casual  85.8%   code 100.0%
RRF + rerank        direct 100.0%   casual  84.7%   code 100.0%`;
const PY_N = String.raw`# 9. In a real system each index returns only its top n
def mix_lists(q, n, alpha=0.8):                         # only the returned results have scores; the rest count as 0
    s = {}
    for wt, sc in ((1 - alpha, bm25.scores(q)), (alpha, dense.scores(q))):
        ids = top(sc, n); vals = sc[ids]; lo, hi = vals.min(), vals.max()
        for j, v in zip(ids, vals): s[j] = s.get(j, 0) + wt * (v - lo) / (hi - lo + 1e-9)
    return sorted(s, key=lambda j: -s[j])
print('right chunk in the top 3:')
for n in (3, 5, 10, 50):
    report(f'alpha 0.8, n {n}', lambda q: mix_lists(q, n)[:3])
report('alpha 0.8, all 120', lambda q: top(mixed(q, 0.8), 3))
for n in (3, 5, 10, 50):
    report(f'RRF, n {n}', lambda q: hybrid(q, 60, n)[:3])`;
const OUT_N = String.raw`right chunk in the top 3:
alpha 0.8, n 3      direct  96.9%   casual  67.0%   code 100.0%
alpha 0.8, n 5      direct  91.7%   casual  75.0%   code  58.3%
alpha 0.8, n 10     direct  91.3%   casual  74.3%   code  50.0%
alpha 0.8, n 50     direct  93.8%   casual  77.4%   code  83.3%
alpha 0.8, all 120  direct  95.1%   casual  75.7%   code  87.5%
RRF, n 3            direct  97.6%   casual  51.4%   code 100.0%
RRF, n 5            direct  97.9%   casual  49.3%   code 100.0%
RRF, n 10           direct  97.9%   casual  40.3%   code  66.7%
RRF, n 50           direct  98.3%   casual  56.9%   code  75.0%`;
const PY_COMPARE = String.raw`# 10. Choosing a setup: results by question type
setups = {'BM25 only': lambda q: top(bm25.scores(q), 10), 'vector only': lambda q: top(dense.scores(q), 10),
          'hybrid, alpha by shape': lambda q: top(by_shape(q), 10), 'hybrid RRF': lambda q: hybrid(q)[:10],
          'hybrid + rerank': lambda q: rerank(q, top(by_shape(q), 10))}
for name, rank in setups.items():
    rr = [(x, rank(x['q'])) for x in qs]
    by = {kind: np.mean([hit(r, x, 1) for x, r in rr if x['kind'] == kind]) for kind in ('direct', 'casual', 'code')}
    print(f'{name:23} right on top: ' + '  '.join(f'{k} {v:6.1%}' for k, v in by.items()) + f'   all {np.mean([hit(r, x, 1) for x, r in rr]):6.1%}'
          f'   in top 3, all {np.mean([hit(r, x, 3) for x, r in rr]):6.1%}')`;
const OUT_COMPARE = String.raw`BM25 only               right on top: direct  78.1%  casual   5.6%  code 100.0%   all  44.2%   in top 3, all  56.3%
vector only             right on top: direct  55.6%  casual  48.3%  code  33.3%   all  51.2%   in top 3, all  78.0%
hybrid, alpha by shape  right on top: direct  69.1%  casual  53.1%  code 100.0%   all  62.7%   in top 3, all  86.0%
hybrid RRF              right on top: direct  74.3%  casual  22.6%  code  50.0%   all  48.5%   in top 3, all  77.5%
hybrid + rerank         right on top: direct 100.0%  casual  85.8%  code 100.0%   all  93.2%   in top 3, all  96.5%`;
const HYB_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. One BM25 term by hand
idf, tf, length, avg, k1, b = 2.0, 2, 100, 50, 1.2, 0.75
part = tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg))
print(f'P1 length factor {1 - b + b * length / avg:.3f}; term score {idf:.1f} x {part:.3f} = {idf * part:.3f}')

# P2. Min-max normalise, then mix with alpha = 0.6 (weight on the vector score)
bm = {'d1': 12.0, 'd2': 4.0, 'd3': 0.0}; vec = {'d1': 0.20, 'd2': 0.50, 'd3': 0.40}
def norm(s): lo, hi = min(s.values()), max(s.values()); return {k: round((v - lo) / (hi - lo), 3) for k, v in s.items()}
nb, nv = norm(bm), norm(vec); mix = {d: round(0.6 * nv[d] + 0.4 * nb[d], 3) for d in bm}
print(f'P2 BM25 normalised {nb}, vector normalised {nv}; mixed {mix}; top: {max(mix, key=mix.get)}')

# P3. Reciprocal rank fusion by hand, k = 60
a, v = ['d1', 'd2', 'd3'], ['d3', 'd1', 'd4']
s = {}
for ranked in (a, v):
    for r, d in enumerate(ranked): s[d] = s.get(d, 0) + 1 / (60 + r + 1)
print('P3 ' + ', '.join(f'{d} {x:.5f}' for d, x in sorted(s.items(), key=lambda t: -t[1])))

# P4. Choosing alpha for your traffic: 70% casual, 20% direct, 10% codes (top 3 from step 4)
table = {0.3: (99.0, 42.4, 100.0), 0.5: (99.0, 64.6, 100.0), 0.7: (96.9, 74.3, 100.0), 1.0: (84.0, 75.3, 37.5)}
for alpha, (d, c, e) in table.items():
    print(f'P4 alpha {alpha}: {0.2 * d + 0.7 * c + 0.1 * e:.1f}%')

# P5. Recall of the union of two candidate lists
bm25_has, vector_has, both = 0.60, 0.70, 0.40
print(f'P5 either list has it: {bm25_has + vector_has - both:.0%}')`;
const HYB_OUT_PRACTICE = String.raw`P1 length factor 1.750; term score 2.0 x 1.073 = 2.146
P2 BM25 normalised {'d1': 1.0, 'd2': 0.333, 'd3': 0.0}, vector normalised {'d1': 0.0, 'd2': 1.0, 'd3': 0.667}; mixed {'d1': 0.4, 'd2': 0.733, 'd3': 0.4}; top: d2
P3 d1 0.03252, d3 0.03227, d2 0.01613, d4 0.01587
P4 alpha 0.3: 59.5%
P4 alpha 0.5: 75.0%
P4 alpha 0.7: 81.4%
P4 alpha 1.0: 73.3%
P5 either list has it: 90%`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['keyword and vector search', PY_BLIND],
  ['how BM25 scores a word', PY_BM25],
  ['raw scores cannot be added', PY_RAW],
  ['normalise and weight', PY_MIX],
  ['reciprocal rank fusion', PY_RRF],
  ['weights by query shape', PY_SHAPE],
  ['sparse expansion', PY_SPARSE],
  ['hybrid then rerank', PY_RERANK],
  ['results per index', PY_N],
  ['comparing setups', PY_COMPARE],
  ['practice: solutions', HYB_PY_PRACTICE],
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

const HYB_QA = [
  card('1. What is hybrid search, and why use it?', 'It runs a keyword search (usually BM25) and a vector search for the same question and merges the results. The two fail in different places: keyword search misses paraphrases (casual questions 9.4% in the top 3 here), vector search blurs exact strings such as error codes, product IDs and names (37.5% for codes). Merged with a tuned weight, all three kinds of question did well: 95.1%, 75.7% and 100% (steps 1 and 6).'),
  card('2. How does BM25 score a document?', 'For each question word it multiplies an idf (rare words count more: e1121 in 1 of 120 chunks scored 4.39, files in 42 scored 1.05) by a term-frequency part that saturates (1.00, 1.38, 1.57 for 1, 2, 3 repeats with k1 1.2) and is normalised by length (b 0.75 favours shorter chunks). Then it sums over words. Defaults k1 1.2–2.0 and b 0.75 work well; tune on your data (step 2).'),
  card('3. Why can you not just add BM25 and cosine scores?', 'They are on different scales: BM25 ran 0 to 5.24 here, cosine −0.06 to 0.25, so the sum is basically BM25 (same top result for 85.8% of questions), and casual recall stayed low at 21.9% (step 3). Normalise first (min-max or z-score) and weight, or fuse ranks instead with RRF.'),
  card('4. Explain reciprocal rank fusion.', 'Each document gets the sum over lists of 1 / (k + rank), usually with k = 60, and is sorted by that. It ignores raw scores, so no normalisation or weight tuning is needed, which makes it the common default. The cost: it ignores how far ahead a result is, so a code that BM25 found with a huge margin can be outvoted; here RRF lost to a tuned weight (codes 75.0% against 100%) because BM25 was very weak on casual questions (steps 5 and 6).'),
  card('5. How do you choose the weight alpha between keyword and vector?', 'Sweep it on labelled questions that match your real traffic and weigh each question type by its share. Here 0.7 gave 96.9% direct, 74.3% casual, 100% codes; vector only (1.0) dropped codes to 37.5% (step 4). You can also change the weight by query shape, e.g. favour BM25 when the question contains a code, which took codes from 87.5% to 100% at alpha 0.8 (step 6).'),
  card('6. What is learned sparse retrieval, such as SPLADE?', 'A model that outputs a sparse vector over the vocabulary, adding related words with weights (expansion) as well as the words present, so it keeps keyword search’s exact matching and inverted-index speed while handling synonyms. Our stand-in added known meanings to the BM25 query: casual questions went from 9.4% to 85.8% with codes still at 100% (step 7). It is often used as the sparse half of hybrid search.'),
  card('7. How do hybrid search and reranking fit together?', 'Hybrid search builds a better candidate list; the reranker orders it. With 10 candidates, BM25 held the right chunk for 41.0% of casual questions, vector search for 75.0% of codes, and the hybrid list for 94.1% and 100%. Reranking the hybrid list put the right chunk first for 100% direct, 85.8% casual and 100% code questions (step 8). The reranker cannot fix what the first stage missed.'),
  card('8. How many results should each retriever return before fusion?', 'Enough that the right chunk is in at least one list, but not so many that weak results crowd in. Measure it: with alpha 0.8, codes went 100%, 58.3%, 50.0%, 83.3% for 3, 5, 10, 50 per list, because min-max normalisation over the returned list changes with its length; RRF also varied (step 9). Common choices are 20 to 100 per retriever, then fuse and rerank.'),
  card('9. How is hybrid search implemented in practice?', 'Either a database that supports both (Elasticsearch/OpenSearch, Weaviate, Qdrant, Milvus, pgvector with full-text search, Vespa) and fuses inside one query, or two systems queried in parallel and fused in your code. Run both searches at the same time so latency is the slower of the two, not the sum. Keep tokenisation, filters and deletes consistent across both indexes.'),
  card('10. How would you show that hybrid search helps?', 'Label questions by type (exact-match, paraphrase, normal) and measure each retriever and the hybrid on each type, plus overall. Here right on top overall went from 44.2% (BM25) and 51.2% (vector) to 62.7% (hybrid by shape) and 93.2% with a reranker; in the top 3, 86.0% and 96.5% (step 10). Report per type, because an average can hide a type that got worse.'),
];

const HYB_PRACTICE_CARDS = [
  card('P1. One BM25 term', 'idf 2.0, the word appears 2 times in a 100-word chunk, average chunk 50 words, k1 1.2, b 0.75. What is the length factor and the term’s score?'),
  card('P2. Normalise and mix', 'BM25: d1 12, d2 4, d3 0. Vector: d1 0.20, d2 0.50, d3 0.40. Min-max normalise each, then score 0.6 × vector + 0.4 × BM25. Which document wins?'),
  card('P3. RRF by hand', 'BM25 ranks d1, d2, d3. Vector search ranks d3, d1, d4. With k = 60, what is each document’s RRF score and the fused order?'),
  card('P4. Alpha for your traffic', 'Top 3 by alpha: 0.3 gives 99.0 / 42.4 / 100 (direct / casual / codes), 0.5 gives 99.0 / 64.6 / 100, 0.7 gives 96.9 / 74.3 / 100, 1.0 gives 84.0 / 75.3 / 37.5. Traffic is 20% direct, 70% casual, 10% codes. Which alpha is best?'),
  card('P5. Union recall', 'BM25’s top 10 has the right chunk for 60% of questions, vector’s for 70%, and both for 40%. How often does at least one list have it?'),
  card('Say it out loud', 'In one minute: “Our support search finds answers to normal questions but fails when customers paste an error code or an order number. What would you change?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-hybrid-search',
  code,
  factsTitle: 'Hybrid Search',
  factsFoot: 'Keyword search finds exact words, codes and names; vector search finds meaning. Hybrid search runs both and merges them: normalise and weight scores, or fuse ranks with RRF. Tune the weight on your own question types, consider weights by query shape, return enough results from each index, and put a reranker after it.',
  steps: [
  {
    label: 'Two blind spots',
    title: 'Keyword search and vector search fail in different places',
    kind: 'Concept',
    body: [
      '<strong>Keyword search</strong> (BM25, the engine inside Elasticsearch and most search boxes) matches the exact words of the question. <strong>Vector search</strong> matches meaning. Each has a blind spot, and they are different ones.',
      'We used the 12 help guides plus 24 error-code pages with look-alike codes (E1121, E1125…), and three kinds of question. Direct questions use the guides’ words: BM25 had the right chunk in the top 3 for <strong>99.7%</strong>, vectors 84.0%. Casual questions use other words: BM25 <strong>9.4%</strong>, vectors 75.3%. Questions about an error code: BM25 100%, vectors only <strong>37.5%</strong>.',
      'Real embedding models behave the same way with codes, product IDs, part numbers and rare names: a tokenizer splits E1121 into pieces it shares with E1125, and the model pays little attention to them. Hybrid search runs both searches and merges the results so each covers the other’s gaps.',
    ],
    example: { title: 'Which one wins', steps: [
      'Exact codes, IDs, names: keyword.',
      'Paraphrases and synonyms: vector.',
      'Words in the docs’ own terms: both.',
      'Mixed traffic: hybrid.',
    ] },
    note: { title: 'In AI', text: 'Most vector databases now offer hybrid search: Weaviate, Qdrant, Milvus, Pinecone (sparse-dense), Elasticsearch and OpenSearch, Vespa, and pgvector with Postgres full-text search.' },
    plain: [
      { term: 'BM25', means: 'The standard keyword-ranking formula.', everyday: 'Ctrl+F that knows rare words matter more.', ai: 'Sparse retrieval.' },
      { term: 'hybrid search', means: 'Running keyword and vector search together and merging.', everyday: 'Asking both a librarian and a catalogue.', ai: 'Sparse + dense.' },
      { term: 'exact match', means: 'Finding the very string typed, like E1121.', everyday: 'Searching a parcel number.', ai: 'Keyword search’s strength.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Direct, BM25 / vector', value: '99.7% / 84.0%' },
      { label: 'Casual', value: '9.4% / 75.3%' },
      { label: 'Error codes', value: '100% / 37.5%', hot: true },
      { label: 'Chunks', value: '120' },
    ],
    view: () => row(
      table({ title: 'right chunk in the top 3', cols: ['direct', 'casual', 'code'],
        rows: [['99.7%', '9.4%', '100%'], ['84.0%', '75.3%', '37.5%']], lead: (i) => ['keyword', 'vector'][i] }),
      col(codeBox(PY_BLIND, 'python', 'keyword_vs_vector.py'), output(OUT_BLIND, { title: 'Output', tone: (i) => (i === 3 || i === 6 ? 'a' : i === 2 || i === 5 ? 'b' : '') })),
    ),
  },
  {
    label: 'BM25',
    title: 'How BM25 scores a word',
    kind: 'Step',
    body: [
      'BM25 adds up one score per question word. Each is <strong>idf</strong> × a <strong>term-frequency</strong> part. idf rewards rare words: “e1121” appears in 1 of 120 chunks and scores 4.39; “files” appears in 42 and scores 1.05.',
      'The term-frequency part <strong>saturates</strong>: with k1 = 1.2, one, two and three mentions give 1.00, 1.38 and 1.57, not 1, 2 and 3, so repeating a word does not win by itself. It is also <strong>length-normalised</strong>: with b = 0.75 one mention scores 1.26 in a chunk half the average length and 0.71 in one twice as long.',
      'The defaults (k1 1.2–2.0, b 0.75) are a good start. Changing k1 hardly moved our results (77.8 to 78.5%); turning length normalisation off (b = 0) helped a little here (80.6%) because our chunks have similar lengths. Tune on your own questions only if you have them.',
    ],
    example: { title: 'BM25 for one word', steps: [
      'idf = log(1 + (N − n + 0.5) / (n + 0.5))',
      'tf part = tf·(k1+1) / (tf + k1·(1 − b + b·len/avg))',
      'score += idf × tf part',
      'Sum over the question’s words.',
    ] },
    note: { title: 'Interview tip', text: 'Be ready to explain k1 and b in one sentence each: k1 controls how fast repeated words stop adding score; b controls how much long documents are penalised. BM25 is TF-IDF with saturation and length normalisation.' },
    plain: [
      { term: 'idf', means: 'Inverse document frequency: rarer words weigh more.', everyday: 'A rare surname narrows a search.', ai: 'log of N over count.' },
      { term: 'saturation', means: 'Extra repeats adding less and less.', everyday: 'The fifth slice of cake.', ai: 'k1.' },
      { term: 'length normalisation', means: 'Scoring a word lower in long documents.', everyday: 'A name in a tweet vs in a book.', ai: 'b.' },
    ],
    lines: part(2),
    facts: [
      { label: 'idf e1121 / files', value: '4.39 / 1.05' },
      { label: 'tf 1, 2, 3', value: '1.00, 1.38, 1.57', hot: true },
      { label: 'Half / double length', value: '1.26 / 0.71' },
      { label: 'Defaults', value: 'k1 1.2, b 0.75' },
    ],
    view: () => row(
      table({ title: 'direct questions, right chunk on top', cols: ['k1', 'b', 'top 1'],
        rows: [['1.2', '0.75', '78.1%'], ['0.5', '0.75', '78.5%'], ['2.0', '0.75', '77.8%'], ['1.2', '0', '80.6%'], ['1.2', '1.0', '74.3%']], lead: (i) => ['default', '', '', '', ''][i], rowTone: (i) => (i === 3 ? 'keep' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_BM25, 'python', 'bm25.py'), output(OUT_BM25, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Raw scores',
    title: 'Why raw scores cannot be added',
    kind: 'Step',
    body: [
      'The obvious merge is to add the two scores. It does not work, because they are on different scales. For “How many files does the sync tracker accept?” BM25 scores ran from 0 to <strong>5.24</strong>, while cosine similarities ran from −0.06 to <strong>0.25</strong>.',
      'So the sum is almost pure BM25: it had the same top result as BM25 alone for <strong>85.8%</strong> of questions, and casual questions only reached 21.9% in the top 3, far below the 75.3% vector search managed by itself.',
      'BM25 scores also have no fixed range: they grow with the number of question words and their rarity, so a “good” score for one question means nothing for another. Any merge has to fix the scales first, or use ranks instead of scores.',
    ],
    example: { title: 'Two ways to merge', steps: [
      'Normalise each list, then weight (step 4).',
      'Or ignore scores, fuse ranks (step 5).',
      'Never add raw BM25 + cosine.',
      'Check results per question type.',
    ] },
    note: { title: 'In AI', text: 'Weaviate calls these relativeScoreFusion and rankedFusion; Elasticsearch offers RRF and linear retrievers; Qdrant’s Query API supports RRF and distribution-based score fusion.' },
    plain: [
      { term: 'scale', means: 'The range a score usually falls in.', everyday: 'Marks out of 10 vs out of 100.', ai: 'BM25 vs cosine.' },
      { term: 'fusion', means: 'Merging several ranked lists into one.', everyday: 'Combining two judges’ rankings.', ai: 'Score or rank fusion.' },
    ],
    lines: part(3),
    facts: [
      { label: 'BM25 range', value: '0 to 5.24' },
      { label: 'Cosine range', value: '−0.06 to 0.25' },
      { label: 'Same top as BM25', value: '85.8%', hot: true },
      { label: 'Casual, top 3', value: '21.9%' },
    ],
    view: () => row(
      table({ title: 'right chunk in the top 3', cols: ['direct', 'casual', 'code'],
        rows: [['99.7%', '9.4%', '100%'], ['84.0%', '75.3%', '37.5%'], ['99.7%', '21.9%', '100%']], lead: (i) => ['BM25', 'vector', 'raw sum'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_RAW, 'python', 'raw_sum.py'), output(OUT_RAW, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Weighted mix',
    title: 'Normalise, then mix with a weight',
    kind: 'Step',
    body: [
      '<strong>Min-max normalisation</strong> maps each list’s scores to 0–1: (score − lowest) / (highest − lowest). Then a weight <strong>α</strong> mixes them: α × vector + (1 − α) × keyword. α = 0 is pure BM25 and α = 1 pure vector search.',
      'As α rose, casual questions climbed from 9.4% to 74.3% at α 0.7 while direct questions stayed at 96.9% and codes at 100%. Pure vector search (α 1.0) gained one more point on casual questions but lost codes, down to 37.5%. One number moves the whole trade-off.',
      'Choose α on labelled questions that look like your real traffic, weighted by how common each kind is. Some systems use z-scores (subtract the mean, divide by the spread) instead of min-max, which is less sensitive to one extreme score.',
    ],
    example: { title: 'Tuning alpha', steps: [
      'Label questions by type.',
      'Sweep alpha from 0 to 1.',
      'Weight results by traffic share.',
      'Pick the best; recheck after changes.',
    ] },
    note: { title: 'Interview tip', text: 'Say which way α points in the system you name: in Weaviate α = 1 is pure vector; in other tools the weight may be on the keyword side. Then explain that the right value depends on your question mix, not a universal constant.' },
    plain: [
      { term: 'min-max', means: 'Rescaling scores so the lowest is 0 and highest 1.', everyday: 'Converting marks to percentages.', ai: 'Score normalisation.' },
      { term: 'alpha', means: 'The weight between vector and keyword scores.', everyday: 'A mixing slider.', ai: 'Hybrid weight.' },
    ],
    lines: part(4),
    facts: [
      { label: 'α 0 (BM25)', value: 'casual 9.4%' },
      { label: 'α 0.7', value: '96.9 / 74.3 / 100%', hot: true },
      { label: 'α 1 (vector)', value: 'codes 37.5%' },
      { label: 'Tune on', value: 'your traffic mix' },
    ],
    view: () => row(
      table({ title: 'right chunk in the top 3', cols: ['direct', 'casual', 'code'],
        rows: [['99.7%', '9.4%', '100%'], ['99.0%', '42.4%', '100%'], ['99.0%', '64.6%', '100%'], ['96.9%', '74.3%', '100%'], ['84.0%', '75.3%', '37.5%']], lead: (i) => ['α 0', 'α 0.3', 'α 0.5', 'α 0.7', 'α 1'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 0 || i === 4 ? 'drop' : '') }),
      col(codeBox(PY_MIX, 'python', 'weighted_mix.py'), output(OUT_MIX, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 1 || i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'RRF',
    title: 'Reciprocal rank fusion',
    kind: 'Step',
    body: [
      '<strong>Reciprocal rank fusion</strong> (RRF) ignores scores. Each document gets 1 / (k + rank) from every list it appears in, and the sums are sorted. With the usual k = 60, being first in one list is worth 1/61 and being fourth 1/64, so documents that appear high in <em>both</em> lists rise.',
      'It needs no normalisation and no weight, which is why it is the default in many databases. In our example BM25 ranked the right chunk 1st and vector search 4th; fused, it came <strong>2nd</strong>, behind a chunk both lists liked.',
      'Here RRF did worse than a tuned weight: casual questions <strong>56.9%</strong> and codes 75.0% in the top 3 at k 60, against 74.3% and 100% for α 0.7. Our BM25 is very weak on casual questions, and RRF gives its bad ranks as much say as the good vector ranks; it also ignores that BM25 found a code by a huge margin. With two retrievers of similar quality, or with no labelled data to tune α, RRF is a safe choice; with labels, compare both.',
    ],
    example: { title: 'RRF', steps: [
      'Take the top n from each list.',
      'Score = sum of 1 / (k + rank).',
      'k = 60 is the common default.',
      'Sort by the summed score.',
    ] },
    note: { title: 'In AI', text: 'RRF comes from a 2009 paper by Cormack, Clarke and Büttcher. It is used in Elasticsearch, OpenSearch, Azure AI Search, Qdrant, Weaviate and LangChain’s EnsembleRetriever.' },
    plain: [
      { term: 'RRF', means: 'Fusing lists by summing 1 / (k + rank).', everyday: 'Points for each judge’s placing.', ai: 'No tuning needed.' },
      { term: 'k (in RRF)', means: 'A constant that softens the gap between top ranks.', everyday: 'How much more first place is worth than fifth.', ai: 'Usually 60.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Example', value: 'ranks 1 and 4 → 2' },
      { label: 'RRF k 60', value: '98.3 / 56.9 / 75.0%' },
      { label: 'α 0.7', value: '96.9 / 74.3 / 100%', hot: true },
      { label: 'Needs', value: 'no tuning' },
    ],
    view: () => row(
      table({ title: 'right chunk in the top 3', cols: ['direct', 'casual', 'code'],
        rows: [['97.6%', '60.8%', '100%'], ['98.6%', '62.8%', '83.3%'], ['98.3%', '56.9%', '75.0%'], ['96.9%', '74.3%', '100%']], lead: (i) => ['RRF k 1', 'RRF k 10', 'RRF k 60', 'α 0.7'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_RRF, 'python', 'rrf.py'), output(OUT_RRF, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'By shape',
    title: 'Different weights for different questions',
    kind: 'Step',
    body: [
      'One fixed weight is a compromise. Some questions plainly need exact matching: they contain a code, an order number, a version string or a quoted phrase. A simple check on the question’s shape can move the weight towards BM25 for those and towards vectors for the rest.',
      'With α fixed at 0.8, codes reached only <strong>87.5%</strong> in the top 3. Using α 0.1 for questions that contain a letters-and-digits token and 0.8 otherwise kept direct and casual questions the same and put codes at <strong>100%</strong>. For RRF, the same idea is <strong>weighted RRF</strong>: doubling BM25’s weight for code-like questions raised codes from 75.0% to 87.5%.',
      'This is routing (10 Retrieval Strategies step 9) applied inside one search. Rules are cheap and transparent; a small classifier or an LLM can decide for messier traffic. Log which branch each question took.',
    ],
    example: { title: 'Weights by shape', steps: [
      'Detect codes, IDs, quotes.',
      'Exact-looking: weight BM25.',
      'Otherwise: weight vectors.',
      'Log and review the branch taken.',
    ] },
    note: { title: 'Interview tip', text: 'When asked how to handle product IDs or SKUs in RAG, give three answers: hybrid search, a weight or route by query shape, and a metadata filter when the ID is a field (10 Vector Databases).' },
    plain: [
      { term: 'query shape', means: 'What a question looks like: words, codes, quotes.', everyday: 'Recognising a phone number by its format.', ai: 'Picks a weight.' },
      { term: 'weighted RRF', means: 'RRF where one list’s ranks count more.', everyday: 'A head judge’s vote counting double.', ai: 'Per-list weights.' },
    ],
    lines: part(6),
    facts: [
      { label: 'α 0.8 always, codes', value: '87.5%' },
      { label: 'α by shape, codes', value: '100%', hot: true },
      { label: 'RRF → weighted RRF', value: '75.0% → 87.5%' },
      { label: 'Casual', value: 'unchanged' },
    ],
    view: () => row(
      table({ title: 'right chunk in the top 3', cols: ['direct', 'casual', 'code'],
        rows: [['95.1%', '75.7%', '87.5%'], ['95.1%', '75.7%', '100%'], ['98.3%', '56.9%', '75.0%'], ['98.3%', '56.9%', '87.5%']], lead: (i) => ['α 0.8', 'α by shape', 'RRF', 'weighted RRF'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SHAPE, 'python', 'weights_by_shape.py'), output(OUT_SHAPE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Sparse learned',
    title: 'Sparse retrieval that knows synonyms',
    kind: 'Step',
    body: [
      '<strong>Learned sparse retrieval</strong> keeps the keyword index but lets a model choose the words. SPLADE, for example, turns a text into weights over the whole vocabulary: the words present, plus related words it adds itself (“attachments” also activates “files”). The result is still searched with an inverted index, so exact codes keep working.',
      'Our stand-in adds the known meanings of the question’s words to the BM25 query. Casual questions rose from <strong>9.4%</strong> to <strong>85.8%</strong> in the top 3, direct ones stayed at 99.7% and codes at 100%. That is optimistic: the stand-in uses the same table the casual questions were written with, and a real model only knows what it learned.',
      'Learned sparse vectors are often the “sparse” half of hybrid search instead of plain BM25. Older tricks in the same spirit: synonym lists in the search engine, and expanding documents with questions they might answer (doc2query).',
    ],
    example: { title: 'Sparse options', steps: [
      'BM25: exact words only.',
      'Synonym lists: hand-made expansion.',
      'SPLADE: learned expansion and weights.',
      'All use an inverted index.',
    ] },
    note: { title: 'In AI', text: 'Elasticsearch ELSER, SPLADE models on Hugging Face, and BGE-M3 (which returns dense, sparse and multi-vector outputs) are common choices. Pinecone, Qdrant and Milvus store sparse vectors next to dense ones.' },
    plain: [
      { term: 'sparse vector', means: 'A vector over the vocabulary, mostly zeros.', everyday: 'A checklist with a few ticks.', ai: 'BM25, SPLADE.' },
      { term: 'expansion', means: 'Adding related words to a query or document.', everyday: 'Searching “sofa” also finds “couch”.', ai: 'Fixes vocabulary gaps.' },
      { term: 'inverted index', means: 'A map from each word to the documents that contain it.', everyday: 'The index at the back of a book.', ai: 'Fast keyword search.' },
    ],
    lines: part(7),
    facts: [
      { label: 'BM25, casual', value: '9.4%' },
      { label: 'BM25 + expansion', value: '85.8%', hot: true },
      { label: 'Codes', value: '100% both' },
      { label: 'Caveat', value: 'stand-in is optimistic' },
    ],
    view: () => row(
      table({ title: 'right chunk in the top 3', cols: ['direct', 'casual', 'code'],
        rows: [['99.7%', '9.4%', '100%'], ['99.7%', '85.8%', '100%'], ['99.3%', '86.1%', '100%']], lead: (i) => ['BM25', '+ expansion', '+ vector'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SPARSE, 'python', 'sparse_expansion.py'), output(OUT_SPARSE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: '+ Reranker',
    title: 'Hybrid search in front of a reranker',
    kind: 'Step',
    body: [
      'Hybrid search and reranking solve different problems. Hybrid search decides <em>which</em> chunks reach the reranker; the reranker decides their <em>order</em>. A reranker cannot recover a chunk that no first stage returned (10 Reranking step 3).',
      'With 10 candidates, BM25 held the right chunk for only <strong>41.0%</strong> of casual questions and vector search for <strong>75.0%</strong> of code questions. The hybrid list (α 0.8) held it for 100% direct, 94.1% casual and 100% codes.',
      'After reranking those 10, hybrid + rerank put the right chunk first for 100% of direct, <strong>85.8%</strong> of casual and 100% of code questions. BM25 + rerank stayed at 38.5% casual and vector + rerank at 75.0% codes: each kept the blind spot of its first stage.',
    ],
    example: { title: 'A production pipeline', steps: [
      'BM25 (or SPLADE) top 50.',
      'Vector top 50, in parallel.',
      'Fuse (weighted or RRF).',
      'Rerank the top 20–50; send 3–5.',
    ] },
    note: { title: 'In AI', text: 'This “hybrid + rerank” pipeline is what Anthropic’s contextual retrieval write-up, Cohere’s and many vendor guides recommend as a strong default for RAG.' },
    plain: [
      { term: 'candidate list', means: 'The results handed to the reranker.', everyday: 'The shortlist.', ai: 'Hybrid top N.' },
      { term: 'pipeline', means: 'Steps run one after another.', everyday: 'An assembly line.', ai: 'Retrieve, fuse, rerank.' },
    ],
    lines: part(8),
    facts: [
      { label: 'BM25 list, casual', value: '41.0%' },
      { label: 'Vector list, codes', value: '75.0%' },
      { label: 'Hybrid list', value: '100 / 94.1 / 100%' },
      { label: 'Hybrid + rerank', value: '100 / 85.8 / 100%', hot: true },
    ],
    view: () => row(
      table({ title: 'right chunk on top after reranking 10', cols: ['direct', 'casual', 'code'],
        rows: [['100%', '38.5%', '100%'], ['98.6%', '85.8%', '75.0%'], ['100%', '85.8%', '100%'], ['100%', '84.7%', '100%']], lead: (i) => ['BM25', 'vector', 'α 0.8', 'RRF'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_RERANK, 'python', 'hybrid_rerank.py'), output(OUT_RERANK, { title: 'Output', tone: (i) => (i === 8 ? 'keep' : i === 6 ? 'drop' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'How many',
    title: 'How many results each index returns',
    kind: 'Step',
    body: [
      'So far every chunk had both scores. A real database returns only the top <em>n</em> from each index, and the fusion sees nothing else. That changes the results in two ways: a chunk missing from one list gets no score from it, and min-max normalisation is computed over a shorter list, so the same raw score can map to a very different number.',
      'With α 0.8, codes in the top 3 went <strong>100%</strong>, 58.3%, 50.0% and 83.3% for n = 3, 5, 10 and 50 per index, against 87.5% when all 120 chunks were scored. RRF also moved with n: casual questions 51.4%, 49.3%, 40.3% and 56.9%. Neither curve is smooth, so do not assume “more is better”.',
      'Treat n as a parameter to measure along with α or k. Common settings return 20 to 100 per index, fuse, and pass 20 to 50 to the reranker.',
    ],
    example: { title: 'Setting n', steps: [
      'Each index returns its top n.',
      'Missing from a list: score 0.',
      'Normalise over what came back.',
      'Measure n with alpha or k.',
    ] },
    note: { title: 'In AI', text: 'In Elasticsearch’s RRF the per-list size is rank_window_size; in Qdrant it is each prefetch’s limit; LangChain’s EnsembleRetriever uses each retriever’s k. Defaults vary, so set them on purpose.' },
    plain: [
      { term: 'n per index', means: 'How many results each search returns before fusion.', everyday: 'How many names each judge shortlists.', ai: 'Prefetch limit.' },
      { term: 'normalised over the list', means: 'Min and max taken only from returned results.', everyday: 'Grading on a curve within one class.', ai: 'Depends on n.' },
    ],
    lines: part(9),
    facts: [
      { label: 'α 0.8, codes, n 3', value: '100%' },
      { label: 'n 10', value: '50.0%', hot: true },
      { label: 'All 120 scored', value: '87.5%' },
      { label: 'RRF casual, n 3–50', value: '40.3–56.9%' },
    ],
    view: () => row(
      table({ title: 'α 0.8, right chunk in the top 3', cols: ['direct', 'casual', 'code'],
        rows: [['96.9%', '67.0%', '100%'], ['91.7%', '75.0%', '58.3%'], ['91.3%', '74.3%', '50.0%'], ['93.8%', '77.4%', '83.3%'], ['95.1%', '75.7%', '87.5%']], lead: (i) => ['n 3', 'n 5', 'n 10', 'n 50', 'all'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_N, 'python', 'n_per_index.py'), output(OUT_N, { title: 'Output', tone: (i) => (i === 3 || i === 8 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Compare',
    title: 'Choosing a setup by question type',
    kind: 'Step',
    body: [
      'The last step puts the setups side by side, right chunk on top, per question type and overall. BM25 alone: <strong>44.2%</strong> overall (strong on direct and codes, 5.6% on casual). Vector alone: 51.2% (weak on codes). Hybrid with α by shape: <strong>62.7%</strong>, and 86.0% in the top 3. RRF: 48.5% here, for the reasons in step 5.',
      'Hybrid + rerank reached <strong>93.2%</strong> right on top and 96.5% in the top 3. Each stage fixed a different problem: hybrid search covered both blind spots, and the reranker sorted the candidates.',
      'Always report per question type: an overall number can rise while one type gets worse. Run the two searches in parallel so latency is the slower of the two, keep both indexes in sync when documents change, and check answer quality end to end (10 RAG Evaluation).',
    ],
    example: { title: 'Rolling out hybrid', steps: [
      'Label questions by type.',
      'Measure BM25, vector, hybrid, + rerank.',
      'Pick weights per type or shape.',
      'Monitor per type after launch.',
    ] },
    note: { title: 'Interview tip', text: 'If asked “vector search or keyword search?”, answer “both, then rerank”, and back it with the failure modes: IDs and rare names for vectors, synonyms and paraphrases for keywords.' },
    plain: [
      { term: 'per-type metrics', means: 'Results split by kind of question.', everyday: 'Grades by subject, not just the average.', ai: 'Hides nothing.' },
      { term: 'index sync', means: 'Keeping both indexes up to date together.', everyday: 'Updating the catalogue and the shelf.', ai: 'Same adds and deletes.' },
    ],
    lines: part(10),
    facts: [
      { label: 'BM25 only', value: '44.2%' },
      { label: 'Vector only', value: '51.2%' },
      { label: 'Hybrid by shape', value: '62.7%' },
      { label: 'Hybrid + rerank', value: '93.2%', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'right chunk on top', cols: ['direct', 'casual', 'code', 'all'],
          rows: [['78.1%', '5.6%', '100%', '44.2%'], ['55.6%', '48.3%', '33.3%', '51.2%'], ['69.1%', '53.1%', '100%', '62.7%'], ['74.3%', '22.6%', '50.0%', '48.5%'], ['100%', '85.8%', '100%', '93.2%']], lead: (i) => ['BM25', 'vector', 'hybrid', 'RRF', '+ rerank'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
        callout('Run keyword and vector search, normalise and weight them (or use RRF if you cannot tune), move the weight by query shape, return enough from each index, rerank the merged list, and measure per question type.', 'hot'),
      ),
      col(codeBox(PY_COMPARE, 'python', 'compare_setups.py'), output(OUT_COMPARE, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about hybrid search',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 4 and 5 come up most: why hybrid, why raw scores cannot be added, how RRF works, and how to choose the weight. Be ready to write the RRF formula and to say when RRF is the better default.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to a product: which database you would use for hybrid search, how you would handle IDs and codes, how you would tune and monitor the weight, and where the reranker goes.' },
    view: () => row(col(...HYB_QA.slice(0, 5)), col(...HYB_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is BM25; 2 is min-max mixing; 3 is RRF; 4 is choosing alpha; 5 is union recall.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a search or RAG app over your own documents and write 60 test questions: 20 in the documents’ words, 20 paraphrased, 20 with exact IDs or names. Measure BM25, vector search, hybrid with a weight sweep, RRF and hybrid plus a reranker, per question type. Pick a setup and write down why.' },
    lines: part(11),
    view: () => row(
      col(...HYB_PRACTICE_CARDS),
      col(
        codeBox(HYB_PY_PRACTICE, 'python', 'practice.py'),
        output(HYB_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
