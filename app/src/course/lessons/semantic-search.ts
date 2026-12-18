// 07 · Semantic Search: finding text by meaning. Why keyword matching
// fails, cosine similarity and normalised vectors, a labelled search set
// built from this course with whole lessons held out, recall@k / MRR / nDCG,
// BM25 from scratch, LSA vectors, a bi-encoder trained with in-batch
// negatives, hybrid search with reciprocal rank fusion, reranking (and the
// leakage trap when training a reranker), and approximate nearest neighbour
// search with an IVF index.
//
// Every output below was printed by Python 3.13 with NumPy 2.5,
// scikit-learn 1.10 and PyTorch 2.15.0 on a 4-core CPU (run, not typed).
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_PROBLEM = String.raw`# Keyword search finds shared words, not shared meaning.
import re

docs = [
    'Overfitting: the model memorises the training set and does badly on new data.',
    'Regularisation adds a penalty so weights stay small.',
    'A GPU runs thousands of simple operations at the same time.',
    'My laptop: why does the model run so slowly on the CPU?',
]
query = 'why does my model fail on unseen examples'

def words(t):
    return set(re.findall(r'[a-z]+', t.lower()))

for d in docs:
    shared = words(query) & words(d)
    print(len(shared), sorted(shared), '|', d[:45])`;
const OUT_PROBLEM = String.raw`3 ['does', 'model', 'on'] | Overfitting: the model memorises the training
0 [] | Regularisation adds a penalty so weights stay
0 [] | A GPU runs thousands of simple operations at 
5 ['does', 'model', 'my', 'on', 'why'] | My laptop: why does the model run so slowly o`;
const PY_COSINE = String.raw`# Cosine similarity: compare directions, not lengths.
import numpy as np

a = np.array([2.0, 1.0, 0.0])    # a short text about cats
b = np.array([4.0, 2.0, 0.0])    # a longer text, same topic
c = np.array([0.0, 1.0, 3.0])    # a different topic

def cosine(x, y):
    return x @ y / (np.linalg.norm(x) * np.linalg.norm(y))

print('dot     a.b', a @ b, '  a.c', a @ c)
print('cosine  a,b', round(cosine(a, b), 3), '  a,c', round(cosine(a, c), 3))

# normalise once, then a dot product IS the cosine
unit = lambda v: v / np.linalg.norm(v)
print('unit a . unit b =', round(unit(a) @ unit(b), 3))

# search = one matrix product against all stored vectors
store = np.stack([unit(a), unit(b), unit(c)])
q = unit(np.array([1.0, 0.6, 0.1]))
scores = store @ q
print('scores', scores.round(3), ' ranking', np.argsort(-scores))`;
const OUT_COSINE = String.raw`dot     a.b 10.0   a.c 1.0
cosine  a,b 1.0   a,c 0.141
unit a . unit b = 1.0
scores [0.993 0.993 0.243]  ranking [0 1 2]`;
const PY_DATA = String.raw`# A labelled search set built from this course: each step title is a query,
# the paragraphs of that step are its relevant documents.
import json, random

data = json.load(open('search.json'))
docs, queries = data['docs'], data['queries']
texts = [d['text'] for d in docs]

lessons = sorted({q['lesson'] for q in queries})
random.Random(0).shuffle(lessons)
test_lessons = set(lessons[:13])            # whole lessons held out
train_q = [q for q in queries if q['lesson'] not in test_lessons]
test_q = [q for q in queries if q['lesson'] in test_lessons]

print(f'{len(docs):,} documents (paragraphs), {len(queries)} queries')
print(f'train {len(train_q)} queries from {len(lessons) - 13} lessons, '
      f'test {len(test_q)} queries from 13 held-out lessons')
q = test_q[5]
print('query   :', q['q'])
print('relevant:', len(q['rel']), 'paragraphs, e.g.', texts[q['rel'][0]][:70] + '...')`;
const OUT_DATA = String.raw`1,339 documents (paragraphs), 452 queries
train 309 queries from 29 lessons, test 143 queries from 13 held-out lessons
query   : Padding masks: without one, the model reads the padding
relevant: 3 paragraphs, e.g. Batches pad short sequences to one length (the Tokenization lesson, st...`;
const PY_METRICS = String.raw`# Retrieval metrics by hand for one query.
import math

ranked = [12, 7, 40, 3, 99, 41, 5, 8, 2, 77]    # what the search returned
relevant = {40, 41, 50}                          # what it should return

def recall_at(k, ranked, rel):
    return len(set(ranked[:k]) & rel) / len(rel)

def mrr(ranked, rel):
    for i, d in enumerate(ranked, 1):
        if d in rel:
            return 1 / i
    return 0.0

def ndcg_at(k, ranked, rel):
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in rel)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(rel)) + 1))
    return dcg / ideal

for k in (1, 3, 5, 10):
    print(f'recall@{k:<2} {recall_at(k, ranked, relevant):.3f}')
print(f'MRR      {mrr(ranked, relevant):.3f}   (first hit at rank 3)')
print(f'nDCG@10  {ndcg_at(10, ranked, relevant):.3f}')`;
const OUT_METRICS = String.raw`recall@1  0.000
recall@3  0.333
recall@5  0.333
recall@10 0.667
MRR      0.333   (first hit at rank 3)
nDCG@10  0.402`;
const PY_BM25 = String.raw`# BM25 from scratch: the keyword baseline every search system starts with.
import re, math, time
from collections import Counter
import numpy as np

def tok(t):
    return re.findall(r'[a-z0-9]+', t.lower())

class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.tf = [Counter(tok(t)) for t in texts]
        self.len = np.array([sum(c.values()) for c in self.tf])
        self.avg = self.len.mean()
        df = Counter(w for c in self.tf for w in c)
        n = len(texts)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b
    def scores(self, query):
        s = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for w in set(tok(query)):
            if w not in self.idf: continue
            f = np.array([c[w] for c in self.tf])
            s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return s

def evaluate(score_fn, qs, ks=(1, 5, 10)):
    rec = {k: [] for k in ks}; rr = []
    for q in qs:
        rank = np.argsort(-score_fn(q['q']))
        rel = set(q['rel'])
        for k in ks:
            rec[k].append(len(set(rank[:k].tolist()) & rel) / len(rel))
        first = next(i for i, d in enumerate(rank, 1) if d in rel)
        rr.append(1 / first)
    return {**{f'R@{k}': np.mean(v) for k, v in rec.items()}, 'MRR': np.mean(rr)}

bm25 = BM25(texts)
t0 = time.perf_counter()
res = evaluate(bm25.scores, test_q)
ms = (time.perf_counter() - t0) / len(test_q) * 1000
print('BM25   ' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()), f' ({ms:.1f} ms/query)')
print('idf of "the"', round(bm25.idf['the'], 2), ' idf of "viterbi"', round(bm25.idf.get('viterbi', 0), 2))`;
const OUT_BM25 = String.raw`BM25   R@1 0.207  R@5 0.434  R@10 0.529  MRR 0.742  (1.6 ms/query)
idf of "the" 0.09  idf of "viterbi" 5.95`;
const PY_LSA = String.raw`# Dense vectors without training: TF-IDF squeezed to 256 dimensions (LSA).
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

tfidf = TfidfVectorizer(sublinear_tf=True, stop_words='english')
X = tfidf.fit_transform(texts)
svd = TruncatedSVD(256, random_state=0).fit(X)

def lsa(t):
    v = svd.transform(tfidf.transform(t if isinstance(t, list) else [t]))
    return v / np.linalg.norm(v, axis=1, keepdims=True)

doc_vecs = lsa(texts)                      # 1,339 x 256, unit length
print('doc matrix', doc_vecs.shape, f'{doc_vecs.nbytes / 1024:.0f} KiB')
res = evaluate(lambda q: doc_vecs @ lsa(q)[0], test_q)
print('LSA    ' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()))`;
const OUT_LSA = String.raw`doc matrix (1339, 256) 2678 KiB
LSA    R@1 0.178  R@5 0.387  R@10 0.490  MRR 0.655`;
const PY_BIENC = String.raw`# Train a small bi-encoder: one encoder for queries and documents, trained so a
# query lands next to its own paragraph and away from the others in the batch.
import torch, torch.nn as nn, torch.nn.functional as F, zlib
torch.manual_seed(0); rng = random.Random(0)

def feats(t, buckets=2**17):
    ws = tok(t)
    grams = [f'#{w}#'[i:i + 3] for w in ws for i in range(len(w))]
    return [zlib.crc32(x.encode()) % buckets for x in ws + grams] or [0]

class Encoder(nn.Module):
    def __init__(self, dim=256, buckets=2**17):
        super().__init__()
        self.emb = nn.EmbeddingBag(buckets, dim, mode='mean', sparse=True)
        self.proj = nn.Linear(dim, dim)
    def forward(self, batch):
        ids = [torch.tensor(feats(t)) for t in batch]
        offs = torch.tensor([0] + [len(i) for i in ids[:-1]]).cumsum(0)
        return F.normalize(self.proj(self.emb(torch.cat(ids), offs)), dim=-1)

labelled = [(q['q'], texts[d]) for q in train_q for d in q['rel']]   # training lessons only

def ict_pairs():
    # unlabelled pairs from every paragraph: one random sentence -> the rest (inverse cloze task)
    out = []
    for t in texts:
        sents = [s for s in re.split(r'(?<=[.!?]) ', t) if len(s.split()) > 4]
        if len(sents) > 1:
            i = rng.randrange(len(sents))
            out.append((sents[i], ' '.join(sents[:i] + sents[i + 1:])))
    return out
print('labelled pairs', len(labelled), ' unlabelled pairs per epoch', len(ict_pairs()))

def train_encoder(labelled, epochs=10, seed=0):
    torch.manual_seed(seed)
    enc = Encoder()
    opt_emb = torch.optim.SparseAdam(list(enc.emb.parameters()), lr=1e-2)
    opt_proj = torch.optim.Adam(enc.proj.parameters(), lr=1e-3)
    for epoch in range(epochs):
        pairs = labelled + ict_pairs(); rng.shuffle(pairs)
        for i in range(0, len(pairs) - 63, 64):
            qs, ds = zip(*pairs[i:i + 64])
            logits = enc(list(qs)) @ enc(list(ds)).T / 0.05      # 64 x 64, diagonal = right pairs
            loss = F.cross_entropy(logits, torch.arange(len(qs)))
            opt_emb.zero_grad(); opt_proj.zero_grad(); loss.backward(); opt_emb.step(); opt_proj.step()
    return enc.eval(), loss.item()

def dense_fn(enc):
    with torch.no_grad():
        D = torch.cat([enc(texts[i:i + 256]) for i in range(0, len(texts), 256)]).numpy()
    return lambda q: D @ enc([q])[0].detach().numpy()

enc, last = train_encoder(labelled)
print('last batch loss', round(last, 3))

dense = dense_fn(enc)
res = evaluate(dense, test_q)
print('bi-encoder ' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()))`;
const OUT_BIENC = String.raw`labelled pairs 914  unlabelled pairs per epoch 1270
last batch loss 0.151
bi-encoder R@1 0.157  R@5 0.343  R@10 0.434  MRR 0.593`;
const PY_HYBRID = String.raw`# Hybrid search: fuse the keyword ranking and the dense ranking (reciprocal rank fusion).
def rrf(*score_lists, k=60):
    fused = np.zeros(len(texts))
    for s in score_lists:
        rank = np.empty(len(s)); rank[np.argsort(-s)] = np.arange(1, len(s) + 1)
        fused += 1 / (k + rank)
    return fused

hybrid = lambda q: rrf(bm25.scores(q), dense(q))
for name, fn in [('BM25', bm25.scores), ('bi-encoder', dense),
                 ('BM25 + LSA', lambda q: rrf(bm25.scores(q), doc_vecs @ lsa(q)[0])),
                 ('BM25 + bi-encoder', hybrid)]:
    res = evaluate(fn, test_q)
    print(f'{name:<18}' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()))

# where does each one help? queries whose relevant paragraphs are all missing from the top 10
def misses(fn):
    return {i for i, q in enumerate(test_q) if not set(np.argsort(-fn(q['q']))[:10].tolist()) & set(q['rel'])}
mb, md = misses(bm25.scores), misses(dense)
print(f'top-10 misses: BM25 {len(mb)}, bi-encoder {len(md)}, both {len(mb & md)}')`;
const OUT_HYBRID = String.raw`BM25              R@1 0.207  R@5 0.434  R@10 0.529  MRR 0.742
bi-encoder        R@1 0.157  R@5 0.343  R@10 0.434  MRR 0.593
BM25 + LSA        R@1 0.209  R@5 0.414  R@10 0.527  MRR 0.732
BM25 + bi-encoder R@1 0.199  R@5 0.420  R@10 0.531  MRR 0.713
top-10 misses: BM25 11, bi-encoder 26, both 5`;
const PY_RERANK = String.raw`# Rerank the hybrid top 30 with a model trained on the training lessons' labels.
# Trap: the bi-encoder was trained on those same queries, so its scores on them
# look far better than they will on new queries.
from sklearn.linear_model import LogisticRegression

def pair_features(q, dense_score):
    cand = np.argsort(-rrf(bm25.scores(q), dense_score(q)))[:30]
    b, d = bm25.scores(q)[cand], dense_score(q)[cand]
    qw = set(tok(q))
    cover = [len(qw & set(tok(texts[c]))) / len(qw) for c in cand]
    return cand, np.column_stack([b / (b.max() + 1e-9), d, cover, 1 / np.arange(1, 31)])

def fit_ranker(feature_fn_for):
    Xs, ys = [], []
    for q in train_q:
        cand, X = pair_features(q['q'], feature_fn_for(q))
        Xs.append(X); ys.append(np.isin(cand, q['rel']).astype(int))
    return LogisticRegression(max_iter=1000).fit(np.vstack(Xs), np.concatenate(ys))

def rerank_with(ranker):
    def score(q):
        cand, X = pair_features(q, dense)
        s = np.full(len(texts), -1e9); s[cand] = ranker.predict_proba(X)[:, 1]
        return s
    return score

# 1) naive: training features from the bi-encoder that saw these queries
naive = fit_ranker(lambda q: dense)
# 2) honest: each training query gets scores from a bi-encoder trained without its lessons
train_lessons = sorted({q['lesson'] for q in train_q})
halves = [set(train_lessons[0::2]), set(train_lessons[1::2])]
other = {}
for h in (0, 1):
    keep = [(q['q'], texts[d]) for q in train_q if q['lesson'] not in halves[h] for d in q['rel']]
    other[h] = dense_fn(train_encoder(keep, seed=h + 1)[0])
honest = fit_ranker(lambda q: other[0] if q['lesson'] in halves[0] else other[1])

for name, rk in [('naive features ', naive), ('out-of-fold    ', honest)]:
    res = evaluate(rerank_with(rk), test_q)
    print(f'rerank, {name}' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()) + f'  weights {rk.coef_[0].round(1)}')`;
const OUT_RERANK = String.raw`rerank, naive features R@1 0.185  R@5 0.337  R@10 0.423  MRR 0.641  weights [-1.6 19.1 -1.7  2.8]
rerank, out-of-fold    R@1 0.206  R@5 0.441  R@10 0.552  MRR 0.731  weights [ 3.   3.7 -0.7  1.7]`;
const PY_ANN = String.raw`# Scale: exact search compares the query with every vector. An IVF index groups
# vectors into clusters and only searches the few nearest clusters.
from sklearn.cluster import MiniBatchKMeans
import time

g = np.random.default_rng(0)
centres = g.normal(size=(2000, 128))
base = centres[g.integers(0, 2000, 200_000)] + 0.6 * g.normal(size=(200_000, 128))
base = (base / np.linalg.norm(base, axis=1, keepdims=True)).astype(np.float32)
qs = base[g.choice(200_000, 200, replace=False)] + 0.05 * g.normal(size=(200, 128)).astype(np.float32)

def timed(fn):
    t0 = time.perf_counter(); out = fn(); return out, (time.perf_counter() - t0) / len(qs) * 1000

exact, ms_exact = timed(lambda: [np.argpartition(-(base @ q), 10)[:10] for q in qs])
print(f'exact search over 200,000 vectors: {ms_exact:.2f} ms/query')

km = MiniBatchKMeans(1024, random_state=0, n_init=1, batch_size=8192).fit(base[:50_000])
lists = km.predict(base)
members = [np.where(lists == c)[0] for c in range(1024)]
C = km.cluster_centers_.astype(np.float32)

def ivf(q, nprobe):
    ids = np.concatenate([members[c] for c in np.argsort(-(C @ q))[:nprobe]])
    scanned.append(len(ids))
    return ids[np.argsort(-(base[ids] @ q))[:10]]

for nprobe in (1, 4, 16, 64):
    scanned = []
    found, ms = timed(lambda: [ivf(q, nprobe) for q in qs])
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, exact)])
    print(f'IVF nprobe {nprobe:>2}: recall@10 {recall:.3f}, {ms:.2f} ms/query, '
          f'scans {np.mean(scanned) / len(base):.1%} of the vectors')

n, d = 1_000_000, 768
print(f'1M x 768 vectors: float32 {n * d * 4 / 1e9:.2f} GB, int8 {n * d / 1e9:.2f} GB')`;
const OUT_ANN = String.raw`exact search over 200,000 vectors: 3.46 ms/query
IVF nprobe  1: recall@10 0.865, 0.07 ms/query, scans 0.1% of the vectors
IVF nprobe  4: recall@10 0.918, 0.11 ms/query, scans 0.3% of the vectors
IVF nprobe 16: recall@10 0.963, 0.41 ms/query, scans 1.1% of the vectors
IVF nprobe 64: recall@10 1.000, 1.87 ms/query, scans 4.7% of the vectors
1M x 768 vectors: float32 3.07 GB, int8 0.77 GB`;
const SEM_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no libraries needed).
import math

# P1. recall@5 and MRR
ranked, rel = ['d4', 'd9', 'd1', 'd7', 'd2', 'd8'], {'d1', 'd2', 'd5'}
print('P1 recall@5', round(len(set(ranked[:5]) & rel) / len(rel), 3),
      ' MRR', round(1 / (ranked.index('d1') + 1), 3))

# P2. cosine
a, b = [1, 2, 2], [2, 0, 1]
dot = sum(x * y for x, y in zip(a, b))
na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
print('P2 dot', dot, ' cosine', round(dot / (na * nb), 3))

# P3. reciprocal rank fusion, k = 60
bm25_rank, dense_rank = {'A': 1, 'B': 2, 'C': 3}, {'C': 1, 'A': 2, 'B': 3}
fused = {d: 1 / (60 + bm25_rank[d]) + 1 / (60 + dense_rank[d]) for d in 'ABC'}
print('P3', {d: round(v, 5) for d, v in fused.items()}, ' order', sorted(fused, key=fused.get, reverse=True))

# P4. memory of 5 million 1,024-dim vectors
n, d = 5_000_000, 1024
print(f'P4 float32 {n * d * 4 / 1e9:.1f} GB, float16 {n * d * 2 / 1e9:.1f} GB, int8 {n * d / 1e9:.1f} GB')

# P5. nDCG@3 with one relevant doc at rank 2
print('P5 nDCG@3', round((1 / math.log2(3)) / (1 / math.log2(2)), 3))`;
const SEM_OUT_PRACTICE = String.raw`P1 recall@5 0.667  MRR 0.333
P2 dot 4  cosine 0.596
P3 {'A': 0.03252, 'B': 0.032, 'C': 0.03227}  order ['A', 'C', 'B']
P4 float32 20.5 GB, float16 10.2 GB, int8 5.1 GB
P5 nDCG@3 0.631`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['keyword matching', PY_PROBLEM],
  ['cosine similarity', PY_COSINE],
  ['a labelled search set', PY_DATA],
  ['recall@k, MRR, nDCG', PY_METRICS],
  ['BM25 from scratch', PY_BM25],
  ['LSA vectors', PY_LSA],
  ['a bi-encoder with in-batch negatives', PY_BIENC],
  ['hybrid search with RRF', PY_HYBRID],
  ['reranking and leakage', PY_RERANK],
  ['an IVF index', PY_ANN],
  ['practice: solutions', SEM_PY_PRACTICE],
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

const SEM_QA = [
  card('1. What is semantic search, and how is it different from keyword search?', 'Keyword search ranks documents by shared words; semantic search turns the query and every document into vectors and ranks by how close the vectors are, so a match can share meaning without sharing words. Keyword search can rank a wrong document first just because it shares filler words (step 1). In practice the best systems use both (step 8).'),
  card('2. Why use cosine similarity, and when is a dot product the same thing?', 'Cosine compares direction and ignores length, so a long and a short text on the same topic score alike: a and 2a have cosine 1.0 while their dot product doubles (step 2). If every vector is normalised to length 1 when you store it, the dot product is the cosine, and search becomes one matrix product.'),
  card('3. How do you evaluate a search system?', 'Build a labelled set of queries with their relevant documents, kept separate from anything you tune on (step 3). Report recall@k (how many relevant documents are in the top k), MRR (how high the first relevant one is) and nDCG@k (rewards relevant documents near the top). For RAG, recall@k of the retriever caps the quality of the answer.'),
  card('4. Explain recall@k, MRR and nDCG.', 'Recall@k: relevant found in top k over all relevant. MRR: mean of 1 / rank of the first relevant result. nDCG@k: each hit is worth 1 / log2(rank + 1), divided by the best possible score. One list with hits at ranks 3 and 6 out of 3 relevant gives recall@10 0.667, MRR 0.333, nDCG@10 0.402 (step 4).'),
  card('5. What is BM25, and why is it still used?', 'A keyword score: each shared word adds its idf (rare words count more: “viterbi” 5.95, “the” 0.09), with diminishing returns for repeats and a penalty for long documents (k1 and b). It needs no training, is fast and explainable, and it is hard to beat on exact terms such as names, codes and error messages; here it beat both dense models built from scratch (step 5).'),
  card('6. What is a bi-encoder, and how is it trained?', 'One encoder turns the query and each document into a vector separately, so document vectors can be computed once and stored. It is trained with a contrastive loss: in a batch of (query, document) pairs, each query must score its own document above the other 63 (in-batch negatives, temperature 0.05). Unlabelled pairs such as sentence-to-paragraph (inverse cloze task) add data (step 7).'),
  card('7. Bi-encoder vs cross-encoder?', 'A bi-encoder encodes query and document apart: fast, works with a vector index, but the two texts never look at each other. A cross-encoder reads query and document together through one Transformer and outputs one score: much more accurate, but it must run once per pair, so it is used to rerank the top 20 to 100 results only (step 9).'),
  card('8. What is hybrid search, and how do you combine the scores?', 'Run keyword and dense search, then fuse. Reciprocal rank fusion adds 1 / (60 + rank) from each list, so you never have to put BM25 scores and cosines on the same scale. The two methods miss different queries (11 vs 26 top-10 misses here, only 5 in common), but fusion only helps when both are reasonably good (step 8).'),
  card('9. How does approximate nearest neighbour search work?', 'Exact search compares the query with every vector. IVF clusters the vectors and searches only the nprobe nearest clusters: here recall@10 0.963 while scanning about 1% of 200,000 vectors. HNSW builds a graph and walks it. Both trade a little recall for a lot of speed; you tune nprobe or ef for the recall you need (step 10).'),
  card('10. Your semantic search returns poor results. How do you debug it?', 'Build a labelled query set first and measure recall@k for BM25 and dense separately. Look at misses: is the right chunk in the index at all, is chunking cutting answers in half, does the query use words the embedding model does not know (codes, names)? Try a stronger pretrained embedding model, add BM25 (hybrid), add a cross-encoder reranker, and check the ANN index recall against exact search.'),
];

const SEM_PRACTICE_CARDS = [
  card('P1. recall@5 and MRR', 'Ranked: d4, d9, d1, d7, d2, d8. Relevant: d1, d2, d5. Recall@5 and MRR?'),
  card('P2. Cosine by hand', 'a = [1, 2, 2], b = [2, 0, 1]. Dot product and cosine?'),
  card('P3. Reciprocal rank fusion', 'BM25 ranks A, B, C. Dense ranks C, A, B. Fuse with k = 60: final order?'),
  card('P4. Index memory', '5 million vectors of 1,024 dimensions. Memory in float32, float16 and int8?'),
  card('P5. nDCG', 'One relevant document, returned at rank 2. nDCG@3?'),
  card('Check yourself', 'P1: 0.667 and 0.333 (first hit d1 at rank 3). P2: 4 and 0.596. P3: A 0.03252, C 0.03227, B 0.03200, so A, C, B. P4: 20.5 GB, 10.2 GB, 5.1 GB. P5: 0.631.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '07-semantic-search',
  code,
  factsTitle: 'Semantic search',
  factsFoot: 'Measure first (recall@k, MRR), start from BM25, add dense vectors and fuse, rerank the top few, and check your index against exact search.',
  steps: [
  {
    label: 'The problem',
    title: 'Keyword search matches words, not meaning',
    kind: 'Concept',
    body: [
      '<strong>Semantic search</strong> finds text by meaning: “why does my model fail on unseen examples” should find the paragraph about <strong>overfitting</strong>, even though it says “does badly on new data” instead.',
      'Plain keyword matching counts shared words. Here it ranks a paragraph about a slow laptop first, because it shares five words with the query (“my”, “why”, “does”, “model”, “on”), all of them filler. The right paragraph shares only three filler words; the words that carry the meaning (fail, unseen, examples) match nothing.',
      'The fix is to turn every text into a <strong>vector</strong> (an embedding) so that texts with similar meaning get nearby vectors, then search by vector closeness. This is the retrieval step of every RAG system, and the reason vector databases exist.',
    ],
    example: { title: 'Where search shows up', steps: [
      'RAG: find the paragraphs an LLM should read before answering.',
      'Help centres: match a question to the right article.',
      'Duplicate detection: “has this ticket been reported before?”',
      'Recommendations: “more like this”.',
    ] },
    note: { title: 'Watch out', text: 'Meaning-based search is not always better. Product codes, error messages and people’s names need exact matches, which keyword search does well. Step 8 combines the two.' },
    plain: [
      { term: 'semantic search', means: 'Search that ranks by closeness in meaning.', everyday: 'A librarian who knows “car” and “vehicle” mean the same.', ai: 'The retrieval step in RAG.' },
      { term: 'embedding', means: 'A list of numbers that stands for a text’s meaning.', everyday: 'GPS coordinates for ideas.', ai: 'Vectors from an embedding model.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Wrong doc shares', value: '5 words' },
      { label: 'Right doc shares', value: '3 words' },
      { label: 'Meaning words matched', value: '0', hot: true },
      { label: 'Used in', value: 'RAG, help search' },
    ],
    view: () => row(
      table({ title: 'shared words with the query', cols: ['shared', 'relevant?'],
        rows: [['5', 'no'], ['3', 'yes'], ['0', 'no'], ['0', 'no']], lead: (i) => ['slow laptop', 'overfitting', 'regularisation', 'GPU'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_PROBLEM, 'python', 'keyword_match.py'), output(OUT_PROBLEM, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Cosine',
    title: 'Cosine similarity, and why you normalise once',
    kind: 'Concept',
    body: [
      'Two vectors are compared by the angle between them. <strong>Cosine similarity</strong> = a · b / (|a| |b|): 1 for the same direction, 0 for unrelated, −1 for opposite. Vector b is a doubled: their <strong>dot product</strong> is 10, but the cosine is <strong>1.0</strong>, because they point the same way. A long and a short text on the same topic should score alike.',
      'If every vector is divided by its length when it is stored (<strong>normalised</strong> to length 1), the dot product of two stored vectors is the cosine. Searching is then one matrix product: all stored vectors times the query vector, then take the highest scores.',
      'Some embedding models are trained for dot product without normalising, and longer vectors then mean “more relevant”. Use the measure the model card says, and the same one in your vector database.',
    ],
    example: { title: 'Cosine of [1, 2, 2] and [2, 0, 1]', steps: [
      'Dot product: 2 + 0 + 2 = 4.',
      'Lengths: 3 and √5 ≈ 2.236.',
      'Cosine: 4 / 6.708 = 0.596.',
      'Same as practice 2.',
    ] },
    note: { title: 'In AI', text: 'OpenAI’s and most sentence-transformers embedding models return vectors already normalised to length 1, so dot product, cosine and (for ranking) Euclidean distance all give the same order.' },
    plain: [
      { term: 'cosine similarity', means: 'How closely two vectors point the same way.', everyday: 'Two arrows on a map aimed at the same town.', ai: 'The usual score for embeddings.' },
      { term: 'normalise', means: 'Scale a vector to length 1.', everyday: 'Compare directions, not distances.', ai: 'Done once, at indexing time.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Dot a·b', value: '10.0' },
      { label: 'Cosine a,b', value: '1.0', hot: true },
      { label: 'Cosine a,c', value: '0.141' },
      { label: 'Search', value: 'one matrix product' },
    ],
    view: () => row(
      table({ title: 'same topic, different length', cols: ['dot', 'cosine'],
        rows: [['10.0', '1.000'], ['1.0', '0.141']], lead: (i) => ['a with b (b = 2a)', 'a with c'][i] }),
      col(codeBox(PY_COSINE, 'python', 'cosine.py'), output(OUT_COSINE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Test set',
    title: 'A labelled query set, with whole lessons held out',
    kind: 'Step',
    body: [
      'You cannot improve search you do not measure, and measuring needs <strong>queries with known answers</strong>. This lesson builds one from the course itself: each step title is a query and that step’s paragraphs are its relevant documents. That gives 452 queries over 1,339 paragraphs, about 3 relevant paragraphs per query.',
      'Anything trained (step 7) or tuned (step 9) only sees queries from 29 lessons. The test uses 143 queries from <strong>13 other lessons</strong>, held out whole. Splitting by lesson, not at random, is the same lesson as splitting by source in Text Classification: nearby queries from the same lesson share words and would flatter the score.',
      'In a real project, write 50 to 200 queries the way users really ask, and mark which chunks answer each. An LLM can draft questions from your documents, but a person should check them; this set is what every later change is judged against.',
    ],
    example: { title: 'One test query', steps: [
      'Query: “Padding masks: without one, the model reads the padding”.',
      'Relevant: 3 paragraphs from that step.',
      'Searched over: all 1,339 paragraphs.',
      'Scored with: recall@k and MRR (next step).',
    ] },
    note: { title: 'Watch out', text: 'Step titles share many words with their own paragraphs, so this set favours keyword search. Real user questions often use different words from the documents, which is where dense search earns its place.' },
    plain: [
      { term: 'relevance labels', means: 'Which documents answer which query.', everyday: 'An answer key.', ai: 'qrels in IR, golden sets in RAG.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Documents', value: '1,339' },
      { label: 'Queries', value: '452' },
      { label: 'Test queries', value: '143 (13 lessons)', hot: true },
      { label: 'Relevant per query', value: 'about 3' },
    ],
    view: () => row(
      table({ title: 'the split', cols: ['queries', 'lessons'],
        rows: [['309', '29'], ['143', '13']], lead: (i) => ['train / tune', 'test'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_DATA, 'python', 'search_set.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Metrics',
    title: 'recall@k, MRR and nDCG by hand',
    kind: 'Concept',
    body: [
      '<strong>Recall@k</strong>: of the relevant documents, how many are in the top k. With hits at ranks 3 and 6 and 3 relevant in total: recall@3 0.333, recall@10 <strong>0.667</strong>. For RAG this is the number that matters most, because the LLM only sees the top k.',
      '<strong>MRR</strong> (mean reciprocal rank): 1 / rank of the first relevant result, averaged over queries. First hit at rank 3 → <strong>0.333</strong>. Good when one right answer is enough.',
      '<strong>nDCG@k</strong>: each hit earns 1 / log2(rank + 1), so rank 1 earns 1.0 and rank 3 earns 0.5; divide by the best possible score. Here <strong>0.402</strong>. It rewards putting all the relevant ones near the top and can use graded labels (very relevant vs somewhat).',
    ],
    example: { title: 'When there are 3 relevant documents', steps: [
      'Recall@1 can be at most 1/3.',
      'On this test set, recall@1 can reach at most 0.338.',
      'So compare recall@5 and @10, and MRR.',
      'Always compare systems on the same queries.',
    ] },
    note: { title: 'In AI', text: 'Public benchmarks such as BEIR and MTEB’s retrieval tasks report nDCG@10; RAG tools (Ragas, TruLens) add “context recall” and “context precision”, which are the same ideas judged by an LLM.' },
    plain: [
      { term: 'recall@k', means: 'Share of relevant documents found in the top k.', everyday: 'How many right answers made the shortlist.', ai: 'Retriever quality for RAG.' },
      { term: 'MRR', means: 'Average of 1 / rank of the first right answer.', everyday: 'How far down you scroll.', ai: 'QA and search ranking.' },
    ],
    lines: part(4),
    facts: [
      { label: 'recall@3', value: '0.333' },
      { label: 'recall@10', value: '0.667' },
      { label: 'MRR', value: '0.333', hot: true },
      { label: 'nDCG@10', value: '0.402' },
    ],
    view: () => row(
      table({ title: 'one ranked list (relevant: 40, 41, 50)', cols: ['doc', 'relevant?'],
        rows: [['12', ''], ['7', ''], ['40', 'yes'], ['3', ''], ['99', ''], ['41', 'yes']], lead: (i) => `rank ${i + 1}`, rowTone: (i) => (i === 2 || i === 5 ? 'keep' : '') }),
      col(codeBox(PY_METRICS, 'python', 'metrics.py'), output(OUT_METRICS, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'BM25',
    title: 'BM25: the keyword baseline to beat',
    kind: 'Step',
    body: [
      '<strong>BM25</strong> scores a document by adding, for each query word it contains, the word’s <strong>idf</strong> (rare words count more: “viterbi” 5.95, “the” 0.09) times a term-frequency part that grows with repeats but levels off (k1 = 1.5) and is lowered for long documents (b = 0.75).',
      'On the 143 held-out queries it scores MRR <strong>0.742</strong>, recall@10 0.529, in about 1.5 ms per query in plain Python. It needs no training and no GPU, and you can explain every score.',
      'Every search project should start with BM25 and keep it as the number to beat. In Postgres, Elasticsearch and OpenSearch it is built in, and many vector databases offer it next to vector search.',
    ],
    example: { title: 'BM25 for one word', steps: [
      'idf: log(1 + (N − df + 0.5) / (df + 0.5)).',
      'tf part: f (k1 + 1) / (f + k1 (1 − b + b · len / avglen)).',
      'Score = sum over query words of idf × tf part.',
      'Rank documents by score.',
    ] },
    note: { title: 'Watch out', text: 'BM25 only knows the words it sees: “car” never matches “vehicle”, and typos miss. Stemming (“training” → “train”) helps a little; dense vectors help more.' },
    plain: [
      { term: 'idf', means: 'Inverse document frequency: how rare a word is.', everyday: 'A rare word tells you more than “the”.', ai: 'TF-IDF and BM25 weights.' },
      { term: 'BM25', means: 'A keyword ranking formula with idf and length rules.', everyday: 'A smarter word count.', ai: 'Elasticsearch’s default ranking.' },
    ],
    lines: part(5),
    facts: [
      { label: 'MRR', value: '0.742', hot: true },
      { label: 'Recall@10', value: '0.529' },
      { label: 'Time', value: 'about 1.5 ms/query' },
      { label: 'Training', value: 'none' },
    ],
    view: () => row(
      table({ title: 'BM25 on held-out lessons', cols: ['score'],
        rows: [['0.207'], ['0.434'], ['0.529'], ['0.742']], lead: (i) => ['recall@1', 'recall@5', 'recall@10', 'MRR'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_BM25, 'python', 'bm25.py'), output(OUT_BM25, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'LSA',
    title: 'Dense vectors without training: LSA',
    kind: 'Step',
    body: [
      'The oldest way to get dense vectors: build a TF-IDF matrix (documents × words) and squeeze it to 256 dimensions with a truncated SVD. Words that appear in the same documents end up in the same directions, so a text can match related words it does not contain. This is <strong>latent semantic analysis</strong> (LSA).',
      'It stores 1,339 × 256 numbers (about 2.6 MB in float64, half in float32) and scores MRR <strong>0.655</strong>: below BM25. Squeezing loses the exact words that matter most on this set, and the directions come from co-occurrence in a small corpus, not from understanding.',
      'LSA is worth knowing as the idea behind embeddings (the SVD route from the Word Embeddings lesson) and as a quick baseline, but modern systems use trained embedding models.',
    ],
    example: { title: 'LSA in three moves', steps: [
      'TF-IDF matrix of all documents.',
      'TruncatedSVD to 256 dimensions.',
      'Normalise, then search by dot product.',
      'A query goes through the same two transforms.',
    ] },
    note: { title: 'In AI', text: 'Dense retrieval became better than BM25 only with models trained on very large sets of (question, passage) pairs, starting with DPR in 2020. Today’s embedding models (OpenAI text-embedding-3, Cohere, BGE, E5) are trained on hundreds of millions of pairs.' },
    plain: [
      { term: 'LSA', means: 'Dense vectors from an SVD of the TF-IDF matrix.', everyday: 'Grouping words that keep appearing together.', ai: 'A pre-neural embedding method.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Dimensions', value: '256' },
      { label: 'MRR', value: '0.655', hot: true },
      { label: 'BM25 MRR', value: '0.742' },
      { label: 'Training', value: 'one SVD' },
    ],
    view: () => row(
      table({ title: 'MRR on held-out lessons', cols: ['MRR'],
        rows: [['0.742'], ['0.655']], lead: (i) => ['BM25', 'LSA'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_LSA, 'python', 'lsa.py'), output(OUT_LSA, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Bi-encoder',
    title: 'Training a bi-encoder with in-batch negatives',
    kind: 'Step',
    body: [
      'A <strong>bi-encoder</strong> encodes the query and each document separately with the same network, so document vectors are computed once and stored. Here the encoder is small (hashed words and character trigrams, averaged, then a linear layer, normalised), so it runs on a CPU in seconds.',
      'Training uses a <strong>contrastive loss</strong>: in a batch of 64 (query, document) pairs, score every query against every document (a 64 × 64 matrix, divided by a temperature of 0.05) and apply cross-entropy so each query picks its own document. The other 63 documents are free <strong>in-batch negatives</strong>. Data: 914 labelled pairs from training lessons, plus 1,270 unlabelled pairs per epoch (a random sentence and the rest of its paragraph, the <strong>inverse cloze task</strong>).',
      'Result on held-out lessons: MRR <strong>0.593</strong>, below BM25 and LSA. That is the honest result for a dense model trained from scratch on 2,000 pairs. Pretrained embedding models start from a language model and millions of pairs, which is why in practice you download one and fine-tune it only if you have thousands of your own pairs.',
    ],
    example: { title: 'One training step', steps: [
      'Encode 64 queries and their 64 documents.',
      'Score matrix: queries × documents / 0.05.',
      'Cross-entropy with the right document on the diagonal.',
      'Update the shared encoder.',
    ] },
    note: { title: 'In AI', text: 'This is the same loss as sentence-transformers’ MultipleNegativesRankingLoss and CLIP’s image-text training. Bigger batches give more negatives and usually better models; “hard negatives” (similar but wrong documents) help more still.' },
    plain: [
      { term: 'bi-encoder', means: 'Encodes query and document separately into vectors.', everyday: 'Filing every book once, then matching questions to the files.', ai: 'Embedding models, DPR.' },
      { term: 'in-batch negatives', means: 'Using the other documents in the batch as wrong answers.', everyday: 'Pick your partner out of the whole room.', ai: 'InfoNCE / MNR loss.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Labelled pairs', value: '914' },
      { label: 'Unlabelled pairs / epoch', value: '1,270' },
      { label: 'Batch, temperature', value: '64, 0.05' },
      { label: 'MRR', value: '0.593', hot: true },
    ],
    view: () => row(
      table({ title: 'MRR on held-out lessons', cols: ['MRR'],
        rows: [['0.742'], ['0.655'], ['0.593']], lead: (i) => ['BM25', 'LSA', 'bi-encoder (from scratch)'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_BIENC, 'python', 'bi_encoder.py'), output(OUT_BIENC, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Hybrid',
    title: 'Hybrid search: fuse the two rankings',
    kind: 'Step',
    body: [
      'Keyword and dense search fail on different queries. Of the 143 test queries, BM25 has no relevant paragraph in its top 10 for <strong>11</strong>, the bi-encoder for <strong>26</strong>, and only <strong>5</strong> are missed by both. So for 6 queries the dense model finds what BM25 misses.',
      '<strong>Reciprocal rank fusion</strong> (RRF) combines rankings without comparing raw scores: each document gets 1 / (60 + rank) from each list, summed. BM25 scores and cosines live on different scales, and RRF only uses positions, so it needs no tuning.',
      'Here fusion gives recall@10 <strong>0.531</strong> (BM25 alone 0.529) but MRR 0.713 (BM25 0.742): the weak dense model pulls some wrong paragraphs up. Hybrid pays off when both sides are good; with a strong pretrained embedding model, it usually beats either alone on public benchmarks.',
    ],
    example: { title: 'RRF for one document', steps: [
      'BM25 rank 1 → 1/61 = 0.01639.',
      'Dense rank 2 → 1/62 = 0.01613.',
      'Fused score 0.03252.',
      'Sort by fused score (practice 3).',
    ] },
    note: { title: 'In AI', text: 'Elasticsearch, OpenSearch, Weaviate, Qdrant and pgvector setups all offer hybrid search, usually with RRF or a weighted sum of normalised scores. Section 10 (RAG) goes deeper into hybrid search and reranking.' },
    plain: [
      { term: 'hybrid search', means: 'Combining keyword and vector search.', everyday: 'Asking two experts and merging their lists.', ai: 'BM25 + embeddings.' },
      { term: 'RRF', means: 'Reciprocal rank fusion: add 1 / (60 + rank) from each list.', everyday: 'Combine rankings by position, not points.', ai: 'The default fusion in many search engines.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Top-10 misses, BM25', value: '11' },
      { label: 'Top-10 misses, dense', value: '26' },
      { label: 'Missed by both', value: '5', hot: true },
      { label: 'Hybrid recall@10', value: '0.531' },
    ],
    view: () => row(
      table({ title: 'held-out lessons', cols: ['recall@10', 'MRR'],
        rows: [['0.529', '0.742'], ['0.434', '0.593'], ['0.527', '0.732'], ['0.531', '0.713']], lead: (i) => ['BM25', 'bi-encoder', 'BM25 + LSA', 'BM25 + bi-encoder'][i] }),
      col(codeBox(PY_HYBRID, 'python', 'hybrid_rrf.py'), output(OUT_HYBRID, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Rerank',
    title: 'Reranking the top 30, and the leakage trap',
    kind: 'Step',
    body: [
      'A two-stage system first retrieves a few dozen candidates quickly, then <strong>reranks</strong> them with a slower, better model. Here the reranker is a logistic regression over pair features (BM25 score, bi-encoder score, share of query words in the paragraph, first-stage rank), trained on the training lessons’ labels.',
      'Trained naively it makes things worse: MRR <strong>0.641</strong>. Its weights show why: it trusts the bi-encoder score (weight 19.1), because the bi-encoder was trained on those same training queries and looks nearly perfect on them. This is <strong>leakage</strong> between two stages. Fix: give each training query bi-encoder scores from a model trained <strong>without its lessons</strong> (two halves, out-of-fold). Then the weights are balanced and the reranker gets the best recall of the lesson: recall@10 <strong>0.552</strong>, MRR 0.731.',
      'In production the reranker is usually a <strong>cross-encoder</strong>: one Transformer reads the query and the paragraph together and outputs a relevance score. It is much more accurate than a bi-encoder because the two texts attend to each other, but it must run once per pair, so it only sees the top 20 to 100.',
    ],
    example: { title: 'Two stages', steps: [
      'Stage 1: BM25 + vectors → top 30, a few ms.',
      'Stage 2: cross-encoder scores 30 pairs.',
      'Return the top 5 to the user or the LLM.',
      'Train stage 2 on data stage 1 did not fit.',
    ] },
    note: { title: 'Watch out', text: 'The same trap appears whenever one model’s output is a feature for another (stacking): always compute training features out-of-fold, or the second model learns to trust a feature that is only that good on training data.' },
    plain: [
      { term: 'reranker', means: 'A second model that re-orders the top results.', everyday: 'A shortlist, then interviews.', ai: 'Cross-encoders, Cohere Rerank.' },
      { term: 'cross-encoder', means: 'A model that reads query and document together.', everyday: 'Reading the question and the answer side by side.', ai: 'ms-marco MiniLM, BGE reranker.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Naive reranker MRR', value: '0.641' },
      { label: 'Its bi-encoder weight', value: '19.1' },
      { label: 'Out-of-fold MRR', value: '0.731' },
      { label: 'Out-of-fold recall@10', value: '0.552', hot: true },
    ],
    view: () => row(
      table({ title: 'held-out lessons', cols: ['recall@10', 'MRR'],
        rows: [['0.531', '0.713'], ['0.423', '0.641'], ['0.552', '0.731']], lead: (i) => ['hybrid, no rerank', 'rerank, naive features', 'rerank, out-of-fold'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_RERANK, 'python', 'rerank.py'), output(OUT_RERANK, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Scale',
    title: 'Searching millions of vectors: approximate nearest neighbours',
    kind: 'Step',
    body: [
      'Exact search multiplies the query by every stored vector: about 3 ms for 200,000 vectors of 128 numbers here, and it grows linearly. An <strong>IVF index</strong> (inverted file) clusters the vectors with k-means (1,024 clusters) and, for a query, searches only the <strong>nprobe</strong> nearest clusters.',
      'With nprobe 16 it found <strong>96.3%</strong> of the true top 10 while scanning about 1.1% of the vectors; nprobe 64 found all of them. That is the trade every vector database makes: a little recall for a lot of speed. <strong>HNSW</strong> (a graph you walk from neighbour to neighbour) is the other common index; its knob is ef.',
      'Memory adds up quickly: 1 million vectors of 768 numbers is 3.07 GB in float32, 0.77 GB in int8. Quantising vectors (int8, binary, product quantisation) and choosing smaller embedding sizes are the usual answers, covered with vector databases in sections 10 and 13.',
    ],
    example: { title: 'Choosing an index', steps: [
      'Under about 100,000 vectors: exact search is fine.',
      'Up to tens of millions: HNSW or IVF.',
      'Tune nprobe / ef against exact search on your queries.',
      'Watch memory: count × dimensions × bytes.',
    ] },
    note: { title: 'Watch out', text: 'An ANN index can quietly lose recall after many inserts and deletes or when filters remove most candidates. Re-measure index recall against exact search on a sample of real queries from time to time.' },
    plain: [
      { term: 'ANN', means: 'Approximate nearest neighbour search.', everyday: 'Only checking the shelves near the right section.', ai: 'FAISS, HNSW, IVF.' },
      { term: 'nprobe', means: 'How many clusters an IVF index searches.', everyday: 'How many shelves you check.', ai: 'The recall vs speed knob.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Exact', value: 'about 3 ms/query' },
      { label: 'IVF nprobe 16 recall', value: '0.963', hot: true },
      { label: 'Vectors scanned', value: 'about 1.1%' },
      { label: '1M × 768 float32', value: '3.07 GB' },
    ],
    view: () => row(
      col(
        table({ title: 'IVF, 1,024 clusters, 200,000 vectors', cols: ['recall@10', 'scanned'],
          rows: [['0.865', '0.1%'], ['0.918', '0.3%'], ['0.963', '1.1%'], ['1.000', '4.7%']], lead: (i) => `nprobe ${[1, 4, 16, 64][i]}`, rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('Measure first, start from BM25, add vectors, rerank the top few, and check the index against exact search.', 'hot'),
      ),
      col(codeBox(PY_ANN, 'python', 'ivf_index.py'), output(OUT_ANN, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about semantic search',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 6, 7 and 8 come up most: how to evaluate search, how a bi-encoder is trained, bi-encoder vs cross-encoder, and hybrid search. Be ready to compute recall@k and MRR for a ranked list on a whiteboard (practice 1).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Whenever you describe a search or RAG system, start with how you will measure it (a labelled query set and recall@k) and say that BM25 is your baseline. Interviewers notice when a candidate measures before choosing tools.' },
    view: () => row(col(...SEM_QA.slice(0, 5)), col(...SEM_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only the math module.',
      'Exercises 1, 3 and 5 are the scoring questions you will meet in interviews; 4 is the sizing question for a vector database.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Change the bi-encoder in step 7: add hard negatives (for each query, a high-BM25 paragraph from another step) to every batch. Does its MRR pass LSA’s 0.655, and does the hybrid in step 8 then beat BM25?' },
    lines: part(11),
    view: () => row(
      col(...SEM_PRACTICE_CARDS),
      col(
        codeBox(SEM_PY_PRACTICE, 'python', 'practice.py'),
        output(SEM_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
