// 10 · Embeddings: text embedding models for RAG, trained and tested for
// real at toy scale. What an embedding is, pooling token states into one
// vector, contrastive training with in-batch and hard negatives, cosine
// versus dot product, Matryoshka dimensions, int8 and binary quantization,
// chunk length and truncation, domain shift and fine-tuning, choosing a
// model on your own questions, and using an embedding API. 07 Word
// Embeddings covers word vectors, 07 Semantic Search covers search metrics
// and indexes, and 09 Multimodal AI covers InfoNCE and temperature.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// NumPy 2.5 on a 4-core CPU (run, not typed). The texts are a made-up
// help-desk language built in code: 1,000 requests, each an action on an
// object in a situation, every idea with 3 synonyms. The encoder is a
// 2-layer transformer trained from scratch, so nothing is downloaded and no
// API is called. Timings vary by run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_EMBED = String.raw`# 1. What a text embedding is: one vector per text, close vectors for close meanings
import random, time, math, re, json
from collections import Counter
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); random.seed(0); torch.set_num_threads(4)

# A toy help-desk language: each request is an action on an object in a situation, and every idea has 3 synonyms
ACT = [['cancel', 'stop', 'end'], ['change', 'update', 'modify'], ['export', 'download', 'save'], ['share', 'send', 'forward'],
       ['delete', 'remove', 'erase'], ['restore', 'recover', 'undo'], ['find', 'search', 'locate'], ['lock', 'protect', 'secure'],
       ['copy', 'duplicate', 'clone'], ['rename', 'retitle', 'relabel']]
OBJ = [['note', 'memo', 'entry'], ['notebook', 'journal', 'folder'], ['account', 'profile', 'login'], ['invoice', 'receipt', 'statement'],
       ['password', 'passcode', 'pin'], ['photo', 'image', 'picture'], ['plan', 'subscription', 'membership'], ['team', 'group', 'workspace'],
       ['file', 'attachment', 'document'], ['tag', 'label', 'category']]
SIT = [['phone', 'mobile', 'android'], ['laptop', 'computer', 'desktop'], ['offline', 'disconnected', 'unplugged'], ['today', 'now', 'immediately'],
       ['yearly', 'annual', 'annually'], ['public', 'shared', 'open'], ['old', 'archived', 'previous'], ['large', 'huge', 'big'],
       ['private', 'encrypted', 'secret'], ['email', 'mail', 'inbox']]
Q_T = ['how do i {a} my {o} {s}', 'can i {a} a {o} {s}', '{a} {o} {s}', 'i want to {a} the {o} {s} please', 'steps to {a} {o} {s}']
D_T = ['to {a} a {o} {s} open settings then choose the option', 'you can {a} any {o} {s} from the menu',
       'guide : {a} your {o} {s} in three steps']
INTENTS = [(a, o, s) for a in range(10) for o in range(10) for s in range(10)]
random.shuffle(INTENTS); TRAIN, TEST = INTENTS[:800], INTENTS[800:]

def say(intent, templates, syn=None, rng=random):         # syn=None: random synonyms
    a, o, s = intent; pick = lambda g: g[syn] if syn is not None else rng.choice(g)
    return rng.choice(templates).format(a=pick(ACT[a]), o=pick(OBJ[o]), s=pick(SIT[s]))

WORDS = sorted({w for t in Q_T + D_T for w in t.split() if '{' not in w} | {w for g in ACT + OBJ + SIT for w in g})
VOCAB = {w: i + 3 for i, w in enumerate(WORDS)}; VOCAB.update({'[PAD]': 0, '[CLS]': 1, '[UNK]': 2}); MAXLEN = 48
def encode_ids(texts, maxlen=MAXLEN):
    rows = [[1] + [VOCAB.get(w, 2) for w in t.split()][:maxlen - 1] for t in texts]
    L = max(map(len, rows)); return torch.tensor([r + [0] * (L - len(r)) for r in rows])

class Encoder(nn.Module):                     # tokens -> transformer -> pooling -> one vector
    def __init__(self, pool="mean", d=64, maxlen=128):
        super().__init__(); self.pool = pool
        self.tok = nn.Embedding(len(VOCAB), d, padding_idx=0); self.pos = nn.Embedding(maxlen, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
    def token_states(self, ids):
        pad = ids == 0
        return self.tr(self.tok(ids) + self.pos.weight[:ids.shape[1]], src_key_padding_mask=pad), pad
    def forward(self, ids, pool=None):
        h, pad = self.token_states(ids); pool = pool or self.pool; keep = (~pad).unsqueeze(-1).float()
        if pool == 'cls': return h[:, 0]
        if pool == 'mean': return (h * keep).sum(1) / keep.sum(1)
        if pool == 'mean_no_mask': return h.mean(1)            # a common bug: padding counted as words
        if pool == 'sum': return (h * keep).sum(1)
        if pool == 'max': return h.masked_fill(pad.unsqueeze(-1), -1e4).max(1).values

def mix(text, rng, p=0.25):
    if rng.random() > p: return text
    parts = [text] + [say(rng.choice(INTENTS), D_T, rng=rng) for _ in range(rng.randint(1, 2))]
    rng.shuffle(parts); return ' . '.join(parts)

def train(pool='mean', steps=1500, batch=64, hard=False, intents=TRAIN, model=None, seed=0, temp=0.05, mrl=None):
    torch.manual_seed(seed); rng = random.Random(seed)
    model = model or Encoder(pool); opt = torch.optim.AdamW(model.parameters(), 1e-3)
    for _ in range(steps):
        group = rng.sample(intents, batch)
        a = [say(i, Q_T + D_T, rng=rng) for i in group]; b = [say(i, Q_T + D_T, rng=rng) for i in group]
        b = [mix(t, rng) for t in b]                # a quarter of the passages also hold other topics (step 7)
        if hard:                                  # a hard negative: same action and object, another situation
            b += [say((i[0], i[1], rng.choice([s for s in range(10) if s != i[2]])), Q_T + D_T, rng=rng) for i in group]
        ea, eb = model(encode_ids(a)), model(encode_ids(b))
        dims = mrl or [ea.shape[1]]
        loss = 0
        for d in dims:                            # Matryoshka: the same loss on the first d numbers (step 5)
            x, y = F.normalize(ea[:, :d], dim=-1), F.normalize(eb[:, :d], dim=-1)
            logits = x @ y.T / temp; target = torch.arange(len(group))
            loss = loss + F.cross_entropy(logits, target) + F.cross_entropy(logits[:, :len(group)].T, target)
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()

DOCS = [say(i, D_T, syn=0, rng=random.Random(k)) for k, i in enumerate(TRAIN + TEST)]   # 1,000 help articles
QUERIES = [(say(i, Q_T, rng=random.Random(k)), 800 + n) for n, i in enumerate(TEST) for k in (n, n + 999)]

@torch.no_grad()
def embed(model, texts, pool=None, maxlen=MAXLEN, norm=True):
    out = torch.cat([model(encode_ids(texts[i:i + 256], maxlen), pool) for i in range(0, len(texts), 256)])
    return F.normalize(out, dim=-1) if norm else out

def recall(model, k=1, pool=None, docs=DOCS, queries=QUERIES, doc_vecs=None, q_vecs=None):
    D = embed(model, docs, pool) if doc_vecs is None else doc_vecs
    Q = embed(model, [q for q, _ in queries], pool) if q_vecs is None else q_vecs
    top = (Q @ D.T).topk(k, dim=1).indices
    return sum(g in t for (q, g), t in zip(queries, top.tolist())) / len(queries)

t = time.time(); base = train('mean'); train_s = time.time() - t
print(f'{len(DOCS):,} articles, {len(QUERIES)} test questions on 200 held-out articles; trained in {train_s:.0f} s')
q = QUERIES[0][0]; v = embed(base, [q])[0]
print(f'"{q}" -> {v.shape[0]} numbers, length {v.norm():.2f}: [{", ".join(f"{x:.2f}" for x in v[:5])}, ...]')
sims = (embed(base, DOCS) @ v); top = sims.topk(3)
for s_, i in zip(top.values, top.indices): print(f'  {s_:.3f}  {DOCS[i]}')
kw = lambda q, d: len(set(q.split()) & set(d.split()) - {'a', 'my', 'the', 'to', 'i', 'do', 'how', 'can', 'please', 'you', 'your', 'any'})
kw_hit = sum(max(range(len(DOCS)), key=lambda j: kw(q, DOCS[j])) == g for q, g in QUERIES) / len(QUERIES)
print(f'top-1 right: shared words {kw_hit:.1%}, embeddings {recall(base):.1%} (top-5 {recall(base, 5):.1%})')`;
const OUT_EMBED = String.raw`1,000 articles, 400 test questions on 200 held-out articles; trained in 37 s
"i want to search the tag archived please" -> 64 numbers, length 1.00: [0.11, -0.20, -0.16, 0.11, -0.02, ...]
  0.948  guide : find your tag old in three steps
  0.794  you can find any tag offline from the menu
  0.787  you can find any tag laptop from the menu
top-1 right: shared words 3.5%, embeddings 100.0% (top-5 100.0%)`;
const PY_POOLING = String.raw`# 2. Pooling: from one vector per token to one vector per text
small = {}
for pool in ('cls', 'mean', 'max'):                  # same model and data, 300 training steps, only the pooling differs
    small[pool] = train(pool, steps=300)
    print(f'{pool:5} pooling: top-1 right {recall(small[pool]):.1%}')
h, pad = small['mean'].token_states(encode_ids(['find my tag old', 'you can find any tag old from the menu']))
print(f'token states: {tuple(h.shape)} (texts, tokens incl. [CLS] and padding, numbers); first text has {int((~pad[0]).sum())} real tokens')
print(f'mean pooling that also averages the padding: {recall(small["mean"], pool="mean_no_mask"):.1%} (was {recall(small["mean"]):.1%})')`;
const OUT_POOLING = String.raw`cls   pooling: top-1 right 98.2%
mean  pooling: top-1 right 97.8%
max   pooling: top-1 right 96.5%
token states: (2, 10, 64) (texts, tokens incl. [CLS] and padding, numbers); first text has 5 real tokens
mean pooling that also averages the padding: 89.0% (was 97.8%)`;
const PY_TRAINING = String.raw`# 3. Training: contrastive pairs, in-batch negatives and hard negatives
runs = [('untrained', dict(steps=0)), ('batch 8, 1,600 steps', dict(steps=1600, batch=8)),
        ('batch 64, 200 steps', dict(steps=200, batch=64)), ('batch 64 + hard negatives', dict(steps=200, batch=64, hard=True))]
for name, kw in runs:                                 # each run sees the same 12,800 pairs (except untrained)
    t = time.time(); m = train('mean', **kw)
    print(f'{name:26} negatives per pair {max(kw.get("batch", 64) * (2 if kw.get("hard") else 1) - 1, 0) if kw["steps"] else 0:3}'
          f'   top-1 {recall(m):6.1%}   top-5 {recall(m, 5):6.1%}   {time.time() - t:4.1f} s')`;
const OUT_TRAINING = String.raw`untrained                  negatives per pair   0   top-1   2.2%   top-5   6.5%    0.1 s
batch 8, 1,600 steps       negatives per pair   7   top-1  82.0%   top-5  99.0%   12.7 s
batch 64, 200 steps        negatives per pair  63   top-1  93.8%   top-5  99.8%    4.6 s
batch 64 + hard negatives  negatives per pair 127   top-1  95.2%   top-5 100.0%    6.5 s`;
const PY_SIMILARITY = String.raw`# 4. Similarity: cosine, dot product and distance
D_raw = embed(base, DOCS, norm=False); Q_raw = embed(base, [q for q, _ in QUERIES], norm=False)
gold = torch.tensor([g for _, g in QUERIES])
D_n, Q_n = F.normalize(D_raw, dim=-1), F.normalize(Q_raw, dim=-1)
by_cos = (Q_n @ D_n.T).argmax(1); by_dot = (Q_raw @ D_raw.T).argmax(1); by_l2 = torch.cdist(Q_n, D_n).argmin(1)
norms = D_raw.norm(dim=1)
print(f'raw vector lengths: {norms.min():.2f} to {norms.max():.2f}')
print(f'cosine        top-1 {(by_cos == gold).float().mean():.1%}')
print(f'dot, raw      top-1 {(by_dot == gold).float().mean():.1%}   the most-returned article wins {Counter(by_dot.tolist()).most_common(1)[0][1]} questions')
print(f'distance, normalised: same ranking as cosine for every question: {bool((by_l2 == by_cos).all())}')
a, b = Q_n[0], D_n[gold[0]]
print(f'check: |a-b|^2 = {((a - b) ** 2).sum():.4f} and 2 - 2 cos = {2 - 2 * (a @ b):.4f}')`;
const OUT_SIMILARITY = String.raw`raw vector lengths: 3.02 to 5.08
cosine        top-1 100.0%
dot, raw      top-1 92.3%   the most-returned article wins 4 questions
distance, normalised: same ranking as cosine for every question: True
check: |a-b|^2 = 0.1034 and 2 - 2 cos = 0.1034`;
const PY_DIMS = String.raw`# 5. Dimensions: shorter vectors, and Matryoshka training that keeps them good
mrl = train('mean', mrl=[4, 8, 16, 32, 64])          # the contrastive loss on the first 4, 8, 16, 32 and 64 numbers
for d in (4, 8, 16, 32, 64):
    row = []
    for m in (base, mrl):
        Dv = F.normalize(embed(m, DOCS)[:, :d], dim=-1); Qv = F.normalize(embed(m, [q for q, _ in QUERIES])[:, :d], dim=-1)
        row.append(recall(m, doc_vecs=Dv, q_vecs=Qv))
    print(f'first {d:2} numbers ({d * 4:3} bytes): normal model {row[0]:6.1%}   Matryoshka model {row[1]:6.1%}')`;
const OUT_DIMS = String.raw`first  4 numbers ( 16 bytes): normal model   6.5%   Matryoshka model  40.8%
first  8 numbers ( 32 bytes): normal model  52.5%   Matryoshka model  99.0%
first 16 numbers ( 64 bytes): normal model  95.5%   Matryoshka model 100.0%
first 32 numbers (128 bytes): normal model 100.0%   Matryoshka model 100.0%
first 64 numbers (256 bytes): normal model 100.0%   Matryoshka model 100.0%`;
const PY_QUANT = String.raw`# 6. Quantization: float32, int8 and binary vectors
Dq = embed(base, DOCS); Qq = embed(base, [q for q, _ in QUERIES])
scale = Dq.abs().max(0).values / 127                  # one scale per dimension
D8 = torch.round(Dq / scale).clamp(-127, 127).to(torch.int8)
Db, Qb = Dq > 0, Qq > 0                                # one bit per number: is it positive?
hamming = (Qb[:, None, :] != Db[None, :, :]).sum(-1)
top20 = hamming.topk(20, largest=False).indices        # cheap first pass, then rescore 20 with full vectors
rescored = torch.stack([c[(Qq[i] @ Dq[c].T).argmax()] for i, c in enumerate(top20)])
rows = [('float32', Qq @ Dq.T, 4 * 64), ('int8', Qq @ (D8.float() * scale).T, 64), ('binary', -hamming.float(), 8)]
for name, scores, size in rows:
    print(f'{name:22} {size:3} bytes a vector   top-1 {(scores.argmax(1) == gold).float().mean():6.1%}')
print(f'{"binary + rescore top 20":22} {8:3} bytes a vector   top-1 {(rescored == gold).float().mean():6.1%} (keeps float32 on disk for rescoring)')
for dims in (1024, 3072):
    print(f'10 million x {dims}-d: float32 {10e6 * dims * 4 / 1e9:5.1f} GB, int8 {10e6 * dims / 1e9:5.1f} GB, binary {10e6 * dims / 8 / 1e9:4.2f} GB')`;
const OUT_QUANT = String.raw`float32                256 bytes a vector   top-1 100.0%
int8                    64 bytes a vector   top-1 100.0%
binary                   8 bytes a vector   top-1  88.5%
binary + rescore top 20   8 bytes a vector   top-1 100.0% (keeps float32 on disk for rescoring)
10 million x 1024-d: float32  41.0 GB, int8  10.2 GB, binary 1.28 GB
10 million x 3072-d: float32 122.9 GB, int8  30.7 GB, binary 3.84 GB`;
const PY_LENGTH = String.raw`# 7. Length: one vector per chunk blurs mixed topics, and the model cuts long text
rng = random.Random(5)
for k in (1, 2, 3):                                   # every article glued to k-1 random other articles
    docs_k = []
    for n in range(len(DOCS)):
        parts = [DOCS[n]] + [say(rng.choice(INTENTS), D_T, rng=rng) for _ in range(k - 1)]; rng.shuffle(parts)
        docs_k.append(' . '.join(parts))
    S = embed(base, [q for q, _ in QUERIES]) @ embed(base, docs_k).T
    print(f'{k} topic(s) per chunk: similarity to the right chunk {S[torch.arange(len(gold)), gold].mean():.3f}'
          f'   top-1 {(S.argmax(1) == gold).float().mean():6.1%}   top-5 {(S.topk(5).indices == gold[:, None]).any(1).float().mean():6.1%}')
tail = [' . '.join([say(rng.choice(INTENTS), D_T, rng=rng), say(rng.choice(INTENTS), D_T, rng=rng), d]) for d in DOCS]
for maxlen in (48, 16):                               # the right article is last in a 3-topic chunk of about 30 tokens
    print(f'max length {maxlen:2} tokens, answer at the end: top-5 {recall(base, 5, docs=tail, doc_vecs=embed(base, tail, maxlen=maxlen)):6.1%}')`;
const OUT_LENGTH = String.raw`1 topic(s) per chunk: similarity to the right chunk 0.930   top-1 100.0%   top-5 100.0%
2 topic(s) per chunk: similarity to the right chunk 0.701   top-1  23.5%   top-5  54.0%
3 topic(s) per chunk: similarity to the right chunk 0.619   top-1  12.3%   top-5  33.3%
max length 48 tokens, answer at the end: top-5  37.0%
max length 16 tokens, answer at the end: top-5   1.0%`;
const PY_DOMAIN = String.raw`# 8. Domain shift: a model is only as good as the words it was trained on
import copy
dom_a = [i for i in TRAIN if i[0] < 5]; dom_b = [i for i in TRAIN if i[0] >= 5]   # actions 0-4 vs 5-9
qa_ = [(q, g) for q, g in QUERIES if (TRAIN + TEST)[g][0] < 5]; qb_ = [(q, g) for q, g in QUERIES if (TRAIN + TEST)[g][0] >= 5]
general = train('mean', intents=dom_a)
print(f'trained on actions 0-4 only: their questions {recall(general, queries=qa_):6.1%}, new actions {recall(general, queries=qb_):6.1%}')
for n, steps in ((20, 100), (100, 300)):              # fine-tune on a few in-domain pairs, mixed with old ones
    mix_ = random.Random(1).sample(dom_b, n) + random.Random(2).sample(dom_a, n)
    tuned = train('mean', intents=mix_, model=copy.deepcopy(general).train(), steps=steps, batch=min(64, 2 * n))
    print(f'fine-tuned on {n:3} new intents, {steps} steps: old {recall(tuned, queries=qa_):6.1%}, new {recall(tuned, queries=qb_):6.1%}')`;
const OUT_DOMAIN = String.raw`trained on actions 0-4 only: their questions 100.0%, new actions  36.7%
fine-tuned on  20 new intents, 100 steps: old  99.5%, new  56.4%
fine-tuned on 100 new intents, 300 steps: old 100.0%, new  90.4%`;
const PY_CHOOSE = String.raw`# 9. Choosing a model: test candidates on your own questions, then weigh cost
def mrr(Q, D):
    ranks = (Q @ D.T).argsort(1, descending=True); pos = (ranks == gold[:, None]).float().argmax(1)
    return (1 / (pos + 1)).mean().item()
qs = [q for q, _ in QUERIES]
cands = []
for name, m, d in [('A: 64-d float32', base, 64), ('B: Matryoshka 16-d', mrl, 16), ('C: Matryoshka 8-d', mrl, 8),
                   ('D: small model, 300 steps', small['mean'], 64)]:
    t = time.time(); Dv = F.normalize(embed(m, DOCS)[:, :d], dim=-1); ms = (time.time() - t) * 1000
    Qv = F.normalize(embed(m, qs)[:, :d], dim=-1)
    cands.append((name, recall(m, doc_vecs=Dv, q_vecs=Qv), recall(m, 5, doc_vecs=Dv, q_vecs=Qv), mrr(Qv, Dv), d * 4, ms))
for name, r1, r5, m_, b, ms in cands:
    print(f'{name:26} top-1 {r1:6.1%}  top-5 {r5:6.1%}  MRR {m_:.3f}  {b:3} bytes  embed 1,000 docs {ms:4.0f} ms')
ok = [c for c in cands if c[1] >= 0.98]
print('rule "top-1 at least 98%, then fewest bytes" picks:', min(ok, key=lambda c: c[4])[0])`;
const OUT_CHOOSE = String.raw`A: 64-d float32            top-1 100.0%  top-5 100.0%  MRR 1.000  256 bytes  embed 1,000 docs   18 ms
B: Matryoshka 16-d         top-1 100.0%  top-5 100.0%  MRR 1.000   64 bytes  embed 1,000 docs   17 ms
C: Matryoshka 8-d          top-1  99.0%  top-5 100.0%  MRR 0.995   32 bytes  embed 1,000 docs   17 ms
D: small model, 300 steps  top-1  97.8%  top-5  99.5%  MRR 0.985  256 bytes  embed 1,000 docs   18 ms
rule "top-1 at least 98%, then fewest bytes" picks: C: Matryoshka 8-d`;
const PY_API = String.raw`# 10. Using an embedding API: same model for queries and documents, batching and cost
other = train('mean', seed=1)                          # same recipe and data, another random start: a "new model version"
print(f'old model on its own index {recall(base):.1%}; new model on its own index {recall(other):.1%}')
print(f'queries from the new model against the old index: {recall(base, doc_vecs=embed(base, DOCS), q_vecs=embed(other, [q for q, _ in QUERIES])):.1%}'
      f'  (chance {1 / len(DOCS):.1%})')
request = {'model': 'your-embedding-model', 'input': ['how do i export my notebook offline', 'can i share a photo now'],
           'input_type': 'query', 'dimensions': 256}     # field names differ by provider; check its docs
print('request:', json.dumps(request))
chunks_n, tok_per, batch_n, price = 2_000_000, 300, 128, 0.02   # example price: dollars per million tokens
print(f'{chunks_n:,} chunks x {tok_per} tokens = {chunks_n * tok_per / 1e6:,.0f} M tokens -> {chunks_n * tok_per / 1e6 * price:,.2f} dollars; '
      f'{-(-chunks_n // batch_n):,} requests of {batch_n} instead of {chunks_n:,} single ones')`;
const OUT_API = String.raw`old model on its own index 100.0%; new model on its own index 100.0%
queries from the new model against the old index: 0.5%  (chance 0.1%)
request: {"model": "your-embedding-model", "input": ["how do i export my notebook offline", "can i share a photo now"], "input_type": "query", "dimensions": 256}
2,000,000 chunks x 300 tokens = 600 M tokens -> 12.00 dollars; 15,625 requests of 128 instead of 2,000,000 single ones`;
const EMB_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Cosine, dot product and distance by hand
a, b = [1, 2, 2], [2, 1, 2]
dot = sum(x * y for x, y in zip(a, b)); na = sum(x * x for x in a) ** 0.5; nb = sum(x * x for x in b) ** 0.5
cos = dot / (na * nb); un_a = [x / na for x in a]; un_b = [x / nb for x in b]
dist2 = sum((x - y) ** 2 for x, y in zip(un_a, un_b))
print(f'P1 dot {dot}, lengths {na:.0f} and {nb:.0f}, cosine {cos:.3f}; after normalising, squared distance {dist2:.3f} = 2 - 2 x {cos:.3f}')

# P2. Storage for 5 million chunks
n = 5_000_000
for name, dims, bytes_per in [('1536-d float32', 1536, 4), ('1536-d int8', 1536, 1), ('1536-d binary', 1536, 1 / 8), ('256-d float32 (Matryoshka)', 256, 4)]:
    print(f'P2 {name:27} {n * dims * bytes_per / 1e9:6.2f} GB')

# P3. Mean pooling with and without the padding mask
tokens = [[2.0, 0.0], [4.0, 2.0], [0.0, 0.0], [0.0, 0.0]]      # 2 real tokens, then 2 padding rows
mask = [1, 1, 0, 0]
with_mask = [sum(t[d] * m for t, m in zip(tokens, mask)) / sum(mask) for d in range(2)]
no_mask = [sum(t[d] for t in tokens) / len(tokens) for d in range(2)]
print(f'P3 masked mean {with_mask}, unmasked mean {no_mask} (half the size, and it changes with padding length)')

# P4. Embedding a corpus through an API
chunks, toks, price = 1_200_000, 400, 0.13               # example price: dollars per million tokens
batch, per_minute = 100, 3_000                           # inputs per request, requests per minute allowed
requests = -(-chunks // batch)
print(f'P4 {chunks * toks / 1e6:,.0f} M tokens = {chunks * toks / 1e6 * price:,.2f} dollars; {requests:,} requests take {requests / per_minute:.1f} minutes at the limit')

# P5. Recall@k and MRR from the rank of the right document (1 = first)
ranks = [1, 3, 1, 2, 8, 1, 1, 5]
print('P5 ' + ', '.join(f'recall@{k} = {sum(r <= k for r in ranks) / len(ranks):.3f}' for k in (1, 3, 5))
      + f', MRR = {sum(1 / r for r in ranks) / len(ranks):.3f}')`;
const EMB_OUT_PRACTICE = String.raw`P1 dot 8, lengths 3 and 3, cosine 0.889; after normalising, squared distance 0.222 = 2 - 2 x 0.889
P2 1536-d float32               30.72 GB
P2 1536-d int8                   7.68 GB
P2 1536-d binary                 0.96 GB
P2 256-d float32 (Matryoshka)    5.12 GB
P3 masked mean [3.0, 1.0], unmasked mean [1.5, 0.5] (half the size, and it changes with padding length)
P4 480 M tokens = 62.40 dollars; 12,000 requests take 4.0 minutes at the limit
P5 recall@1 = 0.500, recall@3 = 0.750, recall@5 = 0.875, MRR = 0.645`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['what a text embedding is', PY_EMBED],
  ['pooling', PY_POOLING],
  ['training with negatives', PY_TRAINING],
  ['cosine, dot and distance', PY_SIMILARITY],
  ['Matryoshka dimensions', PY_DIMS],
  ['int8 and binary', PY_QUANT],
  ['chunk length and truncation', PY_LENGTH],
  ['domain shift and fine-tuning', PY_DOMAIN],
  ['choosing a model', PY_CHOOSE],
  ['embedding API, batching and cost', PY_API],
  ['practice: solutions', EMB_PY_PRACTICE],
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

const EMB_QA = [
  card('1. What is a text embedding, and why does RAG use them?', 'A fixed-length list of numbers (for example 384, 768, 1024 or 3072) that an embedding model computes for a piece of text, so that texts with similar meaning get vectors pointing the same way. RAG embeds every chunk once, embeds each question, and returns the chunks with the highest cosine similarity. Unlike keyword search it matches synonyms: in our toy help desk, shared words found the right article 3.5% of the time and embeddings 100% (step 1).'),
  card('2. How does a transformer turn a sentence into one vector?', 'It produces one vector per token, then pools them: the [CLS] token (BERT-style), the mean of the real tokens (Sentence-BERT, E5, most open models), max pooling, or the last token for decoder-based embedders. Mean pooling must ignore padding; counting it dropped us from 97.8% to 89.0% (step 2). Whatever pooling the model was trained with is the one to use.'),
  card('3. How are embedding models trained?', 'Contrastively on pairs that should match (question and answer, title and body, paraphrases), with the InfoNCE loss: pull each pair together and push apart the other items in the batch (in-batch negatives). Larger batches give more negatives per pair, and hard negatives (similar but wrong) teach fine distinctions. Same number of pairs: batch 8 gave 82.0% top-1, batch 64 gave 93.8%, plus hard negatives 95.2% (step 3). 09 Multimodal AI covers InfoNCE and temperature.'),
  card('4. Cosine similarity, dot product or Euclidean distance: which should you use?', 'Use what the model was trained for, usually cosine. If vectors are normalised to length 1, all three give the same ranking (|a − b|² = 2 − 2 cos), so normalise once and use the fast dot product. On raw vectors, dot product favours long vectors: our top-1 fell from 100% to 92.3% (step 4).'),
  card('5. How many dimensions should an embedding have?', 'More dimensions can hold more detail but cost memory and search time. Matryoshka representation learning trains the first d numbers to work on their own, so you can cut 1024-d vectors to 256-d with little loss. Our normal model kept 52.5% at 8 numbers; the Matryoshka model kept 99.0% (step 5). Many APIs expose this as a dimensions setting.'),
  card('6. What is embedding quantization?', 'Storing each number in fewer bits: int8 (4× smaller) or binary, one bit per number (32× smaller). int8 usually loses almost nothing (100% to 100% here). Binary lost more (88.5%), but a binary first pass plus rescoring the top 20 with full vectors got back to 100% (step 6). 10 million 1024-d vectors are 41 GB as float32 and 1.28 GB as binary.'),
  card('7. Why does chunk length matter for embeddings?', 'One chunk gets one vector, so a chunk about several topics matches each of them weakly: similarity to the right chunk fell from 0.930 with one topic to 0.619 with three (step 7). And every model has a maximum input length; text past it is cut off silently, so an answer at the end of a long chunk disappeared (top-5 37.0% at 48 tokens, 1.0% at 16). 10 Chunking Strategies covers sizes and overlap.'),
  card('8. How do you choose an embedding model?', 'Shortlist from MTEB (the Massive Text Embedding Benchmark), filtered by language, max length, size, licence, price and whether you can host it. Then test the shortlist on 50–200 of your own questions with the right chunks marked, measure recall@k and MRR, and pick the cheapest that clears your bar. Our rule picked a Matryoshka model at 8 numbers: 99.0% top-1 at 32 bytes (step 9). Benchmark scores do not transfer to every domain.'),
  card('9. When should you fine-tune an embedding model?', 'When your domain has words or meanings the model never learned: product names, codes, legal or medical terms. Our model trained on half the actions scored 36.7% on the other half; fine-tuning on 100 in-domain intents mixed with old data reached 90.4% without losing the old ones (step 8). Get pairs from real queries and clicks, or generate questions for your chunks with an LLM.'),
  card('10. What happens if you change the embedding model?', 'You must re-embed every document. Vectors from two models live in different spaces, even with the same size and training recipe: queries from a second model against the first model’s index found the right article 0.5% of the time, about chance (step 10). Store the model name and version with every vector and use the same model and settings for queries and documents.'),
];

const EMB_PRACTICE_CARDS = [
  card('P1. Cosine by hand', 'a = [1, 2, 2], b = [2, 1, 2]. Work out the dot product, both lengths and the cosine. Normalise both and show that the squared distance equals 2 − 2 cos.'),
  card('P2. Storage', 'How much memory do 5 million chunks need as 1536-d float32, int8 and binary, and as 256-d float32 after a Matryoshka cut?'),
  card('P3. Masked mean pooling', 'Token vectors [2, 0], [4, 2] and two padding rows [0, 0]. Compute the mean with the padding mask and without it. Why is the unmasked one a bug?'),
  card('P4. Embedding through an API', '1.2 million chunks of 400 tokens at an example price of 0.13 dollars per million tokens, 100 inputs per request and 3,000 requests a minute. What does it cost, and how long does it take?'),
  card('P5. Recall@k and MRR', 'The right document came at ranks 1, 3, 1, 2, 8, 1, 1, 5 for eight questions. Find recall@1, @3, @5 and MRR.'),
  card('Say it out loud', 'In one minute: “How would you pick an embedding model for a RAG system on our company documents, and how would you know it is working?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-embeddings',
  code,
  factsTitle: 'Embeddings',
  factsFoot: 'An embedding model turns a text into one vector so that similar meanings point the same way. It pools token states, is trained contrastively, and is compared with cosine. Dimensions and quantization trade quality for memory, chunk length decides what one vector can hold, and a model must be tested on your own questions and never mixed with another.',
  steps: [
  {
    label: 'Embedding',
    title: 'One vector per text, close vectors for close meanings',
    kind: 'Concept',
    body: [
      'A <strong>text embedding</strong> is a list of numbers, often 384, 768, 1,024 or 3,072 of them, that an <strong>embedding model</strong> computes for a sentence or a chunk. The model is trained so that texts with similar meaning get vectors that point the same way. In RAG you embed every chunk once, store the vectors, embed each question, and fetch the chunks whose vectors are most similar.',
      'Our toy language is a help desk: 1,000 requests, each an <strong>action</strong> on an <strong>object</strong> in a <strong>situation</strong> (“export my notebook offline”), with three synonyms for every idea. Articles use one set of words and questions use others, so keyword matching fails: counting shared words found the right article <strong>3.5%</strong> of the time. A small transformer trained as an embedding model found it <strong>100%</strong> of the time on 200 articles it never trained on.',
      'The question “i want to search the tag archived please” became 64 numbers of length 1.00, and its nearest article was “guide : find your tag old in three steps” at similarity 0.948: different words, same meaning. 07 Word Embeddings covered vectors for single words; this lesson is about vectors for whole texts.',
    ],
    example: { title: 'Embeddings in RAG', steps: [
      'Embed every chunk once; store the vectors.',
      'Embed the question with the same model.',
      'Find the nearest chunk vectors.',
      'Send those chunks to the LLM.',
    ] },
    note: { title: 'In AI', text: 'Common text embedding models: OpenAI text-embedding-3, Cohere Embed, Voyage, Google Gemini embeddings, and open models such as BGE, E5, GTE, Nomic, Jina and Qwen3-Embedding, run with the sentence-transformers library.' },
    plain: [
      { term: 'embedding', means: 'A fixed-length list of numbers that stands for the meaning of a text.', everyday: 'GPS coordinates for an idea.', ai: 'One vector per chunk.' },
      { term: 'embedding model', means: 'A network trained to produce embeddings.', everyday: 'A librarian who shelves books by topic.', ai: 'A bi-encoder.' },
      { term: 'similarity', means: 'How close two vectors point, usually cosine, from −1 to 1.', everyday: 'How alike two descriptions sound.', ai: 'Search score.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Vector', value: '64 numbers, length 1' },
      { label: 'Shared words', value: '3.5% right' },
      { label: 'Embeddings', value: '100% right', hot: true },
      { label: 'Training time', value: 'about 37 s on CPU' },
    ],
    view: () => row(
      table({ title: '400 questions, 1,000 articles', cols: ['top-1 right'],
        rows: [['3.5%'], ['100%']], lead: (i) => ['shared words', 'embeddings'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_EMBED, 'python', 'embedding.py'), output(OUT_EMBED, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Pooling',
    title: 'Pooling: from token vectors to one vector',
    kind: 'Step',
    body: [
      'A transformer gives you <strong>one vector per token</strong>: our two texts came out as a block of 2 × 10 × 64 (texts, tokens including [CLS] and padding, numbers). A search index needs <strong>one vector per text</strong>, so the model <strong>pools</strong> them.',
      'Three common ways: take the <strong>[CLS]</strong> token’s vector (BERT style), take the <strong>mean</strong> of the real tokens (Sentence-BERT, E5 and most open models), or take the <strong>max</strong> of each number. Decoder-based embedders often use the <strong>last token</strong>. With the same model and 300 training steps, [CLS] scored 98.2%, mean 97.8% and max 96.5%: all workable once trained.',
      'The classic bug is mean pooling that also averages the <strong>padding</strong>. Short texts in a batch get padded to the longest one, so their vectors shrink and shift depending on what else was in the batch. It cost us almost 9 points: <strong>89.0%</strong> instead of 97.8%. Always use the pooling the model was trained with; libraries like sentence-transformers store it in the model’s config.',
    ],
    example: { title: 'Pooling choices', steps: [
      '[CLS]: the first token’s vector.',
      'Mean: average of real tokens (mask padding).',
      'Max: largest value of each number.',
      'Last token: for decoder-based embedders.',
    ] },
    note: { title: 'Interview tip', text: 'If asked why embeddings from your own code differ from the library’s, check three things: the pooling method, the padding mask, and whether the library normalises the output. Then check the instruction prefix (step 9 and 10).' },
    plain: [
      { term: 'pooling', means: 'Combining many token vectors into one.', everyday: 'Summing up a meeting in one sentence.', ai: 'CLS, mean, max, last.' },
      { term: 'padding', means: 'Filler tokens that make texts in a batch the same length.', everyday: 'Packing paper in a box so items do not move.', ai: 'Must be masked.' },
    ],
    lines: part(2),
    facts: [
      { label: '[CLS] pooling', value: '98.2%' },
      { label: 'Mean pooling', value: '97.8%' },
      { label: 'Max pooling', value: '96.5%' },
      { label: 'Mean without mask', value: '89.0%', hot: true },
    ],
    view: () => row(
      table({ title: '300 training steps each', cols: ['top-1 right'],
        rows: [['98.2%'], ['97.8%'], ['96.5%'], ['89.0%']], lead: (i) => ['[CLS]', 'mean', 'max', 'mean counting padding'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_POOLING, 'python', 'pooling.py'), output(OUT_POOLING, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Training',
    title: 'Training: pairs, in-batch negatives and hard negatives',
    kind: 'Step',
    body: [
      'Embedding models learn from <strong>pairs that should match</strong>: a question and its answer, a title and its body, two paraphrases. The loss (InfoNCE, see 09 Multimodal AI) pulls each pair together and pushes the pair away from every other text in the batch. Those other texts are free <strong>in-batch negatives</strong>, so a bigger batch gives each pair more to compare against.',
      'An untrained model scored 2.2%. With the same 12,800 training pairs, <strong>batch 8</strong> (7 negatives per pair) reached <strong>82.0%</strong> and <strong>batch 64</strong> (63 negatives) reached <strong>93.8%</strong>. Adding a <strong>hard negative</strong> to each pair, a request with the same action and object but another situation, gave <strong>95.2%</strong>: hard negatives teach the fine differences that random negatives rarely show.',
      'Real models are trained this way at scale: first on hundreds of millions of weak pairs from the web, then on smaller sets of labelled pairs with mined hard negatives. A trap with hard negatives: some “negatives” are actually correct answers (false negatives), which teaches the model the wrong thing, so they are filtered with a stronger model.',
    ],
    example: { title: 'A training batch', steps: [
      'B question–answer pairs.',
      'Score every question against every answer.',
      'The right answer is on the diagonal.',
      'Add a hard negative per pair for fine detail.',
    ] },
    note: { title: 'In AI', text: 'Large batches need memory, so trainers use tricks like gradient caching or a memory bank of recent embeddings to get thousands of negatives per pair. Sentence-transformers’ MultipleNegativesRankingLoss is this exact loss.' },
    plain: [
      { term: 'in-batch negatives', means: 'Using the other examples in a batch as wrong answers.', everyday: 'Picking your friend out of a crowd: the crowd is the practice.', ai: 'Free negatives.' },
      { term: 'hard negative', means: 'A wrong answer that looks very much like the right one.', everyday: 'A twin in an identity parade.', ai: 'Mined with search.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Untrained', value: '2.2%' },
      { label: 'Batch 8', value: '82.0%' },
      { label: 'Batch 64', value: '93.8%' },
      { label: '+ hard negatives', value: '95.2%', hot: true },
    ],
    view: () => row(
      table({ title: 'same 12,800 pairs', cols: ['negatives per pair', 'top-1', 'top-5'],
        rows: [['0', '2.2%', '6.5%'], ['7', '82.0%', '99.0%'], ['63', '93.8%', '99.8%'], ['127', '95.2%', '100%']], lead: (i) => ['untrained', 'batch 8', 'batch 64', 'batch 64 + hard'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_TRAINING, 'python', 'train_embeddings.py'), output(OUT_TRAINING, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Similarity',
    title: 'Similarity: cosine, dot product and distance',
    kind: 'Step',
    body: [
      '<strong>Cosine similarity</strong> measures the angle between two vectors and ignores their length. The <strong>dot product</strong> multiplies and adds the numbers, so longer vectors score higher. <strong>Euclidean distance</strong> measures how far apart the points are. Vector databases let you pick one.',
      'Once vectors are <strong>normalised to length 1</strong>, all three give the <strong>same ranking</strong>, because |a − b|² = 2 − 2·cos(a, b): we checked 0.1034 = 0.1034, and distance ranked every question exactly like cosine. So the usual practice is to normalise once at write time and use the dot product, which is the fastest.',
      'On raw vectors the choice matters. Our model’s raw vectors had lengths from 3.02 to 5.08, and it was trained with cosine. Ranking with the raw dot product let long vectors win: top-1 fell from <strong>100%</strong> to <strong>92.3%</strong>. Use what the model card says; most text models expect cosine, and many return normalised vectors already.',
    ],
    example: { title: 'Which metric?', steps: [
      'Check the model card.',
      'Normalised vectors: dot = cosine.',
      'Same ranking as Euclidean distance.',
      'Raw vectors: long ones win on dot.',
    ] },
    note: { title: 'Interview tip', text: 'Say the identity |a − b|² = 2 − 2 cos for unit vectors. It explains why the metric choice rarely matters after normalising, and why it does matter when vectors are not normalised.' },
    plain: [
      { term: 'cosine similarity', means: 'The cosine of the angle between two vectors.', everyday: 'Whether two arrows point the same way, whatever their length.', ai: 'Default for text.' },
      { term: 'normalise', means: 'Scale a vector to length 1.', everyday: 'Turning every arrow into the same length.', ai: 'Then dot = cosine.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Raw lengths', value: '3.02 to 5.08' },
      { label: 'Cosine', value: '100%' },
      { label: 'Dot on raw vectors', value: '92.3%', hot: true },
      { label: 'Distance, normalised', value: 'same ranking as cosine' },
    ],
    view: () => row(
      table({ title: 'same model, three rankings', cols: ['top-1 right'],
        rows: [['100%'], ['92.3%'], ['100% (identical)']], lead: (i) => ['cosine', 'dot, raw vectors', 'distance, normalised'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_SIMILARITY, 'python', 'similarity.py'), output(OUT_SIMILARITY, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Dimensions',
    title: 'Dimensions and Matryoshka embeddings',
    kind: 'Step',
    body: [
      'More dimensions can hold more detail, but each one costs memory, network transfer and search time. A 3,072-d float32 vector is 12 KB; at millions of chunks that adds up. The tempting shortcut is to keep only the first few numbers. With a normal model that fails: our model kept <strong>52.5%</strong> with its first 8 numbers and 6.5% with 4.',
      '<strong>Matryoshka representation learning</strong> (named after nesting dolls) fixes this. During training it applies the same contrastive loss to the first 4, 8, 16, 32 and 64 numbers, so the most useful information moves to the front. The Matryoshka model scored <strong>99.0%</strong> with 8 numbers and 100% with 16, while staying 100% at full size.',
      'Many modern models are trained this way (OpenAI text-embedding-3, Nomic, Jina, many open models), and their APIs take a <strong>dimensions</strong> setting. A common pattern: store short vectors for fast first-pass search and use the full vectors to re-rank the top results. Truncate, then <strong>normalise again</strong>.',
    ],
    example: { title: 'Using a Matryoshka model', steps: [
      'Pick d: 256 or 512 is common.',
      'Keep the first d numbers.',
      'Normalise again.',
      'Test recall at d on your own questions.',
    ] },
    note: { title: 'In AI', text: 'Only cut vectors from models trained for it; for other models, truncation behaves like our normal model. Reducing dimensions with PCA after the fact also works, but needs a fitted projection and loses more.' },
    plain: [
      { term: 'dimension', means: 'One of the numbers in a vector.', everyday: 'One column in a spreadsheet row.', ai: '384 to 3,072 for text.' },
      { term: 'Matryoshka embedding', means: 'A vector whose first d numbers also work on their own.', everyday: 'A summary whose first line is already a good summary.', ai: 'MRL training.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Normal, 8 numbers', value: '52.5%' },
      { label: 'Matryoshka, 8 numbers', value: '99.0%', hot: true },
      { label: 'Normal, 16 numbers', value: '95.5%' },
      { label: 'Both at 64', value: '100%' },
    ],
    view: () => row(
      table({ title: 'top-1 with the first d numbers', cols: ['normal', 'Matryoshka'],
        rows: [['6.5%', '40.8%'], ['52.5%', '99.0%'], ['95.5%', '100%'], ['100%', '100%'], ['100%', '100%']], lead: (i) => ['4', '8', '16', '32', '64'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_DIMS, 'python', 'matryoshka.py'), output(OUT_DIMS, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Quantization',
    title: 'Quantization: int8 and binary vectors',
    kind: 'Step',
    body: [
      'Another way to save memory is to store each number in fewer bits. <strong>int8</strong> quantization maps each number to a whole number from −127 to 127 with a scale per dimension: 4 times smaller. <strong>Binary</strong> quantization keeps one bit per number, whether it is positive: 32 times smaller, and comparing bits (Hamming distance) is extremely fast.',
      'On our index, int8 lost nothing (<strong>100%</strong>). Binary fell to <strong>88.5%</strong>, because 64 bits is not much. The standard fix is <strong>rescoring</strong>: use binary vectors to pick the top 20 candidates quickly, then score those 20 with the full float vectors. That gave back <strong>100%</strong> while the fast index stayed 8 bytes per vector.',
      'At scale the savings are large: 10 million 1,024-d vectors take 41.0 GB as float32, 10.2 GB as int8 and 1.28 GB as binary. Binary works best with high-dimensional models (1,024+), and it combines with Matryoshka cuts. 13 Vector Databases covers the indexes (HNSW, IVF, PQ) that use these tricks.',
    ],
    example: { title: 'A cheap, accurate index', steps: [
      'Binary vectors in memory for the first pass.',
      'Take the top 20–100 by Hamming distance.',
      'Rescore with int8 or float32 vectors.',
      'Return the top k.',
    ] },
    note: { title: 'Interview tip', text: 'When asked how to cut vector storage costs, list: fewer dimensions (Matryoshka), int8 or binary quantization with rescoring, product quantization in the index, and keeping full vectors on disk instead of in RAM.' },
    plain: [
      { term: 'quantization', means: 'Storing numbers with fewer bits.', everyday: 'Rounding prices to the nearest dollar.', ai: 'int8, binary, PQ.' },
      { term: 'Hamming distance', means: 'How many bits differ between two bit strings.', everyday: 'Counting different answers on two quiz sheets.', ai: 'Binary search.' },
      { term: 'rescoring', means: 'Re-ranking a shortlist with more precise scores.', everyday: 'A second, closer look at the finalists.', ai: 'Fast pass, then exact.' },
    ],
    lines: part(6),
    facts: [
      { label: 'float32', value: '256 B, 100%' },
      { label: 'int8', value: '64 B, 100%' },
      { label: 'Binary', value: '8 B, 88.5%' },
      { label: 'Binary + rescore', value: '8 B index, 100%', hot: true },
    ],
    view: () => row(
      table({ title: '64-d vectors, 1,000 articles', cols: ['bytes', 'top-1'],
        rows: [['256', '100%'], ['64', '100%'], ['8', '88.5%'], ['8 (+ float32 on disk)', '100%']], lead: (i) => ['float32', 'int8', 'binary', 'binary + rescore 20'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_QUANT, 'python', 'quantize.py'), output(OUT_QUANT, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Length',
    title: 'Length: mixed topics blur, long text gets cut',
    kind: 'Step',
    body: [
      'A chunk gets <strong>one vector</strong>, whatever its length. If it covers several topics, the vector is a blend and matches each topic only weakly. We glued each article to one or two random others: similarity to the right chunk fell from <strong>0.930</strong> to <strong>0.701</strong> and <strong>0.619</strong>, and top-1 fell from 100% to 23.5% and 12.3%. In this toy language every topic reuses the same 30 ideas, so the blur is extreme; real models blur less, but the direction is the same.',
      'Every model also has a <strong>maximum input length</strong> (512 tokens for many open models, 8,192 for many API models). Text beyond it is <strong>cut off silently</strong>. With the answer at the end of a 30-token chunk, top-5 was 37.0% at a 48-token limit and <strong>1.0%</strong> at 16: the answer was simply never read.',
      'So size chunks to one idea each, check token counts against the model’s limit, and do not assume a model with a long limit embeds a whole document well. 10 Chunking Strategies measures sizes and overlap; 08 Context Windows covers token limits.',
    ],
    example: { title: 'Length rules of thumb', steps: [
      'One chunk, one main idea.',
      'Count tokens with the model’s tokenizer.',
      'Stay under the model’s max length.',
      'Long documents: chunk, do not truncate.',
    ] },
    note: { title: 'In AI', text: 'Late chunking (embed the whole document with a long-context model, then pool token states per chunk) and adding a document summary to each chunk are two ways to keep wider context in short chunks.' },
    plain: [
      { term: 'max length', means: 'The most tokens a model reads; the rest is dropped.', everyday: 'A form field that cuts off long answers.', ai: '512 to 8,192 tokens.' },
      { term: 'dilution', means: 'A vector getting weaker for each topic when it covers many.', everyday: 'Too much water in the juice.', ai: 'Why chunk size matters.' },
    ],
    lines: part(7),
    facts: [
      { label: '1 topic', value: 'sim 0.930, 100%' },
      { label: '2 topics', value: 'sim 0.701, 23.5%' },
      { label: '3 topics', value: 'sim 0.619, 12.3%', hot: true },
      { label: 'Answer past the limit', value: 'top-5 1.0%' },
    ],
    view: () => row(
      table({ title: 'topics per chunk', cols: ['similarity', 'top-1', 'top-5'],
        rows: [['0.930', '100%', '100%'], ['0.701', '23.5%', '54.0%'], ['0.619', '12.3%', '33.3%']], lead: (i) => ['1', '2', '3'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_LENGTH, 'python', 'length.py'), output(OUT_LENGTH, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Domain',
    title: 'Domain shift and fine-tuning',
    kind: 'Step',
    body: [
      'A model only understands the words and meanings it was trained on. Your company’s product names, error codes and jargon may be new to it. We trained a model on requests with actions 0–4 only: it scored <strong>100%</strong> on those, but <strong>36.7%</strong> on requests with the other five actions, whose words it had never learned.',
      'A small <strong>fine-tune</strong> fixed most of it. With 20 new intents and 100 steps it reached 56.4%; with 100 new intents and 300 steps, <strong>90.4%</strong>. Mixing old pairs into the batches kept the old questions at <strong>100%</strong> (the forgetting lesson from 08 Fine-Tuning and 09 Vision-Language Models again).',
      'Before fine-tuning, try cheaper fixes: hybrid search with BM25 for exact names and codes (10 Hybrid Search), a reranker (10 Reranking), or a model trained on more domains. When you do fine-tune, get pairs from real search logs and clicks, or ask an LLM to write questions for your chunks, and keep a held-out test set.',
    ],
    example: { title: 'Fine-tuning an embedder', steps: [
      'Collect question–chunk pairs from your domain.',
      'Mine hard negatives with the current model.',
      'Train with MultipleNegativesRankingLoss.',
      'Test new and old questions, then re-embed.',
    ] },
    note: { title: 'Interview tip', text: 'Mention that fine-tuning the embedder means re-embedding the whole corpus, because the new vectors live in a new space (step 10). That cost is part of the decision.' },
    plain: [
      { term: 'domain shift', means: 'Test data that differs from what the model was trained on.', everyday: 'A tourist phrasebook in a hospital.', ai: 'Jargon, codes, names.' },
      { term: 'synthetic queries', means: 'Questions written by an LLM for each chunk, used as training pairs.', everyday: 'Making flashcards from a textbook.', ai: 'Cheap training data.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Seen actions', value: '100%' },
      { label: 'New actions', value: '36.7%' },
      { label: 'Fine-tune, 100 intents', value: '90.4% new', hot: true },
      { label: 'Old after fine-tune', value: '100%' },
    ],
    view: () => row(
      table({ title: 'trained on actions 0–4', cols: ['old questions', 'new questions'],
        rows: [['100%', '36.7%'], ['99.5%', '56.4%'], ['100%', '90.4%']], lead: (i) => ['before', '+ 20 intents, 100 steps', '+ 100 intents, 300 steps'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_DOMAIN, 'python', 'domain_shift.py'), output(OUT_DOMAIN, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Choosing',
    title: 'Choosing a model: MTEB, then your own questions',
    kind: 'Step',
    body: [
      '<strong>MTEB</strong> (the Massive Text Embedding Benchmark) ranks models on dozens of tasks; its retrieval scores are the useful ones for RAG. Use it to <strong>shortlist</strong>, filtered by language, max length, size, dimensions, licence, price and whether you can host the model. Then test the shortlist on <strong>your own</strong> questions, because public scores do not always carry over.',
      'Your test set can be small: 50 to 200 real questions, each with its right chunk. Measure recall@1, recall@5 and MRR (07 Semantic Search covers the metrics), plus bytes per vector and embedding speed. We compared four candidates. All were at least 97.8% top-1, but sizes ranged from 32 to 256 bytes per vector.',
      'Write the rule before you look: here, “top-1 at least 98%, then fewest bytes”, which picked <strong>Matryoshka at 8 numbers</strong> (99.0%, 32 bytes). Also check the model’s instructions: many need a prefix such as “query: ” and “passage: ” (E5) or an input type of query or document (Cohere, Voyage); leaving it out lowers quality quietly.',
    ],
    example: { title: 'A model shortlist', steps: [
      'Filter MTEB retrieval by your limits.',
      'Pick 3–4 candidates, include one cheap one.',
      'Score them on your own questions.',
      'Choose with a rule written in advance.',
    ] },
    note: { title: 'In AI', text: 'Check the fine print too: maximum input tokens, the dimensions setting, rate limits, data retention for hosted APIs, and whether open weights can run on your hardware with acceptable latency.' },
    plain: [
      { term: 'MTEB', means: 'A public leaderboard of embedding models over many tasks.', everyday: 'A consumer review site for models.', ai: 'Retrieval tab for RAG.' },
      { term: 'MRR', means: 'Mean reciprocal rank: the average of 1 ÷ the right answer’s rank.', everyday: 'Rewarding answers found near the top.', ai: 'Ranking metric.' },
    ],
    lines: part(9),
    facts: [
      { label: 'A: 64-d float32', value: '100%, 256 B' },
      { label: 'B: Matryoshka 16-d', value: '100%, 64 B' },
      { label: 'C: Matryoshka 8-d', value: '99.0%, 32 B', hot: true },
      { label: 'D: smaller training', value: '97.8%, 256 B' },
    ],
    view: () => row(
      table({ title: 'four candidates', cols: ['top-1', 'MRR', 'bytes'],
        rows: [['100%', '1.000', '256'], ['100%', '1.000', '64'], ['99.0%', '0.995', '32'], ['97.8%', '0.985', '256']], lead: (i) => ['A', 'B', 'C', 'D'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_CHOOSE, 'python', 'choose_model.py'), output(OUT_CHOOSE, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'API',
    title: 'Using an embedding API: one model, batches and cost',
    kind: 'Step',
    body: [
      'Vectors from two models live in <strong>different spaces</strong>, even if both have 64 numbers and the same training recipe. We trained a second model from another random start; on its own index it scored 100%. Its queries against the first model’s index scored <strong>0.5%</strong>, about chance. So the query and the documents must use the <strong>same model, version and settings</strong>, and changing models means re-embedding everything.',
      'A request to an embedding API sends a <strong>list</strong> of texts with the model name and often an input type (query or document) and a dimensions setting. Send texts in <strong>batches</strong>: 2 million chunks become 15,625 requests of 128 instead of 2 million single calls. Retry on rate limits with backoff.',
      'Cost is usually per token: 2 million chunks of 300 tokens are 600 million tokens, 12.00 dollars at an example price of 0.02 per million (check your provider’s current price). Store the model name and version with each vector, cache embeddings by content hash (10 Document Processing), and embed queries once per request.',
    ],
    example: { title: 'Embedding at scale', steps: [
      'Same model and settings for queries and docs.',
      'Batch 64–256 texts per request.',
      'Cache by content hash; retry with backoff.',
      'New model: re-embed everything.',
    ] },
    note: { title: 'Interview tip', text: 'A good answer to “we want to switch embedding models” covers re-embedding cost and time, running both indexes side by side during the move, comparing them on the test set, and then switching reads.' },
    plain: [
      { term: 'vector space', means: 'The space a model’s vectors live in; each model has its own.', everyday: 'Two maps with different scales and north.', ai: 'Never mix models.' },
      { term: 'batching', means: 'Sending many inputs in one request.', everyday: 'One trip to the shop for the whole list.', ai: 'Fewer calls, lower latency.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Same model', value: '100%' },
      { label: 'Mixed models', value: '0.5% (chance 0.1%)', hot: true },
      { label: '2 M chunks', value: '15,625 requests of 128' },
      { label: 'Example cost', value: '600 M tokens = 12 dollars' },
    ],
    view: () => row(
      col(
        table({ title: 'query model against index model', cols: ['top-1'],
          rows: [['100%'], ['100%'], ['0.5%']], lead: (i) => ['old with old', 'new with new', 'new queries, old index'][i], rowTone: (i) => (i === 2 ? 'drop' : 'keep') }),
        callout('An embedding model pools token states into one vector, trained with contrastive pairs and compared by cosine. Pick it on your own questions, cut memory with Matryoshka and quantization, keep chunks to one idea, and use one model for queries and documents.', 'hot'),
      ),
      col(codeBox(PY_API, 'python', 'embedding_api.py'), output(OUT_API, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about embeddings',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 4 and 8 come up most: pooling, contrastive training with negatives, cosine versus dot product, and how to choose a model. Be ready to do the storage maths for a given number of chunks and dimensions.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to product choices: which hosted or open model, which dimensions and quantization, how you test on your own questions, how you batch and cache embedding calls, and how you would migrate to a new model.' },
    view: () => row(col(...EMB_QA.slice(0, 5)), col(...EMB_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is cosine; 2 is storage; 3 is pooling; 4 is API cost and time; 5 is recall and MRR.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Pick two embedding models (one hosted, one open via sentence-transformers). Embed 500 chunks of your own documents, write 50 questions with the right chunk, and compare recall@5, MRR, bytes per vector and embedding time. Then try a smaller dimensions setting and int8 or binary vectors with rescoring, and decide which setup you would ship.' },
    lines: part(11),
    view: () => row(
      col(...EMB_PRACTICE_CARDS),
      col(
        codeBox(EMB_PY_PRACTICE, 'python', 'practice.py'),
        output(EMB_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
