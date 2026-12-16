// 07 · Word Embeddings: how words become vectors whose distances mean
// something. One-hot vectors versus dense ones and the embedding lookup,
// co-occurrence counts, PPMI and SVD, word2vec skip-gram with negative
// sampling trained in PyTorch, subsampling and noise words, analogies,
// fastText-style vectors for unseen words from character n-grams, static
// versus contextual vectors, sentence vectors and a small semantic search
// against TF-IDF, and embedding layers inside models (padding, frozen
// pretrained vectors, weight tying).
//
// Every output below was printed by Python 3.13 with NumPy, PyTorch 2.15.0
// and scikit-learn (run, not typed). The corpus is the text of the course's
// own lessons in sections 01 to 06 (corpus.txt from the Tokenization lesson),
// so neighbours can shift a little as lessons change. Snippets share one session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_VEC = String.raw`# One-hot vectors know nothing; dense vectors can
import numpy as np, torch
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
onehot = np.eye(3)                                   # cat, dog, car
print("one-hot: cat-dog", cos(onehot[0], onehot[1]), "| cat-car", cos(onehot[0], onehot[2]))
dense = np.array([[0.9, 0.8, 0.1], [0.8, 0.9, 0.2], [0.1, 0.2, 0.9]])   # made-up: animal, pet, vehicle
print("dense:   cat-dog", round(cos(dense[0], dense[1]), 3), "| cat-car", round(cos(dense[0], dense[2]), 3))
torch.manual_seed(0)
emb = torch.nn.Embedding(50_000, 300)              # 50,000 words, 300 numbers each
ids = torch.tensor([7, 42])
same = torch.allclose(emb(ids), torch.nn.functional.one_hot(ids, 50_000).float() @ emb.weight)
print("lookup equals one-hot times matrix:", same)
print("numbers per word: one-hot", f"{50_000:,}", "| dense", 300, "| table", f"{emb.weight.numel():,}")`;
const OUT_VEC = String.raw`one-hot: cat-dog 0.0 | cat-car 0.0
dense:   cat-dog 0.99 | cat-car 0.303
lookup equals one-hot times matrix: True
numbers per word: one-hot 50,000 | dense 300 | table 15,000,000`;
const PY_COUNTS = String.raw`# You shall know a word by the company it keeps: co-occurrence counts
import re, os, glob, html
from collections import Counter
if not os.path.exists("corpus.txt"):               # same text as the Tokenization lesson, part 1
    texts = []
    for f in sorted(glob.glob("app/src/course/lessons/*.ts")):
        src = open(f, encoding="utf-8").read()
        if re.search(r"id: '0[1-6]-", src):
            for s in re.findall(r"'((?:[^'\\\n]|\\.){60,})'", src):
                texts.append(html.unescape(re.sub(r"<[^>]+>", "", s.replace("\\'", "'"))))
    open("corpus.txt", "w", encoding="utf-8").write("\n".join(texts))
sents = [re.findall(r"[a-z]+", line.lower()) for line in open("corpus.txt", encoding="utf-8")]
freq = Counter(w for s in sents for w in s)
words = [w for w, n in freq.most_common(3000)]
idx = {w: i for i, w in enumerate(words)}
C = np.zeros((len(words), len(words)))
for s in sents:
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):      # window of 2 each side
            if j != i and w in idx and s[j] in idx:
                C[idx[w], idx[s[j]]] += 1
print("vocabulary", len(words), "| co-occurrence pairs counted", f"{int(C.sum()):,}")
print("row 'loss', biggest counts:", [(words[j], int(C[idx['loss'], j])) for j in np.argsort(-C[idx['loss']])[:5]])
def neighbours(M, w, k=5):
    v = M[idx[w]]; sims = M @ v / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9)
    return [words[j] for j in np.argsort(-sims)[1:k + 1]]
print("raw counts, nearest to 'loss':", neighbours(C, "loss"))`;
const OUT_COUNTS = String.raw`vocabulary 3000 | co-occurrence pairs counted 475,572
row 'loss', biggest counts: [('the', 166), ('is', 39), ('a', 38), ('and', 35), ('validation', 30)]
raw counts, nearest to 'loss': ['first', 'slope', 'rest', 'best', 'same']`;
const PY_PPMI = String.raw`# Count-based embeddings: PPMI, then SVD down to 100 numbers
total = C.sum()
pw = C.sum(1, keepdims=True) / total
pc = C.sum(0, keepdims=True) / total
with np.errstate(divide="ignore"):
    pmi = np.log((C / total) / (pw * pc))
ppmi = np.maximum(pmi, 0)                            # keep only "more often than chance"
print("PMI(neural, network) =", round(float(pmi[idx["neural"], idx["network"]]), 2), "| PMI(the, network) =", round(float(pmi[idx["the"], idx["network"]]), 2))
U, S, Vt = np.linalg.svd(ppmi)
svd = U[:, :100] * np.sqrt(S[:100])                  # 3,000 x 100 dense vectors
for w in ["loss", "matrix", "python", "overfitting", "red"]:
    print(f"{w}: {neighbours(svd, w)}")`;
const OUT_PPMI = String.raw`PMI(neural, network) = 5.13 | PMI(the, network) = 0.15
loss: ['epoch', 'xb', 'opt', 'falling', 'val']
matrix: ['confusion', 'multiplications', 'multiplication', 'stretches', 'adjacency']
python: ['tqdm', 'usr', 'bin', 'method', 'ships']
overfitting: ['regularise', 'learning', 'variance', 'underfitting', 'gap']
red: ['amber', 'blue', 'green', 'spots', 'teal']`;
const PY_W2V = String.raw`# word2vec skip-gram with negative sampling, trained in PyTorch
import random, time
random.seed(0); torch.manual_seed(0)
counts = np.array([freq[w] for w in words], dtype=float)
keep = np.minimum(1.0, np.sqrt(1e-3 * counts.sum() / counts))      # drop some very common words
pairs = []
for s in sents:
    s = [idx[w] for w in s if w in idx and random.random() < keep[idx[w]]]
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                pairs.append((w, s[j]))
pairs = torch.tensor(pairs)
noise = torch.tensor(counts ** 0.75 / (counts ** 0.75).sum(), dtype=torch.float)
W_in, W_out = torch.nn.Embedding(len(words), 100), torch.nn.Embedding(len(words), 100)
torch.nn.init.uniform_(W_in.weight, -0.005, 0.005); torch.nn.init.zeros_(W_out.weight)
opt = torch.optim.Adam(list(W_in.parameters()) + list(W_out.parameters()), lr=0.003)
t0 = time.time()
for epoch in range(5):
    total_loss = 0.0
    for b in torch.randperm(len(pairs)).split(512):
        w, c = pairs[b, 0], pairs[b, 1]
        neg = torch.multinomial(noise, len(b) * 5, replacement=True).view(len(b), 5)
        v = W_in(w)
        pos = torch.nn.functional.logsigmoid((v * W_out(c)).sum(-1))
        negs = torch.nn.functional.logsigmoid(-(W_out(neg) @ v.unsqueeze(-1)).squeeze(-1)).sum(-1)
        loss = -(pos + negs).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item() * len(b)
    print(f"epoch {epoch + 1}: loss {total_loss / len(pairs):.3f}")
print(f"{len(pairs):,} pairs, {time.time() - t0:.0f} s")
w2v = W_in.weight.detach().numpy()
for w in ["loss", "matrix", "python", "overfitting", "red"]:
    print(f"{w}: {neighbours(w2v, w)}")`;
const OUT_W2V = String.raw`epoch 1: loss 2.811
epoch 2: loss 2.497
epoch 3: loss 2.279
epoch 4: loss 2.120
epoch 5: loss 2.008
325,926 pairs, 9 s
loss: ['falling', 'rises', 'wild', 'xb', 'opt']
matrix: ['adjacency', 'stretches', 'confusion', 'elsewhere', 'multiplication']
python: ['compiled', 'duck', 'loops', 'venv', 'curl']
overfitting: ['high', 'regularise', 'watch', 'underfitting', 'flies']
red: ['blue', 'ruler', 'bowl', 'valley', 'amber']`;
const PY_DETAIL = String.raw`# Inside word2vec: subsampling, noise words, and what the score means
for w in ["the", "model", "gradient", "overfitting"]:
    i = idx[w]
    print(f"{w}: count {int(counts[i]):,}, kept {keep[i]:.0%}, noise share {noise[i].item():.2%} (plain share {counts[i] / counts.sum():.2%})")
sig = lambda x: 1 / (1 + np.exp(-x))
win, wout = W_in.weight.detach().numpy(), W_out.weight.detach().numpy()
for a, b in [("loss", "falling"), ("loss", "validation"), ("loss", "python")]:
    print(f"P(real neighbours | {a}, {b}) = {sig(win[idx[a]] @ wout[idx[b]]):.2f}")`;
const OUT_DETAIL = String.raw`the: count 8,316, kept 13%, noise share 2.26% (plain share 6.34%)
model: count 780, kept 41%, noise share 0.38% (plain share 0.59%)
gradient: count 146, kept 95%, noise share 0.11% (plain share 0.11%)
overfitting: count 23, kept 100%, noise share 0.03% (plain share 0.02%)
P(real neighbours | loss, falling) = 0.94
P(real neighbours | loss, validation) = 0.85
P(real neighbours | loss, python) = 0.02`;
const PY_ANALOGY = String.raw`# Analogies: king - man + woman, on a made-up corpus
random.seed(1)
pairs6 = [("king", "queen"), ("man", "woman"), ("prince", "princess"), ("boy", "girl"), ("father", "mother"), ("uncle", "aunt")]
royal, young = {"king", "queen", "prince", "princess"}, {"prince", "princess", "boy", "girl"}
lines = []
for _ in range(20000):
    m, f = random.choice(pairs6)
    p, g = random.choice([(m, ("he", "his")), (f, ("she", "her"))])
    pool = [f"the {p} said {g[0]} was tired", f"{g[0]} is the {p}", f"the {p} lost {g[1]} keys", f"the {p} and {g[1]} friend"]
    if p in royal: pool += [f"the {p} sat on the throne", f"the {p} wore a crown", f"the {p} ruled the kingdom"]
    if p in young: pool += [f"the {p} went to school", f"the {p} played games"]
    if p not in royal and p not in young: pool += [f"the {p} went to work", f"the {p} paid the bills"]
    lines.append(random.choice(pool).split())
toy_words = sorted({w for l in lines for w in l})
ti = {w: i for i, w in enumerate(toy_words)}
T = np.zeros((len(toy_words), len(toy_words)))
for l in lines:
    for i, w in enumerate(l):
        for j in range(max(0, i - 3), min(len(l), i + 4)):
            if j != i: T[ti[w], ti[l[j]]] += 1
with np.errstate(divide="ignore"):
    tp = np.maximum(np.log(T * T.sum() / (T.sum(1, keepdims=True) * T.sum(0, keepdims=True))), 0)
U6, S6, _ = np.linalg.svd(tp)
V = U6[:, :10] * S6[:10]
V /= np.linalg.norm(V, axis=1, keepdims=True)
def analogy(a, b, c, skip_inputs=True):
    q = V[ti[b]] - V[ti[a]] + V[ti[c]]
    order = [toy_words[j] for j in np.argsort(-(V @ q))]
    return [w for w in order if not skip_inputs or w not in (a, b, c)][:2]
print("man : king = woman : ?", analogy("man", "king", "woman"))
print("man : father = woman : ?", analogy("man", "father", "woman"))
print("boy : prince = girl : ?", analogy("boy", "prince", "girl"))
print("same, without removing the input words:", analogy("man", "king", "woman", skip_inputs=False))`;
const OUT_ANALOGY = String.raw`man : king = woman : ? ['queen', 'prince']
man : father = woman : ? ['aunt', 'mother']
boy : prince = girl : ? ['princess', 'king']
same, without removing the input words: ['king', 'queen']`;
const PY_FT = String.raw`# fastText idea: build a vector for an unseen word from its character n-grams
def ngrams(w, lo=3, hi=5):
    w = f"<{w}>"
    return {w[i:i + n] for n in range(lo, hi + 1) for i in range(len(w) - n + 1)}
print("n-grams of 'where':", sorted(ngrams("where"))[:8], "...", len(ngrams("where")))
grams = sorted({g for w in words for g in ngrams(w)})
gi = {g: i for i, g in enumerate(grams)}
A = np.zeros((len(words), len(grams)))
for w in words:
    for g in ngrams(w): A[idx[w], gi[g]] = 1
# n-gram vectors G so that the n-grams of each word add up to its word2vec vector (ridge, solved exactly)
G = A.T @ np.linalg.solve(A @ A.T + 1.0 * np.eye(len(words)), w2v)
print("words", len(words), "| n-grams", f"{len(grams):,}")
for w in ["overfit", "regularization", "tokenizaton", "embeddings"]:
    v = sum(G[gi[g]] for g in ngrams(w) if g in gi)
    sims = w2v @ v / (np.linalg.norm(w2v, axis=1) * np.linalg.norm(v))
    print(f"{w} ({'in' if w in idx else 'not in'} vocabulary): {[words[j] for j in np.argsort(-sims)[:4]]}")`;
const OUT_FT = String.raw`n-grams of 'where': ['<wh', '<whe', '<wher', 'ere', 'ere>', 'her', 'here', 'here>'] ... 12
words 3000 | n-grams 16,025
overfit (in vocabulary): ['overfit', 'underfit', 'pulls', 'studied']
regularization (not in vocabulary): ['regularise', 'optimization', 'regularisation', 'strength']
tokenizaton (not in vocabulary): ['tokenizer', 'tokenizing', 'hf', 'token']
embeddings (in vocabulary): ['embeddings', 'embedding', 'documents', 'doubled']`;
const PY_CTX = String.raw`# Static vs contextual: one vector for "bank", whatever it means
random.seed(2)
river = ["river", "water", "fish", "boat", "shore", "mud"]
money = ["money", "loan", "cash", "account", "deposit", "interest"]
lines8 = []
for _ in range(4000):
    topic = random.choice([river, money])
    ws = random.sample(topic, 3)
    lines8.append(random.choice([ws[:2] + ["bank"] + ws[2:], ws]))
vw = sorted({w for l in lines8 for w in l}); vi = {w: i for i, w in enumerate(vw)}
B = np.zeros((len(vw), len(vw)))
for l in lines8:
    for a in l:
        for b in l:
            if a != b: B[vi[a], vi[b]] += 1
with np.errstate(divide="ignore"):
    bp = np.maximum(np.log(B * B.sum() / (B.sum(1, keepdims=True) * B.sum(0, keepdims=True))), 0)
Ub, Sb, _ = np.linalg.svd(bp)
E = Ub[:, :4] * Sb[:4]
c8 = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
bank = E[vi["bank"]]
print(f"static 'bank': similarity to river {c8(bank, E[vi['river']]):.2f}, to money {c8(bank, E[vi['money']]):.2f}")
for sent in [["fish", "bank", "boat"], ["cash", "bank", "loan"]]:
    ctx = np.mean([E[vi[w]] for w in sent if w != "bank"], axis=0)
    v = 0.5 * bank + 0.5 * ctx                     # mix in the context: a hand-made "attention"
    print(" ".join(sent), f"-> 'bank' similarity to river {c8(v, E[vi['river']]):.2f}, to money {c8(v, E[vi['money']]):.2f}")`;
const OUT_CTX = String.raw`static 'bank': similarity to river 0.75, to money 0.65
fish bank boat -> 'bank' similarity to river 0.98, to money 0.19
cash bank loan -> 'bank' similarity to river 0.21, to money 0.97`;
const PY_SENT = String.raw`# Sentence vectors by averaging, and a small semantic search
from sklearn.feature_extraction.text import TfidfVectorizer
docs = [l.strip() for l in open("corpus.txt", encoding="utf-8") if 60 < len(l) < 300]
unit = w2v / np.linalg.norm(w2v, axis=1, keepdims=True)
def sent_vec(text):
    vs = [unit[idx[w]] for w in re.findall(r"[a-z]+", text.lower()) if w in idx and freq[w] < 3000]   # skip the most common words
    v = np.mean(vs, axis=0) if vs else np.zeros(100)
    return v / (np.linalg.norm(v) + 1e-9)
D = np.array([sent_vec(d) for d in docs])
tfidf = TfidfVectorizer(stop_words="english").fit(docs)
Dt = tfidf.transform(docs)
for q in ["the model memorises the training set and fails on new data", "remove missing values from a table"]:
    top = np.argsort(-(D @ sent_vec(q)))[:2]
    print("Q:", q)
    for j in top: print("  w2v:", docs[j][:80])
    print("  tf-idf:", docs[int(np.argmax((Dt @ tfidf.transform([q]).T).toarray()))][:80])
print("word order ignored:", round(float(sent_vec("the dog bites the man") @ sent_vec("the man bites the dog")), 3))`;
const OUT_SENT = String.raw`Q: the model memorises the training set and fails on new data
  w2v: A model scored on its own training data looks better than it is. The Model Evalu
  w2v: The model learns the training rows, noise included, and does worse on new data.
  tf-idf: Training score minus validation score; a big gap means the model memorises its r
Q: remove missing values from a table
  w2v: Then decide per column. A missing rating can be filled: fillna(med) puts the med
  w2v: The median ignores extreme values, so one 5-star rating cannot pull the fill val
  tf-idf: Missing by 4 m hurts more than twice as much as missing by 2 m.
word order ignored: 1.0`;
const PY_MODEL = String.raw`# Embeddings inside a model: padding, pretrained vectors, tied weights
emb = torch.nn.Embedding(10, 4, padding_idx=0)
emb(torch.tensor([[3, 5, 0, 0]])).sum().backward()
print("gradient of pad row:", emb.weight.grad[0].tolist(), "| row 3:", [round(x, 1) for x in emb.weight.grad[3].tolist()])
frozen = torch.nn.Embedding.from_pretrained(torch.tensor(w2v), freeze=True)
print("pretrained, frozen:", tuple(frozen.weight.shape), "trainable:", frozen.weight.requires_grad)
V_, d = 50_257, 768                               # GPT-2 small
print(f"GPT-2 input table {V_ * d:,} params, {V_ * d * 4 / 1e6:.0f} MB in float32")
print(f"untied input + output: {2 * V_ * d:,} | tied (shared): {V_ * d:,}")
head = torch.nn.Linear(100, len(words), bias=False)
head.weight = W_in.weight                          # weight tying: output layer reuses the input table
print("tied:", head.weight.data_ptr() == W_in.weight.data_ptr())`;
const OUT_MODEL = String.raw`gradient of pad row: [0.0, 0.0, 0.0, 0.0] | row 3: [1.0, 1.0, 1.0, 1.0]
pretrained, frozen: (3000, 100) trainable: False
GPT-2 input table 38,597,376 params, 154 MB in float32
untied input + output: 77,194,752 | tied (shared): 38,597,376
tied: True`;
const EMB_PY_PRACTICE = String.raw`import numpy as np
# P1. Cosine similarity by hand
a, b, c = np.array([1, 2, 2]), np.array([2, 4, 4]), np.array([2, -1, 0])
cos = lambda x, y: x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
print("P1", round(cos(a, b), 3), round(cos(a, c), 3))
# P2. PMI from counts: 10,000 word pairs; "new" in 200, "york" in 50, together 40
print("P2", round(np.log2((40 / 10_000) / ((200 / 10_000) * (50 / 10_000))), 2), "bits")
# P3. Analogy with tiny vectors: [royal, male]
v = {"king": np.array([1.0, 1.0]), "queen": np.array([1.0, 0.0]), "man": np.array([0.0, 1.0]),
     "woman": np.array([0.0, 0.0]), "prince": np.array([0.8, 1.0])}
q = v["king"] - v["man"] + v["woman"]
print("P3", q, min((w for w in v if w not in ("king", "man", "woman")), key=lambda w: np.linalg.norm(v[w] - q)))
# P4. fastText n-grams of "cat", lengths 3 to 5, with < >
w = "<cat>"
grams = [w[i:i + n] for n in range(3, 6) for i in range(len(w) - n + 1)]
print("P4", grams, len(grams))
# P5. Embedding table: 32,000 tokens, width 4,096, in bf16 (2 bytes); tied vs untied
p = 32_000 * 4_096
print("P5", f"{p:,} params", f"{p * 2 / 2**20:.0f} MiB", f"untied adds {p:,}")`;
const EMB_OUT_PRACTICE = String.raw`P1 1.0 0.0
P2 5.32 bits
P3 [1. 0.] queen
P4 ['<ca', 'cat', 'at>', '<cat', 'cat>', '<cat>'] 6
P5 131,072,000 params 250 MiB untied adds 131,072,000`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['one-hot and dense vectors', PY_VEC],
  ['co-occurrence counts', PY_COUNTS],
  ['PPMI and SVD', PY_PPMI],
  ['word2vec skip-gram', PY_W2V],
  ['subsampling and noise', PY_DETAIL],
  ['analogies', PY_ANALOGY],
  ['vectors from character n-grams', PY_FT],
  ['static vs contextual', PY_CTX],
  ['sentence vectors and search', PY_SENT],
  ['embeddings inside a model', PY_MODEL],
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
  card('1. What is a word embedding, and why not one-hot vectors?', 'A dense vector of a few hundred learned numbers per word, where similar words get similar vectors. One-hot vectors are as long as the vocabulary and every pair is equally unrelated (cosine 0 for cat-dog and cat-car, step 1). An embedding layer is a lookup table, the same as one-hot times a matrix.'),
  card('2. What is the distributional hypothesis?', '“You shall know a word by the company it keeps”: words used in similar contexts have similar meanings. Every method here (co-occurrence counts, PPMI and SVD, word2vec, GloVe) turns that into vectors.'),
  card('3. Explain word2vec skip-gram with negative sampling.', 'For each word, predict the words around it. Training pushes up σ(v_word · u_context) for real pairs and pushes it down for k random “noise” words. After training, real neighbours scored 0.94 (loss, falling) and a random pair 0.02 (loss, python), step 5. The input vectors are the embeddings.'),
  card('4. Skip-gram vs CBOW?', 'Skip-gram predicts the context from the word: slower, better for rare words and small data. CBOW predicts the word from the averaged context: faster, a little better for frequent words.'),
  card('5. Why subsample frequent words and raise noise counts to the power 0.75?', 'Very common words (“the”: 8,316 times here, kept 13%) carry little meaning and swamp training. The 0.75 power flattens the noise distribution so rarer words are picked as negatives more often than their raw share (the drops from 6.34% to 2.26%), step 5.'),
  card('6. word2vec vs GloVe vs fastText?', 'word2vec learns from local windows by prediction. GloVe fits vectors to the global co-occurrence counts (log counts). fastText builds a word from its character n-grams, so it can make vectors for unseen and misspelled words (“tokenizaton” landed next to tokenizer, step 7).'),
  card('7. Static vs contextual embeddings?', 'Static: one vector per word whatever the sentence, so “bank” sits between river and money (0.75 and 0.65). Contextual (ELMo, BERT, GPT): the vector is recomputed from the sentence by attention, so “bank” near fish and boat moves to river (0.98), step 8.'),
  card('8. How do you get a sentence embedding?', 'Simplest: average the word vectors (ignores word order: “dog bites man” and “man bites dog” scored 1.0). Better: a model trained for it (sentence-transformers, embedding APIs), pooled from a Transformer and trained so that similar sentences are close. Use cosine similarity on normalised vectors.'),
  card('9. Cosine similarity or dot product?', 'Cosine compares direction only; the dot product also rewards length, which often tracks word frequency. Normalise vectors to length 1 and the two are the same, which is what vector databases usually assume.'),
  card('10. What is weight tying, and how many parameters is an embedding table?', 'Vocabulary × width: GPT-2 small has 50,257 × 768 = 38.6M parameters (154 MB in float32). Tying shares that table between the input embedding and the output layer, saving the same amount again (step 10).'),
];

const EMB_PRACTICE_CARDS = [
  card('P1. Cosine', 'Cosine similarity of (1, 2, 2) with (2, 4, 4), and with (2, −1, 0)?'),
  card('P2. PMI', '10,000 word pairs. “new” appears in 200, “york” in 50, together in 40. PMI in bits?'),
  card('P3. Analogy', 'Vectors [royal, male]: king (1, 1), queen (1, 0), man (0, 1), woman (0, 0), prince (0.8, 1). king − man + woman = ? Nearest word?'),
  card('P4. n-grams', 'List the character n-grams of “cat” with lengths 3 to 5, using < and > as word edges. How many?'),
  card('P5. Table size', '32,000 tokens, width 4,096, stored in bf16. How many parameters and MiB? What does an untied output layer add?'),
  card('Check yourself', 'P1: 1.0 and 0.0. P2: 5.32 bits. P3: (1, 0), queen. P4: 6 n-grams. P5: 131,072,000 params, 250 MiB, and untying adds another 131,072,000.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '07-word-embeddings',
  code,
  factsTitle: 'Word embeddings',
  factsFoot: 'A word is known by the company it keeps: train vectors to predict neighbours, and similar words end up close together.',
  steps: [
  {
    label: 'Vectors',
    title: 'One-hot vectors know nothing; dense vectors can',
    kind: 'Concept',
    body: [
      'After tokenizing, each token is an id. The plainest vector for an id is <strong>one-hot</strong>: as long as the vocabulary, all zeros except a 1 at its id. With 50,000 words that is 50,000 numbers per word, and every pair of words is equally unrelated: the cosine similarity of cat and dog is <strong>0</strong>, exactly the same as cat and car.',
      'An <strong>embedding</strong> gives each word a short dense vector, a few hundred numbers, learned so that similar words point in similar directions. With three made-up features (animal, pet, vehicle) cat and dog score 0.99 and cat and car 0.30.',
      'In code this is a table with one row per word: nn.Embedding(50000, 300) holds 15 million numbers, and looking up a row is <strong>exactly</strong> one-hot times the table, only far cheaper. The question for the rest of the lesson is how to learn rows that mean something.',
    ],
    example: { title: 'Cosine similarity', steps: [
      'cos(a, b) = a · b ÷ (|a| × |b|).',
      '1: same direction. 0: unrelated (at right angles). −1: opposite.',
      'Cat and dog one-hot: 0. Dense: 0.99.',
      'Length is ignored, only direction counts.',
    ] },
    note: { title: 'In AI', text: 'Every language model starts with an embedding table: token id in, vector out. The vectors in this lesson are the older, standalone kind; step 8 shows how Transformers make them depend on the sentence.' },
    plain: [
      { term: 'one-hot vector', means: 'All zeros except a single 1 at the word’s id.', everyday: 'A row of light switches with only one on.', ai: 'Carries no similarity at all.' },
      { term: 'embedding', means: 'A learned dense vector for a token.', everyday: 'Map coordinates for a word.', ai: 'The first layer of every LLM.' },
      { term: 'cosine similarity', means: 'How closely two vectors point the same way.', everyday: 'Whether two arrows point the same way, whatever their length.', ai: 'The standard closeness score.' },
    ],
    lines: part(1),
    facts: [
      { label: 'One-hot cat-dog', value: '0.0' },
      { label: 'Dense cat-dog', value: '0.99', hot: true },
      { label: 'Lookup = one-hot × table', value: 'True' },
      { label: '50k × 300 table', value: '15M numbers' },
    ],
    view: () => row(
      table({ title: 'cosine similarity', cols: ['cat-dog', 'cat-car'],
        rows: [['0.0', '0.0'], ['0.99', '0.30']], lead: (i) => ['one-hot', 'dense'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_VEC, 'python', 'vectors.py'), output(OUT_VEC, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Counts',
    title: 'You know a word by the company it keeps',
    kind: 'Step',
    body: [
      'The <strong>distributional hypothesis</strong>: words that appear in similar contexts have similar meanings. “Loss” and “error” both sit near “training”, “lower” and “validation”, so they should get similar vectors.',
      'Start by counting. For the 3,000 most common words of the course text, count how often each pair appears within 2 words of each other: <strong>475,572</strong> pairs. The row for “loss” is a 3,000-number description of the company it keeps.',
      'Raw counts are a poor description, though. The biggest counts for “loss” are the, is, a and and, words that sit next to everything. Its nearest rows by cosine (first, slope, rest, best) are driven by those common words, not by meaning. The next step fixes that.',
    ],
    example: { title: 'Counting with a window of 2', steps: [
      'Sentence: “the validation loss fell after training”.',
      'For “loss”: the, validation, fell, after are its neighbours.',
      'Add 1 to each of those cells in the “loss” row.',
      'Do it for every word in every sentence.',
    ] },
    note: { title: 'Watch out', text: 'A 3,000 × 3,000 table is 9 million cells, mostly zero. A real vocabulary of 100,000 words would need 10 billion, which is why count methods are stored as sparse matrices or replaced by prediction (step 4).' },
    plain: [
      { term: 'distributional hypothesis', means: 'Similar contexts mean similar meanings.', everyday: 'People who hang out with the same crowd are often alike.', ai: 'The idea behind every embedding method.' },
      { term: 'co-occurrence matrix', means: 'A table of how often two words appear near each other.', everyday: 'Who sits next to whom at lunch, counted.', ai: 'Input to LSA and GloVe.' },
      { term: 'context window', means: 'How many words either side count as neighbours.', everyday: 'How far you look around a word.', ai: '2 here; 5 to 10 is common.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Vocabulary', value: '3,000 words' },
      { label: 'Pairs counted', value: '475,572' },
      { label: 'Top neighbour of loss', value: 'the (166)', hot: true },
      { label: 'Raw-count neighbours', value: 'not useful' },
    ],
    view: () => row(
      table({ title: 'biggest counts in the “loss” row', cols: ['count'],
        rows: [['166'], ['39'], ['38'], ['35'], ['30']], lead: (i) => ['the', 'is', 'a', 'and', 'validation'][i], rowTone: (i) => (i === 4 ? 'keep' : 'drop') }),
      col(codeBox(PY_COUNTS, 'python', 'cooccurrence.py'), output(OUT_COUNTS, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'PPMI + SVD',
    title: 'Count-based embeddings: PPMI, then SVD to 100 numbers',
    kind: 'Step',
    body: [
      '<strong>Pointwise mutual information</strong> asks whether two words appear together more than chance: PMI = log( P(a, b) ÷ (P(a) × P(b)) ). “neural” and “network” score <strong>5.13</strong> (about 170 times more often than chance), while “the” and “network” score 0.15, almost exactly chance. <strong>PPMI</strong> keeps the positive values and sets the rest to 0.',
      'Then <strong>SVD</strong> (the Linear Algebra lesson) squeezes each 3,000-number row into 100 numbers, keeping the strongest patterns. This is classic Latent Semantic Analysis.',
      'Now the neighbours mean something: overfitting → regularise, variance, underfitting, gap; red → amber, blue, green, teal; matrix → confusion, multiplication, adjacency. These come from counting and one SVD, with no neural network.',
    ],
    example: { title: 'PMI of neural and network', steps: [
      'How often they appear together, divided by how often chance would put them together.',
      'Ratio about e^5.13 ≈ 170.',
      'log of it: 5.13. Positive means “belong together”.',
      'PMI(the, network) = 0.15: no real link.',
    ] },
    note: { title: 'In AI', text: 'GloVe (2014) is a learned version of this: it fits vectors so that their dot products match the log co-occurrence counts. Levy and Goldberg showed in 2014 that word2vec is implicitly factorising a shifted PMI matrix, so counting and predicting are closer than they look.' },
    plain: [
      { term: 'PMI', means: 'How much more often two things occur together than chance.', everyday: 'Bread and butter in one basket, far more than chance.', ai: 'Weights co-occurrence counts.' },
      { term: 'SVD', means: 'Splitting a matrix into its strongest directions.', everyday: 'Summarising a big table in a few themes.', ai: 'Compresses rows to dense vectors.' },
    ],
    lines: part(3),
    facts: [
      { label: 'PMI(neural, network)', value: '5.13', hot: true },
      { label: 'PMI(the, network)', value: '0.15' },
      { label: 'Vector size', value: '100' },
      { label: 'Neighbours of red', value: 'amber, blue, green' },
    ],
    view: () => row(
      table({ title: 'nearest words after PPMI + SVD', cols: ['neighbours'],
        rows: [['regularise, learning, variance, underfitting'], ['amber, blue, green, spots'], ['confusion, multiplications, multiplication'], ['epoch, xb, opt, falling']],
        lead: (i) => ['overfitting', 'red', 'matrix', 'loss'][i], rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_PPMI, 'python', 'ppmi_svd.py'), output(OUT_PPMI, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 4 || i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'word2vec',
    title: 'word2vec: learn vectors by predicting neighbours',
    kind: 'Step',
    body: [
      '<strong>word2vec</strong> (Mikolov et al., 2013) learns vectors by prediction instead of counting. In <strong>skip-gram</strong>, each word predicts the words around it. Every word has two vectors: v when it is the centre word and u when it is a context word. The score of a pair is σ(v · u).',
      'Predicting over the whole vocabulary would need a softmax over 3,000 (or 3 million) words per pair. <strong>Negative sampling</strong> turns it into a yes/no task: push σ(v · u) up for the real neighbour and down for 5 random “noise” words. The loss is −log σ(v·u_real) − Σ log σ(−v·u_noise).',
      'On 325,926 pairs from the course text, 5 epochs took about 9 seconds and the loss fell from 2.81 to <strong>2.01</strong>. Neighbours: python → compiled, duck, loops, venv; red → blue, amber; overfitting → regularise, underfitting. With a corpus of billions of words, the same method gives the famous high-quality vectors.',
    ],
    example: { title: 'One training pair', steps: [
      'Centre “loss”, real neighbour “falling”: raise σ(v_loss · u_falling).',
      'Draw 5 noise words, for example “python”: lower σ(v_loss · u_python).',
      'Gradient step on just those 7 vectors.',
      'Repeat for hundreds of thousands of pairs.',
    ] },
    note: { title: 'Watch out', text: 'Small corpora give noisy neighbours (“loss” also got wild and xb, a variable name in the code). Quality grows with data: the original vectors were trained on about 100 billion words of news. For real work, start from pretrained vectors or a pretrained model.' },
    plain: [
      { term: 'skip-gram', means: 'Training a word to predict its neighbours.', everyday: 'Guessing who is at a party from one guest.', ai: 'word2vec’s main mode.' },
      { term: 'negative sampling', means: 'Contrasting a real pair with a few random fake ones.', everyday: 'Learning a face by comparing it with strangers.', ai: 'Avoids a full softmax; used in many contrastive methods.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Training pairs', value: '325,926' },
      { label: 'Loss', value: '2.81 → 2.01', hot: true },
      { label: 'Time', value: '≈ 9 s on CPU' },
      { label: 'Noise words per pair', value: '5' },
    ],
    view: () => row(
      table({ title: 'word2vec neighbours, course text', cols: ['nearest words'],
        rows: [['compiled, duck, loops, venv'], ['blue, ruler, bowl, valley'], ['high, regularise, watch, underfitting'], ['adjacency, stretches, confusion']],
        lead: (i) => ['python', 'red', 'overfitting', 'matrix'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_W2V, 'python', 'word2vec.py'), output(OUT_W2V, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Details',
    title: 'Inside word2vec: subsampling, noise words, the score',
    kind: 'Step',
    body: [
      '<strong>Subsampling</strong>: very frequent words are dropped at random while making pairs, keeping each with probability about √(t ÷ f). “the” appears 8,316 times and was kept <strong>13%</strong> of the time, “model” 41%, “gradient” 95%, “overfitting” always. Training time goes to informative pairs.',
      '<strong>Noise distribution</strong>: negative words are drawn in proportion to count^0.75, not count. That lowers “the” from 6.34% of draws to 2.26% and raises rare words a little, so the model also learns to separate rare words.',
      'After training, σ(v · u) reads as a probability that two words are real neighbours: loss and falling <strong>0.94</strong>, loss and validation 0.85, loss and python <strong>0.02</strong>. The model has learned which words go together.',
    ],
    example: { title: 'Skip-gram or CBOW', steps: [
      'Skip-gram: the word predicts its context. Better for rare words.',
      'CBOW: the averaged context predicts the word. Faster.',
      'Common settings: 100 to 300 dimensions, window 5, 5 to 20 negatives.',
      'Libraries: gensim’s Word2Vec, or fastText.',
    ] },
    note: { title: 'In AI', text: 'Contrasting a real pair against random negatives is the same idea behind CLIP (images and captions) and modern sentence-embedding training, where other items in the batch act as the negatives.' },
    plain: [
      { term: 'subsampling', means: 'Randomly skipping very common words during training.', everyday: 'Not counting every “um” in a speech.', ai: 'Faster training, better rare-word vectors.' },
      { term: 'noise distribution', means: 'How negative words are drawn.', everyday: 'Which strangers you compare against.', ai: 'count^0.75 in word2vec.' },
    ],
    lines: part(5),
    facts: [
      { label: '“the” kept', value: '13%' },
      { label: '“the” as noise', value: '6.34% → 2.26%' },
      { label: 'σ(loss, falling)', value: '0.94', hot: true },
      { label: 'σ(loss, python)', value: '0.02' },
    ],
    view: () => row(
      table({ title: 'subsampling and noise', cols: ['count', 'kept', 'noise share'],
        rows: [['8,316', '13%', '2.26%'], ['780', '41%', '0.38%'], ['146', '95%', '0.11%'], ['23', '100%', '0.03%']],
        lead: (i) => ['the', 'model', 'gradient', 'overfitting'][i], rowTone: (i) => (i === 0 ? 'drop' : '') }),
      col(codeBox(PY_DETAIL, 'python', 'inside_word2vec.py'), output(OUT_DETAIL, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Analogies',
    title: 'Analogies: king − man + woman',
    kind: 'Step',
    body: [
      'Directions in the vector space can carry meaning. If “king” minus “man” is roughly a “royal” direction, then adding it to “woman” should land near “queen”. On a made-up corpus of 20,000 sentences about kings, queens, boys and girls (with he/she, his/her, throne, school, work), PPMI + SVD vectors gave: man : king = woman : <strong>queen</strong>, boy : prince = girl : <strong>princess</strong>.',
      'Not every analogy works: man : father = woman : ? gave aunt first and mother second. And the famous result needs a trick: the input words are removed from the answers. Without removing them, the nearest word to king − man + woman is <strong>king</strong> itself.',
      'So analogies are a neat illustration that directions mean something, not a reliable test of quality. Embeddings also learn the biases of their text: on news data, occupation words lean towards one gender. Check this before using vectors in decisions about people.',
    ],
    example: { title: 'Doing the sum', steps: [
      'q = v(king) − v(man) + v(woman).',
      'Score every word by cosine with q.',
      'Drop king, man and woman from the list.',
      'Answer: the top remaining word.',
    ] },
    note: { title: 'Watch out', text: 'The corpus here is made up so the result is clear. On real data analogies are hit and miss; papers report accuracy on standard test sets (for example the Google analogy set), and the answer depends heavily on removing the input words.' },
    plain: [
      { term: 'analogy task', means: 'a is to b as c is to ?, answered with vector arithmetic.', everyday: 'Paris is to France as Tokyo is to Japan.', ai: 'An old benchmark for embeddings.' },
      { term: 'embedding bias', means: 'Stereotypes in the training text that show up in vector directions.', everyday: 'Picking up a prejudice from what you read.', ai: 'Audit before using in hiring or scoring.' },
    ],
    lines: part(6),
    facts: [
      { label: 'man : king = woman :', value: 'queen', hot: true },
      { label: 'boy : prince = girl :', value: 'princess' },
      { label: 'man : father = woman :', value: 'aunt (mother 2nd)' },
      { label: 'Inputs kept', value: 'answer is king' },
    ],
    view: () => row(
      table({ title: 'analogies, top two answers', cols: ['answers'],
        rows: [['queen, prince'], ['princess, king'], ['aunt, mother'], ['king, queen']],
        lead: (i) => ['man : king = woman : ?', 'boy : prince = girl : ?', 'man : father = woman : ?', 'king − man + woman, inputs kept'][i], rowTone: (i) => (i < 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_ANALOGY, 'python', 'analogies.py'), output(OUT_ANALOGY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 || i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Subwords',
    title: 'fastText idea: vectors for words never seen',
    kind: 'Step',
    body: [
      'word2vec has no vector for a word it never saw, or for a typo. <strong>fastText</strong> (Bojanowski et al., 2017) represents a word as the sum of vectors for its <strong>character n-grams</strong>: “where” with edge marks is <wh, whe, her, ere, ere> and so on, 12 pieces of length 3 to 5.',
      'Here the idea is shown cheaply: learn a vector for each of 16,025 n-grams so that each known word’s n-grams add up to its word2vec vector (one ridge regression). Then build vectors for new words from their pieces.',
      '“regularization” (the course spells it with an s) lands next to regularise, optimization and regularisation. The typo “tokenizaton” lands on tokenizer and tokenizing. Shared pieces carry meaning, the same reason subword tokenizers work.',
    ],
    example: { title: 'Why it helps', steps: [
      'Morphology: walk, walked, walking share “walk”.',
      'Typos still share most n-grams with the right word.',
      'Languages with many word forms (Turkish, Finnish, Urdu) gain most.',
      'Cost: a much bigger table of n-gram vectors.',
    ] },
    note: { title: 'In AI', text: 'Modern models solve unseen words with subword tokenization instead (previous lesson): the word is split into known tokens, each with its own embedding, and the Transformer combines them.' },
    plain: [
      { term: 'character n-gram', means: 'A run of n letters inside a word.', everyday: 'Syllable-sized chunks.', ai: 'fastText’s building blocks.' },
      { term: 'OOV word', means: 'A word not in the vocabulary.', everyday: 'A name you have never heard.', ai: 'fastText can still embed it.' },
    ],
    lines: part(7),
    facts: [
      { label: 'n-grams of “where”', value: '12' },
      { label: 'n-gram vectors', value: '16,025' },
      { label: '“tokenizaton” →', value: 'tokenizer', hot: true },
      { label: '“regularization” →', value: 'regularise' },
    ],
    view: () => row(
      table({ title: 'vectors built from n-grams', cols: ['in vocabulary?', 'nearest words'],
        rows: [['no', 'regularise, optimization, regularisation'], ['no', 'tokenizer, tokenizing, hf, token'], ['yes', 'overfit, underfit, pulls']],
        lead: (i) => ['regularization', 'tokenizaton', 'overfit'][i], rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_FT, 'python', 'subword_vectors.py'), output(OUT_FT, { title: 'Output', tone: (i) => (i === 3 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Context',
    title: 'Static vs contextual: one vector for “bank”',
    kind: 'Step',
    body: [
      'Every method so far is <strong>static</strong>: one vector per word, whatever the sentence. In a made-up corpus where “bank” appears with river words half the time and money words half the time, its vector sits between the two: similarity 0.75 to river and 0.65 to money. Neither meaning is clear.',
      'A <strong>contextual</strong> embedding is computed from the sentence. A hand-made version: mix the word’s vector with the average of the other words. In “fish bank boat” the mixed “bank” moves to river (<strong>0.98</strong>) and away from money (0.19); in “cash bank loan” the reverse (0.97 to money).',
      'Transformers do this properly: attention learns how much of each other word to mix in, layer after layer (next lesson). That is why BERT and GPT embeddings handle words with several meanings, and why static vectors are now mostly used where speed and size matter.',
    ],
    example: { title: 'Timeline', steps: [
      '2013 word2vec, 2014 GloVe, 2017 fastText: static.',
      '2018 ELMo: contextual, from LSTMs.',
      '2018 BERT, GPT: contextual, from Transformers.',
      'Today: an LLM’s hidden states are contextual embeddings.',
    ] },
    note: { title: 'Watch out', text: 'The 50/50 mix here is a toy, chosen by hand. Real models learn the weights per word pair, which is the subject of the Attention Mechanisms lesson.' },
    plain: [
      { term: 'static embedding', means: 'One fixed vector per word.', everyday: 'A dictionary entry that lists every meaning together.', ai: 'word2vec, GloVe, fastText.' },
      { term: 'contextual embedding', means: 'A vector recomputed for each use of a word.', everyday: 'Understanding a word from the sentence around it.', ai: 'BERT, GPT hidden states.' },
      { term: 'polysemy', means: 'One word with several meanings.', everyday: 'Bank of a river, bank for money.', ai: 'Where static vectors fail.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Static bank-river', value: '0.75' },
      { label: 'Static bank-money', value: '0.65' },
      { label: 'In “fish bank boat”', value: 'river 0.98', hot: true },
      { label: 'In “cash bank loan”', value: 'money 0.97' },
    ],
    view: () => row(
      table({ title: '“bank”: similarity to river and money', cols: ['river', 'money'],
        rows: [['0.75', '0.65'], ['0.98', '0.19'], ['0.21', '0.97']], lead: (i) => ['static vector', 'fish bank boat', 'cash bank loan'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_CTX, 'python', 'contextual.py'), output(OUT_CTX, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Sentences',
    title: 'Sentence vectors by averaging, and a small search',
    kind: 'Step',
    body: [
      'The simplest <strong>sentence embedding</strong> is the average of its word vectors, normalised to length 1. Each paragraph of the course becomes one vector, and a search is cosine similarity between the question and every paragraph.',
      'Asked “remove missing values from a table”, averaged word2vec found the paragraphs about fillna and the median. <strong>TF-IDF</strong> (keyword matching) returned “Missing by 4 m hurts more than twice as much as missing by 2 m”, a match on the word “missing” in the wrong sense. Vectors match meaning; keywords match spelling. For the overfitting question both found sensible paragraphs.',
      'Averaging has a hard limit: “the dog bites the man” and “the man bites the dog” get similarity <strong>1.0</strong>, because order is thrown away. Real systems use models trained for sentences (sentence-transformers, embedding APIs) and often combine them with keyword search (hybrid search).',
    ],
    example: { title: 'A semantic search, step by step', steps: [
      'Embed every document once and store the vectors.',
      'Embed the query with the same model.',
      'Score by cosine (dot product of normalised vectors).',
      'Return the top k; check quality with recall@k on known answers.',
    ] },
    note: { title: 'In AI', text: 'This is the retrieval half of RAG: embed documents, store them in a vector database, embed the question, fetch the nearest chunks, and give them to the LLM. The Semantic Search lesson later in this section goes deeper.' },
    plain: [
      { term: 'sentence embedding', means: 'One vector for a whole sentence or paragraph.', everyday: 'A one-line summary card.', ai: 'Used for search, clustering, RAG.' },
      { term: 'TF-IDF', means: 'Word counts weighted down for common words.', everyday: 'Highlighting rare words in a text.', ai: 'A strong keyword baseline.' },
      { term: 'hybrid search', means: 'Keyword and vector search combined.', everyday: 'Checking both the index and the summary.', ai: 'Common in production RAG.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Vector search', value: 'found fillna paragraph', hot: true },
      { label: 'TF-IDF', value: 'wrong “missing”' },
      { label: 'Word order', value: 'lost: similarity 1.0' },
      { label: 'Used in', value: 'RAG retrieval' },
    ],
    view: () => row(
      table({ title: '“remove missing values from a table”', cols: ['top result'],
        rows: [['Then decide per column. A missing rating can be filled: fillna(med) …'], ['Missing by 4 m hurts more than twice as much as …']],
        lead: (i) => ['averaged word2vec', 'TF-IDF'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_SENT, 'python', 'sentence_search.py'), output(OUT_SENT, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 7 ? 'drop' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'In models',
    title: 'Embeddings inside a model: padding, pretrained, tied',
    kind: 'Step',
    body: [
      'In a network the embedding table is a normal layer trained by backpropagation. With <strong>padding_idx=0</strong> the pad row gets a zero gradient (it never learns), while a real token’s row gets a gradient each time it is used.',
      'You can start from <strong>pretrained</strong> vectors with nn.Embedding.from_pretrained, frozen (freeze=True) when data is small, or fine-tuned when there is enough. This was the standard recipe before pretrained Transformers.',
      'Tables are big: GPT-2 small’s is 50,257 × 768 = <strong>38.6M</strong> parameters, 154 MB in float32. <strong>Weight tying</strong> makes the output layer (hidden state → a score per token) reuse the same matrix, which saves another 38.6M parameters and often trains better. GPT-2 does this.',
    ],
    example: { title: 'Choosing the width', steps: [
      'Word vectors: 100 to 300.',
      'BERT base, GPT-2 small: 768.',
      'Large LLMs: 4,096 to 16,384.',
      'Rule: wider holds more, costs more memory and data.',
    ] },
    note: { title: 'Watch out', text: 'If you add new tokens to a tokenizer (special tokens, a new language), the embedding table must grow too (resize_token_embeddings in Hugging Face), and the new rows start random, so they need training.' },
    plain: [
      { term: 'padding_idx', means: 'The id whose row is fixed and never trained.', everyday: 'An empty chair nobody sits in.', ai: 'Pads do not learn.' },
      { term: 'freezing', means: 'Stopping a layer’s weights from changing.', everyday: 'Laminating a page.', ai: 'Keeps pretrained vectors as they are.' },
      { term: 'weight tying', means: 'Input and output layers share one matrix.', everyday: 'One dictionary used to read and to write.', ai: 'Saves V × d parameters.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Pad row gradient', value: '0' },
      { label: 'GPT-2 table', value: '38.6M params', hot: true },
      { label: 'float32 size', value: '154 MB' },
      { label: 'Tying saves', value: '38.6M params' },
    ],
    view: () => row(
      col(
        table({ title: 'GPT-2 small, input and output tables', cols: ['parameters'],
          rows: [['77,194,752'], ['38,597,376']], lead: (i) => ['separate', 'tied'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
        callout('Similar contexts → similar vectors. Contextual models recompute them per sentence.', 'hot'),
      ),
      col(codeBox(PY_MODEL, 'python', 'embedding_layer.py'), output(OUT_MODEL, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about word embeddings',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 5 and 7 are the most common: explain skip-gram with negative sampling, why the tricks matter, and static vs contextual. Be ready to compute a cosine and a PMI by hand (practice 1 and 2).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Do not claim that analogies prove an embedding is good. Say they illustrate that directions carry meaning, and that you would evaluate on the real task (search recall, classification accuracy).' },
    view: () => row(col(...EMB_QA.slice(0, 5)), col(...EMB_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only NumPy.',
      'Exercises 1 to 3 are the hand calculations asked in NLP interviews; 5 is the sizing question.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Install gensim, train Word2Vec on corpus.txt with window 5 and 10 negatives, and compare its neighbours with the ones from step 4. Then try FastText from gensim and ask it for vectors of misspelled words.' },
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
