// 10 · Reranking: a second, more careful pass over the first-stage results,
// measured on a toy corpus. Retrieve then rerank, bi-encoders against
// cross-encoders, how many candidates to rerank, reranker scores as a
// confidence threshold, late interaction (ColBERT-style MaxSim), mixing in
// freshness, LLMs as rerankers and their cost, long chunks and input limits,
// skipping the reranker when the first stage is sure, and measuring with
// MRR and nDCG. 10 Retrieval Strategies covers the first stage; 10 Hybrid
// Search covers merging keyword and vector results.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 and
// scikit-learn 1.10 (run, not typed). The corpus is the same 12 made-up help
// guides built in code (96 sections, 288 facts). The first stage uses TF-IDF
// vectors so results repeat exactly. The cross-encoder is a rule-based
// stand-in that reads the question with each sentence and a small table of
// word meanings; a real one is a trained transformer. LLM replies and the
// price are examples, marked in the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TWO = String.raw`# 1. Retrieve, then rerank: two stages
import re, random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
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
        chunks.append({'doc': f'{a} guide', 'heading': e.capitalize(), 'status': 'current', 'text': f'Lumen Notes {a} guide > {e.capitalize()}: ' + ' '.join(sents)})

class Retriever:                                     # stands in for embed + vector search (TF-IDF so results repeat)
    def __init__(self, chunks):
        self.chunks = chunks; self.vec = TfidfVectorizer(sublinear_tf=True, stop_words='english').fit([c['text'] for c in chunks])
        self.M = self.vec.transform([c['text'] for c in chunks])
    def scores(self, q): return (self.M @ self.vec.transform([q]).T).toarray().ravel()
    def search(self, q, k=20, where=None):
        s = self.scores(q)
        if where: s = np.where([all(c.get(f) == x for f, x in where.items()) for c in self.chunks], s, -1)
        top = np.argsort(-s)[:k]; return [int(j) for j in top if s[j] >= 0]
R = Retriever(chunks)

# Stand-in for a cross-encoder (a transformer that reads "question [SEP] passage" and returns one relevance score).
# It reads the question together with the header and each sentence, using a small table of what words mean,
# so it runs offline and repeats exactly. A real one (for example a BGE or MiniLM reranker) learns this from data.
STOP = set('how many much long often is are there in can i the a for of to do does on and up what which it its'.split())
KNOW = {'attachments': 'files', 'add': 'accepts', 'space': 'megabytes', 'people': 'members', 'join': 'allows', 'phones': 'devices',
        'laptops': 'devices', 'use': 'works', 'update': 'refreshes', 'kept': 'keeps', 'stuff': 'items', 'wait': 'waits', 'document': 'pages',
        'big': 'handles', 'syncing': 'sync', 'payments': 'billing', 'exporting': 'export', 'importing': 'import', 'searching': 'search',
        'shared': 'sharing', 'subscriptions': 'plans', 'administrators': 'admin', 'phone': 'mobile', 'connected': 'integrations'}
def words(t): return [KNOW.get(w, w) for w in re.findall(r'[a-z]+', t.lower()) if w not in STOP]
def cross_score(q, c, max_words=10_000):
    head, body = c['text'].split(': ', 1)
    body = ' '.join(body.split()[:max_words])                     # real cross-encoders cut long input (often 512 tokens)
    qw = set(words(q)); hw = set(words(head))
    best = max(len(qw & (hw | set(words(s)))) for s in re.split(r'(?<=\.) ', body))
    z = 2.0 * len(qw & hw) + 1.5 * best - 6.0
    return 1 / (1 + np.exp(-z))                                   # a probability-like score between 0 and 1
calls = 0
def rerank(q, cands):
    global calls; calls += len(cands)                             # one model call per (question, chunk) pair
    return sorted(cands, key=lambda j: -cross_score(q, chunks[j]))
def at(rank_list, f, k): return f['chunk'] in rank_list[:k]

f = facts[1]
first = R.search(f['casual'], 20)
print(f'{len(chunks)} chunks. Casual question: {f["casual"]!r}  (right chunk {f["chunk"]})')
print('first stage top 5:', first[:5], '  reranked top 5:', rerank(f['casual'], first)[:5])
for style in ('direct', 'casual'):
    fs = [R.search(f[style], 20) for f in facts]
    rr = [rerank(f[style], c) for f, c in zip(facts, fs)]
    print(f'{style:7} first stage top 1 {np.mean([at(c, f, 1) for f, c in zip(facts, fs)]):6.1%}  top 3 {np.mean([at(c, f, 3) for f, c in zip(facts, fs)]):6.1%}'
          f'  | reranked top 1 {np.mean([at(c, f, 1) for f, c in zip(facts, rr)]):6.1%}  top 3 {np.mean([at(c, f, 3) for f, c in zip(facts, rr)]):6.1%}'
          f'  | ceiling (in top 20) {np.mean([at(c, f, 20) for f, c in zip(facts, fs)]):6.1%}')
print(f'Model calls: {calls} for {2 * len(facts)} questions = {calls // (2 * len(facts))} per question')`;
const OUT_TWO = String.raw`96 chunks. Casual question: 'How long is stuff kept in the tracker for syncing?'  (right chunk 0)
first stage top 5: [63, 65, 78, 92, 28]   reranked top 5: [0, 65, 28, 54, 63]
direct  first stage top 1  88.2%  top 3  99.7%  | reranked top 1 100.0%  top 3 100.0%  | ceiling (in top 20) 100.0%
casual  first stage top 1   8.3%  top 3  26.0%  | reranked top 1  86.1%  top 3  92.0%  | ceiling (in top 20) 100.0%
Model calls: 11540 for 576 questions = 20 per question`;
const PY_BICROSS = String.raw`# 2. Bi-encoder vs cross-encoder: what each one sees, and what it costs
def sentences(c): return re.split(r'(?<=\.) ', c['text'].split(': ', 1)[1])
whole, part = [], []
for f in facts:
    c = chunks[f['chunk']]; qv = R.vec.transform([f['direct']])
    answer = [s for s in sentences(c) if f['unit'] in s][0]                # the one sentence that answers
    whole.append((R.M[f['chunk']] @ qv.T).toarray()[0, 0])
    part.append((R.vec.transform([c['text'].split(': ')[0] + ': ' + answer]) @ qv.T).toarray()[0, 0])
print(f'one vector per chunk ({len(sentences(chunks[0]))} sentences): cosine with direct questions, mean {np.mean(whole):.3f}')
print(f'header + only the sentence that answers:            mean {np.mean(part):.3f}  (the other sentences dilute the chunk vector)')
fs = [R.search(f['casual'], 20) for f in facts]
everything = [rerank(f['casual'], list(range(len(chunks)))) for f in facts]
print(f'casual, rerank all {len(chunks)} chunks: top 1 {np.mean([at(c, f, 1) for f, c in zip(facts, everything)]):6.1%}   rerank top 20: '
      f'{np.mean([at(rerank(f["casual"], c), f, 1) for f, c in zip(facts, fs)]):6.1%}')
for n in (96, 100_000, 10_000_000):
    print(f'{n:>10,} chunks, model calls per question: bi-encoder 1 (chunks encoded once, ahead of time) | cross-encoder on all {n:,} | two stages 1 + 20')`;
const OUT_BICROSS = String.raw`one vector per chunk (10 sentences): cosine with direct questions, mean 0.426
header + only the sentence that answers:            mean 0.716  (the other sentences dilute the chunk vector)
casual, rerank all 96 chunks: top 1  85.8%   rerank top 20:  86.1%
        96 chunks, model calls per question: bi-encoder 1 (chunks encoded once, ahead of time) | cross-encoder on all 96 | two stages 1 + 20
   100,000 chunks, model calls per question: bi-encoder 1 (chunks encoded once, ahead of time) | cross-encoder on all 100,000 | two stages 1 + 20
10,000,000 chunks, model calls per question: bi-encoder 1 (chunks encoded once, ahead of time) | cross-encoder on all 10,000,000 | two stages 1 + 20`;
const PY_DEPTH = String.raw`# 3. How many candidates to rerank: recall of the first stage vs cost
for n in (3, 5, 10, 20, 50):
    fs = [R.search(f['casual'], n) for f in facts]; rr = [rerank(f['casual'], c) for f, c in zip(facts, fs)]
    print(f'N = {n:2}: right chunk among candidates {np.mean([at(c, f, n) for f, c in zip(facts, fs)]):6.1%}   reranked top 1 '
          f'{np.mean([at(c, f, 1) for f, c in zip(facts, rr)]):6.1%}   top 3 {np.mean([at(c, f, 3) for f, c in zip(facts, rr)]):6.1%}   model calls per question {n}')`;
const OUT_DEPTH = String.raw`N =  3: right chunk among candidates  26.0%   reranked top 1  26.0%   top 3  26.0%   model calls per question 3
N =  5: right chunk among candidates  37.8%   reranked top 1  37.8%   top 3  37.8%   model calls per question 5
N = 10: right chunk among candidates  67.7%   reranked top 1  60.4%   top 3  64.9%   model calls per question 10
N = 20: right chunk among candidates 100.0%   reranked top 1  86.1%   top 3  92.0%   model calls per question 20
N = 50: right chunk among candidates 100.0%   reranked top 1  86.1%   top 3  92.0%   model calls per question 50`;
const PY_THRESH = String.raw`# 4. Reranker scores as a confidence: refuse questions the documents cannot answer
OUT_OF_SCOPE = ['How do I bake sourdough bread?', 'Who won the football match yesterday?', 'What is the capital of Peru?', 'Can you recommend a good film?',
                'How tall is Mount Everest?', 'What should I cook for dinner tonight?', 'How do I change a car tyre?', 'Is it going to rain tomorrow?',
                'Translate hello into French.', 'What is the best laptop to buy?', 'How many members can join my gym?', 'How many days are in a leap year?']
def best(q): c = rerank(q, R.search(q, 20)); return c[0], cross_score(q, chunks[c[0]])
cas = [best(f['casual']) for f in facts]; out = np.array([best(q)[1] for q in OUT_OF_SCOPE])
right = np.array([s for (j, s), f in zip(cas, facts) if j == f['chunk']]); wrong = np.array([s for (j, s), f in zip(cas, facts) if j != f['chunk']])
for name, s in (('casual, right chunk on top', right), ('casual, wrong chunk on top', wrong), ('unrelated questions', out)):
    print(f'reranker score, {name:27} lowest {s.min():.3f}   median {np.median(s):.3f}   highest {s.max():.3f}   ({len(s)})')
for t in (0.1, 0.5, 0.7, 0.9):
    print(f'threshold {t}: answers {np.mean([s >= t and j == f["chunk"] for (j, s), f in zip(cas, facts)]):6.1%} of casual questions with the right chunk, '
          f'answers {np.mean([s >= t and j != f["chunk"] for (j, s), f in zip(cas, facts)]):5.1%} from a wrong chunk, refuses {np.mean(out < t):6.1%} of unrelated')`;
const OUT_THRESH = String.raw`reranker score, casual, right chunk on top  lowest 0.076   median 0.982   highest 0.999   (248)
reranker score, casual, wrong chunk on top  lowest 0.076   median 0.269   highest 0.622   (40)
reranker score, unrelated questions         lowest 0.002   median 0.002   highest 0.047   (12)
threshold 0.1: answers  85.8% of casual questions with the right chunk, answers 12.2% from a wrong chunk, refuses 100.0% of unrelated
threshold 0.5: answers  85.1% of casual questions with the right chunk, answers  5.9% from a wrong chunk, refuses 100.0% of unrelated
threshold 0.7: answers  83.3% of casual questions with the right chunk, answers  0.0% from a wrong chunk, refuses 100.0% of unrelated
threshold 0.9: answers  77.4% of casual questions with the right chunk, answers  0.0% from a wrong chunk, refuses 100.0% of unrelated`;
const PY_COLBERT = String.raw`# 5. Late interaction (ColBERT-style): one vector per token, scored with MaxSim
# Stand-in: each token vector is one-hot over the vocabulary after the synonym table. Real ColBERT learns a
# 128-number vector per token, so related words score close to 1 without any table.
vocab = sorted({w for c in chunks for w in words(c['text'])} | {w for f in facts for w in words(f['casual'])})
idx = {w: i for i, w in enumerate(vocab)}
doc_tokens = [np.eye(len(vocab), dtype=np.float32)[[idx[w] for w in words(c['text'])]] for c in chunks]   # stored ahead of time
df = np.sum([t.max(0) for t in doc_tokens], axis=0); idf = np.log(len(chunks) / (1 + df)) + 1
def maxsim(q, toks):                                    # each question token takes its best match in the chunk, then sum
    qt = np.eye(len(vocab), dtype=np.float32)[[idx[w] for w in words(q) if w in idx]]
    return float(((qt @ toks.T).max(1) * (qt @ idf)).sum())
for name, rank in (('one vector per chunk (first stage)', lambda q: R.search(q, 3)),
                   ('late interaction, MaxSim', lambda q: list(np.argsort([-maxsim(q, t) for t in doc_tokens])[:3])),
                   ('cross-encoder on the top 20', lambda q: rerank(q, R.search(q, 20)))):
    rr = [rank(f['casual']) for f in facts]
    print(f'{name:35} casual top 1 {np.mean([at(c, f, 1) for f, c in zip(facts, rr)]):6.1%}   top 3 {np.mean([at(c, f, 3) for f, c in zip(facts, rr)]):6.1%}')
n_tok = sum(len(t) for t in doc_tokens)
print(f'vectors stored: {len(chunks)} (one per chunk) vs {n_tok:,} (one per token); at 128 numbers x 2 bytes: '
      f'{len(chunks) * 256 / 1024:.0f} KB vs {n_tok * 256 / 1024:.0f} KB')`;
const OUT_COLBERT = String.raw`one vector per chunk (first stage)  casual top 1   8.3%   top 3  26.0%
late interaction, MaxSim            casual top 1  55.6%   top 3  79.2%
cross-encoder on the top 20         casual top 1  86.1%   top 3  92.0%
vectors stored: 96 (one per chunk) vs 5,201 (one per token); at 128 numbers x 2 bytes: 24 KB vs 1300 KB`;
const PY_FRESH = String.raw`# 6. Mixing the reranker score with other signals: freshness
old = []
for j, c in enumerate(chunks):
    if c['doc'] in ('Sync guide', 'Billing guide', 'Mobile guide', 'Plans guide'):     # an archived 2024 copy with older numbers
        text = re.sub(r'\d+', lambda m: str(int(m.group()) // 2 + 1), c['text']).replace(' guide >', ' guide (2024 version) >')
        old.append({**c, 'status': 'archived', 'text': text, 'current': j})
allc = chunks + old; R2 = Retriever(allc)
ver = [f for f in facts if chunks[f['chunk']]['doc'] in ('Sync guide', 'Billing guide', 'Mobile guide', 'Plans guide')]
def final(q, w_fresh):
    cands = R2.search(q, 20)
    return sorted(cands, key=lambda j: -(cross_score(q, allc[j]) + w_fresh * (allc[j]['status'] == 'current')))
old_q = [f['casual'][:-1] + ' in the 2024 version?' for f in ver]
for w in (0.0, 0.05, 0.3, 1.0):
    top = [final(f['casual'], w)[0] for f in ver]; top_old = [final(q, w)[0] for q in old_q]
    print(f'freshness boost {w:4}: current questions, current chunk on top {np.mean([t == f["chunk"] for t, f in zip(top, ver)]):6.1%}   |   '
          f'questions about the 2024 version, old copy on top {np.mean([allc[t]["status"] == "archived" for t in top_old]):6.1%}')
print(f'{len(ver)} casual questions each, e.g. {old_q[0]!r}')`;
const OUT_FRESH = String.raw`freshness boost  0.0: current questions, current chunk on top  96.9%   |   questions about the 2024 version, old copy on top 100.0%
freshness boost 0.05: current questions, current chunk on top 100.0%   |   questions about the 2024 version, old copy on top  93.8%
freshness boost  0.3: current questions, current chunk on top 100.0%   |   questions about the 2024 version, old copy on top  90.6%
freshness boost  1.0: current questions, current chunk on top 100.0%   |   questions about the 2024 version, old copy on top  25.0%
96 casual questions each, e.g. 'How many attachments can I add to the tracker for syncing in the 2024 version?'`;
const PY_LLM = String.raw`# 7. LLMs as rerankers: pointwise, listwise and the cost of each
def tokens(text): return round(len(text.split()) * 1.3)            # rough rule for English: about 1.3 tokens per word
cand = R.search(facts[1]['casual'], 20); q = facts[1]['casual']
LISTWISE = ('Rank these passages by how well they answer the question. Reply only with ids, best first, like [3] > [1] > [2].\n'
            f'Question: {q}\n' + '\n'.join(f'[{i + 1}] {chunks[j]["text"]}' for i, j in enumerate(cand)))
per_chunk = np.mean([tokens(c['text']) for c in chunks])
print(f'average chunk {per_chunk:.0f} tokens; listwise prompt for 20 candidates: {tokens(LISTWISE):,} tokens in one call')
reply = '[7] > [1] > [12] > [3]'                                    # what a model might send back
order_ids = [cand[int(i) - 1] for i in re.findall(r'\[(\d+)\]', reply)]
print('parsed reply:', order_ids, '(ids the model left out keep their first-stage order after these)')
def windows_needed(n, size=20, step=10): return 1 + max(0, -(-(n - size) // step))
for n in (20, 50, 100):
    print(f'{n:3} candidates: pointwise LLM {n} calls, about {n * (tokens(q) + per_chunk + 30):,.0f} tokens | listwise sliding window of 20 (step 10): '
          f'{windows_needed(n)} call{"s" if windows_needed(n) > 1 else ""}, about {windows_needed(n) * (20 * per_chunk + 60):,.0f} tokens')
PRICE = 1.0   # example: dollars per million input tokens; use your provider's real price
n_questions = 1_000_000
print(f'{n_questions:,} questions, listwise over 20 candidates: about {n_questions * tokens(LISTWISE) / 1e6 * PRICE:,.0f} dollars of input at the example price')`;
const OUT_LLM = String.raw`average chunk 107 tokens; listwise prompt for 20 candidates: 2,233 tokens in one call
parsed reply: [33, 63, 23, 78] (ids the model left out keep their first-stage order after these)
 20 candidates: pointwise LLM 20 calls, about 3,006 tokens | listwise sliding window of 20 (step 10): 1 call, about 2,206 tokens
 50 candidates: pointwise LLM 50 calls, about 7,516 tokens | listwise sliding window of 20 (step 10): 4 calls, about 8,826 tokens
100 candidates: pointwise LLM 100 calls, about 15,032 tokens | listwise sliding window of 20 (step 10): 9 calls, about 19,858 tokens
1,000,000 questions, listwise over 20 candidates: about 2,233 dollars of input at the example price`;
const PY_LONG = String.raw`# 8. Long chunks: the reranker only reads the first part
rng = random.Random(3); order = list(range(len(chunks))); rng.shuffle(order)
pages, where = [], {}
for p in range(len(chunks) // 4):                       # long FAQ pages: 4 sections each, one after another
    secs = order[4 * p:4 * p + 4]
    for pos, j in enumerate(secs): where[j] = (p, pos)
    pages.append({'text': f'Lumen Notes help page {p + 1}: ' + ' '.join(chunks[j]['text'].split(': ', 1)[0].split('> ')[1] + '. ' + chunks[j]['text'].split(': ', 1)[1] for j in secs)})
print(f'{len(pages)} pages of about {np.mean([len(p["text"].split()) for p in pages]):.0f} words; the reranker reads at most 128 here (real ones: often 512 tokens)')
def windows(text, size=128, stride=64):                 # overlapping windows, each scored with the page title
    head, body = text.split(': ', 1); w = body.split()
    return [{'text': head + ': ' + ' '.join(w[i:i + size])} for i in range(0, max(1, len(w) - size + stride), stride)]
def top_page(q, how):
    if how == 'cut': s = [cross_score(q, p, max_words=128) for p in pages]
    elif how == 'maxp': s = [max(cross_score(q, w) for w in windows(p['text'])) for p in pages]
    else: s = [max(cross_score(q, chunks[j]) for j in order[4 * i:4 * i + 4]) for i in range(len(pages))]   # split at headings
    return int(np.argmax(s))
for how, name in (('cut', 'first 128 words only'), ('maxp', 'windows of 128, best window'), ('split', 'split at headings, best part')):
    ok = [(where[f['chunk']][1], top_page(f['casual'], how) == where[f['chunk']][0]) for f in facts]
    print(f'{name:28} right page on top: ' + '   '.join(f'section {k + 1} {np.mean([o for pos, o in ok if pos == k]):6.1%}' for k in range(4)))`;
const OUT_LONG = String.raw`24 pages of about 315 words; the reranker reads at most 128 here (real ones: often 512 tokens)
first 128 words only         right page on top: section 1  43.1%   section 2  38.9%   section 3   4.2%   section 4   6.9%
windows of 128, best window  right page on top: section 1  37.5%   section 2  36.1%   section 3  25.0%   section 4  30.6%
split at headings, best part right page on top: section 1  95.8%   section 2  86.1%   section 3  84.7%   section 4  97.2%`;
const PY_SKIP = String.raw`# 9. Rerank only when the first stage is unsure
def gap(q):                                             # how far the first result is ahead of the second
    s = np.sort(R.scores(q))[::-1]; return s[0] - s[1]
for g in (None, 0.15, 0.10, 0.05):
    res = {}
    for style in ('direct', 'casual'):
        ok, used = [], 0
        for f in facts:
            q = f[style]; c = R.search(q, 20)
            if g is None or gap(q) < g: c = rerank(q, c); used += 1
            ok.append(c[0] == f['chunk'])
        res[style] = (np.mean(ok), used / len(facts))
    label = 'always rerank' if g is None else f'skip when gap >= {g}'
    print(f'{label:22} ' + '   '.join(f'{s}: right on top {a:6.1%}, reranked {u:6.1%}' for s, (a, u) in res.items()))`;
const OUT_SKIP = String.raw`always rerank          direct: right on top 100.0%, reranked 100.0%   casual: right on top  86.1%, reranked 100.0%
skip when gap >= 0.15  direct: right on top 100.0%, reranked  89.6%   casual: right on top  86.1%, reranked 100.0%
skip when gap >= 0.1   direct: right on top  99.7%, reranked  57.3%   casual: right on top  57.3%, reranked  62.8%
skip when gap >= 0.05  direct: right on top  97.9%, reranked  28.8%   casual: right on top  51.7%, reranked  56.2%`;
const PY_METRICS = String.raw`# 10. Measuring a reranker: MRR and nDCG, then choosing how many chunks to send
def mrr(ranked, f): return next((1 / (i + 1) for i, j in enumerate(ranked[:10]) if j == f['chunk']), 0.0)
def ndcg(ranked, f):                                     # one relevant chunk, so the ideal score is 1
    return next((1 / np.log2(i + 2) for i, j in enumerate(ranked[:10]) if j == f['chunk']), 0.0)
rows = {'first stage': [R.search(f['casual'], 20) for f in facts]}
rows['reranked'] = [rerank(f['casual'], c) for f, c in zip(facts, rows['first stage'])]
for name, rr in rows.items():
    print(f'{name:12} MRR@10 {np.mean([mrr(c, f) for f, c in zip(facts, rr)]):.3f}   nDCG@10 {np.mean([ndcg(c, f) for f, c in zip(facts, rr)]):.3f}   '
          + '  '.join(f'top {k} {np.mean([at(c, f, k) for f, c in zip(facts, rr)]):6.1%}' for k in (1, 3, 5, 10)))
print('to reach 90% of casual questions: first stage needs top',
      next(k for k in range(1, 21) if np.mean([at(c, f, k) for f, c in zip(facts, rows['first stage'])]) >= 0.9), 'chunks; reranked needs top',
      next(k for k in range(1, 21) if np.mean([at(c, f, k) for f, c in zip(facts, rows['reranked'])]) >= 0.9))`;
const OUT_METRICS = String.raw`first stage  MRR@10 0.222   nDCG@10 0.327   top 1   8.3%  top 3  26.0%  top 5  37.8%  top 10  67.7%
reranked     MRR@10 0.901   nDCG@10 0.925   top 1  86.1%  top 3  92.0%  top 5  96.5%  top 10 100.0%
to reach 90% of casual questions: first stage needs top 14 chunks; reranked needs top 3`;
const RRK_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Rerank by hand, then compare the rank of the right chunk
first = ['c4', 'c9', 'c2', 'c7', 'c5']                  # first-stage order; the right chunk is c7
score = {'c4': 0.12, 'c9': 0.40, 'c2': 0.08, 'c7': 0.91, 'c5': 0.33}
reranked = sorted(first, key=lambda c: -score[c])
print(f'P1 reranked {reranked}; right chunk rank {first.index("c7") + 1} -> {reranked.index("c7") + 1}; '
      f'reciprocal rank {1 / (first.index("c7") + 1):.2f} -> {1 / (reranked.index("c7") + 1):.2f}')

# P2. Reranker latency: pairs go to the model in batches
first_stage_ms, batch, batch_ms = 15, 16, 12
for n in (20, 50, 100):
    batches = -(-n // batch)                             # round up
    print(f'P2 N = {n}: {batches} batches, {first_stage_ms + batches * batch_ms} ms in total')

# P3. A reranker threshold
real_right = [0.97, 0.88, 0.93, 0.71, 0.99]; real_wrong = [0.42, 0.66]; unrelated = [0.03, 0.12, 0.01]
for t in (0.5, 0.7):
    print(f'P3 threshold {t}: answers {sum(s >= t for s in real_right)} of {len(real_right)} right, '
          f'{sum(s >= t for s in real_wrong)} of {len(real_wrong)} wrong; refuses {sum(s < t for s in unrelated)} of {len(unrelated)} unrelated')

# P4. Reranker score plus a freshness boost
cands = {'2025 guide': (0.84, True), '2023 guide': (0.90, False)}   # (reranker score, current?)
for boost in (0.05, 0.10):
    final = {k: s + boost * cur for k, (s, cur) in cands.items()}
    print(f'P4 boost {boost}: ' + ', '.join(f'{k} {v:.2f}' for k, v in final.items()) + f' -> top: {max(final, key=final.get)}')

# P5. nDCG@5 with graded relevance (2 = answers it, 1 = related, 0 = not relevant)
log2_rank = [1.0, 1.585, 2.0, 2.322, 2.585]               # log2(rank + 1) for ranks 1 to 5
ranking = [1, 0, 2, 0, 1]
dcg = sum(r / d for r, d in zip(ranking, log2_rank)); ideal = sum(r / d for r, d in zip(sorted(ranking, reverse=True), log2_rank))
print(f'P5 DCG {dcg:.3f}, ideal DCG {ideal:.3f}, nDCG@5 {dcg / ideal:.3f}')`;
const RRK_OUT_PRACTICE = String.raw`P1 reranked ['c7', 'c9', 'c5', 'c4', 'c2']; right chunk rank 4 -> 1; reciprocal rank 0.25 -> 1.00
P2 N = 20: 2 batches, 39 ms in total
P2 N = 50: 4 batches, 63 ms in total
P2 N = 100: 7 batches, 99 ms in total
P3 threshold 0.5: answers 5 of 5 right, 1 of 2 wrong; refuses 3 of 3 unrelated
P3 threshold 0.7: answers 5 of 5 right, 0 of 2 wrong; refuses 3 of 3 unrelated
P4 boost 0.05: 2025 guide 0.89, 2023 guide 0.90 -> top: 2023 guide
P4 boost 0.1: 2025 guide 0.94, 2023 guide 0.90 -> top: 2025 guide
P5 DCG 2.387, ideal DCG 3.131, nDCG@5 0.762`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['retrieve, then rerank', PY_TWO],
  ['bi-encoders and cross-encoders', PY_BICROSS],
  ['how many candidates', PY_DEPTH],
  ['reranker scores as a confidence', PY_THRESH],
  ['late interaction', PY_COLBERT],
  ['mixing in freshness', PY_FRESH],
  ['LLMs as rerankers', PY_LLM],
  ['long chunks and the input limit', PY_LONG],
  ['reranking only when needed', PY_SKIP],
  ['MRR and nDCG', PY_METRICS],
  ['practice: solutions', RRK_PY_PRACTICE],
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

const RRK_QA = [
  card('1. What is reranking, and why use two stages?', 'A first stage (vector search, BM25 or both) quickly returns 20 to 100 candidates; a slower, more accurate model then reorders them and the top few go to the LLM. Searching everything with the accurate model is too slow, and the fast model alone ranks poorly. In our lab, casual questions went from 8.3% right on top to 86.1% after reranking the top 20, and direct ones from 88.2% to 100% (step 1).'),
  card('2. What is the difference between a bi-encoder and a cross-encoder?', 'A bi-encoder embeds the question and each document separately, so document vectors are computed once, ahead of time, and search is one embedding plus a nearest-neighbour lookup. A cross-encoder reads the question and one document together and outputs a relevance score, so it can match the exact words and sentence that answer, but it must run once per pair at query time. One chunk vector also blends all its sentences: cosine with the question rose from 0.426 to 0.716 when only the answering sentence was kept (step 2).'),
  card('3. How many candidates should you rerank?', 'Enough that the right chunk is almost always among them, because the reranker cannot recover what the first stage missed. Cost grows linearly with N. Here the top 10 held the right chunk for 67.7% of casual questions and the top 20 for 100%; reranking 50 added nothing (step 3). Measure first-stage recall@N on real questions; 20 to 100 is common.'),
  card('4. Can reranker scores be used as a threshold?', 'Better than raw similarity, because cross-encoders are trained to output relevance, often as a probability. Our unrelated questions scored at most 0.047, right answers a median of 0.982 and wrong top results at most 0.622, so a threshold of 0.7 answered 83.3% correctly, answered none from a wrong chunk and refused every unrelated question (step 4). Still tune it on your data and recheck after changing models.'),
  card('5. What is late interaction (ColBERT)?', 'Every token of each document gets its own vector, stored ahead of time; at query time each question token finds its most similar document token (MaxSim) and the scores are summed. It sits between bi- and cross-encoders: it can search a whole index, and it matches individual words. In our stand-in it reached 55.6% top 1 against 8.3% for one vector per chunk and 86.1% for the cross-encoder, but stored 5,201 vectors instead of 96 (step 5).'),
  card('6. How do you combine a reranker with business signals such as freshness?', 'Add them to the reranker score with small weights, or use them as tie-breakers, rather than filtering. A boost of 0.05 for current documents put the current chunk on top for all current questions, while 93.8% of questions that asked for the 2024 version still got the old copy; a boost of 1.0 drowned the relevance score and only 25.0% did (step 6). Tune the weight on questions of both kinds.'),
  card('7. How can an LLM act as a reranker?', 'Pointwise: ask for a relevance score or yes/no per passage (one call per candidate). Listwise: put all candidates in one prompt and ask for an ordering such as [3] > [1] > [2]; for many candidates, slide a window of about 20 from the bottom up (RankGPT). Listwise for 20 chunks here was one call of about 2,233 tokens. LLMs can follow complex relevance rules but are slower and costlier than a cross-encoder, can show position bias, and may return invalid ids, so parse defensively (step 7).'),
  card('8. What happens when a chunk is longer than the reranker’s input limit?', 'The input is cut (often at 512 tokens), so anything later is invisible. Facts in sections 3 and 4 of our long pages were found 4.2% and 6.9% of the time with a 128-word limit. Scoring overlapping windows and taking the best (MaxP) recovered them to 25 to 31%, and splitting at headings with each section’s header kept 84.7 to 97.2% (step 8). Keep chunks within the limit and carry headers into each part.'),
  card('9. How do you cut reranking latency and cost?', 'Rerank fewer candidates, batch pairs on a GPU, use a smaller or distilled model, cache scores for repeated questions, and skip reranking when the first stage is clearly confident. In our test, skipping when the score gap was at least 0.10 reranked only 57.3% of direct questions and kept 99.7% right, but casual questions dropped from 86.1% to 57.3% because the first stage was confidently wrong (step 9). Tune skipping on realistic questions.'),
  card('10. How do you evaluate a reranker?', 'Use labelled question–chunk pairs and ranking metrics on the reranked list: MRR (1 / rank of the first right chunk), nDCG@k (rewards relevant chunks near the top, supports graded relevance), and recall@k for the k you will send. Here MRR@10 rose from 0.222 to 0.901 and nDCG@10 from 0.327 to 0.925; reaching 90% of casual questions needed the top 14 chunks before reranking and the top 3 after (step 10). Then check answer quality end to end (10 RAG Evaluation).'),
];

const RRK_PRACTICE_CARDS = [
  card('P1. Rerank by hand', 'First-stage order is c4, c9, c2, c7, c5 and the right chunk is c7. Reranker scores: c4 0.12, c9 0.40, c2 0.08, c7 0.91, c5 0.33. What is the new order, and the reciprocal rank of c7 before and after?'),
  card('P2. Reranker latency', 'The first stage takes 15 ms. The reranker scores pairs in batches of 16, each batch taking 12 ms. What is the total time for 20, 50 and 100 candidates?'),
  card('P3. A reranker threshold', 'Top scores: right answers 0.97, 0.88, 0.93, 0.71, 0.99; wrong top chunks 0.42, 0.66; unrelated questions 0.03, 0.12, 0.01. What does a threshold of 0.5 do, and one of 0.7?'),
  card('P4. Freshness boost', 'A 2025 guide scores 0.84 and is current; a 2023 guide scores 0.90 and is not. Final score = reranker score + boost if current. Which is on top with a boost of 0.05, and with 0.10?'),
  card('P5. nDCG@5', 'A ranking’s relevance grades are 1, 0, 2, 0, 1 (2 = answers it). With gain = grade / log2(rank + 1), what are DCG, ideal DCG and nDCG@5?'),
  card('Say it out loud', 'In one minute: “Our RAG search finds the right document somewhere in the top 20, but often not in the top 3. What would you add, and what would it cost?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-reranking',
  code,
  factsTitle: 'Reranking',
  factsFoot: 'Reranking reads the question with each candidate and reorders the first-stage results. Rerank enough candidates that the right one is almost always there, use reranker scores as a confidence, mix in freshness with small weights, keep chunks within the input limit, skip reranking only where the first stage is truly reliable, and measure with MRR and nDCG.',
  steps: [
  {
    label: 'Two stages',
    title: 'Retrieve, then rerank',
    kind: 'Concept',
    body: [
      'Vector search is fast because it compares one question vector with millions of precomputed chunk vectors. It is not very precise: the right chunk is usually in the top 20 or 50, but not always first. <strong>Reranking</strong> adds a second stage: a slower, more accurate model reads the question with each of those candidates, scores them, and only the best few go to the LLM.',
      'We reuse the help-guide corpus from 10 Retrieval Strategies: 96 sections, 288 facts, each asked directly and casually. The first stage (TF-IDF) put the right chunk first for <strong>8.3%</strong> of casual questions, but the right chunk was in its top 20 every time. Reranking those 20 put it first <strong>86.1%</strong> of the time; direct questions went from 88.2% to 100%.',
      'Our reranker is a stand-in: it reads the question with the header and each sentence, using a small table of word meanings, so the lesson runs offline. Real rerankers (Cohere Rerank, BGE reranker, Jina, a MiniLM cross-encoder) are trained transformers, but they play the same role at the same point in the pipeline.',
    ],
    example: { title: 'A two-stage search', steps: [
      'First stage: vector, keyword or hybrid search.',
      'Keep the top N candidates (20–100).',
      'Rerank: score each (question, chunk) pair.',
      'Send the top k (3–5) to the LLM.',
    ] },
    note: { title: 'In AI', text: 'Hosted rerank APIs take a question and a list of texts and return relevance scores. Open models run with the sentence-transformers CrossEncoder class. LangChain wraps them as a ContextualCompressionRetriever; LlamaIndex as node postprocessors.' },
    plain: [
      { term: 'reranker', means: 'A model that reorders a short list of candidates by relevance.', everyday: 'A hiring manager reading the shortlist the recruiter made.', ai: 'Second stage of retrieval.' },
      { term: 'first stage', means: 'The fast search that builds the candidate list.', everyday: 'A recruiter filtering CVs by keyword.', ai: 'Vector or BM25 search.' },
      { term: 'candidate', means: 'A chunk that made it into the shortlist.', everyday: 'A CV on the shortlist.', ai: 'Top N results.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Casual, first stage', value: '8.3% on top' },
      { label: 'Casual, reranked', value: '86.1% on top', hot: true },
      { label: 'Direct', value: '88.2% → 100%' },
      { label: 'Model calls', value: '20 per question' },
    ],
    view: () => row(
      table({ title: 'right chunk on top, 288 questions each', cols: ['first stage', 'reranked'],
        rows: [['88.2%', '100%'], ['8.3%', '86.1%']], lead: (i) => ['direct', 'casual'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_TWO, 'python', 'retrieve_rerank.py'), output(OUT_TWO, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Bi vs cross',
    title: 'Bi-encoders and cross-encoders',
    kind: 'Step',
    body: [
      'An embedding model is a <strong>bi-encoder</strong>: it encodes the question and each chunk separately. Chunk vectors are computed once, ahead of time, so a search costs one encoding plus a nearest-neighbour lookup. The price is that each chunk is squeezed into one vector before anyone knows the question. Our chunks have 10 sentences; the cosine with direct questions was <strong>0.426</strong> for the whole chunk and <strong>0.716</strong> for the header plus the one sentence that answers. The other sentences dilute it.',
      'A <strong>cross-encoder</strong> takes “question [SEP] chunk” as one input, so its attention connects each question word with each chunk word, and it outputs one relevance score. It sees exactly which sentence answers, but nothing can be precomputed: it runs once per pair, at query time.',
      'That is why the two are combined. Reranking all 96 chunks gave 85.8%, no better than reranking the top 20 (86.1%), but for 10 million chunks it would mean 10 million model calls per question instead of 20.',
    ],
    example: { title: 'Where each one fits', steps: [
      'Bi-encoder: index millions, search in milliseconds.',
      'Cross-encoder: read pairs, slow but precise.',
      'Bi-encoder finds candidates.',
      'Cross-encoder orders them.',
    ] },
    note: { title: 'Interview tip', text: 'This is the most common reranking question. Say “bi-encoder: separate encodings, precomputable, fast, less precise; cross-encoder: joint encoding with full attention between question and document, one forward pass per pair, precise, too slow for a whole index”.' },
    plain: [
      { term: 'bi-encoder', means: 'Encodes question and document separately into vectors.', everyday: 'Comparing two passport photos.', ai: 'Embedding models.' },
      { term: 'cross-encoder', means: 'Reads question and document together and outputs a score.', everyday: 'Interviewing the person face to face.', ai: 'Rerankers.' },
      { term: 'dilution', means: 'Unrelated sentences weakening a chunk’s vector.', everyday: 'One good point lost in a long email.', ai: 'Why chunk size matters.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Cosine, whole chunk', value: '0.426' },
      { label: 'Cosine, answer only', value: '0.716' },
      { label: 'Rerank all 96', value: '85.8%' },
      { label: '10 M chunks', value: '20 calls, not 10 M', hot: true },
    ],
    view: () => row(
      table({ title: 'model calls per question', cols: ['bi-encoder', 'cross on all', 'two stages'],
        rows: [['1', '96', '1 + 20'], ['1', '100,000', '1 + 20'], ['1', '10,000,000', '1 + 20']], lead: (i) => ['96 chunks', '100k chunks', '10M chunks'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_BICROSS, 'python', 'bi_vs_cross.py'), output(OUT_BICROSS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'How many',
    title: 'How many candidates to rerank',
    kind: 'Step',
    body: [
      'The reranker can only reorder what the first stage gives it. If the right chunk is not among the N candidates, no reranker can find it, so <strong>first-stage recall@N</strong> is the ceiling for the whole system.',
      'With N = 5, the right chunk was among the candidates for only <strong>37.8%</strong> of casual questions, and reranking reached exactly that. With N = 10, 67.7% (60.4% after reranking). At N = 20 it was always there and reranking put it first 86.1% of the time. N = 50 added nothing but cost: every candidate is one more model call.',
      'The jump at 20 is a property of this corpus: each guide has a section with the same kind of name, and casual questions match those names, so the top 20 holds all of them. On real data, plot recall@N on your own questions and choose the N where it levels off; 20 to 100 is common, often limited by latency.',
    ],
    example: { title: 'Choosing N', steps: [
      'Measure first-stage recall@N.',
      'Find where it levels off.',
      'Check the latency of N pairs.',
      'Improve the first stage if recall is low.',
    ] },
    note: { title: 'In AI', text: 'Hybrid search (10 Hybrid Search) is the usual way to raise first-stage recall before reranking. Many teams retrieve 50 to 100 with hybrid search, rerank, and keep 3 to 5.' },
    plain: [
      { term: 'recall@N', means: 'How often the right chunk is in the top N.', everyday: 'Is the winner on the shortlist at all?', ai: 'The reranker’s ceiling.' },
      { term: 'N', means: 'How many candidates are reranked.', everyday: 'Shortlist length.', ai: 'Cost grows with N.' },
    ],
    lines: part(3),
    facts: [
      { label: 'N 5', value: '37.8% (ceiling)' },
      { label: 'N 10', value: '60.4%' },
      { label: 'N 20', value: '86.1%', hot: true },
      { label: 'N 50', value: '86.1%, 2.5× the cost' },
    ],
    view: () => row(
      table({ title: 'casual questions', cols: ['in candidates', 'reranked top 1', 'calls'],
        rows: [['26.0%', '26.0%', '3'], ['37.8%', '37.8%', '5'], ['67.7%', '60.4%', '10'], ['100%', '86.1%', '20'], ['100%', '86.1%', '50']], lead: (i) => ['N 3', 'N 5', 'N 10', 'N 20', 'N 50'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_DEPTH, 'python', 'how_many.py'), output(OUT_DEPTH, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Threshold',
    title: 'Reranker scores as a confidence',
    kind: 'Step',
    body: [
      'Cross-encoders are trained to say how relevant a pair is, and many output something like a probability. That makes their scores far more useful for saying “I do not know” than raw vector similarity, which in 10 Retrieval Strategies could not separate casual questions from unrelated ones without refusing 27.1% of real questions.',
      'Here unrelated questions (including “How many members can join my gym?”) scored at most <strong>0.047</strong>. When the right chunk came first, the median score was 0.982; when a wrong chunk came first, the highest was 0.622. A threshold of <strong>0.7</strong> answered 83.3% of casual questions from the right chunk, answered <strong>none</strong> from a wrong chunk, and refused every unrelated question.',
      'So the reranker score does two jobs: it orders the chunks and it tells you whether to answer at all. Calibration still differs between models, so set the threshold from labelled questions and recheck it when you change the model.',
    ],
    example: { title: 'Using the score', steps: [
      'Rerank the candidates.',
      'Look at the top score.',
      'Below the threshold: say you do not know.',
      'Log refusals to find gaps in the docs.',
    ] },
    note: { title: 'Interview tip', text: 'Refusals are also product data: questions that score low everywhere show what your documents do not cover. Mention logging them when asked how you would improve a RAG system over time.' },
    plain: [
      { term: 'calibrated', means: 'A score that matches how often it is right.', everyday: 'A 70% rain forecast that is right 7 times in 10.', ai: 'Makes thresholds meaningful.' },
      { term: 'refusal', means: 'Answering “I don’t know” instead of guessing.', everyday: 'A doctor sending you to a specialist.', ai: 'Reduces hallucinations.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Unrelated, highest', value: '0.047' },
      { label: 'Wrong top, highest', value: '0.622' },
      { label: 'Threshold 0.7', value: '83.3% answered right' },
      { label: '…from a wrong chunk', value: '0%', hot: true },
    ],
    view: () => row(
      table({ title: 'casual questions + 12 unrelated', cols: ['right', 'wrong', 'unrelated refused'],
        rows: [['85.8%', '12.2%', '100%'], ['85.1%', '5.9%', '100%'], ['83.3%', '0%', '100%'], ['77.4%', '0%', '100%']], lead: (i) => ['0.1', '0.5', '0.7', '0.9'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_THRESH, 'python', 'rerank_threshold.py'), output(OUT_THRESH, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'ColBERT',
    title: 'Late interaction: a vector per token',
    kind: 'Step',
    body: [
      '<strong>Late interaction</strong>, introduced by ColBERT, sits between the two encoders. Each document is encoded ahead of time into one vector <em>per token</em>. At query time each question token finds its most similar document token (<strong>MaxSim</strong>), and those best matches are added up. Documents are still precomputed, but matching happens word by word.',
      'Our stand-in uses one-hot token vectors over the vocabulary after the synonym table; real ColBERT learns a 128-number vector per token. Casual top 1 went from <strong>8.3%</strong> with one vector per chunk to <strong>55.6%</strong> with MaxSim over the whole index, while the cross-encoder on the top 20 reached 86.1%.',
      'The cost is storage: <strong>5,201</strong> token vectors instead of 96 chunk vectors, about 54 times more (1,300 KB against 24 KB at 128 numbers × 2 bytes). ColBERTv2 and PLAID compress them heavily. Late interaction is used both as a first stage and as a cheaper reranker.',
    ],
    example: { title: 'MaxSim scoring', steps: [
      'Store a vector for every document token.',
      'Encode the question into token vectors.',
      'Each question token: best document match.',
      'Sum the best matches.',
    ] },
    note: { title: 'In AI', text: 'RAGatouille wraps ColBERT for indexing and reranking; Vespa and some vector databases support multi-vector fields. Jina and others publish ColBERT-style models.' },
    plain: [
      { term: 'late interaction', means: 'Question and document meet only at scoring time, token by token.', everyday: 'Matching each item on a list to the closest item on another.', ai: 'ColBERT.' },
      { term: 'MaxSim', means: 'For each question token, the highest similarity to any document token.', everyday: 'Each guest takes their favourite seat.', ai: 'Summed into a score.' },
    ],
    lines: part(5),
    facts: [
      { label: 'One vector per chunk', value: '8.3%' },
      { label: 'MaxSim, whole index', value: '55.6%' },
      { label: 'Cross-encoder, top 20', value: '86.1%' },
      { label: 'Vectors stored', value: '96 → 5,201', hot: true },
    ],
    view: () => row(
      table({ title: 'casual questions', cols: ['top 1', 'top 3'],
        rows: [['8.3%', '26.0%'], ['55.6%', '79.2%'], ['86.1%', '92.0%']], lead: (i) => ['one vector', 'MaxSim', 'cross-encoder'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_COLBERT, 'python', 'late_interaction.py'), output(OUT_COLBERT, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Freshness',
    title: 'Mixing the score with other signals',
    kind: 'Step',
    body: [
      'Relevance is not the only thing that matters. Newer documents, official sources, popular pages or the user’s own team may deserve a nudge. A reranker cannot know these things from text: our archived 2024 guide copies say the same things with older numbers, so they score almost the same as the current ones.',
      'We added a <strong>freshness boost</strong> to the reranker score for current documents. With no boost, an old copy came first for 3.1% of current questions. A boost of <strong>0.05</strong> fixed all of them while 93.8% of questions that asked for the 2024 version still got the old copy. A boost of 1.0 overpowered relevance: only <strong>25.0%</strong> of those questions got what they asked for.',
      'A hard filter (10 Retrieval Strategies step 7) is right when old documents must never appear. A small boost is right when they are allowed but should lose ties. Tune the weight on questions of both kinds, and keep it small next to the reranker’s scale.',
    ],
    example: { title: 'A final score', steps: [
      'final = reranker score',
      '+ small boost for current',
      '+ small boost for trusted sources',
      'Tune weights on labelled questions.',
    ] },
    note: { title: 'In AI', text: 'Cohere Rerank and others can include metadata in the text they read; search engines such as Vespa and Elasticsearch let you write ranking expressions that combine scores. Learning-to-rank models learn the weights from clicks or labels.' },
    plain: [
      { term: 'boost', means: 'A small amount added to a score for a property.', everyday: 'Bonus points for handing work in early.', ai: 'Freshness, authority.' },
      { term: 'learning to rank', means: 'Training a model to combine many ranking signals.', everyday: 'Learning which reviews to trust.', ai: 'LambdaMART, rerankers.' },
    ],
    lines: part(6),
    facts: [
      { label: 'No boost', value: '3.1% old copy on top' },
      { label: 'Boost 0.05', value: '100% / 93.8%', hot: true },
      { label: 'Boost 0.3', value: '100% / 90.6%' },
      { label: 'Boost 1.0', value: '100% / 25.0%' },
    ],
    view: () => row(
      table({ title: '96 casual questions each', cols: ['current on top', '2024 questions, old on top'],
        rows: [['96.9%', '100%'], ['100%', '93.8%'], ['100%', '90.6%'], ['100%', '25.0%']], lead: (i) => ['boost 0', 'boost 0.05', 'boost 0.3', 'boost 1.0'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_FRESH, 'python', 'freshness.py'), output(OUT_FRESH, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'LLM rerank',
    title: 'LLMs as rerankers',
    kind: 'Step',
    body: [
      'A general LLM can also rerank. <strong>Pointwise</strong>: ask about one passage at a time (“Does this answer the question? Score 0 to 10.”), one call per candidate. <strong>Listwise</strong>: put all candidates in one numbered prompt and ask for an order like [7] &gt; [1] &gt; [12]. For more candidates than fit, RankGPT slides a window of about 20 from the bottom of the list to the top.',
      'Our chunks average 107 tokens, so a listwise prompt for 20 candidates is about <strong>2,233 tokens</strong>. For 100 candidates, a sliding window needs 9 calls and about 19,858 tokens per question. At an example price of 1 dollar per million input tokens, a million questions would cost about 2,233 dollars for the 20-candidate prompt alone.',
      'LLM rerankers follow rich instructions (“prefer official policy over forum posts”) and need no training, but they are slower and costlier than a cross-encoder, can favour passages by their position in the prompt, and may return ids that do not exist. Parse the reply defensively, and keep any ids it leaves out in their first-stage order.',
    ],
    example: { title: 'Listwise prompt', steps: [
      'Number the candidates [1]…[20].',
      'Ask for ids only, best first.',
      'Parse; ignore unknown ids.',
      'Append missing ids in old order.',
    ] },
    note: { title: 'Interview tip', text: 'Compare the three options by cost and control: cross-encoder (cheap, fast, fixed notion of relevance), LLM pointwise (flexible, N calls), LLM listwise (flexible, one long call, position bias). Many teams distil an LLM reranker’s judgements into a small cross-encoder.' },
    plain: [
      { term: 'pointwise', means: 'Scoring each candidate on its own.', everyday: 'Marking each essay separately.', ai: 'One call per passage.' },
      { term: 'listwise', means: 'Ordering the whole list at once.', everyday: 'Ranking all the essays together.', ai: 'RankGPT.' },
      { term: 'position bias', means: 'Favouring items because of where they appear.', everyday: 'Picking the first name on a ballot.', ai: 'Shuffle or slide windows.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Listwise, 20 candidates', value: '2,233 tokens, 1 call' },
      { label: 'Pointwise, 20', value: '20 calls' },
      { label: '100 candidates', value: '9 windows' },
      { label: '1 M questions', value: '≈ 2,233 dollars', hot: true },
    ],
    view: () => row(
      table({ title: 'LLM calls and tokens per question', cols: ['pointwise', 'listwise windows'],
        rows: [['20 · 3,006', '1 · 2,206'], ['50 · 7,516', '4 · 8,826'], ['100 · 15,032', '9 · 19,858']], lead: (i) => ['20 cands', '50 cands', '100 cands'][i] }),
      col(codeBox(PY_LLM, 'python', 'llm_rerank.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 0 || i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Long chunks',
    title: 'Long chunks and the input limit',
    kind: 'Step',
    body: [
      'Cross-encoders have a maximum input, often <strong>512 tokens</strong> for question and passage together. Anything after that is cut off silently. With long chunks, facts near the end are invisible to the reranker, even when the first stage found the right chunk.',
      'We joined four sections into 24 long pages of about 315 words and let the reranker read 128. Facts in the first two sections were found on top 43.1% and 38.9% of the time; facts in sections 3 and 4 only <strong>4.2%</strong> and <strong>6.9%</strong>.',
      'Scoring overlapping 128-word windows and keeping the best (<strong>MaxP</strong>) brought sections 3 and 4 up to 25.0% and 30.6%, but each window lost its heading. Splitting the page at its headings and keeping each section’s header gave <strong>84.7%</strong> to 97.2% everywhere. Size chunks for the reranker as well as for the embedding model, and carry headers into every part (10 Chunking Strategies).',
    ],
    example: { title: 'Handling long text', steps: [
      'Know the reranker’s token limit.',
      'Keep chunks under it, with headers.',
      'Otherwise score windows, take the max.',
      'Never let a fact sit past the cut.',
    ] },
    note: { title: 'In AI', text: 'Check the max_length of the model you use; some newer rerankers accept 4,000 to 8,000 tokens but get slower as input grows. Hosted APIs may split long documents into chunks themselves and return the best score.' },
    plain: [
      { term: 'truncation', means: 'Cutting input that is longer than the model’s limit.', everyday: 'A text message cut at 160 characters.', ai: 'Lost facts.' },
      { term: 'MaxP', means: 'Score passages of a long document, keep the best.', everyday: 'Judging a book by its best chapter.', ai: 'Windowed reranking.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Cut at 128, sections 3–4', value: '4.2%, 6.9%' },
      { label: 'Windows, sections 3–4', value: '25.0%, 30.6%' },
      { label: 'Split at headings', value: '84.7–97.2%', hot: true },
      { label: 'Common limit', value: '512 tokens' },
    ],
    view: () => row(
      table({ title: 'right page on top, by section', cols: ['1', '2', '3', '4'],
        rows: [['43.1%', '38.9%', '4.2%', '6.9%'], ['37.5%', '36.1%', '25.0%', '30.6%'], ['95.8%', '86.1%', '84.7%', '97.2%']], lead: (i) => ['first 128', 'windows', 'headings'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LONG, 'python', 'long_chunks.py'), output(OUT_LONG, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Skip',
    title: 'Reranking only when it is needed',
    kind: 'Step',
    body: [
      'Reranking adds latency to every question. One way to save it is to skip the reranker when the first stage looks confident, for example when the top score is well ahead of the second. Other ways: rerank fewer candidates, batch pairs on a GPU, use a smaller or distilled model, and cache results for repeated questions.',
      'For direct questions, skipping when the gap was at least 0.10 reranked only <strong>57.3%</strong> of them and still got <strong>99.7%</strong> right. For casual questions the same rule was a disaster: right on top fell from 86.1% to <strong>57.3%</strong>, because the first stage was often confidently wrong.',
      'A big gap means the first stage is sure, not that it is right. Tune any skip rule on questions that look like your real traffic, and watch accuracy by question type after launch.',
    ],
    example: { title: 'Saving reranker time', steps: [
      'Batch pairs; use a GPU.',
      'Use a small or distilled model.',
      'Cache scores for repeated questions.',
      'Skip only where measured safe.',
    ] },
    note: { title: 'Interview tip', text: 'When asked about latency budgets, give rough shares: embedding the query and vector search take tens of milliseconds, reranking tens to hundreds depending on N and model size, and the LLM answer most of the total. Then say what you would measure.' },
    plain: [
      { term: 'score gap', means: 'How far the first result is ahead of the second.', everyday: 'A clear winner versus a photo finish.', ai: 'A confidence signal.' },
      { term: 'distillation', means: 'Training a small model to copy a big one.', everyday: 'A summary of a long textbook.', ai: 'Faster rerankers.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Direct, gap ≥ 0.10', value: '99.7%, 57.3% reranked' },
      { label: 'Casual, always', value: '86.1%' },
      { label: 'Casual, gap ≥ 0.10', value: '57.3%', hot: true },
      { label: 'Lesson', value: 'sure ≠ right' },
    ],
    view: () => row(
      table({ title: 'right chunk on top (share reranked)', cols: ['direct', 'casual'],
        rows: [['100% (100%)', '86.1% (100%)'], ['100% (89.6%)', '86.1% (100%)'], ['99.7% (57.3%)', '57.3% (62.8%)'], ['97.9% (28.8%)', '51.7% (56.2%)']], lead: (i) => ['always', 'gap ≥ 0.15', 'gap ≥ 0.10', 'gap ≥ 0.05'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 0 ? 'keep' : '') }),
      col(codeBox(PY_SKIP, 'python', 'skip_rerank.py'), output(OUT_SKIP, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Measure',
    title: 'Measuring a reranker: MRR and nDCG',
    kind: 'Step',
    body: [
      '<strong>MRR</strong> (mean reciprocal rank) averages 1 / the rank of the first right chunk: 1 if it is first, 0.5 if second, 0 if missing. <strong>nDCG@k</strong> (normalised discounted cumulative gain) adds up relevance divided by log2(rank + 1), so results near the top count most, and divides by the best possible score; it supports graded relevance such as “answers it” and “related”.',
      'Reranking the casual questions raised MRR@10 from <strong>0.222</strong> to <strong>0.901</strong> and nDCG@10 from 0.327 to 0.925. The practical number is how many chunks you must send: to cover 90% of casual questions, the first stage needed the top <strong>14</strong>; after reranking, the top <strong>3</strong>.',
      'That is the real payoff of reranking: fewer, better chunks in the prompt, which means less cost, less noise for the LLM and fewer wrong answers. Confirm it end to end by checking the answers themselves (10 RAG Evaluation).',
    ],
    example: { title: 'Evaluating', steps: [
      'Label question → right chunk(s).',
      'Compute MRR, nDCG@10, recall@k.',
      'Compare first stage vs reranked.',
      'Pick k for the prompt.',
    ] },
    note: { title: 'In AI', text: 'BEIR and MTEB report nDCG@10 for retrieval and reranking models; ranx and pytrec_eval compute these metrics. Your own labelled questions matter more than public leaderboards.' },
    plain: [
      { term: 'MRR', means: 'Average of 1 / rank of the first right result.', everyday: 'How far down the page you had to look.', ai: 'Single-answer search.' },
      { term: 'nDCG', means: 'A rank-weighted score that supports degrees of relevance.', everyday: 'Gold at the top counts most.', ai: 'Standard for reranking.' },
    ],
    lines: part(10),
    facts: [
      { label: 'MRR@10', value: '0.222 → 0.901' },
      { label: 'nDCG@10', value: '0.327 → 0.925' },
      { label: '90% coverage', value: 'top 14 → top 3', hot: true },
      { label: 'Next', value: 'answer quality' },
    ],
    view: () => row(
      col(
        table({ title: 'casual questions', cols: ['MRR@10', 'nDCG@10', 'top 3'],
          rows: [['0.222', '0.327', '26.0%'], ['0.901', '0.925', '92.0%']], lead: (i) => ['first stage', 'reranked'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
        callout('Retrieve 20–100, rerank with a cross-encoder, use its score as a confidence, add small boosts for freshness, keep chunks within the input limit, skip only where measured safe, and send the top 3–5. Check MRR and nDCG before and after.', 'hot'),
      ),
      col(codeBox(PY_METRICS, 'python', 'rerank_metrics.py'), output(OUT_METRICS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about reranking',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 3 and 10 come up most: why two stages, bi-encoder versus cross-encoder, how many candidates, and how to measure. Be ready to explain why a reranker cannot fix a first stage that misses the right chunk.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to a product: which reranker you would try first (hosted API or open model), what N and k you would start with, the latency it adds, and how you would prove the gain on your own questions.' },
    view: () => row(col(...RRK_QA.slice(0, 5)), col(...RRK_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is reranking by hand; 2 is latency; 3 is a threshold; 4 is a freshness boost; 5 is nDCG.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a RAG app over your own documents and label 50 questions with their right chunks. Retrieve the top 50 with your current search, then rerank with an open cross-encoder or a hosted rerank API. Report recall@50, MRR@10 and nDCG@10 before and after, the added latency, and the smallest k that covers 90% of questions.' },
    lines: part(11),
    view: () => row(
      col(...RRK_PRACTICE_CARDS),
      col(
        codeBox(RRK_PY_PRACTICE, 'python', 'practice.py'),
        output(RRK_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
