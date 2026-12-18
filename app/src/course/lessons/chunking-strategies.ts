// 10 · Chunking Strategies: cutting documents into the pieces a RAG system
// retrieves, compared for real on a toy corpus. Why chunk at all, fixed-size
// chunks and the size trade-off, overlap, recursive splitting, splitting at
// headings, semantic chunking, contextual chunk headers, small-to-big
// (parent document) retrieval, tuning size and top k on held-out questions,
// and stable chunk ids for updates. 10 Document Processing covers turning
// files into clean text, 10 Embeddings the vectors and 10 Vector Databases
// the index.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 and
// scikit-learn 1.10 (run, not typed). The corpus is 12 made-up help guides
// built in code, 8 sections each, with 288 facts and a question for each.
// Retrieval uses TF-IDF vectors so results repeat exactly; chunk sizes are in
// words (an English word is about 1.3 tokens). Snippets share one session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why chunk: one vector per document is too coarse
import re, random, hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
random.seed(3)
AREAS = ['Sync', 'Sharing', 'Billing', 'Export', 'Import', 'Search', 'Offline', 'Security', 'Plans', 'Mobile', 'Integrations', 'Admin']
NOUNS = ['queue', 'history', 'cache', 'archive', 'reminder', 'vault', 'digest', 'snapshot', 'inbox', 'tracker']
ATTRS = [('days', 'keeps items for', 'keep items'), ('minutes', 'refreshes every', 'refresh'), ('devices', 'works on up to', 'work on'),
         ('files', 'accepts up to', 'accept'), ('megabytes', 'stores up to', 'store'), ('members', 'allows up to', 'allow'),
         ('hours', 'waits', 'wait'), ('pages', 'handles up to', 'handle'), ('languages', 'supports', 'support')]
FILLER = ['Many teams check it before a release.', 'You can change its settings from the {a} page.',
          'Admins often ask how {u} are counted here.', 'It shows a small badge when something needs attention.',
          'This works the same way on the web, desktop and mobile apps.', 'Support can explain the details if your workspace has special needs.',
          'Changes here apply to everyone in the workspace.', 'Older versions of the app gave this feature another name.',
          'Most people never need to touch these settings.', 'It is turned on for new workspaces by default.',
          'Plans with more {u} are listed on the pricing page.', 'If something looks wrong, sign out and sign in again.',
          'People often confuse it with the {o}.', 'It works together with the {o}.', 'Unlike the {o}, it {v} a fixed number of {u}.',
          'The {e} also appears in the activity log.', 'Each change is saved within a few seconds.', 'You will see a short message when it finishes.',
          'Guests cannot see these options.', 'The setting is stored per workspace, not per person.']
ALL = [f'{a.lower()} {n}' for a in AREAS for n in NOUNS]

def make_corpus():                                   # 12 made-up help documents, 8 sections each, 3 facts per section
    docs, facts = [], []
    for a in AREAS:
        lines = [f'# Lumen Notes guide: {a}']
        for noun in random.sample(NOUNS, 8):
            e = f'{a.lower()} {noun}'
            sents = []
            for unit, verb, qverb in random.sample(ATTRS, 3):
                v = random.randint(2, 500); pron = random.random() < 0.5
                s = f'{"It" if pron else "The " + e} {verb} {v} {unit}.'
                facts.append({'fact': s, 'entity': e, 'pronoun': pron, 'doc': a, 'q': f'How many {unit} does the {e} {qverb}?'})
                sents.append(s)
            sents += [f.format(e=e, a=a, o=random.choice(ALL), u=random.choice(ATTRS)[0], v=random.choice(ATTRS)[1].split()[0]) for f in random.sample(FILLER, 15)]
            random.shuffle(sents)
            paras = [' '.join(sents[i:i + 4]) for i in range(0, len(sents), 4)]
            lines += [f'## {e.capitalize()}', f'The {e} is part of {a} in Lumen Notes. ' + paras[0]] + paras[1:]
        docs.append({'title': a, 'text': '\n\n'.join(lines)})
    return docs, facts

def norm(t): return ' '.join(t.lower().split())
def answerable(chunk, f):                            # the chunk holds the fact, and says what “it” is when needed
    c = norm(chunk); return norm(f['fact']) in c and (not f['pronoun'] or f['entity'] in c)
def evaluate(chunks, facts, k=3, embed=None):          # embed: the text the index sees, if not the chunk itself
    embed = embed or chunks
    vec = TfidfVectorizer(sublinear_tf=True, stop_words='english').fit(embed)
    S = linear_kernel(vec.transform([f['q'] for f in facts]), vec.transform(embed))
    top = np.argsort(-S, axis=1)[:, :k]
    hit = np.mean([any(answerable(chunks[j], f) for j in row) for row, f in zip(top, facts)])
    return hit, np.mean([sum(len(chunks[j].split()) for j in row) for row in top])

docs, facts = make_corpus()
words = [len(d['text'].split()) for d in docs]
print(f'{len(docs)} documents, {sum(words):,} words ({min(words)} to {max(words)} each), {len(facts)} facts and questions')
print('question:', facts[1]['q']); print('fact:    ', facts[1]['fact'], '| pronoun' if facts[1]['pronoun'] else '')
whole = [d['text'] for d in docs]
for name, chunks, k, embed in (('whole documents, top 1', whole, 1, None),
                               ('same, model reads 384 words', whole, 1, [' '.join(t.split()[:384]) for t in whole]),
                               ('sections, top 3', [s for d in docs for s in d['text'].split('\n## ')[1:]], 3, None)):
    hit, w = evaluate(chunks, facts, k, embed)
    print(f'{name:24} {len(chunks):3} chunks   answerable {hit:6.1%}   words sent to the LLM {w:5.0f}')`;
const OUT_WHY = String.raw`12 documents, 16,007 words (1322 to 1346 each), 288 facts and questions
question: How many pages does the sync archive handle?
fact:     It handles up to 369 pages. | pronoun
whole documents, top 1    12 chunks   answerable  99.7%   words sent to the LLM  1334
same, model reads 384 words  12 chunks   answerable  74.3%   words sent to the LLM  1334
sections, top 3           96 chunks   answerable 100.0%   words sent to the LLM   496`;
const PY_SIZE = String.raw`# 2. Fixed-size chunks: the size decides what one chunk can answer
def fixed(size, overlap=0):                          # cut every document into runs of size words
    out = []
    for d in docs:
        w = d['text'].split(); step = size - overlap
        out += [' '.join(w[i:i + size]) for i in range(0, max(len(w) - overlap, 1), step)]
    return out
def split_facts(chunks): return np.mean([not any(norm(f['fact']) in norm(c) for c in chunks) for f in facts])
BUDGET = 384                                         # words of context we can afford to send per question
for size in (16, 32, 64, 128, 192, 384):
    k = BUDGET // size; ch = fixed(size); hit, w = evaluate(ch, facts, k); top1, _ = evaluate(ch, facts, 1)
    print(f'{size:3} words x top {k:2}: {len(ch):3} chunks   facts cut in two {split_facts(ch):5.1%}   top 1 answerable {top1:6.1%}   within {BUDGET} words {hit:6.1%}')`;
const OUT_SIZE = String.raw` 16 words x top 24: 1006 chunks   facts cut in two 34.4%   top 1 answerable   9.0%   within 384 words  37.2%
 32 words x top 12: 505 chunks   facts cut in two 17.4%   top 1 answerable  13.5%   within 384 words  55.2%
 64 words x top  6: 253 chunks   facts cut in two 10.4%   top 1 answerable  28.1%   within 384 words  68.4%
128 words x top  3: 132 chunks   facts cut in two  5.2%   top 1 answerable  60.4%   within 384 words  81.6%
192 words x top  2:  85 chunks   facts cut in two  4.2%   top 1 answerable  71.5%   within 384 words  85.8%
384 words x top  1:  48 chunks   facts cut in two  1.7%   top 1 answerable  74.3%   within 384 words  74.3%`;
const PY_OVERLAP = String.raw`# 3. Overlap: repeat the edge of each chunk at the start of the next
for overlap in (0, 8, 16, 32):
    ch = fixed(64, overlap); hit, w = evaluate(ch, facts, 6)
    print(f'64 words, overlap {overlap:2} ({overlap / 64:4.0%}): {len(ch):3} chunks   facts cut in two {split_facts(ch):5.1%}   answerable in top 6 {hit:6.1%}')`;
const OUT_OVERLAP = String.raw`64 words, overlap  0 (  0%): 253 chunks   facts cut in two 10.4%   answerable in top 6  68.4%
64 words, overlap  8 ( 12%): 288 chunks   facts cut in two  0.0%   answerable in top 6  76.4%
64 words, overlap 16 ( 25%): 336 chunks   facts cut in two  0.0%   answerable in top 6  76.4%
64 words, overlap 32 ( 50%): 493 chunks   facts cut in two  0.0%   answerable in top 6  78.8%`;
const PY_RECURSIVE = String.raw`# 4. Recursive splitting: cut at paragraphs, then sentences, then words
SEPS = [r'\n\n', r'(?<=[.!?])\s+', r'\s+']
def recursive(text, max_words=128, level=0):
    if len(text.split()) <= max_words: return [text]
    pieces = [p for p in re.split(SEPS[level], text) if p.strip()]
    out, cur = [], ''
    for p in pieces:
        if len(p.split()) > max_words:                       # a piece still too big: split it one level finer
            if cur: out.append(cur); cur = ''
            out += recursive(p, max_words, level + 1); continue
        joined = (cur + ('\n\n' if level == 0 else ' ') + p) if cur else p
        if len(joined.split()) <= max_words: cur = joined     # pack pieces together while they fit
        else: out.append(cur); cur = p
    return out + ([cur] if cur else [])
def spans_two(chunks): return np.mean([c.count('## ') + c.count('# Lumen') > 1 or ('## ' in c and not c.lstrip().startswith('#')) for c in chunks])
for name, ch in (('fixed 128 words', fixed(128)), ('recursive, max 128', [c for d in docs for c in recursive(d['text'])])):
    hit, w = evaluate(ch, facts, 3)
    print(f'{name:19} {len(ch):3} chunks, {np.mean([len(c.split()) for c in ch]):3.0f} words on average   facts cut {split_facts(ch):5.1%}   answerable top 3 {hit:6.1%}')
print('one recursive chunk starts:', repr(recursive(docs[0]['text'])[3][:90]))`;
const OUT_RECURSIVE = String.raw`fixed 128 words     132 chunks, 121 words on average   facts cut  5.2%   answerable top 3  81.6%
recursive, max 128  144 chunks, 111 words on average   facts cut  0.0%   answerable top 3  85.4%
one recursive chunk starts: 'The sync cache is part of Sync in Lumen Notes. Support can explain the details if your wor'`;
const PY_HEADINGS = String.raw`# 5. Structure-aware chunks: never cross a heading
def by_heading(doc, max_words=128):
    title, *sections = doc['text'].split('\n## ')
    out = []
    for s in sections:
        heading, body = s.split('\n', 1)
        out += [{'doc': title[2:].strip(), 'heading': heading, 'text': t} for t in recursive(f'## {heading}\n' + body.strip(), max_words)]
    return out
H = [c for d in docs for c in by_heading(d)]
R = [c for d in docs for c in recursive(d['text'])]
for name, ch in (('recursive, max 128', R), ('split at headings first', [c['text'] for c in H])):
    hit, w = evaluate(ch, facts, 3)
    mixed = np.mean([c.count('## ') > 1 or ('## ' in c[3:]) for c in ch])
    print(f'{name:24} {len(ch):3} chunks   chunks mixing two sections {mixed:5.1%}   answerable top 3 {hit:6.1%}')
for pron in (False, True):
    sub = [f for f in facts if f['pronoun'] == pron]
    print(f'   facts that say {"“it”" if pron else "the name"}: answerable {evaluate([c["text"] for c in H], sub, 3)[0]:6.1%} ({len(sub)} facts)')`;
const OUT_HEADINGS = String.raw`recursive, max 128       144 chunks   chunks mixing two sections 65.3%   answerable top 3  85.4%
split at headings first  192 chunks   chunks mixing two sections  0.0%   answerable top 3  88.2%
   facts that say the name: answerable  96.8% (156 facts)
   facts that say “it”: answerable  78.0% (132 facts)`;
const PY_SEMANTIC = String.raw`# 6. Semantic chunking: cut where neighbouring sentences stop being similar
def sentences(doc):
    return [s for line in doc['text'].split('\n') if line.strip() for s in ([line] if line.startswith('#') else re.split(r'(?<=[.!?])\s+', line))]
SENTS = [sentences(d) for d in docs]
svec = TfidfVectorizer(sublinear_tf=True, stop_words='english').fit([s for ss in SENTS for s in ss])
def semantic(ss, pct=10, min_words=40, max_words=128):
    V = svec.transform(ss).toarray()
    sims = [float(V[max(i - 2, 0):i + 1].mean(0) @ V[i + 1:i + 4].mean(0)) for i in range(len(ss) - 1)]   # 3 sentences before vs 3 after
    cut = np.percentile(sims, pct); out, cur = [], []
    for i, s in enumerate(ss):
        cur.append(s)
        if i < len(ss) - 1 and ((sims[i] < cut and len(' '.join(cur).split()) >= min_words) or len(' '.join(cur).split()) > max_words): out.append(' '.join(cur)); cur = []
    return out + ([' '.join(cur)] if cur else [])
S6 = [c for ss in SENTS for c in semantic(ss)]
for name, ch in (('fixed 128 words', fixed(128)), ('recursive, max 128', R), ('semantic, max 128', S6), ('headings first', [c['text'] for c in H])):
    hit, w = evaluate(ch, facts, 3)
    mixed = np.mean([('## ' in c[3:]) for c in ch])
    print(f'{name:19} {len(ch):3} chunks   mixing two sections {mixed:5.1%}   answerable top 3 {hit:6.1%}')`;
const OUT_SEMANTIC = String.raw`fixed 128 words     132 chunks   mixing two sections 72.0%   answerable top 3  81.6%
recursive, max 128  144 chunks   mixing two sections 65.3%   answerable top 3  85.4%
semantic, max 128   126 chunks   mixing two sections 73.8%   answerable top 3  87.8%
headings first      192 chunks   mixing two sections  0.0%   answerable top 3  88.2%`;
const PY_HEADER = String.raw`# 7. Contextual chunk headers: say where the chunk comes from
def with_header(c): return f"{c['doc']} > {c['heading']}: {c['text']}"
HH = [with_header(c) for c in H]
print('chunk with header:', repr(HH[5][:110]))
for name, ch in (('headings first', [c['text'] for c in H]), ('headings first + header', HH)):
    row = [evaluate(ch, [f for f in facts if f['pronoun'] == p], 3)[0] for p in (False, True)]
    print(f'{name:24} answerable top 3: facts with the name {row[0]:6.1%}   facts with “it” {row[1]:6.1%}   all {evaluate(ch, facts, 3)[0]:6.1%}')`;
const OUT_HEADER = String.raw`chunk with header: 'Lumen Notes guide: Sync > Sync cache: It shows a small badge when something needs attention. The setting is st'
headings first           answerable top 3: facts with the name  96.8%   facts with “it”  78.0%   all  88.2%
headings first + header  answerable top 3: facts with the name 100.0%   facts with “it”  99.2%   all  99.7%`;
const PY_SMALLBIG = String.raw`# 8. Small-to-big: search small pieces, send their bigger parent
groups = {}
for f in facts: groups.setdefault(f['entity'], []).append(f)
multi = [{'q': f"How many {', '.join(f['q'].split()[2] for f in g[:2])} and {g[2]['q'].split()[2]} for the {e}?", 'group': g} for e, g in groups.items()]
def complete(got, m): t = ' '.join(got); return all(answerable(t, f) for f in m['group'])
small, parent = [], []
for d in docs:
    for c in by_heading(d, max_words=10_000):                # one parent per section
        for s in re.split(r'(?<=[.!?])\s+', c['text'].split('\n', 1)[1]):
            small.append({**c, 'text': s}); parent.append(with_header(c))
def small_to_big(qs, k, header=True, send_parent=True):
    keys = [with_header(c) if header else c['text'] for c in small]
    vec = TfidfVectorizer(sublinear_tf=True, stop_words='english').fit(keys)
    S = linear_kernel(vec.transform([q['q'] for q in qs]), vec.transform(keys))
    out = []
    for row in np.argsort(-S, axis=1):
        got = []
        for j in row:                                        # take the top k distinct pieces to send
            piece = parent[j] if send_parent else keys[j]
            if piece not in got: got.append(piece)
            if len(got) == k: break
        out.append(got)
    return out
print(f'{len(small):,} sentences indexed, {len(set(parent))} parent sections; {len(multi)} questions that need 3 facts, e.g. {multi[0]["q"]!r}')
for name, kw in (('sentences, no header, send sentences', dict(k=3, header=False, send_parent=False)),
                 ('sentences + header, send sentences', dict(k=3, send_parent=False)),
                 ('sentences + header, send section', dict(k=1))):
    one, many = small_to_big(facts, **kw), small_to_big(multi, **kw)
    print(f'{name:37} one fact {np.mean([any(answerable(g, f) for g in got) for got, f in zip(one, facts)]):6.1%}   '
          f'all 3 facts {np.mean([complete(got, m) for got, m in zip(many, multi)]):6.1%}   words sent {np.mean([sum(len(g.split()) for g in got) for got in one]):4.0f}')`;
const OUT_SMALLBIG = String.raw`1,824 sentences indexed, 96 parent sections; 96 questions that need 3 facts, e.g. 'How many days, pages and devices for the sync archive?'
sentences, no header, send sentences  one fact  53.5%   all 3 facts   0.0%   words sent   26
sentences + header, send sentences    one fact  99.7%   all 3 facts   5.2%   words sent   46
sentences + header, send section      one fact 100.0%   all 3 facts 100.0%   words sent  173`;
const PY_TUNE = String.raw`# 9. Choosing chunk size and k: measure on held-out questions
def evaluate_multi(chunks, qs, k):
    vec = TfidfVectorizer(sublinear_tf=True, stop_words='english').fit(chunks)
    S = linear_kernel(vec.transform([q['q'] for q in qs]), vec.transform(chunks))
    return np.mean([complete([chunks[j] for j in row], q) for row, q in zip(np.argsort(-S, axis=1)[:, :k], qs)])
random.shuffle(facts); random.shuffle(multi)
tune, test, mtune, mtest = facts[:144], facts[144:], multi[:48], multi[48:]
grid = []
for size in (32, 64, 128, 256):
    ch = [with_header(c) for d in docs for c in by_heading(d, size)]
    for k in (1, 2, 3, 4, 6, 8):
        one, w = evaluate(ch, tune, k); many = evaluate_multi(ch, mtune, k)
        if w <= BUDGET: grid.append(((one + many) / 2, one, many, w, size, k, ch))
grid.sort(key=lambda g: (-g[0], g[3]))
for score, one, many, w, size, k, _ in grid[:5]:
    print(f'max {size:3} words, top {k}: one fact {one:6.1%}   all 3 facts {many:6.1%}   {w:3.0f} words')
best = grid[0][0]
_, _, _, _, size, k, ch = min([g for g in grid if g[0] >= best - 0.01], key=lambda g: g[3])   # cheapest within 1 point of the best
one, w = evaluate(ch, test, k)
print(f'picked max {size} words, top {k}; held-out questions: one fact {one:.1%}, all 3 facts {evaluate_multi(ch, mtest, k):.1%}, {w:.0f} words')`;
const OUT_TUNE = String.raw`max 256 words, top 2: one fact 100.0%   all 3 facts 100.0%   346 words
max 256 words, top 1: one fact  98.6%   all 3 facts 100.0%   173 words
max 128 words, top 4: one fact 100.0%   all 3 facts  97.9%   370 words
max  64 words, top 6: one fact  97.9%   all 3 facts  95.8%   293 words
max 128 words, top 3: one fact  99.3%   all 3 facts  93.8%   277 words
picked max 256 words, top 1; held-out questions: one fact 99.3%, all 3 facts 100.0%, 173 words`;
const PY_UPDATE = String.raw`# 10. Updates: stable chunk ids so one edit re-embeds one chunk
def keyed_fixed(ds): return {f"{d['title']}#{i}": c for d in ds for i, c in enumerate(fixed_doc(d))}
def fixed_doc(d, size=128): w = d['text'].split(); return [' '.join(w[i:i + size]) for i in range(0, len(w), size)]
def keyed_heading(ds):
    out = {}
    for d in ds:
        for c in by_heading(d):
            n = sum(k.startswith(f"{c['doc']}#{c['heading']}#") for k in out)
            out[f"{c['doc']}#{c['heading']}#{n}"] = c['text']
    return out
def h(t): return hashlib.sha256(t.encode()).hexdigest()[:12]
edited = [dict(d) for d in docs]
first = edited[0]['text'].split('\n## ')[1].split('\n')[0]            # first section heading of the Sync guide
edited[0]['text'] = edited[0]['text'].replace(f'## {first}\n', f'## {first}\nNew in this release: a clearer warning message.\n', 1)
for name, fn in (('fixed 128 words, id = doc#position', keyed_fixed), ('headings first, id = doc#heading#n', keyed_heading)):
    old, new = fn(docs), fn(edited)
    changed = [k for k in new if k not in old or h(old[k]) != h(new[k])]
    print(f'{name:36} {len(new):3} chunks   re-embed after one edit: {len(changed):2}   example id: {list(new)[0]}')`;
const OUT_UPDATE = String.raw`fixed 128 words, id = doc#position   132 chunks   re-embed after one edit: 11   example id: Sync#0
headings first, id = doc#heading#n   192 chunks   re-embed after one edit:  1   example id: Lumen Notes guide: Sync#Sync archive#0`;
const CHK_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. How many chunks, with and without overlap
words, size = 10_000, 500
for overlap in (0, 50, 100):
    starts = range(0, words - overlap, size - overlap)
    stored = sum(min(size, words - s) for s in starts)
    print(f'P1 {words:,} words, chunks of {size}, overlap {overlap:3}: {len(starts)} chunks, {stored - words:,} extra words stored')

# P2. Tokens from words and characters
words = 300
print(f'P2 {words} English words is about {words * 1.3:.0f} tokens (about 0.75 words a token) and {words * 6:,} characters with spaces')

# P3. Fitting chunks into a context budget
budget, prompt, answer = 4000, 600, 500                  # tokens: whole limit, instructions + question, room for the answer
for size in (256, 512, 1024):
    print(f'P3 chunks of {size:4} tokens: top {(budget - prompt - answer) // size} fit')

# P4. Re-embedding after an edit
chunks_after_edit = {'fixed size': 40 - 13 + 1, 'by heading': 1}  # a 5-word edit in chunk 13 of 40 shifts chunks 13 to 40
for name, n in chunks_after_edit.items():
    print(f'P4 {name:10}: re-embed {n} chunk(s)')

# P5. Small-to-big: tokens sent
small, parent, k = 60, 700, 3
print(f'P5 send small chunks: {k * small} tokens; send parents: {k * parent} tokens; if two hits share a parent: {2 * parent} tokens')`;
const CHK_OUT_PRACTICE = String.raw`P1 10,000 words, chunks of 500, overlap   0: 20 chunks, 0 extra words stored
P1 10,000 words, chunks of 500, overlap  50: 23 chunks, 1,100 extra words stored
P1 10,000 words, chunks of 500, overlap 100: 25 chunks, 2,400 extra words stored
P2 300 English words is about 390 tokens (about 0.75 words a token) and 1,800 characters with spaces
P3 chunks of  256 tokens: top 11 fit
P3 chunks of  512 tokens: top 5 fit
P3 chunks of 1024 tokens: top 2 fit
P4 fixed size: re-embed 28 chunk(s)
P4 by heading: re-embed 1 chunk(s)
P5 send small chunks: 180 tokens; send parents: 2100 tokens; if two hits share a parent: 1400 tokens`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why chunk', PY_WHY],
  ['fixed-size chunks', PY_SIZE],
  ['overlap', PY_OVERLAP],
  ['recursive splitting', PY_RECURSIVE],
  ['splitting at headings', PY_HEADINGS],
  ['semantic chunking', PY_SEMANTIC],
  ['contextual chunk headers', PY_HEADER],
  ['small-to-big retrieval', PY_SMALLBIG],
  ['tuning size and top k', PY_TUNE],
  ['stable chunk ids', PY_UPDATE],
  ['practice: solutions', CHK_PY_PRACTICE],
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

const CHK_QA = [
  card('1. What is chunking, and why do RAG systems need it?', 'Splitting documents into pieces that are embedded, stored and retrieved one by one. A whole document is too big: embedding models read a limited number of tokens (ours, cut at 384 words, could answer only 74.3% of questions against 99.7% when it read everything), one vector cannot hold many topics, and sending whole documents wastes context: 1,334 words per question against 496 for three sections (step 1). The chunk is the unit of retrieval and of what the LLM sees.'),
  card('2. How do you choose a chunk size?', 'It is a trade-off. Too small and chunks lose context or cut facts in two (16-word chunks cut 34.4% of facts); too big and one chunk mixes topics and few fit in the context budget. With the same 384-word budget, our answerable rate went 37.2%, 55.2%, 68.4%, 81.6%, 85.8% and back down to 74.3% from 16 to 384 words (step 2). Common starting points are 200 to 500 tokens with top 3 to 10, then measure on your own questions (step 9).'),
  card('3. What does chunk overlap do, and how much should you use?', 'Each chunk repeats the last few words of the one before, so a sentence at a boundary appears whole in at least one chunk. An overlap of 8 words on 64-word chunks took facts cut in two from 10.4% to 0% and answerable from 68.4% to 76.4%; more overlap added little but grew the index from 253 to 493 chunks (step 3). 10–20% is a common choice; splitting at sentence boundaries removes most of the need.'),
  card('4. What is recursive character splitting?', 'Split on the biggest natural separator first (paragraphs), and only split a piece further (sentences, then words) when it is still over the size limit, packing small pieces together up to the limit. It never cuts a sentence unless one sentence is over the limit: facts cut went from 5.2% to 0% and answerable from 81.6% to 85.4% against fixed 128-word chunks (step 4). It is LangChain’s RecursiveCharacterTextSplitter and the usual default.'),
  card('5. Why split on document structure such as headings?', 'Sections are written to be about one thing. Splitting at headings first means a chunk never mixes two sections (65.3% of recursive chunks did) and each chunk knows its section (step 5). Markdown and HTML headings, PDF outlines, slide boundaries, code functions and table rows are all natural boundaries; 10 Document Processing shows how to keep them.'),
  card('6. What is semantic chunking, and is it worth it?', 'It embeds sentences and starts a new chunk where neighbouring sentences stop being similar. It needs an embedding per sentence and a threshold to tune. Here it scored 87.8% against 85.4% for recursive splitting, but still mixed sections in 73.8% of chunks, and headings did better with no model at all (step 6). Use it for long unstructured text, and test it against simpler splitters before paying for it.'),
  card('7. What are contextual chunk headers, and what problem do they solve?', 'Chunks often say “it” or “this setting” and lose the name of what they describe. Prepending the document title and section path (“Sync guide > Sync cache: …”) to each chunk before embedding fixes that: answerable for facts that said “it” went from 78.0% to 99.2% (step 7). Anthropic’s contextual retrieval goes further and has an LLM write one sentence of context per chunk.'),
  card('8. What is small-to-big or parent-document retrieval?', 'Index small pieces (sentences or short chunks) because they match questions precisely, but send their parent (paragraph, section or window) to the LLM so it has the surrounding context. Sending matched sentences answered single facts (99.7% with headers) but only 5.2% of questions that needed three facts; sending the parent section answered 100% of both for 173 words (step 8).'),
  card('9. How do you tune chunking for a RAG system?', 'Write a set of real questions with the source text that answers each, split it into tuning and held-out halves, and grid-search chunk size, overlap and top k under your context budget. Measure whether the retrieved text can answer the question, not only whether the right document came back, and include questions that need several facts. Choose the cheapest setting close to the best and confirm on the held-out half: ours picked whole sections, top 1, 99.3% and 100% at 173 words (step 9).'),
  card('10. How do chunking choices affect keeping the index up to date?', 'Give chunks stable ids based on structure (document, section, number) and store a content hash. Then an edit only changes the chunks it touches. With fixed-size chunks every chunk after an edit shifts, so one added sentence meant re-embedding 11 chunks; with heading-based chunks it was 1 (step 10). Store the chunk’s source, section and position as metadata for filters and citations.'),
];

const CHK_PRACTICE_CARDS = [
  card('P1. Counting chunks', 'A 10,000-word document is cut into 500-word chunks with an overlap of 0, 50 and 100 words. How many chunks, and how many extra words are stored each time?'),
  card('P2. Words, tokens, characters', 'About how many tokens and characters are 300 English words?'),
  card('P3. Context budget', 'The model allows 4,000 tokens. Instructions and the question take 600, and you keep 500 for the answer. How many chunks of 256, 512 and 1,024 tokens fit?'),
  card('P4. Re-embedding after an edit', 'A document has 40 fixed-size chunks. You add five words inside chunk 13. How many chunks change? How many if chunks follow headings?'),
  card('P5. Small-to-big cost', 'Small chunks are 60 tokens and their parents 700. You retrieve the top 3. How many tokens do you send as small chunks, as parents, and as parents when two hits share one parent?'),
  card('Say it out loud', 'In one minute: “Our RAG bot gives incomplete answers from our product manuals. How would you choose the chunking strategy?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-chunking-strategies',
  code,
  factsTitle: 'Chunking Strategies',
  factsFoot: 'Chunks are the pieces a RAG system retrieves and sends to the LLM. Their size trades precision against context, overlap and sentence-aware splitting stop facts being cut, headings and contextual headers keep chunks about one named thing, small-to-big sends the context around a precise match, and every choice is tuned on real questions under a context budget.',
  steps: [
  {
    label: 'Why chunk',
    title: 'Why chunk: one vector per document is too coarse',
    kind: 'Concept',
    body: [
      '<strong>Chunking</strong> means cutting each document into pieces that are embedded, stored and retrieved one by one. The chunk is the unit the retriever ranks and the unit the LLM reads, so it decides what a RAG system can answer.',
      'Our corpus is 12 made-up help guides for a notes app, 8 sections each, about 1,330 words per guide, with 288 facts and one question per fact. A fact counts as <strong>answerable</strong> only if the retrieved text holds the fact and says what it is about: “It handles up to 369 pages” is useless without “sync archive”.',
      'Retrieving <strong>whole documents</strong> found the right guide (99.7%) but sent <strong>1,334 words</strong> per question. Real embedding models also read a limited number of tokens; when ours read only the first 384 words, answerable fell to <strong>74.3%</strong>. Retrieving the top 3 <strong>sections</strong> answered 100% with 496 words. The rest of this lesson is about how to cut well when documents are messier than this.',
    ],
    example: { title: 'What a chunk must do', steps: [
      'Hold a whole idea, not half a sentence.',
      'Be about one thing, so its vector is clear.',
      'Say what it is about (names, not “it”).',
      'Fit, with others, in the context budget.',
    ] },
    note: { title: 'In AI', text: 'Embedding models have input limits, often 512 tokens for older open models and 8,192 or more for newer ones and APIs. Text past the limit is cut silently, so a long chunk can lose its answer without any error.' },
    plain: [
      { term: 'chunk', means: 'A piece of a document that is embedded and retrieved on its own.', everyday: 'One index card from a long book.', ai: 'Unit of retrieval.' },
      { term: 'context budget', means: 'How much retrieved text you can send with the question.', everyday: 'How many pages fit in the envelope.', ai: 'Tokens left after the prompt.' },
      { term: 'answerable', means: 'The retrieved text contains what is needed to answer.', everyday: 'The page you opened has the answer on it.', ai: 'Our main metric.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Corpus', value: '12 guides, 16,007 words' },
      { label: 'Whole documents', value: '99.7%, 1,334 words' },
      { label: 'Model reads 384 words', value: '74.3%', hot: true },
      { label: 'Top 3 sections', value: '100%, 496 words' },
    ],
    view: () => row(
      table({ title: '288 questions', cols: ['answerable', 'words sent'],
        rows: [['99.7%', '1,334'], ['74.3%', '1,334'], ['100%', '496']], lead: (i) => ['whole docs', 'docs, 384 read', 'sections, top 3'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_chunk.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Size',
    title: 'Fixed-size chunks: size against context',
    kind: 'Step',
    body: [
      'The simplest splitter cuts every N words (or tokens, or characters), ignoring the text. It is fast and predictable, and it shows the main trade-off clearly. We kept the <strong>context budget</strong> fixed at 384 words per question, so smaller chunks mean a larger top k.',
      'Tiny chunks fail: 16-word chunks cut <strong>34.4%</strong> of facts in two and rarely carried the name of what they describe, so only 37.2% of questions were answerable. Growing the chunk helped up to <strong>192 words × top 2</strong> (<strong>85.8%</strong>). One chunk of 384 words fell back to 74.3%: a single big chunk mixes many topics, and one wrong pick uses the whole budget.',
      'Size is counted in tokens in practice; an English word is about 1.3 tokens. Common starting points are 200 to 500 tokens with top 3 to 10, but the best size depends on your documents and questions, so step 9 measures it.',
    ],
    example: { title: 'The size trade-off', steps: [
      'Too small: facts cut, context lost.',
      'Too big: topics mixed, few fit.',
      'Fix the budget, then vary size and k.',
      'Pick by measuring, not by habit.',
    ] },
    note: { title: 'Interview tip', text: 'When asked “what chunk size do you use?”, give a starting range and say you tune it on an evaluation set under a token budget, because the right size depends on how long the answers are in your documents.' },
    plain: [
      { term: 'fixed-size chunking', means: 'Cutting every N words or tokens, wherever that falls.', everyday: 'Cutting a ribbon every 10 cm.', ai: 'CharacterTextSplitter.' },
      { term: 'top k', means: 'How many chunks are retrieved per question.', everyday: 'How many search results you read.', ai: 'k = budget ÷ size.' },
    ],
    lines: part(2),
    facts: [
      { label: '16 words × 24', value: '37.2%' },
      { label: '64 words × 6', value: '68.4%' },
      { label: '192 words × 2', value: '85.8%', hot: true },
      { label: '384 words × 1', value: '74.3%' },
    ],
    view: () => row(
      table({ title: '384 words of context per question', cols: ['facts cut', 'answerable'],
        rows: [['34.4%', '37.2%'], ['17.4%', '55.2%'], ['10.4%', '68.4%'], ['5.2%', '81.6%'], ['4.2%', '85.8%'], ['1.7%', '74.3%']], lead: (i) => ['16 × 24', '32 × 12', '64 × 6', '128 × 3', '192 × 2', '384 × 1'][i], rowTone: (i) => (i === 4 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_SIZE, 'python', 'fixed_size.py'), output(OUT_SIZE, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 0 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Overlap',
    title: 'Overlap: repeat the edge of each chunk',
    kind: 'Step',
    body: [
      'With fixed-size chunks a fact that straddles a boundary is in neither chunk whole. <strong>Overlap</strong> starts each chunk a little before the previous one ended, so every short sentence is whole in at least one chunk.',
      'On 64-word chunks, no overlap cut <strong>10.4%</strong> of facts in two. Just 8 words of overlap (12%) took that to <strong>0%</strong> and answerable from 68.4% to <strong>76.4%</strong>. More overlap added little (78.8% at 50%) but grew the index from 253 to 493 chunks: more to embed, store and search, and more near-duplicates competing in the top k.',
      'Overlap is a patch for cutting in the wrong place. Splitting at sentence and paragraph boundaries (step 4) removes most of the need; 10–20% overlap is a common default when you do cut by size.',
    ],
    example: { title: 'Using overlap', steps: [
      'Overlap at least one long sentence.',
      '10–20% of the chunk is typical.',
      'Watch the index grow with it.',
      'Prefer cutting at sentence boundaries.',
    ] },
    note: { title: 'In AI', text: 'LangChain text splitters take chunk_size and chunk_overlap; LlamaIndex’s SentenceSplitter takes chunk_size and chunk_overlap in tokens. Overlapping chunks can both be retrieved, so drop near-duplicates before sending them.' },
    plain: [
      { term: 'overlap', means: 'Words shared by the end of one chunk and the start of the next.', everyday: 'Overlapping roof tiles so rain cannot get through.', ai: 'chunk_overlap.' },
      { term: 'boundary', means: 'The place where one chunk ends and the next begins.', everyday: 'A page break.', ai: 'Where facts get cut.' },
    ],
    lines: part(3),
    facts: [
      { label: 'No overlap', value: '10.4% cut, 68.4%' },
      { label: '8 words (12%)', value: '0% cut, 76.4%', hot: true },
      { label: '32 words (50%)', value: '78.8%' },
      { label: 'Index size', value: '253 → 493 chunks' },
    ],
    view: () => row(
      table({ title: '64-word chunks, top 6', cols: ['chunks', 'facts cut', 'answerable'],
        rows: [['253', '10.4%', '68.4%'], ['288', '0%', '76.4%'], ['336', '0%', '76.4%'], ['493', '0%', '78.8%']], lead: (i) => ['overlap 0', 'overlap 8', 'overlap 16', 'overlap 32'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_OVERLAP, 'python', 'overlap.py'), output(OUT_OVERLAP, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Recursive',
    title: 'Recursive splitting: paragraphs, then sentences, then words',
    kind: 'Step',
    body: [
      '<strong>Recursive splitting</strong> respects the text. It splits on the biggest separator first (blank lines between paragraphs). Any piece still over the limit is split on the next one (sentence ends), and only then on spaces. Small pieces are then packed together until the next one would pass the limit.',
      'With the same 128-word limit and top 3, it cut <strong>0%</strong> of facts against 5.2% for fixed-size chunks, and answerable rose from 81.6% to <strong>85.4%</strong>. Its chunks are a bit smaller on average (111 words against 121) because it stops at a paragraph end instead of filling to the limit.',
      'This is the usual default splitter. For code, use separators such as class and function definitions; for Markdown, headings come first (step 5).',
    ],
    example: { title: 'Recursive splitting', steps: [
      'Try paragraph breaks first.',
      'Too big? Split that piece at sentences.',
      'Still too big? Split at spaces.',
      'Pack small pieces up to the limit.',
    ] },
    note: { title: 'Interview tip', text: 'Name it precisely: LangChain’s RecursiveCharacterTextSplitter, separators ["\\n\\n", "\\n", " ", ""] by default, with language presets for Python, Markdown and others. Mention that length can be counted with the model’s tokenizer.' },
    plain: [
      { term: 'separator', means: 'A place where text may be split, such as a blank line or a full stop.', everyday: 'The joints where you can fold a map.', ai: 'Ordered from big to small.' },
      { term: 'recursive splitting', means: 'Splitting at big separators first and smaller ones only when needed.', everyday: 'Cut a cake into slices, then cut a slice only if it is too big.', ai: 'The usual default.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Fixed 128', value: '5.2% cut, 81.6%' },
      { label: 'Recursive 128', value: '0% cut, 85.4%', hot: true },
      { label: 'Average size', value: '121 vs 111 words' },
      { label: 'Chunks', value: '132 vs 144' },
    ],
    view: () => row(
      table({ title: 'max 128 words, top 3', cols: ['facts cut', 'answerable'],
        rows: [['5.2%', '81.6%'], ['0%', '85.4%']], lead: (i) => ['fixed', 'recursive'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_RECURSIVE, 'python', 'recursive_split.py'), output(OUT_RECURSIVE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Headings',
    title: 'Structure-aware chunks: never cross a heading',
    kind: 'Step',
    body: [
      'Documents come with structure: headings, lists, tables, slides, functions. Sections are written to be about one thing, so a chunk that spans two sections blends two topics into one vector. <strong>Structure-aware</strong> chunking splits at headings first, then recursively inside each section.',
      'Recursive chunks that ignored headings mixed two sections <strong>65.3%</strong> of the time. Splitting at headings first brought that to <strong>0%</strong> and answerable from 85.4% to 88.2%, and every chunk now knows its document and heading as metadata.',
      'The remaining misses are telling: facts that named their subject were answerable 96.8% of the time, but facts that said <strong>“it”</strong> only <strong>78.0%</strong>, because a chunk from the middle of a section no longer contains the section’s name. Step 7 fixes this.',
    ],
    example: { title: 'Splitting by structure', steps: [
      'Markdown or HTML: split at headings.',
      'Slides: one chunk per slide.',
      'Code: split at functions and classes.',
      'Tables: keep rows with their header.',
    ] },
    note: { title: 'In AI', text: 'LangChain has MarkdownHeaderTextSplitter and HTMLHeaderTextSplitter; LlamaIndex has MarkdownNodeParser. Document parsers such as Unstructured and Docling return elements with their section titles (10 Document Processing).' },
    plain: [
      { term: 'structure-aware chunking', means: 'Splitting along the document’s own sections and elements.', everyday: 'Cutting a newspaper by article, not by column inch.', ai: 'Heading-based splitters.' },
      { term: 'metadata', means: 'Facts stored with a chunk, such as its title and heading.', everyday: 'The label on a filing folder.', ai: 'Filters and citations.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Mixing sections', value: '65.3% → 0%' },
      { label: 'Answerable', value: '85.4% → 88.2%' },
      { label: 'Facts with a name', value: '96.8%' },
      { label: 'Facts with “it”', value: '78.0%', hot: true },
    ],
    view: () => row(
      table({ title: 'max 128 words, top 3', cols: ['mixed', 'answerable'],
        rows: [['65.3%', '85.4%'], ['0%', '88.2%']], lead: (i) => ['recursive', 'headings first'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_HEADINGS, 'python', 'by_heading.py'), output(OUT_HEADINGS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Semantic',
    title: 'Semantic chunking: cut where the topic changes',
    kind: 'Step',
    body: [
      '<strong>Semantic chunking</strong> embeds every sentence and compares each point in the text with the next few sentences. Where the similarity drops, the topic probably changed, so it starts a new chunk. Our version compares the 3 sentences before each gap with the 3 after, cuts at the lowest 10% of gaps, and keeps chunks between 40 and 128 words.',
      'It scored <strong>87.8%</strong>, a little above recursive splitting (85.4%), but still mixed two sections in <strong>73.8%</strong> of its chunks: short sections with generic sentences do not change topic sharply enough. Splitting at headings did slightly better (88.2%) with no model at all.',
      'Semantic chunking costs an embedding per sentence and a threshold to tune. It is worth trying on long text with no structure, such as transcripts, but test it against simpler splitters first: published comparisons often find fixed or recursive chunks just as good.',
    ],
    example: { title: 'Semantic chunking', steps: [
      'Split into sentences; embed each one.',
      'Compare the text before and after each gap.',
      'Cut where similarity is lowest.',
      'Cap the size; set a minimum.',
    ] },
    note: { title: 'Interview tip', text: 'A balanced answer: semantic chunking can help unstructured text, but it is slower, adds a tuning knob and is not reliably better. Say you would add it only if it wins on your evaluation set.' },
    plain: [
      { term: 'semantic chunking', means: 'Cutting where neighbouring sentences stop being similar.', everyday: 'Starting a new paragraph when the subject changes.', ai: 'SemanticChunker.' },
      { term: 'threshold', means: 'The similarity below which a cut is made.', everyday: 'How different two things must be to count as different.', ai: 'A percentile of gaps.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Fixed 128', value: '81.6%' },
      { label: 'Recursive 128', value: '85.4%' },
      { label: 'Semantic', value: '87.8%, 73.8% mixed', hot: true },
      { label: 'Headings first', value: '88.2%, 0% mixed' },
    ],
    view: () => row(
      table({ title: 'max 128 words, top 3', cols: ['mixed', 'answerable'],
        rows: [['72.0%', '81.6%'], ['65.3%', '85.4%'], ['73.8%', '87.8%'], ['0%', '88.2%']], lead: (i) => ['fixed', 'recursive', 'semantic', 'headings'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_SEMANTIC, 'python', 'semantic_chunks.py'), output(OUT_SEMANTIC, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Headers',
    title: 'Contextual chunk headers: say where the chunk is from',
    kind: 'Step',
    body: [
      'A chunk from the middle of a section often says “it”, “this setting” or “the limit”. On its own it has lost its subject, so neither the retriever nor the LLM can tell what it describes. A <strong>contextual chunk header</strong> fixes that by putting the document title and section path in front of each chunk before it is embedded and sent: “Lumen Notes guide: Sync > Sync cache: It shows a small badge…”.',
      'With headers, facts that said “it” went from <strong>78.0%</strong> to <strong>99.2%</strong> answerable, and all facts from 88.2% to <strong>99.7%</strong>. It costs a few words per chunk and no model calls.',
      'Anthropic’s <strong>contextual retrieval</strong> goes further: an LLM reads the whole document and writes one or two sentences of context for each chunk. That helps when the structure alone does not say enough, at the cost of one LLM call per chunk at indexing time (cheaper with prompt caching).',
    ],
    example: { title: 'Adding context to chunks', steps: [
      'Keep title and heading path as metadata.',
      'Prefix them to the text you embed.',
      'Send the same header to the LLM.',
      'Optional: an LLM-written context line.',
    ] },
    note: { title: 'In AI', text: 'Many pipelines embed “title + heading + chunk” but store and display the plain chunk. Either way, the header should match what the user would call things, so use real titles, not file names.' },
    plain: [
      { term: 'contextual header', means: 'Title and section path added in front of a chunk.', everyday: 'The running header at the top of a book page.', ai: 'Fixes lost subjects.' },
      { term: 'contextual retrieval', means: 'An LLM writes a short context for each chunk before indexing.', everyday: 'A librarian’s note on each index card.', ai: 'Anthropic’s method.' },
    ],
    lines: part(7),
    facts: [
      { label: '“it” facts before', value: '78.0%' },
      { label: '“it” facts after', value: '99.2%', hot: true },
      { label: 'All facts', value: '88.2% → 99.7%' },
      { label: 'Cost', value: 'a few words per chunk' },
    ],
    view: () => row(
      table({ title: 'headings first, top 3', cols: ['named', '“it”', 'all'],
        rows: [['96.8%', '78.0%', '88.2%'], ['100%', '99.2%', '99.7%']], lead: (i) => ['no header', 'with header'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_HEADER, 'python', 'chunk_headers.py'), output(OUT_HEADER, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Small-to-big',
    title: 'Small-to-big: match small pieces, send the parent',
    kind: 'Step',
    body: [
      'Small chunks match questions precisely; big chunks give the LLM enough to answer. <strong>Small-to-big</strong> (also called parent document retrieval) uses both: index small pieces, here 1,824 single sentences, and when one matches, send its <strong>parent</strong>, here the whole section.',
      'Bare sentences were answerable only 53.5% of the time, since most lost their subject. With a header each, they answered single facts <strong>99.7%</strong> of the time in only 46 words. But for 96 questions that needed all three facts of a section, sending the matched sentences worked just <strong>5.2%</strong> of the time. Sending the parent section answered <strong>100%</strong> of both kinds for 173 words.',
      'Variants: the <strong>sentence window</strong> sends each matched sentence with a few sentences around it; <strong>hierarchical</strong> indexes keep several levels and send a parent when enough of its children match.',
    ],
    example: { title: 'Small-to-big retrieval', steps: [
      'Index small pieces with a parent id.',
      'Retrieve the top small pieces.',
      'Swap each for its parent; remove duplicates.',
      'Send parents up to the budget.',
    ] },
    note: { title: 'Interview tip', text: 'This is the answer to “small chunks retrieve better but answers come out incomplete”: decouple what you search from what you send. LangChain’s ParentDocumentRetriever and LlamaIndex’s sentence window and auto-merging retrievers do it.' },
    plain: [
      { term: 'parent document', means: 'The larger text a small chunk came from.', everyday: 'The chapter a quote came from.', ai: 'Sent instead of the match.' },
      { term: 'sentence window', means: 'A matched sentence sent with its neighbours.', everyday: 'Reading a quote with the lines around it.', ai: 'Window size 2–5.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Sentences, no header', value: '53.5% one fact' },
      { label: 'Sentences + header', value: '99.7% one, 5.2% three' },
      { label: 'Send the section', value: '100% both', hot: true },
      { label: 'Words sent', value: '46 vs 173' },
    ],
    view: () => row(
      table({ title: 'index sentences, send…', cols: ['one fact', 'three facts', 'words'],
        rows: [['53.5%', '0%', '26'], ['99.7%', '5.2%', '46'], ['100%', '100%', '173']], lead: (i) => ['bare sentences', 'sentences + header', 'parent section'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_SMALLBIG, 'python', 'small_to_big.py'), output(OUT_SMALLBIG, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Tuning',
    title: 'Choosing size and top k on held-out questions',
    kind: 'Step',
    body: [
      'Chunking is tuned like any other setting: with an evaluation set. Collect real questions, mark the text that answers each, and include questions that need several facts. Split them into a <strong>tuning</strong> half and a <strong>held-out</strong> half so you do not fit the settings to the very questions you report on.',
      'We tried maximum chunk sizes of 32 to 256 words with top 1 to 8, all with headings and headers, kept only settings within the 384-word budget, and scored the average of one-fact and three-fact answerable rates. The best (top 2 of up to 256 words) scored 100% at 346 words, but <strong>top 1</strong> was within one point at <strong>173 words</strong>, so we took the cheaper one.',
      'On the held-out questions it answered <strong>99.3%</strong> of one-fact and 100% of three-fact questions. Here “up to 256 words” means whole sections, because our sections are about 170 words; your documents will give a different answer, which is the point of measuring.',
    ],
    example: { title: 'Tuning recipe', steps: [
      'Questions with their answer text.',
      'Split into tuning and held-out halves.',
      'Grid search size, overlap, k under budget.',
      'Take the cheapest near the best; confirm.',
    ] },
    note: { title: 'Interview tip', text: 'Measure the retrieved context, not only the final answer: context recall (did the chunks contain what is needed?) separates chunking problems from generation problems. 10 RAG Evaluation goes further.' },
    plain: [
      { term: 'held-out set', means: 'Questions kept aside to check the chosen setting.', everyday: 'A practice exam you did not study from.', ai: 'Avoids overfitting the settings.' },
      { term: 'grid search', means: 'Trying every combination of a few values.', everyday: 'Testing every size of shoe on the shelf.', ai: 'Size × overlap × k.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Best score', value: 'top 2 × 256, 346 words' },
      { label: 'Picked', value: 'top 1 × 256, 173 words', hot: true },
      { label: 'Held-out, one fact', value: '99.3%' },
      { label: 'Held-out, three facts', value: '100%' },
    ],
    view: () => row(
      table({ title: 'tuning questions, budget 384 words', cols: ['one fact', 'three', 'words'],
        rows: [['100%', '100%', '346'], ['98.6%', '100%', '173'], ['100%', '97.9%', '370'], ['97.9%', '95.8%', '293'], ['99.3%', '93.8%', '277']], lead: (i) => ['256 × 2', '256 × 1', '128 × 4', '64 × 6', '128 × 3'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_TUNE, 'python', 'tune_chunks.py'), output(OUT_TUNE, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Updates',
    title: 'Stable chunk ids: one edit, one re-embed',
    kind: 'Step',
    body: [
      'Documents change, and every changed chunk must be re-embedded and replaced (10 Document Processing step 10). How you chunk decides how much changes. With <strong>fixed-size</strong> chunks keyed by position, adding one sentence near the start of a guide shifted every later chunk: <strong>11</strong> chunks to re-embed.',
      'With chunks split at headings and keyed by <strong>document, heading and number</strong>, the same edit changed <strong>1</strong> chunk. Compare a content hash of each chunk with the stored one, re-embed only those that differ, upsert them by id, and delete ids that disappeared.',
      'Store with each chunk what you will need later: its id, document id and version, heading path, position, and the text hash. The same fields drive filters, citations in answers (“from Sync guide > Sync cache”) and debugging when a retrieval goes wrong.',
    ],
    example: { title: 'Chunk metadata to store', steps: [
      'Stable id: doc + heading + number.',
      'Content hash of the chunk text.',
      'Heading path and position.',
      'Document version and date.',
    ] },
    note: { title: 'In AI', text: 'LlamaIndex’s ingestion pipeline with a docstore, and LangChain’s indexing API with a record manager, both skip unchanged chunks by hash and delete removed ones, so re-ingesting a folder does not duplicate it.' },
    plain: [
      { term: 'stable id', means: 'An id that stays the same when unrelated text changes.', everyday: 'A house number, not “the third house from the corner”.', ai: 'Upsert key.' },
      { term: 'content hash', means: 'A short fingerprint of the text that changes when the text does.', everyday: 'A seal that breaks if the letter is opened.', ai: 'Skip unchanged chunks.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Fixed, by position', value: '11 re-embeds', hot: true },
      { label: 'By heading', value: '1 re-embed' },
      { label: 'Id example', value: 'guide # heading # 0' },
      { label: 'Also store', value: 'hash, version, path' },
    ],
    view: () => row(
      col(
        table({ title: 'one sentence added to one guide', cols: ['chunks', 're-embed'],
          rows: [['132', '11'], ['192', '1']], lead: (i) => ['fixed 128', 'by heading'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
        callout('Chunk at natural boundaries (headings, then paragraphs and sentences), keep each chunk about one named thing with a contextual header, search small and send the parent when answers need context, tune size and k on held-out questions under a budget, and give chunks stable ids and hashes so updates stay small.', 'hot'),
      ),
      col(codeBox(PY_UPDATE, 'python', 'chunk_ids.py'), output(OUT_UPDATE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about chunking strategies',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 7 and 8 come up most: choosing chunk size, overlap, contextual headers and small-to-big retrieval. Be ready to explain the size trade-off with a context budget and to say how you would measure it.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to real documents: which splitter you would start with for PDFs, Markdown, code or transcripts, which metadata you would store, how you would tune size and top k on your own questions, and how chunk ids keep re-indexing cheap.' },
    view: () => row(col(...CHK_QA.slice(0, 5)), col(...CHK_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is overlap; 2 is tokens; 3 is the context budget; 4 is re-embedding; 5 is small-to-big cost.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take 20 of your own documents and write 40 questions with the passage that answers each, 10 of them needing two or more passages. Compare fixed-size, recursive and heading-based chunking, with and without contextual headers, at three chunk sizes under one token budget. Report answerable rate, tokens sent and chunk count, then add small-to-big for the best one and decide what you would ship.' },
    lines: part(11),
    view: () => row(
      col(...CHK_PRACTICE_CARDS),
      col(
        codeBox(CHK_PY_PRACTICE, 'python', 'practice.py'),
        output(CHK_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
