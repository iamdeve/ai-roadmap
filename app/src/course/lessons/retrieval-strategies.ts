// 10 · Retrieval Strategies: what happens between the user’s question and
// the chunks the LLM reads, measured on a toy corpus. The basic top-k
// search, choosing k and a score threshold, rewriting follow-up questions,
// multi-query retrieval, HyDE, decomposing comparisons, self-querying
// metadata filters, MMR for diversity, routing between collections, and
// assembling the final context. 10 Hybrid Search and 10 Reranking cover the
// next two stages; 10 Chunking Strategies covers the chunks themselves.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 and
// scikit-learn 1.10 (run, not typed). The corpus is 12 made-up help guides
// built in code (96 sections, 288 facts). Retrieval uses TF-IDF vectors so
// results repeat exactly. Steps that need an LLM (rewriting, paraphrasing,
// HyDE, splitting, filters) use small rule-based stand-ins, each marked in
// the code with the job a real LLM call would do. Snippets share a session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_BASE = String.raw`# 1. The baseline: embed the question, take the top k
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
    def search(self, q, k=3, where=None):
        s = self.scores(q)
        if where: s = np.where([all(c.get(f) == x for f, x in where.items()) for c in self.chunks], s, -1)
        top = np.argsort(-s)[:k]; return [(int(j), round(float(s[j]), 3)) for j in top if s[j] >= 0]
R = Retriever(chunks)
def hit(results, f): return f['chunk'] in [j for j, _ in results]
f = facts[0]
print(f'{len(chunks)} chunks, {len(facts)} facts. Direct question: {f["direct"]!r}')
print('   top 3:', R.search(f['direct']), '  right chunk:', f['chunk'])
print(f'Casual question: {f["casual"]!r}')
print('   top 3:', R.search(f['casual']))
for style in ('direct', 'casual'):
    print(f'{style:7} questions: right chunk in top 1 {np.mean([hit(R.search(f[style], 1), f) for f in facts]):6.1%}   top 3 {np.mean([hit(R.search(f[style], 3), f) for f in facts]):6.1%}')`;
const OUT_BASE = String.raw`96 chunks, 288 facts. Direct question: 'How many files does the sync tracker accept?'
   top 3: [(0, 0.402), (2, 0.341), (1, 0.286)]   right chunk: 0
Casual question: 'How many attachments can I add to the tracker for syncing?'
   top 3: [(63, 0.344), (65, 0.22), (78, 0.22)]
direct  questions: right chunk in top 1  88.2%   top 3  99.7%
casual  questions: right chunk in top 1   8.3%   top 3  26.0%`;
const PY_K = String.raw`# 2. Top k and a score threshold: how many chunks, and when to return none
for k in (1, 3, 5, 10):
    print(f'top {k:2}: direct questions with the right chunk {np.mean([hit(R.search(f["direct"], k), f) for f in facts]):6.1%}   chunks sent {k}')
OUT_OF_SCOPE = ['How do I bake sourdough bread?', 'Who won the football match yesterday?', 'What is the capital of Peru?', 'Can you recommend a good film?',
                'How tall is Mount Everest?', 'What should I cook for dinner tonight?', 'How do I change a car tyre?', 'Is it going to rain tomorrow?',
                'Translate hello into French.', 'What is the best laptop to buy?', 'How many members can join my gym?', 'How many days are in a leap year?']
top = lambda q: R.scores(q).max()
direct, casual, outside = (np.array([top(q) for q in qs]) for qs in ([f['direct'] for f in facts], [f['casual'] for f in facts], OUT_OF_SCOPE))
for name, s in (('direct questions', direct), ('casual questions', casual), ('unrelated questions', outside)):
    print(f'top score, {name:19} lowest {s.min():.3f}   median {np.median(s):.3f}   highest {s.max():.3f}')
for t in (0.10, 0.20, 0.28, 0.35):
    print(f'threshold {t:.2f}: answers {np.mean(direct >= t):6.1%} of direct and {np.mean(casual >= t):6.1%} of casual questions, refuses {np.mean(outside < t):6.1%} of unrelated ones')`;
const OUT_K = String.raw`top  1: direct questions with the right chunk  88.2%   chunks sent 1
top  3: direct questions with the right chunk  99.7%   chunks sent 3
top  5: direct questions with the right chunk 100.0%   chunks sent 5
top 10: direct questions with the right chunk 100.0%   chunks sent 10
top score, direct questions    lowest 0.295   median 0.435   highest 0.556
top score, casual questions    lowest 0.215   median 0.343   highest 0.391
top score, unrelated questions lowest 0.000   median 0.000   highest 0.261
threshold 0.10: answers 100.0% of direct and 100.0% of casual questions, refuses  75.0% of unrelated ones
threshold 0.20: answers 100.0% of direct and 100.0% of casual questions, refuses  83.3% of unrelated ones
threshold 0.28: answers 100.0% of direct and  72.9% of casual questions, refuses 100.0% of unrelated ones
threshold 0.35: answers  91.0% of direct and  24.7% of casual questions, refuses 100.0% of unrelated ones`;
const PY_REWRITE = String.raw`# 3. Rewriting follow-ups into stand-alone questions
REWRITE_PROMPT = ('Rewrite the last user message as a stand-alone question, replacing words like it or that with what they refer to '
                  'in the conversation. Return only the question.\n\nConversation:\n{history}\nLast message: {question}')
def rewrite(history, question):                     # stands in for one LLM call with REWRITE_PROMPT
    named = [e for e in re.findall(r'the ([a-z]+ [a-z]+)', ' '.join(history).lower()) if e in ALL]
    return re.sub(r'\bit\b', f'the {named[-1]}', question) if named else question
def convo(f):                                       # the user asked about another feature first, then this one
    o = random.choice([e for e in ALL if e != f['e']])
    return ([f'What does the {o} do?', f'The {o} is part of {o.split()[0].capitalize()} in Lumen Notes.',
             f'OK. And the {f["e"]}?', f'The {f["e"]} is part of {f["e"].split()[0].capitalize()} too.'], f'How many {f["unit"]} does it {f["qverb"]}?', f)
convos = [convo(f) for f in facts]
h, q, f = convos[0]
print('history:', h); print('follow-up:', repr(q)); print('rewritten:', repr(rewrite(h, q)))
for name, make in (('follow-up as typed', lambda h, q: q), ('whole history + follow-up', lambda h, q: ' '.join(h + [q])), ('rewritten by the LLM step', rewrite)):
    print(f'{name:36} right chunk in top 3 {np.mean([hit(R.search(make(h, q), 3), f) for h, q, f in convos]):6.1%}')`;
const OUT_REWRITE = String.raw`history: ['What does the plans queue do?', 'The plans queue is part of Plans in Lumen Notes.', 'OK. And the sync tracker?', 'The sync tracker is part of Sync too.']
follow-up: 'How many files does it accept?'
rewritten: 'How many files does the sync tracker accept?'
follow-up as typed                   right chunk in top 3   8.3%
whole history + follow-up            right chunk in top 3  70.1%
rewritten by the LLM step            right chunk in top 3  99.7%`;
const PY_MULTI = String.raw`# 4. Multi-query: ask the question several ways and merge the results
SYN = {'stuff': ['items', 'things'], 'kept': ['keeps', 'stored'], 'long': ['days', 'time'], 'often': ['minutes', 'frequently'], 'update': ['refreshes', 'updates'],
       'phones': ['devices', 'mobiles'], 'laptops': ['devices', 'computers'], 'attachments': ['files', 'uploads'], 'add': ['accepts', 'attach'],
       'space': ['megabytes', 'storage'], 'people': ['members', 'users'], 'join': ['allows', 'invited'], 'wait': ['hours', 'waits'], 'big': ['pages', 'large'],
       'document': ['pages', 'file'], 'locales': ['languages', 'regions'], 'syncing': ['sync', 'synchronisation'], 'shared': ['sharing', 'shared'],
       'payments': ['billing', 'charges'], 'exporting': ['export', 'download'], 'importing': ['import', 'upload'], 'searching': ['search', 'find'],
       'internet': ['offline', 'connection'], 'safety': ['security', 'protection'], 'subscriptions': ['plans', 'tiers'], 'phone': ['mobile', 'handset'],
       'connected': ['integrations', 'linked'], 'administrators': ['admin', 'managers']}
def paraphrases(q, n, rng):                         # stands in for “write n other ways to ask this question”
    return [' '.join(rng.choice(SYN.get(w.lower(), [w])) for w in re.findall(r"[\w']+", q)) for _ in range(n)]
def multi_query(q, n, k=3, seed=0):
    best = {}
    for v in [q] + paraphrases(q, n, random.Random(seed)):
        for j, s in R.search(v, k): best[j] = max(best.get(j, 0), s)   # merge: keep each chunk's best score
    return sorted(best.items(), key=lambda x: -x[1])[:k]
f = facts[0]; print('casual:', repr(f['casual'])); print('variants:', paraphrases(f['casual'], 3, random.Random(0)))
for n in (0, 1, 3, 5):
    print(f'original + {n} variants: casual questions with the right chunk in top 3 {np.mean([hit(multi_query(f["casual"], n, seed=i), f) for i, f in enumerate(facts)]):6.1%}   searches per question {n + 1}')`;
const OUT_MULTI = String.raw`casual: 'How many attachments can I add to the tracker for syncing?'
variants: ['How many files can I attach to the tracker for sync', 'How many files can I attach to the tracker for sync', 'How many uploads can I attach to the tracker for synchronisation']
original + 0 variants: casual questions with the right chunk in top 3  26.0%   searches per question 1
original + 1 variants: casual questions with the right chunk in top 3  72.6%   searches per question 2
original + 3 variants: casual questions with the right chunk in top 3  93.8%   searches per question 4
original + 5 variants: casual questions with the right chunk in top 3  96.9%   searches per question 6`;
const PY_HYDE = String.raw`# 5. HyDE: search with a made-up answer instead of the question
GUESS = {'kept': ['keeps items for 30 days', 'stores things for a month'], 'often': ['refreshes every 10 minutes', 'updates a few times an hour'],
         'phones': ['works on up to 5 devices', 'runs on several computers'], 'attachments': ['accepts up to 20 files', 'takes many uploads'],
         'space': ['stores up to 500 megabytes', 'has plenty of storage'], 'people': ['allows up to 50 members', 'lets many users in'],
         'wait': ['waits 24 hours', 'takes about a day'], 'big': ['handles up to 300 pages', 'takes large files'], 'locales': ['supports 12 languages', 'works in many regions']}
def hypothetical(q, rng):                           # stands in for “write a short passage that answers this question”
    words = re.findall(r"[\w']+", q.lower()); key = next(w for w in words if w in GUESS)
    area = ' '.join(rng.choice(SYN.get(w, [w])) for w in words[words.index('for') + 1:])
    return f'The {words[words.index("for") - 1]} for {area} {rng.choice(GUESS[key])}.'
f = facts[0]; print('casual:', repr(f['casual'])); print('hypothetical answer:', repr(hypothetical(f['casual'], random.Random(0))))
def hyde(q, n, seed, k=3):
    rng = random.Random(seed); texts = [hypothetical(q, rng) for _ in range(n)]
    s = np.mean([R.scores(t) for t in texts], axis=0)               # the HyDE paper averages several answers
    return [(int(j), s[j]) for j in np.argsort(-s)[:k]]
for n in (1, 3, 5):
    print(f'HyDE with {n} made-up answer(s): casual questions with the right chunk in top 3 {np.mean([hit(hyde(f["casual"], n, i), f) for i, f in enumerate(facts)]):6.1%}')`;
const OUT_HYDE = String.raw`casual: 'How many attachments can I add to the tracker for syncing?'
hypothetical answer: 'The tracker for synchronisation takes many uploads.'
HyDE with 1 made-up answer(s): casual questions with the right chunk in top 3  67.0%
HyDE with 3 made-up answer(s): casual questions with the right chunk in top 3  90.6%
HyDE with 5 made-up answer(s): casual questions with the right chunk in top 3  94.4%`;
const PY_DECOMPOSE = String.raw`# 6. Decomposition: split a comparison into one search per part
by_unit = {}
for f in facts: by_unit.setdefault(f['unit'], []).append(f)
rng = random.Random(1); comps = []
for _ in range(150):
    unit = rng.choice(list(by_unit)); parts = rng.sample(by_unit[unit], 3)
    names = [f'the {p["e"]}' for p in parts]
    comps.append({'q': f'Which {parts[0]["verb"].split()[0]} the most {unit}: {names[0]}, {names[1]} or {names[2]}?', 'parts': parts})
def decompose(c):                                   # stands in for “split this into simple questions, one per thing compared”
    p = c['parts'][0]
    return [f'How many {p["unit"]} does the {e} {p["qverb"]}?' for e in re.findall(r'the ([a-z]+ [a-z]+)', c['q'].split(':')[1])]
print('question:', repr(comps[0]['q'])); print('sub-questions:', decompose(comps[0]))
def all_found(results, c): got = {j for j, _ in results}; return all(p['chunk'] in got for p in c['parts'])
for k in (3, 6):
    print(f'one search, top {k}:                    all 3 chunks found {np.mean([all_found(R.search(c["q"], k), c) for c in comps]):6.1%}   chunks sent {k}')
for k in (1, 2):
    print(f"3 sub-questions, top {k} each:          all 3 chunks found {np.mean([all_found([r for s in decompose(c) for r in R.search(s, k)], c) for c in comps]):6.1%}   chunks sent {3 * k}")`;
const OUT_DECOMPOSE = String.raw`question: 'Which refreshes the most minutes: the admin history, the sharing vault or the search tracker?'
sub-questions: ['How many minutes does the admin history refresh?', 'How many minutes does the sharing vault refresh?', 'How many minutes does the search tracker refresh?']
one search, top 3:                    all 3 chunks found   6.7%   chunks sent 3
one search, top 6:                    all 3 chunks found  50.0%   chunks sent 6
3 sub-questions, top 1 each:          all 3 chunks found  64.0%   chunks sent 3
3 sub-questions, top 2 each:          all 3 chunks found  94.7%   chunks sent 6`;
const PY_SELFQ = String.raw`# 7. Self-query: turn words in the question into a metadata filter
old = []
for j, c in enumerate(chunks):
    if c['doc'] in ('Sync guide', 'Billing guide', 'Mobile guide', 'Plans guide'):     # an archived 2024 copy with older numbers
        text = re.sub(r'\d+', lambda m: str(int(m.group()) // 2 + 1), c['text']).replace(' guide >', ' guide (2024 version) >')
        old.append({**c, 'status': 'archived', 'text': text, 'current': j})
R2 = Retriever(chunks + old)
ver = [f for f in facts if chunks[f['chunk']]['doc'] in ('Sync guide', 'Billing guide', 'Mobile guide', 'Plans guide')]
old_q = [{**f, 'direct': f'In the 2024 version, how many {f["unit"]} does the {f["e"]} {f["qverb"]}?',
          'chunk': len(chunks) + [o['current'] for o in old].index(f['chunk'])} for f in ver]
def self_query(q):                                  # stands in for “extract filters as JSON, then the search text”
    if re.search(r'2024|old version|previous version', q): return re.sub(r'In the 2024 version, h', 'H', q), {'status': 'archived'}
    return q, {'status': 'current'}                 # default: current documents only
print('extracted:', self_query(old_q[0]['direct'])); print('extracted:', self_query(ver[0]['direct']))
def run(q, use_filter):
    text, where = self_query(q) if use_filter else (q, None); return R2.search(text, 3, where)
other = {o['current']: len(chunks) + i for i, o in enumerate(old)}; other.update({v: k for k, v in other.items()})   # each chunk's other version
for use in (False, True):
    cur = [run(f['direct'], use) for f in ver]; was = [run(f['direct'], use) for f in old_q]
    print(f'{"with extracted filter" if use else "no filter":22} current questions: right chunk on top {np.mean([r[0][0] == f["chunk"] for r, f in zip(cur, ver)]):6.1%}, '
          f'old copy also sent {np.mean([other[f["chunk"]] in [j for j, _ in r] for r, f in zip(cur, ver)]):6.1%}   |   2024 questions: right chunk on top {np.mean([r[0][0] == f["chunk"] for r, f in zip(was, old_q)]):6.1%}')`;
const OUT_SELFQ = String.raw`extracted: ('How many files does the sync tracker accept?', {'status': 'archived'})
extracted: ('How many files does the sync tracker accept?', {'status': 'current'})
no filter              current questions: right chunk on top  78.1%, old copy also sent  85.4%   |   2024 questions: right chunk on top  84.4%
with extracted filter  current questions: right chunk on top  79.2%, old copy also sent   0.0%   |   2024 questions: right chunk on top  83.3%`;
const PY_MMR = String.raw`# 8. MMR: stop near-duplicates from filling the top k
copies = [{**c, 'text': c['text'].replace(' guide >', ' guide (PDF copy) >'), 'section': j} for j, c in enumerate(chunks)]
R3 = Retriever([{**c, 'section': j} for j, c in enumerate(chunks)] + copies)   # the same guides indexed twice, as happens with mirrors
def mmr(q, k=6, lam=0.5, pool=30):
    s = R3.scores(q); cand = list(np.argsort(-s)[:pool]); picked = []
    while cand and len(picked) < k:
        def value(j): return lam * s[j] - (1 - lam) * max([float((R3.M[j] @ R3.M[p].T).toarray()[0, 0]) for p in picked], default=0)
        best = max(cand, key=value); picked.append(best); cand.remove(best)   # relevant, but unlike what is already picked
    return [(int(j), s[j]) for j in picked]
def sections(res): return [R3.chunks[j]['section'] for j, _ in res]
def found(res, c): return all(p['chunk'] in sections(res) for p in c['parts'])
for name, fn in (('plain top 6', lambda q: R3.search(q, 6)), ('MMR, lambda 0.7', lambda q: mmr(q, lam=0.7)), ('MMR, lambda 0.5', lambda q: mmr(q, lam=0.5))):
    res = [fn(c['q']) for c in comps]
    print(f'{name:16} different sections in the top 6 {np.mean([len(set(sections(r))) for r in res]):4.1f}   comparison questions with all 3 chunks {np.mean([found(r, c) for r, c in zip(res, comps)]):6.1%}')`;
const OUT_MMR = String.raw`plain top 6      different sections in the top 6  3.3   comparison questions with all 3 chunks  10.0%
MMR, lambda 0.7  different sections in the top 6  6.0   comparison questions with all 3 chunks  52.7%
MMR, lambda 0.5  different sections in the top 6  6.0   comparison questions with all 3 chunks  36.0%`;
const PY_ROUTE = String.raw`# 9. Routing: send each question to the right collection
notes, release_of = [], {}
for r, area in enumerate(random.Random(2).sample(list(AREAS), 12)):   # 12 releases, each adding one guide’s 8 features
    feats = [j for j, c in enumerate(chunks) if c['doc'] == f'{area} guide']; release_of.update({j: r for j in feats})
    notes.append({'doc': 'release notes', 'text': f'Version 4.{r} release notes. ' + ' '.join(f'Added the {chunks[j]["heading"].lower()}.' for j in feats)})
note_q = [{'q': f'Which version added the {c["heading"].lower()}?', 'chunk': release_of[i]} for i, c in enumerate(chunks)]
ROUTES = {'guides': ['How many files does the export vault accept?', 'How long does the cache keep items?', 'How do I change the settings?',
                     'How many members can join the workspace?', 'How often does it refresh?'],
          'release notes': ['Which version added this feature?', 'When did the queue change?', 'What changed in version 4.2?',
                            'What is new in the latest release?', 'Which release introduced the badge?']}
rv = TfidfVectorizer().fit([e for ex in ROUTES.values() for e in ex])
centres = {r: np.asarray(rv.transform(ex).mean(axis=0)) for r, ex in ROUTES.items()}
def route(q):                                       # a semantic router: nearest set of example questions (an LLM call also works)
    v = rv.transform([q]).toarray(); return max(centres, key=lambda r: (v @ centres[r].T).item())
G, N, ALLR = R, Retriever(notes), Retriever(chunks + notes)
print('routes:', route(facts[0]['direct']), '|', route(note_q[0]['q']))
print(f'router accuracy: guide questions {np.mean([route(f["direct"]) == "guides" for f in facts]):6.1%}   release questions {np.mean([route(n["q"]) == "release notes" for n in note_q]):6.1%}')
def top(q, routed):                                  # global id: guides first, then release notes
    if not routed: return ALLR.search(q, 1)[0][0]
    return G.search(q, 1)[0][0] if route(q) == 'guides' else len(chunks) + N.search(q, 1)[0][0]
for routed in (False, True):
    print(f'{"routed to its own index" if routed else "one index with everything":26} right on top: guide questions {np.mean([top(f["direct"], routed) == f["chunk"] for f in facts]):6.1%}'
          f'   release questions {np.mean([top(x["q"], routed) == len(chunks) + x["chunk"] for x in note_q]):6.1%}')`;
const OUT_ROUTE = String.raw`routes: guides | release notes
router accuracy: guide questions 100.0%   release questions 100.0%
one index with everything  right on top: guide questions  14.2%   release questions 100.0%
routed to its own index    right on top: guide questions  88.2%   release questions 100.0%`;
const PY_CONTEXT = String.raw`# 10. Putting the context together: merge, dedupe, fit the budget, order, cite
def assemble(question, per_search, budget=400, fair=True):
    if fair: ranked = [r for rank in zip(*per_search) for r in rank]                    # 1st of every search, then 2nd of every search
    else: ranked = sorted([r for rs in per_search for r in rs], key=lambda x: -x[1])   # by raw score
    picked, used = [], 0
    for j, s in ranked:
        n = len(chunks[j]['text'].split())
        if j not in picked and used + n <= budget: picked.append(j); used += n
    picked = picked[0::2] + picked[1::2][::-1]                                         # strongest at the start and the end
    blocks = '\n'.join(f'[{i + 1}] {chunks[j]["text"]}' for i, j in enumerate(picked))
    prompt = ('Answer using only the sources below and cite them like [1]. If they do not contain the answer, say you do not know.\n\n'
              f'{blocks}\n\nQuestion: {question}')
    return prompt, picked, used
for budget in (300, 500):
    for fair in (False, True):
        sent = [assemble(c['q'], [R.search(s, 2) for s in decompose(c)], budget, fair)[1] for c in comps]
        print(f'budget {budget} words, {"each search’s best first" if fair else "merged by score":25} comparisons with all 3 chunks sent {np.mean([all(p["chunk"] in s for p in c["parts"]) for s, c in zip(sent, comps)]):6.1%}')
prompt, picked, used = assemble(comps[0]['q'], [R.search(s, 2) for s in decompose(comps[0])])
print(f'{len(picked)} chunks, {used} words of sources. The prompt starts:')
print(prompt[:330] + ' ...')`;
const OUT_CONTEXT = String.raw`budget 300 words, merged by score           comparisons with all 3 chunks sent  41.3%
budget 300 words, each search’s best first  comparisons with all 3 chunks sent  64.7%
budget 500 words, merged by score           comparisons with all 3 chunks sent  94.0%
budget 500 words, each search’s best first  comparisons with all 3 chunks sent  92.7%
4 chunks, 329 words of sources. The prompt starts:
Answer using only the sources below and cite them like [1]. If they do not contain the answer, say you do not know.

[1] Lumen Notes Admin guide > Admin history: This works the same way on the web, desktop and mobile apps. Many teams check it before a release. It refreshes every 273 minutes. You can change its settings from the  ...`;
const RET_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Recall@k from the rank of the right chunk (0 = not found in the top 10)
ranks = [1, 2, 1, 0, 4, 1, 3, 1, 7, 2]
for k in (1, 3, 5):
    print(f'P1 recall@{k} = {sum(0 < r <= k for r in ranks) / len(ranks):.1f}')

# P2. A score threshold
real = [0.62, 0.48, 0.55, 0.31, 0.44, 0.29, 0.51]
unrelated = [0.12, 0.33, 0.05, 0.18]
for t in (0.30, 0.35):
    print(f'P2 threshold {t}: answers {sum(s >= t for s in real)} of {len(real)} real questions, refuses {sum(s < t for s in unrelated)} of {len(unrelated)} unrelated')

# P3. Cost of multi-query retrieval
llm_ms, search_ms, n = 600, 25, 4                     # one LLM call writes n variants; n + 1 searches
print(f'P3 searches in parallel: {llm_ms + search_ms} ms; one after another: {llm_ms + (n + 1) * search_ms} ms; plain search: {search_ms} ms')

# P4. MMR by hand (lambda 0.7)
rel = {'A': 0.90, 'B': 0.88, 'C': 0.70, 'D': 0.65}
sim = {('A', 'B'): 0.95, ('A', 'C'): 0.20, ('A', 'D'): 0.10, ('B', 'C'): 0.25, ('B', 'D'): 0.15, ('C', 'D'): 0.30}
s = lambda x, y: sim.get((x, y), sim.get((y, x)))
picked, lam = [], 0.7
while len(picked) < 3:
    left = [c for c in rel if c not in picked]
    score = {c: lam * rel[c] - (1 - lam) * max([s(c, p) for p in picked], default=0) for c in left}
    best = max(score, key=score.get); picked.append(best)
    print(f'P4 pick {best}: scores ' + ', '.join(f'{c} {v:.3f}' for c, v in score.items()))

# P5. Filling a context budget
chunks = [('c1', 180), ('c2', 220), ('c3', 150), ('c4', 90), ('c5', 200)]   # already in order of preference, with token counts
budget, used, sent = 500, 0, []
for name, tokens in chunks:
    if used + tokens <= budget: sent.append(name); used += tokens
print(f'P5 send {sent} = {used} tokens of {budget}')`;
const RET_OUT_PRACTICE = String.raw`P1 recall@1 = 0.4
P1 recall@3 = 0.7
P1 recall@5 = 0.8
P2 threshold 0.3: answers 6 of 7 real questions, refuses 3 of 4 unrelated
P2 threshold 0.35: answers 5 of 7 real questions, refuses 4 of 4 unrelated
P3 searches in parallel: 625 ms; one after another: 725 ms; plain search: 25 ms
P4 pick A: scores A 0.630, B 0.616, C 0.490, D 0.455
P4 pick C: scores B 0.331, C 0.430, D 0.425
P4 pick D: scores B 0.331, D 0.365
P5 send ['c1', 'c2', 'c4'] = 490 tokens of 500`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the baseline retriever', PY_BASE],
  ['top k and a threshold', PY_K],
  ['rewriting follow-ups', PY_REWRITE],
  ['multi-query retrieval', PY_MULTI],
  ['HyDE', PY_HYDE],
  ['decomposition', PY_DECOMPOSE],
  ['self-query filters', PY_SELFQ],
  ['MMR', PY_MMR],
  ['routing', PY_ROUTE],
  ['assembling the context', PY_CONTEXT],
  ['practice: solutions', RET_PY_PRACTICE],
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

const RET_QA = [
  card('1. What does a basic RAG retriever do, and where does it fail?', 'It embeds the question, finds the k nearest chunks and passes them to the LLM. It works when the question uses the same words and shape as the documents: our direct questions found the right chunk in the top 3 99.7% of the time. It fails when users ask casually (26.0%), refer back to earlier turns (8.3% for “how many files does it accept?”), compare several things, or when stale or duplicate copies crowd the results (steps 1, 3, 6, 7, 8).'),
  card('2. How do you choose top k, and should you use a similarity threshold?', 'Larger k raises recall but sends more text and more noise to the LLM; measure recall@k and pick the smallest k that reaches your target, often 3 to 10 (step 2). A threshold lets the system answer “I do not know” for off-topic questions: 0.28 refused all our unrelated questions but also dropped 27.1% of casual real ones. Scores are not comparable across models, so set it from your own data, and treat it as one signal, not a hard rule.'),
  card('3. Why and how do you rewrite queries in a chat?', 'Follow-up messages such as “how many files does it accept?” do not say what “it” is, so they retrieve the wrong chunk (8.3% top 3). Pasting the whole history drags in earlier topics (70.1%). An LLM step that rewrites the last message into a stand-alone question using the history fixed it (99.7%, step 3). LangChain calls it a history-aware retriever; LlamaIndex a condense-question chat engine.'),
  card('4. What is multi-query retrieval?', 'An LLM writes several versions of the question; each is searched, and the results are merged (union, keeping each chunk’s best score, or reciprocal rank fusion). Different wordings reach chunks written in different words. Casual questions went from 26.0% to 93.8% with 3 variants and 96.9% with 5 (step 4). The cost is one LLM call plus more searches, which can run in parallel.'),
  card('5. What is HyDE, and when does it help?', 'Hypothetical Document Embeddings: an LLM writes a short made-up answer, and you search with that answer instead of the question, because answers look more like documents than questions do. It works even if the made-up facts are wrong, since only the wording matters. One made-up answer took casual questions from 26.0% to 67.0%; averaging 5 reached 94.4% (step 5). It adds latency and can mislead on topics the LLM knows nothing about.'),
  card('6. How do you handle questions that compare several things or need several hops?', 'Decompose them: an LLM splits the question into sub-questions, each is searched, and the results are combined. For “which refreshes the most: A, B or C?”, one search found all three chunks 6.7% of the time in the top 3 and 50.0% in the top 6; three sub-questions with the top 2 each found them 94.7% of the time (step 6). Multi-hop questions (the answer to one search decides the next) need the searches in sequence.'),
  card('7. What is a self-querying retriever?', 'An LLM reads the question and extracts metadata filters (version, date, product, author) plus the text to search, then runs a filtered vector search. It also applies defaults such as “current documents only”. With archived 2024 copies in the index, the old copy was sent alongside 85.4% of current answers; with extracted filters, 0% (step 7). The schema of allowed fields must be given to the LLM, and filters should be checked before they run.'),
  card('8. What is MMR and why use it?', 'Maximal marginal relevance picks results one by one, scoring each as λ × relevance − (1 − λ) × its highest similarity to results already picked. It stops near-duplicates filling the top k. With every guide indexed twice, plain top 6 held only 3.3 different sections and found all three parts of a comparison 10.0% of the time; MMR with λ 0.7 gave 6 sections and 52.7% (step 8). Too much diversity (λ 0.5) hurt relevance (36.0%).'),
  card('9. What is query routing?', 'Choosing which index, tool or pipeline answers a question: product guides, release notes, a SQL database, web search or no retrieval at all. A semantic router compares the question with example questions for each route; an LLM can also choose. With guides and release notes in one index, only 14.2% of guide questions got the right chunk on top, because each release note names every feature of a guide in one short chunk; routing restored 88.2% (step 9).'),
  card('10. How do you assemble the retrieved chunks into the prompt?', 'Merge results from all searches, remove duplicates, fill a token budget in order of preference, place the strongest chunks at the start and end (models use the middle of long contexts less well), number them for citations and tell the model to answer only from them. Under a tight 300-word budget, taking each sub-question’s best chunk first sent all needed chunks 64.7% of the time against 41.3% when merging by raw score (step 10).'),
];

const RET_PRACTICE_CARDS = [
  card('P1. Recall@k', 'The right chunk came at ranks 1, 2, 1, not found, 4, 1, 3, 1, 7, 2 for ten questions. What are recall@1, @3 and @5?'),
  card('P2. Choosing a threshold', 'Real questions scored 0.62, 0.48, 0.55, 0.31, 0.44, 0.29, 0.51; unrelated ones 0.12, 0.33, 0.05, 0.18. What happens at a threshold of 0.30 and of 0.35?'),
  card('P3. Multi-query latency', 'An LLM call takes 600 ms and writes 4 variants; each search takes 25 ms. How long does multi-query take with searches in parallel, one after another, and how long is plain search?'),
  card('P4. MMR by hand', 'Relevance A 0.90, B 0.88, C 0.70, D 0.65. Similarities A–B 0.95, A–C 0.20, A–D 0.10, B–C 0.25, B–D 0.15, C–D 0.30. Pick 3 with λ = 0.7.'),
  card('P5. Context budget', 'Chunks in order of preference are 180, 220, 150, 90 and 200 tokens. Which do you send with a 500-token budget, if you skip any chunk that does not fit?'),
  card('Say it out loud', 'In one minute: “Users say our RAG assistant misses answers when they ask follow-up questions or compare products. What would you change in retrieval?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-retrieval-strategies',
  code,
  factsTitle: 'Retrieval Strategies',
  factsFoot: 'Retrieval is more than one vector search. Choose k and a threshold from measurements, rewrite follow-ups into stand-alone questions, widen casual questions with multi-query or HyDE, split comparisons into sub-questions, turn words into metadata filters, keep results diverse with MMR, route to the right collection, and assemble a deduplicated, budgeted, cited context.',
  steps: [
  {
    label: 'Baseline',
    title: 'The baseline: embed the question, take the top k',
    kind: 'Concept',
    body: [
      'The simplest retriever embeds the user’s question, finds the k nearest chunks and sends them to the LLM. Everything in this lesson is a way to improve one of those three moves: what text you search with, how you search, and what you send.',
      'Our corpus is the notes-app help guides again: 96 sections, each one chunk with a contextual header (10 Chunking Strategies), and 288 facts. Each fact has a <strong>direct</strong> question in the guides’ own words (“How many files does the sync tracker accept?”) and a <strong>casual</strong> one as a user might type it (“How many attachments can I add to the tracker for syncing?”).',
      'Direct questions found the right chunk in the top 3 <strong>99.7%</strong> of the time. Casual ones, with the same meaning, managed <strong>26.0%</strong>. Neural embeddings close part of that gap because they know many synonyms, but the gap between how users ask and how documents are written never fully goes away; steps 3 to 5 attack it.',
    ],
    example: { title: 'The retrieval pipeline', steps: [
      'Prepare the query (rewrite, expand, filter).',
      'Search one or more indexes.',
      'Merge, dedupe, rerank.',
      'Assemble the context with citations.',
    ] },
    note: { title: 'In AI', text: 'LangChain retrievers and LlamaIndex query engines wrap exactly this pipeline, with ready-made pieces for most steps here: MultiQueryRetriever, HyDE query transforms, SelfQueryRetriever, MMR search, routers and history-aware retrievers.' },
    plain: [
      { term: 'retriever', means: 'The part of RAG that finds chunks for a question.', everyday: 'The librarian who fetches books.', ai: 'Query → top k chunks.' },
      { term: 'query', means: 'The text you search with; not always the user’s exact words.', everyday: 'What you type into a search box.', ai: 'Can be rewritten.' },
      { term: 'vocabulary gap', means: 'Users and documents using different words for the same thing.', everyday: '“Fridge” vs “refrigeration unit”.', ai: 'Lowers recall.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Chunks', value: '96 sections' },
      { label: 'Direct, top 3', value: '99.7%' },
      { label: 'Casual, top 3', value: '26.0%', hot: true },
      { label: 'Casual, top 1', value: '8.3%' },
    ],
    view: () => row(
      table({ title: '288 questions each', cols: ['top 1', 'top 3'],
        rows: [['88.2%', '99.7%'], ['8.3%', '26.0%']], lead: (i) => ['direct', 'casual'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_BASE, 'python', 'baseline.py'), output(OUT_BASE, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'k and threshold',
    title: 'Top k and a score threshold',
    kind: 'Step',
    body: [
      '<strong>k</strong> is how many chunks you send. More chunks raise recall but cost tokens and add noise the LLM may repeat. Direct questions reached 99.7% at k 3 and 100% at k 5, so k 3 to 5 is enough here; pick the smallest k that reaches your target on your own questions.',
      'A <strong>score threshold</strong> lets the system say “I do not know” when nothing is close enough. Unrelated questions (“How do I bake sourdough bread?”) mostly scored 0, but “How many members can join my gym?” scored 0.261 because it shares words. A threshold of <strong>0.28</strong> refused all unrelated questions and kept every direct one, but also refused <strong>27.1%</strong> of casual real questions, which score lower.',
      'So a threshold is a trade-off measured on your data, and scores are not comparable between embedding models or after a model change. Many systems instead let the LLM decide whether the sources answer the question, or use a reranker’s score (10 Reranking), which is better calibrated.',
    ],
    example: { title: 'Setting k and a threshold', steps: [
      'Measure recall@k for k = 1, 3, 5, 10.',
      'Take the smallest k that meets the target.',
      'Plot top scores: real vs unrelated.',
      'Set the cut-off; recheck after model changes.',
    ] },
    note: { title: 'Interview tip', text: 'Asked “how do you stop hallucinated answers to off-topic questions?”, mention three layers: a retrieval score cut-off, a prompt that says to answer only from the sources or say you do not know, and an answer check against the sources.' },
    plain: [
      { term: 'top k', means: 'The number of best-scoring chunks returned.', everyday: 'The first page of results.', ai: 'k = 3 to 10.' },
      { term: 'threshold', means: 'A minimum score; below it nothing is returned.', everyday: 'A pass mark.', ai: 'Enables “I don’t know”.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Top 3 / top 5', value: '99.7% / 100%' },
      { label: 'Highest unrelated', value: '0.261' },
      { label: 'Threshold 0.28', value: 'refuses 100% unrelated' },
      { label: '…and casual', value: '27.1% refused', hot: true },
    ],
    view: () => row(
      table({ title: 'threshold on the top score', cols: ['direct', 'casual', 'unrelated refused'],
        rows: [['100%', '100%', '75.0%'], ['100%', '100%', '83.3%'], ['100%', '72.9%', '100%'], ['91.0%', '24.7%', '100%']], lead: (i) => ['0.10', '0.20', '0.28', '0.35'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_K, 'python', 'top_k_threshold.py'), output(OUT_K, { title: 'Output', tone: (i) => (i === 9 ? 'hot' : i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Rewrite',
    title: 'Rewriting follow-ups into stand-alone questions',
    kind: 'Step',
    body: [
      'In a chat, people write “how many files does it accept?” and expect you to know what “it” is. Searched on its own, that question names nothing, and found the right chunk in the top 3 only <strong>8.3%</strong> of the time.',
      'Pasting the whole history into the search helps (<strong>70.1%</strong>) but drags in every earlier topic: our users first asked about another feature, and its words pulled the search the wrong way. The standard fix is a <strong>query rewriting</strong> step: an LLM reads the history and the last message and returns one stand-alone question, “How many files does the sync tracker accept?”. That scored <strong>99.7%</strong>, the same as a direct question.',
      'The rewritten question is only for retrieval; the LLM still sees the real conversation when it answers. Skip the rewrite on the first turn, and keep the prompt short so it adds little latency.',
    ],
    example: { title: 'Query rewriting', steps: [
      'Take the last few turns of history.',
      'LLM: rewrite as a stand-alone question.',
      'Search with the rewritten question.',
      'Answer with the real conversation.',
    ] },
    note: { title: 'In AI', text: 'LangChain’s create_history_aware_retriever and LlamaIndex’s CondenseQuestionChatEngine do this. The prompt in REWRITE_PROMPT in the code is a typical one; a small, fast model is usually enough.' },
    plain: [
      { term: 'query rewriting', means: 'Turning the user’s message into a better search query.', everyday: 'A colleague rephrasing your question for the help desk.', ai: 'Condense question.' },
      { term: 'stand-alone question', means: 'A question that makes sense with no conversation around it.', everyday: 'A note someone could read cold.', ai: 'Resolves “it”, “that”.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Follow-up as typed', value: '8.3%' },
      { label: 'Whole history pasted', value: '70.1%' },
      { label: 'Rewritten by LLM step', value: '99.7%', hot: true },
      { label: 'Cost', value: 'one small LLM call' },
    ],
    view: () => row(
      table({ title: 'right chunk in the top 3', cols: ['recall'],
        rows: [['8.3%'], ['70.1%'], ['99.7%']], lead: (i) => ['as typed', 'history pasted', 'rewritten'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_REWRITE, 'python', 'rewrite.py'), output(OUT_REWRITE, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 3 ? 'drop' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Multi-query',
    title: 'Multi-query: ask the question several ways',
    kind: 'Step',
    body: [
      'One wording reaches one part of the vector space. <strong>Multi-query retrieval</strong> has an LLM write several versions of the question, searches each, and merges the results; here each chunk keeps its best score across the searches. A version that happens to use the documents’ words finds what the user’s own wording missed.',
      'Our stand-in “LLM” swaps casual words for alternatives, some matching the guides (“attachments” → “files”) and some not (“uploads”). Casual questions went from <strong>26.0%</strong> with the original alone to <strong>72.6%</strong> with one extra version, <strong>93.8%</strong> with three and 96.9% with five.',
      'The cost is one LLM call plus n + 1 searches, which can run in parallel. Results from different versions can also be merged with reciprocal rank fusion (10 Hybrid Search) instead of the best score.',
    ],
    example: { title: 'Multi-query retrieval', steps: [
      'LLM: write 3–5 versions of the question.',
      'Search each version (in parallel).',
      'Merge: union, best score or RRF.',
      'Keep the top k of the merged list.',
    ] },
    note: { title: 'Interview tip', text: 'Multi-query and HyDE are both query expansion. Mention when not to use them: simple keyword-like questions, tight latency budgets, or when your embedding model already handles the wording well; measure first.' },
    plain: [
      { term: 'multi-query', means: 'Searching with several rewordings and merging results.', everyday: 'Asking three librarians the same question.', ai: 'MultiQueryRetriever.' },
      { term: 'query expansion', means: 'Adding words or versions to a query to widen recall.', everyday: 'Searching “sofa OR couch”.', ai: 'Multi-query, HyDE.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Original only', value: '26.0%' },
      { label: '+1 version', value: '72.6%' },
      { label: '+3 versions', value: '93.8%', hot: true },
      { label: '+5 versions', value: '96.9%' },
    ],
    view: () => row(
      table({ title: 'casual questions, top 3', cols: ['recall', 'searches'],
        rows: [['26.0%', '1'], ['72.6%', '2'], ['93.8%', '4'], ['96.9%', '6']], lead: (i) => ['original', '+1', '+3', '+5'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_MULTI, 'python', 'multi_query.py'), output(OUT_MULTI, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'HyDE',
    title: 'HyDE: search with a made-up answer',
    kind: 'Step',
    body: [
      'Questions and documents have different shapes: “how long is stuff kept?” versus “It keeps items for 30 days.” <strong>HyDE</strong> (Hypothetical Document Embeddings) asks an LLM to write a short answer as if it knew it, then searches with that answer. The facts in it may be wrong; only its wording and shape matter.',
      'Our stand-in writes one sentence such as “The tracker for synchronisation takes many uploads.” One made-up answer lifted casual questions from 26.0% to <strong>67.0%</strong>. The HyDE paper averages the embeddings of several answers; with 3 we reached <strong>90.6%</strong> and with 5, 94.4%.',
      'HyDE costs an LLM call that writes text, so it adds more latency than a rewrite. It can mislead when the LLM knows nothing about your domain and invents the wrong vocabulary, so keep the original question in the mix or test both.',
    ],
    example: { title: 'HyDE', steps: [
      'LLM: write a short answer passage.',
      'Embed the passage (or several).',
      'Search with the average vector.',
      'Answer from the real chunks found.',
    ] },
    note: { title: 'In AI', text: 'LlamaIndex has HyDEQueryTransform; in LangChain it is HypotheticalDocumentEmbedder. A related idea at indexing time is to generate likely questions for each chunk and index those too.' },
    plain: [
      { term: 'HyDE', means: 'Searching with an LLM-written hypothetical answer.', everyday: 'Describing the book you want instead of asking for it.', ai: 'Answer-to-answer matching.' },
      { term: 'hypothetical document', means: 'A made-up passage used only for searching.', everyday: 'A sketch for a police artist.', ai: 'Never shown to the user.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Question only', value: '26.0%' },
      { label: '1 made-up answer', value: '67.0%' },
      { label: '3 made-up answers', value: '90.6%', hot: true },
      { label: '5 made-up answers', value: '94.4%' },
    ],
    view: () => row(
      table({ title: 'casual questions, top 3', cols: ['recall'],
        rows: [['26.0%'], ['67.0%'], ['90.6%'], ['94.4%']], lead: (i) => ['question', 'HyDE × 1', 'HyDE × 3', 'HyDE × 5'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_HYDE, 'python', 'hyde.py'), output(OUT_HYDE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Decompose',
    title: 'Decomposition: one search per part of the question',
    kind: 'Step',
    body: [
      'Some questions need several chunks: “Which refreshes the most minutes: the admin history, the sharing vault or the search tracker?” One vector for the whole question sits between the three topics, so a single search found all three chunks in the top 3 only <strong>6.7%</strong> of the time, and <strong>50.0%</strong> in the top 6.',
      '<strong>Query decomposition</strong> has an LLM split the question into simple sub-questions, one per thing compared, and searches each. With the top 2 for each sub-question (6 chunks, the same as the single top 6), all three were found <strong>94.7%</strong> of the time.',
      'For <strong>multi-hop</strong> questions, where the second search depends on the first answer (“how many files does the feature that replaced the old inbox accept?”), the sub-questions run in order and each answer feeds the next query. That is the step towards agents in section 11.',
    ],
    example: { title: 'Decomposing a question', steps: [
      'LLM: split into sub-questions.',
      'Search each one (top 1–2).',
      'Combine the chunks, deduplicated.',
      'Multi-hop: search in sequence.',
    ] },
    note: { title: 'Interview tip', text: 'Name the pattern and its cost: decomposition multiplies searches and adds an LLM call, so route only complex questions to it (step 9). LlamaIndex’s SubQuestionQueryEngine is a ready-made version.' },
    plain: [
      { term: 'decomposition', means: 'Splitting a complex question into simpler ones.', everyday: 'Breaking a shopping trip into one list per shop.', ai: 'Sub-question queries.' },
      { term: 'multi-hop', means: 'A question whose answer needs one lookup to plan the next.', everyday: 'Finding a friend’s address to find their postcode.', ai: 'Sequential retrieval.' },
    ],
    lines: part(6),
    facts: [
      { label: 'One search, top 3', value: '6.7%' },
      { label: 'One search, top 6', value: '50.0%' },
      { label: '3 searches, top 1', value: '64.0%' },
      { label: '3 searches, top 2', value: '94.7%', hot: true },
    ],
    view: () => row(
      table({ title: '150 three-way comparisons', cols: ['all 3 found', 'chunks'],
        rows: [['6.7%', '3'], ['50.0%', '6'], ['64.0%', '3'], ['94.7%', '6']], lead: (i) => ['1 search, top 3', '1 search, top 6', 'split, top 1', 'split, top 2'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_DECOMPOSE, 'python', 'decompose.py'), output(OUT_DECOMPOSE, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Self-query',
    title: 'Self-query: turn words into metadata filters',
    kind: 'Step',
    body: [
      'Some words in a question are not topics but <strong>conditions</strong>: “in the 2024 version”, “for the Pro plan”, “last month”. Searching with them as plain text works poorly; they should become a <strong>metadata filter</strong> (10 Vector Databases step 6). A <strong>self-querying retriever</strong> has an LLM read the question, extract filters for known fields, and return the remaining text to search.',
      'We added archived 2024 copies of four guides with older numbers. Without filters, the old copy was sent along with the current one for <strong>85.4%</strong> of current questions, so the LLM saw two conflicting numbers. Extracting <strong>status = current</strong> by default, and <strong>archived</strong> when the question names 2024, cut that to <strong>0%</strong>.',
      'The ranking errors that remained (about 1 in 5 within the right guide) are a job for hybrid search and reranking, not filters. Give the LLM the list of fields and allowed values, and validate the filter before running it.',
    ],
    example: { title: 'Self-querying', steps: [
      'Describe the filterable fields to the LLM.',
      'LLM: return {query, filter} as JSON.',
      'Validate the filter; add defaults.',
      'Run a filtered vector search.',
    ] },
    note: { title: 'In AI', text: 'LangChain’s SelfQueryRetriever and LlamaIndex’s VectorIndexAutoRetriever do this. Structured outputs (JSON schema) make the extracted filter reliable to parse.' },
    plain: [
      { term: 'self-query', means: 'An LLM writes the filter and search text from the question.', everyday: 'A shop assistant hearing “size 9, black” and going to that shelf.', ai: 'Query + filter.' },
      { term: 'default filter', means: 'A filter applied unless the question says otherwise.', everyday: 'Showing only items in stock.', ai: 'status = current.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Old copy sent, no filter', value: '85.4%', hot: true },
      { label: 'Old copy sent, filter', value: '0%' },
      { label: 'Right chunk on top', value: '78.1% → 79.2%' },
      { label: '2024 questions', value: '84.4% → 83.3%' },
    ],
    view: () => row(
      table({ title: '96 questions about versioned guides', cols: ['old copy sent', 'right on top'],
        rows: [['85.4%', '78.1%'], ['0%', '79.2%']], lead: (i) => ['no filter', 'extracted filter'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_SELFQ, 'python', 'self_query.py'), output(OUT_SELFQ, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'MMR',
    title: 'MMR: keep the top k diverse',
    kind: 'Step',
    body: [
      'Duplicates are common in real indexes: the same page from the help centre and a PDF export, mirrored wikis, near-identical versions. They fill the top k with the same text, leaving no room for the second thing a question needs. We indexed every guide twice; the plain top 6 held only <strong>3.3</strong> different sections on average.',
      '<strong>Maximal marginal relevance</strong> (MMR) picks results one at a time, scoring each candidate as λ × its relevance minus (1 − λ) × its similarity to the closest result already picked. With <strong>λ 0.7</strong>, the top 6 held 6 different sections and comparisons found all three chunks <strong>52.7%</strong> of the time, against <strong>10.0%</strong> for the plain top 6.',
      'λ 0.5 also gave 6 sections but only 36.0%, because it began picking less relevant chunks just for being different. Remove exact duplicates at ingestion first (10 Document Processing step 8), then use MMR with λ around 0.5 to 0.8 for what remains.',
    ],
    example: { title: 'MMR selection', steps: [
      'Take the top 20–50 candidates.',
      'Pick the most relevant one.',
      'Then pick by relevance minus similarity.',
      'Tune λ: 1 = plain ranking, 0 = diversity only.',
    ] },
    note: { title: 'Interview tip', text: 'Write the MMR formula from memory: argmax over candidates of λ·sim(q, d) − (1 − λ)·max over picked p of sim(d, p). Most vector stores offer it as a search type (search_type="mmr" with fetch_k and lambda_mult in LangChain).' },
    plain: [
      { term: 'MMR', means: 'Maximal marginal relevance: relevant but not redundant results.', everyday: 'A playlist that is good but not the same song twice.', ai: 'λ trades relevance for diversity.' },
      { term: 'near-duplicate', means: 'Text that is almost the same as other text.', everyday: 'Two photocopies of one page.', ai: 'Wastes top-k slots.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Plain top 6', value: '3.3 sections, 10.0%' },
      { label: 'MMR λ 0.7', value: '6 sections, 52.7%', hot: true },
      { label: 'MMR λ 0.5', value: '6 sections, 36.0%' },
      { label: 'No duplicates (step 6)', value: '50.0%' },
    ],
    view: () => row(
      table({ title: 'every guide indexed twice, top 6', cols: ['sections', 'all 3 found'],
        rows: [['3.3', '10.0%'], ['6.0', '52.7%'], ['6.0', '36.0%']], lead: (i) => ['plain', 'MMR λ 0.7', 'MMR λ 0.5'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_MMR, 'python', 'mmr.py'), output(OUT_MMR, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Routing',
    title: 'Routing: send each question to the right collection',
    kind: 'Step',
    body: [
      'Real assistants have several sources: product guides, release notes, a database of orders, web search, or nothing at all for small talk. <strong>Routing</strong> decides where each question goes before any search runs. A <strong>semantic router</strong> compares the question with a few example questions for each route; an LLM call or a small classifier also works.',
      'We added 12 release notes, each listing the 8 features one release added. Thrown into one index with the guides, they took over: only <strong>14.2%</strong> of guide questions got the right chunk on top, because each note names every feature of a guide in one short chunk. A router with 5 example questions per route sent every question to the right place, and guide questions went back to <strong>88.2%</strong> with release questions still 100%.',
      'Routing also saves cost: route simple questions to plain search and only complex ones to decomposition or agents. Log the router’s choices, since a wrong route fails silently.',
    ],
    example: { title: 'Building a router', steps: [
      'List routes: indexes, tools, “no search”.',
      'Write 5–20 example questions per route.',
      'Route by nearest examples or an LLM.',
      'Log choices; add examples for misses.',
    ] },
    note: { title: 'In AI', text: 'LlamaIndex has RouterQueryEngine with LLM or embedding selectors; the semantic-router library does example-based routing; LangChain uses RunnableBranch or tool calling. Section 11 turns routes into tools an agent chooses.' },
    plain: [
      { term: 'routing', means: 'Choosing which source or pipeline handles a question.', everyday: 'A receptionist sending you to the right desk.', ai: 'Router query engine.' },
      { term: 'semantic router', means: 'Routing by similarity to example questions.', everyday: 'Sorting mail by looking like past letters.', ai: 'No LLM call needed.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Router accuracy', value: '100% both' },
      { label: 'One index, guide questions', value: '14.2%', hot: true },
      { label: 'Routed, guide questions', value: '88.2%' },
      { label: 'Release questions', value: '100% either way' },
    ],
    view: () => row(
      table({ title: 'right chunk on top', cols: ['guide qs', 'release qs'],
        rows: [['14.2%', '100%'], ['88.2%', '100%']], lead: (i) => ['one index', 'routed'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_ROUTE, 'python', 'router.py'), output(OUT_ROUTE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Context',
    title: 'Assembling the context: merge, dedupe, budget, cite',
    kind: 'Step',
    body: [
      'The last step turns search results into the prompt. <strong>Merge</strong> the lists from every search, <strong>dedupe</strong> by chunk id, fill a <strong>token budget</strong> in order of preference, and <strong>number</strong> each chunk so the answer can cite it. Tell the model to answer only from the sources and to say when they do not contain the answer.',
      'How you merge matters when the budget is tight. With 300 words for a three-way comparison, merging all results by raw score sent all three needed chunks <strong>41.3%</strong> of the time, because one sub-question’s second-best chunk could beat another’s best. Taking <strong>each sub-question’s best first</strong> raised that to <strong>64.7%</strong>. With 500 words both methods were above 92%.',
      'Order matters too: models use the start and end of a long context better than the middle (“lost in the middle”), so put the strongest chunks first and last. Keep chunk ids and sources with the prompt, so the UI can show citations and you can debug a bad answer back to the chunks that caused it.',
    ],
    example: { title: 'Building the prompt', steps: [
      'Merge fairly across searches; dedupe.',
      'Fill the token budget in order.',
      'Strongest first and last.',
      'Number sources; ask for citations.',
    ] },
    note: { title: 'In AI', text: 'Production systems log the query, rewritten query, filters, retrieved ids, scores and the final prompt for every request. That trace is what 10 RAG Evaluation and observability tools (section 13) read.' },
    plain: [
      { term: 'context assembly', means: 'Building the final prompt from retrieved chunks.', everyday: 'Packing a briefing folder for a meeting.', ai: 'Merge, dedupe, budget, cite.' },
      { term: 'lost in the middle', means: 'Models paying less attention to the middle of long inputs.', everyday: 'Remembering the first and last items of a list.', ai: 'Order chunks.' },
    ],
    lines: part(10),
    facts: [
      { label: '300 words, by score', value: '41.3%' },
      { label: '300 words, fair', value: '64.7%', hot: true },
      { label: '500 words, by score', value: '94.0%' },
      { label: '500 words, fair', value: '92.7%' },
    ],
    view: () => row(
      col(
        table({ title: 'all 3 chunks sent, by budget', cols: ['by score', 'best of each first'],
          rows: [['41.3%', '64.7%'], ['94.0%', '92.7%']], lead: (i) => ['300 words', '500 words'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
        callout('Measure k and thresholds, rewrite follow-ups, widen casual questions with multi-query or HyDE, split comparisons, extract filters, keep results diverse with MMR, route to the right source, and assemble a fair, deduplicated, budgeted and cited context.', 'hot'),
      ),
      col(codeBox(PY_CONTEXT, 'python', 'assemble_context.py'), output(OUT_CONTEXT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about retrieval strategies',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 5 and 8 come up most: query rewriting in chat, multi-query, HyDE and MMR. Be ready to write the MMR formula and to explain when each technique is worth its extra LLM call.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to a product: which of these you would add first for your users’ questions, how you would measure the gain, what each adds to latency and cost, and how you would log every step to debug bad answers.' },
    view: () => row(col(...RET_QA.slice(0, 5)), col(...RET_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is recall@k; 2 is a threshold; 3 is multi-query latency; 4 is MMR; 5 is the context budget.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a RAG app over your own documents and write 60 test questions: 20 direct, 20 casual and 20 follow-ups or comparisons. Measure recall@5 for plain search, then add query rewriting, multi-query and MMR one at a time with a real LLM. Record recall, latency and cost per question for each, and decide which to keep.' },
    lines: part(11),
    view: () => row(
      col(...RET_PRACTICE_CARDS),
      col(
        codeBox(RET_PY_PRACTICE, 'python', 'practice.py'),
        output(RET_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
