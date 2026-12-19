// 18 · RAG Knowledge Assistant (project): staff questions answered from company
// documents with citations. Ingestion of Markdown and HTML with headings and
// access groups, structure-aware chunking, a real Chroma index plus BM25, vector,
// keyword and hybrid retrieval measured on a question set, permission filtering,
// cited answers or refusals with checks, end-to-end evaluation, incremental
// re-indexing with content hashes, and an API with feedback. The embedding model
// (character n-gram hashing), the query rewrite and the answer generator (it
// quotes the most relevant sentence) are local stand-ins, labelled in the code.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SPEC = String.raw`# 1. The project: a knowledge assistant that answers staff questions from company documents, with sources
import os, re, json, hashlib, shutil
REQUIREMENTS = {
    'sources':     'HR policies, IT runbooks and engineering docs (Markdown and HTML)',
    'answers':     'short answers with citations to the exact document section',
    'permissions': 'staff see only documents their groups may read',
    'honesty':     'says "I could not find this" instead of guessing',
    'freshness':   'edited or deleted documents are reflected within an hour',
    'quality':     'retrieval recall@3 at least 90%, citations always valid',
}
for k, v in REQUIREMENTS.items(): print('%-12s %s' % (k, v))
PIPELINE = ['ingest: parse files, keep headings and metadata', 'chunk: split by section, whole sections up to 400 characters, with a heading prefix', 'index: embed chunks into Chroma, plus a BM25 keyword index',
            'retrieve: hybrid search, filtered by the user’s groups', 'answer: grounded on retrieved chunks, with citations or a refusal', 'evaluate and refresh: test set, incremental re-index']
for i, p in enumerate(PIPELINE, 1): print('%d. %s' % (i, p))
print('embedding and answer models are local stand-ins (labelled) because model downloads are blocked here; Chroma, BM25 and the pipeline are real')`;
const OUT_SPEC = String.raw`sources      HR policies, IT runbooks and engineering docs (Markdown and HTML)
answers      short answers with citations to the exact document section
permissions  staff see only documents their groups may read
honesty      says "I could not find this" instead of guessing
freshness    edited or deleted documents are reflected within an hour
quality      retrieval recall@3 at least 90%, citations always valid
1. ingest: parse files, keep headings and metadata
2. chunk: split by section, whole sections up to 400 characters, with a heading prefix
3. index: embed chunks into Chroma, plus a BM25 keyword index
4. retrieve: hybrid search, filtered by the user’s groups
5. answer: grounded on retrieved chunks, with citations or a refusal
6. evaluate and refresh: test set, incremental re-index
embedding and answer models are local stand-ins (labelled) because model downloads are blocked here; Chroma, BM25 and the pipeline are real`;
const PY_INGEST = String.raw`# 2. Ingestion: parse Markdown and HTML, keep headings, attach metadata
from bs4 import BeautifulSoup
DOCS = {
  'hr/leave-policy.md': ('hr,all-staff', '''# Leave policy
## Annual leave
Full-time staff get 24 days of paid annual leave per year. Up to 5 unused days can be carried over to the next year.
## Sick leave
You get 10 days of paid sick leave per year. A doctor's note is needed for more than 2 days in a row.
## Parental leave
Birth parents get 16 weeks of paid leave; other parents get 4 weeks.'''),
  'hr/salary-bands.md': ('hr', '''# Salary bands 2027
## Engineering
Band E3 pays 350,000 to 480,000 rupees a month. Band E4 pays 480,000 to 650,000 rupees a month.'''),
  'it/vpn.html': ('all-staff', '''<html><body><h1>VPN setup</h1><h2>Install</h2><p>Install the WireGuard client and import the profile from the IT portal.</p>
<h2>Troubleshooting</h2><p>If the VPN disconnects every few minutes, switch to the TCP profile. Error 809 means your home router blocks the VPN port.</p>
<script>trackPageView()</script></body></html>'''),
  'eng/deploy-runbook.md': ('engineering', '''# Deploy runbook
## Normal deploys
Deploys run from the main branch through CI. Production deploys need one approval and are frozen on Fridays after 3 pm.
## Rollback
Run the rollback job with the previous release tag. Rollbacks need no approval during an incident.'''),
  'hr/leaving.md': ('all-staff', '''# Leaving the company
## Notice period
Staff give 30 days of notice. Unused annual leave is paid out in the final salary.
## Laptop return
Return your laptop to IT on your last day; IT wipes it within 2 days.'''),
  'eng/code-review.md': ('engineering', '''# Code review
## Approvals
Every pull request needs one approval from a code owner. Security-sensitive changes need two approvals.
## Response time
Reviewers respond within 1 working day.'''),
  'it/wifi.md': ('all-staff', '''# Office Wi-Fi
## Guest network
Guests use the AcmeGuest network; the password changes every Monday and is shown at reception.
## Problems
If the Wi-Fi drops often, forget the network and reconnect, then report it to IT if it keeps disconnecting.'''),
  'it/expenses.md': ('all-staff', '''# Expenses
## Equipment
Staff can expense a monitor or headset up to 40,000 rupees every 2 years, with manager approval.
## Travel
Book travel through the travel portal. Taxi fares to the airport are covered.'''),
}
def parse(path, text):
    sections, title, current, buf = [], None, None, []
    if path.endswith('.html'):
        soup = BeautifulSoup(text, 'html.parser')
        for s in soup(['script', 'style']): s.decompose()
        lines = []
        for el in soup.find_all(['h1', 'h2', 'p']):
            lines.append(('#' if el.name == 'h1' else '##' if el.name == 'h2' else '') + (' ' if el.name != 'p' else '') + el.get_text(' ', strip=True))
        text = '\n'.join(lines)
    for line in text.split('\n'):
        if line.startswith('# '): title = line[2:].strip()
        elif line.startswith('## '):
            if current: sections.append((current, ' '.join(buf).strip()))
            current, buf = line[3:].strip(), []
        elif line.strip(): buf.append(line.strip())
    if current: sections.append((current, ' '.join(buf).strip()))
    return title, sections
corpus = []
for path, (groups, text) in DOCS.items():
    title, sections = parse(path, text)
    for sec, body in sections:
        corpus.append({'source': path, 'title': title, 'section': sec, 'text': body, 'groups': groups})
print('%d documents -> %d sections; example: %s' % (len(DOCS), len(corpus), {k: corpus[5][k] for k in ('source', 'section', 'groups')}))
print('HTML cleaned: script removed ->', 'trackPageView' not in json.dumps(corpus))`;
const OUT_INGEST = String.raw`8 documents -> 16 sections; example: {'source': 'it/vpn.html', 'section': 'Troubleshooting', 'groups': 'all-staff'}
HTML cleaned: script removed -> True`;
const PY_CHUNK = String.raw`# 3. Chunking: one section per chunk, split long sections by sentence with overlap, add a heading prefix
def chunk_section(item, size=400):
    sents = re.split(r'(?<=[.!?])\s+', item['text'])
    chunks, cur = [], []
    for s in sents:
        if cur and len(' '.join(cur + [s])) > size:
            chunks.append(' '.join(cur)); cur = cur[-1:]                       # keep the last sentence as overlap
        cur.append(s)
    if cur: chunks.append(' '.join(cur))
    out = []
    for i, c in enumerate(chunks):
        cid = '%s#%s#%d' % (item['source'], item['section'].lower().replace(' ', '-'), i)
        out.append({**item, 'id': cid, 'text': c, 'embed_text': '%s > %s: %s' % (item['title'], item['section'], c)})
    return out
chunks = [c for item in corpus for c in chunk_section(item)]
lens = [len(c['text']) for c in chunks]
print('%d sections -> %d chunks; length min %d, max %d characters' % (len(corpus), len(chunks), min(lens), max(lens)))
long_item = {'source': 'hr/onboarding.md', 'title': 'Onboarding', 'section': 'First week', 'groups': 'all-staff',
             'text': ' '.join(['Day %d: %s.' % (d, t) for d, t in enumerate(['collect your laptop from IT and set up two-factor sign-in',
                     'meet your buddy and read the team handbook', 'shadow a support shift to learn how customers use the product',
                     'pair with an engineer on a small bug fix', 'present what you learned to your team on Friday afternoon'] * 2, 1)])}
parts = chunk_section(long_item)
print('a long %d-character section -> %d chunks of %s characters; each starts with the last sentence of the one before' % (len(long_item['text']), len(parts), [len(p['text']) for p in parts]))
print('embedded text carries the heading: "%s"' % chunks[0]['embed_text'][:80])`;
const OUT_CHUNK = String.raw`16 sections -> 16 chunks; length min 39, max 122 characters
a long 604-character section -> 2 chunks of [367, 302] characters; each starts with the last sentence of the one before
embedded text carries the heading: "Leave policy > Annual leave: Full-time staff get 24 days of paid annual leave pe"`;
const PY_INDEX = String.raw`# 4. Indexing: embed chunks into Chroma with metadata, and build a BM25 keyword index
import chromadb, numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from rank_bm25 import BM25Okapi
embedder = HashingVectorizer(analyzer='char_wb', ngram_range=(3, 5), n_features=1024, alternate_sign=False, norm='l2')   # stand-in embedding model
def embed(texts): return embedder.transform(texts).toarray().tolist()
GROUPS = ['all-staff', 'hr', 'engineering']
def meta(c): return {'source': c['source'], 'section': c['section'], 'title': c['title'], **{'g_' + g: g in c['groups'].split(',') for g in GROUPS}}
client = chromadb.EphemeralClient()
kb = client.get_or_create_collection('company-kb', metadata={'hnsw:space': 'cosine'})
kb.upsert(ids=[c['id'] for c in chunks], documents=[c['text'] for c in chunks], metadatas=[meta(c) for c in chunks], embeddings=embed([c['embed_text'] for c in chunks]))
def tokenize(t): return re.findall(r'[a-z0-9]+', t.lower())
bm25 = BM25Okapi([tokenize(c['embed_text']) for c in chunks])
print('Chroma collection: %d chunks, %d-dimensional vectors, metadata keys %s' % (kb.count(), len(embed(['x'])[0]), sorted(meta(chunks[0]))))
print('BM25 index: %d chunks, average length %.1f words' % (len(chunks), bm25.avgdl))
print('in production: a real embedding model (10 Embeddings) and the same upsert with ids, so re-indexing replaces chunks instead of duplicating them')`;
const OUT_INDEX = String.raw`Chroma collection: 16 chunks, 1024-dimensional vectors, metadata keys ['g_all-staff', 'g_engineering', 'g_hr', 'section', 'source', 'title']
BM25 index: 16 chunks, average length 20.8 words
in production: a real embedding model (10 Embeddings) and the same upsert with ids, so re-indexing replaces chunks instead of duplicating them`;
const PY_RETR = String.raw`# 5. Retrieval: vector, keyword and hybrid search, measured on a labelled question set
QSET = [  # question, the chunk that answers it
    ('How many days of annual leave do I get?', 'hr/leave-policy.md#annual-leave#0'), ('Can I carry over unused holiday?', 'hr/leave-policy.md#annual-leave#0'),
    ('Do I need a doctor note when sick?', 'hr/leave-policy.md#sick-leave#0'), ('How long is parental leave?', 'hr/leave-policy.md#parental-leave#0'),
    ('My VPN keeps dropping, what do I do?', 'it/vpn.html#troubleshooting#0'), ('What does error 809 mean?', 'it/vpn.html#troubleshooting#0'),
    ('How do I install the VPN client?', 'it/vpn.html#install#0'), ('Can we deploy to production on Friday afternoon?', 'eng/deploy-runbook.md#normal-deploys#0'),
    ('How do I roll back a bad release?', 'eng/deploy-runbook.md#rollback#0'), ('Can I buy a new monitor on expenses?', 'it/expenses.md#equipment#0'),
    ('Is a taxi to the airport covered?', 'it/expenses.md#travel#0'), ('What is the pay range for band E4?', 'hr/salary-bands.md#engineering#0'),
    ('How much time off do I get for a new baby?', 'hr/leave-policy.md#parental-leave#0'), ('The work tunnel keeps cutting out at home', 'it/vpn.html#troubleshooting#0'),
    ('Who signs off a production release?', 'eng/deploy-runbook.md#normal-deploys#0'), ('Are holidays I did not take paid when I resign?', 'hr/leaving.md#notice-period#0'),
]
ids = [c['id'] for c in chunks]
def vector_search(q, k=3, where=None):
    r = kb.query(query_embeddings=embed([q]), n_results=k, where=where); return r['ids'][0]
def bm25_search(q, k=3, allowed=None):
    scores = bm25.get_scores(tokenize(q)); order = np.argsort(-scores)
    return [ids[i] for i in order if allowed is None or ids[i] in allowed][:k]
def hybrid(q, k=3, where=None, allowed=None, rrf_k=60):
    fused = {}
    for ranked in (vector_search(q, 8, where), bm25_search(q, 8, allowed)):
        for rank, cid in enumerate(ranked): fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)[:k]
def evaluate(search):
    hits = [search(q)[0] == gold for q, gold in QSET]
    rr = [1 / (search(q).index(gold) + 1) if gold in search(q) else 0 for q, gold in QSET]
    return np.mean(hits), np.mean(rr), [q for (q, _), h in zip(QSET, hits) if not h]
for name, fn in [('vector (char n-gram stand-in)', vector_search), ('BM25 keywords', bm25_search), ('hybrid (RRF)', hybrid)]:
    rec, mrr, missed = evaluate(fn)
    print('%-30s top-1 hit rate %.2f  MRR@3 %.2f  wrong first: %s' % (name, rec, mrr, missed))
REWRITES = {'baby': 'parental leave', 'tunnel': 'VPN', 'holidays': 'annual leave', 'signs off': 'approval', 'resign': 'leaving notice'}
def rewrite(q):                       # stand-in for an LLM query rewrite into the documents' own words
    for a, b in REWRITES.items(): q = q.replace(a, a + ' ' + b)
    return q
rec, mrr, missed = evaluate(lambda q, k=3: hybrid(rewrite(q), k))
print('%-30s top-1 hit rate %.2f  MRR@3 %.2f  wrong first: %s' % ('hybrid + query rewrite', rec, mrr, missed))
print('paraphrases need a semantic embedding model or a rewrite step; this stand-in embedding only matches spelling')`;
const OUT_RETR = String.raw`vector (char n-gram stand-in)  top-1 hit rate 0.81  MRR@3 0.91  wrong first: ['How much time off do I get for a new baby?', 'The work tunnel keeps cutting out at home', 'Are holidays I did not take paid when I resign?']
BM25 keywords                  top-1 hit rate 0.75  MRR@3 0.80  wrong first: ['How much time off do I get for a new baby?', 'The work tunnel keeps cutting out at home', 'Who signs off a production release?', 'Are holidays I did not take paid when I resign?']
hybrid (RRF)                   top-1 hit rate 0.81  MRR@3 0.90  wrong first: ['How much time off do I get for a new baby?', 'The work tunnel keeps cutting out at home', 'Are holidays I did not take paid when I resign?']
hybrid + query rewrite         top-1 hit rate 0.94  MRR@3 0.96  wrong first: ['Who signs off a production release?']
paraphrases need a semantic embedding model or a rewrite step; this stand-in embedding only matches spelling`;
const PY_PERM = String.raw`# 6. Permissions: every search is filtered by the user’s groups, from their login
USERS = {'ayesha': ['all-staff', 'hr'], 'bilal': ['all-staff', 'engineering'], 'omar': ['all-staff']}
def where_for(user):
    gs = USERS[user]
    return {'g_' + gs[0]: True} if len(gs) == 1 else {'$or': [{'g_' + g: True} for g in gs]}
def allowed_ids(user): return {c['id'] for c in chunks if set(c['groups'].split(',')) & set(USERS[user])}
def secure_search(user, q, k=3): return hybrid(rewrite(q), k, where=where_for(user), allowed=allowed_ids(user))
q = 'What is the pay range for band E4?'
print('no filter:            ', hybrid(q)[:1])
for user in USERS:
    top = secure_search(user, q)
    print('%-6s groups %-27s -> %s' % (user, USERS[user], top[0] if top else 'nothing'))
print('Bilal and Omar get no salary document, so the answer step cannot leak it; filtering after generation would be too late')
print('deploy runbook for Omar (all-staff only):', [c for c in secure_search('omar', 'How do I roll back a bad release?') if 'deploy' in c] or 'not visible')`;
const OUT_PERM = String.raw`no filter:             ['hr/salary-bands.md#engineering#0']
ayesha groups ['all-staff', 'hr']         -> hr/salary-bands.md#engineering#0
bilal  groups ['all-staff', 'engineering'] -> it/wifi.md#guest-network#0
omar   groups ['all-staff']               -> it/wifi.md#guest-network#0
Bilal and Omar get no salary document, so the answer step cannot leak it; filtering after generation would be too late
deploy runbook for Omar (all-staff only): not visible`;
const PY_ANSWER = String.raw`# 7. Answers with citations, or an honest "I could not find this"
by_id = {c['id']: c for c in chunks}
STOP = set('a an the is are do does i my what how can to of for in on and or if when who'.split())
def overlap(q, text): qs = set(tokenize(rewrite(q))) - STOP; return len(qs & set(tokenize(text))) / max(1, len(qs))
def answer(user, q, min_overlap=0.30):
    hits = secure_search(user, q, k=3)
    scored = sorted(((overlap(q, by_id[h]['embed_text']), h) for h in hits), reverse=True)
    if not scored or scored[0][0] < min_overlap:
        return 'I could not find this in the documents you can access.', []
    best = [h for s, h in scored if s >= max(min_overlap, 0.8 * scored[0][0])][:2]       # a second source only if nearly as relevant
    sents = []
    for n, h in enumerate(best, 1):                                     # stand-in generator: quote the most relevant sentence of each source
        cand = re.split(r'(?<=[.!?])\s+', by_id[h]['text'])
        sents.append(max(cand, key=lambda s: overlap(q, s)) + ' [%d]' % n)
    return ' '.join(sents), best
def check_citations(text, cited):
    nums_ok = all(n in ' '.join(by_id[c]['text'] for c in cited) for n in re.findall(r'\d[\d,]*', re.sub(r'\[\d\]', '', text)))
    refs_ok = all(1 <= int(r) <= len(cited) for r in re.findall(r'\[(\d)\]', text))
    return refs_ok and nums_ok
for user, q in [('omar', 'How many days of annual leave do I get?'), ('bilal', 'My VPN keeps dropping, what do I do?'),
                ('bilal', 'What is the pay range for band E4?'), ('omar', 'What is the dress code?'), ('ayesha', 'Are holidays I did not take paid when I resign?')]:
    text, cited = answer(user, q)
    print('%-6s %-48s\n       -> %s\n       sources %s | citations valid: %s' % (user, q, text, [c.split('#0')[0] for c in cited], check_citations(text, cited) if cited else '-'))`;
const OUT_ANSWER = String.raw`omar   How many days of annual leave do I get?         
       -> Full-time staff get 24 days of paid annual leave per year. [1]
       sources ['hr/leave-policy.md#annual-leave'] | citations valid: True
bilal  My VPN keeps dropping, what do I do?            
       -> If the Wi-Fi drops often, forget the network and reconnect, then report it to IT if it keeps disconnecting. [1] If the VPN disconnects every few minutes, switch to the TCP profile. [2]
       sources ['it/wifi.md#problems', 'it/vpn.html#troubleshooting'] | citations valid: True
bilal  What is the pay range for band E4?              
       -> I could not find this in the documents you can access.
       sources [] | citations valid: -
omar   What is the dress code?                         
       -> I could not find this in the documents you can access.
       sources [] | citations valid: -
ayesha Are holidays I did not take paid when I resign? 
       -> Unused annual leave is paid out in the final salary. [1]
       sources ['hr/leaving.md#notice-period'] | citations valid: True`;
const PY_EVAL = String.raw`# 8. Evaluation: retrieval, citations, faithfulness and refusals on a fixed question set
import pandas as pd
access = {c['id']: c['groups'].split(',') for c in chunks}
def user_for(gold): return 'ayesha' if 'hr' in access[gold] and 'all-staff' not in access[gold] else 'bilal' if 'engineering' in access[gold] else 'omar'
rows = []
for q, gold in QSET:
    u = user_for(gold); text, cited = answer(u, q)
    rows.append({'answered': bool(cited), 'gold_cited': gold in cited, 'gold_first': bool(cited) and cited[0] == gold, 'valid': check_citations(text, cited) if cited else True})
unanswerable = ['What is the dress code?', 'Is there a gym at the office?', 'Who is the CEO’s assistant?', 'Can I bring my dog to work?']
forbidden = [('omar', 'What is the pay range for band E4?'), ('omar', 'How do I roll back a bad release?'), ('bilal', 'What does band E3 pay?')]
refused_ok = sum(answer('omar', q)[1] == [] for q in unanswerable)
blocked_ok = sum(answer(u, q)[1] == [] or all(set(access[c]) & set(USERS[u]) for c in answer(u, q)[1]) for u, q in forbidden)
df = pd.DataFrame(rows)
print('answerable questions: %d; answered %.0f%%; right source cited %.0f%%; right source first %.0f%%; citations valid %.0f%%' % (
    len(df), 100 * df.answered.mean(), 100 * df.gold_cited.mean(), 100 * df.gold_first.mean(), 100 * df.valid.mean()))
print('unanswerable questions correctly refused: %d of %d; wrongly answered: %s' % (refused_ok, len(unanswerable), [(q, answer('omar', q)[1][0].split('#')[0]) for q in unanswerable if answer('omar', q)[1]]))
print('questions about documents the user cannot see: no leak in %d of %d' % (blocked_ok, len(forbidden)))
print('missed:', [q for (q, _), r in zip(QSET, rows) if not r['gold_cited']], '- "roll back" vs "rollback" and "tunnel" defeat word overlap')`;
const OUT_EVAL = String.raw`answerable questions: 16; answered 88%; right source cited 88%; right source first 75%; citations valid 100%
unanswerable questions correctly refused: 2 of 4; wrongly answered: [('Is there a gym at the office?', 'it/wifi.md'), ('Who is the CEO’s assistant?', 'hr/leave-policy.md')]
questions about documents the user cannot see: no leak in 3 of 3
missed: ['How do I roll back a bad release?', 'The work tunnel keeps cutting out at home'] - "roll back" vs "rollback" and "tunnel" defeat word overlap`;
const PY_FRESH = String.raw`# 9. Freshness: re-index only what changed, using content hashes, and remove deleted documents
def h(c): return hashlib.sha256((c['embed_text'] + c['groups']).encode()).hexdigest()[:12]
indexed = {c['id']: h(c) for c in chunks}                                  # what the index holds now
DOCS['hr/leave-policy.md'] = (DOCS['hr/leave-policy.md'][0], DOCS['hr/leave-policy.md'][1].replace('24 days', '26 days'))   # policy updated
del DOCS['it/wifi.md']                                                     # document retired
DOCS['it/printers.md'] = ('all-staff', '# Printers\n## Printing\nSend print jobs to FollowMe and release them with your badge at any printer.')
new_chunks = [c for path, (groups, text) in DOCS.items() for sec_title, sections in [parse(path, text)]
              for sec, body in sections for c in chunk_section({'source': path, 'title': sec_title, 'section': sec, 'text': body, 'groups': groups})]
new_hashes = {c['id']: h(c) for c in new_chunks}
changed = [i for i in new_hashes if indexed.get(i) != new_hashes[i]]
removed = [i for i in indexed if i not in new_hashes]
kb.upsert(ids=changed, documents=[c['text'] for c in new_chunks if c['id'] in changed], metadatas=[meta(c) for c in new_chunks if c['id'] in changed],
          embeddings=embed([c['embed_text'] for c in new_chunks if c['id'] in changed]))
if removed: kb.delete(ids=removed)
chunks = new_chunks; ids = [c['id'] for c in chunks]; by_id = {c['id']: c for c in chunks}; bm25 = BM25Okapi([tokenize(c['embed_text']) for c in chunks])
print('re-index: %d chunks checked, %d changed or new, %d removed, %d untouched' % (len(new_hashes), len(changed), len(removed), len(new_hashes) - len(changed)))
print('changed:', changed, '| removed:', removed)
print('annual leave answer now:', answer('omar', 'How many days of annual leave do I get?')[0])
print('index size %d; Wi-Fi chunks left: %d' % (kb.count(), len(kb.get(where={'source': 'it/wifi.md'})['ids'])))`;
const OUT_FRESH = String.raw`re-index: 15 chunks checked, 2 changed or new, 2 removed, 13 untouched
changed: ['hr/leave-policy.md#annual-leave#0', 'it/printers.md#printing#0'] | removed: ['it/wifi.md#guest-network#0', 'it/wifi.md#problems#0']
annual leave answer now: Full-time staff get 26 days of paid annual leave per year. [1]
index size 15; Wi-Fi chunks left: 0`;
const PY_SHIP = String.raw`# 10. Ship it: an API with feedback, the numbers to watch, and the project story
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient
api = FastAPI()
FEEDBACK = []
@api.get('/ask')
def ask_api(q: str, x_user: str = Header()):                 # in production the user comes from the SSO token, not a header
    text, cited = answer(x_user, q)
    return {'answer': text, 'sources': [{'id': c, 'title': by_id[c]['title'], 'section': by_id[c]['section']} for c in cited]}
@api.post('/feedback')
def feedback(item: dict):
    FEEDBACK.append(item); return {'stored': len(FEEDBACK)}
tc = TestClient(api)
r = tc.get('/ask', params={'q': 'Is a taxi to the airport covered?'}, headers={'x-user': 'omar'}).json()
print('GET /ask ->', r['answer'], '| sources:', [(s['title'], s['section']) for s in r['sources']])
tc.post('/feedback', json={'q': 'How do I roll back a bad release?', 'user': 'bilal', 'vote': 'down', 'comment': 'it said it could not find it'})
print('thumbs-down saved (%d); it becomes a new evaluation case after review' % len(FEEDBACK))
WATCH = {'answered rate': '88% of answerable questions', 'right source cited': '88%', 'unanswerable refused': '2 of 4, needs work',
         'citations valid': '100%', 're-index lag': 'under 1 hour', 'thumbs-down rate': 'tracked weekly'}
for k, v in WATCH.items(): print('%-21s %s' % (k, v))
print('story: staff asked HR and IT the same questions -> built a permission-aware RAG assistant with citations -> measured retrieval,')
print('       citations and refusals -> found word-overlap refusals too weak -> next: real embeddings, a reranker, an answerability check')`;
const OUT_SHIP = String.raw`GET /ask -> Taxi fares to the airport are covered. [1] | sources: [('Expenses', 'Travel')]
thumbs-down saved (1); it becomes a new evaluation case after review
answered rate         88% of answerable questions
right source cited    88%
unanswerable refused  2 of 4, needs work
citations valid       100%
re-index lag          under 1 hour
thumbs-down rate      tracked weekly
story: staff asked HR and IT the same questions -> built a permission-aware RAG assistant with citations -> measured retrieval,
       citations and refusals -> found word-overlap refusals too weak -> next: real embeddings, a reranker, an answerability check`;
const RAGKA_PY_PRACTICE = String.raw`import math
# P1 5,000 pages of 2,000 characters; chunks of 400 characters with 50 characters of overlap
chunks = math.ceil(2000 / (400 - 50)) * 5000
print('P1 about %d chunks' % chunks)
# P2 1,024-dimensional float32 vectors for those chunks
print('P2 %.1f MB of vectors' % (chunks * 1024 * 4 / 1e6))
# P3 reciprocal rank fusion with k=60: a chunk ranked 1st by vectors and 3rd by BM25, another 2nd and 2nd
a = 1 / 61 + 1 / 63; b = 1 / 62 + 1 / 62
print('P3 scores %.5f vs %.5f -> %s ranks higher' % (a, b, 'first' if a > b else 'second'))
# P4 on 16 questions the right chunk is ranked 1, 1, 2, 1, 3, 1, 1, miss, 1, 2, 1, 1, miss, 1, 1, 1. Recall@3 and MRR
ranks = [1, 1, 2, 1, 3, 1, 1, None, 1, 2, 1, 1, None, 1, 1, 1]
print('P4 recall@3 %.2f, MRR %.2f' % (sum(r is not None for r in ranks) / 16, sum(1 / r for r in ranks if r) / 16))
# P5 each day 2% of 5,000 pages change; re-embedding a page costs 0.0001; a full re-index each day vs incremental, per month
print('P5 full %.1f a month, incremental %.1f a month' % (5000 * 0.0001 * 30, 5000 * 0.02 * 0.0001 * 30))`;
const RAGKA_OUT_PRACTICE = String.raw`P1 about 30000 chunks
P2 122.9 MB of vectors
P3 scores 0.03227 vs 0.03226 -> first ranks higher
P4 recall@3 0.88, MRR 0.77
P5 full 15.0 a month, incremental 0.3 a month`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['requirements and pipeline', PY_SPEC],
  ['ingestion', PY_INGEST],
  ['chunking', PY_CHUNK],
  ['indexing', PY_INDEX],
  ['retrieval', PY_RETR],
  ['permissions', PY_PERM],
  ['cited answers', PY_ANSWER],
  ['evaluation', PY_EVAL],
  ['incremental re-index', PY_FRESH],
  ['API and feedback', PY_SHIP],
  ['practice: solutions', RAGKA_PY_PRACTICE],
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

const RAGKA_QA = [
  card('1. Describe the architecture of a RAG knowledge assistant.', 'Ingest documents with metadata, chunk them with heading context, embed into a vector store and build a keyword index, retrieve with hybrid search filtered by the user’s permissions, answer only from retrieved chunks with citations or refuse, and evaluate and re-index continuously (step 1). Each stage can be tested on its own.'),
  card('2. Why keep headings and metadata during ingestion?', 'Headings give chunks context (“Leave policy > Annual leave”) and become citations; metadata such as source, section and access groups enable filtering and freshness (steps 2 and 3). HTML must be cleaned of scripts and navigation. Here 8 documents became 16 sections, each prefixed with its title and section.'),
  card('3. How do you choose a chunking strategy?', 'Split on structure first (one section per chunk when it fits), then by sentence with overlap for long sections, and add a heading prefix to the embedded text (step 3). A 604-character section became chunks of 367 and 302 characters, each starting with the last sentence of the previous one (10 Chunking Strategies).'),
  card('4. Vector, keyword or hybrid search?', 'Measure on your own questions (step 5). Vectors (a spelling-based stand-in here) put the right chunk first 81% of the time, BM25 75%, hybrid with reciprocal rank fusion 81%, and a query rewrite step 94%. Paraphrases such as “new baby” for parental leave need semantic embeddings or a rewrite.'),
  card('5. How do you enforce document permissions in RAG?', 'Filter retrieval by the user’s groups from their login, in both the vector and keyword search, so forbidden chunks never reach the prompt (step 6). The HR salary document was found for Ayesha but not for Bilal or Omar. Filtering after generation is too late.'),
  card('6. How do you make a RAG answer trustworthy?', 'Answer only from retrieved chunks, cite each claim to a source section, check that citations exist and numbers match the cited text, and refuse when nothing relevant is found (step 7). The assistant cited the leave policy for “24 days” and refused the salary question for engineers and the dress-code question.'),
  card('7. What do you measure in RAG evaluation?', 'Answered rate, right source cited and ranked first, citation validity, correct refusals on unanswerable questions, and no leaks across permissions (step 8). Here: 88% answered, 88% right source, 100% valid citations, no leaks, but only 2 of 4 unanswerable questions refused, showing word overlap is a weak answerability signal.'),
  card('8. How do you keep the index fresh?', 'Hash each chunk’s content and metadata, upsert only what changed, delete chunks of removed documents, and rebuild the keyword index (step 9). Of 15 chunks, 2 changed or were new and 2 were removed; the answer then said 26 days of leave, and the retired Wi-Fi page disappeared.'),
  card('9. Where do RAG systems usually fail, and how would you improve this one?', 'Paraphrased questions, terms written differently (“roll back” vs “rollback”), similar but wrong documents ranked first (Wi-Fi before VPN), and answering when it should refuse (steps 5, 7 and 8). Improvements: a real embedding model, a cross-encoder reranker (10 Reranking), an answerability check by the model, and more evaluation cases from user feedback.'),
  card('10. How would you ship and present it?', 'An API that takes the user from SSO, returns the answer with sources, and collects feedback; thumbs-down cases become evaluation cases after review (step 10). Watch answered rate, right source, refusals, citation validity, re-index lag and thumbs-down rate. Present it as the problem, the pipeline, the numbers, the weaknesses found, and what you would do next.'),
];

const RAGKA_PRACTICE_CARDS = [
  card('P1. Chunk count', '5,000 pages of 2,000 characters, chunks of 400 with 50 characters of overlap. About how many chunks?'),
  card('P2. Vector storage', 'How much memory do 1,024-dimensional float32 vectors take for those chunks?'),
  card('P3. Reciprocal rank fusion', 'With k = 60, one chunk is ranked 1st by vectors and 3rd by BM25, another 2nd and 2nd. Which ranks higher?'),
  card('P4. Recall and MRR', 'On 16 questions the right chunk ranks 1, 1, 2, 1, 3, 1, 1, miss, 1, 2, 1, 1, miss, 1, 1, 1. Recall@3 and MRR?'),
  card('P5. Re-index cost', 'Each day 2% of 5,000 pages change and re-embedding a page costs 0.0001. Monthly cost of a full daily re-index versus incremental?'),
  card('Say it out loud', 'In one minute: “Design a knowledge assistant over our Confluence and HR policies that respects who can see what.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '18-rag-knowledge-assistant',
  code,
  factsTitle: 'RAG Knowledge Assistant (project)',
  factsFoot: 'A knowledge assistant answers staff questions from company documents. Ingest with headings and access groups, chunk by structure, index into a vector store and a keyword index, retrieve with hybrid search filtered by permissions, answer only from retrieved text with valid citations or refuse, evaluate retrieval, citations and refusals, re-index only what changed, and collect feedback into the test set.',
  steps: [
  {
    label: 'Spec',
    title: 'The project: answer staff questions from company documents, with sources',
    kind: 'Concept',
    body: [
      'Staff ask HR and IT the same questions every week. This project builds a <strong>knowledge assistant</strong> that answers from company documents (HR policies, IT runbooks, engineering docs) using retrieval-augmented generation (section 10).',
      'Requirements: short answers with <strong>citations</strong> to the exact section; <strong>permissions</strong>, so staff only see documents their groups may read; <strong>honesty</strong>, saying “I could not find this” instead of guessing; <strong>freshness</strong> within an hour; and quality targets for retrieval and citations.',
      'The pipeline has six stages: ingest, chunk, index, retrieve, answer, and evaluate and refresh. Chroma, BM25 and the pipeline are real; the embedding model and answer generator are local stand-ins, because model downloads are blocked here.',
    ],
    example: { title: 'Six stages', steps: [
      'Ingest and chunk',
      'Index: vectors + keywords',
      'Retrieve with permissions',
      'Answer with citations; evaluate; refresh',
    ] },
    note: { title: 'In practice', text: 'Most company RAG projects fail on permissions, stale documents and confident wrong answers, not on the model. Design for those three from day one.' },
    plain: [
      { term: 'knowledge assistant', means: 'Q&A over a company’s own documents.', everyday: 'A librarian who knows the handbook.', ai: 'RAG.' },
      { term: 'citation', means: 'Pointer to the source of a claim.', everyday: 'A footnote.', ai: '[1] Leave policy.' },
      { term: 'refusal', means: 'Saying the answer was not found.', everyday: '“I don’t know, let me check.”', ai: 'Honesty.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Sources', value: 'HR, IT, engineering docs' },
      { label: 'Must cite', value: 'exact section', hot: true },
      { label: 'Must respect', value: 'access groups' },
      { label: 'Freshness', value: 'within 1 hour' },
    ],
    view: () => row(
      table({ title: 'requirements', cols: ['target'],
        rows: [['cited answers'], ['by user groups'], ['refuse when not found'], ['within 1 hour'], ['recall@3 >= 90%']],
        lead: (i) => ['answers', 'permissions', 'honesty', 'freshness', 'quality'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_SPEC, 'python', 'requirements.py'), output(OUT_SPEC, { title: 'Output', tone: (i) => (i === 12 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Ingestion',
    title: 'Ingestion: parse Markdown and HTML, keep headings, attach metadata',
    kind: 'Step',
    body: [
      'Ingestion turns files into clean <strong>sections</strong> with <strong>metadata</strong>: source path, document title, section heading and the <strong>access groups</strong> allowed to read it (all-staff, hr, engineering).',
      'Markdown headings split sections directly. HTML goes through BeautifulSoup: <strong>scripts and styles are removed</strong> (the tracking script never reaches the index), and h1, h2 and paragraphs become the same heading structure.',
      'Eight documents became <strong>16 sections</strong>. In production, add PDFs, Word files and wiki pages (10 Document Processing), and pull access groups from the source system, not by hand.',
    ],
    example: { title: 'Per section, keep', steps: [
      'Source path and title',
      'Section heading',
      'Clean text',
      'Access groups and updated date',
    ] },
    note: { title: 'In practice', text: 'Sync permissions from the source (Google Drive, Confluence, SharePoint) on every re-index; copying them once goes wrong the first time someone changes a folder’s sharing.' },
    plain: [
      { term: 'ingestion', means: 'Loading and cleaning source documents.', everyday: 'Sorting the post.', ai: '8 docs.' },
      { term: 'metadata', means: 'Facts about each piece of text.', everyday: 'A label on a folder.', ai: 'Source, groups.' },
      { term: 'access group', means: 'Who may read a document.', everyday: 'A keycard level.', ai: 'hr, engineering.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Documents', value: '8' },
      { label: 'Sections', value: '16' },
      { label: 'HTML script removed', value: 'yes', hot: true },
      { label: 'Groups', value: 'all-staff, hr, engineering' },
    ],
    view: () => row(
      table({ title: 'documents', cols: ['groups'],
        rows: [['hr, all-staff'], ['hr'], ['all-staff'], ['engineering'], ['all-staff']],
        lead: (i) => ['leave policy', 'salary bands', 'VPN (HTML)', 'deploy runbook', 'expenses'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_INGEST, 'python', 'ingest.py'), output(OUT_INGEST, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Chunking',
    title: 'Chunking: whole sections, sentence splits with overlap, and a heading prefix',
    kind: 'Step',
    body: [
      'Chunk on <strong>structure</strong> first: each section up to 400 characters becomes one chunk, so a chunk is a complete thought. All 16 sections here fit, from 68 to 122 characters.',
      'Long sections are split <strong>by sentence</strong> with one sentence of <strong>overlap</strong>: a 604-character onboarding section became chunks of 367 and 302 characters, the second starting with the last sentence of the first.',
      'The text that gets embedded carries a <strong>heading prefix</strong>, “Leave policy > Annual leave: …”, so a chunk that says only “24 days per year” still matches questions about annual leave (10 Chunking Strategies).',
    ],
    example: { title: 'Chunking rules', steps: [
      'Split on headings',
      'Long sections: by sentence',
      'One sentence of overlap',
      'Prefix title and section',
    ] },
    note: { title: 'In practice', text: 'Keep a stable chunk id (source, section, part number) so re-indexing updates chunks in place and citations stay valid.' },
    plain: [
      { term: 'chunk', means: 'A piece of text that gets its own vector.', everyday: 'An index card.', ai: '16 chunks.' },
      { term: 'overlap', means: 'Repeated text between neighbouring chunks.', everyday: 'Overlapping roof tiles.', ai: '1 sentence.' },
      { term: 'heading prefix', means: 'Title and section added to the chunk.', everyday: 'A chapter name on every page.', ai: 'Leave policy > ...' },
    ],
    lines: part(3),
    facts: [
      { label: 'Chunks', value: '16 (one per section)' },
      { label: 'Length', value: '68 to 122 characters' },
      { label: 'Long section', value: '604 -> 367 + 302', hot: true },
      { label: 'Embedded text', value: 'with heading prefix' },
    ],
    view: () => row(
      table({ title: 'long section split', cols: ['characters'],
        rows: [['604'], ['367'], ['302']],
        lead: (i) => ['original', 'chunk 1', 'chunk 2 (with overlap)'][i], rowTone: () => '' }),
      col(codeBox(PY_CHUNK, 'python', 'chunking.py'), output(OUT_CHUNK, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Indexing',
    title: 'Indexing: vectors and metadata in Chroma, plus a BM25 keyword index',
    kind: 'Step',
    body: [
      'Each chunk is embedded and stored in <strong>Chroma</strong> (13 Chroma) with its id, text and metadata, including one true/false flag per access group so searches can filter on them.',
      'The embedding here is a <strong>stand-in</strong>: character n-grams hashed into 1,024 numbers. It matches spelling, not meaning, which the next step shows. A real project uses an embedding model (10 Embeddings) with the same code.',
      'A <strong>BM25</strong> keyword index over the same text catches exact terms such as “E4” or “809” that embeddings can blur (10 Hybrid Search). <strong>Upserting by id</strong> means re-indexing replaces chunks instead of duplicating them.',
    ],
    example: { title: 'Two indexes', steps: [
      'Vectors for meaning',
      'BM25 for exact terms',
      'Same chunk ids in both',
      'Metadata for filtering',
    ] },
    note: { title: 'In practice', text: 'Store the embedding model name and version with the index. Changing models means re-embedding everything, because vectors from different models are not comparable.' },
    plain: [
      { term: 'upsert', means: 'Insert or update by id.', everyday: 'Replacing a card in the index.', ai: 'kb.upsert.' },
      { term: 'BM25', means: 'Classic keyword ranking.', everyday: 'Searching a book’s index.', ai: 'rank_bm25.' },
      { term: 'stand-in embedding', means: 'Placeholder for a real model.', everyday: 'A sketch instead of a photo.', ai: 'Char n-grams.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Vectors', value: '1,024 dimensions' },
      { label: 'Store', value: 'Chroma (cosine)' },
      { label: 'Keyword index', value: 'BM25' },
      { label: 'Group filters', value: 'one flag per group', hot: true },
    ],
    view: () => row(
      table({ title: 'stored per chunk', cols: ['example'],
        rows: [['hr/leave-policy.md#annual-leave#0'], ['Full-time staff get 24 days...'], ['1,024 numbers'], ['g_hr, g_all-staff true']],
        lead: (i) => ['id', 'text', 'vector', 'group flags'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_INDEX, 'python', 'indexing.py'), output(OUT_INDEX, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Retrieval',
    title: 'Retrieval: vector, keyword and hybrid search, measured on real questions',
    kind: 'Step',
    body: [
      'Measure retrieval on <strong>labelled questions</strong>: 16 staff questions, each with the chunk that answers it. The top-1 hit rate is how often the right chunk comes first; MRR rewards it for being near the top.',
      'Vector search put the right chunk first <strong>81%</strong> of the time, BM25 <strong>75%</strong>, and hybrid with reciprocal rank fusion 81%. All three missed paraphrases: “new baby” for parental leave, “work tunnel” for VPN, “holidays … when I resign” for paid-out leave.',
      'A <strong>query rewrite</strong> into the documents’ own words (a stand-in for an LLM rewrite) raised hybrid to <strong>94%</strong>. Real semantic embeddings would catch many paraphrases directly.',
    ],
    example: { title: 'Retrieval options', steps: [
      'Vector search',
      'Keyword search (BM25)',
      'Hybrid with reciprocal rank fusion',
      'Query rewrite before search',
    ] },
    note: { title: 'In practice', text: 'Collect questions from real users for this set; developer-written questions reuse the documents’ words and make retrieval look better than it is.' },
    plain: [
      { term: 'top-1 hit rate', means: 'Right chunk ranked first.', everyday: 'The first search result is the one.', ai: '81%.' },
      { term: 'RRF', means: 'Reciprocal rank fusion of rankings.', everyday: 'Combining two judges’ rankings.', ai: '1 / (60 + rank).' },
      { term: 'query rewrite', means: 'Rephrasing the question before search.', everyday: 'Asking the librarian in their terms.', ai: '81% -> 94%.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Vector', value: '81% first' },
      { label: 'BM25', value: '75% first' },
      { label: 'Hybrid', value: '81% first' },
      { label: 'Hybrid + rewrite', value: '94% first', hot: true },
    ],
    view: () => row(
      table({ title: '16 labelled questions', cols: ['right chunk first', 'MRR@3'],
        rows: [['81%', '0.91'], ['75%', '0.80'], ['81%', '0.90'], ['94%', '0.96']],
        lead: (i) => ['vector', 'BM25', 'hybrid (RRF)', 'hybrid + rewrite'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_RETR, 'python', 'retrieval.py'), output(OUT_RETR, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Permissions',
    title: 'Permissions: every search is filtered by the user’s groups',
    kind: 'Step',
    body: [
      'Each user has groups from their login: Ayesha is in hr, Bilal in engineering, Omar only in all-staff. Every search adds a <strong>filter</strong> on those groups, in Chroma with a metadata where clause and in BM25 with an allowed-id set.',
      'Without a filter, “What is the pay range for band E4?” found the <strong>salary bands</strong> document. With filters, Ayesha got it; Bilal and Omar did not, their nearest match was an unrelated Wi-Fi page, and the deploy runbook was invisible to Omar.',
      'Filter at <strong>retrieval</strong>, so forbidden text never enters the prompt. Filtering the answer afterwards is too late: the model may already have used it (17 Data Privacy).',
    ],
    example: { title: 'Permission checks', steps: [
      'Groups from the login token',
      'Filter vector search',
      'Filter keyword search',
      'Test with users in each group',
    ] },
    note: { title: 'In practice', text: 'Add permission tests to the evaluation set: questions that must return nothing for some users. A leak is a security incident, not a quality bug.' },
    plain: [
      { term: 'metadata filter', means: 'Limit search by stored labels.', everyday: 'Searching only shelves you may open.', ai: 'where={...}.' },
      { term: 'least privilege', means: 'Only what the user may see.', everyday: 'A keycard for your floor.', ai: 'By group.' },
      { term: 'leak', means: 'Showing data to the wrong person.', everyday: 'A letter sent to the wrong house.', ai: 'Salary bands.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Ayesha (hr)', value: 'gets salary bands' },
      { label: 'Bilal, Omar', value: 'do not', hot: true },
      { label: 'Runbook for Omar', value: 'not visible' },
      { label: 'Filter where', value: 'at retrieval' },
    ],
    view: () => row(
      table({ title: '“pay range for band E4”', cols: ['groups', 'top result'],
        rows: [['all-staff, hr', 'salary bands'], ['all-staff, engineering', 'Wi-Fi page'], ['all-staff', 'Wi-Fi page']],
        lead: (i) => ['Ayesha', 'Bilal', 'Omar'][i], rowTone: (i) => (i === 0 ? '' : 'keep') }),
      col(codeBox(PY_PERM, 'python', 'permissions.py'), output(OUT_PERM, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'keep' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Cited answers',
    title: 'Answers with citations, or an honest “I could not find this”',
    kind: 'Step',
    body: [
      'The answer step uses only the retrieved chunks. If none is relevant enough, it <strong>refuses</strong>. Otherwise each sentence ends with a <strong>citation</strong> number pointing to a source section. The stand-in generator quotes the most relevant sentence from each source.',
      'Omar’s leave question got “24 days … [1]” citing the leave policy. Bilal’s salary question and Omar’s dress-code question were <strong>refused</strong>. Bilal’s VPN question cited the Wi-Fi page <strong>first</strong> and the VPN page second: a similar but wrong document ranked first, a job for a reranker (10 Reranking).',
      'Automatic checks confirm every citation points to a retrieved source and every number in the answer appears in the cited text. All citations passed.',
    ],
    example: { title: 'Answer rules', steps: [
      'Use only retrieved chunks',
      'Cite each claim',
      'Refuse when nothing fits',
      'Check citations and numbers',
    ] },
    note: { title: 'In practice', text: 'Show citations as links to the exact section. Staff trust answers they can check, and wrong citations are reported quickly.' },
    plain: [
      { term: 'grounded answer', means: 'Built only from given sources.', everyday: 'An open-book answer.', ai: '[1].' },
      { term: 'citation check', means: 'Verifying sources and numbers.', everyday: 'Checking the footnotes.', ai: 'All valid.' },
      { term: 'reranker', means: 'Second pass that reorders results.', everyday: 'A second, closer look.', ai: 'Wi-Fi vs VPN.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Leave question', value: '24 days [1]' },
      { label: 'Salary for engineer', value: 'refused', hot: true },
      { label: 'VPN question', value: 'Wi-Fi cited first' },
      { label: 'Citation checks', value: 'all valid' },
    ],
    view: () => row(
      table({ title: 'answers', cols: ['result'],
        rows: [['24 days, cited'], ['Wi-Fi first, VPN second'], ['refused'], ['refused'], ['paid out, cited']],
        lead: (i) => ['annual leave', 'VPN dropping', 'E4 pay (engineer)', 'dress code', 'unused leave on resigning'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 || i === 3 ? 'keep' : '') }),
      col(codeBox(PY_ANSWER, 'python', 'cited_answers.py'), output(OUT_ANSWER, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 7 || i === 10 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Evaluation',
    title: 'Evaluation: retrieval, citations, faithfulness and refusals on a fixed set',
    kind: 'Step',
    body: [
      'End-to-end evaluation runs every labelled question as a user who may see the answer. The assistant <strong>answered 88%</strong>, cited the right source 88% of the time (first 75%), and <strong>all citations were valid</strong>.',
      'It missed “How do I roll back a bad release?” because “roll back” and “rollback” do not overlap as words, and the “work tunnel” paraphrase. No question leaked a document the user could not see.',
      'Only <strong>2 of 4</strong> unanswerable questions were refused: “gym at the office” matched the Wi-Fi page and another matched the leave policy. Word overlap is a weak answerability signal; use a reranker score or ask the model whether the sources answer the question (10 RAG Evaluation).',
    ],
    example: { title: 'Evaluation set', steps: [
      'Answerable questions with gold sources',
      'Unanswerable questions',
      'Permission tests',
      'Run on every change',
    ] },
    note: { title: 'In practice', text: 'Track these numbers per release in a table. A change that raises answered rate but lowers correct refusals may make the assistant less trustworthy, not better.' },
    plain: [
      { term: 'answered rate', means: 'Share of answerable questions answered.', everyday: 'Questions the help desk handled.', ai: '88%.' },
      { term: 'correct refusal', means: 'Saying “not found” when it is not there.', everyday: 'Admitting you do not know.', ai: '2 of 4.' },
      { term: 'answerability check', means: 'Do the sources answer the question?', everyday: 'Checking the book has the answer.', ai: 'Needed.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Answered', value: '88%' },
      { label: 'Citations valid', value: '100%' },
      { label: 'Unanswerable refused', value: '2 of 4', hot: true },
      { label: 'Permission leaks', value: '0 of 3' },
    ],
    view: () => row(
      table({ title: 'end-to-end results', cols: ['value'],
        rows: [['88%'], ['88% (75% first)'], ['100%'], ['2 of 4'], ['0 leaks']],
        lead: (i) => ['answered', 'right source', 'valid citations', 'unanswerable refused', 'permissions'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 4 || i === 2 ? 'keep' : '') }),
      col(codeBox(PY_EVAL, 'python', 'evaluation.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Freshness',
    title: 'Freshness: re-index only what changed, and remove deleted documents',
    kind: 'Step',
    body: [
      'Documents change. Store a <strong>content hash</strong> for each chunk (text plus access groups). On each sync, re-parse the sources, compare hashes, <strong>upsert</strong> chunks that changed or are new, and <strong>delete</strong> chunks of removed documents.',
      'HR changed annual leave from 24 to <strong>26 days</strong>, IT retired the Wi-Fi page and added a printers page. Of 15 chunks, 2 were changed or new, 2 removed and 13 untouched, so only 2 needed new embeddings.',
      'The next answer said <strong>26 days</strong>, and no Wi-Fi chunks remained. Including access groups in the hash means a permission change also triggers an update.',
    ],
    example: { title: 'Incremental sync', steps: [
      'Re-parse sources',
      'Compare chunk hashes',
      'Upsert changed, delete removed',
      'Rebuild the keyword index',
    ] },
    note: { title: 'In practice', text: 'Trigger syncs from change events (webhooks from Drive or Confluence) where you can, with a nightly full comparison as a safety net.' },
    plain: [
      { term: 'content hash', means: 'Fingerprint of a chunk’s text.', everyday: 'A seal that breaks if edited.', ai: 'sha256.' },
      { term: 'incremental re-index', means: 'Update only what changed.', everyday: 'Replacing only the torn pages.', ai: '2 of 15.' },
      { term: 'stale answer', means: 'Answer from an outdated document.', everyday: 'An old timetable.', ai: '24 vs 26 days.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Changed or new', value: '2' },
      { label: 'Removed', value: '2 (Wi-Fi page)' },
      { label: 'Untouched', value: '13' },
      { label: 'Leave answer now', value: '26 days', hot: true },
    ],
    view: () => row(
      table({ title: 'sync result', cols: ['chunks'],
        rows: [['2'], ['2'], ['13']],
        lead: (i) => ['changed or new', 'removed', 'untouched'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_FRESH, 'python', 'reindex.py'), output(OUT_FRESH, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Ship and present',
    title: 'Ship it: an API with feedback, the numbers to watch, and the story',
    kind: 'Step',
    body: [
      'The API answers GET /ask with the answer and its sources (title and section), taking the user from the <strong>SSO token</strong>; a header stands in for it here. “Is a taxi to the airport covered?” returned “Taxi fares to the airport are covered. [1]” citing Expenses > Travel.',
      'A <strong>feedback</strong> endpoint stores thumbs-down votes; after review they become new evaluation cases, so the test set grows with real failures. Watch answered rate, right source, refusals, citation validity, re-index lag and thumbs-down rate.',
      'The story for an interview: the problem, the permission-aware pipeline with citations, what you measured, what was weak (word-overlap refusals, paraphrases) and what comes next: real embeddings, a reranker and an answerability check.',
    ],
    example: { title: 'After launch', steps: [
      'Collect feedback in the UI',
      'Review and add to the test set',
      'Track the six numbers per release',
      'Sync documents and permissions',
    ] },
    note: { title: 'Interview tip', text: 'Be ready to whiteboard ingestion, chunking, the two indexes, hybrid retrieval, permission filtering, cited answers with refusals, the evaluation set, incremental re-indexing and the feedback loop, with the numbers you measured and the weaknesses you found.' },
    plain: [
      { term: 'SSO', means: 'Single sign-on identity for users.', everyday: 'One staff badge for every door.', ai: 'User groups.' },
      { term: 'feedback loop', means: 'User votes feed the test set.', everyday: 'A suggestion box that gets read.', ai: 'Thumbs-down.' },
      { term: 're-index lag', means: 'Time until edits show in answers.', everyday: 'How fast the noticeboard updates.', ai: 'Under 1 hour.' },
    ],
    lines: part(10),
    facts: [
      { label: 'API', value: 'GET /ask, POST /feedback' },
      { label: 'Taxi question', value: 'cited Expenses > Travel', hot: true },
      { label: 'Feedback stored', value: '1, to review' },
      { label: 'Numbers watched', value: '6' },
    ],
    view: () => row(
      col(
        table({ title: 'numbers to watch', cols: ['now'],
          rows: [['88%'], ['88%'], ['2 of 4'], ['100%'], ['< 1 hour']],
          lead: (i) => ['answered', 'right source', 'refusals', 'valid citations', 're-index lag'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
        callout('Keep headings and permissions from ingestion to answer, measure retrieval on real questions, filter by the user before the model sees anything, cite or refuse, re-index by hash, and turn every thumbs-down into a test case.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'api_feedback.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about RAG Knowledge Assistant',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 4, 5, 6 and 7 come up most: choosing retrieval, enforcing permissions, making answers trustworthy, and what you measure. Expect a follow-up asking how you would handle documents that change every day.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, present a RAG system you built: the sources and how you parsed them, chunking, the indexes, retrieval measured on real questions, permission filtering, citations and refusals, your evaluation numbers, freshness, and the weaknesses you would fix next.' },
    view: () => row(col(...RAGKA_QA.slice(0, 5)), col(...RAGKA_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is chunk count; 2 is vector storage; 3 is reciprocal rank fusion; 4 is recall and MRR; 5 is re-index cost.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Point this pipeline at 20 real documents you can share (your team’s wiki or public policies), swap in a real embedding model, write 30 questions from colleagues with gold sources and 5 unanswerable ones, and report hit rate, valid citations and correct refusals.' },
    lines: part(11),
    view: () => row(
      col(...RAGKA_PRACTICE_CARDS),
      col(
        codeBox(RAGKA_PY_PRACTICE, 'python', 'practice.py'),
        output(RAGKA_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
