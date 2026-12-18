// 13 · Chroma: an open-source vector database that runs inside Python or as a
// server. Clients (in-memory, persistent, HTTP, Cloud), collections with a
// distance space and HNSW settings, embedding functions, add, upsert, update
// and get, querying by text or vector, metadata and document filters, distance
// spaces, hybrid search with reciprocal rank fusion, chunks for RAG, HNSW
// settings and recall, persistence and per-user data, and client-server mode
// with tenants and databases.
//
// The code runs on real Chroma (chromadb 1.5.9, Python 3.13): PersistentClient
// in steps 1 to 9 and a real "chroma run" server in step 10. Chroma's Search
// API is for Chroma Cloud and raised NotImplementedError locally, so step 6
// fuses the rankings in Python with a small BM25. HashEmbedding stands in for a
// real embedding model (this machine cannot download one). HNSW recall can
// shift a little between runs because the graph is built with several threads.
// Defaults are from Chroma's docs (December 2026). Every output below was
// printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_CLIENT = String.raw`import re, hashlib, logging, shutil
import numpy as np
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
# HashEmbedding stands in for a real embedding model (this machine cannot download one): hashed words, a tiny
# synonym list and letter triples, 256 numbers, unit length. Chroma's own default downloads all-MiniLM-L6-v2.
CONCEPTS = {'quiet': 'silent quiet noise', 'type': 'typing keyboard keys', 'power': 'charge charger battery power',
            'trip': 'trip trips travel traffic', 'call': 'call calls camera video classes', 'work': 'office work'}
SYN = {w: c for c, ws in CONCEPTS.items() for w in ws.split()}
def embed(text, dim=256):
    v = np.zeros(dim)
    def add(token, weight): v[int(hashlib.md5(token.encode()).hexdigest(), 16) % dim] += weight
    for w in re.findall(r'[a-z0-9]+', text.lower()):
        if len(w) < 3 or w in {'the', 'and', 'for', 'with', 'you', 'your', 'that'}: continue
        w = w[:-1] if w.endswith('s') and len(w) > 4 else w
        add(w, 1.0)
        if w in SYN: add('concept:' + SYN[w], 1.5)
        for i in range(len(w) - 2): add('tri:' + w[i:i + 3], 0.15)
    return (v / (np.linalg.norm(v) or 1)).tolist()

@register_embedding_function                     # registered, so a reopened collection can rebuild it from config
class HashEmbedding(EmbeddingFunction):
    def __init__(self, dim: int = 256): self.dim = dim
    def __call__(self, input: Documents) -> Embeddings: return [np.array(embed(t, self.dim)) for t in input]
    @staticmethod
    def name() -> str: return 'hash-embedding'
    def get_config(self): return {'dim': self.dim}
    @staticmethod
    def build_from_config(config): return HashEmbedding(config['dim'])

# 1. A client, then a collection: its distance space and HNSW settings, and the function that embeds your text
shutil.rmtree('/tmp/l42/chroma_data', ignore_errors=True)
client = chromadb.PersistentClient(path='/tmp/l42/chroma_data')    # saved to disk; chromadb.Client() keeps it in memory
ef = HashEmbedding()
products = client.create_collection('products', embedding_function=ef,
    configuration={'hnsw': {'space': 'cosine', 'ef_construction': 100, 'max_neighbors': 16, 'ef_search': 100}},
    metadata={'shop': 'ali-electronics'})
print('collection:', products.name, '| metadata:', products.metadata)
print('hnsw:', products.configuration['hnsw'])
print('embeds with:', ef.name(), '| one vector has', len(ef(['hello'])[0]), 'numbers')
try:
    client.create_collection('p')
except Exception as e:
    print('rejected name "p": a name needs 3 to 512 characters' if '3-512' in str(e) else e)`;
const OUT_CLIENT = String.raw`collection: products | metadata: {'shop': 'ali-electronics'}
hnsw: {'space': 'cosine', 'ef_construction': 100, 'ef_search': 100, 'max_neighbors': 16, 'resize_factor': 1.2, 'sync_threshold': 1000}
embeds with: hash-embedding | one vector has 256 numbers
rejected name "p": a name needs 3 to 512 characters`;
const PY_ADD = String.raw`# 2. Add documents: Chroma calls the embedding function for you; ids must be unique strings
ali = [
 ('ali-1', 'Wireless mouse M200. Quiet wireless mouse with silent clicks for office work', {'category': 'accessories', 'price': 2499, 'tags': ['wireless', 'office'], 'in_stock': True}),
 ('ali-2', 'Gaming mouse G7. Fast wired gaming mouse with RGB lights and 7 buttons', {'category': 'accessories', 'price': 5999, 'tags': ['gaming'], 'in_stock': True}),
 ('ali-3', 'Mechanical keyboard KB-1024. Loud clicky mechanical keyboard KB-1024 with blue switches', {'category': 'keyboards', 'price': 8999, 'tags': ['gaming', 'mechanical'], 'in_stock': False}),
 ('ali-4', 'Slim keyboard K30. Silent low profile keyboard for typing at night', {'category': 'keyboards', 'price': 3499, 'tags': ['office', 'wireless'], 'in_stock': True}),
 ('ali-5', 'USB-C charger 65W. Fast charger for laptop and phone with USB-C cable', {'category': 'power', 'price': 4499, 'tags': ['travel'], 'in_stock': True}),
 ('ali-6', 'Power bank 20000mAh. Large battery pack to charge your phone on long trips', {'category': 'power', 'price': 6999, 'tags': ['travel'], 'in_stock': True}),
 ('ali-7', 'Noise cancelling headphones H9. Over ear headphones that block traffic and office noise', {'category': 'audio', 'price': 14999, 'tags': ['wireless', 'travel'], 'in_stock': True}),
 ('ali-8', 'Webcam 1080p C920. Clear HD camera for video calls and online classes', {'category': 'accessories', 'price': 7499, 'tags': ['office'], 'in_stock': False}),
]
products.add(ids=[a[0] for a in ali], documents=[a[1] for a in ali], metadatas=[a[2] for a in ali])
print('count:', products.count())
products.add(ids=['ali-1'], documents=['A different text'], metadatas=[{'price': 1}])   # existing id: silently skipped
print('after add with an old id:', products.get(ids=['ali-1'])['metadatas'][0]['price'])
products.upsert(ids=['ali-1'], documents=[ali[0][1]], metadatas=[dict(ali[0][2], price=2299)])  # insert or replace
products.update(ids=['ali-4'], metadatas=[{'price': 3299}])           # changes only the keys you send
got = products.get(ids=['ali-1', 'ali-4', 'ali-99'], include=['metadatas'])
print('get:', [(i, m['price'], m['category']) for i, m in zip(got['ids'], got['metadatas'])])
for bad in [dict(ids=['x', 'x'], documents=['a', 'b']), dict(ids=['y'], embeddings=[[0.1] * 128]),
            dict(ids=['z'], documents=['c'], metadatas=[{'specs': {'dpi': 800}}])]:
    try:
        products.add(**bad)
    except Exception as e:
        msg = str(e).split(' which')[0]
        print('rejected:', type(e).__name__, '-', msg)`;
const OUT_ADD = String.raw`count: 8
after add with an old id: 2499
get: [('ali-1', 2299, 'accessories'), ('ali-4', 3299, 'keyboards')]
rejected: DuplicateIDError - Expected IDs to be unique, found duplicates of: x in add.
rejected: InvalidArgumentError - Collection expecting embedding with dimension of 256, got 128
rejected: ValueError - Expected metadata value to be a str, int, float, bool, SparseVector, list, or None, got {'dpi': 800}`;
const PY_QUERY = String.raw`# 3. Query by text: Chroma embeds the query with the same function and returns the nearest documents
res = products.query(query_texts=['something quiet for typing at the office'], n_results=3,
                     include=['documents', 'distances'])
for i, d, doc in zip(res['ids'][0], res['distances'][0], res['documents'][0]):
    print(f'{i}  distance {d:.2f}  similarity {1 - d:.2f}  {doc.split(".")[0]}')   # cosine distance = 1 - cosine
batch = products.query(query_texts=['charge my phone', 'video calls'], n_results=1, include=[])
print('2 queries ->', batch['ids'])
print('by your own vector ->', products.query(query_embeddings=[embed('noise travel')], n_results=1, include=[])['ids'][0])
page = products.get(limit=3, offset=3, include=[])          # get() pages through everything, no ranking
print('get limit 3 offset 3 ->', page['ids'])`;
const OUT_QUERY = String.raw`ali-1  distance 0.41  similarity 0.59  Wireless mouse M200
ali-4  distance 0.46  similarity 0.54  Slim keyboard K30
ali-7  distance 0.60  similarity 0.40  Noise cancelling headphones H9
2 queries -> [['ali-6'], ['ali-8']]
by your own vector -> ['ali-7']
get limit 3 offset 3 -> ['ali-4', 'ali-5', 'ali-6']`;
const PY_FILTERS = String.raw`# 4. Filters: where on metadata, where_document on the text; both narrow the candidates before ranking
def ids(r): return r['ids'] if isinstance(r['ids'][0], str) else r['ids'][0]
print('price < 5000 and in stock:', ids(products.get(where={'$and': [{'price': {'$lt': 5000}}, {'in_stock': True}]})))
print('category $in:', ids(products.get(where={'category': {'$in': ['power', 'audio']}})))
print('tags $contains office:', ids(products.get(where={'tags': {'$contains': 'office'}})))
print('$or:', ids(products.get(where={'$or': [{'category': 'audio'}, {'price': {'$gte': 8000}}]})))
print('text $contains KB-1024:', ids(products.get(where_document={'$contains': 'KB-1024'})))
print('text $contains silent:', ids(products.get(where_document={'$contains': 'silent'})),
      '| Silent:', ids(products.get(where_document={'$contains': 'Silent'})))   # case-sensitive
print('text $regex:', ids(products.get(where_document={'$regex': '[0-9]+W'})))
r = products.query(query_texts=['quiet keyboard'], n_results=3, include=['distances'],
                   where={'$and': [{'in_stock': True}, {'category': 'keyboards'}]})
print('query + where:', [(i, round(1 - d, 2)) for i, d in zip(r['ids'][0], r['distances'][0])])`;
const OUT_FILTERS = String.raw`price < 5000 and in stock: ['ali-1', 'ali-4', 'ali-5']
category $in: ['ali-5', 'ali-6', 'ali-7']
tags $contains office: ['ali-1', 'ali-4', 'ali-8']
$or: ['ali-3', 'ali-7']
text $contains KB-1024: ['ali-3']
text $contains silent: ['ali-1'] | Silent: ['ali-4']
text $regex: ['ali-5']
query + where: [('ali-4', 0.8)]`;
const PY_SPACES = String.raw`# 5. Distance spaces: l2 (the default, squared), ip and cosine; Chroma always returns a distance, smaller is closer
vecs = {'short, same direction': [1.0, 1.0], 'long, same direction': [3.0, 3.0], 'short, other way': [1.0, -0.2]}
q = [1.0, 1.0]
for space in ['l2', 'ip', 'cosine']:
    col = client.create_collection(f'space-{space}', embedding_function=None, configuration={'hnsw': {'space': space}})
    col.add(ids=list(vecs), embeddings=list(vecs.values()))
    r = col.query(query_embeddings=[q], n_results=3, include=['distances'])
    print(f'{space:6}', [(i, round(d, 2)) for i, d in zip(r['ids'][0], r['distances'][0])])
    client.delete_collection(f'space-{space}')
print('default space for a new collection:', client.create_collection('space-default', embedding_function=None).configuration['hnsw']['space'])
client.delete_collection('space-default')`;
const OUT_SPACES = String.raw`l2     [('short, same direction', 0.0), ('short, other way', 1.44), ('long, same direction', 8.0)]
ip     [('long, same direction', -5.0), ('short, same direction', -1.0), ('short, other way', 0.2)]
cosine [('long, same direction', 0.0), ('short, same direction', 0.0), ('short, other way', 0.45)]
default space for a new collection: l2`;
const PY_HYBRID = String.raw`# 6. Hybrid search: the Search API (Knn + Rrf) runs on Chroma Cloud; local Chroma raises NotImplementedError,
#    so fuse a vector query and a keyword ranking yourself with reciprocal rank fusion
from collections import Counter
import math
try:
    from chromadb import Search, Knn
    products.search(Search().rank(Knn(query=embed('test'))).limit(1))
except NotImplementedError as e:
    print('Search API here:', e)
def keyword_rank(query, n=3):                       # a small BM25 over the stored documents
    allr = products.get(include=['documents'])
    docs = {i: re.findall(r'[a-z0-9-]+', d.lower()) for i, d in zip(allr['ids'], allr['documents'])}
    avg = sum(map(len, docs.values())) / len(docs); df = Counter(w for t in docs.values() for w in set(t))
    def score(t): return sum(math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5)) * t.count(w) * 2.2
                             / (t.count(w) + 1.2 * (0.25 + 0.75 * len(t) / avg)) for w in query.lower().split() if w in t)
    ranked = sorted(((score(t), i) for i, t in docs.items()), reverse=True)
    return [i for s, i in ranked if s > 0][:n]
def rrf(lists, k=60):
    total = Counter()
    for lst in lists:
        for rank, i in enumerate(lst, start=1): total[i] += 1 / (k + rank)
    return [(i, round(s, 4)) for i, s in total.most_common(3)]
query = 'quiet KB-1024'
dense = products.query(query_texts=[query], n_results=3, include=[])['ids'][0]
words = keyword_rank(query)
print('vector :', dense)
print('keyword:', words)
print('RRF k=60:', rrf([dense, words]))`;
const OUT_HYBRID = String.raw`Search API here: Search is not implemented for Local Chroma
vector : ['ali-1', 'ali-7', 'ali-4']
keyword: ['ali-3', 'ali-1']
RRF k=60: [('ali-1', 0.0325), ('ali-3', 0.0164), ('ali-7', 0.0161)]`;
const PY_RAG = String.raw`# 7. Documents for RAG: split long text into chunks, keep the source in metadata, retrieve, delete by source
policy = ('Returns are accepted within 7 days if the box is unopened. Opened items can be returned only if faulty. '
          'Refunds go back to the original payment method within 5 working days. '
          'Delivery inside Multan takes 1 day. Delivery to other cities takes 3 to 5 days. '
          'Cash on delivery is available for orders under 20000 rupees.')
def chunk(text, size=2):                               # 2 sentences a chunk; real apps chunk by tokens with overlap
    s = [x.strip() + '.' for x in text.split('.') if x.strip()]
    return [' '.join(s[i:i + size]) for i in range(0, len(s), size)]
docs = client.get_or_create_collection('shop-docs', embedding_function=ef, configuration={'hnsw': {'space': 'cosine'}})
parts = chunk(policy)
docs.add(ids=[f'policy-{n}' for n in range(len(parts))], documents=parts,
         metadatas=[{'source': 'policy.txt', 'chunk': n} for n in range(len(parts))])
docs.add(ids=['faq-0'], documents=['Our shop is open from 10 am to 9 pm, closed on Friday afternoon.'],
         metadatas=[{'source': 'faq.txt', 'chunk': 0}])
print('chunks:', docs.count())
r = docs.query(query_texts=['how many days to return a product and get a refund'], n_results=2,
               include=['documents', 'metadatas'])
context = '\n'.join(f"[{m['source']}#{m['chunk']}] {d}" for d, m in zip(r['documents'][0], r['metadatas'][0]))
print(context)
docs.delete(where={'source': 'policy.txt'})            # the policy changed: drop its old chunks, then re-add
print('after deleting policy.txt:', docs.count())`;
const OUT_RAG = String.raw`chunks: 4
[policy.txt#0] Returns are accepted within 7 days if the box is unopened. Opened items can be returned only if faulty.
[policy.txt#1] Refunds go back to the original payment method within 5 working days. Delivery inside Multan takes 1 day.
after deleting policy.txt: 1`;
const PY_HNSW = String.raw`# 8. HNSW settings change recall: 20,000 clustered vectors, 100 queries, compared with exact numpy top 10
rng = np.random.default_rng(0)
centers = rng.normal(size=(300, 64)); lab = rng.integers(0, 300, 20000)
X = (centers[lab] + rng.normal(size=(20000, 64))).astype('float32'); X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = (centers[rng.integers(0, 300, 100)] + rng.normal(size=(100, 64))).astype('float32'); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
true = np.argsort(-(Q @ X.T), axis=1)[:, :10]
def recall(col):
    r = col.query(query_embeddings=Q, n_results=10, include=[])
    return np.mean([len(set(map(int, got)) & set(t)) / 10 for got, t in zip(r['ids'], true)])
for m, efs in [(4, 10), (16, 10), (16, 100)]:
    bench = client.create_collection(f'bench-{m}-{efs}', embedding_function=None,
        configuration={'hnsw': {'space': 'cosine', 'max_neighbors': m, 'ef_construction': 100, 'ef_search': efs}})
    for i in range(0, 20000, 5000):
        bench.add(ids=[str(j) for j in range(i, i + 5000)], embeddings=X[i:i + 5000])
    print(f'max_neighbors {m:2}, ef_search {efs:3}: recall@10 {recall(bench):.2f}')
    client.delete_collection(f'bench-{m}-{efs}')
# ef_search can be changed later with col.modify(configuration={'hnsw': {'ef_search': 100}}); in Chroma 1.5.9
# the running process kept its old value, and the new one applied once the collection was opened again
n, d = 1_000_000, 384
print(f'1M x {d} float32 vectors: {n * d * 4 / 1e9:.2f} GB, plus graph links of about {n * 16 * 2 * 4 / 1e9:.2f} GB at max_neighbors 16')`;
const OUT_HNSW = String.raw`max_neighbors  4, ef_search  10: recall@10 0.47
max_neighbors 16, ef_search  10: recall@10 0.92
max_neighbors 16, ef_search 100: recall@10 1.00
1M x 384 float32 vectors: 1.54 GB, plus graph links of about 0.13 GB at max_neighbors 16`;
const PY_TENANTS = String.raw`# 9. Persistence and tenants: data survives a restart; one collection per shop, or one shared with a filter
client2 = chromadb.PersistentClient(path='/tmp/l42/chroma_data')     # a fresh client on the same folder
print('collections on disk:', sorted(c.name for c in client2.list_collections()))
print('products after reopening:', client2.get_collection('products', embedding_function=ef).count())
listings = client.create_collection('listings', embedding_function=ef, configuration={'hnsw': {'space': 'cosine'}})
rows = [('l1', 'ali', 'Wireless mouse M200 for office'), ('l2', 'ali', 'Slim keyboard K30'),
        ('l3', 'sara', 'Silk scarf'), ('l4', 'sara', 'Cotton shawl'), ('l5', 'bilal', 'Cricket bat')]
listings.add(ids=[r[0] for r in rows], documents=[r[2] for r in rows], metadatas=[{'seller': r[1]} for r in rows])
def for_seller(seller, text):                                  # every read goes through this one function
    r = listings.query(query_texts=[text], n_results=2, where={'seller': seller}, include=['documents'])
    return r['documents'][0]
print('ali  ->', for_seller('ali', 'office mouse'))
print('sara ->', for_seller('sara', 'office mouse'))
print('no filter ->', listings.query(query_texts=['office mouse'], n_results=2, include=['metadatas'])['metadatas'][0])
listings.delete(where={'seller': 'bilal'})
print('after deleting bilal:', listings.count())
print('largest batch for one add:', client.get_max_batch_size())`;
const OUT_TENANTS = String.raw`collections on disk: ['products', 'shop-docs']
products after reopening: 8
ali  -> ['Wireless mouse M200 for office', 'Slim keyboard K30']
sara -> ['Silk scarf', 'Cotton shawl']
no filter -> [{'seller': 'ali'}, {'seller': 'sara'}]
after deleting bilal: 4
largest batch for one add: 5461`;
const PY_SERVER = String.raw`# 10. Client and server: "chroma run" starts the same database as a server; HttpClient talks to it over HTTP
import subprocess, time, sys, os
server = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), 'chroma'), 'run',
                           '--path', '/tmp/l42/server_data', '--port', '8765'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(60):                                            # wait until it answers
    try:
        http = chromadb.HttpClient(host='localhost', port=8765); http.heartbeat(); break
    except Exception:
        time.sleep(0.5)
print('server answers heartbeat; API version', http.get_version())
notes = http.get_or_create_collection('notes', embedding_function=ef, configuration={'hnsw': {'space': 'cosine'}})
notes.add(ids=['n1', 'n2'], documents=['Order more USB-C cables', 'Call the courier about Multan delivery'])
print('server query ->', notes.query(query_texts=['delivery'], n_results=1, include=['documents'])['documents'][0])
admin = chromadb.AdminClient(chromadb.Settings(chroma_api_impl='chromadb.api.fastapi.FastAPI',
                                                chroma_server_host='localhost', chroma_server_http_port=8765))
admin.create_tenant('shop-sara'); admin.create_database('prod', tenant='shop-sara')
sara = chromadb.HttpClient(host='localhost', port=8765, tenant='shop-sara', database='prod')
print('collections in tenant shop-sara / prod:', [c.name for c in sara.list_collections()])
server.terminate(); server.wait()
for name in [c.name for c in client.list_collections()]: client.delete_collection(name)
print('local collections left:', client.list_collections())`;
const OUT_SERVER = String.raw`server answers heartbeat; API version 1.0.0
server query -> ['Call the courier about Multan delivery']
collections in tenant shop-sara / prod: []
local collections left: []`;
const CHR_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Cosine distance: Chroma returns 0.25. What is the cosine similarity? And similarity 0.9 as a distance?
print(f'P1 distance 0.25 -> similarity {1 - 0.25:.2f}; similarity 0.9 -> distance {1 - 0.9:.2f}')

# P2. Squared L2 between a = (1, 2) and b = (4, 6), the way Chroma's l2 space reports it, and the ordinary L2
d2 = (4 - 1) ** 2 + (6 - 2) ** 2
print(f'P2 squared L2 {d2}, ordinary L2 {math.sqrt(d2):.1f}')

# P3. RRF (k = 60, ranks from 1). A: vector 2nd, keyword 1st. B: vector 1st, missing from keyword. Which wins?
a = 1 / (60 + 2) + 1 / (60 + 1); b = 1 / (60 + 1)
print(f'P3 A {a:.4f}, B {b:.4f} -> {"A" if a > b else "B"} first')

# P4. Batches: 20,000 chunks and a max batch size of 5,461. How many add() calls?
print(f'P4 {math.ceil(20000 / 5461)} calls')

# P5. Memory: 2,000,000 chunks of 768 float32 numbers, plus 2 x 16 graph links of 4 bytes each per vector
n, d, m = 2_000_000, 768, 16
vec, links = n * d * 4 / 1e9, n * 2 * m * 4 / 1e9
print(f'P5 vectors {vec:.2f} GB + links {links:.2f} GB = {vec + links:.2f} GB')`;
const CHR_OUT_PRACTICE = String.raw`P1 distance 0.25 -> similarity 0.75; similarity 0.9 -> distance 0.10
P2 squared L2 25, ordinary L2 5.0
P3 A 0.0325, B 0.0164 -> A first
P4 4 calls
P5 vectors 6.14 GB + links 0.26 GB = 6.40 GB`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['clients and collections', PY_CLIENT],
  ['add, upsert, update', PY_ADD],
  ['querying', PY_QUERY],
  ['where and where_document', PY_FILTERS],
  ['distance spaces', PY_SPACES],
  ['hybrid search with RRF', PY_HYBRID],
  ['chunks for RAG', PY_RAG],
  ['HNSW settings and recall', PY_HNSW],
  ['persistence and per-user data', PY_TENANTS],
  ['client and server', PY_SERVER],
  ['practice: solutions', CHR_PY_PRACTICE],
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

const CHR_QA = [
  card('1. What is Chroma, and when would you pick it?', 'An open-source vector database focused on being easy to start with: pip install chromadb and it runs inside Python, in memory or saved to a folder (step 1). It stores documents, their embeddings and metadata, and can embed text for you with an embedding function. Pick it for prototypes, local RAG apps, tests and small to medium production loads; it also runs as a server with chroma run or Docker, and as Chroma Cloud. For billions of vectors or heavy multi-tenant traffic, consider Milvus, Qdrant or a managed service.'),
  card('2. Which clients does Chroma have?', 'The in-memory client (chromadb.Client or EphemeralClient) for notebooks, data lost on exit. PersistentClient(path=...) saves to a local folder and reloads on start (steps 1 and 9). HttpClient talks to a server started with chroma run or Docker (step 10), and AsyncHttpClient does the same with async. CloudClient connects to Chroma Cloud with an API key. The collection API is the same for all of them.'),
  card('3. What is an embedding function, and what can go wrong with it?', 'It turns documents and query text into vectors, so you can add documents and query with query_texts (steps 1 to 3). The default uses all-MiniLM-L6-v2 and downloads it on first use; you can use OpenAI, Cohere, Sentence Transformers or your own class with __call__, name, get_config and build_from_config. Queries must use the same function as the stored documents, or distances mean nothing. A collection also fixes its dimension on the first add: a vector of another size is rejected (step 2).'),
  card('4. add, upsert and update: what is the difference?', 'add inserts new ids; in Chroma 1.5.9 an add with an id that already exists was silently skipped, and duplicate ids inside one call raise DuplicateIDError (step 2). upsert inserts or replaces. update changes only the fields you send for ids that exist. So for re-runnable ingestion, use stable ids and upsert. Metadata values must be str, int, float, bool or a list of one type; nested dicts are rejected.'),
  card('5. How do you read Chroma distances?', 'Chroma always returns a distance, and smaller means closer (step 5). The default space is l2, which is squared L2. cosine gives 1 minus cosine similarity, so similarity = 1 - distance (step 3). ip gives 1 minus the dot product. Pick the space when you create the collection to match your model; most text models want cosine, and cosine ignores vector length while l2 and ip do not.'),
  card('6. How do filters work in Chroma?', 'where filters metadata with $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $contains and $not_contains for arrays, combined with $and and $or (step 4). where_document filters the document text with $contains, $not_contains, $regex and $not_regex, and that text match is case-sensitive: silent and Silent matched different products. Filters can go on get (no ranking) or query (filtered, then ranked).'),
  card('7. How would you do hybrid search with Chroma?', 'On Chroma Cloud, the Search API combines a vector ranking and a keyword or sparse ranking with Rrf. Local Chroma 1.5.9 raised NotImplementedError for Search (step 6), so locally you run a vector query and a keyword ranking such as BM25, then fuse them with reciprocal rank fusion, 1 / (k + rank). The product named by its code, KB-1024, was missing from the vector results and came second after fusion. You can also use where_document $contains to force an exact term.'),
  card('8. What HNSW settings does Chroma expose, and what do they do?', 'space, ef_construction (default 100), ef_search (100), max_neighbors (16), plus num_threads, batch_size, sync_threshold and resize_factor. More neighbours and a larger ef_search raise recall but cost memory and time: on 20,000 vectors, max_neighbors 4 with ef_search 10 found 47 percent of the true top 10, and max_neighbors 16 with ef_search 100 found all of it (step 8). The docs list ef_search, num_threads, batch_size, sync_threshold and resize_factor as changeable later with modify. Distributed Chroma and Chroma Cloud use a SPANN index instead.'),
  card('9. How would you keep each user’s data separate?', 'A metadata field such as seller on every record, with the filter added by one function every read goes through; a query without it showed another seller’s item (step 9). Or a collection per user, which isolates better but means many collections. On a server you can also use tenants and databases, created with AdminClient (step 10). Delete a user’s data with delete(where=...).'),
  card('10. How do you run Chroma in production?', 'Run it as a server (chroma run, or the chromadb/chroma Docker image) with a persistent volume and connect with HttpClient, or use Chroma Cloud (step 10). Size memory from the vectors: 1 million 384-number vectors are about 1.54 GB plus graph links (step 8). Batch adds below get_max_batch_size (5,461 here), use stable ids and upsert, keep the embedding model fixed per collection, back up the data folder, and measure recall on your own queries.'),
];

const CHR_PRACTICE_CARDS = [
  card('P1. Distances', 'A cosine collection returns distance 0.25. What is the cosine similarity? What distance would a similarity of 0.9 give?'),
  card('P2. Squared L2', 'In an l2 collection, what distance does Chroma report between (1, 2) and (4, 6)? What is the ordinary L2 distance?'),
  card('P3. RRF', 'With RRF (k = 60, ranks from 1), A is 2nd in the vector list and 1st in the keyword list; B is 1st in the vector list and missing from the keyword list. Which ranks first?'),
  card('P4. Batches', 'You need to add 20,000 chunks and get_max_batch_size returns 5,461. How many add calls do you need?'),
  card('P5. Memory', 'Estimate memory for 2,000,000 chunks of 768 float32 numbers, plus 2 × 16 graph links of 4 bytes each per vector.'),
  card('Say it out loud', 'In one minute: “Build a support chatbot over our 3,000 help articles. Would you use Chroma, how, and when would you move off it?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '13-chroma',
  code,
  factsTitle: 'Chroma',
  factsFoot: 'Chroma is an open-source vector database that runs inside Python or as a server. Pick a client, create a collection with a distance space and an embedding function, add documents with metadata, query by text with where and where_document filters, read distances the right way round, fuse vector and keyword rankings, chunk documents for RAG, tune HNSW for recall, keep users apart, and move to a server or Chroma Cloud.',
  steps: [
  {
    label: 'Client',
    title: 'Pick a client, then create a collection with a distance space, HNSW settings and an embedding function',
    kind: 'Concept',
    body: [
      '<strong>Chroma</strong> is an <strong>open-source vector database</strong> that starts with one pip install and runs <strong>inside your Python process</strong>. <strong>PersistentClient(path)</strong> saves to a folder; chromadb.Client() keeps everything in memory; HttpClient and CloudClient connect to a server (step 10).',
      'A <strong>collection</strong> holds ids, documents, their embeddings and metadata. Its <strong>configuration</strong> sets the distance <strong>space</strong> and the HNSW settings: ef_construction, max_neighbors and ef_search. We chose cosine; the default is l2 (step 5). Names need 3 to 512 characters, so "p" was rejected.',
      'An <strong>embedding function</strong> turns text into vectors, so you can add documents and query with text. The default downloads all-MiniLM-L6-v2. Here a small <strong>custom class</strong> with __call__, name, get_config and build_from_config gives 256 numbers per text.',
    ],
    example: { title: 'Starting up', steps: [
      'pip install chromadb',
      'client = chromadb.PersistentClient(path=...)',
      'create_collection(name, configuration, embedding_function)',
      'or get_or_create_collection to reuse it',
    ] },
    note: { title: 'In practice', text: 'Decide the space and the embedding model before you load data: the space is set at creation, and the model fixes the vector size. Register a custom embedding function so a reopened collection can rebuild it from its saved config.' },
    plain: [
      { term: 'PersistentClient', means: 'Chroma saved to a local folder.', everyday: 'A diary on your shelf.', ai: 'chromadb.PersistentClient(path).' },
      { term: 'collection', means: 'A set of documents, vectors and metadata.', everyday: 'One shelf of labelled files.', ai: 'create_collection(\'products\').' },
      { term: 'embedding function', means: 'Turns text into vectors for you.', everyday: 'A translator at the door.', ai: 'embedding_function=ef.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Space', value: 'cosine (default l2)', hot: true },
      { label: 'ef_construction', value: '100' },
      { label: 'max_neighbors', value: '16' },
      { label: 'Vector size', value: '256' },
    ],
    view: () => row(
      table({ title: 'Chroma clients', cols: ['for'],
        rows: [['notebooks, data lost on exit'], ['a local folder'], ['a Chroma server'], ['Chroma Cloud']],
        lead: (i) => ['Client()', 'PersistentClient', 'HttpClient', 'CloudClient'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_CLIENT, 'python', 'client.py'), output(OUT_CLIENT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Add',
    title: 'add, upsert and update: an add with an old id is skipped, so use upsert to replace',
    kind: 'Step',
    body: [
      '<strong>add</strong> takes ids, documents and metadatas; Chroma embeds the documents with the collection’s function. We added 8 products. You can also pass your own <strong>embeddings</strong>.',
      'An add with an id that <strong>already exists was silently skipped</strong>: ali-1 kept its price of 2499. <strong>upsert</strong> inserts or replaces, so ali-1 became 2299, and <strong>update</strong> changed only the keys sent, so ali-4 became 3299 and kept its category.',
      'Some inputs are rejected: <strong>duplicate ids</strong> in one call, a vector of <strong>128 numbers</strong> when the collection holds 256, and a <strong>nested dict</strong> in metadata. Values must be str, int, float, bool or a list of one type.',
    ],
    example: { title: 'Writing data', steps: [
      'New ids: add',
      'Re-runnable loads: upsert',
      'Change a few keys: update',
      'Read back: get(ids=...)',
    ] },
    note: { title: 'In practice', text: 'Make ids stable, such as a product id or file name plus chunk number, and load with upsert so a re-run replaces rows instead of skipping or duplicating them. Flatten nested data into simple keys like specs_dpi.' },
    plain: [
      { term: 'add', means: 'Insert new ids only.', everyday: 'Adding a new contact.', ai: 'collection.add(ids, documents).' },
      { term: 'upsert', means: 'Insert, or replace if the id exists.', everyday: 'Saving a contact again.', ai: 'collection.upsert.' },
      { term: 'metadata', means: 'Simple key-value facts per record.', everyday: 'Price tag and label.', ai: '{\'price\': 2499}.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Added', value: '8' },
      { label: 'Add, old id', value: 'skipped', hot: true },
      { label: 'ali-1 after upsert', value: '2299' },
      { label: 'Rejected', value: '3 bad inputs' },
    ],
    view: () => row(
      table({ title: 'what happened', cols: ['result'],
        rows: [['skipped, price stays 2499'], ['replaced, price 2299'], ['price 3299, category kept'], ['rejected'], ['rejected']],
        lead: (i) => ['add ali-1 again', 'upsert ali-1', 'update ali-4', 'duplicate ids', 'nested dict'][i], rowTone: (i) => (i === 0 ? 'hot' : i > 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_ADD, 'python', 'add.py'), output(OUT_ADD, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : i > 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Query',
    title: 'Query by text: Chroma returns distances, and for cosine the similarity is 1 minus the distance',
    kind: 'Step',
    body: [
      '<strong>query(query_texts=...)</strong> embeds the question with the same function and returns the <strong>n_results</strong> nearest documents. “Something quiet for typing at the office” returned the mouse M200 and the keyboard K30.',
      'Chroma returns <strong>distances</strong>, and smaller is closer. In a cosine collection, distance = 1 - cosine similarity, so 0.41 means 0.59. Ask only for what you need with <strong>include</strong>: documents, metadatas, distances or embeddings.',
      'You can send <strong>several queries</strong> at once, query with <strong>your own vector</strong> through query_embeddings, and page through all records with <strong>get(limit, offset)</strong>, which does no ranking.',
    ],
    example: { title: 'One query', steps: [
      'query_texts=[question]',
      'n_results=3',
      'include=[\'documents\', \'distances\']',
      'similarity = 1 - distance',
    ] },
    note: { title: 'In practice', text: 'Results come back as lists of lists, one inner list per query, so read r[\'ids\'][0] for the first question. When you set a score threshold, remember the direction: keep results whose distance is below the cut-off.' },
    plain: [
      { term: 'query', means: 'Find the nearest documents.', everyday: 'Asking for the closest shops.', ai: 'collection.query.' },
      { term: 'distance', means: 'How far apart; smaller is closer.', everyday: 'Kilometres away.', ai: 'cosine distance = 1 - cosine.' },
      { term: 'include', means: 'Which fields to return.', everyday: 'Asking only for names and prices.', ai: 'include=[\'documents\'].' },
    ],
    lines: part(3),
    facts: [
      { label: 'Top hit', value: 'M200, distance 0.41' },
      { label: 'Similarity', value: '0.59', hot: true },
      { label: 'Batch', value: '2 queries, 1 call' },
      { label: 'get offset 3', value: 'ali-4 to ali-6' },
    ],
    view: () => row(
      table({ title: 'quiet, typing, office', cols: ['distance', 'similarity'],
        rows: [['0.41', '0.59'], ['0.46', '0.54'], ['0.60', '0.40']], lead: (i) => ['Wireless mouse M200', 'Slim keyboard K30', 'Headphones H9'][i], rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_QUERY, 'python', 'query.py'), output(OUT_QUERY, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Filters',
    title: 'Filters: where on metadata and where_document on the text, before ranking',
    kind: 'Step',
    body: [
      '<strong>where</strong> filters metadata with operators: <strong>$eq, $ne, $gt, $gte, $lt, $lte, $in, $nin</strong>, joined with <strong>$and</strong> and <strong>$or</strong>. For list values, <strong>$contains</strong> and $not_contains check one element: three products have the office tag.',
      '<strong>where_document</strong> filters the stored text with <strong>$contains</strong>, $not_contains, <strong>$regex</strong> and $not_regex. It is <strong>case-sensitive</strong>: “silent” matched the mouse and “Silent” matched the keyboard. The regex [0-9]+W found the 65W charger.',
      'Filters work on both <strong>get</strong> (all matches, no ranking) and <strong>query</strong> (matches, ranked by distance). “quiet keyboard” filtered to keyboards in stock returned only K30, at similarity 0.80.',
    ],
    example: { title: 'Building a filter', steps: [
      '{\'price\': {\'$lt\': 5000}}',
      '{\'tags\': {\'$contains\': \'office\'}}',
      '{\'$and\': [filter1, filter2]}',
      'where_document={\'$contains\': \'KB-1024\'}',
    ] },
    note: { title: 'In practice', text: 'Store values in the form you will filter on: numbers as numbers, flags as booleans, and lowercase text if users type in any case. A very narrow filter can leave fewer than n_results matches, so handle short result lists.' },
    plain: [
      { term: 'where', means: 'A rule on metadata.', everyday: 'Only shirts under 2,000 rupees.', ai: 'where={\'in_stock\': True}.' },
      { term: 'where_document', means: 'A rule on the document text.', everyday: 'Pages that mention “refund”.', ai: '$contains, $regex.' },
      { term: '$contains', means: 'A list holds a value.', everyday: 'This bag has a pen in it.', ai: '{\'tags\': {\'$contains\': \'office\'}}.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Under 5,000, in stock', value: '3 products' },
      { label: 'Text match', value: 'case-sensitive', hot: true },
      { label: 'Regex [0-9]+W', value: 'charger' },
      { label: 'Query + where', value: 'K30, 0.80' },
    ],
    view: () => row(
      table({ title: 'filters and matches', cols: ['matched'],
        rows: [['M200, K30, charger'], ['M200, K30, webcam'], ['M200'], ['K30'], ['K30 only']],
        lead: (i) => ['price < 5000 and in stock', 'tags $contains office', 'text contains silent', 'text contains Silent', 'query + keyboards in stock'][i], rowTone: (i) => (i === 2 || i === 3 ? 'hot' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_FILTERS, 'python', 'filters.py'), output(OUT_FILTERS, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 7 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Spaces',
    title: 'Distance spaces: l2 is the default and is squared; cosine ignores length; ip rewards long vectors',
    kind: 'Step',
    body: [
      'Chroma has three <strong>spaces</strong>, and each returns a distance where smaller is closer. <strong>l2</strong>, the default, is the <strong>squared</strong> straight-line distance. <strong>cosine</strong> is 1 minus cosine similarity. <strong>ip</strong> is 1 minus the dot product.',
      'With the query (1, 1): l2 put the short vector (1, 1) first at 0, and the long (3, 3) last at 8.0, because length counts. <strong>cosine</strong> gave both 0, because only direction counts. <strong>ip</strong> put the long vector first at -5.0, since a bigger dot product means a smaller distance.',
      'For unit-length vectors all three give the same order. Most text models produce such vectors and are compared with cosine, so set space to cosine for text.',
    ],
    example: { title: 'The formulas', steps: [
      'l2: sum of (a - b) squared',
      'cosine: 1 - a·b / (|a| |b|)',
      'ip: 1 - a·b',
      'Smaller is always closer',
    ] },
    note: { title: 'In practice', text: 'Many projects forget to set the space and run on l2 by default. With normalized vectors the order is the same, but distance thresholds are not: l2 distances are on another scale. Check the model card for the metric it was trained for.' },
    plain: [
      { term: 'l2', means: 'Squared straight-line distance.', everyday: 'Distance on a map, squared.', ai: 'Default space.' },
      { term: 'cosine', means: 'Angle only, length ignored.', everyday: 'Pointing the same way.', ai: '1 - cosine similarity.' },
      { term: 'ip', means: 'Dot product, length counts.', everyday: 'Same way, and bigger wins.', ai: '1 - a·b.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Default', value: 'l2', hot: true },
      { label: 'l2, long vector', value: '8.0, last' },
      { label: 'cosine, both', value: '0.0' },
      { label: 'ip, long vector', value: '-5.0, first' },
    ],
    view: () => row(
      table({ title: 'query (1, 1), distances', cols: ['(1, 1)', '(3, 3)', '(1, -0.2)'],
        rows: [['0.0', '8.0', '1.44'], ['-1.0', '-5.0', '0.2'], ['0.0', '0.0', '0.45']],
        lead: (i) => ['l2', 'ip', 'cosine'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SPACES, 'python', 'spaces.py'), output(OUT_SPACES, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Hybrid',
    title: 'Hybrid search: on local Chroma, fuse a vector ranking and a keyword ranking yourself with RRF',
    kind: 'Step',
    body: [
      'Vector search finds meaning but can miss <strong>exact codes</strong>. For “quiet KB-1024”, the vector results were M200, H9 and K30; the keyboard KB-1024 was not there at all. A <strong>keyword ranking</strong> (a small BM25) put KB-1024 first.',
      'Chroma’s <strong>Search API</strong> combines rankings with Knn and Rrf, but it runs on Chroma Cloud: local Chroma 1.5.9 raised <strong>NotImplementedError</strong>. So we fused the two lists in Python with <strong>reciprocal rank fusion</strong>, adding 1 / (60 + rank) per list.',
      'M200 was in both lists and came first at 0.0325. <strong>KB-1024</strong>, found only by keyword, came <strong>second</strong> at 0.0164, ahead of H9. Only positions count in RRF, so BM25 and distance scores never need the same scale.',
    ],
    example: { title: 'Hybrid by hand', steps: [
      'Vector: collection.query',
      'Keyword: BM25 over the documents',
      'RRF: 1 / (60 + rank) per list',
      'Sort by the summed score',
    ] },
    note: { title: 'In practice', text: 'For a large local collection, keep the keyword index in a library built for it, such as a BM25 package or your database’s full-text search, rather than rescoring every document. A where_document $contains filter is a quick way to force an exact code.' },
    plain: [
      { term: 'BM25', means: 'A keyword score from word counts.', everyday: 'Finding a page by its exact words.', ai: 'keyword_rank().' },
      { term: 'RRF', means: 'Fuse lists by their ranks.', everyday: 'Adding up judges’ positions.', ai: '1 / (60 + rank).' },
      { term: 'Search API', means: 'Chroma Cloud’s ranking builder.', everyday: 'A ready-made combo meal.', ai: 'Search().rank(Rrf(...)).' },
    ],
    lines: part(6),
    facts: [
      { label: 'Local Search API', value: 'not implemented', hot: true },
      { label: 'Vector alone', value: 'no KB-1024' },
      { label: 'Keyword', value: 'KB-1024 first' },
      { label: 'RRF', value: 'KB-1024 second, 0.0164' },
    ],
    view: () => row(
      table({ title: 'quiet KB-1024', cols: ['first', 'second', 'third'],
        rows: [['M200', 'H9', 'K30'], ['KB-1024', 'M200', ''], ['M200', 'KB-1024', 'H9']],
        lead: (i) => ['vector', 'keyword', 'RRF k=60'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_HYBRID, 'python', 'hybrid.py'), output(OUT_HYBRID, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'RAG',
    title: 'Documents for RAG: chunk the text, keep the source in metadata, and delete by source when it changes',
    kind: 'Step',
    body: [
      'For <strong>RAG</strong>, split long documents into <strong>chunks</strong> and store each with metadata such as <strong>source</strong> and <strong>chunk</strong> number. Our return policy became 3 chunks of 2 sentences, plus one FAQ chunk: 4 in total.',
      'The question “how many days to return a product and get a refund” returned policy chunks 0 and 1. We joined them with their <strong>source tags</strong>, ready to put in the prompt so the answer can cite where it came from.',
      'When a document changes, <strong>delete(where={\'source\': ...})</strong> removes all its old chunks; then add the new ones. Only the FAQ chunk was left.',
    ],
    example: { title: 'A RAG store', steps: [
      'Split into chunks',
      'add with source and chunk metadata',
      'query the question, top 2 to 5',
      'Paste chunks with sources into the prompt',
    ] },
    note: { title: 'In practice', text: 'Real chunkers split by tokens, around 200 to 500, with some overlap, and respect headings. Keep ids like file name plus chunk number so you can upsert or delete one document cleanly.' },
    plain: [
      { term: 'chunk', means: 'A small piece of a long document.', everyday: 'One paragraph cut from a book.', ai: 'chunk(policy).' },
      { term: 'source', means: 'Which file a chunk came from.', everyday: 'A page reference.', ai: '{\'source\': \'policy.txt\'}.' },
      { term: 'delete by where', means: 'Remove every match.', everyday: 'Throwing out an old edition.', ai: 'delete(where=...).' },
    ],
    lines: part(7),
    facts: [
      { label: 'Chunks', value: '4' },
      { label: 'Top 2', value: 'policy 0 and 1', hot: true },
      { label: 'Tagged', value: 'source#chunk' },
      { label: 'After delete', value: '1' },
    ],
    view: () => row(
      table({ title: 'shop-docs', cols: ['chunks'],
        rows: [['3'], ['1'], ['0 and 1'], ['1 left']],
        lead: (i) => ['policy.txt', 'faq.txt', 'retrieved', 'after delete'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_RAG, 'python', 'rag_store.py'), output(OUT_RAG, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'HNSW',
    title: 'HNSW settings: more neighbours and a wider search raise recall at the cost of memory and time',
    kind: 'Step',
    body: [
      'Local Chroma indexes vectors with <strong>HNSW</strong>, a graph where each vector links to its neighbours. <strong>max_neighbors</strong> (default 16) sets how many links each keeps; <strong>ef_search</strong> (default 100) sets how many candidates a search keeps; ef_construction (100) does the same while building.',
      'On 20,000 clustered vectors, compared with the exact top 10: max_neighbors 4 with ef_search 10 found <strong>47 percent</strong>; max_neighbors 16 found <strong>92 percent</strong>; with ef_search 100 it found <strong>all of them</strong>. These numbers shift a little between runs.',
      'You can change ef_search later with <strong>modify</strong>. In Chroma 1.5.9 the running process kept its old value, and the new one applied when the collection was opened again. For memory, 1 million 384-number vectors are <strong>1.54 GB</strong>, plus about 0.13 GB of links.',
    ],
    example: { title: 'Tuning order', steps: [
      'Build a test set with exact answers',
      'Measure recall@10',
      'Raise ef_search first',
      'Raise max_neighbors if still low',
    ] },
    note: { title: 'In practice', text: 'Distributed Chroma and Chroma Cloud use a SPANN index instead, whose settings the server manages. Locally, keep the whole index in memory: plan RAM for the vectors, the links and headroom.' },
    plain: [
      { term: 'max_neighbors', means: 'Links each vector keeps.', everyday: 'How many friends you can call.', ai: 'Default 16.' },
      { term: 'ef_search', means: 'Candidates kept while searching.', everyday: 'How many shops you check.', ai: 'Default 100.' },
      { term: 'recall@10', means: 'Share of the true top 10 found.', everyday: '8 of the 10 best shops.', ai: 'Compare with exact search.' },
    ],
    lines: part(8),
    facts: [
      { label: 'm 4, ef 10', value: '0.47' },
      { label: 'm 16, ef 10', value: '0.92' },
      { label: 'm 16, ef 100', value: '1.00', hot: true },
      { label: '1M × 384', value: '1.54 GB + links' },
    ],
    view: () => row(
      table({ title: '20,000 vectors, recall@10', cols: ['ef_search', 'recall'],
        rows: [['10', '0.47'], ['10', '0.92'], ['100', '1.00']],
        lead: (i) => ['max_neighbors 4', 'max_neighbors 16', 'max_neighbors 16'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_HNSW, 'python', 'hnsw.py'), output(OUT_HNSW, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Users',
    title: 'Persistence and per-user data: the folder survives a restart, and every read needs the user filter',
    kind: 'Step',
    body: [
      'A <strong>new PersistentClient</strong> on the same folder found both collections, and products still had <strong>8 records</strong>. Back up that folder like any database file.',
      'To keep sellers apart in one collection, store <strong>seller</strong> in metadata and send every read through <strong>one function</strong> that adds the where filter. The ali and sara searches each returned only their own items. A query <strong>without the filter</strong> returned ali’s and sara’s items together.',
      'Other choices: a <strong>collection per user</strong>, which isolates better but means many collections, or <strong>tenants and databases</strong> on a server (step 10). Deleting a seller is delete(where=...). One add can carry at most <strong>5,461</strong> records here (get_max_batch_size).',
    ],
    example: { title: 'Per-user data', steps: [
      'Add seller to every record',
      'One read function adds the filter',
      'Never call query without it',
      'Delete a seller with where',
    ] },
    note: { title: 'In practice', text: 'Write a test that queries as one user and checks no other user’s ids come back. For many large customers, separate collections or tenants make backups, deletes and limits per customer simpler.' },
    plain: [
      { term: 'persistence', means: 'Data kept on disk across restarts.', everyday: 'A saved game.', ai: 'PersistentClient(path).' },
      { term: 'per-user filter', means: 'Every read limited to one user.', everyday: 'Each tenant’s own mailbox.', ai: 'where={\'seller\': ...}.' },
      { term: 'batch size', means: 'Most records in one call.', everyday: 'How many boxes fit in one trip.', ai: 'get_max_batch_size().' },
    ],
    lines: part(9),
    facts: [
      { label: 'After reopening', value: '8 records' },
      { label: 'With filter', value: 'own items only' },
      { label: 'Without filter', value: 'mixed sellers', hot: true },
      { label: 'Max batch', value: '5,461' },
    ],
    view: () => row(
      table({ title: 'ways to separate users', cols: ['isolation'],
        rows: [['by your filter'], ['strong'], ['strong, server only']],
        lead: (i) => ['metadata field', 'collection per user', 'tenant or database'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_TENANTS, 'python', 'users.py'), output(OUT_TENANTS, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 2 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Server',
    title: 'Client and server: chroma run, HttpClient, tenants and databases, and when to move to Chroma Cloud',
    kind: 'Step',
    body: [
      '<strong>chroma run --path ... --port ...</strong> starts the same database as an <strong>HTTP server</strong>; in production you would use the chromadb/chroma Docker image with a volume. <strong>HttpClient</strong> then works like the local client: we added two notes and a “delivery” query found the courier note.',
      'A server has <strong>tenants</strong> and <strong>databases</strong>. AdminClient created tenant shop-sara with database prod, and an HttpClient pointed at them saw an empty, separate list of collections.',
      '<strong>Chroma Cloud</strong> (CloudClient with an API key) runs distributed Chroma for you, with the SPANN index and the Search API. Choose by size and team: local for prototypes, a server for one app, Cloud when you do not want to run it.',
    ],
    example: { title: 'Growing up', steps: [
      'Prototype: PersistentClient',
      'One app: chroma run or Docker + HttpClient',
      'Many apps: tenants and databases',
      'No ops: Chroma Cloud',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: Chroma is the fastest way to start, runs in-process or as a server, embeds text with a chosen function, filters with where and where_document, returns distances where smaller is closer, uses HNSW locally and SPANN in the cloud, and needs your own fusion for hybrid search locally. Then say when you would move: billions of vectors, strict multi-tenant isolation or heavy traffic point to Milvus, Qdrant, pgvector next to your data, or a managed service.' },
    plain: [
      { term: 'chroma run', means: 'Start Chroma as a server.', everyday: 'Opening a shop to customers.', ai: 'chroma run --path ./db.' },
      { term: 'HttpClient', means: 'Talks to a Chroma server.', everyday: 'Calling the shop by phone.', ai: 'HttpClient(host, port).' },
      { term: 'tenant', means: 'A top-level owner of databases.', everyday: 'A company in a shared building.', ai: 'AdminClient.create_tenant.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Server', value: 'chroma run', hot: true },
      { label: 'Query over HTTP', value: 'courier note' },
      { label: 'New tenant', value: 'shop-sara / prod' },
      { label: 'Cloud index', value: 'SPANN' },
    ],
    view: () => row(
      col(
        table({ title: 'where Chroma runs', cols: ['for'],
          rows: [['notebooks, tests'], ['one app on your server'], ['managed, distributed']], lead: (i) => ['in-process', 'chroma run or Docker', 'Chroma Cloud'][i] }),
        callout('Pick the client, set the space and the embedding function at creation, load with stable ids and upsert, filter with where and where_document, read distances as smaller is closer, fuse rankings for hybrid search, chunk with sources for RAG, measure recall when tuning HNSW, filter every read by user, and move to a server or Cloud as you grow.', 'hot'),
      ),
      col(codeBox(PY_SERVER, 'python', 'server.py'), output(OUT_SERVER, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Chroma',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 5 and 7 come up most: embedding functions, add versus upsert, reading distances, and hybrid search. Be ready to say when Chroma is the right start and when you would move to something else.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a RAG app you would build on Chroma: the client and space, the embedding model, how you chunk and tag sources, how you load with upsert, how you filter per user, how you measured recall, and how you would deploy it.' },
    view: () => row(col(...CHR_QA.slice(0, 5)), col(...CHR_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is cosine distance; 2 is squared L2; 3 is RRF; 4 is batching; 5 is memory.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Install chromadb and build a question-answering store over your own notes or a few web pages: chunk with source metadata, load with upsert, query with a where filter, add a BM25 ranking and fuse it with RRF, and measure recall@5 on ten questions you write. Then run it against chroma run with HttpClient.' },
    lines: part(11),
    view: () => row(
      col(...CHR_PRACTICE_CARDS),
      col(
        codeBox(CHR_PY_PRACTICE, 'python', 'practice.py'),
        output(CHR_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
