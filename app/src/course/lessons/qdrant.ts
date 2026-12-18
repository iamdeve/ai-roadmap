// 13 · Qdrant: an open-source vector database written in Rust with rich
// payload filtering. Local mode and collections with named dense and sparse
// vectors, points with integer or UUID ids, upsert and set_payload, the Query
// API with scores and thresholds, must, should and must_not filters, sparse
// keyword vectors with the IDF modifier, hybrid search with RRF and DBSF,
// multitenancy with an is_tenant payload index, quantization with
// oversampling and rescoring, scroll, groups and aliases, and running a server
// or cluster.
//
// The code runs on the Qdrant client's local mode (qdrant-client 1.20.1,
// Python 3.13), which runs Qdrant's logic inside Python. Local mode searches
// exactly and ignores payload indexes and quantization, so step 8 measures
// quantization in numpy, and snapshots and clusters are explained, not run.
// embed() stands in for a real embedding model, and the sparse keyword weights
// are computed in Python (Qdrant applies IDF). Defaults are from Qdrant's docs
// (December 2026). Every output below was printed by running the code.
// Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_COLLECTION = String.raw`import re, hashlib, shutil, uuid, warnings, math
from collections import Counter
import numpy as np
from qdrant_client import QdrantClient, models
warnings.filterwarnings('ignore', message='Payload indexes')   # local mode warns that payload indexes do nothing here
# embed() stands in for a real embedding model (this machine cannot download one): hashed words, a tiny
# synonym list and letter triples, 256 numbers. Swap in any real model with the same interface.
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

# 1. Local mode runs Qdrant inside Python; a collection has named vectors, each with a size and a distance
shutil.rmtree('/tmp/l43/qdrant_data', ignore_errors=True)
client = QdrantClient(path='/tmp/l43/qdrant_data')          # QdrantClient(':memory:') keeps it in memory
client.create_collection('products',
    vectors_config={'dense': models.VectorParams(size=256, distance=models.Distance.COSINE)},
    sparse_vectors_config={'bm25': models.SparseVectorParams(modifier=models.Modifier.IDF)})   # Qdrant adds IDF
info = client.get_collection('products')
print('dense:', info.config.params.vectors['dense'].size, info.config.params.vectors['dense'].distance.value)
print('sparse: bm25 with modifier', info.config.params.sparse_vectors['bm25'].modifier.value)
hnsw = info.config.hnsw_config
print(f'hnsw defaults: m {hnsw.m}, ef_construct {hnsw.ef_construct}, full_scan_threshold {hnsw.full_scan_threshold} KB')
print('distances:', [d.value for d in models.Distance])`;
const OUT_COLLECTION = String.raw`dense: 256 Cosine
sparse: bm25 with modifier idf
hnsw defaults: m 16, ef_construct 100, full_scan_threshold 10000 KB
distances: ['Cosine', 'Euclid', 'Dot', 'Manhattan']`;
const PY_POINTS = String.raw`# 2. Upsert points: an id (unsigned integer or UUID), vectors and a JSON payload
ali = [
 ('ali-1', 'Wireless mouse M200', 'Quiet wireless mouse with silent clicks for office work', 'accessories', 2499, ['wireless', 'office'], True),
 ('ali-2', 'Gaming mouse G7', 'Fast wired gaming mouse with RGB lights and 7 buttons', 'accessories', 5999, ['gaming'], True),
 ('ali-3', 'Mechanical keyboard KB-1024', 'Loud clicky mechanical keyboard KB-1024 with blue switches', 'keyboards', 8999, ['gaming', 'mechanical'], False),
 ('ali-4', 'Slim keyboard K30', 'Silent low profile keyboard for typing at night', 'keyboards', 3499, ['office', 'wireless'], True),
 ('ali-5', 'USB-C charger 65W', 'Fast charger for laptop and phone with USB-C cable', 'power', 4499, ['travel'], True),
 ('ali-6', 'Power bank 20000mAh', 'Large battery pack to charge your phone on long trips', 'power', 6999, ['travel'], True),
 ('ali-7', 'Noise cancelling headphones H9', 'Over ear headphones that block traffic and office noise', 'audio', 14999, ['wireless', 'travel'], True),
 ('ali-8', 'Webcam 1080p C920', 'Clear HD camera for video calls and online classes', 'accessories', 7499, ['office'], False),
]
def pid(sku): return str(uuid.uuid5(uuid.NAMESPACE_URL, sku))      # same sku, same UUID: re-runs overwrite
def words(text): return re.findall(r'[a-z0-9-]+', text.lower())
AVG = sum(len(words(a[1] + ' ' + a[2])) for a in ali) / len(ali)
def bm25_doc(text, k1=1.2, b=0.75):           # term weights for a document; Qdrant multiplies in IDF itself
    t = words(text); tf = Counter(t); idx = {}
    for w, n in tf.items():
        i = int(hashlib.md5(w.encode()).hexdigest(), 16) % 2**31
        idx[i] = n * (k1 + 1) / (n + k1 * (1 - b + b * len(t) / AVG))
    return models.SparseVector(indices=list(idx), values=list(idx.values()))
def bm25_query(text):
    ids = sorted({int(hashlib.md5(w.encode()).hexdigest(), 16) % 2**31 for w in words(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))
points = [models.PointStruct(id=pid(sku), vector={'dense': embed(t + '. ' + d), 'bm25': bm25_doc(t + ' ' + d)},
          payload={'sku': sku, 'title': t, 'description': d, 'category': c, 'price': p, 'tags': g, 'in_stock': s})
          for sku, t, d, c, p, g, s in ali]
print(client.upsert('products', points))
print('count:', client.count('products').count)
client.set_payload('products', payload={'price': 2299}, points=[pid('ali-1')])   # change some keys only
got = client.retrieve('products', ids=[pid('ali-1'), pid('ali-99')], with_payload=['sku', 'price'])
print('retrieve:', [p.payload for p in got])
for bad, why in [(models.PointStruct(id='ali-9', vector={'dense': embed('x')}), 'string id'),
                 (models.PointStruct(id=9, vector={'dense': [0.1] * 128}), '128 numbers')]:
    try:
        client.upsert('products', [bad])
    except Exception as e:
        print(f'rejected {why}:', str(e).split('\n')[0].split(' for vector')[0])`;
const OUT_POINTS = String.raw`operation_id=0 status=<UpdateStatus.COMPLETED: 'completed'>
count: 8
retrieve: [{'sku': 'ali-1', 'price': 2299}]
rejected string id: Point id ali-9 is not a valid UUID
rejected 128 numbers: Wrong input: Vector dimension error: expected dim: 256, got 128`;
const PY_QUERY = String.raw`# 3. query_points: one API for every search; for Cosine and Dot a higher score is closer, for Euclid lower
res = client.query_points('products', query=embed('something quiet for typing at the office'), using='dense',
                          limit=3, with_payload=['title'])
for p in res.points:
    print(f"{p.payload['title']:31} score {p.score:.2f}")
print('score_threshold 0.5 ->', [p.payload['title'] for p in client.query_points('products',
      query=embed('something quiet for typing at the office'), using='dense', limit=5, score_threshold=0.5,
      with_payload=['title']).points])
batch = client.query_batch_points('products', requests=[
    models.QueryRequest(query=embed('charge my phone'), using='dense', limit=1, with_payload=['title']),
    models.QueryRequest(query=embed('video calls'), using='dense', limit=1, with_payload=['title'])])
print('batch ->', [r.points[0].payload['title'] for r in batch])
like = client.query_points('products', query=pid('ali-4'), using='dense', limit=2, with_payload=['title'])
print('similar to K30 (query by point id) ->', [p.payload['title'] for p in like.points])`;
const OUT_QUERY = String.raw`Wireless mouse M200             score 0.59
Slim keyboard K30               score 0.54
Noise cancelling headphones H9  score 0.40
score_threshold 0.5 -> ['Wireless mouse M200', 'Slim keyboard K30']
batch -> ['Power bank 20000mAh', 'Webcam 1080p C920']
similar to K30 (query by point id) -> ['Mechanical keyboard KB-1024', 'Wireless mouse M200']`;
const PY_FILTERS = String.raw`# 4. Filters: must (and), should (or), must_not (not), with match and range conditions on the payload
def titles(flt, limit=8):
    return [r.payload['title'].split()[-1] for r in client.scroll('products', scroll_filter=flt, limit=limit, with_payload=['title'])[0]]
F, C = models.Filter, models.FieldCondition
print('price < 5000 and in stock:', titles(F(must=[C(key='price', range=models.Range(lt=5000)), C(key='in_stock', match=models.MatchValue(value=True))])))
print('category any of power, audio:', titles(F(must=[C(key='category', match=models.MatchAny(any=['power', 'audio']))])))
print('tags has office:', titles(F(must=[C(key='tags', match=models.MatchValue(value='office'))])))
print('should audio or price >= 8000:', titles(F(should=[C(key='category', match=models.MatchValue(value='audio')), C(key='price', range=models.Range(gte=8000))])))
print('must_not accessories:', titles(F(must_not=[C(key='category', match=models.MatchValue(value='accessories'))])))
print('text has KB-1024:', titles(F(must=[C(key='description', match=models.MatchText(text='KB-1024'))])))
print('count keyboards:', client.count('products', count_filter=F(must=[C(key='category', match=models.MatchValue(value='keyboards'))])).count)
r = client.query_points('products', query=embed('quiet keyboard'), using='dense', limit=3, with_payload=['title'],
    query_filter=F(must=[C(key='in_stock', match=models.MatchValue(value=True)), C(key='category', match=models.MatchValue(value='keyboards'))]))
print('search + filter:', [(p.payload['title'], round(p.score, 2)) for p in r.points])
client.create_payload_index('products', 'category', field_schema=models.PayloadSchemaType.KEYWORD)   # on a server: speeds filters`;
const OUT_FILTERS = String.raw`price < 5000 and in stock: ['K30', 'M200', '65W']
category any of power, audio: ['H9', '20000mAh', '65W']
tags has office: ['C920', 'K30', 'M200']
should audio or price >= 8000: ['H9', 'KB-1024']
must_not accessories: ['K30', 'H9', '20000mAh', '65W', 'KB-1024']
text has KB-1024: ['KB-1024']
count keyboards: 2
search + filter: [('Slim keyboard K30', 0.8)]`;
const PY_SPARSE = String.raw`# 5. Sparse vectors for keywords: you send word weights, Qdrant's IDF modifier makes rare words count more
def short(points): return [p.payload['title'].split()[-1] for p in points]
for q in ['KB-1024', 'silent', 'battery']:
    r = client.query_points('products', query=bm25_query(q), using='bm25', limit=3, with_payload=['title'])
    print(f'bm25 {q!r:11}->', [(t, round(p.score, 2)) for t, p in zip(short(r.points), r.points)])`;
const OUT_SPARSE = String.raw`bm25 'KB-1024'  -> [('KB-1024', 2.53)]
bm25 'silent'   -> [('K30', 1.33), ('M200', 1.29)]
bm25 'battery'  -> [('20000mAh', 1.74)]`;
const PY_HYBRID = String.raw`# 6. Hybrid search: prefetch a dense and a sparse list, then fuse them in the same query
q = 'quiet KB-1024'
def prefetch(limit=5):
    return [models.Prefetch(query=embed(q), using='dense', limit=limit),
            models.Prefetch(query=bm25_query(q), using='bm25', limit=limit)]
dense = client.query_points('products', query=embed(q), using='dense', limit=3, with_payload=['title'])
print('dense alone :', short(dense.points))
for name, fq in [('RRF, k=2 (default)', models.FusionQuery(fusion=models.Fusion.RRF)),
                 ('RRF, k=60', models.RrfQuery(rrf=models.Rrf(k=60))),
                 ('DBSF', models.FusionQuery(fusion=models.Fusion.DBSF))]:
    r = client.query_points('products', prefetch=prefetch(), query=fq, limit=3, with_payload=['title'])
    print(f'{name:18}:', [(t, round(p.score, 4)) for t, p in zip(short(r.points), r.points)])`;
const OUT_HYBRID = String.raw`dense alone : ['M200', 'H9', 'K30']
RRF, k=2 (default): [('M200', 0.8333), ('KB-1024', 0.7), ('H9', 0.3333)]
RRF, k=60         : [('M200', 0.0331), ('KB-1024', 0.0325), ('H9', 0.0164)]
DBSF              : [('M200', 1.048), ('KB-1024', 1.0438), ('H9', 0.6465)]`;
const PY_TENANTS = String.raw`# 7. Multitenancy: one shared collection, a tenant field indexed with is_tenant, and a must filter on every read
client.create_collection('listings', vectors_config=models.VectorParams(size=256, distance=models.Distance.COSINE))
client.create_payload_index('listings', 'seller', field_schema=models.KeywordIndexParams(
    type=models.KeywordIndexType.KEYWORD, is_tenant=True))      # on a server: stores each seller's points together
rows = [('ali', 'Wireless mouse M200 for office'), ('ali', 'Slim keyboard K30'), ('sara', 'Silk scarf'),
        ('sara', 'Cotton shawl'), ('bilal', 'Cricket bat')]
client.upsert('listings', [models.PointStruct(id=n, vector=embed(t), payload={'seller': s, 'title': t})
                           for n, (s, t) in enumerate(rows, start=1)])
def search_for(seller, text):                                   # every read goes through this function
    f = models.Filter(must=[models.FieldCondition(key='seller', match=models.MatchValue(value=seller))])
    return [p.payload['title'] for p in client.query_points('listings', query=embed(text), query_filter=f,
            limit=2, with_payload=['title']).points]
print('ali  ->', search_for('ali', 'office mouse'))
print('sara ->', search_for('sara', 'office mouse'))
leak = client.query_points('listings', query=embed('office mouse'), limit=2, with_payload=['seller'])
print('no filter ->', [p.payload['seller'] for p in leak.points])
client.delete('listings', points_selector=models.FilterSelector(filter=models.Filter(must=[
    models.FieldCondition(key='seller', match=models.MatchValue(value='bilal'))])))
print('after deleting bilal:', client.count('listings').count)`;
const OUT_TENANTS = String.raw`ali  -> ['Wireless mouse M200 for office', 'Slim keyboard K30']
sara -> ['Cotton shawl', 'Silk scarf']
no filter -> ['ali', 'bilal']
after deleting bilal: 4`;
const PY_QUANT = String.raw`# 8. Quantization: smaller vectors in RAM, then rescore the best candidates with the originals.
#    Local mode accepts the config but searches exactly, so the effect is measured here in numpy.
client.create_collection('products-sq', vectors_config=models.VectorParams(size=256, distance=models.Distance.COSINE),
    quantization_config=models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99)))
print('local mode stores quantization_config:', client.get_collection('products-sq').config.quantization_config)   # a server keeps and uses it
rng = np.random.default_rng(0)
centers = rng.normal(size=(300, 256)); lab = rng.integers(0, 300, 20000)
X = (centers[lab] + 1.5 * rng.normal(size=(20000, 256))).astype('float32'); X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = (centers[rng.integers(0, 300, 100)] + 1.5 * rng.normal(size=(100, 256))).astype('float32'); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
true = np.argsort(-(Q @ X.T), axis=1)[:, :10]
def recall(scores, oversample=1):                   # pick candidates by the cheap scores, rescore them exactly
    cand = np.argsort(-scores, axis=1)[:, :10 * oversample]
    exact = np.take_along_axis(Q @ X.T, cand, axis=1)
    top = np.take_along_axis(cand, np.argsort(-exact, axis=1)[:, :10], axis=1)
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top, true)])
lo, hi = np.quantile(X, 0.005), np.quantile(X, 0.995)          # int8: 256 levels over the middle 99%
X8 = np.round((np.clip(X, lo, hi) - lo) / (hi - lo) * 255)
Xb = np.where(X > 0, 1.0, -1.0); Qb = np.where(Q > 0, 1.0, -1.0)  # binary: keep only the sign, 1 bit
print(f'scalar int8, no oversampling : recall@10 {recall(Q @ X8.T):.2f}')
print(f'scalar int8, oversampling 2  : recall@10 {recall(Q @ X8.T, 2):.2f}')
print(f'binary, no oversampling      : recall@10 {recall(Qb @ Xb.T):.2f}')
print(f'binary, oversampling 3       : recall@10 {recall(Qb @ Xb.T, 3):.2f}')
print(f'binary, oversampling 10      : recall@10 {recall(Qb @ Xb.T, 10):.2f}')
n, d = 10_000_000, 1536
print(f'{n:,} x {d}: float32 {n * d * 4 / 1e9:.2f} GB, int8 {n * d / 1e9:.2f} GB, binary {n * d / 8 / 1e9:.2f} GB')`;
const OUT_QUANT = String.raw`local mode stores quantization_config: None
scalar int8, no oversampling : recall@10 0.94
scalar int8, oversampling 2  : recall@10 1.00
binary, no oversampling      : recall@10 0.41
binary, oversampling 3       : recall@10 0.72
binary, oversampling 10      : recall@10 0.93
10,000,000 x 1536: float32 61.44 GB, int8 15.36 GB, binary 1.92 GB`;
const PY_ALIASES = String.raw`# 9. Working with data: scroll in pages, order by a field, group results, and swap collections behind an alias
page, nxt = client.scroll('products', limit=3, with_payload=['title'])
print('scroll page 1:', short(page), '| next offset given:', nxt is not None)
cheap = client.scroll('products', limit=3, order_by='price', with_payload=['title', 'price'])[0]
print('cheapest 3:', [(p.payload['title'].split()[-1], p.payload['price']) for p in cheap])
groups = client.query_points_groups('products', query=embed('office gear'), using='dense', group_by='category',
                                    limit=3, group_size=1, with_payload=['title'])
print('best per category:', [(g.id, g.hits[0].payload['title'].split()[-1]) for g in groups.groups])
client.update_collection_aliases(change_aliases_operations=[
    models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name='products', alias_name='shop-live'))])
print('search through alias:', short(client.query_points('shop-live', query=embed('power bank'), using='dense', limit=1,
      with_payload=['title']).points))
client.create_collection('products-v2', vectors_config={'dense': models.VectorParams(size=256, distance=models.Distance.COSINE)})
client.upsert('products-v2', [models.PointStruct(id=p.id, vector={'dense': p.vector['dense']}, payload=p.payload)
              for p in client.scroll('products', limit=100, with_vectors=['dense'])[0]])
client.update_collection_aliases(change_aliases_operations=[      # one call: readers move to v2 at once
    models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name='shop-live')),
    models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name='products-v2', alias_name='shop-live'))])
print('alias now points to:', [a.collection_name for a in client.get_aliases().aliases if a.alias_name == 'shop-live'])`;
const OUT_ALIASES = String.raw`scroll page 1: ['G7', 'C920', 'K30'] | next offset given: True
cheapest 3: [('M200', 2299), ('K30', 3499), ('65W', 4499)]
best per category: [('accessories', 'M200'), ('audio', 'H9'), ('keyboards', 'KB-1024')]
search through alias: ['20000mAh']
alias now points to: ['products-v2']`;
const PY_DEPLOY = String.raw`# 10. From local mode to a server: same client code, a URL instead of a path
try:
    client.create_snapshot('products')
except Exception as e:
    print('snapshot here:', str(e).split('.')[0])
try:
    QdrantClient(path='/tmp/l43/qdrant_data')                    # a second client on the same folder
except Exception as e:
    print('second local client:', str(e).split('. ')[0])
for where, how in [('local mode, notebooks and tests', "QdrantClient(path='./qdrant_data')"),
                   ('Docker: qdrant/qdrant, ports 6333 REST and 6334 gRPC', "QdrantClient(url='http://localhost:6333')"),
                   ('Qdrant Cloud', "QdrantClient(url='https://your-cluster-url', api_key='your-api-key')")]:
    print(f'{where:52} {how}')
cluster = dict(shard_number=6, replication_factor=2, write_consistency_factor=1)   # what you'd pass on a cluster
print('cluster settings:', cluster, '| read consistency per query: 1 (default), quorum, majority or all')
for name in [c.name for c in client.get_collections().collections]: client.delete_collection(name)
print('collections left:', client.get_collections().collections)
client.close()`;
const OUT_DEPLOY = String.raw`snapshot here: Snapshots are not supported in the local Qdrant
second local client: Storage folder /tmp/l43/qdrant_data is already accessed by another instance of Qdrant client
local mode, notebooks and tests                      QdrantClient(path='./qdrant_data')
Docker: qdrant/qdrant, ports 6333 REST and 6334 gRPC QdrantClient(url='http://localhost:6333')
Qdrant Cloud                                         QdrantClient(url='https://your-cluster-url', api_key='your-api-key')
cluster settings: {'shard_number': 6, 'replication_factor': 2, 'write_consistency_factor': 1} | read consistency per query: 1 (default), quorum, majority or all
collections left: []`;
const QDR_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Qdrant RRF uses zero-based ranks: 1 / (k + rank). A: dense rank 0, sparse rank 3. B: rank 1 in both.
for k in (2, 60):
    a = 1 / (k + 0) + 1 / (k + 3); b = 1 / (k + 1) + 1 / (k + 1)
    print(f'P1 k={k:2}: A {a:.4f}, B {b:.4f} -> {"A" if a > b else "B"} first')

# P2. 5,000,000 vectors of 768 numbers: float32, scalar int8 and 1-bit binary
n, d = 5_000_000, 768
print(f'P2 float32 {n * d * 4 / 1e9:.2f} GB, int8 {n * d / 1e9:.2f} GB, binary {n * d / 8 / 1e9:.2f} GB')

# P3. limit 20 with oversampling 3: how many candidates are rescored with the original vectors?
print(f'P3 {20 * 3} candidates rescored, 20 returned')

# P4. A Cosine collection stores (3, 4). What does it keep?
norm = math.hypot(3, 4)
print(f'P4 stored as ({3 / norm:.1f}, {4 / norm:.1f})')

# P5. Tiered multitenancy: promote tenants above about 20,000 points. Which of these get their own shard?
tenants = {'ali': 50_000, 'sara': 25_000, 'bilal': 8_000, 'hina': 400}
print('P5 promote:', [t for t, n in tenants.items() if n > 20_000])`;
const QDR_OUT_PRACTICE = String.raw`P1 k= 2: A 0.7000, B 0.6667 -> A first
P1 k=60: A 0.0325, B 0.0328 -> B first
P2 float32 15.36 GB, int8 3.84 GB, binary 0.48 GB
P3 60 candidates rescored, 20 returned
P4 stored as (0.6, 0.8)
P5 promote: ['ali', 'sara']`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['local mode and collections', PY_COLLECTION],
  ['points, ids and payloads', PY_POINTS],
  ['the Query API', PY_QUERY],
  ['filters', PY_FILTERS],
  ['sparse keyword vectors', PY_SPARSE],
  ['hybrid search with fusion', PY_HYBRID],
  ['multitenancy', PY_TENANTS],
  ['quantization', PY_QUANT],
  ['scroll, groups and aliases', PY_ALIASES],
  ['servers and clusters', PY_DEPLOY],
  ['practice: solutions', QDR_PY_PRACTICE],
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

const QDR_QA = [
  card('1. What is Qdrant, and how can you run it?', 'An open-source vector database written in Rust, with rich payload filtering. The Python client has a local mode that runs in-process, in memory or in a folder, for tests and notebooks (step 1). For real use you run the qdrant/qdrant Docker image (REST on port 6333, gRPC on 6334), a distributed cluster, or Qdrant Cloud; the same client code works, with a url and api_key instead of a path (step 10).'),
  card('2. What is a point, and what ids can it have?', 'A point is one record: an id, one or more vectors, and a JSON payload. The id must be an unsigned integer or a UUID; the string ali-9 was rejected (step 2). A common pattern is uuid5 of your own key, so re-running the load overwrites the same points. upsert inserts or replaces a whole point; set_payload changes only some payload keys.'),
  card('3. What are named vectors and sparse vectors?', 'A collection can hold several named vectors per point, each with its own size and distance, such as dense text and image vectors (step 1). Sparse vectors store only non-zero weights, for keyword search. With the IDF modifier you send word weights and Qdrant applies inverse document frequency from the collection, so rare words like KB-1024 count more (step 5).'),
  card('4. Which distances does Qdrant support, and how do you read scores?', 'Cosine, Dot, Euclid and Manhattan (step 1). For Cosine and Dot a higher score is closer; for Euclid and Manhattan a lower one is. With Cosine, Qdrant normalizes vectors when you upload them, so Cosine search is a dot product on unit vectors. score_threshold drops results below a cut-off (step 3).'),
  card('5. How do filters work, and why do payload indexes matter?', 'A Filter has must (all), should (at least one) and must_not (none) lists of conditions: match a value, match any of a list, a numeric or datetime range, full-text match, is_empty and more (step 4). On a server, create payload indexes on filtered fields before loading data: they speed up filtering, help the planner, and let HNSW build extra links so filtered search keeps its recall. Local mode ignores them.'),
  card('6. How does hybrid search work in Qdrant?', 'With the Query API: prefetch a dense search and a sparse search, then fuse them in the main query (step 6). RRF scores 1 / (k + rank) with zero-based ranks and k = 2 by default; k can be set, for example 60. DBSF normalizes each list’s scores using its mean and spread and adds them. For “quiet KB-1024”, dense alone missed KB-1024, and every fusion put it second. Each prefetch limit must cover the main limit plus offset.'),
  card('7. How do you build multitenancy in Qdrant?', 'Usually one shared collection, not one per tenant (step 7). Store the tenant id in the payload, create a keyword payload index with is_tenant true so Qdrant stores each tenant’s points together, and add a must filter on every query; without it we got another seller’s item. For a few large tenants use custom sharding with a shard per tenant, or tiered multitenancy: small tenants share a fallback shard and big ones (around 20,000 points) get promoted.'),
  card('8. What does quantization give you in Qdrant?', 'Smaller vectors in RAM with the originals kept for rescoring. Scalar int8 is 4 times smaller, usually with under 1 percent error. Binary is 32 times smaller and works best for high-dimensional models, with oversampling and rescoring; 1.5-bit and 2-bit sit between. Product quantization goes up to 64 times with more loss. In our numpy test at 256 dimensions, binary found 41 percent of the top 10, rising to 93 percent with oversampling 10 (step 8).'),
  card('9. What are aliases and why use them?', 'An alias is a second name pointing at a collection. Clients search the alias; when you rebuild with a new model or settings, fill a new collection and switch the alias in one call, so readers move with no downtime (step 9). Scroll pages through points, order_by sorts by a payload field, and query_points_groups returns the best hit per group.'),
  card('10. How do you run Qdrant in production?', 'A server or cluster, not local mode: local mode lets only one client open a folder and has no snapshots (step 10). Plan shard_number for scale and replication_factor for availability; write_consistency_factor (default 1) sets how many replicas must confirm a write, and read consistency can be 1, quorum, majority or all. HNSW defaults are m 16 and ef_construct 100. Size RAM by vectors and quantization (10 million 1536-number vectors are 61.44 GB as float32, 1.92 GB as binary), take snapshots, and measure recall.'),
];

const QDR_PRACTICE_CARDS = [
  card('P1. RRF', 'In Qdrant’s RRF (ranks start at 0), A is rank 0 in dense and rank 3 in sparse; B is rank 1 in both. Which wins with k = 2, and which with k = 60?'),
  card('P2. Memory', 'Estimate memory for 5,000,000 vectors of 768 numbers as float32, scalar int8 and 1-bit binary.'),
  card('P3. Oversampling', 'A query asks for limit 20 with oversampling 3 and rescoring. How many candidates are rescored with the original vectors?'),
  card('P4. Cosine storage', 'You upsert the vector (3, 4) into a Cosine collection. What does Qdrant store?'),
  card('P5. Tiered tenants', 'Tenants have 50,000, 25,000, 8,000 and 400 points. With a promotion threshold of about 20,000 points, which get their own shard?'),
  card('Say it out loud', 'In one minute: “Design semantic and keyword search for 2,000 small shops and 3 very large ones on Qdrant.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '13-qdrant',
  code,
  factsTitle: 'Qdrant',
  factsFoot: 'Qdrant is an open-source vector database written in Rust with rich payload filtering. Create a collection with named dense and sparse vectors, upsert points with integer or UUID ids, search with the Query API, filter with must, should and must_not, add keyword search with IDF-weighted sparse vectors, fuse with RRF or DBSF, share one collection between tenants, shrink memory with quantization and rescoring, swap collections behind aliases, and run a server or cluster.',
  steps: [
  {
    label: 'Collection',
    title: 'Local mode runs Qdrant inside Python; a collection has named vectors, each with a size and a distance',
    kind: 'Concept',
    body: [
      '<strong>Qdrant</strong> is an <strong>open-source vector database</strong> written in Rust, known for <strong>rich filtering</strong>. The Python client has a <strong>local mode</strong>: QdrantClient(path=...) or (\':memory:\') runs it inside your process for tests and notebooks. A server uses the same code with a URL (step 10).',
      'A collection can hold several <strong>named vectors</strong> per point. We made <strong>dense</strong>, 256 numbers compared with <strong>Cosine</strong>, and <strong>bm25</strong>, a <strong>sparse vector</strong> for keywords with the <strong>IDF modifier</strong> (step 5).',
      'Qdrant offers four distances: <strong>Cosine, Euclid, Dot and Manhattan</strong>. The HNSW index defaults are <strong>m 16</strong> links per node and <strong>ef_construct 100</strong>; below full_scan_threshold (10,000 KB) Qdrant just scans.',
    ],
    example: { title: 'Starting up', steps: [
      'pip install qdrant-client',
      'client = QdrantClient(path=\'./qdrant_data\')',
      'create_collection(name, vectors_config, ...)',
      'get_collection(name) to check it',
    ] },
    note: { title: 'In practice', text: 'Name your vectors even when you have one, so adding an image or sparse vector later needs no rebuild. The vector size must match your embedding model exactly.' },
    plain: [
      { term: 'local mode', means: 'Qdrant logic inside Python.', everyday: 'A practice pitch at home.', ai: 'QdrantClient(path=...).' },
      { term: 'named vectors', means: 'Several vectors per point.', everyday: 'A photo and a description per item.', ai: '{\'dense\': ..., \'bm25\': ...}.' },
      { term: 'sparse vector', means: 'Only non-zero word weights stored.', everyday: 'A list of keywords with scores.', ai: 'SparseVectorParams.' },
    ],
    lines: part(1),
    facts: [
      { label: 'dense', value: '256, Cosine' },
      { label: 'bm25', value: 'sparse, IDF', hot: true },
      { label: 'HNSW m', value: '16' },
      { label: 'ef_construct', value: '100' },
    ],
    view: () => row(
      table({ title: 'the products collection', cols: ['kind', 'compared by'],
        rows: [['dense, 256 numbers', 'Cosine'], ['sparse word weights', 'dot product, IDF']],
        lead: (i) => ['dense', 'bm25'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_COLLECTION, 'python', 'collection.py'), output(OUT_COLLECTION, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Points',
    title: 'Upsert points: an id that is a number or UUID, the vectors, and a JSON payload',
    kind: 'Step',
    body: [
      'A <strong>point</strong> is one record: an <strong>id</strong>, its <strong>vectors</strong> and a JSON <strong>payload</strong> with any fields you like. We upserted 8 products with a dense vector, keyword weights and a payload of title, category, price, tags and stock.',
      'The id must be an <strong>unsigned integer or a UUID</strong>: “ali-9” was rejected. We used <strong>uuid5 of the SKU</strong>, so the same product always gets the same id and a re-run overwrites it. A vector of 128 numbers was rejected too.',
      '<strong>upsert</strong> inserts or replaces the whole point. <strong>set_payload</strong> changed only the price of ali-1 to 2299. <strong>retrieve</strong> fetched points by id, skipped the missing one, and returned only the payload keys we asked for.',
    ],
    example: { title: 'Loading data', steps: [
      'id = uuid5 of your own key',
      'vector = {name: embedding}',
      'payload = your fields',
      'client.upsert(collection, points)',
    ] },
    note: { title: 'In practice', text: 'Upload in batches, or use upload_points for large loads. Keep payloads small and flat where you can, and put big text in your main database with only an id in Qdrant, unless you need it for filtering or full-text match.' },
    plain: [
      { term: 'point', means: 'One record: id, vectors, payload.', everyday: 'One product card.', ai: 'models.PointStruct.' },
      { term: 'payload', means: 'JSON fields stored with the point.', everyday: 'The label on a box.', ai: '{\'price\': 2499}.' },
      { term: 'uuid5', means: 'A fixed UUID made from a name.', everyday: 'A CNIC made from your details.', ai: 'uuid.uuid5(ns, sku).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Points', value: '8' },
      { label: 'Ids', value: 'integer or UUID', hot: true },
      { label: 'set_payload', value: 'price 2299' },
      { label: 'Rejected', value: 'string id, dim 128' },
    ],
    view: () => row(
      table({ title: 'what happened', cols: ['result'],
        rows: [['8 points'], ['price 2299, rest kept'], ['rejected'], ['rejected']],
        lead: (i) => ['upsert', 'set_payload ali-1', 'id “ali-9”', '128 numbers'][i], rowTone: (i) => (i > 1 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_POINTS, 'python', 'points.py'), output(OUT_POINTS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i > 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Query',
    title: 'query_points: one call for every kind of search; for Cosine a higher score is closer',
    kind: 'Step',
    body: [
      '<strong>query_points</strong> is Qdrant’s main search call. Pass the query vector and <strong>using</strong> to pick the named vector. “Something quiet for typing at the office” returned the mouse M200 at 0.59 and the keyboard K30 at 0.54.',
      'For <strong>Cosine and Dot, higher is closer</strong>; for Euclid and Manhattan, lower is. <strong>score_threshold 0.5</strong> kept only the two products above 0.5. <strong>with_payload</strong> chooses which fields come back.',
      'You can send <strong>several queries in one batch</strong>, and you can query with a <strong>point id</strong> instead of a vector: “similar to K30” returned KB-1024 and M200, leaving K30 itself out.',
    ],
    example: { title: 'One search', steps: [
      'query=embedding of the question',
      'using=\'dense\'',
      'limit=3, with_payload=[...]',
      'Read point.score and point.payload',
    ] },
    note: { title: 'In practice', text: 'Choose a score_threshold by testing real queries, because scores depend on the model. The Query API also handles recommendations (positive and negative examples), discovery and ordering, so learn it once.' },
    plain: [
      { term: 'query_points', means: 'Qdrant’s search call.', everyday: 'Asking the shopkeeper.', ai: 'client.query_points.' },
      { term: 'score_threshold', means: 'Drop results below a score.', everyday: 'Only shops rated 4 stars and up.', ai: 'score_threshold=0.5.' },
      { term: 'query by id', means: 'Use a stored point as the query.', everyday: '“More like this one.”', ai: 'query=point_id.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Top hit', value: 'M200, 0.59' },
      { label: 'Cosine', value: 'higher is closer', hot: true },
      { label: 'Threshold 0.5', value: '2 results' },
      { label: 'Like K30', value: 'KB-1024, M200' },
    ],
    view: () => row(
      table({ title: 'quiet, typing, office', cols: ['score'],
        rows: [['0.59'], ['0.54'], ['0.40']], lead: (i) => ['Wireless mouse M200', 'Slim keyboard K30', 'Headphones H9'][i], rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_QUERY, 'python', 'query.py'), output(OUT_QUERY, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Filters',
    title: 'Filters: must, should and must_not hold conditions on the payload, applied during the search',
    kind: 'Step',
    body: [
      'A <strong>Filter</strong> has three lists. <strong>must</strong>: every condition holds (and). <strong>should</strong>: at least one holds (or). <strong>must_not</strong>: none holds (not). Conditions include <strong>MatchValue</strong>, <strong>MatchAny</strong>, numeric and datetime <strong>Range</strong>, <strong>MatchText</strong> and is_empty.',
      'A MatchValue on a list field checks each element, so tags has office found three products. Filters work in <strong>scroll</strong> and <strong>count</strong> (no ranking) and in <strong>query_points</strong>: “quiet keyboard” with in stock and keyboards returned only K30, at 0.80.',
      'On a server, create a <strong>payload index</strong> on each field you filter, <strong>before</strong> loading data. It speeds up filtering and lets HNSW add links so filtered searches keep their recall. Local mode ignores payload indexes.',
    ],
    example: { title: 'Building a filter', steps: [
      'must=[price < 5000, in_stock true]',
      'should=[audio, price >= 8000]',
      'must_not=[accessories]',
      'query_filter=Filter(...)',
    ] },
    note: { title: 'In practice', text: 'Index types include keyword, integer, float, bool, geo, datetime, text and uuid. Qdrant’s planner uses the indexes to decide whether to search the graph with the filter or scan the matching points, which is why heavily filtered searches stay accurate.' },
    plain: [
      { term: 'must', means: 'All conditions hold.', everyday: 'In stock AND under budget.', ai: 'Filter(must=[...]).' },
      { term: 'should', means: 'At least one holds.', everyday: 'Red OR blue.', ai: 'Filter(should=[...]).' },
      { term: 'payload index', means: 'An index on a payload field.', everyday: 'A book’s index by topic.', ai: 'create_payload_index.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Under 5,000, in stock', value: '3 products' },
      { label: 'should', value: 'H9, KB-1024' },
      { label: 'Search + filter', value: 'K30, 0.80', hot: true },
      { label: 'Payload index', value: 'before loading' },
    ],
    view: () => row(
      table({ title: 'filters and matches', cols: ['matched'],
        rows: [['K30, M200, 65W charger'], ['C920, K30, M200'], ['H9, KB-1024'], ['5 products'], ['K30 only']],
        lead: (i) => ['must: < 5000, in stock', 'tags has office', 'should: audio or >= 8000', 'must_not accessories', 'search + keyboards in stock'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_FILTERS, 'python', 'filters.py'), output(OUT_FILTERS, { title: 'Output', tone: (i) => (i === 7 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Sparse',
    title: 'Sparse vectors for keyword search: you send word weights, Qdrant adds IDF so rare words count more',
    kind: 'Step',
    body: [
      'A <strong>sparse vector</strong> lists only the words a text contains, as index and weight pairs. We turned each word into an index with a hash and gave it a <strong>BM25 term weight</strong> from how often it appears and how long the text is.',
      'Because the field uses the <strong>IDF modifier</strong>, Qdrant multiplies in <strong>inverse document frequency</strong> from the collection: a word in few products counts more. “KB-1024” scored 2.53 on the one keyboard that has it; “battery” found only the power bank.',
      '“silent” found K30 and M200, because the text was lowercased first. This is <strong>exact word matching</strong>: great for codes, names and part numbers, but it knows no synonyms, which is why it is paired with dense search (step 6).',
    ],
    example: { title: 'Keyword vectors', steps: [
      'Split text into words',
      'Word → index (hash or vocabulary)',
      'Weight = BM25 term weight',
      'Qdrant multiplies by IDF',
    ] },
    note: { title: 'In practice', text: 'Instead of hashing words yourself, libraries such as FastEmbed produce BM25 or learned sparse vectors like SPLADE. Use the same tokenizer for documents and queries, or the indices will not line up.' },
    plain: [
      { term: 'term weight', means: 'How much a word counts in one text.', everyday: 'How often a word appears in an ad.', ai: 'bm25_doc().' },
      { term: 'IDF', means: 'Rare words count more.', everyday: 'A rare name is a stronger clue.', ai: 'Modifier.IDF.' },
      { term: 'sparse query', means: 'The query’s words with weight 1.', everyday: 'A list of words to look for.', ai: 'bm25_query().' },
    ],
    lines: part(5),
    facts: [
      { label: 'KB-1024', value: '2.53, one hit', hot: true },
      { label: 'silent', value: 'K30, M200' },
      { label: 'battery', value: 'power bank' },
      { label: 'IDF', value: 'applied by Qdrant' },
    ],
    view: () => row(
      table({ title: 'keyword searches', cols: ['found', 'score'],
        rows: [['KB-1024', '2.53'], ['K30, M200', '1.33, 1.29'], ['power bank', '1.74']],
        lead: (i) => ['KB-1024', 'silent', 'battery'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_SPARSE, 'python', 'sparse.py'), output(OUT_SPARSE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Hybrid',
    title: 'Hybrid search: prefetch a dense list and a sparse list, then fuse them with RRF or DBSF',
    kind: 'Step',
    body: [
      'The Query API runs <strong>prefetch</strong> queries first and then the main query on their results. For hybrid search, prefetch a <strong>dense</strong> and a <strong>sparse</strong> search, and make the main query a <strong>fusion</strong>. For “quiet KB-1024”, dense alone returned M200, H9 and K30, missing KB-1024.',
      '<strong>RRF</strong> adds 1 / (k + rank) for each list, with <strong>ranks starting at 0</strong> and <strong>k = 2 by default</strong>. M200 was rank 0 in dense and rank 1 in sparse: 1/2 + 1/3 = 0.8333. KB-1024 came second. With <strong>k = 60</strong>, the order was the same with smaller scores.',
      '<strong>DBSF</strong> keeps the raw scores and normalizes each list by its mean and spread before adding them. It also put KB-1024 second, very close behind M200 at 1.0438 against 1.048.',
    ],
    example: { title: 'Hybrid query', steps: [
      'Prefetch dense, limit 5',
      'Prefetch sparse, limit 5',
      'query=FusionQuery(RRF) or RrfQuery(k)',
      'Each prefetch limit ≥ limit + offset',
    ] },
    note: { title: 'In practice', text: 'Start with RRF; a small k lets the top ranks dominate, a large k evens them out. Prefetch can also be nested, for example a fast binary-quantized search for 100 candidates, then a full-precision or multi-vector rerank on those.' },
    plain: [
      { term: 'prefetch', means: 'Searches that run before the main query.', everyday: 'Shortlisting before the final pick.', ai: 'models.Prefetch.' },
      { term: 'RRF', means: 'Fuse by ranks: 1 / (k + rank).', everyday: 'Adding up race positions.', ai: 'Fusion.RRF, k = 2.' },
      { term: 'DBSF', means: 'Fuse normalized scores.', everyday: 'Grading on a curve, then adding.', ai: 'Fusion.DBSF.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Dense alone', value: 'no KB-1024' },
      { label: 'RRF k', value: '2 by default', hot: true },
      { label: 'Ranks start', value: 'at 0' },
      { label: 'Every fusion', value: 'KB-1024 second' },
    ],
    view: () => row(
      table({ title: 'quiet KB-1024', cols: ['first', 'second'],
        rows: [['M200', 'H9'], ['M200, 0.8333', 'KB-1024, 0.7'], ['M200, 0.0331', 'KB-1024, 0.0325'], ['M200, 1.048', 'KB-1024, 1.0438']],
        lead: (i) => ['dense alone', 'RRF k=2', 'RRF k=60', 'DBSF'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_HYBRID, 'python', 'hybrid.py'), output(OUT_HYBRID, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Tenants',
    title: 'Multitenancy: one shared collection, a tenant field indexed with is_tenant, and a filter on every read',
    kind: 'Step',
    body: [
      'Qdrant recommends <strong>one shared collection</strong> rather than one per tenant. Store the tenant id in the payload and create a keyword <strong>payload index with is_tenant true</strong>, so a server keeps each tenant’s points together and reads them faster.',
      'Send every read through <strong>one function</strong> that adds a must filter on seller. The ali and sara searches each returned only their own items. Without the filter, the top 2 came from <strong>ali and bilal</strong>. Deleting a seller is a delete with a filter.',
      'For a few <strong>large tenants</strong>, custom sharding gives each its own shard. <strong>Tiered multitenancy</strong> keeps small tenants in a shared fallback shard and promotes big ones, around 20,000 points, to their own shard.',
    ],
    example: { title: 'Pick a design', steps: [
      'Many small tenants: payload + is_tenant',
      'Few big tenants: a shard each',
      'Mixed: tiered, promote at about 20,000',
      'Strict isolation, few tenants: collections',
    ] },
    note: { title: 'In practice', text: 'Qdrant Cloud allows 1,000 collections per cluster by default, so a collection per tenant does not scale far. With BM25 or IDF sparse vectors, IDF statistics are shard-wide by default; newer versions can scope them to one tenant.' },
    plain: [
      { term: 'is_tenant', means: 'Marks the field that names the tenant.', everyday: 'Each shop’s own shelf in a warehouse.', ai: 'KeywordIndexParams(is_tenant=True).' },
      { term: 'shard', means: 'A slice of a collection on a node.', everyday: 'One branch of a bank.', ai: 'shard_key per tenant.' },
      { term: 'tiered', means: 'Small share, big get their own.', everyday: 'A shared office, then your own floor.', ai: 'fallback shard.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Design', value: 'one shared collection' },
      { label: 'With filter', value: 'own items only' },
      { label: 'Without filter', value: 'ali and bilal', hot: true },
      { label: 'Promote at', value: 'about 20,000 points' },
    ],
    view: () => row(
      table({ title: 'multitenancy designs', cols: ['best for'],
        rows: [['many small tenants'], ['few large tenants'], ['a mix of both'], ['few, strict isolation']],
        lead: (i) => ['payload + is_tenant', 'custom shard per tenant', 'tiered', 'collection per tenant'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_TENANTS, 'python', 'tenants.py'), output(OUT_TENANTS, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i < 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Quantization',
    title: 'Quantization: keep small vectors in RAM, then rescore the best candidates with the originals',
    kind: 'Step',
    body: [
      '<strong>Scalar int8</strong> stores each number in 1 byte, <strong>4 times smaller</strong>. <strong>Binary</strong> keeps only the sign, 1 bit, <strong>32 times smaller</strong>; 1.5-bit and 2-bit versions sit in between. <strong>Product</strong> quantization goes up to 64 times with more loss. Qdrant keeps the originals for <strong>rescoring</strong>.',
      'Local mode dropped the config and searches exactly, so we measured in numpy on 20,000 vectors of 256 numbers. int8 found <strong>94 percent</strong> of the true top 10, and <strong>all of it</strong> with oversampling 2. Binary found only <strong>41 percent</strong>, then 72 with oversampling 3 and <strong>93</strong> with 10.',
      '<strong>Oversampling</strong> picks extra candidates with the small vectors: limit 10 with oversampling 3 rescores 30. Binary works best on <strong>high-dimensional</strong> models; Qdrant’s docs report about 0.98 recall for 1536-number OpenAI embeddings. 10 million of those are 61.44 GB as float32 and 1.92 GB as binary.',
    ],
    example: { title: 'Choosing', steps: [
      'Safe default: scalar int8',
      'Big model, tight RAM: binary + rescore',
      'Raise oversampling until recall is fine',
      'Measure against exact search',
    ] },
    note: { title: 'In practice', text: 'A common setup keeps the quantized vectors in RAM and the originals on disk, so searches are fast and rescoring reads only a few originals. Rescoring is on by default for binary; set oversampling per query in the search params.' },
    plain: [
      { term: 'scalar int8', means: 'Each number in 1 byte.', everyday: 'Rounding to whole rupees.', ai: 'ScalarQuantization, 4x.' },
      { term: 'binary', means: 'Only the sign, 1 bit.', everyday: 'Yes or no for each question.', ai: 'BinaryQuantization, 32x.' },
      { term: 'oversampling', means: 'Extra candidates before rescoring.', everyday: 'Shortlisting 30 to pick 10.', ai: 'oversampling=3.' },
    ],
    lines: part(8),
    facts: [
      { label: 'int8', value: '0.94, then 1.00' },
      { label: 'binary', value: '0.41' },
      { label: 'binary, ×10', value: '0.93', hot: true },
      { label: '10M × 1536', value: '61.44 → 1.92 GB' },
    ],
    view: () => row(
      table({ title: '20,000 × 256, recall@10', cols: ['no oversampling', 'with oversampling'],
        rows: [['0.94', '1.00 (×2)'], ['0.41', '0.72 (×3), 0.93 (×10)']],
        lead: (i) => ['scalar int8, 4x', 'binary, 32x'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_QUANT, 'python', 'quantization.py'), output(OUT_QUANT, { title: 'Output', tone: (i) => (i === 2 || i === 5 ? 'keep' : i === 3 ? 'drop' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Aliases',
    title: 'Scroll, order and group results, and swap a rebuilt collection in behind an alias',
    kind: 'Step',
    body: [
      '<strong>scroll</strong> pages through points with a filter and no ranking, and returns the offset for the next page. <strong>order_by</strong> sorts by a payload field: the cheapest three were M200, K30 and the charger.',
      '<strong>query_points_groups</strong> returns the best hit per value of a field: one product each from accessories, audio and keyboards, instead of several similar ones.',
      'An <strong>alias</strong> is a second name for a collection. The app searches “shop-live”. To re-embed with a new model, fill products-v2, then <strong>delete and create the alias in one call</strong>, and every reader moves to v2 at once, with no downtime.',
    ],
    example: { title: 'Zero-downtime rebuild', steps: [
      'App reads the alias',
      'Build products-v2 next to it',
      'Switch the alias in one call',
      'Delete the old collection later',
    ] },
    note: { title: 'In practice', text: 'Use aliases from the first day, even with one collection, so a later rebuild needs no code change. order_by needs a payload index on that field on a server.' },
    plain: [
      { term: 'scroll', means: 'Page through points without ranking.', everyday: 'Flipping through a catalogue.', ai: 'client.scroll.' },
      { term: 'group_by', means: 'Best hit per group.', everyday: 'One top pick per aisle.', ai: 'query_points_groups.' },
      { term: 'alias', means: 'A second name for a collection.', everyday: 'A shop sign you can move.', ai: 'update_collection_aliases.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Cheapest', value: 'M200, 2299' },
      { label: 'Groups', value: '3 categories' },
      { label: 'Alias', value: 'shop-live → v2', hot: true },
      { label: 'Downtime', value: 'none' },
    ],
    view: () => row(
      table({ title: 'alias switch', cols: ['shop-live points to'],
        rows: [['products'], ['products (v2 being filled)'], ['products-v2']],
        lead: (i) => ['before', 'during rebuild', 'after one call'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_ALIASES, 'python', 'aliases.py'), output(OUT_ALIASES, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Deploy',
    title: 'From local mode to a server and a cluster: shards, replicas and consistency',
    kind: 'Step',
    body: [
      'Local mode has limits: <strong>no snapshots</strong>, and <strong>only one client</strong> can open a folder; a second one was refused. For a real app, run the <strong>qdrant/qdrant</strong> Docker image (REST on 6333, gRPC on 6334) or use <strong>Qdrant Cloud</strong>; only the URL and API key change.',
      'A <strong>cluster</strong> splits a collection into <strong>shards</strong> (shard_number) spread over nodes, and copies each shard <strong>replication_factor</strong> times. <strong>write_consistency_factor</strong>, 1 by default, sets how many replicas must confirm a write.',
      'Reads can ask for consistency per query: <strong>1</strong> (the default), <strong>quorum</strong>, <strong>majority</strong> or <strong>all</strong>. Snapshots back up a collection and can restore or move it to another cluster.',
    ],
    example: { title: 'Growing up', steps: [
      'Tests: local mode',
      'One app: Docker with a volume',
      'Scale and failover: a cluster',
      'No ops: Qdrant Cloud',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: points with ids, named dense and sparse vectors and JSON payloads, the Query API for search, filters with must, should and must_not backed by payload indexes created first, hybrid search with prefetch and RRF (k = 2, ranks from 0) or DBSF, one shared collection with is_tenant for many tenants, quantization with oversampling and rescoring for memory, aliases for zero-downtime rebuilds, and shards plus replicas for scale. Then compare: Qdrant for filtering-heavy search, Milvus for very large scale, pgvector to stay inside Postgres.' },
    plain: [
      { term: 'shard', means: 'A slice of a collection.', everyday: 'One shelf of a large library.', ai: 'shard_number.' },
      { term: 'replica', means: 'A copy of a shard on another node.', everyday: 'A spare key with a neighbour.', ai: 'replication_factor.' },
      { term: 'snapshot', means: 'A backup of a collection.', everyday: 'A photo of your files.', ai: 'create_snapshot (server).' },
    ],
    lines: part(10),
    facts: [
      { label: 'Local snapshots', value: 'not supported' },
      { label: 'Ports', value: '6333 REST, 6334 gRPC' },
      { label: 'Write consistency', value: '1 by default', hot: true },
      { label: 'Read options', value: '1, quorum, majority, all' },
    ],
    view: () => row(
      col(
        table({ title: 'where Qdrant runs', cols: ['for'],
          rows: [['tests, notebooks'], ['one app'], ['scale and failover'], ['managed service']], lead: (i) => ['local mode', 'Docker server', 'cluster', 'Qdrant Cloud'][i] }),
        callout('Name your vectors, use integer or UUID ids, search with query_points, index payload fields before loading, fuse dense and sparse with RRF or DBSF, share one collection with is_tenant and a filter on every read, quantize and rescore to save memory, read through an alias, and use shards and replicas when you outgrow one node.', 'hot'),
      ),
      col(codeBox(PY_DEPLOY, 'python', 'deploy.py'), output(OUT_DEPLOY, { title: 'Output', tone: (i) => (i < 2 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Qdrant',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 5, 6, 7 and 8 come up most: filters and payload indexes, hybrid search with RRF, multitenancy, and quantization. Be ready to explain why Qdrant does well on filtered search.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a search service you would build on Qdrant: named vectors, the payload fields you index, hybrid search with fusion, how you separate tenants, which quantization you use and how you checked recall, aliases for rebuilds, and the cluster settings.' },
    view: () => row(col(...QDR_QA.slice(0, 5)), col(...QDR_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is RRF with zero-based ranks; 2 is memory; 3 is oversampling; 4 is cosine storage; 5 is tiered tenants.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Install qdrant-client and build product or notes search in local mode: named dense and sparse vectors, payload filters, hybrid search with RRF, a tenant field with a filter on every read, and an alias. Then run the qdrant/qdrant Docker image, point the same code at it, add payload indexes and scalar quantization, and measure recall against exact search.' },
    lines: part(11),
    view: () => row(
      col(...QDR_PRACTICE_CARDS),
      col(
        codeBox(QDR_PY_PRACTICE, 'python', 'practice.py'),
        output(QDR_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
