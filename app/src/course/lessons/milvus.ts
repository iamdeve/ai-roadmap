// 13 · Milvus: an open-source vector database built for very large collections.
// Milvus Lite, schemas with typed fields and a dynamic field, inserting, upserting
// and getting by primary key, vector search with metrics, batch, range and paged
// search, filter expressions, IVF and how nlist and nprobe trade recall for speed,
// full-text search with the BM25 function and hybrid search with RRF and weighted
// rankers, multi-tenancy with a partition key, memory sizing with quantized
// indexes and replicas, consistency levels, grouping, load and release, and
// deployment from Lite to Zilliz Cloud.
//
// The code runs on Milvus Lite (milvus-lite 3.2.2, pymilvus 3.0.5, Python 3.13),
// the real Milvus engine in one local process. Lite has no cluster, so the
// architecture, replicas and consistency levels are explained and sized, not
// shown live; on this small data it also returned exact results for every index
// setting, so the recall numbers in step 5 come from a small IVF written in numpy.
// embed() stands in for a real embedding model (hashed words, a tiny synonym
// list and letter triples). Defaults and limits are from Milvus's docs (December
// 2026). Every output below was printed by running the code. Snippets share a
// session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SCHEMA = String.raw`import re, hashlib, logging, os, shutil
import numpy as np
from pymilvus import MilvusClient, DataType, Function, FunctionType
logging.getLogger('pymilvus').setLevel(logging.CRITICAL)      # the client also logs errors; the snippets print them
# embed() stands in for a real embedding model (this machine cannot download one): hashed words, a tiny
# synonym list and letter triples, 256 numbers, unit length. Swap in any real model with the same interface.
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
shutil.rmtree('/tmp/l41/milvus_demo.db', ignore_errors=True)

# 1. Milvus Lite runs inside Python from a local file; a schema lists typed fields, then indexes are built per field
client = MilvusClient('/tmp/l41/milvus_demo.db')        # real server: MilvusClient(uri='http://localhost:19530', token=...)
schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)   # dynamic: extra keys are kept too
schema.add_field('id', DataType.VARCHAR, is_primary=True, max_length=32)
schema.add_field('title', DataType.VARCHAR, max_length=200)
schema.add_field('description', DataType.VARCHAR, max_length=1000, enable_analyzer=True)   # tokenized for BM25
schema.add_field('category', DataType.VARCHAR, max_length=32)
schema.add_field('price', DataType.DOUBLE)
schema.add_field('in_stock', DataType.BOOL)
schema.add_field('tags', DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=8, max_length=20)
schema.add_field('vec', DataType.FLOAT_VECTOR, dim=256)                          # dense vector from embed()
schema.add_field('sparse', DataType.SPARSE_FLOAT_VECTOR)                         # filled by the BM25 function
schema.add_function(Function(name='desc_bm25', function_type=FunctionType.BM25,
                             input_field_names=['description'], output_field_names=['sparse']))
idx = client.prepare_index_params()
idx.add_index('vec', index_type='HNSW', metric_type='COSINE', params={'M': 16, 'efConstruction': 200})
idx.add_index('sparse', index_type='SPARSE_INVERTED_INDEX', metric_type='BM25')
client.create_collection('products', schema=schema, index_params=idx)
info = client.describe_collection('products')
for f in info['fields']: print(f"{f['name']:<12}", f['type'].name, f['params'] or '')
print('dynamic field:', info['enable_dynamic_field'], '| functions:', [fn['name'] for fn in info['functions']])
for name in ('vec', 'sparse'):
    d = client.describe_index('products', name); print('index on', name, '->', d['index_type'], d['metric_type'])`;
const OUT_SCHEMA = String.raw`id           VARCHAR {'max_length': 32}
title        VARCHAR {'max_length': 200}
description  VARCHAR {'max_length': 1000, 'enable_analyzer': 'true'}
category     VARCHAR {'max_length': 32}
price        DOUBLE 
in_stock     BOOL 
tags         ARRAY {'max_capacity': 8}
vec          FLOAT_VECTOR {'dim': 256}
sparse       SPARSE_FLOAT_VECTOR 
dynamic field: True | functions: ['desc_bm25']
index on vec -> HNSW COSINE
index on sparse -> SPARSE_INVERTED_INDEX BM25`;
const PY_INSERT = String.raw`# 2. Insert rows (you send the vector; Milvus fills sparse), get by primary key, upsert, and see what is rejected
ali = [
 {'id': 'ali-1', 'title': 'Wireless mouse M200', 'description': 'Quiet wireless mouse with silent clicks for office work', 'category': 'accessories', 'price': 2499.0, 'tags': ['wireless', 'office'], 'in_stock': True},
 {'id': 'ali-2', 'title': 'Gaming mouse G7', 'description': 'Fast wired gaming mouse with RGB lights and 7 buttons', 'category': 'accessories', 'price': 5999.0, 'tags': ['gaming'], 'in_stock': True},
 {'id': 'ali-3', 'title': 'Mechanical keyboard KB-1024', 'description': 'Loud clicky mechanical keyboard KB-1024 with blue switches', 'category': 'keyboards', 'price': 8999.0, 'tags': ['gaming', 'mechanical'], 'in_stock': False},
 {'id': 'ali-4', 'title': 'Slim keyboard K30', 'description': 'Silent low profile keyboard for typing at night', 'category': 'keyboards', 'price': 3499.0, 'tags': ['office', 'wireless'], 'in_stock': True},
 {'id': 'ali-5', 'title': 'USB-C charger 65W', 'description': 'Fast charger for laptop and phone with USB-C cable', 'category': 'power', 'price': 4499.0, 'tags': ['travel'], 'in_stock': True},
 {'id': 'ali-6', 'title': 'Power bank 20000mAh', 'description': 'Large battery pack to charge your phone on long trips', 'category': 'power', 'price': 6999.0, 'tags': ['travel'], 'in_stock': True},
 {'id': 'ali-7', 'title': 'Noise cancelling headphones H9', 'description': 'Over ear headphones that block traffic and office noise', 'category': 'audio', 'price': 14999.0, 'tags': ['wireless', 'travel'], 'in_stock': True, 'warranty_months': 24},
 {'id': 'ali-8', 'title': 'Webcam 1080p C920', 'description': 'Clear HD camera for video calls and online classes', 'category': 'accessories', 'price': 7499.0, 'tags': ['office'], 'in_stock': False},
]
rows = [dict(p, vec=embed(p['title'] + '. ' + p['description'])) for p in ali]
print(client.insert('products', rows))
client.upsert('products', [dict(rows[0], price=2299.0)])                     # same id: the whole row is replaced
got = client.get('products', ids=['ali-1', 'ali-7', 'ali-99'], output_fields=['title', 'price', 'warranty_months'])
for g in got: print(g)
print(client.query('products', filter='', output_fields=['count(*)'])[0])
for bad in ({'id': 'ali-9', 'title': 'Mouse pad', 'vec': [0.1, 0.2, 0.3]},
            dict(rows[0], id='ali-10', vec=[0.0] * 128)):
    try:
        client.insert('products', [bad])
    except Exception as e:
        print('rejected:', e.message.replace(chr(96), "'"))`;
const OUT_INSERT = String.raw`{'insert_count': 8, 'ids': ['ali-1', 'ali-2', 'ali-3', 'ali-4', 'ali-5', 'ali-6', 'ali-7', 'ali-8']}
{'id': 'ali-1', 'title': 'Wireless mouse M200', 'price': 2299.0}
{'id': 'ali-7', 'title': 'Noise cancelling headphones H9', 'price': 14999.0, 'warranty_months': 24}
{'count(*)': 8}
rejected: Insert missed an field 'description' to collection without set nullable==true or set default_value
rejected: vector field 'vec' expected dim 256, got 128`;
const PY_SEARCH = String.raw`# 3. Vector search: embed the query with the SAME model, search one vector field, read distances the right way
q = embed('something quiet for typing at the office')
res = client.search('products', data=[q], anns_field='vec', limit=3, output_fields=['title', 'price'],
                    search_params={'metric_type': 'COSINE', 'params': {'ef': 64}})      # ef: how wide HNSW looks
for hit in res[0]:
    print(f"{hit['entity']['title']:<31} score {hit['distance']:.2f}")
two = client.search('products', data=[embed('charge my phone on a trip'), embed('video calls for class')],
                    anns_field='vec', limit=1, output_fields=['title'])                 # many queries, one call
print('batch of 2 queries ->', [r[0]['entity']['title'] for r in two])
near = client.search('products', data=[embed('charge my phone on a trip')], anns_field='vec', limit=8,
                     output_fields=['title'], search_params={'params': {'radius': 0.3, 'range_filter': 1.0}})
print('range search, cosine 0.3 to 1.0:', [(h['entity']['title'], round(h['distance'], 2)) for h in near[0]])
page2 = client.search('products', data=[q], anns_field='vec', limit=2, offset=2, output_fields=['title'])
print('offset 2, limit 2 ->', [h['entity']['title'] for h in page2[0]])`;
const OUT_SEARCH = String.raw`Wireless mouse M200             score 0.59
Slim keyboard K30               score 0.54
Noise cancelling headphones H9  score 0.40
batch of 2 queries -> ['Power bank 20000mAh', 'Webcam 1080p C920']
range search, cosine 0.3 to 1.0: [('Power bank 20000mAh', 0.82), ('USB-C charger 65W', 0.44)]
offset 2, limit 2 -> ['Noise cancelling headphones H9', 'Mechanical keyboard KB-1024']`;
const PY_FILTERS = String.raw`# 4. Filter expressions: one string, used by query() alone or by search() before ranking
def titles(rows): return [r['title'] for r in rows]
print('under 5,000 and in stock:', titles(client.query('products', filter='price < 5000 and in_stock == true', output_fields=['title'])))
print('category in [...]:', titles(client.query('products', filter='category in ["audio", "power"]', output_fields=['title'])))
print('tags has office:', titles(client.query('products', filter='ARRAY_CONTAINS(tags, "office")', output_fields=['title'])))
print('has wireless AND travel:', titles(client.query('products', filter='ARRAY_CONTAINS_ALL(tags, ["wireless", "travel"])', output_fields=['title'])))
print('title starts with Slim:', titles(client.query('products', filter='title like "Slim%"', output_fields=['title'])))
print('dynamic field:', titles(client.query('products', filter='warranty_months >= 12', output_fields=['title'])))
res = client.search('products', data=[embed('quiet keyboard for typing')], anns_field='vec', limit=2,
                    filter='in_stock == true and category == "keyboards"', output_fields=['title'])
print('search + filter:', [(h['entity']['title'], round(h['distance'], 2)) for h in res[0]])
print('count of keyboards:', client.query('products', filter='category == "keyboards"', output_fields=['count(*)'])[0]['count(*)'])`;
const OUT_FILTERS = String.raw`under 5,000 and in stock: ['Wireless mouse M200', 'Slim keyboard K30', 'USB-C charger 65W']
category in [...]: ['USB-C charger 65W', 'Power bank 20000mAh', 'Noise cancelling headphones H9']
tags has office: ['Wireless mouse M200', 'Slim keyboard K30', 'Webcam 1080p C920']
has wireless AND travel: ['Noise cancelling headphones H9']
title starts with Slim: ['Slim keyboard K30']
dynamic field: ['Noise cancelling headphones H9']
search + filter: [('Slim keyboard K30', 0.85)]
count of keyboards: 2`;
const PY_IVF = String.raw`# 5. Index types: what IVF_FLAT does inside (nlist clusters, search nprobe of them), shown with numpy
rng = np.random.default_rng(0)
topics = rng.normal(size=(300, 64))                               # real embeddings form clumps of related items
X = (topics[rng.integers(0, 300, 20_000)] + 1.0 * rng.normal(size=(20_000, 64))).astype('float32')
Q = (topics[rng.integers(0, 300, 100)] + 1.0 * rng.normal(size=(100, 64))).astype('float32')
def top10(q, cand): return cand[np.argsort(((X[cand] - q) ** 2).sum(1))[:10]]
exact = [top10(q, np.arange(len(X))) for q in Q]                  # FLAT: compare with every vector
nlist = 128
cent = X[rng.choice(len(X), nlist, replace=False)]
for _ in range(8):                                                  # k-means: the "training" step of IVF
    assign = np.argmin(((X[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
    cent = np.stack([X[assign == c].mean(0) if (assign == c).any() else cent[c] for c in range(nlist)])
lists = [np.where(assign == c)[0] for c in range(nlist)]
for nprobe in (1, 4, 16, 64):
    hits, scanned = 0, 0
    for q, truth in zip(Q, exact):
        near = np.argsort(((cent - q) ** 2).sum(1))[:nprobe]       # visit only the nprobe closest clusters
        cand = np.concatenate([lists[c] for c in near]); scanned += len(cand)
        hits += len(set(top10(q, cand)) & set(truth))
    print(f'IVF nlist {nlist}, nprobe {nprobe:>2}: recall@10 {hits / 1000:.2f}, scanned {scanned / len(Q) / len(X):.1%} of vectors')
s = MilvusClient.create_schema(auto_id=False); s.add_field('id', DataType.INT64, is_primary=True); s.add_field('v', DataType.FLOAT_VECTOR, dim=64)
ip = client.prepare_index_params(); ip.add_index('v', index_type='IVF_FLAT', metric_type='L2', params={'nlist': 128})
client.create_collection('random64', schema=s, index_params=ip)
client.insert('random64', [{'id': i, 'v': X[i].tolist()} for i in range(len(X))])
# Small data: Milvus Lite gave exact results for every setting here, so measure recall on your real server.
r = client.search('random64', data=Q[:20].tolist(), anns_field='v', limit=10, search_params={'params': {'nprobe': 1}})
print('Milvus Lite, IVF_FLAT nprobe 1: recall@10', np.mean([len({h['id'] for h in r[i]} & set(exact[i])) / 10 for i in range(20)]))`;
const OUT_IVF = String.raw`IVF nlist 128, nprobe  1: recall@10 0.84, scanned 1.0% of vectors
IVF nlist 128, nprobe  4: recall@10 0.93, scanned 4.8% of vectors
IVF nlist 128, nprobe 16: recall@10 0.98, scanned 19.2% of vectors
IVF nlist 128, nprobe 64: recall@10 1.00, scanned 67.1% of vectors
Milvus Lite, IVF_FLAT nprobe 1: recall@10 1.0`;
const PY_HYBRID = String.raw`# 6. Full-text search with the BM25 function, then hybrid search: one request per field, fused by a ranker
from pymilvus import AnnSearchRequest, RRFRanker, WeightedRanker
def show(res): return [h['entity']['title'].split()[-1] for h in res[0]]
print('BM25 "KB-1024"     :', show(client.search('products', data=['KB-1024'], anns_field='sparse', limit=2, output_fields=['title'])))
print('BM25 "silent"      :', show(client.search('products', data=['silent'], anns_field='sparse', limit=3, output_fields=['title'])))
print('vector "KB-1024"   :', show(client.search('products', data=[embed('KB-1024')], anns_field='vec', limit=2, output_fields=['title'])))
text = 'quiet keyboard KB-1024'
dense = AnnSearchRequest(data=[embed(text)], anns_field='vec', param={'params': {'ef': 64}}, limit=5)
sparse = AnnSearchRequest(data=[text], anns_field='sparse', param={}, limit=5)
print('dense alone        :', show(client.search('products', data=[embed(text)], anns_field='vec', limit=3, output_fields=['title'])))
for label, ranker in (('RRF k=60', RRFRanker(60)), ('weighted 0.7/0.3', WeightedRanker(0.7, 0.3)), ('weighted 0.1/0.9', WeightedRanker(0.1, 0.9))):
    res = client.hybrid_search('products', reqs=[dense, sparse], ranker=ranker, limit=3, output_fields=['title'])
    print(f'{label:<19}:', [(h['entity']['title'].split()[-1], round(h['distance'], 4)) for h in res[0]])`;
const OUT_HYBRID = String.raw`BM25 "KB-1024"     : ['KB-1024']
BM25 "silent"      : ['K30', 'M200']
vector "KB-1024"   : ['KB-1024', 'H9']
dense alone        : ['K30', 'KB-1024', 'M200']
RRF k=60           : [('KB-1024', 0.0325), ('K30', 0.0323), ('M200', 0.032)]
weighted 0.7/0.3   : [('KB-1024', 0.8286), ('K30', 0.7935), ('M200', 0.672)]
weighted 0.1/0.9   : [('KB-1024', 0.8662), ('M200', 0.6782), ('K30', 0.6253)]`;
const PY_TENANTS = String.raw`# 7. Multi-tenancy with a partition key: Milvus hashes each seller into one of the partitions it made
s = MilvusClient.create_schema(auto_id=True)
s.add_field('pk', DataType.INT64, is_primary=True)                                 # auto_id: Milvus makes the ids
s.add_field('seller', DataType.VARCHAR, max_length=32, is_partition_key=True)
s.add_field('title', DataType.VARCHAR, max_length=200)
s.add_field('vec', DataType.FLOAT_VECTOR, dim=256)
ip = client.prepare_index_params(); ip.add_index('vec', index_type='HNSW', metric_type='COSINE')
client.create_collection('listings', schema=s, index_params=ip)
items = [('ali', 'Wireless mouse M200'), ('ali', 'Slim keyboard K30'), ('sara', 'Silk scarf'), ('sara', 'Cotton shawl'), ('bilal', 'Cricket bat')]
r = client.insert('listings', [{'seller': who, 'title': t, 'vec': embed(t)} for who, t in items])
print('inserted', r['insert_count'], 'rows; Milvus made', len(r['ids']), 'ids')
parts = [p for p in client.list_partitions('listings') if p != '_default']
print('partitions made for the key:', len(parts))
for who in ('ali', 'sara'):
    res = client.search('listings', data=[embed('something soft to wear')], anns_field='vec', limit=2,
                        filter=f'seller == "{who}"', output_fields=['title'])
    print(who, '->', [h['entity']['title'] for h in res[0]])
leak = client.search('listings', data=[embed('something soft to wear')], anns_field='vec', limit=2, output_fields=['seller', 'title'])
print('no seller filter ->', [(h['entity']['seller'], h['entity']['title']) for h in leak[0]])
d = client.delete('listings', filter='seller == "bilal"')
print('deleted for bilal:', len(d), 'row; left:', client.query('listings', filter='', output_fields=['count(*)'])[0]['count(*)'])`;
const OUT_TENANTS = String.raw`inserted 5 rows; Milvus made 5 ids
partitions made for the key: 16
ali -> ['Wireless mouse M200', 'Slim keyboard K30']
sara -> ['Silk scarf', 'Cotton shawl']
no seller filter -> [('bilal', 'Cricket bat'), ('ali', 'Wireless mouse M200')]
deleted for bilal: 1 row; left: 4`;
const PY_MEMORY = String.raw`# 8. Memory: what a loaded collection costs, and what quantized index types save (arithmetic)
def gb(x): return f'{x / 1e9:.2f} GB'
n, d = 10_000_000, 768
print('raw float32 vectors   :', gb(n * d * 4), '(FLAT, IVF_FLAT and HNSW keep these; HNSW adds graph links)')
print('IVF_SQ8 (1 byte each) :', gb(n * d * 1))
m = 96                                                         # IVF_PQ: 96 sub-vectors of 8 numbers, 1 byte code each
print(f'IVF_PQ m={m}, nbits 8  :', gb(n * m), f'({d * 4 // m}x smaller)')
print('BIN vectors, 1 bit each:', gb(n * d / 8))
for replicas in (1, 2):                                        # load(replica_number=2): two in-memory copies
    print(f'IVF_SQ8 with {replicas} replica(s): {gb(n * d * replicas)}')
print('our 8 products, 256 dims:', 8 * 256 * 4, 'bytes of raw vectors')`;
const OUT_MEMORY = String.raw`raw float32 vectors   : 30.72 GB (FLAT, IVF_FLAT and HNSW keep these; HNSW adds graph links)
IVF_SQ8 (1 byte each) : 7.68 GB
IVF_PQ m=96, nbits 8  : 0.96 GB (32x smaller)
BIN vectors, 1 bit each: 0.96 GB
IVF_SQ8 with 1 replica(s): 7.68 GB
IVF_SQ8 with 2 replica(s): 15.36 GB
our 8 products, 256 dims: 8192 bytes of raw vectors`;
const PY_CONSISTENCY = String.raw`# 9. Changes and consistency: upsert, delete, and how fresh each read must be (a per-request setting)
pro = dict(rows[3], id='ali-11', title='Slim keyboard K30 Pro with backlight', price=3999.0)
pro['vec'] = embed(pro['title'] + '. ' + pro['description'])
client.insert('products', [pro])
for level in ('Strong', 'Session', 'Bounded', 'Eventually'):
    got = client.search('products', data=[embed('slim keyboard with backlight')], anns_field='vec', limit=1,
                        output_fields=['title'], consistency_level=level)
    print(f'{level:<10} read right after insert ->', got[0][0]['id'])
print('Lite reports level:', client.describe_collection('products')['consistency_level_name'], '(one process, so every read is fresh)')
print('upsert:', client.upsert('products', [dict(pro, price=3799.0)])['upsert_count'], 'row replaced')
print('delete by id:', client.delete('products', ids=['ali-11']))
print('delete by filter:', client.delete('products', filter='in_stock == false and price > 8000'))
print('rows now:', client.query('products', filter='', output_fields=['count(*)'], consistency_level='Strong')[0]['count(*)'])`;
const OUT_CONSISTENCY = String.raw`Strong     read right after insert -> ali-11
Session    read right after insert -> ali-11
Bounded    read right after insert -> ali-11
Eventually read right after insert -> ali-11
Lite reports level: Strong (one process, so every read is fresh)
upsert: 1 row replaced
delete by id: ['ali-11']
delete by filter: ['ali-3']
rows now: 7`;
const PY_DEPLOY = String.raw`# 10. Group results, load and release, and the same code against Lite, a server or Zilliz Cloud
res = client.search('products', data=[embed('something for office work')], anns_field='vec', limit=3,
                    group_by_field='category', output_fields=['title', 'category'])      # best hit per category
print('one per category:', [(h['entity']['category'], h['entity']['title']) for h in res[0]])
print('load state:', client.get_load_state('products')['state'].name)
client.release_collection('products')                                   # frees query-node memory on a server
print('after release:', client.get_load_state('products')['state'].name)
client.load_collection('products')                                      # a server also takes replica_number=...
print('after load:', client.get_load_state('products')['state'].name)
targets = {'Milvus Lite (a file, for notebooks and tests)': "MilvusClient('./milvus_demo.db')",
           'Standalone (one Docker container)': "MilvusClient(uri='http://localhost:19530', token='root:Milvus')",
           'Distributed (Kubernetes)': "MilvusClient(uri='http://milvus.your-company:19530', token='user:password')",
           'Zilliz Cloud (managed)': "MilvusClient(uri='https://your-endpoint.zillizcloud.com', token='your-api-key')"}
for where, how in targets.items(): print(f'{where:<46} {how}')
for name in client.list_collections(): client.drop_collection(name)
print('collections left:', client.list_collections()); client.close()`;
const OUT_DEPLOY = String.raw`one per category: [('accessories', 'Wireless mouse M200'), ('audio', 'Noise cancelling headphones H9'), ('keyboards', 'Slim keyboard K30')]
load state: Loaded
after release: NotLoad
after load: Loaded
Milvus Lite (a file, for notebooks and tests)  MilvusClient('./milvus_demo.db')
Standalone (one Docker container)              MilvusClient(uri='http://localhost:19530', token='root:Milvus')
Distributed (Kubernetes)                       MilvusClient(uri='http://milvus.your-company:19530', token='user:password')
Zilliz Cloud (managed)                         MilvusClient(uri='https://your-endpoint.zillizcloud.com', token='your-api-key')
collections left: []`;
const MLV_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. IVF: 1,000,000 vectors, nlist 1,024, nprobe 16. Vectors a cluster on average, vectors scanned, share scanned
per = 1_000_000 / 1024
print(f'P1 {per:.0f} a cluster; nprobe 16 scans about {16 * per:,.0f} vectors ({16 / 1024:.2%})')

# P2. RRF (k = 60, ranks from 1). A: dense 1st, sparse 5th. B: dense 3rd, sparse 2nd
a = 1 / (60 + 1) + 1 / (60 + 5); b = 1 / (60 + 3) + 1 / (60 + 2)
print(f'P2 A {a:.5f}, B {b:.5f} -> {"A" if a > b else "B"} first')

# P3. 50,000,000 vectors of 1,024 dims: float32, IVF_SQ8, IVF_PQ with m = 128, and IVF_SQ8 loaded with 2 replicas
n, d = 50_000_000, 1024
print(f'P3 float32 {n * d * 4 / 1e9:.1f} GB; SQ8 {n * d / 1e9:.1f} GB; PQ {n * 128 / 1e9:.1f} GB; SQ8 x2 replicas {2 * n * d / 1e9:.1f} GB')

# P4. Which multi-tenancy levels can hold 300 tenants, and 2,000,000? (database 64, collection 65,536, partition 1,024, key: millions)
limits = {'database': 64, 'collection': 65_536, 'partition': 1024, 'partition key': math.inf}
for t in (300, 2_000_000):
    print(f'P4 {t:,} tenants ->', [k for k, v in limits.items() if t <= v])

# P5. Partition key with 16 partitions and 1,000 sellers: sellers a partition, share of data a seller-filtered search reads
print(f'P5 about {1000 / 16:.1f} sellers a partition; a search for one seller reads about {1 / 16:.2%} of the data')`;
const MLV_OUT_PRACTICE = String.raw`P1 977 a cluster; nprobe 16 scans about 15,625 vectors (1.56%)
P2 A 0.03178, B 0.03200 -> B first
P3 float32 204.8 GB; SQ8 51.2 GB; PQ 6.4 GB; SQ8 x2 replicas 102.4 GB
P4 300 tenants -> ['collection', 'partition', 'partition key']
P4 2,000,000 tenants -> ['partition key']
P5 about 62.5 sellers a partition; a search for one seller reads about 6.25% of the data`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['Milvus Lite and the schema', PY_SCHEMA],
  ['insert, get, upsert', PY_INSERT],
  ['vector search', PY_SEARCH],
  ['filter expressions', PY_FILTERS],
  ['IVF: nlist and nprobe', PY_IVF],
  ['BM25 and hybrid search', PY_HYBRID],
  ['partition key tenants', PY_TENANTS],
  ['memory sizing', PY_MEMORY],
  ['changes and consistency', PY_CONSISTENCY],
  ['grouping, load, deployment', PY_DEPLOY],
  ['practice: solutions', MLV_PY_PRACTICE],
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

const MLV_QA = [
  card('1. What is Milvus, and how can you run it?', 'An open-source vector database built for very large collections, billions of vectors. Milvus Lite runs inside Python from a local file, for notebooks and tests (step 1). Standalone runs on one machine with Docker. Distributed runs on Kubernetes with separate, scalable parts. Zilliz Cloud is the managed service. The same MilvusClient code works against all of them; only the uri and token change (step 10).'),
  card('2. Describe the Milvus architecture.', 'Stateless proxies take client requests and merge results. A coordinator manages the cluster and schedules work. Worker nodes do the work: streaming nodes handle fresh writes (growing segments), query nodes load sealed segments and serve searches, and data nodes compact data and build indexes. Storage is etcd for metadata, object storage such as S3 or MinIO for data and index files, and a write-ahead log such as Woodpecker, Pulsar or Kafka. Because compute and storage are separate, you scale query nodes for more searches and data nodes for more indexing.'),
  card('3. How is a Milvus collection defined?', 'With a schema of typed fields: a primary key (INT64 or VARCHAR, or auto_id), scalar fields (VARCHAR with max_length, DOUBLE, BOOL, ARRAY, JSON), one or more vector fields with a fixed dim, and optionally a dynamic field that keeps extra keys (step 1). Each vector field gets an index and a metric. Inserts must match the schema: a missing required field or a wrong dimension is rejected (step 2).'),
  card('4. Which metric would you use, and how do you read the score?', 'COSINE for most text embeddings, IP when vectors are already normalized or the model was trained for dot product, L2 for distances in raw space; HAMMING or JACCARD for binary vectors, BM25 for full-text. The result field is called distance, but for COSINE and IP higher means closer, while for L2 lower means closer (step 3). Range search uses radius and range_filter in the metric’s direction.'),
  card('5. Explain IVF_FLAT and the nlist and nprobe parameters.', 'IVF clusters the vectors with k-means into nlist groups. A search checks only the nprobe clusters whose centres are closest to the query, so it scans a small part of the data (step 5: 1.0 percent of vectors for nprobe 1). A larger nprobe raises recall but costs time: our numpy run went from 0.84 to 0.98 recall as nprobe went from 1 to 16. Defaults are nlist 128 and nprobe 8. IVF_SQ8 and IVF_PQ store compressed codes instead of full vectors to save memory.'),
  card('6. HNSW, IVF or DISKANN?', 'HNSW: high recall and low latency, but all vectors plus graph links sit in memory; tune M, efConstruction and ef. IVF_FLAT: simpler and quicker to build, tune nlist and nprobe. IVF_SQ8 or IVF_PQ: when memory is tight and a small recall loss is fine (step 8: PQ is 32 times smaller). DISKANN: keeps most data on SSD for collections too big for memory. FLAT: exact, for small data or to measure recall. AUTOINDEX lets Milvus choose.'),
  card('7. How do you do hybrid search in Milvus?', 'Add a VARCHAR field with enable_analyzer, a SPARSE_FLOAT_VECTOR field and a BM25 function, and Milvus builds the keyword vectors for you (steps 1 and 6). Then hybrid_search sends one AnnSearchRequest per vector field and fuses them with a ranker: RRFRanker adds 1 / (k + rank) with ranks from 1, so only positions matter; WeightedRanker normalizes scores and weights each request. KB-1024 is a code only BM25 is sure to match.'),
  card('8. How do you build multi-tenancy in Milvus?', 'Four levels (step 7). Database per tenant: strongest isolation, 64 by default. Collection per tenant: up to 65,536. Partition per tenant: up to 1,024 per collection. Partition key: millions of tenants; Milvus hashes the key into partitions, 16 by default, and a filter on the key searches only the matching partitions. Isolation is weaker there, and a search without the filter sees every tenant, so always add it in your code.'),
  card('9. What consistency levels does Milvus offer?', 'Strong reads the latest data but waits for it. Bounded staleness, the default, allows a short lag for faster reads. Session lets a client see its own writes. Eventually is fastest and gives no ordering guarantee (step 9). They work through a guarantee timestamp: a query node waits until all data before that time is visible. You can set the level on the collection and override it per search or query. Deletes and upserts are logged and applied; compaction later cleans up deleted rows.'),
  card('10. How do you size and operate Milvus?', 'Estimate memory from the vectors: 10 million 768-dimension float32 vectors are 30.72 GB before graph links, 7.68 GB with IVF_SQ8, and in-memory replicas multiply it (step 8). A collection must be loaded into query nodes before search; release it to free memory (step 10). Scale query nodes for search traffic and data nodes for indexing, keep indexes on the fields you filter, and measure recall against FLAT before going live.'),
];

const MLV_PRACTICE_CARDS = [
  card('P1. IVF scan', 'You index 1,000,000 vectors with IVF, nlist 1,024. How many vectors in an average cluster, and about how many does a search with nprobe 16 scan?'),
  card('P2. RRF', 'With RRF (k = 60, ranks from 1), A is 1st in the dense list and 5th in the sparse list; B is 3rd and 2nd. Which ranks first?'),
  card('P3. Memory', 'Estimate memory for 50,000,000 vectors of 1,024 dimensions as float32, as IVF_SQ8, as IVF_PQ with m = 128, and as IVF_SQ8 loaded with 2 replicas.'),
  card('P4. Tenancy levels', 'Which multi-tenancy levels can hold 300 tenants, and which can hold 2,000,000?'),
  card('P5. Partition key', 'A partition key spreads 1,000 sellers over 16 partitions evenly. About how many sellers share a partition, and what share of the data does a search for one seller read?'),
  card('Say it out loud', 'In one minute: “We have 50 million product images from 10,000 shops. Design visual search on Milvus.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '13-milvus',
  code,
  factsTitle: 'Milvus',
  factsFoot: 'Milvus is an open-source vector database built for very large collections. Define a typed schema, pick an index and metric per vector field, filter with expressions, add BM25 for hybrid search, isolate tenants with a partition key, size memory by index type and replicas, choose a consistency level per request, and move the same code from Milvus Lite to a server or Zilliz Cloud.',
  steps: [
  {
    label: 'Schema',
    title: 'Milvus Lite runs from a local file; a schema lists typed fields and each vector field gets an index',
    kind: 'Concept',
    body: [
      '<strong>Milvus</strong> is an <strong>open-source vector database</strong> designed for very large collections. <strong>Milvus Lite</strong> is the same engine inside your Python process, saved to a local file: ideal for notebooks and tests. The same <strong>MilvusClient</strong> code later points at a server.',
      'A collection has a <strong>schema</strong> of typed fields: a primary key, VARCHAR fields with a max_length, DOUBLE, BOOL, an ARRAY of tags, a 256-number <strong>FLOAT_VECTOR</strong> and a <strong>SPARSE_FLOAT_VECTOR</strong>. With <strong>enable_dynamic_field</strong>, extra keys you send are kept too.',
      'Each vector field gets its own <strong>index and metric</strong>: HNSW with COSINE for the dense vector, a sparse inverted index with BM25 for the keyword vector. The <strong>BM25 function</strong> fills the sparse field from the description by itself (step 6).',
    ],
    example: { title: 'Setting up', steps: [
      'client = MilvusClient(\'./demo.db\')',
      'create_schema, then add_field for each field',
      'prepare_index_params, add_index per vector',
      'create_collection(name, schema, index_params)',
    ] },
    note: { title: 'In practice', text: 'Set max_length on VARCHAR fields to what you really need, and decide the vector dim up front: it cannot change later. Older code used the ORM style (connections.connect, Collection, FieldSchema); MilvusClient is the simpler current API.' },
    plain: [
      { term: 'Milvus Lite', means: 'Milvus inside Python, stored in a file.', everyday: 'A practice pitch in your backyard.', ai: 'MilvusClient(\'./demo.db\').' },
      { term: 'schema', means: 'The list of fields and their types.', everyday: 'A form with fixed boxes.', ai: 'create_schema, add_field.' },
      { term: 'dynamic field', means: 'Keeps keys not in the schema.', everyday: 'A notes box at the bottom of a form.', ai: 'enable_dynamic_field=True.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Fields', value: '9' },
      { label: 'Dense index', value: 'HNSW, COSINE', hot: true },
      { label: 'Sparse index', value: 'BM25' },
      { label: 'Dynamic field', value: 'on' },
    ],
    view: () => row(
      table({ title: 'the products schema', cols: ['type'],
        rows: [['VARCHAR, primary key'], ['VARCHAR, analyzed'], ['DOUBLE, BOOL, ARRAY'], ['FLOAT_VECTOR, dim 256'], ['SPARSE_FLOAT_VECTOR']],
        lead: (i) => ['id', 'description', 'price, in_stock, tags', 'vec', 'sparse'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_SCHEMA, 'python', 'schema.py'), output(OUT_SCHEMA, { title: 'Output', tone: (i) => (i === 7 ? 'keep' : i === 10 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Insert',
    title: 'Insert rows with your own vectors, get by primary key, upsert, and see what is rejected',
    kind: 'Step',
    body: [
      'Milvus stores vectors; <strong>you make them</strong> with your embedding model. We embedded title and description for each product and inserted 8 rows. The sparse BM25 field was filled by Milvus.',
      '<strong>upsert</strong> replaced ali-1 with a new price, 2299.0, and the count stayed at 8. <strong>get</strong> fetches rows by primary key and skips ids that do not exist. warranty_months is not in the schema, but the <strong>dynamic field</strong> kept it.',
      'The schema is strict. A row without the required description was rejected, and so was a vector with 128 numbers instead of 256.',
    ],
    example: { title: 'Loading data', steps: [
      'Embed each row with your model',
      'client.insert(collection, rows)',
      'Fix a row: client.upsert',
      'Read back: client.get(ids=...)',
    ] },
    note: { title: 'In practice', text: 'Insert in batches of a few thousand rows, use your own ids so re-runs upsert instead of duplicating, and make fields nullable or give them a default_value when data can be missing. Upsert rewrites the whole row, so send every field.' },
    plain: [
      { term: 'primary key', means: 'The unique id of a row.', everyday: 'A CNIC number.', ai: 'is_primary=True.' },
      { term: 'upsert', means: 'Insert, or replace if the id exists.', everyday: 'Saving a contact again with a new number.', ai: 'client.upsert.' },
      { term: 'get', means: 'Fetch rows by primary key.', everyday: 'Pulling a file by its number.', ai: 'client.get(ids=[...]).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Inserted', value: '8' },
      { label: 'ali-1 after upsert', value: '2299.0', hot: true },
      { label: 'Dynamic key', value: 'warranty_months kept' },
      { label: 'Rejected', value: 'missing field, dim 128' },
    ],
    view: () => row(
      table({ title: 'what happened', cols: ['result'],
        rows: [['8 rows'], ['price 2299.0'], ['kept, 24'], ['rejected'], ['rejected']],
        lead: (i) => ['insert', 'upsert ali-1', 'warranty_months', 'no description', 'dim 128'][i], rowTone: (i) => (i === 1 ? 'keep' : i > 2 ? 'drop' : '') }),
      col(codeBox(PY_INSERT, 'python', 'insert.py'), output(OUT_INSERT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i > 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Search',
    title: 'Vector search: embed the query with the same model and read the score in the metric’s direction',
    kind: 'Step',
    body: [
      'Embed the query with the <strong>same model</strong>, then <strong>search</strong> one vector field. “Something quiet for typing at the office” found the Wireless mouse M200 at 0.59 and the Slim keyboard K30 at 0.54. ef sets how widely HNSW looks.',
      'The result field is called <strong>distance</strong>, but its direction depends on the metric: for <strong>COSINE and IP, higher is closer</strong>; for <strong>L2, lower is closer</strong>. Mixing these up is a classic bug when you set thresholds.',
      'You can send <strong>several queries in one call</strong> (2 here), page with <strong>offset</strong>, or run a <strong>range search</strong> with radius and range_filter: cosine from 0.3 to 1.0 returned the power bank (0.82) and the charger (0.44).',
    ],
    example: { title: 'One search', steps: [
      'q = embed(query)',
      'client.search(data=[q], anns_field=\'vec\')',
      'limit, output_fields, search_params',
      'Read hits: id, distance, entity',
    ] },
    note: { title: 'In practice', text: 'Ask only for output_fields you need. Deep pages with a big offset are slow; for exports use query or search iterators instead. Choose range thresholds by testing real queries, since scores depend on the model.' },
    plain: [
      { term: 'anns_field', means: 'Which vector field to search.', everyday: 'Search by label or by photo.', ai: 'anns_field=\'vec\'.' },
      { term: 'metric', means: 'How closeness is measured.', everyday: 'Kilometres or a match percentage.', ai: 'COSINE, IP, L2.' },
      { term: 'range search', means: 'All hits inside a score band.', everyday: 'Shops within 5 km.', ai: 'radius, range_filter.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Top hit', value: 'M200, 0.59' },
      { label: 'COSINE', value: 'higher is closer', hot: true },
      { label: 'Batch', value: '2 queries, 1 call' },
      { label: 'Range 0.3 to 1.0', value: '2 hits' },
    ],
    view: () => row(
      table({ title: 'quiet, typing, office', cols: ['cosine'],
        rows: [['0.59'], ['0.54'], ['0.40']], lead: (i) => ['Wireless mouse M200', 'Slim keyboard K30', 'Headphones H9'][i], rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_SEARCH, 'python', 'search.py'), output(OUT_SEARCH, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Filters',
    title: 'Filter expressions: one string used by query() alone or by search() before ranking',
    kind: 'Step',
    body: [
      'Milvus filters are <strong>boolean expressions</strong> in a string: price &lt; 5000 and in_stock == true, category in [...], title like "Slim%". The same string works in <strong>query</strong> (rows that match, no vector) and in <strong>search</strong>.',
      'Arrays have their own functions: <strong>ARRAY_CONTAINS</strong> for one value and <strong>ARRAY_CONTAINS_ALL</strong> for all of them; only the headphones have both wireless and travel. Keys in the <strong>dynamic field</strong> can be filtered too: warranty_months &gt;= 12.',
      'In search, the filter is applied <strong>before</strong> ranking: “quiet keyboard” with in stock and keyboards returned only K30 (0.85). <strong>count(*)</strong> as an output field counts matching rows: 2 keyboards.',
    ],
    example: { title: 'Expression parts', steps: [
      'Compare: ==, !=, <, >=',
      'Lists: in [...], like "Slim%"',
      'Arrays: ARRAY_CONTAINS(tags, "x")',
      'Join with and, or, not',
    ] },
    note: { title: 'In practice', text: 'Add a scalar index (INVERTED, for example) to fields you filter often. Wrap string values in double quotes inside the expression, and never paste user input straight into it; check or escape it first. Servers also support filter templates with filter_params, which Milvus Lite rejected.' },
    plain: [
      { term: 'filter expression', means: 'A rule written as a string.', everyday: 'A WHERE clause in SQL.', ai: 'price < 5000 and in_stock == true.' },
      { term: 'query', means: 'Rows that match, no similarity.', everyday: 'Listing all red shirts.', ai: 'client.query(filter=...).' },
      { term: 'ARRAY_CONTAINS', means: 'An array holds a value.', everyday: 'This bag has a pen in it.', ai: 'ARRAY_CONTAINS(tags, "office").' },
    ],
    lines: part(4),
    facts: [
      { label: 'Under 5,000, in stock', value: '3 products' },
      { label: 'Both tags', value: 'headphones' },
      { label: 'Search + filter', value: 'K30, 0.85', hot: true },
      { label: 'count(*)', value: '2 keyboards' },
    ],
    view: () => row(
      table({ title: 'expressions and matches', cols: ['matched'],
        rows: [['M200, K30, charger'], ['M200, K30, C920'], ['H9'], ['H9'], ['K30 only']],
        lead: (i) => ['price < 5000 and in stock', 'ARRAY_CONTAINS office', 'ARRAY_CONTAINS_ALL', 'warranty_months >= 12', 'search + keyboards in stock'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_FILTERS, 'python', 'filters.py'), output(OUT_FILTERS, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'IVF',
    title: 'Index types: IVF splits vectors into nlist clusters and searches only nprobe of them',
    kind: 'Step',
    body: [
      '<strong>FLAT</strong> compares the query with every vector: exact but slow at scale. <strong>IVF_FLAT</strong> first runs <strong>k-means</strong> to split the vectors into <strong>nlist</strong> clusters. A search visits only the <strong>nprobe</strong> clusters whose centres are nearest the query.',
      'We built this in numpy on 20,000 vectors with nlist 128. nprobe 1 read only <strong>1.0 percent</strong> of the vectors and found 84 percent of the true top 10. nprobe 16 read 19.2 percent for 98 percent recall; nprobe 64 read 67.1 percent for 100 percent. That is the <strong>speed versus recall</strong> trade-off.',
      'Milvus’s defaults are nlist 128 and nprobe 8. On this small set Milvus Lite returned exact results even with nprobe 1, so measure recall on your real server and data, comparing against FLAT.',
    ],
    example: { title: 'IVF in four moves', steps: [
      'k-means: nlist centres',
      'Each vector joins its nearest centre',
      'Query: find the nprobe nearest centres',
      'Scan only those clusters',
    ] },
    note: { title: 'In practice', text: 'Larger nlist makes smaller clusters and a slower build; larger nprobe raises recall and latency. HNSW usually gives better recall for the same speed but uses more memory; IVF_SQ8 and IVF_PQ shrink memory (step 8); DISKANN keeps most data on SSD. AUTOINDEX lets Milvus pick.' },
    plain: [
      { term: 'nlist', means: 'How many clusters IVF makes.', everyday: 'How many sections a library has.', ai: 'params={\'nlist\': 128}.' },
      { term: 'nprobe', means: 'How many clusters a search visits.', everyday: 'How many sections you walk through.', ai: 'search_params nprobe.' },
      { term: 'recall@10', means: 'Share of the true top 10 found.', everyday: 'Finding 8 of the 10 best shops.', ai: 'Compare with FLAT.' },
    ],
    lines: part(5),
    facts: [
      { label: 'nprobe 1', value: '0.84 recall, 1.0% read' },
      { label: 'nprobe 16', value: '0.98 recall, 19.2% read', hot: true },
      { label: 'nprobe 64', value: '1.00 recall, 67.1% read' },
      { label: 'Defaults', value: 'nlist 128, nprobe 8' },
    ],
    view: () => row(
      table({ title: 'IVF, nlist 128, 20,000 vectors', cols: ['recall@10', 'vectors read'],
        rows: [['0.84', '1.0%'], ['0.93', '4.8%'], ['0.98', '19.2%'], ['1.00', '67.1%']],
        lead: (i) => ['nprobe 1', 'nprobe 4', 'nprobe 16', 'nprobe 64'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_IVF, 'python', 'ivf.py'), output(OUT_IVF, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Hybrid',
    title: 'Full-text search with the BM25 function, then hybrid search fused by a ranker',
    kind: 'Step',
    body: [
      'The <strong>BM25 function</strong> turns analyzed text into a sparse vector on insert and turns your query text into one on search, so you send plain text to the sparse field. BM25 found KB-1024 by its code, and “silent” in the K30 and M200 descriptions.',
      '<strong>hybrid_search</strong> sends one <strong>AnnSearchRequest</strong> per vector field and fuses the lists with a <strong>ranker</strong>. For “quiet keyboard KB-1024” the dense search alone put K30 first; fused with BM25, KB-1024 came first.',
      '<strong>RRFRanker(60)</strong> adds 1 / (60 + rank), counting ranks from 1, so only positions matter: KB-1024 scored 1/62 + 1/61 = 0.0325. <strong>WeightedRanker</strong> normalizes each request’s scores and weights them: 0.1/0.9 moved M200 ahead of K30.',
    ],
    example: { title: 'Hybrid in Milvus', steps: [
      'Analyzed VARCHAR + sparse field + BM25 function',
      'One AnnSearchRequest per field',
      'RRFRanker or WeightedRanker',
      'client.hybrid_search(reqs, ranker)',
    ] },
    note: { title: 'In practice', text: 'Start with RRF because it does not care that BM25 and cosine scores live on different scales. Use WeightedRanker when you have tested which signal matters more for your users. You can also add more requests, such as an image vector, to the same hybrid search.' },
    plain: [
      { term: 'BM25 function', means: 'Milvus makes keyword vectors from text.', everyday: 'An index at the back of a book.', ai: 'FunctionType.BM25.' },
      { term: 'AnnSearchRequest', means: 'One search on one vector field.', everyday: 'Asking one judge.', ai: 'AnnSearchRequest(data, anns_field).' },
      { term: 'ranker', means: 'Merges several result lists.', everyday: 'Adding up the judges’ votes.', ai: 'RRFRanker, WeightedRanker.' },
    ],
    lines: part(6),
    facts: [
      { label: 'BM25 KB-1024', value: 'found' },
      { label: 'Dense alone', value: 'K30 first' },
      { label: 'RRF', value: 'KB-1024 first, 0.0325', hot: true },
      { label: 'Weighted 0.1/0.9', value: 'M200 second' },
    ],
    view: () => row(
      table({ title: 'quiet keyboard KB-1024', cols: ['first', 'second'],
        rows: [['K30', 'KB-1024'], ['KB-1024', 'K30'], ['KB-1024', 'K30'], ['KB-1024', 'M200']],
        lead: (i) => ['dense alone', 'RRF k=60', 'weighted 0.7/0.3', 'weighted 0.1/0.9'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_HYBRID, 'python', 'hybrid.py'), output(OUT_HYBRID, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tenants',
    title: 'Multi-tenancy with a partition key: Milvus hashes each seller into a partition',
    kind: 'Step',
    body: [
      'Mark a field with <strong>is_partition_key</strong> and Milvus creates partitions, <strong>16 by default</strong>, and hashes each value into one. A search filtered on the key reads only the matching partitions. With <strong>auto_id</strong>, Milvus also made the 5 primary keys.',
      'Filtered by seller, the ali search returned only the mouse and keyboard, and the sara search only the scarf and shawl. <strong>Without the filter</strong>, the search returned bilal’s and ali’s items together. The key speeds things up, but your code must always add the filter.',
      'Milvus offers four levels: <strong>database</strong> per tenant (64 by default, fully separate), <strong>collection</strong> (up to 65,536), <strong>partition</strong> (up to 1,024 per collection), and <strong>partition key</strong> (millions, but weaker isolation because tenants share partitions).',
    ],
    example: { title: 'Pick a level', steps: [
      'Few big, strict customers: database',
      'Thousands, own schema: collection',
      'Up to 1,024: partitions',
      'Many small sellers: partition key',
    ] },
    note: { title: 'In practice', text: 'With partition key isolation turned on, Milvus builds a separate HNSW index per key value, but each search may then filter on one key value only. Deleting a tenant on a partition key is a delete by filter, as we did for bilal.' },
    plain: [
      { term: 'partition', means: 'A physical slice of a collection.', everyday: 'A drawer in a filing cabinet.', ai: 'list_partitions.' },
      { term: 'partition key', means: 'A field Milvus hashes into partitions.', everyday: 'Filing by the first letter of a name.', ai: 'is_partition_key=True.' },
      { term: 'auto_id', means: 'Milvus makes the primary keys.', everyday: 'A token machine at a bank.', ai: 'create_schema(auto_id=True).' },
    ],
    lines: part(7),
    facts: [
      { label: 'Partitions made', value: '16' },
      { label: 'Filter by seller', value: 'own items only', hot: true },
      { label: 'No filter', value: 'mixed sellers' },
      { label: 'Key level', value: 'millions of tenants' },
    ],
    view: () => row(
      table({ title: 'multi-tenancy levels', cols: ['max tenants', 'isolation'],
        rows: [['64 by default', 'full'], ['65,536', 'full'], ['1,024 per collection', 'full'], ['millions', 'weaker']],
        lead: (i) => ['database', 'collection', 'partition', 'partition key'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_TENANTS, 'python', 'partition_key.py'), output(OUT_TENANTS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 4 ? 'drop' : i === 2 || i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Memory',
    title: 'Memory: what a loaded collection costs, and what quantized indexes and replicas change',
    kind: 'Step',
    body: [
      'To search, Milvus <strong>loads</strong> a collection’s indexes into the memory of its query nodes, so memory is the first thing to size. 10 million vectors of 768 numbers at 4 bytes each are <strong>30.72 GB</strong>. FLAT, IVF_FLAT and HNSW keep these full vectors; HNSW adds graph links on top.',
      '<strong>IVF_SQ8</strong> stores 1 byte per number: 7.68 GB. <strong>IVF_PQ</strong> with m = 96 stores one byte for each group of 8 numbers: 0.96 GB, 32 times smaller, with some loss of recall. Binary vectors at 1 bit a number are also 0.96 GB.',
      '<strong>In-memory replicas</strong> (replica_number when loading) serve more searches and survive a query node failing, but each copy costs the same memory again: 15.36 GB for two IVF_SQ8 copies.',
    ],
    example: { title: '10M × 768', steps: [
      'float32: 30.72 GB',
      'IVF_SQ8: 7.68 GB',
      'IVF_PQ m=96: 0.96 GB',
      '× replicas loaded',
    ] },
    note: { title: 'In practice', text: 'Size from the index you will use, then add room for the graph, growing data and overhead. If it still does not fit, try IVF_SQ8 or IVF_PQ and measure recall, or DISKANN to keep most data on SSD. Quantized indexes can refine the top results with full vectors to win back accuracy.' },
    plain: [
      { term: 'load', means: 'Bring indexes into query-node memory.', everyday: 'Opening a shop before customers arrive.', ai: 'client.load_collection.' },
      { term: 'SQ8', means: 'Each number stored in 1 byte.', everyday: 'Rounding prices to whole rupees.', ai: 'IVF_SQ8.' },
      { term: 'PQ', means: 'Groups of numbers replaced by codes.', everyday: 'Describing a colour by its paint code.', ai: 'IVF_PQ, m and nbits.' },
    ],
    lines: part(8),
    facts: [
      { label: 'float32', value: '30.72 GB' },
      { label: 'IVF_SQ8', value: '7.68 GB' },
      { label: 'IVF_PQ m=96', value: '0.96 GB', hot: true },
      { label: '2 SQ8 replicas', value: '15.36 GB' },
    ],
    view: () => row(
      table({ title: '10,000,000 vectors × 768', cols: ['memory'],
        rows: [['30.72 GB'], ['7.68 GB'], ['0.96 GB'], ['0.96 GB'], ['15.36 GB']],
        lead: (i) => ['float32 (FLAT, IVF_FLAT, HNSW)', 'IVF_SQ8', 'IVF_PQ m=96', 'binary, 1 bit', 'IVF_SQ8 × 2 replicas'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'hot' : '') }),
      col(codeBox(PY_MEMORY, 'python', 'memory.py'), output(OUT_MEMORY, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Consistency',
    title: 'Changes and consistency: upsert, delete, and how fresh each read must be',
    kind: 'Step',
    body: [
      'Milvus offers four <strong>consistency levels</strong>. <strong>Strong</strong> always sees the latest writes but waits for them. <strong>Bounded</strong> staleness, the default on a server, may lag a little for faster reads. <strong>Session</strong> lets a client see its own writes. <strong>Eventually</strong> is fastest with no guarantee.',
      'They work through a <strong>guarantee timestamp</strong>: a query node waits until all data written before that time is visible. You can pass consistency_level on each search or query. Milvus Lite is one process, so all four levels saw ali-11 straight after the insert.',
      '<strong>upsert</strong> replaced ali-11, <strong>delete by id</strong> removed it, and <strong>delete by filter</strong> removed the out-of-stock KB-1024 priced over 8,000, leaving 7 rows.',
    ],
    example: { title: 'Which level?', steps: [
      'Read right after your own write: Session',
      'Must never miss a write: Strong',
      'Normal search traffic: Bounded',
      'Analytics, speed first: Eventually',
    ] },
    note: { title: 'In practice', text: 'A delete does not free space at once: Milvus marks rows deleted and removes them later during compaction. On a server, fresh inserts sit in growing segments handled by streaming nodes until they are sealed and indexed.' },
    plain: [
      { term: 'consistency level', means: 'How fresh a read must be.', everyday: 'Today’s paper or yesterday’s.', ai: 'consistency_level=\'Strong\'.' },
      { term: 'guarantee timestamp', means: 'Wait until data up to this time is visible.', everyday: 'Waiting for the last bus before locking up.', ai: 'GuaranteeTs.' },
      { term: 'compaction', means: 'Merging segments and dropping deleted rows.', everyday: 'Clearing out a cupboard.', ai: 'Done by data nodes.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Levels', value: '4' },
      { label: 'Server default', value: 'Bounded', hot: true },
      { label: 'Lite', value: 'every read fresh' },
      { label: 'Rows after deletes', value: '7' },
    ],
    view: () => row(
      table({ title: 'consistency levels', cols: ['you see'],
        rows: [['the latest writes, after a wait'], ['data a moment old'], ['your own writes'], ['whatever has arrived']],
        lead: (i) => ['Strong', 'Bounded (default)', 'Session', 'Eventually'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_CONSISTENCY, 'python', 'consistency.py'), output(OUT_CONSISTENCY, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 8 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Deploy',
    title: 'Group results, load and release, and move the same code from Lite to a server or Zilliz Cloud',
    kind: 'Step',
    body: [
      '<strong>group_by_field</strong> returns the best hit per value: one product each from accessories, audio and keyboards, instead of three similar mice. On a server a collection must be <strong>loaded</strong> before search and can be <strong>released</strong> to free memory; we saw Loaded, NotLoad, Loaded.',
      'The same code runs everywhere; only the <strong>uri and token</strong> change. Lite for notebooks and tests, <strong>Standalone</strong> on one machine with Docker, <strong>Distributed</strong> on Kubernetes for scale, and <strong>Zilliz Cloud</strong> when you want it managed.',
      'A Distributed cluster has stateless <strong>proxies</strong>, a <strong>coordinator</strong>, and worker nodes: <strong>streaming nodes</strong> for fresh writes, <strong>query nodes</strong> for search and <strong>data nodes</strong> for compaction and index building. etcd holds metadata, object storage such as S3 holds data and indexes, and a write-ahead log such as Woodpecker, Pulsar or Kafka records writes.',
    ],
    example: { title: 'Growing up', steps: [
      'Prototype: Milvus Lite file',
      'One server: Standalone',
      'Big scale: Distributed on Kubernetes',
      'No ops team: Zilliz Cloud',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: typed schemas with fixed dims, an index and metric per vector field, filters applied before ranking, IVF and HNSW trade-offs measured against FLAT, BM25 plus dense vectors fused with RRF, a partition key for many tenants, memory sized by index type and replicas, consistency levels, and storage separate from compute so each part scales. Then say when you would not use it: small data in Postgres (pgvector) or no wish to run servers (a managed service).' },
    plain: [
      { term: 'group_by_field', means: 'Best hit per value of a field.', everyday: 'One top pick from each aisle.', ai: 'group_by_field=\'category\'.' },
      { term: 'release', means: 'Unload a collection from memory.', everyday: 'Closing a shop for the night.', ai: 'client.release_collection.' },
      { term: 'query node', means: 'Worker that serves searches.', everyday: 'A cashier at the counter.', ai: 'Scale for more QPS.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Grouped', value: '3 categories' },
      { label: 'Load states', value: 'Loaded, NotLoad, Loaded' },
      { label: 'Same code', value: 'uri and token change', hot: true },
      { label: 'Collections left', value: 'none' },
    ],
    view: () => row(
      col(
        table({ title: 'where Milvus runs', cols: ['for'],
          rows: [['notebooks, tests'], ['one machine, Docker'], ['large scale, Kubernetes'], ['managed service']], lead: (i) => ['Milvus Lite', 'Standalone', 'Distributed', 'Zilliz Cloud'][i] }),
        callout('Define a typed schema, index each vector field with the right metric, filter before ranking, tune nlist and nprobe or ef against FLAT, add BM25 and fuse with RRF, use a partition key for many tenants, size memory by index and replicas, pick a consistency level, and keep the same client code as you scale up.', 'hot'),
      ),
      col(codeBox(PY_DEPLOY, 'python', 'deploy.py'), output(OUT_DEPLOY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Milvus',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 5, 6 and 8 come up most: the architecture, IVF with nlist and nprobe, choosing an index, and multi-tenancy with partition keys. Be ready to say when Milvus is worth running and when a lighter option is enough.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe large-scale search you would build on Milvus: the schema, the index and metric per vector field, how you measured recall, hybrid search with BM25, tenants, how much memory the query nodes need, and which deployment you would start with.' },
    view: () => row(col(...MLV_QA.slice(0, 5)), col(...MLV_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is IVF scanning; 2 is RRF; 3 is memory; 4 is tenancy levels; 5 is the partition key.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Install pymilvus with Milvus Lite and build search for your own notes or a product list: a schema with a dense vector, a BM25 field and two filterable fields, hybrid search with RRF, a partition key per user, and a small script that measures recall of HNSW or IVF against FLAT. Then run the same code against Milvus Standalone in Docker.' },
    lines: part(11),
    view: () => row(
      col(...MLV_PRACTICE_CARDS),
      col(
        codeBox(MLV_PY_PRACTICE, 'python', 'practice.py'),
        output(MLV_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
