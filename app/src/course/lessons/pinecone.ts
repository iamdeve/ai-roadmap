// 13 · Pinecone: a managed, serverless vector database.
// Indexes and schemas, the control plane and the data plane, upserting documents
// into namespaces, semantic search with metadata filters, full-text (BM25) search
// and hybrid search with reciprocal rank fusion, bringing your own vectors,
// request limits and batching, read and write units, multitenancy, freshness,
// partial updates and deletes, the legacy Vectors API, and dedicated read nodes.
//
// Pinecone is a cloud service, and the machine that ran this lesson had no
// account or route to it. So the snippets call a small stand-in server on
// localhost that answers Pinecone's REST API (control plane and data plane) with
// the same request and response shapes, a stand-in embedding (hashed words, a
// tiny synonym list and letter triples instead of llama-text-embed-v2), plain
// BM25 for text, and writes that become visible after 0.3 seconds. The pinecone
// Python client is the real one (pinecone 11.0.0, Python 3.13). Limits and
// pricing rules are from Pinecone's docs (December 2026). Every output below was
// printed by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_INDEX = String.raw`import json, time, threading, hashlib, re, math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from pinecone import Pinecone, SchemaBuilder
# Pinecone is a managed cloud service and this machine has no account or internet route to it. So the
# snippets call a small stand-in server on localhost that answers Pinecone's REST API (control plane and
# data plane) with the same request and response shapes. The pinecone Python client is the real one.
# The stand-in embeds text with hashed words, a tiny synonym list and letter triples (a real model such
# as llama-text-embed-v2 gives 1,024 numbers) and ranks text with plain BM25. Writes show up after LAG
# seconds, as in Pinecone (step 9).
LAG = 0.3
CONCEPTS = {'quiet': 'silent quiet noise', 'type': 'typing keyboard keys', 'power': 'charge charger battery power',
            'trip': 'trip trips travel traffic', 'call': 'call calls camera video classes', 'work': 'office work'}
SYN = {w: c for c, ws in CONCEPTS.items() for w in ws.split()}
def hash_embed(text, dim=256):                    # stand-in for a real embedding model
    v = np.zeros(dim)
    def add(token, weight): v[int(hashlib.md5(token.encode()).hexdigest(), 16) % dim] += weight
    for w in re.findall(r'[a-z0-9]+', text.lower()):
        if len(w) < 3 or w in {'the', 'and', 'for', 'with', 'you', 'your', 'that'}: continue
        w = w[:-1] if w.endswith('s') and len(w) > 4 else w
        add(w, 1.0)
        if w in SYN: add('concept:' + SYN[w], 1.5)
        for i in range(len(w) - 2): add('tri:' + w[i:i + 3], 0.15)
    return v / (np.linalg.norm(v) or 1)
def words(t): return [w for w in re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', t.lower())]
def bm25(query, docs, k1=1.2, b=0.75):           # docs: id -> text; returns id -> score (0 if no term matches)
    toks = {i: words(t) for i, t in docs.items()}; n = len(docs) or 1
    avg = sum(len(t) for t in toks.values()) / n or 1; out = {}
    for i, t in toks.items():
        s = 0.0
        for q in set(words(query)):
            df = sum(q in d for d in toks.values()); tf = t.count(q)
            if tf: s += math.log(1 + (n - df + 0.5) / (df + 0.5)) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avg))
        out[i] = s
    return out
class ApiError(Exception): pass
def match(doc, f):
    for k, cond in f.items():
        if k == '$and': ok = all(match(doc, c) for c in cond)
        elif k == '$or': ok = any(match(doc, c) for c in cond)
        elif k == '$not': ok = not match(doc, cond)
        else:
            if not isinstance(cond, dict): cond = {'$eq': cond}
            v = doc.get(k); vals = v if isinstance(v, list) else [v]
            ok = True
            for op, x in cond.items():
                if isinstance(x, list) and op not in ('$in', '$nin'): raise ApiError(f'filter value for {k} cannot be an array; use $in')
                if op == '$exists': ok &= (v is not None) == x
                elif v is None: ok = False
                elif op == '$eq': ok &= any(a == x for a in vals)
                elif op == '$ne': ok &= not any(a == x for a in vals)
                elif op == '$in': ok &= any(a in x for a in vals)
                elif op == '$nin': ok &= not any(a in x for a in vals)
                elif op == '$gt': ok &= v > x
                elif op == '$gte': ok &= v >= x
                elif op == '$lt': ok &= v < x
                elif op == '$lte': ok &= v <= x
                elif op == '$match_all': ok &= set(words(x)) <= set(words(v))
                elif op == '$match_phrase': ok &= ' '.join(words(x)) in ' '.join(words(v))
                else: raise ApiError(f'unknown operator {op}')
        if not ok: return False
    return True
INDEXES = {}
class Store:
    def __init__(self, name, schema, legacy=False):
        self.name, self.schema, self.legacy = name, schema, legacy
        self.ns, self.pending, self.lock = {}, [], threading.Lock()
    def apply(self):
        with self.lock:
            now = time.time(); due = [p for p in self.pending if p[0] <= now]
            self.pending = [p for p in self.pending if p[0] > now]
        for _, fn in due: fn()
    def later(self, fn):
        with self.lock: self.pending.append((time.time() + LAG, fn))
    def check(self, d):
        if not isinstance(d.get('_id'), str) or not 0 < len(d['_id']) <= 512: raise ApiError('_id must be 1-512 ASCII characters')
        for f, spec in self.schema['fields'].items():
            if spec['type'] == 'dense_vector':
                if f not in d: raise ApiError(f'document {d["_id"]}: missing required dense_vector field {f}')
                if len(d[f]) != spec['dimension']: raise ApiError(f'document {d["_id"]}: {f} has dimension {len(d[f])}, index expects {spec["dimension"]}')
            if spec.get('embed') and f not in d: raise ApiError(f'document {d["_id"]}: missing field {f}, which is embedded on write')
        for k, v in d.items():
            if v is None: raise ApiError(f'document {d["_id"]}: null values are not supported; remove the key instead')
            if isinstance(v, dict): raise ApiError(f'document {d["_id"]}: field {k} is a nested object; metadata must be flat')
        meta = {k: v for k, v in d.items() if self.schema['fields'].get(k, {}).get('type') not in ('dense_vector', 'sparse_vector')}
        if len(json.dumps(meta)) > 40 * 1024: raise ApiError(f'document {d["_id"]}: metadata is over 40 KB')
    def embed_fields(self): return [f for f, s in self.schema['fields'].items() if s.get('embed')]
    def upsert(self, ns, docs):
        if len(docs) > (96 if self.embed_fields() else 1000): raise ApiError(f'too many documents in one request: {len(docs)}')
        for d in docs: self.check(d)
        tokens = sum(len(words(d[f])) for d in docs for f in self.embed_fields())
        def go():
            space = self.ns.setdefault(ns, {})
            for d in docs:
                d = dict(d)
                for f in self.embed_fields(): d['__emb_' + f] = hash_embed(d[f])
                space[d['_id']] = d
        self.later(go); return tokens
    def search(self, ns, body):
        self.apply(); everything = list(self.ns.get(ns, {}).values()); docs = everything
        if body.get('filter'): docs = [d for d in docs if match(d, body['filter'])]
        ok = {d['_id'] for d in docs}
        scores = {}
        for c in body['score_by']:
            fs = c.get('fields') or [c.get('field')]
            if c['type'] == 'text':
                for f in fs:      # term statistics come from the whole namespace; the filter only removes rows
                    for i, s in bm25(c['query'], {d['_id']: d.get(f, '') for d in everything}).items():
                        if i in ok: scores[i] = scores.get(i, 0) + s
            elif c['type'] == 'embed':
                q = hash_embed(c['query'])
                for d in docs: scores[d['_id']] = float(d['__emb_' + fs[0]] @ q)
            elif c['type'] == 'dense_vector':
                f = fs[0]; q = np.array(c['values']); metric = self.schema['fields'][f]['metric']
                for d in docs:
                    v = np.array(d[f])
                    scores[d['_id']] = float(v @ q / (np.linalg.norm(v) * np.linalg.norm(q))) if metric == 'cosine' else float(v @ q) if metric == 'dotproduct' else float(np.sum((v - q) ** 2))
        if any(c['type'] == 'text' for c in body['score_by']): scores = {i: s for i, s in scores.items() if s > 0}
        rev = not any(c['type'] == 'dense_vector' and self.schema['fields'][(c.get('fields') or [c.get('field')])[0]]['metric'] == 'euclidean' for c in body['score_by'])
        top = sorted(scores.items(), key=lambda t: -t[1] if rev else t[1])[:body['top_k']]
        by = {d['_id']: d for d in docs}; keep = body.get('include_fields') or []
        return [{'_id': i, '_score': round(s, 4), **{k: by[i][k] for k in keep if k in by[i]}} for i, s in top]
def clean(d): return {k: v for k, v in d.items() if not k.startswith('__')}
def legacy_doc(v): return {'_id': v['id'], '_values': v['values'], **v.get('metadata', {})}
def make_handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, obj, code=200):
            body = json.dumps(obj).encode(); self.send_response(code)
            self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        def fail(self, msg, code=400): self.send({'error': {'code': 'INVALID_ARGUMENT', 'message': msg}, 'status': code}, code)
        def body(self):
            n = int(self.headers.get('Content-Length') or 0)
            if n > 2 * 1024 * 1024: self.rfile.read(n); raise ApiError(f'request size {n / 1e6:.1f} MB is over the 2 MB limit')
            return json.loads(self.rfile.read(n)) if n else {}
        def handle_any(self):
            try: self.route(self.command, self.body())
            except ApiError as e: self.fail(str(e))
            except Exception as e: self.fail(f'stand-in error: {e!r}', 500)
        do_GET = do_POST = do_DELETE = do_PATCH = handle_any
        def route(self, method, b):
            p = self.path.split('?')[0]
            if store is None: return control(self, method, p, b)
            m = re.match(r'/namespaces/([^/]+)/documents/(\w+)', p)
            if m:
                ns, op = m.group(1), m.group(2)
                if op == 'upsert':
                    t = store.upsert(ns, b['documents'])
                    return self.send({'upserted_count': len(b['documents']), **({'usage': {'embed_total_tokens': t}} if t else {})})
                if op == 'search':
                    return self.send({'matches': store.search(ns, b), 'namespace': ns, 'usage': {'read_units': 1}})
                if op == 'fetch':
                    store.apply(); space = store.ns.get(ns, {})
                    found = [space[i] for i in b['ids'] if i in space] if b.get('ids') else [d for d in space.values() if match(d, b['filter'])]
                    keep = b.get('include_fields')
                    return self.send({'documents': {d['_id']: {k: v for k, v in clean(d).items() if not keep or k in keep or k == '_id'} for d in found}, 'namespace': ns, 'usage': {'read_units': max(1, math.ceil(len(found) / 10))}})
                if op == 'delete':
                    store.apply(); space = store.ns.get(ns, {})
                    ids = list(space) if b.get('delete_all') else b['ids'] if b.get('ids') else [i for i, d in space.items() if match(d, b['filter'])]
                    store.later(lambda: [space.pop(i, None) for i in ids])
                    return self.send({'matched_records': len(ids)} if b.get('filter') else {})
                if op == 'update':
                    store.apply(); space = store.ns.get(ns, {})
                    if b.get('documents'):
                        upd = b['documents']
                        def go():
                            for u in upd:
                                if u['_id'] in space:
                                    space[u['_id']].update({k: v for k, v in u.items() if k != '_remove_fields'})
                                    for k in u.get('_remove_fields', []): space[u['_id']].pop(k, None)
                        store.later(go); return self.send({})
                    ids = [i for i, d in space.items() if match(d, b['filter'])]; sf = b.get('set_fields', {})
                    store.later(lambda: [space[i].update(sf) for i in ids]); return self.send({'matched_records': len(ids)})
            if p == '/namespaces' and method == 'GET':
                store.apply()
                return self.send({'namespaces': [{'name': n, 'record_count': len(d)} for n, d in sorted(store.ns.items())], 'total_count': len(store.ns)})
            m = re.match(r'/namespaces/([^/]+)$', p)
            if m and method == 'DELETE':
                store.apply(); store.ns.pop(m.group(1), None); self.send_response(202); self.send_header('Content-Length', '0'); self.end_headers(); return
            if p == '/vectors/upsert':                                    # legacy Vectors API (step 10)
                vs = b['vectors']; ns = b.get('namespace', '')
                if len(vs) > 1000: raise ApiError('too many vectors in one request')
                for v in vs: store.check(legacy_doc(v))
                store.later(lambda: store.ns.setdefault(ns, {}).update({v['id']: legacy_doc(v) for v in vs}))
                return self.send({'upsertedCount': len(vs)})
            if p == '/query':
                rows = store.search(b.get('namespace', ''), {'score_by': [{'type': 'dense_vector', 'field': '_values', 'values': b['vector']}], 'top_k': b['topK'], 'filter': b.get('filter')})
                space = store.ns.get(b.get('namespace', ''), {})
                return self.send({'matches': [{'id': r['_id'], 'score': r['_score'], **({'metadata': {k: v for k, v in clean(space[r['_id']]).items() if k not in ('_id', '_values')}} if b.get('includeMetadata') else {})} for r in rows],
                                  'namespace': b.get('namespace', ''), 'usage': {'readUnits': 1}})
            if p == '/describe_index_stats':
                store.apply(); dim = store.schema['fields']['_values']['dimension']
                return self.send({'namespaces': {n: {'vectorCount': len(d)} for n, d in store.ns.items()}, 'dimension': dim, 'indexFullness': 0.0, 'totalVectorCount': sum(len(d) for d in store.ns.values()), 'metric': store.schema['fields']['_values']['metric'], 'vectorType': 'dense'})
            self.fail(f'no route {method} {p}', 404)
    return H
def serve(store):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(store)); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{srv.server_address[1]}'
def model(name):
    st = INDEXES[name]
    return {'name': name, 'host': st.host, 'status': {'ready': True, 'state': 'Ready'}, 'schema': st.schema, 'deletion_protection': st.protection,
            'deployment': {'deployment_type': 'managed', 'cloud': 'aws', 'region': 'us-east-1'}}
def control(h, method, p, b):
    if p == '/indexes' and method == 'POST':
        if b['name'] in INDEXES: raise ApiError(f'index {b["name"]} already exists')
        schema = b['schema']                                  # the SDK turns dimension= and metric= into a _values field
        st = Store(b['name'], schema, '_values' in schema['fields']); st.protection = b.get('deletion_protection', 'disabled'); st.host = serve(st)
        INDEXES[b['name']] = st; return h.send(model(b['name']), 201)
    if p == '/indexes' and method == 'GET': return h.send({'indexes': [model(n) for n in INDEXES]})
    m = re.match(r'/indexes/([^/]+)$', p)
    if m and method == 'GET': return h.send(model(m.group(1)))
    if m and method == 'DELETE':
        if INDEXES[m.group(1)].protection == 'enabled': raise ApiError('deletion protection is enabled for this index')
        INDEXES.pop(m.group(1)); h.send_response(202); h.send_header('Content-Length', '0'); h.end_headers(); return
    if m and method == 'PATCH':
        INDEXES[m.group(1)].protection = b.get('deletion_protection', INDEXES[m.group(1)].protection); return h.send(model(m.group(1)))
    h.fail(f'no route {method} {p}', 404)
CONTROL = serve(None)

# 1. An index has a schema; the control plane manages indexes, the data plane reads and writes documents
pc = Pinecone(api_key='your-api-key', host=CONTROL)          # real code: Pinecone(api_key=os.environ['PINECONE_API_KEY'])
schema = (SchemaBuilder()
    .add_string_field('title', full_text_search={'language': 'en'})                       # keyword (BM25) search
    .add_string_field('description', full_text_search={'language': 'en'},
                      embed={'model': 'llama-text-embed-v2'})                               # Pinecone embeds this text
    .add_string_field('category', filterable=True)
    .add_float_field('price', filterable=True)
    .add_string_list_field('tags', filterable=True)
    .build())
for name, spec in schema['fields'].items():
    print(f'{name:<12}', spec)
info = pc.indexes.create(name='catalog', schema=schema, deletion_protection='enabled')
print('index:', info.name, '| ready:', info.status.ready, '| deletion protection:', info.deletion_protection)
print('data plane host:', info.host.rsplit(':', 1)[0], '(stand-in; a real one ends in .pinecone.io)')
index = pc.index(host=info.host)                             # every read and write goes to this host
try:
    pc.indexes.delete('catalog')
except Exception as e:
    print('delete refused:', str(e).split('] ', 1)[-1])`;
const OUT_INDEX = String.raw`title        {'type': 'string', 'full_text_search': {'language': 'en'}}
description  {'type': 'string', 'full_text_search': {'language': 'en'}, 'embed': {'model': 'llama-text-embed-v2'}}
category     {'type': 'string', 'filterable': True}
price        {'type': 'float', 'filterable': True}
tags         {'type': 'string_list', 'filterable': True}
index: catalog | ready: True | deletion protection: enabled
data plane host: http://127.0.0.1 (stand-in; a real one ends in .pinecone.io)
delete refused: deletion protection is enabled for this index`;
const PY_UPSERT = String.raw`# 2. Upsert documents into a namespace: _id, the schema fields, and any extra metadata
ali = [
 {'_id': 'ali-1', 'title': 'Wireless mouse M200', 'description': 'Quiet wireless mouse with silent clicks for office work', 'category': 'accessories', 'price': 2499.0, 'tags': ['wireless', 'office'], 'in_stock': True},
 {'_id': 'ali-2', 'title': 'Gaming mouse G7', 'description': 'Fast wired gaming mouse with RGB lights and 7 buttons', 'category': 'accessories', 'price': 5999.0, 'tags': ['gaming'], 'in_stock': True},
 {'_id': 'ali-3', 'title': 'Mechanical keyboard KB-1024', 'description': 'Loud clicky mechanical keyboard with blue switches', 'category': 'keyboards', 'price': 8999.0, 'tags': ['gaming', 'mechanical'], 'in_stock': False},
 {'_id': 'ali-4', 'title': 'Slim keyboard K30', 'description': 'Silent low profile keyboard for typing at night', 'category': 'keyboards', 'price': 3499.0, 'tags': ['office', 'wireless'], 'in_stock': True},
 {'_id': 'ali-5', 'title': 'USB-C charger 65W', 'description': 'Fast charger for laptop and phone with USB-C cable', 'category': 'power', 'price': 4499.0, 'tags': ['travel'], 'in_stock': True},
 {'_id': 'ali-6', 'title': 'Power bank 20000mAh', 'description': 'Large battery pack to charge your phone on long trips', 'category': 'power', 'price': 6999.0, 'tags': ['travel'], 'in_stock': True},
 {'_id': 'ali-7', 'title': 'Noise cancelling headphones H9', 'description': 'Over ear headphones that block traffic and office noise', 'category': 'audio', 'price': 14999.0, 'tags': ['wireless', 'travel'], 'in_stock': True},
 {'_id': 'ali-8', 'title': 'Webcam 1080p C920', 'description': 'Clear HD camera for video calls and online classes', 'category': 'accessories', 'price': 7499.0, 'tags': ['office'], 'in_stock': False},
]
r = index.documents.upsert(namespace='seller-ali', documents=ali)
print('upserted:', r.upserted_count, '| tokens Pinecone embedded:', r.usage.embed_total_tokens)
time.sleep(0.4)                                               # writes are applied a moment later (step 9)
again = dict(ali[0], price=2299.0)                            # same _id: replaces the whole document
index.documents.upsert(namespace='seller-ali', documents=[again]); time.sleep(0.4)
got = index.documents.fetch(namespace='seller-ali', ids=['ali-1', 'ali-99'])
print('fetch ali-1 and ali-99 ->', list(got.documents), '| price now', got.documents['ali-1'].price)
for ns in (n for page in index.namespaces.list() for n in page.namespaces):
    print('namespace', ns.name, 'has', ns.record_count, 'documents')
try:
    index.documents.upsert(namespace='seller-ali', documents=[{'_id': 'ali-9', 'title': 'Mouse pad', 'category': 'accessories'}])
except Exception as e:
    print('rejected:', str(e).split('] ', 1)[-1])`;
const OUT_UPSERT = String.raw`upserted: 8 | tokens Pinecone embedded: 71
fetch ali-1 and ali-99 -> ['ali-1'] | price now 2299.0
namespace seller-ali has 8 documents
rejected: document ali-9: missing field description, which is embedded on write`;
const PY_FILTER = String.raw`# 3. Semantic search with metadata filters: the filter runs first, then the ranking
def show(label, res):
    print(f'{label:<34}', ', '.join(f'{d.id} {d.score:.2f}' for d in res.matches) or '(no matches)')
def find(query, filter=None, k=3):
    return index.documents.search(namespace='seller-ali', top_k=k, filter=filter,
        score_by=[{'type': 'embed', 'fields': ['description'], 'query': query}], include_fields=['title', 'price'])
show('silent typing at night', find('silent typing at night'))
show('  + price <= 4000', find('silent typing at night', {'price': {'$lte': 4000}}))
show('  + in stock and keyboards', find('silent typing at night', {'$and': [{'in_stock': {'$eq': True}}, {'category': {'$eq': 'keyboards'}}]}))
show('tags $in [travel]', find('charge my phone', {'tags': {'$in': ['travel']}}, k=5))
show('tags $ne wireless', find('charge my phone', {'tags': {'$ne': 'wireless'}}, k=8))
show('category audio OR power', find('long trip', {'$or': [{'category': {'$eq': 'audio'}}, {'category': {'$eq': 'power'}}]}))
show('price between 5000 and 9000', find('mouse', {'price': {'$gte': 5000, '$lte': 9000}}, k=8))
top = find('silent typing at night').matches[0]
print('best match:', top.id, '|', top.title, '|', top.price, 'rupees')
try:
    find('mouse', {'category': ['audio', 'power']})
except Exception as e:
    print('rejected:', str(e).split('] ', 1)[-1][:90])`;
const OUT_FILTER = String.raw`silent typing at night             ali-4 0.86, ali-1 0.46, ali-3 0.28
  + price <= 4000                  ali-4 0.86, ali-1 0.46
  + in stock and keyboards         ali-4 0.86
tags $in [travel]                  ali-6 0.74, ali-5 0.55, ali-7 0.01
tags $ne wireless                  ali-6 0.74, ali-5 0.55, ali-3 0.01, ali-8 0.00, ali-2 0.00
category audio OR power            ali-6 0.48, ali-7 0.30, ali-5 0.19
price between 5000 and 9000        ali-2 0.38, ali-3 0.00, ali-6 0.00, ali-8 0.00
best match: ali-4 | Slim keyboard K30 | 3499.0 rupees
rejected: filter value for category cannot be an array; use $in`;
const PY_HYBRID = String.raw`# 4. Full-text search (BM25) for exact words and codes, and hybrid search with reciprocal rank fusion
def text(query, fields=('title', 'description'), k=3, filter=None):
    return index.documents.search(namespace='seller-ali', top_k=k, filter=filter,
        score_by=[{'type': 'text', 'fields': list(fields), 'query': query}], include_fields=['title'])
show('embed: KB-1024', find('KB-1024'))
show('text:  KB-1024', text('KB-1024'))
show('embed: C920', find('C920'))
show('text:  C920', text('C920'))
show('text: keyboard', text('keyboard'))
show('  + title phrase "slim keyboard"', text('keyboard', filter={'title': {'$match_phrase': 'slim keyboard'}}))
def rrf(*results, k=60):                                      # merge ranked lists by rank, not by score
    scores = {}
    for res in results:
        for rank, d in enumerate(res.matches, 1):
            scores[d.id] = scores.get(d.id, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda t: -t[1])
q = 'quiet wireless mouse M200'
show('embed only', find(q, k=4)); show('text only', text(q, k=4))
print('hybrid (RRF):', ', '.join(f'{i} {s:.4f}' for i, s in rrf(find(q, k=4), text(q, k=4))[:4]))`;
const OUT_HYBRID = String.raw`embed: KB-1024                     ali-7 0.04, ali-4 0.03, ali-1 0.00
text:  KB-1024                     ali-3 1.82
embed: C920                        ali-3 0.10, ali-7 0.04, ali-4 0.03
text:  C920                        ali-8 1.82
text: keyboard                     ali-3 2.70, ali-4 2.64
  + title phrase "slim keyboard"   ali-4 2.64
embed only                         ali-1 0.62, ali-4 0.30, ali-7 0.25, ali-2 0.18
text only                          ali-1 9.78, ali-2 2.52
hybrid (RRF): ali-1 0.0328, ali-2 0.0318, ali-4 0.0161, ali-7 0.0159`;
const PY_OWN = String.raw`# 5. Bring your own vectors: you embed with your model, Pinecone only stores and searches the numbers
def my_model(text):   return hash_embed(text, dim=64).round(4).tolist()          # stand-in for your embedding model
def other_model(text): return [float(x) for x in np.random.default_rng(7).permutation(my_model(text))]   # a different model
faq_schema = SchemaBuilder().add_dense_vector_field('embedding', dimension=64, metric='cosine').add_string_field('category', filterable=True).build()
faq_index = pc.index(host=pc.indexes.create(name='support-faq', schema=faq_schema).host)
faqs = {'faq-1': 'How long does delivery take to Multan', 'faq-2': 'Can I pay cash on delivery',
        'faq-3': 'How do I return a faulty charger', 'faq-4': 'Do you deliver on Sunday'}
faq_index.documents.upsert(namespace='faq', documents=[{'_id': i, 'embedding': my_model(t), 'question': t, 'category': 'help'} for i, t in faqs.items()])
time.sleep(0.4)
def ask(vec, k=2):
    return faq_index.documents.search(namespace='faq', top_k=k, score_by=[{'type': 'dense_vector', 'field': 'embedding', 'values': vec}], include_fields=['question'])
q = 'my charger stopped working, how to return it'
r = ask(my_model(q)); print('same model:     ', ', '.join(f'{d.id} {d.score:.2f}' for d in r.matches), '->', r.matches[0].question)
r = ask(other_model(q)); print('different model:', ', '.join(f'{d.id} {d.score:.2f}' for d in r.matches), '->', r.matches[0].question)
try:
    faq_index.documents.upsert(namespace='faq', documents=[{'_id': 'faq-5', 'embedding': hash_embed('x', dim=128).tolist()}])
except Exception as e:
    print('rejected:', str(e).split('] ', 1)[-1])
print('vector size: 64 numbers here; 1,024 x 4 bytes = 4 KB a record for llama-text-embed-v2')`;
const OUT_OWN = String.raw`same model:      faq-3 0.85, faq-2 0.35 -> How do I return a faulty charger
different model: faq-4 0.27, faq-2 0.26 -> Do you deliver on Sunday
rejected: document faq-5: embedding has dimension 128, index expects 64
vector size: 64 numbers here; 1,024 x 4 bytes = 4 KB a record for llama-text-embed-v2`;
const PY_LIMITS = String.raw`# 6. Limits and batching: 1,000 documents or 2 MB a request (96 when Pinecone embeds text)
def plan(n_docs, bytes_each, embeds):
    per_request = min(96 if embeds else 1000, (2 * 1024 * 1024) // bytes_each)
    return per_request, math.ceil(n_docs / per_request)
for label, size, embeds in (('text only, 1.5 KB each', 1500, True), ('your 1,024-dim vectors as JSON, 12 KB', 12_000, False),
                            ('your 384-dim vectors, 5 KB', 5_000, False), ('small metadata rows, 0.3 KB', 300, False)):
    per, n = plan(100_000, size, embeds)
    print(f'100,000 docs, {label:<37} -> {per:>4} a request, {n:>5} requests')
bulk = [{'_id': f'bulk-{i}', 'title': f'Phone case model {i}', 'description': f'Shockproof phone case number {i} for travel',
         'category': 'cases', 'price': 999.0 + i, 'tags': ['travel']} for i in range(300)]
res = index.documents.batch_upsert(namespace='seller-bulk', documents=bulk, batch_size=96, show_progress=False)
print('batch_upsert:', res.successful_item_count, 'of', res.total_item_count, 'in', res.total_batch_count, 'batches, failed', res.failed_item_count)
try:
    index.documents.upsert(namespace='seller-bulk', documents=bulk[:100])
except Exception as e:
    print('100 in one call:', str(e).split('] ', 1)[-1])
for bad in ({'_id': 'x' * 600}, {'top_k': 20000}):
    try:
        if '_id' in bad: index.documents.upsert(namespace='seller-bulk', documents=[dict(bulk[0], _id=bad['_id'])])
        else: find('case', k=bad['top_k'])
    except Exception as e:
        print('client refused:', str(e).split('] ', 1)[-1][:100])`;
const OUT_LIMITS = String.raw`100,000 docs, text only, 1.5 KB each                ->   96 a request,  1042 requests
100,000 docs, your 1,024-dim vectors as JSON, 12 KB ->  174 a request,   575 requests
100,000 docs, your 384-dim vectors, 5 KB            ->  419 a request,   239 requests
100,000 docs, small metadata rows, 0.3 KB           -> 1000 a request,   100 requests
batch_upsert: 300 of 300 in 4 batches, failed 0
100 in one call: too many documents in one request: 100
client refused: Document at position 0: Document '_id' exceeds the maximum length of 512 characters (got 600).
client refused: 'top_k' must be between 1 and 10000 (got 20000).`;
const PY_COST = String.raw`# 7. What it costs: read units grow with namespace size, write units with bytes written
def gb(records, dim, meta_bytes, id_bytes=16): return records * (id_bytes + dim * 4 + meta_bytes) / 1e9
def query_ru(ns_gb): return max(0.25, ns_gb)                 # 1 RU per GB of namespace, at least 0.25
def write_wu(kb_per_request): return max(5, math.ceil(kb_per_request))   # 1 WU per KB, at least 5 a request
print(f'docs example: 500,000 x (8 + 768 x 4 + 500 bytes) = {500_000 * (8 + 768 * 4 + 500) / 1e9:.2f} GB')
one = gb(200 * 50_000, 1024, 500); per = gb(50_000, 1024, 500)
print(f'200 sellers x 50,000 products, 1,024 dims: {one:.1f} GB in all, {per:.2f} GB a seller')
for label, ns in (('one namespace for everyone', one), ('one namespace per seller', per)):
    print(f'  {label:<27} {query_ru(ns):6.2f} RU a query -> {query_ru(ns) * 1_000_000:>12,.0f} RU for 1 million queries')
print(f'upsert one 3.2 KB record: {write_wu(3.2)} WU | 100 records of 3.57 KB in one call: {write_wu(357)} WU')
print(f'1,000 records of 1 KB: one at a time: {1000 * write_wu(1):,} WU, 10 calls of 100: {10 * write_wu(100):,} WU')
print(f'fetch 107 ids: {math.ceil(107 / 10)} RU | top_k and include_fields do not change RUs, only egress bytes')`;
const OUT_COST = String.raw`docs example: 500,000 x (8 + 768 x 4 + 500 bytes) = 1.79 GB
200 sellers x 50,000 products, 1,024 dims: 46.1 GB in all, 0.23 GB a seller
  one namespace for everyone   46.12 RU a query ->   46,120,000 RU for 1 million queries
  one namespace per seller      0.25 RU a query ->      250,000 RU for 1 million queries
upsert one 3.2 KB record: 5 WU | 100 records of 3.57 KB in one call: 357 WU
1,000 records of 1 KB: one by one 5,000 WU, in 10 calls of 100 1,000 WU
fetch 107 ids: 11 RU | top_k and include_fields do not change RUs, only egress bytes`;
const PY_TENANTS = String.raw`# 8. Multitenancy: one namespace per customer, or one shared namespace with a tenant filter
sara = [{'_id': 'sara-1', 'title': 'Silent wall clock', 'description': 'Quiet wall clock with no ticking noise for the bedroom', 'category': 'home', 'price': 1999.0, 'tags': ['home']},
        {'_id': 'sara-2', 'title': 'Electric kettle 1.7L', 'description': 'Fast kettle to boil water for tea', 'category': 'kitchen', 'price': 4999.0, 'tags': ['home']}]
index.documents.upsert(namespace='seller-sara', documents=sara)
shared = [dict(d, seller='ali') for d in ali[:4]] + [dict(d, seller='sara') for d in sara]
index.documents.upsert(namespace='shared', documents=shared); time.sleep(0.4)
def ids(ns, filter=None):
    r = index.documents.search(namespace=ns, top_k=3, filter=filter, score_by=[{'type': 'embed', 'fields': ['description'], 'query': 'something quiet'}])
    return ', '.join(d.id for d in r.matches)
print('namespace seller-ali             :', ids('seller-ali'))
print('shared + filter seller = ali     :', ids('shared', {'seller': {'$eq': 'ali'}}))
print('shared, filter forgotten (a bug) :', ids('shared'), ' <- Sara sees Ali, Ali sees Sara')
index.namespaces.delete(name='seller-sara')                   # offboard a tenant: one call
r = index.documents.delete(namespace='shared', filter={'seller': {'$eq': 'sara'}})
time.sleep(0.4)
print('after offboarding Sara: namespaces', sorted(n.name for p in index.namespaces.list() for n in p.namespaces), '| shared rows removed:', r.matched_records)`;
const OUT_TENANTS = String.raw`namespace seller-ali             : ali-1, ali-4, ali-7
shared + filter seller = ali     : ali-1, ali-4, ali-3
shared, filter forgotten (a bug) : sara-1, ali-1, ali-4  <- Sara sees Ali, Ali sees Sara
after offboarding Sara: namespaces ['seller-ali', 'seller-bulk', 'shared'] | shared rows removed: 2`;
const PY_FRESH = String.raw`# 9. Freshness, partial updates and deletes: writes are accepted at once and become searchable a moment later
new = {'_id': 'ali-9', 'title': 'Laptop stand S1', 'description': 'Aluminium stand that lifts your laptop for better posture', 'category': 'accessories', 'price': 3999.0, 'tags': ['office']}
t0 = time.time(); index.documents.upsert(namespace='seller-ali', documents=[new])
print('search right after upsert:', ids('seller-ali', {'category': {'$eq': 'accessories'}}) , '| ali-9 missing')
while 'ali-9' not in index.documents.fetch(namespace='seller-ali', ids=['ali-9']).documents:
    time.sleep(0.05)                                           # poll by id before you rely on it
print(f'visible after {(time.time() - t0) * 1000:.0f} ms (stand-in lag {LAG * 1000:.0f} ms; in Pinecone it varies, so never assume)')
index.documents.update(namespace='seller-ali', documents=[{'_id': 'ali-9', 'price': 3499.0}])            # change one field
r = index.documents.update(namespace='seller-ali', filter={'category': {'$eq': 'power'}}, set_fields={'on_sale': True})
time.sleep(0.4)
doc = index.documents.fetch(namespace='seller-ali', ids=['ali-9']).documents['ali-9']
print('after update: price', doc.price, '| title kept:', doc.title, '| power items put on sale:', r.matched_records)
index.documents.delete(namespace='seller-ali', ids=['ali-9']); time.sleep(0.4)
print('on sale:', ids('seller-ali', {'on_sale': {'$exists': True}}), '| ali-9 after delete:', list(index.documents.fetch(namespace='seller-ali', ids=['ali-9']).documents))`;
const OUT_FRESH = String.raw`search right after upsert: ali-1, ali-2, ali-8 | ali-9 missing
visible after 336 ms (stand-in lag 300 ms; in Pinecone it varies, so never assume)
after update: price 3499.0 | title kept: Laptop stand S1 | power items put on sale: 2
on sale: ali-5, ali-6 | ali-9 after delete: []`;
const PY_LEGACY = String.raw`# 10. The legacy Vectors API you will meet in older code (and LangChain), and on-demand vs dedicated read nodes
from pinecone import ServerlessSpec
pc.create_index(name='legacy-notes', dimension=64, metric='cosine', spec=ServerlessSpec(cloud='aws', region='us-east-1'))
old = pc.index(host=pc.indexes.describe('legacy-notes').host)
old.upsert(vectors=[{'id': i, 'values': my_model(t), 'metadata': {'text': t, 'source': 'faq'}} for i, t in faqs.items()], namespace='faq')
time.sleep(0.4)
res = old.query(vector=my_model('can I pay when the parcel arrives'), top_k=2, namespace='faq', include_metadata=True, filter={'source': {'$eq': 'faq'}})
for m in res.matches: print('legacy query:', m.id, f'{m.score:.2f}', '|', m.metadata['text'])
stats = old.describe_index_stats()
print('stats: dimension', stats.dimension, '| total', stats.total_vector_count, '| namespaces', dict((k, v.vector_count) for k, v in stats.namespaces.items()))
node = 336.42                                                   # docs example: one b1 node a month in aws-us-east-1, in dollars
for shards, replicas in ((1, 1), (2, 2), (4, 3)):
    print(f'dedicated read nodes {shards} shard(s) x {replicas} replica(s) = {shards * replicas:>2} nodes, about {node * shards * replicas:>9,.2f} dollars a month before usage')`;
const OUT_LEGACY = String.raw`legacy query: faq-2 0.67 | Can I pay cash on delivery
legacy query: faq-1 0.40 | How long does delivery take to Multan
stats: dimension 64 | total 4 | namespaces {'faq': 4}
dedicated read nodes 1 shard(s) x 1 replica(s) =  1 nodes, about    336.42 dollars a month before usage
dedicated read nodes 2 shard(s) x 2 replica(s) =  4 nodes, about  1,345.68 dollars a month before usage
dedicated read nodes 4 shard(s) x 3 replica(s) = 12 nodes, about  4,037.04 dollars a month before usage`;
const PCN_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Index size: 2,000,000 records, 1,536 dims, 12-byte ids, 400 bytes of metadata each
print(f'P1 {2_000_000 * (12 + 1536 * 4 + 400) / 1e9:.2f} GB')

# P2. Read units a query: one shared namespace of 30 GB, or 300 tenants of 0.1 GB each
print(f'P2 shared {max(0.25, 30)} RU a query; per tenant {max(0.25, 0.1)} RU a query ({max(0.25, 30) / max(0.25, 0.1):.0f}x fewer)')

# P3. Requests to load 50,000 documents whose text Pinecone embeds (96 a request), and 50,000 of your own vectors at 8 KB each
print(f'P3 embedded text {math.ceil(50_000 / 96)} requests; own vectors {(2 * 1024 * 1024) // 8000} a request, {math.ceil(50_000 / ((2 * 1024 * 1024) // 8000))} requests')

# P4. Write units: 2,000 records of 2 KB, sent one at a time or 20 calls of 100
print(f'P4 one at a time {2000 * max(5, 2):,} WU; batched {20 * max(5, 200):,} WU')

# P5. Reciprocal rank fusion (k = 60): doc A is 1st in text and 4th in embed; doc B is 2nd in both
a = 1 / 61 + 1 / 64; b = 1 / 62 + 1 / 62
print(f'P5 A {a:.4f}, B {b:.4f} -> {"A" if a > b else "B"} ranks first')`;
const PCN_OUT_PRACTICE = String.raw`P1 13.11 GB
P2 shared 30 RU a query; per tenant 0.25 RU a query (120x fewer)
P3 embedded text 521 requests; own vectors 262 a request, 191 requests
P4 one at a time 10,000 WU; batched 4,000 WU
P5 A 0.0320, B 0.0323 -> B ranks first`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['index and schema', PY_INDEX],
  ['upsert and namespaces', PY_UPSERT],
  ['metadata filters', PY_FILTER],
  ['full-text and hybrid', PY_HYBRID],
  ['your own vectors', PY_OWN],
  ['limits and batching', PY_LIMITS],
  ['read and write units', PY_COST],
  ['multitenancy', PY_TENANTS],
  ['freshness, updates, deletes', PY_FRESH],
  ['legacy API and read nodes', PY_LEGACY],
  ['practice: solutions', PCN_PY_PRACTICE],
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

const PCN_QA = [
  card('1. What is Pinecone, and when would you choose it?', 'A fully managed, serverless vector database: you create an index through an API and Pinecone runs storage, indexing and scaling for you. Choose it when you want semantic or hybrid search in production without running servers, and you are fine with a cloud service and paying by usage. Choose a self-hosted option (Qdrant, Milvus, Weaviate, pgvector) when data must stay on your own machines, you need full control, or you already run Postgres and the data is small.'),
  card('2. Explain index, namespace and document.', 'An index is the top-level container with a schema that says which fields exist: dense vectors, sparse vectors, text with full-text search, text that Pinecone embeds, and filterable fields (step 1). A namespace splits an index into parts; every read and write targets one namespace. A document has an _id, the schema fields and extra metadata (step 2). Upserting the same _id replaces the whole document.'),
  card('3. What is the difference between the control plane and the data plane?', 'The control plane (api.pinecone.io) creates, describes, configures and deletes indexes, backups and so on. The data plane is each index’s own host: upsert, search, fetch, update, delete and namespaces go there. In code, pc.indexes.create or describe gives you the host, and pc.index(host=...) gives a client for it (step 1).'),
  card('4. How does metadata filtering work in Pinecone?', 'You pass a filter with operators: $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $exists, and $and, $or, $not. The filter limits the candidates and the search ranks only what remains (step 3). Metadata must be flat; lists hold strings; null is not allowed; a list as a filter value is rejected, so use $in. On a list field a filter matches if any value matches, and $ne excludes a document if any value equals it. Metadata is limited to 40 KB a document.'),
  card('5. Integrated embedding or bring your own vectors?', 'Integrated embedding: declare embed on a text field and Pinecone turns text into vectors on write and query, so there is one call and no model to run, but you are tied to Pinecone’s hosted models and limited to 96 documents a request (steps 2 and 6). Bring your own: you run any model and store a dense_vector field; you must use the same model for documents and queries (step 5 shows a different model returning the wrong answer) and the dimension must match the schema.'),
  card('6. How do you do hybrid search in Pinecone?', 'Combine semantic search with keyword search. Full-text (BM25) finds exact words and codes like KB-1024 or C920 that embeddings miss (step 4). In a document index you can filter by text, then rank by one signal, or run a text search and an embed search and merge the ranked lists with reciprocal rank fusion, which adds 1 / (k + rank) for each list. Rerank the top results with a reranker if quality matters most.'),
  card('7. How is Pinecone serverless priced, and how do you keep cost down?', 'Reads use read units: a query costs 1 RU per GB of the namespace it searches, at least 0.25; top_k and include_fields change egress, not RUs. Fetch costs 1 RU per 10 records. Writes use write units: 1 per KB, at least 5 a request. Storage is per GB (step 7). Keep cost down with small namespaces (46.12 vs 0.25 RU a query in step 7), batched writes (5,000 vs 1,000 WU), smaller vectors and only the metadata you need.'),
  card('8. How would you build a multi-tenant app on Pinecone?', 'Usually one namespace per tenant: searches cannot cross tenants, each query only pays for that tenant’s data, and offboarding is one namespace delete (step 8). A shared namespace with a tenant filter works too, but one missing filter leaks data between customers, as step 8 shows. For many tiny tenants check the plan’s namespace limit; for one huge tenant consider its own index.'),
  card('9. Is Pinecone read-after-write consistent?', 'No. Upserts, updates and deletes are accepted at once and applied shortly after, so a search right after an upsert can miss the new document (step 9). If you need the document straight away, poll fetch by id until it appears, or tolerate a short delay. Use update to change some fields without resending the document, and delete by id, by filter, or the whole namespace.'),
  card('10. On-demand or dedicated read nodes?', 'On-demand shares read capacity, bills per read unit and suits spiky or low traffic and many namespaces. Dedicated read nodes reserve hardware for one index for a fixed hourly price: shards add storage, replicas add query throughput, and the node count is shards times replicas (step 10). They suit large indexes with steady high query rates and need predictable latency. Older code uses the legacy Vectors API (upsert vectors, query with vector=); new projects should use document indexes.'),
];

const PCN_PRACTICE_CARDS = [
  card('P1. Index size', 'Estimate the size of an index with 2,000,000 records, 1,536 dimensions, 12-byte ids and 400 bytes of metadata each.'),
  card('P2. Read units', 'How many read units does a query cost on one shared namespace of 30 GB, and on one of 300 tenant namespaces of 0.1 GB each?'),
  card('P3. Batching', 'How many requests to load 50,000 documents whose text Pinecone embeds? And 50,000 of your own vectors at 8 KB each, with the 2 MB request limit?'),
  card('P4. Write units', 'You write 2,000 records of 2 KB. How many write units if you send them one at a time, and in 20 calls of 100?'),
  card('P5. Fusion', 'With reciprocal rank fusion (k = 60), document A is 1st in the text list and 4th in the embed list; document B is 2nd in both. Which ranks first?'),
  card('Say it out loud', 'In one minute: “We have 500 sellers, each with a product catalogue. Design product search on Pinecone.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '13-pinecone',
  code,
  factsTitle: 'Pinecone',
  factsFoot: 'Pinecone is a managed, serverless vector database. Define an index schema, write documents into namespaces, search by meaning, keywords or your own vectors with metadata filters, batch within the request limits, keep namespaces small for cost and tenant isolation, expect writes to appear a moment later, and pick on-demand or dedicated read nodes by traffic.',
  steps: [
  {
    label: 'Index',
    title: 'An index has a schema; the control plane manages indexes and the data plane reads and writes',
    kind: 'Concept',
    body: [
      '<strong>Pinecone</strong> is a <strong>managed, serverless vector database</strong>. You never run a server: you create an index through an API, write documents into it and search them. It builds on the ideas in 10 Vector Databases (nearest-neighbour search, filters), but Pinecone does the indexing, scaling and storage for you.',
      'A new index is a <strong>document index</strong> with a <strong>schema</strong>. Here the schema has a title with full-text search, a description that is searchable by keywords and that Pinecone <strong>embeds for you</strong> with llama-text-embed-v2, and three <strong>filterable</strong> fields: category, price and tags.',
      'The <strong>control plane</strong> (api.pinecone.io) creates, describes and deletes indexes. Each index has its own <strong>host</strong>, the <strong>data plane</strong>, where every upsert and search goes. With <strong>deletion protection</strong> enabled, our delete was refused.',
    ],
    example: { title: 'Setting up', steps: [
      'pc = Pinecone(api_key=...)',
      'Build a schema with SchemaBuilder',
      'pc.indexes.create(name, schema)',
      'index = pc.index(host=info.host)',
    ] },
    note: { title: 'In practice', text: 'Keep the API key in an environment variable, never in code. Older code calls pc.create_index(dimension=..., metric=...), which makes a legacy vector index (step 10). Pinecone also offers dedicated read nodes and other deployments, but serverless on-demand is the default.' },
    plain: [
      { term: 'index', means: 'The top-level store with a schema.', everyday: 'A database table with its column list.', ai: 'pc.indexes.create.' },
      { term: 'control plane', means: 'The API that manages indexes.', everyday: 'The office that opens new branches.', ai: 'api.pinecone.io.' },
      { term: 'data plane', means: 'The index host for reads and writes.', everyday: 'The branch where customers are served.', ai: 'pc.index(host=...).' },
    ],
    lines: part(1),
    facts: [
      { label: 'Schema fields', value: '5' },
      { label: 'Embedded field', value: 'description' },
      { label: 'Filterable', value: 'category, price, tags', hot: true },
      { label: 'Delete', value: 'refused, protected' },
    ],
    view: () => row(
      table({ title: 'the catalog schema', cols: ['type', 'used for'],
        rows: [['string', 'full-text search'], ['string', 'full-text + embed'], ['string', 'filter'], ['float', 'filter'], ['string list', 'filter']],
        lead: (i) => ['title', 'description', 'category', 'price', 'tags'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_INDEX, 'python', 'create_index.py'), output(OUT_INDEX, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Upsert',
    title: 'Upsert documents into a namespace: an _id, the schema fields and any extra metadata',
    kind: 'Step',
    body: [
      'A <strong>document</strong> is a flat JSON object: an <strong>_id</strong>, the schema fields, and any extra metadata such as in_stock. <strong>Upsert</strong> means insert, or replace if the _id already exists. We wrote 8 products for one seller, and Pinecone embedded 71 tokens of description text.',
      'Every write goes to a <strong>namespace</strong>, here seller-ali. Namespaces are created on first write. Upserting ali-1 again with a new price <strong>replaced the whole document</strong>: the price is now 2299.0. Fetch returned only ali-1, because a missing id is simply left out.',
      'The schema is enforced. The description field is embedded on write, so it is <strong>required</strong>: a document without it was rejected.',
    ],
    example: { title: 'One document', steps: [
      '_id: ali-1',
      'title and description: searchable text',
      'category, price, tags: filters',
      'in_stock: extra metadata',
    ] },
    note: { title: 'In practice', text: 'Choose _id values you can rebuild from your own database, such as the product id, so re-running an import updates rows instead of making duplicates. Metadata must be flat: no nested objects, no nulls, and lists only of strings.' },
    plain: [
      { term: 'upsert', means: 'Insert, or replace if the id exists.', everyday: 'Saving a contact again with a new number.', ai: 'documents.upsert.' },
      { term: 'namespace', means: 'A separate part of one index.', everyday: 'A folder inside a drive.', ai: 'namespace=\'seller-ali\'.' },
      { term: 'fetch', means: 'Read documents by id.', everyday: 'Looking up an order number.', ai: 'documents.fetch(ids=...).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Documents', value: '8' },
      { label: 'Tokens embedded', value: '71' },
      { label: 'Same _id again', value: 'replaced', hot: true },
      { label: 'Missing field', value: 'rejected' },
    ],
    view: () => row(
      table({ title: 'what happened', cols: ['result'],
        rows: [['8 written, 71 tokens'], ['price 2299.0'], ['only ali-1 returned'], ['rejected']],
        lead: (i) => ['upsert 8 products', 'upsert ali-1 again', 'fetch ali-1, ali-99', 'no description'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_UPSERT, 'python', 'upsert.py'), output(OUT_UPSERT, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Filters',
    title: 'Semantic search with metadata filters: the filter picks the candidates, then they are ranked',
    kind: 'Step',
    body: [
      'An <strong>embed</strong> search sends text; Pinecone embeds it with the field’s model and ranks by similarity. For “silent typing at night”, the Slim keyboard K30 (ali-4) scored 0.86.',
      'A <strong>filter</strong> narrows the candidates first. Operators: <strong>$eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $exists</strong>, combined with <strong>$and, $or, $not</strong>. Price &lt;= 4000 dropped the 8,999-rupee keyboard, and in stock plus keyboards left only ali-4.',
      'On a list field a filter matches if <strong>any</strong> value matches, so $ne wireless removed every product tagged wireless. A list as a filter value is <strong>rejected</strong>: use $in.',
    ],
    example: { title: 'Filter shapes', steps: [
      '{price: {$lte: 4000}}',
      '{tags: {$in: [travel]}}',
      '{$and: [{in_stock: {$eq: true}}, ...]}',
      '{price: {$gte: 5000, $lte: 9000}}',
    ] },
    note: { title: 'In practice', text: 'Put the fields you filter on in metadata when you write, because you cannot filter on what you did not store. Ask only for the fields you need with include_fields: a search returns just the id and score by default.' },
    plain: [
      { term: 'filter', means: 'Conditions a document must meet.', everyday: 'Shop filters for price and brand.', ai: 'filter={...}.' },
      { term: '$in', means: 'Matches any value in a list.', everyday: 'Size M or L.', ai: '{tags: {$in: [...]}}.' },
      { term: 'include_fields', means: 'Which fields to send back.', everyday: 'Choosing columns in a report.', ai: 'include_fields=[title].' },
    ],
    lines: part(3),
    facts: [
      { label: 'Best match', value: 'ali-4, 0.86' },
      { label: 'Price <= 4000', value: '2 left' },
      { label: 'Keyboards in stock', value: 'ali-4 only', hot: true },
      { label: 'Array value', value: 'rejected' },
    ],
    view: () => row(
      table({ title: 'silent typing at night', cols: ['matches'],
        rows: [['ali-4, ali-1, ali-3'], ['ali-4, ali-1'], ['ali-4'], ['rejected, use $in']],
        lead: (i) => ['no filter', 'price <= 4000', 'in stock, keyboards', 'category: [audio, power]'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_FILTER, 'python', 'filters.py'), output(OUT_FILTER, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 8 ? 'drop' : i === 7 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Hybrid',
    title: 'Full-text search finds exact words and codes; hybrid search merges it with semantic search',
    kind: 'Step',
    body: [
      'A <strong>text</strong> search ranks with <strong>BM25</strong>, the classic keyword score. Product codes like <strong>KB-1024</strong> and <strong>C920</strong> mean nothing to an embedding: the embed search ranked unrelated products near 0.04, while the text search found the right product at once.',
      'Text-match filters such as <strong>$match_phrase</strong> and $match_all filter on words in a full-text field: “slim keyboard” kept only ali-4.',
      'For <strong>hybrid</strong> search, run a text search and an embed search and merge them with <strong>reciprocal rank fusion</strong>: each list adds 1 / (60 + rank). Raw scores are on different scales, so fusion uses ranks. For “quiet wireless mouse M200”, ali-1 came first in both and led the fused list.',
    ],
    example: { title: 'Which search?', steps: [
      'Codes, names, exact words: text',
      'Meaning and synonyms: embed',
      'Real users mix both: hybrid',
      'Best quality: rerank the top results',
    ] },
    note: { title: 'In practice', text: '10 Hybrid Search covers the theory. A Pinecone search ranks by one kind of score per request, so do the fusion in your own code. Pinecone also hosts rerankers you can call on the merged top results.' },
    plain: [
      { term: 'BM25', means: 'A keyword relevance score.', everyday: 'Counting how often your search words appear.', ai: 'type: text.' },
      { term: 'hybrid search', means: 'Keyword and semantic search together.', everyday: 'Asking a librarian and checking the index.', ai: 'Text + embed.' },
      { term: 'RRF', means: 'Merging lists by rank.', everyday: 'Adding up positions from two judges.', ai: '1 / (60 + rank).' },
    ],
    lines: part(4),
    facts: [
      { label: 'Embed: KB-1024', value: 'wrong, 0.04' },
      { label: 'Text: KB-1024', value: 'ali-3, right', hot: true },
      { label: 'Text: C920', value: 'ali-8, right' },
      { label: 'Hybrid top', value: 'ali-1' },
    ],
    view: () => row(
      table({ title: 'top result', cols: ['embed', 'text'],
        rows: [['ali-7 (wrong)', 'ali-3'], ['ali-3 (wrong)', 'ali-8'], ['ali-1', 'ali-1']],
        lead: (i) => ['KB-1024', 'C920', 'quiet wireless mouse M200'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_HYBRID, 'python', 'hybrid.py'), output(OUT_HYBRID, { title: 'Output', tone: (i) => (i === 0 || i === 2 ? 'drop' : i === 1 || i === 3 ? 'keep' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Own vectors',
    title: 'Bring your own vectors: you embed with your model, Pinecone stores and searches the numbers',
    kind: 'Step',
    body: [
      'Instead of letting Pinecone embed text, you can declare a <strong>dense_vector</strong> field with a <strong>dimension</strong> and a <strong>metric</strong> (cosine, dotproduct or euclidean) and send vectors from <strong>your own model</strong>. Then you can use any model, including a fine-tuned or local one.',
      'The query must be embedded with the <strong>same model</strong> as the documents. With the same model, the charger question found “How do I return a faulty charger” at 0.85. A different model gave the wrong FAQ at 0.27, with no error.',
      'The dimension is fixed by the schema: a 128-number vector was <strong>rejected</strong> by a 64-dimension index. Changing models means re-embedding everything into a new index.',
    ],
    example: { title: 'Integrated or your own?', steps: [
      'Integrated: one call, no model to run',
      'Integrated: hosted models only, 96 a request',
      'Your own: any model, more code',
      'Your own: same model for queries, always',
    ] },
    note: { title: 'In practice', text: 'Store the model name and version with the index, for example in its name or tags, so nobody queries it with another model. A 1,024-number float vector is 4 KB a record before metadata, which drives storage and cost (step 7).' },
    plain: [
      { term: 'dense_vector', means: 'A field holding your vector.', everyday: 'A map location in numbers.', ai: 'Schema field type.' },
      { term: 'dimension', means: 'How many numbers each vector has.', everyday: 'How many columns a form has.', ai: '64 here, 1,024 for llama-text-embed-v2.' },
      { term: 'metric', means: 'How closeness is measured.', everyday: 'Straight-line or road distance.', ai: 'cosine, dotproduct, euclidean.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Same model', value: 'right FAQ, 0.85', hot: true },
      { label: 'Different model', value: 'wrong FAQ, 0.27' },
      { label: 'Wrong dimension', value: 'rejected' },
      { label: '1,024 floats', value: '4 KB a record' },
    ],
    view: () => row(
      table({ title: 'my charger stopped working', cols: ['top FAQ', 'score'],
        rows: [['return a faulty charger', '0.85'], ['deliver on Sunday', '0.27']],
        lead: (i) => ['same model', 'different model'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_OWN, 'python', 'own_vectors.py'), output(OUT_OWN, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 || i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Limits',
    title: 'Limits and batching: 1,000 documents or 2 MB a request, and 96 when Pinecone embeds the text',
    kind: 'Step',
    body: [
      'An upsert takes at most <strong>1,000 documents and 2 MB</strong>, and only <strong>96</strong> when the index embeds text for you. So 100,000 text documents need 1,042 requests, while 100,000 small metadata rows need 100.',
      'Your own vectors are large as JSON: at about 12 KB each for 1,024 dimensions, the 2 MB limit allows 174 a request. <strong>batch_upsert</strong> in the real client splits a list for you: 300 documents went in 4 batches with none failed. Sending 100 embedded documents in one call was rejected.',
      'Other limits worth knowing: <strong>_id up to 512 characters</strong>, <strong>40 KB of metadata</strong> a document, at most <strong>20,000 dimensions</strong>, and <strong>top_k up to 10,000</strong>. The client refused a 600-character id and top_k 20,000 before sending anything.',
    ],
    example: { title: 'Big imports', steps: [
      'Batch: batch_upsert or your own loop',
      'Run batches in parallel, retry failures',
      'Very large loads: import from object storage',
      'Log failed ids and resend only those',
    ] },
    note: { title: 'In practice', text: 'Fetch and delete take up to 1,000 ids a call, and $in or $nin take up to 10,000 values. For millions of records, Pinecone can import Parquet files from cloud storage, which suits a big first load better than upserting over the API.' },
    plain: [
      { term: 'batch', means: 'Many documents in one request.', everyday: 'Carrying a full basket, not one item a trip.', ai: 'batch_upsert.' },
      { term: '2 MB', means: 'The largest request allowed.', everyday: 'A weight limit on a parcel.', ai: 'Upsert size limit.' },
      { term: 'top_k', means: 'How many results to return.', everyday: 'Top 10 search results.', ai: '1 to 10,000.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Per request', value: '1,000 or 2 MB' },
      { label: 'Embedded text', value: '96 a request', hot: true },
      { label: 'batch_upsert', value: '300 in 4 batches' },
      { label: 'Metadata', value: '40 KB a document' },
    ],
    view: () => row(
      table({ title: 'loading 100,000 documents', cols: ['a request', 'requests'],
        rows: [['96', '1,042'], ['174', '575'], ['419', '239'], ['1,000', '100']],
        lead: (i) => ['text Pinecone embeds', '1,024-dim vectors', '384-dim vectors', 'small metadata rows'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_LIMITS, 'python', 'limits.py'), output(OUT_LIMITS, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i >= 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Cost',
    title: 'What it costs: a query is priced by the size of the namespace it searches',
    kind: 'Step',
    body: [
      'Serverless on-demand bills <strong>read units (RU)</strong>, <strong>write units (WU)</strong> and <strong>storage</strong>. A query costs <strong>1 RU per GB of the namespace</strong>, at least 0.25. top_k and include_fields do not change RUs, only egress bytes. A fetch costs 1 RU per 10 records.',
      'So namespace size matters most. 200 sellers with 50,000 products each is 46.1 GB. In one namespace, every query costs <strong>46.12 RU</strong>; with one namespace per seller (0.23 GB), each costs <strong>0.25 RU</strong>. For a million queries that is 46,120,000 against 250,000 RU.',
      'Writes cost 1 WU per KB, at least <strong>5 a request</strong>. 1,000 records of 1 KB sent one at a time cost 5,000 WU; in 10 calls of 100 they cost 1,000 WU. Storage is records × (id + dimensions × 4 + metadata) bytes: the docs example comes to 1.79 GB.',
    ],
    example: { title: 'Cutting the bill', steps: [
      'Small namespaces: one per tenant',
      'Batch writes',
      'Fewer dimensions, less metadata',
      'Cache answers to repeated questions',
    ] },
    note: { title: 'In practice', text: 'Prices per RU, WU and GB differ by plan and region, so check the pricing page and set budget alerts. Estimate cost from the namespace size each query searches, not from the total index size.' },
    plain: [
      { term: 'read unit', means: 'The meter for reads.', everyday: 'Units on an electricity bill.', ai: '1 RU per GB a query.' },
      { term: 'write unit', means: 'The meter for writes.', everyday: 'Postage by weight.', ai: '1 WU per KB, at least 5.' },
      { term: 'egress', means: 'Bytes sent back to you.', everyday: 'Mobile data used.', ai: 'Grows with top_k and fields.' },
    ],
    lines: part(7),
    facts: [
      { label: 'One namespace', value: '46.12 RU a query' },
      { label: 'Per seller', value: '0.25 RU a query', hot: true },
      { label: 'Writes one by one', value: '5,000 WU' },
      { label: 'Writes batched', value: '1,000 WU' },
    ],
    view: () => row(
      table({ title: '1 million queries, 200 sellers', cols: ['RU a query', 'total RU'],
        rows: [['46.12', '46,120,000'], ['0.25', '250,000']],
        lead: (i) => ['one namespace', 'namespace per seller'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_COST, 'python', 'cost.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tenants',
    title: 'Multitenancy: one namespace per customer keeps data apart and queries cheap',
    kind: 'Step',
    body: [
      'A SaaS app serves many customers from one index. The usual Pinecone pattern is <strong>one namespace per tenant</strong>: a search in seller-ali can only ever return Ali’s products.',
      'The other pattern is one <strong>shared namespace</strong> with a seller field and a filter on every query. It works, but <strong>one forgotten filter leaks data</strong>: without it, Ali’s search returned Sara’s wall clock first.',
      'Offboarding is simple with namespaces: <strong>delete the namespace</strong> in one call. In the shared namespace we had to delete by filter, which removed 2 rows.',
    ],
    example: { title: 'Choosing a layout', steps: [
      'Many tenants: namespace each',
      'Search across tenants: shared + filter',
      'One huge tenant: its own index',
      'Check the plan’s namespace limit',
    ] },
    note: { title: 'In practice', text: 'Namespace limits run from 100 an index on the Starter plan to 1,000,000 on Enterprise. Take the tenant id from the signed-in user on the server, never from the request body, so one customer cannot ask for another’s namespace.' },
    plain: [
      { term: 'tenant', means: 'One customer of a shared app.', everyday: 'One shop in a mall.', ai: 'A seller, a company.' },
      { term: 'isolation', means: 'Tenants cannot see each other’s data.', everyday: 'Separate lockers.', ai: 'Namespace per tenant.' },
      { term: 'offboarding', means: 'Removing a tenant’s data.', everyday: 'Clearing a shop when it leaves.', ai: 'namespaces.delete.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Namespace each', value: 'only own data', hot: true },
      { label: 'Shared + filter', value: 'works' },
      { label: 'Filter forgotten', value: 'data leaks' },
      { label: 'Offboard', value: 'one delete' },
    ],
    view: () => row(
      table({ title: 'Ali searches “something quiet”', cols: ['results'],
        rows: [['ali-1, ali-4, ali-7'], ['ali-1, ali-4, ali-3'], ['sara-1, ali-1, ali-4']],
        lead: (i) => ['namespace seller-ali', 'shared + seller filter', 'shared, no filter'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 0 ? 'keep' : '') }),
      col(codeBox(PY_TENANTS, 'python', 'tenants.py'), output(OUT_TENANTS, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Freshness',
    title: 'Freshness, updates and deletes: a write is accepted at once and searchable a moment later',
    kind: 'Step',
    body: [
      'Pinecone applies writes <strong>asynchronously</strong>. The upsert returns at once, but a search straight after it did not include the new laptop stand. In our stand-in it appeared after 336 ms; in Pinecone the delay varies, so never assume it.',
      'If the next step needs the document, <strong>poll fetch by id</strong> until it is there. Otherwise accept that new data shows up a little later.',
      '<strong>update</strong> changes some fields without resending the document: the price became 3499.0 and the title stayed. An update by filter put both power products on sale (matched_records 2). <strong>delete</strong> works by ids, by filter or for the whole namespace.',
    ],
    example: { title: 'Changing data', steps: [
      'Whole document: upsert again',
      'Some fields: update by id',
      'Many documents: update by filter',
      'Remove: delete by id or filter',
    ] },
    note: { title: 'In practice', text: 'Keep your main database as the source of truth and sync changes to Pinecone, for example from a queue. Tests that upsert and then search at once will fail now and then, so wait for the document first.' },
    plain: [
      { term: 'eventual consistency', means: 'Reads catch up with writes shortly after.', everyday: 'A bank transfer that shows later.', ai: 'Async writes.' },
      { term: 'update', means: 'Change some fields only.', everyday: 'Editing one line of an address.', ai: 'documents.update.' },
      { term: 'delete by filter', means: 'Remove all that match.', everyday: 'Clearing every expired coupon.', ai: 'delete(filter=...).' },
    ],
    lines: part(9),
    facts: [
      { label: 'Right after upsert', value: 'not found' },
      { label: 'Visible after', value: '336 ms here', hot: true },
      { label: 'Update price', value: 'title kept' },
      { label: 'On sale by filter', value: '2 matched' },
    ],
    view: () => row(
      table({ title: 'the laptop stand, ali-9', cols: ['result'],
        rows: [['not in results'], ['found after 336 ms'], ['price 3499.0, title kept'], ['gone']],
        lead: (i) => ['search at once', 'poll fetch', 'update price', 'delete'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_FRESH, 'python', 'freshness.py'), output(OUT_FRESH, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Legacy, nodes',
    title: 'The legacy Vectors API in older code, and on-demand or dedicated read nodes',
    kind: 'Step',
    body: [
      'Much existing code, including many LangChain examples, uses the <strong>legacy Vectors API</strong>: pc.create_index(dimension, metric, spec=ServerlessSpec(...)), then upsert(vectors=[{id, values, metadata}]) and query(vector=..., top_k, filter, include_metadata). Our query found “Can I pay cash on delivery” at 0.67. Legacy indexes keep working; new projects should use document indexes.',
      '<strong>On-demand</strong> reads share capacity and bill per RU: right for spiky or low traffic and many namespaces. <strong>Dedicated read nodes</strong> reserve hardware for one index at a fixed hourly rate, with all data kept warm and no read rate limits, but only one namespace.',
      'Size dedicated nodes as <strong>shards × replicas</strong>: shards add storage, replicas add queries per second. With the docs’ example of 336.42 dollars a month per node, 2 × 2 is about 1,345.68 dollars a month before usage. Idle nodes still cost money.',
    ],
    example: { title: 'Which to pick?', steps: [
      'Prototype or spiky traffic: on-demand',
      'Many tenants: on-demand, namespaces',
      'Steady high QPS, big index: dedicated',
      'Predictable latency needed: dedicated',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: schema and namespaces, filters before ranking, text plus embed with fusion for hybrid search, the same model for documents and queries, batching within limits, cost from namespace size, a namespace per tenant, asynchronous writes, and on-demand versus dedicated read nodes. Then say when you would not use Pinecone: data that must stay on your own servers, or a small dataset that fits in Postgres with pgvector.' },
    plain: [
      { term: 'legacy index', means: 'An index from the older Vectors API.', everyday: 'An older model that still works.', ai: 'create_index(dimension=...).' },
      { term: 'shard', means: 'A slice of the data on its own node.', everyday: 'Splitting files across cabinets.', ai: 'Adds storage.' },
      { term: 'replica', means: 'A copy that serves reads.', everyday: 'More cashiers at the same till.', ai: 'Adds throughput.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Legacy query', value: 'faq-2, 0.67' },
      { label: 'On-demand', value: 'per read unit' },
      { label: 'Dedicated 2 × 2', value: 'about 1,345.68 dollars', hot: true },
      { label: 'Nodes', value: 'shards × replicas' },
    ],
    view: () => row(
      col(
        table({ title: 'on-demand or dedicated', cols: ['best for'],
          rows: [['spiky traffic, many namespaces'], ['steady high QPS, one namespace'], ['prototypes, batch jobs']], lead: (i) => ['on-demand', 'dedicated read nodes', 'on-demand'][i] }),
        callout('Define a schema, keep one namespace per tenant, filter before ranking, use text plus embed search for hybrid, embed queries with the same model, batch writes, size cost by namespace, wait for writes before relying on them, and choose read capacity by traffic.', 'hot'),
      ),
      col(codeBox(PY_LEGACY, 'python', 'legacy_and_nodes.py'), output(OUT_LEGACY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Pinecone',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 4, 7 and 8 come up most: the data model, metadata filters, how serverless pricing works, and multitenancy with namespaces. Be ready to say when you would pick Pinecone and when a self-hosted database.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe product or document search you would build on Pinecone: the schema, how text is embedded, the namespace layout, filters, hybrid search, how you keep it in sync with your main database, and what it would cost.' },
    view: () => row(col(...PCN_QA.slice(0, 5)), col(...PCN_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is storage; 2 is read units; 3 is batching; 4 is write units; 5 is rank fusion.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Create a free Pinecone account and a document index for your own notes or a product list, with a text field that Pinecone embeds and two filterable fields. Load it with batch_upsert, build a search page with filters and hybrid search (text plus embed with RRF), use one namespace per user, and log the read units each search uses.' },
    lines: part(11),
    view: () => row(
      col(...PCN_PRACTICE_CARDS),
      col(
        codeBox(PCN_PY_PRACTICE, 'python', 'practice.py'),
        output(PCN_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
