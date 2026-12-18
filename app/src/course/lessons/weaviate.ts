// 13 · Weaviate: an open-source vector database you can run yourself.
// Collections with properties and named vectors, vectorizer modules, importing
// with deterministic UUIDs, semantic search with near_text, filters and
// tokenization, BM25 and hybrid search with alpha and fusion types, bringing your
// own vectors (near_vector, near_object), multi-tenancy and tenant states, vector
// index types and compression with memory sizing, replication and consistency
// levels, and generative search (RAG in one call).
//
// The machine that ran this lesson could not run Docker or download Weaviate's
// server. So the snippets call a small stand-in server on localhost that answers
// Weaviate's REST API (schema, tenants) and gRPC API (search, batch, aggregate,
// tenants) with the real message formats. It plays the text2vec-openai and
// generative-openai modules with a stand-in embedding (hashed words, a tiny
// synonym list and letter triples) and scripted answers, and stores everything in
// one process (no replication). The weaviate Python client is the real one
// (weaviate-client 4.25.1, Python 3.13). Defaults, limits and formulas are from
// Weaviate's docs (December 2026). Every output below was printed by running the
// code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_COLLECTION = String.raw`import json, time, threading, hashlib, re, math, uuid as uuidlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent import futures
import numpy as np, grpc
from google.protobuf.json_format import MessageToDict
from weaviate.proto.v1 import weaviate_pb2_grpc, search_get_pb2 as sg, base_pb2, properties_pb2 as pp, batch_pb2, generative_pb2, aggregate_pb2, tenants_pb2, health_weaviate_pb2 as hp
import weaviate, logging
logging.getLogger('weaviate-client').setLevel(logging.CRITICAL)   # the client also logs batch errors; the snippets print them
# Weaviate is an open-source database you run with Docker or use on Weaviate Cloud. This machine can do
# neither, so the snippets talk to a small stand-in server on localhost that answers Weaviate's REST API
# (schema, tenants, objects) and its gRPC API (search, batch) with the real message formats. The weaviate
# Python client is the real one. The stand-in plays the text2vec-openai and generative-openai modules with
# hashed words, a tiny synonym list and letter triples instead of OpenAI, and scripted answers.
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
    return v / (np.linalg.norm(v) or 1)
def words(t): return re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', str(t).lower())
def bm25(query, docs, k1=1.2, b=0.75):
    toks = {i: words(t) for i, t in docs.items()}; n = len(docs) or 1
    avg = sum(len(t) for t in toks.values()) / n or 1; out = {}
    for i, t in toks.items():
        s = 0.0
        for q in set(words(query)):
            df = sum(q in d for d in toks.values()); tf = t.count(q)
            if tf: s += math.log(1 + (n - df + 0.5) / (df + 0.5)) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avg))
        out[i] = s
    return out
SEEN = {}                                 # what the last request asked for (step 9 reads it)
SCHEMA, DATA = {}, {}                     # DATA[collection][tenant] = {uuid: {'props': {...}, 'vectors': {name: np.array}}}
TENANTS = {}                              # TENANTS[collection][tenant] = 'ACTIVE' | 'INACTIVE'
class StandInError(Exception): pass
def vector_names(cls): return list((cls.get('vectorConfig') or {}).keys())
def vectorize(cls, props):
    out = {}
    for name, cfg in (cls.get('vectorConfig') or {}).items():
        mod = next(iter(cfg['vectorizer']))
        if mod == 'none': continue
        src = cfg['vectorizer'][mod].get('properties') or [p['name'] for p in cls['properties'] if p['dataType'] == ['text']]
        out[name] = embed(' '.join(str(props.get(p, '')) for p in src))
    return out
def space(coll, tenant):
    cls = SCHEMA[coll]
    if (cls.get('multiTenancyConfig') or {}).get('enabled'):
        if not tenant: raise StandInError(f'class {coll} has multi-tenancy enabled, but request was without tenant')
        st = TENANTS.get(coll, {}).get(tenant)
        if st is None: raise StandInError(f'tenant not found: "{tenant}"')
        if st != 'ACTIVE': raise StandInError(f'tenant "{tenant}" is not active')
    return DATA.setdefault(coll, {}).setdefault(tenant or '', {})
def val(v):                                # proto Value -> python
    k = v.WhichOneof('kind')
    if k == 'list_value':
        lk = v.list_value.WhichOneof('kind'); return list(getattr(v.list_value, lk).values)
    return getattr(v, k)
def to_value(x):
    if isinstance(x, bool): return pp.Value(bool_value=x)
    if isinstance(x, (int, float)): return pp.Value(number_value=float(x))
    if isinstance(x, list): return pp.Value(list_value=pp.ListValue(text_values=pp.TextValues(values=[str(i) for i in x])))
    return pp.Value(text_value=str(x))
OPS = {v: k for k, v in base_pb2.Filters.Operator.items()}
def passes(props, f, uid):
    op = OPS[f.operator]
    if op == 'OPERATOR_AND': return all(passes(props, g, uid) for g in f.filters)
    if op == 'OPERATOR_OR': return any(passes(props, g, uid) for g in f.filters)
    if op == 'OPERATOR_NOT': return not passes(props, f.filters[0], uid)
    name = f.target.property if f.HasField('target') else f.on[0]
    v = uid if name == '_id' else props.get(name)
    kind = f.WhichOneof('test_value')
    x = getattr(f, kind); x = list(x.values) if kind.endswith('_array') else x
    if op == 'OPERATOR_IS_NULL': return (v is None) == x
    if v is None: return False
    if op == 'OPERATOR_EQUAL': return v == x
    if op == 'OPERATOR_NOT_EQUAL': return v != x
    if op == 'OPERATOR_GREATER_THAN': return v > x
    if op == 'OPERATOR_GREATER_THAN_EQUAL': return v >= x
    if op == 'OPERATOR_LESS_THAN': return v < x
    if op == 'OPERATOR_LESS_THAN_EQUAL': return v <= x
    if op == 'OPERATOR_LIKE': return re.fullmatch(re.escape(x).replace('\\*', '.*').replace('\\?', '.'), str(v), re.I) is not None
    vs = v if isinstance(v, list) else [v]
    if op == 'OPERATOR_CONTAINS_ANY': return any(a in x for a in vs)
    if op == 'OPERATOR_CONTAINS_ALL': return all(a in vs for a in x)
    if op == 'OPERATOR_CONTAINS_NONE': return not any(a in x for a in vs)
    raise StandInError(f'operator {op} not supported by the stand-in')
def query_vector(cls, req_vecs, text, target):
    if text is not None: return embed(text)
    if len(req_vecs): return np.array(req_vecs)
def target_of(cls, msg):
    names = list(msg.target_vectors) or list(msg.targets.target_vectors) if msg is not None else []
    if names: return names[0]
    if len(vector_names(cls)) > 1: raise StandInError(f'{len(vector_names(cls))} named vectors in this collection, so the search must name a target vector')
    return (vector_names(cls) or ['default'])[0]
def unpack(vb): return np.frombuffer(vb, dtype='<f4').astype(float)
def answer(prompt, props):
    p = prompt
    for k, v in props.items(): p = p.replace('{' + k + '}', str(v))
    if 'Urdu' in p: return f'{props.get("title")}: behtareen intikhab, sirf {props.get("price"):,.0f} rupees mein.'
    return f'{props.get("title")} for {props.get("price"):,.0f} rupees: {props.get("description", "")}.'
class Search(weaviate_pb2_grpc.WeaviateServicer):
    def Search(self, req, ctx):
        try: return self.search(req)
        except StandInError as e: ctx.abort(grpc.StatusCode.UNKNOWN, f'explorer: get class: vector search: object vector search at index {req.collection.lower()}: {e}')
    def search(self, req):
        SEEN['consistency'] = base_pb2.ConsistencyLevel.Name(req.consistency_level)
        t0 = time.time(); cls = SCHEMA[req.collection]; objs = space(req.collection, req.tenant)
        rows = [(u, o) for u, o in objs.items() if not req.HasField('filters') or passes(o['props'], req.filters, u)]
        scored = None                                           # list of (uuid, distance or None, score or None)
        if req.HasField('near_text') or req.HasField('near_vector'):
            m = req.near_text if req.HasField('near_text') else req.near_vector
            tgt = target_of(cls, m)
            q = embed(' '.join(m.query)) if req.HasField('near_text') else (unpack(m.vector_bytes) if m.vector_bytes else unpack(m.vectors[0].vector_bytes) if len(m.vectors) else np.array(m.vector))
            ds = [(u, float(1 - o['vectors'][tgt] @ q / (np.linalg.norm(o['vectors'][tgt]) * np.linalg.norm(q))), None) for u, o in rows if tgt in o['vectors']]
            if m.HasField('distance'): ds = [d for d in ds if d[1] <= m.distance]
            scored = sorted(ds, key=lambda d: d[1])
        elif req.HasField('near_object'):
            tgt = target_of(cls, req.near_object); q = objs[req.near_object.id]['vectors'][tgt]
            scored = sorted([(u, max(0.0, float(1 - o['vectors'][tgt] @ q)), None) for u, o in rows if tgt in o['vectors']], key=lambda d: d[1])
        elif req.HasField('bm25_search') or req.HasField('hybrid_search'):
            h = req.hybrid_search if req.HasField('hybrid_search') else None
            b = req.bm25_search if h is None else h
            props = list(b.properties) or [p['name'] for p in cls['properties'] if p['dataType'] == ['text']]
            kw = {}
            for p in props:
                for u, s in bm25(b.query, {u: o['props'].get(p, '') for u, o in objs.items()}).items():
                    kw[u] = kw.get(u, 0) + s
            ok = {u for u, _ in rows}; kw = {u: s for u, s in kw.items() if s > 0 and u in ok}
            if h is None:
                scored = sorted([(u, None, s) for u, s in kw.items()], key=lambda d: -d[2])
            else:
                alpha = h.alpha_param if h.HasField('alpha_param') else 0.75    # server default 0.75
                tgt = target_of(cls, h); q = embed(h.query)
                vec = {u: float(o['vectors'][tgt] @ q) for u, o in rows if tgt in o['vectors']}
                fused = {}
                if h.fusion_type == 1:                                  # ranked fusion: 1 / (rank + 60)
                    for weight, lst in ((alpha, vec), (1 - alpha, kw)):
                        for r, (u, _) in enumerate(sorted(lst.items(), key=lambda t: -t[1])):
                            fused[u] = fused.get(u, 0) + weight / (r + 60)
                else:                                                   # relative score fusion: min-max, then weighted sum
                    for weight, lst in ((alpha, vec), (1 - alpha, kw)):
                        if not lst: continue
                        lo, hi = min(lst.values()), max(lst.values())
                        for u, s in lst.items(): fused[u] = fused.get(u, 0) + weight * ((s - lo) / (hi - lo) if hi > lo else 1.0)
                scored = sorted([(u, None, s) for u, s in fused.items()], key=lambda d: -d[2])
        else:
            scored = [(u, None, None) for u, _ in rows]
        scored = scored[req.offset: req.offset + (req.limit or 10)]
        allp = not req.HasField('properties') or req.properties.return_all_nonref_properties
        want = set(req.properties.non_ref_properties); results = []
        for u, dist, score in scored:
            o = objs[u]; props = {k: v for k, v in o['props'].items() if allp or k in want}
            md = sg.MetadataResult(id=u, id_as_bytes=uuidlib.UUID(u).bytes, creation_time_unix=o['created'], creation_time_unix_present=True,
                                   last_update_time_unix=o['updated'], last_update_time_unix_present=True)
            if req.metadata.vector or len(req.metadata.vectors):
                for name, vec in o['vectors'].items():
                    md.vectors.append(base_pb2.Vectors(name=name, vector_bytes=np.asarray(vec, dtype='<f4').tobytes()))
            if dist is not None: md.distance, md.distance_present, md.certainty, md.certainty_present = dist, True, 1 - dist / 2, True
            if score is not None: md.score, md.score_present = score, True
            r = sg.SearchResult(properties=sg.PropertiesResult(non_ref_props=pp.Properties(fields={k: to_value(v) for k, v in props.items()}), target_collection=req.collection), metadata=md)
            if req.HasField('generative') and req.generative.HasField('single'):
                r.generative.CopyFrom(generative_pb2.GenerativeResult(values=[generative_pb2.GenerativeReply(result=answer(req.generative.single.prompt, o['props']))]))
            results.append(r)
        reply = sg.SearchReply(took=time.time() - t0, results=results)
        if req.HasField('generative') and req.generative.HasField('grouped'):
            items = [objs[u]['props'] for u, _, _ in scored]
            text = f'For "{req.generative.grouped.task}": best value is ' + min(items, key=lambda p: p['price'])['title'] + '.'
            reply.generative_grouped_results.CopyFrom(generative_pb2.GenerativeResult(values=[generative_pb2.GenerativeReply(result=text)]))
        return reply
    def Aggregate(self, req, ctx):                               # only the object count (len(collection)) is played
        try: objs = space(req.collection, req.tenant)
        except StandInError as e: ctx.abort(grpc.StatusCode.UNKNOWN, str(e))
        n = sum(1 for u, o in objs.items() if not req.HasField('filters') or passes(o['props'], req.filters, u))
        return aggregate_pb2.AggregateReply(took=0.0, single_result=aggregate_pb2.AggregateReply.Single(objects_count=n))
    def TenantsGet(self, req, ctx):
        ts = TENANTS.get(req.collection, {}); names = list(req.names.values) if req.HasField('names') else list(ts)
        return tenants_pb2.TenantsGetReply(took=0.0, tenants=[tenants_pb2.Tenant(name=n, activity_status=tenants_pb2.TenantActivityStatus.Value('TENANT_ACTIVITY_STATUS_' + ts[n])) for n in names if n in ts])
    def BatchObjects(self, req, ctx):
        errors = []
        for i, ob in enumerate(req.objects):
            try:
                props = MessageToDict(ob.properties.non_ref_properties)
                for arr in ob.properties.text_array_properties: props[arr.prop_name] = list(arr.values)
                for arr in ob.properties.number_array_properties: props[arr.prop_name] = list(arr.values)
                cls = SCHEMA[ob.collection]; objs = space(ob.collection, ob.tenant)
                types = {p['name']: p['dataType'][0] for p in cls['properties']}
                for k, v in props.items():
                    want = types.get(k)
                    if want == 'number' and not isinstance(v, (int, float)): raise StandInError(f"property '{k}' must be a number, got {v!r}")
                    if want == 'text' and not isinstance(v, str): raise StandInError(f"property '{k}' must be text, got {v!r}")
                vecs = vectorize(cls, props)
                for v in ob.vectors: vecs[v.name or 'default'] = unpack(v.vector_bytes)
                if ob.vector_bytes: vecs['default'] = unpack(ob.vector_bytes)
                for name, cfg in (cls.get('vectorConfig') or {}).items():
                    dims = cfg.get('dims')
                    if name in vecs and dims and len(vecs[name]) != dims: raise StandInError(f'new node has a vector with length {len(vecs[name])}. Existing nodes have vectors with length {dims}')
                    if name in vecs and not dims: cfg['dims'] = len(vecs[name])
                now = int(time.time() * 1000); old = objs.get(ob.uuid)
                objs[ob.uuid] = {'props': props, 'vectors': vecs, 'created': old['created'] if old else now, 'updated': now}
            except StandInError as e: errors.append(batch_pb2.BatchObjectsReply.BatchError(index=i, error=str(e)))
        return batch_pb2.BatchObjectsReply(took=0.01, errors=errors)
class Rest(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj, code=200):
        body = json.dumps(obj).encode() if obj is not None else b''
        self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def handle_any(self):
        n = int(self.headers.get('Content-Length') or 0); b = json.loads(self.rfile.read(n)) if n else None
        p = self.path.split('?')[0]
        try: self.route(self.command, p, b)
        except StandInError as e: self.send({'error': [{'message': str(e)}]}, 422)
    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = handle_any
    def route(self, m, p, b):
        if p == '/v1/meta': return self.send({'version': '1.36.7', 'modules': {'text2vec-openai': {}, 'generative-openai': {}}, 'hostname': 'http://[::]:8080'})
        if p in ('/v1/.well-known/ready', '/v1/.well-known/live'): return self.send(None)
        if p == '/v1/schema' and m == 'POST':
            if b['class'] in SCHEMA: raise StandInError(f'class name {b["class"]} already exists')
            b.setdefault('multiTenancyConfig', {'enabled': False}); SCHEMA[b['class']] = b; return self.send(b)
        if p == '/v1/schema' and m == 'GET': return self.send({'classes': list(SCHEMA.values())})
        mt = re.match(r'/v1/schema/(\w+)/tenants$', p)
        if mt:
            c = mt.group(1); ts = TENANTS.setdefault(c, {})
            if m == 'POST':
                for t in b: ts[t['name']] = t.get('activityStatus', 'ACTIVE').replace('HOT', 'ACTIVE').replace('COLD', 'INACTIVE')
                return self.send(b)
            if m == 'PUT':
                for t in b: ts[t['name']] = t['activityStatus'].replace('HOT', 'ACTIVE').replace('COLD', 'INACTIVE')
                return self.send([{'name': k, 'activityStatus': v} for k, v in ts.items() if k in {t['name'] for t in b}])
            if m == 'GET': return self.send([{'name': k, 'activityStatus': v} for k, v in ts.items()])
            if m == 'DELETE':
                for t in b: ts.pop(t, None); DATA.get(c, {}).pop(t, None)
                return self.send(None)
        mc = re.match(r'/v1/schema/(\w+)$', p)
        if mc and m == 'GET':
            if mc.group(1) not in SCHEMA: return self.send(None, 404)
            return self.send(SCHEMA[mc.group(1)])
        if mc and m == 'DELETE': SCHEMA.pop(mc.group(1), None); DATA.pop(mc.group(1), None); return self.send(None)
        mo = re.match(r'/v1/objects/(\w+)/([0-9a-f-]+)$', p)
        if mo and m == 'GET':
            c, u = mo.groups(); objs = space(c, None)
            if u not in objs: return self.send(None, 404)
            return self.send({'class': c, 'id': u, 'properties': objs[u]['props'], 'creationTimeUnix': 0, 'lastUpdateTimeUnix': 0})
        if mo and m == 'PATCH':
            c, u = mo.groups(); objs = space(c, (b or {}).get('tenant')); objs[u]['props'].update(b['properties'])
            objs[u]['vectors'].update(vectorize(SCHEMA[c], objs[u]['props'])); return self.send(None, 204)
        if mo and m == 'DELETE':
            c, u = mo.groups(); space(c, None).pop(u, None); return self.send(None, 204)
        self.send(None, 404)
def serve():
    rest = ThreadingHTTPServer(('127.0.0.1', 0), Rest); threading.Thread(target=rest.serve_forever, daemon=True).start()
    g = grpc.server(futures.ThreadPoolExecutor(8)); weaviate_pb2_grpc.add_WeaviateServicer_to_server(Search(), g)
    R = hp.WeaviateHealthCheckResponse
    g.add_generic_rpc_handlers((grpc.method_handlers_generic_handler('grpc.health.v1.Health', {'Check': grpc.unary_unary_rpc_method_handler(
        lambda r, c: R(status=R.SERVING), request_deserializer=hp.WeaviateHealthCheckRequest.FromString, response_serializer=R.SerializeToString)}),))
    port = g.add_insecure_port('127.0.0.1:0'); g.start()
    return rest.server_address[1], port, g
HTTP_PORT, GRPC_PORT, _keep = serve()                    # keep a reference, or the gRPC server is garbage-collected

# 1. Connect, then create a collection: properties (the schema) plus named vectors made by a vectorizer module
from weaviate.classes.config import Configure, Property, DataType, Tokenization
client = weaviate.connect_to_local(port=HTTP_PORT, grpc_port=GRPC_PORT,        # real code: connect_to_local() -> 8080 and 50051
                                   headers={'X-OpenAI-Api-Key': 'your-openai-key'})  # the module calls OpenAI with this key
print('ready:', client.is_ready(), '| server version:', client.get_meta()['version'])
products = client.collections.create(
    'Product',
    properties=[Property(name='title', data_type=DataType.TEXT),
                Property(name='description', data_type=DataType.TEXT),
                Property(name='category', data_type=DataType.TEXT, tokenization=Tokenization.FIELD),  # whole value = one token
                Property(name='price', data_type=DataType.NUMBER),
                Property(name='tags', data_type=DataType.TEXT_ARRAY),
                Property(name='in_stock', data_type=DataType.BOOL)],
    vector_config=[Configure.Vectors.text2vec_openai(name='text_vec', source_properties=['title', 'description']),
                   Configure.Vectors.self_provided(name='image_vec')],                 # you bring this one yourself
    generative_config=Configure.Generative.openai())
cfg = SCHEMA['Product']
for p in cfg['properties']: print(f"{p['name']:<12}", p['dataType'][0])
for name, v in cfg['vectorConfig'].items(): print('vector', name, '->', list(v['vectorizer'])[0], '| index:', v['vectorIndexType'])
try:
    client.collections.create('Product')
except Exception as e:
    print('second create refused:', type(e).__name__, '|', e.status_code, e.error['error'][0]['message'])`;
const OUT_COLLECTION = String.raw`ready: True | server version: 1.36.7
title        text
description  text
category     text
price        number
tags         text[]
in_stock     boolean
vector text_vec -> text2vec-openai | index: hnsw
vector image_vec -> none | index: hnsw
second create refused: UnexpectedStatusCodeError | 422 class name Product already exists`;
const PY_IMPORT = String.raw`# 2. Insert objects: properties go in, Weaviate makes the vectors, ids come from generate_uuid5
from weaviate.util import generate_uuid5
ali = [
 {'sku': 'ali-1', 'title': 'Wireless mouse M200', 'description': 'Quiet wireless mouse with silent clicks for office work', 'category': 'accessories', 'price': 2499.0, 'tags': ['wireless', 'office'], 'in_stock': True},
 {'sku': 'ali-2', 'title': 'Gaming mouse G7', 'description': 'Fast wired gaming mouse with RGB lights and 7 buttons', 'category': 'accessories', 'price': 5999.0, 'tags': ['gaming'], 'in_stock': True},
 {'sku': 'ali-3', 'title': 'Mechanical keyboard KB-1024', 'description': 'Loud clicky mechanical keyboard with blue switches', 'category': 'keyboards', 'price': 8999.0, 'tags': ['gaming', 'mechanical'], 'in_stock': False},
 {'sku': 'ali-4', 'title': 'Slim keyboard K30', 'description': 'Silent low profile keyboard for typing at night', 'category': 'keyboards', 'price': 3499.0, 'tags': ['office', 'wireless'], 'in_stock': True},
 {'sku': 'ali-5', 'title': 'USB-C charger 65W', 'description': 'Fast charger for laptop and phone with USB-C cable', 'category': 'power', 'price': 4499.0, 'tags': ['travel'], 'in_stock': True},
 {'sku': 'ali-6', 'title': 'Power bank 20000mAh', 'description': 'Large battery pack to charge your phone on long trips', 'category': 'power', 'price': 6999.0, 'tags': ['travel'], 'in_stock': True},
 {'sku': 'ali-7', 'title': 'Noise cancelling headphones H9', 'description': 'Over ear headphones that block traffic and office noise', 'category': 'audio', 'price': 14999.0, 'tags': ['wireless', 'travel'], 'in_stock': True},
 {'sku': 'ali-8', 'title': 'Webcam 1080p C920', 'description': 'Clear HD camera for video calls and online classes', 'category': 'accessories', 'price': 7499.0, 'tags': ['office'], 'in_stock': False},
]
from weaviate.classes.data import DataObject
objs = [DataObject(properties={k: v for k, v in p.items() if k != 'sku'}, uuid=generate_uuid5(p['sku'])) for p in ali]
r = products.data.insert_many(objs)
print('inserted:', len(r.uuids), '| errors:', r.has_errors)
print('ali-1 ->', generate_uuid5('ali-1'), '(same sku, same uuid every time)')
again = products.data.insert_many([DataObject(properties=dict(objs[0].properties, price=2299.0), uuid=generate_uuid5('ali-1'))])
o = products.query.fetch_object_by_id(generate_uuid5('ali-1'), include_vector=True)
print('ali-1 price now', o.properties['price'], '| vectors:', {k: len(v) for k, v in o.vector.items()})   # stand-in: 256; text-embedding-3-small: 1536
print('objects in Product:', len(products))
try:
    products.data.insert_many([DataObject(properties={'title': 'Mouse pad', 'price': 'cheap'}, uuid=generate_uuid5('ali-9'))])
except Exception as e:
    print(type(e).__name__, '->', str(e).split(': ')[-1])`;
const OUT_IMPORT = String.raw`inserted: 8 | errors: False
ali-1 -> 4ddd7298-8060-55ff-b904-e761c1bc0449 (same sku, same uuid every time)
ali-1 price now 2299.0 | vectors: {'text_vec': 256}
objects in Product: 8
WeaviateInsertManyAllFailedError -> property 'price' must be a number, got 'cheap'`;
const PY_NEARTEXT = String.raw`# 3. Semantic search: near_text turns the query into a vector with the same module, then finds the nearest objects
from weaviate.classes.query import MetadataQuery
res = products.query.near_text(query='something quiet for typing at the office', target_vector='text_vec',
                               limit=3, return_metadata=MetadataQuery(distance=True),
                               return_properties=['title', 'price'])
for o in res.objects:
    print(f"{o.properties['title']:<31} distance {o.metadata.distance:.2f}  price {o.properties['price']:,.0f}")
close = products.query.near_text(query='charge my phone on a trip', target_vector='text_vec', distance=0.75,
                                 return_metadata=MetadataQuery(distance=True))
print('within distance 0.75:', [(o.properties['title'], round(o.metadata.distance, 2)) for o in close.objects])
try:
    products.query.near_text(query='quiet mouse', limit=2)                     # two named vectors: which one?
except Exception as e:
    print('no target_vector ->', str(e).split('index product: ')[-1].split('.')[0])`;
const OUT_NEARTEXT = String.raw`Wireless mouse M200             distance 0.41  price 2,299
Slim keyboard K30               distance 0.46  price 3,499
Noise cancelling headphones H9  distance 0.60  price 14,999
within distance 0.75: [('Power bank 20000mAh', 0.18), ('USB-C charger 65W', 0.56), ('Noise cancelling headphones H9', 0.72)]
no target_vector -> 2 named vectors in this collection, so the search must name a target vector`;
const PY_FILTERS = String.raw`# 4. Filters: Filter.by_property(...) with & and |; a filter is applied before the nearest neighbours are picked
from weaviate.classes.query import Filter
show = lambda res: [o.properties['title'] for o in res.objects]
cheap_stock = Filter.by_property('price').less_than(5000) & Filter.by_property('in_stock').equal(True)
print('under 5,000 and in stock:', show(products.query.fetch_objects(filters=cheap_stock)))
office = Filter.by_property('tags').contains_any(['office', 'gaming']) & Filter.by_property('category').not_equal('keyboards')
print('office or gaming, not keyboards:', show(products.query.fetch_objects(filters=office)))
print('title like *keyboard*:', show(products.query.fetch_objects(filters=Filter.by_property('title').like('*keyboard*'))))
either = Filter.by_property('category').equal('audio') | Filter.by_property('price').greater_or_equal(8000)
print('audio OR 8,000 and up:', show(products.query.fetch_objects(filters=either)))
res = products.query.near_text(query='quiet keyboard for typing', target_vector='text_vec', limit=2,
                               filters=Filter.by_property('in_stock').equal(True), return_metadata=MetadataQuery(distance=True))
print('near_text + in stock:', [(o.properties['title'], round(o.metadata.distance, 2)) for o in res.objects])
print('all tags:', show(products.query.fetch_objects(filters=Filter.by_property('tags').contains_all(['wireless', 'travel']))))`;
const OUT_FILTERS = String.raw`under 5,000 and in stock: ['Wireless mouse M200', 'Slim keyboard K30', 'USB-C charger 65W']
office or gaming, not keyboards: ['Wireless mouse M200', 'Gaming mouse G7', 'Webcam 1080p C920']
title like *keyboard*: ['Mechanical keyboard KB-1024', 'Slim keyboard K30']
audio OR 8,000 and up: ['Mechanical keyboard KB-1024', 'Noise cancelling headphones H9']
near_text + in stock: [('Slim keyboard K30', 0.15), ('Wireless mouse M200', 0.72)]
all tags: ['Noise cancelling headphones H9']`;
const PY_HYBRID = String.raw`# 5. Keyword (BM25) and hybrid search: alpha mixes the two, the fusion type decides how the scores are combined
from weaviate.classes.query import HybridFusion
def top(res): return [(o.properties['title'].split()[-1], round(o.metadata.score, 4)) for o in res.objects]
print('bm25 KB-1024 :', top(products.query.bm25(query='KB-1024', limit=2, return_metadata=MetadataQuery(score=True))))
nt = products.query.near_text(query='KB-1024', target_vector='text_vec', limit=2, return_metadata=MetadataQuery(distance=True))
print('near_text KB-1024:', [(o.properties['title'].split()[-1], round(o.metadata.distance, 2)) for o in nt.objects])
for alpha in (0.0, 0.5, 1.0):
    res = products.query.hybrid(query='quiet keyboard KB-1024', alpha=alpha, target_vector='text_vec', limit=3,
                                return_metadata=MetadataQuery(score=True))
    print(f'hybrid alpha {alpha}:', top(res))
for fusion in (HybridFusion.RELATIVE_SCORE, HybridFusion.RANKED):
    res = products.query.hybrid(query='quiet keyboard KB-1024', alpha=0.5, fusion_type=fusion, target_vector='text_vec',
                                limit=2, return_metadata=MetadataQuery(score=True))
    print(f'{fusion.name:<14}', top(res))
for props in (['title'], ['description']):
    print('bm25 "silent" in', props, top(products.query.bm25(query='silent', query_properties=props, return_metadata=MetadataQuery(score=True))))`;
const OUT_HYBRID = String.raw`bm25 KB-1024 : [('KB-1024', 1.8216)]
near_text KB-1024: [('KB-1024', 0.79), ('H9', 0.94)]
hybrid alpha 0.0: [('KB-1024', 1.0), ('K30', 0.3117), ('M200', 0.0)]
hybrid alpha 0.5: [('KB-1024', 0.8855), ('K30', 0.6559), ('M200', 0.2237)]
hybrid alpha 1.0: [('K30', 1.0), ('KB-1024', 0.7711), ('M200', 0.4474)]
RELATIVE_SCORE [('KB-1024', 0.8855), ('K30', 0.6559)]
RANKED         [('K30', 0.0165), ('KB-1024', 0.0165)]
bm25 "silent" in ['title'] []
bm25 "silent" in ['description'] [('K30', 1.3348), ('M200', 1.2736)]`;
const PY_OWN = String.raw`# 6. Bring your own vectors: a self-provided named vector, searched with near_vector; near_object reuses a stored one
# Stand-in "image embeddings": 4 numbers per photo. A real image model (e.g. CLIP) gives 512 or more.
photos = {'ali-1': [0.9, 0.1, 0.8, 0.1], 'ali-2': [0.8, 0.2, 0.9, 0.2], 'ali-4': [0.2, 0.9, 0.1, 0.9], 'ali-7': [0.9, 0.1, 0.3, 0.2]}
redo = []
for sku, vec in photos.items():
    old = products.query.fetch_object_by_id(generate_uuid5(sku))
    redo.append(DataObject(properties=old.properties, uuid=generate_uuid5(sku), vector={'image_vec': vec}))
print('re-inserted with image vectors:', len(products.data.insert_many(redo).uuids))   # text_vec is made again by the module
dark_round = [0.9, 0.1, 0.9, 0.1]                                      # the photo a buyer uploaded, embedded by YOUR model
res = products.query.near_vector(near_vector=dark_round, target_vector='image_vec', limit=3,
                                 return_metadata=MetadataQuery(distance=True))
print('looks like the photo:', [(o.properties['title'], round(o.metadata.distance, 3)) for o in res.objects])
like = products.query.near_object(near_object=generate_uuid5('ali-4'), target_vector='text_vec', limit=3,
                                  return_metadata=MetadataQuery(distance=True))
print('more like Slim keyboard K30:', [(o.properties['title'], round(o.metadata.distance, 2)) for o in like.objects])
try:
    products.data.insert_many([DataObject(properties={'title': 'Mouse pad', 'price': 999.0}, uuid=generate_uuid5('ali-9'),
                                          vector={'image_vec': [0.5, 0.5, 0.5]})])
except Exception as e:
    print('3 numbers instead of 4 ->', str(e).split(': ')[-1])`;
const OUT_OWN = String.raw`re-inserted with image vectors: 4
looks like the photo: [('Wireless mouse M200', 0.002), ('Gaming mouse G7', 0.009), ('Noise cancelling headphones H9', 0.111)]
more like Slim keyboard K30: [('Slim keyboard K30', 0.0), ('Mechanical keyboard KB-1024', 0.36), ('Wireless mouse M200', 0.81)]
3 numbers instead of 4 -> new node has a vector with length 3. Existing nodes have vectors with length 4`;
const PY_TENANTS = String.raw`# 7. Multi-tenancy: one collection, one shard per tenant; every read and write names its tenant
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.tenants import Tenant, TenantActivityStatus
shop = client.collections.create('ShopItem', multi_tenancy_config=Configure.multi_tenancy(enabled=True, auto_tenant_creation=False),
    properties=[Property(name='title', data_type=DataType.TEXT)],
    vector_config=Configure.Vectors.text2vec_openai(name='default'))
shop.tenants.create([Tenant(name='seller-ali'), Tenant(name='seller-sara')])
shop.with_tenant('seller-ali').data.insert_many([{'title': 'Wireless mouse M200'}, {'title': 'Slim keyboard K30'}])
shop.with_tenant('seller-sara').data.insert_many([{'title': 'Silk scarf'}])
for t in ('seller-ali', 'seller-sara'):
    print(t, '->', [o.properties['title'] for o in shop.with_tenant(t).query.fetch_objects().objects])
try:
    shop.query.fetch_objects()                                              # forgot the tenant
except Exception as e:
    print('no tenant ->', str(e).split('index shopitem: ')[-1].split('.')[0])
shop.tenants.update([Tenant(name='seller-sara', activity_status=TenantActivityStatus.INACTIVE)])  # Sara is away: off memory
print({n: t.activity_status.value for n, t in shop.tenants.get().items()})
try:
    shop.with_tenant('seller-sara').query.fetch_objects()
except Exception as e:
    print('inactive ->', str(e).split('index shopitem: ')[-1].split('.')[0])
shop.tenants.remove(['seller-ali'])                                         # offboarding: one call drops all of Ali's data
print('tenants left:', list(shop.tenants.get()))`;
const OUT_TENANTS = String.raw`seller-ali -> ['Wireless mouse M200', 'Slim keyboard K30']
seller-sara -> ['Silk scarf']
no tenant -> class ShopItem has multi-tenancy enabled, but request was without tenant
{'seller-ali': 'ACTIVE', 'seller-sara': 'INACTIVE'}
inactive -> tenant "seller-sara" is not active
tenants left: ['seller-sara']`;
const PY_INDEX = String.raw`# 8. Pick a vector index and compression per named vector, then size the memory
from weaviate.classes.config import Configure, VectorDistances
plans = {
  'hnsw + RQ 8-bit': Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE, max_connections=32, ef_construction=128,
                                              quantizer=Configure.VectorIndex.Quantizer.rq(bits=8)),
  'flat (small data)': Configure.VectorIndex.flat(),
  'dynamic, switch at 10,000': Configure.VectorIndex.dynamic(threshold=10000),
}
for i, (label, idx) in enumerate(plans.items()):
    client.collections.create(f'Plan{i}', properties=[Property(name='title', data_type=DataType.TEXT)],
                              vector_config=Configure.Vectors.text2vec_openai(name='default', vector_index_config=idx))
    v = SCHEMA[f'Plan{i}']['vectorConfig']['default']
    extra = {k: v['vectorIndexConfig'][k] for k in ('maxConnections', 'efConstruction', 'rq', 'threshold') if k in v['vectorIndexConfig']}
    print(f'{label:<27}', v['vectorIndexType'], extra)
def gb(x): return round(x / 1e9, 2)
n, dims, m = 1_000_000, 1536, 32
raw = n * dims * 4                                      # float32 = 4 bytes per number
print('raw vectors:', gb(raw), 'GB | rule of thumb x2:', gb(2 * raw), 'GB')
print('vectors + graph (m=32, 10 B a link):', gb(n * (dims * 4 + m * 10)), 'GB')
print('RQ 8-bit (1 byte a number):', gb(n * dims), 'GB of vectors in memory, x2 ->', gb(2 * n * dims), 'GB')
print('RQ 1-bit (1 bit a number):', gb(n * dims / 8), 'GB of vectors in memory')`;
const OUT_INDEX = String.raw`hnsw + RQ 8-bit             hnsw {'maxConnections': 32, 'efConstruction': 128, 'rq': {'enabled': True, 'bits': 8}}
flat (small data)           flat {}
dynamic, switch at 10,000   dynamic {'threshold': 10000}
raw vectors: 6.14 GB | rule of thumb x2: 12.29 GB
vectors + graph (m=32, 10 B a link): 6.46 GB
RQ 8-bit (1 byte a number): 1.54 GB of vectors in memory, x2 -> 3.07 GB
RQ 1-bit (1 bit a number): 0.19 GB of vectors in memory`;
const PY_REPLICATION = String.raw`# 9. Replication: copies of each shard on several nodes; each request picks how many copies must answer
from weaviate.classes.config import ReplicationDeletionStrategy
from weaviate.classes.config import ConsistencyLevel
rep = Configure.replication(factor=3, deletion_strategy=ReplicationDeletionStrategy.TIME_BASED_RESOLUTION)
print('replication config for create():', rep._to_dict())   # pass replication_config=rep; needs 3+ nodes, the stand-in is 1
strict = products.with_consistency_level(ConsistencyLevel.ALL)
strict.query.fetch_objects(limit=1)
print('this read asked for:', SEEN['consistency'])
def quorum(n): return n // 2 + 1
for n in (1, 3, 5):
    q = quorum(n)
    print(f'factor {n}: QUORUM = {q} | nodes that can be down for a QUORUM write: {n - q}')
for w, r in (('ONE', 'ONE'), ('QUORUM', 'QUORUM'), ('ALL', 'ONE')):
    level = {'ONE': 1, 'QUORUM': quorum(3), 'ALL': 3}
    s = level[w] + level[r]
    print(f'write {w:<6} + read {r:<6} on 3 copies: {level[w]} + {level[r]} = {s}', '> 3 -> strongly consistent' if s > 3 else '<= 3 -> eventually consistent')`;
const OUT_REPLICATION = String.raw`replication config for create(): {'factor': 3, 'deletionStrategy': 'TimeBasedResolution'}
this read asked for: CONSISTENCY_LEVEL_ALL
factor 1: QUORUM = 1 | nodes that can be down for a QUORUM write: 0
factor 3: QUORUM = 2 | nodes that can be down for a QUORUM write: 1
factor 5: QUORUM = 3 | nodes that can be down for a QUORUM write: 2
write ONE    + read ONE    on 3 copies: 1 + 1 = 2 <= 3 -> eventually consistent
write QUORUM + read QUORUM on 3 copies: 2 + 2 = 4 > 3 -> strongly consistent
write ALL    + read ONE    on 3 copies: 3 + 1 = 4 > 3 -> strongly consistent`;
const PY_GENERATE = String.raw`# 10. Generative search (RAG in one call): search, then the generative module writes from each hit or from all hits
res = products.generate.near_text(
    query='something quiet for the office', target_vector='text_vec', limit=2,
    single_prompt='Write one line selling {title} for {price} rupees. Facts: {description}',   # one answer per object
    grouped_task='Which of these is the best value?')                                         # one answer for the whole set
for o in res.objects:
    print('single :', o.generative.text)
print('grouped:', res.generative.text)
urdu = products.generate.fetch_objects(filters=Filter.by_property('category').equal('power'), limit=1,
                                       single_prompt='Write a short Roman Urdu line for {title} at {price}')
print('urdu   :', urdu.objects[0].generative.text)
client.close()                                                     # always close: it holds a gRPC channel and HTTP pool
print('closed. collections were:', sorted(SCHEMA))`;
const OUT_GENERATE = String.raw`single : Wireless mouse M200 for 2,299 rupees: Quiet wireless mouse with silent clicks for office work.
single : Noise cancelling headphones H9 for 14,999 rupees: Over ear headphones that block traffic and office noise.
grouped: For "Which of these is the best value?": best value is Wireless mouse M200.
urdu   : USB-C charger 65W: behtareen intikhab, sirf 4,499 rupees mein.
closed. collections were: ['Plan0', 'Plan1', 'Plan2', 'Product', 'ShopItem']`;
const WVT_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Memory for 5,000,000 vectors of 768 dims: the 2x rule of thumb, raw float32 and with RQ 8-bit (1 byte a number)
print(f'P1 float32 {2 * 5_000_000 * 768 * 4 / 1e9:.2f} GB; RQ 8-bit {2 * 5_000_000 * 768 / 1e9:.2f} GB')

# P2. Replication factor 5: QUORUM, nodes a QUORUM write survives losing, and write ONE + read QUORUM
n = 5; q = n // 2 + 1
print(f'P2 QUORUM {q}; survives {n - q} down; ONE + QUORUM = {1 + q} -> {"strong" if 1 + q > n else "eventual"}')

# P3. Relative score fusion. Vector similarity A 0.9, B 0.7, C 0.5; BM25 A none, B 4.0, C 2.0
vec = {'A': (0.9 - 0.5) / 0.4, 'B': (0.7 - 0.5) / 0.4, 'C': 0.0}
kw = {'A': 0.0, 'B': 1.0, 'C': 0.0}
for alpha in (0.75, 0.25):
    f = {d: round(alpha * vec[d] + (1 - alpha) * kw[d], 3) for d in 'ABC'}
    print(f'P3 alpha {alpha}: {f} -> {max(f, key=f.get)} first')

# P4. HNSW estimate from the docs: objects x (vector bytes + maxConnections x 10 B); 2,000,000 x 384 dims, maxConnections 64
print(f'P4 {2_000_000 * (384 * 4 + 64 * 10) / 1e9:.2f} GB')

# P5. 10,000 tenants of 2,000 objects, 1,536 dims. Rule-of-thumb memory if all are ACTIVE, and if only 1,000 are
per = 2 * 2_000 * 1536 * 4
print(f'P5 all active {10_000 * per / 1e9:.2f} GB; 1,000 active {1_000 * per / 1e9:.2f} GB')`;
const WVT_OUT_PRACTICE = String.raw`P1 float32 30.72 GB; RQ 8-bit 7.68 GB
P2 QUORUM 3; survives 2 down; ONE + QUORUM = 4 -> eventual
P3 alpha 0.75: {'A': 0.75, 'B': 0.625, 'C': 0.0} -> A first
P3 alpha 0.25: {'A': 0.25, 'B': 0.875, 'C': 0.0} -> B first
P4 4.35 GB
P5 all active 245.76 GB; 1,000 active 24.58 GB`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['connect and create a collection', PY_COLLECTION],
  ['import objects', PY_IMPORT],
  ['near_text', PY_NEARTEXT],
  ['filters', PY_FILTERS],
  ['BM25 and hybrid', PY_HYBRID],
  ['your own vectors', PY_OWN],
  ['multi-tenancy', PY_TENANTS],
  ['vector index and memory', PY_INDEX],
  ['replication and consistency', PY_REPLICATION],
  ['generative search', PY_GENERATE],
  ['practice: solutions', WVT_PY_PRACTICE],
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

const WVT_QA = [
  card('1. What is Weaviate, and when would you choose it?', 'An open-source vector database written in Go. You run it yourself with Docker or Kubernetes, embedded for tests, or use Weaviate Cloud. It stores objects with properties and one or more vectors, and searches by meaning, by keywords (BM25) or both (hybrid), with filters. Choose it when you want hybrid search, built-in vectorizer and generative modules, multi-tenancy and the option to self-host. Choose Pinecone if you want no servers at all, or pgvector if the data is small and already lives in Postgres.'),
  card('2. Explain collection, object, property and named vector.', 'A collection is like a table with a schema: properties with data types (text, number, boolean, text arrays and so on) and a vector config (step 1). An object is a row: a UUID, its properties and its vectors. A named vector lets one object carry several vectors, for example one made from title and description by a vectorizer module and one image vector you bring yourself (steps 1 and 6). With several named vectors, every vector search must name its target_vector (step 3).'),
  card('3. What does a vectorizer module do?', 'It calls an embedding model for you. On insert, Weaviate builds the vector from the properties you list in source_properties; on near_text it embeds the query with the same model, so documents and queries always match (steps 2 and 3). The API key travels in a header such as X-OpenAI-Api-Key. You can also use no vectorizer (self_provided) and send your own vectors, but then you embed queries yourself and use near_vector.'),
  card('4. How do you make imports safe to re-run?', 'Give every object a deterministic UUID with generate_uuid5 from your own key, such as the product SKU. Importing the same SKU again overwrites the object instead of making a duplicate (step 2). Use insert_many or batching for speed and always check the returned errors: one bad object, like a price sent as text, fails while the rest succeed (steps 2 and 6).'),
  card('5. How do filters work, and what is tokenization?', 'Filter.by_property(name) with equal, not_equal, less_than, greater_or_equal, like, contains_any, contains_all and is_none, combined with & and | (step 4). The filter narrows the candidates and the vector or keyword search ranks what remains. Text properties are tokenized: with the default word tokenization, equal matches words inside the text, so for codes and categories use tokenization FIELD to match the whole value.'),
  card('6. Explain hybrid search and alpha.', 'Hybrid runs a BM25 keyword search and a vector search and fuses the two lists (step 5). alpha weights them: 0 is pure keyword, 1 is pure vector, and the server default is 0.75. Relative score fusion, the default since v1.24, rescales each list so its best score is 1 and its worst 0, then adds them with the alpha weights. Ranked fusion uses only positions, about 1 / (rank + 60), so different scores can tie. Use hybrid when users type exact codes like KB-1024 as well as meanings.'),
  card('7. How does multi-tenancy work in Weaviate?', 'Turn it on for a collection and each tenant gets its own shard. Every read and write must name the tenant with with_tenant; a request without one is refused, so data cannot leak by a missing filter (step 7). Tenants can be ACTIVE (queryable), INACTIVE (on local disk, not in memory) or OFFLOADED to cloud storage, which saves memory for quiet customers. Deleting a tenant drops all its data in one call.'),
  card('8. HNSW, flat or dynamic? And what does compression buy?', 'HNSW is the default graph index: fast at large scale but it uses memory for the graph. Flat scans every vector, which is fine and cheap for small collections or small tenants. Dynamic starts flat and switches to HNSW at a threshold, 10,000 objects by default (step 8). Compression keeps smaller vectors in memory: RQ 8-bit is about 4 times smaller with recall around 98 to 99 percent, RQ 1-bit is close to 32 times smaller. A rule of thumb from the docs is memory equals twice the size of the raw vectors.'),
  card('9. How does replication and consistency work?', 'Each shard can have several copies (the replication factor). Data replication is leaderless, and each request picks a consistency level: ONE, QUORUM (n / 2 + 1, the default) or ALL (step 9). If the read level plus the write level is greater than the factor, reads are strongly consistent; otherwise they are eventually consistent. The schema itself is kept in sync with Raft.'),
  card('10. What is generative search?', 'Search and generation in one call: Weaviate finds the objects, then a generative module sends them to an LLM (step 10). single_prompt runs once per object and fills {property} placeholders; grouped_task runs once over all the results, which is retrieval-augmented generation. It saves glue code, but you still choose the retrieval, limit and prompt carefully, and every call costs LLM tokens.'),
];

const WVT_PRACTICE_CARDS = [
  card('P1. Memory', 'Estimate memory for 5,000,000 vectors of 768 dimensions with the 2x rule of thumb, first as float32 and then with RQ 8-bit compression.'),
  card('P2. Quorum', 'With a replication factor of 5, what is QUORUM, how many nodes can be down for a QUORUM write, and is write ONE plus read QUORUM strongly consistent?'),
  card('P3. Relative score fusion', 'Vector similarity: A 0.9, B 0.7, C 0.5. BM25: A not found, B 4.0, C 2.0. Which ranks first with alpha 0.75, and with alpha 0.25?'),
  card('P4. Graph memory', 'Use the docs’ estimate, objects × (vector bytes + maxConnections × 10 bytes), for 2,000,000 objects of 384 dimensions with maxConnections 64.'),
  card('P5. Tenants', 'You have 10,000 tenants with 2,000 objects of 1,536 dimensions each. Rule-of-thumb memory if all are ACTIVE, and if only 1,000 are?'),
  card('Say it out loud', 'In one minute: “Each of our 500 sellers has a product catalogue. Design product search on Weaviate.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '13-weaviate',
  code,
  factsTitle: 'Weaviate',
  factsFoot: 'Weaviate is an open-source vector database. Define collections with properties and named vectors, let a vectorizer module embed for you or bring your own vectors, import with deterministic UUIDs, search by meaning, keywords or both with filters, isolate customers with tenants, size memory by index and compression, pick consistency levels for replicas, and generate answers from search results in one call.',
  steps: [
  {
    label: 'Collection',
    title: 'Connect, then create a collection: properties plus named vectors made by a module',
    kind: 'Concept',
    body: [
      '<strong>Weaviate</strong> is an <strong>open-source vector database</strong> written in Go. You can run it yourself with Docker or Kubernetes, or use Weaviate Cloud. The Python client talks to it over <strong>REST</strong> (port 8080, for schema and admin) and <strong>gRPC</strong> (port 50051, for fast search and imports).',
      'Data lives in a <strong>collection</strong>, like a table with a schema. Ours has six <strong>properties</strong> with data types (text, number, text[], boolean) and two <strong>named vectors</strong>: text_vec, made by the <strong>text2vec-openai</strong> module from title and description, and image_vec, which we bring ourselves.',
      'A vectorizer module calls the embedding model for you, with the API key sent in a header. <strong>source_properties</strong> says which properties go into the vector, so category and price are left out. Creating a collection with a name that already exists was refused with a 422 error.',
    ],
    example: { title: 'Setting up', steps: [
      'client = weaviate.connect_to_local()',
      'Define properties with data types',
      'Add named vectors and a vectorizer',
      'client.collections.create(...)',
    ] },
    note: { title: 'In practice', text: 'Use connect_to_weaviate_cloud(cluster_url, auth_credentials) for Weaviate Cloud, keep keys in environment variables, and close the client when you are done (step 10). Older v3 code used client.schema and GraphQL strings; the v4 client uses collections and gRPC.' },
    plain: [
      { term: 'collection', means: 'A set of objects with one schema.', everyday: 'A table with its column list.', ai: 'client.collections.create.' },
      { term: 'named vector', means: 'One of several vectors on an object.', everyday: 'A product with a text label and a photo.', ai: 'text_vec, image_vec.' },
      { term: 'vectorizer module', means: 'A plugin that embeds data for you.', everyday: 'A translator who works at the door.', ai: 'text2vec-openai.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Properties', value: '6' },
      { label: 'Named vectors', value: '2', hot: true },
      { label: 'Ports', value: 'REST 8080, gRPC 50051' },
      { label: 'Second create', value: '422, already exists' },
    ],
    view: () => row(
      table({ title: 'the Product collection', cols: ['made from'],
        rows: [['title + description, by text2vec-openai'], ['your own vectors'], ['text, number, text[], boolean']],
        lead: (i) => ['text_vec', 'image_vec', '6 properties'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_COLLECTION, 'python', 'create_collection.py'), output(OUT_COLLECTION, { title: 'Output', tone: (i) => (i === 7 ? 'keep' : i === 9 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Import',
    title: 'Insert objects: Weaviate makes the vectors and generate_uuid5 makes the ids',
    kind: 'Step',
    body: [
      'An <strong>object</strong> is a UUID, its properties and its vectors. insert_many sent 8 products in one gRPC batch, and the module embedded each one. We did not send any vectors for text_vec.',
      '<strong>generate_uuid5</strong> turns your own key, like the SKU ali-1, into the same UUID every time. Importing ali-1 again with a new price <strong>overwrote</strong> it instead of making a copy: the price is now 2299.0 and the collection still has 8 objects.',
      'The schema is enforced. A price sent as the text “cheap” was rejected, and because every object in that call failed, the client raised WeaviateInsertManyAllFailedError. When only some fail, it returns them in <strong>errors</strong> instead (step 6).',
    ],
    example: { title: 'Safe imports', steps: [
      'Key each object by your own id',
      'uuid = generate_uuid5(sku)',
      'insert_many in batches',
      'Check errors after every batch',
    ] },
    note: { title: 'In practice', text: 'Deterministic UUIDs make imports safe to re-run and make it easy to sync Weaviate with your main database. For large imports use client.batch with a dynamic or fixed size, and always read the failed objects. Our stand-in vectors have 256 numbers; OpenAI’s text-embedding-3-small gives 1,536.' },
    plain: [
      { term: 'object', means: 'One record: UUID, properties, vectors.', everyday: 'One row in a table.', ai: 'DataObject(properties, uuid).' },
      { term: 'UUID v5', means: 'An id built from a name, always the same.', everyday: 'A roll number made from a name.', ai: 'generate_uuid5(\'ali-1\').' },
      { term: 'batch', means: 'Many objects in one request.', everyday: 'One trip with a full bag.', ai: 'insert_many.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Inserted', value: '8' },
      { label: 'ali-1 again', value: 'overwritten, 2299.0', hot: true },
      { label: 'Objects', value: 'still 8' },
      { label: 'Bad price', value: 'rejected' },
    ],
    view: () => row(
      table({ title: 'what happened', cols: ['result'],
        rows: [['8 objects, no errors'], ['same UUID, price 2299.0'], ['8'], ['rejected']],
        lead: (i) => ['insert_many', 'ali-1 again', 'len(products)', 'price = cheap'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_IMPORT, 'python', 'import.py'), output(OUT_IMPORT, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'near_text',
    title: 'Semantic search: near_text embeds the query with the same module and finds the nearest objects',
    kind: 'Step',
    body: [
      '<strong>near_text</strong> sends your text; Weaviate embeds it with the collection’s module and returns the nearest objects. “Something quiet for typing at the office” found the Wireless mouse M200 (distance 0.41) and the Slim keyboard K30 (0.46), though neither says “typing at the office” word for word.',
      '<strong>Distance</strong> is lower for closer matches. With cosine, distance is 1 minus the cosine similarity, from 0 to 2. Passing <strong>distance=0.75</strong> keeps only hits that close: the power bank came first at 0.18.',
      'With more than one named vector you must say which to search with <strong>target_vector</strong>. Without it, the search was refused.',
    ],
    example: { title: 'One search', steps: [
      'Query text goes in',
      'The module embeds it',
      'HNSW finds the nearest vectors',
      'Objects come back with distances',
    ] },
    note: { title: 'In practice', text: 'Ask only for the properties and metadata you need with return_properties and return_metadata. Distance thresholds depend on the model, so pick them by testing real queries, or use limit and autocut instead.' },
    plain: [
      { term: 'near_text', means: 'Search by the meaning of text.', everyday: 'Asking a shopkeeper in your own words.', ai: 'query.near_text.' },
      { term: 'distance', means: 'How far a result is; lower is closer.', everyday: 'Kilometres from your house.', ai: 'MetadataQuery(distance=True).' },
      { term: 'target_vector', means: 'Which named vector to search.', everyday: 'Search by label or by photo.', ai: 'target_vector=\'text_vec\'.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Top hit', value: 'M200, 0.41' },
      { label: 'Second', value: 'K30, 0.46' },
      { label: 'distance 0.75', value: '3 hits, power bank 0.18', hot: true },
      { label: 'No target', value: 'refused' },
    ],
    view: () => row(
      table({ title: 'quiet, typing, office', cols: ['distance'],
        rows: [['0.41'], ['0.46'], ['0.60']], lead: (i) => ['Wireless mouse M200', 'Slim keyboard K30', 'Headphones H9'][i], rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_NEARTEXT, 'python', 'near_text.py'), output(OUT_NEARTEXT, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : i === 3 ? 'hot' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Filters',
    title: 'Filters with Filter.by_property, joined with & and |, narrow what the search ranks',
    kind: 'Step',
    body: [
      'Build conditions with <strong>Filter.by_property</strong>: equal, not_equal, less_than, greater_or_equal, like, contains_any, contains_all and more, joined with <strong>&</strong> (and) and <strong>|</strong> (or). “Under 5,000 and in stock” returned 3 products.',
      'For text arrays, <strong>contains_any</strong> matches if any listed value is there and <strong>contains_all</strong> needs every one: only the headphones have both wireless and travel. <strong>like</strong> takes wildcards: *keyboard* found both keyboards.',
      'Filters work with search too. near_text for a quiet keyboard with “in stock” skipped the out-of-stock KB-1024 and returned K30 at 0.15. Text is <strong>tokenized</strong>: we set category to <strong>FIELD</strong> tokenization so equal compares the whole value, not single words.',
    ],
    example: { title: 'A filtered search', steps: [
      'Filter.by_property(\'in_stock\').equal(True)',
      'Combine with & or |',
      'Pass filters= to any query',
      'Only matching objects are ranked',
    ] },
    note: { title: 'In practice', text: 'Set index_filterable or index_range_filters on properties you filter often, and choose tokenization on purpose: word (the default) for prose, field for ids, codes and categories. When a filter leaves only a few objects, Weaviate scans them directly instead of walking the HNSW graph (the flatSearchCutoff setting).' },
    plain: [
      { term: 'filter', means: 'A yes or no rule on properties.', everyday: 'Only show shoes in size 9.', ai: 'Filter.by_property(...).' },
      { term: 'contains_any', means: 'Any listed value is in the array.', everyday: 'Red or blue is fine.', ai: 'tags office or gaming.' },
      { term: 'tokenization', means: 'How text is split into terms.', everyday: 'Reading word by word or the whole label.', ai: 'Tokenization.FIELD.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Under 5,000, in stock', value: '3 products' },
      { label: 'Both tags', value: 'headphones only' },
      { label: 'With near_text', value: 'K30, 0.15', hot: true },
      { label: 'category', value: 'FIELD tokenization' },
    ],
    view: () => row(
      table({ title: 'filters and results', cols: ['matched'],
        rows: [['M200, K30, charger'], ['M200, G7, C920'], ['KB-1024, K30'], ['K30 first, KB-1024 out of stock']],
        lead: (i) => ['price < 5000 & in stock', 'tags any, not keyboards', 'title like *keyboard*', 'near_text + in stock'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_FILTERS, 'python', 'filters.py'), output(OUT_FILTERS, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Hybrid',
    title: 'Keyword (BM25) and hybrid search: alpha mixes the two, the fusion type combines them',
    kind: 'Step',
    body: [
      '<strong>BM25</strong> scores exact words. It found KB-1024 with score 1.82. The vector search for KB-1024 also ranked it first, but at distance 0.79, a weak match; codes like this are where keywords are safer. query_properties limits which properties BM25 reads: “silent” is in two descriptions but in no title.',
      '<strong>Hybrid</strong> runs both and fuses them. <strong>alpha</strong> is the weight of the vector side: 0 is pure keyword (KB-1024 first), 1 is pure vector (K30 first), 0.5 mixes them (KB-1024 0.89, K30 0.66). If you leave alpha out, the server uses 0.75.',
      '<strong>Relative score fusion</strong>, the default since v1.24, rescales each list from 0 to 1 and adds them with the weights. <strong>Ranked fusion</strong> uses only positions, about 1 / (rank + 60), so K30 and KB-1024 tied at 0.0165: each was first in one list and second in the other.',
    ],
    example: { title: 'Relative score fusion', steps: [
      'Run BM25 and the vector search',
      'Rescale each list: best 1, worst 0',
      'Weight: alpha × vector + (1 − alpha) × keyword',
      'Sort by the sum',
    ] },
    note: { title: 'In practice', text: 'Start with hybrid and alpha around 0.5 to 0.75, then tune it on real queries. Lower alpha when users type product codes, names or error messages; raise it for questions in plain language. The stand-in counts the top rank as 0 in ranked fusion; check your server version’s docs before relying on exact ranked scores.' },
    plain: [
      { term: 'BM25', means: 'Keyword scoring by term frequency.', everyday: 'Finding pages that use your exact words.', ai: 'query.bm25.' },
      { term: 'alpha', means: 'Weight of the vector side in hybrid.', everyday: 'How much you trust a friend over a map.', ai: '0 keyword, 1 vector.' },
      { term: 'fusion', means: 'Merging two ranked lists into one.', everyday: 'Combining two judges’ scores.', ai: 'HybridFusion.RELATIVE_SCORE.' },
    ],
    lines: part(5),
    facts: [
      { label: 'BM25 KB-1024', value: '1.82' },
      { label: 'alpha 0', value: 'KB-1024 first' },
      { label: 'alpha 1', value: 'K30 first', hot: true },
      { label: 'Ranked fusion', value: 'tie at 0.0165' },
    ],
    view: () => row(
      table({ title: 'quiet keyboard KB-1024', cols: ['first', 'second'],
        rows: [['KB-1024 1.0', 'K30 0.31'], ['KB-1024 0.89', 'K30 0.66'], ['K30 1.0', 'KB-1024 0.77']],
        lead: (i) => ['alpha 0', 'alpha 0.5', 'alpha 1'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_HYBRID, 'python', 'hybrid.py'), output(OUT_HYBRID, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Own vectors',
    title: 'Bring your own vectors: search a self-provided named vector with near_vector, or reuse one with near_object',
    kind: 'Step',
    body: [
      'image_vec has <strong>no vectorizer</strong>, so you embed photos with your own model and send the numbers. We re-inserted 4 products with image vectors; the module made text_vec again on its own.',
      '<strong>near_vector</strong> searches with a vector you computed, such as a buyer’s uploaded photo: the dark, round photo matched the Wireless mouse M200 at 0.002. You must embed the query with the <strong>same model</strong> you used for the objects.',
      '<strong>near_object</strong> uses a stored object’s vector as the query, which is handy for “more like this”. It returns the object itself first at distance 0, then KB-1024 at 0.36. A vector of the wrong length was rejected: the first image vectors fixed the size at 4.',
    ],
    example: { title: 'Search by photo', steps: [
      'Embed product photos with your model',
      'Store them as image_vec',
      'Embed the buyer’s photo the same way',
      'near_vector on image_vec',
    ] },
    note: { title: 'In practice', text: 'Our stand-in image vectors have 4 numbers; a real image model such as CLIP gives 512 or more. Objects without that vector are simply skipped by searches on it. Skip the object itself in your app when you show “more like this”.' },
    plain: [
      { term: 'self-provided', means: 'No module; you send the vectors.', everyday: 'Bringing your own measurements.', ai: 'Configure.Vectors.self_provided.' },
      { term: 'near_vector', means: 'Search with a vector you computed.', everyday: 'Showing a photo instead of describing it.', ai: 'query.near_vector.' },
      { term: 'near_object', means: 'Search with a stored object’s vector.', everyday: '“More like this one, please.”', ai: 'query.near_object(uuid).' },
    ],
    lines: part(6),
    facts: [
      { label: 'Image vectors', value: '4 products' },
      { label: 'Photo match', value: 'M200, 0.002', hot: true },
      { label: 'near_object', value: 'itself first, 0.0' },
      { label: 'Wrong length', value: 'rejected' },
    ],
    view: () => row(
      table({ title: 'looks like the photo', cols: ['distance'],
        rows: [['0.002'], ['0.009'], ['0.111']], lead: (i) => ['Wireless mouse M200', 'Gaming mouse G7', 'Headphones H9'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_OWN, 'python', 'own_vectors.py'), output(OUT_OWN, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Tenants',
    title: 'Multi-tenancy: one shard per tenant, and every request names its tenant',
    kind: 'Step',
    body: [
      'Turn on <strong>multi-tenancy</strong> and each tenant gets its own shard inside one collection. We made seller-ali and seller-sara and wrote through <strong>with_tenant</strong>. Each tenant sees only its own objects.',
      'A request <strong>without a tenant was refused</strong>. That is the safety you want: unlike a shared index with a tenant filter, forgetting the tenant cannot leak another seller’s data.',
      'Tenants have <strong>states</strong>. ACTIVE is queryable. <strong>INACTIVE</strong> keeps data on local disk and out of memory; a read on it was refused until it is active again. OFFLOADED moves it to cloud storage. Removing a tenant dropped all of seller-ali’s data in one call.',
    ],
    example: { title: 'A seller signs up and leaves', steps: [
      'tenants.create([Tenant(\'seller-ali\')])',
      'Read and write with with_tenant',
      'Quiet for months: set INACTIVE',
      'Leaves: tenants.remove([...])',
    ] },
    note: { title: 'In practice', text: 'Use multi-tenancy when you have many customers with separate data, from hundreds to very many. auto_tenant_creation makes a tenant on first write, and auto tenant activation wakes an inactive tenant when it is used. Small tenants often do well with a flat or dynamic index (step 8).' },
    plain: [
      { term: 'tenant', means: 'One customer’s separate shard.', everyday: 'One flat in a building.', ai: 'with_tenant(\'seller-ali\').' },
      { term: 'INACTIVE', means: 'On disk, not in memory, not queryable.', everyday: 'A shop with the shutters down.', ai: 'TenantActivityStatus.INACTIVE.' },
      { term: 'offboarding', means: 'Removing a customer and their data.', everyday: 'Clearing out a flat when tenants move.', ai: 'tenants.remove.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Tenants', value: 'seller-ali, seller-sara' },
      { label: 'No tenant', value: 'refused', hot: true },
      { label: 'INACTIVE read', value: 'refused' },
      { label: 'Remove', value: 'one call' },
    ],
    view: () => row(
      table({ title: 'tenant states', cols: ['where data is', 'queryable'],
        rows: [['memory and disk', 'yes'], ['local disk', 'no'], ['cloud storage', 'no']],
        lead: (i) => ['ACTIVE', 'INACTIVE', 'OFFLOADED'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_TENANTS, 'python', 'tenants.py'), output(OUT_TENANTS, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Index, memory',
    title: 'Pick a vector index and compression per named vector, then size the memory',
    kind: 'Step',
    body: [
      '<strong>HNSW</strong> is the default index: a graph that is fast at scale but keeps vectors and links in memory. maxConnections and efConstruction trade memory and build time for recall. <strong>Flat</strong> scans every vector and suits small collections and small tenants. <strong>Dynamic</strong> starts flat and switches to HNSW at a threshold, 10,000 objects here.',
      'The docs give a <strong>rule of thumb: memory is twice the size of all vectors</strong>. One million vectors of 1,536 numbers at 4 bytes each are 6.14 GB raw, so plan about 12.29 GB. Their finer estimate, vectors plus maxConnections × 10 bytes of links, gives 6.46 GB with 32 connections.',
      '<strong>Compression</strong> shrinks what sits in memory. RQ 8-bit stores 1 byte a number, about 4 times smaller with recall around 98 to 99 percent: 1.54 GB here, about 3.07 GB with the rule of thumb. RQ 1-bit is close to 32 times smaller.',
    ],
    example: { title: 'Choosing an index', steps: [
      'Under about 10,000 objects: flat',
      'Unknown or growing size: dynamic',
      'Large collection: HNSW',
      'Tight on memory: add RQ',
    ] },
    note: { title: 'In practice', text: 'Self-hosted Weaviate applies no compression by default, so turn it on for big collections and test recall on your own data first. Compressed search rescores the top results with the full vectors to win back accuracy.' },
    plain: [
      { term: 'HNSW', means: 'A layered graph for fast nearest-neighbour search.', everyday: 'Motorways, then main roads, then streets.', ai: 'Configure.VectorIndex.hnsw.' },
      { term: 'flat index', means: 'Compare the query with every vector.', everyday: 'Checking every shelf one by one.', ai: 'Configure.VectorIndex.flat.' },
      { term: 'RQ', means: 'Rotational quantization: fewer bits a number.', everyday: 'Rounding prices to the nearest 10.', ai: 'Quantizer.rq(bits=8).' },
    ],
    lines: part(8),
    facts: [
      { label: 'Raw 1M × 1,536', value: '6.14 GB' },
      { label: 'Rule of thumb', value: '12.29 GB', hot: true },
      { label: 'RQ 8-bit', value: '1.54 GB in memory' },
      { label: 'Dynamic switch', value: '10,000 objects' },
    ],
    view: () => row(
      table({ title: '1,000,000 vectors × 1,536', cols: ['memory'],
        rows: [['6.14 GB'], ['12.29 GB'], ['6.46 GB'], ['1.54 GB'], ['0.19 GB']],
        lead: (i) => ['raw float32', 'x2 rule of thumb', 'vectors + links (m=32)', 'RQ 8-bit', 'RQ 1-bit'][i], rowTone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_INDEX, 'python', 'index_and_memory.py'), output(OUT_INDEX, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Replication',
    title: 'Replication: copies of each shard on several nodes, and a consistency level per request',
    kind: 'Step',
    body: [
      'The <strong>replication factor</strong> is how many copies of each shard exist on different nodes. Copies keep you running when a node dies and serve more reads. Our config asks for 3 copies, which needs at least 3 nodes, so the one-process stand-in only shows the setting.',
      'Data replication is <strong>leaderless</strong>, and each request chooses how many copies must answer: <strong>ONE</strong>, <strong>QUORUM</strong> (n / 2 + 1, the default) or <strong>ALL</strong>. Our read asked for ALL. With 3 copies, QUORUM is 2, so a QUORUM write still works with 1 node down.',
      'If the read level plus the write level is greater than the number of copies, reads are <strong>strongly consistent</strong>: QUORUM plus QUORUM on 3 copies is 4. ONE plus ONE is 2, so reads are only <strong>eventually consistent</strong>. The schema itself is kept in sync separately with Raft.',
    ],
    example: { title: 'Factor 3', steps: [
      'QUORUM = 3 // 2 + 1 = 2',
      'Write QUORUM: 1 node may be down',
      'QUORUM + QUORUM = 4 > 3: strong',
      'ONE + ONE = 2: eventual',
    ] },
    note: { title: 'In practice', text: 'QUORUM for both reads and writes is the usual safe choice. Use ONE for speed where a slightly stale read is fine. Since v1.36 the default way to settle a delete against an update is time-based: the latest change wins.' },
    plain: [
      { term: 'replication factor', means: 'How many copies of each shard.', everyday: 'Keeping 3 copies of a key.', ai: 'Configure.replication(factor=3).' },
      { term: 'QUORUM', means: 'A majority of the copies.', everyday: 'Most of the committee agrees.', ai: 'n // 2 + 1.' },
      { term: 'strong consistency', means: 'Reads always see the latest write.', everyday: 'Everyone has today’s price list.', ai: 'read + write > factor.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Factor 3 QUORUM', value: '2' },
      { label: 'Default level', value: 'QUORUM' },
      { label: 'QUORUM + QUORUM', value: '4 > 3, strong', hot: true },
      { label: 'ONE + ONE', value: 'eventual' },
    ],
    view: () => row(
      table({ title: 'write + read on 3 copies', cols: ['sum', 'reads'],
        rows: [['2', 'eventual'], ['4', 'strong'], ['4', 'strong']],
        lead: (i) => ['ONE + ONE', 'QUORUM + QUORUM', 'ALL + ONE'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_REPLICATION, 'python', 'replication.py'), output(OUT_REPLICATION, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 5 ? 'drop' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Generative',
    title: 'Generative search: search, then an LLM writes from each hit or from all hits',
    kind: 'Step',
    body: [
      '<strong>Generative search</strong> is RAG in one call. Weaviate runs the search, then the <strong>generative module</strong> sends the results to an LLM. You set the module once in the collection config (generative-openai here).',
      '<strong>single_prompt</strong> runs once per object and fills {title}, {price} and other properties: we got one selling line for each of the 2 hits. <strong>grouped_task</strong> runs once over all the hits together and picked the Wireless mouse M200 as the best value.',
      'It works with any search: near_text, hybrid, or plain fetch_objects with a filter, as in the Roman Urdu line for the charger. Finally <strong>client.close()</strong> releases the gRPC channel and the HTTP connections.',
    ],
    example: { title: 'Which to use', steps: [
      'A line per product: single_prompt',
      'One answer from all hits: grouped_task',
      'Keep limit small: every hit costs tokens',
      'Close the client when done',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: collections with properties and named vectors, a vectorizer module or your own vectors, deterministic UUIDs, filters with the right tokenization, hybrid with alpha, tenants for customer isolation, HNSW or flat with compression sized by the 2x rule, QUORUM for consistency, and generative search on top. Then say when you would pick something else: Pinecone for no servers at all, pgvector for small data already in Postgres.' },
    plain: [
      { term: 'generative module', means: 'A plugin that calls an LLM on results.', everyday: 'A writer who reads the files you found.', ai: 'Configure.Generative.openai.' },
      { term: 'single_prompt', means: 'One generation per object.', everyday: 'A note on every product tag.', ai: '{title} placeholders.' },
      { term: 'grouped_task', means: 'One generation over all results.', everyday: 'A summary of the whole shelf.', ai: 'res.generative.text.' },
    ],
    lines: part(10),
    facts: [
      { label: 'single_prompt', value: '1 answer per hit' },
      { label: 'grouped_task', value: '1 answer for all', hot: true },
      { label: 'Best value', value: 'M200' },
      { label: 'Client', value: 'closed' },
    ],
    view: () => row(
      col(
        table({ title: 'single or grouped', cols: ['runs'],
          rows: [['once per object'], ['once for all objects'], ['with any search or fetch']], lead: (i) => ['single_prompt', 'grouped_task', 'generate.*'][i] }),
        callout('Define properties and named vectors, embed with a module or bring your own, key objects with generate_uuid5, filter with the right tokenization, use hybrid with a tuned alpha, give each customer a tenant, size memory by index and compression, use QUORUM, and generate from results when you need answers.', 'hot'),
      ),
      col(codeBox(PY_GENERATE, 'python', 'generative.py'), output(OUT_GENERATE, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i < 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Weaviate',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 5, 6 and 7 come up most: the data model with named vectors, filters and tokenization, hybrid search with alpha, and multi-tenancy. Be ready to say when you would pick Weaviate over Pinecone or pgvector.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe product or document search you would build on Weaviate: the collection schema, which properties are vectorized, deterministic UUIDs for syncing, filters, hybrid with a tuned alpha, a tenant per customer, the index and compression you would pick, and how much memory it needs.' },
    view: () => row(col(...WVT_QA.slice(0, 5)), col(...WVT_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is memory with compression; 2 is quorum; 3 is relative score fusion; 4 is graph memory; 5 is tenants.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Run Weaviate locally with Docker and build search for your own notes or a product list: a collection with a vectorizer module and two filterable properties, imports keyed with generate_uuid5, a search page with filters and hybrid search, a tenant per user, and a generative answer from the top 3 hits.' },
    lines: part(11),
    view: () => row(
      col(...WVT_PRACTICE_CARDS),
      col(
        codeBox(WVT_PY_PRACTICE, 'python', 'practice.py'),
        output(WVT_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
