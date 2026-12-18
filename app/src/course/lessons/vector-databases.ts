// 10 · Vector Databases: storing embeddings and finding the nearest ones
// fast, run for real at toy scale. What a vector database does (records,
// upsert, delete, metadata), exact search and why it stops scaling, graph
// search by hand, HNSW and its settings, IVF clusters and product
// quantization, filtered search, deletes and rebuilds, sharding and
// replicas, benchmarking recall against speed, and sizing memory. 07
// Semantic Search introduces indexes, 10 Embeddings covers the vectors
// themselves, and 13 covers specific databases.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 and
// faiss-cpu 1.16.1 on a 4-core CPU (run, not typed). The vectors are made
// up in code: 200,000 random 128-number vectors around 2,000 topic centres,
// standing in for chunk embeddings, so nothing is downloaded and no service
// is called. Timings vary by run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_DB = String.raw`# 1. What a vector database stores and does
import time, heapq, math
import numpy as np, faiss
faiss.omp_set_num_threads(4)
rng = np.random.default_rng(0); D = 128
CENTRES = rng.normal(size=(2000, D)).astype('float32')
def make(n, noise=1.4):                       # stand-ins for chunk embeddings: 2,000 topics, normalised to length 1
    x = CENTRES[rng.integers(0, 2000, n)] + noise * rng.normal(size=(n, D)).astype('float32')
    return x / np.linalg.norm(x, axis=1, keepdims=True)

class TinyVectorDB:                           # the core of every vector database: records, upsert, delete, query
    def __init__(self, dim):
        self.ids, self.vecs, self.meta, self.pos = [], np.zeros((0, dim), 'float32'), [], {}
    def upsert(self, ids, vecs, metas):
        new = [(i, v, m) for i, v, m in zip(ids, vecs, metas) if i not in self.pos]
        for i, v, m in zip(ids, vecs, metas):
            if i in self.pos: self.vecs[self.pos[i]] = v; self.meta[self.pos[i]] = m     # same id: replace
        if new:
            self.pos.update({i: len(self.ids) + k for k, (i, _, _) in enumerate(new)})
            self.ids += [i for i, _, _ in new]; self.meta += [m for _, _, m in new]
            self.vecs = np.vstack([self.vecs, np.array([v for _, v, _ in new])])
    def delete(self, i):
        p = self.pos.pop(i); last = len(self.ids) - 1              # move the last record into the hole
        if p != last:
            self.ids[p], self.meta[p], self.vecs[p] = self.ids[last], self.meta[last], self.vecs[last]; self.pos[self.ids[p]] = p
        self.ids.pop(); self.meta.pop(); self.vecs = self.vecs[:last]
    def query(self, v, k=3, where=None):
        scores = self.vecs @ v                                     # exact search: score every record
        if where: scores = np.where([all(m.get(f) == x for f, x in where.items()) for m in self.meta], scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.ids[j], round(float(scores[j]), 3), self.meta[j]) for j in top if np.isfinite(scores[j])]

X = make(200_000)
db = TinyVectorDB(D)
metas = [{'source': f'doc-{j // 8}', 'tenant': f't{j % 8}', 'year': 2023 + j % 4} for j in range(20_000)]
db.upsert([f'chunk-{j}' for j in range(20_000)], X[:20_000], metas)
q = make(1)[0]
print(f'{len(db.ids):,} records x {D} numbers = {db.vecs.nbytes / 1e6:.1f} MB of vectors')
print('top 3:', db.query(q))
print('top 3 where tenant = t3:', db.query(q, where={'tenant': 't3'}))
db.upsert(['chunk-5'], [make(1)[0]], [{'source': 'doc-0', 'tenant': 't5', 'year': 2026}]); db.delete('chunk-7')
print(f'after one upsert of an existing id and one delete: {len(db.ids):,} records; chunk-5 is now', db.meta[db.pos['chunk-5']])`;
const OUT_DB = String.raw`20,000 records x 128 numbers = 10.2 MB of vectors
top 3: [('chunk-3147', 0.417, {'source': 'doc-393', 'tenant': 't3', 'year': 2026}), ('chunk-13732', 0.401, {'source': 'doc-1716', 'tenant': 't4', 'year': 2023}), ('chunk-8707', 0.383, {'source': 'doc-1088', 'tenant': 't3', 'year': 2026})]
top 3 where tenant = t3: [('chunk-3147', 0.417, {'source': 'doc-393', 'tenant': 't3', 'year': 2026}), ('chunk-8707', 0.383, {'source': 'doc-1088', 'tenant': 't3', 'year': 2026}), ('chunk-8827', 0.29, {'source': 'doc-1103', 'tenant': 't3', 'year': 2026})]
after one upsert of an existing id and one delete: 19,999 records; chunk-5 is now {'source': 'doc-0', 'tenant': 't5', 'year': 2026}`;
const PY_EXACT = String.raw`# 2. Exact search: always right, but the cost grows with every vector
Q = make(1000)
for n in (25_000, 50_000, 100_000, 200_000):
    sub = X[:n]
    t = time.perf_counter()
    for v in Q[:200]: np.argpartition(-(sub @ v), 10)[:10]          # one question at a time
    single = (time.perf_counter() - t) / 200 * 1000
    flat = faiss.IndexFlatIP(D); flat.add(sub)
    t = time.perf_counter(); flat.search(Q, 10); batch = (time.perf_counter() - t)        # 1,000 questions at once
    print(f'{n:>7,} vectors {sub.nbytes / 1e6:6.1f} MB   one query {single:6.2f} ms   1,000 queries in a batch {batch * 1000:6.0f} ms')
flat = faiss.IndexFlatIP(D); flat.add(X); _, TRUE = flat.search(Q, 10)                    # the exact answers, used below
per_m = single / 200_000 * 1e6
print(f'at this speed 10 million vectors would take about {per_m * 10:.0f} ms per query and {10e6 * D * 4 / 1e9:.1f} GB')
def recall(I): return float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, TRUE)]))`;
const OUT_EXACT = String.raw` 25,000 vectors   12.8 MB   one query   0.36 ms   1,000 queries in a batch    152 ms
 50,000 vectors   25.6 MB   one query   0.79 ms   1,000 queries in a batch    304 ms
100,000 vectors   51.2 MB   one query   1.83 ms   1,000 queries in a batch    311 ms
200,000 vectors  102.4 MB   one query   2.69 ms   1,000 queries in a batch    690 ms
at this speed 10 million vectors would take about 135 ms per query and 5.1 GB`;
const PY_GRAPH = String.raw`# 3. Graph search by hand: walk to closer and closer neighbours
P = X[:20_000]
knn = faiss.IndexFlatIP(D); knn.add(P); _, NN = knn.search(P, 17)        # each point's 16 nearest (first is itself)
nbrs = [set(row[1:].tolist()) for row in NN]
for a in range(len(P)):
    for b in list(nbrs[a]): nbrs[b].add(a)                                 # make links two-way
for a, row in enumerate(rng.integers(0, len(P), (len(P), 2)).tolist()):   # plus 2 random long links each: a "small world"
    for b in row: nbrs[a].add(b); nbrs[b].add(a)

def graph_search(q, ef, entry=0, k=10):                                    # best-first search keeping the ef best seen
    seen = {entry}; d0 = -float(P[entry] @ q); cand = [(d0, entry)]; best = [(-d0, entry)]
    while cand:
        d, x = heapq.heappop(cand)
        if len(best) >= ef and d > -best[0][0]: break                      # nothing left that can improve the list
        for y in nbrs[x]:
            if y in seen: continue
            seen.add(y); dy = -float(P[y] @ q)
            if len(best) < ef or dy < -best[0][0]:
                heapq.heappush(cand, (dy, y)); heapq.heappush(best, (-dy, y))
                if len(best) > ef: heapq.heappop(best)
    return [y for _, y in sorted(best, reverse=True)][:k], len(seen)

_, order = knn.search(Q[:200], 10)
print(f'graph: {len(P):,} points, {np.mean([len(n) for n in nbrs]):.1f} links each on average')
for ef in (10, 40, 100, 200):
    res = [graph_search(q, ef) for q in Q[:200]]
    top1 = np.mean([found[0] == ex[0] for (found, _), ex in zip(res, order)])
    r10 = np.mean([len(set(found) & set(ex.tolist())) / 10 for (found, _), ex in zip(res, order)])
    seen_n = np.mean([c for _, c in res])
    print(f'ef {ef:3}: nearest found {top1:6.1%}   recall@10 {r10:6.1%}   distances computed {seen_n:5.0f} ({seen_n / len(P):5.1%} of all)')`;
const OUT_GRAPH = String.raw`graph: 20,000 points, 22.5 links each on average
ef  10: nearest found  48.5%   recall@10  37.4%   distances computed   325 ( 1.6% of all)
ef  40: nearest found  82.5%   recall@10  66.4%   distances computed   938 ( 4.7% of all)
ef 100: nearest found  95.0%   recall@10  82.2%   distances computed  1953 ( 9.8% of all)
ef 200: nearest found  97.0%   recall@10  89.9%   distances computed  3516 (17.6% of all)`;
const PY_HNSW = String.raw`# 4. HNSW: a layered graph, tuned with M, efConstruction and efSearch
hnsw = {}
for M in (8, 16, 32):
    idx = faiss.IndexHNSWFlat(D, M, faiss.METRIC_INNER_PRODUCT); idx.hnsw.efConstruction = 64
    t = time.perf_counter(); idx.add(X); build = time.perf_counter() - t; hnsw[M] = idx
    for ef in (16, 64, 256):
        idx.hnsw.efSearch = ef
        t = time.perf_counter(); _, I = idx.search(Q, 10); us = (time.perf_counter() - t) / len(Q) * 1e6
        print(f'M {M:2}  efSearch {ef:3}   recall@10 {recall(I):6.1%}   {us:5.0f} µs a query   build {build:4.1f} s   links about {2 * M * 4} bytes a vector')`;
const OUT_HNSW = String.raw`M  8  efSearch  16   recall@10  43.8%      18 µs a query   build  7.4 s   links about 64 bytes a vector
M  8  efSearch  64   recall@10  82.3%      35 µs a query   build  7.4 s   links about 64 bytes a vector
M  8  efSearch 256   recall@10  93.6%     108 µs a query   build  7.4 s   links about 64 bytes a vector
M 16  efSearch  16   recall@10  77.1%      19 µs a query   build 10.4 s   links about 128 bytes a vector
M 16  efSearch  64   recall@10  96.6%      39 µs a query   build 10.4 s   links about 128 bytes a vector
M 16  efSearch 256   recall@10  98.3%     158 µs a query   build 10.4 s   links about 128 bytes a vector
M 32  efSearch  16   recall@10  87.6%      21 µs a query   build 15.0 s   links about 256 bytes a vector
M 32  efSearch  64   recall@10  97.4%      53 µs a query   build 15.0 s   links about 256 bytes a vector
M 32  efSearch 256   recall@10  98.9%     200 µs a query   build 15.0 s   links about 256 bytes a vector`;
const PY_IVFPQ = String.raw`# 5. Compression: IVF clusters and product quantization (PQ)
quant = faiss.IndexFlatIP(D)
ivf = faiss.IndexIVFFlat(quant, D, 1024, faiss.METRIC_INNER_PRODUCT); ivf.train(X[:50_000]); ivf.add(X)
rows = [('IVF flat', ivf, D * 4)]
for m in (16, 32):                                     # m sub-vectors, 256 centroids each: m bytes per vector
    q2 = faiss.IndexFlatIP(D)
    pq = faiss.IndexIVFPQ(q2, D, 1024, m, 8, faiss.METRIC_INNER_PRODUCT); pq.train(X[:50_000]); pq.add(X)
    rows.append((f'IVF-PQ {m} bytes', pq, m))
    ref = faiss.IndexRefineFlat(pq, faiss.swig_ptr(X)); ref.k_factor = 10   # re-score the top 100 with full vectors
    rows.append((f'IVF-PQ {m} + rescore', ref, m))
for name, idx, size in rows:
    faiss.extract_index_ivf(idx).nprobe = 128
    t = time.perf_counter(); _, I = idx.search(Q, 10); us = (time.perf_counter() - t) / len(Q) * 1e6
    print(f'{name:22} {size:4} bytes a vector ({D * 4 // size:2}x smaller)   recall@10 {recall(I):6.1%}   {us:5.0f} µs a query')`;
const OUT_IVFPQ = String.raw`IVF flat                512 bytes a vector ( 1x smaller)   recall@10  88.3%     193 µs a query
IVF-PQ 16 bytes          16 bytes a vector (32x smaller)   recall@10  38.6%      81 µs a query
IVF-PQ 16 + rescore      16 bytes a vector (32x smaller)   recall@10  82.6%      93 µs a query
IVF-PQ 32 bytes          32 bytes a vector (16x smaller)   recall@10  62.1%     108 µs a query
IVF-PQ 32 + rescore      32 bytes a vector (16x smaller)   recall@10  88.2%     109 µs a query`;
const PY_FILTER = String.raw`# 6. Filtered search: post-filter, pre-filter and filtering inside the graph
idx = hnsw[16]; idx.hnsw.efSearch = 64
labels = np.arange(len(X))
def timed(fn):
    t = time.perf_counter(); out = fn(); return out, (time.perf_counter() - t) / len(Q) * 1e6
for name, every in (('50% match', 2), ('5% match', 20), ('0.5% match', 200)):
    keep = np.where(labels % every == 0)[0]                          # e.g. one tenant, one language, one product
    sub = faiss.IndexFlatIP(D); sub.add(X[keep]); _, Ts = sub.search(Q, 10); truth = keep[Ts]
    rec = lambda I: np.mean([len(set(a[a >= 0].tolist()) & set(b.tolist())) / 10 for a, b in zip(I, truth)])
    got = lambda I: np.mean([(a >= 0).sum() for a in I])
    def post_filter(kk):
        _, I = idx.search(Q, kk); out = np.full((len(Q), 10), -1)
        for i, r in enumerate(I):
            ok = r[r % every == 0][:10]; out[i, :len(ok)] = ok
        return out
    (I1, us1), (I2, us2) = timed(lambda: post_filter(10)), timed(lambda: post_filter(100))
    params = faiss.SearchParametersHNSW(sel=faiss.IDSelectorBatch(keep), efSearch=64)
    I3, us3 = timed(lambda: idx.search(Q, 10, params=params)[1])
    params5 = faiss.SearchParametersHNSW(sel=faiss.IDSelectorBatch(keep), efSearch=512)
    I5, us5 = timed(lambda: idx.search(Q, 10, params=params5)[1])
    I4, us4 = timed(lambda: keep[sub.search(Q, 10)[1]])
    print(f'{name}:')
    for s_, I, us in (('post-filter, fetch 10', I1, us1), ('post-filter, fetch 100', I2, us2), ('filter inside HNSW', I3, us3), ('filter inside, ef 512', I5, us5), ('pre-filter, exact', I4, us4)):
        print(f'   {s_:23} results {got(I):4.1f} of 10   recall {rec(I):6.1%}   {us:5.0f} µs')`;
const OUT_FILTER = String.raw`50% match:
   post-filter, fetch 10   results  4.9 of 10   recall  49.0%      53 µs
   post-filter, fetch 100  results 10.0 of 10   recall  93.9%      59 µs
   filter inside HNSW      results 10.0 of 10   recall  93.9%      63 µs
   filter inside, ef 512   results 10.0 of 10   recall  98.0%     406 µs
   pre-filter, exact       results 10.0 of 10   recall 100.0%     348 µs
5% match:
   post-filter, fetch 10   results  0.5 of 10   recall   4.8%      49 µs
   post-filter, fetch 100  results  4.7 of 10   recall  42.2%      54 µs
   filter inside HNSW      results 10.0 of 10   recall  44.6%      54 µs
   filter inside, ef 512   results 10.0 of 10   recall  71.1%     426 µs
   pre-filter, exact       results 10.0 of 10   recall 100.0%      46 µs
0.5% match:
   post-filter, fetch 10   results  0.1 of 10   recall   0.6%      55 µs
   post-filter, fetch 100  results  0.5 of 10   recall   5.1%      66 µs
   filter inside HNSW      results  5.4 of 10   recall  11.0%      57 µs
   filter inside, ef 512   results 10.0 of 10   recall  37.4%     406 µs
   pre-filter, exact       results 10.0 of 10   recall 100.0%       5 µs`;
const PY_DELETE = String.raw`# 7. Deletes and updates: tombstones, then a rebuild
idx = hnsw[16]
for frac in (0.1, 0.3, 0.6):
    dead = rng.random(len(X)) < frac; alive = np.where(~dead)[0]          # deleted records stay in the graph, marked dead
    sub = faiss.IndexFlatIP(D); sub.add(X[alive]); truth = alive[sub.search(Q, 10)[1]]
    params = faiss.SearchParametersHNSW(sel=faiss.IDSelectorBatch(alive), efSearch=64)
    t = time.perf_counter(); _, I = idx.search(Q, 10, params=params); us = (time.perf_counter() - t) / len(Q) * 1e6
    r = np.mean([len(set(a.tolist()) & set(b.tolist())) / 10 for a, b in zip(I, truth)])
    print(f'{frac:4.0%} deleted, tombstones: recall {r:6.1%}   {us:4.0f} µs   memory still holds {len(X):,} vectors')
fresh = faiss.IndexHNSWFlat(D, 16, faiss.METRIC_INNER_PRODUCT); fresh.hnsw.efConstruction = 64
t = time.perf_counter(); fresh.add(X[alive]); build = time.perf_counter() - t; fresh.hnsw.efSearch = 64
_, I = fresh.search(Q, 10); r = np.mean([len(set(alive[a].tolist()) & set(b.tolist())) / 10 for a, b in zip(I, truth)])
print(f'rebuilt with the {len(alive):,} live vectors: recall {r:6.1%}, build {build:.1f} s')`;
const OUT_DELETE = String.raw` 10% deleted, tombstones: recall  96.4%     60 µs   memory still holds 200,000 vectors
 30% deleted, tombstones: recall  95.4%     66 µs   memory still holds 200,000 vectors
 60% deleted, tombstones: recall  92.5%     63 µs   memory still holds 200,000 vectors
rebuilt with the 80,106 live vectors: recall  94.4%, build 4.2 s`;
const PY_SHARD = String.raw`# 8. Scaling out: shards, merging results, and replicas
parts = np.array_split(np.arange(len(X)), 4)                            # 4 shards of 50,000
def shard_search(make_index, k=10):
    Ds, Is, times = [], [], []
    for p in parts:
        ix = make_index(); ix.add(X[p])
        t = time.perf_counter(); d_, i_ = ix.search(Q, k); times.append((time.perf_counter() - t) / len(Q) * 1e6)
        Ds.append(d_); Is.append(p[i_])
    Dall, Iall = np.hstack(Ds), np.hstack(Is)
    best = np.argsort(-Dall, axis=1)[:, :k]                             # merge: keep the 10 best of 40
    return np.take_along_axis(Iall, best, 1), max(times)
I, slowest = shard_search(lambda: faiss.IndexFlatIP(D))
print(f'4 exact shards merged: same top 10 as one exact index for {np.mean([set(a) == set(b) for a, b in zip(I, TRUE)]):.0%} of queries; slowest shard {slowest:.0f} µs')
def hnsw16():
    ix = faiss.IndexHNSWFlat(D, 16, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = 64; ix.hnsw.efSearch = 64; return ix
I, slowest = shard_search(hnsw16)
print(f'4 HNSW shards merged: recall@10 {recall(I):.1%} (one big HNSW at the same efSearch: 96.6%); slowest shard {slowest:.0f} µs')
qps = 1e6 / slowest
for replicas in (1, 3):
    print(f'{replicas} replica(s) of each shard: about {round(qps * replicas, -2):,.0f} queries a second (one core per copy)')`;
const OUT_SHARD = String.raw`4 exact shards merged: same top 10 as one exact index for 100% of queries; slowest shard 164 µs
4 HNSW shards merged: recall@10 97.9% (one big HNSW at the same efSearch: 96.6%); slowest shard 39 µs
1 replica(s) of each shard: about 25,400 queries a second (one core per copy)
3 replica(s) of each shard: about 76,100 queries a second (one core per copy)`;
const PY_BENCH = String.raw`# 9. Benchmarking: recall against speed, then pick an operating point
configs = []
for ef in (16, 32, 64):
    configs.append((f'HNSW M16 ef {ef}', hnsw[16], 4 * D + 128, ef))
configs.append(('HNSW M32 ef 64', hnsw[32], 4 * D + 256, 64))
for npb in (64, 256):
    configs.append((f'IVF flat nprobe {npb}', ivf, 4 * D, npb))
configs.append(('IVF-PQ 32 + rescore', rows[-1][1], 32 + 4 * D, 128))
configs.append(('exact (flat)', flat, 4 * D))
results = []
for c in configs:
    name, ix, size = c[:3]
    if len(c) == 4 and name.startswith('HNSW'): ix.hnsw.efSearch = c[3]
    elif len(c) == 4: faiss.extract_index_ivf(ix).nprobe = c[3]
    t = time.perf_counter(); _, I = ix.search(Q, 10); us = (time.perf_counter() - t) / len(Q) * 1e6
    results.append((name, recall(I), 1e6 / us, size))
    print(f'{name:22} recall@10 {recall(I):6.1%}   {1e6 / us:8,.0f} queries/s   {size:4} bytes a vector in memory')
ok = [r for r in results if r[1] >= 0.95]
print('target recall@10 >= 95%: fastest is', max(ok, key=lambda r: r[2])[0])`;
const OUT_BENCH = String.raw`HNSW M16 ef 16         recall@10  77.1%     53,542 queries/s    640 bytes a vector in memory
HNSW M16 ef 32         recall@10  91.2%     43,136 queries/s    640 bytes a vector in memory
HNSW M16 ef 64         recall@10  96.6%     25,749 queries/s    640 bytes a vector in memory
HNSW M32 ef 64         recall@10  97.4%     19,579 queries/s    768 bytes a vector in memory
IVF flat nprobe 64     recall@10  81.8%      8,562 queries/s    512 bytes a vector in memory
IVF flat nprobe 256    recall@10  94.1%      2,574 queries/s    512 bytes a vector in memory
IVF-PQ 32 + rescore    recall@10  88.2%      8,342 queries/s    544 bytes a vector in memory
exact (flat)           recall@10 100.0%      2,061 queries/s    512 bytes a vector in memory
target recall@10 >= 95%: fastest is HNSW M16 ef 64`;
const PY_SIZE = String.raw`# 10. Sizing: memory for millions of vectors, by index type
def gb(n, per): return n * per / 1e9
d = 1024
kinds = [('flat float32', 4 * d), ('HNSW M16, float32', 4 * d + 128), ('HNSW M16, int8', d + 128),
         ('IVF-PQ 64 bytes', 64 + 8), ('binary + float32 on disk', d // 8)]
print(f'{"index (1024-d)":26}' + ''.join(f'{n:>12,}' for n in (1_000_000, 10_000_000, 100_000_000)))
for name, per in kinds:
    print(f'{name:26}' + ''.join(f'{gb(n, per):10.1f} GB' for n in (1_000_000, 10_000_000, 100_000_000)))
meta = 300                                             # bytes of metadata (source, page, dates, groups) per chunk
print(f'metadata at {meta} bytes a chunk adds {gb(10_000_000, meta):.1f} GB for 10 million chunks; the chunk text is usually stored too')`;
const OUT_SIZE = String.raw`index (1024-d)               1,000,000  10,000,000 100,000,000
flat float32                     4.1 GB      41.0 GB     409.6 GB
HNSW M16, float32                4.2 GB      42.2 GB     422.4 GB
HNSW M16, int8                   1.2 GB      11.5 GB     115.2 GB
IVF-PQ 64 bytes                  0.1 GB       0.7 GB       7.2 GB
binary + float32 on disk         0.1 GB       1.3 GB      12.8 GB
metadata at 300 bytes a chunk adds 3.0 GB for 10 million chunks; the chunk text is usually stored too`;
const VDB_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Recall@10 of an approximate search
exact = [4, 9, 12, 15, 21, 30, 33, 41, 47, 58]
approx = [4, 12, 9, 15, 30, 21, 66, 41, 58, 72]
hit = len(set(exact) & set(approx))
print(f'P1 {hit} of the 10 true neighbours were found: recall@10 = {hit / 10:.0%}; the order does not count for recall')

# P2. Memory for an HNSW index
n, d, M = 20_000_000, 768, 16
vec = n * d * 4; links = n * 2 * M * 4                 # layer 0 keeps up to 2 x M neighbours, 4 bytes each
print(f'P2 vectors {vec / 1e9:.1f} GB + links {links / 1e9:.2f} GB = {(vec + links) / 1e9:.1f} GB; with int8 vectors {(n * d + links) / 1e9:.1f} GB')

# P3. How much to fetch when you post-filter
match, k = 0.02, 10
print(f'P3 with 2% of chunks passing the filter you would fetch about {k / match:.0f} to expect 10 survivors; fetching 100 leaves {100 * match:.0f} on average')

# P4. Shards and replicas
n, per_vec, node_gb, usable = 50_000_000, 1024 + 128, 64, 0.7
total = n * per_vec / 1e9
shards = -(-total // (node_gb * usable))
qps_needed, qps_per_copy = 3000, 800
copies = -(-qps_needed // qps_per_copy)
print(f'P4 index {total:.1f} GB -> {shards:.0f} shards; {copies:.0f} copies of each for {qps_needed:,} queries a second -> {shards * copies:.0f} machines')

# P5. IVF settings
N = 1_000_000
nlist = int(4 * N ** 0.5); nprobe = 40
scanned = N * nprobe / nlist
print(f'P5 nlist {nlist:,}; nprobe {nprobe} scans {nprobe / nlist:.1%} of clusters, about {scanned:,.0f} vectors plus {nlist:,} centroid checks')`;
const VDB_OUT_PRACTICE = String.raw`P1 8 of the 10 true neighbours were found: recall@10 = 80%; the order does not count for recall
P2 vectors 61.4 GB + links 2.56 GB = 64.0 GB; with int8 vectors 17.9 GB
P3 with 2% of chunks passing the filter you would fetch about 500 to expect 10 survivors; fetching 100 leaves 2 on average
P4 index 57.6 GB -> 2 shards; 4 copies of each for 3,000 queries a second -> 8 machines
P5 nlist 4,000; nprobe 40 scans 1.0% of clusters, about 10,000 vectors plus 4,000 centroid checks`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['what a vector database does', PY_DB],
  ['exact search', PY_EXACT],
  ['graph search by hand', PY_GRAPH],
  ['HNSW settings', PY_HNSW],
  ['IVF and product quantization', PY_IVFPQ],
  ['filtered search', PY_FILTER],
  ['deletes and rebuilds', PY_DELETE],
  ['shards and replicas', PY_SHARD],
  ['benchmarking recall and speed', PY_BENCH],
  ['sizing memory', PY_SIZE],
  ['practice: solutions', VDB_PY_PRACTICE],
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

const VDB_QA = [
  card('1. What is a vector database, and what does it add over a NumPy array of embeddings?', 'A store for vectors plus their ids and metadata that answers “give me the k nearest vectors to this one”, usually with an approximate index. On top of the array it adds upsert and delete by id, metadata filters, persistence, an index that stays fast as data grows, and in a server: replication, sharding, access control and backups. Our 40-line TinyVectorDB (step 1) shows the core: records, upsert, delete and a filtered query.'),
  card('2. Why not always use exact (brute-force) search?', 'Exact search compares the query with every vector, so cost grows in a straight line with the data. It is perfect in recall and fine up to roughly a few hundred thousand vectors. In our run one query took 0.36 ms at 25,000 vectors and 2.69 ms at 200,000; at 10 million that is over 100 ms and 5.1 GB for 128-d vectors (step 2). Approximate nearest neighbour (ANN) indexes trade a little recall for a large speed-up.'),
  card('3. How does HNSW work?', 'Hierarchical Navigable Small World: each vector is a node linked to about M close neighbours, with a few long links, in several layers where upper layers have fewer nodes. A search starts at the top, greedily moves to closer nodes, drops a layer and repeats, then does a best-first search at the bottom keeping the efSearch best candidates. Our hand-made one-layer graph found the true nearest point 95% of the time while computing only 9.8% of the distances (step 3).'),
  card('4. What do M, efConstruction and efSearch do?', 'M is links per node: more gives higher recall but more memory (about 2 × M × 4 bytes per vector at the bottom layer) and slower builds. efConstruction is the search width while building: higher builds a better graph more slowly. efSearch is the width at query time and the main dial: in our run M 16 went from 77.1% recall@10 at efSearch 16 to 96.6% at 64 and 98.3% at 256, while time per query rose about 8 times (step 4).'),
  card('5. What are IVF and product quantization?', 'IVF (inverted file) clusters vectors with k-means into nlist lists and only scans the nprobe nearest lists per query. PQ splits each vector into m pieces and stores each piece as the id of its nearest of 256 centroids, so a 512-byte vector becomes m bytes. PQ alone loses recall (38.6% at 16 bytes); re-scoring the top candidates with full vectors brings it back up (82.6%, step 5). They are used when the index must fit in less memory.'),
  card('6. How do you combine vector search with a metadata filter?', 'Post-filtering (search, then drop non-matching results) returns too few results when the filter is selective: at 5% matching, fetching 10 left 0.5 results on average. Filtering inside the index skips non-matching nodes but can get stuck in a sparse graph: 44.6% recall at 5%. Pre-filtering then exact search over the matching subset was 100% and fastest at low selectivity (step 6). Good vector databases choose between these based on how selective the filter is.'),
  card('7. How are deletes and updates handled in an ANN index?', 'Most indexes cannot remove a node cleanly, so a delete marks it as a tombstone that searches skip; an update is a delete plus an insert. Tombstones keep using memory and slowly hurt the graph (recall 96.4% at 10% deleted, 92.5% at 60%), so systems compact or rebuild in the background: our rebuild kept only 80,106 live vectors and took 4.2 s (step 7).'),
  card('8. How does a vector database scale past one machine?', 'Sharding splits the vectors across machines; every query goes to all shards and the top results are merged. Exact shards give exactly the same top 10 as one index; HNSW shards gave 97.9% recall (step 8). Replicas are full copies of a shard that add query throughput and survive a machine failing. Shards are for size, replicas for traffic and availability.'),
  card('9. How do you choose index settings?', 'Measure. Build a test set of queries with exact answers (brute force), then for each candidate index and setting record recall@10, latency or queries per second, memory and build time. Set a recall target first, for example 95%, then take the fastest setting that meets it: here HNSW M 16 with efSearch 64 at 96.6% (step 9). Re-check when the data grows, since recall at a fixed setting drifts.'),
  card('10. How much memory does a vector index need, and how do you choose a product?', 'Vectors take n × dimensions × 4 bytes as float32: 10 million 1024-d vectors are 41 GB, plus about 1.2 GB of HNSW links and the metadata and text (step 10). int8 cuts the vectors by 4, PQ by 16 to 64. Pick a library (FAISS, hnswlib) for a fixed dataset inside one app; pgvector when you already run Postgres and have up to a few million vectors; a vector database (Qdrant, Weaviate, Milvus, Pinecone) for large, changing, filtered or multi-tenant data.'),
];

const VDB_PRACTICE_CARDS = [
  card('P1. Recall@10', 'The exact top 10 is [4, 9, 12, 15, 21, 30, 33, 41, 47, 58]. Your ANN index returned [4, 12, 9, 15, 30, 21, 66, 41, 58, 72]. What is recall@10?'),
  card('P2. HNSW memory', '20 million 768-d float32 vectors in HNSW with M = 16 (bottom layer keeps 2 × M links of 4 bytes). How much memory, and how much with int8 vectors?'),
  card('P3. Post-filter fetch size', 'Only 2% of chunks pass the tenant filter. How many results should a post-filter fetch to expect 10 survivors? How many survive if you fetch 100?'),
  card('P4. Shards and replicas', '50 million vectors at 1,152 bytes each, machines with 64 GB of which 70% is usable for the index. You need 3,000 queries a second and one copy handles 800. How many shards, copies and machines?'),
  card('P5. IVF settings', 'One million vectors, nlist = 4 × √N, nprobe = 40. What share of the lists is scanned, and about how many vectors are compared?'),
  card('Say it out loud', 'In one minute: “Our RAG search is slow and sometimes misses results for small customers. How would you fix the vector search?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-vector-databases',
  code,
  factsTitle: 'Vector Databases',
  factsFoot: 'A vector database stores vectors with ids and metadata and finds the nearest ones fast. Exact search is perfect but slows with every vector, so HNSW graphs or IVF and PQ trade a little recall for speed and memory. Filters, deletes, shards and replicas are where real systems differ, and every setting is chosen by measuring recall against speed.',
  steps: [
  {
    label: 'Vector DB',
    title: 'What a vector database stores and does',
    kind: 'Concept',
    body: [
      'After 10 Embeddings every chunk is a vector. A <strong>vector database</strong> keeps those vectors together with an <strong>id</strong> and <strong>metadata</strong> (source, page, tenant, date) and answers one question fast: “which k stored vectors are nearest to this query vector?” That is <strong>k-nearest-neighbour search</strong>, and it is the R in RAG.',
      'Our <strong>TinyVectorDB</strong> is 40 lines and shows the whole contract. <strong>Upsert</strong> inserts a record or replaces the one with the same id, so re-ingesting a changed chunk never makes a duplicate. <strong>Delete</strong> removes by id. <strong>Query</strong> scores every vector by dot product (the vectors have length 1, so this is cosine) and can take a <strong>where</strong> filter: the plain top 3 held a t4 chunk, and the t3 filter replaced it with the next t3 chunk.',
      'Everything a real vector database adds sits on this core: an index so queries stay fast as data grows (steps 3 to 5), filters that still return enough results (step 6), deletes that do not slowly break the index (step 7), and persistence, replication and sharding (step 8).',
    ],
    example: { title: 'The vector database contract', steps: [
      'Upsert: id, vector, metadata.',
      'Query: vector, k, optional filter.',
      'Delete by id; same id replaces.',
      'Persist, replicate, back up.',
    ] },
    note: { title: 'In AI', text: 'Common choices: libraries such as FAISS and hnswlib; pgvector inside Postgres; and databases such as Qdrant, Weaviate, Milvus, Pinecone, Chroma and LanceDB. Elasticsearch, OpenSearch, Redis and MongoDB also offer vector search.' },
    plain: [
      { term: 'vector database', means: 'A store that finds the vectors nearest to a query vector, with ids and metadata.', everyday: 'A library sorted by topic instead of by title.', ai: 'The retriever’s back end.' },
      { term: 'upsert', means: 'Insert, or replace if the id already exists.', everyday: 'Saving a file over the old version.', ai: 'Safe re-ingestion.' },
      { term: 'k-NN', means: 'Finding the k items nearest to a point.', everyday: 'The five closest coffee shops.', ai: 'top_k in RAG.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Records', value: '20,000 × 128 numbers' },
      { label: 'Vectors', value: '10.2 MB' },
      { label: 'Filter', value: 'tenant = t3', hot: true },
      { label: 'Upsert', value: 'same id, no duplicate' },
    ],
    view: () => row(
      table({ title: 'what each call does', cols: ['effect'],
        rows: [['add or replace by id'], ['remove by id'], ['nearest k, filtered']], lead: (i) => ['upsert', 'delete', 'query'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DB, 'python', 'tiny_vector_db.py'), output(OUT_DB, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Exact',
    title: 'Exact search: always right, but slower with every vector',
    kind: 'Step',
    body: [
      '<strong>Exact</strong> or <strong>brute-force</strong> search computes the similarity between the query and <strong>every</strong> stored vector and keeps the top k. Its recall is 100% by definition, so it is the yardstick for everything else in this lesson.',
      'Its cost grows in a straight line with the data. One query took <strong>0.36 ms</strong> over 25,000 vectors and <strong>2.69 ms</strong> over 200,000. At that rate 10 million vectors would take about <strong>135 ms</strong> a query, before any LLM call, and need 5.1 GB. Batching 1,000 queries together is much faster per query (matrix maths), but a chat app answers one question at a time.',
      'So exact search is the right choice up to a few hundred thousand vectors, for small filtered subsets (step 6), and for building test sets. Beyond that we use <strong>approximate nearest neighbour</strong> (ANN) indexes, which look at a small part of the data and accept missing a neighbour now and then.',
    ],
    example: { title: 'When exact search is fine', steps: [
      'Under a few hundred thousand vectors.',
      'A filtered subset of a few thousand.',
      'Making the true answers for a benchmark.',
      'Anything bigger: an ANN index.',
    ] },
    note: { title: 'Interview tip', text: 'Say the trade-off in one line: exact search is O(n) per query with perfect recall; ANN indexes are sub-linear with recall below 100%, and you tune how far below.' },
    plain: [
      { term: 'brute force', means: 'Checking every item.', everyday: 'Reading every page to find a word.', ai: 'IndexFlat in FAISS.' },
      { term: 'ANN', means: 'Approximate nearest neighbour: fast search that may miss a few true neighbours.', everyday: 'Asking the librarian instead of reading every shelf.', ai: 'HNSW, IVF.' },
    ],
    lines: part(2),
    facts: [
      { label: '25,000 vectors', value: '0.36 ms a query' },
      { label: '200,000 vectors', value: '2.69 ms a query' },
      { label: '10 million', value: 'about 135 ms', hot: true },
      { label: 'Recall', value: 'always 100%' },
    ],
    view: () => row(
      table({ title: 'one query, exact search', cols: ['memory', 'time'],
        rows: [['12.8 MB', '0.36 ms'], ['25.6 MB', '0.79 ms'], ['51.2 MB', '1.83 ms'], ['102.4 MB', '2.69 ms']], lead: (i) => ['25k', '50k', '100k', '200k'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_EXACT, 'python', 'exact_search.py'), output(OUT_EXACT, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Graph',
    title: 'Graph search by hand: walk to closer neighbours',
    kind: 'Step',
    body: [
      'The idea behind the most used ANN index is a <strong>proximity graph</strong>: link each vector to its nearest neighbours, then search by walking. We linked each of 20,000 points to its 16 nearest, made links two-way, and added 2 random long links each, giving about 22.5 links per point. The long links make it a <strong>small world</strong>: any point is a few hops from any other.',
      'The search is <strong>best-first</strong>: start at an entry point, look at its neighbours, move to the closest ones, and keep a list of the <strong>ef</strong> best points seen. Stop when no unexplored point can beat the worst one in the list. A larger ef explores more.',
      'With ef 10 it computed only <strong>1.6%</strong> of the distances and found the true nearest point 48.5% of the time. With ef 100 it found it <strong>95.0%</strong> of the time while computing <strong>9.8%</strong> of the distances, and recall@10 was 82.2%. That is the whole bargain of ANN: a dial between work and recall.',
    ],
    example: { title: 'Best-first graph search', steps: [
      'Start at an entry point.',
      'Score its neighbours against the query.',
      'Move to the closest unexplored one.',
      'Keep the ef best; stop when none can improve.',
    ] },
    note: { title: 'Interview tip', text: 'Recall@k is the share of the true top k that the index returned. Always say which k, and that it is measured against exact search on the same data.' },
    plain: [
      { term: 'proximity graph', means: 'Vectors as nodes, linked to their near neighbours.', everyday: 'Friends of friends.', ai: 'The base of HNSW.' },
      { term: 'ef', means: 'How many candidates the search keeps; bigger is slower and more accurate.', everyday: 'How many shops you check before buying.', ai: 'efSearch.' },
      { term: 'recall@k', means: 'Share of the true top k that were returned.', everyday: 'How many of the ten best you actually found.', ai: 'ANN quality metric.' },
    ],
    lines: part(3),
    facts: [
      { label: 'ef 10', value: '48.5% nearest, 1.6% work' },
      { label: 'ef 40', value: '82.5% nearest, 4.7% work' },
      { label: 'ef 100', value: '95.0% nearest, 9.8% work', hot: true },
      { label: 'ef 200', value: '97.0% nearest, 17.6% work' },
    ],
    view: () => row(
      table({ title: 'hand-made graph, 20,000 points', cols: ['nearest', 'recall@10', 'work'],
        rows: [['48.5%', '37.4%', '1.6%'], ['82.5%', '66.4%', '4.7%'], ['95.0%', '82.2%', '9.8%'], ['97.0%', '89.9%', '17.6%']], lead: (i) => ['ef 10', 'ef 40', 'ef 100', 'ef 200'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_GRAPH, 'python', 'graph_search.py'), output(OUT_GRAPH, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'HNSW',
    title: 'HNSW: a layered graph with three settings',
    kind: 'Step',
    body: [
      '<strong>HNSW</strong> (Hierarchical Navigable Small World) is the default index in most vector databases. It builds a graph like ours, plus <strong>layers</strong>: every vector is on the bottom layer, a random few are also on higher layers with longer links. A search starts at the top, quickly gets close, then drops down and does the careful best-first search at the bottom.',
      'Three settings matter. <strong>M</strong> is links per node: more links mean better recall but more memory (about 2 × M × 4 bytes per vector at the bottom) and slower builds: 7.4 s for M 8, 15.0 s for M 32. <strong>efConstruction</strong> is the search width while building (64 here). <strong>efSearch</strong> is the width at query time and the dial you turn most.',
      'On 200,000 vectors, M 16 gave <strong>77.1%</strong> recall@10 at efSearch 16, <strong>96.6%</strong> at 64 and 98.3% at 256, in 19, 39 and 158 µs. Exact search took 2,690 µs. M 8 could not pass 93.6% even at 256. Rule of thumb: M 16 to 32, efConstruction 100 to 200, then raise efSearch until recall is high enough.',
    ],
    example: { title: 'Tuning HNSW', steps: [
      'Pick M 16 (32 for high recall).',
      'Build with efConstruction about 100–200.',
      'Raise efSearch until recall is enough.',
      'efSearch must be at least k.',
    ] },
    note: { title: 'In AI', text: 'Qdrant calls them m, ef_construct and hnsw_ef; pgvector uses m, ef_construction and hnsw.ef_search; Weaviate uses maxConnections, efConstruction and ef. Changing M or efConstruction needs a rebuild; efSearch can change per query.' },
    plain: [
      { term: 'HNSW', means: 'Hierarchical Navigable Small World: a layered proximity graph.', everyday: 'Motorways first, then local roads.', ai: 'Default ANN index.' },
      { term: 'M', means: 'Links per node in the graph.', everyday: 'How many friends each person keeps.', ai: 'Memory versus recall.' },
      { term: 'efSearch', means: 'Candidate list size at query time.', everyday: 'How hard you look.', ai: 'Speed versus recall.' },
    ],
    lines: part(4),
    facts: [
      { label: 'M 16, ef 16', value: '77.1% in 19 µs' },
      { label: 'M 16, ef 64', value: '96.6% in 39 µs', hot: true },
      { label: 'M 32, ef 256', value: '98.9% in 200 µs' },
      { label: 'Exact search', value: '100% in 2,690 µs' },
    ],
    view: () => row(
      table({ title: 'recall@10 on 200,000 vectors', cols: ['ef 16', 'ef 64', 'ef 256'],
        rows: [['43.8%', '82.3%', '93.6%'], ['77.1%', '96.6%', '98.3%'], ['87.6%', '97.4%', '98.9%']], lead: (i) => ['M 8', 'M 16', 'M 32'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_HNSW, 'python', 'hnsw.py'), output(OUT_HNSW, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i < 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'IVF + PQ',
    title: 'IVF and product quantization: less memory, then re-score',
    kind: 'Step',
    body: [
      '<strong>IVF</strong> (inverted file) runs k-means to split the vectors into <strong>nlist</strong> clusters (1,024 here). A query only scans the <strong>nprobe</strong> clusters whose centres are nearest (128 here, about an eighth). It keeps full vectors, so memory is the same as exact search: 88.3% recall@10 in 193 µs.',
      '<strong>Product quantization</strong> (PQ) shrinks the vectors. It cuts each 128-number vector into m pieces and stores each piece as the number of its nearest of 256 learned centres, so one piece is one byte. At m 16 a 512-byte vector becomes <strong>16 bytes</strong>, 32 times smaller, but recall fell to <strong>38.6%</strong> because distances are now rough.',
      'The fix is <strong>re-scoring</strong>: let the compressed index find 100 candidates, then score those with the full vectors kept on disk or in cheaper memory and keep the best 10. Recall went from 38.6% to <strong>82.6%</strong> at 16 bytes and from 62.1% to 88.2% at 32 bytes. This is the same idea as binary vectors plus rescore in 10 Embeddings.',
    ],
    example: { title: 'Compressed search', steps: [
      'IVF: scan only nearby clusters.',
      'PQ: store each piece as a 1-byte code.',
      'Fetch extra candidates with the codes.',
      'Re-score them with full vectors.',
    ] },
    note: { title: 'Interview tip', text: 'Typical starting points: nlist about 4 × √N to 16 × √N, nprobe 1–10% of nlist. IVF needs training on a sample of real vectors, so it fits data that does not change much; HNSW needs no training.' },
    plain: [
      { term: 'IVF', means: 'Inverted file: cluster the vectors, search only nearby clusters.', everyday: 'Only searching the right aisle.', ai: 'nlist, nprobe.' },
      { term: 'product quantization', means: 'Storing each piece of a vector as a code for its nearest learned centre.', everyday: 'Describing a colour as “dark blue” instead of exact numbers.', ai: 'PQ, 16–64 bytes a vector.' },
      { term: 're-scoring', means: 'Checking a short list again with exact vectors.', everyday: 'A second look at the shortlist.', ai: 'Refine step.' },
    ],
    lines: part(5),
    facts: [
      { label: 'IVF flat', value: '88.3%, 512 bytes' },
      { label: 'PQ 16 bytes', value: '38.6%' },
      { label: 'PQ 16 + rescore', value: '82.6%', hot: true },
      { label: 'PQ 32 + rescore', value: '88.2%' },
    ],
    view: () => row(
      table({ title: 'nprobe 128 of 1,024 lists', cols: ['bytes', 'recall@10'],
        rows: [['512', '88.3%'], ['16', '38.6%'], ['16', '82.6%'], ['32', '62.1%'], ['32', '88.2%']], lead: (i) => ['IVF flat', 'PQ 16', 'PQ 16 + rescore', 'PQ 32', 'PQ 32 + rescore'][i], rowTone: (i) => (i === 1 || i === 3 ? 'drop' : i === 2 || i === 4 ? 'keep' : '') }),
      col(codeBox(PY_IVFPQ, 'python', 'ivf_pq.py'), output(OUT_IVFPQ, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'drop' : i === 2 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Filters',
    title: 'Filtered search: post-filter, pre-filter or inside the index',
    kind: 'Step',
    body: [
      'RAG queries nearly always carry a filter: this tenant, this product, this language, not archived (10 Document Processing step 7). There are three ways to apply it. <strong>Post-filter</strong>: search, then drop results that do not match. <strong>Filter inside the index</strong>: the graph walk skips nodes that do not match. <strong>Pre-filter</strong>: find the matching ids first, then search only those, exactly.',
      'Post-filtering breaks when the filter is selective. With 5% of chunks matching, fetching 10 left <strong>0.5 results</strong> on average, and fetching 100 left 4.7. Filtering inside HNSW always returned 10 at 5%, but recall was only <strong>44.6%</strong>, because the matching nodes are scattered and the walk gets lost; widening efSearch to 512 lifted it to 71.1% at 8 times the cost.',
      'Pre-filtering plus exact search was <strong>100%</strong> every time and the <strong>fastest</strong> when few chunks match: 46 µs at 5% and 5 µs at 0.5%, because the subset is tiny. At 50% it was the slowest. Good vector databases pick the plan from how selective the filter is, and you should index the fields you filter on (payload or metadata indexes).',
    ],
    example: { title: 'Choosing a filter plan', steps: [
      'Most chunks match: filter inside the index.',
      'Few match: pre-filter, then exact search.',
      'Never post-filter a fixed top 10.',
      'Index the metadata fields you filter on.',
    ] },
    note: { title: 'Interview tip', text: 'Multi-tenant RAG is the classic case. Options: one collection per tenant, a tenant field with a filter, or partitions by tenant. Small tenants with a shared HNSW graph is exactly where recall drops, so test them separately.' },
    plain: [
      { term: 'selectivity', means: 'The share of records that pass a filter.', everyday: 'How picky the search is.', ai: 'Decides the filter plan.' },
      { term: 'post-filter', means: 'Filtering after the vector search.', everyday: 'Picking red shirts from the ten nearest shirts.', ai: 'Too few results.' },
      { term: 'pre-filter', means: 'Filtering before the vector search.', everyday: 'Going to the red-shirt rack first.', ai: 'Exact on a subset.' },
    ],
    lines: part(6),
    facts: [
      { label: '5%, post-filter 10', value: '0.5 results' },
      { label: '5%, inside HNSW', value: '44.6% recall' },
      { label: '5%, pre-filter', value: '100% in 46 µs', hot: true },
      { label: '0.5%, pre-filter', value: '100% in 5 µs' },
    ],
    view: () => row(
      table({ title: 'recall@10 by share matching', cols: ['50%', '5%', '0.5%'],
        rows: [['49.0%', '4.8%', '0.6%'], ['93.9%', '42.2%', '5.1%'], ['93.9%', '44.6%', '11.0%'], ['98.0%', '71.1%', '37.4%'], ['100%', '100%', '100%']], lead: (i) => ['post, fetch 10', 'post, fetch 100', 'inside HNSW', 'inside, ef 512', 'pre-filter exact'][i], rowTone: (i) => (i === 4 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_FILTER, 'python', 'filtered_search.py'), output(OUT_FILTER, { title: 'Output', tone: (i) => ([5, 11, 17].includes(i) ? 'keep' : [1, 7, 13].includes(i) ? 'drop' : '') })),
    ),
  },
  {
    label: 'Deletes',
    title: 'Deletes and updates: tombstones, then a rebuild',
    kind: 'Step',
    body: [
      'A graph index cannot cleanly remove a node: other nodes route through it. So most systems mark a deleted vector as a <strong>tombstone</strong>: it stays in the graph for routing, and searches skip it in the results. An <strong>update</strong> is a delete plus an insert of the new vector, which is why upserting a changed chunk works (step 1).',
      'Tombstones are cheap but not free. Recall held up well here, <strong>96.4%</strong> with 10% deleted and 92.5% with 60% deleted, but memory still held all <strong>200,000</strong> vectors when only 80,106 were alive, and queries keep walking through dead nodes.',
      'So databases <strong>compact</strong> or <strong>rebuild</strong> in the background: here rebuilding with the 80,106 live vectors took 4.2 s and gave 94.4% recall in 40% of the memory. With 10 Document Processing’s hash sync, deletes and updates stay small, which keeps tombstones few.',
    ],
    example: { title: 'Changing data in an index', steps: [
      'Delete: mark as a tombstone.',
      'Update: tombstone plus new insert.',
      'Watch the share of dead vectors.',
      'Compact or rebuild in the background.',
    ] },
    note: { title: 'In AI', text: 'Qdrant runs an optimizer that merges segments and drops deleted points; Milvus compacts segments; pgvector relies on VACUUM and a REINDEX for HNSW; FAISS IndexHNSW needs a rebuild (or IDSelector to skip ids, as here).' },
    plain: [
      { term: 'tombstone', means: 'A mark that says a record is deleted, while it stays stored.', everyday: 'Crossing out an address in a notebook.', ai: 'Soft delete.' },
      { term: 'compaction', means: 'Rewriting storage without the deleted records.', everyday: 'Copying the notebook without the crossed-out lines.', ai: 'Background job.' },
    ],
    lines: part(7),
    facts: [
      { label: '10% deleted', value: '96.4% recall' },
      { label: '60% deleted', value: '92.5% recall', hot: true },
      { label: 'Memory', value: 'still 200,000 vectors' },
      { label: 'Rebuild', value: '80,106 live, 4.2 s' },
    ],
    view: () => row(
      table({ title: 'HNSW M 16 with tombstones', cols: ['recall@10', 'vectors held'],
        rows: [['96.4%', '200,000'], ['95.4%', '200,000'], ['92.5%', '200,000'], ['94.4%', '80,106']], lead: (i) => ['10% deleted', '30% deleted', '60% deleted', 'rebuilt'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_DELETE, 'python', 'deletes.py'), output(OUT_DELETE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Scale out',
    title: 'Shards for size, replicas for traffic',
    kind: 'Step',
    body: [
      'When the index no longer fits on one machine, you <strong>shard</strong>: split the vectors across machines. Every query goes to <strong>all</strong> shards, each returns its own top 10, and a coordinator <strong>merges</strong> them by score and keeps the best 10. Latency is set by the slowest shard.',
      'With exact search the merged result is <strong>identical</strong> to one big index (100% of queries here), because the true top 10 must be in some shard’s top 10. With HNSW shards, recall was <strong>97.9%</strong>, slightly above one big graph at the same efSearch, since each smaller graph is easier to search; the cost is four searches per query.',
      '<strong>Replicas</strong> are full copies of a shard. They do not help size; they add throughput (each copy serves its own queries) and keep search running when a machine fails. One copy here handled about 25,400 queries a second; three copies about 76,100. Size decides shards, traffic and availability decide replicas.',
    ],
    example: { title: 'Scaling a vector store', steps: [
      'Too big for one machine: add shards.',
      'Query all shards, merge top k.',
      'Too many queries: add replicas.',
      'Need uptime: at least 2 replicas.',
    ] },
    note: { title: 'Interview tip', text: 'Shard by id hash for even sizes, or by tenant so a filtered query touches one shard. Mention that ingestion must route each upsert and delete to the right shard.' },
    plain: [
      { term: 'shard', means: 'One part of the data, on its own machine.', everyday: 'Splitting a phone book A–M and N–Z.', ai: 'Horizontal scaling.' },
      { term: 'replica', means: 'A full copy of a shard.', everyday: 'A second photocopy of the same book.', ai: 'Throughput and uptime.' },
    ],
    lines: part(8),
    facts: [
      { label: '4 exact shards', value: '100% same as one' },
      { label: '4 HNSW shards', value: '97.9% recall', hot: true },
      { label: '1 copy each', value: 'about 25,400 q/s' },
      { label: '3 copies each', value: 'about 76,100 q/s' },
    ],
    view: () => row(
      table({ title: 'what each adds', cols: ['helps with'],
        rows: [['data size'], ['queries a second'], ['machine failure']], lead: (i) => ['shards', 'replicas', 'replicas'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_SHARD, 'python', 'shards.py'), output(OUT_SHARD, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Benchmark',
    title: 'Benchmarking: recall against speed, then pick',
    kind: 'Step',
    body: [
      'Index settings are chosen by <strong>measuring</strong>, never by default. Make a test set of real queries, compute their true top 10 with exact search, then run every candidate and record <strong>recall@10</strong>, <strong>queries per second</strong>, memory and build time. Plotting recall against speed gives a curve, and you pick a point on it.',
      'Set the target before you look: here recall@10 of at least <strong>95%</strong>. HNSW M 16 at efSearch 16 was fastest (53,542 a second) but only 77.1%; at efSearch 64 it reached <strong>96.6%</strong> at 25,749 a second, the fastest setting that met the target. IVF needed nprobe 256 to reach 94.1% and was 10 times slower; exact search was 100% at 2,061 a second.',
      'Re-run the benchmark when data grows or changes, since recall at fixed settings drifts. ann-benchmarks.com and VectorDBBench publish such curves, but your own vectors and filters are what count.',
    ],
    example: { title: 'Benchmark recipe', steps: [
      'Sample real queries; get exact top 10.',
      'Run each index and setting.',
      'Record recall, speed, memory, build time.',
      'Take the fastest that meets the target.',
    ] },
    note: { title: 'Interview tip', text: 'Separate the two recalls: ANN recall (did the index return the true nearest vectors?) and retrieval recall (did the right chunk come back for the question?). 10 RAG Evaluation covers the second.' },
    plain: [
      { term: 'QPS', means: 'Queries per second one setup can answer.', everyday: 'Customers served per hour.', ai: 'Throughput.' },
      { term: 'operating point', means: 'The chosen setting on the recall–speed curve.', everyday: 'Picking a gear for the road.', ai: 'efSearch 64.' },
    ],
    lines: part(9),
    facts: [
      { label: 'HNSW ef 16', value: '77.1%, 53,542 q/s' },
      { label: 'HNSW ef 64', value: '96.6%, 25,749 q/s', hot: true },
      { label: 'IVF nprobe 256', value: '94.1%, 2,574 q/s' },
      { label: 'Exact', value: '100%, 2,061 q/s' },
    ],
    view: () => row(
      table({ title: 'target: recall@10 at least 95%', cols: ['recall@10', 'q/s'],
        rows: [['77.1%', '53,542'], ['91.2%', '43,136'], ['96.6%', '25,749'], ['97.4%', '19,579'], ['94.1%', '2,574'], ['100%', '2,061']], lead: (i) => ['HNSW ef 16', 'HNSW ef 32', 'HNSW ef 64', 'HNSW M32 ef 64', 'IVF nprobe 256', 'exact'][i], rowTone: (i) => (i === 2 ? 'keep' : i < 2 || i === 4 ? 'drop' : '') }),
      col(codeBox(PY_BENCH, 'python', 'benchmark.py'), output(OUT_BENCH, { title: 'Output', tone: (i) => (i === 2 || i === 8 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Sizing',
    title: 'Sizing memory and choosing a vector store',
    kind: 'Step',
    body: [
      'Memory is easy to estimate: vectors × dimensions × bytes per number, plus index links, metadata and text. At 1,024 dimensions and float32, 10 million vectors are <strong>41.0 GB</strong>; HNSW M 16 adds about 1.2 GB of links. int8 vectors cut that to <strong>11.5 GB</strong>; PQ at 64 bytes to 0.7 GB, needing re-scoring. Metadata of 300 bytes a chunk adds 3.0 GB more.',
      'Then choose where the vectors live. A <strong>library</strong> (FAISS, hnswlib) is enough for a fixed dataset inside one service. <strong>pgvector</strong> fits when you already run Postgres and have up to a few million vectors: one database, joins, transactions. A <strong>vector database</strong> (Qdrant, Weaviate, Milvus, Pinecone) is for large or fast-changing data, heavy filtering, many tenants, sharding and replicas.',
      'Most also offer <strong>hybrid search</strong> (vectors plus keywords, 10 Hybrid Search) and quantization built in. The deciding questions are size, how often data changes, filter needs, who runs it, and cost; 13 covers individual products.',
    ],
    example: { title: 'Picking a store', steps: [
      'Estimate memory for your vectors.',
      'Fixed, small: a library in your app.',
      'Already on Postgres, millions: pgvector.',
      'Large, changing, filtered: a vector DB.',
    ] },
    note: { title: 'Interview tip', text: 'Do the sizing out loud: “10 million chunks at 1,024 dimensions is 41 GB in float32, about 12 GB in int8, so one machine with int8 and HNSW, two replicas for uptime.” Interviewers want the arithmetic and the reasoning.' },
    plain: [
      { term: 'pgvector', means: 'A Postgres extension that adds vector columns and indexes.', everyday: 'A new drawer in the cabinet you already have.', ai: 'HNSW and IVFFlat in SQL.' },
      { term: 'managed service', means: 'A database run for you by a provider.', everyday: 'Renting instead of owning.', ai: 'Pinecone, Qdrant Cloud.' },
    ],
    lines: part(10),
    facts: [
      { label: '10 M, float32', value: '41.0 GB' },
      { label: '10 M, HNSW int8', value: '11.5 GB', hot: true },
      { label: '10 M, PQ 64 B', value: '0.7 GB' },
      { label: 'Metadata 300 B', value: '+3.0 GB' },
    ],
    view: () => row(
      col(
        table({ title: '1,024-d vectors, memory', cols: ['1 M', '10 M', '100 M'],
          rows: [['4.1 GB', '41.0 GB', '409.6 GB'], ['4.2 GB', '42.2 GB', '422.4 GB'], ['1.2 GB', '11.5 GB', '115.2 GB'], ['0.1 GB', '0.7 GB', '7.2 GB']], lead: (i) => ['flat float32', 'HNSW float32', 'HNSW int8', 'IVF-PQ 64 B'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('A vector database finds the nearest stored vectors fast. Exact search is the yardstick; HNSW is the usual index, tuned with M and efSearch; IVF and PQ save memory with re-scoring. Pre-filter selective filters, rebuild after many deletes, shard for size, replicate for traffic, and choose every setting by measuring recall against speed.', 'hot'),
      ),
      col(codeBox(PY_SIZE, 'python', 'sizing.py'), output(OUT_SIZE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about vector databases',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 6 and 10 come up most: how HNSW works, what M and efSearch do, filtered search, and memory sizing. Be ready to explain recall@k and to do the memory maths for a given number of vectors and dimensions.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to running a RAG system: which store you would pick and why, how you would tune it on your own queries, how you handle tenant filters and deletes, and when you would shard or add replicas.' },
    view: () => row(col(...VDB_QA.slice(0, 5)), col(...VDB_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is recall; 2 is HNSW memory; 3 is post-filtering; 4 is shards and replicas; 5 is IVF settings.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Load 100,000 of your own chunk embeddings into FAISS (or pgvector or Qdrant). Make 200 test queries, get their exact top 10, then measure recall@10 and latency for HNSW at three efSearch values and for an IVF index. Add a metadata filter that matches about 2% of chunks and compare post-filtering with pre-filtering. Write down the setting you would ship and why.' },
    lines: part(11),
    view: () => row(
      col(...VDB_PRACTICE_CARDS),
      col(
        codeBox(VDB_PY_PRACTICE, 'python', 'practice.py'),
        output(VDB_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
