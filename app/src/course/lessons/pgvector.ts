// 13 · PostgreSQL + pgvector: vector search inside the database you already
// run. The extension and a vector column, upserts and transactions, the
// distance operators, plain SQL filters, joins and aggregates next to vector
// search, HNSW and IVFFlat indexes and their recall settings, the filtered
// search pitfall and its fixes, hybrid search with full text and RRF in one
// query, tenants with row-level security, and sizing and production.
//
// The code runs on a real PostgreSQL 16.15 server with pgvector 0.6.0 (the
// version in Ubuntu's package archive), through psycopg 3 and the pgvector
// Python package (Python 3.13). Features added in later pgvector versions
// (halfvec, sparsevec, bit indexes with binary quantization, the L1 operator
// and iterative index scans in 0.8) are explained, not run. embed() stands in
// for a real embedding model. Defaults and limits are from the pgvector README
// (December 2026). Every output below was printed by running the code.
// Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SETUP = String.raw`import re, hashlib
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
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
    return (v / (np.linalg.norm(v) or 1)).astype(np.float32)

# 1. pgvector adds a vector column type to Postgres: enable the extension, then make a normal table
DSN = 'host=/tmp/pg port=5544 dbname=shop user=postgres'   # Docker: postgresql://postgres:pw@localhost:5432/shop
conn = psycopg.connect(DSN, autocommit=True)
conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
register_vector(conn)                                      # numpy arrays <-> the vector type
conn.execute('DROP TABLE IF EXISTS products CASCADE')
conn.execute('''CREATE TABLE products (
    sku         text PRIMARY KEY,
    title       text NOT NULL,
    description text NOT NULL,
    category    text NOT NULL,
    price       integer NOT NULL,
    tags        text[] NOT NULL DEFAULT '{}',
    in_stock    boolean NOT NULL,
    embedding   vector(256) NOT NULL)''')
print('postgres', conn.execute('SHOW server_version').fetchone()[0].split()[0],
      '| pgvector', conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0])
for name, typ in conn.execute("""SELECT column_name, format_type(atttypid, atttypmod) FROM information_schema.columns c
        JOIN pg_attribute a ON a.attrelid = 'products'::regclass AND a.attname = c.column_name
        WHERE table_name = 'products' ORDER BY ordinal_position"""):
    print(f'  {name:12} {typ}')`;
const OUT_SETUP = String.raw`postgres 16.15 | pgvector 0.6.0
  sku          text
  title        text
  description  text
  category     text
  price        integer
  tags         text[]
  in_stock     boolean
  embedding    vector(256)`;
const PY_UPSERT = String.raw`# 2. Insert with SQL: an upsert is INSERT ... ON CONFLICT, and a transaction makes a batch all-or-nothing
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
UPSERT = '''INSERT INTO products VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (sku) DO UPDATE SET price = EXCLUDED.price, embedding = EXCLUDED.embedding'''
with conn.cursor() as cur:
    cur.executemany(UPSERT, [p + (embed(p[1] + '. ' + p[2]),) for p in ali])
print('rows:', conn.execute('SELECT count(*) FROM products').fetchone()[0])
p = ali[0]
conn.execute(UPSERT, (p[0], p[1], p[2], p[3], 2299, p[5], p[6], embed(p[1] + '. ' + p[2])))   # same sku: updated
print('ali-1 price now:', conn.execute("SELECT price FROM products WHERE sku = 'ali-1'").fetchone()[0])
try:
    with conn.transaction():                       # both rows or neither
        conn.execute(UPSERT, ('ali-9', 'Mouse pad', 'Large desk mat', 'accessories', 999, [], True, embed('mouse pad')))
        conn.execute(UPSERT, ('ali-10', 'Bad row', 'x', 'accessories', 1, [], True, np.zeros(128, np.float32)))
except Exception as e:
    print('rejected:', str(e).split('\n')[0])
print('rows after the failed batch:', conn.execute('SELECT count(*) FROM products').fetchone()[0])`;
const OUT_UPSERT = String.raw`rows: 8
ali-1 price now: 2299
rejected: expected 256 dimensions, not 128
rows after the failed batch: 8`;
const PY_DISTANCE = String.raw`# 3. Distance operators in ORDER BY: <=> cosine distance, <-> L2 distance, <#> negative inner product
q = embed('something quiet for typing at the office')
rows = conn.execute('''SELECT title, embedding <=> %s AS cos_dist, embedding <-> %s AS l2,
                              (embedding <#> %s) * -1 AS inner_product
                       FROM products ORDER BY embedding <=> %s LIMIT 3''', (q, q, q, q)).fetchall()
for t, c, l2, ip in rows:
    print(f'{t:31} cosine distance {c:.2f} (similarity {1 - c:.2f})  L2 {l2:.2f}  inner product {ip:.2f}')
best = conn.execute('''SELECT title FROM products WHERE embedding <=> %s < 0.5
                       ORDER BY embedding <=> %s''', (q, q)).fetchall()
print('cosine distance < 0.5:', [b[0] for b in best])`;
const OUT_DISTANCE = String.raw`Wireless mouse M200             cosine distance 0.41 (similarity 0.59)  L2 0.91  inner product 0.59
Slim keyboard K30               cosine distance 0.46 (similarity 0.54)  L2 0.96  inner product 0.54
Noise cancelling headphones H9  cosine distance 0.60 (similarity 0.40)  L2 1.09  inner product 0.40
cosine distance < 0.5: ['Wireless mouse M200', 'Slim keyboard K30']`;
const PY_SQL = String.raw`# 4. It is just SQL: WHERE filters, arrays, full joins and aggregates in the same query as the vector search
conn.execute('DROP TABLE IF EXISTS reviews')
conn.execute('CREATE TABLE reviews (sku text REFERENCES products, stars int)')
conn.execute("""INSERT INTO reviews VALUES ('ali-1', 5), ('ali-1', 4), ('ali-4', 5), ('ali-4', 5), ('ali-4', 4),
                ('ali-7', 3), ('ali-3', 2)""")
q = embed('quiet keyboard')
rows = conn.execute('''SELECT title, round((1 - (embedding <=> %s))::numeric, 2)::float FROM products
                       WHERE in_stock AND category = 'keyboards' ORDER BY embedding <=> %s LIMIT 3''', (q, q)).fetchall()
print('in stock keyboards:', rows)
print('tags has office:', [r[0] for r in conn.execute("SELECT sku FROM products WHERE 'office' = ANY(tags) ORDER BY sku")])
rows = conn.execute('''SELECT p.title, round(avg(r.stars), 1)::float AS stars, count(r.*) AS n
                       FROM products p JOIN reviews r USING (sku)
                       WHERE p.price < 5000
                       GROUP BY p.sku, p.title, p.embedding
                       ORDER BY p.embedding <=> %s LIMIT 2''', (embed('quiet office gear'),)).fetchall()
print('under 5,000, with reviews, nearest first:', rows)`;
const OUT_SQL = String.raw`in stock keyboards: [('Slim keyboard K30', 0.8)]
tags has office: ['ali-1', 'ali-4', 'ali-8']
under 5,000, with reviews, nearest first: [('Wireless mouse M200', 4.5, 2), ('Slim keyboard K30', 4.7, 3)]`;
const PY_HNSW = String.raw`# 5. An HNSW index makes ORDER BY ... LIMIT approximate and fast; hnsw.ef_search trades recall for speed
rng = np.random.default_rng(0)
centers = rng.normal(size=(300, 64)); lab = rng.integers(0, 300, 20000)
X = (centers[lab] + 2.0 * rng.normal(size=(20000, 64))).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = (centers[rng.integers(0, 300, 50)] + 2.0 * rng.normal(size=(50, 64))).astype(np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
true = np.argsort(-(Q @ X.T), axis=1)[:, :10]
conn.execute('DROP TABLE IF EXISTS bench')
conn.execute('CREATE TABLE bench (id int PRIMARY KEY, grp int, embedding vector(64))')
with conn.cursor() as cur, cur.copy('COPY bench (id, grp, embedding) FROM STDIN WITH (FORMAT BINARY)') as cp:
    cp.set_types(['int4', 'int4', 'vector'])
    for i, v in enumerate(X): cp.write_row((i, i % 100, v))           # COPY: the fast way to bulk load
def recall(sql='SELECT id FROM bench ORDER BY embedding <=> %s LIMIT 10'):
    return np.mean([len({r[0] for r in conn.execute(sql, (q,))} & set(t)) / 10 for q, t in zip(Q, true)])
print(f'no index (exact scan)     : recall@10 {recall():.2f}')
conn.execute('CREATE INDEX bench_hnsw ON bench USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)')
def plan(sql): return [r[0].strip(' ->').split('  (')[0] for r in conn.execute('EXPLAIN ' + sql, (Q[0],))][1]
print('plan, cosine query:', plan('SELECT id FROM bench ORDER BY embedding <=> %s LIMIT 10'))
for ef in [10, 20, 40, 100]:
    conn.execute(f'SET hnsw.ef_search = {ef}')                       # 40 is the default
    print(f'HNSW, hnsw.ef_search {ef:3}: recall@10 {recall():.2f}')
print('plan, L2 query      :', plan('SELECT id FROM bench ORDER BY embedding <-> %s LIMIT 10'), '(operator must match the index)')`;
const OUT_HNSW = String.raw`no index (exact scan)     : recall@10 1.00
plan, cosine query: Index Scan using bench_hnsw on bench
HNSW, hnsw.ef_search  10: recall@10 0.41
HNSW, hnsw.ef_search  20: recall@10 0.58
HNSW, hnsw.ef_search  40: recall@10 0.71
HNSW, hnsw.ef_search 100: recall@10 0.91
plan, L2 query      : Sort (operator must match the index)`;
const PY_IVF = String.raw`# 6. IVFFlat: split rows into lists (clusters) once, then search only the nearest few; probes sets how many
conn.execute('DROP INDEX bench_hnsw')
import time
t = time.time()
conn.execute('CREATE INDEX bench_ivf ON bench USING ivfflat (embedding vector_cosine_ops) WITH (lists = 20)')
print(f'IVFFlat build, 20 lists (rows / 1000): {time.time() - t:.1f}s, built after the data was loaded')
for probes in [1, 2, 5, 20]:
    conn.execute(f'SET ivfflat.probes = {probes}')                   # 1 is the default
    print(f'ivfflat.probes {probes:2}: recall@10 {recall():.2f}  (searches {probes / 20:.0%} of the lists)')
conn.execute('RESET ivfflat.probes')
conn.execute('DROP INDEX bench_ivf')`;
const OUT_IVF = String.raw`IVFFlat build, 20 lists (rows / 1000): 0.2s, built after the data was loaded
ivfflat.probes  1: recall@10 0.20  (searches 5% of the lists)
ivfflat.probes  2: recall@10 0.34  (searches 10% of the lists)
ivfflat.probes  5: recall@10 0.60  (searches 25% of the lists)
ivfflat.probes 20: recall@10 1.00  (searches 100% of the lists)`;
const PY_FILTER = String.raw`# 7. Filters and HNSW: the index finds ef_search candidates first, the WHERE runs after, so rows can go missing
conn.execute('CREATE INDEX bench_hnsw ON bench USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)')
conn.execute('RESET hnsw.ef_search')
SQL = 'SELECT id FROM bench WHERE grp = 7 ORDER BY embedding <=> %s LIMIT 10'   # grp 7 is 1% of the rows
def got(): return len(conn.execute(SQL, (Q[0],)).fetchall())
print('WHERE grp = 7, LIMIT 10, ef_search 40 : rows back', got())
conn.execute('SET hnsw.ef_search = 1000')
print('same query,        ef_search 1000     : rows back', got(), '(slower)')
conn.execute('RESET hnsw.ef_search')
conn.execute('CREATE INDEX bench_grp ON bench (grp)')                # a plain B-tree on the filter column
conn.execute('ANALYZE bench')
print('with a B-tree on grp                  : rows back', got(), '| plan:', plan(SQL))
conn.execute('DROP INDEX bench_grp')
conn.execute('CREATE INDEX bench_g7 ON bench USING hnsw (embedding vector_cosine_ops) WHERE grp = 7')
print('partial HNSW index for grp 7          : rows back', got(), '| plan:', plan(SQL))
conn.execute('DROP INDEX bench_g7')`;
const OUT_FILTER = String.raw`WHERE grp = 7, LIMIT 10, ef_search 40 : rows back 1
same query,        ef_search 1000     : rows back 9 (slower)
with a B-tree on grp                  : rows back 1 | plan: Index Scan using bench_hnsw on bench
partial HNSW index for grp 7          : rows back 10 | plan: Index Scan using bench_g7 on bench`;
const PY_HYBRID = String.raw`# 8. Hybrid search in one SQL query: Postgres full text (tsvector) for exact words, vectors for meaning, fused with RRF
conn.execute('''ALTER TABLE products ADD COLUMN IF NOT EXISTS tsv tsvector
                GENERATED ALWAYS AS (to_tsvector('simple', title || ' ' || description)) STORED''')
conn.execute('CREATE INDEX IF NOT EXISTS products_tsv ON products USING gin (tsv)')
print('tsvector of ali-3:', conn.execute("SELECT tsv FROM products WHERE sku = 'ali-3'").fetchone()[0][:42], '...')
HYBRID = '''
WITH vec AS (SELECT sku, row_number() OVER (ORDER BY embedding <=> %(q)s) AS r
             FROM products ORDER BY embedding <=> %(q)s LIMIT 20),
     txt AS (SELECT sku, row_number() OVER (ORDER BY ts_rank_cd(tsv, query) DESC) AS r
             FROM products, plainto_tsquery('simple', %(text)s) query WHERE tsv @@ query LIMIT 20)
SELECT p.title, round((coalesce(1.0 / (60 + vec.r), 0) + coalesce(1.0 / (60 + txt.r), 0))::numeric, 4)::float AS rrf
FROM vec FULL OUTER JOIN txt USING (sku) JOIN products p USING (sku)
ORDER BY rrf DESC LIMIT 3'''
for text in ['silent keyboard', 'KB-1024']:
    rows = conn.execute(HYBRID, {'q': embed(text), 'text': text}).fetchall()
    print(f'{text!r:17} ->', rows)
for text in ['silent keyboard', 'KB-1024']:
    print(f'text match only, {text!r:17}:', [r[0] for r in conn.execute(
        "SELECT title FROM products WHERE tsv @@ plainto_tsquery('simple', %s)", (text,))])`;
const OUT_HYBRID = String.raw`tsvector of ali-3: '-1024':4,10 'blue':12 'clicky':6 'kb':3,9 ...
'silent keyboard' -> [('Slim keyboard K30', 0.0328), ('Mechanical keyboard KB-1024', 0.0161), ('Wireless mouse M200', 0.0159)]
'KB-1024'         -> [('Mechanical keyboard KB-1024', 0.0328), ('Noise cancelling headphones H9', 0.0161), ('Slim keyboard K30', 0.0159)]
text match only, 'silent keyboard': ['Slim keyboard K30']
text match only, 'KB-1024'        : ['Mechanical keyboard KB-1024']`;
const PY_TENANTS = String.raw`# 9. Many sellers in one table: a seller column plus row-level security, so a missing WHERE cannot leak rows
conn.execute("ALTER TABLE products ADD COLUMN IF NOT EXISTS seller text NOT NULL DEFAULT 'ali'")
conn.execute("""INSERT INTO products (sku, title, description, category, price, tags, in_stock, embedding, seller)
                VALUES ('sara-1', 'Quiet keyboard Q1', 'Silent keyboard for office typing', 'keyboards', 3999,
                        '{office}', true, %s, 'sara') ON CONFLICT DO NOTHING""", (embed('Quiet keyboard Q1. Silent keyboard for office typing'),))
conn.execute('CREATE INDEX IF NOT EXISTS products_seller ON products (seller)')
conn.execute('ALTER TABLE products ENABLE ROW LEVEL SECURITY')
conn.execute('DROP POLICY IF EXISTS seller_only ON products')
conn.execute("CREATE POLICY seller_only ON products USING (seller = current_setting('app.seller', true))")
conn.execute('DROP ROLE IF EXISTS shop_app')
conn.execute('CREATE ROLE shop_app')                                 # the app connects as this, not as a superuser
conn.execute('GRANT SELECT ON products TO shop_app')
q = embed('quiet keyboard')
SQL = 'SELECT seller, title FROM products ORDER BY embedding <=> %s LIMIT 2'   # note: no WHERE seller = ...
print('superuser (RLS bypassed):', conn.execute(SQL, (q,)).fetchall())
conn.execute('SET ROLE shop_app')
for seller in ['ali', 'sara']:
    conn.execute(f"SET app.seller = '{seller}'")                     # set once per request, from the login
    print(f'app.seller = {seller:4}       :', conn.execute(SQL, (q,)).fetchall())
conn.execute('RESET app.seller')
print('app.seller not set      :', conn.execute(SQL, (q,)).fetchall(), '(no rows, not all rows)')
conn.execute('RESET ROLE')`;
const OUT_TENANTS = String.raw`superuser (RLS bypassed): [('sara', 'Quiet keyboard Q1'), ('ali', 'Slim keyboard K30')]
app.seller = ali        : [('ali', 'Slim keyboard K30'), ('ali', 'Mechanical keyboard KB-1024')]
app.seller = sara       : [('sara', 'Quiet keyboard Q1')]
app.seller not set      : [] (no rows, not all rows)`;
const PY_PROD = String.raw`# 10. Production: know the sizes, tune memory for builds, and run it like any other Postgres database
mb = lambda b: f'{b / 1e6:.1f} MB'
print('one vector(256) value  :', conn.execute('SELECT pg_column_size(embedding) FROM products LIMIT 1').fetchone()[0], 'bytes (4 x 256 + 8)')
print('bench table, 20k x 64  :', mb(conn.execute("SELECT pg_table_size('bench')").fetchone()[0]))
print('its HNSW index         :', mb(conn.execute("SELECT pg_relation_size('bench_hnsw')").fetchone()[0]))
print('maintenance_work_mem   :', conn.execute('SHOW maintenance_work_mem').fetchone()[0], '(raise it before big index builds)')
n, d = 1_000_000, 1536
for typ, per in [('vector', 4 * d + 8), ('halfvec', 2 * d + 8), ('bit', d // 8 + 8)]:
    print(f'1M x {d} as {typ:7}: {n * per / 1e9:5.2f} GB of raw vectors')
conn.execute('DROP TABLE IF EXISTS reviews, bench, products CASCADE')
conn.execute('DROP ROLE IF EXISTS shop_app')
conn.close()
print('tables dropped, connection closed')`;
const OUT_PROD = String.raw`one vector(256) value  : 1032 bytes (4 x 256 + 8)
bench table, 20k x 64  : 6.4 MB
its HNSW index         : 11.4 MB
maintenance_work_mem   : 64MB (raise it before big index builds)
1M x 1536 as vector :  6.15 GB of raw vectors
1M x 1536 as halfvec:  3.08 GB of raw vectors
1M x 1536 as bit    :  0.20 GB of raw vectors
tables dropped, connection closed`;
const PGV_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Storage: 2,000,000 rows of 1536 numbers as vector (4 bytes each + 8), halfvec (2 + 8) and bit (1/8 + 8)
n, d = 2_000_000, 1536
for typ, per in (('vector', 4 * d + 8), ('halfvec', 2 * d + 8), ('bit', d // 8 + 8)):
    print(f'P1 {typ:7}: {per:5} bytes per value, {n * per / 1e9:5.2f} GB')

# P2. IVFFlat lists and probes: rows / 1000 up to 1M rows, sqrt(rows) above; start probes at sqrt(lists)
for rows in (500_000, 4_000_000):
    lists = rows // 1000 if rows <= 1_000_000 else round(math.sqrt(rows))
    print(f'P2 {rows:9,} rows: lists {lists}, probes about {round(math.sqrt(lists))}')

# P3. The operator <#> returns the negative inner product. A row has <#> = -0.83. What is its inner product,
# and for unit vectors what are the cosine similarity and cosine distance?
neg = -0.83
print(f'P3 inner product {-neg:.2f}, cosine similarity {-neg:.2f}, cosine distance {1 + neg:.2f}')

# P4. Filtered HNSW: ef_search 40 candidates, the filter keeps 5% of rows. Expected rows left, and the
# ef_search needed to expect 10
print(f'P4 about {40 * 0.05:.0f} rows left; ef_search about {math.ceil(10 / 0.05)} to expect 10')

# P5. RRF in SQL with k = 60 (ranks start at 1). A is vector rank 1 and text rank 4; B is rank 2 in both.
a = 1 / (60 + 1) + 1 / (60 + 4); b = 2 / (60 + 2)
print(f'P5 A {a:.4f}, B {b:.4f} -> {"A" if a > b else "B"} first')`;
const PGV_OUT_PRACTICE = String.raw`P1 vector :  6152 bytes per value, 12.30 GB
P1 halfvec:  3080 bytes per value,  6.16 GB
P1 bit    :   200 bytes per value,  0.40 GB
P2   500,000 rows: lists 500, probes about 22
P2 4,000,000 rows: lists 2000, probes about 45
P3 inner product 0.83, cosine similarity 0.83, cosine distance 0.17
P4 about 2 rows left; ef_search about 200 to expect 10
P5 A 0.0320, B 0.0323 -> B first`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the extension and a vector column', PY_SETUP],
  ['upserts and transactions', PY_UPSERT],
  ['distance operators', PY_DISTANCE],
  ['filters, joins and aggregates', PY_SQL],
  ['the HNSW index', PY_HNSW],
  ['the IVFFlat index', PY_IVF],
  ['filters with an HNSW index', PY_FILTER],
  ['hybrid search with full text and RRF', PY_HYBRID],
  ['row-level security for tenants', PY_TENANTS],
  ['sizes and production', PY_PROD],
  ['practice: solutions', PGV_PY_PRACTICE],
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

const PGV_QA = [
  card('1. What is pgvector, and why put vectors in Postgres?', 'pgvector is a Postgres extension that adds a vector column type, distance operators and two approximate indexes, HNSW and IVFFlat (step 1). You keep embeddings next to the rows they describe, so one database gives you transactions, joins, backups and access control for both. It suits apps that already run Postgres and have up to tens of millions of vectors; a dedicated vector database can scale further and has more search features built in.'),
  card('2. How do you store and update vectors?', 'Declare a column like embedding vector(256); the size is checked on every insert, so a 128-number vector was rejected (step 2). Upserts are plain SQL: INSERT ... ON CONFLICT (sku) DO UPDATE. A transaction makes a batch all-or-nothing, so the failed batch left 8 rows. For bulk loads use COPY in binary format (step 5), and from Python register_vector so numpy arrays map to the type.'),
  card('3. What do the distance operators mean?', '&lt;-&gt; is L2 distance, &lt;=&gt; is cosine distance and &lt;#&gt; is the negative inner product, so multiply it by -1 (step 3). Newer versions add &lt;+&gt; for L1, and &lt;~&gt; Hamming and &lt;%&gt; Jaccard for bit vectors. Cosine similarity is 1 minus cosine distance. For unit-length vectors, inner product equals cosine similarity and is the cheapest to compute.'),
  card('4. Why is vector search in SQL useful?', 'Because the rest of SQL still works in the same query: WHERE on price and stock, array checks like office = ANY(tags), joins to a reviews table, GROUP BY and averages, all ordered by distance (step 4). In a separate vector database you would sync that data or filter in two places.'),
  card('5. How does an HNSW index work in pgvector, and how do you tune it?', 'It builds a layered graph, and a query with ORDER BY distance LIMIT k walks it. Build settings are m (default 16) and ef_construction (default 64); at query time hnsw.ef_search (default 40) sets how many candidates it keeps. On our harder data recall went from 0.41 at ef_search 10 to 0.91 at 100 (step 5). The index must use the same operator as the query: an L2 query on a cosine index fell back to a full sort.'),
  card('6. What is IVFFlat, and when would you pick it?', 'IVFFlat splits vectors into lists by k-means and searches only the nearest ivfflat.probes lists (default 1). Use lists of rows / 1000 up to 1 million rows and sqrt(rows) above, start probes at sqrt(lists), and build it after the data is loaded, because the lists come from the data (step 6). It builds faster and uses less memory than HNSW but usually needs more probes for the same recall; HNSW is the usual default.'),
  card('7. What goes wrong when you filter with an HNSW index?', 'The index returns ef_search candidates first and the WHERE runs after, so a filter that keeps 1 percent of rows returned 1 row for LIMIT 10 (step 7). Raising ef_search to 1000 gave 9. A plain B-tree on the filter column did not help, because the planner still chose the HNSW index. A partial index (WHERE grp = 7) returned all 10. Other fixes are partitioning, or iterative index scans in pgvector 0.8 and later, which keep scanning until enough rows pass.'),
  card('8. How do you build hybrid search in Postgres?', 'Add a tsvector column (a generated column works) with a GIN index for full-text search, run the vector query and the text query as two CTEs, and fuse them with reciprocal rank fusion: 1 / (60 + rank) from each list, joined with a FULL OUTER JOIN (step 8). An item found by both lists, like KB-1024 for the query KB-1024, scored 0.0328 and came first.'),
  card('9. How do you keep tenants apart?', 'Put a seller or tenant column on the table, index it, and turn on row-level security with a policy like seller = current_setting(app.seller) (step 9). The app connects as a normal role and sets app.seller per request; then even a query with no WHERE only sees that seller, and an unset value returned no rows instead of all rows. Superusers and table owners bypass RLS unless you force it, so never let the app connect as one.'),
  card('10. How do you run pgvector in production?', 'Size it: a vector(d) value takes 4 x d + 8 bytes, so 1 million 1536-number vectors are 6.15 GB, 3.08 GB as halfvec and 0.20 GB as bit (step 10). Indexes can index vector up to 2,000 dimensions, halfvec up to 4,000 and bit up to 64,000. Raise maintenance_work_mem before big index builds, build after bulk loads, VACUUM and ANALYZE, use read replicas for heavy search, and run it in Docker (pgvector/pgvector) or a managed Postgres that offers the extension. Check the version: halfvec, binary quantization and iterative scans need 0.7 or 0.8.'),
];

const PGV_PRACTICE_CARDS = [
  card('P1. Storage', 'Estimate storage for 2,000,000 rows of 1536 numbers as vector, halfvec and bit.'),
  card('P2. IVFFlat settings', 'Pick lists and a starting ivfflat.probes for a table of 500,000 rows and one of 4,000,000 rows.'),
  card('P3. Negative inner product', 'A row returns embedding &lt;#&gt; q = -0.83 for unit vectors. What are the inner product, cosine similarity and cosine distance?'),
  card('P4. Filtered HNSW', 'hnsw.ef_search is 40 and the WHERE keeps 5 percent of rows. About how many rows come back for LIMIT 10, and what ef_search would you need to expect 10?'),
  card('P5. RRF in SQL', 'With k = 60 and ranks starting at 1, A is vector rank 1 and text rank 4; B is rank 2 in both lists. Which comes first?'),
  card('Say it out loud', 'In one minute: “Our app runs on Postgres. Should we add pgvector or a separate vector database for product search across 2,000 sellers?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '13-postgresql-pgvector',
  code,
  factsTitle: 'PostgreSQL + pgvector',
  factsFoot: 'pgvector is a Postgres extension that adds a vector column, distance operators and HNSW and IVFFlat indexes. Store embeddings next to your rows, upsert and batch with transactions, search with ORDER BY distance LIMIT k, mix in WHERE, joins and aggregates, tune ef_search or probes for recall, watch out for filters that leave too few rows, add full-text search and fuse with RRF in SQL, keep tenants apart with row-level security, and size and run it like any Postgres database.',
  steps: [
  {
    label: 'Setup',
    title: 'pgvector adds a vector column type to Postgres: enable the extension, then make a normal table',
    kind: 'Concept',
    body: [
      '<strong>pgvector</strong> is an open-source <strong>Postgres extension</strong>. CREATE EXTENSION vector adds a <strong>vector(n)</strong> column type, <strong>distance operators</strong> and two approximate indexes, <strong>HNSW</strong> and <strong>IVFFlat</strong>. There is no new server to run: your vectors live in the same database as your orders and users.',
      'Our products table is ordinary SQL: sku, title, price, a text[] of tags, in_stock, and <strong>embedding vector(256)</strong>. The number in brackets is the vector size, and it must match your embedding model.',
      'From Python we use <strong>psycopg 3</strong> and the pgvector package. <strong>register_vector(conn)</strong> lets you pass numpy arrays straight into queries. Here it ran on <strong>Postgres 16.15 with pgvector 0.6.0</strong>; the newest pgvector is 0.8, and later steps say what it adds.',
    ],
    example: { title: 'Starting up', steps: [
      'Docker: pgvector/pgvector image, or a managed Postgres',
      'CREATE EXTENSION vector',
      'A column embedding vector(256)',
      'pip install psycopg pgvector',
    ] },
    note: { title: 'In practice', text: 'Managed Postgres services (RDS, Cloud SQL, Azure, Supabase, Neon) usually offer pgvector; check which version, because halfvec and iterative scans need 0.7 and 0.8. Create the extension once per database, in a migration.' },
    plain: [
      { term: 'extension', means: 'An add-on installed into Postgres.', everyday: 'An app added to your phone.', ai: 'CREATE EXTENSION vector.' },
      { term: 'vector(n)', means: 'A column of n float numbers.', everyday: 'A row of n measurements.', ai: 'embedding vector(256).' },
      { term: 'register_vector', means: 'Maps numpy arrays to the type.', everyday: 'An adapter plug.', ai: 'from pgvector.psycopg.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Postgres', value: '16.15' },
      { label: 'pgvector', value: '0.6.0 (latest 0.8)', hot: true },
      { label: 'Column', value: 'vector(256)' },
      { label: 'Client', value: 'psycopg 3' },
    ],
    view: () => row(
      table({ title: 'the products table', cols: ['type'],
        rows: [['text, primary key'], ['integer'], ['text[]'], ['boolean'], ['vector(256)']],
        lead: (i) => ['sku', 'price', 'tags', 'in_stock', 'embedding'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_SETUP, 'python', 'setup.py'), output(OUT_SETUP, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Upsert',
    title: 'Insert with SQL: an upsert is INSERT ... ON CONFLICT, and a transaction makes a batch all-or-nothing',
    kind: 'Step',
    body: [
      'Rows go in with normal <strong>INSERT</strong>. To insert or update in one statement, add <strong>ON CONFLICT (sku) DO UPDATE</strong>: the second write to ali-1 changed its price to <strong>2299</strong> instead of failing. executemany sends a whole batch.',
      'The size is checked on every write. A 128-number vector in a vector(256) column was rejected with <strong>expected 256 dimensions, not 128</strong>.',
      'Because that bad row was inside a <strong>transaction</strong> with a good one, <strong>both were rolled back</strong> and the table still had 8 rows. A dedicated vector database rarely gives you this, and it is a strong reason to keep vectors in Postgres.',
    ],
    example: { title: 'A safe sync', steps: [
      'Embed the changed products',
      'BEGIN',
      'INSERT ... ON CONFLICT DO UPDATE for each',
      'COMMIT, or everything rolls back',
    ] },
    note: { title: 'In practice', text: 'Re-embed a row in the same transaction that changes its text, so the vector never describes old text. For big loads use COPY (step 5) and build indexes afterwards.' },
    plain: [
      { term: 'upsert', means: 'Insert, or update if the key exists.', everyday: 'Add a contact or fix the old one.', ai: 'ON CONFLICT DO UPDATE.' },
      { term: 'transaction', means: 'Statements that succeed or fail together.', everyday: 'A bank transfer: both sides or neither.', ai: 'with conn.transaction().' },
      { term: 'EXCLUDED', means: 'The row you tried to insert.', everyday: 'The new form you handed in.', ai: 'SET price = EXCLUDED.price.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Rows', value: '8' },
      { label: 'ali-1 price', value: '2299 after upsert' },
      { label: 'Wrong size', value: 'rejected', hot: true },
      { label: 'Failed batch', value: 'rolled back' },
    ],
    view: () => row(
      table({ title: 'what happened', cols: ['result'],
        rows: [['inserted'], ['updated, 2299'], ['error: 128 not 256'], ['whole batch undone, still 8 rows']],
        lead: (i) => ['8 products', 'ali-1 again', 'bad vector', 'the transaction'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_UPSERT, 'python', 'upsert.py'), output(OUT_UPSERT, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Distance',
    title: 'Search is ORDER BY a distance operator: <=> cosine, <-> L2, <#> negative inner product',
    kind: 'Step',
    body: [
      'A vector search is <strong>ORDER BY embedding &lt;=&gt; query LIMIT k</strong>. Smaller is closer. <strong>&lt;=&gt;</strong> is <strong>cosine distance</strong>, so similarity is 1 minus it: M200 had distance <strong>0.41</strong>, similarity 0.59.',
      '<strong>&lt;-&gt;</strong> is <strong>L2</strong> (straight-line) distance, 0.91 for M200. <strong>&lt;#&gt;</strong> returns the <strong>negative inner product</strong>, because Postgres sorts ascending; multiply by -1 to get 0.59. For unit-length vectors, inner product equals cosine similarity.',
      'Newer pgvector adds <strong>&lt;+&gt;</strong> for L1 distance, and <strong>&lt;~&gt;</strong> (Hamming) and <strong>&lt;%&gt;</strong> (Jaccard) for bit vectors. You can also filter on distance: WHERE embedding &lt;=&gt; q &lt; 0.5 kept M200 and K30.',
    ],
    example: { title: 'Reading the numbers', steps: [
      'cosine distance 0.41',
      'similarity = 1 - 0.41 = 0.59',
      '&lt;#&gt; gave -0.59, times -1 = 0.59',
      'same ranking for unit vectors',
    ] },
    note: { title: 'In practice', text: 'Pick one operator to match your model (cosine is the safe default) and use it everywhere, because an index only serves the operator it was built for (step 5). If your vectors are normalized, inner product is the fastest.' },
    plain: [
      { term: '<=>', means: 'Cosine distance, 0 is identical.', everyday: 'How differently two arrows point.', ai: 'vector_cosine_ops.' },
      { term: '<->', means: 'L2, straight-line distance.', everyday: 'Distance with a ruler.', ai: 'vector_l2_ops.' },
      { term: '<#>', means: 'Negative inner product.', everyday: 'A score flipped so smaller sorts first.', ai: 'vector_ip_ops.' },
    ],
    lines: part(3),
    facts: [
      { label: 'M200 cosine distance', value: '0.41' },
      { label: 'Similarity', value: '0.59', hot: true },
      { label: 'L2', value: '0.91' },
      { label: 'distance < 0.5', value: 'M200, K30' },
    ],
    view: () => row(
      table({ title: 'query: something quiet for typing at the office', cols: ['cosine dist', 'L2', 'inner product'],
        rows: [['0.41', '0.91', '0.59'], ['0.46', '0.96', '0.54'], ['0.60', '1.09', '0.40']],
        lead: (i) => ['Wireless mouse M200', 'Slim keyboard K30', 'Headphones H9'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_DISTANCE, 'python', 'distance.py'), output(OUT_DISTANCE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'SQL',
    title: 'It is just SQL: WHERE filters, arrays, joins and aggregates in the same query as the vector search',
    kind: 'Step',
    body: [
      'The big win of pgvector is that the rest of SQL still works. <strong>WHERE in_stock AND category = keyboards</strong> before ORDER BY distance returned only K30, because KB-1024 is out of stock.',
      'Array columns work too: <strong>office = ANY(tags)</strong> found ali-1, ali-4 and ali-8. You can use any Postgres type as metadata: dates, JSONB, numbers, enums.',
      'A <strong>JOIN</strong> to a reviews table with <strong>GROUP BY</strong> gave “products under 5,000 with reviews, nearest first”: M200 with <strong>4.5 stars</strong> from 2 reviews and K30 with 4.7 from 3. In a separate vector database you would need to copy the reviews in or join in your app.',
    ],
    example: { title: 'One query does it all', steps: [
      'Filter: price, stock, category',
      'Join: reviews, sellers, inventory',
      'Aggregate: average stars',
      'Order by distance, LIMIT k',
    ] },
    note: { title: 'In practice', text: 'Keep the vector query simple when you have an index: a join or GROUP BY can stop Postgres from using it. A common pattern is a CTE that finds the nearest 50 with the index, then a join and filter on just those rows.' },
    plain: [
      { term: 'ANY(array)', means: 'True if the array holds the value.', everyday: 'Is office on this item’s label list?', ai: '\'office\' = ANY(tags).' },
      { term: 'JOIN', means: 'Combine rows from two tables.', everyday: 'Match products to their reviews.', ai: 'JOIN reviews USING (sku).' },
      { term: 'GROUP BY', means: 'Summarise rows per group.', everyday: 'Average stars per product.', ai: 'avg(r.stars).' },
    ],
    lines: part(4),
    facts: [
      { label: 'In-stock keyboards', value: 'K30 only' },
      { label: 'Tag office', value: 'ali-1, 4, 8' },
      { label: 'M200', value: '4.5 stars, 2 reviews', hot: true },
      { label: 'K30', value: '4.7 stars, 3 reviews' },
    ],
    view: () => row(
      table({ title: 'SQL around the vector search', cols: ['result'],
        rows: [['Slim keyboard K30, 0.8'], ['ali-1, ali-4, ali-8'], ['M200 4.5 (2), K30 4.7 (3)']],
        lead: (i) => ['WHERE in_stock AND category', 'office = ANY(tags)', 'JOIN + GROUP BY'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SQL, 'python', 'sql.py'), output(OUT_SQL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'HNSW',
    title: 'An HNSW index makes ORDER BY ... LIMIT approximate and fast; hnsw.ef_search trades recall for speed',
    kind: 'Step',
    body: [
      'Without an index Postgres compares the query to every row: <strong>exact</strong>, recall 1.00, but slow on millions of rows. We loaded 20,000 vectors of 64 numbers with <strong>COPY in binary format</strong>, the fastest bulk load.',
      '<strong>CREATE INDEX ... USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)</strong> builds a layered graph; those are the defaults. EXPLAIN then showed <strong>Index Scan using bench_hnsw</strong>. At query time <strong>hnsw.ef_search</strong> (default <strong>40</strong>) sets how many candidates the search keeps.',
      'On this hard, noisy data recall@10 was <strong>0.41 at ef_search 10, 0.71 at 40 and 0.91 at 100</strong>: more candidates, better recall, slower queries. An L2 query (&lt;-&gt;) on this cosine index could not use it, and the plan fell back to a full <strong>Sort</strong>.',
    ],
    example: { title: 'Tuning HNSW', steps: [
      'Build: m 16, ef_construction 64',
      'Measure recall against an exact scan',
      'Raise hnsw.ef_search until recall is enough',
      'Match the operator to the index',
    ] },
    note: { title: 'In practice', text: 'Set ef_search per transaction with SET LOCAL hnsw.ef_search, so one heavy query does not slow the rest. ef_search must be at least your LIMIT. Real embeddings are usually easier than this noisy data, so measure on your own.' },
    plain: [
      { term: 'HNSW', means: 'A graph index for nearest neighbours.', everyday: 'Asking friends of friends for directions.', ai: 'USING hnsw.' },
      { term: 'ef_search', means: 'Candidates kept during a search.', everyday: 'How many shops you check before buying.', ai: 'SET hnsw.ef_search = 100.' },
      { term: 'operator class', means: 'Which distance the index serves.', everyday: 'A ruler that only measures in cm.', ai: 'vector_cosine_ops.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Exact scan', value: 'recall 1.00' },
      { label: 'ef_search 40 (default)', value: 'recall 0.71' },
      { label: 'ef_search 100', value: 'recall 0.91', hot: true },
      { label: 'L2 on cosine index', value: 'not used' },
    ],
    view: () => row(
      table({ title: '20,000 × 64, recall@10', cols: ['recall'],
        rows: [['1.00'], ['0.41'], ['0.58'], ['0.71'], ['0.91']],
        lead: (i) => ['exact scan', 'ef_search 10', 'ef_search 20', 'ef_search 40', 'ef_search 100'][i], rowTone: (i) => (i === 4 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_HNSW, 'python', 'hnsw.py'), output(OUT_HNSW, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 2 || i === 6 ? 'drop' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'IVFFlat',
    title: 'IVFFlat splits rows into lists and searches only the nearest few; ivfflat.probes sets how many',
    kind: 'Step',
    body: [
      '<strong>IVFFlat</strong> runs k-means once to split the vectors into <strong>lists</strong> (clusters). A query looks only at the nearest <strong>ivfflat.probes</strong> lists, default <strong>1</strong>.',
      'The README rule: <strong>lists = rows / 1000</strong> up to 1 million rows, <strong>sqrt(rows)</strong> above, and start probes at <strong>sqrt(lists)</strong>. With 20 lists, recall@10 was <strong>0.20 at probes 1, 0.60 at 5, and 1.00 at 20</strong>, which searches every list and is exact again.',
      'Build it <strong>after the data is loaded</strong>, because the lists come from the data: an IVFFlat built on an empty table has bad lists. It built in 0.2 seconds here; IVFFlat builds faster and uses less memory than HNSW, but needs more probes for the same recall.',
    ],
    example: { title: 'Sizing IVFFlat', steps: [
      'Load the data first',
      'lists = rows / 1000 (or sqrt above 1M)',
      'probes = sqrt(lists) to start',
      'Raise probes until recall is enough',
    ] },
    note: { title: 'In practice', text: 'HNSW is the usual default: better speed for the same recall and no rebuild as data grows. Pick IVFFlat when build time or memory matters most, and rebuild it when the data changes a lot.' },
    plain: [
      { term: 'lists', means: 'Clusters the vectors are split into.', everyday: 'Aisles in a shop.', ai: 'WITH (lists = 20).' },
      { term: 'probes', means: 'How many lists a query checks.', everyday: 'How many aisles you walk.', ai: 'SET ivfflat.probes = 5.' },
      { term: 'k-means', means: 'Groups points around centres.', everyday: 'Sorting socks into piles.', ai: 'Run at index build.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Lists', value: '20 (rows / 1000)' },
      { label: 'probes 1 (default)', value: 'recall 0.20' },
      { label: 'probes 5', value: 'recall 0.60', hot: true },
      { label: 'probes 20', value: 'recall 1.00' },
    ],
    view: () => row(
      table({ title: '20 lists, recall@10', cols: ['lists searched', 'recall'],
        rows: [['5%', '0.20'], ['10%', '0.34'], ['25%', '0.60'], ['100%', '1.00']],
        lead: (i) => ['probes 1', 'probes 2', 'probes 5', 'probes 20'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_IVF, 'python', 'ivfflat.py'), output(OUT_IVF, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Filters',
    title: 'Filters and HNSW: the index finds ef_search candidates first and the WHERE runs after, so rows go missing',
    kind: 'Step',
    body: [
      'This is the classic pgvector pitfall. HNSW returns about <strong>ef_search</strong> nearest rows, then Postgres applies the <strong>WHERE</strong>. With a filter that keeps 1 percent of rows (grp = 7), a LIMIT 10 query returned <strong>just 1 row</strong>.',
      'Raising <strong>ef_search to 1000</strong> gave 9 rows, but every query got slower. Adding a plain <strong>B-tree on grp did not help</strong>: the planner still chose the HNSW index, and we still got 1 row.',
      'A <strong>partial index</strong>, CREATE INDEX ... WHERE grp = 7, returned all <strong>10 rows</strong>. Other fixes: <strong>partition</strong> the table by the filter column, or upgrade to pgvector <strong>0.8</strong> and turn on <strong>hnsw.iterative_scan</strong>, which keeps scanning the index until enough rows pass the filter.',
    ],
    example: { title: 'Choosing a fix', steps: [
      'Few fixed values: partial indexes',
      'Many tenants or dates: partitioning',
      'pgvector 0.8: hnsw.iterative_scan',
      'Small filtered set: exact scan is fine',
    ] },
    note: { title: 'In practice', text: 'Always test filtered queries for the count of rows returned, not only their order. If a filter keeps a small set (a few thousand rows), an exact scan on just those rows is often fast and gives perfect recall.' },
    plain: [
      { term: 'post-filtering', means: 'Filter after the index search.', everyday: 'Pick 40 shirts, then keep only the red ones.', ai: 'HNSW then WHERE.' },
      { term: 'partial index', means: 'An index on only some rows.', everyday: 'A separate catalogue for one brand.', ai: 'CREATE INDEX ... WHERE grp = 7.' },
      { term: 'iterative scan', means: 'Keep searching until enough rows pass.', everyday: 'Keep looking until you find 10 red shirts.', ai: 'hnsw.iterative_scan (0.8).' },
    ],
    lines: part(7),
    facts: [
      { label: 'Filter keeps', value: '1% of rows' },
      { label: 'ef_search 40', value: '1 row of 10', hot: true },
      { label: 'ef_search 1000', value: '9 rows' },
      { label: 'Partial index', value: '10 rows' },
    ],
    view: () => row(
      table({ title: 'WHERE grp = 7 ... LIMIT 10', cols: ['rows back'],
        rows: [['1'], ['9 (slower)'], ['1, planner still uses HNSW'], ['10']],
        lead: (i) => ['ef_search 40', 'ef_search 1000', 'B-tree on grp', 'partial HNSW index'][i], rowTone: (i) => (i === 0 || i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_FILTER, 'python', 'filters.py'), output(OUT_FILTER, { title: 'Output', tone: (i) => (i === 0 || i === 2 ? 'drop' : i === 3 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Hybrid',
    title: 'Hybrid search in one query: full-text search for exact words, vectors for meaning, fused with RRF',
    kind: 'Step',
    body: [
      'Postgres has <strong>full-text search</strong> built in. We added a generated <strong>tsvector</strong> column from title and description, with a <strong>GIN index</strong>. With the simple config, KB-1024 became the words kb and -1024, so the code matches exactly.',
      'The query runs two CTEs: the nearest 20 by vector and the best 20 by <strong>ts_rank_cd</strong>. A <strong>FULL OUTER JOIN</strong> combines them, and each row scores <strong>1 / (60 + rank)</strong> from each list it is in: <strong>reciprocal rank fusion</strong>.',
      'For <strong>KB-1024</strong>, both lists ranked the keyboard first, so it scored <strong>0.0328</strong>, about double the rest. For silent keyboard, K30 also won with 0.0328, because the text search matched “Silent ... keyboard” and the vectors agreed.',
    ],
    example: { title: 'Hybrid in SQL', steps: [
      'tsvector column + GIN index',
      'CTE vec: ORDER BY distance LIMIT 20',
      'CTE txt: tsv @@ query, ORDER BY rank',
      'FULL OUTER JOIN, add 1 / (60 + rank)',
    ] },
    note: { title: 'In practice', text: 'Use the english config to stem words (typing matches type) and simple for codes and names; you can keep both columns. For better keyword ranking than ts_rank_cd, some teams add a BM25 extension or do keyword search elsewhere.' },
    plain: [
      { term: 'tsvector', means: 'Words of a text, ready to search.', everyday: 'The index at the back of a book.', ai: 'to_tsvector(\'simple\', ...).' },
      { term: 'tsquery', means: 'The search words.', everyday: 'What you look up in that index.', ai: 'plainto_tsquery.' },
      { term: 'RRF', means: 'Add 1 / (k + rank) from each list.', everyday: 'Points for placing in two races.', ai: 'k = 60.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Text index', value: 'GIN on tsvector' },
      { label: 'Fusion', value: 'RRF, k = 60' },
      { label: 'KB-1024 score', value: '0.0328, first', hot: true },
      { label: 'Next best', value: '0.0161' },
    ],
    view: () => row(
      table({ title: 'hybrid results, top hit', cols: ['first', 'RRF'],
        rows: [['Slim keyboard K30', '0.0328'], ['Mechanical keyboard KB-1024', '0.0328']],
        lead: (i) => ['silent keyboard', 'KB-1024'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_HYBRID, 'python', 'hybrid.py'), output(OUT_HYBRID, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tenants',
    title: 'Many sellers in one table: a seller column plus row-level security, so a missing WHERE cannot leak rows',
    kind: 'Step',
    body: [
      'For many sellers, keep <strong>one table</strong> with a <strong>seller</strong> column and an index on it. The risk is a query that forgets WHERE seller = ... and shows another seller’s items.',
      '<strong>Row-level security</strong> (RLS) makes Postgres add the filter for you. The policy <strong>seller = current_setting(app.seller)</strong> runs on every read. The app connects as the role shop_app and sets app.seller per request; then a query with no WHERE returned only <strong>ali’s</strong> or only <strong>sara’s</strong> items.',
      'With app.seller unset, the query returned <strong>no rows, not all rows</strong>: a safe failure. The superuser saw sara’s keyboard first, because <strong>superusers bypass RLS</strong>. Never let your app connect as a superuser or the table owner.',
    ],
    example: { title: 'Per request', steps: [
      'App connects as shop_app',
      'SET app.seller from the login',
      'Run the search, no WHERE needed',
      'RESET at the end of the request',
    ] },
    note: { title: 'In practice', text: 'With a connection pool, use SET LOCAL inside a transaction so the setting cannot leak to the next request. Partial indexes or partitions per large seller help when one seller’s filter is too selective for HNSW (step 7).' },
    plain: [
      { term: 'RLS', means: 'Row filters Postgres adds itself.', everyday: 'A door that opens only to your keycard.', ai: 'ENABLE ROW LEVEL SECURITY.' },
      { term: 'policy', means: 'The rule for which rows a role sees.', everyday: 'The keycard rule.', ai: 'CREATE POLICY seller_only.' },
      { term: 'current_setting', means: 'Reads a value set for the session.', everyday: 'The name badge you wear today.', ai: 'SET app.seller = \'ali\'.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Superuser', value: 'sees everything', hot: true },
      { label: 'app.seller = ali', value: 'ali’s items only' },
      { label: 'app.seller = sara', value: 'sara’s item only' },
      { label: 'Not set', value: 'no rows' },
    ],
    view: () => row(
      table({ title: 'same query, no WHERE seller', cols: ['sees'],
        rows: [['sara and ali'], ['ali only'], ['sara only'], ['nothing']],
        lead: (i) => ['superuser', 'shop_app, ali', 'shop_app, sara', 'shop_app, not set'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_TENANTS, 'python', 'tenants.py'), output(OUT_TENANTS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 || i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Production',
    title: 'Production: know the sizes, tune memory for index builds, and run it like any other Postgres database',
    kind: 'Step',
    body: [
      'A <strong>vector(d)</strong> value takes <strong>4 × d + 8 bytes</strong>: 1032 bytes for 256 numbers. 1 million rows of 1536 numbers are <strong>6.15 GB</strong> of raw vectors. Here 20,000 × 64 took 6.4 MB of table and 11.4 MB of HNSW index, so indexes can be bigger than the data.',
      'pgvector 0.7 added <strong>halfvec</strong> (2 bytes per number, <strong>3.08 GB</strong>), <strong>bit</strong> (1 bit per number, <strong>0.20 GB</strong>, with binary_quantize and a re-rank) and <strong>sparsevec</strong>. Indexes take vector up to <strong>2,000</strong> dimensions, halfvec up to 4,000 and bit up to 64,000.',
      'Raise <strong>maintenance_work_mem</strong> (64MB here) before building big indexes, build after bulk loads, VACUUM and ANALYZE, and send heavy search to <strong>read replicas</strong>. Back up, monitor and scale it like the rest of your Postgres.',
    ],
    example: { title: 'Growing up', steps: [
      'Dev: Docker pgvector/pgvector',
      'Prod: managed Postgres with the extension',
      'Scale reads: replicas',
      'Too big for one node: a vector database',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: a vector column next to your rows, upserts in transactions, ORDER BY &lt;=&gt; LIMIT k, SQL filters and joins in the same query, HNSW with ef_search (or IVFFlat with probes) and recall measured against an exact scan, the filtered-search pitfall and its fixes, full text plus RRF for hybrid, RLS for tenants, and sizes for planning. Then compare: pgvector when you already run Postgres and have up to tens of millions of vectors; Qdrant, Milvus or Pinecone when vectors are the main workload at large scale.' },
    plain: [
      { term: 'halfvec', means: 'Vectors with 16-bit numbers.', everyday: 'Rounding prices to the nearest rupee.', ai: 'halfvec(1536), 0.7+.' },
      { term: 'maintenance_work_mem', means: 'Memory for index builds.', everyday: 'A bigger table to sort papers on.', ai: 'SET maintenance_work_mem = \'2GB\'.' },
      { term: 'read replica', means: 'A copy that serves reads.', everyday: 'A second counter at the shop.', ai: 'Send searches there.' },
    ],
    lines: part(10),
    facts: [
      { label: 'vector(256)', value: '1032 bytes' },
      { label: '1M × 1536 vector', value: '6.15 GB', hot: true },
      { label: 'as halfvec / bit', value: '3.08 / 0.20 GB' },
      { label: 'Index limit', value: '2,000 dims (vector)' },
    ],
    view: () => row(
      col(
        table({ title: '1M × 1536, raw vectors', cols: ['bytes each', 'total'],
          rows: [['6152', '6.15 GB'], ['3080', '3.08 GB'], ['200', '0.20 GB']], lead: (i) => ['vector', 'halfvec (0.7+)', 'bit (0.7+)'][i] }),
        callout('Keep vectors next to your rows, write in transactions, search with ORDER BY distance LIMIT k, filter and join in the same query, use HNSW and measure recall, fix filtered queries with partial indexes, partitions or iterative scans, fuse full text and vectors with RRF, use RLS for tenants, and plan memory from the sizes.', 'hot'),
      ),
      col(codeBox(PY_PROD, 'python', 'production.py'), output(OUT_PROD, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 6 ? 'keep' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about pgvector',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 5, 7, 8 and 9 come up most: HNSW tuning, the filtered-search pitfall, hybrid search in SQL, and tenants with row-level security. Be ready to say when you would choose pgvector over a separate vector database.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a search feature you would build on Postgres with pgvector: the table and column size, how you keep embeddings in sync in transactions, the HNSW settings and how you measured recall, how you handle filters, hybrid search with full text and RRF, row-level security for tenants, and the memory you planned for.' },
    view: () => row(col(...PGV_QA.slice(0, 5)), col(...PGV_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is storage; 2 is IVFFlat settings; 3 is the negative inner product; 4 is filtered HNSW; 5 is RRF in SQL.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Run the pgvector/pgvector Docker image and build product or notes search: a table with a vector column, upserts in transactions, an HNSW index with recall measured against an exact scan, a filtered query fixed with a partial index, hybrid search with a tsvector column and RRF in one SQL query, and row-level security for two users. Then load 100,000 rows with COPY and time the index build with two maintenance_work_mem settings.' },
    lines: part(11),
    view: () => row(
      col(...PGV_PRACTICE_CARDS),
      col(
        codeBox(PGV_PY_PRACTICE, 'python', 'practice.py'),
        output(PGV_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
