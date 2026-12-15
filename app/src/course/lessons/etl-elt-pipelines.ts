// 04 · ETL & ELT Pipelines: what a pipeline is, extract, transform, load,
// ETL vs ELT, idempotent loads (upsert), incremental loads (watermark),
// validation that fails loudly, logging and retries, scheduling (cron) and a
// DAG of tasks, pipelines that feed AI (training file, RAG ingestion).
//
// Drawn as flat 2D diagrams: the source files, the tables before and after,
// the flow of tasks, and the exact output. Every output below was printed by
// Python 3.11.4 with pandas 2.0.3 and SQLite 3.42 (run, not typed). Log times
// are the real times of those runs. The Interview and Practice steps were
// added later; the exercises ran on Python 3.13 with pandas 3.1 and sqlite3.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, code as codeBox, col, graph, output, query, row, table, type GraphEdge, type GraphNode, type Tone } from '../views';

// ---------------------------------------------------------------- helpers
/** A row of boxes joined by arrows: one flow of steps. */
const chain = (items: { label: string; w: number; tone?: Tone; sub?: string; dim?: boolean }[], gap = 36, title?: string) => {
  let x = 8;
  const nodes: GraphNode[] = items.map((it, k) => {
    const n = { id: `n${k}`, x: x + it.w / 2, y: 22, box: it.w, label: it.label, tone: it.tone, sub: it.sub, dim: it.dim };
    x += it.w + gap;
    return n;
  });
  return graph({
    nodes, title, w: x - gap + 8, h: items.some((it) => it.sub) ? 62 : 44,
    edges: nodes.slice(1).map((n, k) => ({ from: nodes[k].id, to: n.id, dir: true })),
  });
};

// ---------------------------------------------------------------- data
/** The 6 raw rows after extract: 4 from the website CSV, 2 from the app API. */
type Raw = [id: number, product: string, text: string | null, stars: number, updated_at: string, src: 'web' | 'app'];
const RAW: Raw[] = [
  [1, 'Phone', '  Love it ', 5, '2026-12-01 09:10', 'web'],
  [2, 'Laptop', 'too slow', 2, '2026-12-01 10:02', 'web'],
  [3, 'Phone', 'good value', 4, '2026-12-01 11:30', 'web'],
  [4, 'Laptop', null, 1, '2026-12-01 12:45', 'web'],
  [3, 'Phone', 'good value', 4, '2026-12-01 11:30', 'app'],
  [5, 'Headphones', 'VERY fast', 5, '2026-12-01 13:05', 'app'],
];
/** What transform does to each raw row. */
const FATE: [string, Tone][] = [
  ['✓ strip, lower', 'keep'], ['✓ keep', 'keep'], ['✓ keep', 'keep'],
  ['✗ no text', 'drop'], ['✗ same id as 3', 'drop'], ['✓ lower', 'keep'],
];
type Clean = [id: number, product: string, text: string, stars: number, updated_at: string, label: number];
const DAY1: Clean[] = [
  [1, 'Phone', 'love it', 5, '2026-12-01 09:10', 1],
  [2, 'Laptop', 'too slow', 2, '2026-12-01 10:02', 0],
  [3, 'Phone', 'good value', 4, '2026-12-01 11:30', 1],
  [5, 'Headphones', 'very fast', 5, '2026-12-01 13:05', 1],
];
const WM1 = '2026-12-01 13:05';
/** The website export on day 2: one review edited, one new. */
const DAY2_SRC: [number, string, string][] = [
  [1, '  Love it ', '2026-12-01 09:10'],
  [2, 'too slow, fixed now', '2026-12-02 08:20'],
  [3, 'good value', '2026-12-01 11:30'],
  [6, 'battery lasts 2 days', '2026-12-02 09:15'],
];
const DAY2: [number, string, number][] = [
  [1, 'love it', 5], [2, 'too slow, fixed now', 3], [3, 'good value', 4], [5, 'very fast', 5], [6, 'battery lasts 2 days', 5],
];

// ---------------------------------------------------------------- code panel
const code = `# pipeline.py: shop reviews -> clean table -> AI
import json, logging, sqlite3, sys, time
import pandas as pd

log = logging.getLogger("pipeline")

# 1. EXTRACT: read every source as it is
def extract():
    web = pd.read_csv("reviews_web.csv")
    app = pd.read_json("reviews_app.json",
                       convert_dates=False)
    return pd.concat([web, app], ignore_index=True)

# 2. TRANSFORM: clean rows, add the label
def transform(raw):
    df = raw.drop_duplicates(subset="id").copy()
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].str.strip().str.lower()
    df["label"] = (df["stars"] >= 4).astype(int)
    return df

# 3. LOAD into SQLite
CREATE = """CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY, product TEXT, text TEXT,
  stars INTEGER, updated_at TEXT, label INTEGER)"""

# 4. ELT instead: load raw, transform with SQL
ELT = """CREATE TABLE reviews AS
SELECT DISTINCT id, product, LOWER(TRIM(text)) AS text,
  stars, updated_at,
  CASE WHEN stars >= 4 THEN 1 ELSE 0 END AS label
FROM raw_reviews WHERE text IS NOT NULL"""

# 5. IDEMPOTENT load: upsert by id
UPSERT = """INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET text = excluded.text,
  stars = excluded.stars, label = excluded.label,
  updated_at = excluded.updated_at"""

def load(df, con):
    con.executemany(UPSERT, df.itertuples(index=False))
    con.commit()

# 6. INCREMENTAL: only rows after the watermark
def watermark(con):
    sql = "SELECT MAX(updated_at) FROM reviews"
    return con.execute(sql).fetchone()[0]

# 7. VALIDATE: stop loudly before loading
def validate(df):
    problems = []
    if df["id"].duplicated().any():
        problems.append("duplicate id")
    bad = df[~df["stars"].between(1, 5)]
    if len(bad):
        problems.append(f"stars not 1-5: id {list(bad['id'])}")
    if df["text"].isna().any():
        problems.append("empty text")
    if problems:
        raise ValueError("; ".join(problems))

# 8. RETRY a flaky source, waiting longer each time
def with_retries(fn, tries=4):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except ConnectionError as e:
            if attempt == tries:
                raise
            wait = 2 ** (attempt - 1)      # 1 s, 2 s, 4 s
            log.warning("try %d failed (%s), retry in %ds",
                        attempt, e, wait)
            time.sleep(wait)

# 9. FEED AI: refresh the training file
def export_train(con):
    rows = con.execute("SELECT text, label FROM reviews")
    with open("train.jsonl", "w") as f:
        for text, label in rows:
            f.write(json.dumps({"text": text, "label": label}) + "\\n")

def run():
    con = sqlite3.connect("shop.db")
    con.execute(CREATE)
    wm = watermark(con)
    raw = with_retries(extract)
    log.info("extract: %d rows", len(raw))
    if wm:
        raw = raw[raw["updated_at"] > wm]
        log.info("after watermark %s: %d rows", wm, len(raw))
    if raw.empty:
        log.info("nothing new: done")
        return
    clean = transform(raw)
    log.info("transform: %d rows", len(clean))
    validate(clean)
    load(clean, con)
    export_train(con)
    n = con.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    log.info("load: done, table has %d rows", n)

# 10. SCHEDULE: cron runs it every night at 02:00
# 0 2 * * * cd ~/shop && python3 pipeline.py
if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", level=logging.INFO)
    try:
        run()
    except Exception as e:
        log.error("FAILED: %s", e)
        sys.exit(1)

# 11. practice: five small exercises (a separate file)
import sqlite3
import pandas as pd
from graphlib import TopologicalSorter

# P1 an upsert can run twice
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE reviews (id INTEGER PRIMARY KEY, text TEXT)")
rows = [(1, "love it"), (2, "too slow"), (3, "fine")]
for run in range(2):
    con.executemany("""INSERT INTO reviews VALUES (?, ?)
        ON CONFLICT(id) DO UPDATE SET text = excluded.text""", rows)
print("P1", con.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])

# P2 only rows after the watermark
src = pd.DataFrame({"id": [1, 2, 3, 4],
    "updated_at": ["2026-12-01 09:00", "2026-12-01 13:00",
                   "2026-12-01 13:05", "2026-12-02 08:30"]})
wm = "2026-12-01 13:00"
new = src[src["updated_at"] > wm]
print("P2", new["id"].tolist(), new["updated_at"].max())

# P3 checks that fail loudly
df = pd.DataFrame({"id": [1, 2, 2, 4], "text": ["ok", None, "bad", "meh"],
                   "stars": [5, 3, 9, 2]})
problems = []
if df["id"].duplicated().any(): problems.append("duplicate id")
if df["text"].isna().any(): problems.append("empty text")
if not df["stars"].between(1, 5).all(): problems.append("stars out of 1-5")
print("P3", problems)

# P4 run order of a DAG
deps = {"transform": {"extract_web", "extract_app"},
        "validate": {"transform"}, "load": {"validate"},
        "train_file": {"load"}, "rag_index": {"load"}}
order = list(TopologicalSorter(deps).static_order())
print("P4", order.index("load") > order.index("validate"), order[-2:])

# P5 backfill a day: replace its partition, do not append
con.execute("CREATE TABLE daily (day TEXT, n INTEGER)")
def load_day(day, n):
    con.execute("DELETE FROM daily WHERE day = ?", (day,))
    con.execute("INSERT INTO daily VALUES (?, ?)", (day, n))
for day, n in [("12-01", 4), ("12-02", 2), ("12-02", 3)]:
    load_day(day, n)
print("P5", con.execute("SELECT * FROM daily ORDER BY day").fetchall())`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const ETL_QA = [
  card('1. What is a data pipeline?', 'Code that moves data from sources to a destination on a schedule, changing it on the way: extract, transform, load. It must be repeatable, observable through logs, and safe to rerun (step 1).'),
  card('2. ETL or ELT?', 'ETL transforms before loading, in your own code; ELT loads raw data first and transforms inside the warehouse with SQL. ELT is common today because warehouses are cheap and fast, and keeping raw data lets you redo transforms later (step 5).'),
  card('3. What does idempotent mean for a pipeline, and how do you get it?', 'Running it twice gives the same result as once. Use upserts on a key, or delete and reload a whole partition, never blind appends. Then retries and reruns cannot duplicate rows (step 6, practice 1 and 5).'),
  card('4. Full load or incremental load?', 'Full reloads everything: simple, but slow as data grows. Incremental takes only rows changed since a watermark such as the last updated_at, stored after each successful run. Use a slight overlap and an upsert so late rows are not missed (step 7, practice 2).'),
  card('5. What is a backfill?', 'Rerunning the pipeline for past dates, after a bug fix or a new column. It only works safely if each date’s load is idempotent, such as replacing that day’s partition (practice 5).'),
  card('6. How do you catch bad data before it reaches users or a model?', 'Validation checks between transform and load: row counts, no nulls in key columns, unique ids, values in range, schema unchanged. Fail loudly and stop the load instead of writing bad rows (step 8, practice 3).'),
  card('7. A task fails at 2 a.m. What should the pipeline do?', 'Retry transient errors (network, 429, timeouts) with backoff, log every step with counts, and when retries run out, exit with an error so the scheduler marks the run failed and alerts someone (step 9).'),
  card('8. What is a DAG, and why do orchestrators use one?', 'A directed acyclic graph of tasks and their dependencies. The orchestrator (Airflow, Dagster, Prefect) runs tasks in a valid order, runs independent ones in parallel, retries failed ones and reruns from the failed task (step 10, practice 4).'),
  card('9. Batch or streaming?', 'Batch runs on a schedule over a chunk of data: simple, good for training sets and daily reports. Streaming processes events as they arrive (Kafka, change data capture from a database): needed when minutes matter, such as fraud checks, but harder to run.'),
  card('10. How do pipelines feed AI systems?', 'They build training files (such as JSONL) from clean tables, and for RAG they chunk new or changed documents, embed only those, and update the vector index, using a content hash so unchanged files are skipped (step 11).'),
];

const ETL_PRACTICE_CARDS = [
  card('1. Upsert twice', 'Load the same 3 reviews twice with INSERT … ON CONFLICT DO UPDATE. How many rows does the table have?'),
  card('2. Watermark', 'With the watermark 2026-12-01 13:00, which of 4 source rows does an incremental load take, and what is the new watermark?'),
  card('3. Fail loudly', 'Check a small table for duplicate ids, empty text and stars outside 1 to 5. List every problem found.'),
  card('4. DAG order', 'Use graphlib.TopologicalSorter on extract, transform, validate, load, train_file and rag_index. Does load come after validate, and what runs last?'),
  card('5. Backfill', 'Load day 12-02 twice (first with 2 rows, then corrected to 3) by replacing its partition. What does the daily table hold?'),
  card('6. Say it out loud', 'Explain to a teammate why “just rerun it” is dangerous for a pipeline that appends rows, and what you would change.', 'keep'),
];

const ETL_PY_PRACTICE = `import sqlite3
import pandas as pd
from graphlib import TopologicalSorter

# P1 an upsert can run twice
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE reviews (id INTEGER PRIMARY KEY, text TEXT)")
rows = [(1, "love it"), (2, "too slow"), (3, "fine")]
for run in range(2):
    con.executemany("""INSERT INTO reviews VALUES (?, ?)
        ON CONFLICT(id) DO UPDATE SET text = excluded.text""", rows)
print("P1", con.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])

# P2 only rows after the watermark
src = pd.DataFrame({"id": [1, 2, 3, 4],
    "updated_at": ["2026-12-01 09:00", "2026-12-01 13:00",
                   "2026-12-01 13:05", "2026-12-02 08:30"]})
wm = "2026-12-01 13:00"
new = src[src["updated_at"] > wm]
print("P2", new["id"].tolist(), new["updated_at"].max())

# P3 checks that fail loudly
df = pd.DataFrame({"id": [1, 2, 2, 4], "text": ["ok", None, "bad", "meh"],
                   "stars": [5, 3, 9, 2]})
problems = []
if df["id"].duplicated().any(): problems.append("duplicate id")
if df["text"].isna().any(): problems.append("empty text")
if not df["stars"].between(1, 5).all(): problems.append("stars out of 1-5")
print("P3", problems)

# P4 run order of a DAG
deps = {"transform": {"extract_web", "extract_app"},
        "validate": {"transform"}, "load": {"validate"},
        "train_file": {"load"}, "rag_index": {"load"}}
order = list(TopologicalSorter(deps).static_order())
print("P4", order.index("load") > order.index("validate"), order[-2:])

# P5 backfill a day: replace its partition, do not append
con.execute("CREATE TABLE daily (day TEXT, n INTEGER)")
def load_day(day, n):
    con.execute("DELETE FROM daily WHERE day = ?", (day,))
    con.execute("INSERT INTO daily VALUES (?, ?)", (day, n))
for day, n in [("12-01", 4), ("12-02", 2), ("12-02", 3)]:
    load_day(day, n)
print("P5", con.execute("SELECT * FROM daily ORDER BY day").fetchall())`;
const ETL_OUT_PRACTICE = `P1 3
P2 [3, 4] 2026-12-02 08:30
P3 ['duplicate id', 'empty text', 'stars out of 1-5']
P4 True ['train_file', 'rag_index']
P5 [('12-01', 4), ('12-02', 3)]`;

// ---------------------------------------------------------------- sources and snippets (as run)
const CSV_WEB = `id,product,text,stars,updated_at
1,Phone,"  Love it ",5,2026-12-01 09:10
2,Laptop,too slow,2,2026-12-01 10:02
3,Phone,good value,4,2026-12-01 11:30
4,Laptop,,1,2026-12-01 12:45`;

const JSON_APP = `[
 {"id": 3, "product": "Phone", "text": "good value",
  "stars": 4, "updated_at": "2026-12-01 11:30"},
 {"id": 5, "product": "Headphones", "text": "VERY fast",
  "stars": 5, "updated_at": "2026-12-01 13:05"}
]`;

const PY_EXTRACT = `import pandas as pd
web = pd.read_csv("reviews_web.csv")
app = pd.read_json("reviews_app.json",
                   convert_dates=False)
raw = pd.concat([web, app], ignore_index=True)
print(raw[["id", "product", "text", "stars"]])`;

const PY_TRANSFORM = `def transform(raw):
    df = raw.drop_duplicates(subset="id").copy()
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].str.strip().str.lower()
    df["label"] = (df["stars"] >= 4).astype(int)
    return df

clean = transform(raw)
print(clean[["id", "text", "stars", "label"]])`;

const PY_LOAD = `con = sqlite3.connect("shop.db")
con.execute("""CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY, product TEXT, text TEXT,
  stars INTEGER, updated_at TEXT, label INTEGER)""")
clean.to_sql("reviews", con, if_exists="append",
             index=False)
con.commit()
print(con.execute(
    "SELECT COUNT(*) FROM reviews").fetchone())
for r in con.execute("SELECT id, text, label FROM reviews"):
    print(r)`;

const SQL_ELT = `-- raw_reviews: the 6 rows, loaded as they came
CREATE TABLE reviews AS
SELECT DISTINCT id, product, LOWER(TRIM(text)) AS text,
  stars, updated_at,
  CASE WHEN stars >= 4 THEN 1 ELSE 0 END AS label
FROM raw_reviews WHERE text IS NOT NULL;`;

const SQL_UPSERT = `INSERT INTO reviews (id, text, label) VALUES (?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
  text = excluded.text, label = excluded.label`;

const PY_VALIDATE = `def validate(df):
    problems = []
    if df["id"].duplicated().any():
        problems.append("duplicate id")
    bad = df[~df["stars"].between(1, 5)]
    if len(bad):
        problems.append(
            f"stars not 1-5: id {list(bad['id'])}")
    if df["text"].isna().any():
        problems.append("empty text")
    if problems:
        raise ValueError("; ".join(problems))`;

const PY_RETRY = `def with_retries(fn, tries=4):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except ConnectionError as e:
            if attempt == tries:
                raise                  # give up loudly
            wait = 2 ** (attempt - 1)  # 1 s, 2 s, 4 s
            log.warning("try %d failed (%s), retry in %ds",
                        attempt, e, wait)
            time.sleep(wait)

log.info("extract: start")
rows = with_retries(fetch_app_reviews)  # fails twice
log.info("extract: %d rows", len(rows))`;

const PY_DAG = `from graphlib import TopologicalSorter
dag = {  # task: the tasks it waits for
  "extract_web": [], "extract_app": [],
  "transform": ["extract_web", "extract_app"],
  "validate": ["transform"], "load": ["validate"],
  "export_train": ["load"], "embed_docs": ["load"],
}
order = TopologicalSorter(dag).static_order()
for i, task in enumerate(order, 1):
    print(i, task)`;

const PY_CHUNK = `def chunks(text, size=6, overlap=2):
    words, step = text.split(), size - overlap
    return [" ".join(words[i:i + size]) for i in
            range(0, max(len(words) - overlap, 1), step)]
for name, text in docs.items():
    h = hashlib.sha256(text.encode()).hexdigest()[:8]
    if seen.get(name) == h:          # same as last run
        print(name, h, "unchanged: skip"); continue
    parts = chunks(text)
    print(name, h, f"new: {len(parts)} chunks to embed")
    for i, c in enumerate(parts):
        print(f"  {name}#{i}: {c}")`;

// ---------------------------------------------------------------- outputs (real)
const OUT_DAY1 = `20:07:46 INFO extract: 6 rows
20:07:46 INFO transform: 4 rows
20:07:46 INFO load: done, table has 4 rows`;

const OUT_EXTRACT = `   id     product        text  stars
0   1       Phone    Love it       5
1   2      Laptop    too slow      2
2   3       Phone  good value      4
3   4      Laptop         NaN      1
4   3       Phone  good value      4
5   5  Headphones   VERY fast      5`;

const OUT_TRANSFORM = `   id        text  stars  label
0   1     love it      5      1
1   2    too slow      2      0
2   3  good value      4      1
5   5   very fast      5      1`;

const OUT_LOAD = `(4,)
(1, 'love it', 1)
(2, 'too slow', 0)
(3, 'good value', 1)
(5, 'very fast', 1)`;

const OUT_ELT = `6 raw rows
(1, 'love it', 1)
(2, 'too slow', 0)
(3, 'good value', 1)
(5, 'very fast', 1)`;

const OUT_IDEM = `run 1: insert -> 4 rows, upsert -> 4 rows
run 2: insert -> 8 rows, upsert -> 4 rows
IntegrityError: UNIQUE constraint failed: reviews.id`;

const OUT_RERUN = `20:07:46 INFO extract: 6 rows
20:07:46 INFO after watermark 2026-12-01 13:05: 0 rows
20:07:46 INFO nothing new: done`;

const OUT_DAY2 = `20:07:47 INFO extract: 6 rows
20:07:47 INFO after watermark 2026-12-01 13:05: 2 rows
20:07:47 INFO transform: 2 rows
20:07:47 INFO load: done, table has 5 rows`;

const OUT_DAY3 = `$ python3 pipeline.py
20:07:48 INFO extract: 7 rows
20:07:48 INFO after watermark 2026-12-02 09:15: 1 rows
20:07:48 INFO transform: 1 rows
20:07:48 ERROR FAILED: stars not 1-5: id [7]
$ echo $?
1
$ sqlite3 shop.db "SELECT COUNT(*) FROM reviews"
5`;

const OUT_RETRY = `20:11:17 INFO extract: start
20:11:17 WARNING try 1 failed (timeout), retry in 1s
20:11:18 WARNING try 2 failed (timeout), retry in 2s
20:11:20 INFO extract: 2 rows`;

const OUT_DAG = `1 extract_web
2 extract_app
3 transform
4 validate
5 load
6 export_train
7 embed_docs`;

const OUT_TRAIN = `{"text": "love it", "label": 1}
{"text": "too slow, fixed now", "label": 0}
{"text": "good value", "label": 1}
{"text": "very fast", "label": 1}
{"text": "battery lasts 2 days", "label": 1}`;

const OUT_CHUNK = `refunds.md 3c519f36 new: 3 chunks to embed
  refunds.md#0: You can get your money back
  refunds.md#1: money back within 30 days if
  refunds.md#2: days if the item is unused
shipping.md 35bbffb3 unchanged: skip`;

// ---------------------------------------------------------------- views
const srcTone = (i: number): Tone => (RAW[i][5] === 'web' ? 'a' : 'b');

/** The whole pipeline: two sources → E → T → L → database → AI. */
const pipelineFlow = () => {
  const nodes: GraphNode[] = [
    { id: 'web', x: 80, y: 24, box: 144, label: 'reviews_web.csv', tone: 'a' },
    { id: 'app', x: 80, y: 88, box: 144, label: 'app API · JSON', tone: 'b' },
    { id: 'E', x: 250, y: 56, box: 96, label: 'extract', tone: 'hot', sub: '6 rows' },
    { id: 'T', x: 382, y: 56, box: 106, label: 'transform', tone: 'hot', sub: '4 rows' },
    { id: 'L', x: 504, y: 56, box: 70, label: 'load', tone: 'hot' },
    { id: 'DB', x: 626, y: 56, box: 100, label: 'shop.db', tone: 'keep', sub: 'table reviews' },
    { id: 'tr', x: 800, y: 24, box: 124, label: 'train.jsonl' },
    { id: 'rag', x: 800, y: 88, box: 124, label: 'RAG index' },
  ];
  const edges: GraphEdge[] = [
    { from: 'web', to: 'E', dir: true }, { from: 'app', to: 'E', dir: true },
    { from: 'E', to: 'T', dir: true }, { from: 'T', to: 'L', dir: true }, { from: 'L', to: 'DB', dir: true },
    { from: 'DB', to: 'tr', dir: true }, { from: 'DB', to: 'rag', dir: true, dash: true },
  ];
  return graph({ nodes, edges, w: 870, h: 118 });
};

/** The DAG of tasks the scheduler runs. */
const dagFlow = () => {
  const nodes: GraphNode[] = [
    { id: 'ew', x: 62, y: 22, box: 116, label: 'extract_web', tone: 'a' },
    { id: 'ea', x: 62, y: 82, box: 116, label: 'extract_app', tone: 'b' },
    { id: 'tr', x: 214, y: 52, box: 100, label: 'transform', tone: 'hot' },
    { id: 'va', x: 340, y: 52, box: 92, label: 'validate', tone: 'hot' },
    { id: 'lo', x: 444, y: 52, box: 60, label: 'load', tone: 'hot' },
    { id: 'ex', x: 576, y: 22, box: 124, label: 'export_train', tone: 'keep' },
    { id: 'em', x: 576, y: 82, box: 124, label: 'embed_docs', tone: 'keep' },
  ];
  const edges: GraphEdge[] = [
    { from: 'ew', to: 'tr', dir: true }, { from: 'ea', to: 'tr', dir: true },
    { from: 'tr', to: 'va', dir: true }, { from: 'va', to: 'lo', dir: true },
    { from: 'lo', to: 'ex', dir: true }, { from: 'lo', to: 'em', dir: true },
  ];
  return graph({ nodes, edges, w: 644, h: 106 });
};

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '04-etl-elt-pipelines',
  code,
  factsTitle: 'The pipeline',
  factsFoot: 'Extract, check, load the same way every run: a pipeline you can re-run at 2 am without fear.',
  steps: [
  {
    label: 'Pipeline',
    title: 'A data pipeline: the same steps, every day',
    kind: 'Concept',
    body: [
      'A small shop gets product reviews from two places: the <strong>website</strong> saves them to a CSV file, and the <strong>mobile app</strong> sends them through an API as JSON. Both are messy. You want one clean table you can train a model on, and you want it fresh every day.',
      'A <strong>data pipeline</strong> is a program that moves data from its <strong>sources</strong> to a <strong>destination</strong> through fixed steps, the same way on every run. The classic three steps are <strong>E</strong>xtract (read the sources), <strong>T</strong>ransform (clean and reshape), <strong>L</strong>oad (write into the destination): <strong>ETL</strong>.',
      'This lesson builds one real pipeline, <code>pipeline.py</code> (Code panel), step by step. Below is its first real run: 6 raw rows in, 4 clean rows in the database.',
    ],
    example: { title: 'One run, by numbers', steps: [
      'Extract: 4 rows from the CSV + 2 rows from the app = <strong>6</strong> raw rows.',
      'Transform: drop 1 duplicate and 1 empty review → <strong>4</strong> clean rows, each with a label.',
      'Load: write the 4 rows into table <code>reviews</code> in <code>shop.db</code>.',
      'Then the AI parts read from that table: a training file and, later, a RAG index.',
    ] },
    note: { title: 'In AI', text: 'Models are only as fresh as their data. A pipeline is what keeps a training set, a dashboard or a chatbot’s documents up to date without anyone copying files by hand.' },
    plain: [
      { term: 'data pipeline', means: 'A program that moves data from sources to a destination through fixed steps, the same way every run.', everyday: 'A water pipe: from the river, through the filter, into the tank, every day.', ai: 'Keeps training data and RAG documents fresh and clean.' },
      { term: 'source / destination', means: 'Source: where data comes from (file, API, database). Destination: where the clean data ends up.', everyday: 'The farm is the source; the supermarket shelf is the destination.', ai: 'Sources: app logs, tickets, PDFs. Destination: a table or a vector store.' },
      { term: 'ETL', means: 'Extract (read), Transform (clean, reshape), Load (write) — in that order.', everyday: 'Pick the vegetables, wash and chop them, put them in the fridge.', ai: 'The classic way to build a training table from raw data.' },
    ],
    lines: span(code, 'def run():', 'log.info("load: done'),
    facts: [
      { label: 'Sources', value: '2', hint: 'CSV + JSON API' },
      { label: 'Raw rows', value: '6' },
      { label: 'Clean rows', value: '4', hot: true },
      { label: 'Destination', value: 'shop.db · reviews' },
    ],
    view: () => col(
      pipelineFlow(),
      row(
        output(OUT_DAY1, { title: '$ python3 pipeline.py', tone: (i) => (i === 2 ? 'keep' : '') }),
        table({ title: 'reviews', sub: 'in shop.db after the run', cols: ['id', 'product', 'text', 'stars', 'label'],
          rows: DAY1.map((r) => [r[0], r[1], r[2], r[3], r[5]]), key: 0, colTone: (j) => (j === 4 ? 'hot' : ''), wave: true }),
      ),
    ),
  },
  {
    label: 'Extract',
    title: 'Extract: read every source as it is',
    kind: 'Step',
    body: [
      '<strong>Extract</strong> means reading the data out of each source, <em>without changing it yet</em>. <code>pd.read_csv</code> reads the website file; <code>pd.read_json</code> reads the app’s JSON (in real life the JSON comes from an API call; here it is saved to a file). <code>convert_dates=False</code> keeps the dates as plain text, the same as the CSV gives.',
      '<code>pd.concat</code> stacks the two tables into one <strong>DataFrame</strong> (pandas’ table). Look at the problems that came along: row 3 has <code>NaN</code> text (an empty review), rows 2 and 4 are the same review sent by both sources, and the text has odd spaces and capitals.',
    ],
    example: { title: 'Count the rows', steps: [
      'CSV: 4 rows (ids 1, 2, 3, 4). JSON: 2 rows (ids 3, 5).',
      'Stacked: 4 + 2 = <strong>6</strong> rows, numbered 0–5 by pandas.',
      'Id 3 appears twice (rows 2 and 4), id 4 has no text: both are fixed in Transform, not here.',
    ] },
    note: { title: 'Keep the raw data', text: 'Many teams save the raw extract untouched (a “raw” or “landing” folder). If a transform has a bug, you fix it and re-run from the raw copy instead of asking the source again.' },
    plain: [
      { term: 'extract', means: 'Read data out of a source, unchanged.', everyday: 'Collecting the post from every letterbox before you sort it.', ai: 'Pulling chat logs, tickets or documents to train or index on.' },
      { term: 'CSV / JSON', means: 'CSV: one row per line, values split by commas. JSON: nested {key: value} text that APIs send.', everyday: 'CSV is a list on squared paper; JSON is a form with labelled boxes.', ai: 'Datasets ship as CSV; model APIs and most web APIs speak JSON.' },
      { term: 'DataFrame / concat', means: 'A DataFrame is a pandas table; concat stacks tables with the same columns.', everyday: 'Taping two class lists one under the other.', ai: 'Merges data from many sources into one table before cleaning.' },
      { term: 'NaN', means: '“Not a number”: pandas’ mark for a missing value.', everyday: 'A blank box on a paper form.', ai: 'Empty text must be removed before it reaches a model.' },
    ],
    lines: span(code, '# 1. EXTRACT', 'return pd.concat'),
    facts: [
      { label: 'From CSV', value: '4 rows' },
      { label: 'From JSON', value: '2 rows' },
      { label: 'Raw total', value: '6 rows', hot: true },
      { label: 'Problems', value: '1 dup · 1 empty' },
    ],
    view: () => row(
      col(
        output(CSV_WEB, { title: 'reviews_web.csv', tone: (i) => (i === 4 ? 'null' : i === 0 ? '' : 'a') }),
        output(JSON_APP, { title: 'reviews_app.json', tone: (i) => (i > 0 && i < 5 ? 'b' : '') }),
      ),
      col(
        codeBox(PY_EXTRACT, 'python', 'extract.py'),
        output(OUT_EXTRACT, { title: 'Output', tone: (i) => (i === 0 ? '' : i === 4 ? 'null' : srcTone(i - 1)) }),
      ),
    ),
  },
  {
    label: 'Transform',
    title: 'Transform: clean the rows, add the label',
    kind: 'Step',
    body: [
      '<strong>Transform</strong> turns the raw rows into the rows you actually want. Our <code>transform</code> function does four things: drop rows with an <code>id</code> already seen, drop rows with no text, <code>strip()</code> the spaces and <code>lower()</code> the letters, and add a <code>label</code> column: 1 (positive) when stars ≥ 4, else 0.',
      'Write the transform as <strong>one function</strong> that takes a DataFrame and returns a new one. Then the same code runs on every batch, and you can test it on a tiny table. (Cleaning in depth is the <em>Data Cleaning</em> lesson; here it is one step of the pipeline.)',
    ],
    example: { steps: [
      'Row 0: “  Love it ” → strip → “Love it” → lower → “love it”; 5 ≥ 4 → label 1.',
      'Row 3: text is NaN → dropped. Row 4: id 3 was already kept (row 2) → dropped.',
      'Row 1: 2 stars, 2 ≥ 4 is false → label 0.',
      '6 rows in, <strong>4</strong> rows out. pandas keeps the old row numbers (0, 1, 2, 5).',
    ] },
    note: { title: 'In AI', text: 'This is where labels are often made: from stars, from a “resolved” flag, from a click. A mistake here becomes a mistake in every model trained on the table.' },
    plain: [
      { term: 'transform', means: 'Turn raw rows into the rows you want: fix, drop, reshape, add columns.', everyday: 'Washing, peeling and chopping vegetables before cooking.', ai: 'Cleans text and builds the label column for training.' },
      { term: 'drop_duplicates(subset="id")', means: 'Keep only the first row for each id; later rows with the same id are removed.', everyday: 'Two copies of the same letter: file one, bin the other.', ai: 'Duplicates make a model over-learn some examples and leak into the test set.' },
      { term: 'strip() / lower()', means: 'strip removes spaces at both ends; lower turns capitals into small letters.', everyday: '“  Love it ” and “love it” are the same review written sloppily.', ai: 'Makes the same text look the same, so it is counted once.' },
      { term: 'label', means: 'The answer column a model learns to predict.', everyday: 'The answer key at the back of a workbook.', ai: 'Here: 1 = positive review, 0 = negative.' },
    ],
    lines: span(code, '# 2. TRANSFORM', 'return df'),
    facts: [
      { label: 'Rows in', value: '6' },
      { label: 'Dropped', value: '2', hint: 'dup · empty' },
      { label: 'Rows out', value: '4', hot: true },
      { label: 'Positive', value: '3 of 4', hint: 'label 1' },
    ],
    view: () => row(
      table({ title: 'raw', sub: '6 rows · amber = web, blue = app', cols: ['id', 'text', 'stars'],
        rows: RAW.map((r) => [r[0], r[2] === null ? null : `“${r[2]}”`, r[3]]), lead: (i) => String(i),
        rowTone: (i) => (FATE[i][1] === 'drop' ? 'drop' : ''), cellTone: (i, j) => (j === 0 ? srcTone(i) : RAW[i][2] === null && j === 1 ? 'null' : ''),
        check: { head: 'transform', cell: (i) => FATE[i][0], tone: (i) => FATE[i][1] }, wave: true }),
      col(
        codeBox(PY_TRANSFORM, 'python', 'transform.py'),
        output(OUT_TRANSFORM, { title: 'Output', tone: (i) => (i === 0 ? '' : 'keep') }),
      ),
    ),
  },
  {
    label: 'Load',
    title: 'Load: write the clean rows into a database',
    kind: 'Step',
    body: [
      '<strong>Load</strong> writes the clean rows into the destination. Here it is <strong>SQLite</strong>, a whole database in one file (<code>shop.db</code>) that ships with Python. In a company it would be PostgreSQL or a <strong>data warehouse</strong> (next lesson), but the code looks the same.',
      'First create the table with fixed column types and <code>id</code> as the <strong>primary key</strong> (one row per id, enforced by the database). Then <code>to_sql(…, if_exists="append")</code> adds the DataFrame’s rows to it. Reading it back proves the load worked: 4 rows.',
    ],
    example: { steps: [
      '<code>CREATE TABLE IF NOT EXISTS</code>: make the table only the first time; later runs skip it.',
      '<code>to_sql</code> sends 4 rows; <code>commit()</code> saves them to the file.',
      '<code>SELECT COUNT(*)</code> → <code>(4,)</code>: a tuple with one number, as sqlite3 returns rows.',
    ] },
    note: { title: 'Watch out', text: 'Plain “append” is not safe to run twice: step 6 shows the duplicate problem and the fix. The finished pipeline (Code panel) loads with an upsert instead of to_sql.' },
    plain: [
      { term: 'load', means: 'Write the clean rows into the place where they are kept and read.', everyday: 'Putting the chopped vegetables into labelled boxes in the fridge.', ai: 'Training scripts and apps read from the loaded table, not the raw files.' },
      { term: 'SQLite', means: 'A small database kept in one file, built into Python (module sqlite3).', everyday: 'A filing cabinet you can carry in your pocket.', ai: 'Perfect for learning and small projects; swap for PostgreSQL later.' },
      { term: 'primary key', means: 'A column whose value must be different in every row, so it names one row exactly.', everyday: 'A ticket number: two people can share a name, never a ticket.', ai: 'Stops the same example from being stored twice.' },
      { term: 'commit', means: 'Make the changes permanent in the database file.', everyday: 'Pressing “save” after editing a document.', ai: 'Without it, a crash loses the rows you just loaded.' },
    ],
    lines: span(code, '# 3. LOAD', 'stars INTEGER, updated_at'),
    facts: [
      { label: 'Destination', value: 'shop.db' },
      { label: 'Table', value: 'reviews' },
      { label: 'Rows loaded', value: '4', hot: true },
      { label: 'Key', value: 'id' },
    ],
    view: () => col(
      row(
        codeBox(PY_LOAD, 'python', 'load.py'),
        output(OUT_LOAD, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') }),
      ),
      table({ title: 'reviews', sub: 'shop.db', cols: ['id', 'product', 'text', 'stars', 'updated_at', 'label'],
        types: ['INTEGER', 'TEXT', 'TEXT', 'INTEGER', 'TEXT', 'INTEGER'], key: 0, rows: DAY1, wave: true }),
    ),
  },
  {
    label: 'ETL vs ELT',
    title: 'ELT: load first, transform inside the database',
    kind: 'Concept',
    body: [
      'In <strong>ETL</strong> you clean the data in Python <em>before</em> loading. In <strong>ELT</strong> you load the raw rows first, as they came, into a table like <code>raw_reviews</code>, and then transform them <em>inside the database</em> with SQL.',
      'Same result: the SQL on the right builds exactly the 4 clean rows that pandas built. <code>DISTINCT</code> drops the identical duplicate, <code>TRIM</code> and <code>LOWER</code> clean the text, <code>CASE WHEN</code> makes the label, <code>WHERE text IS NOT NULL</code> drops the empty review.',
      'ELT is the common choice with big cloud warehouses, which run SQL fast on huge tables. Its plus: the raw data is kept, so you can re-transform any time. Its minus: messy (or private) raw data sits in the database.',
    ],
    example: { title: 'Which one?', steps: [
      'Small data, heavy Python cleaning (text, images, PDFs) → <strong>ETL</strong> in pandas.',
      'Big tables in a warehouse, cleaning that SQL can do → <strong>ELT</strong>.',
      'Here both give 4 rows: ids 1, 2, 3, 5.',
    ] },
    note: { title: 'Tools', text: 'dbt is a popular ELT tool: you write each transform as a SELECT file and it builds the tables in order (named only; not installed here).' },
    plain: [
      { term: 'ELT', means: 'Extract, Load raw, then Transform inside the database with SQL.', everyday: 'Put all the shopping in the fridge first, wash things when you cook.', ai: 'Warehouse SQL builds feature tables from raw event logs.' },
      { term: 'raw table', means: 'A table that holds the data exactly as it arrived, mistakes and all.', everyday: 'The unopened post tray, before sorting.', ai: 'Lets you rebuild a training set when you change a cleaning rule.' },
      { term: 'CASE WHEN … THEN … ELSE … END', means: 'SQL’s if/else: picks a value per row from a test.', everyday: '“If 4 or 5 stars, write 1; otherwise write 0.”', ai: 'Builds labels and buckets right in SQL.' },
      { term: 'DISTINCT / TRIM', means: 'DISTINCT drops identical rows; TRIM removes spaces at both ends.', everyday: 'Crossing out a copied line; tidying a messy name.', ai: 'Basic text clean-up before data reaches a model.' },
    ],
    lines: span(code, '# 4. ELT', 'FROM raw_reviews'),
    facts: [
      { label: 'ETL', value: 'clean, then load' },
      { label: 'ELT', value: 'load, then clean in SQL', hot: true },
      { label: 'Raw rows kept', value: '6', hint: 'in raw_reviews' },
      { label: 'Clean rows', value: '4', hint: 'same as ETL' },
    ],
    view: () => col(
      chain([{ label: 'extract', w: 90 }, { label: 'transform · pandas', w: 170, tone: 'hot' }, { label: 'load', w: 70 }, { label: 'reviews', w: 100, tone: 'keep' }], 34, 'ETL'),
      chain([{ label: 'extract', w: 90 }, { label: 'load raw', w: 100 }, { label: 'raw_reviews', w: 120, tone: 'a' }, { label: 'transform · SQL', w: 150, tone: 'hot' }, { label: 'reviews', w: 100, tone: 'keep' }], 34, 'ELT'),
      row(
        query(SQL_ELT, 'SQL inside SQLite'),
        output(OUT_ELT, { title: 'Output', tone: (i) => (i === 0 ? 'a' : 'keep') }),
      ),
    ),
  },
  {
    label: 'Idempotent',
    title: 'Idempotent: running twice gives the same table',
    kind: 'Step',
    body: [
      'Pipelines get re-run: a job crashes half-way, someone presses “run” again, a scheduler retries. A step is <strong>idempotent</strong> when running it twice leaves the same result as running it once. Plain <code>INSERT</code> is not: the second run adds the same 4 rows again → 8 rows.',
      'The fix is an <strong>upsert</strong> (“update or insert”): <code>INSERT … ON CONFLICT(id) DO UPDATE</code>. A new id is inserted; an id already in the table is updated with the new values (<code>excluded</code> means “the row you just tried to insert”). Run it 2 or 20 times: 4 rows.',
      'The primary key is what makes this work. Without the upsert, a plain INSERT into the keyed table just crashes on the second run (last output line).',
    ],
    example: { steps: [
      'Run 1: table empty → all 4 ids are new → insert 4.',
      'Run 2, plain INSERT: 4 more rows → <strong>8</strong> (each review twice).',
      'Run 2, upsert: ids 1, 2, 3, 5 already exist → update in place → still <strong>4</strong>.',
    ] },
    note: { title: 'In AI', text: 'Doubled rows in a training set quietly over-weight some examples and can put the same example in both train and test. Idempotent loads prevent that by design.' },
    plain: [
      { term: 'idempotent', means: 'Doing it twice has the same effect as doing it once.', everyday: 'Pressing a lift button 5 times still calls one lift.', ai: 'Safe re-runs: no doubled training rows, no doubled embeddings.' },
      { term: 'upsert', means: 'Insert the row if its key is new, otherwise update the existing row.', everyday: 'A contacts app: a new name is added, a known name gets its number updated.', ai: 'Keeps one row per document or example, always the latest version.' },
      { term: 'ON CONFLICT(id) DO UPDATE', means: 'SQLite / PostgreSQL syntax for upsert: on a clash on id, update instead of failing.', everyday: '“If this seat is taken, swap the name on the ticket.”', ai: 'The standard way to load refreshed data into a keyed table.' },
      { term: 'excluded', means: 'Inside ON CONFLICT, the new row that could not be inserted.', everyday: 'The new form you were holding when you found the old one.', ai: 'Lets the newest text or label win.' },
    ],
    lines: span(code, '# 5. IDEMPOTENT', 'con.commit()'),
    facts: [
      { label: 'Plain INSERT × 2', value: '8 rows', hint: 'duplicates' },
      { label: 'Upsert × 2', value: '4 rows', hot: true },
      { label: 'Needs', value: 'a key (id)' },
    ],
    view: () => row(
      table({ title: 'plain INSERT, after run 2', sub: '8 rows', cols: ['id', 'text'],
        rows: [...DAY1, ...DAY1].map((r) => [r[0], r[2]]), rowTone: (i) => (i >= 4 ? 'drop' : ''), gapAfter: [3],
        caption: 'Run 2 added every review again.' }),
      col(
        query(SQL_UPSERT, 'Upsert'),
        table({ title: 'reviews (upsert), after run 2', sub: '4 rows', cols: ['id', 'text', 'label'], key: 0,
          rows: DAY1.map((r) => [r[0], r[2], r[5]]), rowTone: () => 'keep' }),
        output(OUT_IDEM, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Incremental',
    title: 'Incremental load: only what changed since last time',
    kind: 'Step',
    body: [
      'Re-reading and re-loading <em>everything</em> every night is fine for 6 rows, not for 60 million. An <strong>incremental load</strong> picks only the rows that are new or changed since the last run.',
      'The trick is a <strong>watermark</strong>: the newest <code>updated_at</code> already in the table, <code>MAX(updated_at)</code>. Next run, keep only source rows with a later time. Day 2’s export has 4 rows; just 2 are after the watermark: review 2 was edited and review 6 is new. The upsert updates 2 and inserts 6.',
      'Re-running day 1 again finds <strong>0</strong> new rows and stops early. Incremental + upsert together make the nightly run both fast and safe.',
    ],
    example: { steps: [
      'Watermark after day 1 = <code>2026-12-01 13:05</code>.',
      'Row 1: <code>12-01 09:10</code> &gt; watermark? No. Row 2: <code>12-02 08:20</code>? Yes.',
      'Rows 2 and 6 pass → upsert → table goes from 4 to <strong>5</strong> rows; review 2 now has 3 stars.',
      'New watermark = <code>2026-12-02 09:15</code>, ready for day 3.',
    ] },
    note: { title: 'Watch out', text: 'The watermark only works if the source really updates updated_at on every change, and times are compared in one format (here ISO text: year-month-day hour:minute sorts correctly). Deleted rows are not seen at all: that needs a full reload or a “deleted” flag.' },
    plain: [
      { term: 'incremental load', means: 'Load only the rows that are new or changed since the last run.', everyday: 'Reading only the new messages, not the whole chat history.', ai: 'Adds today’s new tickets to a training set without rebuilding it.' },
      { term: 'watermark', means: 'A saved “how far we got” value, usually the latest timestamp already loaded.', everyday: 'A bookmark in a book.', ai: 'Lets a RAG ingester re-embed only documents edited since the last run.' },
      { term: 'updated_at', means: 'A column holding the time a row was last created or changed.', everyday: 'The “last edited” date on a shared document.', ai: 'The key to finding fresh data cheaply.' },
      { term: 'MAX()', means: 'SQL function giving the largest value in a column.', everyday: 'The latest date on a pile of receipts.', ai: 'One quick query finds the watermark.' },
    ],
    lines: [...span(code, '# 6. INCREMENTAL', 'return con.execute(sql)'), ...span(code, '    if wm:', 'log.info("after watermark')],
    facts: [
      { label: 'Watermark', value: '12-01 13:05' },
      { label: 'Source rows', value: '4' },
      { label: 'After watermark', value: '2', hint: 'ids 2, 6', hot: true },
      { label: 'Table', value: '4 → 5 rows' },
    ],
    view: () => col(
      callout(`watermark = <code>SELECT MAX(updated_at) FROM reviews</code> = <strong>${WM1}</strong>`),
      row(
        table({ title: 'reviews_web.csv · day 2', sub: '4 rows', cols: ['id', 'text', 'updated_at'],
          rows: DAY2_SRC.map((r) => [r[0], r[1].trim(), r[2]]),
          rowTone: (i) => (DAY2_SRC[i][2] > WM1 ? 'keep' : 'drop'), colTone: (j) => (j === 2 ? 'hot' : ''),
          check: { head: '> watermark?', cell: (i) => (DAY2_SRC[i][2] > WM1 ? '✓' : '✗'), tone: (i) => (DAY2_SRC[i][2] > WM1 ? 'keep' : 'drop') } }),
        arrow('upsert 2'),
        table({ title: 'reviews', sub: 'now 5 rows', cols: ['id', 'text', 'stars'], key: 0, rows: DAY2,
          rowTone: (i) => (DAY2[i][0] === 2 ? 'hot' : DAY2[i][0] === 6 ? 'keep' : ''),
          caption: 'id 2 updated · id 6 new' }),
      ),
      row(
        output(OUT_DAY2, { title: '$ python3 pipeline.py  · day 2', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : '') }),
        output(OUT_RERUN, { title: 'day 1 again', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Validate',
    title: 'Validate: check the batch, fail loudly',
    kind: 'Step',
    body: [
      'A pipeline that loads bad data <em>quietly</em> is worse than one that stops. So before loading, run <strong>validation checks</strong>: rules every clean batch must pass. Ours: no duplicate ids, stars between 1 and 5, no empty text.',
      'If any rule fails, <code>validate</code> raises a <code>ValueError</code> listing every problem. The run stops <strong>before</strong> <code>load</code>, logs <code>ERROR</code> and exits with <strong>code 1</strong>. Exit code 0 means success; anything else tells the scheduler (and you) that the run failed.',
      'On day 3 a review arrives with 50 stars (a bug in the app). The run fails, and the table keeps its 5 good rows.',
    ],
    example: { steps: [
      'Day 3: 1 new row after the watermark: id 7, “fast screen”, stars 50.',
      'Check “stars between 1 and 5”: 50 → fail. Other checks pass.',
      'ValueError → <code>sys.exit(1)</code>: nothing loaded, table still <strong>5</strong> rows.',
      'You fix the app, re-run: the row loads (the watermark has not moved).',
    ] },
    note: { title: 'In AI', text: 'Checks like “label only 0 or 1”, “text not empty”, “row count not 90% lower than yesterday” catch broken data before it trains a broken model. Great Expectations and pandera are libraries for this (named only).' },
    plain: [
      { term: 'validation check', means: 'A rule each batch must pass before it is loaded.', everyday: 'A factory inspector rejecting a box of bad parts.', ai: 'Stops broken labels or empty texts reaching training.' },
      { term: 'fail loudly', means: 'Stop with a clear error instead of carrying on with bad data.', everyday: 'A smoke alarm that rings, rather than one that only blinks.', ai: 'A failed run is fixable; a silently bad model is not noticed for weeks.' },
      { term: 'raise ValueError', means: 'Python’s way to stop with an error and a message.', everyday: 'Pulling the emergency stop cord.', ai: 'Your pipeline’s guard, right before the load.' },
      { term: 'exit code', means: 'A number a program returns when it ends: 0 = success, anything else = failed. $? shows the last one in the shell.', everyday: 'A thumbs-up or thumbs-down at the end of a job.', ai: 'Schedulers read it to retry or alert you.' },
    ],
    lines: [...span(code, '# 7. VALIDATE', 'raise ValueError'), ...span(code, '    except Exception as e:', 'sys.exit(1)')],
    facts: [
      { label: 'Checks', value: '3' },
      { label: 'Day 3 batch', value: '1 row', hint: 'stars 50' },
      { label: 'Result', value: 'FAILED · exit 1', hot: true },
      { label: 'Table', value: 'still 5 rows' },
    ],
    view: () => row(
      codeBox(PY_VALIDATE, 'python', 'validate'),
      col(
        table({ title: 'day 3 batch', sub: 'after transform', cols: ['id', 'text', 'stars'], rows: [[7, 'fast screen', 50]],
          cellTone: (_, j) => (j === 2 ? 'drop' : ''), check: { head: '1 ≤ stars ≤ 5 ?', cell: () => '50 ✗', tone: () => 'drop' } }),
        output(OUT_DAY3, { title: 'Terminal', tone: (i) => (i === 4 || i === 6 ? 'drop' : i === 8 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Logs & retries',
    title: 'Logging and retries: see what happened, survive blips',
    kind: 'Step',
    body: [
      'A pipeline runs at 2 am with nobody watching. <strong>Logging</strong> writes one line per event, with the time and a level: <code>INFO</code> for normal progress, <code>WARNING</code> for trouble it handled, <code>ERROR</code> for a failure. The next morning the log tells you what happened.',
      'APIs fail for a moment all the time: a timeout, a busy server. A <strong>retry</strong> tries again; <strong>backoff</strong> waits longer each time (1 s, 2 s, 4 s), so a struggling server gets room to recover. After the last try it gives up and re-raises the error: it still fails loudly.',
      'Below, a fake app API fails twice with a timeout, then answers. The log shows the real waits: 17 → 18 → 20 seconds.',
    ],
    example: { steps: [
      'Try 1: timeout → wait 2⁰ = 1 s.',
      'Try 2: timeout → wait 2¹ = 2 s.',
      'Try 3: works → 2 rows. Total delay 3 s instead of a failed night.',
    ] },
    note: { title: 'Watch out', text: 'Retry only errors that can pass (timeouts, connection drops). A bad file or a failed validation will fail again: retrying it just wastes time. Retrying is also why the load must be idempotent.' },
    plain: [
      { term: 'log / log level', means: 'A time-stamped line per event; the level (INFO, WARNING, ERROR) says how serious it is.', everyday: 'A ship’s logbook: time, what happened, how bad.', ai: 'Shows how many rows fed the model each night.' },
      { term: 'retry', means: 'Running a failed step again, a fixed number of times.', everyday: 'Re-dialling when the line is busy.', ai: 'Model and embedding APIs hit rate limits and timeouts: retries are standard.' },
      { term: 'exponential backoff (2 ** n)', means: 'Waiting 1, 2, 4, 8 … seconds: the wait doubles each try. 2 ** n is 2 to the power n.', everyday: 'Knocking, then waiting longer each time before knocking again.', ai: 'The usual answer to “429 Too Many Requests” from an LLM API.' },
    ],
    lines: [...span(code, '# 8. RETRY', 'time.sleep(wait)'), ...span(code, '    logging.basicConfig', 'datefmt=')],
    facts: [
      { label: 'Tries', value: '3 of 4' },
      { label: 'Waits', value: '1 s, 2 s' },
      { label: 'Result', value: '2 rows', hot: true },
      { label: 'Levels', value: 'INFO · WARNING · ERROR' },
    ],
    view: () => row(
      codeBox(PY_RETRY, 'python', 'retry'),
      col(
        table({ title: 'what happened', cols: ['try', 'result', 'then wait'],
          rows: [[1, 'timeout', '1 s'], [2, 'timeout', '2 s'], [3, '2 rows', '—']], rowTone: (i) => (i < 2 ? 'drop' : 'keep') }),
        output(OUT_RETRY, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'a' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Schedule & DAG',
    title: 'Scheduling and the DAG of tasks',
    kind: 'Concept',
    body: [
      'A pipeline that runs only when you remember is not a pipeline. <strong>cron</strong>, built into Linux and macOS, runs a command on a timetable. <code>0 2 * * *</code> means minute 0, hour 2, every day, every month, every weekday: 02:00 every night. Running in chunks on a timetable like this is called <strong>batch</strong> processing.',
      'Bigger pipelines have many tasks with an order: transform needs both extracts, load needs validate. Drawn as boxes and arrows with no loops, that is a <strong>DAG</strong> (directed acyclic graph). Python’s <code>graphlib</code> turns it into a safe run order, as the output shows.',
      'The other style is <strong>streaming</strong>: handle each review the moment it arrives (Kafka is the classic tool). Streaming is for seconds-fresh needs like fraud alerts; most AI training data is fine in nightly batches.',
    ],
    example: { title: 'Read the run order', steps: [
      'extract_web and extract_app wait for nothing → they run first (they could even run at the same time).',
      'transform waits for both → 3rd. Then validate → 4th, load → 5th.',
      'export_train and embed_docs both only need load → 6th and 7th.',
    ] },
    note: { title: 'Tools', text: 'Airflow, Prefect and Dagster are orchestrators: you declare the DAG, they schedule it, retry failed tasks, and show a dashboard. dbt runs SQL (ELT) DAGs. All named only; not installed here. cron with a log file is enough to start.' },
    plain: [
      { term: 'cron (0 2 * * *)', means: 'A scheduler; the 5 fields are minute, hour, day of month, month, weekday; * means “every”.', everyday: 'An alarm clock set for 2:00 every night.', ai: 'Runs the nightly data refresh before the morning retrain.' },
      { term: 'batch vs streaming', means: 'Batch: process a pile of rows on a timetable. Streaming: process each row as it arrives.', everyday: 'Batch: emptying the letterbox once a day. Streaming: answering each phone call.', ai: 'Training data: batch. Live fraud or moderation: streaming.' },
      { term: 'DAG', means: 'Directed acyclic graph: tasks (boxes) with arrows saying “runs after”, and no loops.', everyday: 'A recipe: boil water before adding pasta; never back to the start.', ai: 'How Airflow and Prefect describe data and training pipelines.' },
      { term: 'topological order', means: 'An order of the tasks where every task comes after everything it waits for.', everyday: 'Socks before shoes, shirt before jacket.', ai: 'The order a scheduler runs pipeline tasks in.' },
    ],
    lines: span(code, '# 10. SCHEDULE', '# 0 2 * * *'),
    facts: [
      { label: 'When', value: '0 2 * * *', hint: '02:00 daily', hot: true },
      { label: 'Tasks', value: '7' },
      { label: 'Style', value: 'batch' },
      { label: 'First', value: 'extract_web, extract_app' },
    ],
    view: () => col(
      row(
        dagFlow(),
        output(OUT_DAG, { title: 'Output', tone: (i) => (i < 2 ? 'a' : i < 5 ? 'hot' : 'keep') }),
      ),
      row(
        codeBox(PY_DAG, 'python', 'dag.py'),
        col(
          output('0 2 * * * cd ~/shop && python3 pipeline.py', { title: 'crontab line' }),
          table({ title: 'the 5 time fields', cols: ['minute', 'hour', 'day', 'month', 'weekday'], rows: [['0', '2', '*', '*', '*']],
            colTone: (j) => (j < 2 ? 'hot' : ''), caption: '= at 02:00, every day' }),
        ),
      ),
    ),
  },
  {
    label: 'Feeds AI',
    title: 'Pipelines that feed AI',
    kind: 'Why it matters',
    body: [
      '<strong>Training data refresh</strong>: the last task of our pipeline, <code>export_train</code>, writes the clean table to <code>train.jsonl</code> (one JSON example per line), the format most training scripts and fine-tuning APIs read. After day 2 it holds 5 examples, including the edited review 2, now labelled 0.',
      '<strong>RAG ingestion</strong> is the same pipeline shape for documents: extract (read the files) → <strong>chunk</strong> (cut into small overlapping pieces) → <strong>embed</strong> (turn each piece into numbers with an embedding model) → load into a <strong>vector store</strong>. It is incremental too: a hash (fingerprint) of each file shows whether it changed, so unchanged files are skipped and not re-embedded (embedding costs money).',
      'The code on the right runs the chunk and skip steps for real. The embed and store steps need a model and a vector database, so they are only named here.',
    ] ,
    example: { title: 'Chunk refunds.md (size 6, overlap 2)', steps: [
      '13 words. Step = 6 − 2 = 4, so chunks start at words 0, 4, 8.',
      'Chunk 0: words 0–5; chunk 1: words 4–9; chunk 2: words 8–12. Neighbours share 2 words, so no sentence is cut off alone.',
      'shipping.md has the same hash as last run (35bbffb3) → skipped: 0 embedding calls.',
    ] },
    note: { title: 'In AI', text: 'Real RAG ingestion uses chunks of a few hundred tokens, an embedding model, and a vector store such as Chroma, FAISS or pgvector. The pipeline ideas stay the same: incremental, idempotent (upsert chunks by id like refunds.md#0), validated, logged, scheduled.' },
    plain: [
      { term: 'JSONL', means: 'JSON Lines: a text file with one JSON object per line.', everyday: 'A stack of index cards, one example per card.', ai: 'The usual file format for training and fine-tuning data.' },
      { term: 'chunk (size, overlap)', means: 'A small piece of a document; overlap = words shared with the next piece.', everyday: 'Cutting a long article into paragraphs that each repeat the last line of the one before.', ai: 'RAG retrieves chunks, not whole files, so answers stay focused.' },
      { term: 'hash (sha256)', means: 'A short fingerprint computed from content; any change gives a different hash.', everyday: 'A seal on an envelope: unbroken means unchanged.', ai: 'Skips re-embedding files that did not change.' },
      { term: 'embed / vector store', means: 'Embed: turn text into a list of numbers for its meaning. Vector store: a database that finds the nearest ones.', everyday: 'Pinning each paragraph on a map of meaning, then looking up the nearest pins.', ai: 'The retrieval half of every RAG chatbot.' },
    ],
    lines: span(code, '# 9. FEED AI', 'f.write('),
    facts: [
      { label: 'train.jsonl', value: '5 examples', hint: 'after day 2' },
      { label: 'refunds.md', value: '3 chunks', hot: true },
      { label: 'shipping.md', value: 'skipped', hint: 'same hash' },
      { label: 'Embed + store', value: 'not run here' },
    ],
    view: () => row(
      col(
        chain([{ label: 'docs', w: 54 }, { label: 'changed?', w: 92, tone: 'hot' }, { label: 'chunk', w: 62, tone: 'hot' },
          { label: 'embed', w: 62, dim: true }, { label: 'store', w: 62, dim: true }], 20, 'RAG ingestion · faded = not run here'),
        output(OUT_TRAIN, { title: 'train.jsonl · after day 2', tone: (i) => (i === 1 ? 'hot' : i === 4 ? 'keep' : '') }),
      ),
      col(
        codeBox(PY_CHUNK, 'python', 'ingest.py'),
        output(OUT_CHUNK, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 0 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about data pipelines',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Data engineering and ML engineering interviews almost always ask 3 (idempotency) and 4 (incremental loads); 9 (batch vs streaming) is the usual system-design follow-up.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When you design a pipeline out loud, say what happens on a rerun and on a failure halfway. Most designs that look fine break there.' },
    view: () => row(col(...ETL_QA.slice(0, 5)), col(...ETL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise yourself before you look at the answers. They use sqlite3 in memory, pandas and graphlib, all offline; the output under the code is the script’s real output.',
      'Exercises 1 and 5 are both about reruns: an upsert keeps 3 rows after two loads, and replacing a day’s partition leaves the corrected 3, not 2 + 3.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add a validation step to practice 5 that refuses a day with 0 rows, and a log line with the row count per day, then backfill three days in one loop.' },
    lines: span(code, '# 11. practice', 'print("P5"'),
    view: () => row(
      col(...ETL_PRACTICE_CARDS),
      col(
        codeBox(ETL_PY_PRACTICE, 'python', 'practice.py'),
        output(ETL_OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 0 ? 'keep' : '') }),
      ),
    ),
  },
  ],
};

