// 04 · Data Warehousing: the app database (OLTP) vs the warehouse (OLAP), why
// the warehouse is a separate copy, fact tables and grain, dimension tables,
// the star schema, rollups, slowly changing dimensions (type 1 vs type 2),
// row vs column storage and Parquet, partitioning, lake vs warehouse vs
// lakehouse, and how AI teams use the warehouse (point-in-time training sets).
//
// One small shop runs through the lesson: app.db (the app's own database) and
// shop_dw.db (the warehouse built from it). Every output below was printed by
// sqlite3 3.43.2 or the DuckDB 0.10.0 command line on this Mac (run, not typed).
// pyarrow is not installed, so Parquet files are written and read by DuckDB.
// The Interview and Practice steps were added later; the practice queries ran
// in sqlite 3.45 through Python 3.13's sqlite3 module.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, cells, code as codeBox, col, graph, output, query, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
/** fact_sales: one row per product per order (order_id, date_key, customer_key, product_key, qty, amount). */
type Sale = [order: number, date: number, cust: number, prod: number, qty: number, amount: number];
const FACT: Sale[] = [
  [1001, 20260105, 1, 1, 1, 300], [1001, 20260105, 1, 2, 2, 100], [1002, 20260112, 2, 3, 3, 45],
  [1003, 20260120, 3, 1, 1, 300], [1004, 20260203, 2, 2, 1, 50], [1005, 20260210, 4, 4, 4, 32],
  [1005, 20260210, 4, 3, 1, 15], [1006, 20260218, 1, 4, 2, 16], [1007, 20260302, 3, 3, 2, 30],
  [1008, 20260309, 2, 1, 1, 300], [1009, 20260316, 4, 2, 1, 50], [1010, 20260323, 1, 3, 1, 15],
];
const FACT_COLS = ['order_id', 'date_key', 'customer_key', 'product_key', 'qty', 'amount'];
/** Orders 1001 and 1005 have two product lines each. */
const twoLine = (o: number) => o === 1001 || o === 1005;

const CUSTOMERS: (string | number)[][] = [[1, 'C-17', 'Ali', 'Lahore'], [2, 'C-23', 'Sara', 'Karachi'], [3, 'C-31', 'John', 'London'], [4, 'C-42', 'Mei', 'Lahore']];
const PRODUCTS: (string | number)[][] = [[1, 'P-1', 'Phone', 'Electronics'], [2, 'P-2', 'Headphones', 'Electronics'], [3, 'P-3', 'T-shirt', 'Clothing'], [4, 'P-4', 'Mug', 'Home']];
const DATES: (string | number)[][] = [
  [20260105, '2026-01-05', '2026-01', 'Q1', 'Mon'], [20260112, '2026-01-12', '2026-01', 'Q1', 'Mon'], [20260120, '2026-01-20', '2026-01', 'Q1', 'Tue'],
  [20260203, '2026-02-03', '2026-02', 'Q1', 'Tue'], [20260210, '2026-02-10', '2026-02', 'Q1', 'Tue'], [20260218, '2026-02-18', '2026-02', 'Q1', 'Wed'],
  [20260302, '2026-03-02', '2026-03', 'Q1', 'Mon'], [20260309, '2026-03-09', '2026-03', 'Q1', 'Mon'], [20260316, '2026-03-16', '2026-03', 'Q1', 'Mon'],
  [20260323, '2026-03-23', '2026-03', 'Q1', 'Mon'], [20260406, '2026-04-06', '2026-04', 'Q2', 'Mon'],
];
const monthTone = (m: string): Tone => (m === '2026-01' ? 'a' : m === '2026-02' ? 'b' : m === '2026-03' ? 'keep' : '');

// ---------------------------------------------------------------- snippets (each one was run)
const SQL_OLTP = `SELECT * FROM orders WHERE id = 1009;
UPDATE orders SET status = 'delivered'
WHERE id = 1009;`;

const SQL_OLAP = `SELECT substr(created_at, 1, 7) AS month,
       SUM(total) AS revenue
FROM orders GROUP BY month;`;

const SQL_DIMS = `CREATE TABLE dim_customer (
  customer_key INTEGER PRIMARY KEY,  -- warehouse key
  customer_id  TEXT,                 -- the app's id
  name TEXT, city TEXT,
  valid_from TEXT, valid_to TEXT, is_current INTEGER
);
CREATE TABLE dim_product (product_key INTEGER PRIMARY KEY,
  product_id TEXT, name TEXT, category TEXT);
CREATE TABLE dim_date (date_key INTEGER PRIMARY KEY,
  date TEXT, month TEXT, quarter TEXT, weekday TEXT);
-- INSERT … 4 customers, 4 products, 11 dates (step 4)`;

const SQL_FACT = `CREATE TABLE fact_sales (
  order_id     INTEGER,
  date_key     INTEGER,
  customer_key INTEGER,
  product_key  INTEGER,
  qty          INTEGER,
  amount       INTEGER
);`;

const SQL_LOAD = `ATTACH 'app.db' AS app;
INSERT INTO fact_sales
SELECT i.order_id,
       CAST(strftime('%Y%m%d', o.created_at) AS INTEGER),
       c.customer_key, p.product_key, i.qty, i.qty * i.price
FROM app.order_items i
JOIN app.orders o   ON o.id = i.order_id
JOIN dim_customer c ON c.customer_id = o.customer_id
                   AND c.is_current = 1
JOIN dim_product p  ON p.product_id = i.product_id;
SELECT changes() AS rows_loaded;`;

const SQL_GRAIN = `SELECT COUNT(*) AS lines,
  COUNT(DISTINCT order_id) AS orders,
  SUM(amount) AS revenue
FROM fact_sales;`;

const SQL_WRONG = `SELECT SUM(o.total) AS revenue
FROM order_items i
JOIN orders o ON o.id = i.order_id;`;

const SQL_STAR = `SELECT d.month, p.category, SUM(f.amount) AS revenue
FROM fact_sales f
JOIN dim_date d    ON d.date_key = f.date_key
JOIN dim_product p ON p.product_key = f.product_key
GROUP BY d.month, p.category
ORDER BY d.month, revenue DESC;`;

const SQL_ROLLUP = `SELECT d.month, p.category, SUM(f.amount) AS revenue
FROM fact_sales f
JOIN dim_date d    ON d.date_key = f.date_key
JOIN dim_product p ON p.product_key = f.product_key
GROUP BY ROLLUP (d.month, p.category)
ORDER BY d.month NULLS LAST, p.category NULLS LAST;`;

const SQL_SCD1 = `UPDATE dim_customer SET city = 'Karachi'
WHERE customer_id = 'C-17';
INSERT INTO fact_sales
VALUES (1011, 20260406, 1, 1, 1, 300);`;

const SQL_SCD2 = `UPDATE dim_customer
SET valid_to = '2026-03-31', is_current = 0
WHERE customer_id = 'C-17' AND is_current = 1;
INSERT INTO dim_customer VALUES (5, 'C-17', 'Ali',
  'Karachi', '2026-04-01', NULL, 1);
INSERT INTO fact_sales
VALUES (1011, 20260406, 5, 1, 1, 300);`;

const SQL_SCD_CHECK = `SELECT customer_key AS key, city, valid_from, valid_to, is_current
FROM dim_customer WHERE customer_id = 'C-17';
SELECT c.city, SUM(f.amount) AS revenue
FROM fact_sales f
JOIN dim_customer c ON c.customer_key = f.customer_key
GROUP BY c.city ORDER BY revenue DESC;`;

const SQL_BIG = `CREATE TABLE sales AS            -- 1,000,000 made-up rows
SELECT i AS sale_id,
       DATE '2026-01-01' + (i % 90)::INT AS day,
       i % 5000 + 1 AS customer_key,
       i % 4 + 1 AS product_key,
       i % 3 + 1 AS qty,
       (i % 3 + 1) * list_extract([300, 50, 15, 8], i % 4 + 1) AS amount
FROM range(1000000) t(i);`;

const SQL_PARQUET = `COPY sales TO 'sales.csv' (HEADER);
COPY sales TO 'sales.parquet' (FORMAT PARQUET);
SELECT path_in_schema AS column, SUM(total_compressed_size) AS bytes
FROM parquet_metadata('sales.parquet') GROUP BY 1 ORDER BY 2 DESC;`;

const SQL_PART = `SET threads = 1;  -- one file per folder
COPY (SELECT *, strftime(day, '%Y-%m') AS month FROM sales)
TO 'sales_by_month' (FORMAT PARQUET, PARTITION_BY (month));
SELECT COUNT(*) AS rows, SUM(amount) AS revenue
FROM read_parquet('sales_by_month/*/*.parquet', hive_partitioning = true)
WHERE month = '2026-02';`;

const SQL_TRAIN = `SELECT c.customer_id,
  COUNT(DISTINCT CASE WHEN f.date_key < 20260215
        THEN f.order_id END) AS orders_before,
  SUM(CASE WHEN f.date_key < 20260215
      THEN f.amount ELSE 0 END) AS spend_before,
  SUM(CASE WHEN f.date_key >= 20260215
      THEN f.amount ELSE 0 END) AS spend_after
FROM dim_customer c
JOIN fact_sales f ON f.customer_key = c.customer_key
GROUP BY c.customer_id;`;

// ---------------------------------------------------------------- outputs (real)
const OUT_OLTP = `id    customer_id  created_at        status   total
----  -----------  ----------------  -------  -----
1009  C-42         2026-03-16 12:44  shipped  50

QUERY PLAN
\`--SEARCH orders USING INTEGER PRIMARY KEY (rowid=?)`;

const OUT_OLAP = `month    revenue
-------  -------
2026-01  745
2026-02  113
2026-03  395

QUERY PLAN
|--SCAN orders
\`--USE TEMP B-TREE FOR GROUP BY`;

const OUT_LOAD = `rows_loaded
-----------
12`;

const OUT_GRAIN = `lines  orders  revenue
-----  ------  -------
12     10      1253`;

const OUT_WRONG = `revenue
-------
1700`;

const OUT_STAR = `month    category     revenue
-------  -----------  -------
2026-01  Electronics  700
2026-01  Clothing     45
2026-02  Electronics  50
2026-02  Home         48
2026-02  Clothing     15
2026-03  Electronics  350
2026-03  Clothing     45`;

const OUT_ROLLUP = `month    category     revenue
-------  -----------  -------
2026-01  Clothing     45
2026-01  Electronics  700
2026-01  NULL         745
2026-02  Clothing     15
2026-02  Electronics  50
2026-02  Home         48
2026-02  NULL         113
2026-03  Clothing     45
2026-03  Electronics  350
2026-03  NULL         395
NULL     NULL         1253`;

const OUT_SQLITE_ROLLUP = `Error: in prepare, no such function: ROLLUP`;

const OUT_SCD1 = `key  city     valid_from  valid_to  is_current
---  -------  ----------  --------  ----------
1    Karachi  2026-01-01  NULL      1

city     revenue
-------  -------
Karachi  1126
London   330
Lahore   97`;

const OUT_SCD2 = `key  city     valid_from  valid_to    is_current
---  -------  ----------  ----------  ----------
1    Lahore   2026-01-01  2026-03-31  0
5    Karachi  2026-04-01  NULL        1

city     revenue
-------  -------
Karachi  695
Lahore   528
London   330`;

const OUT_SIZES = `$ wc -c sales.csv sales.parquet
 30000871 sales.csv
 7948183 sales.parquet
 37949054 total`;

const OUT_META = `column        bytes
------------  -------
sale_id       4003118
customer_key  2593041
amount        381782
product_key   377591
qty           377099
day           210932`;

const OUT_EXPLAIN = `│       PARQUET_SCAN        │
│   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─   │
│           amount          │
│   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─   │
│        EC: 1000000        │`;

const OUT_TREE = `$ wc -c sales_by_month/*/*.parquet
 2751906 sales_by_month/month=2026-01/data_0.parquet
 2504475 sales_by_month/month=2026-02/data_0.parquet
 2751160 sales_by_month/month=2026-03/data_0.parquet
 8007541 total`;

const OUT_PART = `rows    revenue
------  --------
311108  59449527`;

const OUT_PART_PLAN = `│       READ_PARQUET        │
│   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─   │
│           amount          │
│   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─   │
│  File Filters: (month =   │
│         '2026-02')        │`;

const OUT_TRAIN = `customer_id  orders_before  spend_before  spend_after
-----------  -------------  ------------  -----------
C-17         1              400           31
C-23         2              95            300
C-31         1              300           30
C-42         1              47            50`;

// ---------------------------------------------------------------- code panel
// The whole lesson as one SQL file; each step lights up its own block(s).
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const DW_QA = [
  card('1. OLTP vs OLAP?', 'OLTP is the app’s own database: many small reads and writes of single rows, kept consistent. OLAP is for analysis: few, big queries that scan and sum millions of rows. Running heavy reports on the app database slows the app, so the warehouse is a separate copy (step 1).'),
  card('2. What is the grain of a fact table, and why say it first?', 'What one row means, such as one product line per order. Mixing grains double-counts: summing an order total across its lines gave the wrong revenue. In practice 1 there are 6 lines but 5 orders (step 3).'),
  card('3. Facts vs dimensions?', 'Facts are the events you measure, with numbers to add up (qty, amount) and keys; dimensions describe the who, what, when and where (customer, product, date) with text you filter and group by (steps 3 and 4).'),
  card('4. Star schema or normalised tables?', 'A star schema has one fact table joined directly to flat dimension tables: few joins, easy for analysts, fast in column stores. The app database stays normalised to avoid repeated data on writes. A snowflake splits dimensions further and costs more joins (step 5).'),
  card('5. What are slowly changing dimensions?', 'How to record a change such as a customer moving city. Type 1 overwrites and loses history; type 2 closes the old row and adds a new one with valid_from and valid_to, so old sales keep the old city (step 7, practice 4).'),
  card('6. Why are warehouses column stores?', 'An analytical query reads a few columns of many rows. Storing each column together lets the engine read only those columns and compress them well, since one column holds similar values. Parquet is the same idea as a file (step 8).'),
  card('7. What does partitioning buy you?', 'Data split into folders or blocks by a column such as month, so a query with a filter on that column skips every other partition. Choose a column you filter on often, with not too many small partitions (step 9).'),
  card('8. Data lake, warehouse or lakehouse?', 'A lake stores raw files of any kind cheaply; a warehouse stores cleaned tables with a schema for fast SQL; a lakehouse puts table formats (Delta, Iceberg) on lake files to get warehouse features on cheap storage (step 10).'),
  card('9. Write a running total and a top-1-per-group query.', 'Window functions: SUM(x) OVER (ORDER BY month) for the running total, and ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC) = 1 for the best seller per category (practice 3 and 5).'),
  card('10. How do you build a training set from a warehouse without leakage?', 'Pick a cutoff date per example; compute features only from data before it and the label from data after it (point-in-time correctness). Type 2 dimensions let you join the values as they were then (step 11).'),
];

const DW_PRACTICE_CARDS = [
  card('1. Grain', 'Count lines and distinct orders in fact_sales. Why do they differ?'),
  card('2. Star query', 'Join fact_sales to dim_product and sum revenue per category, biggest first.'),
  card('3. Running total', 'Sum revenue per month and add a running total with a window function.'),
  card('4. Type 2 lookup', 'Find the city customer C-17 lived in on 2026-02-15 using valid_from and valid_to.'),
  card('5. Best seller', 'Use ROW_NUMBER to find the product with the most revenue in each category.'),
  card('6. Say it out loud', 'Explain why a churn model trained on today’s customer table, instead of the table as it was on each customer’s cutoff date, can look great and fail in production.', 'keep'),
];

const DW_SQL_PRACTICE = `-- setup: a tiny star schema
CREATE TABLE dim_product (product_key INT, name TEXT, category TEXT);
INSERT INTO dim_product VALUES (1,'Phone','Electronics'), (2,'Headphones','Electronics'),
  (3,'T-shirt','Clothing'), (4,'Jeans','Clothing');
CREATE TABLE dim_customer (customer_key INT, customer_id TEXT, city TEXT,
  valid_from TEXT, valid_to TEXT);
INSERT INTO dim_customer VALUES (1,'C-17','Lahore','2025-01-01','2026-02-01'),
  (2,'C-17','Karachi','2026-02-01','9999-12-31'), (3,'C-23','London','2025-01-01','9999-12-31');
CREATE TABLE fact_sales (order_id INT, day TEXT, customer_key INT,
  product_key INT, amount INT);
INSERT INTO fact_sales VALUES (1,'2026-01-05',1,1,300), (1,'2026-01-05',1,2,100),
  (2,'2026-01-20',3,3,45), (3,'2026-02-03',2,4,60), (4,'2026-02-10',3,1,300),
  (5,'2026-03-01',2,3,45);

-- P1 grain: lines vs orders
SELECT COUNT(*) AS lines, COUNT(DISTINCT order_id) AS orders FROM fact_sales;

-- P2 star query: revenue per category
SELECT p.category, SUM(f.amount) AS revenue
FROM fact_sales f JOIN dim_product p USING (product_key)
GROUP BY p.category ORDER BY revenue DESC;

-- P3 window: running revenue by month
SELECT substr(day, 1, 7) AS month, SUM(amount) AS revenue,
       SUM(SUM(amount)) OVER (ORDER BY substr(day, 1, 7)) AS running
FROM fact_sales GROUP BY month;

-- P4 type 2 lookup: where did C-17 live on 2026-02-15?
SELECT city FROM dim_customer
WHERE customer_id = 'C-17'
  AND valid_from <= '2026-02-15' AND '2026-02-15' < valid_to;

-- P5 best seller in each category
SELECT category, name, revenue FROM (
  SELECT p.category, p.name, SUM(f.amount) AS revenue,
         ROW_NUMBER() OVER (PARTITION BY p.category
                            ORDER BY SUM(f.amount) DESC) AS rn
  FROM fact_sales f JOIN dim_product p USING (product_key)
  GROUP BY p.category, p.name)
WHERE rn = 1 ORDER BY category;`;
const DW_OUT_PRACTICE = `-- sqlite 3.45.1
P1 lines | orders
   6 | 5
P2 category | revenue
   Electronics | 700
   Clothing | 150
P3 month | revenue | running
   2026-01 | 445 | 445
   2026-02 | 360 | 805
   2026-03 | 45 | 850
P4 city
   Karachi
P5 category | name | revenue
   Clothing | T-shirt | 90
   Electronics | Phone | 600`;

const parts: [string, string][] = [
  ['-- 1. app database (OLTP), sqlite3 app.db: one order at a time\n--    and one report over every order', `${SQL_OLTP}\n\n${SQL_OLAP}`],
  ['-- 2. the warehouse, sqlite3 shop_dw.db: dimension tables', SQL_DIMS],
  ['-- 3. the fact table: one row per product per order', SQL_FACT],
  ['-- 4. load a copy from the app database', SQL_LOAD],
  ['-- 5. check the grain (and the wrong-grain sum, in app.db)', `${SQL_GRAIN}\n\n${SQL_WRONG}`],
  ['-- 6. star query: facts joined to their dimensions', SQL_STAR],
  ['-- 7. rollups: subtotals in one query (duckdb, same tables)', SQL_ROLLUP],
  ['-- 8. a customer moves: type 1 (overwrite) or type 2 (new row)', `-- type 1\n${SQL_SCD1}\n-- type 2\n${SQL_SCD2}\n-- check\n${SQL_SCD_CHECK}`],
  ['-- 9. column storage: CSV vs Parquet (duckdb sales.db)', `${SQL_BIG}\n${SQL_PARQUET}`],
  ['-- 10. partitions: one folder per month', SQL_PART],
  ['-- 11. a training set: features before the cutoff, label after', SQL_TRAIN],
  ['-- 12. practice: five queries on a tiny star schema (sqlite)', DW_SQL_PRACTICE],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment lines and its snippet). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][0].split('\n').length + parts[i][1].split('\n').length + 1;
  const n = parts[k][0].split('\n').length + parts[k][1].split('\n').length;
  return Array.from({ length: n }, (_, i) => start + i);
}
/** The last `n` lines of part k. */
const tail = (k: number, n: number) => block(k).slice(-n);

// ---------------------------------------------------------------- diagrams
/** Where warehouse data comes from and goes to. */
function flowView(): string {
  const n = (id: string, x: number, y: number, box: number, tone?: Tone, sub?: string) => ({ id, x, y, box, label: id, tone, sub });
  const nodes = [
    n('app.db', 66, 26, 110), n('payments', 66, 84, 110), n('web clicks', 66, 142, 110),
    n('load (nightly)', 262, 84, 132, 'b'),
    n('warehouse', 452, 84, 120, 'hot', 'shop_dw.db'),
    n('dashboards', 668, 26, 150, 'keep'), n('ML training sets', 668, 84, 150, 'keep'), n('metrics', 668, 142, 150, 'keep'),
  ];
  const edges = [
    { from: 'app.db', to: 'load (nightly)', dir: true }, { from: 'payments', to: 'load (nightly)', dir: true },
    { from: 'web clicks', to: 'load (nightly)', dir: true }, { from: 'load (nightly)', to: 'warehouse', dir: true },
    { from: 'warehouse', to: 'dashboards', dir: true }, { from: 'warehouse', to: 'ML training sets', dir: true },
    { from: 'warehouse', to: 'metrics', dir: true },
  ];
  return graph({ nodes, edges, w: 750, h: 168 });
}

/** The star: fact_sales in the middle, one dimension on each arm. */
function starView(): string {
  const nodes = [
    { id: 'f', x: 280, y: 52, box: 124, label: 'fact_sales', tone: 'hot' as Tone, sub: 'qty, amount', subUp: true },
    { id: 'd', x: 62, y: 52, box: 104, label: 'dim_date', tone: 'b' as Tone, sub: 'month, quarter' },
    { id: 'c', x: 492, y: 52, box: 128, label: 'dim_customer', tone: 'b' as Tone, sub: 'name, city' },
    { id: 'p', x: 280, y: 150, box: 118, label: 'dim_product', tone: 'b' as Tone, sub: 'name, category' },
  ];
  const edges = [
    { from: 'f', to: 'd', label: 'date_key' }, { from: 'f', to: 'c', label: 'customer_key' }, { from: 'f', to: 'p', label: 'product_key' },
  ];
  return graph({ nodes, edges, w: 560, h: 186 });
}

// Row vs column storage: the first 3 rows of `sales`, 4 of its 6 columns.
const ROWS3: (string | number)[][] = [[0, '2026-01-01', 1, 300], [1, '2026-01-02', 2, 100], [2, '2026-01-03', 3, 45]];
const rowStore = ROWS3.flat();
const colStore = [0, 1, 2].flatMap((j) => ROWS3.map((r) => r[j])).concat(ROWS3.map((r) => r[3]));

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '04-data-warehousing',
  code,
  lang: 'sql',
  factsTitle: 'The warehouse',
  factsFoot: 'The app database runs the shop; the warehouse remembers it, and answers questions about it.',
  steps: [
  {
    label: 'OLTP vs OLAP',
    title: 'Two kinds of database work',
    kind: 'Concept',
    body: [
      'An app’s own database does <strong>OLTP</strong> work: many tiny jobs, each about <em>one</em> thing. Show order 1009. Mark it delivered. Each job touches 1 row, and it must be fast, because a customer is waiting.',
      'A report does <strong>OLAP</strong> work: few big questions over <em>many</em> rows. Revenue per month must read every order and add them up. It writes nothing, but it reads everything.',
      '<code>EXPLAIN QUERY PLAN</code> (from the SQL lesson) shows the difference: the order lookup is a <code>SEARCH</code> by primary key (1 row); the report is a <code>SCAN</code> of the whole table, then a sort to group it.',
    ],
    example: { title: 'Same 10 orders, two jobs', steps: [
      'OLTP: <code>WHERE id = 1009</code> → jumps to 1 row (C-42, 50, shipped), then updates its status.',
      'OLAP: revenue per month → reads all 10 rows: January 745, February 113, March 395.',
      'With 10 orders both are instant. With 50 million orders the report reads 50 million rows, on the same machine the shoppers are using.',
    ] },
    note: { title: 'In AI', text: 'Building a training set is OLAP work: “every order of every customer, summed per customer”. Running it on the live app database is how ML jobs slow down a shop.' },
    plain: [
      { term: 'OLTP', means: 'Online Transaction Processing: many small reads and writes, each about one record, as they happen.', everyday: 'A shop till: one sale at a time, all day long.', ai: 'Where your app saves each user action; the raw material for training data.' },
      { term: 'OLAP', means: 'Online Analytical Processing: big read-only questions that summarise many rows.', everyday: 'The shop owner adding up all the till rolls at month end.', ai: 'Counting labels, building features and training sets.' },
      { term: 'SEARCH vs SCAN', means: 'SEARCH jumps to the rows it needs using a key or index; SCAN reads every row.', everyday: 'Opening a book at the page number vs reading it cover to cover.', ai: 'Feature queries scan; that is why they belong on a warehouse.' },
    ],
    lines: block(0),
    facts: [
      { label: 'Orders', value: '10' },
      { label: 'OLTP job', value: '1 row', hint: 'SEARCH' },
      { label: 'OLAP job', value: '10 rows', hint: 'SCAN', hot: true },
      { label: 'Revenue', value: '1253', hint: '745 + 113 + 395' },
    ],
    view: () => col(
      row(
        col(query(SQL_OLTP, 'App · OLTP'), output(OUT_OLTP, { title: 'sqlite3 app.db', tone: (i) => (i === 2 ? 'hot' : i === 5 ? 'keep' : '') })),
        col(query(SQL_OLAP, 'Report · OLAP'), output(OUT_OLAP, { title: 'sqlite3 app.db', tone: (i) => (i === 7 ? 'drop' : i >= 2 && i <= 4 ? 'hot' : '') })),
      ),
      callout('OLTP: <strong>1 row</strong>, read and write, right now &nbsp;·&nbsp; OLAP: <strong>every row</strong>, read only, over all of history'),
    ),
  },
  {
    label: 'Warehouse',
    title: 'A data warehouse: a separate copy built for questions',
    kind: 'Why it matters',
    body: [
      'A <strong>data warehouse</strong> is a second database that holds a <strong>copy</strong> of the business’s data, arranged for OLAP questions. A <strong>load</strong> job (the ETL / ELT pipeline from the last lesson) copies new data in, often every night.',
      'Why not ask the app database? Three reasons. Big scans would slow the shop down. The app keeps only the <em>current</em> state (order 1009 was “shipped”, now only “delivered” is left), while the warehouse keeps history. And the answers need data from many places: the app, the payment provider, website clicks.',
      'Here the warehouse is a second SQLite file, <code>shop_dw.db</code>. <code>ATTACH</code> opens the app database next to it, and one <code>INSERT … SELECT</code> copies all 12 order lines across.',
    ],
    example: { title: 'What the load did', steps: [
      'Read 12 rows from <code>app.order_items</code> (one per product in an order).',
      'For each, look up the order’s date and customer, and swap the app ids for warehouse keys (C-17 → 1, P-1 → 1).',
      'Turn <code>2026-01-05 10:12</code> into the date key <code>20260105</code>, work out <code>amount = qty × price</code>.',
      'Write 12 rows into <code>fact_sales</code>. The app database is not changed.',
    ] },
    note: { title: 'In AI', text: 'The warehouse is where an ML team starts: one place, one copy, with history, that it can query as hard as it likes without touching the live app.' },
    plain: [
      { term: 'data warehouse', means: 'A separate database that keeps a cleaned copy of the business’s data, with history, for analysis.', everyday: 'The shop’s archive room, next to the busy shop floor.', ai: 'The usual source of training sets, features and model metrics.' },
      { term: 'load (ETL / ELT)', means: 'A job that copies data from the sources into the warehouse, reshaping it on the way.', everyday: 'Collecting the till rolls each night and filing them in the archive.', ai: 'Scheduled loads keep training data fresh.' },
      { term: 'ATTACH', means: 'An SQLite command that opens a second database file inside the same session, under a name (here <code>app</code>).', everyday: 'Opening two spreadsheets side by side to copy between them.', ai: 'A quick way to pull app data into a local analysis file.' },
    ],
    lines: block(3),
    facts: [
      { label: 'Sources', value: 'app.db', hint: '+ payments, clicks in real life' },
      { label: 'Rows loaded', value: '12', hot: true },
      { label: 'App changed?', value: 'no', hint: 'read only' },
    ],
    view: () => col(
      flowView(),
      row(codeBox(SQL_LOAD, 'sql', 'load.sql · sqlite3 shop_dw.db'), output(OUT_LOAD, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Fact & grain',
    title: 'The fact table and its grain',
    kind: 'Concept',
    body: [
      'A <strong>fact table</strong> holds the events the business measures: here, sales. Each row has <strong>measures</strong> (numbers you add up: <code>qty</code>, <code>amount</code>) and <strong>keys</strong> that point at who, what and when (<code>customer_key</code>, <code>product_key</code>, <code>date_key</code>).',
      'The first design decision is the <strong>grain</strong>: what exactly one row means. Here it is “one product in one order”. So order 1001 (a phone and 2 headphones) is <strong>two</strong> rows: 12 rows, but only 10 orders.',
      'Mixing grains gives wrong totals. The app stores each order’s total on the order. Join that to the item lines and sum it: orders 1001 and 1005 are counted twice, and revenue jumps from 1253 to 1700.',
    ],
    example: { title: 'Where 1700 comes from', steps: [
      'Right: sum the line amounts → 1253.',
      'Wrong: order 1001 (total 400) joins to its 2 lines → 400 counted twice.',
      'Order 1005 (total 47) also has 2 lines → 47 counted twice.',
      '1253 + 400 + 47 = <strong>1700</strong>. No error message, just a wrong number.',
    ] },
    note: { title: 'Rule', text: 'Write the grain down in one sentence before you build a fact table, and only put measures in it that belong to that grain.' },
    plain: [
      { term: 'fact table', means: 'A table of events (sales, clicks, logins), one row per event, holding numbers and keys.', everyday: 'The list of lines on every till receipt, all receipts together.', ai: 'Clicks, purchases and ratings in fact tables become labels and features.' },
      { term: 'measure', means: 'A number in a fact row that makes sense to add up or average.', everyday: 'Price and quantity on a receipt line.', ai: 'Spend, count of visits, minutes watched: classic features.' },
      { term: 'grain', means: 'What one row of a fact table stands for, said in one sentence.', everyday: '“One line per item on the receipt”, not “one line per receipt”.', ai: 'A training set has a grain too: one row per user, per day, per session…' },
    ],
    lines: [...block(2), ...block(4)],
    facts: [
      { label: 'Grain', value: '1 product in 1 order', hot: true },
      { label: 'Rows (lines)', value: '12' },
      { label: 'Orders', value: '10' },
      { label: 'Revenue', value: '1253', hint: 'wrong grain: 1700' },
    ],
    view: () => row(
      table({ title: 'fact_sales', sub: '12 rows · grain: 1 product in 1 order', cols: FACT_COLS, rows: FACT, wave: true,
        rowTone: (i) => (twoLine(FACT[i][0]) ? 'a' : ''), colTone: (j) => (j >= 4 ? 'hot' : ''),
        caption: 'Amber: orders 1001 and 1005 have 2 lines each. Measures (<code>qty</code>, <code>amount</code>) in blue.' }),
      col(
        query(SQL_GRAIN, 'Right'),
        output(OUT_GRAIN, { title: 'sqlite3 shop_dw.db', tone: (i) => (i === 2 ? 'keep' : '') }),
        query(SQL_WRONG, 'Wrong'),
        output(OUT_WRONG, { title: 'sqlite3 app.db', tone: (i) => (i === 2 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Dimensions',
    title: 'Dimension tables: who, what and when',
    kind: 'Concept',
    body: [
      'A <strong>dimension table</strong> describes the things a fact points at. <code>dim_customer</code> says who (name, city), <code>dim_product</code> says what (name, category), <code>dim_date</code> says when (month, quarter, weekday). They are short and wide; the fact table is long and narrow.',
      'Each dimension row has a <strong>surrogate key</strong>, a plain number made by the warehouse (<code>customer_key</code> 1), next to the <strong>business key</strong> the app uses (<code>customer_id</code> C-17). Step 7 shows why both are needed.',
      '<code>dim_date</code> looks odd: why store a calendar? Because then “by month”, “by quarter” or “weekends only” become a simple join and <code>GROUP BY</code>, with no date maths in every query.',
    ],
    example: { title: 'Read fact row 1 through its dimensions', steps: [
      '<code>customer_key 1</code> → Ali, Lahore.',
      '<code>product_key 1</code> → Phone, Electronics.',
      '<code>date_key 20260105</code> → 2026-01-05, month 2026-01, Q1, Monday.',
      'So row 1 reads: “Ali in Lahore bought 1 Phone for 300 on Monday 5 January”.',
    ] },
    note: { title: 'In AI', text: 'Dimension columns become features: a product’s category, a customer’s city, whether a day is a weekend. One join adds them to every training row.' },
    plain: [
      { term: 'dimension table', means: 'A table that describes one kind of thing a fact points at: customer, product, date.', everyday: 'The address book a receipt’s “customer 1” refers to.', ai: 'Its columns turn into features: category, city, weekday.' },
      { term: 'surrogate key', means: 'A plain number the warehouse gives each dimension row, with no meaning of its own.', everyday: 'A cloakroom ticket number.', ai: 'Lets the warehouse keep several versions of one customer (step 7).' },
      { term: 'business key', means: 'The id the source system uses for the thing, like C-17 or P-1.', everyday: 'Your passport number: the same in every office.', ai: 'Used to join warehouse rows back to the app and to group one person’s history.' },
    ],
    lines: block(1),
    facts: [
      { label: 'Customers', value: '4' },
      { label: 'Products', value: '4' },
      { label: 'Dates', value: '11', hint: 'one per sale day' },
      { label: 'Row 1 reads', value: 'Ali · Phone · 5 Jan', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'dim_customer', sub: '4 rows · 3 history columns: step 7', cols: ['customer_key', 'customer_id', 'name', 'city'], key: 0, rows: CUSTOMERS,
          rowTone: (i) => (i === 0 ? 'hot' : '') }),
        table({ title: 'dim_product', sub: '4 rows', cols: ['product_key', 'product_id', 'name', 'category'], key: 0, rows: PRODUCTS,
          rowTone: (i) => (i === 0 ? 'hot' : '') }),
      ),
      table({ title: 'dim_date', sub: '11 rows', cols: ['date_key', 'date', 'month', 'quarter', 'weekday'], key: 0, rows: DATES,
        rowTone: (i) => (i === 0 ? 'hot' : ''), cellTone: (i, j) => (j === 2 ? monthTone(String(DATES[i][2])) : '') }),
    ),
  },
  {
    label: 'Star schema',
    title: 'The star schema: facts in the middle',
    kind: 'Step',
    body: [
      'Draw the tables with the fact table in the middle and each dimension on an arm, and you get a star: a <strong>star schema</strong>. Every question has the same shape: join the facts to the dimensions you need, filter, <code>GROUP BY</code>, add up the measures.',
      '“Revenue per month and category” needs two arms: <code>dim_date</code> for the month and <code>dim_product</code> for the category. Customers are not needed, so <code>dim_customer</code> is left out.',
      'The app database is split into many small linked tables to keep writes safe (<em>normalised</em>). A star does the opposite: fewer, wider tables, so questions need fewer joins.',
    ],
    example: { title: 'January, by hand', steps: [
      'January lines: Phone 300, Headphones 100, T-shirt 45, Phone 300.',
      'Electronics = 300 + 100 + 300 = <strong>700</strong>. Clothing = <strong>45</strong>.',
      'Same for February (50, 48, 15) and March (350, 45): 7 rows out.',
    ] },
    note: { title: 'In AI', text: 'Analysts, dashboards and ML feature jobs all ask the same star the same way, which is why their numbers agree.' },
    plain: [
      { term: 'star schema', means: 'One fact table in the middle, joined by keys to dimension tables around it.', everyday: 'A wheel hub (receipts) with spokes to the address book, product list and calendar.', ai: 'The standard layout feature queries are written against.' },
      { term: 'normalised', means: 'Data split into many small tables so each fact is stored once; good for safe writes.', everyday: 'One address book, one product list, one order book, all cross-referenced.', ai: 'App databases are normalised; warehouses flatten them for reading.' },
    ],
    lines: block(5),
    facts: [
      { label: 'Arms used', value: 'date, product' },
      { label: 'Jan Electronics', value: '700', hot: true },
      { label: 'Rows out', value: '7' },
    ],
    view: () => col(
      query(SQL_STAR),
      row(starView(), arrow('join, group, sum'),
        output(OUT_STAR, { title: 'sqlite3 shop_dw.db', tone: (i) => (i < 2 ? '' : monthTone(OUT_STAR.split('\n')[i].slice(0, 7))) })),
    ),
  },
  {
    label: 'Rollups',
    title: 'Rollups: subtotals and a grand total',
    kind: 'Step',
    body: [
      'Reports want subtotals: each month and category, plus a total per month, plus one grand total. <code>GROUP BY ROLLUP (month, category)</code> does all three levels in one query.',
      'In the output, <code>NULL</code> means “all of them”: <code>2026-01 · NULL · 745</code> is January, all categories. <code>NULL · NULL · 1253</code> is everything. This is a <strong>rollup</strong>: rolling detail up into bigger totals.',
      'SQLite does not know <code>ROLLUP</code> (it answers with an error). Warehouse engines do, so this step runs the same tables in <strong>DuckDB</strong>, a small warehouse engine that runs on a laptop.',
    ],
    example: { title: 'Check the subtotals', steps: [
      'January: Clothing 45 + Electronics 700 = <strong>745</strong>.',
      'February: 15 + 50 + 48 = <strong>113</strong>. March: 45 + 350 = <strong>395</strong>.',
      'Grand total: 745 + 113 + 395 = <strong>1253</strong>, the same as the grain check in step 3.',
    ] },
    note: { title: 'In AI', text: 'Model reports use rollups too: accuracy per country and per device, then per country, then overall, in one query.' },
    plain: [
      { term: 'rollup', means: 'Adding detailed rows up into subtotals and a grand total.', everyday: 'A receipt’s line items, then the subtotal, then the total.', ai: 'Error counts per class, per data source, and overall.' },
      { term: 'GROUP BY ROLLUP (a, b)', means: 'Groups by (a, b), then by (a) alone, then by nothing: one row per level.', everyday: 'Sales per shelf, per aisle, per shop, in one table.', ai: 'One query for metric breakdowns at every level.' },
      { term: 'DuckDB', means: 'A free warehouse-style (OLAP) database engine that runs inside one program, like SQLite does.', everyday: 'A pocket calculator for big tables.', ai: 'Fast local analysis of training data and Parquet files.' },
    ],
    lines: block(6),
    facts: [
      { label: 'Jan total', value: '745' },
      { label: 'Feb total', value: '113' },
      { label: 'Mar total', value: '395' },
      { label: 'Grand total', value: '1253', hot: true },
    ],
    view: () => row(
      col(
        query(SQL_ROLLUP),
        output(OUT_SQLITE_ROLLUP, { title: 'the same query in sqlite3', tone: () => 'drop' }),
        callout('<code>NULL</code> in a rollup row means “all”: a subtotal, not missing data.'),
      ),
      output(OUT_ROLLUP, { title: 'duckdb 0.10.0', tone: (i) => (i === 12 ? 'keep' : OUT_ROLLUP.split('\n')[i].includes('NULL') ? 'hot' : '') }),
    ),
  },
  {
    label: 'SCD',
    title: 'Slowly changing dimensions: when a customer moves',
    kind: 'Step',
    body: [
      'Dimensions change slowly: a customer moves, a product changes category. On 1 April Ali (C-17) moves from Lahore to Karachi and buys a phone (300). What should the warehouse do with his city?',
      '<strong>Type 1</strong>: overwrite it. Simple, but history is rewritten: Ali’s 431 of Lahore sales from January to March now count for Karachi, and Lahore drops from 528 to 97.',
      '<strong>Type 2</strong>: close the old row (<code>valid_to</code>, <code>is_current = 0</code>) and add a new one with a new surrogate key, 5. Old sales keep key 1 (Lahore), new sales get key 5 (Karachi). That is why the load in step 2 joins on <code>is_current = 1</code>.',
    ],
    example: { title: 'Revenue by city after the April sale', steps: [
      'Before: Lahore 528 (Ali 431 + Mei 97), Karachi 395, London 330.',
      'Type 1: Karachi = 395 + 431 + 300 = <strong>1126</strong>, Lahore = 97.',
      'Type 2: Karachi = 395 + 300 = <strong>695</strong>, Lahore stays 528.',
    ] },
    note: { title: 'Pick per column', text: 'Use type 1 for fixes (a misspelt name) and type 2 for real changes you will want to look back on (city, plan, segment).' },
    plain: [
      { term: 'slowly changing dimension (SCD)', means: 'A dimension whose values change now and then, and a rule for what to do when they do.', everyday: 'A contact who changes address once in a few years.', ai: 'Decides whether old training rows see old or new values.' },
      { term: 'type 1 / type 2', means: 'Type 1 overwrites the old value. Type 2 keeps the old row and adds a new row for the new value.', everyday: 'Type 1: rubbing out the old address. Type 2: a new address card, the old one dated and kept.', ai: 'Type 2 lets you rebuild what you knew on any past date.' },
      { term: 'valid_from / valid_to / is_current', means: 'The dates a row was true, and a 1 on the row that is true now. NULL in valid_to means “still true”.', everyday: '“Lived here from 2026-01-01 to 2026-03-31.”', ai: 'Join on these dates to get each customer as they were when an event happened.' },
    ],
    lines: block(7),
    facts: [
      { label: 'Before', value: 'Lahore 528', hint: 'Karachi 395' },
      { label: 'Type 1', value: 'Karachi 1126', hint: 'history rewritten' },
      { label: 'Type 2', value: 'Karachi 695', hint: 'Lahore keeps 528', hot: true },
    ],
    view: () => col(
      row(query(SQL_SCD1, 'Type 1'), query(SQL_SCD2, 'Type 2')),
      row(
        output(OUT_SCD1, { title: 'type 1 · overwrite', tone: (i) => (i === 2 ? 'drop' : i === 6 || i === 8 ? 'drop' : '') }),
        output(OUT_SCD2, { title: 'type 2 · add a row', tone: (i) => (i === 2 ? 'a' : i === 3 ? 'keep' : i === 7 || i === 8 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Column store',
    title: 'Row storage vs column storage (Parquet)',
    kind: 'Concept',
    body: [
      'An app database stores a table <strong>row by row</strong>: all of row 0, then all of row 1. Perfect for “give me order 1009”. But <code>SUM(amount)</code> then has to read every column of every row to reach the amounts.',
      'A warehouse stores it <strong>column by column</strong>: all sale ids, then all days, then all amounts. A sum reads only the amount column. Similar values sit together, so they also compress well. <strong>Parquet</strong> is the standard file format that stores data this way.',
      'With 1,000,000 made-up sales: the CSV file is 30.0 MB, the Parquet file 7.9 MB. The <code>amount</code> column is only 381,782 bytes of it (under 5%), and DuckDB’s plan shows the scan reads just that column.',
    ],
    example: { title: 'SUM(amount) over 1,000,000 rows', steps: [
      'CSV (row storage, as text): read all 30,000,871 bytes.',
      'Parquet: read the amount column only, 381,782 bytes.',
      '30,000,871 ÷ 381,782 ≈ <strong>79 times less</strong> to read.',
    ] },
    note: { title: 'Not installed here', text: 'pyarrow (the usual Python library for Parquet) is not installed, so DuckDB wrote and read the files. pandas would use <code>df.to_parquet()</code> with pyarrow.' },
    plain: [
      { term: 'row storage', means: 'Each row’s values are kept together on disk, one row after another.', everyday: 'A stack of filled-in forms: one whole form, then the next.', ai: 'App databases and CSV files; good for one record at a time.' },
      { term: 'column storage', means: 'Each column’s values are kept together on disk, one column after another.', everyday: 'Tearing every form into strips and filing all the “amount” strips together.', ai: 'Feature jobs read a few columns of billions of rows.' },
      { term: 'Parquet', means: 'A column-storage file format with compression and a schema (column names and types) inside.', everyday: 'A zip of neatly sorted column strips, labelled.', ai: 'The usual file type for big training datasets.' },
      { term: 'compression', means: 'Storing data in fewer bytes by encoding repeats and patterns.', everyday: 'Writing “300 × 5” instead of 300, 300, 300, 300, 300.', ai: 'Smaller datasets: cheaper storage, faster loading.' },
    ],
    lines: block(8),
    facts: [
      { label: 'Rows', value: '1,000,000' },
      { label: 'CSV', value: '30.0 MB' },
      { label: 'Parquet', value: '7.9 MB', hint: '3.8× smaller' },
      { label: 'Read for SUM', value: '0.38 MB', hint: 'amount only', hot: true },
    ],
    view: () => col(
      cells({ title: 'row storage', sub: 'CSV, app database · 3 rows, 4 of 6 columns', items: rowStore, gapAfter: [3, 7], index: false,
        tone: (i) => (i % 4 === 3 ? 'hot' : '') }),
      cells({ title: 'column storage', sub: 'Parquet, warehouse · same values', items: colStore, gapAfter: [2, 5, 8], index: false,
        tone: (i) => (i >= 9 ? 'hot' : 'drop') }),
      row(
        output(OUT_SIZES, { title: 'bash', tone: (i) => (i === 2 ? 'keep' : '') }),
        output(OUT_META, { title: 'duckdb · bytes per column', tone: (i) => (i === 4 ? 'hot' : '') }),
        output(OUT_EXPLAIN, { title: 'EXPLAIN SUM(amount) · part', tone: (i) => (i === 2 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Partitions',
    title: 'Partitioning: skip whole folders',
    kind: 'Step',
    body: [
      'Most questions are about a time range: “last month”. <strong>Partitioning</strong> splits a table into folders by a column, here one folder per month: <code>month=2026-01</code>, <code>month=2026-02</code>, <code>month=2026-03</code>.',
      'A query with <code>WHERE month = \'2026-02\'</code> then opens only the February folder. The other folders are skipped without reading a byte; this is called <strong>partition pruning</strong>. DuckDB’s plan shows it as a <em>File Filter</em>.',
      'The folder name <code>month=2026-02</code> is the <strong>Hive style</strong>: column name, “=”, value. Almost every warehouse and lake tool reads it.',
    ],
    example: { title: 'February only', steps: [
      'All data: 3 files, 8,007,541 bytes.',
      'Filter month = 2026-02 → 1 file, 2,504,475 bytes, and inside it only the amount column.',
      'Answer: 311,108 rows, revenue 59,449,527.',
    ] },
    note: { title: 'Pick the column', text: 'Partition by what most queries filter on (usually a date). Too many tiny partitions (one per minute) make things slower, not faster.' },
    plain: [
      { term: 'partition', means: 'One slice of a big table, stored in its own folder, picked by a column’s value.', everyday: 'A filing cabinet with one drawer per month.', ai: 'Training data split by day, so “last 30 days” reads 30 folders.' },
      { term: 'partition pruning', means: 'Skipping every partition the WHERE filter rules out, without opening it.', everyday: 'For March receipts, open only the March drawer.', ai: 'Keeps feature jobs fast and cheap as data grows.' },
      { term: 'Hive style (month=2026-02)', means: 'Naming a folder column=value, so tools can read the value from the path.', everyday: 'A drawer label that says “month = February”.', ai: 'The layout of most training data in cloud storage.' },
    ],
    lines: block(9),
    facts: [
      { label: 'Folders', value: '3', hint: 'one per month' },
      { label: 'Read', value: '1 of 3', hot: true },
      { label: 'Feb rows', value: '311,108' },
    ],
    view: () => col(
      query(SQL_PART),
      row(
        output(OUT_TREE, { title: 'bash', tone: (i) => (i === 2 ? 'keep' : i === 1 || i === 3 ? 'drop' : '') }),
        col(
          output(OUT_PART, { title: 'duckdb', tone: (i) => (i === 2 ? 'keep' : '') }),
          output(OUT_PART_PLAN, { title: 'EXPLAIN · part of the plan', tone: (i) => (i >= 4 ? 'hot' : '') }),
        ),
      ),
    ),
  },
  {
    label: 'Lake vs warehouse',
    title: 'Data lake, warehouse, lakehouse',
    kind: 'Concept',
    body: [
      'A <strong>data lake</strong> is cheap file storage (like Amazon S3) where you drop everything in any format: CSV, JSON logs, images, Parquet. Cheap and flexible, but nothing checks it: it easily becomes a mess.',
      'A <strong>warehouse</strong> holds tidy tables with fixed columns and types, and fast SQL on top. Reliable, but it costs more and holds only tables. A <strong>lakehouse</strong> keeps the data as Parquet files in the lake and adds a table layer on top, so SQL can treat those files like warehouse tables. Step 9 was a tiny version of this: SQL straight on Parquet folders.',
      'Names you will meet: <strong>BigQuery</strong> (Google), <strong>Snowflake</strong>, <strong>Redshift</strong> (Amazon) are cloud warehouses; <strong>Databricks</strong> is the best-known lakehouse; <strong>DuckDB</strong> is the small one you can run on a laptop, used in this lesson.',
    ],
    example: { title: 'Where would each go?', steps: [
      '10,000 product photos for an image model → <strong>lake</strong> (files, not rows).',
      'Daily revenue for the finance dashboard → <strong>warehouse</strong> table.',
      '2 TB of click logs as Parquet, queried with SQL and fed to training → <strong>lakehouse</strong>.',
    ] },
    note: { title: 'Not run here', text: 'BigQuery, Snowflake, Redshift and Databricks are paid cloud services; nothing in this lesson ran on them. Their SQL is close to what you used here.' },
    plain: [
      { term: 'data lake', means: 'Cheap storage for files of any kind, kept as they arrived.', everyday: 'A big storeroom: boxes of everything, unsorted.', ai: 'Raw images, audio, text and logs for training.' },
      { term: 'lakehouse', means: 'Parquet files in a lake plus a table layer, so SQL can query them like warehouse tables.', everyday: 'The storeroom with shelves, labels and a catalogue added.', ai: 'One copy of the data serves both SQL reports and model training.' },
      { term: 'schema', means: 'The fixed list of columns and their types a table must follow.', everyday: 'A form with set boxes: you cannot write a poem in the “age” box.', ai: 'Catches broken data before it reaches training.' },
    ],
    lines: tail(9, 3),
    facts: [
      { label: 'Lake', value: 'files, any kind' },
      { label: 'Warehouse', value: 'tables + SQL' },
      { label: 'Lakehouse', value: 'Parquet + table layer', hot: true },
    ],
    view: () => col(
      table({ title: 'three places to keep data', cols: ['', 'data lake', 'warehouse', 'lakehouse'], rows: [
        ['holds', 'any file: CSV, JSON, images', 'tables only', 'Parquet tables + other files'],
        ['schema', 'none checked', 'fixed, checked', 'fixed, checked'],
        ['query with', 'code (Python, Spark)', 'SQL', 'SQL and code'],
        ['cost', 'cheapest', 'highest', 'in between'],
        ['example', 'Amazon S3', 'BigQuery, Snowflake, Redshift', 'Databricks'],
      ], colTone: (j) => (j === 0 ? 'hot' : ''), wave: true }),
      table({ title: 'names you will meet', cols: ['name', 'made by', 'kind', 'runs'], rows: [
        ['BigQuery', 'Google', 'warehouse', 'cloud'], ['Snowflake', 'Snowflake', 'warehouse', 'cloud'],
        ['Redshift', 'Amazon', 'warehouse', 'cloud'], ['Databricks', 'Databricks', 'lakehouse', 'cloud'],
        ['DuckDB', 'open source', 'OLAP engine', 'your laptop'],
      ], rowTone: (i) => (i === 4 ? 'keep' : ''), caption: 'Green: the one this lesson ran (DuckDB 0.10.0).' }),
    ),
  },
  {
    label: 'In AI',
    title: 'How AI teams use the warehouse',
    kind: 'Why it matters',
    body: [
      'A training set is one warehouse query. Here the task is “predict how much a customer will spend after 15 February”. Each row is one customer (the grain); the <strong>features</strong> use only sales <em>before</em> the cutoff, the <strong>label</strong> only sales <em>after</em> it.',
      'That split is the whole trick: it is called <strong>point-in-time correct</strong>. Had <code>spend_before</code> counted all sales, it would include the very spending the model must predict: data leakage, and a model that looks great in testing and fails in real use.',
      'Grouping by <code>customer_id</code> (the business key, not the surrogate key) keeps one row per person even after a type 2 move. The same tables also give the team its <strong>metrics</strong>: revenue, active users, model accuracy, each defined once.',
    ],
    example: { title: 'Ali (C-17), cutoff 2026-02-15', steps: [
      'Before: order 1001 only → orders_before 1, spend_before 400.',
      'After: 16 (18 Feb) + 15 (23 Mar) → spend_after <strong>31</strong>, the label.',
      'A leaky feature “all-time spend” would be 431 and secretly contain the label.',
    ] },
    note: { title: 'In AI', text: 'Teams often keep the results as feature tables in the warehouse (one row per customer per day), so training and the live model use the very same numbers.' },
    plain: [
      { term: 'feature / label', means: 'Features are the inputs a model sees; the label is the answer it must learn to predict.', everyday: 'Features: a student’s past marks. Label: next exam’s mark.', ai: 'Here: orders and spend before the cutoff → spend after it.' },
      { term: 'point-in-time correct', means: 'Each feature uses only data that existed at the moment of the prediction.', everyday: 'Betting on a race using only what was known before the start.', ai: 'Stops data leakage when building training sets from history.' },
      { term: 'feature table', means: 'A warehouse table of ready-made features, one row per thing per date.', everyday: 'A prepared fact sheet per customer, updated daily.', ai: 'Shared by training and serving so both see the same values.' },
    ],
    lines: block(10),
    facts: [
      { label: 'Grain', value: '1 customer' },
      { label: 'Cutoff', value: '2026-02-15', hot: true },
      { label: 'Features', value: 'orders, spend before' },
      { label: 'Label', value: 'spend_after' },
    ],
    view: () => row(
      query(SQL_TRAIN),
      col(
        output(OUT_TRAIN, { title: 'sqlite3 shop_dw.db · training set', tone: (i) => (i === 2 ? 'hot' : '') }),
        callout('features: <strong>before</strong> 15 Feb &nbsp;|&nbsp; label: <strong>after</strong> it'),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about data warehouses',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'SQL interviews for data and ML roles lean on 2 (grain), 5 (slowly changing dimensions) and 9 (window functions); 10 is the question that shows you can build training data correctly.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'If you are asked to write SQL live, say the grain of each table before you join. Most wrong answers come from joining two tables of different grain and summing.' },
    view: () => row(col(...DW_QA.slice(0, 5)), col(...DW_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise yourself before you look at the answers. The setup at the top builds a tiny star schema; every query ran in sqlite 3.45 through Python’s sqlite3 module, and the output under the code is its real output.',
      'Exercises 3 and 5 use window functions, the SQL skill interviewers test most: SUM(...) OVER for running totals and ROW_NUMBER() OVER (PARTITION BY ...) for the top row in each group.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add a dim_date table with month and weekday, and rewrite practice 3 to group by d.month through the join instead of substr on the day.' },
    lines: span(code, '-- 12. practice', 'WHERE rn = 1'),
    view: () => row(
      col(...DW_PRACTICE_CARDS),
      col(
        codeBox(DW_SQL_PRACTICE, 'sql', 'practice.sql'),
        output(DW_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
