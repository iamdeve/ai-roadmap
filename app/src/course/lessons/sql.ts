// 02 · SQL: tables, SELECT, WHERE, ORDER BY / LIMIT, GROUP BY, HAVING and CASE,
// JOIN, LEFT JOIN and NULL, subqueries and CTEs, window functions, indexes,
// parameters from Python, keys and transactions, vector search, then ten
// interview questions and five practice exercises.
//
// Drawn as flat 2D diagrams: the real table, the query, and the exact output
// that sqlite3 3.43 prints for it (every output below was run, not typed). The
// HAVING, CASE, CTE, window, transaction and practice outputs were run on SQLite
// 3.45 through Python and laid out the way the sqlite3 shell prints them.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, code as codeBox, col, output, query, row, scatter, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
type Review = [id: number, product: number, text: string, stars: number];
const reviews: Review[] = [
  [1, 1, 'love it', 5],
  [2, 2, 'too slow', 2],
  [3, 1, 'good value', 4],
  [4, 2, 'broke fast', 1],
  [5, 1, 'it is ok', 3],
  [6, 2, 'very fast', 5],
];
const products: [number, string][] = [[1, 'Phone'], [2, 'Laptop'], [3, 'Headphones']];
const COLS = ['id', 'product_id', 'text', 'stars'];
const TYPES = ['INTEGER', 'INTEGER', 'TEXT', 'INTEGER'];
/** Amber for product 1 (Phone), blue for product 2 (Laptop). */
const prodTone = (pid: number): Tone => (pid === 1 ? 'a' : 'b');

const reviewsTable = (o: Partial<Parameters<typeof table>[0]> = {}) =>
  table({ title: 'reviews', sub: '6 rows', cols: COLS, rows: reviews, ...o });

// ---------------------------------------------------------------- practice solutions (SQLite 3.45)
const PRACTICE_SQL = `-- P1: products whose average is at least 3.5
SELECT p.name, ROUND(AVG(r.stars), 2) AS avg
FROM products p JOIN reviews r ON r.product_id = p.id
GROUP BY p.name
HAVING AVG(r.stars) >= 3.5;
-- P2: the second-highest star value
SELECT MAX(stars) AS second FROM reviews
WHERE stars < (SELECT MAX(stars) FROM reviews);
-- P3: the best review of each product
WITH ranked AS (
  SELECT product_id, text, stars,
    ROW_NUMBER() OVER (PARTITION BY product_id ORDER BY stars DESC, id) AS pos
  FROM reviews
)
SELECT product_id, text, stars FROM ranked WHERE pos = 1;
-- P4: products with no reviews
SELECT p.name FROM products p
LEFT JOIN reviews r ON r.product_id = p.id
WHERE r.id IS NULL;
-- P5: count reviews per label
SELECT CASE WHEN stars >= 4 THEN 'positive'
            WHEN stars = 3  THEN 'neutral'
            ELSE 'negative' END AS label,
       COUNT(*) AS n
FROM reviews
GROUP BY label
ORDER BY n DESC;`;
const OUT_PRACTICE = `-- P1
name   avg
-----  ---
Phone  4.0
-- P2
second
------
4
-- P3
product_id  text       stars
----------  ---------  -----
1           love it    5
2           very fast  5
-- P4
name
----------
Headphones
-- P5
label     n
--------  -
positive  3
negative  2
neutral   1`;

// ---------------------------------------------------------------- code panel
const code = `-- a table: one row per review
CREATE TABLE reviews (
  id         INTEGER PRIMARY KEY,
  product_id INTEGER,
  text       TEXT,
  stars      INTEGER
);

-- pick columns
SELECT text, stars FROM reviews;

-- keep the rows that pass a test
SELECT * FROM reviews WHERE stars >= 4;      -- 3 rows

-- sort, then take the top
SELECT text, stars FROM reviews
ORDER BY stars DESC, id
LIMIT 3;

-- one summary row per group
SELECT product_id, COUNT(*) AS n, ROUND(AVG(stars), 2) AS avg
FROM reviews
GROUP BY product_id;          -- 1: 3, 4.0    2: 3, 2.67

-- filter groups, label rows
SELECT product_id, AVG(stars) FROM reviews
GROUP BY product_id
HAVING AVG(stars) >= 3;       -- only product 1
SELECT text, CASE WHEN stars >= 4 THEN 'positive'
                  WHEN stars = 3  THEN 'neutral'
                  ELSE 'negative' END AS label
FROM reviews;          -- one label per review

-- join: match rows from two tables
SELECT p.name, r.text, r.stars
FROM reviews r
JOIN products p ON p.id = r.product_id;

-- left join: keep products with no reviews
SELECT p.name, COUNT(r.id) AS n
FROM products p
LEFT JOIN reviews r ON r.product_id = p.id
GROUP BY p.name;              -- Headphones: 0

-- a subquery, then a CTE (a named subquery)
SELECT text FROM reviews
WHERE stars > (SELECT AVG(stars) FROM reviews);
WITH stats AS (
  SELECT product_id, AVG(stars) AS avg
  FROM reviews GROUP BY product_id
)
SELECT r.text FROM reviews r
JOIN stats s ON s.product_id = r.product_id
WHERE r.stars > s.avg;        -- love it, very fast

-- window functions: a value per row
SELECT text, stars,
  RANK() OVER (ORDER BY stars DESC) AS rnk,
  AVG(stars) OVER (PARTITION BY product_id) AS product_avg
FROM reviews;          -- rows kept: still 6

-- an index: find rows without reading them all
CREATE INDEX idx_reviews_product ON reviews (product_id);

# from Python: values go in as parameters
import sqlite3
con = sqlite3.connect("shop.db")
rows = con.execute(
    "SELECT text FROM reviews WHERE stars >= ?", (4,)
).fetchall()

-- keys and transactions: all or nothing
PRAGMA foreign_keys = ON;     -- product_id must exist in products
BEGIN;
INSERT INTO reviews VALUES (7, 1, 'great screen', 5);
INSERT INTO reviews VALUES (8, 9, 'ghost', 4);  -- no product 9: fails
ROLLBACK;                     -- review 7 is undone too

-- vector search with pgvector (PostgreSQL)
SELECT text FROM docs
ORDER BY embedding <-> :query_embedding
LIMIT 3;                      -- the 3 closest in meaning

-- practice: solutions (each runs on its own)
${PRACTICE_SQL}`;

// ---------------------------------------------------------------- outputs (real)
const OUT_ROW3 = `id  product_id  text        stars
--  ----------  ----------  -----
3   1           good value  4`;

const OUT_SELECT = `text        stars
----------  -----
love it     5
too slow    2
good value  4
broke fast  1
it is ok    3
very fast   5`;

const OUT_WHERE = `id  product_id  text        stars
--  ----------  ----------  -----
1   1           love it     5
3   1           good value  4
6   2           very fast   5`;

const OUT_TOP = `text        stars
----------  -----
love it     5
very fast   5
good value  4`;

const OUT_GROUP = `product_id  n  avg
----------  -  ----
1           3  4.0
2           3  2.67`;

const OUT_JOIN = `name    text        stars
------  ----------  -----
Phone   love it     5
Laptop  too slow    2
Phone   good value  4
Laptop  broke fast  1
Phone   it is ok    3
Laptop  very fast   5`;

const OUT_LEFT = `name        n
----------  -
Headphones  0
Laptop      3
Phone       3`;

const OUT_PLAN_BEFORE = `QUERY PLAN
\`--SCAN reviews`;

const OUT_PLAN_AFTER = `QUERY PLAN
\`--SEARCH reviews USING INDEX idx_reviews_product (product_id=?)`;

// ---------------------------------------------------------------- new steps (real outputs)
const SQL_HAVING = `SELECT product_id, COUNT(*) AS n, ROUND(AVG(stars), 2) AS avg
FROM reviews
GROUP BY product_id
HAVING AVG(stars) >= 3;`;
const OUT_HAVING = `product_id  n  avg
----------  -  ---
1           3  4.0`;

const SQL_CASE = `SELECT text, stars,
  CASE WHEN stars >= 4 THEN 'positive'
       WHEN stars = 3  THEN 'neutral'
       ELSE 'negative' END AS label
FROM reviews;`;
const OUT_CASE = `text        stars  label
----------  -----  --------
love it     5      positive
too slow    2      negative
good value  4      positive
broke fast  1      negative
it is ok    3      neutral
very fast   5      positive`;

const SQL_SUB = `SELECT text, stars FROM reviews
WHERE stars > (SELECT AVG(stars) FROM reviews);`;
const OUT_SUB = `text        stars
----------  -----
love it     5
good value  4
very fast   5`;

const SQL_CTE = `WITH stats AS (
  SELECT product_id, ROUND(AVG(stars), 2) AS avg
  FROM reviews GROUP BY product_id
)
SELECT r.product_id, r.text, r.stars, s.avg
FROM reviews r JOIN stats s ON s.product_id = r.product_id
WHERE r.stars > s.avg;`;
const OUT_CTE = `product_id  text       stars  avg
----------  ---------  -----  ----
1           love it    5      4.0
2           very fast  5      2.67`;

const SQL_RANK = `SELECT text, stars,
  ROW_NUMBER() OVER (ORDER BY stars DESC) AS row_num,
  RANK()       OVER (ORDER BY stars DESC) AS rnk,
  DENSE_RANK() OVER (ORDER BY stars DESC) AS dense
FROM reviews;`;
const OUT_RANK = `text        stars  row_num  rnk  dense
----------  -----  -------  ---  -----
love it     5      1        1    1
very fast   5      2        1    1
good value  4      3        3    2
it is ok    3      4        4    3
too slow    2      5        5    4
broke fast  1      6        6    5`;

const SQL_WIN = `SELECT product_id, text, stars,
  ROUND(AVG(stars) OVER (PARTITION BY product_id), 2) AS product_avg,
  ROW_NUMBER() OVER (PARTITION BY product_id ORDER BY stars DESC) AS pos
FROM reviews;`;
const OUT_WIN = `product_id  text        stars  product_avg  pos
----------  ----------  -----  -----------  ---
1           love it     5      4.0          1
1           good value  4      4.0          2
1           it is ok    3      4.0          3
2           very fast   5      2.67         1
2           too slow    2      2.67         2
2           broke fast  1      2.67         3`;

const PY_TX = `import sqlite3
con = sqlite3.connect("shop.db", isolation_level=None)   # we run BEGIN ourselves
con.execute("PRAGMA foreign_keys = ON")
add = ["INSERT INTO reviews VALUES (7, 1, 'great screen', 5)",
       "INSERT INTO reviews VALUES (8, 9, 'ghost', 4)"]      # no product 9

try:                                   # both inserts, or neither
    con.execute("BEGIN")
    for sql in add:
        con.execute(sql)
    con.execute("COMMIT")
except sqlite3.IntegrityError as e:
    con.execute("ROLLBACK")
    print("rolled back:", e)
print(con.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])

for sql in add:                        # no transaction: each stands alone
    try:
        con.execute(sql)
    except sqlite3.IntegrityError as e:
        print("failed:", e)
print(con.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])`;
const OUT_TX = `rolled back: FOREIGN KEY constraint failed
6
failed: FOREIGN KEY constraint failed
7`;

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const SQL_QA = [
  card('1. WHERE versus HAVING?', 'WHERE filters rows before grouping; HAVING filters groups after GROUP BY, so it can test COUNT or AVG. HAVING AVG(stars) >= 3 keeps product 1 only (step 6). The order a query runs in: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.'),
  card('2. INNER JOIN, LEFT JOIN, UNION?', 'JOIN keeps only rows with a match; LEFT JOIN keeps every left row and fills NULL where nothing matches, so Headphones survive with 0 reviews (steps 7 and 8). RIGHT and FULL OUTER JOIN keep the right side or both. UNION stacks results; UNION removes repeats, UNION ALL keeps them and is faster.'),
  card('3. How do you handle NULL?', 'NULL means no value. Test with IS NULL, never = NULL. COUNT(col) skips NULLs, COUNT(*) does not (step 8). LEFT JOIN … WHERE r.id IS NULL finds rows with no match: Headphones (practice 4). COALESCE(x, 0) swaps a NULL for a default.'),
  card('4. Find the second-highest value.', 'MAX of the values below the MAX: 4 (practice 2). Or DENSE_RANK() OVER (ORDER BY stars DESC) and keep rank 2, which also gives the Nth highest and handles ties. LIMIT 1 OFFSET 1 alone breaks on ties: here it would return 5 again.'),
  card('5. Top N per group?', 'Number the rows inside each group with ROW_NUMBER() OVER (PARTITION BY product_id ORDER BY stars DESC) in a CTE, then keep pos <= N (step 10). The best review per product: love it and very fast (practice 3).'),
  card('6. ROW_NUMBER, RANK or DENSE_RANK?', 'They differ only on ties. Two 5-star reviews: ROW_NUMBER 1, 2; RANK 1, 1, then 3; DENSE_RANK 1, 1, then 2 (step 10). Use ROW_NUMBER for exactly N rows, DENSE_RANK for “Nth highest value”.'),
  card('7. GROUP BY, subquery, CTE or window function?', 'GROUP BY squeezes each group to one row (step 5). A window function keeps every row and adds the group’s value next to it (step 10). A subquery or CTE builds an in-between result; a CTE names it so long queries read top to bottom (step 9).'),
  card('8. How does an index speed things up, and what does it cost?', 'An index is a sorted lookup structure (a B-tree), so the database jumps to matching rows instead of reading all of them: a million rows in about 20 steps instead of a million reads (step 11). Costs: extra space and slower inserts and updates. Index columns you filter or join on often.'),
  card('9. What are transactions, ACID and foreign keys?', 'A transaction saves several changes together or undoes them together: with one, a refused insert left 6 rows; without, 7 (step 13). ACID: atomic, consistent, isolated, durable. A foreign key makes product_id point at a real product; normalisation stores each fact once.'),
  card('10. Where does SQL show up in an AI app?', 'Reading training data and logs, saving chats and feedback, and retrieval: pgvector sorts rows by distance to a query embedding (step 14). Always pass values as parameters, never f-strings: “4 OR 1=1” leaked all 6 rows (step 12). Check any SQL an LLM writes before you run it.'),
];

const SQL_PRACTICE = [
  card('1. Filter groups', 'List product names whose average stars are at least 3.5, with the average to 2 decimals. You need JOIN, GROUP BY and HAVING.'),
  card('2. Second-highest value', 'Find the second-highest star value without LIMIT … OFFSET. Then say why LIMIT 1 OFFSET 1 on the sorted stars gives the wrong answer here.'),
  card('3. Top 1 per group', 'Return the best review of each product (highest stars, lower id on a tie) with a CTE and ROW_NUMBER.'),
  card('4. Rows with no match', 'Find the products that have no reviews at all, using LEFT JOIN and IS NULL.'),
  card('5. Label and count', 'Label each review positive (4 or 5), neutral (3) or negative (1 or 2) with CASE, then count each label, most first.'),
  card('6. Say it out loud', 'Explain to a junior developer the order a query really runs in, and use it to say why HAVING exists and why WHERE AVG(stars) > 3 fails.', 'keep'),
];

// ---------------------------------------------------------------- views
const sorted = [...reviews].sort((p, q) => q[3] - p[3] || p[0] - q[0]);
const grouped = [...reviews].sort((p, q) => p[1] - q[1] || p[0] - q[0]);

const PY_PARAM = `rows = con.execute(
    "SELECT text FROM reviews WHERE stars >= ?", (4,)
).fetchall()
print(rows)

user_input = "4 OR 1=1"          # typed by a user
bad  = f"SELECT text FROM reviews WHERE stars >= {user_input}"
print(len(con.execute(bad).fetchall()))
safe = "SELECT text FROM reviews WHERE stars >= ?"
print(len(con.execute(safe, (user_input,)).fetchall()))`;

const PY_VEC = `import math

docs = {
    "refund policy":  (30, 20),
    "return an item": (60, 70),
    "money back":     (100, 30),
    "track order":    (130, 120),
    "shipping times": (210, 40),
    "store hours":    (40, 190),
}
q = (70, 45)  # "can I get my money back?"

near = sorted(docs, key=lambda d: math.dist(docs[d], q))
for d in near[:3]:
    print(d, round(math.dist(docs[d], q), 1))`;

const vecDocs: [string, number, number][] = [
  ['refund policy', 30, 20], ['return an item', 60, 70], ['money back', 100, 30],
  ['track order', 130, 120], ['shipping times', 210, 40], ['store hours', 40, 190],
];
const nearest = ['return an item', 'money back', 'refund policy'];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '02-sql',
  code,
  lang: 'sql',
  factsTitle: 'The query',
  factsFoot: 'SQL says what you want; the database works out how to get it.',
  steps: [
  {
    label: 'Tables',
    title: 'A table: rows and columns',
    kind: 'Concept',
    body: [
      'A database keeps data in <strong>tables</strong>, like a spreadsheet with strict rules. Each <strong>row</strong> is one thing: here, one product review. Each <strong>column</strong> is one fact about that thing, and every value in a column has the same <strong>type</strong>: <code>INTEGER</code> for whole numbers, <code>TEXT</code> for words.',
      '<code>id</code> is the <strong>primary key</strong>: a number that is different for every row, so any review can be pointed at exactly (“review 3”). <code>product_id</code> says which product the review is about; the product names live in a second table, <code>products</code>.',
      'You talk to the database with <strong>SQL</strong> (Structured Query Language). You describe <em>what</em> rows you want; the database decides <em>how</em> to find them.',
    ],
    example: { title: 'Read the table', steps: [
      'Row 3 is one review: id <code>3</code>, about product <code>1</code> (Phone), text “good value”, <code>4</code> stars.',
      'Column <code>stars</code> holds one fact for every row, always an INTEGER from 1 to 5.',
      'The primary key finds it exactly: <code>SELECT * FROM reviews WHERE id = 3</code> returns that one row (output on the right).',
    ] },
    note: { title: 'In AI', text: 'Most real training data starts in a database: users, orders, support tickets, labels. SQL is how you get it out.' },
    plain: [
      { term: 'table', means: 'A grid of data with a fixed set of named columns, one row per thing.', everyday: 'A class register: one line per pupil, the same boxes for each.', ai: 'Training examples and their labels usually sit in a table first.' },
      { term: 'row / column', means: 'A row is one item; a column is one fact about every item.', everyday: 'In a phone list, a row is one friend; the “number” column holds everyone’s number.', ai: 'One row is often one training example; columns become its features.' },
      { term: 'type (INTEGER, TEXT)', means: 'The kind of value a column holds: INTEGER for whole numbers, TEXT for words.', everyday: 'A form box that only takes digits, like “age: 34”.', ai: 'Star ratings stored as INTEGER can be averaged; text goes to a tokenizer.' },
      { term: 'primary key', means: 'A column whose value is different in every row, so it names one row exactly.', everyday: 'A ticket number: 3 people can share a name, never a ticket number.', ai: 'Ids keep each example traceable, so a bad label can be found and fixed.' },
    ],
    lines: span(code, '-- a table', ');'),
    facts: [
      { label: 'Table', value: 'reviews' },
      { label: 'Rows', value: '6', hint: 'one per review', hot: true },
      { label: 'Columns', value: '4', hint: 'one per fact' },
      { label: 'Primary key', value: 'id' },
    ],
    view: () => row(
      reviewsTable({ types: TYPES, key: 0, wave: true, rowTone: (i) => (i === 2 ? 'hot' : ''),
        caption: 'The highlighted line is <strong>one row</strong> (one review). Each header is a <strong>column</strong>, with its type underneath.' }),
      col(
        table({ title: 'products', sub: '3 rows', cols: ['id', 'name'], types: ['INTEGER', 'TEXT'], key: 0, rows: products, wave: true }),
        query('SELECT * FROM reviews WHERE id = 3;'),
        output(OUT_ROW3, { title: 'sqlite3', tone: (i) => (i === 2 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'SELECT',
    title: 'SELECT: choose the columns',
    kind: 'Step',
    body: [
      '<code>SELECT</code> names the columns you want back, <code>FROM</code> names the table. <code>SELECT text, stars FROM reviews</code> returns <strong>every row</strong> but only <strong>two columns</strong>, in the order you wrote them.',
      '<code>SELECT *</code> means “all columns”. It is handy for a quick look, but in real code name the columns: the query gets faster on wide tables and does not break when someone adds a column.',
    ],
    example: { steps: [
      'The database reads row 1: id 1, product 1, “love it”, 5.',
      'It keeps only the named columns: “love it”, 5.',
      'It does the same for rows 2 to 6: 6 rows come back, 2 columns each.',
    ] },
    note: { title: 'In AI', text: 'Pulling only the text and the label columns is the usual first query when you build a text-classification dataset.' },
    plain: [
      { term: 'query', means: 'A question you send to the database, written in SQL; it answers with rows.', everyday: 'Asking a librarian: “all books by this author, please.”', ai: 'Every dataset you pull for training starts as a query.' },
      { term: 'SELECT … FROM', means: 'SELECT lists the columns you want back; FROM says which table to read.', everyday: 'From the class register, read out only names and marks.', ai: 'SELECT text, label FROM … is the classic first step of a dataset.' },
      { term: 'SELECT *', means: 'The star means “every column”.', everyday: 'Photocopying the whole page instead of copying 2 lines from it.', ai: 'Fine for a quick look; name the columns in real data pipelines.' },
    ],
    lines: span(code, '-- pick columns', 'SELECT text, stars FROM reviews;'),
    facts: [
      { label: 'Rows in', value: '6' },
      { label: 'Rows out', value: '6', hint: 'no filter' },
      { label: 'Columns out', value: 'text, stars', hot: true },
    ],
    view: () => col(
      query('SELECT text, stars FROM reviews;'),
      row(
        reviewsTable({ colTone: (j) => (j >= 2 ? 'hot' : 'drop') }),
        arrow('keep 2 columns'),
        output(OUT_SELECT, { title: 'Output' }),
      ),
    ),
  },
  {
    label: 'WHERE',
    title: 'WHERE: keep the rows that pass a test',
    kind: 'Step',
    body: [
      '<code>WHERE</code> runs a test on <strong>every row</strong> and keeps only the rows where the test is true. <code>WHERE stars >= 4</code> keeps reviews with 4 or 5 stars. The check column on the right of the table shows the test for each row.',
      'Tests use <code>=</code>, <code>!=</code>, <code>&lt;</code>, <code>&gt;=</code> and so on, and combine with <code>AND</code> / <code>OR</code>. Text can be matched with a pattern: <code>text LIKE \'%fast%\'</code> keeps any text that contains “fast”.',
    ],
    example: { steps: [
      'Row 1: stars is 5. Is 5 ≥ 4? Yes → keep.',
      'Row 2: stars is 2. Is 2 ≥ 4? No → drop.',
      'Rows 3 and 6 pass, rows 4 and 5 fail.',
      'Result: 3 rows (ids 1, 3, 6).',
    ] },
    note: { title: 'In AI', text: 'Labels often come from a rule like this: 4–5 stars is positive, 1–2 is negative. One WHERE query per class builds the dataset.' },
    plain: [
      { term: 'WHERE', means: 'A test run on each row; only rows where the test is true are kept.', everyday: 'A bouncer letting in only guests aged 18 or over.', ai: 'Picks the rows for one class, like reviews with 4 or 5 stars.' },
      { term: 'comparison (=, !=, <, >=)', means: 'Checks that give true or false: equal, not equal, less than, at least.', everyday: '5 >= 4 is true; 2 >= 4 is false.', ai: 'Filters out short, empty or low-score examples before training.' },
      { term: 'AND / OR', means: 'AND: both tests must pass. OR: at least one must pass.', everyday: 'AND: 4+ stars and about the Phone. OR: Phone or Laptop.', ai: 'Combines rules, like “English AND at least 20 words”.' },
      { term: 'LIKE and %', means: 'Matches text against a pattern; % stands for any run of characters, even none.', everyday: '‘%fast%’ matches “very fast” and “broke fast”, not “too slow”.', ai: 'A quick keyword filter when cleaning or sampling text data.' },
    ],
    lines: span(code, '-- keep the rows', 'WHERE stars >= 4'),
    facts: [
      { label: 'Rows tested', value: '6' },
      { label: 'Passed', value: '3', hint: 'ids 1, 3, 6', hot: true },
      { label: 'Dropped', value: '3' },
    ],
    view: () => col(
      query('SELECT * FROM reviews WHERE stars >= 4;'),
      row(
        reviewsTable({
          rowTone: (i) => (reviews[i][3] >= 4 ? 'keep' : 'drop'),
          colTone: (j) => (j === 3 ? 'hot' : ''),
          check: { head: 'stars ≥ 4 ?', cell: (i) => `${reviews[i][3]} ≥ 4 ${reviews[i][3] >= 4 ? '✓' : '✗'}`, tone: (i) => (reviews[i][3] >= 4 ? 'keep' : 'drop') },
        }),
        arrow('3 pass'),
        output(OUT_WHERE, { title: 'Output', tone: (i) => (i >= 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'ORDER BY',
    title: 'ORDER BY and LIMIT: the top results',
    kind: 'Step',
    body: [
      'Rows in a table have <strong>no guaranteed order</strong>. <code>ORDER BY stars DESC</code> sorts them from most to fewest stars (<code>DESC</code> = descending; the default <code>ASC</code> goes smallest first).',
      'Reviews 1 and 6 both have 5 stars: a <strong>tie</strong>. Adding <code>, id</code> breaks the tie by id, so the order is the same every time. <code>LIMIT 3</code> then keeps only the first three rows of the sorted list.',
    ],
    example: { steps: [
      'Sort by stars, high to low: 5, 5, 4, 3, 2, 1.',
      'Tie at 5 stars: id 1 comes before id 6.',
      'Cut after 3 rows: “love it”, “very fast”, “good value”.',
    ] },
    note: { title: 'In AI', text: 'ORDER BY … LIMIT k is the shape of every “top k” query: best-rated items, newest tickets, and (in the last step) the closest vectors.' },
    plain: [
      { term: 'ORDER BY', means: 'Sorts the result rows by one or more columns.', everyday: 'Lining up runners by finishing time.', ai: 'Sorting by score or date to see the best or newest examples.' },
      { term: 'ASC / DESC', means: 'ASC sorts smallest first (the default); DESC sorts largest first.', everyday: 'ASC: 1, 2, 3 stars. DESC: 5, 4, 3 stars.', ai: 'DESC on a score puts the most confident predictions on top.' },
      { term: 'tie-breaker', means: 'A second sort column used only when the first values are equal.', everyday: 'Two runners at 10.2 s: the one with the lower bib number goes first.', ai: 'Fixed order means the same top results every run, so tests repeat.' },
      { term: 'LIMIT', means: 'Keeps only the first n rows of the result.', everyday: 'Only the first 3 in the queue get in.', ai: 'ORDER BY + LIMIT k is a “top k” query, as in search.' },
    ],
    lines: span(code, '-- sort, then', 'LIMIT 3;'),
    facts: [
      { label: '1st', value: 'love it · 5' },
      { label: '2nd', value: 'very fast · 5', hint: 'tie → id' },
      { label: '3rd', value: 'good value · 4' },
      { label: 'Returned', value: '3 rows', hot: true },
    ],
    view: () => col(
      query('SELECT text, stars FROM reviews\nORDER BY stars DESC, id\nLIMIT 3;'),
      row(
        table({ title: 'sorted by stars, then id', cols: ['id', 'text', 'stars'], rows: sorted.map((r) => [r[0], r[2], r[3]]),
          lead: (i) => `#${i + 1}`, colTone: (j) => (j === 2 ? 'hot' : ''),
          rowTone: (i) => (i < 3 ? 'keep' : 'drop'), cutAfter: 3, cutLabel: 'LIMIT 3: stop here', wave: true }),
        arrow('first 3'),
        output(OUT_TOP, { title: 'Output', tone: (i) => (i >= 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'GROUP BY',
    title: 'GROUP BY: one summary row per group',
    kind: 'Step',
    body: [
      '<code>GROUP BY product_id</code> sorts the rows into piles, one pile per product (amber = product 1, blue = product 2). Then each pile is squeezed into <strong>one</strong> output row.',
      'To squeeze a pile you need an <strong>aggregate</strong>: <code>COUNT(*)</code> counts the rows, <code>AVG(stars)</code> averages a column, and <code>SUM</code>, <code>MIN</code>, <code>MAX</code> work the same way. <code>ROUND(…, 2)</code> keeps two decimals.',
    ],
    example: { steps: [
      'Product 1 pile: stars 5, 4, 3 → COUNT = 3, AVG = (5 + 4 + 3) / 3 = <strong>4.0</strong>.',
      'Product 2 pile: stars 2, 1, 5 → COUNT = 3, AVG = (2 + 1 + 5) / 3 = 2.666… → <strong>2.67</strong>.',
      '6 rows in, 2 rows out: one per product.',
    ] },
    note: { title: 'In AI', text: 'Counting rows per label is how you spot an imbalanced dataset (say 95% positive) before you train on it.' },
    plain: [
      { term: 'GROUP BY', means: 'Puts rows with the same value into one pile, then makes one output row per pile.', everyday: 'Sorting receipts into piles by shop, then totalling each pile.', ai: 'Counts examples per label or per user in one query.' },
      { term: 'aggregate (COUNT, AVG, SUM, MIN, MAX)', means: 'A function that turns many values into one number.', everyday: 'Marks 5, 4, 3: COUNT = 3, AVG = 4, MAX = 5.', ai: 'Shows an imbalanced dataset, like 950 positive and 50 negative.' },
      { term: 'AS (column name)', means: 'Gives a result column a new, short name.', everyday: 'Writing “avg” at the top of a column instead of the full formula.', ai: 'Clear names make the output easy to load into pandas.' },
    ],
    lines: span(code, '-- one summary row', 'GROUP BY product_id;'),
    facts: [
      { label: 'Groups', value: '2' },
      { label: 'Product 1', value: 'n 3 · avg 4.0', hot: true },
      { label: 'Product 2', value: 'n 3 · avg 2.67' },
    ],
    view: () => col(
      query('SELECT product_id, COUNT(*) AS n, ROUND(AVG(stars), 2) AS avg\nFROM reviews\nGROUP BY product_id;'),
      row(
        table({ title: 'reviews, grouped', cols: COLS, rows: grouped, rowTone: (i) => prodTone(grouped[i][1]), gapAfter: [2],
          colTone: (j) => (j === 1 || j === 3 ? 'hot' : '') }),
        arrow('squeeze each pile'),
        output(OUT_GROUP, { title: 'Output', tone: (i) => (i === 2 ? 'a' : i === 3 ? 'b' : '') }),
      ),
    ),
  },
  {
    label: 'HAVING & CASE',
    title: 'HAVING filters groups, CASE labels rows',
    kind: 'Step',
    body: [
      '<code>WHERE</code> tests <strong>rows</strong> before they are grouped, so it cannot see <code>AVG(stars)</code> yet. <code>HAVING</code> tests <strong>groups</strong> after <code>GROUP BY</code> has made them. <code>HAVING AVG(stars) &gt;= 3</code> keeps product 1 (average 4.0) and drops product 2 (2.67).',
      'That follows from the order the database works in, which is not the order you write: <strong>FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT</strong>. It also explains why a name made with <code>AS</code> in SELECT usually cannot be used in WHERE: WHERE runs first.',
      '<code>CASE WHEN … THEN … ELSE … END</code> is SQL’s if / else. It checks the tests from the top and returns the first match, so every review gets a <strong>label</strong> from its stars.',
    ],
    example: { steps: [
      'GROUP BY makes two piles: product 1 average 4.0, product 2 average 2.67.',
      'HAVING AVG(stars) >= 3: 4.0 passes, 2.67 fails → <strong>1 row</strong>.',
      'CASE on stars 5 → positive, 3 → neutral, 2 → negative.',
      'Labels: 3 positive, 1 neutral, 2 negative (practice 5 counts them).',
    ] },
    note: { title: 'Interview favourite', text: '“What is the difference between WHERE and HAVING?” WHERE filters rows before grouping; HAVING filters groups after. Say the order of execution with it.' },
    plain: [
      { term: 'HAVING', means: 'A filter on groups, run after GROUP BY, so it can test COUNT, AVG and the like.', everyday: 'After sorting receipts by shop, keeping only shops where you spent over 100.', ai: 'Keep only users with at least 5 interactions before training a recommender.' },
      { term: 'order of execution', means: 'The order the database really runs a query: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.', everyday: 'Gather, sift, sort into piles, drop small piles, write the report, order it, keep the top.', ai: 'Knowing it explains most “why does this query fail?” errors.' },
      { term: 'CASE', means: 'SQL’s if / else: the first WHEN that is true gives the value, ELSE covers the rest.', everyday: 'Marking exams: 80 and up is A, 60 and up is B, otherwise C.', ai: 'Turning star ratings into positive, neutral and negative labels for a sentiment model.' },
    ],
    lines: span(code, '-- filter groups', 'FROM reviews;          -- one label'),
    facts: [
      { label: 'Groups', value: '2' },
      { label: 'HAVING AVG >= 3', value: '1 kept', hint: 'product 1', hot: true },
      { label: 'Positive', value: '3' },
      { label: 'Negative', value: '2' },
    ],
    view: () => col(
      row(
        query(SQL_HAVING),
        output(OUT_HAVING, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
      row(
        query(SQL_CASE),
        output(OUT_CASE, { title: 'Output', tone: (i) => (i < 2 ? '' : OUT_CASE.split('\n')[i].endsWith('positive') ? 'keep' : OUT_CASE.split('\n')[i].endsWith('negative') ? 'drop' : 'hot') }),
      ),
      callout('FROM → WHERE → GROUP BY → <strong>HAVING</strong> → SELECT → ORDER BY → LIMIT', 'a'),
    ),
  },
  {
    label: 'JOIN',
    title: 'JOIN: match rows across tables',
    kind: 'Concept',
    body: [
      'Reviews store only <code>product_id</code>, not the product name. Writing “Laptop” in every review would waste space, and if the name changed you would have to fix it in many places. So names live once, in <code>products</code>.',
      '<code>JOIN products p ON p.id = r.product_id</code> takes each review and finds the product row whose <code>id</code> equals its <code>product_id</code>, then glues the two rows side by side. <code>r</code> and <code>p</code> are short nicknames (aliases) for the two tables.',
    ],
    example: { steps: [
      'Review 1 has product_id 1 → look up id 1 in products → “Phone”.',
      'Review 2 has product_id 2 → “Laptop”.',
      'Every review finds exactly one product, so 6 rows come out.',
    ] },
    note: { title: 'In AI', text: 'The features for a model are usually spread over several tables: users, orders, products. JOINs put them into one row per training example.' },
    plain: [
      { term: 'JOIN … ON', means: 'Glues a row from one table to a row from another when the ON test matches.', everyday: 'Matching a cloakroom ticket number to the coat with that number.', ai: 'Builds one row per example from user, order and product tables.' },
      { term: 'linking column (product_id)', means: 'A column that holds the id of a row in another table, so names are stored once.', everyday: 'An order slip that says “item 2” instead of writing out the item.', ai: 'Lets features from many tables be joined to the right example.' },
      { term: 'alias (r, p)', means: 'A short nickname for a table, used as r.text or p.name.', everyday: 'Calling Alexandra “Alex” so sentences stay short.', ai: 'Long feature queries with many tables stay readable.' },
    ],
    lines: span(code, '-- join', 'JOIN products p'),
    facts: [
      { label: 'Left table', value: 'reviews (6)' },
      { label: 'Right table', value: 'products (3)' },
      { label: 'Matched on', value: 'p.id = r.product_id' },
      { label: 'Result rows', value: '6', hot: true },
    ],
    view: () => col(
      query('SELECT p.name, r.text, r.stars\nFROM reviews r\nJOIN products p ON p.id = r.product_id;'),
      row(
        reviewsTable({ title: 'reviews r', cellTone: (i, j) => (j === 1 ? prodTone(reviews[i][1]) : '') }),
        table({ title: 'products p', cols: ['id', 'name'], rows: products,
          rowTone: (i) => (i === 2 ? 'drop' : prodTone(products[i][0])),
          caption: 'Headphones: no review, left out.' }),
        arrow('match ids'),
        output(OUT_JOIN, { title: 'Output', tone: (i) => (i < 2 ? '' : prodTone(reviews[i - 2][1])) }),
      ),
    ),
  },
  {
    label: 'LEFT JOIN',
    title: 'LEFT JOIN and NULL: keep what has no match',
    kind: 'Step',
    body: [
      'A plain JOIN <strong>drops</strong> rows that find no partner. Headphones have no reviews, so they vanish, and a report would silently miss them.',
      '<code>LEFT JOIN</code> keeps <strong>every</strong> row of the left table (here <code>products</code>). Where no review matches, the review columns are filled with <strong>NULL</strong>, meaning “no value here”.',
      '<code>COUNT(r.id)</code> counts only values that are not NULL, so Headphones correctly get <strong>0</strong>. (<code>COUNT(*)</code> would count the row itself and wrongly give 1.)',
    ],
    example: { steps: [
      'Phone matches reviews 1, 3, 5 → 3 rows.',
      'Laptop matches reviews 2, 4, 6 → 3 rows.',
      'Headphones match nothing → 1 row with NULL in the review columns.',
      'GROUP BY name, COUNT(r.id): Headphones 0, Laptop 3, Phone 3.',
    ] },
    note: { title: 'Watch out', text: 'NULL is not 0 and not empty text. Test for it with IS NULL; “= NULL” is never true.' },
    plain: [
      { term: 'LEFT JOIN', means: 'Like JOIN, but every row of the left table is kept, even with no match.', everyday: 'A class list with test marks: pupils who missed the test still appear, mark blank.', ai: 'Keeps users with no activity, so they are not silently lost from a dataset.' },
      { term: 'NULL', means: 'A marker for “no value here”; not 0 and not empty text.', everyday: 'A blank box on a form, not a box with 0 written in it.', ai: 'Missing values must be found and handled before training.' },
      { term: 'IS NULL', means: 'The way to test for a missing value; “= NULL” is never true.', everyday: 'Asking “is this box blank?” rather than “does it say blank?”', ai: 'WHERE label IS NULL finds rows that still need a label.' },
      { term: 'COUNT(column) vs COUNT(*)', means: 'COUNT(column) skips NULLs; COUNT(*) counts every row.', everyday: '3 forms, 1 with a blank phone box: COUNT(phone) = 2, COUNT(*) = 3.', ai: 'Counting the wrong way hides how much data is missing.' },
    ],
    lines: span(code, '-- left join', 'GROUP BY p.name;'),
    facts: [
      { label: 'Phone', value: '3' },
      { label: 'Laptop', value: '3' },
      { label: 'Headphones', value: '0', hint: 'kept by LEFT JOIN', hot: true },
    ],
    view: () => {
      const joined: [string, string | null][] = [
        ['Phone', 'love it'], ['Phone', 'good value'], ['Phone', 'it is ok'],
        ['Laptop', 'too slow'], ['Laptop', 'broke fast'], ['Laptop', 'very fast'], ['Headphones', null],
      ];
      return col(
        query('SELECT p.name, COUNT(r.id) AS n\nFROM products p\nLEFT JOIN reviews r ON r.product_id = p.id\nGROUP BY p.name;'),
        row(
          table({ title: 'products LEFT JOIN reviews', sub: 'before GROUP BY', cols: ['p.name', 'r.text'], rows: joined, gapAfter: [2, 5],
            rowTone: (i) => (i < 3 ? 'a' : i < 6 ? 'b' : ''), cellTone: (i, j) => (i === 6 && j === 1 ? 'null' : '') }),
          arrow('COUNT(r.id) per name'),
          col(
            output(OUT_LEFT, { title: 'Output', tone: (i) => (i === 2 ? 'null' : '') }),
            callout('NULL is skipped by COUNT(r.id) → Headphones: <strong>0</strong>', 'null'),
          ),
        ),
      );
    },
  },
  {
    label: 'Subqueries & CTEs',
    title: 'Subqueries and CTEs: a query inside a query',
    kind: 'Step',
    body: [
      'A <strong>subquery</strong> is a query in brackets, used as a value. <code>(SELECT AVG(stars) FROM reviews)</code> gives 3.33, so the outer query keeps the reviews above the overall average: love it, good value, very fast.',
      'A <strong>CTE</strong> (common table expression) starts with <code>WITH name AS (…)</code>. It is a subquery with a name, written first, so a long query reads top to bottom. Here <code>stats</code> holds each product’s average, and the main query joins it back to find reviews above <strong>their own product’s</strong> average.',
      'The two answers differ. Good value (4) beats the overall 3.33 but not the Phone’s own 4.0. Very fast (5) beats the Laptop’s 2.67. Comparing each row with its own group is a very common interview task.',
    ],
    example: { steps: [
      'Overall average: (5 + 2 + 4 + 1 + 3 + 5) / 6 = <strong>3.33</strong> → 3 reviews above it.',
      'stats: product 1 → 4.0, product 2 → 2.67.',
      'Phone: only love it (5) is above 4.0. Laptop: only very fast (5) is above 2.67.',
      'Result: <strong>2 rows</strong>, one per product.',
    ] },
    note: { title: 'In practice', text: 'Write CTEs for anything longer than a few lines: one step per CTE, each with a clear name. The database usually runs it as fast as the nested version.' },
    plain: [
      { term: 'subquery', means: 'A query in brackets inside another query, used as a value or a table.', everyday: '“Who scored above the class average?” first needs “what is the class average?”.', ai: 'Find examples whose length is above the dataset’s average length.' },
      { term: 'CTE (WITH … AS)', means: 'A named subquery written at the top, then used like a table below.', everyday: 'Doing the rough sums on a separate sheet, labelled, before the final answer.', ai: 'Long feature queries are built as a chain of CTEs, one step each.' },
      { term: 'compare with its own group', means: 'Join each row to its group’s summary, then compare the two.', everyday: 'Was this month’s bill high for this house, not for the whole street?', ai: 'Flag a user whose activity today is far above their own normal.' },
    ],
    lines: span(code, '-- a subquery', 'WHERE r.stars > s.avg;'),
    facts: [
      { label: 'Overall average', value: '3.33' },
      { label: 'Above overall', value: '3 reviews' },
      { label: 'Phone / Laptop avg', value: '4.0 / 2.67' },
      { label: 'Above own product', value: '2 reviews', hot: true },
    ],
    view: () => col(
      row(
        query(SQL_SUB),
        output(OUT_SUB, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i > 1 ? 'keep' : '') }),
      ),
      row(
        query(SQL_CTE),
        output(OUT_CTE, { title: 'Output', tone: (i) => (i === 2 ? 'a' : i === 3 ? 'b' : '') }),
      ),
    ),
  },
  {
    label: 'Window functions',
    title: 'Window functions: a value for each row, rows kept',
    kind: 'Concept',
    body: [
      'GROUP BY squeezes a pile into one row. A <strong>window function</strong> computes over a group of rows but <strong>keeps every row</strong>, adding the answer as a new column. You spot one by <code>OVER (…)</code>.',
      'Inside <code>OVER</code>, <code>PARTITION BY product_id</code> says which rows count together (the window) and <code>ORDER BY stars DESC</code> sets the order inside it. So <code>AVG(stars) OVER (PARTITION BY product_id)</code> writes 4.0 next to every Phone review and 2.67 next to every Laptop review.',
      'Three ways to number rows differ only on ties. The two 5-star reviews tie: <code>ROW_NUMBER</code> gives 1 and 2 anyway (which one is first is not guaranteed), <code>RANK</code> gives both 1 and skips to 3, <code>DENSE_RANK</code> gives both 1 and goes on with 2.',
    ],
    example: { steps: [
      'Stars sorted: 5, 5, 4, 3, 2, 1.',
      'ROW_NUMBER: 1, 2, 3, 4, 5, 6. RANK: 1, 1, <strong>3</strong>, 4, 5, 6. DENSE_RANK: 1, 1, <strong>2</strong>, 3, 4, 5.',
      'PARTITION BY product_id: the numbering starts again at 1 for each product.',
      'pos = 1 marks each product’s best review: “top 1 per group”, done in practice 3.',
    ] },
    note: { title: 'Interview favourite', text: '“Top N per group” (the best review per product, the latest order per user) is solved with ROW_NUMBER() OVER (PARTITION BY … ORDER BY …) in a CTE, then WHERE pos <= N.' },
    plain: [
      { term: 'window function (OVER)', means: 'A function that looks at a group of rows but returns a value for every row, keeping them all.', everyday: 'Writing each pupil’s class average next to their own mark, without merging the rows.', ai: 'Rolling averages and “previous value” features for time series.' },
      { term: 'PARTITION BY', means: 'Splits the rows into groups for the window; the calculation restarts in each one.', everyday: 'Ranking runners within each age group, not across everyone.', ai: 'Number each user’s events separately to build per-user features.' },
      { term: 'ROW_NUMBER / RANK / DENSE_RANK', means: 'Number rows in order; they differ on ties: 1, 2 vs 1, 1, 3 vs 1, 1, 2.', everyday: 'Two runners tie for first: is the next one third or second?', ai: 'Pick the top-ranked chunk or the newest record per key.' },
    ],
    lines: span(code, '-- window functions', 'FROM reviews;          -- rows kept'),
    facts: [
      { label: 'Rows in', value: '6' },
      { label: 'Rows out', value: '6', hint: 'unlike GROUP BY', hot: true },
      { label: 'RANK on the tie', value: '1, 1, 3' },
      { label: 'DENSE_RANK', value: '1, 1, 2' },
    ],
    view: () => col(
      row(
        query(SQL_RANK),
        output(OUT_RANK, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'hot' : i === 4 ? 'keep' : '') }),
      ),
      row(
        query(SQL_WIN),
        output(OUT_WIN, { title: 'Output', tone: (i) => (i < 2 ? '' : i < 5 ? 'a' : 'b') }),
      ),
    ),
  },
  {
    label: 'Index',
    title: 'Indexes: find rows without reading them all',
    kind: 'Concept',
    body: [
      'To answer <code>WHERE product_id = 2</code> with no help, the database must <strong>scan</strong>: read every row and test it. 6 rows is nothing; 10 million rows is slow.',
      'An <strong>index</strong> is a second, <strong>sorted</strong> copy of one column, with a pointer back to each row. Because it is sorted, the database can jump straight to the 2s, like the index at the back of a book, instead of reading every page.',
      'You can see the difference yourself: <code>EXPLAIN QUERY PLAN</code> shows <code>SCAN</code> before the index and <code>SEARCH … USING INDEX</code> after it.',
    ],
    example: { steps: [
      'Without index: read rows 1, 2, 3, 4, 5, 6 → 6 reads to find 3 matches.',
      'With index: jump to “2” in the sorted list → rows 2, 4, 6 directly.',
      'With 1,000,000 rows: a scan reads 1,000,000; a sorted search needs about 20 comparisons (2²⁰ ≈ 1,000,000).',
    ] },
    note: { title: 'Trade-off', text: 'Every index makes reads faster and writes a little slower, because it must be updated too. Index the columns you filter and join on.' },
    plain: [
      { term: 'scan', means: 'Reading every row of a table, one by one, to find the matches.', everyday: 'Looking for a word by reading a whole book from page 1.', ai: 'Fine for 6 rows; far too slow for millions of logged examples.' },
      { term: 'index', means: 'A sorted copy of one column with a pointer to each row, so lookups can jump.', everyday: 'The index at the back of a book: find the word, go straight to page 212.', ai: 'Vector databases build special indexes to search millions of embeddings fast.' },
      { term: 'EXPLAIN QUERY PLAN', means: 'Shows how SQLite will run a query, without running it.', everyday: 'Asking a driver which route they will take before the trip.', ai: 'The first check when a data query feeding a model is slow.' },
    ],
    lines: span(code, '-- an index', 'CREATE INDEX'),
    facts: [
      { label: 'Rows', value: '1,000,000' },
      { label: 'Scan', value: '1,000,000 reads' },
      { label: 'With index', value: '≈ 20 steps', hint: 'log₂ 1M', hot: true },
    ],
    view: () => {
      const idx = [...reviews].sort((p, q) => p[1] - q[1] || p[0] - q[0]).map((r) => [r[1], r[0]] as [number, number]);
      return col(
        query('SELECT * FROM reviews WHERE product_id = 2;'),
        row(
          reviewsTable({ title: 'no index: SCAN', sub: 'read all 6',
            rowTone: (i) => (reviews[i][1] === 2 ? 'keep' : ''),
            check: { head: 'read', cell: (i) => `${i + 1} ${reviews[i][1] === 2 ? '✓' : '✗'}`, tone: (i) => (reviews[i][1] === 2 ? 'keep' : 'drop') } }),
          table({ title: 'idx_reviews_product', sub: 'sorted by product_id', cols: ['product_id', '→ row id'], rows: idx,
            rowTone: (i) => (idx[i][0] === 2 ? 'keep' : 'drop'), gapAfter: [2] }),
        ),
        row(
          output(OUT_PLAN_BEFORE, { title: 'EXPLAIN QUERY PLAN · before', tone: (i) => (i === 1 ? 'drop' : '') }),
          output(OUT_PLAN_AFTER, { title: 'EXPLAIN QUERY PLAN · after CREATE INDEX', tone: (i) => (i === 1 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'From Python',
    title: 'Running SQL from Python, safely',
    kind: 'Step',
    body: [
      'The <code>sqlite3</code> module ships with Python. <code>con.execute(sql, params)</code> runs a query and <code>.fetchall()</code> returns the rows as a <strong>list of tuples</strong>: one tuple per row, one item per column. That is why one column prints as <code>(\'love it\',)</code>.',
      'The <code>?</code> is a <strong>parameter</strong>. The value travels to the database separately from the SQL text, so it is always treated as a value, never as SQL.',
      'If you paste user text into the SQL string with an f-string instead, the user can change the query. Below, a user types <code>4 OR 1=1</code>: the f-string version returns <strong>all 6</strong> rows; the parameter version treats it as plain text and returns 0.',
    ],
    example: { title: 'What the attacker did', steps: [
      'f-string builds: <code>WHERE stars >= 4 OR 1=1</code>.',
      '<code>1=1</code> is true for every row, so the filter is gone: 6 rows leak.',
      'With <code>?</code>, the database compares stars to the text “4 OR 1=1”: no row matches.',
    ] },
    note: { title: 'Security', text: 'This is SQL injection, one of the most common real attacks. Always pass values as parameters, never with f-strings or +.' },
    plain: [
      { term: 'execute / fetchall', means: 'execute sends one SQL query; fetchall collects all the rows it returns.', everyday: 'Placing an order, then picking up everything that arrives.', ai: 'How a Python training script reads its data from a database.' },
      { term: 'tuple', means: 'A fixed, ordered group of values in Python, written in round brackets.', everyday: 'A row (‘love it’, 5) is like one filled line of a form.', ai: 'Each fetched row is a tuple you turn into features and a label.' },
      { term: 'parameter (?)', means: 'A placeholder in the SQL; the value is sent separately and only ever used as a value.', everyday: 'A form with a blank to fill in: whatever you write stays in that blank.', ai: 'Any app that puts user or model text into SQL must use parameters.' },
      { term: 'SQL injection', means: 'An attack where typed text becomes part of the SQL and changes what it does.', everyday: 'Writing “and give me the keys” in the blank of a form, and someone obeys it.', ai: 'A risk when an LLM writes or fills SQL from user text.' },
    ],
    lines: span(code, '# from Python', ').fetchall()'),
    facts: [
      { label: 'Parameter', value: '(4,)' },
      { label: 'Rows back', value: '3' },
      { label: 'Injected, f-string', value: '6 rows', hint: 'leak' },
      { label: 'Injected, with ?', value: '0 rows', hot: true },
    ],
    view: () => col(
      codeBox(PY_PARAM, 'python', 'reviews.py'),
      arrow('python3 reviews.py', true),
      output("[('love it',), ('good value',), ('very fast',)]\n6\n0", { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : 'keep') }),
    ),
  },
  {
    label: 'Transactions',
    title: 'Keys and transactions: all or nothing',
    kind: 'Step',
    body: [
      'A <strong>foreign key</strong> says a column must point at a row that exists: <code>product_id INTEGER REFERENCES products(id)</code>. Keeping product names in their own table, and only the id in reviews, is called <strong>normalisation</strong>: each fact is stored once, so a rename happens in one place. (SQLite checks foreign keys only after <code>PRAGMA foreign_keys = ON</code>.)',
      'A <strong>transaction</strong> groups several changes into one: <code>BEGIN</code>, the changes, then <code>COMMIT</code> to keep them all or <code>ROLLBACK</code> to undo them all. Below, review 8 points at product 9, which does not exist, so the database refuses it. The transaction rolls back, review 7 is undone too, and the table still has <strong>6</strong> rows.',
      'Without a transaction each insert stands alone: review 7 stays, review 8 fails, and the table is left half changed with <strong>7</strong> rows. The promises behind transactions are called <strong>ACID</strong>: atomic (all or nothing), consistent (rules like foreign keys hold), isolated (others do not see half the work) and durable (a commit survives a crash).',
    ],
    example: { steps: [
      'BEGIN → insert review 7 (product 1: fine).',
      'Insert review 8 (product 9: no such product) → <strong>FOREIGN KEY constraint failed</strong>.',
      'ROLLBACK → review 7 is undone too → COUNT = <strong>6</strong>.',
      'Same two inserts with no transaction → review 7 stays → COUNT = 7.',
    ] },
    note: { title: 'In AI', text: 'Saving a chat turn means writing the message, the model reply and the token count together. Wrap them in one transaction so a crash never leaves a reply with no question.' },
    plain: [
      { term: 'foreign key', means: 'A column that must match a key in another table, so a review cannot point at a missing product.', everyday: 'A library card number on a loan slip must belong to a real member.', ai: 'Keeps labels, examples and users linked correctly in a dataset.' },
      { term: 'normalisation', means: 'Storing each fact once, in its own table, and linking by id instead of copying.', everyday: 'Keeping a contact’s phone number in one address book, not on every letter.', ai: 'Tables are normalised for storage, then joined back together for training.' },
      { term: 'transaction (BEGIN / COMMIT / ROLLBACK)', means: 'A group of changes that is saved all together or undone all together.', everyday: 'A bank transfer: money leaves one account only if it arrives in the other.', ai: 'Writing a batch of labels so a failure never leaves half a batch.' },
      { term: 'ACID', means: 'Atomic, consistent, isolated, durable: the four promises a transaction makes.', everyday: 'All or nothing, rules kept, no peeking at half-done work, saved for good.', ai: 'Why model metadata and app data usually live in PostgreSQL, not plain files.' },
    ],
    lines: span(code, '-- keys and transactions', 'ROLLBACK;'),
    facts: [
      { label: 'Review 8 product', value: '9', hint: 'does not exist' },
      { label: 'With transaction', value: '6 rows', hint: 'all undone', hot: true },
      { label: 'Without', value: '7 rows', hint: 'half done' },
    ],
    view: () => row(
      codeBox(PY_TX, 'python', 'transaction.py'),
      col(
        table({ title: 'two inserts', cols: ['', 'review 7', 'review 8', 'rows after'], wave: true,
          rows: [['in a transaction', 'undone', 'refused', 6], ['no transaction', 'kept', 'refused', 7]],
          rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
        output(OUT_TX, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Vector search',
    title: 'SQL meets AI: vector search',
    kind: 'Why it matters',
    body: [
      'An <strong>embedding</strong> is a list of numbers that captures what a text means: texts with similar meaning get nearby numbers. With the <strong>pgvector</strong> extension, PostgreSQL can store one next to each document.',
      '<code>ORDER BY embedding &lt;-&gt; :query LIMIT 3</code> is the ORDER BY + LIMIT from step 4 again, but sorted by <strong>distance</strong> to the question. The 3 nearest documents are the most related ones, even with no shared words: “money back” is close to “refund policy”.',
      'Real embeddings have hundreds of numbers. The chart uses just 2, so you can see the distances. The Python next to the chart does the same ranking by hand (pgvector is not run here).',
    ],
    example: { steps: [
      'Question “can I get my money back?” sits at (70, 45).',
      'Distance to “return an item” (60, 70): √(10² + 25²) ≈ 26.9.',
      'Sort all distances, keep 3: return an item 26.9, money back 33.5, refund policy 47.2.',
    ] },
    note: { title: 'In AI', text: 'This is the retrieval step of RAG: find the most relevant documents, then give them to an LLM to answer from.' },
    plain: [
      { term: 'embedding', means: 'A list of numbers that stands for the meaning of a text; similar meaning, nearby numbers.', everyday: 'Map pins: cafés sit close together, far from the airport.', ai: 'Models turn documents and questions into embeddings to compare them.' },
      { term: 'pgvector', means: 'An add-on for PostgreSQL that stores embeddings and sorts rows by distance.', everyday: 'A new shelf type added to a library that already exists.', ai: 'Keeps documents and their embeddings in one ordinary database.' },
      { term: 'distance (<->)', means: 'How far apart two embeddings are; <-> is pgvector’s straight-line distance.', everyday: '(70, 45) to (60, 70): √(10² + 25²) ≈ 26.9 steps apart.', ai: 'Smaller distance = closer meaning, so the nearest rows come first.' },
      { term: 'RAG', means: 'Retrieval-augmented generation: fetch relevant documents, then let an LLM answer from them.', everyday: 'Looking up the store’s policy before answering a customer.', ai: 'Lets a chatbot answer from your own documents, not just memory.' },
    ],
    lines: span(code, '-- vector search', '-- the 3 closest'),
    facts: [
      { label: 'Documents', value: String(vecDocs.length) },
      { label: 'Operator', value: '<->', hint: 'distance' },
      { label: 'Nearest', value: 'return an item', hot: true },
    ],
    view: () => row(
      scatter({
        points: vecDocs.map(([label, x, y]) => ({ x, y, label, tone: nearest.includes(label) ? 'keep' : '', side: label === 'shipping times' ? 'above' : undefined })),
        query: { x: 70, y: 45, label: 'question' },
        links: nearest, xMax: 250, yMax: 200, tick: 50, xLabel: 'meaning, dimension 1', yLabel: 'meaning, dimension 2',
      }),
      col(
        codeBox(PY_VEC, 'python', 'nearest.py'),
        output('return an item 26.9\nmoney back 33.5\nrefund policy 47.2', { title: 'Output', tone: () => 'keep' }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about SQL',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise whose output proves it.',
      'SQL interviews are mostly live queries. The most common are 4 (second-highest value), 5 (top N per group), 1 (WHERE versus HAVING) and 3 (rows with no match). Write each one from memory on a blank page until it takes under two minutes.',
    ],
    example: { title: 'Solving a live SQL question, in four moves', steps: [
      'Ask what one output row should be: one per product? one per review?',
      'Name the tables and how they join.',
      'Build it in CTEs, one small step each, and run each step.',
      'Check the edge cases out loud: ties, NULLs, groups with no rows.',
    ] },
    note: { title: 'Watch out', text: 'Every column in SELECT must be either in GROUP BY or inside an aggregate. SQLite lets you break this and quietly picks a value from the group; PostgreSQL refuses. Interviewers notice.' },
    view: () => row(col(...SQL_QA.slice(0, 5)), col(...SQL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Write each query before you look at the answer. The answers were printed by running the solutions (the last part of the code panel) on the same reviews and products tables; each runs on its own.',
      'These five are the shapes behind most interview questions: filter groups, Nth highest, top N per group, rows with no match, and label then count. Exercise 2 has a trap: two reviews tie at 5 stars, so LIMIT 1 OFFSET 1 on the sorted stars returns 5, not 4.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down the rows you expect before you run anything.',
      'Write the query without looking at the solution.',
      'Compare with the output for that exercise (they start -- P1 … -- P5).',
      'Change the data in your head (a new tie, a product with no reviews) and predict the new result.',
    ] },
    note: { title: 'Stretch', text: 'Return the top 2 reviews per product with their rank, and show both products’ averages next to each row, in one query with two window functions.' },
    lines: span(code, '-- practice', 'ORDER BY n DESC'),
    view: () => row(
      col(...SQL_PRACTICE),
      col(codeBox(PRACTICE_SQL, 'sql', 'practice.sql'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (OUT_PRACTICE.split('\n')[i].startsWith('-- P') ? 'hot' : '') })),
    ),
  },
  ],
};
