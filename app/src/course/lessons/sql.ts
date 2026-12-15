// 02 · SQL: tables, SELECT, WHERE, ORDER BY / LIMIT, GROUP BY, JOIN,
// LEFT JOIN and NULL, indexes, parameters from Python, vector search.
//
// Drawn as flat 2D diagrams: the real table, the query, and the exact output
// that sqlite3 3.43 prints for it (every output below was run, not typed).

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

-- join: match rows from two tables
SELECT p.name, r.text, r.stars
FROM reviews r
JOIN products p ON p.id = r.product_id;

-- left join: keep products with no reviews
SELECT p.name, COUNT(r.id) AS n
FROM products p
LEFT JOIN reviews r ON r.product_id = p.id
GROUP BY p.name;              -- Headphones: 0

-- an index: find rows without reading them all
CREATE INDEX idx_reviews_product ON reviews (product_id);

# from Python: values go in as parameters
import sqlite3
con = sqlite3.connect("shop.db")
rows = con.execute(
    "SELECT text FROM reviews WHERE stars >= ?", (4,)
).fetchall()

-- vector search with pgvector (PostgreSQL)
SELECT text FROM docs
ORDER BY embedding <-> :query_embedding
LIMIT 3;                      -- the 3 closest in meaning`;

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
  ],
};
