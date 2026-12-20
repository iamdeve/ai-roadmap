// 03 · Pandas: Series and DataFrame, read_csv and a first look, loc / iloc,
// boolean filters, missing values, duplicates, concat and dtypes, new columns
// and sorting, groupby, transform and pivot_table, merge, text cleaning with
// .str and apply, chained assignment and speed, value_counts, and a train /
// test split saved as JSONL, a toolkit of everyday functions (dates and time
// series, bins and encoding, reshaping, files and scale); then fourteen
// interview questions and eight practice exercises.
//
// One small dataset runs through the whole lesson: 8 support tickets in
// tickets.csv, plus customers.csv for the merge. Every output below was
// printed by pandas 2.0.3 on Python 3.11 (run, not typed); the duplicates,
// transform, chained-assignment and practice parts ran in the same script on
// pandas 3.1.2 with Python 3.13, which reprinted the older outputs the same
// apart from the dtype names in df.info(). The four toolkit steps and practice
// 6 to 8 ran on pandas 3.1.2 with Python 3.13 in December 2026; the timings
// are one run on the course's build machine.

import type { Lesson } from '../types';
import { arrow, bar, callout, code as codeBox, col, dots, output, query, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
type Ticket = [id: number, date: string, customer: number, text: string | null, label: string, rating: number | null];
/** tickets.csv, as read_csv loads it (index 0–7). */
const tickets: Ticket[] = [
  [1, '2026-11-02', 101, 'App crashes on login', 'bug', 2],
  [2, '2026-11-02', 102, 'Charged twice this month', 'billing', 1],
  [3, '2026-11-03', 103, 'How do I export my data?', 'question', 4],
  [4, '2026-11-04', 101, 'Refund still not received', 'billing', null],
  [5, '2026-11-05', 104, 'Dark mode please!', 'question', 5],
  [6, '2026-11-05', 102, 'Crash when uploading a photo', 'bug', 3],
  [7, '2026-11-06', 105, null, 'bug', 2],
  [8, '2026-11-07', 103, '  Invoice shows WRONG amount ', 'billing', 2],
];
const COLS = ['id', 'date', 'customer', 'text', 'label', 'rating'];
const customers: [number, string][] = [[101, 'pro'], [102, 'free'], [103, 'pro'], [105, 'free']];

/** pandas prints a missing value as NaN; show it that way, in the "missing" colour. */
const show = (v: string | number | null) => (v === null ? 'NaN' : v);
const fl = (v: number | null) => (v === null ? 'NaN' : v.toFixed(1));
const isNaN_ = (v: unknown) => v === 'NaN';
const nanTone = (rows: (string | number)[][]) => (i: number, j: number): Tone => (isNaN_(rows[i][j]) ? 'null' : '');

/** Amber = billing, blue = bug, green = question. */
const labelTone = (l: string): Tone => (l === 'billing' ? 'a' : l === 'bug' ? 'b' : 'keep');

/** After fillna(2.0) + dropna(text): 7 rows, index 0–5 and 7. */
const cleaned = tickets.filter((t) => t[3] !== null).map((t) => [...t] as Ticket);
cleaned.forEach((t) => { if (t[5] === null) t[5] = 2; });
const cleanIdx = tickets.map((_, i) => i).filter((i) => tickets[i][3] !== null);

const fullRows = tickets.map((t) => [t[0], t[1], t[2], show(t[3]), t[4], fl(t[5])]);

// ---------------------------------------------------------------- snippets (each one was run, in this order)
const PY_SERIES = `import pandas as pd
df = pd.read_csv("tickets.csv", parse_dates=["date"])
r = df["rating"]
print(type(df).__name__, df.shape)
print(type(r).__name__, r.shape)
print(r.head(3))`;
const OUT_SERIES = `DataFrame (8, 6)
Series (8,)
0    2.0
1    1.0
2    4.0
Name: rating, dtype: float64`;

const PY_LOOK = `print(df.head(3))
df.info()
print(df["rating"].describe())`;
const OUT_HEAD = `   id       date  customer                      text     label  rating
0   1 2026-11-02       101      App crashes on login       bug     2.0
1   2 2026-11-02       102  Charged twice this month   billing     1.0
2   3 2026-11-03       103  How do I export my data?  question     4.0`;
const OUT_INFO = `<class 'pandas.core.frame.DataFrame'>
RangeIndex: 8 entries, 0 to 7
Data columns (total 6 columns):
 #   Column    Non-Null Count  Dtype
---  ------    --------------  -----
 0   id        8 non-null      int64
 1   date      8 non-null      datetime64[ns]
 2   customer  8 non-null      int64
 3   text      7 non-null      object
 4   label     8 non-null      object
 5   rating    7 non-null      float64
dtypes: datetime64[ns](1), float64(1), int64(2), object(2)
memory usage: 516.0+ bytes`;
const OUT_DESCRIBE = `count    7.000000
mean     2.714286
std      1.380131
min      1.000000
25%      2.000000
50%      2.000000
75%      3.500000
max      5.000000
Name: rating, dtype: float64`;

const PY_SELECT = `print(df.loc[2, "text"])
print(df.loc[1:3, ["text", "label"]])
print(df.iloc[1:3, [3, 4]])`;
const OUT_SELECT = `How do I export my data?
                        text     label
1   Charged twice this month   billing
2   How do I export my data?  question
3  Refund still not received   billing
                       text     label
1  Charged twice this month   billing
2  How do I export my data?  question`;

const PY_FILTER = `mask = df["rating"] <= 2
print(mask.sum())
low = df[mask]
print(low[["id", "text", "rating"]])
bugs = df[(df["rating"] <= 2)
          & (df["label"] == "bug")]
print(bugs["id"].tolist())`;
const OUT_FILTER = `4
   id                           text  rating
0   1           App crashes on login     2.0
1   2       Charged twice this month     1.0
6   7                            NaN     2.0
7   8    Invoice shows WRONG amount      2.0
[1, 7]`;

const PY_MISSING = `print(df.isna().sum())
med = df["rating"].median()
print(med)
df["rating"] = df["rating"].fillna(med)
df = df.dropna(subset=["text"])
print(df.shape)
print(df.index.tolist())`;
const OUT_MISSING = `id          0
date        0
customer    0
text        1
label       0
rating      1
dtype: int64
2.0
(7, 6)
[0, 1, 2, 3, 4, 5, 7]`;

const PY_DUP = `dup = pd.concat([df, df.iloc[[0]]])
print(len(dup), dup.duplicated().sum(), len(dup.drop_duplicates()))
print(df.duplicated(subset=["customer"]).sum())
big = pd.Series(["bug", "billing", "question"] * 100_000)
cat = big.astype("category")
print(big.memory_usage(deep=True) // 1000, "KB ->", cat.memory_usage(deep=True) // 1000, "KB")
print(pd.to_numeric(pd.Series(["4", "five", "2"]), errors="coerce").tolist())
print(df["date"].dt.day_name().head(3).tolist())`;
const OUT_DUP = `8 1 7
3
16500 KB -> 300 KB
[4.0, nan, 2.0]
['Monday', 'Monday', 'Tuesday']`;

const PY_NEWCOL = `df["unhappy"] = df["rating"] <= 2
queue = df.sort_values(["rating", "date"],
                       ascending=[True, False])
print(queue[["id", "date", "rating", "unhappy"]])`;
const OUT_NEWCOL = `   id       date  rating  unhappy
1   2 2026-11-02     1.0     True
7   8 2026-11-07     2.0     True
3   4 2026-11-04     2.0     True
0   1 2026-11-02     2.0     True
5   6 2026-11-05     3.0    False
2   3 2026-11-03     4.0    False
4   5 2026-11-05     5.0    False`;

const PY_GROUP = `stats = df.groupby("label").agg(
    n=("id", "count"),
    avg_rating=("rating", "mean"),
    unhappy=("unhappy", "sum"),
)
print(stats.round(2))`;
const OUT_GROUP = `          n  avg_rating  unhappy
label
billing   3        1.67        3
bug       2        2.50        1
question  2        4.50        0`;

const PY_TRANSFORM = `df["label_avg"] = df.groupby("label")["rating"].transform("mean")
df["rank"] = df.groupby("label")["rating"].rank(method="first")
print(df[["id", "label", "rating", "label_avg", "rank"]].round(2))
grid = df.pivot_table(index="label", columns="unhappy",
                      values="id", aggfunc="count", fill_value=0)
print(grid)
long = grid.reset_index().melt(id_vars="label", value_name="tickets")
print(long.shape)`;
const OUT_TRANSFORM = `   id     label  rating  label_avg  rank
0   1       bug     2.0       2.50   1.0
1   2   billing     1.0       1.67   1.0
2   3  question     4.0       4.50   1.0
3   4   billing     2.0       1.67   2.0
4   5  question     5.0       4.50   2.0
5   6       bug     3.0       2.50   2.0
7   8   billing     2.0       1.67   3.0
unhappy   False  True 
label                 
billing       0      3
bug           1      1
question      2      0
(6, 3)`;

const PY_MERGE = `customers = pd.read_csv("customers.csv")
inner = df.merge(customers, on="customer")
print(len(inner))
df = df.merge(customers, on="customer",
              how="left")
print(df[["id", "customer", "plan"]])`;
const OUT_MERGE = `6
   id  customer  plan
0   1       101   pro
1   2       102  free
2   3       103   pro
3   4       101   pro
4   5       104   NaN
5   6       102  free
6   8       103   pro`;

const PY_TEXT = `df["text"] = df["text"].str.strip().str.lower()
df["n_words"] = df["text"].str.split().str.len()
df["crash"] = df["text"].apply(lambda t: "crash" in t)
print(df[["text", "n_words", "crash"]])`;
const OUT_TEXT = `                           text  n_words  crash
0          app crashes on login        4   True
1      charged twice this month        4  False
2      how do i export my data?        6  False
3     refund still not received        4  False
4             dark mode please!        3  False
5  crash when uploading a photo        5   True
6    invoice shows wrong amount        4  False`;
/** One value through the same steps, in plain Python (run too). */
const PY_PIPE = `t = "  Invoice shows WRONG amount "
print(repr(t.strip()))
print(repr(t.strip().lower()))
print(t.strip().lower().split())
print(len(t.strip().lower().split()))`;
const OUT_PIPE = `'Invoice shows WRONG amount'
'invoice shows wrong amount'
['invoice', 'shows', 'wrong', 'amount']
4`;

const PY_CHAIN = `import time, warnings
t = df.copy()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    t[t["crash"]]["n_words"] = 0      # two brackets: a temporary copy
print(t["n_words"].tolist(), w[0].category.__name__)
t.loc[t["crash"], "n_words"] = 0       # one .loc: changes t
print(t["n_words"].tolist())
s = pd.Series(range(1_000_000))
a = time.perf_counter(); s.apply(lambda x: x * 2)
b = time.perf_counter(); s * 2
c = time.perf_counter()
print(f"apply {(b - a) * 1000:.0f} ms, vectorised {(c - b) * 1000:.1f} ms")`;
const OUT_CHAIN = `[4, 4, 6, 4, 3, 5, 4] ChainedAssignmentError
[0, 4, 6, 4, 3, 0, 4]
apply 192 ms, vectorised 1.5 ms`;

const PY_COUNTS = `print(df["label"].value_counts())
print(df["label"].value_counts(normalize=True).round(2))`;
const OUT_COUNTS = `label
billing     3
bug         2
question    2
Name: count, dtype: int64
label
billing     0.43
bug         0.29
question    0.29
Name: proportion, dtype: float64`;

const PY_SPLIT = `test = df.groupby("label").sample(n=1, random_state=0)
train = df.drop(test.index)
print(len(train), len(test))
cols = ["text", "label"]
train[cols].to_json("train.jsonl", orient="records",
                    lines=True)
test[cols].to_json("test.jsonl", orient="records",
                   lines=True)
df.to_csv("tickets_clean.csv", index=False)`;
const OUT_SPLIT = '4 3';
const OUT_TRAIN = `{"text":"charged twice this month","label":"billing"}
{"text":"how do i export my data?","label":"question"}
{"text":"refund still not received","label":"billing"}
{"text":"crash when uploading a photo","label":"bug"}`;
// toolkit steps added Dec 2026 (pandas 3.1.2, Python 3.13; each re-reads the raw files)
const PY_DATES = String.raw`import pandas as pd
t = pd.read_csv("tickets.csv")
print(t["date"].dtype)                                   # read as text
t["date"] = pd.to_datetime(t["date"], format="%Y-%m-%d")
print(t["date"].dtype, t["date"].dt.day_name().head(3).tolist(), t["date"].dt.isocalendar().week.iloc[0])
daily = t.set_index("date").resample("D")["id"].count()   # one row per day
print(daily.rename(index=lambda d: d.strftime("%b %d")).to_dict())
print(daily.rolling(3, min_periods=1).mean().round(2).tolist())
weekly = pd.Series([100, 110, 99, 120], index=pd.date_range("2026-11-01", periods=4, freq="W"))
print(weekly.shift(1).tolist())        # last week's value on this week's row
print(weekly.diff().tolist(), weekly.pct_change().round(3).tolist(), weekly.cumsum().tolist())
print(pd.Series([1.0, None, None, 4.0]).interpolate().tolist())`;
const OUT_DATES = String.raw`str
datetime64[us] ['Monday', 'Monday', 'Tuesday'] 45
{'Nov 02': 2, 'Nov 03': 1, 'Nov 04': 1, 'Nov 05': 2, 'Nov 06': 1, 'Nov 07': 1}
[2.0, 1.5, 1.33, 1.33, 1.33, 1.33]
[nan, 100.0, 110.0, 99.0]
[nan, 10.0, -11.0, 21.0] [nan, 0.1, -0.1, 0.212] [100, 210, 309, 429]
[1.0, 2.0, 3.0, 4.0]`;
const PY_BINS = String.raw`import pandas as pd
t = pd.read_csv("tickets.csv")
t["mood"] = pd.cut(t["rating"], bins=[0, 2, 3, 5], labels=["bad", "ok", "good"])
print(t[["rating", "mood"]].T.to_string(header=False))
t["len"] = t["text"].str.len()
t["size"] = pd.qcut(t["len"], q=2, labels=["short", "long"])   # equal-count groups
print(t["size"].value_counts().to_dict())
print(pd.get_dummies(t["label"], dtype=int).head(3).to_dict("list"))
t["team"] = t["label"].map({"bug": "engineering", "billing": "finance", "question": "support"})
print(t["team"].unique().tolist(), t["customer"].nunique())
print(t.nlargest(2, "rating")["id"].tolist(), t["rating"].idxmax())   # idxmax gives the row label
print(t["rating"].rank(method="dense").tolist())
print(t["rating"].clip(lower=2).tolist())`;
const OUT_BINS = String.raw`rating  2.0  1.0   4.0  NaN   5.0  3.0  2.0  2.0
mood    bad  bad  good  NaN  good   ok  bad  bad
{'short': 4, 'long': 3}
{'billing': [0, 1, 0], 'bug': [1, 0, 0], 'question': [0, 0, 1]}
['engineering', 'finance', 'support'] 5
[5, 3] 4
[2.0, 1.0, 4.0, nan, 5.0, 3.0, 2.0, 2.0]
[2.0, 2.0, 4.0, nan, 5.0, 3.0, 2.0, 2.0]`;
const PY_RESHAPE = String.raw`import pandas as pd
wide = pd.DataFrame({"model": ["a", "b"], "acc_jan": [0.81, 0.78], "acc_feb": [0.84, 0.83]})
long = wide.melt(id_vars="model", var_name="month", value_name="acc")   # wide -> long
print(long.to_string(index=False))
print(long.pivot(index="model", columns="month", values="acc").to_dict())   # long -> wide
t = pd.read_csv("tickets.csv").merge(pd.read_csv("customers.csv"), on="customer", how="left")
g = t.groupby(["plan", "label"])["id"].count()                         # a 2-level index
print(g.index.nlevels, g.to_dict())
print(g.unstack(fill_value=0).to_string())
print(pd.crosstab(t["label"], t["plan"].fillna("none")).to_string())
tags = pd.DataFrame({"id": [1, 2], "tags": [["login", "crash"], ["billing"]]})
print(tags.explode("tags").values.tolist())
print(pd.concat([wide[["model"]], wide[["acc_feb"]]], axis=1).columns.tolist())`;
const OUT_RESHAPE = String.raw`model   month  acc
    a acc_jan 0.81
    b acc_jan 0.78
    a acc_feb 0.84
    b acc_feb 0.83
{'acc_feb': {'a': 0.84, 'b': 0.83}, 'acc_jan': {'a': 0.81, 'b': 0.78}}
2 {('free', 'billing'): 1, ('free', 'bug'): 2, ('pro', 'billing'): 2, ('pro', 'bug'): 1, ('pro', 'question'): 1}
label  billing  bug  question
plan                         
free         1    2         0
pro          2    1         1
plan      free  none  pro
label                    
billing      1     0    2
bug          2     0    1
question     0     1    1
[[1, 'login'], [1, 'crash'], [2, 'billing']]
['model', 'acc_feb']`;
const PY_FILES = String.raw`import pandas as pd, numpy as np, sqlite3, os, time
t = pd.read_csv("tickets.csv", usecols=["id", "label", "rating"], dtype={"label": "category"})
print(t.dtypes.astype(str).to_dict())
total = 0
for chunk in pd.read_csv("tickets.csv", chunksize=3):     # 3 rows at a time: files bigger than memory
    total += chunk["rating"].sum()
print(total)
con = sqlite3.connect(":memory:")
t.to_sql("tickets", con, index=False)
print(pd.read_sql("SELECT label, AVG(rating) AS avg FROM tickets GROUP BY label", con).round(2).values.tolist())
con.close()
pd.read_csv("tickets.csv").to_json("t.jsonl", orient="records", lines=True)
print(pd.read_json("t.jsonl", lines=True).shape)
big = pd.DataFrame({"user": np.arange(200000) % 500, "label": np.random.default_rng(0).choice(["bug", "billing", "question"], 200000), "score": np.random.default_rng(1).random(200000)})
big.to_csv("big.csv", index=False); big.to_parquet("big.parquet")
print(os.path.getsize("big.csv") // 1024, "KB csv,", os.path.getsize("big.parquet") // 1024, "KB parquet")
t0 = time.perf_counter(); s1 = sum(r.score * 2 for r in big.itertuples()); t1 = time.perf_counter()
s2 = (big["score"] * 2).sum(); t2 = time.perf_counter()
print("itertuples %.0f ms, vectorised %.1f ms, same: %s" % ((t1 - t0) * 1000, (t2 - t1) * 1000, np.isclose(s1, s2)))
out = (pd.read_csv("tickets.csv")
       .dropna(subset=["text"])
       .assign(text=lambda d: d["text"].str.strip().str.lower(), n_words=lambda d: d["text"].str.split().str.len())
       .pipe(lambda d: d[d["n_words"] >= 4]))
print(out[["id", "n_words"]].values.tolist())`;
const OUT_FILES = String.raw`{'id': 'int64', 'label': 'category', 'rating': 'float64'}
19.0
[['billing', 1.5], ['bug', 2.33], ['question', 4.5]]
(8, 6)
5870 KB csv, 1918 KB parquet
itertuples 335 ms, vectorised 2.4 ms, same: True
[[1, 4], [2, 4], [3, 6], [4, 4], [6, 5], [8, 4]]`;
const PY_PRACTICE = `raw = pd.read_csv("tickets.csv", parse_dates=["date"])
cust = pd.read_csv("customers.csv")

# P1: average rating per customer, worst first
p1 = raw.groupby("customer")["rating"].mean().sort_values()
print("P1", p1.round(2).to_dict())

# P2: the lowest-rated ticket in each label
p2 = raw.loc[raw.groupby("label")["rating"].idxmin(), ["label", "id"]]
print("P2", p2.values.tolist())

# P3: tickets per day, days with none shown as 0
p3 = raw.set_index("date").resample("D").size()
print("P3", p3.tolist(), len(p3))

# P4: a duplicated key makes a merge grow rows
bad = pd.concat([cust, pd.DataFrame({"customer": [101], "plan": ["team"]})])
print("P4", len(raw.merge(bad, on="customer")))
try:
    raw.merge(bad, on="customer", validate="many_to_one")
except pd.errors.MergeError as e:
    print("P4", type(e).__name__)

# P5: share of unhappy tickets per plan, missing plan as "unknown"
m = raw.merge(cust, on="customer", how="left")
m["plan"] = m["plan"].fillna("unknown")
print("P5", m.assign(unhappy=m["rating"] <= 2).groupby("plan")["unhappy"].mean().round(2).to_dict())
# P6: week-on-week growth and the week with the biggest rise
w = pd.Series([100, 130, 117, 160], index=pd.date_range("2026-11-01", periods=4, freq="W"))
g = w.pct_change()
print("P6", g.round(3).tolist(), g.idxmax().date())

# P7: wide scores to long, then the mean per month
wide = pd.DataFrame({"model": ["a", "b", "c"], "jan": [0.81, 0.78, 0.9], "feb": [0.84, 0.83, 0.88]})
print("P7", wide.melt(id_vars="model", var_name="month").groupby("month")["value"].mean().round(3).to_dict())

# P8: bucket ratings into low / mid / high and count, missing included
b = pd.cut(raw["rating"], bins=[0, 2, 3, 5], labels=["low", "mid", "high"])
print("P8", b.value_counts(dropna=False).to_dict())`;
const OUT_PRACTICE = `P1 {101: 2.0, 102: 2.0, 105: 2.0, 103: 3.0, 104: 5.0}
P2 [['billing', 2], ['bug', 1], ['question', 3]]
P3 [2, 1, 1, 2, 1, 1] 6
P4 9
P4 MergeError
P5 {'free': 0.67, 'pro': 0.5, 'unknown': 0.0}
P6 [nan, 0.3, -0.1, 0.368] 2026-11-22
P7 {'feb': 0.85, 'jan': 0.83}
P8 {'low': 4, 'high': 2, 'mid': 1, nan: 1}`;

const OUT_TEST = `{"text":"invoice shows wrong amount","label":"billing"}
{"text":"app crashes on login","label":"bug"}
{"text":"dark mode please!","label":"question"}`;

// ---------------------------------------------------------------- code panel
// The whole lesson as one script; each step lights up its own block.
const parts: [string, string][] = [
  ['# a DataFrame is a table; one column is a Series', PY_SERIES],
  ['# first look: head, info, describe', PY_LOOK],
  ['# pick rows and columns: loc (labels), iloc (positions)', PY_SELECT],
  ['# boolean filter: keep rows where the test is True', PY_FILTER],
  ['# missing values: count, fill, drop', PY_MISSING],
  ['# duplicates, concat and dtypes', PY_DUP],
  ['# a new column, then sort', PY_NEWCOL],
  ['# groupby + agg = SQL GROUP BY', PY_GROUP],
  ['# transform keeps every row; pivot_table makes a grid', PY_TRANSFORM],
  ['# merge = SQL JOIN', PY_MERGE],
  ['# clean text with .str and apply', PY_TEXT],
  ['# one .loc, not two brackets; vectorise, not apply', PY_CHAIN],
  ['# label balance', PY_COUNTS],
  ['# AI-ready: split, then save', PY_SPLIT],
  ['# dates and time series', PY_DATES],
  ['# bins, dummies, map and rank', PY_BINS],
  ['# reshape: melt, pivot, unstack, crosstab, explode', PY_RESHAPE],
  ['# files and scale: read options, chunks, SQL, JSON, Parquet, chains', PY_FILES],
  ['# practice: solutions (each part reads the raw files again)', PY_PRACTICE],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its snippet). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const PD_QA = [
  card('1. Series versus DataFrame?', 'A Series is one labelled column of one dtype; a DataFrame is a table of Series that share one index. df["rating"] is a Series of shape (8,); df is (8, 6) (step 1).'),
  card('2. loc versus iloc?', 'loc picks by label and includes the end: loc[1:3] gives rows 1, 2 and 3. iloc picks by position and stops before the end, like Python: iloc[1:3] gives 2 rows (step 3).'),
  card('3. How do you handle missing values?', 'First count them with isna().sum(). Then decide per column: drop rows that are useless without the value (text), fill numbers with the median, which outliers do not pull (rating → 2.0). Fill using training data only, so nothing leaks from the test set (step 5).'),
  card('4. What is the difference between agg, transform and apply on a groupby?', 'agg returns one row per group (3 rows). transform returns one value per original row, so it can become a new column (7 rows). apply runs any function per group and is the slowest and most flexible (steps 8 and 9).'),
  card('5. merge, join and concat: what is each for?', 'merge matches rows on key columns, like SQL JOIN, with how="inner", "left", "right" or "outer". join is merge on the index. concat just stacks frames by rows or columns, with no key matching (steps 6 and 10).'),
  card('6. Why did a merge give you more rows than you started with?', 'The key is repeated on the right side, so each match is copied: one customer with two plans turned 8 tickets into 9 rows. Check the key is unique first, or pass validate="many_to_one" so pandas raises a MergeError (practice 4).'),
  card('7. What is SettingWithCopyWarning, or ChainedAssignmentError?', 'You set a value through two indexing steps, df[mask]["col"] = x, which changes a temporary copy and not df. Use one .loc[mask, "col"] = x on the frame itself, and .copy() when you slice something you plan to edit (step 12).'),
  card('8. Why avoid .apply and loops, and what do you use instead?', 'apply calls Python once per row: 192 ms for a million numbers versus 1.5 ms for s * 2. Use column maths, the .str and .dt accessors, np.where and map with a dict; keep apply for rules with no vectorised form (step 12).'),
  card('9. How do you make a big DataFrame use less memory?', 'Pick dtypes on purpose: category for repeated text (16,500 KB → 300 KB), smaller ints and float32 for numbers, and read only the columns you need with usecols. For files bigger than memory, read in chunks or use a columnar format like Parquet (step 6).'),
  card('10. How do you split a labelled dataset without leakage?', 'De-duplicate first, then split; keep every class in both parts, as groupby("label").sample did; and fit fillna values, scalers and encoders on the training part only. A random split by row also leaks when one user has many rows: split by user instead (steps 6 and 14).'),
  card('11. How do you build time features without leakage?', 'Parse with to_datetime, take parts with .dt, group by period with resample, and build lags with shift and trends with rolling. Shift before you roll, so each row only uses earlier rows; diff and pct_change give the change (step 15).'),
  card('12. cut or qcut, and how do you one-hot encode?', 'cut uses edges you choose, qcut makes equal-count groups. get_dummies gives one 0/1 column per value, but inside a model use OneHotEncoder(handle_unknown="ignore") so test data gets the same columns as training (step 16).'),
  card('13. What are melt, pivot and unstack for?', 'melt turns wide data into long, pivot turns long into wide, and unstack moves an index level into columns, such as a plan × label grid after a two-key groupby. crosstab counts two categories against each other (step 17).'),
  card('14. How do you handle a CSV that does not fit in memory?', 'Read only the columns you need with usecols, set dtypes up front, process it in pieces with chunksize, and store the result as Parquet (here 1,918 KB against 5,870 KB as CSV). If it is still too big, use a database or a tool such as DuckDB or Polars (step 18).'),
];

const PD_PRACTICE_CARDS = [
  card('1. Worst customers', 'From the raw tickets, average the rating per customer and sort worst first. What happens to customer 101’s missing rating?'),
  card('2. The worst ticket per label', 'For each label, find the id of the lowest-rated ticket using groupby and idxmin.'),
  card('3. Tickets per day', 'Count tickets per calendar day from 2 to 7 November, showing days with no tickets as 0. Hint: set the date as the index and resample.'),
  card('4. A merge that grows', 'Add a second plan for customer 101 to customers, merge it with the tickets, and count the rows. Then make pandas refuse the merge with validate.'),
  card('5. Unhappy share per plan', 'Merge tickets with customers (keeping every ticket), call a missing plan “unknown”, and work out the share of tickets rated 2 or less per plan.'),
  card('6. Week-on-week growth', 'Weekly sales [100, 130, 117, 160] starting 1 November. Compute the growth each week with pct_change and find the week with the biggest rise.'),
  card('7. Wide to long', 'Scores for models a, b, c in columns jan and feb. Melt to long form and average each month.'),
  card('8. Rating buckets', 'Put the raw ratings into low (0–2), mid (3) and high (4–5) with pd.cut and count each bucket, missing included.'),
  card('9. Say it out loud', 'Explain to a junior developer why df[df["crash"]]["n_words"] = 0 changes nothing, and write the one-line fix.', 'keep'),
];

// ---------------------------------------------------------------- views data
const idx = (i: number) => String(i);
/** Positions 0–5 under each header, so iloc can be read off the table. */
const POS = COLS.map((_, j) => `pos ${j}`);

const missRows = tickets.map((t) => [t[0], show(t[3]), fl(t[5])]);

const newcolRows = cleaned.map((t) => [t[0], t[1], fl(t[5]), (t[5] as number) <= 2 ? 'True' : 'False']);

/** Cleaned rows sorted by label (billing, bug, question), for the groupby piles. */
const byLabel = [...cleaned].sort((p, q) => p[4].localeCompare(q[4]) || p[0] - q[0]);
const groupRows = byLabel.map((t) => [t[4], t[0], fl(t[5]), (t[5] as number) <= 2 ? 'True' : 'False']);

/** Merged frame: index 0–6 (merge makes a new index). Test set = ids 8, 1, 5. */
const finalRows = cleaned.map((t, i) => [i, t[0], (t[3] as string).trim().toLowerCase(), t[4]]);
const TEST_IDS = [8, 1, 5];

const counts: [string, number, number][] = [['billing', 3, 0.43], ['bug', 2, 0.29], ['question', 2, 0.29]];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '03-pandas',
  code,
  factsTitle: 'The DataFrame',
  factsFoot: 'Pandas is the spreadsheet of Python: load, clean and reshape data before a model sees it.',
  steps: [
  {
    label: 'Series & DataFrame',
    title: 'DataFrame and Series: a table and one column',
    kind: 'Concept',
    body: [
      '<strong>Pandas</strong> is the Python library for tables. Its table is the <strong>DataFrame</strong>: rows and named columns, like the SQL table from the last lesson, but living in your program’s memory. Our data: 8 support tickets, read from <code>tickets.csv</code> with <code>pd.read_csv</code>.',
      'Every row has an <strong>index</strong> label, the grey number on the left (0 to 7). It is how pandas names a row, like a primary key. Pick one column, <code>df["rating"]</code>, and you get a <strong>Series</strong>: one column of values plus the same index. A DataFrame is a set of Series that share one index.',
      'Ticket 4 has no rating and ticket 7 has no text. Pandas marks a missing value as <strong>NaN</strong> (“not a number”). One NaN in <code>rating</code> is why its values print as <code>2.0</code>, not <code>2</code>: NaN is a float, so the whole column becomes float.',
    ],
    example: { title: 'Read the table', steps: [
      'Row with index <code>1</code>: ticket 2, customer 102, “Charged twice this month”, label billing, rating 1.0.',
      '<code>df.shape</code> is <code>(8, 6)</code>: 8 rows, 6 columns. A Series has one number in its shape: <code>(8,)</code>.',
      '<code>r.head(3)</code> prints the first 3 values of the Series, each next to its index: 0 → 2.0, 1 → 1.0, 2 → 4.0.',
    ] },
    note: { title: 'In AI', text: 'Almost every dataset you train on passes through a DataFrame first: you load it, look at it, clean it and save it in the format a model wants.' },
    plain: [
      { term: 'DataFrame', means: 'A pandas table: rows, named columns, and an index that names each row.', everyday: 'A spreadsheet sheet that your Python code can read and change.', ai: 'Training examples (text, label, features) are held in a DataFrame while you prepare them.' },
      { term: 'Series', means: 'One column of a DataFrame: a list of values, each with an index label.', everyday: 'One column cut out of the spreadsheet, row numbers still attached.', ai: 'The label column df["label"] is a Series; so is a column of model scores.' },
      { term: 'index', means: 'The label of each row (here 0 to 7); pandas uses it to find and line up rows.', everyday: 'The row numbers down the left side of a spreadsheet.', ai: 'The index keeps each prediction lined up with the example it belongs to.' },
      { term: 'NaN / shape', means: 'NaN marks a missing value. shape is (rows, columns): (8, 6) here.', everyday: 'NaN is a blank box on a form. shape is “8 forms, 6 boxes each”.', ai: 'Missing values must be found before training; shape is the first sanity check.' },
    ],
    lines: block(0),
    facts: [
      { label: 'df', value: 'DataFrame', hint: '(8, 6)', hot: true },
      { label: 'df["rating"]', value: 'Series', hint: '(8,)' },
      { label: 'Index', value: '0 … 7' },
      { label: 'Missing', value: '2 values', hint: 'NaN' },
    ],
    view: () => col(
      row(
        table({ title: 'df', sub: 'DataFrame · grey: index · rose: NaN (missing)', cols: COLS, rows: fullRows, lead: idx, wave: true,
          colTone: (j) => (j === 5 ? 'hot' : ''), cellTone: nanTone(fullRows) }),
        arrow('df["rating"]'),
        table({ title: 'r', sub: 'Series', cols: ['rating'], rows: tickets.map((t) => [fl(t[5])]), lead: idx,
          colTone: () => 'hot', cellTone: (i) => (tickets[i][5] === null ? 'null' : '') }),
      ),
      row(
        codeBox(PY_SERIES, 'python', 'tickets.py'),
        output(OUT_SERIES, { title: 'Output', tone: (i) => (i < 2 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'First look',
    title: 'A first look: head, info, describe',
    kind: 'Step',
    body: [
      'Before you change anything, look. <code>df.head(3)</code> prints the first 3 rows, so you see what the data really looks like. <code>df.tail()</code> shows the last rows.',
      '<code>df.info()</code> lists every column with its <strong>non-null count</strong> (how many values are present) and its <strong>dtype</strong> (the type pandas stored). 7 of 8 for <code>text</code> and <code>rating</code> means one value is missing in each. Text columns show as <code>object</code>; <code>parse_dates=["date"]</code> made <code>date</code> a real date (<code>datetime64</code>) instead of text.',
      '<code>describe()</code> gives the summary numbers of a numeric column: count, mean, std (how spread out), min, the quartiles and max. NaN is skipped, so count is 7.',
    ],
    example: { title: 'Read describe()', steps: [
      'count 7: 7 ratings present (ticket 4 has none).',
      'mean = (2 + 1 + 4 + 5 + 3 + 2 + 2) / 7 = 19 / 7 = <strong>2.714…</strong>',
      '50% (the median): sorted 1, 2, 2, <strong>2</strong>, 3, 4, 5 → the middle value is 2.',
      'Most tickets are unhappy: half the ratings are 2 or lower.',
    ] },
    note: { title: 'In AI', text: 'head, info and describe are the first three lines of almost every data notebook. They catch wrong types, missing values and odd ranges before they reach a model.' },
    plain: [
      { term: 'head() / tail()', means: 'Show the first (or last) few rows; 5 unless you give a number.', everyday: 'Reading the first page of a report before the whole thing.', ai: 'A quick look at real examples shows messy text or wrong labels at once.' },
      { term: 'dtype', means: 'The type pandas stores a column as: int64 (whole numbers), float64 (decimals), object (text), datetime64 (dates).', everyday: 'A form box that is set to hold only dates, or only numbers.', ai: 'A number stored as text (object) cannot be averaged or fed to a model.' },
      { term: 'non-null count', means: 'How many values in a column are present (not NaN).', everyday: '7 of 8 forms have the phone box filled in.', ai: 'A low count warns you that a feature is often missing.' },
      { term: 'mean / std / quartiles', means: 'mean: the average. std: how far values sit from the mean. 25%, 50%, 75%: the values a quarter, half and three quarters of the way up the sorted list.', everyday: 'Class marks: average 2.7, most within about 1.4 of it, half at 2 or less.', ai: 'Shows the range of a feature, so you can scale it or spot outliers.' },
    ],
    lines: block(1),
    facts: [
      { label: 'Rows', value: '8', hint: 'RangeIndex 0 to 7' },
      { label: 'text', value: '7 non-null', hint: '1 missing', hot: true },
      { label: 'rating', value: '7 non-null', hint: '1 missing', hot: true },
      { label: 'Mean rating', value: '2.71' },
    ],
    view: () => col(
      row(
        codeBox(PY_LOOK, 'python', 'tickets.py'),
        output(OUT_HEAD, { title: 'df.head(3)' }),
      ),
      row(
        output(OUT_INFO, { title: 'df.info()', tone: (i) => (i === 8 || i === 10 ? 'null' : i === 6 ? 'hot' : '') }),
        output(OUT_DESCRIBE, { title: 'df["rating"].describe()', tone: (i) => (i === 0 || i === 1 || i === 5 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'loc / iloc',
    title: 'Picking rows and columns: loc and iloc',
    kind: 'Step',
    body: [
      '<code>df["text"]</code> picks one column; <code>df[["text", "label"]]</code> (a list inside the brackets) picks several. To pick rows too, pandas has two tools.',
      '<code>loc</code> picks by <strong>label</strong>: the index label for rows, the column name for columns. <code>df.loc[2, "text"]</code> is the text of the row labelled 2. <code>iloc</code> picks by <strong>position</strong>, counted from 0 like a Python list; the grey “pos” under each header is the column position.',
      'The trap: a <code>loc</code> slice <strong>includes</strong> its end, an <code>iloc</code> slice stops <strong>before</strong> it, like Python. So <code>loc[1:3]</code> gives rows 1, 2 and 3; <code>iloc[1:3]</code> gives only rows 1 and 2.',
    ],
    example: { steps: [
      '<code>df.loc[2, "text"]</code> → row label 2, column text → “How do I export my data?”.',
      '<code>df.loc[1:3, ["text", "label"]]</code> → labels 1, 2, <strong>3</strong> (end included) → 3 rows (green and amber).',
      '<code>df.iloc[1:3, [3, 4]]</code> → positions 1 and 2 (3 excluded); columns at positions 3 and 4 are text and label → 2 rows (green only).',
    ] },
    note: { title: 'Watch out', text: 'Here labels and positions are the same numbers, 0 to 7. After you drop a row they are not (step 5), and then loc and iloc pick different rows.' },
    plain: [
      { term: 'loc', means: 'Pick rows and columns by their labels: index labels and column names. A slice includes the end.', everyday: 'Asking for “seats A3 to A5” by the numbers printed on them.', ai: 'df.loc[ids, "label"] fetches the labels of exactly the examples you name.' },
      { term: 'iloc', means: 'Pick rows and columns by position, counted from 0. A slice stops before the end.', everyday: '“The 2nd and 3rd people in the queue”, whatever their names.', ai: 'df.iloc[:1000] takes the first 1000 rows for a quick test run.' },
      { term: 'df[["a", "b"]]', means: 'A list of names inside the brackets returns a smaller DataFrame with just those columns.', everyday: 'Photocopying only 2 columns of the spreadsheet.', ai: 'df[["text", "label"]] is the classic input and target of a text classifier.' },
    ],
    lines: block(2),
    facts: [
      { label: 'loc[1:3]', value: '3 rows', hint: 'end included', hot: true },
      { label: 'iloc[1:3]', value: '2 rows', hint: 'end excluded' },
      { label: 'pos 3, 4', value: 'text, label' },
    ],
    view: () => col(
      row(
        table({ title: 'df', sub: 'first 5 of 8 rows · labels left, positions under headers', cols: COLS, types: POS, rows: fullRows.slice(0, 5), lead: idx,
          cellTone: (i, j) => (j === 3 || j === 4 ? (i === 1 || i === 2 ? 'keep' : i === 3 ? 'a' : '') : isNaN_(fullRows[i][j]) ? 'null' : ''),
          colTone: (j) => (j === 3 || j === 4 ? 'hot' : ''),
          caption: 'Green: both <code>loc[1:3]</code> and <code>iloc[1:3]</code>. Amber: only <code>loc</code>, which includes the end.' }),
      ),
      row(
        codeBox(PY_SELECT, 'python', 'tickets.py'),
        output(OUT_SELECT, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 4 ? 'a' : i === 2 || i === 3 || i === 6 || i === 7 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Filter',
    title: 'Boolean filter: keep the rows that pass a test',
    kind: 'Step',
    body: [
      '<code>df["rating"] &lt;= 2</code> does not give one answer: it tests <strong>every row</strong> and returns a Series of <code>True</code> / <code>False</code>, called a <strong>mask</strong>. <code>df[mask]</code> keeps the rows where the mask is True. It is SQL’s <code>WHERE</code>, written in Python.',
      'Combine tests with <code>&amp;</code> (and), <code>|</code> (or) and <code>~</code> (not), and put each test in brackets: <code>(df["rating"] &lt;= 2) &amp; (df["label"] == "bug")</code>. Python’s <code>and</code> / <code>or</code> do not work on a whole column.',
      'Ticket 4 has no rating. <code>NaN &lt;= 2</code> is False, so a missing value never passes a test: it is silently dropped.',
    ],
    example: { steps: [
      'Row 0: 2.0 ≤ 2 → True, keep. Row 2: 4.0 ≤ 2 → False, drop.',
      'Row 3: NaN ≤ 2 → False, dropped (no rating to test).',
      '<code>mask.sum()</code> counts the Trues (True = 1): 4 unhappy tickets, ids 1, 2, 7, 8.',
      'Add <code>&amp; label == "bug"</code>: only ids 1 and 7 pass both.',
    ] },
    note: { title: 'In AI', text: 'Masks are how you pick a slice of data: the low-rated tickets, one class, the rows a model got wrong. You will use df[mask] every day.' },
    plain: [
      { term: 'mask', means: 'A Series of True / False, one per row, made by a test on a column.', everyday: 'A tick list next to a guest list: ✓ gets in, ✗ does not.', ai: 'df[df["pred"] != df["label"]] shows the examples a model got wrong.' },
      { term: '& / | / ~', means: 'Row-by-row AND, OR and NOT for masks; each test goes in its own brackets.', everyday: '&: rated 2 or less AND a bug. |: billing OR bug.', ai: 'Builds filters like “English & at least 5 words”.' },
      { term: 'mask.sum()', means: 'Adds up the mask; True counts as 1, False as 0, so it counts the rows that pass.', everyday: 'Counting the ticks on the guest list.', ai: 'A quick count of how many examples a rule would keep.' },
    ],
    lines: block(3),
    facts: [
      { label: 'Rows tested', value: '8' },
      { label: 'rating ≤ 2', value: '4 rows', hint: 'ids 1, 2, 7, 8', hot: true },
      { label: '… and bug', value: 'ids 1, 7' },
      { label: 'NaN ≤ 2', value: 'False' },
    ],
    view: () => row(
      table({ title: 'df', sub: 'test: rating <= 2', cols: ['id', 'text', 'rating'], rows: missRows, lead: idx,
        rowTone: (i) => (tickets[i][5] !== null && (tickets[i][5] as number) <= 2 ? 'keep' : 'drop'),
        colTone: (j) => (j === 2 ? 'hot' : ''), cellTone: nanTone(missRows),
        check: { head: 'mask', cell: (i) => { const v = tickets[i][5]; return v === null ? 'NaN → False' : v <= 2 ? 'True ✓' : 'False ✗'; },
          tone: (i) => (tickets[i][5] !== null && (tickets[i][5] as number) <= 2 ? 'keep' : 'drop') } }),
      col(
        codeBox(PY_FILTER, 'python', 'tickets.py'),
        output(OUT_FILTER, { title: 'Output', tone: (i) => (i === 0 || i === 6 ? 'hot' : i >= 2 && i <= 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Missing values',
    title: 'Missing values: count, fill, drop',
    kind: 'Step',
    body: [
      '<code>df.isna()</code> gives a True / False mask for every cell; <code>.sum()</code> counts the Trues per column. Here: one missing <code>text</code>, one missing <code>rating</code>.',
      'Then decide per column. A missing rating can be <strong>filled</strong>: <code>fillna(med)</code> puts the median (2.0) in the blank. A ticket with no text is useless for a text model, so <strong>drop</strong> it: <code>dropna(subset=["text"])</code> removes rows where <code>text</code> is NaN.',
      'Most pandas methods return a <strong>new</strong> DataFrame and leave the old one alone, so you assign the result back: <code>df = df.dropna(…)</code>. Look at the index after: <code>[0, 1, 2, 3, 4, 5, 7]</code>. Label 6 is gone and labels do not renumber, so now <code>loc[7]</code> and <code>iloc[6]</code> are the same row.',
    ],
    example: { steps: [
      'isna().sum(): text 1 (ticket 7), rating 1 (ticket 4).',
      'Median of 2, 1, 4, 5, 3, 2, 2 → sorted 1, 2, 2, <strong>2</strong>, 3, 4, 5 → 2.0.',
      'fillna: ticket 4’s rating NaN → 2.0.',
      'dropna(subset=["text"]): ticket 7 removed → shape (8, 6) becomes (7, 6).',
    ] },
    note: { title: 'Why the median', text: 'The median ignores extreme values, so one 5-star rating cannot pull the fill value up. Filling with a made-up value is a choice: for labels, never fill; drop or label by hand.' },
    plain: [
      { term: 'isna()', means: 'True where a value is missing (NaN), False where it is present.', everyday: 'Highlighting every blank box on a pile of forms.', ai: 'isna().sum() is the standard first check of a new dataset.' },
      { term: 'fillna(value)', means: 'Puts a value into every missing cell of a column.', everyday: 'Writing “unknown” in every blank “city” box.', ai: 'Fills a missing feature with the median so the row can still be used.' },
      { term: 'dropna(subset=…)', means: 'Removes rows that have NaN in the listed columns.', everyday: 'Throwing away forms with no name on them.', ai: 'Drops examples with no text or no label: they cannot be trained on.' },
      { term: 'median', means: 'The middle value once the values are sorted.', everyday: 'Five house prices, sorted: the 3rd one is the median.', ai: 'A safe fill value that one outlier cannot drag up or down.' },
    ],
    lines: block(4),
    facts: [
      { label: 'Missing text', value: '1', hint: 'ticket 7 → dropped' },
      { label: 'Missing rating', value: '1', hint: 'ticket 4 → 2.0' },
      { label: 'Shape', value: '(7, 6)', hot: true },
      { label: 'Index', value: '0–5, 7', hint: 'no 6' },
    ],
    view: () => row(
      table({ title: 'df', sub: 'before → after', cols: ['id', 'text', 'rating'], rows: missRows.map((r, i) => (i === 3 ? [r[0], r[1], 'NaN → 2.0'] : r)), lead: idx,
        cellTone: (i, j) => (i === 3 && j === 2 ? 'keep' : isNaN_(missRows[i][j]) ? 'null' : ''), rowTone: (i) => (i === 6 ? 'drop' : ''),
        caption: 'Green: rating filled with the median. Struck out: row 6 dropped (no text), so the index now skips 6.' }),
      col(
        codeBox(PY_MISSING, 'python', 'tickets.py'),
        output(OUT_MISSING, { title: 'Output', tone: (i) => (i === 3 || i === 5 ? 'null' : i === 8 || i === 9 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Duplicates & types',
    title: 'Duplicates, concat and the right dtype',
    kind: 'Step',
    body: [
      '<code>pd.concat([a, b])</code> stacks frames on top of each other (add <code>axis=1</code> to put them side by side). Stacking <code>df</code> with a copy of its first row makes 8 rows, and <code>duplicated()</code> finds the 1 repeat; <code>drop_duplicates()</code> brings it back to 7. With <code>subset=["customer"]</code> it checks only that column: 3 customers wrote more than once.',
      'The right <strong>dtype</strong> saves memory and catches errors. 300,000 labels stored as text take about 16,500 KB; as <code>category</code> (each label stored once, then small codes) about 300 KB. <code>pd.to_numeric(…, errors="coerce")</code> turns text that is not a number, like “five”, into NaN instead of crashing.',
      'A real date column unlocks the <code>.dt</code> helpers: <code>.dt.day_name()</code>, <code>.dt.month</code>, <code>.dt.hour</code>. That is why <code>read_csv</code> was given <code>parse_dates=["date"]</code> in step 1.',
    ],
    example: { steps: [
      'concat(df, first row) → <strong>8</strong> rows; duplicated().sum() → 1; drop_duplicates() → 7.',
      'duplicated(subset=["customer"]) → 3: customers 101, 102 and 103 each appear a second time.',
      '["4", "five", "2"] → to_numeric with coerce → [4.0, nan, 2.0].',
      'Dates 2026-11-02, 2026-11-02, 2026-11-03 → Monday, Monday, Tuesday.',
    ] },
    note: { title: 'In AI', text: 'Repeated rows that land in both train and test make a model look better than it is (leakage), so de-duplicate before you split. Category dtypes also feed straight into one-hot encoding and tree models.' },
    plain: [
      { term: 'concat', means: 'Joins frames end to end (rows) or side by side (axis=1), matching columns by name.', everyday: 'Stapling this month’s sheet under last month’s.', ai: 'Combining data files from several sources into one training set.' },
      { term: 'duplicated / drop_duplicates', means: 'Marks rows already seen above; drops them, keeping the first.', everyday: 'Crossing out the second copy of the same form.', ai: 'Removes repeated examples so they cannot leak across the split.' },
      { term: 'category dtype', means: 'Stores each distinct value once and the column as small codes.', everyday: 'Writing “B” for billing in a long log, with a key at the top.', ai: 'Saves memory on big label columns; many models accept it directly.' },
      { term: 'errors="coerce"', means: 'Turns values that cannot be converted into NaN instead of raising an error.', everyday: 'Marking an unreadable answer as blank rather than stopping the marking.', ai: 'Cleans scraped numbers like “N/A” or “five” in one line.' },
    ],
    lines: block(5),
    facts: [
      { label: 'After concat', value: '8 rows' },
      { label: 'Duplicates', value: '1', hot: true },
      { label: 'text → category', value: '16,500 → 300 KB' },
      { label: '"five"', value: 'NaN', hint: 'coerce' },
    ],
    view: () => row(
      table({ title: 'pd.concat([df, df.iloc[[0]]])', sub: 'the last row repeats row 0', cols: ['id', 'text', 'rating'], wave: true,
        rows: [[1, 'App crashes on login', '2.0'], [2, 'Charged twice this month', '1.0'], [3, 'How do I export my data?', '4.0'], ['…', '…', '…'], [1, 'App crashes on login', '2.0']],
        rowTone: (i) => (i === 4 ? 'drop' : i === 0 ? 'hot' : '') }),
      col(
        codeBox(PY_DUP, 'python', 'tickets.py'),
        output(OUT_DUP, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : i === 3 ? 'null' : '') }),
      ),
    ),
  },
  {
    label: 'New column & sort',
    title: 'A new column, then sort_values',
    kind: 'Step',
    body: [
      'Assigning to a column name that does not exist yet <strong>adds</strong> a column: <code>df["unhappy"] = df["rating"] &lt;= 2</code>. The test runs on every row at once (no <code>for</code> loop), and the True / False results become the new column.',
      '<code>sort_values</code> orders the rows by one or more columns, like SQL’s <code>ORDER BY</code>. With a list, the second column breaks ties: here rating from low to high (<code>True</code> = ascending), and within the same rating the newest date first (<code>False</code> = descending).',
      'The index labels travel with their rows, so after sorting they are out of order (1, 7, 3, 0 …). That is how you can still tell where each row came from.',
    ],
    example: { title: 'Build a triage queue', steps: [
      'Lowest rating first: ticket 2 with 1.0.',
      'Three tickets tie at 2.0. Newest first: 2026-11-07 (id 8), 11-04 (id 4), 11-02 (id 1).',
      'Then 3.0, 4.0 and 5.0. The 4 unhappy tickets come first: that is the order a support team works in.',
    ] },
    note: { title: 'In AI', text: 'New columns are features: text length, “is unhappy”, day of the week. Feature engineering is mostly writing lines like df["new"] = some test on other columns.' },
    plain: [
      { term: 'new column', means: 'df["name"] = values adds a column (or replaces it if the name exists).', everyday: 'Adding a “late?” column to a spreadsheet of deliveries.', ai: 'This is how features are made from raw columns.' },
      { term: 'vectorised', means: 'One operation runs on the whole column at once, with no Python loop.', everyday: 'A stamp that marks every page in one press, not page by page.', ai: 'Fast enough for millions of rows; a Python for-loop would be much slower.' },
      { term: 'sort_values(…, ascending=…)', means: 'Sorts rows by columns; ascending=True puts small first, False puts large (or newest) first.', everyday: 'Sorting emails by priority, then newest first.', ai: 'Sorting by model score shows the most and least confident predictions.' },
    ],
    lines: block(6),
    facts: [
      { label: 'New column', value: 'unhappy', hint: 'bool', hot: true },
      { label: 'Unhappy', value: '4 of 7' },
      { label: 'First in queue', value: 'id 2', hint: 'rating 1.0' },
    ],
    view: () => col(
      codeBox(PY_NEWCOL, 'python', 'tickets.py'),
      row(
        table({ title: 'df', sub: 'new column on the right', cols: ['id', 'date', 'rating', 'unhappy'], rows: newcolRows, lead: (i) => idx(cleanIdx[i]),
          colTone: (j) => (j === 3 ? 'hot' : ''), wave: true }),
        arrow('sort: rating ↑, then date ↓'),
        output(OUT_NEWCOL, { title: 'Output', tone: (i) => (i >= 2 && i <= 4 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'groupby',
    title: 'groupby + agg: SQL’s GROUP BY',
    kind: 'Concept',
    body: [
      '<code>df.groupby("label")</code> sorts the rows into piles, one pile per label (amber billing, blue bug, green question). <code>agg</code> then squeezes each pile into <strong>one</strong> row, exactly like <code>GROUP BY</code> with <code>COUNT</code> and <code>AVG</code> in SQL.',
      'Inside <code>agg</code>, each <code>new_name=("column", "function")</code> makes one output column: <code>n=("id", "count")</code> counts ids, <code>avg_rating=("rating", "mean")</code> averages ratings, and <code>unhappy=("unhappy", "sum")</code> adds up the Trues.',
      'The group keys (billing, bug, question) become the <strong>index</strong> of the result, which is why <code>label</code> sits on its own line above them.',
    ],
    example: { steps: [
      'billing pile: ratings 1.0, 2.0, 2.0 → n 3, mean 5 / 3 = <strong>1.67</strong>, unhappy 3.',
      'bug pile: ratings 2.0, 3.0 → n 2, mean <strong>2.50</strong>, unhappy 1.',
      'question pile: ratings 4.0, 5.0 → n 2, mean <strong>4.50</strong>, unhappy 0.',
      'Billing is the worst: all 3 billing tickets are unhappy.',
    ] },
    note: { title: 'In AI', text: 'groupby is how you check a model per group: accuracy per label, per language, per customer plan. A model that is 90% right overall can be 50% right on one group.' },
    plain: [
      { term: 'groupby', means: 'Splits the rows into groups that share a value in a column.', everyday: 'Sorting receipts into piles by shop.', ai: 'df.groupby("label") lets you look at each class on its own.' },
      { term: 'agg', means: 'Turns each group into one row with summary values; name=("column", "function").', everyday: 'For each pile of receipts: how many, and the average amount.', ai: 'Counts and mean scores per class, per user or per day.' },
      { term: 'count / mean / sum', means: 'count: how many values (NaN skipped). mean: the average. sum: the total; for True / False, the number of Trues.', everyday: 'Marks 1, 2, 2: count 3, mean 1.67, sum 5.', ai: 'sum of a “correct” column per group is the number right in that group.' },
    ],
    lines: block(7),
    facts: [
      { label: 'Groups', value: '3' },
      { label: 'billing', value: 'n 3 · 1.67', hint: 'all unhappy', hot: true },
      { label: 'bug', value: 'n 2 · 2.50' },
      { label: 'question', value: 'n 2 · 4.50' },
    ],
    view: () => col(
      row(
        codeBox(PY_GROUP, 'python', 'tickets.py'),
        query('SELECT label, COUNT(id) AS n,\n       AVG(rating) AS avg_rating,\n       SUM(unhappy) AS unhappy\nFROM tickets\nGROUP BY label;', 'Same in SQL'),
      ),
      row(
        table({ title: 'df, in piles by label', cols: ['label', 'id', 'rating', 'unhappy'], rows: groupRows, gapAfter: [2, 4],
          rowTone: (i) => labelTone(groupRows[i][0] as string), colTone: (j) => (j === 0 ? 'hot' : '') }),
        arrow('one row per pile'),
        output(OUT_GROUP, { title: 'Output', tone: (i) => (i === 2 ? 'a' : i === 3 ? 'b' : i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'transform & pivot',
    title: 'transform keeps every row; pivot_table makes a grid',
    kind: 'Concept',
    body: [
      '<code>agg</code> shrinks each group to one row. <code>transform</code> computes the same group value but hands it back to <strong>every row</strong> of the group, so the result lines up with <code>df</code> and can be a new column. Each billing ticket gets <code>label_avg</code> 1.67. <code>rank</code> works the same way: 1, 2, 3 within each label.',
      '<code>pivot_table</code> turns two columns into a <strong>grid</strong>: labels down the side, unhappy False / True across the top, a count in each cell. It is a spreadsheet pivot table, and the same as <code>pd.crosstab</code> here.',
      '<code>melt</code> does the reverse: wide back to long, one row per (label, unhappy) pair, 3 × 2 = 6 rows. Plotting libraries and many models want the long shape.',
    ],
    example: { steps: [
      'billing ratings 1.0, 2.0, 2.0 → mean 1.67, written on all 3 billing rows.',
      'Ticket 8 is the third billing ticket by rating, so its rank is <strong>3.0</strong>.',
      'Grid: billing 0 happy, 3 unhappy; bug 1 and 1; question 2 and 0.',
      'melt → shape <strong>(6, 3)</strong>: label, unhappy, tickets.',
    ] },
    note: { title: 'In AI', text: 'transform builds features like “this user’s average rating” or “difference from the group mean” on every row. A pivot of true label by predicted label is a confusion matrix.' },
    plain: [
      { term: 'transform', means: 'Runs a group calculation and returns one value per original row, not per group.', everyday: 'Writing the class average next to every student’s mark.', ai: 'Group features: a user’s mean spend on each of their orders.' },
      { term: 'rank', means: 'The position of each value in order, 1 for the smallest; method="first" breaks ties by order of appearance.', everyday: 'Places in a race: 1st, 2nd, 3rd.', ai: 'Ranking items per user for recommendations.' },
      { term: 'pivot_table', means: 'A grid with one column’s values down the side, another’s across the top and a summary in each cell.', everyday: 'A spreadsheet pivot table of sales by shop and month.', ai: 'pivot of true vs predicted labels gives a confusion matrix.' },
      { term: 'melt', means: 'Turns a wide grid back into a long table, one row per cell.', everyday: 'Rewriting a timetable grid as a list of “day, slot, class”.', ai: 'Long format is what seaborn and many feature pipelines expect.' },
    ],
    lines: block(8),
    facts: [
      { label: 'agg', value: '3 rows' },
      { label: 'transform', value: '7 rows', hint: 'one per ticket', hot: true },
      { label: 'Grid', value: '3 × 2' },
      { label: 'melt shape', value: '(6, 3)' },
    ],
    view: () => col(
      row(
        table({ title: 'transform("mean")', sub: 'the group value on every row', cols: ['id', 'label', 'rating', 'label_avg', 'rank'], wave: true,
          rows: [[1, 'bug', '2.0', '2.50', '1.0'], [2, 'billing', '1.0', '1.67', '1.0'], [3, 'question', '4.0', '4.50', '1.0'], [4, 'billing', '2.0', '1.67', '2.0'], [5, 'question', '5.0', '4.50', '2.0'], [6, 'bug', '3.0', '2.50', '2.0'], [8, 'billing', '2.0', '1.67', '3.0']],
          rowTone: (i) => labelTone(['bug', 'billing', 'question', 'billing', 'question', 'bug', 'billing'][i]), colTone: (j) => (j === 3 ? 'hot' : '') }),
        arrow('pivot_table'),
        table({ title: 'grid', sub: 'count of tickets', cols: ['unhappy False', 'unhappy True'], lead: (i) => ['billing', 'bug', 'question'][i], rows: [[0, 3], [1, 1], [2, 0]], wave: true,
          cellTone: (i, j) => (i === 0 && j === 1 ? 'drop' : '') }),
      ),
      row(
        codeBox(PY_TRANSFORM, 'python', 'tickets.py'),
        output(OUT_TRANSFORM, { title: 'Output', tone: (i) => (i === 2 || i === 4 || i === 7 ? 'a' : i === 13 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'merge',
    title: 'merge: SQL’s JOIN',
    kind: 'Concept',
    body: [
      'Each ticket stores a <code>customer</code> number, but the customer’s plan (free or pro) lives in another file, <code>customers.csv</code>. <code>df.merge(customers, on="customer")</code> matches rows whose <code>customer</code> values are equal and glues them side by side, like SQL’s <code>JOIN … ON</code>.',
      'The default is an <strong>inner</strong> merge: rows with no partner are dropped. Customer 104 is not in <code>customers.csv</code>, so ticket 5 vanishes and only 6 rows come back.',
      '<code>how="left"</code> keeps <strong>every</strong> ticket, like <code>LEFT JOIN</code>; where there is no match, <code>plan</code> is NaN. Note the merged frame gets a fresh index, 0 to 6.',
    ],
    example: { steps: [
      'Ticket 1, customer 101 → look up 101 in customers → plan “pro”.',
      'Ticket 5, customer 104 → no row 104 → inner: dropped; left: plan NaN.',
      'Customer 105 matches no ticket any more (ticket 7 was dropped), so it adds nothing.',
      'Inner: 6 rows. Left: 7 rows, one NaN.',
    ] },
    note: { title: 'Watch out', text: 'Check len(df) before and after every merge. If the right table has the same key twice, rows get duplicated; if keys do not match, rows vanish. Both quietly change your training set.' },
    plain: [
      { term: 'merge(…, on=…)', means: 'Joins two DataFrames, matching rows that have the same value in the “on” column.', everyday: 'Matching a cloakroom ticket number to the coat with that number.', ai: 'Adds user, product or label info from another table to each example.' },
      { term: 'inner / left', means: 'inner keeps only rows that found a match; left keeps every row of the left table and fills NaN.', everyday: 'Inner: only pupils who sat the test. Left: the whole class, blank mark for absentees.', ai: 'A left merge shows which examples have no label yet (NaN).' },
      { term: 'key', means: 'The column used to match rows across tables, here customer.', everyday: 'A customer number printed on both the order and the account.', ai: 'Ids link examples, labels and predictions stored in different files.' },
    ],
    lines: block(9),
    facts: [
      { label: 'Tickets', value: '7' },
      { label: 'Customers', value: '4' },
      { label: 'Inner merge', value: '6 rows', hint: '104 dropped' },
      { label: 'Left merge', value: '7 rows', hint: '1 NaN plan', hot: true },
    ],
    view: () => col(
      row(
        codeBox(PY_MERGE, 'python', 'tickets.py'),
        query('SELECT t.*, c.plan\nFROM tickets t\nLEFT JOIN customers c\n  ON c.customer = t.customer;', 'Same in SQL'),
      ),
      row(
        table({ title: 'df', cols: ['id', 'customer'], rows: cleaned.map((t) => [t[0], t[2]]), lead: (i) => idx(cleanIdx[i]),
          cellTone: (i, j) => (j === 1 && cleaned[i][2] === 104 ? 'null' : '') }),
        table({ title: 'customers', cols: ['customer', 'plan'], rows: customers,
          rowTone: (i) => (customers[i][0] === 105 ? 'drop' : ''), caption: '105: no ticket left.' }),
        arrow('how="left"'),
        output(OUT_MERGE, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 6 ? 'null' : '') }),
      ),
    ),
  },
  {
    label: 'Text: str / apply',
    title: 'Cleaning text: .str and apply',
    kind: 'Step',
    body: [
      'A text column has a <code>.str</code> accessor: it runs a Python string method on <strong>every row</strong>. <code>.str.strip()</code> cuts spaces off both ends, <code>.str.lower()</code> makes lower case, <code>.str.split()</code> splits into a list of words and <code>.str.len()</code> counts them. They chain left to right.',
      'For anything without a ready method, <code>apply(f)</code> calls your own function once per value and collects the results. <code>lambda t: "crash" in t</code> is a tiny unnamed function that returns True if the text contains “crash”.',
      'Ticket 8 was typed as <code>"  Invoice shows WRONG amount "</code>: extra spaces and shouting. On the right, the same value goes through the same steps in plain Python.',
    ],
    example: { title: 'Ticket 8, step by step', steps: [
      'strip: <code>"  Invoice shows WRONG amount "</code> → <code>"Invoice shows WRONG amount"</code>.',
      'lower: → <code>"invoice shows wrong amount"</code>.',
      'split: → <code>[\'invoice\', \'shows\', \'wrong\', \'amount\']</code>, and len → <strong>4</strong> words.',
      'apply: “crash” in it? No → False. Tickets 1 and 6 say “crash” → True.',
    ] },
    note: { title: 'In AI', text: 'Normalising text (trim, lower case, remove junk) stops the same word counting as 2 different words. Word counts also find empty or overlong inputs before they reach a model.' },
    plain: [
      { term: '.str accessor', means: 'Runs a string method on every value of a text column at once.', everyday: 'One “make lower case” button for a whole column of names.', ai: 'Cleans thousands of reviews or tickets in one line.' },
      { term: 'strip / lower / split', means: 'strip: remove spaces at both ends. lower: lower case. split: cut into a list of words at the spaces.', everyday: 'Tidying a name tag, then cutting a sentence into word cards.', ai: 'Simple normalisation and a rough word count before real tokenisation.' },
      { term: 'apply / lambda', means: 'apply calls a function on each value. lambda t: … is a one-line function with no name.', everyday: 'Asking one helper to check every ticket with the same question.', ai: 'Custom rules: flag tickets that mention “refund”, or label data by keyword.' },
    ],
    lines: block(10),
    facts: [
      { label: 'Ticket 8', value: '4 words' },
      { label: 'Longest', value: '6 words', hint: 'ticket 3' },
      { label: 'Mention crash', value: '2', hint: 'tickets 1, 6', hot: true },
    ],
    view: () => col(
      codeBox(PY_TEXT, 'python', 'tickets.py'),
      row(
        col(
          codeBox(PY_PIPE, 'python', 'one value'),
          output(OUT_PIPE, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') }),
        ),
        output(OUT_TEXT, { title: 'Output', tone: (i) => (i === 7 ? 'hot' : i === 1 || i === 6 ? 'b' : '') }),
      ),
    ),
  },
  {
    label: 'Chained & speed',
    title: 'Chained assignment, and why .apply is slow',
    kind: 'Step',
    body: [
      '<code>t[t["crash"]]["n_words"] = 0</code> looks like it sets two cells, but it does <strong>nothing</strong> to <code>t</code>. The first bracket makes a temporary copy, and the second sets the value on that copy, which is then thrown away. pandas 3 warns with <strong>ChainedAssignmentError</strong> (older versions said SettingWithCopyWarning).',
      'The fix is one <code>.loc</code> with both parts at once: <code>t.loc[t["crash"], "n_words"] = 0</code>. The crash rows, ids 1 and 6, now show 0. Use <code>.copy()</code> when you take a slice you plan to change, so it is clear which frame you mean.',
      '<code>.apply</code> with a lambda calls Python once per row. Doubling a million numbers took <strong>192 ms</strong> with apply and <strong>1.5 ms</strong> as <code>s * 2</code> (one run here). Reach for column maths, <code>.str</code>, <code>.dt</code> and <code>np.where</code> first; keep apply for logic that has no vectorised form.',
    ],
    example: { steps: [
      'Two brackets → n_words stays [4, 4, 6, 4, 3, 5, 4], with a ChainedAssignmentError warning.',
      'One .loc → [<strong>0</strong>, 4, 6, 4, 3, <strong>0</strong>, 4].',
      'apply: 1,000,000 Python calls → 192 ms. s * 2 → 1.5 ms, about 130× faster.',
      'Timings change from run to run and machine to machine; the gap does not.',
    ] },
    note: { title: 'In AI', text: 'Feature pipelines run over millions of rows, so a row-by-row apply can turn a minute into an hour. A chained-assignment bug is worse: the label you thought you fixed is still wrong, and nothing crashes.' },
    plain: [
      { term: 'chained assignment', means: 'Setting a value through two indexing steps in a row, df[a][b] = x; it may change a copy only.', everyday: 'Correcting a photocopy and expecting the original to change.', ai: 'A silent bug that leaves bad labels in your training data.' },
      { term: 'copy-on-write', means: 'pandas 3’s rule: every selection acts as a copy until you change the original directly.', everyday: 'Each person gets their own copy of a form to fill in.', ai: 'Makes data cleaning predictable: only .loc on the frame itself changes it.' },
      { term: '.apply', means: 'Calls a Python function once per value or row.', everyday: 'Checking every form by hand instead of with a stamp.', ai: 'Fine for odd rules on small data; slow on millions of rows.' },
    ],
    lines: block(11),
    facts: [
      { label: 'Two brackets', value: 'no change', hint: 'warning' },
      { label: 'One .loc', value: 'changes t', hot: true },
      { label: 'apply', value: '192 ms' },
      { label: 's * 2', value: '1.5 ms', hint: 'one run' },
    ],
    view: () => row(
      col(
        table({ title: 'two ways to set n_words = 0 on crash rows', cols: ['write', 'result'], wave: true,
          rows: [['t[t["crash"]]["n_words"] = 0', 'unchanged + warning'], ['t.loc[t["crash"], "n_words"] = 0', 'ids 1 and 6 → 0']],
          rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
        table({ title: 'double 1,000,000 numbers', sub: 'one run', cols: ['way', 'time'], wave: true,
          rows: [['s.apply(lambda x: x * 2)', '192 ms'], ['s * 2', '1.5 ms']], rowTone: (i) => (i === 1 ? 'keep' : ''),
          check: { head: '', cell: (i) => (i === 0 ? bar(1, '', 'null') : bar(1.5 / 192, '', 'keep')) } }),
      ),
      col(
        codeBox(PY_CHAIN, 'python', 'tickets.py'),
        output(OUT_CHAIN, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 || i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'value_counts',
    title: 'value_counts: is the data balanced?',
    kind: 'Step',
    body: [
      '<code>value_counts()</code> counts how often each value appears in a column, most common first. On the label column it answers the first question of any classification project: how many examples of each class do I have?',
      '<code>normalize=True</code> gives shares instead of counts: they add up to 1. Here billing is 43% and the other two are 29% each, close enough to balanced.',
      'If one class were 95%, a model could score 95% by always guessing it and learn nothing. Seeing that early tells you to collect more data, or to weigh the classes, before training.',
    ],
    example: { steps: [
      '7 tickets: billing 3, bug 2, question 2.',
      'Shares: 3 / 7 = 0.43, 2 / 7 = 0.29, 2 / 7 = 0.29.',
      'A model that always says “billing” is right 3 times in 7 (43%). Any real model must beat that.',
    ] },
    note: { title: 'In AI', text: 'Always-guess-the-biggest-class is the baseline every classifier must beat. value_counts(normalize=True) tells you that baseline in one line.' },
    plain: [
      { term: 'value_counts()', means: 'Counts each distinct value in a column, largest count first.', everyday: 'Counting votes per candidate.', ai: 'Shows how many examples each label has.' },
      { term: 'normalize=True', means: 'Divides each count by the total, so you get shares that add up to 1.', everyday: '3 of 7 votes = 0.43, or 43%.', ai: 'The share of the biggest class is the accuracy of a dumb baseline.' },
      { term: 'class balance', means: 'Whether each label has a similar number of examples.', everyday: 'A quiz with 95 “true” answers and 5 “false”: guessing “true” scores 95%.', ai: 'Imbalanced data makes accuracy misleading; check it first.' },
    ],
    lines: block(12),
    facts: [
      { label: 'billing', value: '3', hint: '0.43', hot: true },
      { label: 'bug', value: '2', hint: '0.29' },
      { label: 'question', value: '2', hint: '0.29' },
      { label: 'Baseline', value: '43%', hint: 'always “billing”' },
    ],
    view: () => col(
      row(
        dots({ title: 'the 7 tickets', sub: 'one square each', n: 7, cols: 7, tone: (i) => labelTone(byLabel[i][4]),
          caption: 'Amber: billing. Blue: bug. Green: question.' }),
        table({ title: 'label balance', cols: ['label', 'count', 'share'], rows: counts.map(([l, n, s]) => [l, n, s]),
          rowTone: (i) => labelTone(counts[i][0]),
          check: { head: '', cell: (i) => bar(counts[i][2], `${Math.round(counts[i][2] * 100)}%`, labelTone(counts[i][0])) } }),
      ),
      row(
        codeBox(PY_COUNTS, 'python', 'tickets.py'),
        output(OUT_COUNTS, { title: 'Output', tone: (i) => (i === 1 || i === 6 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Train / test',
    title: 'AI-ready: split and save',
    kind: 'Why it matters',
    body: [
      'A model must be graded on examples it never saw. So split the rows: a <strong>train</strong> set to learn from and a <strong>test</strong> set to grade with. <code>groupby("label").sample(n=1, random_state=0)</code> takes 1 random ticket from each label for the test set, so every class is tested (a <strong>stratified</strong> split). <code>df.drop(test.index)</code> leaves the rest for training.',
      '<code>random_state=0</code> fixes the random pick, so the split is the same every run. Without it, every run tests on different rows and results cannot be compared.',
      'Save the result in the shape a model wants. <code>to_json(orient="records", lines=True)</code> writes <strong>JSONL</strong>: one JSON object per line, the usual format for fine-tuning and evals. <code>to_csv(index=False)</code> saves the full clean table for later, without the index column.',
    ],
    example: { steps: [
      'Test: one per label → ids 8 (billing), 1 (bug), 5 (question). 3 rows.',
      'Train: the other 4 → ids 2, 3, 4, 6.',
      'Only the columns the model needs go out: text and label.',
      'Each line of train.jsonl is one example: {"text": …, "label": …}.',
    ] },
    note: { title: 'Next', text: 'scikit-learn’s train_test_split(…, stratify=df["label"]) does the same split in one call; it comes in the Scikit-learn lesson. Real projects use far more rows: 7 is only to see every one.' },
    plain: [
      { term: 'train / test split', means: 'Dividing the data: the model learns from train and is graded on test, which it never saw.', everyday: 'Practising with past papers, then sitting a new exam.', ai: 'Test accuracy is the honest estimate of how the model does on new data.' },
      { term: 'stratified', means: 'Each class keeps its share in both sets, so no class is missing from the test.', everyday: 'A taste test with at least one cake from every bakery.', ai: 'Small classes would otherwise vanish from the test set by chance.' },
      { term: 'random_state', means: 'A fixed seed for the random generator: the same seed gives the same “random” pick.', everyday: 'Shuffling cards the exact same way every time.', ai: 'Makes splits and experiments repeatable.' },
      { term: 'JSONL', means: 'A text file with one JSON object on each line.', everyday: 'A notebook with one filled-in form per line.', ai: 'The common format for fine-tuning data, eval sets and batch API jobs.' },
    ],
    lines: block(13),
    facts: [
      { label: 'Train', value: '4 rows', hint: 'ids 2, 3, 4, 6', hot: true },
      { label: 'Test', value: '3 rows', hint: 'one per label' },
      { label: 'Files', value: 'train.jsonl, test.jsonl', hint: '+ tickets_clean.csv' },
    ],
    view: () => col(
      row(
        codeBox(PY_SPLIT, 'python', 'tickets.py'),
        table({ title: 'df', sub: 'after the split', cols: ['id', 'text', 'label'], rows: finalRows.map((r) => r.slice(1)), lead: (i) => idx(i),
          rowTone: (i) => (TEST_IDS.includes(finalRows[i][1] as number) ? 'b' : 'keep'),
          check: { head: 'set', cell: (i) => (TEST_IDS.includes(finalRows[i][1] as number) ? 'test' : 'train'),
            tone: (i) => (TEST_IDS.includes(finalRows[i][1] as number) ? 'b' : 'keep') } }),
      ),
      row(
        output(OUT_TRAIN, { title: 'train.jsonl', tone: () => 'keep' }),
        output(OUT_TEST, { title: 'test.jsonl', tone: () => 'b' }),
      ),
      callout(`Output: <code>${OUT_SPLIT}</code> (train rows, test rows). Train green, test blue.`, 'keep'),
    ),
  },
  {
    label: 'Dates & time',
    title: 'Dates and time series: to_datetime, .dt, resample, rolling, shift',
    kind: 'Toolkit',
    body: [
      'read_csv loads dates as plain text (dtype <code>str</code>). <code>pd.to_datetime</code> turns them into real datetimes, best with an explicit <code>format</code>, and the <code>.dt</code> accessor then gives parts such as <code>day_name()</code>, the week number, the month or the hour.',
      'With the date as the index, <code>resample("D")</code> groups by calendar day (use "W" for weeks, "MS" for month starts), and <code>rolling(3).mean()</code> smooths a series over a moving window: [2, 1, 1, 2, 1, 1] tickets a day became [2.0, 1.5, 1.33, …].',
      '<code>shift(1)</code> moves values down one row, so last week sits beside this week; <code>diff()</code> is the change, <code>pct_change()</code> the change as a share (+0.1 is 10 percent), and <code>cumsum()</code> the running total. <code>interpolate()</code> fills gaps by drawing a straight line between known values.',
    ],
    example: { title: 'Features from a date', steps: [
      'Parse: pd.to_datetime(df["date"], format="%Y-%m-%d").',
      'Calendar parts: .dt.dayofweek, .dt.month, .dt.hour.',
      'Lags: df["sales"].shift(1), shift(7).',
      'Trends: rolling(7).mean(), pct_change().',
    ] },
    note: { title: 'In AI', text: 'Time-series features are almost all shifts and rolling windows. Always shift before you roll, so a row only sees the past; a rolling mean that includes today leaks the answer into the features (see 04 Feature Engineering).' },
    plain: [
      { term: 'resample', means: 'groupby for time: one row per day, week or month.', everyday: 'Turning a till roll into a daily sales sheet.', ai: 'Daily counts for forecasting.' },
      { term: 'rolling window', means: 'A calculation over the last n rows, moving one row at a time.', everyday: 'A 7-day average of cases.', ai: 'Smoothed trend features.' },
      { term: 'shift (lag)', means: 'Move values down by n rows.', everyday: 'Writing last week’s figure next to this week’s.', ai: 'Lag features without leakage.' },
    ],
    lines: block(14),
    facts: [
      { label: 'Raw date dtype', value: 'str' },
      { label: 'After to_datetime', value: 'datetime64', hot: true },
      { label: 'Daily tickets', value: '2, 1, 1, 2, 1, 1' },
      { label: 'pct_change 100 → 110', value: '0.1' },
    ],
    view: () => row(
      table({ title: 'weekly series', cols: ['value', 'shift(1)', 'diff', 'pct_change'], lead: (i) => ['Nov 1', 'Nov 8', 'Nov 15', 'Nov 22'][i],
        rows: [[100, 'NaN', 'NaN', 'NaN'], [110, 100, 10, 0.1], [99, 110, -11, -0.1], [120, 99, 21, 0.212]],
        cellTone: (i, j) => (i === 0 && j > 0 ? 'null' : j === 1 ? 'b' : '') }),
      col(codeBox(PY_DATES, 'python', 'dates.py'), output(OUT_DATES, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Bins & encoding',
    title: 'Bins, dummies, map and ranking',
    kind: 'Toolkit',
    body: [
      '<code>pd.cut</code> puts numbers into bins you choose (ratings 0–2 bad, 3 ok, 4–5 good); <code>pd.qcut</code> makes bins with equal counts (text length split into short and long at the median). A missing rating stays missing in its bin.',
      '<code>pd.get_dummies</code> turns a category column into 0/1 columns, one per value (one-hot encoding). <code>map</code> with a dictionary translates values (bug → engineering), <code>unique</code> and <code>nunique</code> list and count distinct values (5 customers).',
      '<code>nlargest(2, "rating")</code> gives the top rows without sorting everything (ids 5 and 3); <code>idxmax</code> returns the row label of the maximum; <code>rank(method="dense")</code> gives positions with ties sharing a rank; <code>clip(lower=2)</code> caps values at a floor.',
    ],
    example: { title: 'Turning columns into features', steps: [
      'A skewed number into groups: pd.cut or pd.qcut.',
      'A category for a linear model: pd.get_dummies.',
      'Codes into names: .map(dict).',
      'Extreme values tamed: .clip(lower, upper).',
    ] },
    note: { title: 'Watch out', text: 'get_dummies on train and test separately can give different columns when a value is missing from one side. In a model pipeline use scikit-learn’s OneHotEncoder(handle_unknown="ignore"), which remembers the columns it learned (03 Scikit-learn, Mixed columns).' },
    plain: [
      { term: 'cut vs qcut', means: 'cut uses edges you give; qcut uses edges that make equal-sized groups.', everyday: 'Age bands vs splitting a class into top and bottom half.', ai: 'Binning skewed features.' },
      { term: 'one-hot (get_dummies)', means: 'One 0/1 column per category value.', everyday: 'A tick box for each option on a form.', ai: 'Categories for linear models.' },
      { term: 'dense rank', means: 'Positions where ties share a rank and no numbers are skipped.', everyday: 'Two joint winners, then second place.', ai: 'Ranking items for evaluation.' },
    ],
    lines: block(15),
    facts: [
      { label: 'cut bins', value: 'bad, ok, good' },
      { label: 'qcut groups', value: '4 short, 3 long' },
      { label: 'get_dummies', value: '3 columns of 0/1', hot: true },
      { label: 'nlargest(2)', value: 'ids 5 and 3' },
    ],
    view: () => row(
      table({ title: 'pd.cut(rating, [0, 2, 3, 5])', cols: ['rating', 'mood'], lead: (i) => 'id ' + (i + 1),
        rows: [[2, 'bad'], [1, 'bad'], [4, 'good'], ['NaN', 'NaN'], [5, 'good'], [3, 'ok'], [2, 'bad'], [2, 'bad']],
        cellTone: (i, j) => (i === 3 ? 'null' : j === 1 ? (i === 2 || i === 4 ? 'keep' : i === 5 ? 'a' : 'drop') : '') }),
      col(codeBox(PY_BINS, 'python', 'bins.py'), output(OUT_BINS, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Reshape',
    title: 'Reshape: melt, pivot, unstack, crosstab, explode',
    kind: 'Toolkit',
    body: [
      'Data comes <strong>wide</strong> (one column per month) or <strong>long</strong> (one row per model and month). <code>melt</code> turns wide into long, which is what groupby and most plotting want; <code>pivot</code> turns long back into wide.',
      'Grouping by two columns gives a <strong>MultiIndex</strong>, a row label with 2 levels such as (pro, billing). <code>unstack</code> moves the inner level into columns, giving a plan × label grid, with <code>fill_value=0</code> for missing pairs. <code>pd.crosstab</code> counts two columns against each other in one call.',
      '<code>explode</code> turns a column of lists into one row per item (ticket 1 with tags login and crash became 2 rows), and <code>pd.concat(axis=1)</code> puts tables side by side by index.',
    ],
    example: { title: 'Wide or long?', steps: [
      'Spreadsheet export with a column per month: melt to long.',
      'groupby, plots and models: usually long.',
      'A report table for people: pivot or unstack to wide.',
      'Counts of two categories: crosstab.',
    ] },
    note: { title: 'In AI', text: 'Evaluation results are easiest to keep long (model, dataset, metric, value) and pivot only for the report. crosstab of true against predicted labels is a confusion matrix.' },
    plain: [
      { term: 'melt', means: 'Wide to long: column names become values in one column.', everyday: 'Turning a timetable grid into a list of trips.', ai: 'Tidy results for groupby and plots.' },
      { term: 'MultiIndex', means: 'A row label made of two or more levels.', everyday: 'Country and city together as an address.', ai: 'groupby on two keys.' },
      { term: 'crosstab', means: 'Counts of one category against another.', everyday: 'A tally of colours by size.', ai: 'Confusion matrix, label balance per segment.' },
    ],
    lines: block(16),
    facts: [
      { label: 'melt', value: '2 rows → 4 rows' },
      { label: 'Index levels', value: '2 (plan, label)' },
      { label: 'unstack', value: 'plan × label grid', hot: true },
      { label: 'explode', value: '2 lists → 3 rows' },
    ],
    view: () => row(
      table({ title: 'g.unstack(fill_value=0)', cols: ['billing', 'bug', 'question'], lead: (i) => ['free', 'pro'][i],
        rows: [[1, 2, 0], [2, 1, 1]], cellTone: (i, j) => (i === 0 && j === 2 ? 'null' : '') }),
      col(codeBox(PY_RESHAPE, 'python', 'reshape.py'), output(OUT_RESHAPE, { title: 'Output', tone: (i) => (i >= 7 && i <= 10 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Files & scale',
    title: 'Reading and writing: options, chunks, SQL, JSON, Parquet, method chains',
    kind: 'Toolkit',
    body: [
      'read_csv takes options that save memory and time: <code>usecols</code> reads only some columns, <code>dtype</code> sets types up front (label as category), <code>parse_dates</code> parses dates, and <code>chunksize</code> reads a file in pieces when it is bigger than memory (the rating total, 19.0, was summed 3 rows at a time).',
      '<code>pd.read_sql</code> runs a query on a database connection, here SQLite, and <code>read_json(lines=True)</code> reads JSONL. <strong>Parquet</strong> stores columns with their types, compressed: 200,000 rows took 5,870 KB as CSV and 1,918 KB as Parquet, and it reads back much faster.',
      'Looping with <code>itertuples</code> took 335 ms against 2.4 ms for the vectorised column sum, so loop only when you must (never <code>iterrows</code>, which is slower still). <code>assign</code> and <code>pipe</code> let you write cleaning as one readable chain without temporary variables.',
    ],
    example: { title: 'Pick the format', steps: [
      'Sharing with people or Excel: CSV.',
      'Big tables between Python steps: Parquet.',
      'Records for a model or API: JSONL.',
      'Data already in a database: read_sql with a query.',
    ] },
    note: { title: 'In AI', text: 'Training sets and feature tables are usually Parquet on cloud storage; Hugging Face datasets are stored as Parquet too. pandas reads s3:// and gs:// paths directly when the right package is installed.' },
    plain: [
      { term: 'chunksize', means: 'Read a file a few rows at a time as an iterator.', everyday: 'Eating a pizza slice by slice.', ai: 'Processing logs bigger than RAM.' },
      { term: 'Parquet', means: 'A compressed, typed, column-based file format.', everyday: 'A labelled filing cabinet vs a heap of paper.', ai: 'Feature stores, datasets.' },
      { term: 'method chain', means: 'Steps joined with dots, each returning a new DataFrame.', everyday: 'A recipe written as one list of steps.', ai: 'Readable, re-runnable cleaning.' },
    ],
    lines: block(17),
    facts: [
      { label: 'Chunked total', value: '19.0' },
      { label: 'CSV vs Parquet', value: '5,870 vs 1,918 KB', hot: true },
      { label: 'itertuples', value: '335 ms' },
      { label: 'Vectorised', value: '2.4 ms' },
    ],
    view: () => row(
      table({ title: '200,000 rows', cols: ['size'], lead: (i) => ['CSV', 'Parquet'][i], rows: [['5,870 KB'], ['1,918 KB']], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_FILES, 'python', 'files.py'), output(OUT_FILES, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Fourteen questions interviewers ask about pandas',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose output proves it.',
      'The most asked are 2 (loc versus iloc), 3 (missing values), 4 (agg, transform, apply) and 7 (chained assignment). For a data or AI role, expect 6 and 10: a merge that grows rows and a split that leaks are the two most common silent bugs.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a value from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Many interviews give you a small table and ask for the pandas and the SQL. Practise saying both: groupby + agg is GROUP BY, merge is JOIN, a boolean filter is WHERE, and a filter after groupby is HAVING.' },
    view: () => row(col(...PD_QA.slice(0, 7)), col(...PD_QA.slice(7))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise in your own editor before you look at the output. Each starts again from the raw tickets.csv and customers.csv, and the answers were printed by running the solutions (the last part of the code panel) with pandas 3.1 on Python 3.13.',
      'Two answers have a catch worth saying in an interview. In exercise 1, customer 101’s mean is 2.0 because mean skips the missing rating. In exercise 5, the missing rating counts as not unhappy, because NaN <= 2 is False.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down how many rows you expect before you run anything.',
      'Write the code without looking at the solution.',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one thing and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a confusion matrix with pd.crosstab: pretend a model predicted bug for every ticket containing “crash”, billing for “charged”, “refund” or “invoice”, and question otherwise, then compare with the real labels.' },
    lines: block(18),
    view: () => row(
      col(...PD_PRACTICE_CARDS),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  ],
};
