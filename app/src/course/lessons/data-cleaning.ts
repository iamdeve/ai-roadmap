// 04 · Data Cleaning: what dirty data looks like, a first inspection,
// duplicates, wrong types, inconsistent categories, rule checks, outliers
// (IQR rule and z-score), missing values (drop or fill, and why the choice
// matters), text cleaning for NLP, one reproducible cleaning function with a
// log, and a before / after check.
//
// One small messy file runs through the whole lesson: reviews_raw.csv, 12 rows
// of shop reviews meant for a sentiment model. Every output below was printed
// by pandas 2.0.3 on Python 3.11 (run, not typed). Scaling, encoding and the
// train / test split belong to the next lesson (Data Preprocessing).
// Added later for interview readiness: why values are missing (MCAR, MAR,
// MNAR), 10 interview questions and 5 exercises, run with pandas 3.1 and
// NumPy 2.5 on Python 3.13.

import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';
import { esc } from '../../engine/measure';

// ---------------------------------------------------------------- data
type Raw = [id: number, date: string, country: string, age: number | null, price: string, rating: number | null, text: string];
/** reviews_raw.csv as read_csv loads it (index 0–11). A "·" stands for a space you could not see. */
const raw: Raw[] = [
  [1, '2026-11-02', 'UK', 34, '19.99', 5, 'Love it. Works great'],
  [2, '2026-11-02', 'uk·', 28, '$24.50', 4, 'Good value'],
  [3, '03/11/2026', 'United Kingdom', null, '19.99', 2, 'Broke in a week<br>'],
  [4, '2026-11-04', 'US', 45, '22.00', null, '··okay I guess··'],
  [5, '2026-11-04', 'usa', 250, '21.50', 1, 'Bad! http://spam.io'],
  [6, '2026-11-05', 'USA', 39, '23.00', 5, 'LOVE IT. Works great!!'],
  [7, '2026-11-05', 'US', 41, '18.75', 3, '···'],
  [8, '2026-11-06', 'UK', 30, '2150.00', 4, 'Arrived fast'],
  [9, '2026-11-06', 'uk', 27, '20.00', 6, 'Nice colour'],
  [2, '2026-11-02', 'uk·', 28, '$24.50', 4, 'Good value'],
  [10, '2026-11-07', 'US', 52, '21.00', 4, 'Fast delivery'],
  [11, '2026-11-07', 'U.K.', 33, '22.50', 2, 'Stopped working'],
];
const COLS = ['id', 'date', 'country', 'age', 'price', 'rating', 'text'];
const fl = (v: number | null) => (v === null ? 'NaN' : v.toFixed(1));
const idx = (i: number) => String(i);

/** After drop_duplicates: index 0–8, 10, 11 (label 9 was the copy). */
const KEPT = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11];
const kept = KEPT.map((i) => raw[i]);
const keptIdx = (i: number) => String(KEPT[i]);

/** Step 1: what is wrong with each cell. */
const PROBLEM: Record<string, Tone> = {
  '2,3': 'null', '3,5': 'null', '6,6': 'null',                                   // missing / blank
  '1,4': 'a', '9,4': 'a', '2,1': 'a', '2,6': 'a', '3,6': 'a', '4,6': 'a', '5,6': 'a', // wrong format or junk
  '1,2': 'keep', '9,2': 'keep', '2,2': 'keep', '4,2': 'keep', '5,2': 'keep', '8,2': 'keep', '11,2': 'keep', // spelling variants
  '4,3': 'hot', '7,4': 'hot', '8,5': 'hot',                                       // impossible / extreme
};
const rawRows = raw.map((r) => [r[0], r[1], r[2], fl(r[3]), r[4], fl(r[5]), r[6]]);

/** Step 4: parsed dates and prices, as pandas prints them. */
const PARSED_DATE = ['2026-11-02', '2026-11-02', '2026-11-03', '2026-11-04', '2026-11-04', '2026-11-05', '2026-11-05', '2026-11-06', '2026-11-06', '2026-11-07', '2026-11-07'];
const PARSED_PRICE = ['19.99', '24.50', '19.99', '22.00', '21.50', '23.00', '18.75', '2150.00', '20.00', '21.00', '22.50'];

/** Step 7: prices after the type fix (11 rows). */
const PRICES = [19.99, 24.5, 19.99, 22, 21.5, 23, 18.75, 2150, 20, 21, 22.5];

/** reviews_clean.csv (7 rows), as saved in step 12. */
const CLEAN: [number, string, string, string, string, string][] = [
  [1, 'UK', '34.0', '19.99', '5.0', 'love it. works great'],
  [2, 'UK', '28.0', '24.50', '4.0', 'good value'],
  [3, 'UK', '34.0', '19.99', '2.0', 'broke in a week'],
  [5, 'US', '34.0', '21.50', '1.0', 'bad!'],
  [8, 'UK', '30.0', '21.25', '4.0', 'arrived fast'],
  [10, 'US', '52.0', '21.00', '4.0', 'fast delivery'],
  [11, 'UK', '33.0', '22.50', '2.0', 'stopped working'],
];

// ---------------------------------------------------------------- snippets (each one was run, in this order)
const PY_LOAD = `import pandas as pd
df = pd.read_csv("reviews_raw.csv")
print(df.shape)
print(df["price"].head(3).sum())
print(df["country"].nunique())`;
const OUT_LOAD = `(12, 7)
19.99$24.5019.99
8`;

const PY_LOOK = `df.info()
print(df["country"].value_counts())
print(df["age"].describe())`;
const OUT_LOOK = `<class 'pandas.core.frame.DataFrame'>
RangeIndex: 12 entries, 0 to 11
Data columns (total 7 columns):
 #   Column   Non-Null Count  Dtype  
---  ------   --------------  -----  
 0   id       12 non-null     int64  
 1   date     12 non-null     object 
 2   country  12 non-null     object 
 3   age      11 non-null     float64
 4   price    12 non-null     object 
 5   rating   11 non-null     float64
 6   text     12 non-null     object 
dtypes: float64(2), int64(1), object(4)
memory usage: 804.0+ bytes
country
US                3
UK                2
uk                2
United Kingdom    1
usa               1
USA               1
uk                1
U.K.              1
Name: count, dtype: int64
count     11.000000
mean      55.181818
std       65.098108
min       27.000000
25%       29.000000
50%       34.000000
75%       43.000000
max      250.000000
Name: age, dtype: float64`;

const PY_DUP = `print(df.duplicated().sum())
dups = df[df.duplicated(keep=False)]
print(dups[["id", "country", "text"]])
df = df.drop_duplicates()
print(df.shape)`;
const OUT_DUP = `1
   id country        text
1   2     uk   Good value
9   2     uk   Good value
(11, 7)`;

const PY_TYPES = `price = df["price"].str.replace("$", "", regex=False)
df["price"] = pd.to_numeric(price, errors="coerce")
df["date"] = pd.to_datetime(df["date"], format="mixed",
                            dayfirst=True)
print(df[["date", "price"]].dtypes)
print(df.loc[2, "date"].date())
print(round(df["price"].head(3).sum(), 2))
print(pd.to_numeric(pd.Series(["21.5", "n/a"]),
                    errors="coerce").tolist())`;
const OUT_TYPES = `date     datetime64[ns]
price           float64
dtype: object
2026-11-03
64.48
[21.5, nan]`;

const PY_CAT = `c = df["country"].str.strip().str.upper()
print(c.unique())
fix = {"UNITED KINGDOM": "UK", "U.K.": "UK", "USA": "US"}
df["country"] = c.replace(fix)
print(df["country"].value_counts())`;
const OUT_CAT = `['UK' 'UNITED KINGDOM' 'US' 'USA' 'U.K.']
country
UK    6
US    5
Name: count, dtype: int64`;

const PY_RULES = `rules = {"age": (0, 120), "rating": (1, 5)}
for col, (lo, hi) in rules.items():
    bad = df[col].notna() & ~df[col].between(lo, hi)
    print(col, "broken ids:", df.loc[bad, "id"].tolist())
    df[col] = df[col].where(~bad)`;
const OUT_RULES = `age broken ids: [5]
rating broken ids: [9]`;

const PY_OUTL = `p = df["price"]
q1, q3 = p.quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(round(q1, 2), q3, round(lo, 2), round(hi, 2))
print(df.loc[~p.between(lo, hi), ["id", "price"]])
z = (p - p.mean()) / p.std()
print(round(z.max(), 2), round(z.drop(7).abs().max(), 2))
df["price"] = p.where(p.between(lo, hi))`;
const OUT_OUTL = `19.99 22.75 15.86 26.88
   id   price
7   8  2150.0
3.02 0.31`;

const PY_MISS = `n = df.isna().sum()
print(n[n > 0])
raw_age = pd.read_csv("reviews_raw.csv")["age"]
print(round(raw_age.mean(), 1), raw_age.median())
print(round(df["age"].mean(), 1), df["age"].median())
print(df["country"].mode()[0])
df = df.dropna(subset=["rating"])
df["age_missing"] = df["age"].isna()
for col in ["age", "price"]:
    df[col] = df[col].fillna(df[col].median())
print(df.shape, df.isna().sum().sum())`;
const OUT_MISS = `age       2
price     1
rating    2
dtype: int64
55.2 34.0
36.6 34.0
UK
(9, 8) 0`;

const PY_TEXT = `t = df["text"].str.replace(r"<[^>]+>", " ", regex=True)
t = t.str.replace(r"http\\S+", "", regex=True)
t = t.str.lower().str.split().str.join(" ")
df["text"] = t
df = df[df["text"].str.len() >= 3]
key = df["text"].str.replace(r"[^a-z ]", "", regex=True)
df = df[~key.duplicated()]
print(df[["id", "text"]])`;
const OUT_TEXT = `    id                  text
0    1  love it. works great
1    2            good value
2    3       broke in a week
4    5                  bad!
7    8          arrived fast
10  10         fast delivery
11  11       stopped working`;

const PY_RUN = `from steps import *
STEPS = [drop_dups, fix_types, fix_country,
         apply_rules, drop_outliers,
         fill_missing, clean_text]

def show(name, df):
    nan = df.isna().sum().sum()
    print(f"{name:<14}{len(df):>4}{nan:>4}")

def run(df, steps):
    show("start", df)
    for step in steps:
        df = step(df.copy())
        show(step.__name__, df)
    return df

clean = run(pd.read_csv("reviews_raw.csv"), STEPS)`;
const OUT_RUN = `start           12   2
drop_dups       11   2
fix_types       11   2
fix_country     11   2
apply_rules     11   4
drop_outliers   11   5
fill_missing     9   0
clean_text       7   0`;

const PY_CHECK = `raw = pd.read_csv("reviews_raw.csv")
for name, d in [("raw", raw), ("clean", clean)]:
    print(name, d.shape, d.isna().sum().sum(),
          d["country"].nunique(), d["price"].dtype)
assert not clean.duplicated().any()
assert clean["rating"].between(1, 5).all()
assert (clean["text"].str.len() >= 3).all()
clean.to_csv("reviews_clean.csv", index=False)`;
const OUT_CHECK = `raw (12, 7) 2 8 object
clean (7, 8) 0 2 float64`;

/** One function from steps.py (the file that holds steps 3–9 as functions). */
const PY_STEPS = `FIX = {"UNITED KINGDOM": "UK", "U.K.": "UK", "USA": "US"}

def fix_country(df):
    c = df["country"].str.strip().str.upper()
    return df.assign(country=c.replace(FIX))
# … one def like this for each of steps 3 to 9`;

// ---------------------------------------------------------------- code panel
// The whole lesson as one script; each step lights up its own block.
const PY_WHY = `import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 1000
age = pd.Series(rng.integers(18, 70, n))
income = (20_000 + 900 * (age - 18) + rng.normal(0, 8_000, n)).round(-2)
print("true mean", round(income.mean()))

mcar = income.mask(rng.random(n) < 0.3)              # random 30%
mar = income.mask((age < 35) & (rng.random(n) < 0.6))  # the young skip it
mnar = income.mask(income > income.quantile(0.7))     # high earners hide
for name, s in [("MCAR", mcar), ("MAR", mar), ("MNAR", mnar)]:
    print(f"{name:4} {s.isna().sum():3} missing, mean of the rest {round(s.mean())}")

band = pd.cut(age, [17, 34, 49, 69])
fill_all = mar.fillna(mar.median())
fill_band = mar.fillna(mar.groupby(band, observed=True).transform("median"))
print("MAR filled: one median", round(fill_all.mean()),
      "| median per age band", round(fill_band.mean()))`;
const OUT_WHY = `true mean 43609
MCAR 323 missing, mean of the rest 43670
MAR  181 missing, mean of the rest 47558
MNAR 297 missing, mean of the rest 35729
MAR filled: one median 47728 | median per age band 43873`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const CL_QA = [
  card('1. Your first five minutes with a new dataset?', 'shape, info() for types and non-null counts, head(), describe() for ranges, value_counts() on categories, and duplicated().sum(). These find most problems before you write any fix (step 2).'),
  card('2. How do you find duplicates that are not exact?', 'Normalise first (strip spaces, lower-case, remove punctuation), then compare; for near-duplicates compare a key such as user + text, or a hash of the cleaned text. Exact duplicated() found 0 in practice 1; after normalising it found 2 (step 3).'),
  card('3. A numeric column was read as text. Why, and how do you fix it?', 'One bad value such as “$1,299” or “n/a” turns the whole column into text. Remove the symbols, then pd.to_numeric(errors="coerce") turns what still fails into NaN, so you can count and inspect it (step 4, practice 2).'),
  card('4. How do you detect outliers?', 'The IQR rule flags values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR; the z-score flags values more than about 3 standard deviations from the mean, but the outlier itself inflates the mean and std. Then decide: error to fix, or rare but real (step 7, practice 3).'),
  card('5. Drop or fill missing values?', 'Never fill the label. Drop rows when few are missing at random; otherwise fill features with the median (numbers) or mode (categories), fitted on training data only, and add a was-missing flag (step 8).'),
  card('6. What are MCAR, MAR and MNAR?', 'Missing completely at random, at random given another column, and not at random (depends on the missing value itself). Only MCAR leaves an unbiased sample; MAR can be fixed with group-wise fills; MNAR needs a flag and honest reporting (step 9).'),
  card('7. Mean or median for imputation?', 'The median, for skewed data or data with outliers: one wrong age of 250 pulled the mean to 55.2 while the median stayed 34.0. The mean is fine for roughly symmetric data with no outliers (step 8).'),
  card('8. How do you clean text for an NLP model?', 'Remove HTML and extra spaces, fix encoding, and decide on case and punctuation for the model you use. Modern transformer tokenizers want near-raw text, so clean less for them than for bag-of-words models (step 10).'),
  card('9. How do you make cleaning reproducible?', 'Put every step in one function or script that reads the raw file and writes a new one, log row counts after each step, never edit raw data by hand, and add checks that fail loudly (steps 11 and 12).'),
  card('10. What goes wrong with dates?', 'Mixed formats and day-first vs month-first: 03/11 is March 11 or 3 November. In practice 5, dayfirst=True even turned the ISO date 2026-11-02 into 11 February. Parse each known format explicitly and store ISO dates (step 4, practice 5).'),
];

const CL_PRACTICE_CARDS = [
  card('1. Hidden duplicates', 'Count duplicates in " Great!", "great!", "GREAT! ", "too slow" as they are, then after strip and lower.'),
  card('2. Prices as text', 'Turn "$1,299.00", "45", "n/a" and "12.5 USD" into numbers, with NaN for what cannot be read.'),
  card('3. IQR fences', 'Find the lower and upper fences of 10, 12, 12, 13, 12, 11, 14, 13, 15, 102, and list the outliers.'),
  card('4. Fill by group', 'Fill each missing rent with the median rent of its own city, after adding a rent_missing flag.'),
  card('5. Mixed dates', 'Parse "2026-11-02", "03/11/2026" and "Nov 4, 2026" with format="mixed" and dayfirst=True. Check every result.'),
  card('6. Say it out loud', 'Explain to a teammate why filling missing incomes with one median can make a model think young people earn more than they do.', 'keep'),
];

const CL_PY_PRACTICE = `import numpy as np, pandas as pd

# P1 duplicates hiding behind spaces and case
t = pd.Series([" Great!", "great!", "GREAT! ", "too slow"])
print("P1", t.duplicated().sum(), t.str.strip().str.lower().duplicated().sum())

# P2 prices as text
p = pd.Series(["$1,299.00", "45", "n/a", "12.5 USD"])
clean = p.str.replace(r"[$,]|USD", "", regex=True).str.strip()
print("P2", pd.to_numeric(clean, errors="coerce").tolist())

# P3 the IQR rule
x = pd.Series([10, 12, 12, 13, 12, 11, 14, 13, 15, 102])
q1, q3 = x.quantile([0.25, 0.75])
lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print("P3", lo, hi, x[(x < lo) | (x > hi)].tolist())

# P4 fill rent with the median of its own city
df = pd.DataFrame({"city": ["A", "A", "A", "B", "B", "B"],
                   "rent": [500, np.nan, 700, 1500, 1700, np.nan]})
df["rent_missing"] = df["rent"].isna()
df["rent"] = df["rent"].fillna(df.groupby("city")["rent"].transform("median"))
print("P4", df["rent"].tolist(), df["rent_missing"].sum())

# P5 three date formats in one column
d = pd.to_datetime(pd.Series(["2026-11-02", "03/11/2026", "Nov 4, 2026"]),
                   format="mixed", dayfirst=True)
print("P5", d.dt.strftime("%Y-%m-%d").tolist())`;
const CL_OUT_PRACTICE = `P1 0 2
P2 [1299.0, 45.0, nan, 12.5]
P3 9.375 16.375 [102]
P4 [500.0, 600.0, 700.0, 1500.0, 1700.0, 1600.0] 2
P5 ['2026-02-11', '2026-11-03', '2026-11-04']`;

const parts: [string, string][] = [
  ['# load the raw file: no error, but the sums are wrong', PY_LOAD],
  ['# inspect first: info, value_counts, describe', PY_LOOK],
  ['# duplicates: the same row twice', PY_DUP],
  ['# wrong types: text to numbers and dates', PY_TYPES],
  ['# one spelling per category', PY_CAT],
  ['# rules: impossible values become NaN', PY_RULES],
  ['# outliers: the IQR rule (and the z-score)', PY_OUTL],
  ['# missing values: drop the label, fill the features', PY_MISS],
  ['# why is it missing? MCAR, MAR, MNAR', PY_WHY],
  ['# clean the review text for NLP', PY_TEXT],
  ['# one reproducible function, with a log', PY_RUN],
  ['# before / after checks, then save', PY_CHECK],
  ['# practice: five small exercises', CL_PY_PRACTICE],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its snippet). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- local diagram
/** Prices on a number line: the IQR box, the two fences, and 2150 far off the scale.
 *  Uses the `.plane` chart classes from app.css. */
function priceLine(): string {
  const W = 660, H = 142, L = 24, AX = 560, Y = 100, lo = 14, hi = 30;
  const sx = (v: number) => L + ((v - lo) / (hi - lo)) * (AX - L);
  const txt = (x: number, y: number, s: string, cls = 'lb') => `<text class="${cls}" x="${x}" y="${y}" text-anchor="middle">${esc(s)}</text>`;
  let g = '';
  for (let v = lo; v <= hi; v += 2) g += `<line class="grid" x1="${sx(v)}" y1="${Y - 62}" x2="${sx(v)}" y2="${Y}"/>${txt(sx(v), Y + 13, String(v), 'tk')}`;
  g += `<line class="ax" x1="${L}" y1="${Y}" x2="${AX}" y2="${Y}"/>`;
  g += `<polyline class="cv thin t-b" points="${AX + 6},${Y + 6} ${AX + 12},${Y - 6}"/><polyline class="cv thin t-b" points="${AX + 12},${Y + 6} ${AX + 18},${Y - 6}"/>`;
  g += `<line class="ax" x1="${AX + 24}" y1="${Y}" x2="${W - 10}" y2="${Y}"/>${txt(W - 36, Y + 13, '2150', 'tk')}`;
  const [q1, q3] = [sx(19.99), sx(22.75)];
  g += `<polygon class="pg" points="${q1},${Y - 44} ${q3},${Y - 44} ${q3},${Y - 14} ${q1},${Y - 14}"/>`;
  g += txt(q1, Y - 53, 'Q1 19.99') + txt(q3, Y - 53, 'Q3 22.75');
  [15.86, 26.88].forEach((f) => {
    g += `<polyline class="cv thin dash t-drop" points="${sx(f)},${Y - 62} ${sx(f)},${Y}"/>`;
    g += `<text class="lb t-drop" x="${sx(f)}" y="${Y - 72}" text-anchor="middle">fence ${f}</text>`;
  });
  const seen: Record<number, number> = {};
  PRICES.filter((p) => p < 100).forEach((p) => {
    const k = (seen[p] = (seen[p] ?? -1) + 1);
    const twin = PRICES.filter((q) => q === p).length > 1;
    g += `<circle class="pp t-keep" cx="${sx(p)}" cy="${Y - 29 + (twin ? (k ? 7 : -7) : 0)}" r="5"/>`;
  });
  g += `<circle class="pp t-drop" cx="${W - 36}" cy="${Y - 29}" r="6"/>`;
  g += `<text class="lb t-drop" x="${W - 36}" y="${Y - 50}" text-anchor="middle">id 8</text>`;
  g += txt((L + AX) / 2, H - 6, 'price ($): 11 reviews', 'tk');
  return `<figure class="plane"><figcaption><b>df["price"] on a number line</b></figcaption>
    <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">${g}</svg></figure>`;
}

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '04-data-cleaning',
  code,
  factsTitle: 'The dataset',
  factsFoot: 'Clean data beats a clever model: fix the data first, in code, so it can be re-run.',
  steps: [
  {
    label: 'Dirty data',
    title: 'What dirty data looks like',
    kind: 'Concept',
    body: [
      '<strong>Dirty data</strong> is data with mistakes in it: values that are missing, written in the wrong format, spelled three ways, impossible, or copied twice. Real data is almost always dirty, because people, forms and scrapers make it.',
      'Our file, <code>reviews_raw.csv</code>, holds 12 shop reviews for a sentiment model: <code>text</code> is the input, <code>rating</code> the answer. Every coloured cell is a problem; the key on the right names the kind.',
      'pandas loads it without one error. That is the danger: the mess only shows when you compute. Adding 3 prices <strong>glues text together</strong> (<code>19.99$24.5019.99</code>) because one price has a <code>$</code>, so the whole column stayed text. And there are 8 country spellings for 2 countries.',
    ],
    example: { title: 'Read the damage', steps: [
      'Review id 2 is in the file twice: the second copy is struck out.',
      'Impossible or extreme: age 250 (id 5), rating 6 on a 1–5 scale (id 9), price 2150.00 for a $20 item (id 8).',
      'Missing: the age of id 3, the rating of id 4; the text of id 7 is only spaces.',
      'UK, uk·, uk, U.K. and United Kingdom are one country; US, usa and USA are another.',
    ] },
    note: { title: 'In AI', text: 'Garbage in, garbage out: a model learns whatever is in the data, mistakes included. Cleaning is often most of the work in a real AI project, and where the biggest accuracy gains hide.' },
    plain: [
      { term: 'dirty data', means: 'Data with errors: missing, wrongly formatted, inconsistent, impossible or duplicated values.', everyday: 'An address book where one friend is in twice and another has no number.', ai: 'Trained on as it is, a model learns the errors too.' },
      { term: 'NaN', means: 'Short for “not a number”: the marker pandas uses for a missing value.', everyday: 'A blank box on a paper form.', ai: 'Most models stop with an error, or quietly go wrong, when they meet a NaN.' },
      { term: 'garbage in, garbage out', means: 'A model can only be as good as the data it learns from.', everyday: 'A cake made with spoiled milk tastes bad, however good the baker.', ai: 'Fixing wrong labels often helps more than a bigger model.' },
    ],
    lines: block(0),
    facts: [
      { label: 'Rows', value: '12', hint: '11 real reviews' },
      { label: 'Columns', value: '7' },
      { label: 'Problem kinds', value: '5', hot: true },
      { label: 'Countries', value: '8 spellings', hint: '2 real' },
    ],
    view: () => row(
      table({ title: 'df', sub: 'reviews_raw.csv · 12 rows', cols: COLS, rows: rawRows,
        cellTone: (i, j) => PROBLEM[`${i},${j}`] ?? '', rowTone: (i) => (i === 9 ? 'drop' : ''),
        caption: '· marks a space you could not see in the file.' }),
      col(
        table({ title: 'key', cols: ['problem', 'example'], rows: [
          ['missing', 'NaN'], ['wrong format', '$24.50'], ['spelling', 'usa'],
          ['impossible', '250'], ['duplicate', 'id 2']],
          cellTone: (i, j) => (j === 0 ? (['null', 'a', 'keep', 'hot', ''] as Tone[])[i] : ''), rowTone: (i) => (i === 4 ? 'drop' : '') }),
        output(OUT_LOAD, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'null' : '') }),
      ),
    ),
  },
  {
    label: 'Inspect',
    title: 'Inspect first: info, value_counts, describe',
    kind: 'Step',
    body: [
      'Never clean blind. <code>df.info()</code> lists each column’s <strong>non-null count</strong> and <strong>dtype</strong> (the type pandas chose). <code>age</code> and <code>rating</code> have 11 of 12: one missing each. <code>price</code> is <code>object</code> (text) instead of a number: the sign of the <code>$</code>.',
      '<code>value_counts()</code> counts each distinct value. It lists <code>uk</code> <strong>twice</strong>: one of them is really <code>"uk "</code> with a space at the end. Run it on every <strong>categorical</strong> column (one with a few repeated names, like country).',
      '<code>describe()</code> sums up a number column. The max age is 250, and it drags the mean up to 55.2 while the median (the 50% line) is 34. A big gap between mean and median hints that something extreme is in there.',
    ],
    example: { title: 'What each command told us', steps: [
      'info: age 11 non-null, rating 11 non-null → 2 missing values.',
      'info: price is <code>object</code> → text mixed into a number column.',
      'value_counts: 8 spellings for 2 countries, “uk” listed twice.',
      'describe: max 250, mean 55.2 but median 34.0 → an impossible age.',
    ] },
    note: { title: 'In AI', text: 'Write these numbers down before you change anything: they are your “before” picture. In a team, this first look becomes a short data report that travels with the dataset.' },
    plain: [
      { term: 'dtype', means: 'The type pandas stores a column as: int64 whole numbers, float64 decimals, object text, datetime64 dates.', everyday: 'A form box set to accept only digits.', ai: 'A number column read as object (text) cannot be fed to a model.' },
      { term: 'value_counts()', means: 'Counts how often each distinct value appears in a column, most common first.', everyday: 'Tallying the votes for each candidate.', ai: 'Shows label balance, and spelling variants in categories.' },
      { term: 'categorical column', means: 'A column whose values come from a small set of names.', everyday: 'T-shirt sizes: S, M, L.', ai: 'Each category must be spelled one way, or the model sees several.' },
      { term: 'mean vs median', means: 'mean: the sum divided by the count. median: the middle value once sorted.', everyday: 'One billionaire walks into a café: the mean income jumps, the median barely moves.', ai: 'A mean far from the median warns of outliers.' },
    ],
    lines: block(1),
    facts: [
      { label: 'Missing', value: '2', hint: 'age, rating' },
      { label: 'price dtype', value: 'object', hint: 'should be float64', hot: true },
      { label: 'Spellings', value: '8', hint: 'for 2 countries' },
      { label: 'Max age', value: '250' },
    ],
    view: () => {
      const L = OUT_LOOK.split('\n');
      return col(
        row(
          output(L.slice(0, 14).join('\n'), { title: 'df.info()', tone: (i) => (i === 8 || i === 10 ? 'null' : i === 9 ? 'hot' : '') }),
          output(L.slice(14, 24).join('\n'), { title: 'value_counts()', tone: (i) => (i === 3 || i === 7 ? 'hot' : '') }),
          output(L.slice(24).join('\n'), { title: 'describe()', tone: (i) => (i === 7 ? 'hot' : i === 1 || i === 5 ? 'a' : '') }),
        ),
      );
    },
  },
  {
    label: 'Duplicates',
    title: 'Duplicates: the same row twice',
    kind: 'Step',
    body: [
      'A <strong>duplicate</strong> is a row that appears more than once. It happens when a scraper reads a page twice, a file is appended twice, or a form is sent twice. Review 2 is in our file two times.',
      '<code>df.duplicated()</code> is True for every row that exactly copies an <strong>earlier</strong> row; the first one stays False. <code>keep=False</code> marks every copy, so you can look at them all. <code>drop_duplicates()</code> keeps the first and removes the rest.',
      'Also check the key column alone: <code>df["id"].duplicated()</code> finds one id with different values, which means two versions of one record. Then you have to decide which version is right.',
    ],
    example: { steps: [
      'Row 9 matches row 1 in all 7 columns → True.',
      'No other row has an earlier twin → False.',
      '<code>duplicated().sum()</code> counts the Trues: 1. <code>drop_duplicates()</code>: shape (12, 7) → (11, 7).',
      'The index now skips 9: pandas does not renumber the rows.',
    ] },
    note: { title: 'In AI', text: 'Copies make a model over-weight those examples. Worse, one copy can land in the training data and the other in the test data, so the test score looks better than the model really is (leakage).' },
    plain: [
      { term: 'duplicate row', means: 'A row whose values are exactly the same as another row’s.', everyday: 'The same receipt filed twice in your expenses.', ai: 'Counts one example twice, as if it were twice as important.' },
      { term: 'duplicated() / keep=False', means: 'True for each row that repeats an earlier row; keep=False marks every copy, the first too.', everyday: 'Ticking the second entry on a guest list that has a name twice.', ai: 'The standard first check on any scraped or merged dataset.' },
      { term: 'drop_duplicates()', means: 'Removes the repeated rows and keeps the first of each.', everyday: 'Throwing away the second copy of the receipt.', ai: 'Run it before you split data into training and test parts.' },
      { term: 'leakage', means: 'When test data slips into training, so the test score is too good to be true.', everyday: 'A student who saw the exam questions the night before.', ai: 'Duplicates across train and test are one of the most common causes.' },
    ],
    lines: block(2),
    facts: [
      { label: 'Rows in', value: '12' },
      { label: 'Duplicated', value: '1', hint: 'review 2', hot: true },
      { label: 'Shape after', value: '(11, 7)' },
    ],
    view: () => row(
      table({ title: 'df', sub: 'id, country, text', cols: ['id', 'country', 'text'], rows: raw.map((r) => [r[0], r[2], r[6]]), lead: idx,
        rowTone: (i) => (i === 9 ? 'drop' : i === 1 ? 'hot' : ''),
        check: { head: 'duplicated()', cell: (i) => (i === 9 ? 'True' : 'False'), tone: (i) => (i === 9 ? 'drop' : '') } }),
      col(
        codeBox(PY_DUP, 'python', 'clean.py'),
        output(OUT_DUP, { title: 'Output', tone: (i) => (i === 0 || i === 4 ? 'hot' : i === 3 ? 'drop' : i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Wrong types',
    title: 'Wrong types: numbers and dates stored as text',
    kind: 'Step',
    body: [
      'One <code>$24.50</code> made pandas read the whole <code>price</code> column as text. Fix: remove the <code>$</code> with <code>.str.replace</code>, then <code>pd.to_numeric</code> turns the text into numbers (<code>float64</code>).',
      '<code>errors="coerce"</code> means: when a value cannot become a number, put NaN there instead of stopping with an error. The job keeps running, but each new NaN is a value you lost, so count them afterwards (the last output line shows <code>"n/a"</code> becoming <code>nan</code>).',
      'Dates came in two formats. <code>pd.to_datetime(…, format="mixed", dayfirst=True)</code> reads each value on its own; <code>dayfirst=True</code> says <code>03/11/2026</code> is 3 November (UK style), not 11 March (US style). Only where the data came from can tell you which is right.',
    ],
    example: { steps: [
      '"$24.50" → remove "$" → "24.50" → to_numeric → 24.5.',
      '"2150.00" → 2150.0: a real number now, so step 7 can test it.',
      '"03/11/2026" with dayfirst → 2026-11-03, which sits between the 2nd and the 4th: right.',
      'The first 3 prices now add up: 19.99 + 24.50 + 19.99 = 64.48.',
    ] },
    note: { title: 'Watch out', text: 'A date read the wrong way gives no error, only a wrong date. Check the min and max date after parsing: one review in March in a November file gives the mistake away.' },
    plain: [
      { term: 'pd.to_numeric', means: 'Turns text like "24.50" into the number 24.5.', everyday: 'Reading “twenty-four fifty” off a receipt and typing 24.50 into a calculator.', ai: 'Inputs must be numbers before a model can use them.' },
      { term: 'errors="coerce"', means: 'Values that cannot be converted become NaN instead of stopping the program.', everyday: 'A cashier who puts unreadable coupons aside instead of closing the till.', ai: 'Keeps a long data job running; count the new NaNs after.' },
      { term: 'datetime64', means: 'pandas’ type for dates and times: you can sort, subtract and group them by month.', everyday: 'A date on a calendar instead of words on a sticky note.', ai: 'Time inputs (weekday, hour) and splitting by date need real dates.' },
      { term: 'dayfirst', means: 'Tells pandas that in 03/11/2026 the first number is the day.', everyday: '03/11 is 3 November in the UK and March 11 in the US.', ai: 'A wrong guess silently swaps days and months in your data.' },
    ],
    lines: block(3),
    facts: [
      { label: 'price', value: 'object → float64', hot: true },
      { label: 'date', value: 'object → datetime64' },
      { label: '03/11/2026', value: '2026-11-03', hint: 'dayfirst' },
      { label: 'First 3 prices', value: '64.48' },
    ],
    view: () => row(
      table({ title: 'df', sub: 'text → real types', cols: ['date (text)', '→ datetime64', 'price (text)', '→ float64'], lead: keptIdx,
        rows: kept.map((r, i) => [r[1], PARSED_DATE[i], r[4], PARSED_PRICE[i]]),
        cellTone: (i, j) => (KEPT[i] === 2 && j < 2 ? (j === 0 ? 'a' : 'keep') : KEPT[i] === 1 && j >= 2 ? (j === 2 ? 'a' : 'keep') : j === 1 || j === 3 ? 'hot' : '') }),
      col(
        codeBox(PY_TYPES, 'python', 'clean.py'),
        output(OUT_TYPES, { title: 'Output', tone: (i) => (i === 0 || i === 1 ? 'keep' : i === 3 || i === 4 ? 'hot' : i === 5 ? 'null' : '') }),
      ),
    ),
  },
  {
    label: 'Categories',
    title: 'One spelling per category',
    kind: 'Step',
    body: [
      'Countries came as <code>UK</code>, <code>uk·</code>, <code>uk</code>, <code>U.K.</code>, <code>United Kingdom</code>, <code>US</code>, <code>usa</code> and <code>USA</code>. To a computer these are 8 different values, so a model would treat “uk” and “UK” as two countries.',
      'Fix it in two moves. First the cheap general rules: <code>.str.strip()</code> removes spaces at both ends, <code>.str.upper()</code> turns every letter into a capital. That alone brings 8 spellings down to 5.',
      'Then a <strong>mapping</strong> for the rest: a dict from each variant to the one name you keep (the <strong>canonical</strong> value). <code>.replace(fix)</code> swaps them; values that are not in the dict stay as they are.',
    ],
    example: { steps: [
      '"uk " → strip → "uk" → upper → "UK".',
      '"United Kingdom" → upper → "UNITED KINGDOM" → fix → "UK".',
      '"usa" → upper → "USA" → fix → "US".',
      'value_counts after: UK 6, US 5 → 11 rows, 2 countries.',
    ] },
    note: { title: 'In AI', text: 'In the next lesson each category becomes its own column (encoding). Eight spellings would make 8 columns for 2 countries and split what the model learns about each one.' },
    plain: [
      { term: 'strip()', means: 'Removes spaces, tabs and line breaks at the start and end of a text.', everyday: 'Trimming the loose threads off both ends of a rope.', ai: 'Invisible trailing spaces are a classic cause of “two” identical labels.' },
      { term: 'upper() / lower()', means: 'Turns every letter into a capital (upper) or a small letter (lower).', everyday: 'Writing a name in block capitals on a form.', ai: 'Makes “Uk”, “uk” and “UK” the same value.' },
      { term: 'mapping (dict) + replace', means: 'A dict from each wrong spelling to the right one; replace swaps them.', everyday: 'A table at the post office: “U.K., Britain, GB → United Kingdom”.', ai: 'The usual way to merge label names, like “pos” and “positive”.' },
      { term: 'canonical value', means: 'The one agreed spelling you keep for a category.', everyday: 'Your name written the same way on every document.', ai: 'One spelling = one category the model can learn from.' },
    ],
    lines: block(4),
    facts: [
      { label: 'Before', value: '8 values' },
      { label: 'strip + upper', value: '5 values' },
      { label: 'After fix', value: 'UK 6 · US 5', hot: true },
    ],
    view: () => {
      const m: [string, number, string, string][] = [
        ['US', 3, 'US', 'US'], ['UK', 2, 'UK', 'UK'], ['uk·', 1, 'UK', 'UK'], ['United Kingdom', 1, 'UNITED KINGDOM', 'UK'],
        ['usa', 1, 'USA', 'US'], ['USA', 1, 'USA', 'US'], ['uk', 1, 'UK', 'UK'], ['U.K.', 1, 'U.K.', 'UK'],
      ];
      return row(
        table({ title: 'country values', sub: '11 rows', cols: ['raw', 'n', 'strip().upper()', 'replace(fix)'], rows: m,
          cellTone: (i, j) => (j === 2 && m[i][2] !== m[i][3] ? 'hot' : j === 3 ? (m[i][3] === 'UK' ? 'a' : 'b') : ''),
          caption: 'Highlighted: the 3 values the dict still has to fix. Amber = UK, blue = US.' }),
        col(
          codeBox(PY_CAT, 'python', 'clean.py'),
          output(OUT_CAT, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'a' : i === 3 ? 'b' : '') }),
        ),
      );
    },
  },
  {
    label: 'Rule checks',
    title: 'Rule checks: catch impossible values',
    kind: 'Step',
    body: [
      'Some values have the right type but cannot be true: an age of 250, a rating of 6 on a 1–5 scale. You catch them with <strong>rules</strong> written from what you know about the real world: age is 0 to 120, rating is 1 to 5.',
      '<code>between(lo, hi)</code> is True when a value is inside the range, ends included. <code>~</code> flips True and False, so <code>~between</code> marks values outside. <code>notna()</code> leaves out values that are already missing: that is a different problem.',
      'What to do with a broken value? <code>.where(~bad)</code> keeps the good values and puts NaN in the broken ones. The row stays, because its other columns are fine; step 8 decides what to do with the hole.',
    ],
    example: { steps: [
      'id 5: age 250. Is 250 between 0 and 120? No → broken → NaN.',
      'id 9: rating 6. Between 1 and 5? No → broken → NaN.',
      'id 3: age is already NaN → notna() is False → not counted as broken.',
      'Every other row passes both rules.',
    ] },
    note: { title: 'In AI', text: 'Keep rules as data (like the dict here) and run them on every new batch, not once. Libraries such as pandera and Great Expectations do this at scale (not used here).' },
    plain: [
      { term: 'validation rule', means: 'A check every value must pass, written from what is possible in the real world.', everyday: 'A form that refuses a birth year of 1700.', ai: 'Stops broken data before it reaches training or a live model.' },
      { term: 'between(lo, hi)', means: 'True when a value is at least lo and at most hi.', everyday: 'A ride that admits children from 100 to 140 cm.', ai: 'The simplest range check on any number column.' },
      { term: '~ (not)', means: 'Flips every True to False and every False to True in a mask.', everyday: 'Turning “passed” into “failed” on a tick list.', ai: '~between(…) picks exactly the values that break a rule.' },
      { term: 'where(cond)', means: 'Keeps each value where cond is True and puts NaN where it is False.', everyday: 'Rubbing out only the wrong answers on a test sheet.', ai: 'Removes a bad value without losing the whole example.' },
    ],
    lines: block(5),
    facts: [
      { label: 'Rules', value: '2', hint: 'age 0–120, rating 1–5' },
      { label: 'Broken', value: 'id 5 age, id 9 rating', hot: true },
      { label: 'Rows removed', value: '0', hint: 'values → NaN' },
    ],
    view: () => row(
      table({ title: 'df', sub: 'after the type fix', cols: ['id', 'age', 'rating'], lead: keptIdx,
        rows: kept.map((r) => [r[0], fl(r[3]), fl(r[5])]),
        cellTone: (i, j) => ((kept[i][0] === 5 && j === 1) || (kept[i][0] === 9 && j === 2) ? 'hot' : (j === 1 && kept[i][3] === null) || (j === 2 && kept[i][5] === null) ? 'null' : ''),
        check: { head: 'rules', cell: (i) => (kept[i][0] === 5 ? 'age 250 ✗ → NaN' : kept[i][0] === 9 ? 'rating 6 ✗ → NaN' : (kept[i][3] === null || kept[i][5] === null) ? 'NaN: skipped' : '✓'),
          tone: (i) => (kept[i][0] === 5 || kept[i][0] === 9 ? 'drop' : kept[i][3] === null || kept[i][5] === null ? '' : 'keep') } }),
      col(
        codeBox(PY_RULES, 'python', 'clean.py'),
        output(OUT_RULES, { title: 'Output', tone: () => 'hot' }),
        callout('Broken values become <strong>NaN</strong>; the rows stay.', 'null'),
      ),
    ),
  },
  {
    label: 'Outliers',
    title: 'Outliers: the IQR rule and the z-score',
    kind: 'Concept',
    body: [
      'An <strong>outlier</strong> is a value far from the others. It can be an error (2150.00 for a $20 item: a lost decimal point) or real but rare (a $2,000 laptop). 2150 is a valid price, so a rule cannot catch it: you need a test that compares each value with the rest.',
      '<strong>IQR rule</strong>: sort the values. <strong>Q1</strong> sits a quarter of the way up, <strong>Q3</strong> three quarters. The IQR is Q3 − Q1, the width of the middle half (the box). Values more than 1.5 × IQR outside the box, past the <strong>fences</strong>, are outliers. Only 2150 is outside 15.86 to 26.88.',
      '<strong>z-score</strong>: how many standard deviations (std, the typical distance from the mean) a value is from the mean; |z| &gt; 3 is the usual cut. 2150 scores only 3.02, barely over, because the outlier itself inflates the mean and std it is measured with. On small data the IQR rule is safer: quartiles hardly move.',
    ],
    example: { steps: [
      'Q1 = 19.99, Q3 = 22.75 → IQR = 22.75 − 19.99 = 2.76.',
      'Lower fence = 19.99 − 1.5 × 2.76 = 15.86. Upper fence = 22.75 + 1.5 × 2.76 = 26.88.',
      '2150 &gt; 26.88 → outlier (id 8, index label 7). 18.75 to 24.50 → all inside.',
      'z(2150) = 3.02; the biggest |z| of the other 10 (<code>z.drop(7)</code>) is 0.31.',
    ] },
    note: { title: 'Remove or keep?', text: 'Remove (or set to NaN) only what you can explain as an error. Real extremes, like fraud or a rare illness, are often what a model most needs to learn. 2150 is about 100× every other price, so we call it a typo and set it to NaN.' },
    plain: [
      { term: 'outlier', means: 'A value far away from the rest of the column.', everyday: 'One 2-metre child in a class photo.', ai: 'One wrong value can pull a model’s fit or a mean far off.' },
      { term: 'Q1, Q3, IQR', means: 'Q1: 25% of values are below it. Q3: 75% are below it. IQR = Q3 − Q1, the width of the middle half.', everyday: 'Line up 100 people by height: Q1 is person 25, Q3 is person 75.', ai: 'A spread measure that one extreme value cannot stretch.' },
      { term: 'fence (1.5 × IQR)', means: 'The limits Q1 − 1.5 × IQR and Q3 + 1.5 × IQR; values past them are flagged.', everyday: 'The edges of a field: a ball beyond them is out.', ai: 'A quick, standard outlier flag for any number column.' },
      { term: 'z-score, |z|', means: 'z = (value − mean) / std: how many standard deviations from the mean. |z| is its size without the sign.', everyday: 'A test mark 2 std above the class average is unusually high.', ai: 'Used for anomaly alerts on large, bell-shaped data.' },
    ],
    lines: block(6),
    facts: [
      { label: 'Q1 · Q3', value: '19.99 · 22.75' },
      { label: 'Fences', value: '15.86 to 26.88', hot: true },
      { label: 'Outlier', value: 'id 8 · 2150.0' },
      { label: 'z(2150)', value: '3.02', hint: 'barely > 3' },
    ],
    view: () => col(
      priceLine(),
      row(
        codeBox(PY_OUTL, 'python', 'clean.py'),
        output(OUT_OUTL, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'drop' : i === 3 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Missing values',
    title: 'Missing values: drop, fill, and why the choice matters',
    kind: 'Step',
    body: [
      'Steps 6 and 7 left 5 holes: age 2, price 1, rating 2. For each column decide: <strong>drop</strong> the row, or <strong>fill</strong> the hole (filling is called <strong>imputation</strong>).',
      '<code>rating</code> is the <strong>label</strong>, the answer the model learns. Never invent a label: drop those rows. <code>age</code> and <code>price</code> are <strong>features</strong> (inputs), so a fill keeps the rest of the row. Numbers get the <strong>median</strong> or <strong>mean</strong>; categories get the <strong>mode</strong>, the most common value (here UK).',
      'The choice matters. With the bad 250 still in, the mean age is 55.2, older than almost everyone; the median stays 34.0. So fix impossible values first, then fill, and prefer the median. The <code>age_missing</code> column (True/False) lets the model know which ages were guessed.',
    ],
    example: { steps: [
      'ids 4 and 9 have no rating → dropped → 9 rows.',
      'Ages left, sorted: 28, 30, 33, <strong>34</strong>, 39, 41, 52 → median 34.0 → ids 3 and 5 get 34.0.',
      'Prices left: 18.75, 19.99, 19.99, <strong>21.00, 21.50</strong>, 22.50, 23.00, 24.50 → median (21.00 + 21.50) / 2 = 21.25 → id 8.',
      'Shape (9, 8): one new column, 0 NaN left.',
    ] },
    note: { title: 'Watch out', text: 'Once data is split into training and test parts (next lesson), compute fill values on the training part only and reuse them on the test part. Here there is one small file, so we fill from all of it.' },
    plain: [
      { term: 'imputation', means: 'Filling a missing value with a stand-in, such as the median of the column.', everyday: 'Guessing a missing exam mark from the class’s typical mark.', ai: 'Keeps examples that would otherwise be thrown away.' },
      { term: 'mean / median / mode', means: 'mean: sum ÷ count. median: the middle value once sorted. mode: the most common value.', everyday: 'Shoe sizes 38, 40, 40, 45: mean 40.75, median 40, mode 40.', ai: 'Median for skewed numbers, mode for categories.' },
      { term: 'label vs feature', means: 'The label is the answer the model learns to predict; features are the inputs it uses.', everyday: 'House size and street are features; the sale price is the label.', ai: 'Fill features if you must; never make up labels.' },
      { term: 'missing flag', means: 'A True/False column that records where a value was filled in.', everyday: 'A note in the margin: “this mark was estimated”.', ai: 'Missing data can carry meaning; the flag keeps that signal.' },
    ],
    lines: block(7),
    facts: [
      { label: 'Holes', value: '5', hint: 'age 2, price 1, rating 2' },
      { label: 'Dropped', value: 'ids 4, 9', hint: 'no label' },
      { label: 'Fill', value: 'age 34.0, price 21.25', hot: true },
      { label: 'Shape', value: '(9, 8)' },
    ],
    view: () => {
      const holes: (string | number)[][] = [
        [3, 'NaN', '19.99', '2.0'], [4, '45.0', '22.00', 'NaN'], [5, 'NaN', '21.50', '1.0'], [8, '30.0', 'NaN', '4.0'], [9, '27.0', '20.00', 'NaN'],
      ];
      const act = ['age → 34.0, flag', 'drop: no label', 'age → 34.0, flag', 'price → 21.25', 'drop: no label'];
      return row(
        col(
          table({ title: 'rows with a hole', sub: '5 of 11', cols: ['id', 'age', 'price', 'rating'], rows: holes,
            cellTone: (i, j) => (holes[i][j] === 'NaN' ? 'null' : ''), rowTone: (i) => (i === 1 || i === 4 ? 'drop' : ''),
            check: { head: 'action', cell: (i) => act[i], tone: (i) => (i === 1 || i === 4 ? 'drop' : 'keep') } }),
          output(OUT_MISS, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 5 ? 'keep' : i === 7 ? 'hot' : i < 3 ? 'null' : '') }),
        ),
        col(
          codeBox(PY_MISS, 'python', 'clean.py'),
          table({ title: 'fill value for age', cols: ['choice', 'value', ''], rows: [
            ['mean, 250 still in', '55.2', 'pulled up'], ['mean, after rules', '36.6', ''], ['median', '34.0', 'used ✓'], ['mode (for country)', 'UK', 'categories']],
            rowTone: (i) => (i === 0 ? 'a' : i === 2 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'Why missing?',
    title: 'Why is it missing? MCAR, MAR and MNAR',
    kind: 'Concept',
    body: [
      'Before you drop or fill, ask <strong>why</strong> the values are missing, because the answer decides whether the data you have left still looks like the truth. Statisticians name three cases.',
      '<strong>MCAR</strong>, missing completely at random: a form crashed now and then. The values left are a fair sample. <strong>MAR</strong>, missing at random given another column: young people skip the income question more, and you do have their age. <strong>MNAR</strong>, missing not at random: high earners hide their income, so the missingness depends on the missing value itself.',
      'The script made 1,000 people with a true mean income of 43,609 and hid values in each of the three ways. MCAR barely moved the mean (43,670). MAR pushed it up to 47,558 because the young, lower earners were missing. MNAR pulled it down to 35,729. One median for everyone kept the MAR error (47,728); a median per age band fixed most of it (43,873).',
    ],
    example: { title: 'Read the output', steps: [
      'True mean: <strong>43,609</strong>.',
      'MCAR, 323 missing → 43,670: off by 61, harmless.',
      'MAR, 181 missing → 47,558: too high. Filling with the median of the same age band → 43,873.',
      'MNAR, 297 missing → 35,729: too low, and no other column can fully fix it. Keep a missing flag and say so in your report.',
    ] },
    note: { title: 'In AI', text: 'A missing value is often a signal: a blank “company” field may mean a student, a skipped medical test may mean the doctor saw no need. Add a was-missing flag column so the model can use that, and fill inside groups when another column explains the gaps.' },
    plain: [
      { term: 'MCAR', means: 'Missing completely at random: the gaps have nothing to do with any value, seen or unseen.', everyday: 'A few survey pages lost in the post.', ai: 'Dropping or a simple fill is safe.' },
      { term: 'MAR', means: 'Missing at random: the gaps depend on another column you do have.', everyday: 'Younger people skip the income question more often.', ai: 'Fill using that column, for example a median per group.' },
      { term: 'MNAR', means: 'Missing not at random: the gaps depend on the missing value itself.', everyday: 'The richest people refuse to say what they earn.', ai: 'Any fill is biased; add a flag and collect better data if you can.' },
      { term: 'group-wise fill', means: 'Filling a hole with the median or mean of similar rows, not of the whole column.', everyday: 'Guessing a flat’s rent from flats in the same city, not the whole country.', ai: 'groupby(...).transform("median") does it in one line.' },
    ],
    lines: block(8),
    facts: [
      { label: 'True mean', value: '43,609' },
      { label: 'MCAR', value: '43,670', hint: 'harmless' },
      { label: 'MAR', value: '47,558', hint: 'too high', hot: true },
      { label: 'MNAR', value: '35,729', hint: 'too low' },
      { label: 'MAR, filled per band', value: '43,873' },
    ],
    view: () => row(
      codeBox(PY_WHY, 'python', 'why_missing.py'),
      col(
        output(OUT_WHY, { title: 'Output', tone: (i) => (i === 0 || i === 4 ? 'keep' : i === 1 ? '' : 'a') }),
        table({ title: 'three reasons a value is missing', cols: ['type', 'missing because', 'what to do'], wave: true, rows: [
          ['MCAR', 'pure chance', 'drop or simple fill'],
          ['MAR', 'another column you have', 'fill per group, add a flag'],
          ['MNAR', 'the value itself', 'flag it, collect more, report it'],
        ], rowTone: (i) => (i === 2 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Text for NLP',
    title: 'Cleaning text for an NLP dataset',
    kind: 'Step',
    body: [
      '<code>text</code> is the model’s input. Web text carries junk: HTML tags like <code>&lt;br&gt;</code>, links, extra spaces, SHOUTING. Each fix is a <strong>regular expression</strong> (regex), a small pattern that matches pieces of text.',
      '<code>&lt;[^&gt;]+&gt;</code> matches a tag: <code>&lt;</code>, then one or more characters that are not <code>&gt;</code>, then <code>&gt;</code>. <code>http\\S+</code> matches a link: “http” and every non-space character after it. <code>.str.split().str.join(" ")</code> splits on runs of spaces and joins with single spaces, which also trims the ends.',
      'Then two text checks. Drop texts too short to mean anything (under 3 characters). And find <strong>near-duplicates</strong>: texts that match once punctuation is removed. “love it. works great” and “love it. works great!!” give the same key, so the second is dropped.',
    ],
    example: { steps: [
      '"Broke in a week&lt;br&gt;" → tag removed → "broke in a week".',
      '"Bad! http://spam.io" → link removed → "bad!".',
      '"···" (id 7) → "" → length 0 &lt; 3 → dropped.',
      'id 6 → key "love it works great" = id 1’s key → dropped. 9 rows → 7.',
    ] },
    note: { title: 'In AI', text: 'How much to clean depends on the model. Classic word-count models like lowercase and no punctuation. Transformer tokenizers handle case, punctuation and emoji themselves, so there you mostly remove junk (HTML, links, boilerplate) and duplicates.' },
    plain: [
      { term: 'NLP', means: 'Natural language processing: computers working with human text.', everyday: 'Spam filters, autocorrect, translation apps.', ai: 'Sentiment models, chatbots and LLMs are all NLP.' },
      { term: 'regex', means: 'A pattern for matching text. [^>] = any character except >, + = one or more, \\S = any non-space character.', everyday: 'A search with wildcards, like “every word that starts with re”.', ai: 'Strips HTML, links, emails or phone numbers from training text.' },
      { term: 'normalisation', means: 'Making equal things look equal: same case, single spaces, no tags.', everyday: 'Writing every date as DD/MM/YYYY in a diary.', ai: 'Fewer surface differences, so the model sees the words that matter.' },
      { term: 'near-duplicate', means: 'Two texts that differ only in small ways, like case or punctuation.', everyday: 'The same message sent twice, once with an extra “!!”.', ai: 'Removed before training classifiers and LLMs, to avoid leakage and over-weighting.' },
    ],
    lines: block(9),
    facts: [
      { label: 'Rows in', value: '9' },
      { label: 'Empty text', value: 'id 7', hint: 'dropped' },
      { label: 'Near-duplicate', value: 'id 6', hint: 'of id 1', hot: true },
      { label: 'Rows out', value: '7' },
    ],
    view: () => {
      const ix = [0, 1, 2, 4, 5, 6, 7, 10, 11];
      const act: Record<number, string> = { 2: 'tag removed', 4: 'link removed', 5: 'near-dup of id 1 ✗', 6: 'empty → drop ✗' };
      return row(
        table({ title: 'text, before', sub: '9 rows', cols: ['id', 'text'], rows: ix.map((i) => [raw[i][0], raw[i][6]]), lead: (k) => String(ix[k]),
          rowTone: (k) => (ix[k] === 5 || ix[k] === 6 ? 'drop' : ''),
          cellTone: (k, j) => (j === 1 && act[ix[k]] && ix[k] < 5 ? 'a' : ''),
          check: { head: 'action', cell: (k) => act[ix[k]] ?? 'lower', tone: (k) => (ix[k] === 5 || ix[k] === 6 ? 'drop' : act[ix[k]] ? 'keep' : '') } }),
        col(
          codeBox(PY_TEXT, 'python', 'clean.py'),
          output(OUT_TEXT, { title: 'Output', tone: (i) => (i === 3 || i === 4 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'Pipeline + log',
    title: 'One reproducible cleaning function, with a log',
    kind: 'Step',
    body: [
      'Steps 3 to 8 and 10 each became a small function in <code>steps.py</code> that takes a DataFrame and returns a cleaned one. <code>run()</code> calls them in order and prints a <strong>log</strong> line after each: the rows and the NaN left.',
      '<strong>Reproducible</strong> means anyone gets the exact same clean file by running the code on the raw file. So never edit the raw file by hand and never fix cells in a spreadsheet: every decision lives in code. When new reviews arrive, one call cleans them the same way.',
      'Read the log like a bank statement. Rows drop only where expected; NaN go up in the rule and outlier steps (bad values became holes) and down to 0 when we fill. A sudden big drop in one line is the first sign that a step is broken.',
    ],
    example: { steps: [
      'start: 12 rows, 2 NaN (one age, one rating).',
      'drop_dups → 11 rows. apply_rules: NaN 2 → 4 (250 and 6). drop_outliers: 4 → 5 (2150).',
      'fill_missing: 2 rows with no label dropped → 9; holes filled → 0 NaN.',
      'clean_text: empty text and near-duplicate dropped → 7 rows.',
    ] },
    note: { title: 'In AI', text: 'Save the log next to the dataset. Months later, when a model behaves oddly, it tells you exactly what was removed and why. Pipelines like this grow into the ETL jobs of a later lesson.' },
    plain: [
      { term: 'pipeline', means: 'A fixed list of steps; each step’s output is the next step’s input.', everyday: 'A car wash: soap, rinse, dry, always in that order.', ai: 'Training data goes through the same steps every time.' },
      { term: 'reproducible', means: 'Running the same code on the same input always gives the same result.', everyday: 'A recipe precise enough that anyone bakes the same cake.', ai: 'Lets you rebuild a dataset and explain any model result.' },
      { term: 'cleaning log', means: 'A record of what each step changed: rows and missing values before and after.', everyday: 'A bank statement listing every payment.', ai: 'Shows at a glance when a step suddenly removes far too much.' },
      { term: 'df.copy()', means: 'Makes a separate copy, so a step cannot change the DataFrame it was given.', everyday: 'Writing on a photocopy, not the original letter.', ai: 'Keeps the raw data untouched so you can always re-run.' },
    ],
    lines: block(10),
    facts: [
      { label: 'Steps', value: '7' },
      { label: 'Rows', value: '12 → 7', hot: true },
      { label: 'NaN', value: '2 → 5 → 0' },
    ],
    view: () => row(
      codeBox(PY_RUN, 'python', 'clean.py'),
      col(
        codeBox(PY_STEPS, 'python', 'steps.py'),
        output(OUT_RUN, { title: 'Output · step, rows, NaN', tone: (i) => (i === 4 || i === 5 ? 'null' : i === 6 ? 'keep' : i === 7 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Before / after',
    title: 'Before and after: prove it, then save',
    kind: 'Result',
    body: [
      'Finish by measuring raw and clean data the same way: shape, NaN count, country spellings, price dtype. 12 rows became 7, 8 spellings became 2, and price is a real number.',
      'Then turn your rules into <code>assert</code> lines. <code>assert</code> stops the program with an error when its test is False: no duplicates, every rating 1 to 5, no empty text. If a future raw file breaks a rule, the pipeline fails loudly instead of quietly feeding bad data to a model.',
      'Save to a <strong>new</strong> file, <code>reviews_clean.csv</code>, and keep the raw one. Note that raw had only 2 NaN: most of the mess (250, 6, 2150, the blank text, the spellings) was invisible to <code>isna()</code>. That is why cleaning needs every step, not just <code>dropna</code>.',
    ],
    example: { steps: [
      'Rows: 12 → 7 (1 duplicate, 2 missing labels, 1 empty text, 1 near-duplicate).',
      'NaN: 2 → 0. Countries: 8 → 2. price: object → float64.',
      'New column age_missing: True for ids 3 and 5 (highlighted ages).',
      'All 3 asserts pass, so they print nothing.',
    ] },
    note: { title: 'In AI', text: 'Losing 5 of 12 rows is a lot. Report it, and compare the label counts before and after: if cleaning removes most of one class (say, the bad reviews), the model will be biased.' },
    plain: [
      { term: 'assert', means: 'A line that checks a test and stops the program with an AssertionError if it is False.', everyday: 'A smoke alarm: silent when all is well, loud the moment something is wrong.', ai: 'Data tests in a training pipeline stop bad data before training.' },
      { term: 'raw vs clean file', means: 'Keep the original file untouched; write the cleaned result to a new file.', everyday: 'Keep the receipt; write your totals on a separate sheet.', ai: 'You can always re-run the cleaning when you change a rule.' },
      { term: 'to_csv(index=False)', means: 'Saves the DataFrame to a CSV file, without the index numbers as an extra column.', everyday: 'Printing a table without the row numbers in the margin.', ai: 'The clean file is what the preprocessing step reads next.' },
    ],
    lines: block(11),
    facts: [
      { label: 'Shape', value: '(12, 7) → (7, 8)', hot: true },
      { label: 'NaN', value: '2 → 0' },
      { label: 'Countries', value: '8 → 2' },
      { label: 'price', value: 'object → float64' },
    ],
    view: () => row(
      col(
        codeBox(PY_CHECK, 'python', 'clean.py'),
        output(OUT_CHECK, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') }),
      ),
      table({ title: 'reviews_clean.csv', sub: '7 rows', cols: ['id', 'age', 'price', 'rating', 'text'], rows: CLEAN.map((r) => [r[0], r[2], r[3], r[4], r[5]]),
        cellTone: (i, j) => ((j === 1 && (CLEAN[i][0] === 3 || CLEAN[i][0] === 5)) || (j === 2 && CLEAN[i][0] === 8) ? 'a' : ''),
        caption: 'Amber: filled values (ages 3 and 5 also have age_missing = True). Not shown: date, country, age_missing.' }),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about cleaning data',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Interviewers often hand you a messy table and ask what you would check first. Questions 1, 5, 6 and 7 come up most, and 6 (why data is missing) separates beginners from intermediate candidates.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Do not say you would “just drop the NaNs”. Say how many rows that loses, whether the missingness is random, and what you would fill instead.' },
    view: () => row(col(...CL_QA.slice(0, 5)), col(...CL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise yourself before you look at the answers. They run on small tables built in the script, with pandas and NumPy; the output under the code is the script’s real output.',
      'Exercise 5 has a trap on purpose: look closely at the first date. With dayfirst=True, pandas read 2026-11-02 as 11 February. Mixed date formats need to be parsed one known format at a time.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take the reviews_raw.csv file from this lesson, hide 30% of the ages in each of the three ways from step 9, and compare which fill gets closest to the true mean age.' },
    lines: block(12),
    view: () => row(
      col(...CL_PRACTICE_CARDS),
      col(
        codeBox(CL_PY_PRACTICE, 'python', 'practice.py'),
        output(CL_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
