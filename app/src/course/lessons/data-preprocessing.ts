// 04 · Data Preprocessing: why a model needs numbers on one scale, split first
// (train / validation / test, stratify), data leakage, imputing, scaling,
// one-hot and ordinal encoding, dates, text as TF-IDF, ColumnTransformer,
// class imbalance.
//
// Drawn as flat 2D diagrams: the raw customer table, the split, each column
// before and after its transformer, and the finished 26-column matrix.
// Every output below was printed by Python 3.11 with pandas 2.0.3, NumPy 1.25.2
// and scikit-learn 1.3.0 (run, not typed), with random_state fixed everywhere.
// Added later for interview readiness: which models need scaling (wine data),
// 10 interview questions and 5 exercises, run with scikit-learn 1.10, pandas
// 3.1 and NumPy 2.5 on Python 3.13.

import { span } from '../lines';
import type { Lesson } from '../types';
import { callout, cells, code as codeBox, col, graph, output, plane, row, table, bar, type Tone } from '../views';

// ---------------------------------------------------------------- data
type Cust = [age: number, plan: string, country: string, signup: string, spend: number | null, msg: string, churned: number];
/** 12 customers of a small app; churned = 1 means they cancelled. */
const DATA: Cust[] = [
  [34, 'basic', 'PK', '2025-03-14', 12, 'app keeps crashing', 1],
  [27, 'pro', 'US', '2024-11-02', 30, 'love the new update', 0],
  [45, 'premium', 'UK', '2023-06-20', 55, 'great support thanks', 0],
  [52, 'basic', 'PK', '2025-09-01', null, 'too expensive for me', 1],
  [23, 'pro', 'UK', '2024-02-11', 28, 'works fine', 0],
  [38, 'premium', 'US', '2022-12-05', 60, 'very happy', 0],
  [31, 'basic', 'US', '2025-07-19', 10, 'crashing again cancel', 1],
  [29, 'pro', 'PK', '2024-05-30', null, 'good value', 0],
  [41, 'basic', 'UK', '2025-01-25', 15, 'slow and expensive', 0],
  [36, 'premium', 'PK', '2023-08-08', 250, 'happy with premium', 0],
  [25, 'pro', 'US', '2025-10-10', 25, 'app is slow', 0],
  [48, 'basic', 'UK', '2024-09-09', 14, 'fine for now', 0],
];
const COLS = ['age', 'plan', 'country', 'signup', 'spend', 'msg', 'churned'];
/** Row numbers train_test_split(test_size=4, stratify=y, random_state=0) put in each part, in its order. */
const TRAIN_IDX = [7, 4, 2, 0, 9, 10, 6, 11];
const TEST_IDX = [1, 5, 3, 8];
const churnTone = (c: number): Tone => (c ? 'a' : '');
/** Tone for each kind of column: number, category, date, text, label. */
const KIND_TONE: Tone[] = ['keep', 'b', 'b', 'hot', 'keep', 'a', ''];

/** A row of boxes joined by arrows: a pipeline. */
const chain = (items: { label: string; w: number; tone?: Tone; sub?: string }[], gap = 40) => {
  let x = 8;
  const nodes = items.map((it, k) => {
    const n = { id: `n${k}`, x: x + it.w / 2, y: 22, box: it.w, label: it.label, tone: it.tone, sub: it.sub };
    x += it.w + gap;
    return n;
  });
  return graph({
    nodes, w: x - gap + 8, h: items.some((it) => it.sub) ? 62 : 44,
    edges: nodes.slice(1).map((n, k) => ({ from: nodes[k].id, to: n.id, dir: true })),
  });
};

// ---------------------------------------------------------------- code panel
const code = `# 1. the raw table: 12 customers, 7 columns
import pandas as pd
df = pd.read_csv("customers.csv")
X = df.drop(columns="churned")
y = df["churned"]                  # 3 of 12 churned

# 2. split FIRST; stratify keeps 25% churn in each part
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=4, stratify=y, random_state=0)

# 3. the rule: fit on X_tr only; X_te only gets transform

# 4. fill gaps with the train median
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
imp = SimpleImputer(strategy="median")      # spend -> 25.0

# 5. one scale for every number column
from sklearn.preprocessing import StandardScaler
num = make_pipeline(imp, StandardScaler())

# 5b. who needs scaling? (178 wines, 13 columns)
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
Xw, yw = load_wine(return_X_y=True)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier())
cross_val_score(knn, Xw, yw, cv=5).mean()   # 0.95, raw 0.69

# 6. categories -> 0/1 columns
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(handle_unknown="ignore")

# 7. ordered categories -> 0, 1, 2
from sklearn.preprocessing import OrdinalEncoder
ordn = OrdinalEncoder(
    categories=[["basic", "pro", "premium"]])

# 8. dates -> days as a customer
from sklearn.preprocessing import FunctionTransformer
def tenure(d):
    start = pd.to_datetime(d["signup"])
    days = (pd.Timestamp("2026-01-01") - start).dt.days
    return days.to_numpy().reshape(-1, 1)
date = make_pipeline(
    FunctionTransformer(tenure, feature_names_out="one-to-one"),
    StandardScaler())

# 9. text -> TF-IDF weights
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer()

# 10. one ColumnTransformer for every column
from sklearn.compose import ColumnTransformer
prep = ColumnTransformer([
    ("num",  num,   ["age", "spend"]),
    ("date", date,  ["signup"]),
    ("plan", ordn,  ["plan"]),
    ("cty",  ohe,   ["country"]),
    ("msg",  tfidf, "msg"),
])
prep.fit_transform(X_tr).shape     # (8, 26)

# 11. imbalance: weight the rare class up
from sklearn.linear_model import LogisticRegression
model = make_pipeline(prep,
    LogisticRegression(class_weight="balanced"))
model.fit(X_tr, y_tr)
model.predict(X_te)                # [0 0 1 0]

# 12. practice: five small exercises
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# P1 keep the rare class in both parts
y = np.array([1] * 10 + [0] * 90)
X = np.arange(100).reshape(-1, 1)
_, _, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                    random_state=0)
print("P1", y_tr.sum(), y_te.sum())

# P2 fit the scaler on train only
tr, te = np.array([[10.0], [20.0], [30.0]]), np.array([[40.0], [50.0]])
sc = StandardScaler().fit(tr)
print("P2", sc.mean_[0], sc.transform(te).ravel().round(2).tolist())

# P3 a country never seen in training
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe.fit(pd.DataFrame({"country": ["PK", "UK", "US", "PK"]}))
print("P3", ohe.transform(pd.DataFrame({"country": ["UK", "FR"]})).tolist())

# P4 sizes in their real order
enc = OrdinalEncoder(categories=[["S", "M", "L", "XL"]])
print("P4", enc.fit_transform(pd.DataFrame({"size": ["L", "S", "XL", "M"]})).ravel().tolist())

# P5 months on a circle: December is next to January
m = np.array([12, 1, 6])
pts = np.c_[np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]
print("P5", round(np.linalg.norm(pts[0] - pts[1]), 2),
      round(np.linalg.norm(pts[0] - pts[2]), 2), abs(12 - 1))`;

const PY_WHO = `from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

X, y = load_wine(return_X_y=True)          # 178 wines, 13 columns
print("column ranges:", round(X.min(0).min(), 2), "to", round(X.max(0).max()))
for name, model in [("k-nearest neighbours", KNeighborsClassifier()),
                    ("decision tree", DecisionTreeClassifier(random_state=0))]:
    raw = cross_val_score(model, X, y, cv=5).mean()
    scaled = cross_val_score(make_pipeline(StandardScaler(), model),
                             X, y, cv=5).mean()
    print(f"{name:21} raw {raw:.2f}  scaled {scaled:.2f}")`;
const OUT_WHO = `column ranges: 0.13 to 1680
k-nearest neighbours  raw 0.69  scaled 0.95
decision tree         raw 0.89  scaled 0.89`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const PP_QA = [
  card('1. Why split before any preprocessing?', 'Anything learned from the data (a mean, a median, a vocabulary, the categories) must come from the training part only, or the test score includes information the model would never have in real use. Split first, then fit every transformer on train (steps 2 and 3).'),
  card('2. What is data leakage? Give two examples.', 'The model sees information at training time that it will not have at prediction time. Examples: scaling with the mean of all rows, a feature that is only filled in after the outcome (a “cancelled_reason” column for churn), or duplicates across train and test (step 3).'),
  card('3. When do you stratify a split?', 'When the classes are uneven, so both parts keep the same class mix: 10 positives in 100 gave 8 in train and 2 in test (practice 1). Without it a small test set can end up with no positives at all (step 2).'),
  card('4. Min-max, standard or robust scaling?', 'Standard (mean 0, std 1) is the usual default; min-max (0 to 1) when a model wants bounded inputs, such as pixel values; robust (median and IQR) when the column has extreme values that would squash everyone else (step 5).'),
  card('5. Which models need scaling?', 'Distance and gradient based ones: k-NN, k-means, SVM, PCA, regularised linear models, neural networks. Trees and boosted trees do not: k-NN went from 0.69 to 0.95 with scaling, the tree stayed at 0.89 (step 6).'),
  card('6. One-hot or ordinal encoding?', 'One-hot for categories with no order (country), so the model does not invent one; ordinal for ordered ones (basic < pro < premium), with the order written out, because the default alphabetical order is wrong (steps 7 and 8, practice 4).'),
  card('7. A category appears in production that training never saw. What happens?', 'A default OneHotEncoder raises an error and the request fails. handle_unknown="ignore" encodes it as all zeros instead (practice 3); min_frequency groups rare categories, and logging unseen values tells you when to retrain (step 7).'),
  card('8. How do you encode dates?', 'Turn them into numbers the model can use: age or tenure in days, and parts such as month and weekday. Encode cyclical parts with sin and cos so December sits next to January (step 9, practice 5).'),
  card('9. Why put preprocessing inside a Pipeline or ColumnTransformer?', 'One object fits every step on train and applies the same steps to new data, so nothing leaks in cross-validation, and you save and deploy one file. It also avoids training and serving code doing slightly different things (step 11).'),
  card('10. How do you handle class imbalance?', 'First choose the right metric (recall, precision, F1, PR-AUC, not accuracy). Then weight the rare class (class_weight="balanced"), resample the training part only, or move the decision threshold (step 12).'),
];

const PP_PRACTICE_CARDS = [
  card('1. Stratify', 'Split 100 rows with 10 positives into 80/20, stratified. How many positives land in each part?'),
  card('2. Train-only scaler', 'Fit a StandardScaler on 10, 20, 30, then transform 40 and 50. What mean did it learn, and what values come out?'),
  card('3. Unseen category', 'Fit a one-hot encoder with handle_unknown="ignore" on PK, UK, US. Transform UK and FR.'),
  card('4. Real order', 'Encode sizes L, S, XL, M with the order S < M < L < XL.'),
  card('5. Months on a circle', 'Encode months 12, 1 and 6 as sin and cos. How far is December from January, and from June? Compare with plain 12 − 1.'),
  card('6. Say it out loud', 'Explain why a test score went down after you moved the scaler inside the cross-validation pipeline, and why the lower score is the honest one.', 'keep'),
];

const PP_PY_PRACTICE = `import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# P1 keep the rare class in both parts
y = np.array([1] * 10 + [0] * 90)
X = np.arange(100).reshape(-1, 1)
_, _, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                    random_state=0)
print("P1", y_tr.sum(), y_te.sum())

# P2 fit the scaler on train only
tr, te = np.array([[10.0], [20.0], [30.0]]), np.array([[40.0], [50.0]])
sc = StandardScaler().fit(tr)
print("P2", sc.mean_[0], sc.transform(te).ravel().round(2).tolist())

# P3 a country never seen in training
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe.fit(pd.DataFrame({"country": ["PK", "UK", "US", "PK"]}))
print("P3", ohe.transform(pd.DataFrame({"country": ["UK", "FR"]})).tolist())

# P4 sizes in their real order
enc = OrdinalEncoder(categories=[["S", "M", "L", "XL"]])
print("P4", enc.fit_transform(pd.DataFrame({"size": ["L", "S", "XL", "M"]})).ravel().tolist())

# P5 months on a circle: December is next to January
m = np.array([12, 1, 6])
pts = np.c_[np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]
print("P5", round(np.linalg.norm(pts[0] - pts[1]), 2),
      round(np.linalg.norm(pts[0] - pts[2]), 2), abs(12 - 1))`;
const PP_OUT_PRACTICE = `P1 8 2
P2 20.0 [2.45, 3.67]
P3 [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
P4 [2.0, 0.0, 3.0, 1.0]
P5 0.52 2.0 11`;

// ---------------------------------------------------------------- snippets + real outputs
// Each snippet ran after the code panel up to its step (the data, the step-2
// split, and the objects built before it). Leakage and imbalance use their own
// made-up data, built in the snippet.
const PY_RAW = `from sklearn.linear_model import LogisticRegression
m = LogisticRegression()
for cols in [list(X), ["age", "spend"]]:
    try:
        m.fit(X[cols], y)
    except ValueError as e:
        print(str(e).splitlines()[0])`;
const OUT_RAW = `could not convert string to float: 'basic'
Input X contains NaN.`;

const PY_SPLIT = `from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=4, stratify=y, random_state=0)
print(list(X_tr.index))
print(list(X_te.index))
print(y_tr.mean(), y_te.mean())`;
const OUT_SPLIT = `[7, 4, 2, 0, 9, 10, 6, 11]
[1, 5, 3, 8]
0.25 0.25`;

const PY_LEAK = `rng = np.random.default_rng(0)
Xn = rng.normal(size=(100, 5000))  # pure noise
yn = rng.integers(0, 2, size=100)  # coin flips

# WRONG: pick 20 "best" columns using all rows
X20 = SelectKBest(k=20).fit_transform(Xn, yn)
print(cross_val_score(LogisticRegression(),
                      X20, yn, cv=5).mean())

# RIGHT: picking happens inside each train fold
pipe = make_pipeline(SelectKBest(k=20),
                     LogisticRegression())
print(cross_val_score(pipe, Xn, yn, cv=5).mean())`;
const OUT_LEAK = `0.85
0.48`;

const PY_IMPUTE = `from sklearn.impute import SimpleImputer
print(X_tr["spend"].tolist())
imp = SimpleImputer(strategy="median",
                    add_indicator=True)
imp.fit(X_tr[["spend"]])         # train only
print(imp.statistics_)
print(imp.transform(X_te[["spend"]]))
print(X_tr["spend"].mean().round(1))   # mean`;
const OUT_IMPUTE = `[nan, 28.0, 55.0, 12.0, 250.0, 25.0, 10.0, 14.0]
[25.]
[[30.  0.]
 [60.  0.]
 [25.  1.]
 [15.  0.]]
56.3`;

const PY_SCALE = `from sklearn.preprocessing import (
    MinMaxScaler, StandardScaler, RobustScaler)
s = SimpleImputer(strategy="median").fit_transform(
    X_tr[["spend"]])
print(s.ravel())
for sc in [MinMaxScaler(), StandardScaler(),
           RobustScaler()]:
    print(sc.fit_transform(s).ravel().round(2))`;
const OUT_SCALE = `[ 25.  28.  55.  12. 250.  25.  10.  14.]
[0.06 0.08 0.19 0.01 1.   0.06 0.   0.02]
[-0.36 -0.32  0.03 -0.53  2.6  -0.36 -0.56 -0.51]
[ 0.    0.14  1.41 -0.61 10.59  0.   -0.71 -0.52]`;

const PY_ONEHOT = `from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(handle_unknown="ignore",
                    sparse_output=False)
ohe.fit(X_tr[["country"]])
print(ohe.get_feature_names_out())
print(ohe.transform(X_tr[["country"]])[:3])
new = pd.DataFrame({"country": ["UK", "IN"]})
print(ohe.transform(new))`;
const OUT_ONEHOT = `['country_PK' 'country_UK' 'country_US']
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 1. 0.]]
[[0. 1. 0.]
 [0. 0. 0.]]`;

const PY_ORDINAL = `from sklearn.preprocessing import OrdinalEncoder
abc = OrdinalEncoder().fit(X_tr[["plan"]])
print(abc.categories_[0])          # A-Z order
ordn = OrdinalEncoder(
    categories=[["basic", "pro", "premium"]])
ordn.fit(X_tr[["plan"]])
print(X_tr["plan"].tolist()[:4])
print(ordn.transform(X_tr[["plan"]]).ravel())
print(abc.transform(X_tr[["plan"]]).ravel())`;
const OUT_ORDINAL = `['basic' 'premium' 'pro']
['pro', 'pro', 'premium', 'basic']
[1. 1. 2. 0. 2. 1. 0. 0.]
[2. 2. 1. 0. 1. 2. 0. 0.]`;

const PY_DATES = `d = pd.to_datetime(X_tr["signup"])
today = pd.Timestamp("2026-01-01")
out = pd.DataFrame({
    "signup": X_tr["signup"],
    "tenure_days": (today - d).dt.days,
    "month": d.dt.month,
    "weekday": d.dt.dayofweek,   # Mon = 0
})
print(out.to_string())`;
const OUT_DATES = `        signup  tenure_days  month  weekday
7   2024-05-30          581      5        3
4   2024-02-11          690      2        6
2   2023-06-20          926      6        1
0   2025-03-14          293      3        4
9   2023-08-08          877      8        1
10  2025-10-10           83     10        4
6   2025-07-19          166      7        5
11  2024-09-09          479      9        0`;

const PY_TEXT = `from sklearn.feature_extraction.text import (
    TfidfVectorizer)
tf = TfidfVectorizer()
M = tf.fit_transform(X_tr["msg"])    # 8 texts
print(M.shape)
vocab = tf.get_feature_names_out()
def show(row):
    return {vocab[i]: round(row[0, i], 2)
            for i in row.nonzero()[1]}
print(show(M[3]))                    # row 0
print(show(tf.transform(["app is too expensive"])))`;
const OUT_TEXT = `(8, 19)
{'crashing': 0.54, 'keeps': 0.64, 'app': 0.54}
{'is': 0.77, 'app': 0.64}`;

const PY_CT = `Z = prep.fit_transform(X_tr)       # train only
print(Z.shape)
print(list(prep.get_feature_names_out()[:4]))
print(Z[3].toarray()[0, :7].round(2))   # row 0
print(prep.transform(X_te).shape)  # test rows`;
const OUT_CT = `(8, 26)
['num__age', 'num__spend', 'date__signup', 'plan__plan']
[ 0.01 -0.53 -0.74  0.    1.    0.    0.  ]
(4, 26)`;

const PY_IMB = `Xb, yb = make_classification(n_samples=1000,
    weights=[0.95], flip_y=0, random_state=0)
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
    Xb, yb, test_size=0.25, stratify=yb, random_state=0)
print(yb.sum(), yb_te.sum())      # churners
for m in [DummyClassifier(), LogisticRegression(),
          LogisticRegression(class_weight="balanced")]:
    p = m.fit(Xb_tr, yb_tr).predict(Xb_te)
    print(accuracy_score(yb_te, p).round(3),
          recall_score(yb_te, p).round(2),
          confusion_matrix(yb_te, p)[1].tolist())
model.fit(X_tr, y_tr)              # our 12 customers
print(model.predict(X_te), y_te.tolist())`;
const OUT_IMB = `50 12
0.952 0.0 [12, 0]
0.984 0.67 [4, 8]
0.984 0.92 [1, 11]
[0 0 1 0] [0, 0, 1, 0]`;

// ---------------------------------------------------------------- derived rows for the tables
const TRAIN_SPEND = TRAIN_IDX.map((i) => DATA[i][4]);
const MINMAX = [0.06, 0.08, 0.19, 0.01, 1, 0.06, 0, 0.02];
const STD = [-0.36, -0.32, 0.03, -0.53, 2.6, -0.36, -0.56, -0.51];
const ROBUST = [0, 0.14, 1.41, -0.61, 10.59, 0, -0.71, -0.52];
const ORD_RIGHT = [1, 1, 2, 0, 2, 1, 0, 0];
const ORD_ABC = [2, 2, 1, 0, 1, 2, 0, 0];
const TENURE = [581, 690, 926, 293, 877, 83, 166, 479];
const VOCAB = ['again', 'app', 'cancel', 'crashing', 'fine', 'for', 'good', 'great', 'happy', 'is', 'keeps', 'now', 'premium', 'slow', 'support', 'thanks', 'value', 'with', 'works'];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '04-data-preprocessing',
  code,
  factsTitle: 'The data',
  factsFoot: 'Split first. Fit every step on the training rows only. Transform every row the same way.',
  steps: [
  {
    label: 'Raw table',
    title: 'A model can only read numbers',
    kind: 'Concept',
    body: [
      'Real data arrives as a mix: numbers (<code>age</code>, <code>spend</code>), <strong>categories</strong> (<code>plan</code>, <code>country</code>), <strong>dates</strong> (<code>signup</code>), free <strong>text</strong> (<code>msg</code>) and gaps (<code>NaN</code>, “not a number”, pandas’ mark for a missing value). Here: 12 customers of a small app; <code>churned</code> = 1 means they cancelled.',
      'A model is maths on a grid of numbers. Hand it the word “basic” and scikit-learn stops with an error; drop the words and the gap in <code>spend</code> stops it again. <strong>Preprocessing</strong> is every step that turns this raw table into a clean grid of numbers, on similar scales, that a model can learn from.',
      'This lesson builds one preprocessing program for this table, column kind by column kind. Removing duplicates and odd values is <em>Data Cleaning</em>; inventing new columns is <em>Feature Engineering</em>. Both have their own lessons.',
    ],
    example: { title: 'What each column needs', steps: [
      '<code>age</code>, <code>spend</code>: numbers, but spend runs 10 → 250 and age 23 → 52 → put them on one <strong>scale</strong>; fill spend’s 2 gaps.',
      '<code>plan</code>, <code>country</code>: words from a short list → turn into numbers (<strong>encode</strong>).',
      '<code>signup</code>: a date → a number such as “days as a customer”.',
      '<code>msg</code>: free text → word weights. <code>churned</code> is the <strong>label</strong> y; the other 6 columns are the features X.',
    ] },
    note: { title: 'In AI', text: 'An LLM does the same at a bigger size: its tokenizer turns text into numbers before the model sees anything. A churn, fraud or price model starts with exactly this kind of mixed table.' },
    plain: [
      { term: 'preprocessing', means: 'All the steps that turn raw columns into a grid of numbers a model can learn from.', everyday: 'Washing, peeling and chopping before you cook.', ai: 'Every model, from a spam filter to an LLM (tokenizing), has a preprocessing stage.' },
      { term: 'category (categorical column)', means: 'A column whose values come from a short list of names, not a measurement.', everyday: 'Shirt size S / M / L, or a country name.', ai: 'Plan type, device, language, product group.' },
      { term: 'NaN', means: '“Not a number”: how pandas and NumPy mark a missing value.', everyday: 'A blank box on a paper form.', ai: 'Most scikit-learn models refuse any NaN: they must be filled first.' },
      { term: 'churn', means: 'A customer leaving (cancelling). churned = 1 means they left.', everyday: 'A gym member who stops their membership.', ai: 'A classic prediction task: who is about to leave, so you can act first.' },
    ],
    lines: span(code, '# 1. the raw table', 'y = df["churned"]'),
    facts: [
      { label: 'Rows', value: '12 customers' },
      { label: 'Columns', value: '7', hint: '6 features + label' },
      { label: 'Churned', value: '3 of 12', hint: '25%', hot: true },
      { label: 'Missing', value: '2', hint: 'in spend' },
    ],
    view: () => col(
      table({ title: 'customers.csv', sub: 'first 6 of 12 rows · colour = kind of column', cols: COLS, types: ['number', 'category', 'category', 'date', 'number', 'text', 'label'],
        rows: DATA.slice(0, 6).map((r) => r.map((v) => v ?? 'NaN')), lead: (i) => String(i), colTone: (j) => KIND_TONE[j],
        cellTone: (i, j) => (DATA[i][j] === null ? 'null' : ''), wave: true }),
      row(
        codeBox(PY_RAW, 'python', 'raw.py'),
        output(OUT_RAW, { title: 'Output', tone: () => 'drop' }),
      ),
    ),
  },
  {
    label: 'Split',
    title: 'Split first: train, validation, test',
    kind: 'Step',
    body: [
      'Before you look at any statistic, set rows aside. The <strong>training set</strong> is what the model and every preprocessing step learn from. The <strong>test set</strong> is locked away and used once, at the end, to estimate how the model does on new customers.',
      'When you try many settings you also need a <strong>validation set</strong>: a third part used to pick between them, so the test stays untouched. A common split is 60 / 20 / 20. With very little data, <em>cross-validation</em> (the Scikit-learn lesson) plays the validation role instead.',
      '<code>stratify=y</code> keeps the share of each label the same in every part. Only 3 of 12 customers churned (25%); a random split could put all 3 in train and none in test. Stratified, both parts are exactly 25% churn.',
    ],
    example: { title: 'Count the churners', steps: [
      '<code>test_size=4</code> → 8 train rows, 4 test rows.',
      'Train: rows 7, 4, 2, 0, 9, 10, 6, 11 → churners 0 and 6 → 2 / 8 = <strong>0.25</strong>.',
      'Test: rows 1, 5, 3, 8 → churner 3 → 1 / 4 = <strong>0.25</strong>.',
      'Bigger check (1,000 rows, 50 churners, split 600 / 200 / 200): without stratify the churners fell 32 / 9 / 9; with it, 30 / 10 / 10.',
    ] },
    note: { title: 'In AI', text: 'Every model you ship needs a test set it never saw. For LLM apps the same idea is a held-out eval set: questions you never tuned the prompt on.' },
    plain: [
      { term: 'train / validation / test', means: 'Train: learn from it. Validation: choose settings with it. Test: grade once at the end.', everyday: 'Homework, mock exams, the real exam.', ai: 'The standard three parts for every model and for prompt tuning.' },
      { term: 'stratify', means: 'Split so each part keeps the same share of each label.', everyday: 'Dealing cards so every player gets the same mix of suits.', ai: 'Essential when one class is rare: fraud, churn, disease.' },
      { term: 'random_state=0', means: 'A fixed seed, so the “random” split is the same every run.', everyday: 'Shuffling a deck the exact same way each time.', ai: 'Makes results repeatable, so you can compare changes fairly.' },
    ],
    lines: span(code, '# 2. split FIRST', 'X, y, test_size=4'),
    facts: [
      { label: 'Train', value: '8 rows', hint: '2 churned' },
      { label: 'Test', value: '4 rows', hint: '1 churned', hot: true },
      { label: 'Churn share', value: '0.25 · 0.25' },
    ],
    view: () => row(
      table({ title: 'after the split', sub: 'train 8 · test 4', cols: ['age', 'plan', 'country', 'churned'],
        rows: [...TRAIN_IDX, ...TEST_IDX].map((i) => [DATA[i][0], DATA[i][1], DATA[i][2], DATA[i][6]]),
        lead: (k) => String([...TRAIN_IDX, ...TEST_IDX][k]),
        rowTone: (k) => (k >= 8 ? 'hot' : ''),
        cellTone: (k, j) => (j === 3 ? churnTone(DATA[[...TRAIN_IDX, ...TEST_IDX][k]][6]) : ''),
        cutAfter: 8, cutLabel: 'below: test set, locked away' }),
      col(
        codeBox(PY_SPLIT, 'python', 'split.py'),
        output(OUT_SPLIT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') }),
        callout('amber = churned · both parts keep <strong>25%</strong> churn'),
      ),
    ),
  },
  {
    label: 'Leakage',
    title: 'Data leakage: fit on train only',
    kind: 'Concept',
    body: [
      'Every preprocessing step <strong>learns</strong> something: a median, a min and max, a list of words. <strong>Data leakage</strong> is when that learning sees rows it should not: test rows, or facts from the future. The test score then looks better than real life.',
      'The rule: <code>fit</code> each step on the training rows only, then <code>transform</code> train and test with what it learned. A second kind of leak is a column that secretly contains the answer, such as a <code>cancel_date</code> column when predicting churn. Drop those.',
      'How big can it get? The snippet makes 5,000 columns of pure noise and coin-flip labels: nothing to learn, so honest accuracy is about 0.5. Picking the 20 “best” columns using all rows first gives <strong>0.85</strong>. Doing the picking inside each training fold gives the honest <strong>0.48</strong>.',
    ],
    example: { steps: [
      'Wrong: <code>SelectKBest</code> looks at all 100 rows and keeps the 20 columns that, by luck, match the labels best, including the rows later used for scoring.',
      '<code>cross_val_score</code> then tests on those same rows → 0.85: a fake result.',
      'Right: inside a Pipeline, each of the 5 folds picks its own 20 columns from its 80 training rows → 0.48.',
      'Same for a median: on all 12 rows spend’s mean is 49.9; on the 8 train rows it is 56.3. Only the train number may be used.',
    ] },
    note: { title: 'In AI', text: 'Leakage is a top reason a model scores well in a notebook and fails in production. Putting every step in a Pipeline makes it hard to leak by mistake.' },
    plain: [
      { term: 'data leakage', means: 'Information from test rows (or the future) gets into training, so scores look too good.', everyday: 'A student who saw the exam paper the night before.', ai: 'Classic leaks: scaling on all rows, a column filled after the event.' },
      { term: 'fit / transform', means: 'fit learns numbers from data; transform uses them to change data.', everyday: 'fit: measure the recipe once. transform: cook every meal with it.', ai: 'Fit on train; transform train, test and live data alike.' },
      { term: 'SelectKBest(k=20)', means: 'Keeps the k columns that score best against the label on a simple test.', everyday: 'Shortlisting the 20 applicants with the best CVs.', ai: 'A feature-selection step; it must sit inside the Pipeline.' },
      { term: 'fold', means: 'One of the k parts in cross-validation; each part is the test once.', everyday: 'Taking turns being the one who is quizzed.', ai: 'cv=5: train on 4 parts, score on the 5th, 5 times.' },
    ],
    lines: span(code, '# 3. the rule'),
    facts: [
      { label: 'Data', value: 'pure noise' },
      { label: 'Leaky score', value: '0.85', hint: 'fake', hot: true },
      { label: 'Honest score', value: '0.48', hint: '≈ coin flip' },
    ],
    view: () => col(
      row(
        col(
          chain([{ label: 'all 100 rows', w: 120 }, { label: 'SelectKBest.fit', w: 140, tone: 'drop' }, { label: 'split + score', w: 120 }, { label: '0.85', w: 60, tone: 'drop' }], 30),
          chain([{ label: 'split', w: 120 }, { label: 'fit on train fold', w: 140, tone: 'keep' }, { label: 'score test fold', w: 120 }, { label: '0.48', w: 60, tone: 'keep' }], 30),
        ),
      ),
      row(
        codeBox(PY_LEAK, 'python', 'leak.py'),
        col(
          output(OUT_LEAK, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') }),
          callout('top: the test rows helped pick columns<br>bottom: they never did', 'drop'),
        ),
      ),
    ),
  },
  {
    label: 'Impute',
    title: 'Fill the gaps with a value learned from train',
    kind: 'Step',
    body: [
      '<strong>Imputing</strong> means filling a missing value with a stand-in. <code>SimpleImputer</code> learns one number per column during <code>fit</code> (the mean, the median, or the most common value) and writes it into every gap during <code>transform</code>.',
      'The <strong>median</strong> (middle value once sorted) is safer than the mean when a column has a huge value: one customer spends 250, which drags the train mean up to 56.3, while the median stays at 25.',
      '<code>add_indicator=True</code> also adds a 0 / 1 column saying “this was missing”. A gap can carry meaning (a customer who never set a budget), and the model can then use it. Why data goes missing and how to find it is in Data Cleaning; here the point is <em>where</em> the fill value comes from.',
    ],
    example: { steps: [
      'Train spend (row 7 is missing): 28, 55, 12, 250, 25, 10, 14.',
      'Sorted: 10, 12, 14, <strong>25</strong>, 28, 55, 250 → middle of 7 values → median = 25.',
      'Test row 3 has a gap → filled with the <em>train</em> median 25, and its indicator is 1.',
      'Mean instead: (28 + 55 + 12 + 250 + 25 + 10 + 14) / 7 = 56.3, far above most customers.',
    ] },
    note: { title: 'In AI', text: 'Live data has gaps too. Because the imputer lives in the saved pipeline, a new customer with no spend is filled with the same 25 the model was trained with.' },
    plain: [
      { term: 'impute', means: 'Fill a missing value with an estimate.', everyday: 'Guessing a missing exam mark from the class’s typical mark.', ai: 'SimpleImputer, or a model that predicts the missing value.' },
      { term: 'median', means: 'The middle value after sorting; half are below, half above.', everyday: 'The middle house price on a street, not pulled up by one mansion.', ai: 'A robust fill value and a robust centre for scaling.' },
      { term: 'statistics_', means: 'What the imputer learned in fit: one fill value per column. The trailing _ marks “learned from data”.', everyday: 'The note you wrote down after measuring once.', ai: 'Every fitted sklearn object stores its learned numbers in attributes ending in _.' },
      { term: 'missing indicator', means: 'An extra 0 / 1 column: 1 where the value was missing.', everyday: 'A tick box “left blank” next to a form field.', ai: 'Lets the model learn whether “missing” itself predicts the label.' },
    ],
    lines: span(code, '# 4. fill gaps', 'imp = SimpleImputer'),
    facts: [
      { label: 'Median (train)', value: '25', hot: true },
      { label: 'Mean (train)', value: '56.3', hint: 'pulled by 250' },
      { label: 'Gaps', value: 'row 7 (train) · row 3 (test)' },
    ],
    view: () => row(
      col(
        table({ title: 'train spend', sub: 'fit: learn the median', cols: ['spend', '→ filled'],
          rows: TRAIN_IDX.map((i) => [DATA[i][4] ?? 'NaN', DATA[i][4] ?? 25]), lead: (k) => String(TRAIN_IDX[k]),
          cellTone: (k, j) => (DATA[TRAIN_IDX[k]][4] === null ? (j === 1 ? 'hot' : 'null') : DATA[TRAIN_IDX[k]][4] === 250 && j === 0 ? 'a' : '') }),
        table({ title: 'test spend', sub: 'transform only', cols: ['spend', '→ filled', 'was missing'],
          rows: TEST_IDX.map((i) => [DATA[i][4] ?? 'NaN', DATA[i][4] ?? 25, DATA[i][4] === null ? 1 : 0]), lead: (k) => String(TEST_IDX[k]),
          cellTone: (k, j) => (DATA[TEST_IDX[k]][4] === null ? (j >= 1 ? 'hot' : 'null') : '') }),
      ),
      col(
        codeBox(PY_IMPUTE, 'python', 'impute.py'),
        output(OUT_IMPUTE, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 4 ? 'keep' : i === 6 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Scaling',
    title: 'Scaling: min-max, standard, robust',
    kind: 'Step',
    body: [
      'Age spans about 25 years; spend spans 240 dollars. Models that measure distance (k-nearest neighbours) or learn by small steps (linear models, neural networks) let the bigger-number column dominate. <strong>Scaling</strong> puts every number column on a similar range.',
      '<strong>Min-max</strong>: <code>(x − min) / (max − min)</code>, so values land between 0 and 1. <strong>Standardization</strong> (<code>StandardScaler</code>): <code>(x − mean) / std</code>, so the column has mean 0 and standard deviation 1. <strong>Robust</strong>: <code>(x − median) / IQR</code>, which ignores extreme values when choosing the scale.',
      'One big value shows the difference: with 250 in the column, min-max squeezes the other seven customers into 0 – 0.19. Standard is the usual default; robust is for columns with extreme values. Tree models (decision trees, random forests) do not need scaling at all.',
    ],
    example: { title: 'Row 4 (spend 28), train numbers', steps: [
      'Min-max: min 10, max 250 → (28 − 10) / 240 = <strong>0.08</strong>.',
      'Standard: mean 52.4, std 76.0 → (28 − 52.4) / 76.0 = <strong>−0.32</strong>.',
      'Robust: median 25, IQR 34.75 − 13.5 = 21.25 → (28 − 25) / 21.25 = <strong>0.14</strong>.',
      'Row 9 (250): 1.0 · 2.6 · 10.59. Robust leaves the extreme value extreme, and the rest well spread.',
    ] },
    note: { title: 'In AI', text: 'Neural networks train badly on unscaled inputs; image pixels are divided by 255 (a min-max scale) before training. Inside an LLM, “layer norm” standardizes numbers at every layer for the same reason.' },
    plain: [
      { term: 'min-max scaling', means: '(x − min) / (max − min): squeezes a column into 0 to 1.', everyday: 'Turning marks out of 37 into a percentage.', ai: 'Pixels 0–255 → 0–1 before an image model.' },
      { term: 'standardization (z-score)', means: '(x − mean) / std: how many typical spreads above or below average.', everyday: '“Two standard deviations taller than average.”', ai: 'StandardScaler; the default for linear models and neural nets.' },
      { term: 'std (standard deviation)', means: 'How far values typically sit from the mean.', everyday: 'Class height: average 160 cm, most within ±8 cm.', ai: 'The divisor in StandardScaler (scale_).' },
      { term: 'IQR (interquartile range)', means: 'The spread of the middle half: 75th percentile minus 25th percentile.', everyday: 'The price range of the middle half of houses on a street.', ai: 'RobustScaler divides by it, so one huge value does not set the scale.' },
    ],
    lines: span(code, '# 5. one scale', 'num = make_pipeline'),
    facts: [
      { label: 'Spend range', value: '10 → 250' },
      { label: 'Min-max, row 4', value: '0.08' },
      { label: 'Standard, row 4', value: '−0.32', hot: true },
      { label: 'Robust, row 4', value: '0.14' },
    ],
    view: () => row(
      table({ title: 'train spend, three ways', sub: 'filled first (row 7 → 25)', cols: ['spend', 'min-max', 'standard', 'robust'],
        rows: TRAIN_IDX.map((_, k) => [TRAIN_SPEND[k] ?? 25, MINMAX[k].toFixed(2), STD[k].toFixed(2), ROBUST[k].toFixed(2)]),
        lead: (k) => String(TRAIN_IDX[k]), colTone: (j) => (j === 1 ? 'b' : j === 2 ? 'keep' : j === 3 ? 'a' : ''),
        rowTone: (k) => (TRAIN_IDX[k] === 4 ? 'hot' : ''),
        cellTone: (k, j) => (TRAIN_IDX[k] === 9 && j === 0 ? 'null' : ''),
        caption: 'Row 9 (250) is the extreme value. Min-max squeezes everyone else into 0 – 0.19.' }),
      col(
        codeBox(PY_SCALE, 'python', 'scale.py'),
        output(OUT_SCALE, { title: 'Output', tone: (i) => (i === 1 ? 'b' : i === 2 ? 'keep' : i === 3 ? 'a' : '') }),
        callout('min-max <code>[0, 1]</code> · standard: mean 0, std 1 · robust: median 0'),
      ),
    ),
  },
  {
    label: 'Who needs it?',
    title: 'Which models need scaling, and which do not',
    kind: 'Concept',
    body: [
      'A real test makes the rule from step 5 concrete. The wine dataset (it ships with scikit-learn) has 178 wines and 13 measurements, from about 0.13 (a small acid amount) up to 1,680 (proline). The script scored two models with 5-fold cross-validation, once on the raw numbers and once with a StandardScaler in front.',
      '<strong>k-nearest neighbours</strong> jumped from 0.69 to 0.95. It compares wines by distance, so unscaled, the one column in the thousands decides almost everything. The <strong>decision tree</strong> scored 0.89 both ways: a tree only asks “is this column above some value?”, one column at a time, and scaling a column does not change which rows are above or below a split.',
      'Rule of thumb: scale for anything built on distances or on gradient steps (k-NN, k-means, SVM, PCA, linear and logistic regression with regularisation, neural networks). Trees, random forests and gradient-boosted trees do not need it, though it does no harm.',
    ],
    example: { title: 'Read the output', steps: [
      'Column ranges: from 0.13 to 1,680, four orders of magnitude.',
      'k-NN: raw <strong>0.69</strong> → scaled <strong>0.95</strong>.',
      'Decision tree: 0.89 → 0.89, no change.',
      'The scaler sits inside the pipeline, so each fold fits it on its own training part (no leakage, step 3).',
    ] },
    note: { title: 'In AI', text: 'Neural networks are trained by gradient descent, so their inputs are almost always standardised, and inside the network, layers such as batch norm and layer norm keep rescaling the numbers for the same reason.' },
    plain: [
      { term: 'distance-based model', means: 'A model that decides by how far apart two rows are, like k-nearest neighbours or k-means.', everyday: 'Judging who lives nearest by adding metres and kilometres as if they were the same unit.', ai: 'Needs every column on a similar scale.' },
      { term: 'split-based model', means: 'A tree that asks yes/no questions about one column at a time.', everyday: 'Sorting coins by “heavier than 5 g?”: the unit you weigh in does not change the answer.', ai: 'Trees and boosted trees work on raw numbers.' },
      { term: 'cross_val_score', means: 'Scores a model on k different train/test splits and returns each score.', everyday: 'Five practice exams instead of one.', ai: 'A fairer comparison of two set-ups than one split.' },
    ],
    lines: span(code, '# 5b. who needs scaling', 'cross_val_score(knn'),
    facts: [
      { label: 'Wines · columns', value: '178 · 13' },
      { label: 'k-NN raw → scaled', value: '0.69 → 0.95', hot: true },
      { label: 'Tree raw → scaled', value: '0.89 → 0.89' },
    ],
    view: () => row(
      codeBox(PY_WHO, 'python', 'who_needs_scaling.py'),
      col(
        output(OUT_WHO, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'b' : '') }),
        table({ title: 'does it need scaling?', cols: ['model', 'scale?', 'why'], wave: true, rows: [
          ['k-NN, k-means, SVM, PCA', 'yes', 'distances'],
          ['linear / logistic + penalty', 'yes', 'penalty and gradient steps'],
          ['neural networks', 'yes', 'gradient steps'],
          ['trees, forests, boosting', 'no', 'one column per split'],
        ], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'One-hot',
    title: 'One-hot: one 0/1 column per category',
    kind: 'Step',
    body: [
      'Country has no order: PK is not “less than” UK. If you wrote PK = 0, UK = 1, US = 2, a linear model would think US is “twice” UK. <strong>One-hot encoding</strong> gives each category its own column and puts a 1 in the matching one, 0 in the rest.',
      '<code>OneHotEncoder</code> learns the list of categories during <code>fit</code> (sorted A–Z) and makes one column per item: <code>country_PK</code>, <code>country_UK</code>, <code>country_US</code>. Each row has exactly one 1.',
      'Live data brings surprises: a customer from India (“IN”) never appeared in training. <code>handle_unknown="ignore"</code> makes that row all zeros instead of crashing. pandas’ <code>pd.get_dummies</code> does the same job but does not remember the training list, so it can give test data different columns.',
    ],
    example: { steps: [
      'fit on train countries: PK, UK, UK, PK, PK, US, US, UK → 3 categories.',
      'Row 7 (PK) → [1, 0, 0]. Row 4 (UK) → [0, 1, 0].',
      'New “UK” → [0, 1, 0]. New “IN” → [0, 0, 0]: unknown, ignored.',
      '3 categories → 3 columns. A column with 1,000 categories would give 1,000 columns: then other methods are better (Feature Engineering).',
    ] },
    note: { title: 'In AI', text: 'One-hot is how a language model sees its target: the next word is a one-hot vector over the whole vocabulary, and training pushes the predicted probabilities toward it.' },
    plain: [
      { term: 'one-hot encoding', means: 'One 0/1 column per category; the matching column gets 1.', everyday: 'A form with tick boxes PK / UK / US: you tick exactly one.', ai: 'For countries, colours, device types; also the target in classification.' },
      { term: 'handle_unknown="ignore"', means: 'A category not seen in fit becomes all zeros instead of an error.', everyday: 'A form with no box for your country: you tick none.', ai: 'Stops a live app crashing on a new value.' },
      { term: 'sparse_output=False', means: 'Return a normal (dense) array, not a sparse matrix, so it prints in full.', everyday: 'Writing out every seat, empty or not.', ai: 'Leave sparse on for big data: it saves memory.' },
    ],
    lines: span(code, '# 6. categories', 'ohe = OneHotEncoder'),
    facts: [
      { label: 'Categories', value: 'PK · UK · US' },
      { label: 'New columns', value: '3', hot: true },
      { label: 'Unknown “IN”', value: '[0, 0, 0]' },
    ],
    view: () => row(
      table({ title: 'country → one-hot', sub: 'train 8 rows + 2 new', cols: ['country', 'country_PK', 'country_UK', 'country_US'],
        rows: [...TRAIN_IDX.map((i) => DATA[i][2]), 'UK', 'IN'].map((c) => [c, +(c === 'PK'), +(c === 'UK'), +(c === 'US')]),
        lead: (k) => (k < 8 ? String(TRAIN_IDX[k]) : 'new'),
        cellTone: (k, j) => {
          const c = [...TRAIN_IDX.map((i) => DATA[i][2]), 'UK', 'IN'][k];
          if (j === 0) return k === 9 ? 'null' : '';
          return ['PK', 'UK', 'US'][j - 1] === c ? 'keep' : '';
        },
        cutAfter: 8, cutLabel: 'new data: transform only' }),
      col(
        codeBox(PY_ONEHOT, 'python', 'onehot.py'),
        output(OUT_ONEHOT, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 5 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Ordinal',
    title: 'Ordinal: categories that have an order',
    kind: 'Step',
    body: [
      'Plan does have an order: basic &lt; pro &lt; premium. Then one column of <code>0, 1, 2</code> is fine, and smaller: <strong>ordinal encoding</strong>. Use it for sizes (S, M, L), ratings (bad, ok, good) or levels.',
      'The trap: by default <code>OrdinalEncoder</code> (and <code>LabelEncoder</code>) number the categories <em>A–Z</em>, giving basic = 0, premium = 1, pro = 2. That tells the model pro is above premium. Always pass the order yourself with <code>categories=[[…]]</code>.',
      '<code>LabelEncoder</code> is meant for the label column y (e.g. “spam” / “ham” → 1 / 0), not for features. For features with no order, use one-hot.',
    ],
    example: { steps: [
      'Given order [basic, pro, premium] → basic = 0, pro = 1, premium = 2.',
      'Train plans: pro, pro, premium, basic … → 1, 1, 2, 0 …',
      'A–Z default: basic, premium, pro → pro = 2, premium = 1: the order is wrong.',
      'Rule: order exists → ordinal (you give the order). No order → one-hot.',
    ] },
    note: { title: 'In AI', text: 'A tokenizer is an ordinal encoder over sub-words: “the” might be id 1820. The ids carry no meaning on their own, which is why LLMs map each id to an embedding vector instead of using the number directly.' },
    plain: [
      { term: 'ordinal encoding', means: 'Map each category to a whole number that follows its real order.', everyday: 'Bronze = 0, silver = 1, gold = 2.', ai: 'Sizes, ratings, education levels.' },
      { term: 'categories=[["basic", "pro", "premium"]]', means: 'A list with one inner list per column, giving that column’s order.', everyday: 'Telling the clerk the rank order instead of letting them sort by name.', ai: 'Without it the order is alphabetical, which is usually wrong.' },
      { term: 'LabelEncoder', means: 'Turns label names into 0, 1, 2 … in A–Z order; meant for y only.', everyday: 'Numbering answer keys, not questions.', ai: 'Classifiers in scikit-learn accept text labels directly anyway.' },
    ],
    lines: span(code, '# 7. ordered', 'categories=[["basic"'),
    facts: [
      { label: 'Order', value: 'basic < pro < premium' },
      { label: 'Right codes', value: '0 · 1 · 2', hot: true },
      { label: 'A–Z codes', value: 'pro = 2, premium = 1', hint: 'wrong' },
    ],
    view: () => row(
      col(
        cells({ title: 'your order', items: ['basic', 'pro', 'premium'], tone: () => 'keep' }),
        cells({ title: 'A–Z default', items: ['basic', 'premium', 'pro'], tone: (i) => (i ? 'a' : '') }),
        table({ title: 'plan → code', sub: 'train 8 rows', cols: ['plan', 'ordered', 'A–Z'],
          rows: TRAIN_IDX.map((i, k) => [DATA[i][1], ORD_RIGHT[k], ORD_ABC[k]]), lead: (k) => String(TRAIN_IDX[k]),
          cellTone: (k, j) => (j === 1 ? 'keep' : j === 2 && ORD_RIGHT[k] !== ORD_ABC[k] ? 'null' : '') }),
      ),
      col(
        codeBox(PY_ORDINAL, 'python', 'ordinal.py'),
        output(OUT_ORDINAL, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Dates',
    title: 'Dates into numbers',
    kind: 'Step',
    body: [
      'A date such as <code>2025-03-14</code> is text to a model. <code>pd.to_datetime</code> turns it into a real date; then you pull out numbers. The most useful one is usually a <strong>duration</strong>: here, <strong>tenure</strong> = days from signup to a fixed reference date (1 Jan 2026).',
      'You can also take parts: <code>.dt.month</code> (1–12) and <code>.dt.dayofweek</code> (Monday = 0 … Sunday = 6), useful when behaviour depends on the season or the weekday. Never use the raw date as one big number: the model would only learn “later is bigger”.',
      'Use a <em>fixed</em> reference date, not “today”: otherwise the same row gives a different number every time you run it, and training and live data stop matching.',
    ],
    example: { steps: [
      'Row 0 signed up 2025-03-14 → 1 Jan 2026 minus that = <strong>293</strong> days.',
      'Month 3 (March); weekday 4 = Friday.',
      'Row 2 (2023-06-20) → 926 days: a long-time customer.',
      'The two train churners (rows 0 and 6) have 293 and 166 days: new customers leave more. Tenure is a strong number to give the model.',
    ] },
    note: { title: 'In AI', text: 'Time matters for splitting too: with dated data, train on the past and test on the future. A random split lets the model “see” the future, a quiet kind of leakage.' },
    plain: [
      { term: 'pd.to_datetime', means: 'Turns date text into pandas date values you can subtract and take parts of.', everyday: 'Reading “14/03/2025” as a real day on a calendar.', ai: 'The first step for any timestamp column.' },
      { term: 'tenure', means: 'How long someone has been a customer, here in days.', everyday: 'Years you have been a member of a club.', ai: 'One of the strongest signals in churn models.' },
      { term: '.dt accessor', means: 'pandas’ way to reach date parts: .dt.days, .dt.month, .dt.dayofweek.', everyday: 'Pointing at the day, month or year on a date.', ai: 'Builds calendar features for demand and traffic forecasts.' },
    ],
    lines: span(code, '# 8. dates', 'StandardScaler())'),
    facts: [
      { label: 'Reference date', value: '2026-01-01' },
      { label: 'Row 0 tenure', value: '293 days', hot: true },
      { label: 'Churners', value: '293, 166 days', hint: 'short tenure' },
    ],
    view: () => col(
      plane({ x: [0, 10], y: [0, 1], unit: 76, unitY: 54, step: 1, stepY: 1, padL: 20, title: 'tenure in hundreds of days (train) · amber = churned',
        points: TRAIN_IDX.map((i, k) => ({ at: [TENURE[k] / 100, 0.5] as [number, number], tone: churnTone(DATA[i][6]) || 'b', label: `row ${i}`, side: ([...TENURE].sort((a, b) => a - b).indexOf(TENURE[k]) % 2 ? 'below' : 'above') as 'below' | 'above' })) }),
      row(
        codeBox(PY_DATES, 'python', 'dates.py'),
        output(OUT_DATES, { title: 'Output', tone: (i) => (i === 4 || i === 7 ? 'a' : i === 0 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Text',
    title: 'Text into numbers: TF-IDF',
    kind: 'Step',
    body: [
      'Text is split into <strong>tokens</strong> (here: words, lower-cased, 1-letter words dropped). The vectorizer learns a <strong>vocabulary</strong> from the training texts; each text becomes one row with one column per word. Counting words is the bag of words from the Scikit-learn lesson.',
      '<strong>TF-IDF</strong> weights each count: a word gets more weight when it is rare across texts. <code>idf = ln((1 + n) / (1 + df)) + 1</code>, where n is the number of texts and df the number of texts containing the word. Then each row is scaled to length 1.',
      'The vocabulary comes from <em>train only</em>. “too” and “expensive” appear only in test rows, so they are unknown and silently dropped: “app is too expensive” keeps just <em>app</em> and <em>is</em>. A model can only use words it saw in training.',
    ],
    example: { title: 'Row 0: “app keeps crashing”', steps: [
      'n = 8 train texts. “app” is in 2 → idf = ln(9 / 3) + 1 = <strong>2.10</strong>. “crashing”: 2 texts → 2.10. “keeps”: 1 text → ln(9 / 2) + 1 = <strong>2.50</strong>.',
      'Length = √(2.10² + 2.10² + 2.50²) = 3.88.',
      'Divide: app 2.10 / 3.88 = <strong>0.54</strong>, crashing 0.54, keeps 0.64. The rarer word weighs most.',
      'All other 16 columns of the row are 0.',
    ] },
    note: { title: 'In AI', text: 'LLMs split text into sub-word tokens (so new words like “unsubscribing” still get pieces) and use embeddings instead of TF-IDF. TF-IDF and its cousin BM25 still power keyword search in many RAG systems.' },
    plain: [
      { term: 'token / tokenizing', means: 'A token is one piece of text (a word or part of one); tokenizing is splitting text into them.', everyday: 'Cutting a sentence into word cards.', ai: 'Step one of every language model; LLMs count cost in tokens.' },
      { term: 'TF-IDF', means: 'Term frequency × inverse document frequency: a word’s count, weighted up if rare.', everyday: '“the” tells you nothing; “crashing” tells you a lot.', ai: 'Text features for classifiers; keyword ranking in search.' },
      { term: 'idf = ln((1 + n) / (1 + df)) + 1', means: 'ln is the natural log; n = number of texts; df = texts that contain the word. Rare word → small df → big idf.', everyday: 'A word in every letter scores 1; a word in one letter scores more.', ai: 'scikit-learn’s default formula (smooth_idf=True).' },
    ],
    lines: span(code, '# 9. text', 'tfidf = TfidfVectorizer'),
    facts: [
      { label: 'Train texts', value: '8' },
      { label: 'Vocabulary', value: '19 words', hot: true },
      { label: 'Unknown', value: '“too”, “expensive”', hint: 'dropped' },
    ],
    view: () => col(
      cells({ title: 'tf.get_feature_names_out()', sub: '19 words, learned from the 8 train texts', items: VOCAB, small: true,
        tone: (i) => (['app', 'crashing', 'keeps'].includes(VOCAB[i]) ? 'hot' : VOCAB[i] === 'is' ? 'b' : '') }),
      row(
        codeBox(PY_TEXT, 'python', 'tfidf.py'),
        col(
          output(OUT_TEXT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'b' : '') }),
          table({ title: 'row 0 weights', cols: ['word', 'df', 'idf'],
            rows: [['app', 2, '2.10'], ['crashing', 2, '2.10'], ['keeps', 1, '2.50']],
            check: { head: 'weight', cell: (i) => bar([0.54, 0.54, 0.64][i], ['0.54', '0.54', '0.64'][i], i === 2 ? 'hot' : '') } }),
        ),
      ),
    ),
  },
  {
    label: 'All columns',
    title: 'ColumnTransformer: every column, one object',
    kind: 'Step',
    body: [
      'Each kind of column needs its own steps. <code>ColumnTransformer</code> takes a list of <code>(name, transformer, columns)</code> and runs each transformer on its own columns, then glues the results side by side into one matrix.',
      'Steps can be chained inside it: numbers get impute → scale; the date gets tenure → scale. <code>FunctionTransformer</code> wraps your own function (here <code>tenure</code>) so it can sit in a pipeline. Note the text column is given as <code>"msg"</code>, not <code>["msg"]</code>: TfidfVectorizer wants one column of strings.',
      'The result: 2 + 1 + 1 + 3 + 19 = <strong>26</strong> number columns. <code>fit_transform(X_tr)</code> learns everything from the 8 train rows; <code>transform(X_te)</code> gives the 4 test rows the same 26 columns. <code>get_feature_names_out()</code> tells you which column is which.',
    ],
    example: { title: 'Row 0, first 7 of 26 columns', steps: [
      'num__age 0.01 (34 is near the train average), num__spend −0.53 (12 is low).',
      'date__signup −0.74 (293 days: shorter tenure than average).',
      'plan__plan 0 (basic), then country_PK 1, UK 0, US 0.',
      'Columns 8–26: the TF-IDF weights of its message.',
    ] },
    note: { title: 'In AI', text: 'This is what production ML code looks like: one preprocessing object, saved with the model, so the API that serves predictions transforms each request exactly like the training data.' },
    plain: [
      { term: 'ColumnTransformer', means: 'Runs a different transformer on each group of columns and joins the outputs.', everyday: 'A kitchen with stations: veg, meat, sauce, all onto one plate.', ai: 'The standard way to preprocess a mixed table in scikit-learn.' },
      { term: 'FunctionTransformer', means: 'Turns your own Python function into a pipeline step.', everyday: 'A custom tool clipped into a standard toolbox.', ai: 'For small custom steps such as dates → tenure.' },
      { term: 'num__age', means: 'Output column name: transformer name, two underscores, input column.', everyday: 'An address: street__house.', ai: 'Lets you match model weights back to columns.' },
    ],
    lines: span(code, '# 10. one ColumnTransformer', 'prep.fit_transform'),
    facts: [
      { label: 'Transformers', value: '5' },
      { label: 'Output columns', value: '26', hint: '2+1+1+3+19', hot: true },
      { label: 'Train / test', value: '(8, 26) · (4, 26)' },
    ],
    view: () => {
      const groups: [string, string, string, Tone][] = [
        ['age, spend', 'impute → scale', '2', 'keep'],
        ['signup', 'tenure → scale', '1', 'hot'],
        ['plan', 'OrdinalEncoder', '1', 'b'],
        ['country', 'OneHotEncoder', '3', 'b'],
        ['msg', 'TfidfVectorizer', '19', 'a'],
      ];
      const nodes = groups.flatMap(([c, tr, n, tone], k) => [
        { id: `c${k}`, x: 70, y: 20 + k * 34, box: 120, label: c, tone },
        { id: `t${k}`, x: 270, y: 20 + k * 34, box: 160, label: tr, tone },
        { id: `w${k}`, x: 440, y: 20 + k * 34, box: 90, label: `${n} col${n === '1' ? '' : 's'}`, tone },
      ]);
      nodes.push({ id: 'Z', x: 600, y: 88, box: 130, label: 'Z: 8 × 26', tone: '' });
      const edges = groups.flatMap((_, k) => [
        { from: `c${k}`, to: `t${k}`, dir: true },
        { from: `t${k}`, to: `w${k}`, dir: true },
        { from: `w${k}`, to: 'Z', dir: true },
      ]);
      return col(
        graph({ nodes, edges, w: 672, h: 176 }),
        row(
          codeBox(PY_CT, 'python', 'prep.py'),
          output(OUT_CT, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'hot' : '') }),
        ),
      );
    },
  },
  {
    label: 'Imbalance',
    title: 'Class imbalance: when one label is rare',
    kind: 'Result',
    body: [
      'In real churn, fraud or disease data the interesting class is rare. With 5% churners, a “model” that always says <em>stay</em> is 95% accurate and catches nobody. So for rare classes look at <strong>recall</strong>: of the real churners, how many did the model catch?',
      'The simplest fix is <code>class_weight="balanced"</code>: mistakes on the rare class cost more during training, in proportion to how rare it is. Other fixes: collect more rare examples, or resample (copy rare rows, or drop some common ones) on the <em>training</em> set only. Always split with <code>stratify</code> so every part has some rare rows.',
      'On 1,000 made-up customers (50 churners), the plain model and the weighted one both score 0.984 accuracy, but recall goes from 8 of 12 to <strong>11 of 12</strong>, for 3 false alarms. Our 12-customer pipeline uses the same setting and gets all 4 test rows right; on 4 rows that proves only that the code runs, not that the model is good.',
    ],
    example: { title: '250 test customers, 12 churners', steps: [
      'Always “stay” (<code>DummyClassifier</code>): accuracy 0.952, recall 0 / 12 = <strong>0.0</strong>.',
      'Plain LogisticRegression: 0.984, recall 8 / 12 = <strong>0.67</strong>.',
      'With class_weight="balanced": 0.984, recall 11 / 12 = <strong>0.92</strong>.',
      'Weights used: stay 750 / (2 × 712) = 0.53, churn 750 / (2 × 38) = 9.87: a missed churner costs about 19× more.',
    ] },
    note: { title: 'In AI', text: 'Spam, fraud, defect detection, rare diseases and content moderation are all imbalanced. Report recall and precision per class, never accuracy alone. SMOTE (a library that makes synthetic rare rows) is common but is not installed here.' },
    plain: [
      { term: 'class imbalance', means: 'One label is much rarer than the other(s).', everyday: '5 broken eggs in a crate of 100.', ai: 'Fraud is often under 1% of transactions.' },
      { term: 'recall', means: 'Of all real positives, the share the model found: caught / (caught + missed).', everyday: 'Of 12 broken eggs, how many the checker spotted.', ai: 'The number to watch when missing a positive is costly.' },
      { term: 'class_weight="balanced"', means: 'Each class gets weight n_rows / (n_classes × rows_in_class), so rare mistakes cost more.', everyday: 'A teacher marking the rare hard question worth more points.', ai: 'One-line fix in most scikit-learn classifiers.' },
      { term: 'DummyClassifier', means: 'A fake model that always predicts the most common label; a baseline to beat.', everyday: 'Guessing “no rain” every day in the desert.', ai: 'If your model cannot beat it, it learned nothing useful.' },
    ],
    lines: span(code, '# 11. imbalance', 'model.predict(X_te)'),
    facts: [
      { label: 'Churners', value: '5%', hint: '50 of 1,000' },
      { label: 'Always “stay”', value: 'acc 0.952 · recall 0' },
      { label: 'Balanced', value: 'recall 0.92', hint: '11 of 12', hot: true },
    ],
    view: () => row(
      codeBox(PY_IMB, 'python', 'imbalance.py'),
      col(
        output(OUT_IMB, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : i === 4 ? 'hot' : '') }),
        table({ title: 'test set: 250 rows, 12 churners', cols: ['model', 'accuracy'],
          rows: [['always stay', '0.952'], ['plain', '0.984'], ['balanced', '0.984']],
          check: { head: 'churners caught', cell: (i) => bar([0, 8 / 12, 11 / 12][i], ['0 / 12', '8 / 12', '11 / 12'][i], (['drop', '', 'keep'] as Tone[])[i]) },
          rowTone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about preprocessing',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Leakage (1 and 2) is the most common follow-up question in machine learning interviews, often asked as “your validation score is great but production is bad: why?”. Questions 5 and 7 test whether you have shipped a model, not just trained one.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'If asked to preprocess on a whiteboard, write the split first. Writing fit_transform on the whole table before the split is the mistake interviewers look for.' },
    view: () => row(col(...PP_QA.slice(0, 5)), col(...PP_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise yourself before you look at the answers. All five run on tiny arrays built in the script, with NumPy, pandas and scikit-learn; the output under the code is its real output.',
      'Exercise 2 is the one to understand: the scaler learned mean 20 from training data, so the test values come out at 2.45 and 3.67, far from 0. That is correct; a test set should not be re-centred on itself.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a pipeline for the wine data with a ColumnTransformer that scales only the five widest columns, and check whether k-NN still reaches about 0.95.' },
    lines: span(code, '# 12. practice', 'print("P5"'),
    view: () => row(
      col(...PP_PRACTICE_CARDS),
      col(
        codeBox(PP_PY_PRACTICE, 'python', 'practice.py'),
        output(PP_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
