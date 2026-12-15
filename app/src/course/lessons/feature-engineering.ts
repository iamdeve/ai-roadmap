// 04 · Feature Engineering: why a better feature beats a fancier model,
// domain features (distances, differences, ratios), dates as points on a
// circle, bins / interactions / polynomial features, log of a long tail,
// aggregates per group, text counts and key words, target encoding and its
// leak, feature selection, and measuring each feature with cross-validation.
//
// Drawn as flat 2D diagrams: the real charts, tables and terminal output.
// Every output below was printed by Python 3.11 with pandas 2.0.3, NumPy 1.25.2
// and scikit-learn 1.3.0 (run, not typed). houses.csv is made-up data: 500
// house sales built by a fixed-seed NumPy script, so every number repeats.
// Added later for interview readiness: time-series lags and the look-ahead
// leak (step 7, its own made-up daily sales), 10 interview questions and 5
// exercises, run with pandas 3.1, NumPy 2.5 and scikit-learn 1.10 on Python 3.13.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, bar, callout, code as codeBox, col, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
/** First 100 houses: [x_km, dist_km, price per m² in $1,000]. Only for the step-1 charts. */
const PTS: [number, number, number][] = [
  [2.5, 2.97, 3.64], [7.9, 10.29, 2.01], [5.5, 8.59, 1.81], [-5.5, 5.52, 3.52], [-4.0, 6.72, 2.61], [7.5, 7.54, 2.33], [-9.9, 10.21, 1.6], [6.4, 6.46, 3.23],
  [5.9, 8.41, 2.1], [-0.6, 3.75, 3.47], [-3.9, 5.66, 3.22], [-4.4, 6.97, 2.79], [-4.9, 10.16, 1.96], [-1.1, 4.83, 3.2], [0.1, 6.3, 3.78], [1.1, 1.56, 3.4],
  [9.9, 13.25, 1.29], [5.9, 6.96, 2.42], [2.4, 5.64, 3.0], [9.8, 10.22, 1.91], [-5.7, 6.22, 3.59], [-6.8, 7.32, 2.72], [2.3, 5.32, 2.54], [-9.1, 9.11, 2.78],
  [-9.3, 9.31, 2.58], [0.3, 2.62, 3.54], [-0.7, 5.94, 3.45], [8.3, 12.39, 1.14], [2.6, 4.94, 4.25], [0.3, 3.91, 4.6], [-0.1, 4.9, 3.11], [-5.0, 10.03, 1.61],
  [-9.8, 9.91, 2.12], [-6.2, 8.22, 2.37], [3.8, 5.66, 3.57], [-6.0, 8.56, 1.85], [-2.6, 7.75, 2.64], [-9.9, 10.53, 1.64], [6.6, 8.53, 2.97], [-6.9, 6.9, 2.49],
  [-4.6, 9.66, 2.31], [7.6, 8.21, 2.69], [0.2, 2.41, 3.67], [6.9, 8.76, 1.76], [2.8, 5.73, 3.57], [4.8, 5.71, 3.38], [-8.2, 9.55, 2.25], [0.8, 1.44, 5.59],
  [0.2, 0.28, 5.29], [7.4, 10.32, 1.66], [-2.8, 3.05, 3.75], [2.0, 3.44, 4.12], [-8.8, 11.43, 1.36], [-2.2, 7.53, 2.24], [-3.5, 7.38, 2.33], [-7.0, 8.22, 2.0],
  [6.3, 11.15, 1.74], [-2.4, 9.8, 1.99], [9.6, 11.48, 1.42], [1.8, 6.94, 3.46], [2.1, 2.16, 4.27], [2.8, 10.1, 1.5], [3.5, 3.59, 2.79], [-7.0, 9.69, 2.01],
  [-1.2, 4.75, 2.79], [-5.2, 7.79, 2.26], [-2.0, 6.61, 2.76], [-8.1, 8.42, 2.17], [9.4, 9.59, 1.55], [-5.7, 5.92, 2.57], [3.4, 7.16, 2.64], [-4.0, 7.89, 2.57],
  [7.5, 11.34, 1.35], [3.2, 8.52, 2.73], [-7.4, 8.14, 2.39], [6.9, 11.34, 1.43], [8.9, 9.49, 2.25], [8.1, 8.34, 2.84], [1.4, 5.58, 2.92], [-7.1, 9.1, 2.3],
  [-6.2, 11.01, 1.53], [8.6, 11.54, 1.5], [1.0, 7.76, 2.57], [-6.4, 7.39, 2.64], [7.7, 12.15, 1.54], [2.8, 7.17, 2.49], [1.4, 8.42, 1.94], [-2.5, 10.11, 1.43],
  [-1.8, 2.84, 3.61], [-5.2, 6.16, 3.1], [-9.2, 9.88, 1.76], [7.5, 7.63, 2.4], [-0.6, 9.02, 1.94], [1.0, 2.42, 3.92], [-3.6, 4.88, 3.91], [5.0, 5.01, 3.91],
  [-9.5, 13.51, 1.02], [-2.6, 5.2, 3.67], [-9.4, 10.18, 1.72], [-7.5, 7.67, 2.53],
];

/** np.histogram(..., bins=8) of the 500 prices and of their logs (real output). */
const HIST_PRICE: [string, number][] = [
  ['45k–159k', 149], ['159k–273k', 200], ['273k–387k', 91], ['387k–502k', 36],
  ['502k–616k', 14], ['616k–730k', 6], ['730k–844k', 2], ['844k–958k', 2],
];
const HIST_LOG: [string, number][] = [
  ['10.71–11.10', 7], ['11.10–11.48', 36], ['11.48–11.86', 69], ['11.86–12.24', 146],
  ['12.24–12.63', 124], ['12.63–13.01', 76], ['13.01–13.39', 35], ['13.39–13.77', 7],
];

const ORDERS: [string, number, number][] = [
  ['ana', 3, 20], ['ben', 5, 120], ['ana', 9, 35], ['cara', 10, 15],
  ['ben', 20, 80], ['ana', 21, 25], ['cara', 28, 310], ['ana', 30, 40],
];
const custTone = (c: string): Tone => (c === 'ana' ? 'a' : c === 'ben' ? 'b' : '');

/** Step 11: MAE change in $ when each feature is dropped (real output). */
const DROP: [string, number][] = [
  ['size_m2', 27725], ['size_x_dist', 8911], ['age', 8850], ['month_cos', 1154], ['renovated', 920],
  ['garden', 460], ['month_sin', 308], ['dist_km', -3], ['m2_per_room', -16], ['n_words', -63],
];

// ---------------------------------------------------------------- code panel
const code = `# 1. 500 house sales; the model must guess price
import numpy as np, pandas as pd
df = pd.read_csv("houses.csv")
y = df["price"]

# one score for any list of columns:
# 5-fold CV, mean absolute error in $
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
cv = KFold(5, shuffle=True, random_state=0)
def mae(cols, model=LinearRegression()):
    s = cross_val_score(model, df[cols], y, cv=cv,
                        scoring="neg_mean_absolute_error")
    return round(-s.mean())

df["dist_km"] = np.hypot(df["x_km"], df["y_km"])
mae(["x_km", "y_km", "size_m2"])    # 63093
mae(["size_m2", "dist_km"])         # 33861

# 2. domain features: differences and ratios
sold = pd.to_datetime(df["sold"])
df["age"] = sold.dt.year - df["built"]
df["m2_per_room"] = df["size_m2"] / df["rooms"]

# 3. dates: month as a point on a circle
month = sold.dt.month
df["month_sin"] = np.sin(2 * np.pi * month / 12)
df["month_cos"] = np.cos(2 * np.pi * month / 12)

# 4. bins and interactions
df["age_bin"] = pd.cut(df["age"], [-1, 20, 50, 80],
                       labels=["new", "mid", "old"])
df["size_x_dist"] = df["size_m2"] * df["dist_km"]

# 5. log: squash a long right tail
df["log_size"] = np.log(df["size_m2"])
from sklearn.compose import TransformedTargetRegressor
log_lr = TransformedTargetRegressor(
    LinearRegression(), func=np.log, inverse_func=np.exp)

# 6. aggregates: many rows -> one row per customer
orders = pd.read_csv("orders.csv")
per_cust = orders.groupby("customer").agg(
    n_orders=("amount", "size"),
    avg_spend=("amount", "mean"),
    last_day=("day", "max"))
per_cust["days_since"] = 31 - per_cust["last_day"]

# 6b. time series: a separate table of 200 daily sales (lags.py)
s = daily["sales"]
daily["lag_1"] = s.shift(1)          # yesterday
daily["lag_7"] = s.shift(7)          # same day last week
daily["mean_7"] = s.shift(1).rolling(7).mean()

# 7. text: counts and key words
d = df["desc"]
df["n_words"] = d.str.split().str.len()
df["garden"] = d.str.contains("garden").astype(int)
df["renovated"] = d.str.contains("renovated").astype(int)

# 8. target encoding: fit inside each fold
from sklearn.preprocessing import TargetEncoder
from sklearn.pipeline import make_pipeline
te_lr = make_pipeline(
    TargetEncoder(target_type="continuous", random_state=0),
    LinearRegression())

# 9. feature selection: three quick rankings
F = ["size_m2", "dist_km", "age", "m2_per_room", "month_sin",
     "month_cos", "size_x_dist", "n_words", "garden", "renovated"]
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
corr = df[F].corrwith(y)
mi = mutual_info_regression(df[F], y, random_state=0)
rf = RandomForestRegressor(random_state=0).fit(df[F], y)

# 10. what does each feature add? drop it, re-score
full = mae(F)
for c in F:
    print(c, mae([f for f in F if f != c]) - full)

# 11. practice: five small exercises
import numpy as np, pandas as pd

# P1 a ratio feature
h = pd.DataFrame({"size_m2": [80, 120, 60], "rooms": [2, 4, 3]})
print("P1", (h["size_m2"] / h["rooms"]).tolist())

# P2 per-customer aggregates
o = pd.DataFrame({"cust": ["ana", "ben", "ana", "ana", "ben"],
                  "spend": [20, 50, 30, 10, 70]})
agg = o.groupby("cust")["spend"].agg(n_orders="size", avg_spend="mean")
print("P2", agg.to_dict("index"))

# P3 hour of day on a circle
hours = np.array([23, 0, 12])
sin, cos = np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24)
print("P3", round(np.hypot(sin[0] - sin[1], cos[0] - cos[1]), 2),
      round(np.hypot(sin[0] - sin[2], cos[0] - cos[2]), 2))

# P4 lag and a past-only rolling mean
s = pd.Series([10, 12, 11, 15, 14])
print("P4", s.shift(1).tolist(), s.shift(1).rolling(2).mean().tolist())

# P5 log tames a long tail
price = pd.Series(np.random.default_rng(0).lognormal(12, 0.8, 1000))
print("P5", round(price.skew(), 2), round(np.log1p(price).skew(), 2))`;

const PY_LAGS = `import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(0)
days = pd.date_range("2026-01-01", periods=200)
sales = (np.linspace(100, 160, 200) + 15 * (days.day_of_week >= 5)
         + rng.normal(0, 8, 200)).round()
df = pd.DataFrame({"sales": sales}, index=days)
df["lag_1"] = df["sales"].shift(1)              # yesterday
df["lag_7"] = df["sales"].shift(7)              # same day last week
df["mean_7"] = df["sales"].shift(1).rolling(7).mean()   # last 7 days
df["mean_7_leaky"] = df["sales"].rolling(7).mean()      # includes today!
df["weekend"] = (df.index.day_of_week >= 5).astype(int)
df = df.dropna()
print(df[["sales", "lag_1", "lag_7", "mean_7"]].head(3).round(1))

train, test = df.iloc[:150], df.iloc[150:]      # split by time
sets = {"weekend only": ["weekend"],
        "+ lags": ["weekend", "lag_1", "lag_7", "mean_7"],
        "+ leaky mean": ["weekend", "lag_1", "lag_7", "mean_7_leaky"]}
for name, cols in sets.items():
    m = LinearRegression().fit(train[cols], train["sales"])
    err = mean_absolute_error(test["sales"], m.predict(test[cols]))
    print(f"{name:13} MAE {err:5.1f}")`;
const OUT_LAGS = `            sales  lag_1  lag_7  mean_7
2026-01-08  110.0  112.0  101.0   107.3
2026-01-09   97.0  110.0   99.0   108.6
2026-01-10  108.0   97.0  121.0   108.3
weekend only  MAE  28.1
+ lags        MAE   6.8
+ leaky mean  MAE   5.7`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const FE_QA = [
  card('1. What is feature engineering, and why does it matter?', 'Turning raw columns into inputs that make the pattern easy to learn: ratios, dates as numbers, counts per customer. A good feature often helps more than a fancier model, especially for linear models and small data (step 1).'),
  card('2. Give examples of domain features.', 'Differences and ratios that people in the field use: price per square metre, size per room, age of a house from the sale date and build year, distance to the city centre (step 2, practice 1).'),
  card('3. How do you encode time of day or month?', 'As sin and cos of the angle on a circle, so 23:00 sits next to 00:00 and December next to January. Plain numbers put them far apart: in practice 3, 23:00 to 00:00 is 0.26 apart and 23:00 to 12:00 is 1.98 (step 3).'),
  card('4. When do you log-transform a feature?', 'When it has a long right tail, such as prices or incomes: the log makes it roughly symmetric (skew 2.79 to −0.07 in practice 5), so a few huge values do not dominate a linear model. Trees do not need it (step 5).'),
  card('5. How do you turn many rows per customer into features?', 'groupby(...).agg(...) to one row per customer: counts, sums, means, days since the last event. Compute them only from data before the prediction date (step 6, practice 2).'),
  card('6. What are lag features, and what is the usual leak?', 'Past values of the series, such as yesterday and last week. The leak is a window that includes the current row: rolling(7) without shift(1) improved MAE from 6.8 to 5.7 by peeking at the answer (step 7, practice 4).'),
  card('7. What is target encoding, and its risk?', 'Replacing a category with the average target for that category. Computed on the same rows you train on, it leaks the label and overfits rare categories; compute it out-of-fold and smooth it toward the global mean (step 9).'),
  card('8. How do you choose which features to keep?', 'Rank with correlation, mutual information and model importance, but confirm by dropping a feature and re-scoring with cross-validation. Rankings can disagree, and a feature can look useless alone yet help with others (steps 10 and 11).'),
  card('9. Does feature engineering matter for deep learning?', 'Less for raw images, audio and text, where networks learn their own features from lots of data. For tabular data it still matters a lot, and gradient-boosted trees with good features often beat neural networks there.'),
  card('10. How do you keep features the same in training and in production?', 'Compute them with the same code path, such as one pipeline or a feature store, with point-in-time joins for training data. Different code for training and serving causes train/serve skew (steps 7 and 11).'),
];

const FE_PRACTICE_CARDS = [
  card('1. Ratio', 'Add size per room for three houses: 80 m² with 2 rooms, 120 with 4, 60 with 3.'),
  card('2. Aggregates', 'Group five orders by customer and compute the number of orders and the average spend for each.'),
  card('3. Hours on a circle', 'Encode hours 23, 0 and 12 with sin and cos. How far is 23:00 from midnight, and from noon?'),
  card('4. Lag and rolling', 'For the series 10, 12, 11, 15, 14 make lag_1 and a 2-day rolling mean of the past only.'),
  card('5. Log', 'Draw 1,000 prices from a log-normal distribution (seed 0). Compare the skew before and after np.log1p.'),
  card('6. Say it out loud', 'Explain why a forecasting model with a rolling mean that includes today scored better in testing, and why it will do worse in production.', 'keep'),
];

const FE_PY_PRACTICE = `import numpy as np, pandas as pd

# P1 a ratio feature
h = pd.DataFrame({"size_m2": [80, 120, 60], "rooms": [2, 4, 3]})
print("P1", (h["size_m2"] / h["rooms"]).tolist())

# P2 per-customer aggregates
o = pd.DataFrame({"cust": ["ana", "ben", "ana", "ana", "ben"],
                  "spend": [20, 50, 30, 10, 70]})
agg = o.groupby("cust")["spend"].agg(n_orders="size", avg_spend="mean")
print("P2", agg.to_dict("index"))

# P3 hour of day on a circle
hours = np.array([23, 0, 12])
sin, cos = np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24)
print("P3", round(np.hypot(sin[0] - sin[1], cos[0] - cos[1]), 2),
      round(np.hypot(sin[0] - sin[2], cos[0] - cos[2]), 2))

# P4 lag and a past-only rolling mean
s = pd.Series([10, 12, 11, 15, 14])
print("P4", s.shift(1).tolist(), s.shift(1).rolling(2).mean().tolist())

# P5 log tames a long tail
price = pd.Series(np.random.default_rng(0).lognormal(12, 0.8, 1000))
print("P5", round(price.skew(), 2), round(np.log1p(price).skew(), 2))`;
const FE_OUT_PRACTICE = `P1 [40.0, 30.0, 20.0]
P2 {'ana': {'n_orders': 3, 'avg_spend': 20.0}, 'ben': {'n_orders': 2, 'avg_spend': 60.0}}
P3 0.26 1.98
P4 [nan, 10.0, 12.0, 11.0, 15.0] [nan, nan, 11.0, 11.5, 13.0]
P5 2.79 -0.07`;

// ---------------------------------------------------------------- snippets + real outputs
// Each snippet ran after the whole code panel (same df, same mae), printed as shown.
const PY_FIRST = `print(df[["x_km", "y_km", "size_m2", "price"]].head(3))
df["dist_km"] = np.hypot(df["x_km"], df["y_km"])
print(df["dist_km"].head(3).round(2).tolist())

raw = ["x_km", "y_km", "size_m2"]
print(mae(raw))                       # simple model
print(mae(raw, RandomForestRegressor(random_state=0)))
print(mae(["size_m2", "dist_km"]))    # simple + 1 feature`;
const OUT_FIRST = `   x_km  y_km  size_m2   price
0   2.5  -1.6       45  164000
1   7.9   6.6       84  169000
2   5.5   6.6      104  188000
[2.97, 10.29, 8.59]
63093
37846
33861`;

const PY_DOMAIN = `sold = pd.to_datetime(df["sold"])
df["age"] = sold.dt.year - df["built"]
df["m2_per_room"] = df["size_m2"] / df["rooms"]
cols = ["size_m2", "rooms", "built", "sold"]
print(df[cols + ["age", "m2_per_room"]].head(4).round(1))

b = ["size_m2", "dist_km"]
print(mae(b))
print(mae(b + ["age"]))
print(mae(b + ["m2_per_room"]))`;
const OUT_DOMAIN = `   size_m2  rooms  built        sold  age  m2_per_room
0       45      2   1981  2025-11-13   44         22.5
1       84      3   1990  2025-05-29   35         28.0
2      104      3   1958  2025-11-15   67         34.7
3      128      4   2010  2025-12-25   15         32.0
33861
29113
33954`;

const PY_CYCLE = `t = pd.DataFrame({"month": range(1, 13)})
t["sin"] = np.sin(2 * np.pi * t["month"] / 12)
t["cos"] = np.cos(2 * np.pi * t["month"] / 12)
print(t.iloc[[0, 2, 5, 11]].round(2))
jan, dec = t.iloc[0], t.iloc[11]
print(12 - 1, np.hypot(dec.sin - jan.sin,
                       dec.cos - jan.cos).round(2))

df["month"] = sold.dt.month
b = ["size_m2", "dist_km", "age"]
print(mae(b))
print(mae(b + ["month"]))
print(mae(b + ["month_sin", "month_cos"]))`;
const OUT_CYCLE = `    month  sin   cos
0       1  0.5  0.87
2       3  1.0  0.00
5       6  0.0 -1.00
11     12 -0.0  1.00
11 0.52
29113
28544
27371`;

const PY_BINS = `print(df[["age", "age_bin"]].head(3))
print(df["age_bin"].value_counts(sort=False).tolist())
oh = pd.get_dummies(df["age_bin"], dtype=int)
df[oh.columns] = oh
b = ["size_m2", "dist_km", "month_sin", "month_cos"]
print(mae(b + ["age"]), mae(b + ["new", "mid", "old"]))
print(mae(b + ["age", "size_x_dist"]))

from sklearn.preprocessing import PolynomialFeatures
p = PolynomialFeatures(degree=2, include_bias=False)
p.fit(df[["size_m2", "dist_km"]])
print(p.get_feature_names_out())`;
const OUT_BINS = `   age age_bin
0   44     mid
1   35     mid
2   67     old
[127, 192, 181]
27371 28268
19538
['size_m2' 'dist_km' 'size_m2^2' 'size_m2 dist_km' 'dist_km^2']`;

const PY_LOG = `print(df["size_m2"].skew().round(2),
      df["log_size"].skew().round(2))
print(y.skew().round(2), np.log(y).skew().round(2))

G = ["size_m2", "dist_km", "age", "month_sin",
     "month_cos", "size_x_dist"]
print(mae(G))
L = ["log_size", "dist_km", "age", "month_sin",
     "month_cos"]
print(mae(L, log_lr))`;
const OUT_LOG = `1.32 0.12
1.58 -0.03
19538
18597`;

const PY_AGG = `orders = pd.read_csv("orders.csv")       # 8 rows
per_cust = orders.groupby("customer").agg(
    n_orders=("amount", "size"),
    avg_spend=("amount", "mean"),
    last_day=("day", "max"))
per_cust["days_since"] = 31 - per_cust["last_day"]
print(per_cust)`;
const OUT_AGG = `          n_orders  avg_spend  last_day  days_since
customer
ana              4       30.0        30           1
ben              2      100.0        20          11
cara             2      162.5        28           3`;

const PY_TEXT = `d = df["desc"]
df["n_words"] = d.str.split().str.len()
df["garden"] = d.str.contains("garden").astype(int)
df["renovated"] = d.str.contains("renovated").astype(int)

B = ["size_m2", "dist_km", "age", "month_sin",
     "month_cos", "size_x_dist"]
print(mae(B))
print(mae(B + ["n_words"]))
print(mae(B + ["garden", "renovated"]))`;
const OUT_TEXT = `19538
18078
16916`;

const PY_TE = `from sklearn.dummy import DummyRegressor
rng = np.random.default_rng(1)
ids = rng.integers(0, 250, len(df))
df["agent"] = ["A%03d" % i for i in ids]  # pure noise
n = df["agent"].value_counts()
print(len(n), (n == 1).sum())

# WRONG: average price per agent, from ALL rows
g = df.groupby("agent")["price"]
df["agent_avg"] = g.transform("mean")
print(mae(["agent_avg"]))

# RIGHT: TargetEncoder, fitted inside each fold
print(mae(["agent"], te_lr))
print(mae(["agent"], DummyRegressor()))  # no feature`;
const OUT_TE = `224 74
67472
100408
100572`;

const PY_SELECT = `rank = pd.DataFrame({"corr": corr, "mi": mi,
                     "rf": rf.feature_importances_},
                    index=F).round(2)
print(rank.sort_values("rf", ascending=False))`;
const OUT_SELECT = `             corr    mi    rf
size_m2      0.79  0.45  0.68
dist_km     -0.50  0.14  0.24
age         -0.19  0.00  0.03
size_x_dist  0.22  0.06  0.02
m2_per_room -0.03  0.07  0.01
month_cos   -0.06  0.00  0.01
month_sin    0.11  0.00  0.00
n_words      0.01  0.02  0.00
garden       0.00  0.03  0.00
renovated    0.05  0.03  0.00`;

const PY_DROP = `full = mae(F)
print("all 10:", full)
for c in F:
    print(c, mae([f for f in F if f != c]) - full)`;
const OUT_DROP = `all 10: 16994
size_m2 27725
dist_km -3
age 8850
m2_per_room -16
month_sin 308
month_cos 1154
size_x_dist 8911
n_words -63
garden 460
renovated 920`;

// ---------------------------------------------------------------- views
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
type XY = [number, number];
const histTable = (title: string, sub: string, rows: [string, number][], tone: Tone) =>
  table({ title, sub, cols: ['range'], rows: rows.map(([r]) => [r]),
    check: { head: 'houses', cell: (i) => bar(rows[i][1] / 250, String(rows[i][1]), tone) } });

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '04-feature-engineering',
  code,
  factsTitle: 'The features',
  factsFoot: 'Score = mean absolute error from 5-fold cross-validation: the average miss in dollars. Lower is better.',
  steps: [
  {
    label: 'Features',
    title: 'A better feature beats a fancier model',
    kind: 'Concept',
    body: [
      'A <strong>feature</strong> is one input column the model reads. <strong>Feature engineering</strong> is making new columns from the ones you have, so the pattern is easier to see. Our data: 500 made-up house sales with the location (<code>x_km</code>, <code>y_km</code>: km east and north of the city centre), the size in m², and the price to guess.',
      'Houses near the centre cost more per m². The left chart shows the problem: against <code>x_km</code> the points form a hill, and a straight-line model (<code>LinearRegression</code>) cannot draw a hill. One new column, <strong>distance to the centre</strong> <code>dist_km = √(x² + y²)</code>, turns the hill into a falling line (right chart).',
      'The score is the <strong>mean absolute error</strong> (MAE): the average miss in dollars, measured with 5-fold cross-validation. The simple model on raw columns misses by $63,093. A much stronger model, a random forest, gets $37,846. The <em>simple</em> model with the one new column beats it: <strong>$33,861</strong>.',
    ],
    example: { title: 'House 0', steps: [
      'x = 2.5 km east, y = −1.6 km (south).',
      'dist = √(2.5² + 1.6²) = √(6.25 + 2.56) = √8.81 = <strong>2.97 km</strong> (the output agrees).',
      'Linear model, raw columns: $63,093 average miss.',
      'Random forest, raw columns: $37,846. Linear + dist_km: <strong>$33,861</strong>, with a model that trains in a blink.',
    ] },
    note: { title: 'In AI', text: 'Before deep learning, most of the work in winning ML systems was feature engineering. It still is for tables: fraud, churn, pricing and ranking models live on hand-made features. Deep nets learn their own features, but only with far more data.' },
    plain: [
      { term: 'feature engineering', means: 'Building new input columns from existing ones so the pattern is easier for a model to learn.', everyday: 'An estate agent does not read GPS numbers; they think “2 km from the centre”.', ai: 'The biggest lever on table data, often bigger than switching models.' },
      { term: 'np.hypot(x, y) = √(x² + y²)', means: 'The straight-line distance from (0, 0) to (x, y): Pythagoras.', everyday: '3 km east and 4 km north is 5 km away as the crow flies.', ai: 'Distances to a store, a centre or a known point are classic location features.' },
      { term: 'MAE (mean absolute error)', means: 'Average of |true − guess| over all rows; in the same units as the target.', everyday: 'Missing by $10k, $30k and $20k gives MAE $20k.', ai: 'The easiest error to explain to a client: “we miss by $34k on average.”' },
      { term: 'random forest', means: 'Many decision trees, each trained on a random sample; their guesses are averaged.', everyday: 'Asking 100 agents and taking the average price.', ai: 'A strong default model for tables, used here as the “fancier model”.' },
    ],
    lines: span(code, '# 1. 500 house', '# 33861'),
    facts: [
      { label: 'Linear, raw', value: '$63,093' },
      { label: 'Forest, raw', value: '$37,846' },
      { label: 'Linear + dist_km', value: '$33,861', hint: 'best', hot: true },
    ],
    view: () => {
      const pts = (k: 0 | 1) => PTS.map((p) => ({ at: [p[k], p[2]] as XY, tone: 'hot' as Tone }));
      return col(
        row(
          plane({ x: [-10, 10], y: [0, 6], unit: 11, unitY: 24, step: 5, stepY: 2, padL: 22, title: 'price per m² ($1,000) vs x_km', points: pts(0) }),
          arrow('dist = √(x² + y²)'),
          plane({ x: [0, 15], y: [0, 6], unit: 14.6, unitY: 24, step: 5, stepY: 2, padL: 22, title: 'price per m² ($1,000) vs dist_km', points: pts(1) }),
        ),
        row(
          codeBox(PY_FIRST, 'python', 'first_feature.py'),
          output(OUT_FIRST, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 5 ? 'drop' : i === 6 ? '' : i === 7 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'Ratios',
    title: 'Domain features: differences and ratios',
    kind: 'Step',
    body: [
      '<strong>Domain knowledge</strong> is what people in the field already know. A buyer does not care about the year a house was built; they care how <em>old</em> it is when sold. That is a <strong>difference</strong>: <code>age = sold year − built</code>.',
      'A <strong>ratio</strong> divides one column by another: <code>m2_per_room = size_m2 / rooms</code> says whether the rooms are big or cramped. Other common ones: spend per visit, debt / income, clicks / views.',
      'Test every idea. Age cuts the miss by $4,748. m² per room makes it slightly <em>worse</em> ($33,954 vs $33,861): in this data room size does not change the price. Never build a ratio from the target itself: <em>price ÷ m² of this house</em> contains the answer.',
    ],
    example: { title: 'House 0', steps: [
      'Sold 2025-11-13, built 1981 → age = 2025 − 1981 = <strong>44</strong> years.',
      '45 m² ÷ 2 rooms = <strong>22.5</strong> m² per room.',
      'size + dist: $33,861. + age: <strong>$29,113</strong> (−$4,748). + m2_per_room: $33,954 (+$93, drop it).',
    ] },
    note: { title: 'In AI', text: 'Ratios are the core of fraud and credit models: “this payment ÷ the user’s usual payment” flags odd behaviour far better than the raw amount.' },
    plain: [
      { term: 'domain knowledge', means: 'What experts in the area already know about what matters.', everyday: 'A mechanic knows mileage matters more than the colour of a car.', ai: 'Talking to a domain expert is often the fastest way to good features.' },
      { term: 'difference feature', means: 'One column minus another, e.g. sold year − built year.', everyday: 'Your age is today minus your birth year.', ai: 'Time since signup, since last login, since last purchase.' },
      { term: 'ratio feature', means: 'One column divided by another, e.g. m² ÷ rooms.', everyday: 'Price per kilo lets you compare a big and a small bag.', ai: 'Normalises for size: spend per visit, errors per request.' },
      { term: 'target leakage (in a feature)', means: 'A feature that is built from the answer, so it will not exist when you predict.', everyday: 'Guessing an exam mark from “percent correct”.', ai: 'Looks perfect in training, fails the first day in production.' },
    ],
    lines: span(code, '# 2. domain', 'df["m2_per_room"]'),
    facts: [
      { label: 'House 0 age', value: '44 years' },
      { label: '+ age', value: '$29,113', hint: '−$4,748', hot: true },
      { label: '+ m2_per_room', value: '$33,954', hint: 'worse: +$93' },
    ],
    view: () => col(
      row(
        codeBox(PY_DOMAIN, 'python', 'domain.py'),
        output(OUT_DOMAIN, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i === 7 ? 'drop' : '') }),
      ),
      callout('Not a feature: <code>price / size_m2</code> of the same house. It is built from the answer, so it would not exist for a new house.', 'drop'),
    ),
  },
  {
    label: 'Cyclical',
    title: 'Dates: the month as a point on a circle',
    kind: 'Step',
    body: [
      'Prices here rise in spring and dip in late autumn. The month number (1–12) hides that December and January are neighbours: as numbers they are <strong>11 apart</strong>. A model reading <code>month</code> thinks December is as far from January as it can be.',
      'Fix: place each month on a circle, like a clock face, and use two numbers: <code>sin</code> (how high the point is) and <code>cos</code> (how far right). The angle is <code>2π · month / 12</code>; 2π is one full turn. Now December and January are only <strong>0.52</strong> apart. Two columns are needed because one alone gives the same value to two different months.',
      'This is a <strong>cyclical feature</strong>. The same trick works for hour of day (÷ 24), weekday (÷ 7) and wind direction (÷ 360). Raw month helps a little ($28,544); sin + cos help more (<strong>$27,371</strong>).',
    ],
    example: { title: 'January and December', steps: [
      'January: angle = 2π · 1/12 = 30° → sin 0.5, cos 0.87.',
      'December: angle = 2π · 12/12 = 360° = 0° → sin 0 (printed −0.0, the same thing), cos 1.',
      'Distance = √((0 − 0.5)² + (1 − 0.87)²) = √(0.25 + 0.018) = <strong>0.52</strong>, against 11 for the raw numbers.',
    ] },
    note: { title: 'In AI', text: 'Demand, traffic and energy forecasts all use hour-of-day and day-of-year on a circle. Transformers use the same sin/cos idea at many speeds to tell the model where each token sits in a sentence (positional encoding).' },
    plain: [
      { term: 'cyclical feature', means: 'A value that wraps around: after the last comes the first again.', everyday: 'After 23:00 comes 00:00, not 24:00.', ai: 'Hour, weekday, month and angle all need the circle trick.' },
      { term: 'sin and cos', means: 'For a point on a circle of radius 1: cos is how far right it is, sin how high, both from −1 to 1.', everyday: 'The tip of a clock hand: 3 o’clock is right (cos 1), 12 o’clock is top (sin 1).', ai: 'Turn any “round” value into two smooth numbers.' },
      { term: '2π (radians)', means: 'One full turn written in radians, the unit NumPy uses; 2π ≈ 6.28 = 360°.', everyday: 'Walking once all the way round a roundabout.', ai: 'np.sin and np.cos expect radians, not degrees.' },
    ],
    lines: span(code, '# 3. dates', 'df["month_cos"]'),
    facts: [
      { label: 'Dec ↔ Jan, raw', value: '11' },
      { label: 'Dec ↔ Jan, circle', value: '0.52', hot: true },
      { label: '+ month', value: '$28,544' },
      { label: '+ sin, cos', value: '$27,371', hint: 'better' },
    ],
    view: () => {
      const pt = (m: number): XY => [+Math.cos((2 * Math.PI * m) / 12).toFixed(3), +Math.sin((2 * Math.PI * m) / 12).toFixed(3)];
      return row(
        plane({ x: [-1.5, 1.5], y: [-1.5, 1.5], unit: 66, step: 1, padL: 26, title: 'x = cos, y = sin',
          paths: [{ pts: Array.from({ length: 61 }, (_, i) => pt((i * 12) / 60)), tone: 'b', thin: true, dash: true }],
          arrows: [{ to: pt(12), from: pt(1), tone: 'keep' }],
          points: MONTHS.map((m, i) => {
            const a = pt(i + 1), [cx, cy] = a;
            const side = cx > 0.3 ? 'right' : cx < -0.3 ? 'left' : cy > 0 ? 'above' : 'below';
            return { at: a, label: m, tone: (i === 0 || i === 11 ? 'keep' : '') as Tone, side: side as 'left' | 'right' | 'above' | 'below' };
          }) }),
        codeBox(PY_CYCLE, 'python', 'cyclical.py'),
        output(OUT_CYCLE, { title: 'Output', tone: (i) => (i === 1 || i === 4 ? 'keep' : i === 5 ? 'hot' : i === 8 ? 'keep' : '') }),
      );
    },
  },
  {
    label: 'Bins & poly',
    title: 'Bins, interactions and polynomial features',
    kind: 'Step',
    body: [
      '<strong>Binning</strong> cuts a number into ranges: <code>pd.cut</code> turns age into <em>new</em> (0–20), <em>mid</em> (21–50) and <em>old</em> (51–80). It helps when the effect jumps at a threshold, or for very noisy values. Here age works smoothly, so bins lose detail: <strong>$28,268</strong> vs $27,371 with plain age.',
      'An <strong>interaction</strong> multiplies two features. The value of one extra m² depends on where the house is: a lot near the centre, less far out. A straight-line model cannot learn “depends on” by itself; the column <code>size_x_dist = size_m2 × dist_km</code> lets it. The miss drops from $27,371 to <strong>$19,538</strong>, the biggest jump so far.',
      '<code>PolynomialFeatures(degree=2)</code> makes every square and every pair product for you: from 2 columns it builds 5. With 20 columns it would build 230, so add the few that make sense instead of all of them.',
    ],
    example: { title: 'House 0', steps: [
      'age 44 → bin <strong>mid</strong> (21–50). Counts: new 127, mid 192, old 181.',
      'size_x_dist = 45 × 2.968 ≈ <strong>133.6</strong>.',
      'Polynomial names: size_m2, dist_km, size_m2^2 (= 45² = 2,025), size_m2 dist_km (≈ 133.6), dist_km^2 (= 8.8).',
    ] },
    note: { title: 'In AI', text: 'Recommendation models are built on interactions: user × item, country × hour. Trees and neural nets find interactions on their own, but a well-chosen product still helps them learn faster from less data.' },
    plain: [
      { term: 'binning (pd.cut)', means: 'Turning a number into a few ranges (bins), each a category.', everyday: 'Age groups on a form: 18–24, 25–34, 35–44.', ai: 'Useful for thresholds (“over 65”) and to tame noisy values.' },
      { term: 'interaction', means: 'A new column that multiplies two features, so the effect of one can depend on the other.', everyday: 'An umbrella matters only when it rains: rain × no-umbrella = wet.', ai: 'Lets simple models learn “it depends” patterns.' },
      { term: 'polynomial features', means: 'Squares and products of columns up to a degree; size_m2^2 means size², “size_m2 dist_km” means size × dist.', everyday: 'From length and width you also get length², width² and the area.', ai: 'Lets a linear model fit curves; grows fast, so use with care.' },
    ],
    lines: span(code, '# 4. bins', 'df["size_x_dist"]'),
    facts: [
      { label: 'Age as number', value: '$27,371' },
      { label: 'Age as 3 bins', value: '$28,268', hint: 'worse here' },
      { label: '+ size × dist', value: '$19,538', hint: '−$7,833', hot: true },
    ],
    view: () => {
      const out = OUT_BINS.split('\n');
      return col(
        row(
          codeBox(PY_BINS, 'python', 'bins_interactions.py'),
          output(out.slice(0, 7).join('\n'), { title: 'Output', tone: (i) => (i === 5 ? 'drop' : i === 6 ? 'keep' : '') }),
        ),
        row(
          output(out[7], { title: 'Output, last line', tone: () => 'hot' }),
          callout('The pair product <code>size_m2 dist_km</code> is our <code>size_x_dist</code>.'),
        ),
      );
    },
  },
  {
    label: 'Log',
    title: 'Log transform: squash a long right tail',
    kind: 'Step',
    body: [
      'Most houses cost $45k–$273k, but a few cost up to $958k. Values bunched at the low end with a <strong>long right tail</strong> are called <strong>skewed</strong>. Money, sizes, counts and waiting times are almost always skewed. The few big values pull a straight-line model towards them.',
      'The <strong>log</strong> (natural log, <code>np.log</code>) squashes big numbers more than small ones: ln(45,000) = 10.71, ln(958,000) = 13.77. The skew of price drops from <strong>1.58</strong> to <strong>−0.03</strong> (0 means balanced), and the bars on the right become a hill.',
      'Logs also turn multiplying into adding: log(size × rate) = log size + log rate. Price here is size × a rate per m², so we predict log(price) from log(size) with <code>TransformedTargetRegressor</code>, which takes <code>exp</code> to give dollars back. The miss falls to <strong>$18,597</strong>, without the size × dist column.',
    ],
    example: { steps: [
      'ln(45,000) = 10.71 and ln(958,000) = 13.77: a 21× gap becomes 3.06 apart.',
      'size_m2: skew 1.32 → 0.12 after log. price: 1.58 → −0.03.',
      'Linear on 6 columns: $19,538. Log target + log size, 5 columns: <strong>$18,597</strong>.',
    ] },
    note: { title: 'In AI', text: 'Use np.log1p (log of 1 + x) when a column can be 0, such as counts or spend. Many sales and demand models predict log(amount) for exactly the reasons above.' },
    plain: [
      { term: 'skewed (long tail)', means: 'Most values are small, a few are very large; the histogram has a long tail to the right.', everyday: 'Most people earn a normal wage; a few earn millions.', ai: 'Prices, incomes, word counts and click counts are all skewed.' },
      { term: 'log (ln)', means: 'The natural log: ln(x) is the power you raise e ≈ 2.718 to, to get x; it grows very slowly.', everyday: 'Earthquake scales: each step up is about 10× stronger.', ai: 'The standard fix for skewed money and count columns.' },
      { term: 'skew()', means: 'One number for lopsidedness: 0 is balanced, above 1 is a strong right tail.', everyday: 'A seesaw: 0 is level, big numbers mean heavy on one end.', ai: 'A quick check before choosing to log a column.' },
      { term: 'TransformedTargetRegressor', means: 'Fits the model on f(y) (here log) and applies the inverse (exp) to its guesses.', everyday: 'Doing the sum in euros and converting back to dollars at the end.', ai: 'Lets you train on log(price) and still score in dollars.' },
    ],
    lines: span(code, '# 5. log', 'LinearRegression(), func=np.log'),
    facts: [
      { label: 'Price skew', value: '1.58 → −0.03', hot: true },
      { label: 'Size skew', value: '1.32 → 0.12' },
      { label: 'Log model', value: '$18,597', hint: 'was $19,538' },
    ],
    view: () => row(
      histTable('price', 'np.histogram, 8 bins', HIST_PRICE, 'drop'),
      histTable('log(price)', '8 bins', HIST_LOG, 'keep'),
      col(
        codeBox(PY_LOG, 'python', 'log.py'),
        output(OUT_LOG, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Aggregates',
    title: 'Aggregates: many rows become one per customer',
    kind: 'Step',
    body: [
      'Real data often has <strong>many rows per thing</strong>: one row per order, but the model predicts per customer (“will they buy again?”). An <strong>aggregate</strong> squeezes each customer’s rows into numbers: how many orders, the average spend, the last order day.',
      '<code>groupby("customer").agg(...)</code> does it in one go. Each item is <code>new_name=("column", "function")</code>. The output has one row per customer: these are their features. <code>days_since</code> (31 − last order day) is called <strong>recency</strong>, one of the strongest signals for whether someone comes back.',
      'To put a group number back on every original row, use <code>transform</code>: <code>groupby("customer")["amount"].transform("mean")</code> writes 30.0 next to each of Ana’s 4 orders. Only aggregate data from <em>before</em> the moment you predict; using later orders leaks the future.',
    ],
    example: { title: 'Ana', steps: [
      'Ana’s orders: 20, 35, 25, 40 → n_orders = <strong>4</strong>.',
      'avg_spend = (20 + 35 + 25 + 40) / 4 = 120 / 4 = <strong>30.0</strong>.',
      'Last order on day 30 → days_since = 31 − 30 = <strong>1</strong>.',
      'Cara: (15 + 310) / 2 = 162.5; one big order hides that her usual spend is small. Median or max are other aggregates to try.',
    ] },
    note: { title: 'In AI', text: 'Churn, fraud and recommendation features are mostly aggregates over time windows: orders in the last 7 days, average basket in 90 days, logins this week. The SQL GROUP BY from Section 02 is often where they are computed.' },
    plain: [
      { term: 'aggregate', means: 'A number that sums up many rows: count, mean, sum, min, max.', everyday: 'Your bank shows “12 payments, average $30 this month”.', ai: 'Turns event logs into one feature row per user.' },
      { term: 'groupby().agg(name=(col, fn))', means: 'Split rows into groups, then compute each named result with the given function on the given column.', everyday: 'Sort receipts by person, then count and average each pile.', ai: 'The pandas way to build per-user and per-item features.' },
      { term: 'transform', means: 'Like an aggregate, but the group’s result is copied back to every row of the group.', everyday: 'Writing the class average next to each pupil’s mark.', ai: 'Features like “this order ÷ the customer’s average”.' },
      { term: 'recency', means: 'Time since the last event, here 31 − last order day.', everyday: 'A friend you saw yesterday versus one you last saw a year ago.', ai: 'Recency, frequency and money (RFM) are classic customer features.' },
    ],
    lines: span(code, '# 6. aggregates', 'per_cust["days_since"]'),
    facts: [
      { label: 'Rows in', value: '8 orders' },
      { label: 'Rows out', value: '3 customers' },
      { label: 'Ana', value: '4 · $30.0 · 1 day', hot: true },
    ],
    view: () => row(
      table({ title: 'orders.csv', sub: '8 rows', cols: ['customer', 'day', 'amount'], rows: ORDERS,
        rowTone: (i) => custTone(ORDERS[i][0]) }),
      arrow('one row per customer'),
      col(
        codeBox(PY_AGG, 'python', 'aggregates.py'),
        output(OUT_AGG, { title: 'Output', tone: (i) => (i === 2 ? 'a' : i === 3 ? 'b' : '') }),
      ),
    ),
  },
  {
    label: 'Lags & time',
    title: 'Time-series features: lags, rolling means, and the leak to avoid',
    kind: 'Step',
    body: [
      'When rows are days (sales, sign-ups, server load), the best features are usually the <strong>past</strong>: yesterday’s value (<code>shift(1)</code>, a <strong>lag</strong>), the same weekday last week (<code>shift(7)</code>), and the average of the last 7 days (<code>shift(1).rolling(7).mean()</code>).',
      'The script made 200 days of sales with a rising trend and busier weekends. Trained on the first 150 days and tested on the last 50, a model with only a weekend flag missed by 28.1 a day; adding the lags and the 7-day mean cut that to <strong>6.8</strong>.',
      'The trap: <code>rolling(7).mean()</code> without the <code>shift(1)</code> includes <em>today</em>, the value you are trying to predict. That model scored better, 5.7, but only because it peeks at the answer: at 9 a.m. tomorrow, today’s full sales are not known yet. Also split time data <strong>by time</strong>, train on the past and test on the future, never with a random shuffle.',
    ],
    example: { title: 'Read the output', steps: [
      'Jan 9: sales 97, lag_1 = 110 (Jan 8), lag_7 = 99 (Jan 2).',
      'mean_7 for Jan 9 = mean of Jan 2 to Jan 8 = 108.6, all known before Jan 9 starts.',
      'Weekend only: MAE 28.1. With lags: <strong>6.8</strong>.',
      'With the leaky mean: 5.7, better on paper, impossible in real use.',
    ] },
    note: { title: 'In AI', text: 'Demand forecasting, fraud detection and recommendation all use features like “purchases in the last 30 days”. The rule for every one: compute it only from data that existed at the moment the prediction would have been made.' },
    plain: [
      { term: 'lag feature', means: 'The value of a column some steps earlier, made with shift(k).', everyday: 'Guessing today’s weather from yesterday’s.', ai: 'Often the single strongest feature for a forecast.' },
      { term: 'rolling mean', means: 'The average over a moving window, such as the last 7 days.', everyday: 'Your average spending over the past week, updated every day.', ai: 'Smooths noise so the model sees the recent level.' },
      { term: 'time-based split', means: 'Training on earlier rows and testing on later rows, in date order.', everyday: 'Studying past exams, then sitting next year’s.', ai: 'The only honest test for anything that predicts the future.' },
      { term: 'look-ahead leak', means: 'A feature that uses information from after the moment of prediction.', everyday: 'Betting on a race after seeing the photo finish.', ai: 'Gives great test scores and a model that fails in production.' },
    ],
    lines: span(code, '# 6b. time series', 'shift(1).rolling(7)'),
    facts: [
      { label: 'Days', value: '200', hint: 'train 150 · test 50' },
      { label: 'Weekend only', value: 'MAE 28.1' },
      { label: '+ lags', value: 'MAE 6.8', hot: true },
      { label: '+ leaky mean', value: 'MAE 5.7', hint: 'not real' },
    ],
    view: () => row(
      codeBox(PY_LAGS, 'python', 'lags.py'),
      col(
        output(OUT_LAGS, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 6 ? 'drop' : '') }),
        table({ title: 'which rows each feature may use, for Jan 9', cols: ['feature', 'uses', 'known in time?'], wave: true, rows: [
          ['lag_1', 'Jan 8', 'yes'], ['lag_7', 'Jan 2', 'yes'], ['mean_7', 'Jan 2 to Jan 8', 'yes'], ['mean_7_leaky', 'Jan 3 to Jan 9', 'no: includes Jan 9'],
        ], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Text',
    title: 'Text features: counts and key words',
    kind: 'Step',
    body: [
      'Each house has a short description. The simplest text features are <strong>counts</strong>: number of words or characters. <code>.str.split().str.len()</code> splits on spaces and counts the pieces. Longer adverts often mean more to say about the house.',
      'Better: <strong>key-word flags</strong> from domain knowledge. <code>.str.contains("garden")</code> gives True / False, and <code>.astype(int)</code> makes it 1 / 0. Word count alone cuts the miss to $18,078; the two flags cut it to <strong>$16,916</strong>, because they say <em>what</em> is special, not just how much was written.',
      'For long, varied text you cannot list every key word. Then a language model turns the whole text into an <strong>embedding</strong>, a list of a few hundred numbers that capture its meaning, and those numbers become features. They are <em>learned</em> features: the model did the engineering. (Not run here: needs a model download.)',
    ],
    example: { title: 'House 1: “quiet 3-room home, renovated kitchen, garden”', steps: [
      'Split on spaces → 6 pieces → n_words = <strong>6</strong>.',
      'Contains “garden” → garden = <strong>1</strong>; contains “renovated” → renovated = <strong>1</strong>.',
      'House 3 “bright 4-room home” → 3 words, 0, 0.',
    ] },
    note: { title: 'In AI', text: 'Embeddings from models like sentence-transformers or an LLM embedding API are the modern text feature; they also power RAG search. Simple counts and flags are still worth adding: they are cheap, fast and easy to explain.' },
    plain: [
      { term: 'count feature', means: 'A number counted from text: words, characters, “!” marks, digits.', everyday: 'A long complaint letter usually means an angry customer.', ai: 'Cheap signals for spam, support tickets and reviews.' },
      { term: 'key-word flag', means: '1 if the text contains a chosen word, else 0.', everyday: 'Ticking “has garden” on a house-hunting checklist.', ai: 'Domain words (“refund”, “cancel”) are strong churn and ticket features.' },
      { term: 'embedding (learned feature)', means: 'A list of numbers a trained model makes from text; similar meaning gives similar numbers.', everyday: 'A map pin for each sentence; close pins, close meaning.', ai: 'The default way to feed text into search, clustering and classifiers today.' },
    ],
    lines: span(code, '# 7. text', 'df["renovated"]'),
    facts: [
      { label: 'Before text', value: '$19,538' },
      { label: '+ n_words', value: '$18,078' },
      { label: '+ garden, renovated', value: '$16,916', hot: true },
    ],
    view: () => col(
      table({ title: 'houses.csv + text features', sub: 'first 4 of 500', cols: ['desc', 'n_words', 'garden', 'renovated'],
        rows: [['cosy 2-room home, near park', 5, 0, 0], ['quiet 3-room home, renovated kitchen, garden', 6, 1, 1],
          ['modern 3-room home, garden', 4, 1, 0], ['bright 4-room home', 3, 0, 0]],
        rowTone: (i) => (i === 1 ? 'hot' : ''), colTone: (j) => (j > 0 ? 'keep' : '') }),
      row(
        codeBox(PY_TEXT, 'python', 'text.py'),
        output(OUT_TEXT, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Target enc.',
    title: 'Target encoding, and how it leaks',
    kind: 'Watch out',
    body: [
      'A category with hundreds of values (postcode, agent, product id) makes hundreds of one-hot columns. <strong>Target encoding</strong> replaces each value with one number: the <strong>average target</strong> for that value, e.g. the average price of houses sold by that agent.',
      'The trap: if a row’s own price is inside its average, the feature <em>contains the answer</em>. To prove it we add a column of 250 random agent ids, pure noise. 74 agents sold only one house, so their “average” <em>is</em> that house’s price. The naive version seems to cut the miss from $100,572 to <strong>$67,472</strong>, from noise.',
      'scikit-learn’s <code>TargetEncoder</code> does it safely. Inside a Pipeline it is fitted on the training folds only, and on the training rows it uses <strong>cross-fitting</strong>: each row is encoded from the other folds, never from itself. It also <strong>smooths</strong> rare values towards the overall mean. Result: $100,408, about the same as no feature, which is the truth.',
    ],
    example: { title: 'Agent A002 (one sale)', steps: [
      'A002 sold one house for $75,000 → naive agent_avg = <strong>$75,000</strong>: the exact answer.',
      'A067 sold two: $150,000 and $321,000 → both get 235,500, half made of their own price.',
      'No feature: $100,572. Naive: $67,472 (fake). TargetEncoder: <strong>$100,408</strong> (honest: noise helps nothing).',
    ] },
    note: { title: 'In AI', text: 'Target encoding is common for ids with many values in ads, retail and fraud models. Always fit it inside the cross-validation, never on the full table first: the same rule as every step in the Data Preprocessing lesson.' },
    plain: [
      { term: 'target encoding', means: 'Replacing each category with the average target of the rows that have it.', everyday: 'Judging a restaurant by its average star rating.', ai: 'Handles ids with thousands of values in one column.' },
      { term: 'high cardinality', means: 'A category column with very many different values.', everyday: 'Postcodes: thousands of them, a few houses each.', ai: 'One-hot would make thousands of mostly-zero columns.' },
      { term: 'cross-fitting (out-of-fold)', means: 'Each training row is encoded with averages computed from the other folds, not its own.', everyday: 'Pupils mark each other’s tests, never their own.', ai: 'Stops a row’s own answer leaking into its feature.' },
      { term: 'smoothing', means: 'Pulling the average of a rare category towards the overall mean, more so the fewer rows it has.', everyday: 'One 5-star review is not proof the shop is perfect.', ai: 'Keeps rare ids from getting extreme, noisy values.' },
    ],
    lines: span(code, '# 8. target', 'LinearRegression())'),
    facts: [
      { label: 'Agents', value: '224', hint: '74 with 1 sale' },
      { label: 'Naive (leaks)', value: '$67,472', hint: 'fake gain' },
      { label: 'TargetEncoder', value: '$100,408', hot: true },
      { label: 'No feature', value: '$100,572' },
    ],
    view: () => row(
      codeBox(PY_TE, 'python', 'target_encoding.py'),
      col(
        output(OUT_TE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
        table({ title: 'naive agent_avg', sub: 'own price inside', cols: ['agent', 'price', 'agent_avg'],
          rows: [['A002', 75000, 75000], ['A067', 150000, 235500], ['A067', 321000, 235500], ['A128', 366000, 366000]],
          rowTone: (i) => (i === 0 || i === 3 ? 'hot' : ''), gapAfter: [0, 2] }),
      ),
    ),
  },
  {
    label: 'Selection',
    title: 'Feature selection: three quick rankings',
    kind: 'Step',
    body: [
      'Not every feature earns its place: extra columns add noise, cost and leak risk. <strong>Feature selection</strong> keeps the useful ones. Three quick rankings, all on the full 10 features:',
      '<strong>Correlation</strong> (−1 to 1): how well a <em>straight line</em> links the feature and the price. <strong>Mutual information</strong> (0 = none): how much knowing the feature tells you about the price, for <em>any</em> shape. <strong>Model importance</strong>: how much a random forest used each column in its splits (they add up to 1).',
      'They agree that size and distance matter. But look at age: correlation −0.19, mutual information 0.00, forest importance 0.03. It looks useless, yet step 2 showed it cuts the miss by thousands. Each ranking looks at one feature at a time, or through one model’s eyes. Treat them as hints, not as proof.',
    ],
    example: { steps: [
      'size_m2: corr 0.79, MI 0.45, forest 0.68 → clearly useful.',
      'age: −0.19, 0.00, 0.03 → looks weak, because its effect only shows once size and distance are known.',
      'n_words, garden, renovated: all near 0. The next step tests what is really true.',
    ] },
    note: { title: 'In AI', text: 'With thousands of columns (genes, sensor logs, one-hot ids) these rankings are a fast first cut. scikit-learn also has SelectKBest and RFE; put them inside a Pipeline so the choice is made on training folds only.' },
    plain: [
      { term: 'correlation (r)', means: 'A number from −1 to 1: how close the points are to a straight line; 0 = no straight-line link.', everyday: 'Height and shoe size: about 0.7.', ai: 'Spots strong linear features and near-duplicate columns.' },
      { term: 'mutual information', means: 'How much knowing one value reduces your uncertainty about the other, for any shape; 0 = no information.', everyday: 'Knowing the month tells you a lot about ice-cream sales, even if not in a straight line.', ai: 'Catches curved links that correlation misses.' },
      { term: 'feature_importances_', means: 'How much a tree model’s splits used each feature; the values add up to 1.', everyday: 'Which questions a detective asked most when solving the case.', ai: 'A quick look at what a forest or boosting model relies on.' },
    ],
    lines: span(code, '# 9. feature selection', 'rf = RandomForestRegressor'),
    facts: [
      { label: 'Top in all 3', value: 'size_m2', hot: true },
      { label: 'age', value: 'r −0.19 · MI 0.00', hint: 'looks weak' },
      { label: 'Rankings', value: 'hints, not proof' },
    ],
    view: () => row(
      col(
        codeBox(PY_SELECT, 'python', 'rank.py'),
        callout('corr = straight-line link · mi = any link · rf = forest’s use. Sorted by rf.'),
      ),
      output(OUT_SELECT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : i >= 8 ? 'drop' : '') }),
    ),
  },
  {
    label: 'Measure',
    title: 'Measure each feature: drop it and re-score',
    kind: 'Result',
    body: [
      'The honest test is the one you care about: does the score get better? Start from all 10 features ($16,994). Then, for each feature, <strong>drop it</strong>, re-run the same 5-fold cross-validation and see how much the miss grows. This is called an <strong>ablation</strong> study.',
      'Age, which looked weak in the rankings, costs <strong>$8,850</strong> when dropped: keep it. <code>dist_km</code> costs nothing (−$3): not because distance is useless, but because <code>size_x_dist</code> already carries it. Two columns with the same information are <strong>redundant</strong>. <code>m2_per_room</code> and <code>n_words</code> make the score better when removed: drop them.',
      'n_words helped in step 8 only because it was a rough stand-in for the key words; once garden and renovated are in, it adds nothing. So: add features one idea at a time, measure, and re-check the whole set at the end.',
    ],
    example: { title: 'Read the table', steps: [
      'Drop size_m2: the miss grows by $27,725 → the most important feature.',
      'Drop age: +$8,850. Drop size_x_dist: +$8,911.',
      'Drop m2_per_room: −$16; drop n_words: −$63 → the model is slightly better without them.',
    ] },
    note: { title: 'In production: feature stores', text: 'Real teams keep feature code in one place, a feature store (e.g. Feast, or the ones in Databricks and SageMaker): each feature is computed once, saved with its timestamp, and served the same way to training and to the live app. That stops “training and live data compute age differently” bugs. Named only; not run here.' },
    plain: [
      { term: 'ablation', means: 'Removing one part at a time and measuring how much the result gets worse.', everyday: 'Taking one ingredient out of a recipe to see if anyone notices.', ai: 'Standard way to show what each feature or model part adds.' },
      { term: 'redundant feature', means: 'A feature whose information is already in other features.', everyday: 'Writing both your age and your birth year on a form.', ai: 'Safe to drop; it adds cost and confuses importance numbers.' },
      { term: 'feature store', means: 'A shared system that computes, stores and serves features for training and for live predictions.', everyday: 'A central kitchen that preps sauces once for every restaurant in the chain.', ai: 'Keeps training and serving features identical at company scale.' },
    ],
    lines: span(code, '# 10. what does', 'print(c, mae('),
    facts: [
      { label: 'All 10', value: '$16,994' },
      { label: 'Drop age', value: '+$8,850', hint: 'keep', hot: true },
      { label: 'Drop dist_km', value: '−$3', hint: 'redundant' },
      { label: 'Drop', value: 'm2_per_room, n_words' },
    ],
    view: () => row(
      col(
        codeBox(PY_DROP, 'python', 'ablation.py'),
        output(OUT_DROP, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : [2, 4, 8].includes(i) ? 'drop' : '') }),
      ),
      table({ title: 'miss grows by … when dropped', sub: 'sorted', cols: ['feature'], rows: DROP.map(([f]) => [f]),
        rowTone: (i) => (DROP[i][1] > 1000 ? 'keep' : DROP[i][1] <= 0 ? 'drop' : ''),
        check: { head: '$ change', cell: (i) => bar(Math.max(DROP[i][1], 0) / 27725, (DROP[i][1] > 0 ? '+' : '') + DROP[i][1].toLocaleString('en-US'), DROP[i][1] > 1000 ? 'keep' : DROP[i][1] <= 0 ? 'drop' : '') } }),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about feature engineering',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Expect questions 3 (cyclical time), 6 (lags and leakage) and 7 (target encoding) in ML interviews; take-home tasks are often judged on the features you build more than on the model.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When you describe a feature, say when its value would be known. “Average spend in the last 30 days, as of the prediction date” is a strong answer; “average spend” alone invites the leakage question.' },
    view: () => row(col(...FE_QA.slice(0, 5)), col(...FE_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise yourself before you look at the answers. They use small tables and arrays built in the script, with pandas and NumPy; the output under the code is the script’s real output.',
      'Exercise 4 is the one to get exactly right: shift first, then roll, so every value uses only earlier rows. The NaN at the start is correct, since there is no past yet.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take the sales data from step 7, add a 28-day rolling mean and a day-of-week sin and cos, and check with the same time split whether MAE drops below 6.8.' },
    lines: span(code, '# 11. practice', 'print("P5"'),
    view: () => row(
      col(...FE_PRACTICE_CARDS),
      col(
        codeBox(FE_PY_PRACTICE, 'python', 'practice.py'),
        output(FE_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
