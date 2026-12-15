// 05 · Supervised Learning: the big idea and a tour. Labelled examples
// (features X, label y), learning as shrinking an error, regression vs
// classification, nearest neighbour by hand, decision boundaries, a decision
// tree as rules, generalization, underfitting / overfitting, the model zoo,
// more data vs a better model, and where it runs in AI products. Also:
// overfitting up close (memorising random labels, bias and variance, the
// fixes), ten interview questions with model answers, and five practice
// exercises with checked answers.
//
// Drawn as flat 2D diagrams: the fruit table, the fruit plane with the model's
// coloured regions, the tree, train vs test score charts. Every output below
// was printed by Python 3.11 with NumPy 1.25.2 and scikit-learn 1.3.0 (run, not
// typed); the coloured regions are scikit-learn's own predictions on a 0.1 grid.
// The step-9 and practice outputs were added later and printed by Python 3.13
// with NumPy 2.5.5 and scikit-learn 1.10.0; practice solutions run on their own.

import { span } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, graph, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
/** 12 fruits: width cm, height cm, label. Apples are round, lemons tall. */
const FRUIT: [number, number, string][] = [
  [7.0, 7.2, 'apple'], [7.4, 7.0, 'apple'], [7.8, 7.6, 'apple'],
  [6.8, 6.9, 'apple'], [7.2, 7.8, 'apple'], [8.0, 7.4, 'apple'],
  [5.8, 7.6, 'lemon'], [6.0, 8.2, 'lemon'], [5.6, 7.0, 'lemon'],
  [6.4, 8.6, 'lemon'], [6.2, 7.4, 'lemon'], [6.9, 8.4, 'lemon'],
];
const NEW: [number, number] = [6.6, 7.9];
/** Apple = teal, lemon = amber, everywhere in this lesson. */
const fruitTone = (label: string): Tone => (label === 'apple' ? 'keep' : 'a');
/** House size (m²) and price ($1000s). */
const SIZES = [50, 60, 80, 100, 120];
const PRICES = [150, 170, 230, 280, 330];

// ---------------------------------------------------------------- code panel
const code = `# 1. labelled examples: features X, label y
X = [[7.0, 7.2], [7.4, 7.0], [7.8, 7.6],  # width,
     [6.8, 6.9], [7.2, 7.8], [8.0, 7.4],  # height
     [5.8, 7.6], [6.0, 8.2], [5.6, 7.0],  # in cm
     [6.4, 8.6], [6.2, 7.4], [6.9, 8.4]]
y = ["apple"] * 6 + ["lemon"] * 6

# 2. learning = make the error small
sizes  = [50, 60, 80, 100, 120]      # m2
prices = [150, 170, 230, 280, 330]   # $1000s
def error(w):
    return sum(abs(w * s - p)
               for s, p in zip(sizes, prices)) / 5
ws = [w / 10 for w in range(20, 36)]
best = min(ws, key=error)            # 2.8

# 3. regression: a number; classification: a class
from sklearn.linear_model import LinearRegression
reg = LinearRegression().fit([[s] for s in sizes], prices)
reg.predict([[90]])                  # [252.9]

# 4. nearest neighbour, by hand
import math
def nearest(q):
    i = min(range(12), key=lambda i: math.dist(X[i], q))
    return y[i]
nearest([6.6, 7.9])                  # 'lemon'

# 5. decision boundary: a label for every spot
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=1).fit(X, y)
knn.predict([[6.6, 7.9], [7.5, 7.5]])   # lemon, apple

# 6. a decision tree: learned if / else rules
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=2,
                              random_state=0).fit(X, y)

# 7. the real test: data it has never seen
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
Xm, ym = make_moons(1000, noise=0.35, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(
    Xm, ym, train_size=100, random_state=0)
m = KNeighborsClassifier(n_neighbors=1).fit(X_tr, y_tr)
m.score(X_tr, y_tr), m.score(X_te, y_te)   # 1.0, 0.83

# 8. underfit, good fit, overfit
for d in [1, 2, 4, 8, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0)
    t.fit(X_tr, y_tr)                # depth 2: 0.90 / 0.87

# 9. overfitting up close: memorise, fix
import numpy as np
y_rand = np.random.default_rng(0).permutation(y_tr)
DecisionTreeClassifier().fit(X_tr, y_rand)  # 1.0 / 0.57
DecisionTreeClassifier(max_depth=3)         # gap 0.04
DecisionTreeClassifier(min_samples_leaf=5)  # gap 0.05
RandomForestClassifier()                    # test 0.87

# 10. the model zoo: one data set, six models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
for m in [KNeighborsClassifier(9), LogisticRegression(),
          RandomForestClassifier(random_state=0), SVC(),
          GradientBoostingClassifier(random_state=0)]:
    m.fit(X_tr, y_tr).score(X_te, y_te)

# 11. more data or a better model?
Xb, yb = make_moons(6000, noise=0.35, random_state=1)
for n in [20, 100, 1000, 5000]:
    LogisticRegression().fit(Xb[:n], yb[:n])

# 12. inside AI products: next word as the label
words = "the cat sat on the mat".split()
pairs = list(zip(words[:-1], words[1:]))  # 5 (X, y)

# 13. practice: solutions (each runs on its own)
# P1. nearest neighbour by hand
import math
X = [[7.0, 7.2], [7.4, 7.0], [7.8, 7.6], [6.8, 6.9], [7.2, 7.8], [8.0, 7.4],
     [5.8, 7.6], [6.0, 8.2], [5.6, 7.0], [6.4, 8.6], [6.2, 7.4], [6.9, 8.4]]
y = ["apple"] * 6 + ["lemon"] * 6
q = [6.5, 7.3]
d = [round(math.dist(x, q), 2) for x in X]
i = d.index(min(d))
print("P1 nearest row", i, "distance", d[i], "->", y[i])

# P2. k in kNN: from overfit to underfit
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
Xm, ym = make_moons(1000, noise=0.35, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(Xm, ym, train_size=100, random_state=0)
for k in [1, 5, 15, 50]:
    m = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
    print(f"P2 k={k:<3} train {m.score(X_tr, y_tr):.2f} test {m.score(X_te, y_te):.2f}")

# P3. which models can memorise random labels?
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
y_rand = np.random.default_rng(0).permutation(y_tr)
for name, m in [("tree no limit", DecisionTreeClassifier(random_state=0)),
                ("tree depth 2", DecisionTreeClassifier(max_depth=2, random_state=0)),
                ("logistic", LogisticRegression())]:
    print(f"P3 {name:13} train on random labels {m.fit(X_tr, y_rand).score(X_tr, y_rand):.2f}")

# P4. overfitting in regression: polynomial degree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(1)
x = np.sort(rng.uniform(0, 1, 12)); t = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 12)
xn = np.linspace(0, 1, 200); tn = np.sin(2 * np.pi * xn)
for deg in [1, 3, 9]:
    p = make_pipeline(PolynomialFeatures(deg), LinearRegression()).fit(x[:, None], t)
    rmse_tr = np.sqrt(np.mean((p.predict(x[:, None]) - t) ** 2))
    rmse_new = np.sqrt(np.mean((p.predict(xn[:, None]) - tn) ** 2))
    print(f"P4 degree {deg}: train RMSE {rmse_tr:.2f}  new RMSE {rmse_new:.2f}")

# P5. cross-validation instead of one split
for d in [3, None]:
    s = cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), X_tr, y_tr, cv=5)
    print("P5 depth", d, "cv mean", round(float(s.mean()), 2), "std", round(float(s.std()), 2))`;

// ---------------------------------------------------------------- snippets + real outputs
// Each snippet ran after the step-1 fruit X, y, the step-2 sizes / prices and
// the step-7 split (X_tr, X_te, y_tr, y_te).
const PY_DATA = `print(len(X), "examples")
print(X[0], "->", y[0])
print(X[6], "->", y[6])
print(sorted(set(y)))`;
const OUT_DATA = `12 examples
[7.0, 7.2] -> apple
[5.8, 7.6] -> lemon
['apple', 'lemon']`;

const PY_LEARN = `def error(w):   # average miss, $1000s
    miss = [abs(w * s - p)
            for s, p in zip(sizes, prices)]
    return sum(miss) / 5

for w in [2.0, 2.5, 2.8, 3.0]:
    print(w, error(w))
ws = [w / 10 for w in range(20, 36)]
best = min(ws, key=error)
print("best w:", best)
print("90 m2 ->", round(best * 90))`;
const OUT_LEARN = `2.0 68.0
2.5 27.0
2.8 4.8
3.0 14.0
best w: 2.8
90 m2 -> 252`;

const PY_TWO = `from sklearn.linear_model import (
    LinearRegression)
from sklearn.neighbors import (
    KNeighborsClassifier)

reg = LinearRegression()
reg.fit([[s] for s in sizes], prices)
print(reg.predict([[90]]).round(1))

clf = KNeighborsClassifier(n_neighbors=1)
clf.fit(X, y)
print(clf.predict([[6.6, 7.9]]))`;
const OUT_TWO = `[252.9]
['lemon']`;

const PY_NN = `import math
new = [6.6, 7.9]
dist = [math.dist(x, new) for x in X]
order = sorted(range(12), key=lambda i: dist[i])
for i in order[:4]:
    print(i, X[i], y[i], round(dist[i], 2))
print("1 nearest:", y[order[0]])`;
const OUT_NN = `11 [6.9, 8.4] lemon 0.58
4 [7.2, 7.8] apple 0.61
10 [6.2, 7.4] lemon 0.64
7 [6.0, 8.2] lemon 0.67
1 nearest: lemon`;

const PY_KNN = `from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X, y)
print(knn.predict([[6.6, 7.9], [7.5, 7.5],
                   [6.0, 7.0], [7.0, 8.8]]))
print(knn.score(X, y))`;
const OUT_KNN = `['lemon' 'apple' 'lemon' 'lemon']
1.0`;

const PY_TREE = `from sklearn.tree import (
    DecisionTreeClassifier, export_text)
tree = DecisionTreeClassifier(max_depth=2,
                              random_state=0)
tree.fit(X, y)
print(export_text(tree,
      feature_names=["width", "height"]))
print(tree.predict([[6.6, 7.9], [7.5, 8.5]]))`;
const OUT_TREE = `|--- width <= 6.60
|   |--- class: lemon
|--- width >  6.60
|   |--- height <= 8.10
|   |   |--- class: apple
|   |--- height >  8.10
|   |   |--- class: lemon

['lemon' 'lemon']`;

const PY_GEN = `from sklearn.neighbors import (
    KNeighborsClassifier)
print(X_tr.shape, X_te.shape)
for k in [1, 9]:
    m = KNeighborsClassifier(n_neighbors=k)
    m.fit(X_tr, y_tr)
    tr = m.score(X_tr, y_tr)
    te = m.score(X_te, y_te)
    print(k, round(tr, 2), round(te, 2))`;
const OUT_GEN = `(100, 2) (900, 2)
1 1.0 0.83
9 0.88 0.88`;

const PY_FIT = `from sklearn.tree import DecisionTreeClassifier
print("depth train test")
for d in [1, 2, 3, 4, 6, 8, None]:
    t = DecisionTreeClassifier(max_depth=d,
                               random_state=0)
    t.fit(X_tr, y_tr)
    print(d, round(t.score(X_tr, y_tr), 2),
          round(t.score(X_te, y_te), 2))`;
const OUT_FIT = `depth train test
1 0.81 0.8
2 0.9 0.87
3 0.9 0.86
4 0.94 0.86
6 0.96 0.81
8 0.99 0.82
None 1.0 0.82`;

const PY_OVER = `import numpy as np
from sklearn.ensemble import RandomForestClassifier
rng = np.random.default_rng(0)
y_rand = rng.permutation(y_tr)    # shuffled: no pattern left
t = DecisionTreeClassifier(random_state=0).fit(X_tr, y_rand)
print("random labels: train", t.score(X_tr, y_rand),
      "test", round(t.score(X_te, y_te), 2))

print("fix                 train  test  gap")
for name, m in [
        ("none (no limit)", DecisionTreeClassifier(random_state=0)),
        ("max_depth=3", DecisionTreeClassifier(max_depth=3, random_state=0)),
        ("min_samples_leaf=5", DecisionTreeClassifier(min_samples_leaf=5, random_state=0)),
        ("forest of 100 trees", RandomForestClassifier(random_state=0))]:
    a = m.fit(X_tr, y_tr).score(X_tr, y_tr)
    b = m.score(X_te, y_te)
    print(f"{name:19} {a:.2f}  {b:.2f}  {a - b:.2f}")

# variance: retrain on 5 other 100-row samples
Xp, yp = make_moons(2000, noise=0.35, random_state=2)
for d in [1, None]:
    preds = []
    for s in range(5):
        i = np.random.default_rng(s).choice(2000, 100, replace=False)
        m = DecisionTreeClassifier(max_depth=d, random_state=0)
        preds.append(m.fit(Xp[i], yp[i]).predict(X_te))
    flip = (np.array(preds).std(axis=0) > 0).mean()
    print("depth", d, "answers change on", f"{flip:.0%}", "of test rows")`;
const OUT_OVER = `random labels: train 1.0 test 0.57
fix                 train  test  gap
none (no limit)     1.00  0.82  0.18
max_depth=3         0.90  0.86  0.04
min_samples_leaf=5  0.90  0.85  0.05
forest of 100 trees 1.00  0.87  0.13
depth 1 answers change on 13% of test rows
depth None answers change on 35% of test rows`;

const PY_PRACTICE = `# P1. nearest neighbour by hand
import math
X = [[7.0, 7.2], [7.4, 7.0], [7.8, 7.6], [6.8, 6.9], [7.2, 7.8], [8.0, 7.4],
     [5.8, 7.6], [6.0, 8.2], [5.6, 7.0], [6.4, 8.6], [6.2, 7.4], [6.9, 8.4]]
y = ["apple"] * 6 + ["lemon"] * 6
q = [6.5, 7.3]
d = [round(math.dist(x, q), 2) for x in X]
i = d.index(min(d))
print("P1 nearest row", i, "distance", d[i], "->", y[i])

# P2. k in kNN: from overfit to underfit
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
Xm, ym = make_moons(1000, noise=0.35, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(Xm, ym, train_size=100, random_state=0)
for k in [1, 5, 15, 50]:
    m = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
    print(f"P2 k={k:<3} train {m.score(X_tr, y_tr):.2f} test {m.score(X_te, y_te):.2f}")

# P3. which models can memorise random labels?
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
y_rand = np.random.default_rng(0).permutation(y_tr)
for name, m in [("tree no limit", DecisionTreeClassifier(random_state=0)),
                ("tree depth 2", DecisionTreeClassifier(max_depth=2, random_state=0)),
                ("logistic", LogisticRegression())]:
    print(f"P3 {name:13} train on random labels {m.fit(X_tr, y_rand).score(X_tr, y_rand):.2f}")

# P4. overfitting in regression: polynomial degree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(1)
x = np.sort(rng.uniform(0, 1, 12)); t = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 12)
xn = np.linspace(0, 1, 200); tn = np.sin(2 * np.pi * xn)
for deg in [1, 3, 9]:
    p = make_pipeline(PolynomialFeatures(deg), LinearRegression()).fit(x[:, None], t)
    rmse_tr = np.sqrt(np.mean((p.predict(x[:, None]) - t) ** 2))
    rmse_new = np.sqrt(np.mean((p.predict(xn[:, None]) - tn) ** 2))
    print(f"P4 degree {deg}: train RMSE {rmse_tr:.2f}  new RMSE {rmse_new:.2f}")

# P5. cross-validation instead of one split
for d in [3, None]:
    s = cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), X_tr, y_tr, cv=5)
    print("P5 depth", d, "cv mean", round(float(s.mean()), 2), "std", round(float(s.std()), 2))`;
const OUT_PRACTICE = `P1 nearest row 10 distance 0.32 -> lemon
P2 k=1   train 1.00 test 0.83
P2 k=5   train 0.90 test 0.89
P2 k=15  train 0.87 test 0.88
P2 k=50  train 0.84 test 0.82
P3 tree no limit train on random labels 1.00
P3 tree depth 2  train on random labels 0.62
P3 logistic      train on random labels 0.55
P4 degree 1: train RMSE 0.47  new RMSE 0.49
P4 degree 3: train RMSE 0.08  new RMSE 0.12
P4 degree 9: train RMSE 0.04  new RMSE 0.39
P5 depth 3 cv mean 0.8 std 0.07
P5 depth None cv mean 0.76 std 0.06`;

const OUT_ZOO = `kNN       0.88 0.88
logistic  0.85 0.84
tree      0.90 0.86
forest    1.00 0.87
SVM       0.88 0.87
boosting  1.00 0.88`;

const PY_MORE = `Xb, yb = make_moons(6000, noise=0.35,
                    random_state=1)
X_new, y_new = Xb[5000:], yb[5000:]   # 1000 test rows
print("rows  logistic  tree  forest")
for n in [20, 100, 1000, 5000]:
    s = [m.fit(Xb[:n], yb[:n]).score(X_new, y_new)
         for m in [LogisticRegression(),
                   DecisionTreeClassifier(random_state=0),
                   RandomForestClassifier(random_state=0)]]
    print(n, *[f"{v:.2f}" for v in s])`;
const OUT_MORE = `rows  logistic  tree  forest
20 0.67 0.53 0.60
100 0.83 0.77 0.86
1000 0.85 0.83 0.87
5000 0.85 0.84 0.88`;

const PY_NEXT = `words = "the cat sat on the mat".split()
pairs = list(zip(words[:-1], words[1:]))
for x, nxt in pairs:
    print(f"X = {x!r:6} -> y = {nxt!r}")
print(len(pairs), "labelled examples, no human labels")`;
const OUT_NEXT = `X = 'the'  -> y = 'cat'
X = 'cat'  -> y = 'sat'
X = 'sat'  -> y = 'on'
X = 'on'   -> y = 'the'
X = 'the'  -> y = 'mat'
5 labelled examples, no human labels`;

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const SL_QA = [
  card('1. What is supervised learning?', 'Learning a mapping from inputs X to known answers y, from labelled examples, so it can predict y for new X. Training makes an error small (step 2). Spam filters, price prediction and fraud scores all work this way.'),
  card('2. Regression or classification?', 'Regression predicts a number (a house price, $252.9k for 90 m², step 3); classification predicts a class (apple or lemon). They use different losses and metrics: MSE or MAE for regression, log loss and accuracy, precision, recall for classification.'),
  card('3. Why hold out a test set?', 'The goal is to do well on data the model has never seen. 1-nearest-neighbour scores 1.00 on its own training rows and 0.83 on new ones (step 7). Split before any fitting, tune on validation or cross-validation, and use the test set once.'),
  card('4. Explain bias and variance.', 'Bias: too simple, wrong the same way every time (underfitting). Variance: too flexible, changes with the sample (overfitting). The unlimited tree changed its answer on 35% of test rows across samples, the depth-1 tree on 13% (step 9). Good models balance the two.'),
  card('5. How do you detect and fix overfitting?', 'Training score far above validation (tree: 1.00 vs 0.82). Fixes: a simpler model or limits (max_depth=3 cut the gap to 0.04), regularisation, averaging (forests), more data, fewer noisy features; check each fix on validation.'),
  card('6. And underfitting?', 'Both scores low and close (depth 1: 0.81 and 0.80). Use a more flexible model, better or more features, less regularisation, or train longer.'),
  card('7. How does k-nearest neighbours work?', 'Store the training rows; to predict, find the k closest and vote (or average). k = 1 memorises (train 1.00, test 0.83, practice 2); larger k smooths. It needs scaled features, and prediction gets slow on big data.'),
  card('8. Decision tree vs random forest?', 'A tree asks yes/no questions chosen to separate the classes; easy to read, but high variance. A forest trains many trees on random parts of the data and features and averages them, which cuts variance (best test score 0.87 in step 9).'),
  card('9. How do you choose a model for a new problem?', 'Start with a simple baseline (logistic or a small tree), then try gradient boosting or a forest for table data; neural networks for images, sound and text. Keep the complex model only if it beats the baseline on validation (step 10).'),
  card('10. More data or a better model?', 'Look at the learning curve: if the validation score still climbs with more rows, more data helps; if it is flat, change the model or features. In step 11, the forest went from 0.60 at 20 rows to 0.87 at 1,000, then 0.88 at 5,000.'),
];

const SL_PRACTICE = [
  card('1. Nearest neighbour by hand', 'New fruit (6.5, 7.3). Using the 12 fruits of step 1, find the closest one and its label. Which other fruit is a close second?'),
  card('2. Choose k', 'kNN on the 100 moon rows with k = 1, 5, 15, 50. Print train and test scores. Which k overfits, which underfits, which is best?'),
  card('3. Who can memorise noise?', 'Fit an unlimited tree, a depth-2 tree and logistic regression on shuffled (random) labels. Which ones reach a high training score, and what does that tell you?'),
  card('4. Overfitting in regression', '12 noisy points from a sine wave. Fit polynomials of degree 1, 3 and 9. Compare the RMSE on the training points with the RMSE on 200 new points.'),
  card('5. Cross-validation, not one split', 'Use 5-fold cross_val_score on the 100 training rows for a tree with max_depth 3 and with no limit. Report mean and spread.'),
  card('6. Say it out loud', 'Explain bias and variance to a friend with the darts picture: where do the darts land for each, and what fixes each one?', 'keep'),
];

// ---------------------------------------------------------------- predicted regions (real)
// scikit-learn's predict() on a 0.1 grid, top row first: 0 = apple / class 0, 1 = lemon / class 1.
// Fruit: width 5.0–8.5, height 6.5–9.0. Moons: x −1.5–2.5, y −1.2–1.8, trained on the 100 X_tr rows.
const FRUIT_K1 = [
  '11111111111111111111111111111111000',
  '11111111111111111111111111111110000',
  '11111111111111111111111111111100000',
  '11111111111111111111111111111000000',
  '11111111111111111111111111110000000',
  '11111111111111111111111111100000000',
  '11111111111111111111111110000000000',
  '11111111111111111111111100000000000',
  '11111111111111111111110000000000000',
  '11111111111111111111000000000000000',
  '11111111111111111000000000000000000',
  '11111111111111110000000000000000000',
  '11111111111111110000000000000000000',
  '11111111111111111000000000000000000',
  '11111111111111111000000000000000000',
  '11111111111111110000000000000000000',
  '11111111111111110000000000000000000',
  '11111111111111110000000000000000000',
  '11111111111111100000000000000000000',
  '11111111111111000000000000000000000',
  '11111111111110000000000000000000000',
  '11111111111100000000000000000000000',
  '11111111111100000000000000000000000',
  '11111111111100000000000000000000000',
  '11111111111100000000000000000000000',
];
const MOON_K1 = [
  '0000000000000000000000000000000000000000',
  '0000000000000000000000000000000000000000',
  '0000000000000000000000000000000000000001',
  '0000000000000000000000000000000000000111',
  '0000000000000000000000000000000000001111',
  '0000000000000000000000000000000000011111',
  '0000000000000000000000000000000111111111',
  '0000000000000000000000000000111111111111',
  '0000000000000000000000000000111111111111',
  '0000000000000000000010000000011111111111',
  '0000000000000000000011000000011111111111',
  '0000000000000000000111000000001111111111',
  '0000000000000000001111000000001111111101',
  '0000000000011111000000000000001111111011',
  '0000000000111111110000000000001111110011',
  '0000000001111111111100000100011111111111',
  '0000000001111111111110000011111111111111',
  '0000000000011111111111000011111111111111',
  '0000000000001111111111111111110000111111',
  '0000000000000111111111111111100000111111',
  '0000000000001111111111111111100001111111',
  '0000000000001111111111111111111111111111',
  '0000000000111111111111111101111111111111',
  '0000000001111111111111111111111111111111',
  '0000000011111111111111111111111111111111',
  '0000000111111111111111111111111111111111',
  '0000000111111111111111111111111111111111',
  '0000001111111111111111111111111111111111',
  '0000001111111111111111111111111111111111',
  '0000001111111111111111111111111111111111',
];
const MOON_K9 = [
  '0000000000000000000000000000000000111111',
  '0000000000000000000000000000000000111111',
  '0000000000000000000000000000000000111111',
  '0000000000000000000000000000000001111111',
  '0000000000000000000000000000000001111111',
  '0000000000000000000000000000000001111111',
  '0000000000000000000000000000000001111111',
  '0000000000000000000000000000000011111111',
  '0000000000000000000000000000000011111111',
  '0000000000000000000000000000000111111111',
  '0000000000000000000000000000001111111111',
  '0000000000000000000000000000011111111111',
  '0000000000000000110000000000111111111111',
  '0000000000000001100000000000111111111111',
  '0000000000000011111110000000111111111111',
  '0000000000000111111110000001111111111111',
  '0000000000000111111110000111111111111111',
  '0000000000001111111111111111111111111111',
  '0000000000001111111111111111111111111111',
  '0000000000011111111111111111111111111111',
  '0000000000111111111111111111111111111111',
  '0000000000111111111111111111111111111111',
  '0000000000111111111111111111111111111111',
  '0000000000111111111111111111111111111111',
  '0000000000111111111111111111111111111111',
  '0000000001111111111111111111111111111111',
  '0000000011111111111111111111111111111111',
  '0000000111111111111111111111111111111111',
  '0000001111111111111111111111111111111111',
  '0000011111111111111111111111111111111111',
];
const MOON_TR: [number, number, number][] = [[-0.2, -0.62, 1], [0.33, 0.74, 0], [0.18, 0.57, 0], [-0.2, 1.11, 0], [1.47, 0.69, 1], [1.38, 0.08, 1], [0.89, -0.69, 1], [2.08, -0.19, 1], [-0.15, 1.06, 0], [0.97, 0.22, 1], [1.67, 0.48, 1], [-0.99, 0.11, 0], [-0.64, 0.88, 0], [2.09, 0.51, 1], [0.02, 1.24, 0], [0.58, 0.68, 1], [0.84, 0.53, 0], [-0.29, 0.98, 0], [-0.28, 1.01, 0], [-0.12, 0.25, 1], [-0.49, 0.43, 0], [0.46, 0.55, 1], [0.14, -0.37, 1], [2.15, 0.08, 1], [0.41, -0.09, 1], [-0.81, 0.27, 0], [1.65, -0.12, 0], [-1.47, 0.27, 0], [0.62, 1.12, 0], [0.61, -0.15, 1], [0.11, -0.51, 1], [1.11, -0.09, 1], [0.95, 0.18, 0], [-0.84, 0.13, 0], [1.99, 0.13, 1], [1.06, 0.07, 0], [2.01, -0.4, 1], [0.57, -0.18, 1], [0.99, -0.2, 1], [-0.22, 0.85, 0], [0.9, 0.69, 0], [1.23, -0.47, 1], [0.01, 1.08, 0], [-0.84, 0.6, 0], [1.43, 0.67, 0], [2.16, 0.24, 1], [-0.0, 0.96, 0], [1.06, -0.54, 1], [-0.66, 1.13, 0], [0.06, 0.31, 1], [0.17, 0.66, 0], [0.41, 0.04, 1], [0.49, 1.05, 0], [0.45, -1.15, 1], [2.17, -0.37, 1], [-0.81, 0.24, 0], [0.23, 1.32, 0], [2.21, 0.37, 0], [1.74, -0.59, 1], [0.4, 0.22, 1], [0.42, -0.31, 1], [1.34, -0.61, 1], [0.35, 0.96, 0], [0.96, 0.23, 0], [1.78, 0.56, 1], [-1.09, 0.53, 0], [0.55, 1.12, 0], [-1.03, 0.64, 0], [1.65, 0.13, 1], [-1.36, -0.4, 0], [1.18, 0.08, 1], [1.12, -0.52, 1], [-0.24, 0.79, 0], [0.65, 0.32, 0], [1.26, 0.26, 0], [-0.03, -0.51, 1], [-0.94, 0.37, 0], [0.18, 0.25, 1], [1.16, -0.5, 0], [-0.59, -0.16, 0], [2.29, 0.33, 1], [1.68, -0.48, 1], [0.75, 0.78, 0], [0.7, -0.27, 1], [0.43, 0.35, 0], [1.12, -0.91, 1], [-1.35, 0.44, 0], [-0.94, 0.26, 0], [0.86, 0.82, 0], [-0.4, 0.36, 1], [-0.28, 1.59, 0], [0.58, -0.81, 1], [-0.33, 1.11, 0], [-0.11, 1.27, 0], [0.84, -0.61, 1], [0.59, -0.21, 1], [-0.39, 0.61, 0], [0.6, 0.34, 0], [1.29, 1.51, 0], [0.39, -0.98, 1]];

// ---------------------------------------------------------------- views
type XY = [number, number];
type PlaneSpec = Parameters<typeof plane>[0];

/** A plane whose background is coloured by the model's prediction on a grid,
 *  plus small dots (r = 3) for many training rows. */
function regions(s: PlaneSpec, grid: string[], cell: number, tones: [Tone, Tone], dots: [number, number, number][] = []): string {
  const u = s.unit ?? 44, uy = s.unitY ?? u, pl = s.padL ?? 18, pad = 18;
  const px = (x: number) => pl + (x - s.x[0]) * u, py = (yv: number) => pad + (s.y[1] - yv) * uy;
  let r = '';
  grid.forEach((line, j) => {
    for (let i = 0; i < line.length;) {
      let k = i;
      while (k < line.length && line[k] === line[i]) k += 1;
      r += `<rect class="pg t-${tones[+line[i]]}" style="stroke:none" shape-rendering="crispEdges" x="${(pl + i * cell * u).toFixed(1)}" y="${(pad + j * cell * uy).toFixed(1)}" width="${((k - i) * cell * u).toFixed(1)}" height="${(cell * uy).toFixed(1)}"/>`;
      i = k;
    }
  });
  const d = dots.map(([x, yv, c]) => `<circle class="pp t-${tones[c]}" cx="${px(x).toFixed(1)}" cy="${py(yv).toFixed(1)}" r="3"/>`).join('');
  return plane(s).replace('role="img">', `role="img">${r}`).replace('</svg>', `${d}</svg>`);
}

/** The 12 fruits on a width (→) / height (↑) plane. */
const fruitSpec = (o: Partial<PlaneSpec> = {}): PlaneSpec => ({
  x: [5, 8.5], y: [6.5, 9], unit: 80, step: 0.5, padL: 26,
  points: FRUIT.map(([w, h, l]) => ({ at: [w, h] as XY, tone: fruitTone(l) })),
  ...o,
});

/** A row of boxes joined by arrows: a flow. */
const chain = (items: { label: string; w: number; tone?: Tone }[], title?: string, gap = 40) => {
  let x = 8;
  const nodes = items.map((it, k) => {
    const n = { id: `n${k}`, x: x + it.w / 2, y: 22, box: it.w, label: it.label, tone: it.tone };
    x += it.w + gap;
    return n;
  });
  return graph({ title, nodes, w: x - gap + 8, h: 44, edges: nodes.slice(1).map((n, k) => ({ from: nodes[k].id, to: n.id, dir: true })) });
};

/** A line chart over named x positions (depth 1, 2, … or 20, 100, … rows). */
function lineChart(o: { cats: string[]; series: { name: string; vals: number[]; tone: Tone; /** Move the end label down (px). */ dy?: number }[]; y: XY; yStep: number; w: number; h: number; xLabel: string; title?: string; caption?: string; mark?: number }): string {
  const L = 40, R = 74, T = 12, B = 38, n = o.cats.length;
  const px = (i: number) => L + 16 + (i * (o.w - L - R - 32)) / (n - 1);
  const py = (v: number) => T + ((o.y[1] - v) / (o.y[1] - o.y[0])) * (o.h - T - B);
  let g = '';
  for (let v = o.y[0]; v <= o.y[1] + 1e-9; v += o.yStep) {
    g += `<line class="grid" x1="${L}" y1="${py(v)}" x2="${o.w - R + 10}" y2="${py(v)}"/><text class="tk" style="text-anchor:end" x="${L - 6}" y="${py(v)}">${v.toFixed(2)}</text>`;
  }
  g += `<line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${o.w - R + 10}" y2="${py(o.y[0])}"/><line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${L}" y2="${T}"/>`;
  o.cats.forEach((c, i) => { g += `<text class="tk" x="${px(i)}" y="${o.h - B + 13}">${c}</text>`; });
  g += `<text class="tk" style="font-weight:600" x="${(L + o.w - R) / 2}" y="${o.h - 8}">${o.xLabel}</text>`;
  if (o.mark !== undefined) g += `<g class="ln t-keep"><line x1="${px(o.mark)}" y1="${T}" x2="${px(o.mark)}" y2="${py(o.y[0])}"/></g>`;
  o.series.forEach((s) => {
    g += `<polyline class="cv t-${s.tone}" points="${s.vals.map((v, i) => `${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(' ')}"/>`;
    s.vals.forEach((v, i) => { g += `<circle class="pp t-${s.tone}" cx="${px(i).toFixed(1)}" cy="${py(v).toFixed(1)}" r="4"/>`; });
    const last = s.vals[n - 1];
    g += `<text class="lb t-${s.tone}" x="${px(n - 1) + 10}" y="${py(last) + (s.dy ?? 0)}">${s.name}</text>`;
  });
  return `<figure class="plane">${o.title ? `<figcaption><b>${o.title}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${o.w} ${o.h}" width="${o.w}" height="${o.h}" role="img">${g}</svg>
    ${o.caption ? `<p class="cap">${o.caption}</p>` : ''}</figure>`;
}

const fruitTable = (o: Partial<Parameters<typeof table>[0]> = {}) =>
  table({ title: 'fruits', sub: '12 labelled examples', cols: ['width', 'height', 'label'], types: ['cm', 'cm', 'answer'],
    rows: FRUIT, lead: (i) => String(i), cellTone: (i, j) => (j === 2 ? fruitTone(FRUIT[i][2]) : ''), ...o });

/** Moons plane: the 100 training rows on top of a model's regions. */
const moonPlane = (grid: string[], title: string, caption: string) => regions(
  { x: [-1.5, 2.5], y: [-1.2, 1.8], unit: 52, step: 0.5, padL: 30, title, caption },
  grid, 0.1, ['keep', 'drop'], MOON_TR);

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '05-supervised-learning',
  code,
  factsTitle: 'The model',
  factsFoot: 'Supervised learning: learn from examples with answers, then answer new ones.',
  steps: [
  {
    label: 'Labelled data',
    title: 'Learning from examples that come with answers',
    kind: 'Concept',
    body: [
      '<strong>Supervised learning</strong> means learning from examples that come with the right answer. You give the computer many pairs: an input, and the answer someone already knows for it. From the pairs it learns a rule, then uses the rule on new inputs that have no answer yet.',
      'Here each example is one fruit. The inputs are two measurements, <strong>width</strong> and <strong>height</strong> in cm: the <strong>features</strong>, called <code>X</code>. The answer, apple or lemon, is the <strong>label</strong>, called <code>y</code>. Apples are about as wide as they are tall; lemons are narrower and taller.',
      'It is called “supervised” because the labels act like a teacher holding the answer key: during training, every guess can be checked against them.',
    ],
    example: { title: 'Read the table', steps: [
      'Row 0: width <code>7.0</code>, height <code>7.2</code> → label <strong>apple</strong> (almost round).',
      'Row 6: width <code>5.8</code>, height <code>7.6</code> → label <strong>lemon</strong> (taller than wide).',
      '12 examples, 2 features each, 2 possible labels.',
      'A new fruit arrives: 6.6 cm wide, 7.9 cm tall, no label. Steps 4 to 6 work out its answer.',
    ] },
    note: { title: 'In AI', text: 'Most AI features you use were trained like this: an email someone marked as spam, a photo tagged “cat”, a payment later found to be fraud. Each one is a labelled example.' },
    plain: [
      { term: 'supervised learning', means: 'Learning a rule from examples whose right answers are already known.', everyday: 'Learning to sort mail by watching someone sort 1,000 letters first.', ai: 'Spam filters, fraud checks, image tagging and price estimates all learn this way.' },
      { term: 'feature (X)', means: 'One measured input about each example; X is the whole table of them.', everyday: 'Width and height of a fruit, read off a ruler.', ai: 'Word counts of an email, pixels of a photo, the amount of a payment.' },
      { term: 'label (y)', means: 'The right answer for an example; y is the list of all answers.', everyday: 'The sticker on the fruit saying “apple”.', ai: 'spam / not spam, the true price, the next word.' },
      { term: 'labelled example', means: 'One row: features plus its label.', everyday: 'A flash card with the question on the front, the answer on the back.', ai: 'Companies pay people to label data because models need many of these.' },
    ],
    lines: span(code, '# 1. labelled', 'y = ["apple"]'),
    facts: [
      { label: 'Examples', value: '12', hint: 'rows' },
      { label: 'Features X', value: 'width, height' },
      { label: 'Label y', value: 'apple · lemon', hot: true },
      { label: 'New fruit', value: '6.6 × 7.9 cm', hint: 'no label' },
    ],
    view: () => row(
      fruitTable({ wave: true, rowTone: (i) => (i === 0 || i === 6 ? 'hot' : ''),
        caption: 'The first two columns are the <strong>features X</strong>; the last is the <strong>label y</strong>.' }),
      col(
        chain([{ label: 'X: width, height', w: 150 }, { label: 'learn a rule', w: 110, tone: 'hot' }, { label: 'y: apple / lemon', w: 150, tone: 'a' }]),
        codeBox(PY_DATA, 'python', 'fruits.py'),
        output(OUT_DATA, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Learn → predict',
    title: 'Learning means making the error small',
    kind: 'Concept',
    body: [
      'Every supervised model works in two phases. <strong>Training</strong>: look at the labelled examples and tune some numbers inside the model until its guesses match the answers as closely as possible. <strong>Prediction</strong>: use the tuned numbers on a new input.',
      'The simplest case: guess a house price as <code>price = w × size</code>. The model has one number to tune, the <strong>weight</strong> <code>w</code>. For each try of <code>w</code> we measure the <strong>error</strong>: how far the guesses are from the real prices, on average.',
      'Training here just tries <code>w</code> = 2.0, 2.1, … 3.5 and keeps the one with the smallest error. Real models tune thousands or billions of numbers, with a smarter search, but the goal is the same.',
    ],
    example: { title: 'Try w = 2.8', steps: [
      'House 1: 2.8 × 50 = 140, real 150 → miss 10.',
      'Houses 2–5: 168 vs 170, 224 vs 230, 280 vs 280, 336 vs 330 → misses 2, 6, 0, 6.',
      'Average miss: (10 + 2 + 6 + 0 + 6) / 5 = <strong>4.8</strong>. No other w is lower.',
      'Prediction: a new 90 m² house → 2.8 × 90 = <strong>252</strong> ($252,000).',
    ] },
    note: { title: 'In AI', text: 'Training an LLM is the same loop at huge scale: billions of weights, an error measured on its guesses, and a method called gradient descent to push the error down.' },
    plain: [
      { term: 'training', means: 'Tuning the model’s numbers so its guesses on the labelled examples get as close as possible to the answers.', everyday: 'Adjusting a recipe after each taste test.', ai: 'The expensive phase: hours to months on GPUs.' },
      { term: 'prediction (inference)', means: 'Using the tuned model on a new input to get an answer.', everyday: 'Cooking the final recipe for guests.', ai: 'What runs each time you send a message to a chatbot.' },
      { term: 'weight (w)', means: 'A number inside the model that training tunes.', everyday: '“2.8” in “a house costs about $2,800 per m²”.', ai: 'An LLM has billions of them.' },
      { term: 'error (loss)', means: 'One number that says how wrong the guesses are; training makes it small.', everyday: 'Your average miss when guessing people’s ages.', ai: 'Every training run is watched through its loss going down.' },
    ],
    lines: span(code, '# 2. learning', 'best = min'),
    facts: [
      { label: 'Tries of w', value: '16', hint: '2.0 … 3.5' },
      { label: 'Best w', value: '2.8', hot: true },
      { label: 'Avg miss', value: '4.8', hint: '$1000s' },
      { label: '90 m² →', value: '252' },
    ],
    view: () => col(
      chain([{ label: '5 houses + prices', w: 160 }, { label: 'try w, measure error', w: 170, tone: 'hot' }, { label: 'keep w = 2.8', w: 120, tone: 'keep' }], '1 · training: learn from answers'),
      chain([{ label: 'new house: 90 m²', w: 160 }, { label: 'price = 2.8 × size', w: 170, tone: 'keep' }, { label: '252', w: 120, tone: 'a' }], '2 · prediction: answer something new'),
      row(
        plane({ x: [0, 140], y: [0, 400], unit: 1.5, unitY: 0.42, step: 20, stepY: 100, padL: 30, title: 'size m² (→) vs price $1000s (↑)',
          paths: [
            { pts: [[0, 0], [140, 280]], tone: 'drop', dash: true, thin: true },
            { pts: [[0, 0], [140, 350]], tone: 'b', dash: true, thin: true },
            { pts: [[0, 0], [140, 392]], tone: 'keep' },
          ],
          points: SIZES.map((s, i) => ({ at: [s, PRICES[i]] as XY, tone: 'a' as Tone })),
          caption: 'Dashed: w = 2.0, 2.5. Green: <strong>2.8</strong>.' }),
        codeBox(PY_LEARN, 'python', 'learn.py'),
        output(OUT_LEARN, { title: 'Output', tone: (i) => (i === 2 || i === 4 ? 'keep' : i === 5 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Two kinds',
    title: 'Regression gives a number, classification gives a class',
    kind: 'Concept',
    body: [
      'Supervised tasks come in two kinds, decided by the label. If the label is a <strong>number</strong> on a scale (a price, a temperature, minutes of delivery time), the task is <strong>regression</strong>. If the label is one of a fixed set of <strong>classes</strong> (apple / lemon, spam / not spam), it is <strong>classification</strong>.',
      'The code is almost the same: <code>LinearRegression</code> draws the best straight line through the houses and reads the price off it; <code>KNeighborsClassifier</code> says which class the new fruit belongs to. Both use <code>fit</code> and <code>predict</code>, as in the Scikit-learn lesson.',
      'The kind decides how you measure the error: for regression, how far off the number is; for classification, how many answers are wrong. The Regression & Classification lesson goes deep into both.',
    ],
    example: { steps: [
      'House 90 m²: the line says <strong>252.9</strong> ($1000s). Any value is possible, like 252.9 or 253.4.',
      'Fruit 6.6 × 7.9: the classifier says <strong>lemon</strong>. Only “apple” or “lemon” are possible.',
      'Quick test: could the answer be “halfway between”? Yes → regression. No → classification.',
    ] },
    note: { title: 'In AI', text: 'An LLM choosing its next word is classification with about 100,000 classes: one per word piece in its vocabulary.' },
    plain: [
      { term: 'regression', means: 'Predicting a number on a scale.', everyday: 'Guessing how many minutes a delivery will take.', ai: 'Price estimates, demand forecasts, a score from 0 to 1.' },
      { term: 'classification', means: 'Predicting one class from a fixed list.', everyday: 'Sorting laundry into whites and colours.', ai: 'Spam filters, image labels, sentiment, the next word.' },
      { term: 'class', means: 'One of the allowed answers in a classification task.', everyday: 'The bins at a recycling point: paper, glass, plastic.', ai: 'Two classes is “binary”; more is “multi-class”.' },
    ],
    lines: span(code, '# 3. regression', 'reg.predict'),
    facts: [
      { label: 'Regression', value: '252.9', hint: 'a number' },
      { label: 'Classification', value: 'lemon', hint: 'a class', hot: true },
      { label: 'Line', value: '2.62 × size + 17.5' },
    ],
    view: () => row(
      plane({ x: [0, 140], y: [0, 400], unit: 1.5, unitY: 0.42, step: 20, stepY: 100, padL: 30, title: 'regression: price ($1000s)',
        paths: [{ pts: [[40, 2.61585366 * 40 + 17.5], [135, 2.61585366 * 135 + 17.5]], tone: 'keep' }],
        points: [...SIZES.map((s, i) => ({ at: [s, PRICES[i]] as XY, tone: 'a' as Tone })),
          { at: [90, 252.9], tone: 'hot', label: '90 m² → 252.9', side: 'left', lift: 14 }],
        caption: 'The label is a <strong>number</strong>.' }),
      plane(fruitSpec({ unit: 60, title: 'classification: a class',
        points: [...FRUIT.map(([w, h, l]) => ({ at: [w, h] as XY, tone: fruitTone(l) })), { at: NEW, tone: 'hot', label: 'lemon', side: 'above' }],
        caption: 'The label is a <strong>class</strong>.' })),
      col(
        codeBox(PY_TWO, 'python', 'two_kinds.py'),
        output(OUT_TWO, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : 'a') }),
      ),
    ),
  },
  {
    label: 'Nearest neighbour',
    title: 'A model by hand: copy the nearest example',
    kind: 'Step',
    body: [
      'The simplest classifier there is: to label a new fruit, find the training fruit that is <strong>closest</strong> to it and copy that fruit’s label. This is <strong>nearest neighbour</strong>. Its “training” is just storing the table.',
      '“Closest” means the straight-line <strong>distance</strong> on the plane: √((width difference)² + (height difference)²). <code>math.dist</code> does exactly this.',
      'The new fruit (6.6, 7.9) is 0.58 cm from fruit 11, a lemon, so the answer is lemon. Asking the <strong>3</strong> nearest and taking a vote (k = 3) is safer: lemon, apple, lemon → still lemon, 2 votes to 1.',
    ],
    example: { title: 'Distance to fruit 11 (6.9, 8.4)', steps: [
      'Width difference 6.9 − 6.6 = 0.3; height difference 8.4 − 7.9 = 0.5.',
      '√(0.3² + 0.5²) = √(0.09 + 0.25) = √0.34 ≈ <strong>0.58</strong>.',
      'Fruit 4 (7.2, 7.8): √(0.6² + 0.1²) = √0.37 ≈ 0.61, a little further.',
      'Sort all 12 distances: the smallest is fruit 11 → <strong>lemon</strong>.',
    ] },
    note: { title: 'In AI', text: 'The same “find the nearest stored examples” idea powers vector search in RAG: the question’s embedding is compared with every document’s embedding.' },
    plain: [
      { term: 'nearest neighbour (kNN)', means: 'Label a new point with the label of the closest stored example(s); k is how many you ask.', everyday: 'Not sure if a mushroom is safe? Find the most similar one in the guidebook.', ai: 'A strong, simple baseline, and the idea behind vector search.' },
      { term: 'distance √(a² + b²)', means: 'Straight-line length between two points, from the width difference a and height difference b; √ is the square root.', everyday: 'Walking 3 m east and 4 m north puts you √(9 + 16) = 5 m away.', ai: 'Distance between feature rows or embeddings says how similar they are.' },
      { term: 'vote (k = 3)', means: 'Ask the 3 nearest examples and take the label most of them have.', everyday: 'Asking three friends for directions and going with the majority.', ai: 'A bigger k smooths out single odd or mislabelled examples.' },
    ],
    lines: span(code, '# 4. nearest', "nearest([6.6, 7.9])"),
    facts: [
      { label: 'Nearest', value: 'fruit 11 · 0.58', hint: 'lemon', hot: true },
      { label: '2nd', value: 'fruit 4 · 0.61', hint: 'apple' },
      { label: 'k = 3 vote', value: 'lemon 2 : 1' },
    ],
    view: () => {
      const near: [number, string][] = [[11, '0.58'], [4, '0.61'], [10, '0.64']];
      return row(
        plane(fruitSpec({ title: 'the new fruit and its 3 nearest',
          paths: near.map(([i]) => ({ pts: [NEW, [FRUIT[i][0], FRUIT[i][1]]] as XY[], tone: 'hot' as Tone, dash: true, thin: true })),
          points: [
            ...FRUIT.map(([w, h, l], i) => {
              const nb = near.find(([k]) => k === i);
              return { at: [w, h] as XY, tone: fruitTone(l), label: nb ? `#${i} · ${nb[1]}` : undefined, side: (i === 10 ? 'left' : 'right') as 'left' | 'right' };
            }),
            { at: NEW, tone: 'hot', label: 'new', side: 'below' },
          ],
          caption: 'Dashed: distance to the 3 nearest. Teal = apple, amber = lemon.' })),
        col(
          codeBox(PY_NN, 'python', 'nearest.py'),
          output(OUT_NN, { title: 'Output', tone: (i) => (i === 0 || i === 4 ? 'a' : i === 1 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'Boundary',
    title: 'The decision boundary: an answer for every spot',
    kind: 'Concept',
    body: [
      'A trained model can answer for <strong>any</strong> point, not only the 12 it saw. Ask it about every spot on the plane and colour the spot by the answer: you get the model’s map. The border where the colour changes is the <strong>decision boundary</strong>.',
      'The picture shows exactly that: scikit-learn’s nearest-neighbour model was asked about a grid of points every 0.1 cm. Teal spots are predicted apple, amber spots lemon. The boundary bends around the examples, because each spot just copies its closest fruit.',
      'Different models draw different shapes: a straight line (logistic regression), boxes (a tree, next step), smooth curves (SVM). Seeing the boundary is the fastest way to understand what a model learned.',
    ],
    example: { title: 'Read the map', steps: [
      '(6.6, 7.9), the new fruit: amber region → <strong>lemon</strong>.',
      '(7.5, 7.5): deep in the teal region → <strong>apple</strong>.',
      '(6.0, 7.0) → lemon; (7.0, 8.8), tall → lemon.',
      'On the 12 training fruits it scores 1.0: each point is its own nearest neighbour.',
    ] },
    note: { title: 'In AI', text: 'With 2 features you can draw the boundary. Real models have hundreds of features, so the boundary lives in a space you cannot draw, but it is the same idea.' },
    plain: [
      { term: 'decision boundary', means: 'The border between areas where the model gives different answers.', everyday: 'A border on a map between two countries.', ai: 'Its shape shows whether a model is too simple, too wiggly, or about right.' },
      { term: 'grid of predictions', means: 'Asking the model about many evenly spaced points to draw its map.', everyday: 'Testing a wall with a stud finder every 10 cm.', ai: 'A standard way to picture a classifier in 2D.' },
    ],
    lines: span(code, '# 5. decision', 'knn.predict'),
    facts: [
      { label: 'Grid', value: '35 × 25 spots', hint: 'every 0.1 cm' },
      { label: '(6.6, 7.9)', value: 'lemon', hot: true },
      { label: '(7.5, 7.5)', value: 'apple' },
      { label: 'Train score', value: '1.0' },
    ],
    view: () => row(
      regions(fruitSpec({ title: 'k = 1: what the model answers everywhere',
        points: [
          ...FRUIT.map(([w, h, l]) => ({ at: [w, h] as XY, tone: fruitTone(l) })),
          { at: NEW, tone: 'hot', label: 'new', side: 'left' },
          { at: [7.5, 7.5], tone: 'hot', label: '(7.5, 7.5)', side: 'below' },
          { at: [6.0, 7.0], tone: 'hot', label: '(6.0, 7.0)', side: 'below' },
          { at: [7.0, 8.8], tone: 'hot', label: '(7.0, 8.8)', side: 'right' },
        ],
        caption: 'Teal area = predicted apple, amber area = predicted lemon. Blue dots: the 4 questions.' }), FRUIT_K1, 0.1, ['keep', 'a']),
      col(
        codeBox(PY_KNN, 'python', 'boundary.py'),
        output(OUT_KNN, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : 'keep') }),
      ),
    ),
  },
  {
    label: 'Tree',
    title: 'A decision tree: learned if / else rules',
    kind: 'Step',
    body: [
      'A <strong>decision tree</strong> learns a few yes / no questions about the features, asked one after another. Training picks each question (which feature, which cut-off) so that the groups it makes are as pure as possible: all apples on one side, all lemons on the other.',
      'Here the first question is <code>width ≤ 6.6?</code> Yes → lemon. No → ask <code>height ≤ 8.1?</code> Yes → apple, no → lemon. <code>max_depth=2</code> allows at most 2 questions in a row.',
      'On the plane, each question is a straight cut, so the tree’s map is made of <strong>boxes</strong>. A big plus: a person can read the rules and check them.',
    ],
    example: { title: 'Follow the rules', steps: [
      'New fruit (6.6, 7.9): is width ≤ 6.6? 6.6 ≤ 6.6, yes → <strong>lemon</strong>.',
      'Fruit (7.5, 8.5): width ≤ 6.6? No. Height ≤ 8.1? No → <strong>lemon</strong> (a tall one).',
      'Fruit 4 (7.2, 7.8): no, then yes → apple. All 12 training fruits come out right.',
    ] },
    note: { title: 'In AI', text: 'Single trees are easy to read but shaky. Forests and gradient boosting (step 10) combine hundreds of trees and are the top choice for table data.' },
    plain: [
      { term: 'decision tree', means: 'A model made of yes / no questions about features; each answer leads to another question or a final label.', everyday: 'A “which plant is this?” flow chart in a field guide.', ai: 'Loan and fraud rules that must be explained often start as trees.' },
      { term: 'split (cut-off)', means: 'One question such as width ≤ 6.6, chosen in training to separate the classes best.', everyday: '“Shorter than 1.2 m? Then the child ticket.”', ai: 'Each split is a straight cut through the feature space.' },
      { term: 'leaf', means: 'An end of the tree, where a label is given.', everyday: 'The last box of the flow chart: “It is a lemon.”', ai: 'export_text prints every path from the top to a leaf.' },
      { term: 'max_depth', means: 'The most questions allowed in a row.', everyday: 'A game of 20 questions, but only 2 allowed.', ai: 'The main knob that stops a tree from memorising (step 8).' },
    ],
    lines: span(code, '# 6. a decision tree', 'random_state=0).fit(X, y)'),
    facts: [
      { label: 'Question 1', value: 'width ≤ 6.6', hot: true },
      { label: 'Question 2', value: 'height ≤ 8.1' },
      { label: 'Leaves', value: '3' },
      { label: 'New fruit', value: 'lemon' },
    ],
    view: () => row(
      graph({ w: 250, h: 226, title: 'the learned tree', nodes: [
        { id: 'r', x: 125, y: 24, box: 140, label: 'width ≤ 6.6 ?', tone: 'hot' },
        { id: 'l1', x: 50, y: 110, box: 76, label: 'lemon', tone: 'a', sub: '5 lemons' },
        { id: 'h', x: 172, y: 110, box: 140, label: 'height ≤ 8.1 ?', tone: 'hot' },
        { id: 'l2', x: 125, y: 186, box: 76, label: 'apple', tone: 'keep', sub: '6 apples' },
        { id: 'l3', x: 210, y: 186, box: 76, label: 'lemon', tone: 'a', sub: '1 lemon' },
      ], edges: [
        { from: 'r', to: 'l1', dir: true, label: 'yes' }, { from: 'r', to: 'h', dir: true, label: 'no' },
        { from: 'h', to: 'l2', dir: true, label: 'yes' }, { from: 'h', to: 'l3', dir: true, label: 'no' },
      ] }),
      plane(fruitSpec({ unit: 64, title: 'the same rules as boxes',
        polys: [
          { pts: [[5, 6.5], [6.6, 6.5], [6.6, 9], [5, 9]], tone: 'a' },
          { pts: [[6.6, 6.5], [8.5, 6.5], [8.5, 8.1], [6.6, 8.1]], tone: 'keep' },
          { pts: [[6.6, 8.1], [8.5, 8.1], [8.5, 9], [6.6, 9]], tone: 'a' },
        ],
        points: [...FRUIT.map(([w, h, l]) => ({ at: [w, h] as XY, tone: fruitTone(l) })), { at: NEW, tone: 'hot', label: 'new', side: 'left' }],
        caption: 'Cut at width 6.6, then at height 8.1.' })),
      col(
        codeBox(PY_TREE, 'python', 'tree.py'),
        output(OUT_TREE, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'hot' : i === 1 || i === 6 ? 'a' : i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'New data',
    title: 'Generalization: the real test is data it never saw',
    kind: 'Concept',
    body: [
      'A model is only useful if it works on <strong>new</strong> inputs. Doing well on new data is called <strong>generalization</strong>. So we keep some labelled rows hidden from training and score the model on them: the <strong>test set</strong>.',
      'A bigger data set makes this visible: 1,000 points of two curved, overlapping classes (<code>make_moons</code>, with noise). The model trains on 100 and is tested on the other 900.',
      'With k = 1, every training point is its own nearest neighbour, so the training score is a perfect 1.0. But its map is full of small islands around single noisy points, and on new data it drops to 0.83. With k = 9 (a vote of 9) the map is smoother: 0.88 on training and 0.88 on new data.',
    ],
    example: { steps: [
      'k = 1: train 1.00, test 0.83 → a gap of 0.17. It memorised the noise.',
      'k = 9: train 0.88, test 0.88 → no gap. What it learned holds on new data.',
      'So a training score alone says almost nothing. Always quote the test score.',
    ] },
    note: { title: 'Watch out', text: 'A model scored on its own training data looks better than it is. The Model Evaluation lesson covers test sets and cross-validation in depth.' },
    plain: [
      { term: 'generalization', means: 'How well a model does on new data it was not trained on.', everyday: 'A student who understood the topic, not just last year’s paper.', ai: 'The only score that predicts how a model will do for real users.' },
      { term: 'training set / test set', means: 'Rows used to fit the model, and labelled rows kept back to check it.', everyday: 'Practice questions vs the real exam.', ai: 'Every honest accuracy number comes from a test set.' },
      { term: 'noise', means: 'Random scatter in the data that no rule can predict.', everyday: 'Two apples of the same size, one sour and one sweet.', ai: 'Mislabelled or unlucky rows exist in every real data set.' },
    ],
    lines: span(code, '# 7. the real test', 'm.score(X_tr'),
    facts: [
      { label: 'Train / test', value: '100 / 900 rows' },
      { label: 'k = 1', value: '1.00 → 0.83', hint: 'train → test', hot: true },
      { label: 'k = 9', value: '0.88 → 0.88' },
    ],
    view: () => row(
      moonPlane(MOON_K1, 'k = 1: train 1.00, test 0.83', 'Islands: it memorised noise.'),
      moonPlane(MOON_K9, 'k = 9: train 0.88, test 0.88', 'Smooth: it holds on new data.'),
      col(
        codeBox(PY_GEN, 'python', 'generalize.py'),
        output(OUT_GEN, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Over / underfit',
    title: 'Underfitting and overfitting',
    kind: 'Concept',
    body: [
      'A model can fail in two opposite ways. <strong>Underfitting</strong>: it is too simple to catch the pattern, so it is poor on both training and test data. <strong>Overfitting</strong>: it is so flexible that it learns the noise of the training rows too, so it is great on training and worse on new data.',
      'The chart grows a decision tree on the 100 moon rows, allowing more questions each time. At depth 1 (one question) both scores are low: underfit. At depth 2 the test score peaks at 0.87. From there the training score climbs to 1.00 while the test score <strong>falls</strong> to 0.82: overfit.',
      'The sweet spot is where the <strong>test</strong> score is highest. Finding it (depth, k, and other settings) is the job of the Hyperparameter Tuning lesson.',
    ],
    example: { title: 'Read the chart', steps: [
      'Depth 1: train 0.81, test 0.80 → both low → <strong>underfit</strong>.',
      'Depth 2: train 0.90, test <strong>0.87</strong> → the best test score.',
      'No limit: train 1.00, test 0.82 → gap 0.18 → <strong>overfit</strong>.',
    ] },
    note: { title: 'Rule of thumb', text: 'Train low and test low: use a more flexible model or better features. Train high and test much lower: simplify, regularise, or get more data.' },
    plain: [
      { term: 'underfitting', means: 'The model is too simple for the pattern, so it does badly everywhere.', everyday: 'Guessing every house costs the average price.', ai: 'A straight line on curved data; a tiny model on a hard task.' },
      { term: 'overfitting', means: 'The model learns the training rows, noise included, and does worse on new data.', everyday: 'Memorising answers to last year’s exam word for word.', ai: 'The classic sign: training score far above the test score.' },
      { term: 'depth / flexibility', means: 'How complicated a shape the model is allowed to learn.', everyday: 'Drawing a border with 1 ruler cut vs 40 tiny cuts.', ai: 'More flexibility needs more data to stay honest.' },
    ],
    lines: span(code, '# 8. underfit', 't.fit(X_tr, y_tr)'),
    facts: [
      { label: 'Depth 1', value: '0.81 / 0.80', hint: 'underfit' },
      { label: 'Depth 2', value: '0.90 / 0.87', hint: 'best test', hot: true },
      { label: 'No limit', value: '1.00 / 0.82', hint: 'overfit' },
    ],
    view: () => row(
      lineChart({ w: 420, h: 280, title: 'tree depth vs score (train and test)', xLabel: 'max_depth (more questions →)',
        cats: ['1', '2', '3', '4', '6', '8', 'none'], y: [0.75, 1], yStep: 0.05, mark: 1,
        series: [
          { name: 'train', vals: [0.81, 0.9, 0.9, 0.94, 0.96, 0.99, 1.0], tone: 'a' },
          { name: 'test', vals: [0.8, 0.87, 0.86, 0.86, 0.81, 0.82, 0.82], tone: 'keep' },
        ],
        caption: 'Left of the dashed line: underfit. Right: the gap grows, overfit. The y axis starts at 0.75.' }),
      col(
        codeBox(PY_FIT, 'python', 'depth.py'),
        output(OUT_FIT, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : i === 7 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Overfitting up close',
    title: 'Overfitting up close: memorising, variance, and the fixes',
    kind: 'Step',
    body: [
      'What does overfitting really mean? Shuffle the 100 training labels so that no pattern is left, then grow a tree with no limit. It still scores <strong>1.00</strong> on training: it has <strong>memorised</strong> every row, noise included. On test rows it scores <strong>0.57</strong>, close to a coin flip. A perfect training score proves nothing.',
      'Two words interviewers use. <strong>Bias</strong>: the model is too simple, so it is wrong in the same way whatever data it sees (underfitting). <strong>Variance</strong>: the model is so flexible that it changes a lot with the training sample (overfitting). Retrain on 5 other samples of 100 rows: the depth-1 tree changes its answer on 13% of test rows, the unlimited tree on <strong>35%</strong>.',
      'The fixes all cut variance. Limit the model (<code>max_depth=3</code>: gap 0.18 → <strong>0.04</strong>, test 0.86), ask for more rows per leaf (<code>min_samples_leaf=5</code>), average many models (a forest: best test score, <strong>0.87</strong>), or get more data (step 11). Judge every fix by the validation or test score, not by the training score: a forest always scores about 1.00 on its own training rows.',
    ],
    example: { title: 'Spot it on a real project', steps: [
      'Look at the training score and the validation score side by side, never one alone.',
      'Train high, validation much lower (1.00 vs 0.82) → overfitting, high variance.',
      'Both low and close (0.81 vs 0.80 at depth 1) → underfitting, high bias.',
      'Pick the fix that raises the validation score; confirm on the test set once.',
    ] },
    note: { title: 'Interview', text: 'Asked “how do you know you are overfitting?”, answer with the gap: training score high, validation score clearly lower, and a learning curve where more data still helps. Then name two fixes and how you would check them.' },
    plain: [
      { term: 'memorising', means: 'Storing the training rows’ answers instead of a rule that works on new rows.', everyday: 'Learning the exam answers by heart without understanding.', ai: 'Possible even with random labels: train 1.00, test 0.57.' },
      { term: 'bias', means: 'Error from a model too simple for the pattern; it misses in the same way every time.', everyday: 'A ruler that always reads 2 cm short.', ai: 'High bias = underfitting: more features or a more flexible model.' },
      { term: 'variance', means: 'Error from a model that changes a lot with the training sample.', everyday: 'A friend whose restaurant advice depends on yesterday’s meal.', ai: 'High variance = overfitting: limit, regularise, average, or add data.' },
      { term: 'regularisation', means: 'Any limit or penalty that stops a model from fitting noise.', everyday: 'A word limit that forces a summary to keep only the main points.', ai: 'max_depth, min_samples_leaf, L2 / weight decay, dropout.' },
    ],
    lines: span(code, '# 9. overfitting up close', 'RandomForestClassifier()'),
    facts: [
      { label: 'Random labels', value: '1.00 / 0.57', hint: 'train / test' },
      { label: 'Answers change', value: '13% vs 35%', hint: 'depth 1 vs no limit' },
      { label: 'max_depth=3 gap', value: '0.04', hint: 'from 0.18', hot: true },
      { label: 'Forest test', value: '0.87' },
    ],
    view: () => row(
      table({ title: 'the fixes, same 100 rows', sub: '900 test rows', cols: ['train', 'test', 'gap'], rows: [
        ['1.00', '0.82', '0.18'], ['0.90', '0.86', '0.04'], ['0.90', '0.85', '0.05'], ['1.00', '0.87', '0.13'],
      ], lead: (i) => ['no limit', 'max_depth=3', 'min_samples_leaf=5', 'forest of 100 trees'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : ''),
        caption: 'The forest’s gap is still large, yet its test score is the best: judge by the test or validation score.' }),
      col(codeBox(PY_OVER, 'python', 'overfit.py'), output(OUT_OVER, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Model zoo',
    title: 'The model zoo: which model, when',
    kind: 'Concept',
    body: [
      'There is no single best model. Each family draws its boundary in its own way, and each has a place where it shines. The table runs six classic ones on the same 100 moon rows and the same 900 test rows.',
      'On this small, curved data set the scores are close (0.84 to 0.88). The straight-line logistic regression is lowest because the classes are curved. Forest and boosting score 1.00 on training but not on the test: flexible models need care (step 8).',
      'A practical habit: start with a simple <strong>baseline</strong> (logistic or a small tree), then try a forest or gradient boosting. Keep the complex model only if it beats the baseline on the test set.',
    ],
    example: { title: 'Pick for a task', steps: [
      'A table of customers, need the best score → <strong>gradient boosting</strong> (XGBoost, LightGBM) or a forest.',
      'A bank must explain every refusal → <strong>logistic regression</strong> or a small <strong>tree</strong>.',
      'Images, sound, long text → none of these: neural networks (Section 06).',
    ] },
    note: { title: 'In AI', text: 'Gradient boosting still wins most competitions on table data; neural networks win on images, audio and text. XGBoost is not installed here, so scikit-learn’s own GradientBoostingClassifier stands in.' },
    plain: [
      { term: 'random forest', means: 'Many trees, each trained on a random part of the data; they vote.', everyday: 'Asking 100 people and taking the majority, not trusting one.', ai: 'A strong default for table data that needs little tuning.' },
      { term: 'gradient boosting', means: 'Trees built one after another, each fixing the mistakes of the ones before.', everyday: 'A team where each new member works only on what is still wrong.', ai: 'XGBoost and LightGBM: fraud, credit risk, ranking.' },
      { term: 'SVM', means: 'Support vector machine: finds the boundary with the widest gap between the classes.', everyday: 'Drawing the road between two villages as wide as it can be.', ai: 'Good on small, clean data sets; was the top text classifier before deep learning.' },
      { term: 'baseline', means: 'A simple first model whose score every fancier model must beat.', everyday: 'Your time with your old shoes, before testing new ones.', ai: 'Without one you cannot tell if a big model helps at all.' },
    ],
    lines: span(code, '# 10. the model zoo', 'm.fit(X_tr, y_tr).score'),
    facts: [
      { label: 'Best test', value: 'SVM · boosting · kNN', hint: '0.87–0.88' },
      { label: 'Lowest', value: 'logistic 0.84', hint: 'straight line' },
      { label: 'Spread', value: '0.04', hot: true },
    ],
    view: () => {
      const zoo: [string, string, string, string, string][] = [
        ['kNN', 'votes of the nearest rows', 'small data, few features', '0.88', '0.88'],
        ['logistic', 'one straight line', 'a baseline you can explain', '0.85', '0.84'],
        ['tree', 'if / else questions', 'rules people must read', '0.90', '0.86'],
        ['forest', '100 trees vote', 'strong default for tables', '1.00', '0.87'],
        ['SVM', 'widest-gap boundary', 'small, clean data', '0.88', '0.87'],
        ['boosting', 'trees fix earlier mistakes', 'best score on tables', '1.00', '0.88'],
      ];
      return col(
        row(
          table({ title: 'six models, same 100 training rows', sub: 'scores: share right', cols: ['model', 'how it decides', 'use it when', 'train', 'test'],
            rows: zoo, wave: true, colTone: (j) => (j === 4 ? 'hot' : ''), rowTone: (i) => (i === 5 ? 'keep' : '') }),
          output(OUT_ZOO, { title: 'zoo.py · name, train, test', tone: (i) => (i === 1 ? 'drop' : i === 5 ? 'keep' : '') }),
        ),
        callout('Close scores: on small data, <strong>which</strong> model matters less than good features and enough rows.'),
      );
    },
  },
  {
    label: 'More data',
    title: 'More data or a better model?',
    kind: 'Why it matters',
    body: [
      'A common question: should I collect more labelled data, or try a cleverer model? Run both and look. Here three models train on 20, 100, 1,000 and 5,000 moon rows and are tested on the same 1,000 new rows.',
      'The flexible models (tree, forest) keep improving with more data: the forest goes 0.60 → 0.88. The straight-line logistic regression stops at <strong>0.85</strong>, because no amount of data can make a straight line bend. And nothing passes about 0.88: that is the limit set by the noise itself.',
      'So: if a simple model has stopped improving, a more flexible model helps. If a flexible model overfits, more data helps. With very little data (20 rows), every model is weak.',
    ],
    example: { title: 'Read the chart', steps: [
      '20 rows: logistic 0.67, tree 0.53, forest 0.60 → too little data for anyone.',
      '100 → 5,000 rows: forest 0.86 → 0.88, tree 0.77 → 0.84.',
      'Logistic: 0.83 → 0.85 → 0.85 → 0.85. Flat: the model, not the data, is the limit.',
    ] },
    note: { title: 'In AI', text: 'This is why LLMs got better by growing data and model size together: a bigger model needs more data to use its extra flexibility.' },
    plain: [
      { term: 'learning curve', means: 'A chart of the test score as the number of training rows grows.', everyday: 'Your typing speed after 1, 10 and 100 hours of practice.', ai: 'Tells you whether to spend money on labelling or on modelling.' },
      { term: 'ceiling (noise limit)', means: 'The best score any model can reach, because some rows are truly ambiguous.', everyday: 'No weather forecast is 100% right a week ahead.', ai: 'Chasing past it only leads to overfitting.' },
    ],
    lines: span(code, '# 11. more data', 'LogisticRegression().fit(Xb'),
    facts: [
      { label: 'Forest', value: '0.60 → 0.88', hint: '20 → 5000 rows', hot: true },
      { label: 'Tree', value: '0.53 → 0.84' },
      { label: 'Logistic', value: 'stuck at 0.85' },
    ],
    view: () => row(
      lineChart({ w: 360, h: 270, title: 'test score vs training rows', xLabel: 'training rows', cats: ['20', '100', '1000', '5000'], y: [0.5, 0.9], yStep: 0.1,
        series: [
          { name: 'logistic', vals: [0.67, 0.83, 0.85, 0.85], tone: 'b', dy: -6 },
          { name: 'tree', vals: [0.53, 0.77, 0.83, 0.84], tone: 'a', dy: 8 },
          { name: 'forest', vals: [0.6, 0.86, 0.87, 0.88], tone: 'keep', dy: -6 },
        ],
        caption: 'Tested on the same 1,000 new rows. The y axis starts at 0.50.' }),
      col(
        codeBox(PY_MORE, 'python', 'more_data.py'),
        output(OUT_MORE, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'In products',
    title: 'Where supervised learning runs in AI products',
    kind: 'Why it matters',
    body: [
      'Supervised learning is everywhere, and the hard part is usually the <strong>labels</strong>: where do the right answers come from? Spam labels come from people clicking “report spam”. Fraud labels arrive weeks later, when a customer disputes a payment.',
      'LLMs use a clever trick: in plain text the next word <strong>is</strong> the label. Every position in a sentence becomes one example: the words so far are X, the next word is y. So billions of web pages turn into labelled data with no human labelling.',
      '<strong>Fine-tuning</strong> an LLM is supervised learning too: you show it example prompts with the answers you want, and it learns to predict those answers word by word. (The Deep Learning and LLM sections build this; nothing here trains an LLM.)',
    ],
    example: { title: 'Text → labelled pairs', steps: [
      '“the cat sat on the mat” has 6 words.',
      'Pair each word with the next one: (the → cat), (cat → sat), (sat → on), (on → the), (the → mat).',
      '6 words give <strong>5</strong> labelled examples. Real LLMs use all the words so far as X, not just one.',
    ] },
    note: { title: 'In AI', text: 'When you build an AI product, ask first: what is X, what is y, and where will thousands of correct y’s come from? That answer decides most of the project.' },
    plain: [
      { term: 'next-token prediction', means: 'The task LLMs are trained on: given the text so far, predict the next word piece.', everyday: 'Finishing a friend’s sentence: “Once upon a …”.', ai: 'The supervised task behind GPT, Claude and other chat models.' },
      { term: 'fine-tuning', means: 'Training an already-trained model a little more on your own labelled examples.', everyday: 'A trained cook learning one restaurant’s menu.', ai: 'Teaches an LLM a tone, a format, or a company’s support answers.' },
      { term: 'label source', means: 'Where the right answers in a data set come from.', everyday: 'Exam answers from the teacher’s key, not from the pupils.', ai: 'User clicks, later outcomes, paid labellers, or the text itself.' },
    ],
    lines: span(code, '# 12. inside AI', 'pairs = list'),
    facts: [
      { label: 'Words', value: '6' },
      { label: 'Examples', value: '5', hint: 'no human labels', hot: true },
      { label: 'Spam labels', value: 'user clicks' },
      { label: 'Fraud labels', value: 'disputes later' },
    ],
    view: () => col(
      table({ title: 'supervised learning in products', cols: ['product', 'X (input)', 'y (label)', 'labels come from'], wave: true,
        rows: [
          ['spam filter', 'email text', 'spam / not spam', '“report spam” clicks'],
          ['fraud check', 'amount, place, time', 'fraud / ok', 'disputes weeks later'],
          ['price estimate', 'size, rooms, area', 'sale price', 'past sales records'],
          ['LLM training', 'the text so far', 'the next word', 'the text itself'],
          ['LLM fine-tuning', 'a prompt', 'the wanted answer', 'written examples'],
        ], rowTone: (i) => (i >= 3 ? 'hot' : ''), colTone: (j) => (j === 2 ? 'a' : '') }),
      row(
        codeBox(PY_NEXT, 'python', 'next_word.py'),
        output(OUT_NEXT, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about supervised learning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'Questions 4 and 5 (bias, variance, overfitting) come up in almost every machine learning interview. Practise them until you can draw the train vs test chart of step 8 from memory.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Never quote a training score as the result. Say which data you scored on, and if it is a test set, that you looked at it only once.' },
    view: () => row(col(...SL_QA.slice(0, 5)), col(...SL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (part 13 of the code panel); they run on their own.',
      'Exercise 4 shows overfitting without any trees: the degree-9 curve fits the 12 training points best (RMSE 0.04) and new points much worse (0.39) than degree 3 (0.12).',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output lines for that exercise (they start P1 … P5).',
      'Change one thing (k, the degree, the depth) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Draw a learning curve for the unlimited tree with sklearn’s learning_curve: train and validation score against 20 to 800 rows. Then do the same for logistic regression and explain the difference in one sentence each.' },
    lines: span(code, '# 13. practice', 'print("P5 depth"'),
    view: () => row(
      col(...SL_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 1 || i === 4 || i === 10 ? 'drop' : i === 2 || i === 9 ? 'keep' : '') })),
    ),
  },
  ],
};
