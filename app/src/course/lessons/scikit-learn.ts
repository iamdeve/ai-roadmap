// 03 · Scikit-learn: features and labels, the fit / predict / score API,
// train_test_split, a first classifier, predict_proba, metrics, StandardScaler,
// Pipeline, ColumnTransformer for mixed columns, text as word counts, a spam
// classifier, cross-validation, joblib, data leakage, a custom transformer;
// a toolkit on real built-in data (the main classifiers compared, regression
// with Ridge and Lasso, full reports, thresholds and random search, feature
// importance, PCA and k-means); then fifteen interview questions and eight
// practice exercises.
//
// Drawn as flat 2D diagrams: the data as a real table, the model's decision
// line on a plane, the word-count matrix, the confusion matrix, the folds.
// Every output below was printed by Python 3.11 with NumPy 1.25 and
// scikit-learn 1.3.0 (run, not typed), with random_state fixed everywhere.
// The four toolkit steps and practice 6 to 8 ran on scikit-learn 1.10 with
// Python 3.13 in December 2026; fit times are one run on the build machine.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, bar, callout, code as codeBox, col, graph, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
/** 12 students: hours studied, mock-test score (0–100), passed (1) or not (0). */
const DATA: [number, number, number][] = [
  [1, 35, 0], [2, 50, 0], [2, 30, 0], [3, 45, 0], [4, 25, 0], [6, 55, 0],
  [3, 75, 1], [5, 65, 1], [6, 70, 1], [7, 50, 1], [8, 85, 1], [9, 60, 1],
];
/** Row numbers that train_test_split(test_size=4, random_state=3, stratify=y) put in each set, in its order. */
const TRAIN_IDX = [1, 8, 5, 7, 11, 3, 10, 4];
const TEST_IDX = [2, 6, 0, 9];
const isTest = (i: number) => TEST_IDX.includes(i);
const passTone = (yv: number): Tone => (yv === 1 ? 'keep' : 'drop');

/** Plain LogisticRegression on raw numbers: 0.30·hours + 0.66·score − 40.26 = 0 (from coef_ / intercept_). */
const PLAIN_LINE: [number, number][] = [[0, 60.8], [10, 56.27]];
/** StandardScaler + LogisticRegression, the same line turned back into raw units. */
const PIPE_LINE: [number, number][] = [[0, 88.21], [10, 30.32]];

const studentTable = (o: Partial<Parameters<typeof table>[0]> = {}) =>
  table({ title: 'students', sub: '12 rows', cols: ['hours', 'score', 'passed'], rows: DATA,
    lead: (i) => String(i), ...o });

/** The 12 students on a plane, coloured pass / fail, with the model's two regions. */
function studentPlane(o: { line: [number, number][]; title: string; ghostLine?: [number, number][]; marks?: Record<number, string>; extra?: { at: [number, number]; label: string }[]; caption?: string }) {
  const [[, y0], [, y10]] = o.line;
  return plane({
    x: [0, 10], y: [0, 100], unit: 34, unitY: 2.7, step: 2, stepY: 20, padL: 30, title: o.title,
    polys: [
      { pts: [[0, 0], [10, 0], [10, y10], [0, y0]], tone: 'drop' },
      { pts: [[0, y0], [10, y10], [10, 100], [0, 100]], tone: 'keep' },
    ],
    paths: [
      ...(o.ghostLine ? [{ pts: o.ghostLine, tone: 'b' as Tone, dash: true }] : []),
      { pts: o.line, tone: 'hot' as Tone },
    ],
    points: [
      ...DATA.map(([h, s, yv], i) => ({ at: [h, s] as [number, number], tone: passTone(yv), label: o.marks?.[i], side: (h >= 8 ? 'left' : 'right') as 'left' | 'right' })),
      ...(o.extra ?? []).map((e) => ({ at: e.at, label: e.label, tone: 'hot' as Tone, side: 'right' as const })),
    ],
    caption: o.caption,
  });
}

// ---------------------------------------------------------------- practice solutions (ran with scikit-learn 1.10 on Python 3.13)
const PY_PRACTICE = `from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.metrics import recall_score, balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
Xi, yi = make_classification(n_samples=1000, weights=[0.95],
                             flip_y=0, random_state=0)
Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
    Xi, yi, test_size=0.3, stratify=yi, random_state=0)

# P1: 95% accuracy that finds nothing
dummy = DummyClassifier().fit(Xi_tr, yi_tr)
print("P1", round(dummy.score(Xi_te, yi_te), 2),
      recall_score(yi_te, dummy.predict(Xi_te)))

# P2: class_weight="balanced" for the rare class
for cw in [None, "balanced"]:
    m = LogisticRegression(class_weight=cw).fit(Xi_tr, yi_tr)
    p = m.predict(Xi_te)
    print("P2", cw, round(recall_score(yi_te, p), 2),
          round(balanced_accuracy_score(yi_te, p), 2))

# P3: tune alpha (= 1 / C) inside the pipeline: step name + "__" + parameter
search = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression()),
    {"logisticregression__alpha": [100, 10, 1, 0.1]},
    cv=5, scoring="balanced_accuracy").fit(Xi_tr, yi_tr)
print("P3", search.best_params_, round(search.best_score_, 2))

# P4: a lower threshold finds more of the rare class
proba = search.predict_proba(Xi_te)[:, 1]
for t in [0.5, 0.2]:
    print("P4", t, round(recall_score(yi_te, (proba >= t).astype(int)), 2))

# P5: every stratified fold keeps the 95 / 5 mix
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
print("P5", [int(yi[te].sum()) for _, te in folds.split(Xi, yi)])
# P6: pick Ridge's alpha by 5-fold cross-validated R2 on the diabetes data
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
Xd, yd = load_diabetes(return_X_y=True)
r2 = {a: round(float(cross_val_score(Ridge(alpha=a), Xd, yd, cv=5, scoring="r2").mean()), 3) for a in [0.01, 0.1, 1, 10]}
print("P6", r2, max(r2, key=r2.get))

# P7: precision, recall and F1 from a confusion matrix [[TN, FP], [FN, TP]] = [[50, 3], [5, 85]]
tn, fp, fn, tp = 50, 3, 5, 85
prec, rec = tp / (tp + fp), tp / (tp + fn)
print("P7", round(prec, 3), round(rec, 3), round(2 * prec * rec / (prec + rec), 3))

# P8: how many PCA components keep 95 percent of the variance of the scaled breast-cancer data?
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
Xc, _ = load_breast_cancer(return_X_y=True)
pca = PCA(n_components=0.95).fit(StandardScaler().fit_transform(Xc))
print("P8", pca.n_components_, round(pca.explained_variance_ratio_.sum(), 3))`;
const OUT_PRACTICE = `P1 0.95 0.0
P2 None 0.8 0.9
P2 balanced 0.93 0.95
P3 {'logisticregression__alpha': 1} 0.82
P4 0.5 0.8
P4 0.2 0.93
P5 [10, 10, 10, 10, 10]
P6 {0.01: 0.481, 0.1: 0.48, 1: 0.41, 10: 0.138} 0.01
P7 0.966 0.944 0.955
P8 10 0.952`;

// ---------------------------------------------------------------- code panel
const code = `# 1. the data: features X, label y
import numpy as np
X = np.array([[1, 35], [2, 50], [2, 30], [3, 45],
              [4, 25], [6, 55], [3, 75], [5, 65],
              [6, 70], [7, 50], [8, 85], [9, 60]])
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# 2. every model: fit, predict, score
from sklearn.linear_model import LogisticRegression
clf = LogisticRegression(random_state=0)
# clf.fit(X, y)  clf.predict(X)  clf.score(X, y)

# 3. hold back a test set
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=4, random_state=3, stratify=y)

# 4. a first classifier
clf.fit(X_tr, y_tr)
clf.predict([[5, 60]])            # array([1]): pass

# 5. how sure is it?
clf.predict_proba([[5, 60]])      # [[0.27, 0.73]]

# 6. grade it on the test set
from sklearn.metrics import accuracy_score, confusion_matrix
pred = clf.predict(X_te)
accuracy_score(y_te, pred)        # 0.75
confusion_matrix(y_te, pred)      # [[2, 0], [1, 1]]

# 7. one scale for every feature
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(X_tr)   # train only
X_tr_s = scaler.transform(X_tr)
X_te_s = scaler.transform(X_te)

# 8. scaler + model as one object
from sklearn.pipeline import make_pipeline
model = make_pipeline(StandardScaler(),
                      LogisticRegression(random_state=0))
model.fit(X_tr, y_tr)
model.score(X_te, y_te)           # 1.0

# 9. numbers and categories in one pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
prep = ColumnTransformer([
    ("num", StandardScaler(), ["hours", "score"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan"])])
mixed = make_pipeline(prep, LogisticRegression())

# 10. text -> word counts
from sklearn.feature_extraction.text import CountVectorizer
texts = ["win a free prize now", "free money now",
         "claim your prize", "lunch at noon",
         "see you at lunch", "call me now"]
labels = [1, 1, 1, 0, 0, 0]       # 1 = spam
counts = CountVectorizer().fit_transform(texts)  # 6 x 14

# 11. a spam classifier
from sklearn.naive_bayes import MultinomialNB
spam = make_pipeline(CountVectorizer(), MultinomialNB())
spam.fit(texts, labels)
spam.predict(["free prize now"])  # array([1]): spam

# 12. check with cross-validation, then save
from sklearn.model_selection import cross_val_score
import joblib
cross_val_score(model, X, y, cv=4).mean()   # 0.83
model.fit(X, y)                   # final model: all 12 rows
joblib.dump(model, "model.joblib")
model = joblib.load("model.joblib")

# 13. leakage: fit every step inside the folds
from sklearn.feature_selection import SelectKBest
X_pick = SelectKBest(k=20).fit_transform(Xn, yn)  # ALL rows: leak
bad = cross_val_score(LogisticRegression(), X_pick, yn, cv=5)
pipe = make_pipeline(SelectKBest(k=20), LogisticRegression())
good = cross_val_score(pipe, Xn, yn, cv=5)        # honest

# 14. your own transformer
from sklearn.base import BaseEstimator, TransformerMixin
class TextStats(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return [[len(t.split())] for t in X]
stats = make_pipeline(TextStats(), LogisticRegression())
stats.fit(texts, labels)

# 15. compare models on real data
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
Xc, yc = load_breast_cancer(return_X_y=True)        # 569 tumours, 30 measurements, real data
print(Xc.shape, yc.mean().round(3))
models = {
    'dummy (majority)': DummyClassifier(),
    'logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    'k nearest (k=5)': make_pipeline(StandardScaler(), KNeighborsClassifier()),
    'decision tree': DecisionTreeClassifier(random_state=0),
    'random forest': RandomForestClassifier(n_estimators=200, random_state=0),
    'hist grad boost': HistGradientBoostingClassifier(random_state=0),
    'SVM (RBF)': make_pipeline(StandardScaler(), SVC()),
}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, m in models.items():
    r = cross_validate(m, Xc, yc, cv=cv, scoring=['accuracy', 'f1'])
    print('%-17s acc %.3f  f1 %.3f  fit %5.0f ms' % (name, r['test_accuracy'].mean(), r['test_f1'].mean(), 1000 * r['fit_time'].mean()))

# 16. regression: linear, Ridge, Lasso
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
Xd, yd = load_diabetes(return_X_y=True)            # 442 patients, 10 features, disease progression score
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.25, random_state=0)
print(Xd.shape, round(yd.mean(), 1), round(yd.std(), 1))
for name, reg in [('linear', LinearRegression()), ('ridge a=1', Ridge(alpha=1.0)), ('lasso a=1', Lasso(alpha=1.0)), ('lasso a=0.1', Lasso(alpha=0.1))]:
    p = reg.fit(Xd_tr, yd_tr).predict(Xd_te)
    print('%-11s MAE %5.1f  RMSE %5.1f  R2 %.3f  zero coefs %d' % (name, mean_absolute_error(yd_te, p), np.sqrt(mean_squared_error(yd_te, p)), r2_score(yd_te, p), (np.abs(reg.coef_) < 1e-9).sum()))
base = np.full_like(yd_te, yd_tr.mean(), dtype=float)
r2b = r2_score(yd_te, base)
print('predict the mean: MAE %.1f  R2 %.3f' % (mean_absolute_error(yd_te, base), r2b if abs(r2b) >= 5e-4 else 0.0))

# 17. full report, threshold, random search
from scipy.stats import randint
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xc_tr, yc_tr)
print(classification_report(yc_te, lr.predict(Xc_te), target_names=['malignant', 'benign'], digits=3))
proba = lr.predict_proba(Xc_te)[:, 1]
print('ROC AUC %.4f' % roc_auc_score(yc_te, proba))
for th in (0.5, 0.9):                           # demand more certainty before saying "benign"
    p = (proba >= th).astype(int)
    print('threshold %.1f: precision %.3f recall %.3f' % (th, precision_score(yc_te, p), recall_score(yc_te, p)))
search = RandomizedSearchCV(RandomForestClassifier(random_state=0),
    {'n_estimators': randint(50, 300), 'max_depth': [None, 4, 8], 'min_samples_leaf': randint(1, 6)},
    n_iter=8, cv=4, scoring='roc_auc', random_state=0).fit(Xc_tr, yc_tr)
print('best', search.best_params_, 'cv AUC %.4f' % search.best_score_)

# 18. inspect and cluster
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
names = load_breast_cancer().feature_names
rf = search.best_estimator_
top = pd.Series(rf.feature_importances_, index=names).nlargest(3)
print('impurity importance:', top.round(3).to_dict())
perm = permutation_importance(rf, Xc_te, yc_te, n_repeats=10, random_state=0, scoring='roc_auc')
print('permutation (test):', pd.Series(perm.importances_mean, index=names).nlargest(3).round(4).to_dict())
Z = make_pipeline(StandardScaler(), PCA(n_components=2)).fit(Xc)
print('PCA 2 components explain %.1f percent' % (100 * Z[-1].explained_variance_ratio_.sum()))
P2 = Z.transform(Xc)
for k in (2, 3, 4):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(P2)
    print('k=%d silhouette %.3f' % (k, silhouette_score(P2, km.labels_)))
sc = StandardScaler().set_output(transform='pandas').fit(pd.DataFrame(Xc[:, :2], columns=names[:2]))
print(sc.transform(pd.DataFrame(Xc[:2, :2], columns=names[:2])).round(2).to_dict('list'))
print(MinMaxScaler().fit_transform([[1.0], [5.0], [9.0]]).ravel())
le = LabelEncoder().fit(['spam', 'ham', 'spam'])
print(le.classes_, le.transform(['ham', 'spam']), le.inverse_transform([1]))

# 19. practice: solutions
${PY_PRACTICE}`;

// ---------------------------------------------------------------- snippets + real outputs
// Each snippet ran after the step-1 data, the step-3 split and the step-4 fit
// (the step-12 snippet also after the step-8 pipeline `model`). The mixed
// columns, leakage, custom transformer and practice snippets ran after the same
// set-up with scikit-learn 1.10, NumPy 2.5 and pandas 3.1 on Python 3.13.
const PY_SHAPE = `print(X.shape, y.shape)
print(X[0], y[0])
print(X[:, 0])        # column 0: hours`;
const OUT_SHAPE = `(12, 2) (12,)
[ 1 35] 0
[1 2 2 3 4 6 3 5 6 7 8 9]`;

const PY_API = `from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

for m in [LogisticRegression(random_state=0),
          KNeighborsClassifier(n_neighbors=3),
          DecisionTreeClassifier(random_state=0)]:
    m.fit(X_tr, y_tr)
    print(type(m).__name__, m.predict(X_te),
          m.score(X_te, y_te))`;
const OUT_API = `LogisticRegression [0 1 0 0] 0.75
KNeighborsClassifier [0 1 0 0] 0.75
DecisionTreeClassifier [0 1 0 0] 0.75`;

const PY_SPLIT = `X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=4, random_state=3, stratify=y)
print(X_tr.shape, X_te.shape)
print(X_te.tolist())
print(y_te)`;
const OUT_SPLIT = `(8, 2) (4, 2)
[[2, 30], [3, 75], [1, 35], [7, 50]]
[0 1 0 1]`;

const PY_FIT = `clf = LogisticRegression(random_state=0)
clf.fit(X_tr, y_tr)
print(clf.predict(X_te))
print(clf.predict([[5, 60]]))
print(clf.coef_.round(2), clf.intercept_.round(2))`;
const OUT_FIT = `[0 1 0 0]
[1]
[[0.3  0.66]] [-40.26]`;

const PY_PROBA = `print(clf.classes_)
print(clf.predict_proba([[5, 60]]).round(2))
print(clf.predict_proba(X_te).round(2))`;
const OUT_PROBA = `[0 1]
[[0.27 0.73]]
[[1.   0.  ]
 [0.   1.  ]
 [1.   0.  ]
 [0.99 0.01]]`;

const PY_METRICS = `from sklearn.metrics import (
    accuracy_score, confusion_matrix)

pred = clf.predict(X_te)
print(pred, y_te)
print(accuracy_score(y_te, pred))
print(confusion_matrix(y_te, pred))`;
const OUT_METRICS = `[0 1 0 0] [0 1 0 1]
0.75
[[2 0]
 [1 1]]`;

const PY_SCALE = `from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_tr)          # learn from train only
print(scaler.mean_, scaler.scale_.round(2))
print(scaler.transform(X_tr[:2]).round(2))
print(scaler.transform(X_te[:2]).round(2))`;
const OUT_SCALE = `[ 5.375 56.875] [ 2.23 16.76]
[[-1.51 -0.41]
 [ 0.28  0.78]]
[[-1.51 -1.6 ]
 [-1.06  1.08]]`;

const PY_PIPE = `from sklearn.pipeline import make_pipeline

model = make_pipeline(StandardScaler(),
                      LogisticRegression(random_state=0))
model.fit(X_tr, y_tr)
print(model.predict(X_te), model.score(X_te, y_te))
print(model.predict_proba(X_te)[:, 1].round(2))`;
const OUT_PIPE = `[0 1 0 1] 1.0
[0.06 0.56 0.06 0.53]`;

const PY_COUNT = `from sklearn.feature_extraction.text import (
    CountVectorizer)
cv = CountVectorizer()
counts = cv.fit_transform(texts)
print(" ".join(cv.get_feature_names_out()))
print(counts.toarray())
new = cv.transform(["free lunch now please"])
print(new.toarray())`;
const OUT_COUNT = `at call claim free lunch me money noon now prize see win you your
[[0 0 0 1 0 0 0 0 1 1 0 1 0 0]
 [0 0 0 1 0 0 1 0 1 0 0 0 0 0]
 [0 0 1 0 0 0 0 0 0 1 0 0 0 1]
 [1 0 0 0 1 0 0 1 0 0 0 0 0 0]
 [1 0 0 0 1 0 0 0 0 0 1 0 1 0]
 [0 1 0 0 0 1 0 0 1 0 0 0 0 0]]
[[0 0 0 1 1 0 0 0 1 0 0 0 0 0]]`;

const PY_SPAM = `from sklearn.feature_extraction.text import (
    CountVectorizer, TfidfVectorizer)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

tf = TfidfVectorizer().fit(texts)
w = tf.transform(["free money now"]).toarray()[0]
print(w[w > 0].round(2))     # free, money, now

spam = make_pipeline(CountVectorizer(), MultinomialNB())
spam.fit(texts, labels)
new = ["free prize now", "lunch now?",
       "call me at noon"]
print(spam.predict(new))
print(spam.predict_proba(new)[:, 1].round(2))`;
const OUT_SPAM = `[0.56 0.68 0.47]
[1 0 0]
[0.93 0.33 0.04]`;

const PY_CV = `from sklearn.model_selection import cross_val_score
import joblib, os
scores = cross_val_score(model, X, y, cv=4)
print(scores.round(2), scores.mean().round(2))
model.fit(X, y)              # final fit: all 12 rows
joblib.dump(model, "model.joblib")
print(os.path.getsize("model.joblib"), "bytes")
loaded = joblib.load("model.joblib")
print(loaded.predict([[5, 60], [2, 40]]))`;
const OUT_CV = `[1.   1.   0.67 0.67] 0.83
1390 bytes
[1 0]`;

// ---------------------------------------------------------------- text data
const PY_CT = `import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

df = pd.DataFrame({
    "hours": [1, 2, None, 6, 8, 3],
    "score": [35, 50, 30, 55, 85, 75],
    "plan":  ["free", "pro", "free", "team", "pro", "free"],
})
passed = [0, 0, 0, 0, 1, 1]
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"),
                          StandardScaler()), ["hours", "score"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan"]),
])
mixed = make_pipeline(prep, LogisticRegression(random_state=0))
mixed.fit(df, passed)
print(prep.get_feature_names_out())
print(prep.transform(df).shape)
new = pd.DataFrame({"hours": [5], "score": [70], "plan": ["enterprise"]})
print(prep.transform(new).round(2))
print(mixed.predict(new))`;
const OUT_CT = `['num__hours' 'num__score' 'cat__plan_free' 'cat__plan_pro'
 'cat__plan_team']
(6, 5)
[[0.48 0.76 0.   0.   0.  ]]
[0]`;

const PY_LEAK = `from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import cross_val_score
noise = np.random.default_rng(0)
Xn = noise.normal(size=(100, 5000))   # 5,000 random columns
yn = noise.integers(0, 2, 100)        # random labels: nothing to learn

# wrong: pick the 20 "best" columns using ALL rows, then cross-validate
X_pick = SelectKBest(k=20).fit_transform(Xn, yn)
bad = cross_val_score(LogisticRegression(), X_pick, yn, cv=5).mean()

# right: the picking happens inside each training fold
pipe = make_pipeline(SelectKBest(k=20), LogisticRegression())
good = cross_val_score(pipe, Xn, yn, cv=5).mean()
print(f"leaky: {bad:.2f}   honest: {good:.2f}")`;
const OUT_LEAK = `leaky: 0.85   honest: 0.48`;

const PY_CUSTOM = `from sklearn.base import BaseEstimator, TransformerMixin, clone

class TextStats(BaseEstimator, TransformerMixin):
    def __init__(self, word="free"):
        self.word = word              # store settings as given
    def fit(self, X, y=None):
        return self                   # nothing to learn; return self
    def transform(self, X):
        return np.array([[len(t.split()), t.count(self.word)]
                         for t in X])

texts = ["win a free prize now", "free money now",
         "claim your prize", "lunch at noon",
         "see you at lunch", "call me now"]
labels = [1, 1, 1, 0, 0, 0]
stats = make_pipeline(TextStats(), LogisticRegression())
stats.fit(texts, labels)
print(TextStats().transform(["get free free stuff"]))
print(stats.predict(["free stuff for you", "see you at noon"]))
print(TextStats(word="prize").get_params())
print(clone(TextStats(word="prize")).word)`;
const OUT_CUSTOM = `[[4 2]]
[1 0]
{'word': 'prize'}
prize`;

// ---------------------------------------------------------------- interview and practice
// toolkit steps added Dec 2026: scikit-learn 1.10, Python 3.13, real built-in
// datasets (breast cancer, diabetes); they run in order, sharing variables.
const PY_ZOO = String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
Xc, yc = load_breast_cancer(return_X_y=True)        # 569 tumours, 30 measurements, real data
print(Xc.shape, yc.mean().round(3))
models = {
    'dummy (majority)': DummyClassifier(),
    'logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    'k nearest (k=5)': make_pipeline(StandardScaler(), KNeighborsClassifier()),
    'decision tree': DecisionTreeClassifier(random_state=0),
    'random forest': RandomForestClassifier(n_estimators=200, random_state=0),
    'hist grad boost': HistGradientBoostingClassifier(random_state=0),
    'SVM (RBF)': make_pipeline(StandardScaler(), SVC()),
}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, m in models.items():
    r = cross_validate(m, Xc, yc, cv=cv, scoring=['accuracy', 'f1'])
    print('%-17s acc %.3f  f1 %.3f  fit %5.0f ms' % (name, r['test_accuracy'].mean(), r['test_f1'].mean(), 1000 * r['fit_time'].mean()))`;
const OUT_ZOO = String.raw`(569, 30) 0.627
dummy (majority)  acc 0.627  f1 0.771  fit     0 ms
logistic          acc 0.979  f1 0.983  fit     8 ms
k nearest (k=5)   acc 0.965  f1 0.973  fit     2 ms
decision tree     acc 0.926  f1 0.941  fit     6 ms
random forest     acc 0.967  f1 0.974  fit   325 ms
hist grad boost   acc 0.970  f1 0.977  fit   168 ms
SVM (RBF)         acc 0.977  f1 0.982  fit     5 ms`;
const PY_REG = String.raw`import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
Xd, yd = load_diabetes(return_X_y=True)            # 442 patients, 10 features, disease progression score
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.25, random_state=0)
print(Xd.shape, round(yd.mean(), 1), round(yd.std(), 1))
for name, reg in [('linear', LinearRegression()), ('ridge a=1', Ridge(alpha=1.0)), ('lasso a=1', Lasso(alpha=1.0)), ('lasso a=0.1', Lasso(alpha=0.1))]:
    p = reg.fit(Xd_tr, yd_tr).predict(Xd_te)
    print('%-11s MAE %5.1f  RMSE %5.1f  R2 %.3f  zero coefs %d' % (name, mean_absolute_error(yd_te, p), np.sqrt(mean_squared_error(yd_te, p)), r2_score(yd_te, p), (np.abs(reg.coef_) < 1e-9).sum()))
base = np.full_like(yd_te, yd_tr.mean(), dtype=float)
r2b = r2_score(yd_te, base)
print('predict the mean: MAE %.1f  R2 %.3f' % (mean_absolute_error(yd_te, base), r2b if abs(r2b) >= 5e-4 else 0.0))`;
const OUT_REG = String.raw`(442, 10) 152.1 77.0
linear      MAE  45.1  RMSE  56.4  R2 0.359  zero coefs 0
ridge a=1   MAE  44.9  RMSE  56.5  R2 0.357  zero coefs 0
lasso a=1   MAE  48.3  RMSE  59.9  R2 0.278  zero coefs 8
lasso a=0.1 MAE  45.3  RMSE  56.6  R2 0.355  zero coefs 3
predict the mean: MAE 58.3  R2 0.000`;
const PY_REPORT = String.raw`from scipy.stats import randint
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xc_tr, yc_tr)
print(classification_report(yc_te, lr.predict(Xc_te), target_names=['malignant', 'benign'], digits=3))
proba = lr.predict_proba(Xc_te)[:, 1]
print('ROC AUC %.4f' % roc_auc_score(yc_te, proba))
for th in (0.5, 0.9):                           # demand more certainty before saying "benign"
    p = (proba >= th).astype(int)
    print('threshold %.1f: precision %.3f recall %.3f' % (th, precision_score(yc_te, p), recall_score(yc_te, p)))
search = RandomizedSearchCV(RandomForestClassifier(random_state=0),
    {'n_estimators': randint(50, 300), 'max_depth': [None, 4, 8], 'min_samples_leaf': randint(1, 6)},
    n_iter=8, cv=4, scoring='roc_auc', random_state=0).fit(Xc_tr, yc_tr)
print('best', search.best_params_, 'cv AUC %.4f' % search.best_score_)`;
const OUT_REPORT = String.raw`              precision    recall  f1-score   support

   malignant      0.943     0.943     0.943        53
      benign      0.967     0.967     0.967        90

    accuracy                          0.958       143
   macro avg      0.955     0.955     0.955       143
weighted avg      0.958     0.958     0.958       143

ROC AUC 0.9952
threshold 0.5: precision 0.967 recall 0.967
threshold 0.9: precision 0.988 recall 0.889
best {'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 117} cv AUC 0.9948`;
const PY_INSPECT = String.raw`import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
names = load_breast_cancer().feature_names
rf = search.best_estimator_
top = pd.Series(rf.feature_importances_, index=names).nlargest(3)
print('impurity importance:', top.round(3).to_dict())
perm = permutation_importance(rf, Xc_te, yc_te, n_repeats=10, random_state=0, scoring='roc_auc')
print('permutation (test):', pd.Series(perm.importances_mean, index=names).nlargest(3).round(4).to_dict())
Z = make_pipeline(StandardScaler(), PCA(n_components=2)).fit(Xc)
print('PCA 2 components explain %.1f percent' % (100 * Z[-1].explained_variance_ratio_.sum()))
P2 = Z.transform(Xc)
for k in (2, 3, 4):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(P2)
    print('k=%d silhouette %.3f' % (k, silhouette_score(P2, km.labels_)))
sc = StandardScaler().set_output(transform='pandas').fit(pd.DataFrame(Xc[:, :2], columns=names[:2]))
print(sc.transform(pd.DataFrame(Xc[:2, :2], columns=names[:2])).round(2).to_dict('list'))
print(MinMaxScaler().fit_transform([[1.0], [5.0], [9.0]]).ravel())
le = LabelEncoder().fit(['spam', 'ham', 'spam'])
print(le.classes_, le.transform(['ham', 'spam']), le.inverse_transform([1]))`;
const OUT_INSPECT = String.raw`impurity importance: {'worst perimeter': 0.18, 'worst radius': 0.129, 'mean concave points': 0.1}
permutation (test): {'worst radius': 0.0038, 'worst perimeter': 0.0037, 'worst area': 0.003}
PCA 2 components explain 63.2 percent
k=2 silhouette 0.508
k=3 silhouette 0.477
k=4 silhouette 0.466
{'mean radius': [1.1, 1.83], 'mean texture': [-2.07, -0.35]}
[0.  0.5 1. ]
['ham' 'spam'] [0 1] ['spam']`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const SK_QA = [
  card('1. What is the difference between fit, transform, predict and fit_transform?', 'fit learns from data (a scaler’s means, a model’s weights). transform changes data using what was learned; predict gives answers. fit_transform does both on the same data, and you use it on training data only: on test data you call transform (steps 2, 7 and 14).'),
  card('2. Why use a Pipeline?', 'It chains the steps into one object, so fit, cross-validation, grid search and saving all treat them together. Above all, every preparation step is refit on each training fold, which prevents leakage (steps 8 and 13).'),
  card('3. What is data leakage? Give an example.', 'Test information reaching training. Picking features on all rows before cross-validating scored 0.85 on pure noise; inside a pipeline it was 0.48. Other examples: scaling before the split, the same user in train and test, a feature recorded after the outcome (step 13).'),
  card('4. How do you handle numeric and categorical columns together?', 'A ColumnTransformer: numbers through an imputer and scaler, categories through OneHotEncoder(handle_unknown="ignore"), all inside one pipeline with the model. Three columns became five (step 9).'),
  card('5. Why stratify a split?', 'So every part keeps the class mix of the whole. With 5% positives, an unlucky random split can leave a fold with almost none. Stratified folds here held exactly 10 positives each (step 3, practice 5).'),
  card('6. Your model has 95% accuracy. Is it good?', 'Not by itself. With 95% of one class, a model that always says the majority scores 0.95 and finds none of the rare cases: recall 0.0. Look at recall, precision, F1 or balanced accuracy, and at the confusion matrix (step 6, practice 1).'),
  card('7. How do you deal with imbalanced classes?', 'Use class_weight="balanced" (recall on the rare class rose from 0.8 to 0.93), lower the decision threshold (0.5 → 0.2 also gave 0.93), resample the data, and judge with balanced metrics. Choose using the cost of each kind of mistake (practice 2 and 4).'),
  card('8. Why is cross-validation better than one train/test split?', 'One split depends on which rows landed where. k-fold CV trains k times on different parts and reports the mean and spread, 0.83 over 4 folds here. Use the test set once, at the end (step 12).'),
  card('9. How do you tune a parameter inside a pipeline?', 'GridSearchCV with names made of the step name, two underscores and the parameter: logisticregression__alpha. It cross-validates every value and refits the best on all the training data (practice 3).'),
  card('10. How do you write a custom transformer?', 'Inherit BaseEstimator and TransformerMixin; __init__ only stores settings under the same names; fit learns and returns self; transform uses only what fit learned. Then it works with pipelines, clone and grid search (step 14).'),
  card('11. Which classifier would you try first, and why?', 'A dummy baseline, then logistic regression in a pipeline with scaling, then gradient-boosted trees. On the breast-cancer data the baseline scored 0.627, logistic regression 0.979, boosting 0.970 and a single tree 0.926. Keep the simplest model that is close to the best (step 15).'),
  card('12. MAE, RMSE or R², and Ridge or Lasso?', 'MAE is the average miss in the target’s units, RMSE weighs big misses more, R² is the share of variance explained (0 = predicting the mean). Ridge shrinks all coefficients; Lasso zeroes some: at alpha 1 it dropped 8 of 10 features and R² fell from 0.359 to 0.278 (step 16).'),
  card('13. How do you choose a decision threshold?', 'From the cost of each mistake, not 0.5 by habit. Raising the threshold to 0.9 raised precision from 0.967 to 0.988 and cut recall to 0.889. ROC AUC (0.9952) measures ranking across all thresholds (step 17).'),
  card('14. GridSearchCV or RandomizedSearchCV?', 'Grid search tries every combination; random search samples a fixed number from ranges, so it covers wide spaces far faster and is the usual first choice. 8 random forest settings reached a cross-validated AUC of 0.9948 (step 17).'),
  card('15. feature_importances_ or permutation_importance?', 'Impurity importances come free with tree models but are measured on training data and favour features with many values. Permutation importance on held-out data is more honest; correlated features share credit, as worst radius, perimeter and area did (step 18).'),
];

const SK_PRACTICE_CARDS = [
  card('1. Accuracy that lies', 'Make 1,000 rows where 5% are positive with make_classification(weights=[0.95]). Score a DummyClassifier that always predicts the majority: what are its accuracy and its recall on the positives?'),
  card('2. Balanced class weights', 'Train LogisticRegression with and without class_weight="balanced". Compare recall on the rare class and balanced accuracy.'),
  card('3. Tune inside a pipeline', 'Grid-search the regularisation strength of the logistic regression inside a scaler + model pipeline, scoring by balanced accuracy. Which value wins?'),
  card('4. Move the threshold', 'Using the best model’s predict_proba, compare recall on the rare class at thresholds 0.5 and 0.2.'),
  card('5. Stratified folds', 'Split all 1,000 rows into 5 stratified folds and count the positives in each test fold.'),
  card('6. Pick alpha', 'On the diabetes data, compare Ridge with alpha 0.01, 0.1, 1 and 10 by 5-fold cross-validated R², and pick the best.'),
  card('7. Metrics by hand', 'A confusion matrix [[TN, FP], [FN, TP]] = [[50, 3], [5, 85]]. Work out precision, recall and F1.'),
  card('8. PCA to 95 percent', 'Scale the breast-cancer features and find how many PCA components keep 95 percent of the variance.'),
  card('9. Say it out loud', 'Explain to a junior developer why scaling all your data before cross-validation is leakage, and how a pipeline prevents it.', 'keep'),
];

const TEXTS = ['win a free prize now', 'free money now', 'claim your prize', 'lunch at noon', 'see you at lunch', 'call me now'];
const LABELS = [1, 1, 1, 0, 0, 0];
const VOCAB = ['at', 'call', 'claim', 'free', 'lunch', 'me', 'money', 'noon', 'now', 'prize', 'see', 'win', 'you', 'your'];
const COUNTS = [
  [0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0],
  [0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
  [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
  [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
  [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
];

/** A row of boxes joined by arrows: a pipeline. */
const chain = (items: { label: string; w: number; tone?: Tone; sub?: string }[], gap = 46) => {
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

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '03-scikit-learn',
  code,
  factsTitle: 'The model',
  factsFoot: 'Every scikit-learn model: fit(X, y), then predict(X), then score(X, y).',
  steps: [
  {
    label: 'X and y',
    title: 'A model maps features X to a label y',
    kind: 'Concept',
    body: [
      '<strong>Scikit-learn</strong> (imported as <code>sklearn</code>) is the standard Python library for classic machine learning: it learns patterns from a table of examples. This lesson is about <em>how the tool works</em>; Section 05 explains the theory behind the models.',
      'Every task starts as a table. Each row is one <strong>example</strong> (here, one student). The input columns are the <strong>features</strong>: hours studied and a mock-test score. The column you want to predict is the <strong>label</strong>: passed (1) or not (0).',
      'By habit the features are called <code>X</code> (capital: a 2D table, rows × columns) and the labels <code>y</code> (small: one column). A <strong>model</strong> is a rule learned from the rows that turns a new row of X into a guess for y.',
    ],
    example: { title: 'Read row 0', steps: [
      'Row 0: hours <code>1</code>, score <code>35</code> → those two numbers are <code>X[0]</code>.',
      'Its label is <code>y[0] = 0</code>: this student did not pass.',
      'X has 12 rows and 2 columns, so <code>X.shape</code> is <code>(12, 2)</code>; y has 12 values, so <code>y.shape</code> is <code>(12,)</code>.',
      'Goal: a new student with 5 hours and score 60 arrives. The model should say 0 or 1.',
    ] },
    note: { title: 'In AI', text: 'Every supervised model, from a spam filter to an LLM being fine-tuned, is trained on pairs like this: an input (X) and the right answer (y).' },
    plain: [
      { term: 'feature', means: 'One input column: a measurable fact about each example.', everyday: 'For a house price: size, rooms, distance to town.', ai: 'Pixels of an image, word counts of an email, or numbers from a database.' },
      { term: 'label', means: 'The answer column the model must learn to predict.', everyday: 'The price a house actually sold for.', ai: 'spam / not spam, the right class, the next word.' },
      { term: 'X and y', means: 'Names by habit: X is the table of features (rows × columns), y is the column of labels.', everyday: 'X is the question sheet, y is the answer key.', ai: 'Every scikit-learn function takes them in this form: fit(X, y).' },
      { term: 'shape (12, 2)', means: 'The size of an array: (rows, columns). (12,) means a single column of 12 values.', everyday: 'A seating plan of 12 rows with 2 seats each.', ai: 'Most errors in ML code are a shape that does not match.' },
    ],
    lines: span(code, '# 1. the data', 'y = np.array'),
    facts: [
      { label: 'Examples', value: '12', hint: 'rows' },
      { label: 'Features', value: 'hours, score', hot: true },
      { label: 'Label', value: 'passed (0 / 1)' },
      { label: 'X.shape', value: '(12, 2)' },
    ],
    view: () => row(
      studentTable({ colTone: (j) => (j < 2 ? 'a' : 'hot'), rowTone: (i) => (i === 0 ? 'hot' : ''), wave: true,
        caption: 'Amber columns are the <strong>features X</strong>; the last column is the <strong>label y</strong>.' }),
      col(
        chain([{ label: 'X: hours, score', w: 150, tone: 'a' }, { label: 'model', w: 90, tone: 'hot' }, { label: 'y: 0 or 1', w: 110, tone: 'keep' }]),
        codeBox(PY_SHAPE, 'python', 'data.py'),
        output(OUT_SHAPE, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'fit / predict',
    title: 'One API: fit, predict, score',
    kind: 'Concept',
    body: [
      'In scikit-learn every model is an <strong>estimator</strong>: an object you create, then train. They all share the same three methods, so once you know one, you know them all.',
      '<code>fit(X, y)</code> learns from examples with their answers. <code>predict(X)</code> gives one label per row, using only the features. <code>score(X, y)</code> predicts and then compares with the true answers; for classifiers it returns the <strong>accuracy</strong>, the share of rows it got right.',
      'The code on the right trains three very different models with the <strong>same lines</strong>. Swapping one model for another is a one-word change.',
    ],
    example: { steps: [
      'Create: <code>m = KNeighborsClassifier(n_neighbors=3)</code>. Nothing is learned yet.',
      '<code>m.fit(X_tr, y_tr)</code>: learn from the 8 training rows (made in the next step).',
      '<code>m.predict(X_te)</code> → <code>[0 1 0 0]</code>: one guess for each of the 4 test students.',
      '<code>m.score(X_te, y_te)</code>: 3 of 4 right → <strong>0.75</strong>.',
    ] },
    note: { title: 'In AI', text: 'Many other libraries copy this fit / predict shape (XGBoost’s sklearn API, skorch for PyTorch), so the habit carries over.' },
    plain: [
      { term: 'estimator', means: 'Any scikit-learn object that learns from data with fit().', everyday: 'A new employee: first trained, then asked to do the job.', ai: 'Models, scalers and text vectorizers are all estimators.' },
      { term: 'fit(X, y)', means: 'Learn from the examples and their answers; the learned numbers are stored inside the object.', everyday: 'Studying past exam papers with the answer key.', ai: 'This is the training step.' },
      { term: 'predict(X)', means: 'Give a label for each row, using only the features.', everyday: 'Sitting a new exam with no answer key.', ai: 'This is what runs in a real app, called inference.' },
      { term: 'score(X, y)', means: 'Predict, compare with the true labels, return accuracy (0 to 1).', everyday: '3 of 4 answers right → 0.75.', ai: 'A first quick check of how good a model is.' },
    ],
    lines: span(code, '# 2. every model', '# clf.fit'),
    facts: [
      { label: 'Models tried', value: '3' },
      { label: 'Lines changed', value: '1', hint: 'just the class', hot: true },
      { label: 'Test score', value: '0.75 each' },
    ],
    view: () => row(
      table({ title: 'the same three calls on every model', cols: ['call', 'you give', 'you get'],
        rows: [
          ['m.fit(X_tr, y_tr)', 'features + answers', 'a trained model'],
          ['m.predict(X_te)', 'features only', 'one label per row'],
          ['m.score(X_te, y_te)', 'features + answers', 'accuracy, 0 to 1'],
        ], colTone: (j) => (j === 0 ? 'hot' : ''), wave: true,
        caption: 'LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier … all work this way.' }),
      col(
        codeBox(PY_API, 'python', 'three_models.py'),
        output(OUT_API, { title: 'Output', tone: () => 'keep' }),
      ),
    ),
  },
  {
    label: 'Split',
    title: 'train_test_split: keep some rows for the test',
    kind: 'Step',
    body: [
      'A model must be judged on rows it has <strong>never seen</strong>. Otherwise it could just memorise the answers, like a student who learned the answer key by heart.',
      '<code>train_test_split</code> shuffles the rows and cuts them into a <strong>training set</strong> (to fit on) and a <strong>test set</strong> (to score on). <code>test_size=4</code> keeps 4 rows aside; <code>stratify=y</code> keeps the pass / fail mix the same in both; <code>random_state=3</code> fixes the shuffle so you get the same split every run.',
      'It returns four arrays, always in this order: <code>X_tr, X_te, y_tr, y_te</code>.',
    ],
    example: { steps: [
      '12 rows, 6 fail and 6 pass. <code>test_size=4</code> → 8 train, 4 test.',
      '<code>stratify=y</code>: the 4 test rows are 2 fail + 2 pass, the 8 train rows 4 + 4.',
      'With <code>random_state=3</code> the test rows are always rows 2, 6, 0, 9.',
      'Change it to 4 and you get a different (but again fixed) split.',
    ] },
    note: { title: 'Watch out', text: 'Never fit anything on the test rows, not even a scaler (step 7). The test set stands in for the real world; peeking makes the score a lie.' },
    plain: [
      { term: 'training set / test set', means: 'Rows the model learns from, and rows kept aside to check it.', everyday: 'Practice papers to study from; the real exam to grade you.', ai: 'Every reported model accuracy should come from a test set.' },
      { term: 'random_state', means: 'A fixed seed for the random shuffle, so the result is the same each run.', everyday: 'Shuffling a deck the same way every time, so a game can be replayed.', ai: 'Makes experiments repeatable, so a better score means a better model, not luck.' },
      { term: 'stratify', means: 'Split so that each class keeps the same share in train and test.', everyday: 'Picking a test group with the same boy / girl mix as the class.', ai: 'Vital when one class is rare, like 2% fraud.' },
    ],
    lines: span(code, '# 3. hold back', 'X, y, test_size'),
    facts: [
      { label: 'Train', value: '8 rows' },
      { label: 'Test', value: '4 rows', hint: 'rows 2, 6, 0, 9', hot: true },
      { label: 'Mix in test', value: '2 fail · 2 pass' },
    ],
    view: () => col(
      table({ title: 'X, y before the split', sub: '12 rows, drawn sideways: one column per row', cols: ['row', ...DATA.map((_, i) => String(i))],
        rows: [['hours', ...DATA.map((d) => d[0])], ['score', ...DATA.map((d) => d[1])], ['passed', ...DATA.map((d) => d[2])],
          ['goes to', ...DATA.map((_, i) => (isTest(i) ? 'test' : 'train'))]],
        cellTone: (_r, j) => (j > 0 && isTest(j - 1) ? 'hot' : j === 0 ? 'a' : '') }),
      row(
        table({ title: 'X_tr, y_tr', sub: '8 rows', cols: ['hours', 'score', 'y'], rows: TRAIN_IDX.map((i) => DATA[i]), lead: (k) => String(TRAIN_IDX[k]) }),
        table({ title: 'X_te, y_te', sub: '4 rows', cols: ['hours', 'score', 'y'], rows: TEST_IDX.map((i) => DATA[i]), lead: (k) => String(TEST_IDX[k]), rowTone: () => 'hot' }),
        col(
          codeBox(PY_SPLIT, 'python', 'split.py'),
          output(OUT_SPLIT, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') }),
        ),
      ),
    ),
  },
  {
    label: 'Classifier',
    title: 'A first classifier, drawn on the plane',
    kind: 'Step',
    body: [
      'A <strong>classifier</strong> predicts a class (here pass or fail). <code>LogisticRegression</code> is the simplest good one: it learns one weight per feature and a bias, and draws a straight <strong>decision line</strong> through the plane. One side is predicted “pass”, the other “fail”.',
      'Each student is a point: hours across, score up. After <code>fit</code>, the learned numbers sit in <code>clf.coef_</code> (the weights) and <code>clf.intercept_</code> (the bias). The line is where 0.30 × hours + 0.66 × score − 40.26 equals 0.',
      'The new student (5 hours, score 60) lands above the line → <code>predict</code> says <code>1</code>, pass. But look at test row 9 (7 hours, score 50): a real pass, yet below the line. This model leans almost only on the score.',
    ],
    example: { title: 'Predict by hand', steps: [
      'New student: 0.30 × 5 + 0.66 × 60 − 40.26 = 1.5 + 39.6 − 40.26 ≈ <strong>+0.84</strong>.',
      'Positive → pass side → <code>predict</code> gives <code>[1]</code>.',
      'Row 9: 0.30 × 7 + 0.66 × 50 − 40.26 ≈ <strong>−5.2</strong> → fail side, which is wrong.',
      'The line is nearly flat at score ≈ 57–61: hours barely count. Step 8 fixes this.',
    ] },
    note: { title: 'In AI', text: 'A neural network’s last layer is often exactly this: weights, a bias and a cut-off. Logistic regression is also the standard baseline to beat.' },
    plain: [
      { term: 'classifier', means: 'A model whose answer is a class from a fixed list, like pass / fail.', everyday: 'A post office sorter putting each letter in one of a few bins.', ai: 'Spam filters, sentiment, image labels.' },
      { term: 'decision line (boundary)', means: 'The border where the model switches its answer from one class to another.', everyday: 'A line on a field: one side is team A’s half.', ai: 'Plotting it shows what a model learned and where it fails.' },
      { term: 'coef_ / intercept_', means: 'The weights (one per feature) and the bias learned by fit; the trailing _ marks “learned”.', everyday: 'A recipe’s amounts, found by tasting: 0.30 of hours, 0.66 of score.', ai: 'In a neural network these are the weights and biases.' },
    ],
    lines: span(code, '# 4. a first classifier', 'clf.predict([[5, 60]])'),
    facts: [
      { label: 'Weights', value: '0.30 · 0.66' },
      { label: 'Bias', value: '−40.26' },
      { label: 'New (5, 60)', value: 'pass', hot: true },
      { label: 'Test', value: '3 of 4 right' },
    ],
    view: () => row(
      studentPlane({ line: PLAIN_LINE, title: 'hours (→) vs score (↑): green = pass, rose = fail',
        marks: { 2: 'test', 6: 'test', 0: 'test', 9: 'test ✗' }, extra: [{ at: [5, 60], label: 'new' }],
        caption: 'Shaded halves: what the model predicts. Row 9 (7, 50) passed but sits on the fail side.' }),
      col(
        codeBox(PY_FIT, 'python', 'fit.py'),
        output(OUT_FIT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'predict_proba',
    title: 'predict_proba: how sure is the model?',
    kind: 'Step',
    body: [
      '<code>predict</code> gives only the final answer. <code>predict_proba</code> gives a <strong>probability</strong> for each class: one row per example, one column per class, each row adding up to 1.',
      'The columns follow <code>clf.classes_</code>, here <code>[0 1]</code>: column 0 is P(fail), column 1 is P(pass). <code>predict</code> simply picks the bigger one, which for two classes means P(pass) ≥ 0.5 → pass.',
      'Look at row 9: the model gives P(pass) = 0.01. It is <strong>wrong and very sure</strong>. That is a warning sign you would never see from <code>predict</code> alone.',
    ],
    example: { steps: [
      'New student (5, 60): <code>[[0.27 0.73]]</code> → 27% fail, 73% pass.',
      '0.27 + 0.73 = 1.00, as every row must.',
      '0.73 ≥ 0.5 → predict says pass.',
      'Need fewer false alarms? Use your own cut-off: pass only if P(pass) ≥ 0.8.',
    ] },
    note: { title: 'In AI', text: 'Real systems act on probabilities: send an email to spam only if P(spam) > 0.9, hand low-confidence cases to a human. An LLM also outputs a probability for every next token.' },
    plain: [
      { term: 'probability', means: 'A number from 0 to 1 for how likely something is; 0.73 means 73%.', everyday: 'A 70% chance of rain.', ai: 'Models output probabilities, then code decides what to do with them.' },
      { term: 'predict_proba', means: 'Returns P(class) for every class and every row; each row sums to 1.', everyday: 'A forecast that says 27% dry, 73% rain, not just “rain”.', ai: 'Lets you rank, set cut-offs and spot unsure answers.' },
      { term: 'classes_', means: 'The class labels in the order of predict_proba’s columns.', everyday: 'The column headings of a score sheet.', ai: 'Always check it before reading column 1 as “the positive class”.' },
      { term: 'threshold (cut-off)', means: 'The probability above which you say “yes”; predict uses 0.5.', everyday: 'Only take an umbrella if rain is over 60%.', ai: 'Moving it trades missed cases against false alarms.' },
    ],
    lines: span(code, '# 5. how sure', 'clf.predict_proba'),
    facts: [
      { label: 'P(pass), new', value: '0.73', hot: true },
      { label: 'P(pass), row 9', value: '0.01', hint: 'wrong and sure' },
      { label: 'Cut-off', value: '0.5' },
    ],
    view: () => {
      const rows: [string, number, number, number, number][] = [
        ['new', 5, 60, 0.27, 0.73], ['2', 2, 30, 1, 0], ['6', 3, 75, 0, 1], ['0', 1, 35, 1, 0], ['9', 7, 50, 0.99, 0.01],
      ];
      return row(
        table({ title: 'clf.predict_proba', sub: 'new student + 4 test rows', cols: ['row', 'hours', 'score', 'P(fail)', 'P(pass)'],
          rows: rows.map((r) => [r[0], r[1], r[2], r[3].toFixed(2), r[4].toFixed(2)]),
          rowTone: (i) => (i === 0 ? 'hot' : ''), colTone: (j) => (j === 4 ? 'keep' : ''), cellTone: (i) => (i === 4 ? 'null' : ''),
          check: { head: 'P(pass), 0.5 = cut', cell: (i) => bar(rows[i][4], rows[i][4] >= 0.5 ? 'pass' : 'fail', rows[i][4] >= 0.5 ? 'keep' : 'null') },
          caption: 'Row 9 really passed: the model is wrong and 99% sure.' }),
        col(
          codeBox(PY_PROBA, 'python', 'proba.py'),
          output(OUT_PROBA, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 6 ? 'drop' : '') }),
        ),
      );
    },
  },
  {
    label: 'Metrics',
    title: 'Metrics: accuracy and the confusion matrix',
    kind: 'Step',
    body: [
      '<code>sklearn.metrics</code> compares true labels with predictions. <code>accuracy_score(y_true, y_pred)</code> is the share that match: 3 of 4 → 0.75. It is the same number <code>score</code> gave.',
      'Accuracy hides <em>which</em> mistakes happen. The <strong>confusion matrix</strong> counts every pair (true class, predicted class). Rows are the truth, columns the prediction, both in the order 0, 1. The diagonal holds the right answers.',
      'Here the one mistake is a <strong>false negative</strong>: a student who passed was predicted to fail. Section 05 adds precision, recall and F1, all built from these four boxes.',
    ],
    example: { steps: [
      'True <code>[0 1 0 1]</code>, predicted <code>[0 1 0 0]</code>.',
      'Rows 2 and 0: true 0, predicted 0 → top-left box = <strong>2</strong>.',
      'Row 6: true 1, predicted 1 → bottom-right = <strong>1</strong>.',
      'Row 9: true 1, predicted 0 → bottom-left = <strong>1</strong> (the miss). Accuracy = (2 + 1) / 4 = 0.75.',
    ] },
    note: { title: 'In AI', text: 'With 99 normal emails and 1 spam, a model that always says “normal” gets 99% accuracy and catches nothing. The confusion matrix shows that at once.' },
    plain: [
      { term: 'accuracy', means: 'Right answers divided by all answers.', everyday: '3 correct out of 4 questions = 75%.', ai: 'Fine for balanced classes; misleading when one class is rare.' },
      { term: 'confusion matrix', means: 'A table counting each (true class, predicted class) pair; the diagonal is correct.', everyday: 'A referee’s tally of right calls and each kind of wrong call.', ai: 'Shows whether a model misses cases or raises false alarms.' },
      { term: 'false negative / false positive', means: 'FN: a real “yes” predicted “no”. FP: a real “no” predicted “yes”.', everyday: 'FN: a smoke alarm silent in a fire. FP: it rings for toast.', ai: 'In medicine an FN can cost far more than an FP, so you tune for it.' },
    ],
    lines: span(code, '# 6. grade it', 'confusion_matrix(y_te'),
    facts: [
      { label: 'Accuracy', value: '0.75', hot: true },
      { label: 'Right', value: '3', hint: 'diagonal' },
      { label: 'False negative', value: '1', hint: 'row 9' },
      { label: 'False positive', value: '0' },
    ],
    view: () => col(
      row(
        table({ title: 'test rows', cols: ['true y', 'predicted'], rows: [[0, 0], [1, 1], [0, 0], [1, 0]], lead: (k) => String(TEST_IDX[k]),
          rowTone: (i) => (i === 3 ? '' : 'keep'), cellTone: (i) => (i === 3 ? 'null' : ''),
          check: { head: 'right?', cell: (i) => (i === 3 ? '✗ FN' : '✓'), tone: (i) => (i === 3 ? 'drop' : 'keep') } }),
        arrow('count pairs'),
        table({ title: 'confusion_matrix', sub: 'rows = truth, columns = prediction', cols: ['', 'pred 0 · fail', 'pred 1 · pass'],
          rows: [['true 0 · fail', 2, 0], ['true 1 · pass', 1, 1]],
          cellTone: (i, j) => (j === 0 ? 'hot' : i === j - 1 ? 'keep' : i === 1 && j === 1 ? 'null' : ''),
          caption: 'Diagonal (green): right. Bottom-left: the false negative.' }),
      ),
      row(
        codeBox(PY_METRICS, 'python', 'metrics.py'),
        output(OUT_METRICS, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Scaling',
    title: 'StandardScaler: one scale for every feature',
    kind: 'Step',
    body: [
      'Hours go from 1 to 9; scores from 25 to 85. Many models treat a difference of 10 the same in both columns, so the big-number column quietly wins. That is why the line in step 4 hardly used hours.',
      '<code>StandardScaler</code> rescales each column to mean 0 and standard deviation 1: <code>(value − mean) / std</code>. <code>fit</code> learns the mean and std of each column; <code>transform</code> applies them. Now 1 unit means “one typical spread” in both columns.',
      '<strong>Fit on the training rows only</strong>, then transform both train and test with those same numbers. If the test rows helped choose the mean, facts about the test would leak into training (<strong>data leakage</strong>) and the test score would look better than real life.',
    ],
    example: { steps: [
      'Fit on the 8 training rows: hours mean 5.375, std 2.23; score mean 56.875, std 16.76.',
      'Row 1 (2 h, 50): (2 − 5.375) / 2.23 = <strong>−1.51</strong>; (50 − 56.875) / 16.76 = <strong>−0.41</strong>.',
      'Test row 2 (2 h, 30) uses the <em>same</em> train numbers: (30 − 56.875) / 16.76 = −1.60.',
      'Negative = below the training average; 0 = exactly average.',
    ] },
    note: { title: 'In AI', text: 'Neural networks train badly on unscaled inputs, so scaling (or normalising) is in nearly every pipeline. Leakage is one of the most common reasons a model scores well in a notebook and badly in production.' },
    plain: [
      { term: 'mean / standard deviation (std)', means: 'Mean: the average. Std: how far values typically sit from the mean.', everyday: 'Class height: average 160 cm, most within ±8 cm of it.', ai: 'Used to put every input on the same scale.' },
      { term: 'StandardScaler', means: 'Turns each column into (value − mean) / std, so it has mean 0 and std 1.', everyday: 'Turning marks from different tests into “how far above or below average”.', ai: 'Standard first step before linear models, KNN and neural nets.' },
      { term: 'fit vs transform', means: 'fit learns numbers from data; transform uses them to change data.', everyday: 'fit: measure the recipe once. transform: cook every meal with it.', ai: 'Fit once on train; transform train, test and live data the same way.' },
      { term: 'data leakage', means: 'Facts from the test (or the future) sneak into training, making scores too good.', everyday: 'A student who saw the exam paper the night before.', ai: 'Fitting the scaler on all rows is the classic leak.' },
    ],
    lines: span(code, '# 7. one scale', 'X_te_s = scaler'),
    facts: [
      { label: 'Mean (train)', value: '5.375 · 56.875' },
      { label: 'Std (train)', value: '2.23 · 16.76' },
      { label: 'Fitted on', value: 'train only', hot: true },
    ],
    view: () => {
      const trS = [[-1.51, -0.41], [0.28, 0.78], [0.28, -0.11], [-0.17, 0.48], [1.62, 0.19], [-1.06, -0.71], [1.18, 1.68], [-0.62, -1.9]];
      const teS = [[-1.51, -1.6], [-1.06, 1.08], [-1.96, -1.31], [0.73, -0.41]];
      return row(
        col(
          table({ title: 'train: fit + transform', sub: '8 rows', cols: ['hours', 'score', '→ hours′', 'score′'],
            rows: TRAIN_IDX.map((i, k) => [DATA[i][0], DATA[i][1], trS[k][0].toFixed(2), trS[k][1].toFixed(2)]), lead: (k) => String(TRAIN_IDX[k]),
            colTone: (j) => (j >= 2 ? 'keep' : ''), rowTone: (i) => (i === 0 ? 'hot' : '') }),
          table({ title: 'test: transform only', sub: '4 rows', cols: ['hours', 'score', '→ hours′', 'score′'],
            rows: TEST_IDX.map((i, k) => [DATA[i][0], DATA[i][1], teS[k][0].toFixed(2), teS[k][1].toFixed(2)]), lead: (k) => String(TEST_IDX[k]),
            colTone: (j) => (j >= 2 ? 'hot' : '') }),
        ),
        col(
          codeBox(PY_SCALE, 'python', 'scale.py'),
          output(OUT_SCALE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i >= 3 ? 'hot' : '') }),
          callout('mean and std come from the <strong>8 train rows</strong>; the test rows only get <code>transform</code>'),
        ),
      );
    },
  },
  {
    label: 'Pipeline',
    title: 'Pipeline: scaler and model as one object',
    kind: 'Step',
    body: [
      'Doing <code>scaler.fit</code>, <code>scaler.transform</code>, <code>clf.fit</code> by hand is easy to get wrong: forget to transform the test rows once and the predictions are nonsense. A <strong>Pipeline</strong> chains the steps into one estimator.',
      '<code>model.fit(X_tr, y_tr)</code> fits the scaler on the training rows, transforms them, then fits the model. <code>model.predict(X_te)</code> runs <code>transform</code> then <code>predict</code>, using the numbers learned from training. Leakage is now impossible by mistake.',
      'With both features on one scale the new line tilts: hours now count. Row 9 (7 h, 50) moves to the pass side and the test score goes from 0.75 to <strong>1.0</strong>. (Why scale changes this model at all: <code>LogisticRegression</code> keeps its weights small by default, which is fair only when the columns share a scale. Section 05 covers it.)',
    ],
    example: { steps: [
      '<code>make_pipeline(StandardScaler(), LogisticRegression(random_state=0))</code>: 2 steps, named automatically.',
      'fit: scaler learns mean / std from 8 rows → model learns from the scaled rows.',
      'predict row 9: scale (7, 50) → (0.73, −0.41) → P(pass) = <strong>0.53</strong> → pass ✓.',
      'Score on the 4 test rows: 4 / 4 = <strong>1.0</strong>.',
    ] },
    note: { title: 'In AI', text: 'Saving a pipeline saves the preprocessing too, so the live app transforms new data exactly as in training. Missing preprocessing at serving time is a classic production bug.' },
    plain: [
      { term: 'Pipeline', means: 'A chain of steps that acts as one estimator: transforms first, a model last.', everyday: 'A car wash line: soap, rinse, dry, always in that order.', ai: 'Keeps training and live predictions exactly the same.' },
      { term: 'make_pipeline', means: 'A short way to build a Pipeline; each step is named after its class in lowercase.', everyday: 'Ordering a set menu instead of each dish separately.', ai: 'model[0] is the scaler, model[-1] the classifier.' },
      { term: 'regularization', means: 'A built-in push to keep weights small, so the model does not over-fit.', everyday: 'A teacher marking down answers that are overly complicated.', ai: 'On by default in LogisticRegression; tuned in Section 05.' },
    ],
    lines: span(code, '# 8. scaler + model', 'model.score(X_te'),
    facts: [
      { label: 'Steps', value: 'scaler → model' },
      { label: 'Test score', value: '1.0', hint: 'was 0.75', hot: true },
      { label: 'Row 9 P(pass)', value: '0.53' },
    ],
    view: () => col(
      chain([{ label: 'X_tr (raw)', w: 110 }, { label: 'StandardScaler', w: 140, tone: 'a', sub: 'fit + transform' }, { label: 'LogisticRegression', w: 160, tone: 'keep', sub: 'fit' }, { label: 'model', w: 80, tone: 'hot' }]),
      row(
        studentPlane({ line: PIPE_LINE, ghostLine: PLAIN_LINE, title: 'pipeline line (blue) vs old line (dashed)',
          marks: { 2: 'test', 6: 'test', 0: 'test', 9: 'test ✓' },
          caption: 'The line now tilts: more hours can make up for a lower score. Row 9 is on the pass side.' }),
        col(
          codeBox(PY_PIPE, 'python', 'pipeline.py'),
          output(OUT_PIPE, { title: 'Output', tone: () => 'keep' }),
        ),
      ),
    ),
  },
  {
    label: 'Mixed columns',
    title: 'ColumnTransformer: numbers and categories in one pipeline',
    kind: 'Concept',
    body: [
      'Real tables mix kinds of column. Numbers need missing values filled and a common scale; text categories like <code>plan</code> need turning into numbers. <code>ColumnTransformer</code> sends each group of columns through its own steps and glues the results side by side.',
      'Here <code>hours</code> and <code>score</code> go through <code>SimpleImputer(strategy="median")</code> then <code>StandardScaler</code>, and <code>plan</code> goes through <code>OneHotEncoder</code>: one 0 / 1 column per plan. 3 input columns become 5: <code>get_feature_names_out()</code> lists them.',
      '<code>handle_unknown="ignore"</code> matters in production. A new customer on the “enterprise” plan, never seen in training, gets 0 in all three plan columns instead of crashing the model.',
    ],
    example: { steps: [
      'Missing hours → filled with the median of the training rows.',
      'plan "pro" → [0, 1, 0] in plan_free, plan_pro, plan_team.',
      'plan "enterprise" (new) → [0, 0, 0], so the prediction still runs: [0].',
      'Wrap it with the model in make_pipeline, and fit, cross-validation and joblib treat it as one object.',
    ] },
    note: { title: 'In AI', text: 'Almost every tabular model in production starts with a ColumnTransformer. Because the imputer, scaler and encoder all live inside the pipeline, they learn from training data only, and the saved file carries them with the model.' },
    plain: [
      { term: 'ColumnTransformer', means: 'Applies different steps to different columns, then joins the results.', everyday: 'A kitchen where vegetables go to one station and meat to another, then meet on one plate.', ai: 'Prepares mixed tables (numbers, categories, text) for one model.' },
      { term: 'SimpleImputer', means: 'Fills missing values with a statistic learned in fit, like the median.', everyday: 'Writing the class average for a missing mark.', ai: 'Lets models that cannot handle NaN train on incomplete data.' },
      { term: 'OneHotEncoder', means: 'Turns one category column into one 0 / 1 column per category.', everyday: 'A form with a tick box for each plan.', ai: 'The standard way to feed categories to linear models.' },
      { term: 'handle_unknown="ignore"', means: 'A category not seen in training becomes all zeros instead of an error.', everyday: 'A new product code still gets through the till as “other”.', ai: 'Keeps a deployed model running when new categories appear.' },
    ],
    lines: span(code, '# 9. numbers and categories', 'mixed = make_pipeline'),
    facts: [
      { label: 'Input columns', value: '3' },
      { label: 'Output columns', value: '5', hot: true },
      { label: 'Unknown plan', value: '[0 0 0]', hint: 'no crash' },
    ],
    view: () => col(
      row(
        table({ title: 'df', sub: '3 mixed columns', cols: ['hours', 'score', 'plan'], wave: true,
          rows: [[1, 35, 'free'], [2, 50, 'pro'], ['NaN', 30, 'free'], [6, 55, 'team'], [8, 85, 'pro'], [3, 75, 'free']],
          cellTone: (i, j) => (i === 2 && j === 0 ? 'null' : j === 2 ? 'a' : '') }),
        arrow('ColumnTransformer'),
        table({ title: 'what goes where', cols: ['columns', 'steps', 'out'], wave: true,
          rows: [['hours, score', 'median fill → scale', '2 columns'], ['plan', 'one-hot', '3 columns']],
          rowTone: (i) => (i === 0 ? 'b' : 'a') }),
      ),
      row(
        codeBox(PY_CT, 'python', 'mixed.py'),
        output(OUT_CT, { title: 'Output', tone: (i) => (i < 2 ? 'hot' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Text → counts',
    title: 'Text to numbers: CountVectorizer',
    kind: 'Step',
    body: [
      'Models need numbers, but messages are text. <code>CountVectorizer</code> builds a <strong>vocabulary</strong> (every word seen during <code>fit</code>, sorted A–Z) and turns each text into a row of <strong>word counts</strong>, one column per word. This is called a <strong>bag of words</strong>: word order is thrown away.',
      'Six short messages give 14 words, so the result is a 6 × 14 table. It is returned as a <strong>sparse matrix</strong> (only the non-zero cells are stored); <code>.toarray()</code> shows it in full.',
      'By default words are lower-cased and 1-letter words such as “a” are dropped. A word not in the vocabulary, like “please”, is simply ignored at <code>transform</code> time.',
    ],
    example: { steps: [
      '“free money now” → free = 1, money = 1, now = 1, all other 11 columns 0.',
      '“win a free prize now”: “a” is dropped → win, free, prize, now = 1 each.',
      'New text “free lunch now please” → free, lunch, now = 1; “please” is unknown → ignored.',
      'Column “now” is 1 in rows 0, 1 and 5: in spam and in a normal message.',
    ] },
    note: { title: 'In AI', text: 'LLMs do the same first job with a tokenizer: text → a list of ids from a fixed vocabulary. Then they use embeddings instead of raw counts, which also keep meaning and order.' },
    plain: [
      { term: 'CountVectorizer', means: 'Learns a vocabulary from texts, then turns each text into word counts.', everyday: 'Tallying how often each word appears in every letter.', ai: 'The classic first step for text classifiers.' },
      { term: 'vocabulary', means: 'The list of all words the vectorizer knows, one column each; see get_feature_names_out().', everyday: 'The word list at the back of a phrase book.', ai: 'LLM tokenizers have vocabularies of 50,000 to 200,000 tokens.' },
      { term: 'bag of words', means: 'A text as word counts only; word order is lost.', everyday: 'Tipping a sentence’s words into a bag and counting them.', ai: '“dog bites man” and “man bites dog” look the same: a known limit.' },
      { term: 'sparse matrix', means: 'A table stored as only its non-zero cells, to save memory.', everyday: 'Writing down only the seats that are taken in a big hall.', ai: 'A real vocabulary has 50,000 columns, nearly all 0 for one email.' },
    ],
    lines: span(code, '# 10. text', 'counts = CountVectorizer()'),
    facts: [
      { label: 'Texts', value: '6' },
      { label: 'Vocabulary', value: '14 words', hot: true },
      { label: 'Matrix', value: '6 × 14' },
      { label: 'Dropped', value: '“a”', hint: '1 letter' },
    ],
    view: () => col(
      table({ title: 'counts.toarray()', sub: '6 texts × 14 words · amber = spam, green = ham', cols: ['text', ...VOCAB],
        rows: TEXTS.map((tx, i) => [tx, ...COUNTS[i]]),
        cellTone: (i, j) => (j === 0 ? (LABELS[i] ? 'a' : 'keep') : COUNTS[i][j - 1] ? 'hot' : ''),
        rowTone: (i) => (i === 1 ? 'hot' : ''), wave: true }),
      row(
        codeBox(PY_COUNT, 'python', 'counts.py'),
        output(OUT_COUNT, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 7 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Spam',
    title: 'A spam classifier in four lines',
    kind: 'Step',
    body: [
      'A Pipeline works on text too: <code>CountVectorizer</code> turns texts into counts, then <code>MultinomialNB</code> (Naive Bayes, a fast classic for word counts) learns which words point to spam. <code>fit</code> and <code>predict</code> now take plain lists of strings.',
      '<code>TfidfVectorizer</code> is a drop-in swap for <code>CountVectorizer</code>. <strong>TF-IDF</strong> gives each word a weight: higher if it is rare across the texts, lower if it is everywhere. Each row is then scaled to length 1.',
      'In “free money now”, <em>money</em> appears in 1 text (weight 0.68), <em>free</em> in 2 (0.56), <em>now</em> in 3 (0.47): the common word counts least.',
    ],
    example: { steps: [
      '“free prize now”: free and prize appear only in spam → P(spam) = <strong>0.93</strong> → 1.',
      '“lunch now?”: lunch is only in normal messages; now is in both → 0.33 → 0.',
      '“call me at noon” → 0.04 → 0, clearly normal.',
      'IDF of “now” (in 3 of 6 texts): ln(7 / 4) + 1 = 1.56; “money” (1 of 6): ln(7 / 2) + 1 = 2.25.',
    ] },
    note: { title: 'In AI', text: 'TF-IDF + a linear model is still a strong, cheap baseline for text classification. Try it before reaching for an LLM; it runs in milliseconds.' },
    plain: [
      { term: 'MultinomialNB (Naive Bayes)', means: 'A classifier that scores each class by how often each word appeared with it in training.', everyday: '“prize” showed up 2 times in spam, never in normal mail: suspicious.', ai: 'One of the first spam filters; still a fast baseline.' },
      { term: 'TF-IDF', means: 'Term frequency × inverse document frequency: a word’s count, weighted up if rare, down if common.', everyday: '“the” tells you nothing; “refund” tells you a lot.', ai: 'Used for search ranking and text features; the idea behind keyword search in RAG.' },
      { term: 'ham', means: 'A normal, wanted message: the opposite of spam.', everyday: 'Letters from friends versus junk mail.', ai: 'The usual name for class 0 in spam datasets.' },
    ],
    lines: span(code, '# 11. a spam classifier', 'spam.predict'),
    facts: [
      { label: '“free prize now”', value: 'spam · 0.93', hot: true },
      { label: '“lunch now?”', value: 'ham · 0.33' },
      { label: '“call me at noon”', value: 'ham · 0.04' },
    ],
    view: () => {
      const nw: [string, number][] = [['free prize now', 0.93], ['lunch now?', 0.33], ['call me at noon', 0.04]];
      return col(
        row(
          chain([{ label: 'texts', w: 70 }, { label: 'CountVectorizer', w: 140, tone: 'a', sub: 'words → counts' }, { label: 'MultinomialNB', w: 130, tone: 'keep', sub: 'counts → spam?' }, { label: '0 or 1', w: 70, tone: 'hot' }], 40),
        ),
        row(
          col(
            table({ title: 'spam.predict_proba(new)[:, 1]', cols: ['new message', 'predict'], rows: nw.map(([m, p]) => [m, p >= 0.5 ? '1 spam' : '0 ham']),
              rowTone: (i) => (i === 0 ? 'a' : ''),
              check: { head: 'P(spam)', cell: (i) => bar(nw[i][1], nw[i][1].toFixed(2), nw[i][1] >= 0.5 ? 'null' : 'keep') } }),
            table({ title: 'TF-IDF of “free money now”', cols: ['word', 'in texts', 'idf', 'weight'],
              rows: [['free', '2 of 6', 1.85, 0.56], ['money', '1 of 6', 2.25, 0.68], ['now', '3 of 6', 1.56, 0.47]],
              colTone: (j) => (j === 3 ? 'hot' : ''), rowTone: (i) => (i === 1 ? 'keep' : '') }),
            output(OUT_SPAM, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : '') }),
          ),
          codeBox(PY_SPAM, 'python', 'spam.py'),
        ),
      );
    },
  },
  {
    label: 'CV + save',
    title: 'Cross-validation, then save the model',
    kind: 'Why it matters',
    body: [
      'One test set of 4 rows is a noisy judge: with random_state 0 to 11 this same pipeline scores 1.0 on some splits and 0.75 on others. <code>cross_val_score(model, X, y, cv=4)</code> cuts all 12 rows into 4 <strong>folds</strong> of 3. It trains 4 times, each time testing on a different fold, so every row is tested exactly once.',
      'The 4 scores are 1.0, 1.0, 0.67, 0.67; their mean, <strong>0.83</strong>, is a steadier estimate than any single split. Passing the whole pipeline matters: the scaler is re-fit inside each fold, so there is no leakage.',
      'Happy with it? Fit once on all rows, then <code>joblib.dump</code> writes the fitted pipeline (scaler numbers and weights) to a file. <code>joblib.load</code> in your app gets the same model back, ready to <code>predict</code>, with no retraining.',
    ],
    example: { steps: [
      'Fold 1 tests rows 0, 1, 6 and trains on the other 9 → 3 / 3 = 1.0.',
      'Fold 3 tests rows 4, 8, 9 → 2 / 3 = 0.67.',
      'Mean: (1 + 1 + 0.67 + 0.67) / 4 = <strong>0.83</strong>.',
      'Save: <code>model.joblib</code> is 1,390 bytes. Loaded back, it predicts (5, 60) → 1 and (2, 40) → 0.',
    ] },
    note: { title: 'Security', text: 'A .joblib file is a pickle: loading it can run code. Only load model files you made or fully trust, and load them with the same scikit-learn version that saved them.' },
    plain: [
      { term: 'cross-validation', means: 'Split the data into k parts; train k times, each time testing on a different part; average the scores.', everyday: 'Four mock exams, each using a different quarter of the questions.', ai: 'The standard way to compare models fairly on small data.' },
      { term: 'fold', means: 'One of the k equal parts the rows are cut into.', everyday: 'One slice of a cake cut into 4.', ai: 'cv=5 or cv=10 are common choices.' },
      { term: 'joblib dump / load', means: 'Save a Python object (here a fitted model) to a file, and read it back later.', everyday: 'Saving a game, then loading it tomorrow right where you left off.', ai: 'Train once in a notebook, then load in an API that serves predictions.' },
    ],
    lines: span(code, '# 12. check', 'model = joblib.load'),
    facts: [
      { label: 'Fold scores', value: '1.0 · 1.0 · 0.67 · 0.67' },
      { label: 'Mean', value: '0.83', hot: true },
      { label: 'Saved', value: 'model.joblib', hint: '1,390 bytes' },
    ],
    view: () => {
      const FOLDS = [[0, 1, 6], [2, 3, 7], [4, 8, 9], [5, 10, 11]];
      const SC = ['1.00', '1.00', '0.67', '0.67'];
      return col(
        table({ title: 'cross_val_score(model, X, y, cv=4)', sub: 'columns = the 12 rows', cols: DATA.map((_, i) => String(i)),
          rows: FOLDS.map((f) => DATA.map((_, i) => (f.includes(i) ? 'test' : '·'))), lead: (k) => `fold ${k + 1}`,
          cellTone: (k, i) => (FOLDS[k].includes(i) ? 'hot' : ''),
          check: { head: 'score', cell: (k) => SC[k], tone: (k) => (SC[k] === '1.00' ? 'keep' : 'a') },
          caption: 'Each row is one training run: fit on the 9 dots, score on the 3 test rows. Mean = <strong>0.83</strong>.' }),
        row(
          codeBox(PY_CV, 'python', 'cv_save.py'),
          output(OUT_CV, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : 'keep') }),
        ),
      );
    },
  },
  {
    label: 'Leakage',
    title: 'Data leakage: a great score from pure noise',
    kind: 'Why it matters',
    body: [
      '<strong>Leakage</strong> means information from the test rows sneaks into training, so the score looks better than the model will ever be. The most common cause is fitting a preparation step, like feature selection or a scaler, on <strong>all</strong> the data before splitting or cross-validating.',
      'The proof: 100 rows of 5,000 <strong>random</strong> columns with <strong>random</strong> labels, so there is nothing to learn and an honest score is about 0.5. Picking the 20 columns that best match the labels using all 100 rows, then cross-validating, scores <strong>0.85</strong>. The columns were chosen by peeking at the test folds’ labels.',
      'Put the selection inside a pipeline and <code>cross_val_score</code> refits it on each training fold only. The score drops to <strong>0.48</strong>, the truth.',
    ],
    example: { steps: [
      'Data: 100 × 5,000 random numbers, labels from a coin flip.',
      'Leaky: SelectKBest on all rows → CV accuracy <strong>0.85</strong>.',
      'Honest: SelectKBest inside the pipeline → CV accuracy <strong>0.48</strong>.',
      'Same model, same data. The only change is where fit happens.',
    ] },
    note: { title: 'In AI', text: 'Other leaks look different but work the same way: the same customer in train and test, a feature recorded after the outcome (like “refund issued” when predicting complaints), or shuffling a time series so the model sees the future. Ask “would I have this at prediction time?” for every feature.' },
    plain: [
      { term: 'data leakage', means: 'Test information reaching the model during training, so scores are too good.', everyday: 'Seeing the exam questions while revising.', ai: 'The most common reason a model that scored 95% fails in production.' },
      { term: 'SelectKBest', means: 'Keeps the k columns that score best against the label in a simple test.', everyday: 'Short-listing the 20 candidates with the best CVs.', ai: 'A quick way to cut thousands of features down; it must be fit on training data only.' },
      { term: 'fit inside the fold', means: 'Each cross-validation round fits every step on that round’s training part only.', everyday: 'Each mock exam is marked without seeing that paper’s answers first.', ai: 'Pipelines do this for you, which is their main job.' },
    ],
    lines: span(code, '# 13. leakage', 'good = cross_val_score'),
    facts: [
      { label: 'Data', value: 'pure noise' },
      { label: 'Leaky CV', value: '0.85', hint: 'a lie', hot: true },
      { label: 'Honest CV', value: '0.48' },
    ],
    view: () => row(
      col(
        table({ title: 'same model, same noise', cols: ['where SelectKBest is fit', 'CV accuracy'], wave: true,
          rows: [['all 100 rows, before CV', '0.85'], ['inside each training fold', '0.48']],
          rowTone: (i) => (i === 0 ? 'drop' : 'keep'),
          check: { head: '', cell: (i) => (i === 0 ? bar(0.85, '', 'drop') : bar(0.48, '', 'keep')) } }),
        callout('Random labels can only be guessed about half the time. Any score far above 0.5 here is leakage.', 'drop'),
      ),
      col(
        codeBox(PY_LEAK, 'python', 'leak.py'),
        output(OUT_LEAK, { title: 'Output', tone: () => 'hot' }),
      ),
    ),
  },
  {
    label: 'Own transformer',
    title: 'Write your own transformer',
    kind: 'Step',
    body: [
      'Any class with <code>fit</code> and <code>transform</code> can sit in a pipeline. Inherit from <code>BaseEstimator</code> and <code>TransformerMixin</code> and you get <code>fit_transform</code>, <code>get_params</code> and <code>set_params</code> for free, so grid search and <code>clone</code> work too.',
      'Three rules make it behave: <code>__init__</code> only stores its settings under the same names (here <code>word</code>); <code>fit</code> learns what it needs and <strong>returns self</strong>; <code>transform</code> uses only what <code>fit</code> learned. <code>TextStats</code> learns nothing, so its fit just returns self.',
      'It turns each text into 2 numbers: word count and how often “free” appears. “get free free stuff” → [4, 2]. Inside a pipeline with a classifier it labels “free stuff for you” as spam and “see you at noon” as not spam.',
    ],
    example: { steps: [
      '"get free free stuff" → 4 words, "free" twice → [[4 2]].',
      'Pipeline predictions: [1 0].',
      'TextStats(word="prize").get_params() → {\'word\': \'prize\'}: read from __init__.',
      'clone(…) makes a fresh, unfitted copy with the same settings, which is what cross-validation does for each fold.',
    ] },
    note: { title: 'In AI', text: 'Custom transformers are how teams package their own cleaning and feature code, so training and serving run exactly the same steps. If __init__ changes or renames a setting, get_params breaks and grid search quietly tunes the wrong thing.' },
    plain: [
      { term: 'BaseEstimator', means: 'A base class that reads settings from __init__ to give get_params and set_params.', everyday: 'A standard form layout every office can read.', ai: 'Lets GridSearchCV set step__word on your own class.' },
      { term: 'TransformerMixin', means: 'Adds fit_transform, which calls fit then transform.', everyday: 'A combo button that does two steps in one press.', ai: 'Pipelines call fit_transform on every step except the last.' },
      { term: 'clone', means: 'A new, unfitted copy of an estimator with the same settings.', everyday: 'A blank copy of a filled-in form, with the same questions.', ai: 'Cross-validation clones the pipeline so each fold starts fresh.' },
    ],
    lines: span(code, '# 14. your own transformer', 'stats.fit(texts'),
    facts: [
      { label: 'fit returns', value: 'self', hot: true },
      { label: '"get free free stuff"', value: '[4 2]' },
      { label: 'Predictions', value: '[1 0]' },
    ],
    view: () => row(
      codeBox(PY_CUSTOM, 'python', 'text_stats.py'),
      col(
        table({ title: 'the contract', cols: ['method', 'must'], wave: true,
          rows: [['__init__', 'store settings, same names, nothing else'], ['fit(X, y)', 'learn from X, return self'], ['transform(X)', 'use only what fit learned'], ['get_params', 'free from BaseEstimator']],
          rowTone: (i) => (i === 1 ? 'hot' : '') }),
        output(OUT_CUSTOM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Model zoo',
    title: 'The main classifiers, compared on real data',
    kind: 'Toolkit',
    body: [
      'Every scikit-learn model has the same fit / predict API, so comparing them is a loop. The data here is real and ships with scikit-learn: 569 breast tumours with 30 measurements each, 62.7 percent benign. <code>cross_validate</code> scores each model on 5 stratified folds with several metrics at once.',
      'Always start with a <strong>baseline</strong>: always guessing the majority class scored 0.627 accuracy. Logistic regression (0.979), an RBF <strong>SVM</strong> (0.977), gradient boosting (0.970), a random forest (0.967) and k nearest neighbours (0.965) all beat it easily; a single decision tree (0.926) overfits and lags behind.',
      'Fit times differ a lot: the random forest took 325 ms per fold against 8 ms for logistic regression. Models that use distances or margins (KNN, SVM, logistic regression) go in a pipeline with StandardScaler; tree models do not need scaling.',
    ],
    example: { title: 'Which model first?', steps: [
      'Any table: a dummy baseline, then logistic regression.',
      'Mixed numeric features, best accuracy: HistGradientBoosting.',
      'Small, clean data with clear margins: SVC.',
      'Need to explain one decision: a shallow decision tree.',
    ] },
    note: { title: 'In practice', text: 'On tabular data, gradient-boosted trees (HistGradientBoosting, XGBoost, LightGBM) are usually the strongest; deep learning wins on images, text and audio. Try the simple model first and keep it if the difference is small.' },
    plain: [
      { term: 'baseline', means: 'A trivial model every real model must beat.', everyday: 'Guessing “sunny” every day in a dry city.', ai: 'DummyClassifier: 0.627.' },
      { term: 'ensemble', means: 'Many models combined; forests average trees, boosting adds trees that fix earlier errors.', everyday: 'Asking a panel instead of one person.', ai: 'Random forest, gradient boosting.' },
      { term: 'SVM', means: 'Finds the boundary with the widest margin between classes; the RBF kernel allows curved boundaries.', everyday: 'Drawing the widest road between two villages.', ai: 'Strong on small, clean data.' },
    ],
    lines: span(code, '# 15. compare models', "scoring=['accuracy', 'f1']"),
    facts: [
      { label: 'Dummy baseline', value: '0.627 accuracy' },
      { label: 'Logistic regression', value: '0.979', hot: true },
      { label: 'Decision tree', value: '0.926' },
      { label: 'Random forest fit', value: '325 ms per fold' },
    ],
    view: () => row(
      table({ title: '5-fold accuracy', cols: ['accuracy', 'F1'], lead: (i) => ['dummy', 'logistic', 'k nearest', 'decision tree', 'random forest', 'hist grad boost', 'SVM (RBF)'][i],
        rows: [['0.627', '0.771'], ['0.979', '0.983'], ['0.965', '0.973'], ['0.926', '0.941'], ['0.967', '0.974'], ['0.970', '0.977'], ['0.977', '0.982']],
        rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_ZOO, 'python', 'compare_models.py'), output(OUT_ZOO, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Regression',
    title: 'Regression: linear, Ridge, Lasso, and MAE, RMSE, R²',
    kind: 'Toolkit',
    body: [
      'For a number to predict, the API is the same and the metrics change. The diabetes data (also built in) has 442 patients, 10 features and a disease-progression score with mean 152 and spread 77. <strong>MAE</strong> is the average miss, <strong>RMSE</strong> punishes big misses more, and <strong>R²</strong> is the share of variation explained (0 means no better than predicting the mean).',
      'Plain linear regression got MAE 45.1 and R² 0.359 against MAE 58.3 for always predicting the mean. <strong>Ridge</strong> adds an L2 penalty that shrinks coefficients; <strong>Lasso</strong> adds an L1 penalty that sets some exactly to zero, so it also selects features.',
      'The penalty strength alpha matters: Lasso with alpha 1 zeroed 8 of 10 coefficients and dropped R² to 0.278; alpha 0.1 kept 7 and almost matched plain regression. Choose alpha by cross-validation, never on the test set.',
    ],
    example: { title: 'Reading regression scores', steps: [
      'MAE 45: predictions are off by about 45 points on average.',
      'RMSE 56 above MAE: a few large misses.',
      'R² 0.36: the features explain about a third of the variation.',
      'Baseline R² 0: always predicting the mean.',
    ] },
    note: { title: 'In practice', text: 'Report MAE in the target’s own units to people, because it is easy to picture. Use Ridge when features are correlated and Lasso when you suspect only a few matter (04 Regression &amp; Classification goes deeper).' },
    plain: [
      { term: 'MAE / RMSE', means: 'Average size of the error; RMSE squares errors first, so big misses count more.', everyday: 'Average lateness vs punishing very late trains harder.', ai: 'Forecasts, price models.' },
      { term: 'R²', means: 'Share of the target’s variation the model explains.', everyday: 'How much of the exam result study hours explain.', ai: '0.359 here.' },
      { term: 'Ridge vs Lasso', means: 'L2 penalty shrinks coefficients; L1 sets some to zero.', everyday: 'Trimming every branch vs cutting some off.', ai: 'Regularised linear models.' },
    ],
    lines: span(code, '# 16. regression', 'R2 %.3f'),
    facts: [
      { label: 'Linear R²', value: '0.359', hot: true },
      { label: 'Mean baseline MAE', value: '58.3' },
      { label: 'Lasso alpha 1', value: '8 zero coefficients' },
      { label: 'Lasso alpha 0.1', value: 'R² 0.355' },
    ],
    view: () => row(
      table({ title: 'test set (111 patients)', cols: ['MAE', 'RMSE', 'R²'], lead: (i) => ['linear', 'ridge α=1', 'lasso α=1', 'lasso α=0.1', 'predict mean'][i],
        rows: [['45.1', '56.4', '0.359'], ['44.9', '56.5', '0.357'], ['48.3', '59.9', '0.278'], ['45.3', '56.6', '0.355'], ['58.3', '', '0.000']],
        rowTone: (i) => (i === 2 || i === 4 ? 'drop' : i === 0 ? 'keep' : '') }),
      col(codeBox(PY_REG, 'python', 'regression.py'), output(OUT_REG, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Report & tuning',
    title: 'classification_report, ROC AUC, thresholds and random search',
    kind: 'Toolkit',
    body: [
      '<code>classification_report</code> prints precision, recall and F1 for every class in one call: 0.943 for malignant and 0.967 for benign on 143 test tumours. <code>roc_auc_score</code> on the predicted probabilities (0.9952) measures how well the model ranks, whatever threshold you pick.',
      'The threshold is a business choice. Raising it from 0.5 to 0.9 before calling a tumour benign raised precision from 0.967 to 0.988 but cut recall to 0.889: fewer malignant tumours called benign, more benign ones sent for a second check.',
      '<code>RandomizedSearchCV</code> samples settings from ranges instead of trying every combination as GridSearchCV does: 8 random settings of a random forest, 4 folds each, found a cross-validated AUC of 0.9948. With many settings, random search finds good ones far faster.',
    ],
    example: { title: 'Evaluating a classifier properly', steps: [
      'Per-class precision, recall, F1: classification_report.',
      'Ranking quality: roc_auc_score on predict_proba.',
      'Pick the threshold from the cost of each mistake.',
      'Tune with RandomizedSearchCV inside cross-validation.',
    ] },
    note: { title: 'In practice', text: 'For imbalanced data, look at precision, recall and average precision (PR AUC) rather than accuracy, and use StratifiedKFold; for time-ordered data use TimeSeriesSplit (04 Model Evaluation, 05 Hyperparameter Tuning).' },
    plain: [
      { term: 'classification report', means: 'Precision, recall, F1 and support for every class.', everyday: 'A school report with a mark per subject.', ai: 'First look at any classifier.' },
      { term: 'ROC AUC', means: 'Chance a random positive scores higher than a random negative.', everyday: 'How often the better candidate gets the higher mark.', ai: '0.9952 here.' },
      { term: 'random search', means: 'Try random settings from ranges.', everyday: 'Tasting random dishes from a big menu.', ai: 'Faster than grid search.' },
    ],
    lines: span(code, '# 17. full report, threshold, random search', 'search.best_score_'),
    facts: [
      { label: 'Test accuracy', value: '0.958' },
      { label: 'ROC AUC', value: '0.9952', hot: true },
      { label: 'Threshold 0.9', value: 'precision 0.988, recall 0.889' },
      { label: 'Random search', value: '8 settings, AUC 0.9948' },
    ],
    view: () => row(
      table({ title: 'threshold for “benign”', cols: ['precision', 'recall'], lead: (i) => ['0.5', '0.9'][i],
        rows: [['0.967', '0.967'], ['0.988', '0.889']], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_REPORT, 'python', 'report_tune.py'), output(OUT_REPORT, { title: 'Output', tone: (i) => (i === 9 ? 'keep' : i === 11 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Inspect & cluster',
    title: 'Feature importance, PCA, k-means, and handy utilities',
    kind: 'Toolkit',
    body: [
      'A forest’s <code>feature_importances_</code> ranked worst perimeter first. <code>permutation_importance</code> shuffles one feature at a time on the <strong>test</strong> set and measures the drop: the top three were worst radius, worst perimeter and worst area, each tiny (0.004 AUC) because those correlated features stand in for each other.',
      '<code>PCA</code> after scaling squeezed 30 features into 2 that keep 63.2 percent of the variance. <code>KMeans</code> on those 2 found the clearest grouping at k = 2 (silhouette 0.508, falling to 0.466 at k = 4), which matches the two kinds of tumour without ever seeing the labels.',
      '<code>set_output(transform="pandas")</code> makes transformers return DataFrames with column names; <code>MinMaxScaler</code> maps to 0–1 ([1, 5, 9] → [0, 0.5, 1]); <code>LabelEncoder</code> turns string targets into 0, 1, … and back. Use it for y only; features use OneHotEncoder or OrdinalEncoder.',
    ],
    example: { title: 'Which tool', steps: [
      'Which features matter, honestly: permutation_importance on test data.',
      'See or compress many features: PCA.',
      'Find groups without labels: KMeans, choose k by silhouette.',
      'Keep column names through a pipeline: set_output(transform="pandas").',
    ] },
    note: { title: 'Watch out', text: 'Impurity importances favour features with many distinct values and are measured on training data. Permutation importance on held-out data is more honest, but correlated features share the credit, so a feature can look unimportant only because a twin covers for it.' },
    plain: [
      { term: 'permutation importance', means: 'Score drop when one feature’s values are shuffled.', everyday: 'Taking one player off the pitch to see how much worse the team does.', ai: 'Model inspection.' },
      { term: 'PCA', means: 'New axes that keep the most variance, in order.', everyday: 'Photographing a 3D object from its most informative angle.', ai: '30 → 2 features, 63.2 percent kept.' },
      { term: 'silhouette', means: 'How well each point fits its own cluster versus the next, from −1 to 1.', everyday: 'Whether each guest is at the right table.', ai: 'Choosing k for k-means.' },
    ],
    lines: span(code, '# 18. inspect and cluster', "le.inverse_transform([1])"),
    facts: [
      { label: 'Top impurity feature', value: 'worst perimeter' },
      { label: 'PCA, 2 components', value: '63.2 percent', hot: true },
      { label: 'Best k', value: '2 (silhouette 0.508)' },
      { label: 'MinMax [1, 5, 9]', value: '[0, 0.5, 1]' },
    ],
    view: () => row(
      table({ title: 'k-means on 2 PCA components', cols: ['silhouette'], lead: (i) => 'k = ' + (i + 2),
        rows: [['0.508'], ['0.477'], ['0.466']], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_INSPECT, 'python', 'inspect_cluster.py'), output(OUT_INSPECT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Fifteen questions interviewers ask about scikit-learn',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise whose output proves it.',
      'The most asked are 1 (fit versus transform), 3 (leakage), 6 (when 95% accuracy is bad) and 7 (imbalanced classes). Many interviews also hand you a notebook and ask you to find the leak: look for anything fit before the split.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a value from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Newer scikit-learn (1.10) is renaming LogisticRegression’s C to alpha, with alpha = 1 / C, so a bigger alpha means a simpler model. Most tutorials and interviewers still say C; know both and say which you mean.' },
    view: () => row(col(...SK_QA.slice(0, 8)), col(...SK_QA.slice(8))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise in your own editor before you look at the output. All five use the same 1,000 rows with 5% positives, split 70 / 30 with stratify. The answers were printed by running the solutions (the last part of the code panel) with scikit-learn 1.10 on Python 3.13.',
      'Exercises 1, 2 and 4 tell one story: accuracy hid a useless model, and two simple fixes, class weights or a lower threshold, raised recall on the rare class from 0.8 to 0.93.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Write the code without looking at the solution.',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one thing, like the weights or the threshold, and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Plot precision and recall against the threshold with precision_recall_curve, and pick the threshold that keeps precision above 0.8 with the highest recall.' },
    lines: span(code, '# 19. practice', 'print("P8"'),
    view: () => row(
      col(...SK_PRACTICE_CARDS),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 0 ? 'drop' : i === 2 || i === 5 ? 'keep' : '') })),
    ),
  },
  ],
};
