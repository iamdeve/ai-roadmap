// 05 · Model Evaluation: a test set and a baseline, the confusion matrix by
// hand, precision / recall / F1, the threshold and the cost of each mistake,
// ROC and AUC, the precision-recall curve, MAE / RMSE / R², cross-validation
// (k-fold, stratified, time series), learning curves, comparing two models
// fairly, and evaluating LLM apps. Also: ten interview questions with model
// answers and five practice exercises with checked answers.
//
// Drawn as flat 2D diagrams: the split bar, the 10-patient table, the 2 × 2
// confusion matrix, the ROC and PR curves (scikit-learn's own points), fold
// tables. Every output below was printed by Python 3.11 with NumPy 1.25.2 and
// scikit-learn 1.3.0 (run, not typed). The snippets ran one after another in
// one Python session, so later ones reuse X_tr, model, s, skf, forest. The
// practice answers were added later and printed by Python 3.13 with NumPy 2.5.5
// and scikit-learn 1.10.0; each solution runs on its own.

import { span } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- code panel
const code = `# 1. a test set and a baseline to beat
from sklearn.datasets import make_classification
from sklearn.model_selection import (
    train_test_split)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import (
    LogisticRegression)
X, y = make_classification(n_samples=2000,
    n_features=5, n_informative=3,
    n_redundant=0, n_clusters_per_class=1,
    weights=[0.9], flip_y=0.01,
    class_sep=0.8, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y,
    random_state=0)
dummy = DummyClassifier().fit(X_tr, y_tr)
model = LogisticRegression().fit(X_tr, y_tr)
print(dummy.score(X_te, y_te))   # 0.896
print(model.score(X_te, y_te))   # 0.918

# 2. the confusion matrix, 10 patients
from sklearn.metrics import confusion_matrix
y_true = [1, 1, 0, 0, 1, 0, 1, 0, 0, 0]
score = [.95, .8, .7, .6, .55, .4, .3, .2, .1, .05]
y_pred = [int(s >= 0.5) for s in score]
print(confusion_matrix(y_true, y_pred))
# [[4 2]   TN FP
#  [1 3]]  FN TP

# 3. precision, recall, F1
from sklearn.metrics import (
    precision_score, recall_score, f1_score)
p = model.predict(X_te)
print(precision_score(y_te, p))  # 0.667
print(recall_score(y_te, p))     # 0.423
print(f1_score(y_te, p))         # 0.518

# 4. move the threshold
s = model.predict_proba(X_te)[:, 1]
p = s >= 0.2                     # not 0.5
print(recall_score(y_te, p))     # 0.788

# 5. ROC curve and AUC
from sklearn.metrics import (
    roc_curve, roc_auc_score)
fpr, tpr, thr = roc_curve(y_te, s)
print(roc_auc_score(y_te, s))    # 0.932

# 6. precision-recall curve
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score)
prec, rec, thr = precision_recall_curve(
    y_te, s)
print(average_precision_score(y_te, s))  # 0.621

# 7. regression: MAE, RMSE, R2
from sklearn.metrics import (mean_absolute_error,
    mean_squared_error, r2_score)
y_real = [200, 250, 300, 350, 400]
pred_b = [200, 250, 300, 350, 300]
print(mean_absolute_error(y_real, pred_b))  # 20.0
mse = mean_squared_error(y_real, pred_b)
print(mse ** 0.5)                # 44.7
print(r2_score(y_real, pred_b))  # 0.6

# 8. cross-validation: k folds, mean ± std
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score)
skf = StratifiedKFold(5, shuffle=True,
                      random_state=0)
f1 = cross_val_score(LogisticRegression(),
    X_tr, y_tr, cv=skf, scoring="f1")
print(f1.mean(), f1.std())       # 0.41 0.06

# 9. learning curve: more rows, better?
from sklearn.model_selection import (
    learning_curve)
from sklearn.ensemble import (
    RandomForestClassifier)
forest = RandomForestClassifier(random_state=0)
n, tr, va = learning_curve(forest, X_tr, y_tr,
    train_sizes=[100, 200, 400, 800, 1200],
    cv=skf, scoring="f1")
print(va.mean(axis=1))           # 0.30 .. 0.65

# 10. compare two models on the same folds
rf = cross_val_score(forest, X_tr, y_tr,
                     cv=skf, scoring="f1")
d = rf - f1
print(d.mean(), d.std())         # 0.24 0.10
forest.fit(X_tr, y_tr)           # test: once
pred = forest.predict(X_te)
print(f1_score(y_te, pred))      # 0.63

# 11. LLM apps: an eval set and a score
evals = [("Capital of France?", "Paris"),
         ("2 + 2 =", "4")]
answers = ["Paris", "4."]
ok = [a == g for a, (q, g) in zip(answers, evals)]
print(sum(ok) / len(evals))      # 0.5

# 12. practice: solutions (each runs on its own)
# P1. metrics by hand
tp, fp, fn, tn = 40, 10, 20, 930
precision, recall = tp / (tp + fp), tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print("P1 accuracy", (tp + tn) / 1000, "precision", precision,
      "recall", round(recall, 3), "F1", round(f1, 3))

# P2. the accuracy trap
from sklearn.metrics import accuracy_score, recall_score
y_true = [1] * 10 + [0] * 990          # 1% fraud
y_none = [0] * 1000                    # "never fraud"
print("P2 accuracy", accuracy_score(y_true, y_none),
      "recall", recall_score(y_true, y_none))

# P3. macro, weighted and micro F1
from sklearn.metrics import f1_score
t = ["cat"] * 8 + ["dog"] * 8 + ["fox"] * 2
p = ["cat"] * 8 + ["dog"] * 7 + ["cat"] + ["cat", "dog"]
for avg in ["macro", "weighted", "micro"]:
    print("P3", avg, round(f1_score(t, p, average=avg), 3))

# P4. choose a threshold for recall >= 0.9
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
X, y = make_classification(n_samples=2000, n_features=5, n_informative=3,
    n_redundant=0, n_clusters_per_class=1, weights=[0.9], flip_y=0.01,
    class_sep=0.8, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
s = LogisticRegression().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
prec, rec, thr = precision_recall_curve(y_te, s)
i = np.where(rec[:-1] >= 0.9)[0][-1]   # highest threshold that keeps recall >= 0.9
print("P4 threshold", round(float(thr[i]), 3), "recall", round(float(rec[i]), 2),
      "precision", round(float(prec[i]), 2))

# P5. class_weight="balanced"
from sklearn.metrics import precision_score
for cw in [None, "balanced"]:
    pred = LogisticRegression(class_weight=cw).fit(X_tr, y_tr).predict(X_te)
    print("P5", cw, "recall", round(recall_score(y_te, pred), 2),
          "precision", round(precision_score(y_te, pred), 2))`;

// ---------------------------------------------------------------- snippets + real outputs
const PY_DATA = `from sklearn.datasets import make_classification
from sklearn.model_selection import (
    train_test_split)
X, y = make_classification(n_samples=2000,
    n_features=5, n_informative=3,
    n_redundant=0, n_clusters_per_class=1,
    weights=[0.9], flip_y=0.01,
    class_sep=0.8, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y,
    random_state=0)
print(len(y_tr), "train,", y_tr.sum(), "sick")
print(len(y_te), "test, ", y_te.sum(), "sick")`;
const OUT_DATA = `1500 train, 158 sick
500 test,  52 sick`;

const PY_BASE = `from sklearn.dummy import DummyClassifier
from sklearn.linear_model import (
    LogisticRegression)
dummy = DummyClassifier().fit(X_tr, y_tr)
model = LogisticRegression().fit(X_tr, y_tr)
print("dummy", dummy.score(X_te, y_te))
print("model", model.score(X_te, y_te))`;
const OUT_BASE = `dummy 0.896
model 0.918`;

const PY_CM = `from sklearn.metrics import confusion_matrix
y_true = [1, 1, 0, 0, 1, 0, 1, 0, 0, 0]
score = [.95, .8, .7, .6, .55, .4, .3, .2, .1, .05]
y_pred = [int(s >= 0.5) for s in score]
print(y_pred)
print(confusion_matrix(y_true, y_pred))
tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred).ravel()
print("TP", tp, "FP", fp, "FN", fn, "TN", tn)`;
const OUT_CM = `[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
[[4 2]
 [1 3]]
TP 3 FP 2 FN 1 TN 4`;

const PY_PRF = `from sklearn.metrics import (
    precision_score, recall_score, f1_score)
print(precision_score(y_true, y_pred))
print(recall_score(y_true, y_pred))
print(round(f1_score(y_true, y_pred), 3))
p = model.predict(X_te)
print(confusion_matrix(y_te, p).ravel())
print(round(precision_score(y_te, p), 2),
      round(recall_score(y_te, p), 2),
      round(f1_score(y_te, p), 2))`;
const OUT_PRF = `0.6
0.75
0.667
[437  11  30  22]
0.67 0.42 0.52`;

const PY_THR = `s = model.predict_proba(X_te)[:, 1]
print("  t  TP  FP  FN  screen  spam")
for t in [0.1, 0.2, 0.3, 0.5, 0.7]:
    p = s >= t
    tp = (p & (y_te == 1)).sum()
    fp = (p & (y_te == 0)).sum()
    fn = (~p & (y_te == 1)).sum()
    screen = 1 * fp + 50 * fn
    spam = 10 * fp + 1 * fn
    print(f"{t:3} {tp:3} {fp:3} {fn:3}"
          f" {screen:7} {spam:5}")`;
const OUT_THR = `  t  TP  FP  FN  screen  spam
0.1  48  81   4     281   814
0.2  41  40  11     590   411
0.3  33  20  19     970   219
0.5  22  11  30    1511   140
0.7   5   3  47    2353    77`;

const PY_ROC = `from sklearn.metrics import (
    roc_curve, roc_auc_score)
fpr, tpr, thr = roc_curve(y_te, s)
print(len(thr), "thresholds")
print("AUC test set:",
      round(roc_auc_score(y_te, s), 3))
print("AUC 10 patients:",
      round(roc_auc_score(y_true, score), 3))`;
const OUT_ROC = `58 thresholds
AUC test set: 0.932
AUC 10 patients: 0.792`;

const PY_PR = `from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score)
prec, rec, thr = precision_recall_curve(
    y_te, s)
ap = average_precision_score(y_te, s)
print("AP:", round(ap, 3))
print("random guess:", y_te.mean())`;
const OUT_PR = `AP: 0.621
random guess: 0.104`;

const PY_REG = `from sklearn.metrics import (mean_absolute_error,
    mean_squared_error, r2_score)
y_real = [200, 250, 300, 350, 400]
pred_a = [220, 230, 320, 330, 420]
pred_b = [200, 250, 300, 350, 300]
for pred in (pred_a, pred_b, [300] * 5):
    mae = mean_absolute_error(y_real, pred)
    mse = mean_squared_error(y_real, pred)
    r2 = r2_score(y_real, pred)
    print(mae, round(mse ** 0.5, 1), round(r2, 2))`;
const OUT_REG = `20.0 20.0 0.92
20.0 44.7 0.6
60.0 70.7 0.0`;

const PY_CV = `from sklearn.model_selection import (KFold,
    StratifiedKFold, cross_val_score)
kf = KFold(5, shuffle=True, random_state=0)
skf = StratifiedKFold(5, shuffle=True,
                      random_state=0)
for cv in (kf, skf):
    folds = cv.split(X_tr, y_tr)
    print([y_tr[b].sum() for a, b in folds])
    f1 = cross_val_score(LogisticRegression(),
        X_tr, y_tr, cv=cv, scoring="f1")
    print(f1.round(2), round(f1.mean(), 2),
          "±", round(f1.std(), 2))`;
const OUT_CV = `[34, 32, 27, 36, 29]
[0.49 0.27 0.39 0.5  0.47] 0.42 ± 0.09
[31, 31, 32, 32, 32]
[0.32 0.36 0.41 0.49 0.45] 0.41 ± 0.06`;

const PY_TS = `from sklearn.model_selection import (
    TimeSeriesSplit)
for a, b in TimeSeriesSplit(4).split(range(10)):
    print(list(a), list(b))`;
const OUT_TS = `[0, 1] [2, 3]
[0, 1, 2, 3] [4, 5]
[0, 1, 2, 3, 4, 5] [6, 7]
[0, 1, 2, 3, 4, 5, 6, 7] [8, 9]`;

const PY_LC = `from sklearn.model_selection import (
    learning_curve)
from sklearn.ensemble import (
    RandomForestClassifier)
forest = RandomForestClassifier(random_state=0)
sizes = [100, 200, 400, 800, 1200]
for m in (LogisticRegression(), forest):
    n, tr, va = learning_curve(m, X_tr, y_tr,
        train_sizes=sizes, cv=skf, scoring="f1")
    print("train", tr.mean(axis=1).round(2))
    print("valid", va.mean(axis=1).round(2))`;
const OUT_LC = `train [0.52 0.49 0.39 0.5  0.44]
valid [0.24 0.34 0.34 0.42 0.41]
train [1. 1. 1. 1. 1.]
valid [0.3  0.42 0.57 0.62 0.65]`;

const PY_CMP = `def cv_f1(m):
    return cross_val_score(m, X_tr, y_tr,
                           cv=skf, scoring="f1")
lr = cv_f1(LogisticRegression())
rf = cv_f1(forest)
d = rf - lr
print("logistic", lr.round(2))
print("forest  ", rf.round(2))
print("diff    ", d.round(2))
print("mean", round(d.mean(), 2),
      "±", round(d.std(), 2))
forest.fit(X_tr, y_tr)   # once, at the end
pred = forest.predict(X_te)
print("test F1", round(f1_score(y_te, pred), 2))`;
const OUT_CMP = `logistic [0.32 0.36 0.41 0.49 0.45]
forest   [0.71 0.58 0.72 0.58 0.65]
diff     [0.39 0.21 0.31 0.09 0.2 ]
mean 0.24 ± 0.1
test F1 0.63`;

const PY_LLM = `evals = [("Capital of France?", "Paris"),
         ("2 + 2 =", "4"),
         ("Largest planet?", "Jupiter"),
         ("Opposite of hot?", "cold")]
answers = ["Paris", "4.", "It is Jupiter.",
           "Cold"]
def norm(t):
    return t.lower().strip(" .")
gold = [g for q, g in evals]
pairs = list(zip(answers, gold))
strict = [a == g for a, g in pairs]
loose = [norm(a) == norm(g) for a, g in pairs]
print(strict, sum(strict) / len(evals))
print(loose, sum(loose) / len(evals))`;
const OUT_LLM = `[True, False, False, False] 0.25
[True, True, False, True] 0.75`;

/** A grading prompt for an LLM judge. Shown as text only: no model was called. */
const JUDGE = `You grade answers to quiz questions.
Question:  Largest planet?
Reference: Jupiter
Answer:    It is Jupiter.
Same meaning as the reference?
Reply PASS or FAIL, then one reason.`;

const PY_PRACTICE = `# P1. metrics by hand
tp, fp, fn, tn = 40, 10, 20, 930
precision, recall = tp / (tp + fp), tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print("P1 accuracy", (tp + tn) / 1000, "precision", precision,
      "recall", round(recall, 3), "F1", round(f1, 3))

# P2. the accuracy trap
from sklearn.metrics import accuracy_score, recall_score
y_true = [1] * 10 + [0] * 990          # 1% fraud
y_none = [0] * 1000                    # "never fraud"
print("P2 accuracy", accuracy_score(y_true, y_none),
      "recall", recall_score(y_true, y_none))

# P3. macro, weighted and micro F1
from sklearn.metrics import f1_score
t = ["cat"] * 8 + ["dog"] * 8 + ["fox"] * 2
p = ["cat"] * 8 + ["dog"] * 7 + ["cat"] + ["cat", "dog"]
for avg in ["macro", "weighted", "micro"]:
    print("P3", avg, round(f1_score(t, p, average=avg), 3))

# P4. choose a threshold for recall >= 0.9
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
X, y = make_classification(n_samples=2000, n_features=5, n_informative=3,
    n_redundant=0, n_clusters_per_class=1, weights=[0.9], flip_y=0.01,
    class_sep=0.8, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
s = LogisticRegression().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
prec, rec, thr = precision_recall_curve(y_te, s)
i = np.where(rec[:-1] >= 0.9)[0][-1]   # highest threshold that keeps recall >= 0.9
print("P4 threshold", round(float(thr[i]), 3), "recall", round(float(rec[i]), 2),
      "precision", round(float(prec[i]), 2))

# P5. class_weight="balanced"
from sklearn.metrics import precision_score
for cw in [None, "balanced"]:
    pred = LogisticRegression(class_weight=cw).fit(X_tr, y_tr).predict(X_te)
    print("P5", cw, "recall", round(recall_score(y_te, pred), 2),
          "precision", round(precision_score(y_te, pred), 2))`;
const OUT_PRACTICE = `P1 accuracy 0.97 precision 0.8 recall 0.667 F1 0.727
P2 accuracy 0.99 recall 0.0
P3 macro 0.588
P3 weighted 0.784
P3 micro 0.833
P4 threshold 0.135 recall 0.9 precision 0.45
P5 None recall 0.42 precision 0.67
P5 balanced recall 0.88 precision 0.38`;

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const ME_QA = [
  card('1. Why is accuracy not enough?', 'On imbalanced data a model that always says “healthy” is mostly right. Here the dummy scores 0.896 and the real model only 0.918 (step 1), yet the model finds just 42% of sick patients. Always compare with a baseline and look at precision and recall.'),
  card('2. Precision vs recall, in plain words?', 'Precision: of the ones I flagged, how many were right (0.667). Recall: of the real positives, how many I found (0.423, step 3). F1 is their harmonic mean (0.518), high only when both are.'),
  card('3. When do you favour recall, and when precision?', 'Recall when missing a case is costly: disease screening, fraud, safety filters. Precision when a false alarm is costly: spam that hides real mail, sending a customer to collections. Move the threshold to trade one for the other (0.2 lifted recall to 0.788, step 4).'),
  card('4. What do ROC AUC and average precision measure?', 'Both judge the ranking of scores over all thresholds. AUC 0.932 (step 5) is the chance a random positive outranks a random negative. On rare positives the precision-recall curve is more honest: average precision 0.621 (step 6).'),
  card('5. MAE, RMSE or R² for regression?', 'MAE is the average miss in the target’s own units (20.0). RMSE squares misses first, so one big error weighs more (44.7). R² is the share of variance explained (0.6, step 7). Use RMSE when big misses hurt most.'),
  card('6. Why cross-validation, and which kind?', 'One split is one noisy number; k folds give a mean and a spread (F1 0.41 ± 0.06, step 8). Stratified folds keep the class balance; time-series folds always train on the past and test on the future; group folds keep one user’s rows together.'),
  card('7. What does a learning curve tell you?', 'Train and validation score against the number of rows. A big gap that narrows as rows grow means more data will help (forest validation F1 0.30 → 0.65, step 9). Both low and flat means the model is too simple.'),
  card('8. How do you compare two models fairly?', 'Same folds, same metric, look at the per-fold difference and its spread (forest beats logistic by 0.24 ± 0.10, step 10). Then score the winner on the test set once. Beware tiny differences inside the noise.'),
  card('9. What is data leakage? Give examples.', 'Information from outside the training rows reaching the model: scaling or selecting features on all rows before the split, duplicates across train and test, a feature recorded after the outcome, future rows in a time series. Scores look great, production fails.'),
  card('10. How do you evaluate an LLM app?', 'Build an eval set of real questions with expected answers, score automatically where you can (exact or normalised match, step 11), use rubric grading or an LLM judge for open answers, and track it on every prompt or model change, alongside cost and latency.'),
];

const ME_PRACTICE = [
  card('1. Metrics by hand', '1,000 transactions: TP 40, FP 10, FN 20, TN 930. Compute accuracy, precision, recall and F1 on paper.'),
  card('2. The accuracy trap', '10 frauds in 1,000. A model that never predicts fraud: what are its accuracy and recall?'),
  card('3. Macro, weighted, micro F1', '18 animals: 8 cats, 8 dogs, 2 foxes. Both foxes and one dog are mislabelled. Why is macro F1 so much lower than micro F1?'),
  card('4. Pick a threshold for a recall target', 'On the lesson’s data, find the highest threshold that keeps recall at least 0.9. What precision do you pay for it?'),
  card('5. Class weights', 'Refit logistic regression with class_weight="balanced". How do recall and precision move, and when would you want that?'),
  card('6. Say it out loud', 'Explain to a product manager, with no maths, why a 99% accurate fraud model can be useless, and which two numbers you would show instead.', 'keep'),
];

// ---------------------------------------------------------------- data for the drawings (from the runs)
/** The 10 patients of steps 2–5, sorted by the model's score. */
const PATIENTS: [string, number, number][] = [
  ['A', 1, 0.95], ['B', 1, 0.8], ['C', 0, 0.7], ['D', 0, 0.6], ['E', 1, 0.55],
  ['F', 0, 0.4], ['G', 1, 0.3], ['H', 0, 0.2], ['I', 0, 0.1], ['J', 0, 0.05],
];
const outcome = (truth: number, sc: number, t = 0.5) =>
  (sc >= t ? (truth ? 'TP' : 'FP') : (truth ? 'FN' : 'TN'));
const outTone = (o: string): Tone => (o === 'TP' || o === 'TN' ? 'keep' : o === 'FP' ? 'a' : 'null');

/** roc_curve(y_te, s): (false positive rate, true positive rate), all 58 points. */
const ROC: [number, number][] = [[0, 0], [0, 0.019], [0, 0.077], [0.004, 0.077], [0.004, 0.096], [0.007, 0.096], [0.007, 0.212], [0.009, 0.212], [0.009, 0.231], [0.018, 0.231], [0.018, 0.269], [0.02, 0.269], [0.02, 0.327], [0.022, 0.327], [0.022, 0.365], [0.025, 0.365], [0.025, 0.442], [0.029, 0.442], [0.029, 0.519], [0.031, 0.519], [0.031, 0.538], [0.036, 0.538], [0.036, 0.558], [0.038, 0.558], [0.038, 0.596], [0.04, 0.596], [0.04, 0.635], [0.045, 0.635], [0.045, 0.654], [0.049, 0.654], [0.049, 0.673], [0.06, 0.673], [0.06, 0.692], [0.062, 0.692], [0.062, 0.712], [0.065, 0.712], [0.065, 0.75], [0.071, 0.75], [0.071, 0.769], [0.083, 0.769], [0.083, 0.788], [0.096, 0.788], [0.096, 0.846], [0.127, 0.846], [0.127, 0.885], [0.129, 0.885], [0.129, 0.904], [0.145, 0.904], [0.145, 0.923], [0.275, 0.923], [0.275, 0.942], [0.402, 0.942], [0.402, 0.962], [0.404, 0.962], [0.404, 0.981], [0.504, 0.981], [0.504, 1], [1, 1]];

/** precision_recall_curve(y_te, s): (recall, precision), repeated points dropped. */
const PR: [number, number][] = [[1.0,0.104],[1.0,0.105],[1.0,0.106],[1.0,0.107],[1.0,0.108],[1.0,0.109],[1.0,0.11],[1.0,0.111],[1.0,0.112],[1.0,0.113],[1.0,0.114],[1.0,0.115],[1.0,0.116],[1.0,0.117],[1.0,0.118],[1.0,0.119],[1.0,0.12],[1.0,0.121],[1.0,0.122],[1.0,0.123],[1.0,0.124],[1.0,0.125],[1.0,0.126],[1.0,0.127],[1.0,0.128],[1.0,0.129],[1.0,0.13],[1.0,0.131],[1.0,0.132],[1.0,0.133],[1.0,0.134],[1.0,0.135],[1.0,0.136],[1.0,0.137],[1.0,0.138],[1.0,0.139],[1.0,0.14],[1.0,0.141],[1.0,0.142],[1.0,0.143],[1.0,0.144],[1.0,0.145],[1.0,0.146],[1.0,0.147],[1.0,0.148],[1.0,0.149],[1.0,0.15],[1.0,0.151],[1.0,0.152],[1.0,0.153],[1.0,0.154],[1.0,0.155],[1.0,0.156],[1.0,0.157],[1.0,0.158],[1.0,0.159],[1.0,0.16],[1.0,0.161],[1.0,0.162],[1.0,0.163],[1.0,0.164],[1.0,0.165],[1.0,0.166],[1.0,0.167],[1.0,0.168],[1.0,0.169],[1.0,0.17],[1.0,0.171],[1.0,0.172],[1.0,0.173],[1.0,0.174],[1.0,0.175],[1.0,0.176],[1.0,0.177],[1.0,0.178],[1.0,0.179],[1.0,0.18],[1.0,0.181],[1.0,0.182],[1.0,0.183],[1.0,0.184],[1.0,0.185],[1.0,0.186],[1.0,0.187],[0.981,0.184],[0.981,0.185],[0.981,0.186],[0.981,0.187],[0.981,0.188],[0.981,0.189],[0.981,0.19],[0.981,0.191],[0.981,0.192],[0.981,0.193],[0.981,0.194],[0.981,0.195],[0.981,0.196],[0.981,0.197],[0.981,0.198],[0.981,0.199],[0.981,0.2],[0.981,0.201],[0.981,0.202],[0.981,0.203],[0.981,0.204],[0.981,0.205],[0.981,0.206],[0.981,0.207],[0.981,0.208],[0.981,0.209],[0.981,0.21],[0.981,0.211],[0.981,0.212],[0.981,0.213],[0.981,0.214],[0.981,0.215],[0.981,0.216],[0.981,0.217],[0.981,0.218],[0.981,0.219],[0.981,0.22],[0.962,0.216],[0.962,0.217],[0.942,0.214],[0.942,0.215],[0.942,0.216],[0.942,0.217],[0.942,0.218],[0.942,0.219],[0.942,0.22],[0.942,0.221],[0.942,0.222],[0.942,0.223],[0.942,0.224],[0.942,0.225],[0.942,0.226],[0.942,0.227],[0.942,0.228],[0.942,0.229],[0.942,0.23],[0.942,0.231],[0.942,0.232],[0.942,0.233],[0.942,0.234],[0.942,0.236],[0.942,0.237],[0.942,0.238],[0.942,0.239],[0.942,0.24],[0.942,0.241],[0.942,0.243],[0.942,0.244],[0.942,0.245],[0.942,0.246],[0.942,0.247],[0.942,0.249],[0.942,0.25],[0.942,0.251],[0.942,0.253],[0.942,0.254],[0.942,0.255],[0.942,0.257],[0.942,0.258],[0.942,0.259],[0.942,0.261],[0.942,0.262],[0.942,0.263],[0.942,0.265],[0.942,0.266],[0.942,0.268],[0.942,0.269],[0.942,0.271],[0.942,0.272],[0.942,0.274],[0.942,0.275],[0.942,0.277],[0.942,0.278],[0.942,0.28],[0.942,0.282],[0.942,0.283],[0.942,0.285],[0.923,0.281],[0.923,0.282],[0.923,0.284],[0.923,0.286],[0.923,0.287],[0.923,0.289],[0.923,0.291],[0.923,0.293],[0.923,0.294],[0.923,0.296],[0.923,0.298],[0.923,0.3],[0.923,0.302],[0.923,0.304],[0.923,0.306],[0.923,0.308],[0.923,0.31],[0.923,0.312],[0.923,0.314],[0.923,0.316],[0.923,0.318],[0.923,0.32],[0.923,0.322],[0.923,0.324],[0.923,0.327],[0.923,0.329],[0.923,0.331],[0.923,0.333],[0.923,0.336],[0.923,0.338],[0.923,0.34],[0.923,0.343],[0.923,0.345],[0.923,0.348],[0.923,0.35],[0.923,0.353],[0.923,0.356],[0.923,0.358],[0.923,0.361],[0.923,0.364],[0.923,0.366],[0.923,0.369],[0.923,0.372],[0.923,0.375],[0.923,0.378],[0.923,0.381],[0.923,0.384],[0.923,0.387],[0.923,0.39],[0.923,0.393],[0.923,0.397],[0.923,0.4],[0.923,0.403],[0.923,0.407],[0.923,0.41],[0.923,0.414],[0.923,0.417],[0.923,0.421],[0.923,0.425],[0.904,0.42],[0.904,0.423],[0.904,0.427],[0.904,0.431],[0.904,0.435],[0.904,0.439],[0.904,0.443],[0.904,0.448],[0.885,0.442],[0.885,0.447],[0.865,0.441],[0.846,0.436],[0.846,0.44],[0.846,0.444],[0.846,0.449],[0.846,0.454],[0.846,0.458],[0.846,0.463],[0.846,0.468],[0.846,0.473],[0.846,0.478],[0.846,0.484],[0.846,0.489],[0.846,0.494],[0.846,0.5],[0.846,0.506],[0.827,0.5],[0.808,0.494],[0.788,0.488],[0.788,0.494],[0.788,0.5],[0.788,0.506],[0.788,0.512],[0.788,0.519],[0.788,0.526],[0.769,0.519],[0.769,0.526],[0.769,0.533],[0.769,0.541],[0.769,0.548],[0.769,0.556],[0.75,0.549],[0.75,0.557],[0.75,0.565],[0.75,0.574],[0.731,0.567],[0.712,0.561],[0.712,0.569],[0.692,0.562],[0.692,0.571],[0.673,0.565],[0.673,0.574],[0.673,0.583],[0.673,0.593],[0.673,0.603],[0.673,0.614],[0.654,0.607],[0.654,0.618],[0.654,0.63],[0.635,0.623],[0.635,0.635],[0.635,0.647],[0.615,0.64],[0.596,0.633],[0.596,0.646],[0.577,0.638],[0.558,0.63],[0.558,0.644],[0.538,0.636],[0.538,0.651],[0.538,0.667],[0.519,0.659],[0.519,0.675],[0.5,0.667],[0.481,0.658],[0.462,0.649],[0.442,0.639],[0.442,0.657],[0.442,0.676],[0.423,0.667],[0.404,0.656],[0.385,0.645],[0.365,0.633],[0.365,0.655],[0.346,0.643],[0.327,0.63],[0.327,0.654],[0.308,0.64],[0.288,0.625],[0.269,0.609],[0.269,0.636],[0.25,0.619],[0.231,0.6],[0.231,0.632],[0.231,0.667],[0.231,0.706],[0.231,0.75],[0.212,0.733],[0.212,0.786],[0.192,0.769],[0.173,0.75],[0.154,0.727],[0.135,0.7],[0.115,0.667],[0.096,0.625],[0.096,0.714],[0.077,0.667],[0.077,0.8],[0.077,1.0],[0.058,1.0],[0.038,1.0],[0.019,1.0],[0.0,1.0]];

// ---------------------------------------------------------------- views
type XY = [number, number];

/** One bar cut into named parts, drawn to scale (e.g. 1,500 train rows, 500 test rows). */
function splitBar(parts: { n: number; label: string; sub: string; tone: Tone; dash?: number }[], w = 860): string {
  const total = parts.reduce((a, p) => a + p.n, 0), H = 58, top = 4, bh = 32;
  let x = 2, g = '';
  parts.forEach((p) => {
    const pw = ((w - 4) * p.n) / total;
    g += `<rect class="pg t-${p.tone}" x="${x}" y="${top}" width="${pw - 3}" height="${bh}" rx="6"/>`;
    for (let k = 1; k < (p.dash ?? 0); k += 1) {
      const dx = x + (k * (pw - 3)) / p.dash!;
      g += `<g class="ln"><line x1="${dx}" y1="${top + 3}" x2="${dx}" y2="${top + bh - 3}"/></g>`;
    }
    g += `<text class="lb t-${p.tone}" x="${x + 10}" y="${top + bh / 2}">${p.label}</text>`;
    g += `<text class="tk" style="text-anchor:start" x="${x + 2}" y="${top + bh + 13}">${p.sub}</text>`;
    x += pw;
  });
  return `<figure class="plane"><svg viewBox="0 0 ${w} ${H}" width="${w}" height="${H}" role="img">${g}</svg></figure>`;
}

/** A line chart over named x positions. `dash` draws a series dashed (e.g. the training score). */
function lineChart(o: { cats: string[]; series: { name: string; vals: number[]; tone: Tone; dash?: boolean; dy?: number }[]; y: XY; yStep: number; w: number; h: number; xLabel: string; title?: string; caption?: string }): string {
  const L = 40, R = 78, T = 12, B = 38, n = o.cats.length;
  const px = (i: number) => L + 16 + (i * (o.w - L - R - 32)) / (n - 1);
  const py = (v: number) => T + ((o.y[1] - v) / (o.y[1] - o.y[0])) * (o.h - T - B);
  let g = '';
  for (let v = o.y[0]; v <= o.y[1] + 1e-9; v += o.yStep) {
    g += `<line class="grid" x1="${L}" y1="${py(v)}" x2="${o.w - R + 10}" y2="${py(v)}"/><text class="tk" style="text-anchor:end" x="${L - 6}" y="${py(v)}">${v.toFixed(1)}</text>`;
  }
  g += `<line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${o.w - R + 10}" y2="${py(o.y[0])}"/><line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${L}" y2="${T}"/>`;
  o.cats.forEach((c, i) => { g += `<text class="tk" x="${px(i)}" y="${o.h - B + 13}">${c}</text>`; });
  g += `<text class="tk" style="font-weight:600" x="${(L + o.w - R) / 2}" y="${o.h - 8}">${o.xLabel}</text>`;
  o.series.forEach((s) => {
    g += `<polyline class="cv t-${s.tone}${s.dash ? ' dash' : ''}" points="${s.vals.map((v, i) => `${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(' ')}"/>`;
    s.vals.forEach((v, i) => { g += `<circle class="pp t-${s.tone}" cx="${px(i).toFixed(1)}" cy="${py(v).toFixed(1)}" r="3.5"/>`; });
    g += `<text class="lb t-${s.tone}" x="${px(n - 1) + 9}" y="${py(s.vals[n - 1]) + (s.dy ?? 0)}">${s.name}</text>`;
  });
  return `<figure class="plane">${o.title ? `<figcaption><b>${o.title}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${o.w} ${o.h}" width="${o.w}" height="${o.h}" role="img">${g}</svg>
    ${o.caption ? `<p class="cap">${o.caption}</p>` : ''}</figure>`;
}

/** The 2 × 2 confusion matrix with its four names. */
const cmTable = (tn: number, fp: number, fn: number, tp: number, title = 'confusion matrix', sub = 'rows = truth') => table({
  title, sub, cols: ['', 'pred 0', 'pred 1'],
  rows: [['true 0', `TN ${tn}`, `FP ${fp}`], ['true 1', `FN ${fn}`, `TP ${tp}`]],
  cellTone: (i, j) => (j === 0 ? '' : i === j - 1 ? 'keep' : i === 0 ? 'a' : 'null'),
});

const patientTable = (t: number, o: Partial<Parameters<typeof table>[0]> = {}) => table({
  title: '10 patients', sub: 'sorted by score', cols: ['truth', 'score', 'pred', 'result'],
  rows: PATIENTS.map(([, tr, sc]) => [tr, sc, sc >= t ? 1 : 0, outcome(tr, sc, t)]),
  lead: (i) => PATIENTS[i][0],
  cellTone: (i, j) => (j === 0 && PATIENTS[i][1] ? 'hot' : j === 3 ? outTone(outcome(PATIENTS[i][1], PATIENTS[i][2], t)) : ''),
  cutAfter: PATIENTS.filter((p) => p[2] >= t).length, cutLabel: `threshold ${t}: above the line → predict sick`, ...o,
});

/** An x / y plane from 0 to 1 for the ROC and PR curves. */
const unitPlane = (o: Partial<Parameters<typeof plane>[0]>) => plane({ x: [0, 1], y: [0, 1], unit: 250, step: 0.2, padL: 30, ...o });

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '05-model-evaluation',
  code,
  factsTitle: 'The score',
  factsFoot: 'Pick the metric from the cost of each mistake, then measure it on data the model never saw.',
  steps: [
  {
    label: 'Baseline',
    title: 'A score means nothing without a test set and a baseline',
    kind: 'Concept',
    body: [
      '<strong>Model evaluation</strong> answers one question: how well will this model do on data it has never seen? The data here is made up: 2,000 patients, 5 test results each, and a label: 1 = sick, 0 = healthy. Only about 1 in 10 is sick, like a real screening.',
      'Recap of the three parts (Supervised Learning and Data Preprocessing): the <strong>training set</strong> fits the model, a <strong>validation set</strong> (or cross-validation, step 8) picks between models and settings, and the <strong>test set</strong> is locked away and used <strong>once</strong>, at the very end.',
      'Before any real model, score a <strong>baseline</strong>: the dumbest model that could work. <code>DummyClassifier</code> always predicts the most common label, “healthy”. It gets <strong>0.896</strong> accuracy without looking at a single test result. The real model gets 0.918: only 2.2 points better. Is that good? Steps 2 to 6 find out.',
    ],
    example: { title: 'Count the rows', steps: [
      '2,000 rows, <code>test_size=0.25</code> → 1,500 train, 500 test. <code>stratify=y</code> keeps the sick share equal: 158 / 1,500 and 52 / 500, both about 10.5%.',
      'The dummy says “healthy” for all 500 test patients: right on the 448 healthy ones, wrong on the 52 sick ones.',
      'Accuracy = 448 / 500 = <strong>0.896</strong>. It found 0 of the 52 sick patients.',
      'Logistic regression: 0.918, so 459 of 500 right. Which 41 it got wrong is the next step.',
    ] },
    note: { title: 'In AI', text: 'Every score you report needs a baseline next to it: “always the most common class”, “predict the average”, or the old system. A model that cannot beat it has learned nothing useful.' },
    plain: [
      { term: 'model evaluation', means: 'Measuring how well a trained model works on data it has never seen.', everyday: 'A driving test on real roads, not in the car park you practised in.', ai: 'Decides which model ships and warns you when a live model gets worse.' },
      { term: 'baseline (DummyClassifier)', means: 'A trivial model whose score any real model must beat; DummyClassifier always predicts the most common label.', everyday: 'A weather forecast of “same as today” is right surprisingly often.', ai: 'Shows at once when a high accuracy is just the class mix.' },
      { term: 'accuracy', means: 'The share of predictions that are right: right / all.', everyday: '459 right answers out of 500 questions = 0.918.', ai: 'Fine when classes are balanced; misleading when one class is rare.' },
      { term: 'test set, used once', means: 'Labelled rows never used for fitting or choosing; scored a single time at the end.', everyday: 'An exam paper nobody saw before the exam.', ai: 'Each extra look at the test set leaks a little of it into your choices.' },
    ],
    lines: span(code, '# 1. a test set', 'print(model.score'),
    facts: [
      { label: 'Train / test', value: '1,500 / 500' },
      { label: 'Sick in test', value: '52', hint: '10.4%' },
      { label: 'Dummy accuracy', value: '0.896', hint: 'finds 0 sick' },
      { label: 'Model accuracy', value: '0.918', hot: true },
    ],
    view: () => col(
      splitBar([
        { n: 1500, label: 'train · 1,500 rows', sub: 'fit here; cross-validation folds (step 8) do the validation job', tone: 'keep', dash: 5 },
        { n: 500, label: 'test · 500', sub: 'locked · used once', tone: 'a' },
      ]),
      row(
        codeBox(PY_DATA, 'python', 'data.py'),
        col(output(OUT_DATA, { title: 'Output · data.py' }),
          codeBox(PY_BASE, 'python', 'baseline.py'), output(OUT_BASE, { title: 'Output · baseline.py', tone: (i) => (i === 0 ? 'a' : 'keep') })),
      ),
    ),
  },
  {
    label: 'Confusion matrix',
    title: 'The confusion matrix, by hand',
    kind: 'Step',
    body: [
      'A classifier usually outputs a <strong>score</strong> from 0 to 1: how sure it is that the patient is sick. A <strong>threshold</strong> turns the score into a yes / no: score ≥ 0.5 → predict sick (1). Take 10 patients, sorted by score, and cut at 0.5.',
      'Each patient now lands in one of four boxes. <strong>TP</strong> (true positive): sick, and flagged. <strong>TN</strong> (true negative): healthy, and cleared. <strong>FP</strong> (false positive): healthy, but flagged: a false alarm. <strong>FN</strong> (false negative): sick, but cleared: a missed case.',
      'Counting the four boxes gives the <strong>confusion matrix</strong> (first met in the Scikit-learn lesson). scikit-learn puts the truth in rows and the prediction in columns, both in the order 0, 1, so the layout is <code>[[TN, FP], [FN, TP]]</code>. <code>.ravel()</code> flattens it into those 4 numbers.',
    ],
    example: { title: 'Sort the 10 into boxes', steps: [
      'Above the line (score ≥ 0.5): A, B, E are sick → <strong>3 TP</strong>. C, D are healthy → <strong>2 FP</strong>.',
      'Below the line: G is sick (score 0.3) → <strong>1 FN</strong>. F, H, I, J are healthy → <strong>4 TN</strong>.',
      'Check: 3 + 2 + 1 + 4 = 10 patients. Right answers: TP + TN = 7, so accuracy = 7 / 10 = 0.7.',
      'The 500-patient test set from step 1: TN 437, FP 11, FN 30, TP 22 (step 3 prints it).',
    ] },
    note: { title: 'In AI', text: 'Every classification metric in this lesson (accuracy, precision, recall, F1, ROC, PR) is built from these four counts. When a metric confuses you, go back to the four boxes.' },
    plain: [
      { term: 'score / threshold', means: 'The score is the model’s 0-to-1 confidence; the threshold is the cut-off above which it says “yes”.', everyday: 'A pass mark: 50 points or more passes the exam.', ai: 'predict() uses 0.5; you can pick any threshold from predict_proba.' },
      { term: 'TP · TN · FP · FN', means: 'True positive, true negative, false positive (false alarm), false negative (miss). “Positive” means predicted 1.', everyday: 'A smoke alarm: rings for a fire (TP), stays quiet (TN), rings for toast (FP), misses a fire (FN).', ai: 'Fraud, spam and disease models are judged by how many of each they make.' },
      { term: 'confusion matrix', means: 'A 2 × 2 table of the four counts: rows = truth, columns = prediction.', everyday: 'A referee’s tally of right calls and each kind of wrong call.', ai: 'The first thing to print after any classifier.' },
      { term: '.ravel()', means: 'A NumPy method that flattens a table into one row of numbers.', everyday: 'Reading a 2 × 2 grid left to right, top to bottom.', ai: 'tn, fp, fn, tp = confusion_matrix(...).ravel() is a common one-liner.' },
    ],
    lines: span(code, '# 2. the confusion', '#  [1 3]]'),
    facts: [
      { label: 'TP', value: '3', hint: 'A, B, E', hot: true },
      { label: 'FP', value: '2', hint: 'C, D · false alarms' },
      { label: 'FN', value: '1', hint: 'G · missed' },
      { label: 'TN', value: '4' },
    ],
    view: () => row(
      patientTable(0.5),
      col(
        codeBox(PY_CM, 'python', 'confusion.py'),
        row(
          cmTable(4, 2, 1, 3, 'confusion_matrix', 'threshold 0.5'),
          output(OUT_CM, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') }),
        ),
      ),
    ),
  },
  {
    label: 'Precision · recall',
    title: 'Precision, recall and F1: why accuracy lies',
    kind: 'Step',
    body: [
      '<strong>Precision</strong> = TP / (TP + FP): of the patients the model <em>flagged</em>, how many are really sick? It punishes false alarms. <strong>Recall</strong> = TP / (TP + FN): of the patients who <em>are</em> sick, how many did it find? It punishes misses.',
      '<strong>F1</strong> joins the two into one number: 2 × P × R / (P + R), the <em>harmonic mean</em>. It is high only when both are high; if either is near 0, F1 is near 0.',
      'On the 500 test patients the model’s 0.918 accuracy hides a recall of <strong>0.42</strong>: it misses 30 of the 52 sick people. The dummy’s 0.896 hides a recall of <strong>0</strong>. With a rare class, accuracy is mostly a count of easy healthy cases.',
    ],
    example: { title: '10 patients (TP 3, FP 2, FN 1)', steps: [
      'Precision = 3 / (3 + 2) = <strong>0.6</strong>: 3 of the 5 flagged are sick.',
      'Recall = 3 / (3 + 1) = <strong>0.75</strong>: 3 of the 4 sick are found.',
      'F1 = 2 × 0.6 × 0.75 / (0.6 + 0.75) = 0.9 / 1.35 = <strong>0.667</strong>.',
      'Test set: precision 22 / 33 = 0.67, recall 22 / 52 = 0.42, F1 = 2 × 0.67 × 0.42 / 1.09 ≈ 0.52.',
    ] },
    note: { title: 'In AI', text: 'Model cards and papers report precision, recall and F1 per class for exactly this reason. scikit-learn’s classification_report prints all three for every class in one call.' },
    plain: [
      { term: 'precision', means: 'TP / (TP + FP): the share of “yes” predictions that are right.', everyday: 'Of 5 mushrooms you picked as edible, 3 really are: precision 0.6.', ai: 'Matters when false alarms are costly: blocking a real customer’s card.' },
      { term: 'recall', means: 'TP / (TP + FN): the share of real positives the model found.', everyday: 'Of 4 edible mushrooms in the wood, you found 3: recall 0.75.', ai: 'Matters when misses are costly: a missed cancer, a missed fraud.' },
      { term: 'F1 (harmonic mean)', means: '2 × P × R / (P + R): one score that is high only when precision and recall are both high.', everyday: 'A 0.9 and a 0.1 average to 0.5, but their F1 is only 0.18.', ai: 'The usual single number for rare-class tasks.' },
    ],
    lines: span(code, '# 3. precision', '# 0.518'),
    facts: [
      { label: 'Accuracy', value: '0.918', hint: 'looks fine' },
      { label: 'Precision', value: '0.67', hint: '22 / 33' },
      { label: 'Recall', value: '0.42', hint: '22 / 52 found', hot: true },
      { label: 'F1', value: '0.52' },
    ],
    view: () => col(
      table({ title: 'four scores, three models', cols: ['metric', 'formula', '10 patients', 'test · model', 'test · dummy'],
        rows: [
          ['accuracy', '(TP + TN) / all', '7 / 10 = 0.70', '0.918', '0.896'],
          ['precision', 'TP / (TP + FP)', '3 / 5 = 0.60', '22 / 33 = 0.67', '0 / 0 · none flagged'],
          ['recall', 'TP / (TP + FN)', '3 / 4 = 0.75', '22 / 52 = 0.42', '0 / 52 = 0'],
          ['F1', '2PR / (P + R)', '0.667', '0.52', '0'],
        ],
        cellTone: (i, j) => (j === 0 ? 'hot' : i === 0 && j >= 3 ? 'keep' : i === 2 && j >= 3 ? 'null' : '') }),
      row(
        codeBox(PY_PRF, 'python', 'prf.py'),
        col(
          output(OUT_PRF, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'drop' : '') }),
          callout('[TN FP FN TP] = [437 11 30 22]<br>30 sick patients sent home', 'drop'),
        ),
      ),
    ),
  },
  {
    label: 'Threshold · cost',
    title: 'Move the threshold, pick it by the cost of each mistake',
    kind: 'Step',
    body: [
      'The threshold 0.5 is only a default. <strong>Lower</strong> it and more patients are flagged: recall goes up, but so do false alarms, so precision usually goes down. <strong>Raise</strong> it and the reverse happens. One model, many possible trade-offs.',
      'So which threshold? Put a price on each mistake. <strong>Cancer screening</strong>: a missed case (FN) is far worse than a false alarm (FP) that leads to one more test, say 50 to 1. <strong>Spam filter</strong> (if “sick” were “spam”): a real email lost in the spam folder (FP) is worse than one spam in the inbox (FN), say 10 to 1.',
      'Total cost = cost(FP) × FP + cost(FN) × FN, for each threshold. Screening is cheapest at the lowest threshold tried, <strong>0.1</strong>; the spam price list is cheapest at the highest, <strong>0.7</strong>. Same model, same counts, opposite choices.',
    ],
    example: { title: 'Price the mistakes', steps: [
      'Threshold 0.5: FP 11, FN 30. Screening cost = 1 × 11 + 50 × 30 = <strong>1,511</strong>.',
      'Threshold 0.1: FP 81, FN 4. Screening cost = 81 + 50 × 4 = <strong>281</strong>: 5× cheaper, though 81 healthy people get a second test.',
      'Spam prices at 0.1: 10 × 81 + 4 = 814. At 0.7: 10 × 3 + 47 = <strong>77</strong>.',
      'Recall at 0.2 is 41 / 52 = 0.79, almost double the 0.42 at 0.5.',
    ] },
    note: { title: 'In AI', text: 'Choose the threshold on validation data, never on the test set. In real products the costs come from the business: what a chargeback costs, what a lost customer costs, what a missed diagnosis costs.' },
    plain: [
      { term: 'precision-recall trade-off', means: 'Moving the threshold raises one of precision and recall and usually lowers the other.', everyday: 'A strict bouncer lets in fewer troublemakers, and turns away more good guests.', ai: 'Every deployed classifier sits at one chosen point on this trade-off.' },
      { term: 'cost of an error', means: 'A price you put on each FP and each FN, from what that mistake costs in real life.', everyday: 'Missing a flight costs more than getting to the airport an hour early.', ai: 'Turns “which model is best?” into a sum you can compute.' },
      { term: 'predict_proba(X)[:, 1]', means: 'The model’s score for class 1, for every row; [:, 1] takes the second column of the result.', everyday: 'Reading only the “chance of rain” column of a weather table.', ai: 'The raw score you threshold yourself instead of using predict().' },
    ],
    lines: span(code, '# 4. move the threshold', '# 0.788'),
    facts: [
      { label: 'At 0.5', value: 'recall 0.42', hint: 'FN 30' },
      { label: 'At 0.1', value: 'recall 0.92', hint: 'FP 81' },
      { label: 'Screening best', value: '0.1 · cost 281', hot: true },
      { label: 'Spam best', value: '0.7 · cost 77' },
    ],
    view: () => {
      const T = [0.1, 0.2, 0.3, 0.5, 0.7], TP = [48, 41, 33, 22, 5], FP = [81, 40, 20, 11, 3];
      return row(
        codeBox(PY_THR, 'python', 'threshold.py'),
        col(
          output(OUT_THR, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 5 ? 'a' : i === 4 ? 'hot' : '') }),
          lineChart({ w: 330, h: 190, cats: T.map(String), y: [0, 1], yStep: 0.5, xLabel: 'threshold', title: 'test set: precision and recall',
            series: [
              { name: 'recall', vals: TP.map((v) => v / 52), tone: 'keep' },
              { name: 'precision', vals: TP.map((v, i) => v / (v + FP[i])), tone: 'a', dy: -8 },
            ] }),
        ),
      );
    },
  },
  {
    label: 'ROC · AUC',
    title: 'The ROC curve and AUC: every threshold at once',
    kind: 'Concept',
    body: [
      'Instead of picking one threshold, try them <strong>all</strong>. For each one, plot the <strong>false positive rate</strong> FPR = FP / (FP + TN), the share of healthy people falsely flagged, against the <strong>true positive rate</strong> TPR = TP / (TP + FN), which is recall. The line through all the points is the <strong>ROC curve</strong>.',
      'A useless model that guesses at random lies on the dashed diagonal. A perfect one goes straight up to (0, 1). <strong>AUC</strong> is the area under the curve: 0.5 for random, 1.0 for perfect. Here it is <strong>0.932</strong>.',
      'AUC has a plain meaning: pick one random sick patient and one random healthy one; AUC is the chance the model gives the sick one the higher score. It does not depend on any threshold, so it is good for comparing models before you choose one.',
    ],
    example: { title: 'AUC of the 10 patients, by hand', steps: [
      '4 sick × 6 healthy = 24 pairs. Count the pairs where the sick patient scores higher.',
      'A (0.95) and B (0.8) beat all 6 healthy → 12. E (0.55) beats F, H, I, J → 4. G (0.3) beats H, I, J → 3.',
      '12 + 4 + 3 = 19 of 24 → AUC = 19 / 24 = <strong>0.792</strong>, the same as <code>roc_auc_score</code>.',
      'On the test curve, threshold 0.5 sits at FPR 11 / 448 = 0.025, TPR 0.42; threshold 0.2 at FPR 40 / 448 = 0.089, TPR 0.79.',
    ] },
    note: { title: 'Watch out', text: 'With a rare positive class, FPR stays tiny even with many false alarms (448 healthy people dilute them), so ROC curves and AUC can look better than the model feels in use. The next step shows the curve that does not hide this.' },
    plain: [
      { term: 'TPR / FPR', means: 'TPR = TP / (TP + FN), the share of sick found (recall). FPR = FP / (FP + TN), the share of healthy falsely flagged.', everyday: 'A metal detector: how many real knives it beeps on, and how many belt buckles.', ai: 'The two axes of every ROC plot.' },
      { term: 'ROC curve', means: 'TPR against FPR for every possible threshold, joined into one line.', everyday: 'Trying every sensitivity setting on a smoke alarm and writing down catches and false alarms.', ai: 'The standard picture of a binary classifier’s quality.' },
      { term: 'AUC', means: 'Area under the ROC curve, from 0.5 (random) to 1.0 (perfect): the chance a random positive outscores a random negative.', everyday: 'How often a judge ranks the better of two cooks higher, over many random pairs.', ai: 'A threshold-free score for ranking models: fraud, ads, search.' },
    ],
    lines: span(code, '# 5. ROC curve', '# 0.932'),
    facts: [
      { label: 'AUC test', value: '0.932', hot: true },
      { label: 'AUC 10 patients', value: '0.792', hint: '19 / 24 pairs' },
      { label: 'Random', value: '0.5' },
      { label: 'Points', value: '58', hint: 'one per threshold' },
    ],
    view: () => row(
      unitPlane({ title: 'ROC curve · test set',
        polys: [{ pts: [...ROC, [1, 0], [0, 0]] as XY[], tone: 'keep' }],
        paths: [{ pts: [[0, 0], [1, 1]], tone: 'b', dash: true, thin: true }, { pts: ROC, tone: 'keep' }],
        points: [
          { at: [0.025, 0.423], tone: 'hot', label: 't = 0.5', side: 'right' },
          { at: [0.089, 0.788], tone: 'a', label: 't = 0.2', side: 'right' },
          { at: [0.6, 0.5], label: 'AUC = 0.932', tone: 'keep', ghost: true, side: 'right' },
        ],
        caption: 'x: FPR (false alarms) · y: TPR (recall). Dashed: random guessing, AUC 0.5.' }),
      col(
        codeBox(PY_ROC, 'python', 'roc.py'),
        output(OUT_ROC, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'PR curve',
    title: 'The precision-recall curve: honest when positives are rare',
    kind: 'Step',
    body: [
      'The <strong>precision-recall (PR) curve</strong> plots precision against recall for every threshold. Unlike FPR, precision looks only at the flagged patients, so every false alarm hurts it, however many healthy people there are.',
      'Its baseline is not 0.5 but the <strong>share of positives</strong>: flag everyone and precision is 52 / 500 = 0.104. The area-style summary is <strong>average precision (AP)</strong>: 0.621 here, from a floor of 0.104.',
      'Same model, two views: AUC 0.932 sounds excellent; AP 0.621 says that to find most sick patients you must accept that a large share of the flagged ones are healthy. For rare classes, report AP (or the PR curve) next to AUC.',
    ],
    example: { title: 'Read the curve', steps: [
      'Threshold 0.5: recall 0.42, precision 22 / 33 = <strong>0.67</strong>.',
      'Threshold 0.2: recall 0.79, precision 41 / 81 = <strong>0.51</strong>: every second flag is a false alarm.',
      'Recall 1.0 (flag nearly everyone): precision falls toward 0.104, the share of sick.',
      'AP = 0.621 is the average precision over all recall levels; random guessing scores ≈ 0.104.',
    ] },
    note: { title: 'In AI', text: 'Search and retrieval (RAG) are judged the same way: precision = how many returned documents are relevant, recall = how many relevant documents were returned. “Precision@5” means precision of the top 5 results.' },
    plain: [
      { term: 'PR curve', means: 'Precision against recall for every threshold.', everyday: 'For each net size: how much of the catch is the fish you want, and how much of that fish you caught.', ai: 'The go-to plot for fraud, disease and defect detection.' },
      { term: 'average precision (AP)', means: 'One number for the PR curve: precision averaged over the recall levels, weighted by how much recall each step adds.', everyday: 'Your average grade over a whole term, not one test.', ai: 'Reported as “AP” or “PR-AUC”; mAP (its mean over classes) scores object detectors.' },
      { term: 'positive rate (baseline)', means: 'The share of positives in the data; a random model’s precision equals it.', everyday: 'Pick 10 random eggs from a crate with 10% cracked: about 1 is cracked.', ai: 'Always state it next to AP, or 0.6 cannot be judged.' },
    ],
    lines: span(code, '# 6. precision-recall', '# 0.621'),
    facts: [
      { label: 'AP', value: '0.621', hot: true },
      { label: 'Random AP', value: '0.104', hint: '52 / 500' },
      { label: 'AUC (step 5)', value: '0.932' },
      { label: 'At t = 0.2', value: 'P 0.51 · R 0.79' },
    ],
    view: () => row(
      unitPlane({ title: 'precision-recall curve · test set',
        paths: [{ pts: [[0, 0.104], [1, 0.104]], tone: 'b', dash: true, thin: true }, { pts: PR, tone: 'a' }],
        points: [
          { at: [0.423, 0.667], tone: 'hot', label: 't = 0.5', side: 'above', lift: 4 },
          { at: [0.788, 0.506], tone: 'hot', label: 't = 0.2', side: 'left' },
          { at: [0.02, 0.16], label: 'random: 0.104', tone: 'b', ghost: true, side: 'right' },
        ],
        caption: 'x: recall · y: precision. Dashed: the share of sick, 0.104.' }),
      col(
        codeBox(PY_PR, 'python', 'pr.py'),
        output(OUT_PR, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') }),
        callout('AUC <strong>0.932</strong> vs AP <strong>0.621</strong>:<br>same model, the rare class shows up only in AP'),
      ),
    ),
  },
  {
    label: 'MAE · RMSE · R²',
    title: 'Regression: MAE, RMSE and R²',
    kind: 'Step',
    body: [
      'When the label is a number (a price), there are no boxes to count; you measure how far off each guess is. <strong>MAE</strong> (mean absolute error) is the average size of the miss. <strong>RMSE</strong> (root mean squared error) squares each miss, averages, then takes the square root: big misses count far more.',
      '<strong>R²</strong> compares the model with the simplest baseline, “always guess the average”: R² = 1 − (the model’s squared error) / (the baseline’s squared error). 1.0 is perfect, 0 is no better than the average, below 0 is worse.',
      'Two models for 5 house prices: A misses every house by 20; B is exact on four and misses one by 100. Same MAE, 20. But RMSE is 20 vs <strong>44.7</strong>, and R² 0.92 vs 0.6. Which is right depends on whether one big miss hurts you more than many small ones.',
    ],
    example: { title: 'Model B by hand ($1000s)', steps: [
      'Misses: 0, 0, 0, 0, 100. MAE = 100 / 5 = <strong>20</strong>.',
      'Squared: 0, 0, 0, 0, 10,000 → mean 2,000 → √2,000 = <strong>44.7</strong> = RMSE.',
      'Baseline guesses the mean, 300: squared misses 100² + 50² + 0 + 50² + 100² = 25,000. B’s total is 10,000.',
      'R² = 1 − 10,000 / 25,000 = <strong>0.6</strong>. The “always 300” row scores R² = 0.0 by definition.',
    ] },
    note: { title: 'In AI', text: 'These are the scores for regression; the losses used during training (MSE, log loss) are in the Regression & Classification lesson. Report MAE when people need a plain “off by $20k on average”; watch RMSE when big misses are dangerous.' },
    plain: [
      { term: 'MAE', means: 'Mean absolute error: the average of |real − predicted|, the miss with its sign dropped.', everyday: 'On average your guess of a bus time is off by 3 minutes.', ai: 'Easy to explain to users: “off by $20k on average”.' },
      { term: 'RMSE', means: 'Root mean squared error: √(average of the squared misses); squaring makes big misses count much more.', everyday: 'Being 1 hour late once hurts more than ten 6-minute delays.', ai: 'Standard for forecasts where large errors are costly.' },
      { term: 'R²', means: '1 − (model’s squared error) / (squared error of always guessing the average); 1 is perfect, 0 is no better than the average.', everyday: 'How much better your forecast is than “same as usual”.', ai: 'A unit-free score, so you can compare across price, time or temperature tasks.' },
      { term: '|x| and √x', means: '|x| is x without its sign (|−20| = 20); √x is the number that times itself gives x (√400 = 20).', everyday: 'Distance walked, whichever direction.', ai: 'Both turn misses into positive sizes.' },
    ],
    lines: span(code, '# 7. regression', '# 0.6'),
    facts: [
      { label: 'MAE A · B', value: '20 · 20', hint: 'same' },
      { label: 'RMSE A · B', value: '20 · 44.7', hot: true },
      { label: 'R² A · B', value: '0.92 · 0.6' },
      { label: 'Always 300', value: 'R² 0.0' },
    ],
    view: () => {
      const real = [200, 250, 300, 350, 400], a = [220, 230, 320, 330, 420], b = [200, 250, 300, 350, 300];
      return row(
        table({ title: '5 houses', sub: 'price, $1000s', cols: ['real', 'pred A', 'miss A', 'pred B', 'miss B'],
          rows: real.map((r, i) => [r, a[i], Math.abs(a[i] - r), b[i], Math.abs(b[i] - r)]),
          lead: (i) => String(i + 1),
          cellTone: (i, j) => (j === 2 ? 'keep' : j === 4 && b[i] !== real[i] ? 'null' : ''),
          caption: 'A: five misses of 20. B: one miss of 100.' }),
        col(
          codeBox(PY_REG, 'python', 'regression.py'),
          row(
            output(OUT_REG, { title: 'MAE  RMSE  R²', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') }),
            callout('rows: A, B, always 300'),
          ),
        ),
      );
    },
  },
  {
    label: 'Cross-validation',
    title: 'Cross-validation: k folds, mean ± std',
    kind: 'Step',
    body: [
      'One validation split gives one noisy number. <strong>k-fold cross-validation</strong> cuts the training rows into k parts (folds); it trains k times, each time scoring on a different fold, and reports the <strong>mean</strong> and the <strong>standard deviation</strong> (std, how much the k scores spread). Write it as 0.41 ± 0.06.',
      'Plain <code>KFold</code> deals rows at random, so the 158 sick training patients land unevenly: 27 to 36 per fold. <code>StratifiedKFold</code> keeps the sick share equal in every fold: 31 or 32. For rare classes always stratify. Here the spread also shrinks, 0.09 → 0.06 (not guaranteed every time).',
      'For data in <strong>time order</strong> (sales, prices, sensor logs) random folds would train on the future and test on the past. <code>TimeSeriesSplit</code> always trains on earlier rows and tests on the next block.',
    ],
    example: { title: 'Read the folds', steps: [
      'KFold F1 per fold: 0.49, 0.27, 0.39, 0.50, 0.47 → mean <strong>0.42</strong>, std 0.09.',
      'Stratified: 0.32, 0.36, 0.41, 0.49, 0.45 → mean <strong>0.41</strong>, std 0.06.',
      'So “F1 ≈ 0.41 ± 0.06”: a single split could easily have said 0.32 or 0.49.',
      'TimeSeriesSplit on 10 days: train days 0–1 → test 2–3; … train 0–7 → test 8–9.',
    ] },
    note: { title: 'In AI', text: 'Cross-validation is the validation set of small and medium data sets, and it is what Hyperparameter Tuning runs inside (next lesson). For big deep-learning data, one fixed validation split is usual because training k times is too expensive.' },
    plain: [
      { term: 'k-fold cross-validation', means: 'Split into k folds; train on k − 1, score on the one left out; repeat k times so each fold is scored once.', everyday: 'Five friends take turns being the one quizzed while the other four study.', ai: 'The standard way to score a model on tables of up to ~1M rows.' },
      { term: 'mean ± std', means: 'The average score, ± the standard deviation: the typical distance of a fold’s score from that average.', everyday: '“The bus takes 20 ± 3 minutes.”', ai: 'Two models whose means differ by less than the std may not really differ.' },
      { term: 'StratifiedKFold', means: 'k-fold that keeps each class’s share the same in every fold.', everyday: 'Dealing cards so every player gets the same number of aces.', ai: 'The default in cross_val_score for classifiers; essential for rare classes.' },
      { term: 'TimeSeriesSplit', means: 'Folds that always train on the past and test on the period right after it.', everyday: 'Testing a weather forecaster only on days after the ones they studied.', ai: 'Forecasting, finance and logs: random folds would leak the future.' },
    ],
    lines: span(code, '# 8. cross-validation', '# 0.41 0.06'),
    facts: [
      { label: 'KFold sick', value: '27 – 36', hint: 'per fold' },
      { label: 'Stratified sick', value: '31 – 32' },
      { label: 'F1 stratified', value: '0.41 ± 0.06', hot: true },
      { label: 'Time series', value: 'train past → test next' },
    ],
    view: () => {
      const TS = [[2, 2], [4, 2], [6, 2], [8, 2]];
      return row(
        col(
          codeBox(PY_CV, 'python', 'cv.py'),
          output(OUT_CV, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : i === 3 ? 'hot' : '') }),
        ),
        col(
          table({ title: 'TimeSeriesSplit(4)', sub: '10 rows in time order', cols: Array.from({ length: 10 }, (_, i) => String(i)),
            rows: TS.map(([tr, te]) => Array.from({ length: 10 }, (_, i) => (i < tr ? 'tr' : i < tr + te ? 'te' : '·'))),
            lead: (k) => `split ${k + 1}`,
            cellTone: (k, i) => (i < TS[k][0] ? 'keep' : i < TS[k][0] + TS[k][1] ? 'a' : '') }),
          codeBox(PY_TS, 'python', 'time_split.py'),
          output(OUT_TS, { title: 'Output' }),
        ),
      );
    },
  },
  {
    label: 'Learning curve',
    title: 'Learning curves: would more data help?',
    kind: 'Concept',
    body: [
      'A <strong>learning curve</strong> trains the same model on bigger and bigger slices of the training data (here 100 to 1,200 rows) and plots two scores: on the rows it trained on (dashed) and on held-out folds (solid, the <strong>validation</strong> score).',
      'Logistic regression: the two lines meet around 0.4 and go flat. The model is too simple for the pattern (it <strong>underfits</strong>), and more rows will not fix that; you need a more flexible model or better features.',
      'Random forest: training F1 is 1.0 everywhere (it memorises its rows), but the validation line is still <strong>climbing</strong>, 0.30 → 0.65. The gap means overfitting, and the climb says more data would probably help.',
    ],
    example: { title: 'Read the chart', steps: [
      'Logistic at 1,200 rows: train 0.44, valid 0.41 → small gap, low level → underfit.',
      'Forest at 100 rows: train 1.0, valid 0.30 → huge gap → overfit.',
      'Forest at 1,200 rows: valid 0.65, still up from 0.62 at 800 → collect more data.',
      'Each point is the mean over the 5 stratified folds of step 8.',
    ] },
    note: { title: 'In AI', text: 'Before paying for more labels, draw a learning curve. Large-model “scaling laws” are learning curves at huge scale: they predict the loss for more data and more compute.' },
    plain: [
      { term: 'learning curve', means: 'Training and validation score plotted against the number of training rows.', everyday: 'Your test marks after 1, 2, 4 and 8 weeks of study.', ai: 'Answers “should we label more data?” before you spend the money.' },
      { term: 'train vs validation gap', means: 'Training score minus validation score; a big gap means the model memorises its rows.', everyday: 'Perfect on homework you have seen, weak on new questions.', ai: 'The quickest overfitting check in any training log.' },
      { term: 'learning_curve(…, train_sizes=…)', means: 'scikit-learn function that runs cross-validation at each training size and returns the sizes, train scores and validation scores.', everyday: 'Running the same test after each extra week of study.', ai: 'One call; plot the means of the returned scores.' },
    ],
    lines: span(code, '# 9. learning curve', '# 0.30 .. 0.65'),
    facts: [
      { label: 'Logistic', value: '0.44 / 0.41', hint: 'flat → underfit' },
      { label: 'Forest train', value: '1.00' },
      { label: 'Forest valid', value: '0.30 → 0.65', hint: 'still rising', hot: true },
    ],
    view: () => row(
      lineChart({ w: 400, h: 300, cats: ['100', '200', '400', '800', '1200'], y: [0, 1], yStep: 0.2, xLabel: 'training rows',
        title: 'F1 vs training rows (5 folds)',
        series: [
          { name: 'forest train', vals: [1, 1, 1, 1, 1], tone: 'keep', dash: true, dy: 12 },
          { name: 'forest valid', vals: [0.3, 0.42, 0.57, 0.62, 0.65], tone: 'keep' },
          { name: 'logistic train', vals: [0.52, 0.49, 0.39, 0.5, 0.44], tone: 'a', dash: true, dy: -8 },
          { name: 'logistic valid', vals: [0.24, 0.34, 0.34, 0.42, 0.41], tone: 'a', dy: 8 },
        ],
        caption: 'Dashed: score on its own training rows. Solid: held-out fold.' }),
      col(
        codeBox(PY_LC, 'python', 'learning_curve.py'),
        output(OUT_LC, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Compare models',
    title: 'Comparing two models fairly',
    kind: 'Step',
    body: [
      'To compare two models, score them on the <strong>same folds</strong> with the <strong>same metric</strong>. Then each fold gives a fair pair, and you can look at the <strong>difference per fold</strong>, which is much less noisy than two separate averages.',
      'Forest minus logistic, fold by fold: +0.39, +0.21, +0.31, +0.09, +0.20. The forest wins on <strong>all 5</strong> folds; mean difference 0.24 ± 0.10. A difference that is positive on every fold and larger than its spread is real. One that flips sign between folds is probably noise.',
      'Only after the choice is made do you touch the test set, <strong>once</strong>: the forest scores F1 = 0.63 there, close to its cross-validation 0.65, so the estimate held. If you go back and change things after seeing the test score, it stops being a test.',
    ],
    example: { title: 'Fold 4, the closest race', steps: [
      'Logistic 0.49, forest 0.58 → difference +0.09.',
      'Mean of the 5 differences: (0.39 + 0.21 + 0.31 + 0.09 + 0.20) / 5 = <strong>0.24</strong>.',
      'Std 0.10: the gain varies, but even the worst fold is above 0.',
      'Final: forest on the 500 test rows → F1 <strong>0.63</strong> (logistic had 0.52 in step 3).',
    ] },
    note: { title: 'Watch out', text: 'Unfair comparisons are common: a different split for each model, a tuned model against an untuned one, or picking the best of 50 tries on the test set. Same folds, same metric, same tuning effort, and the test set last.' },
    plain: [
      { term: 'paired comparison', means: 'Score both models on the same folds and look at the difference fold by fold.', everyday: 'Two runners on the same track on the same day, lap by lap.', ai: 'The fair way to say “model B beats model A”.' },
      { term: 'random forest', means: 'A model made of many decision trees, each trained on a random sample; they vote.', everyday: 'Asking 100 people and going with the majority.', ai: 'A strong default for table data (Supervised Learning lesson).' },
      { term: 'held-out test, once', means: 'The test set is scored a single time, after every choice is made.', everyday: 'You only get one shot at the real exam.', ai: 'Leaderboards that let you test again and again get overfit by their users.' },
    ],
    lines: span(code, '# 10. compare', 'print(f1_score(y_te, pred))'),
    facts: [
      { label: 'Forest wins', value: '5 of 5 folds' },
      { label: 'Mean gain', value: '+0.24 ± 0.10', hot: true },
      { label: 'Test F1', value: '0.63', hint: 'used once' },
    ],
    view: () => {
      const LR = [0.32, 0.36, 0.41, 0.49, 0.45], RF = [0.71, 0.58, 0.72, 0.58, 0.65], D = [0.39, 0.21, 0.31, 0.09, 0.2];
      return row(
        col(
          table({ title: 'F1 on the same 5 folds', cols: ['logistic', 'forest', 'forest − logistic'],
            rows: [...LR.map((v, i) => [v.toFixed(2), RF[i].toFixed(2), `+${D[i].toFixed(2)}`]), ['0.41', '0.65', '+0.24 ± 0.10']],
            lead: (i) => (i < 5 ? `fold ${i + 1}` : 'mean'),
            cellTone: (i, j) => (j === 2 ? 'keep' : i === 5 ? 'hot' : ''), cutAfter: 5 }),
          output(OUT_CMP, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'keep' : i === 5 ? 'hot' : '') }),
        ),
        codeBox(PY_CMP, 'python', 'compare.py'),
      );
    },
  },
  {
    label: 'LLM apps',
    title: 'Evaluating LLM apps: eval sets, exact match, judges, people',
    kind: 'Why it matters',
    body: [
      'An LLM app has no single right label per input, but the same rules hold. Build an <strong>eval set</strong>: real questions with reference answers, kept apart from the ones you tune prompts on (your test set). Score every new prompt or model on it before you ship.',
      '<strong>Exact match</strong> is the cheapest score: answer == reference. It is strict: “4.” fails against “4”. Normalising (lower case, trim spaces and full stops) fixes format noise, 0.25 → 0.75. But “It is Jupiter.” is right and still fails: meaning needs a smarter grader.',
      '<strong>LLM-as-judge</strong>: a second model gets the question, the reference and the answer, plus a grading rubric, and replies PASS or FAIL. It scales, but it has biases, so check it against <strong>human review</strong> on a sample. People remain the final judge for tone, safety and open-ended answers.',
    ],
    example: { title: '4 questions, 3 graders', steps: [
      'Strict exact match: only “Paris” passes → 1 / 4 = <strong>0.25</strong>.',
      'Normalised: “4.” → “4”, “Cold” → “cold” pass too → 3 / 4 = <strong>0.75</strong>.',
      'Judge prompt (left, not run here): “It is Jupiter.” has the reference’s meaning → a judge should PASS it → 4 / 4.',
      'Human review: read a sample of judge verdicts; if the judge and people disagree often, fix the rubric first.',
    ] },
    note: { title: 'In AI', text: 'The LLM sections later (RAG Evaluation, LLMOps) build on this: eval sets per feature, judge prompts with rubrics, and tracking the scores on every release. No API is called here; the judge prompt is shown as text only.' },
    plain: [
      { term: 'eval set', means: 'A fixed list of inputs with reference answers, used to score every version of an AI app.', everyday: 'The same driving route used for every learner’s test.', ai: 'The test set of prompt engineering: keep it separate from the examples you tune on.' },
      { term: 'exact match (normalised)', means: 'Pass if the answer equals the reference, after optional clean-up such as lower case and trimming.', everyday: 'A crossword checker: “PARIS” and “paris” both fit.', ai: 'Good for short factual answers, codes, numbers, classes.' },
      { term: 'LLM-as-judge', means: 'A second LLM grades answers against a reference or a rubric.', everyday: 'A senior teacher marking essays with a mark scheme.', ai: 'Scales to thousands of open answers; must be checked against people.' },
      { term: 'human review', means: 'People grade a sample of answers by hand.', everyday: 'A head chef tasting a few plates from every batch.', ai: 'The ground truth that judges and metrics are calibrated against.' },
    ],
    lines: span(code, '# 11. LLM apps', '# 0.5'),
    facts: [
      { label: 'Eval questions', value: '4' },
      { label: 'Strict match', value: '0.25' },
      { label: 'Normalised', value: '0.75', hot: true },
      { label: 'Judge', value: 'PASS for “It is Jupiter.”', hint: 'not run' },
    ],
    view: () => {
      const EV: [string, string, string][] = [['Capital of France?', 'Paris', 'Paris'], ['2 + 2 =', '4', '4.'], ['Largest planet?', 'Jupiter', 'It is Jupiter.'], ['Opposite of hot?', 'cold', 'Cold']];
      const strict = [true, false, false, false], loose = [true, true, false, true];
      return row(
        col(
          table({ title: 'eval set', sub: 'gold = reference answer', cols: ['question', 'gold', 'answer'],
            rows: EV.map(([q, g, a]) => [q, g, a]),
            check: { head: 'strict · norm', cell: (i) => `${strict[i] ? '✓' : '✗'} · ${loose[i] ? '✓' : '✗'}`, tone: (i) => (loose[i] ? 'keep' : 'null') },
            cellTone: (i, j) => (i === 2 && j === 2 ? 'hot' : '') }),
          output(JUDGE, { title: 'judge prompt · example, not run here', tone: (i) => (i === 3 ? 'hot' : '') }),
        ),
        col(
          codeBox(PY_LLM, 'python', 'evals.py'),
          output(OUT_LLM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about model evaluation',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'Question 9, data leakage, is the one most often asked as a story: “your model scored 0.98 offline and failed in production; what happened?” Have two concrete leaks ready.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Always name the metric and the data together: “F1 0.63 on the held-out test set, used once”. A number without its data and metric tells the interviewer nothing.' },
    view: () => row(col(...ME_QA.slice(0, 5)), col(...ME_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); they run on their own.',
      'Exercise 4 is a real task you will meet at work: the business says “catch at least 90% of sick patients”. On this data that means a threshold of 0.135, and only 45% of the flagged patients are really sick.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output lines for that exercise (they start P1 … P5).',
      'Change one thing (the counts, the threshold, the weights) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Pick the threshold of exercise 4 on a validation split carved out of X_tr instead of on the test set, then report test recall once. How far is it from 0.9? Explain why picking on the test set was cheating.' },
    lines: span(code, '# 12. practice', 'precision", round(precision_score'),
    view: () => row(
      col(...ME_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 1 ? 'drop' : i === 5 ? 'hot' : i === 7 ? 'keep' : '') })),
    ),
  },
  ],
};
