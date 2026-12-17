// 07 · Text Classification: from raw text to a classifier you can trust.
// The dataset is this course itself: 1,561 paragraphs labelled with the
// roadmap section they come from (maths, programming, Python for AI, data
// engineering, ML, deep learning, NLP). Majority baseline, TF-IDF, logistic
// regression, the confusion matrix, precision / recall / F1 and macro vs
// weighted averages, class imbalance and class weights, thresholds, ROC AUC
// against PR AUC, comparing features with cross-validation, neural models
// trained from scratch, splitting by source (a big drop), error analysis,
// and shipping a pipeline.
//
// Every output below was printed by Python 3.13 with scikit-learn 1.10 and
// PyTorch 2.15.0 on a 4-core CPU (run, not typed; timings vary a little).
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TASK = String.raw`# The task: which roadmap section is a paragraph from?
import json, collections, numpy as np
from sklearn.model_selection import train_test_split
NAMES = {"01": "maths", "02": "programming", "03": "python for AI", "04": "data engineering",
         "05": "machine learning", "06": "deep learning", "07": "NLP"}
rows = json.load(open("paragraphs.json"))          # (section, lesson, text) from the course's own lessons
seen, data = set(), []
for sec, lesson, text in rows:                      # drop exact duplicates (boilerplate lines)
    if text not in seen:
        seen.add(text); data.append((sec, lesson, text))
print(f"{len(rows):,} paragraphs, {len(rows) - len(data)} exact duplicates dropped, {len(data):,} left")
y_all = np.array([s for s, _, _ in data]); X_all = [t for _, _, t in data]; groups = [l for _, l, _ in data]
for sec, n in sorted(collections.Counter(y_all).items()):
    print(f"   {sec} {NAMES[sec]:<17} {n:>4}  {n / len(data):.1%}")
X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=0)
top = collections.Counter(y_tr).most_common(1)[0]
print(f"train {len(X_tr):,}, test {len(X_te):,}; always guessing '{top[0]}' scores {np.mean(y_te == top[0]):.1%}")
print("example:", X_tr[0][:110], "... ->", y_tr[0], NAMES[y_tr[0]])`;
const OUT_TASK = String.raw`1,609 paragraphs, 48 exact duplicates dropped, 1,561 left
   01 maths              182  11.7%
   02 programming        253  16.2%
   03 python for AI      260  16.7%
   04 data engineering   228  14.6%
   05 machine learning   258  16.5%
   06 deep learning      249  16.0%
   07 NLP                131  8.4%
train 1,248, test 313; always guessing '03' scores 16.6%
example: A truth table lists every combination of the inputs, one per row, with the result of each operation. With two  ... -> 01 maths`;
const PY_TFIDF = String.raw`# Text to numbers: TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(sublinear_tf=True, min_df=2)  # min_df=2: ignore words seen in only one paragraph
A_tr = vec.fit_transform(X_tr)                      # learn the vocabulary on TRAIN only
A_te = vec.transform(X_te)                          # reuse it on test
print("train matrix", A_tr.shape, f"-> {A_tr.nnz / np.prod(A_tr.shape):.2%} of entries are non-zero")
words = vec.get_feature_names_out()
row = A_tr[0].toarray()[0]
print("top words in the example:", ", ".join(f"{words[i]} {row[i]:.2f}" for i in row.argsort()[::-1][:6]))
print("idf of 'the':", round(vec.idf_[vec.vocabulary_["the"]], 2), " idf of 'gradient':", round(vec.idf_[vec.vocabulary_["gradient"]], 2))`;
const OUT_TFIDF = String.raw`train matrix (1248, 2645) -> 1.12% of entries are non-zero
top words in the example: inputs 0.35, 1s 0.29, operation 0.29, combination 0.29, truth 0.25, green 0.24
idf of 'the': 1.09  idf of 'gradient': 4.35`;
const PY_LOGREG = String.raw`# The baseline that is hard to beat: TF-IDF + logistic regression
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
t = time.time()
clf = LogisticRegression(max_iter=2000).fit(A_tr, y_tr)
pred = clf.predict(A_te)
print(f"trained in {time.time() - t:.2f} s; accuracy {accuracy_score(y_te, pred):.1%}, macro F1 {f1_score(y_te, pred, average='macro'):.3f}")
for k, sec in enumerate(clf.classes_):              # the words that push hardest towards each class
    print(f"   {sec} {NAMES[sec]:<17}", ", ".join(words[clf.coef_[k].argsort()[::-1][:5]]))`;
const OUT_LOGREG = String.raw`trained in 0.80 s; accuracy 73.2%, macro F1 0.714
   01 maths             curve, loss, valley, slope, plane
   02 programming       git, list, commit, items, item
   03 python for AI     axis, cell, ax, labels, python
   04 data engineering  column, month, age, data, drop
   05 machine learning  score, supervised, learning, groups, distance
   06 deep learning     pytorch, layers, layer, weights, training
   07 NLP               attention, token, vectors, words, word`;
const PY_METRICS = String.raw`# Beyond accuracy: confusion matrix, precision, recall, F1
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_te, pred, labels=clf.classes_)
print("rows = true section, columns = predicted")
print("      " + " ".join(f"{c:>4}" for c in clf.classes_))
for c, r in zip(clf.classes_, cm):
    print(f"   {c} " + " ".join(f"{v:>4}" for v in r))
k = list(clf.classes_).index("07")                  # one class by hand: NLP
tp, fp, fn = cm[k, k], cm[:, k].sum() - cm[k, k], cm[k].sum() - cm[k, k]
p, r = tp / (tp + fp), tp / (tp + fn)
print(f"NLP by hand: TP {tp}, FP {fp}, FN {fn} -> precision {p:.3f}, recall {r:.3f}, F1 {2 * p * r / (p + r):.3f}")
print(classification_report(y_te, pred, digits=3))`;
const OUT_METRICS = String.raw`rows = true section, columns = predicted
        01   02   03   04   05   06   07
   01   21    2    2    1    8    2    0
   02    0   35   10    5    1    0    0
   03    0    5   38    2    4    3    0
   04    0    1    5   34    5    0    1
   05    1    0    0    0   49    2    0
   06    1    2    2    1    1   41    2
   07    0    0    2    0    1   12   11
NLP by hand: TP 11, FP 3, FN 15 -> precision 0.786, recall 0.423, F1 0.550
              precision    recall  f1-score   support

          01      0.913     0.583     0.712        36
          02      0.778     0.686     0.729        51
          03      0.644     0.731     0.685        52
          04      0.791     0.739     0.764        46
          05      0.710     0.942     0.810        52
          06      0.683     0.820     0.745        50
          07      0.786     0.423     0.550        26

    accuracy                          0.732       313
   macro avg      0.758     0.704     0.714       313
weighted avg      0.747     0.732     0.726       313`;
const PY_IMBAL = String.raw`# Class imbalance: a rare class makes accuracy lie
from sklearn.metrics import precision_score, recall_score, average_precision_score
b_tr, b_te = (y_tr == "07").astype(int), (y_te == "07").astype(int)    # 1 = NLP paragraph, 0 = anything else
print(f"positives: {b_tr.mean():.1%} of train, {b_te.sum()} of {len(b_te)} test paragraphs")
def report(name, pred, score=None):
    ap = f", average precision {average_precision_score(b_te, score):.3f}" if score is not None else ""
    print(f"{name:<24} accuracy {np.mean(pred == b_te):.1%}, precision {precision_score(b_te, pred, zero_division=0):.3f}, "
          f"recall {recall_score(b_te, pred):.3f}, F1 {f1_score(b_te, pred):.3f}{ap}")
report("always 'not NLP'", np.zeros_like(b_te))
plain = LogisticRegression(max_iter=2000).fit(A_tr, b_tr)
report("logistic regression", plain.predict(A_te), plain.predict_proba(A_te)[:, 1])
weighted = LogisticRegression(max_iter=2000, class_weight="balanced").fit(A_tr, b_tr)
report("+ class_weight=balanced", weighted.predict(A_te), weighted.predict_proba(A_te)[:, 1])`;
const OUT_IMBAL = String.raw`positives: 8.4% of train, 26 of 313 test paragraphs
always 'not NLP'         accuracy 91.7%, precision 0.000, recall 0.000, F1 0.000
logistic regression      accuracy 92.0%, precision 1.000, recall 0.038, F1 0.074, average precision 0.628
+ class_weight=balanced  accuracy 94.6%, precision 0.667, recall 0.692, F1 0.679, average precision 0.635`;
const PY_THRESH = String.raw`# The threshold is a choice: trade precision for recall
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
p_te = plain.predict_proba(A_te)[:, 1]
for t in (0.5, 0.3, 0.2, 0.1):
    pr = (p_te >= t).astype(int)
    print(f"threshold {t:.1f}: flagged {pr.sum():>3}, precision {precision_score(b_te, pr, zero_division=0):.3f}, recall {recall_score(b_te, pr):.3f}")
# Pick the threshold on held-out TRAIN predictions, never on the test set
p_cv = cross_val_predict(LogisticRegression(max_iter=2000), A_tr, b_tr, cv=5, method="predict_proba")[:, 1]
ok = [t for t in np.arange(0.05, 0.95, 0.01) if recall_score(b_tr, (p_cv >= t).astype(int)) >= 0.8]
t = max(ok)                                          # the highest threshold that still finds 80% of NLP paragraphs
pr = (p_te >= t).astype(int)
print(f"chosen on train folds: {t:.2f} -> test precision {precision_score(b_te, pr):.3f}, recall {recall_score(b_te, pr):.3f}")
print(f"ROC AUC {roc_auc_score(b_te, p_te):.3f} vs PR AUC (average precision) {average_precision_score(b_te, p_te):.3f}; a random model scores 0.5 vs {b_te.mean():.3f}")`;
const OUT_THRESH = String.raw`threshold 0.5: flagged   1, precision 1.000, recall 0.038
threshold 0.3: flagged   3, precision 0.667, recall 0.077
threshold 0.2: flagged  14, precision 0.643, recall 0.346
threshold 0.1: flagged  49, precision 0.469, recall 0.885
chosen on train folds: 0.11 -> test precision 0.561, recall 0.885
ROC AUC 0.951 vs PR AUC (average precision) 0.628; a random model scores 0.5 vs 0.083`;
const PY_FEAT = String.raw`# Which features and model? Compare with 5-fold cross-validation, not one split
import warnings; warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import CountVectorizer
cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
options = {
    "TF-IDF words + LogReg":        make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2), LogisticRegression(max_iter=2000)),
    "TF-IDF words+bigrams + LogReg": make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)), LogisticRegression(max_iter=2000)),
    "TF-IDF char 3-5 + LogReg":     make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, analyzer="char_wb", ngram_range=(3, 5)), LogisticRegression(max_iter=2000)),
    "word counts + Naive Bayes":    make_pipeline(CountVectorizer(min_df=2), MultinomialNB()),
    "TF-IDF words + linear SVM":    make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2), LinearSVC()),
}
for name, pipe in options.items():
    t = time.time()
    s = cross_val_score(pipe, X_all, y_all, cv=cv5, scoring="f1_macro")
    print(f"{name:<30} macro F1 {s.mean():.3f} ± {s.std():.3f}  ({time.time() - t:.1f} s)")`;
const OUT_FEAT = String.raw`TF-IDF words + LogReg          macro F1 0.675 ± 0.011  (6.6 s)
TF-IDF words+bigrams + LogReg  macro F1 0.638 ± 0.019  (7.4 s)
TF-IDF char 3-5 + LogReg       macro F1 0.712 ± 0.015  (13.0 s)
word counts + Naive Bayes      macro F1 0.700 ± 0.021  (0.2 s)
TF-IDF words + linear SVM      macro F1 0.715 ± 0.026  (0.3 s)`;
const PY_NEURAL = String.raw`# Neural models trained from scratch on 1,248 paragraphs
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4)
analyze = vec.build_analyzer()                      # the same word splitting TF-IDF used
cnt = collections.Counter(w for t in X_tr for w in analyze(t))
vocab = {w: i + 2 for i, w in enumerate(w for w, c in cnt.items() if c >= 2)}   # 0 = pad, 1 = unknown
classes = list(clf.classes_)
def encode(texts, T=120):
    out = torch.zeros(len(texts), T, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in analyze(t)][:T]
        out[i, :len(ids)] = torch.tensor(ids)
    return out
Xtr_ids, Xte_ids = encode(X_tr), encode(X_te)
ytr_t = torch.tensor([classes.index(c) for c in y_tr])

class BagOfEmbeddings(nn.Module):                   # fastText-style: average the word vectors, then one linear layer
    def __init__(self, d=64):
        super().__init__(); self.emb = nn.Embedding(len(vocab) + 2, d, padding_idx=0); self.out = nn.Linear(d, 7)
    def forward(self, x):
        m = (x > 0).float().unsqueeze(-1)
        return self.out((self.emb(x) * m).sum(1) / m.sum(1).clamp(min=1))

class SmallEncoder(nn.Module):                      # 2 Transformer encoder blocks, mean-pooled over real tokens
    def __init__(self, d=64):
        super().__init__()
        self.emb, self.pos = nn.Embedding(len(vocab) + 2, d, padding_idx=0), nn.Embedding(120, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True, norm_first=True)
        self.blocks, self.out = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(d, 7)
    def forward(self, x):
        pad = x == 0
        h = self.blocks(self.emb(x) + self.pos(torch.arange(x.shape[1])), src_key_padding_mask=pad)
        m = (~pad).float().unsqueeze(-1)
        return self.out((h * m).sum(1) / m.sum(1).clamp(min=1))

for cls in (BagOfEmbeddings, SmallEncoder):
    torch.manual_seed(0); model, t = cls(), time.time()
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=0.01)
    for epoch in range(30):
        model.train()
        for i in torch.randperm(len(Xtr_ids)).split(32):
            loss = F.cross_entropy(model(Xtr_ids[i]), ytr_t[i])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        p = [classes[j] for j in model(Xte_ids).argmax(-1)]
    print(f"{cls.__name__:<16} {sum(q.numel() for q in model.parameters()):>7,} params, {time.time() - t:4.0f} s: "
          f"accuracy {accuracy_score(y_te, p):.1%}, macro F1 {f1_score(y_te, p, average='macro'):.3f}")
print(f"TF-IDF + LogReg (step 3): accuracy {accuracy_score(y_te, pred):.1%}, macro F1 {f1_score(y_te, pred, average='macro'):.3f}")`;
const OUT_NEURAL = String.raw`BagOfEmbeddings  176,903 params,    3 s: accuracy 71.2%, macro F1 0.704
SmallEncoder     251,527 params,   87 s: accuracy 51.8%, macro F1 0.508
TF-IDF + LogReg (step 3): accuracy 73.2%, macro F1 0.714`;
const PY_SPLIT = String.raw`# Leakage: paragraphs from the same lesson in both train and test
from sklearn.model_selection import GroupKFold
pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2), LinearSVC())
s_rand = cross_val_score(pipe, X_all, y_all, cv=cv5, scoring="f1_macro")
s_grp = cross_val_score(pipe, X_all, y_all, cv=GroupKFold(5), groups=groups, scoring="f1_macro")
print(f"random folds (lessons split across train and test): macro F1 {s_rand.mean():.3f}")
print(f"folds by lesson (a whole lesson is unseen):         macro F1 {s_grp.mean():.3f}")
print(f"exact duplicates in the raw data: {len(rows) - len(data)}; one boilerplate line appeared in "
      f"{max(collections.Counter(t for _, _, t in rows).values())} lessons from several sections")
# Read the most confident mistakes before you change anything
proba = clf.predict_proba(A_te)
wrong = [i for i in np.argsort(-proba.max(1)) if pred[i] != y_te[i]][:3]
for i in wrong:
    print(f"   true {NAMES[y_te[i]]}, predicted {NAMES[pred[i]]} ({proba[i].max():.0%}): {X_te[i][:80]}...")`;
const OUT_SPLIT = String.raw`random folds (lessons split across train and test): macro F1 0.715
folds by lesson (a whole lesson is unseen):         macro F1 0.262
exact duplicates in the raw data: 48; one boilerplate line appeared in 18 lessons from several sections
   true python for AI, predicted programming (60%): A line that starts with ! is sent to the shell (the terminal’s command language,...
   true data engineering, predicted machine learning (50%): The score is the mean absolute error (MAE): the average miss in dollars, measure...
   true data engineering, predicted machine learning (43%): A real test makes the rule from step 5 concrete. The wine dataset (it ships with...`;
const PY_SHIP = String.raw`# Shipping it: one pipeline object, saved, timed, and asked about new text
import joblib, os
final = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2), LogisticRegression(max_iter=2000)).fit(X_all, y_all)
joblib.dump(final, "section_clf.joblib")
print(f"saved model: {os.path.getsize('section_clf.joblib') / 1024:.0f} KiB")
new = ["Split the sentence into subword tokens before you look up their vectors.",
       "Join the orders table to the customers table on customer_id and group by month.",
       "The learning rate controls how big a step gradient descent takes."]
for text, p in zip(new, final.predict_proba(new)):
    top = np.argsort(-p)[:2]
    print(f"   {NAMES[final.classes_[top[0]]]} {p[top[0]]:.0%}, then {NAMES[final.classes_[top[1]]]} {p[top[1]]:.0%}: {text[:60]}")
t = time.time()
for _ in range(20): final.predict(X_all)
print(f"speed: {(time.time() - t) / 20 / len(X_all) * 1e6:.0f} microseconds per paragraph on one CPU core")`;
const OUT_SHIP = String.raw`saved model: 222 KiB
   NLP 28%, then data engineering 16%: Split the sentence into subword tokens before you look up th
   data engineering 43%, then machine learning 14%: Join the orders table to the customers table on customer_id 
   maths 39%, then deep learning 19%: The learning rate controls how big a step gradient descent t
speed: 17 microseconds per paragraph on one CPU core`;
const TXC_PY_PRACTICE = String.raw`import numpy as np

def prf(tp, fp, fn):
    p, r = tp / (tp + fp), tp / (tp + fn)
    return p, r, 2 * p * r / (p + r)

# P1. Precision, recall, F1 from counts
print("P1. precision %.3f, recall %.3f, F1 %.3f" % prf(40, 10, 20))

# P2. The accuracy paradox: 1,000 emails, 20 spam, a model that always says "not spam"
print(f"P2. accuracy {980 / 1000:.1%}, recall on spam {0 / 20:.1f}")

# P3. Macro vs micro F1 with one big class and one small class
a, b = prf(90, 10, 10), prf(1, 4, 9)
micro = prf(90 + 1, 10 + 4, 10 + 9)
print(f"P3. F1 A {a[2]:.3f}, F1 B {b[2]:.3f}; macro {(a[2] + b[2]) / 2:.3f}, micro {micro[2]:.3f}")

# P4. scikit-learn's smoothed idf: ln((1 + n) / (1 + df)) + 1, with n = 4 documents
for df in (1, 2, 4):
    print(f"P4. word in {df} of 4 documents: idf {np.log(5 / (1 + df)) + 1:.3f}")

# P5. Moving the threshold
scores = np.array([0.9, 0.8, 0.6, 0.4, 0.35, 0.2, 0.1])
labels = np.array([1, 1, 0, 1, 1, 0, 0])
for t in (0.5, 0.3):
    flag = scores >= t
    tp = int((flag & (labels == 1)).sum())
    print(f"P5. threshold {t}: flagged {flag.sum()}, precision {tp / flag.sum():.3f}, recall {tp / labels.sum():.3f}")`;
const TXC_OUT_PRACTICE = String.raw`P1. precision 0.800, recall 0.667, F1 0.727
P2. accuracy 98.0%, recall on spam 0.0
P3. F1 A 0.900, F1 B 0.133; macro 0.517, micro 0.847
P4. word in 1 of 4 documents: idf 1.916
P4. word in 2 of 4 documents: idf 1.511
P4. word in 4 of 4 documents: idf 1.000
P5. threshold 0.5: flagged 3, precision 0.667, recall 0.500
P5. threshold 0.3: flagged 5, precision 0.800, recall 1.000`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the task and the baseline', PY_TASK],
  ['TF-IDF', PY_TFIDF],
  ['TF-IDF + logistic regression', PY_LOGREG],
  ['confusion matrix, precision, recall, F1', PY_METRICS],
  ['class imbalance', PY_IMBAL],
  ['thresholds, ROC AUC and PR AUC', PY_THRESH],
  ['comparing features with cross-validation', PY_FEAT],
  ['neural models from scratch', PY_NEURAL],
  ['splitting by source and error analysis', PY_SPLIT],
  ['shipping a pipeline', PY_SHIP],
  ['practice: solutions', TXC_PY_PRACTICE],
];
const code = PARTS.map(([t, src], i) => `# ${i + 1}. ${t}\n${src}`).join('\n\n');
/** Code-panel lines of part k (1-based), header to last line. */
const part = (k: number): number[] => {
  const a = lineOf(code, `# ${k}. `);
  const b = k < PARTS.length ? lineOf(code, `# ${k + 1}. `) - 2 : code.split('\n').length;
  return Array.from({ length: b - a + 1 }, (_, i) => a + i);
};

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const TXC_QA = [
  card('1. How would you build a text classifier, step by step?', 'Look at the data and class counts, split it (stratified, and by source when texts are related), set a baseline (majority class: 16.6% here), then TF-IDF + logistic regression (73.2%), read the confusion matrix and errors, and only then try bigger models. Fine-tune a pretrained encoder when you need more (steps 1 to 3 and 8).'),
  card('2. What is TF-IDF?', 'Term frequency × inverse document frequency: a word counts more the more often it appears in this text and the fewer texts it appears in. “the” gets idf 1.09, “gradient” 4.35. Fit it on the training set only, then transform the test set (step 2).'),
  card('3. Precision, recall, F1?', 'Precision: of what I flagged, how much was right, TP / (TP + FP). Recall: of what was there, how much I found, TP / (TP + FN). F1 is their harmonic mean. For NLP paragraphs: TP 11, FP 3, FN 15 → 0.786, 0.423, 0.550 (step 4, practice 1).'),
  card('4. Macro vs micro vs weighted averages?', 'Macro averages the per-class scores equally, so a small class counts as much as a big one. Micro pools all counts (for single-label tasks it equals accuracy). Weighted averages by class size. Report macro when small classes matter (step 4, practice 3).'),
  card('5. Why is accuracy misleading with imbalanced classes?', 'If 8.4% of paragraphs are NLP, always saying “not NLP” scores 91.7% accuracy and finds none of them. Plain logistic regression scored 92.0% with recall 0.038. Look at precision, recall, F1 and PR AUC for the rare class (step 5, practice 2).'),
  card('6. How do you handle class imbalance?', 'Class weights (class_weight="balanced" took recall from 0.038 to 0.692), moving the decision threshold, resampling (oversample the rare class or undersample the common one), more data for the rare class, and the right metric. Always change one thing and re-measure (steps 5 and 6).'),
  card('7. How do you choose a threshold?', 'From the business need, for example “find 80% of the rare class”, on held-out training predictions, never on the test set. Here that gave 0.11, and on test recall 0.885 with precision 0.561 (step 6, practice 5).'),
  card('8. ROC AUC or PR AUC?', 'With a rare positive class, ROC AUC looks good easily (0.951 here) because true negatives are plentiful; PR AUC (average precision) shows the real difficulty (0.628, against a random 0.083). Use PR AUC for imbalanced problems (step 6).'),
  card('9. When would a classical model beat a neural one?', 'Small data and clear keywords. With 1,248 paragraphs, TF-IDF + logistic regression (73.2%) beat a 2-block Transformer trained from scratch (51.8%) and matched a fastText-style model (71.2%). Pretrained encoders win because they bring knowledge from huge corpora (step 8).'),
  card('10. Your model scores well offline but badly in production. Why?', 'Often the split: near-duplicates or texts from the same source in train and test. Splitting by lesson instead of at random dropped macro F1 from 0.715 to 0.262. Also distribution shift, label noise and duplicated boilerplate. Split the way the model will be used (step 9).'),
];

const TXC_PRACTICE_CARDS = [
  card('P1. Precision and recall', 'TP 40, FP 10, FN 20. Precision, recall and F1?'),
  card('P2. Accuracy paradox', '1,000 emails, 20 are spam. A model always says “not spam”. Accuracy? Recall on spam?'),
  card('P3. Macro vs micro', 'Class A: TP 90, FP 10, FN 10. Class B: TP 1, FP 4, FN 9. F1 of each, macro F1, micro F1?'),
  card('P4. IDF by hand', 'scikit-learn’s idf is ln((1 + n) / (1 + df)) + 1. With n = 4 documents, a word in 1, 2 or 4 of them?'),
  card('P5. Threshold', 'Scores 0.9, 0.8, 0.6, 0.4, 0.35, 0.2, 0.1 with labels 1, 1, 0, 1, 1, 0, 0. Precision and recall at 0.5 and at 0.3?'),
  card('Check yourself', 'P1: 0.800, 0.667, 0.727. P2: 98.0%, 0. P3: 0.900, 0.133; macro 0.517, micro 0.847. P4: 1.916, 1.511, 1.000. P5: 0.5 → 0.667, 0.500; 0.3 → 0.800, 1.000.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '07-text-classification',
  code,
  factsTitle: 'Text classification',
  factsFoot: 'Baseline first, TF-IDF + logistic regression second, then read the confusion matrix and the mistakes. Pick the metric and the split that match how the model will be used.',
  steps: [
  {
    label: 'The task',
    title: 'The task, the data, and the baseline to beat',
    kind: 'Concept',
    body: [
      '<strong>Text classification</strong> means giving a text one label from a fixed list: spam or not, which support team, positive or negative, which topic. The task here: given a paragraph from this course, say which roadmap section it comes from. There are 7 labels and <strong>1,561</strong> paragraphs, after dropping 48 exact duplicates (repeated boilerplate lines).',
      'Count the classes before anything else. They are not equal: NLP has only 131 paragraphs (8.4%), programming 253. Then split into train (1,248) and test (313) with <strong>stratify</strong>, so each class keeps the same share in both parts.',
      'Set a <strong>baseline</strong>: always guessing the biggest class (python for AI) scores <strong>16.6%</strong>. Every model must beat this, and any model whose score is close to it has learned nothing. Interviewers like candidates who name a baseline before a model.',
    ],
    example: { title: 'Before any model', steps: [
      'Read 20 examples by hand.',
      'Count each class.',
      'Split with stratify (and by source, step 9).',
      'Score the majority-class baseline.',
    ] },
    note: { title: 'In AI', text: 'Real labelled data is usually the expensive part. Teams often start with a few hundred hand-labelled examples, a simple model, and an LLM to suggest labels that people then check.' },
    plain: [
      { term: 'label / class', means: 'The answer the model must give, from a fixed list.', everyday: 'The bin a letter is sorted into.', ai: 'spam, topic, intent, sentiment.' },
      { term: 'stratified split', means: 'A split that keeps each class’s share the same in train and test.', everyday: 'Each team gets the same mix of players.', ai: 'train_test_split(..., stratify=y).' },
      { term: 'baseline', means: 'The score of the simplest possible answer.', everyday: 'Guessing the most common answer on a quiz.', ai: 'The bar every model must clear.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Paragraphs', value: '1,561' },
      { label: 'Classes', value: '7' },
      { label: 'Smallest class (NLP)', value: '8.4%' },
      { label: 'Majority baseline', value: '16.6%', hot: true },
    ],
    view: () => row(
      table({ title: 'paragraphs per section', cols: ['count', 'share'],
        rows: [['182', '11.7%'], ['253', '16.2%'], ['260', '16.7%'], ['228', '14.6%'], ['258', '16.5%'], ['249', '16.0%'], ['131', '8.4%']],
        lead: (i) => ['maths', 'programming', 'python for AI', 'data engineering', 'machine learning', 'deep learning', 'NLP'][i], rowTone: (i) => (i === 6 ? 'hot' : '') }),
      col(codeBox(PY_TASK, 'python', 'the_task.py'), output(OUT_TASK, { title: 'Output', tone: (i) => (i === 8 ? 'keep' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'TF-IDF',
    title: 'Text to numbers: bag of words and TF-IDF',
    kind: 'Concept',
    body: [
      'A model needs numbers. The classic way is a <strong>bag of words</strong>: one column per word in the vocabulary, one row per text, and the cell says how often the word appears. Word order is thrown away. Here that gives a 1,248 × 2,645 matrix, and only <strong>1.12%</strong> of its cells are non-zero, so it is stored as a <strong>sparse</strong> matrix.',
      '<strong>TF-IDF</strong> reweights the counts: term frequency (how often in this text) times inverse document frequency (how rare across texts). “the” appears almost everywhere, idf <strong>1.09</strong>; “gradient” is rare, idf <strong>4.35</strong>. The top words of the example paragraph are inputs, operation, combination, truth: what it is about.',
      'The rule that catches people out: <strong>fit</strong> the vectorizer on the training set only, then only <strong>transform</strong> the test set. Fitting on all the data lets test-set words and frequencies leak into training.',
    ],
    example: { title: 'TF-IDF for one word', steps: [
      'tf: how often the word is in this paragraph (sublinear: 1 + log count).',
      'idf: ln((1 + n) / (1 + df)) + 1, df = paragraphs with the word.',
      'Multiply, then scale each row to length 1.',
      'min_df=2 drops words seen in only one paragraph.',
    ] },
    note: { title: 'In AI', text: 'TF-IDF is still the first thing to try, and BM25, its cousin, is the keyword half of most RAG search systems (the Semantic Search and RAG lessons).' },
    plain: [
      { term: 'bag of words', means: 'Counts of each word, order ignored.', everyday: 'A shopping list without the recipe.', ai: 'CountVectorizer.' },
      { term: 'TF-IDF', means: 'Word counts weighted up for rare words and down for common ones.', everyday: 'A rare clue counts more than “the”.', ai: 'TfidfVectorizer, BM25.' },
      { term: 'sparse matrix', means: 'A matrix that stores only its non-zero cells.', everyday: 'Writing down only the seats that are taken.', ai: 'scipy.sparse, what TF-IDF returns.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Matrix', value: '1,248 × 2,645' },
      { label: 'Non-zero', value: '1.12%' },
      { label: 'idf of “the”', value: '1.09' },
      { label: 'idf of “gradient”', value: '4.35', hot: true },
    ],
    view: () => row(
      table({ title: 'top TF-IDF words, example paragraph', cols: ['weight'],
        rows: [['0.35'], ['0.29'], ['0.29'], ['0.29'], ['0.25']], lead: (i) => ['inputs', '1s', 'operation', 'combination', 'truth'][i] }),
      col(codeBox(PY_TFIDF, 'python', 'tfidf.py'), output(OUT_TFIDF, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Baseline model',
    title: 'TF-IDF + logistic regression: the baseline that is hard to beat',
    kind: 'Step',
    body: [
      '<strong>Logistic regression</strong> learns one weight per word per class and picks the class with the highest score; softmax turns the scores into probabilities. On TF-IDF features it trained in under a second and scored <strong>73.2%</strong> accuracy (macro F1 0.714), against the 16.6% baseline.',
      'It is also easy to read. The words with the largest weights per class: maths → curve, loss, valley, slope; programming → git, list, commit; deep learning → pytorch, layers, weights; NLP → attention, token, vectors, words. If those lists look wrong, the data or the labels are wrong.',
      'This pair is the standard first model in industry: fast, cheap, explainable, and often within a few points of much bigger models on keyword-driven tasks. Build it first so every fancier model has a number to beat.',
    ],
    example: { title: 'Why start here', steps: [
      'Trains in under a second.',
      'No GPU, tiny model file (step 10).',
      'Weights show which words drive each class.',
      'Gives every later model a number to beat.',
    ] },
    note: { title: 'Watch out', text: 'Strong single-word signals can be shortcuts. If every NLP example mentioned “attention” and a new NLP text did not, the model would miss it. Step 9 shows how a different split exposes this.' },
    plain: [
      { term: 'logistic regression', means: 'A linear model whose scores become class probabilities.', everyday: 'Adding up points for and against each answer.', ai: 'The default text baseline.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Accuracy', value: '73.2%', hot: true },
      { label: 'Macro F1', value: '0.714' },
      { label: 'Training time', value: 'under 1 s' },
      { label: 'Baseline', value: '16.6%' },
    ],
    view: () => row(
      table({ title: 'strongest words per class', cols: ['top words'],
        rows: [['curve, loss, valley'], ['git, list, commit'], ['axis, cell, ax'], ['column, month, age'], ['score, supervised, learning'], ['pytorch, layers, layer'], ['attention, token, vectors']],
        lead: (i) => ['maths', 'programming', 'python for AI', 'data engineering', 'machine learning', 'deep learning', 'NLP'][i] }),
      col(codeBox(PY_LOGREG, 'python', 'tfidf_logreg.py'), output(OUT_LOGREG, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Metrics',
    title: 'Beyond accuracy: confusion matrix, precision, recall, F1',
    kind: 'Concept',
    body: [
      'A <strong>confusion matrix</strong> has one row per true class and one column per predicted class; the diagonal is right, everything else is a specific mistake. The NLP row reads 0, 0, 2, 0, 1, 12, 11: of 26 NLP paragraphs, 11 were found and <strong>12 were called deep learning</strong>. That is the most useful single fact in this lesson, because attention and Transformers really do sit in both sections.',
      'For one class: <strong>precision</strong> = TP / (TP + FP), how many of the flagged were right; <strong>recall</strong> = TP / (TP + FN), how many of the real ones were found; <strong>F1</strong> is their harmonic mean. For NLP: TP 11, FP 3, FN 15 → precision <strong>0.786</strong>, recall <strong>0.423</strong>, F1 0.550. Accuracy alone hid this.',
      'To summarise all classes: <strong>macro</strong> averages each class equally (0.714), <strong>weighted</strong> by class size (0.726), and <strong>micro</strong> pools every count, which for one label per text equals accuracy (0.732). Macro is the honest one when small classes matter.',
    ],
    example: { title: 'Which number for which question', steps: [
      '“Of what we flagged, how much was right?” Precision.',
      '“Of what was there, how much did we find?” Recall.',
      'One number for both: F1.',
      'Small classes matter: macro average.',
    ] },
    note: { title: 'In AI', text: 'In spam filtering a false positive (a real email lost) costs more than a false negative, so precision matters most; in disease screening missing a case is worse, so recall matters most. Say which error is worse before picking the metric.' },
    plain: [
      { term: 'confusion matrix', means: 'A table of true class against predicted class.', everyday: 'A tally of which twins people mix up.', ai: 'The first thing to read after accuracy.' },
      { term: 'precision / recall', means: 'Share of flags that are right / share of real cases found.', everyday: 'A fishing net that catches few wrong fish / misses few fish.', ai: 'The two sides of every classifier.' },
      { term: 'macro average', means: 'The plain mean of per-class scores.', everyday: 'Every class gets one vote.', ai: 'average="macro" in scikit-learn.' },
    ],
    lines: part(4),
    facts: [
      { label: 'NLP called deep learning', value: '12 of 26', hot: true },
      { label: 'NLP precision', value: '0.786' },
      { label: 'NLP recall', value: '0.423' },
      { label: 'Macro / weighted F1', value: '0.714 / 0.726' },
    ],
    view: () => row(
      table({ title: 'NLP, by hand', cols: ['value'],
        rows: [['11'], ['3'], ['15'], ['0.786'], ['0.423'], ['0.550']], lead: (i) => ['TP', 'FP', 'FN', 'precision', 'recall', 'F1'][i], rowTone: (i) => (i === 4 ? 'hot' : '') }),
      col(codeBox(PY_METRICS, 'python', 'metrics.py'), output(OUT_METRICS, { title: 'Output', tone: (i) => (i === 9 ? 'keep' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Imbalance',
    title: 'Class imbalance: when accuracy lies',
    kind: 'Step',
    body: [
      'Turn the task into a yes/no question: is this an NLP paragraph? Only <strong>8.4%</strong> are. A model that always says no scores <strong>91.7%</strong> accuracy and finds none of them. Plain logistic regression scored 92.0%, but with recall <strong>0.038</strong>: it found 1 of 26. High accuracy, useless model.',
      'The model is not broken; it learned that “no” is almost always right. <strong>class_weight="balanced"</strong> makes each mistake on the rare class cost more (here about 11 times more, the ratio of the two classes), so the model pays attention to it. Recall went from 0.038 to <strong>0.692</strong>, F1 from 0.074 to 0.679, and even accuracy rose to 94.6%.',
      'Other fixes: oversample the rare class (copy it, or make variants), undersample the common one, collect more rare examples, or move the threshold (next step). Whatever you choose, judge it on precision, recall, F1 and <strong>average precision</strong> for the rare class, not accuracy.',
    ],
    example: { title: 'Fixes for imbalance, cheapest first', steps: [
      'Use the right metric (F1, PR AUC).',
      'Class weights.',
      'Move the threshold.',
      'Resample, or label more rare examples.',
    ] },
    note: { title: 'Watch out', text: 'Resample only the training set, after splitting. Oversampling before the split puts copies of the same text in train and test, and the score looks far better than it is.' },
    plain: [
      { term: 'class imbalance', means: 'One class is much rarer than the others.', everyday: 'Finding the few fraud cases among thousands of payments.', ai: 'Fraud, spam, defects, rare diseases.' },
      { term: 'class weight', means: 'Making mistakes on some classes cost more in training.', everyday: 'Marking the hard exam question worth more points.', ai: 'class_weight="balanced", pos_weight in PyTorch.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Always “no”', value: '91.7% accuracy' },
      { label: 'Plain recall', value: '0.038', hot: true },
      { label: 'Balanced recall', value: '0.692' },
      { label: 'Balanced F1', value: '0.679' },
    ],
    view: () => row(
      table({ title: 'is it an NLP paragraph? (26 of 313)', cols: ['accuracy', 'recall', 'F1'],
        rows: [['91.7%', '0.000', '0.000'], ['92.0%', '0.038', '0.074'], ['94.6%', '0.692', '0.679']],
        lead: (i) => ['always no', 'logistic regression', '+ balanced weights'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_IMBAL, 'python', 'imbalance.py'), output(OUT_IMBAL, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'hot' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Threshold',
    title: 'The threshold is a choice: trade precision for recall',
    kind: 'Step',
    body: [
      'A classifier gives a probability; the <strong>threshold</strong> turns it into yes or no. 0.5 is only a default. With the plain model: at 0.5 it flags 1 paragraph (precision 1.000, recall 0.038); at 0.2 it flags 14 (0.643, 0.346); at 0.1 it flags 49 (0.469, <strong>0.885</strong>). Lower the bar and you find more, with more false alarms.',
      'Choose the threshold from what the job needs, for example “find at least 80% of NLP paragraphs”, and choose it on <strong>held-out training predictions</strong> (cross_val_predict), never on the test set. That gave <strong>0.11</strong>; on test it reached recall 0.885 with precision 0.561.',
      '<strong>ROC AUC</strong> (0.951) and <strong>PR AUC</strong> (average precision, 0.628) score the ranking over all thresholds. With a rare class, ROC AUC looks great because there are so many easy negatives; PR AUC starts from the base rate (0.083 for a random model) and shows the real difficulty.',
    ],
    example: { title: 'Picking a threshold', steps: [
      'Write the need: “recall at least 80%”.',
      'Get probabilities on held-out training folds.',
      'Find the highest threshold that meets it: 0.11.',
      'Report test precision and recall once: 0.561, 0.885.',
    ] },
    note: { title: 'In AI', text: 'Content moderation and fraud teams usually run two thresholds: above the high one, act automatically; between the two, send to a person. The threshold is a product decision as much as a modelling one.' },
    plain: [
      { term: 'threshold', means: 'The probability above which the answer is yes.', everyday: 'The pass mark of an exam.', ai: 'predict_proba ≥ t.' },
      { term: 'ROC AUC / PR AUC', means: 'Scores of how well a model ranks positives above negatives, over all thresholds.', everyday: 'Judging a sorter by its whole list, not one cut.', ai: 'PR AUC for rare classes.' },
    ],
    lines: part(6),
    facts: [
      { label: 'At 0.5', value: 'recall 0.038' },
      { label: 'Chosen threshold', value: '0.11', hot: true },
      { label: 'Test recall / precision', value: '0.885 / 0.561' },
      { label: 'ROC AUC vs PR AUC', value: '0.951 vs 0.628' },
    ],
    view: () => row(
      table({ title: 'plain model, test set', cols: ['flagged', 'precision', 'recall'],
        rows: [['1', '1.000', '0.038'], ['3', '0.667', '0.077'], ['14', '0.643', '0.346'], ['49', '0.469', '0.885']],
        lead: (i) => `threshold ${[0.5, 0.3, 0.2, 0.1][i]}`, colTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_THRESH, 'python', 'threshold.py'), output(OUT_THRESH, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Features',
    title: 'Comparing features and models fairly: cross-validation',
    kind: 'Step',
    body: [
      'One train/test split gives one noisy number. To compare options, use <strong>5-fold cross-validation</strong>: five splits, five scores, report the mean and spread. Put the vectorizer and the model in one <strong>pipeline</strong> so each fold fits TF-IDF on its own training part only.',
      'Results (macro F1): words + logistic regression 0.675 ± 0.011; adding <strong>bigrams</strong> made it worse, 0.638, because pairs of words are rarer and this dataset is small; <strong>character 3-5 grams</strong> 0.712, because they match word parts (token, tokens, tokenizer); Naive Bayes 0.700 in 0.2 s; a <strong>linear SVM</strong> 0.715 ± 0.026.',
      'The spreads (about ±0.02) are as big as several of the gaps, so the top three are effectively tied. Saying that out loud, instead of declaring a winner from the third decimal, is what interviewers want to hear.',
    ],
    example: { title: 'A fair comparison', steps: [
      'Same folds for every option (fixed random_state).',
      'Everything that learns from data inside the pipeline.',
      'Report mean ± spread.',
      'Treat gaps smaller than the spread as ties.',
    ] },
    note: { title: 'Watch out', text: 'The step-3 test score (0.714) and the cross-validated score for the same setup (0.675) differ by 0.04 just because of which paragraphs landed in the test set. One split is one roll of the dice.' },
    plain: [
      { term: 'cross-validation', means: 'Training and testing on several different splits, then averaging.', everyday: 'Asking five judges, not one.', ai: 'cross_val_score(cv=5).' },
      { term: 'n-grams', means: 'Runs of n words (or characters) used as features.', everyday: '“New York” as one item, not “new” and “york”.', ai: 'ngram_range, analyzer="char_wb".' },
      { term: 'Naive Bayes', means: 'A fast model that treats every word as independent evidence.', everyday: 'Adding up the odds from each clue separately.', ai: 'A classic spam filter.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Words + LogReg', value: '0.675' },
      { label: '+ bigrams', value: '0.638' },
      { label: 'Char 3-5 grams', value: '0.712' },
      { label: 'Linear SVM', value: '0.715 ± 0.026', hot: true },
    ],
    view: () => row(
      table({ title: '5-fold macro F1', cols: ['mean', 'spread', 'time'],
        rows: [['0.675', '0.011', '6.6 s'], ['0.638', '0.019', '7.4 s'], ['0.712', '0.015', '13.0 s'], ['0.700', '0.021', '0.2 s'], ['0.715', '0.026', '0.3 s']],
        lead: (i) => ['words + LogReg', '+ bigrams', 'char 3-5 + LogReg', 'Naive Bayes', 'linear SVM'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_FEAT, 'python', 'compare.py'), output(OUT_FEAT, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Neural',
    title: 'Neural models from scratch, and why pretrained ones win',
    kind: 'Step',
    body: [
      'A neural classifier turns words into learned vectors (the Word Embeddings lesson) and combines them. The simplest, <strong>fastText-style</strong>: average the word vectors, one linear layer. It scored <strong>71.2%</strong> in 3 seconds, about the same as TF-IDF + logistic regression (73.2%).',
      'A 2-block <strong>Transformer encoder</strong> trained from scratch, mean-pooled over real tokens (the Transformer Architecture lesson), took 87 seconds and scored only <strong>51.8%</strong>. With 1,248 short paragraphs there is too little data to learn language from zero; the bigger model mostly memorises.',
      'This is why the real recipe is <strong>fine-tuning a pretrained encoder</strong> (BERT, RoBERTa, ModernBERT, DeBERTa): it already learned language from billions of words, so a few hundred labels are enough to add a classification head and train a few epochs. Pretrained downloads are blocked here, so the lesson shows the from-scratch result honestly; with Hugging Face it is AutoModelForSequenceClassification plus a Trainer, about 20 lines.',
    ],
    example: { title: 'Which model when', steps: [
      'Hundreds of examples, keywords matter: TF-IDF + linear model.',
      'Thousands, meaning matters: fine-tune a pretrained encoder.',
      'No labels yet: prompt an LLM (zero-shot), then label.',
      'Very high volume: distil into a small encoder.',
    ] },
    note: { title: 'In AI', text: 'A common production pattern: an LLM labels a few thousand examples, people check a sample, and a small fine-tuned encoder serves the traffic at a fraction of the cost and latency.' },
    plain: [
      { term: 'fine-tuning', means: 'Continuing to train a pretrained model on your own labelled data.', everyday: 'Teaching an experienced cook your restaurant’s menu.', ai: 'BERT + a classification head.' },
      { term: 'zero-shot', means: 'Classifying with no training examples, from a description of the labels.', everyday: 'Sorting mail using only the department names.', ai: 'Prompting an LLM with the label list.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Bag of embeddings', value: '71.2%' },
      { label: 'Small encoder, from scratch', value: '51.8%', hot: true },
      { label: 'TF-IDF + LogReg', value: '73.2%' },
      { label: 'Training data', value: '1,248 paragraphs' },
    ],
    view: () => row(
      table({ title: 'same test set', cols: ['params', 'time', 'accuracy'],
        rows: [['176,903', '3 s', '71.2%'], ['251,527', '87 s', '51.8%'], ['sparse weights', 'under 1 s', '73.2%']],
        lead: (i) => ['bag of embeddings', 'Transformer, scratch', 'TF-IDF + LogReg'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_NEURAL, 'python', 'neural.py'), output(OUT_NEURAL, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Split by source',
    title: 'How you split decides what you measure',
    kind: 'Step',
    body: [
      'So far paragraphs were split at random, so test paragraphs come from lessons that also gave training paragraphs. The model can recognise the lesson’s own words (truth table, git, attention) rather than the section. Split so that <strong>whole lessons</strong> are unseen, and macro F1 falls from <strong>0.715 to 0.262</strong>.',
      'Neither number is wrong; they answer different questions. Random folds: “sort new paragraphs from lessons we have”. Lesson folds: “sort a lesson we have never seen”, which is far harder because each lesson has its own vocabulary. Pick the split that matches how the model will be used. Group by user, document, customer or date whenever texts from one source are alike.',
      'Then read the mistakes, most confident first. A paragraph about a shell command (“A line that starts with ! …”) from Jupyter was called programming; one about mean absolute error from data engineering was called machine learning. Many errors are reasonable, which says the labels overlap, not that the model is weak. The 48 duplicates were one boilerplate line copied into up to 18 lessons with different labels: drop them.',
    ],
    example: { title: 'Choosing the split', steps: [
      'Ask how the model will meet new data.',
      'Group texts by their source (GroupKFold).',
      'Split by time if the future is what you predict.',
      'Remove duplicates and near-duplicates first.',
    ] },
    note: { title: 'In AI', text: 'Leakage between train and test is the most common reason a model that scored 95% offline disappoints in production. Benchmarks for LLMs have the same problem: test questions found in the training data.' },
    plain: [
      { term: 'data leakage', means: 'Information from the test set reaching training.', everyday: 'Seeing the exam questions in advance.', ai: 'Inflated offline scores.' },
      { term: 'group split', means: 'Keeping all items from one source on the same side of the split.', everyday: 'All of one student’s essays in the same pile.', ai: 'GroupKFold, by user or document.' },
      { term: 'error analysis', means: 'Reading the model’s mistakes to find patterns.', everyday: 'Going through a marked test, question by question.', ai: 'The step that finds label problems.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Random folds', value: '0.715' },
      { label: 'Folds by lesson', value: '0.262', hot: true },
      { label: 'Duplicates dropped', value: '48' },
      { label: 'One line copied into', value: '18 lessons' },
    ],
    view: () => row(
      table({ title: 'linear SVM, macro F1', cols: ['split', 'macro F1'],
        rows: [['random 5-fold', '0.715'], ['5 folds by lesson', '0.262']], lead: (i) => ['same lessons in both', 'unseen lessons'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_SPLIT, 'python', 'split_by_source.py'), output(OUT_SPLIT, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Shipping',
    title: 'Shipping it: one pipeline, saved and timed',
    kind: 'Step',
    body: [
      'Ship the vectorizer and the model as <strong>one pipeline object</strong>, trained on all the data once the choices are made. Saved with joblib it is <strong>222 KiB</strong> and classifies a paragraph in about <strong>17 microseconds</strong> on one CPU core: tens of thousands a second with no GPU.',
      'New sentences: “Split the sentence into subword tokens …” → NLP 28%; “Join the orders table to the customers table …” → data engineering 43%; “The learning rate controls how big a step gradient descent takes” → maths 39%, which is right for this course because gradient descent is taught in the maths section’s Optimization lesson.',
      'Look at the probabilities, not just the label. Top probabilities around 0.3 to 0.4 mean the model is unsure; with 7 classes 0.14 is chance. Unsure cases are the ones to send to a person, or to a bigger model.',
    ],
    example: { title: 'Before shipping', steps: [
      'One pipeline: same preprocessing in training and serving.',
      'Save it and record the library versions.',
      'Measure speed and size.',
      'Log low-confidence predictions for review.',
    ] },
    note: { title: 'Watch out', text: 'A pickled scikit-learn model must be loaded with the same scikit-learn version, and joblib files can run code when loaded, so only load files you made. For a web service in Node, export to ONNX or call a small Python service.' },
    lines: part(10),
    facts: [
      { label: 'Model file', value: '222 KiB' },
      { label: 'Per paragraph', value: '17 µs', hot: true },
      { label: 'Chance, 7 classes', value: '14%' },
      { label: '“orders table” text', value: 'data engineering 43%' },
    ],
    view: () => row(
      col(
        table({ title: 'new sentences', cols: ['top class', 'probability'],
          rows: [['NLP', '28%'], ['data engineering', '43%'], ['maths', '39%']], lead: (i) => ['subword tokens', 'join two tables', 'learning rate'][i] }),
        callout('Baseline, TF-IDF + linear model, confusion matrix, then the right metric and the right split.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'ship.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about text classification',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 5 and 10 come up most: precision against recall, why accuracy misleads with imbalance, and why offline scores fail in production. Be ready to compute precision, recall and F1 from a confusion matrix by hand (practice 1 and 3).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When asked to build a classifier, say the baseline and the metric before the model. “I would start with TF-IDF and logistic regression, measure macro F1 against the majority class” sounds like someone who has shipped one.' },
    view: () => row(col(...TXC_QA.slice(0, 5)), col(...TXC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only NumPy.',
      'All five are hand calculations that interviewers ask for on a whiteboard; time yourself, each should take under two minutes.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Make the task harder and more honest: rerun steps 3 and 7 with GroupKFold by lesson. Which features hold up best on unseen lessons, words or character n-grams, and why?' },
    lines: part(11),
    view: () => row(
      col(...TXC_PRACTICE_CARDS),
      col(
        codeBox(TXC_PY_PRACTICE, 'python', 'practice.py'),
        output(TXC_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
