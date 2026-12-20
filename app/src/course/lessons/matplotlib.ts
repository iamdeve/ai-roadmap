// 03 · Matplotlib: figure and axes, plot() a loss curve, labels and legend,
// train vs validation (overfitting), log scale and a learning-rate sweep,
// mean ± std over seeds with a twin axis, scatter, bar, histogram, a subplots
// grid, imshow for a confusion matrix, savefig, reference lines and arrows,
// barh, error bars and box plots, ROC and precision-recall curves; then
// thirteen interview questions and eight practice exercises.
//
// Every snippet below was run with matplotlib 3.11 (Agg backend), NumPy 1.25
// and Python 3.11, in order, in one session (so `rng` keeps drawing the same
// numbers). The outputs are pasted as printed, and every chart image in
// /lessons/matplotlib/ is the real figure that snippet made, saved as PNG
// with bbox_inches="tight" (the way Jupyter shows it). Only anatomy.png has
// extra coloured labels drawn on top for this page. The log-scale, seeds and
// practice parts ran later in the same session with matplotlib 3.11.2, NumPy
// 2.5 and Python 3.13, using their own generators so `rng` draws the same
// numbers as before; their charts were saved at dpi 140 with the same
// bbox_inches="tight". The three toolkit steps (annotate.png, more-charts.png,
// roc-pr.png) and practice 6 to 8 ran in December 2026 on matplotlib 3.11.2
// with Python 3.13, saved the same way.

import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_FIG = `import numpy as np
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 3.5))
print(fig)
print(ax)
print(type(fig).__name__, type(ax).__name__)`;
const OUT_FIG = `Figure(600x350)
Axes(0.125,0.11;0.775x0.77)
Figure Axes`;

const PY_LINE = `rng = np.random.default_rng(0)
epochs = np.arange(1, 21)           # 1, 2, ..., 20
train = 2.3 * np.exp(-0.25 * epochs) + 0.1
train += rng.normal(0, 0.02, 20)    # a little noise
print(epochs[:5])
print(train[:5].round(2))

fig, ax = plt.subplots(figsize=(6, 3.5))
lines = ax.plot(epochs, train)
print(len(lines), type(lines[0]).__name__)`;
const OUT_LINE = `[1 2 3 4 5]
[1.89 1.49 1.2  0.95 0.75]
1 Line2D`;

const PY_LABELS = `fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(epochs, train, marker="o", label="train")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("Training loss")
ax.set_xticks([1, 5, 10, 15, 20])
ax.legend()
ax.grid(alpha=0.3)
print(ax.get_title(), "|", ax.get_xlabel())
print([round(v, 2) for v in ax.get_xlim()])`;
const OUT_LABELS = `Training loss | epoch
[0.05, 20.95]`;

const PY_VAL = `val = 2.3 * np.exp(-0.25 * epochs) + 0.25
val += 0.006 * np.clip(epochs - 7, 0, None) ** 2
val += rng.normal(0, 0.015, 20)
best = epochs[val.argmin()]
print("best epoch:", best)
print("val loss there:", val.min().round(3))
print("val loss at 20:", val[-1].round(3))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(epochs, train, label="train")
ax.plot(epochs, val, label="validation")
ax.axvline(best, color="gray", ls="--",
           label=f"best epoch ({best})")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.legend()`;
const OUT_VAL = `best epoch: 11
val loss there: 0.478
val loss at 20: 1.302`;

const PY_LOG = `rng2 = np.random.default_rng(1)       # its own generator
lrs = np.logspace(-5, 0, 30)          # 1e-05 ... 1, evenly on a log scale
x = np.log10(lrs)
lr_loss = 2.3 - 0.35 * (x + 5) + 3 * np.clip(x + 1.5, 0, None) ** 2
lr_loss += rng2.normal(0, 0.03, 30)
print(f"tried {lrs[0]:.0e} to {lrs[-1]:.0e}, {len(lrs)} rates")
print(f"lowest loss at lr = {lrs[lr_loss.argmin()]:.1e}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
a1.plot(lrs, lr_loss, marker=".")
a1.set_xscale("log")
a1.set_xlabel("learning rate (log scale)")
a1.set_ylabel("loss after 1 epoch")
a2.plot(epochs, train)
a2.set_yscale("log")
a2.set_xlabel("epoch")
a2.set_title("training loss, log y")
print(a1.get_xscale(), a2.get_yscale())`;
const OUT_LOG = `tried 1e-05 to 1e+00, 30 rates
lowest loss at lr = 4.2e-02
log log`;

const PY_SPREAD = `runs = np.array([2.3 * np.exp(-0.25 * epochs) + 0.1
                 + rng2.normal(0, 0.05, 20) for _ in range(5)])
mean, std = runs.mean(axis=0), runs.std(axis=0)
acc = 0.95 - 0.6 * np.exp(-0.3 * epochs)
print(runs.shape)
print("final loss:", mean[-1].round(3), "+/-", std[-1].round(3))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(epochs, mean, color="tab:blue", label="loss, mean of 5 seeds")
ax.fill_between(epochs, mean - std, mean + std,
                color="tab:blue", alpha=0.2, label="+/- 1 std")
ax.set_xlabel("epoch")
ax.set_ylabel("loss", color="tab:blue")
ax2 = ax.twinx()                      # second y axis, same x
ax2.plot(epochs, acc, color="tab:orange", label="accuracy")
ax2.set_ylabel("accuracy", color="tab:orange")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="center right")
print(len(fig.axes), "axes in one figure")`;
const OUT_SPREAD = `(5, 20)
final loss: 0.125 +/- 0.024
2 axes in one figure`;

const PY_SCATTER = `n = 50
ham  = rng.normal([40, 1], [15, 0.8], (n, 2))
spam = rng.normal([90, 5], [20, 1.5], (n, 2))
X = np.vstack([ham, spam])        # 100 rows, 2 features
y = np.array([0] * n + [1] * n)   # 0 = ham, 1 = spam
print(X.shape, y.shape)
print(X[:2].round(1))

fig, ax = plt.subplots(figsize=(6, 3.5))
for k, name in [(0, "ham"), (1, "spam")]:
    pts = X[y == k]
    ax.scatter(pts[:, 0], pts[:, 1], label=name,
               alpha=0.7)
ax.set_xlabel("words in email")
ax.set_ylabel("links in email")
ax.legend()`;
const OUT_SCATTER = `(100, 2) (100,)
[[21.1  2.2]
 [60.2  1.6]]`;

const PY_BAR = `labels = rng.choice(["positive", "negative", "neutral"],
                    size=1000, p=[0.62, 0.29, 0.09])
names, counts = np.unique(labels, return_counts=True)
print(names)
print(counts)

fig, ax = plt.subplots(figsize=(6, 3.5))
bars = ax.bar(names, counts,
              color=["tab:red", "tab:gray", "tab:green"])
ax.bar_label(bars)
ax.set_ylabel("reviews")
ax.set_title("Label counts (1000 reviews)")`;
const OUT_BAR = `['negative' 'neutral' 'positive']
[310  72 618]`;

const PY_HIST = `lengths = rng.lognormal(3.5, 0.6, 1000).astype(int)
p95 = round(np.percentile(lengths, 95))
print("mean:", lengths.mean().round(1))
print("median:", np.median(lengths))
print("95th percentile:", p95)
print("max:", lengths.max())

fig, ax = plt.subplots(figsize=(6, 3.5))
per_bin, edges, _ = ax.hist(lengths, bins=40)
ax.axvline(p95, color="tab:red", ls="--",
           label=f"95% are under {p95}")
ax.set_xlabel("words per review")
ax.set_ylabel("reviews")
ax.legend()
print("bin width:", (edges[1] - edges[0]).round(1))`;
const OUT_HIST = `mean: 39.2
median: 32.0
95th percentile: 91
max: 171
bin width: 4.2`;

const PY_GRID = `fig, axes = plt.subplots(2, 2, figsize=(8, 5))
print(axes.shape)
axes[0, 0].plot(epochs, train, label="train")
axes[0, 0].plot(epochs, val, label="val")
axes[0, 0].set_title("loss")
axes[0, 0].legend()
axes[0, 1].scatter(X[:, 0], X[:, 1], c=y, s=12)
axes[0, 1].set_title("features")
axes[1, 0].bar(names, counts)
axes[1, 0].set_title("labels")
axes[1, 1].hist(lengths, bins=40)
axes[1, 1].set_title("text length")
fig.tight_layout()`;
const OUT_GRID = `(2, 2)`;

const PY_CM = `classes = ["neg", "neu", "pos"]
y_true = rng.integers(0, 3, 300)
y_pred = y_true.copy()
wrong = rng.random(300) < 0.2          # 20% mistakes
y_pred[wrong] = rng.integers(0, 3, wrong.sum())
cm = np.zeros((3, 3), dtype=int)
np.add.at(cm, (y_true, y_pred), 1)     # count pairs
print(cm)
print("accuracy:", (y_true == y_pred).mean().round(3))

fig, ax = plt.subplots(figsize=(4.6, 3.8))
im = ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, v, ha="center", va="center",
            color="white" if v > 50 else "black")
ax.set_xticks(range(3), classes)
ax.set_yticks(range(3), classes)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
fig.colorbar(im)`;
const OUT_CM = `[[87  4  7]
 [ 5 87  6]
 [ 5  8 91]]
accuracy: 0.883`;

const PY_SAVE = `import os
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(epochs, train, label="train")
ax.plot(epochs, val, label="validation")
ax.set_xlabel("epoch")
ax.legend()

fig.savefig("loss.png")             # dpi=100
fig.savefig("loss_hd.png", dpi=200)
fig.savefig("loss_tight.png", bbox_inches="tight")
fig.savefig("loss.svg")             # vector
plt.close(fig)                      # free memory

for f in ["loss.png", "loss_hd.png", "loss_tight.png"]:
    h, w, _ = plt.imread(f).shape
    print(f"{f:15} {w} x {h} px")
print(os.path.getsize("loss.svg") // 1024, "KB svg")`;
const OUT_SAVE = `loss.png        600 x 350 px
loss_hd.png     1200 x 700 px
loss_tight.png  525 x 333 px
21 KB svg`;

// toolkit steps added Dec 2026: matplotlib 3.11.2, scikit-learn 1.10, Python 3.13;
// charts saved at dpi 140 with bbox_inches="tight".
const PY_ANNOT = String.raw`import numpy as np
import matplotlib.pyplot as plt
ep = np.arange(1, 21)
val = 1.2 * np.exp(-ep / 4) + 0.02 * (ep - 11) ** 2 / 10 + 0.35
best = int(ep[val.argmin()])
plt.style.use("seaborn-v0_8-whitegrid")              # one line changes the whole look
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.plot(ep, val, marker="o", label="validation loss")
ax.axhline(0.5, color="grey", linestyle="--", label="target 0.5")
ax.axvline(best, color="tab:red", linestyle=":")
ax.annotate(f"best epoch {best}\nloss {val.min():.2f}", xy=(best, val.min()), xytext=(best + 3, val.min() + 0.35),
            arrowprops=dict(arrowstyle="->"))
ax.text(1.2, 0.43, "below target: good enough", fontsize=8, color="grey")
ax.set(xlim=(0, 21), ylim=(0.3, 1.4), xlabel="epoch", ylabel="loss", title="Mark what matters")
ax.set_xticks([1, 5, 10, 15, 20])
ax.legend(loc="upper right")
print(best, round(float(val.min()), 3), tuple(float(v) for v in ax.get_xlim()), len(ax.lines), "lines")
plt.style.use("default")`;
const OUT_ANNOT = String.raw`14 0.404 (0.0, 21.0) 3 lines`;
const PY_MORE = String.raw`import numpy as np
import matplotlib.pyplot as plt
feat = {"worst perimeter": 0.18, "worst radius": 0.13, "mean concave pts": 0.10, "worst area": 0.08, "mean texture": 0.03}
models = ["logistic", "forest", "boosting", "tree"]
mean = [0.979, 0.967, 0.970, 0.926]; std = [0.012, 0.016, 0.014, 0.021]
rng = np.random.default_rng(5)
lens = [rng.normal(12, 3, 200), rng.normal(20, 6, 200), rng.normal(8, 2, 200)]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
names, vals = zip(*sorted(feat.items(), key=lambda kv: kv[1]))
axs[0].barh(names, vals, color="tab:blue")                    # long labels fit on a horizontal bar
axs[0].set(title="Feature importance", xlabel="importance")
axs[1].errorbar(models, mean, yerr=std, fmt="o", capsize=4)  # mean with a +/- 1 std whisker
axs[1].set(title="CV accuracy, mean ± std", ylim=(0.88, 1.0))
axs[2].boxplot(lens, tick_labels=["bug", "billing", "question"])
axs[2].set(title="Words per ticket", ylabel="words")
print("medians", [round(float(np.median(l)), 1) for l in lens], "| bars", len(axs[0].patches), "| models", len(mean))`;
const OUT_MORE = String.raw`medians [11.7, 19.7, 8.2] | bars 5 | models 4`;
const PY_ROCPR = String.raw`import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_tr, y_tr)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for name, m in [("logistic", lr), ("tree depth 3", tree)]:
    p = m.predict_proba(X_te)[:, 1]
    r = RocCurveDisplay.from_predictions(y_te, p, name=name, ax=a1)
    q = PrecisionRecallDisplay.from_predictions(y_te, p, name=name, ax=a2)
    print(name, "AUC %.3f" % r.roc_auc, "AP %.3f" % q.average_precision)
a1.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
a1.set_title("ROC curve"); a2.set_title("Precision-recall curve")`;
const OUT_ROCPR = String.raw`logistic AUC 0.995 AP 0.997
tree depth 3 AUC 0.938 AP 0.954`;
const PY_PRACTICE = `rng3 = np.random.default_rng(7)

# P1: box plot of two groups, with outliers
short = rng3.normal(30, 8, 200)
long_ = np.append(rng3.normal(55, 15, 200), [140, 150])
fig, ax = plt.subplots()
bp = ax.boxplot([short, long_], tick_labels=["tweets", "reviews"])
print("P1", [round(float(m.get_ydata()[0]), 1) for m in bp["medians"]],
      [len(f.get_ydata()) for f in bp["fliers"]])

# P2: three rows that share one x axis
fig, axes = plt.subplots(3, 1, sharex=True)
axes[0].plot([0, 50], [1, 0])
print("P2", axes.shape, axes[2].get_xlim() == axes[0].get_xlim())

# P3: grouped bars, precision and recall per class
x = np.arange(3)
w = 0.35
fig, ax = plt.subplots()
b1 = ax.bar(x - w / 2, [0.91, 0.78, 0.85], w, label="precision")
b2 = ax.bar(x + w / 2, [0.88, 0.70, 0.90], w, label="recall")
print("P3", [round(float(b.get_x() + b.get_width() / 2), 3) for b in b1 + b2])

# P4: a 4 x 3 inch figure at 300 dpi
fig, ax = plt.subplots(figsize=(4, 3))
fig.savefig("p4.png", dpi=300)
print("P4", plt.imread("p4.png").shape[:2])

# P5: figures stay open until you close them
plt.close("all")
for i in range(25):
    fig, ax = plt.subplots()
print("P5", len(plt.get_fignums()), end=" ")
plt.close("all")
print(len(plt.get_fignums()))
# P6: horizontal bars, largest at the top
imp = {"age": 0.05, "income": 0.31, "tenure": 0.17, "plan": 0.09}
fig, ax = plt.subplots()
names, vals = zip(*sorted(imp.items(), key=lambda kv: kv[1]))
ax.barh(names, vals)
print("P6", [t.get_text() for t in ax.get_yticklabels()])

# P7: mark the lowest validation loss with an arrow
val = np.array([0.9, 0.6, 0.45, 0.41, 0.43, 0.5])
fig, ax = plt.subplots()
ax.plot(val)
i = int(val.argmin())
a = ax.annotate("best", xy=(i, float(val[i])), xytext=(i + 1, float(val[i]) + 0.2), arrowprops=dict(arrowstyle="->"))
print("P7", a.xy)

# P8: two charts that must share one y scale
fig, (l, r) = plt.subplots(1, 2, sharey=True)
l.plot([0.2, 0.9]); r.plot([0.4, 0.6])
print("P8", l.get_ylim() == r.get_ylim())
plt.close("all")`;
const OUT_PRACTICE = `P1 [29.0, 54.3] [2, 3]
P2 (3,) True
P3 [-0.175, 0.825, 1.825, 0.175, 1.175, 2.175]
P4 (900, 1200)
P5 25 0
P6 ['age', 'plan', 'tenure', 'income']
P7 (3, 0.41)
P8 True`;

// ---------------------------------------------------------------- code panel
// One program: the snippets above, in the order they ran.
const parts: [key: string, head: string, src: string][] = [
  ['fig', '# 1. a figure holds axes; each axes is one plot', PY_FIG],
  ['line', '# 2. a line: training loss over 20 epochs', PY_LINE],
  ['labels', '# 3. labels, title, ticks, legend, grid', PY_LABELS],
  ['val', '# 4. train vs validation: spot overfitting', PY_VAL],
  ['log', '# 5. log scale: a learning-rate sweep', PY_LOG],
  ['spread', '# 6. mean +/- std over seeds, and a second y axis', PY_SPREAD],
  ['scatter', '# 7. scatter: two features, coloured by class', PY_SCATTER],
  ['bar', '# 8. bar: how many examples per label', PY_BAR],
  ['hist', '# 9. histogram: how long are the texts?', PY_HIST],
  ['grid', '# 10. a 2 x 2 grid of plots', PY_GRID],
  ['cm', '# 11. imshow: a confusion matrix with numbers', PY_CM],
  ['save', '# 12. save to a file', PY_SAVE],
  ['annotate', '# 13. reference lines, arrows, limits and a style', PY_ANNOT],
  ['morecharts', '# 14. barh, errorbar, boxplot', PY_MORE],
  ['rocpr', '# 15. ROC and precision-recall curves', PY_ROCPR],
  ['practice', '# 16. practice: solutions', PY_PRACTICE],
];
const code = parts.map(([, h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of one part (its header and its code). */
const linesOf = (key: string): number[] => {
  let at = 1;
  for (const [k, , s] of parts) {
    const n = s.split('\n').length + 1;
    if (k === key) return Array.from({ length: n }, (_, i) => at + i);
    at += n + 1;
  }
  throw new Error(`No part ${key}`);
};

// ---------------------------------------------------------------- views
/** A real chart image made by the snippet, on a white card so it reads in both themes. */
const chart = (file: string, alt: string, w: number, caption?: string) => `<figure class="plane" style="margin:0;max-width:100%">
  <img src="/lessons/matplotlib/${file}" alt="${alt}" width="${w}" style="display:block;max-width:100%;height:auto;background:#fff;border:1px solid var(--line-2);border-radius:10px;padding:4px">
  ${caption ? `<p class="cap">${caption}</p>` : ''}</figure>`;

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const MP_QA = [
  card('1. Figure versus Axes?', 'The Figure is the whole canvas; an Axes is one plot inside it, with its own x and y axes, lines and labels. plt.subplots(2, 2) gives one Figure and a (2, 2) array of Axes (steps 1 and 10).'),
  card('2. plt.plot versus ax.plot: which style, and why?', 'plt.plot draws on “the current axes” that pyplot keeps track of: quick in a notebook. fig, ax = plt.subplots() then ax.plot is the object-oriented style: you say exactly which plot you mean, so it is the one to use for grids, functions and production code (step 1).'),
  card('3. How do you spot overfitting on a chart?', 'Plot training and validation loss on one axes. Both fall, then validation turns up while training keeps falling; the turning point is the epoch to keep. Here that was epoch 11, with validation loss 0.478 against 1.302 at epoch 20 (step 4).'),
  card('4. When do you use a log scale?', 'When values cover several powers of ten, like learning rates from 1e-05 to 1, or when small late changes matter, like a loss going from 0.2 to 0.15. set_xscale("log") or set_yscale("log") (step 5).'),
  card('5. Which chart for which question?', 'Line: change over time (loss per epoch). Scatter: two numbers per example, and whether classes separate. Bar: counts per category (label balance). Histogram: the shape of one number (text length). Heatmap with imshow: a grid of numbers, like a confusion matrix (steps 2 and 7 to 11).'),
  card('6. How do you show that a result is not just luck?', 'Run several seeds and plot the mean with a shaded band of ± one standard deviation using fill_between. The final loss here was 0.125 ± 0.024; a rival that beats it by less than the band may be noise (step 6).'),
  card('7. Bar chart versus histogram?', 'A bar chart counts separate categories, so bars can go in any order with gaps (negative, neutral, positive). A histogram cuts one continuous number into bins of equal width, 4.2 words here, so the bars touch and their order is fixed (steps 8 and 9).'),
  card('8. How do you read a confusion matrix?', 'Rows are the true class, columns the prediction. The diagonal is correct, and everything off it is a mistake of one particular kind: 7 true “neg” were called “pos”. Accuracy is the diagonal over the total, 0.883 here (step 11).'),
  card('9. Your script makes thousands of charts and runs out of memory. Why?', 'pyplot keeps every figure open until you close it: 25 figures made in a loop were all still open. Call plt.close(fig) after saving each one, or plt.close("all"); on a server also use the Agg backend, which draws without a window (step 12, practice 5).'),
  card('10. How do you save a chart for a report or a paper?', 'fig.savefig with a dpi for pixel size (a 4 × 3 inch figure at 300 dpi is 1200 × 900 px), bbox_inches="tight" to trim white space, and .svg or .pdf for a vector file that stays sharp at any size (step 12, practice 4).'),
  card('11. How do you make a chart say its point?', 'Add a reference line (axhline for a target, axvline for an event), annotate the key number with an arrow, set limits to the interesting range and use constrained layout so nothing overlaps. The loss chart marked best epoch 14 at loss 0.40 (step 13).'),
  card('12. Which chart for which job?', 'Sorted horizontal bars for rankings with long labels, error bars for scores with uncertainty, box or violin plots for distributions by group, lines for anything over time, and rarely a pie (step 14).'),
  card('13. How do you plot ROC and precision-recall curves?', 'RocCurveDisplay.from_predictions and PrecisionRecallDisplay.from_predictions, passing the same ax for each model so they share one chart. Logistic regression reached AUC 0.995 against 0.938 for a small tree; use PR curves when positives are rare (step 15).'),
];

const MP_PRACTICE_CARDS = [
  card('1. A box plot', 'Draw a box plot of two groups, tweet lengths and review lengths, where the reviews include two extra-long ones. Read back each group’s median and how many outliers matplotlib drew.'),
  card('2. Shared x axis', 'Make 3 plots stacked in one column that share their x axis. Plot a line on the top one only, then check that the bottom one has the same x limits.'),
  card('3. Grouped bars', 'Draw precision and recall side by side for 3 classes, using x − width / 2 and x + width / 2 with width 0.35. Print the centre of every bar.'),
  card('4. Print size', 'Save a 4 × 3 inch figure at 300 dpi without trimming, read it back with plt.imread and print its height and width in pixels.'),
  card('5. Open figures', 'Make 25 figures in a loop without closing them and count the open ones with plt.get_fignums(). Then close them all and count again.'),
  card('6. Sorted horizontal bars', 'Plot the importances {age: 0.05, income: 0.31, tenure: 0.17, plan: 0.09} as horizontal bars with the largest on top, and read back the label order.'),
  card('7. Point at the best epoch', 'Plot the losses [0.9, 0.6, 0.45, 0.41, 0.43, 0.5] and annotate the lowest one with an arrow. Read back the point the arrow targets.'),
  card('8. One y scale', 'Make two side-by-side charts that must be compared, with lines [0.2, 0.9] and [0.4, 0.6], and check both share the same y limits.'),
  card('9. Say it out loud', 'Explain to a junior developer how a train and validation loss chart tells you when to stop training, and what you would do if the validation curve rose from the very first epoch.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '03-matplotlib',
  code,
  lang: 'python',
  factsTitle: 'The chart',
  factsFoot: 'Look at your data and your training curves before you trust any number.',
  steps: [
  {
    label: 'Figure & Axes',
    title: 'A figure holds axes: the parts of a chart',
    kind: 'Concept',
    body: [
      '<strong>Matplotlib</strong> is the standard Python library for drawing charts. Almost every other chart tool in Python (pandas <code>.plot()</code>, seaborn) draws with it underneath.',
      'A chart has two main objects. The <strong>Figure</strong> is the whole canvas, like a sheet of paper. An <strong>Axes</strong> is one plot on that sheet: a box with its own x axis and y axis. One figure can hold one axes or many.',
      '<code>fig, ax = plt.subplots()</code> makes both in one line. From then on you draw by calling methods on <code>ax</code>: <code>ax.plot</code>, <code>ax.set_title</code>, <code>ax.legend</code>. The picture names each part you will meet in this lesson.',
    ],
    example: { title: 'Read the printed objects', steps: [
      '<code>figsize=(6, 3.5)</code> is in inches. At the default 100 dots per inch that is 6 × 100 = <strong>600</strong> by 3.5 × 100 = <strong>350</strong> pixels: <code>Figure(600x350)</code>.',
      '<code>Axes(0.125,0.11;0.775x0.77)</code> gives the plot box as fractions of the figure: left edge at 12.5%, bottom at 11%, 77.5% wide, 77% tall.',
      'So the plot box is 0.775 × 600 ≈ 465 pixels wide; the rest is margin for tick labels and axis labels.',
    ] },
    note: { title: 'In AI', text: 'Every training notebook draws charts this way: a loss curve, a few sample images, a confusion matrix. Knowing figure vs axes is what lets you put them side by side.' },
    plain: [
      { term: 'Figure (fig)', means: 'The whole image: the canvas that everything is drawn on.', everyday: 'A sheet of paper before you draw anything.', ai: 'One figure per report chart or per notebook cell output.' },
      { term: 'Axes (ax)', means: 'One plot inside the figure, with its own x axis, y axis, title and lines.', everyday: 'One graph box drawn on the sheet; a sheet can hold four boxes.', ai: 'One axes for loss, one for accuracy, side by side.' },
      { term: 'fig, ax = …', means: 'plt.subplots() returns two things; this line gives each one a name (tuple unpacking).', everyday: 'Taking a pair of shoes out of a box: left one, right one.', ai: 'The standard first line of almost every plotting cell.' },
      { term: 'figsize=(w, h)', means: 'Figure width and height in inches; pixels = inches × dpi (dots per inch, 100 by default).', everyday: 'Choosing A4 or a postcard before you draw.', ai: 'Wide figures for long training runs, square ones for matrices.' },
    ],
    lines: linesOf('fig'),
    facts: [
      { label: 'Figure', value: '600 × 350 px', hint: '6 × 3.5 in at dpi 100' },
      { label: 'Axes box', value: '0.775 × 0.77', hint: 'fractions of the figure', hot: true },
      { label: 'Draw with', value: 'ax.…' },
    ],
    view: () => row(
      col(
        codeBox(PY_FIG, 'python', 'anatomy.py'),
        output(OUT_FIG, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') }),
      ),
      chart('anatomy.png', 'A loss chart with its parts labelled: Figure, Axes, title, legend, line, ticks, axis labels', 500,
        'A real matplotlib chart; the coloured names were added on top for this page.'),
    ),
  },
  {
    label: 'plot()',
    title: 'plot(): a training loss curve',
    kind: 'Step',
    body: [
      'The most common chart in AI is the <strong>loss curve</strong>. <strong>Loss</strong> is one number that says how wrong the model is (lower is better), and an <strong>epoch</strong> is one full pass over the training data. Here NumPy makes 20 epochs of realistic loss values: falling fast at first, then flattening, with a little random noise.',
      '<code>ax.plot(x, y)</code> takes two lists of the same length and joins the points (x[0], y[0]), (x[1], y[1]), … with straight lines. It returns a list with one <strong>Line2D</strong> object: the line you see.',
      'With no extra settings you get matplotlib’s defaults: a blue line, numbers on both axes, no labels. Next step fixes that.',
    ],
    example: { title: 'The first points', steps: [
      'Epoch 1: 2.3 × e<sup>−0.25</sup> + 0.1 ≈ 2.3 × 0.78 + 0.1 = 1.89 (plus noise) → point (1, 1.89).',
      'Epoch 2: 2.3 × e<sup>−0.5</sup> + 0.1 ≈ 1.49 → point (2, 1.49).',
      'plot joins (1, 1.89) → (2, 1.49) → (3, 1.2) → … → (20, 0.14) with straight segments.',
    ] },
    note: { title: 'In AI', text: 'A falling loss curve is the first sign training works. A flat line from epoch 1 usually means a bug: wrong learning rate, wrong labels, or data that never reaches the model.' },
    plain: [
      { term: 'loss', means: 'One number that measures how wrong the model’s answers are; training tries to make it small.', everyday: 'A golf score: lower is better.', ai: 'Printed after every epoch; the curve shows if learning works.' },
      { term: 'epoch', means: 'One full pass of the model over all the training examples.', everyday: 'Reading a whole textbook once; 20 epochs = reading it 20 times.', ai: 'The x axis of most training charts.' },
      { term: 'np.arange(1, 21)', means: 'The whole numbers from 1 up to, but not including, 21: 1, 2, …, 20.', everyday: 'Numbering 20 seats in a row.', ai: 'The epoch numbers for the x axis.' },
      { term: 'ax.plot(x, y)', means: 'Draws a line through the points (x[i], y[i]), in order.', everyday: 'Join-the-dots in a puzzle book.', ai: 'Loss, accuracy or learning rate over time.' },
    ],
    lines: linesOf('line'),
    facts: [
      { label: 'Points', value: '20', hint: 'one per epoch' },
      { label: 'Loss at epoch 1', value: '1.89' },
      { label: 'Loss at epoch 5', value: '0.75', hot: true },
      { label: 'Returned', value: '1 Line2D' },
    ],
    view: () => row(
      col(
        codeBox(PY_LINE, 'python', 'loss.py'),
        output(OUT_LINE, { title: 'Output' }),
      ),
      chart('line.png', 'A plain blue line falling from about 1.9 to 0.14 over 20 epochs, no labels', 430,
        'Defaults only: no title, no axis names. Which axis is the loss? You cannot tell yet.'),
    ),
  },
  {
    label: 'Labels',
    title: 'Labels, title, ticks and legend',
    kind: 'Step',
    body: [
      'A chart without labels is a puzzle. <code>ax.set_xlabel</code> and <code>ax.set_ylabel</code> name the axes, <code>ax.set_title</code> puts a heading on top.',
      '<code>label="train"</code> gives the line a name, and <code>ax.legend()</code> draws a small box that matches each colour to its name. <code>marker="o"</code> puts a dot on every real data point, so you see where the measured values are.',
      '<strong>Ticks</strong> are the small marks and numbers on each axis. Matplotlib picks them for you (it chose 2.5, 7.5, … in the last step, which makes no sense for epochs), so <code>ax.set_xticks</code> sets whole epochs. <code>ax.grid(alpha=0.3)</code> adds faint guide lines.',
    ],
    example: { title: 'Where the x range comes from', steps: [
      'The data runs from epoch 1 to epoch 20: a span of 19.',
      'Matplotlib adds a 5% margin on each side: 0.05 × 19 = 0.95.',
      'So the x axis runs from 1 − 0.95 = <strong>0.05</strong> to 20 + 0.95 = <strong>20.95</strong>, exactly what <code>get_xlim()</code> printed.',
    ] },
    note: { title: 'Habit', text: 'Always name both axes and give units: “loss”, “epoch”, “seconds”. A chart you share without labels gets misread.' },
    plain: [
      { term: 'label / legend', means: 'label= names one line; ax.legend() draws the box that lists every name with its colour.', everyday: 'The key on a map: blue line = river.', ai: 'Tells “train” and “validation” apart on the same chart.' },
      { term: 'tick', means: 'A small mark on an axis with its number, like 1, 5, 10.', everyday: 'The centimetre marks on a ruler.', ai: 'Set ticks to whole epochs or round step counts.' },
      { term: 'marker="o"', means: 'Draws a dot at every data point on top of the line.', everyday: 'Pins on a map along a route.', ai: 'Shows where loss was really measured, e.g. once per epoch.' },
      { term: 'alpha', means: 'How see-through something is: 1 = solid, 0 = invisible.', everyday: 'Tracing paper: you see what is under it.', ai: 'Faint grids and overlapping points stay readable.' },
    ],
    lines: linesOf('labels'),
    facts: [
      { label: 'Title', value: 'Training loss' },
      { label: 'x axis', value: 'epoch' },
      { label: 'y axis', value: 'loss' },
      { label: 'x range', value: '0.05 … 20.95', hint: '5% margin', hot: true },
    ],
    view: () => row(
      col(
        codeBox(PY_LABELS, 'python', 'loss.py'),
        output(OUT_LABELS, { title: 'Output' }),
      ),
      chart('labels.png', 'The same loss curve with dots, title Training loss, axis names epoch and loss, a legend and a faint grid', 430),
    ),
  },
  {
    label: 'Overfitting',
    title: 'Train vs validation: spot overfitting',
    kind: 'Why it matters',
    body: [
      'The <strong>training loss</strong> is measured on the data the model learns from. The <strong>validation loss</strong> is measured on data it never trains on: a fair test. Call <code>ax.plot</code> twice on the same axes and both lines share one chart.',
      'Here both fall until epoch 11. After that the training loss keeps falling but the validation loss <strong>rises</strong>: the model is memorising the training examples instead of learning rules that work on new ones. That is <strong>overfitting</strong>.',
      '<code>val.argmin()</code> finds the position of the smallest validation loss, and <code>ax.axvline</code> draws a dashed vertical line there. That epoch is the one to keep.',
    ],
    example: { title: 'Read the chart', steps: [
      '<code>val.argmin()</code> = 10 (positions count from 0), so <code>best = epochs[10]</code> = <strong>11</strong>.',
      'Validation loss at epoch 11: <strong>0.478</strong>. At epoch 20: <strong>1.302</strong>, almost 3 times worse.',
      'Training loss at epoch 20 is still tiny (≈ 0.14): looking only at it, you would think epoch 20 is best.',
    ] },
    note: { title: 'In AI', text: 'This chart is how you choose when to stop training (early stopping) and which saved checkpoint to ship. Libraries like Keras and Hugging Face log exactly these two curves.' },
    plain: [
      { term: 'validation loss', means: 'The loss on held-out data the model never trains on.', everyday: 'A mock exam with questions you have not seen.', ai: 'The honest score used to pick the best epoch.' },
      { term: 'overfitting', means: 'The model fits the training data too closely and gets worse on new data.', everyday: 'Memorising last year’s answers instead of learning the subject.', ai: 'Seen as the validation curve turning up while training keeps falling.' },
      { term: 'argmin', means: 'The position of the smallest value in an array, counted from 0.', everyday: 'Which runner had the lowest time: lane 10.', ai: 'Finds the best epoch or the closest vector.' },
      { term: 'axvline(x, ls="--")', means: 'Draws a vertical line across the axes at x; ls="--" makes it dashed.', everyday: 'A ruler laid upright on a graph at one date.', ai: 'Marks the best epoch, a learning-rate change or a deploy date.' },
    ],
    lines: linesOf('val'),
    facts: [
      { label: 'Best epoch', value: '11', hot: true },
      { label: 'Val loss there', value: '0.478' },
      { label: 'Val loss at 20', value: '1.302', hint: 'overfit' },
    ],
    view: () => row(
      codeBox(PY_VAL, 'python', 'loss.py'),
      col(
        chart('val.png', 'Train loss keeps falling; validation loss falls until epoch 11 then rises to 1.3; a dashed line marks epoch 11', 400),
        output(OUT_VAL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') }),
        callout('Gap opening after epoch 11 = <strong>overfitting</strong>. Keep epoch 11.', 'drop'),
      ),
    ),
  },
  {
    label: 'Log scale',
    title: 'Log scale: when the numbers span many sizes',
    kind: 'Step',
    body: [
      'Some numbers are only readable on a <strong>log scale</strong>, where every tick is 10 times the one before. Learning rates are the classic case: 0.00001 and 1 are 100,000 times apart, and on a normal axis everything below 0.1 would be squashed against the left edge.',
      'The left chart is a <strong>learning-rate sweep</strong>: train briefly at 30 rates spread evenly on a log scale with <code>np.logspace(-5, 0, 30)</code> and plot the loss with <code>ax.set_xscale("log")</code>. The loss falls slowly, is lowest at about <strong>4.2e-02</strong>, then shoots up as the steps become too big and training blows up.',
      'The right chart puts the training loss on a <strong>log y axis</strong> with <code>set_yscale("log")</code>. Late in training the loss changes by tiny amounts that look flat on a normal axis; on a log axis you can still see whether it is improving.',
    ],
    example: { title: 'Read the chart', steps: [
      'Ticks 10⁻⁵, 10⁻⁴, … 10⁰: each step is ×10, and the 30 dots are evenly spaced.',
      'Lowest loss at lr ≈ <strong>0.042</strong>; at 1.0 the loss is above 7.',
      'A common rule picks a rate a bit below the lowest point, around 0.01 here, where the loss is still falling steadily.',
    ] },
    note: { title: 'In AI', text: 'Learning-rate finders in fastai and PyTorch Lightning draw exactly the left chart. Loss curves of large models are almost always drawn on a log axis, because the interesting changes late in training are small.' },
    plain: [
      { term: 'log scale', means: 'An axis where each equal step multiplies the value by the same amount, usually 10.', everyday: 'Earthquake magnitudes: each whole step is 10 times stronger shaking.', ai: 'Learning rates, losses and dataset sizes are drawn on log axes.' },
      { term: 'np.logspace(a, b, n)', means: 'n numbers from 10ᵃ to 10ᵇ, evenly spaced on a log scale.', everyday: 'Trying 1p, 10p, £1, £10 instead of 1p, 2p, 3p…', ai: 'The usual way to choose learning rates or weight decays to try.' },
      { term: 'learning-rate sweep', means: 'A short training run at many learning rates to see which ones work.', everyday: 'Testing oven temperatures on a few small cakes before the big one.', ai: 'Picks a starting learning rate in minutes instead of guessing.' },
    ],
    lines: linesOf('log'),
    facts: [
      { label: 'Rates tried', value: '30', hint: '1e-05 to 1' },
      { label: 'Lowest loss at', value: '4.2e-02', hot: true },
      { label: 'Scales', value: 'log, log' },
    ],
    view: () => row(
      codeBox(PY_LOG, 'python', 'lr_sweep.py'),
      col(
        chart('log-scale.png', 'Left: loss against learning rate on a log axis, falling to a minimum near 0.04 then rising steeply. Right: training loss on a log y axis', 520),
        output(OUT_LOG, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Spread & twin axes',
    title: 'Show the spread, and two measures on one chart',
    kind: 'Step',
    body: [
      'One training run is one roll of the dice: a different seed gives a slightly different curve. Run <strong>5 seeds</strong>, plot their <strong>mean</strong>, and shade <strong>mean ± one standard deviation</strong> with <code>ax.fill_between(x, low, high, alpha=0.2)</code>. A thin band means the result is stable; a wide one means a single run tells you little.',
      'Loss and accuracy have different units (about 2 down to 0.1, and 0.5 up to 0.95). <code>ax.twinx()</code> makes a <strong>second y axis</strong> on the right that shares the same x axis. Colour each axis label like its line, and join both legends into one, because each axes keeps its own.',
      '<code>fig.axes</code> now holds 2 axes: the original and its twin.',
    ],
    example: { title: 'Read the chart', steps: [
      '<code>runs.shape</code> is (5, 20): 5 seeds × 20 epochs. <code>runs.mean(axis=0)</code> averages down the seeds.',
      'Final loss: <strong>0.125 ± 0.024</strong>.',
      'The orange accuracy curve uses the right-hand axis, from 0.5 to 0.95.',
    ] },
    note: { title: 'In AI', text: 'Papers report “mean ± std over 5 seeds” for a reason: a gain smaller than the band may be luck. Experiment trackers like Weights &amp; Biases draw the same shaded band.' },
    plain: [
      { term: 'fill_between', means: 'Shades the area between two curves, here mean − std and mean + std.', everyday: 'A weather forecast band: between 12 and 16 degrees.', ai: 'Shows how much results vary across seeds or folds.' },
      { term: 'standard deviation (std)', means: 'The typical distance of values from their mean.', everyday: 'How much your commute time usually varies from day to day.', ai: 'Small std across seeds means the result is trustworthy.' },
      { term: 'twinx()', means: 'A second y axis on the right that shares the x axis.', everyday: 'A thermometer marked in °C on one side and °F on the other.', ai: 'Loss and accuracy, or loss and learning rate, on one chart.' },
    ],
    lines: linesOf('spread'),
    facts: [
      { label: 'runs.shape', value: '(5, 20)' },
      { label: 'Final loss', value: '0.125 ± 0.024', hot: true },
      { label: 'Axes', value: '2', hint: 'twinx' },
    ],
    view: () => row(
      codeBox(PY_SPREAD, 'python', 'seeds.py'),
      col(
        chart('spread.png', 'Mean loss over 5 seeds with a pale shaded band, falling from 1.9 to 0.13; an orange accuracy curve on a right-hand axis rising from 0.5 to 0.95', 400),
        output(OUT_SPREAD, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Scatter',
    title: 'scatter(): two features, coloured by class',
    kind: 'Step',
    body: [
      'A <strong>feature</strong> is one number that describes an example. Here each email has two: how many words it has and how many links. <code>X</code> is a table of 100 rows (emails) and 2 columns (features); <code>y</code> holds the class of each row: 0 = ham (normal mail), 1 = spam.',
      '<code>ax.scatter(x, y)</code> draws one dot per row, with no line between them. Drawing each class with its own <code>scatter</code> call gives each class its own colour and legend entry. <code>X[y == k]</code> keeps only the rows of class k.',
      'The picture answers a key question before any model: <strong>can these features separate the classes?</strong> Spam sits up and to the right, but the two clouds overlap around 50–70 words, so no rule will be perfect.',
    ],
    example: { title: 'Two rows of X', steps: [
      'Row 0: <code>[21.1, 2.2]</code> → an email with 21 words and about 2 links, class 0 (ham): a blue dot at (21.1, 2.2).',
      'Row 1: <code>[60.2, 1.6]</code> → blue dot at (60.2, 1.6), close to where spam starts.',
      '<code>y == 1</code> is True for rows 50 to 99, so <code>X[y == 1]</code> is the 50 spam rows → orange dots.',
    ] },
    note: { title: 'In AI', text: 'Real data has hundreds of features. You scatter 2 at a time, or squash all of them to 2 with PCA or t-SNE first, to see whether the classes form groups at all.' },
    plain: [
      { term: 'feature', means: 'One number that describes an example, such as its word count.', everyday: 'Height and weight on a medical form.', ai: 'The columns of X that a model learns from.' },
      { term: 'X and y', means: 'X: the table of features, one row per example. y: the right answer (class) for each row.', everyday: 'X = the exam questions, y = the answer key.', ai: 'Every scikit-learn model is trained with fit(X, y).' },
      { term: 'X[y == k]', means: 'A boolean mask: y == k is True/False per row, and X keeps only the True rows.', everyday: 'Picking out only the red marbles from a bag.', ai: 'Splits data by class to plot or count it.' },
      { term: 'scatter', means: 'Draws one dot per point, with no line joining them.', everyday: 'Pins on a wall map, one per shop.', ai: 'Shows how classes spread over two features.' },
    ],
    lines: linesOf('scatter'),
    facts: [
      { label: 'X shape', value: '(100, 2)', hint: 'rows, features' },
      { label: 'y shape', value: '(100,)' },
      { label: 'Classes', value: 'ham 50 · spam 50' },
      { label: 'Overlap', value: '~50–70 words', hot: true },
    ],
    view: () => row(
      codeBox(PY_SCATTER, 'python', 'features.py'),
      col(
        chart('scatter.png', 'Blue ham dots bottom left, orange spam dots upper right, overlapping in the middle', 400),
        output(OUT_SCATTER, { title: 'Output' }),
      ),
    ),
  },
  {
    label: 'Bar',
    title: 'bar(): how many examples per label',
    kind: 'Step',
    body: [
      'Before training a classifier, count how many examples each class has. <code>np.unique(labels, return_counts=True)</code> returns the distinct labels (sorted A–Z) and how often each appears.',
      '<code>ax.bar(names, counts)</code> draws one bar per name, as tall as its count. <code>ax.bar_label(bars)</code> writes the exact number on top of each bar, so nobody has to guess from the axis.',
      'The result shows an <strong>imbalanced</strong> dataset: 618 positive, 310 negative, only 72 neutral. A model could ignore “neutral” completely and still be right 92.8% of the time.',
    ],
    example: { title: 'Read the bars', steps: [
      'Total: 310 + 72 + 618 = 1000 reviews.',
      'Shares: positive 618 / 1000 = 61.8%, negative 31.0%, neutral 7.2%.',
      'Always answering “positive” already scores 61.8% accuracy, so a model must beat that to be useful.',
    ] },
    note: { title: 'In AI', text: 'Class imbalance is one of the most common reasons a model looks good on accuracy but fails on the rare class. Fixes: collect more, re-weight the loss, or report per-class scores.' },
    plain: [
      { term: 'np.unique(…, return_counts=True)', means: 'Returns each distinct value once (sorted), plus how many times each occurs.', everyday: 'Tallying votes: each name once, with its number of votes.', ai: 'The first check of any labelled dataset.' },
      { term: 'bar chart', means: 'One bar per category; bar height = its value.', everyday: 'Stacks of coins: the tallest stack is the biggest pile.', ai: 'Label counts, per-class accuracy, model comparisons.' },
      { term: 'class imbalance', means: 'Some classes have far more examples than others.', everyday: 'A class of 30 with only 2 left-handed pupils.', ai: 'Rare classes (fraud, neutral) get ignored unless you correct for it.' },
    ],
    lines: linesOf('bar'),
    facts: [
      { label: 'positive', value: '618', hint: '61.8%' },
      { label: 'negative', value: '310', hint: '31.0%' },
      { label: 'neutral', value: '72', hint: '7.2%', hot: true },
    ],
    view: () => row(
      col(
        codeBox(PY_BAR, 'python', 'labels.py'),
        output(OUT_BAR, { title: 'Output' }),
      ),
      col(
        chart('bar.png', 'Bars: negative 310, neutral 72, positive 618', 400),
        callout('neutral is only <strong>7.2%</strong> of the data: an imbalanced dataset.', 'drop'),
      ),
    ),
  },
  {
    label: 'Histogram',
    title: 'hist(): how long are the texts?',
    kind: 'Step',
    body: [
      'A <strong>histogram</strong> shows how a set of numbers is spread out. It cuts the range into equal <strong>bins</strong> and draws one bar per bin, as tall as the number of values that fall inside it.',
      'Here are the lengths of 1000 reviews, in words. <code>bins=40</code> cuts 5 … 171 into 40 bins of 4.2 words each. Most reviews are short (the peak is around 15–35 words) with a long tail of a few very long ones: the mean (39.2) is pulled above the median (32) by that tail.',
      'The 95th <strong>percentile</strong> is the value 95% of reviews stay under: about 91 words. A dashed line marks it.',
    ],
    example: { title: 'Use it to pick a max length', steps: [
      'Range: 171 − 5 = 166 words; 166 / 40 bins = 4.15, printed rounded as <strong>4.2</strong> words per bin.',
      'About 95% of reviews have 91 words or fewer (the exact percentile is 91.05, rounded); the longest has 171.',
      'Cutting every text at ~91 words keeps 95% of reviews whole and makes batches almost half as long as padding to 171.',
    ] },
    note: { title: 'In AI', text: 'Before training a text model you pick a max sequence length (in tokens). A histogram of lengths, with the 95th or 99th percentile marked, is how that number is chosen.' },
    plain: [
      { term: 'histogram', means: 'A bar chart of how many values fall into each equal-width range (bin).', everyday: 'Sorting a class by height into 10 cm groups and counting each group.', ai: 'Text lengths, pixel values, model scores, errors.' },
      { term: 'bins', means: 'The equal ranges the values are sorted into; bins=40 means 40 ranges.', everyday: 'Egg sizes: small, medium, large boxes.', ai: 'Too few bins hide detail; too many make noise.' },
      { term: 'percentile', means: 'The 95th percentile is the value that 95% of the data is below.', everyday: '95% of the queue waited less than 9 minutes.', ai: 'Picks a max length or a latency target (p95).' },
      { term: 'mean vs median', means: 'Mean: the average. Median: the middle value when sorted. A long tail pulls the mean up.', everyday: 'One millionaire in a café raises the mean income, not the median.', ai: 'Report medians for skewed data like lengths or latency.' },
    ],
    lines: linesOf('hist'),
    facts: [
      { label: 'Reviews', value: '1000' },
      { label: 'Median', value: '32 words' },
      { label: 'Mean', value: '39.2 words', hint: 'pulled by the tail' },
      { label: '95th percentile', value: '91 words', hot: true },
    ],
    view: () => row(
      codeBox(PY_HIST, 'python', 'lengths.py'),
      col(
        chart('hist.png', 'Histogram of review lengths, peak near 15 to 35 words, long right tail to 171, dashed red line at 91', 390),
        output(OUT_HIST, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Subplots',
    title: 'subplots(2, 2): a grid of charts',
    kind: 'Step',
    body: [
      '<code>plt.subplots(2, 2)</code> makes one figure with <strong>2 rows × 2 columns</strong> of axes. This time it returns <code>axes</code>, a NumPy array of shape <code>(2, 2)</code>, and you pick each plot by row and column: <code>axes[0, 1]</code> is the top-right one.',
      'Every axes works exactly like the single <code>ax</code> from before: <code>plot</code>, <code>scatter</code>, <code>bar</code>, <code>hist</code>, <code>set_title</code>. Here the four charts of this lesson sit on one page. In the scatter, <code>c=y</code> colours each dot by its class number in one call.',
      '<code>fig.tight_layout()</code> moves the plots apart so titles and tick labels do not overlap.',
    ],
    example: { title: 'Which axes is which', steps: [
      '<code>axes[0, 0]</code>: row 0, column 0 → top-left → loss curves.',
      '<code>axes[0, 1]</code>: top-right → features. <code>axes[1, 0]</code>: bottom-left → labels.',
      '<code>axes[1, 1]</code>: bottom-right → text length. 2 × 2 = 4 axes in total.',
    ] },
    note: { title: 'In AI', text: 'A grid is how you show a quick “data report” for a new dataset, or a few sample images with their predicted labels, in one notebook cell.' },
    plain: [
      { term: 'plt.subplots(rows, cols)', means: 'Makes one figure with a grid of axes and returns (fig, axes).', everyday: 'A page of a photo album with 4 slots.', ai: 'Loss and accuracy side by side, or a grid of sample images.' },
      { term: 'axes[r, c]', means: 'The axes in row r, column c, both counted from 0.', everyday: 'Seat “row 0, seat 1” in a cinema.', ai: 'Loop over the grid to draw one image per slot.' },
      { term: 'c=y', means: 'Colour every dot by its value in y, using a colour map.', everyday: 'Painting each pin by the team it belongs to.', ai: 'Colours points by class or by predicted score.' },
      { term: 'tight_layout', means: 'Adjusts spacing so labels and titles of neighbouring plots do not overlap.', everyday: 'Nudging photos apart so the captions fit.', ai: 'One call that keeps multi-plot reports readable.' },
    ],
    lines: linesOf('grid'),
    facts: [
      { label: 'axes.shape', value: '(2, 2)', hot: true },
      { label: 'Plots', value: '4' },
      { label: 'Top-right', value: 'axes[0, 1]' },
    ],
    view: () => row(
      col(
        codeBox(PY_GRID, 'python', 'report.py'),
        output(OUT_GRID, { title: 'Output' }),
      ),
      chart('grid.png', 'Four plots in a 2 by 2 grid: loss, features scatter, label bars, text length histogram', 500),
    ),
  },
  {
    label: 'imshow',
    title: 'imshow(): a confusion matrix with numbers',
    kind: 'Step',
    body: [
      'A <strong>confusion matrix</strong> is a table that counts, for each true class (row), what the model predicted (column). The diagonal holds the right answers; every other cell is a specific kind of mistake.',
      '<code>ax.imshow(cm)</code> draws any 2D array as a grid of coloured squares: cell [i, j] becomes the square in row i, column j. <code>cmap="Blues"</code> maps small numbers to pale blue and big ones to dark blue, and <code>fig.colorbar</code> shows that scale. <code>ax.text</code> writes each count in its square, white on dark squares so it stays readable.',
      'Here the 300 labels were made with 20% of predictions redrawn at random, then counted with <code>np.add.at</code> (one +1 per (true, predicted) pair).',
    ],
    example: { title: 'Read the matrix', steps: [
      'Row “neg”: 87 predicted neg (right), 4 as neu, 7 as pos → 98 true negatives.',
      'Diagonal: 87 + 87 + 91 = 265 right out of 300 → 265 / 300 = <strong>0.883</strong> accuracy.',
      'Why not 0.8? A redrawn label is the same class by luck 1 time in 3, so only about 20% × 2/3 ≈ 13% end up wrong.',
    ] },
    note: { title: 'In AI', text: 'The same imshow call draws attention maps in transformers, images in a vision dataset and correlation matrices of features. scikit-learn’s ConfusionMatrixDisplay is a ready-made version of this code.' },
    plain: [
      { term: 'confusion matrix', means: 'A table: rows = true class, columns = predicted class, each cell = how many examples.', everyday: 'A teacher’s tally of which answers pupils mixed up with which.', ai: 'Shows which classes a classifier confuses, not just one accuracy number.' },
      { term: 'imshow', means: 'Draws a 2D array as a picture: one coloured square per value.', everyday: 'A seating chart coloured by test score.', ai: 'Heatmaps, attention weights, images.' },
      { term: 'cmap / colorbar', means: 'cmap: the colour scale for values. colorbar: the strip that shows which colour means which number.', everyday: 'A weather map key: dark blue = heavy rain.', ai: 'Lets readers turn colours back into numbers.' },
      { term: 'np.add.at(cm, (i, j), 1)', means: 'Adds 1 to cm[i, j] for every pair, even when the same pair repeats.', everyday: 'Making one tally mark per vote.', ai: 'Builds count tables from label arrays.' },
    ],
    lines: linesOf('cm'),
    facts: [
      { label: 'Examples', value: '300' },
      { label: 'Right (diagonal)', value: '265' },
      { label: 'Accuracy', value: '0.883', hot: true },
      { label: 'Biggest mix-up', value: 'pos → neu (8)' },
    ],
    view: () => row(
      codeBox(PY_CM, 'python', 'confusion.py'),
      col(
        chart('cm.png', 'A 3 by 3 confusion matrix in blues: diagonal 87, 87, 91, small numbers elsewhere', 330),
        output(OUT_CM, { title: 'Output' }),
      ),
    ),
  },
  {
    label: 'savefig',
    title: 'savefig(): write the chart to a file',
    kind: 'Result',
    body: [
      '<code>fig.savefig("loss.png")</code> writes the figure to disk; the file ending picks the format. <strong>PNG</strong> is a grid of pixels; <strong>SVG</strong> stores shapes, so it stays sharp at any zoom (good for slides and papers).',
      '<code>dpi</code> (dots per inch) sets how many pixels each inch becomes: the 6 × 3.5 inch figure is 600 × 350 at dpi 100 and 1200 × 700 at dpi 200. Use 150–200 for reports.',
      'The plain save <strong>cut off the “epoch” label</strong> at the bottom (look at the left image). <code>bbox_inches="tight"</code> trims the empty margin and keeps everything that is drawn, so the label fits. <code>plt.close(fig)</code> frees the memory, which matters when a script saves hundreds of charts.',
    ],
    example: { title: 'Pixels from inches', steps: [
      'dpi 100: 6 × 100 = 600 wide, 3.5 × 100 = 350 tall.',
      'dpi 200: 6 × 200 = 1200 wide, 3.5 × 200 = 700 tall: 4 times the pixels.',
      'tight: 525 × 333: the empty border is cut and the label is kept, so the size is no longer exactly 6 × 3.5 inches.',
    ] },
    note: { title: 'In AI', text: 'Training scripts on a server have no screen, so they savefig the loss curve after each run (matplotlib’s “Agg” backend draws without a window). Experiment trackers like TensorBoard and W&B store these images for you.' },
    plain: [
      { term: 'savefig', means: 'Writes the figure to a file; the ending (.png, .svg, .pdf) picks the format.', everyday: 'Pressing “Save as” on a drawing.', ai: 'Saves loss curves and reports from scripts with no screen.' },
      { term: 'dpi', means: 'Dots per inch: pixels = inches × dpi.', everyday: 'A photo printed small looks sharp; blown up, it gets blocky.', ai: 'Higher dpi for papers and slides, 100 for quick looks.' },
      { term: 'bbox_inches="tight"', means: 'Shrinks the saved area to what is drawn, so nothing is cut and no big empty border is left.', everyday: 'Cropping a scan to the edge of the page.', ai: 'Stops axis labels from being cut off in saved charts.' },
      { term: 'PNG vs SVG', means: 'PNG stores pixels; SVG stores lines and text as shapes (vector).', everyday: 'A photo of a map vs the map’s drawing instructions.', ai: 'PNG for dashboards, SVG or PDF for papers.' },
    ],
    lines: linesOf('save'),
    facts: [
      { label: 'dpi 100', value: '600 × 350' },
      { label: 'dpi 200', value: '1200 × 700' },
      { label: 'tight', value: '525 × 333', hint: 'label kept', hot: true },
      { label: 'SVG', value: '21 KB' },
    ],
    view: () => row(
      codeBox(PY_SAVE, 'python', 'save.py'),
      col(
        output(OUT_SAVE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
        row(
          chart('save-loss.png', 'loss.png: the x label epoch is cut off at the bottom', 230, '<code>loss.png</code>: “epoch” cut off'),
          chart('save-loss_tight.png', 'loss_tight.png: the whole chart including the epoch label', 202, '<code>loss_tight.png</code>: label kept'),
        ),
      ),
    ),
  },
  {
    label: 'Annotate & style',
    title: 'Point at what matters: lines, arrows, text, limits and a style',
    kind: 'Toolkit',
    body: [
      'A chart should say its point without a speaker. <code>ax.axhline</code> and <code>ax.axvline</code> draw reference lines across the whole plot (a 0.5 target, the best epoch); <code>ax.annotate</code> puts a label with an arrow at an exact point (“best epoch 14, loss 0.40”); <code>ax.text</code> writes a note anywhere.',
      '<code>ax.set(xlim=…, ylim=…, xlabel=…, title=…)</code> sets several properties in one call, and <code>set_xticks</code> chooses which ticks appear. <code>layout="constrained"</code> in <code>plt.subplots</code> keeps titles and labels from overlapping, like tight_layout but done for you.',
      '<code>plt.style.use("seaborn-v0_8-whitegrid")</code> changes colours, grid and fonts for every chart after it; <code>plt.style.use("default")</code> switches back. Keep one style across a report so charts look like a set.',
    ],
    example: { title: 'Make the point obvious', steps: [
      'Target or baseline: ax.axhline(value, linestyle="--").',
      'The moment something happened: ax.axvline(x).',
      'The one number to remember: ax.annotate with an arrow.',
      'Zoom to the interesting range: set ylim.',
    ] },
    note: { title: 'In AI', text: 'Mark the chosen epoch on training curves, the accuracy of the current model as a baseline line, and the deploy date on monitoring charts. Reviewers read the annotations first.' },
    plain: [
      { term: 'axhline / axvline', means: 'A horizontal or vertical line across the whole axes.', everyday: 'A ruler line marking the pass mark.', ai: 'Baselines and chosen epochs.' },
      { term: 'annotate', means: 'Text with an optional arrow pointing at a data point.', everyday: 'A sticky note with an arrow on a map.', ai: 'Best epoch, anomalies.' },
      { term: 'constrained layout', means: 'Automatic spacing so labels never overlap.', everyday: 'A layout tool that keeps captions apart.', ai: 'Clean multi-plot reports.' },
    ],
    lines: linesOf('annotate'),
    facts: [
      { label: 'Best epoch', value: '14', hot: true },
      { label: 'Lowest loss', value: '0.404' },
      { label: 'x range', value: '0 to 21' },
      { label: 'Lines drawn', value: '3' },
    ],
    view: () => row(
      col(codeBox(PY_ANNOT, 'python', 'annotate.py'), output(OUT_ANNOT, { title: 'Output', tone: () => 'keep' })),
      chart('annotate.png', 'Validation loss falling then rising, a dashed target line at 0.5, a dotted red line at epoch 14 and an arrow labelled best epoch 14, loss 0.40', 460),
    ),
  },
  {
    label: 'More charts',
    title: 'Horizontal bars, error bars and box plots',
    kind: 'Toolkit',
    body: [
      '<code>ax.barh</code> draws horizontal bars, the right choice when labels are long (feature names). Sort the values first so the largest is on top. <code>ax.errorbar</code> draws a mean with a whisker, such as cross-validated accuracy ± one standard deviation per model: the tree’s whisker shows it is both worse and less stable.',
      '<code>ax.boxplot</code> summarises a distribution per group: the box is the middle half, the line the median, the whiskers the usual range and the dots the outliers. Word counts per ticket type had medians 11.7, 19.7 and 8.2: billing tickets are longest and most varied.',
      'Pie charts are hard to read beyond 2 or 3 slices, because people compare angles badly; a sorted bar chart says the same thing more clearly. For many distributions side by side, <code>violinplot</code> shows the full shape.',
    ],
    example: { title: 'Pick the chart', steps: [
      'Ranking with long names: sorted barh.',
      'Scores with uncertainty: errorbar or fill_between.',
      'Compare distributions across groups: boxplot or violinplot.',
      'Share of a whole: a sorted bar, rarely a pie.',
    ] },
    note: { title: 'In AI', text: 'Feature importance is almost always a sorted horizontal bar chart, model comparisons need error bars from cross-validation, and box plots of text length or latency per class find data problems fast.' },
    plain: [
      { term: 'barh', means: 'A bar chart with bars going sideways.', everyday: 'A league table with long team names.', ai: 'Feature importances.' },
      { term: 'error bar', means: 'A whisker showing spread or uncertainty around a value.', everyday: '“About 20 minutes, give or take 5.”', ai: 'CV mean ± std.' },
      { term: 'box plot', means: 'Median, middle half, range and outliers in one shape.', everyday: 'A summary of class marks at a glance.', ai: 'Lengths, latencies per group.' },
    ],
    lines: linesOf('morecharts'),
    facts: [
      { label: 'Bars', value: '5, sorted' },
      { label: 'Tree accuracy', value: '0.926 ± 0.021' },
      { label: 'Median words, billing', value: '19.7', hot: true },
      { label: 'Pie charts', value: 'rarely' },
    ],
    view: () => col(
      chart('more-charts.png', 'Three charts: sorted horizontal bars of feature importance, accuracy dots with error bars for four models, and box plots of words per ticket for bug, billing and question', 760),
      row(codeBox(PY_MORE, 'python', 'more_charts.py'), output(OUT_MORE, { title: 'Output', tone: () => 'keep' })),
    ),
  },
  {
    label: 'ROC & PR',
    title: 'Evaluation plots in one line: ROC and precision-recall curves',
    kind: 'Toolkit',
    body: [
      'scikit-learn draws its own evaluation charts on a Matplotlib Axes. <code>RocCurveDisplay.from_predictions(y_true, scores, ax=ax)</code> plots the ROC curve with its AUC, and <code>PrecisionRecallDisplay</code> plots precision against recall with the average precision (AP). Pass the same ax to draw several models on one chart.',
      'On the breast-cancer test set, logistic regression scored AUC 0.995 and AP 0.997; a depth-3 tree scored 0.938 and 0.954. The ROC chart adds a dashed diagonal for chance, so you can see how far above guessing each model is.',
      'Use the precision-recall curve when the positive class is rare, because ROC can look good even when most positive predictions are wrong. ConfusionMatrixDisplay (step 11 shows the imshow version) works the same way.',
    ],
    example: { title: 'Reading the curves', steps: [
      'ROC: the closer to the top-left corner, the better.',
      'AUC 0.5 is chance, 1.0 is perfect ranking.',
      'PR: the closer to the top-right corner, the better.',
      'Choose a threshold where the curve meets your precision or recall target.',
    ] },
    note: { title: 'In practice', text: 'Put a model and its baseline on the same axes, add the chance line, and keep the legend with the AUC or AP values. One chart like this answers most “is the new model better?” questions.' },
    plain: [
      { term: 'ROC curve', means: 'True positive rate against false positive rate at every threshold.', everyday: 'Catching more thieves vs stopping more innocent shoppers.', ai: 'AUC 0.995.' },
      { term: 'precision-recall curve', means: 'Precision against recall at every threshold.', everyday: 'How many alarms are real vs how many fires you catch.', ai: 'Rare positives.' },
      { term: 'average precision', means: 'Area under the precision-recall curve.', everyday: 'One grade for the whole curve.', ai: 'AP 0.997.' },
    ],
    lines: linesOf('rocpr'),
    facts: [
      { label: 'Logistic AUC', value: '0.995', hot: true },
      { label: 'Logistic AP', value: '0.997' },
      { label: 'Tree AUC', value: '0.938' },
      { label: 'Tree AP', value: '0.954' },
    ],
    view: () => col(
      chart('roc-pr.png', 'Left: ROC curves, logistic regression hugging the top-left corner and a depth-3 tree below it, with a dashed chance line. Right: precision-recall curves, logistic near 1.0 everywhere and the tree lower', 640),
      row(codeBox(PY_ROCPR, 'python', 'roc_pr.py'), output(OUT_ROCPR, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Thirteen questions interviewers ask about charts',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose chart or output proves it.',
      'Charts rarely get a whole interview of their own, but questions 2, 3, 5 and 8 come up in almost every data and ML interview, often as “here is a chart, what do you see?”. Practise describing a chart before you judge it: what is on each axis, then the shape, then what it means.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a value from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Check the axes before you read the shape. A y axis that starts at 0.8 instead of 0 makes a small gain look huge, and a log axis makes a steep rise look gentle.' },
    view: () => row(col(...MP_QA.slice(0, 7)), col(...MP_QA.slice(7))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise in your own editor before you look at the output. The answers were printed by running the solutions (the last part of the code panel) with matplotlib 3.11 and NumPy 2.5 on Python 3.13. They print numbers read back from the chart objects, so you can check your chart without seeing it.',
      'Exercise 1 shows how a box plot marks outliers: any point more than 1.5 box-heights beyond the box is drawn as a dot. The reviews show 3: the two extra-long ones plus one unusually short review below the box.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Sketch the chart on paper before you run anything.',
      'Write the code without looking at the solution.',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one thing, like the dpi or the bar width, and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Rebuild the confusion matrix from step 11 with each row divided by its total, so each cell shows a share of that true class, and colour it from 0 to 1. Which class does the model confuse most?' },
    lines: linesOf('practice'),
    view: () => row(
      col(...MP_PRACTICE_CARDS),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 3 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  ],
};
