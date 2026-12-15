// 03 · Matplotlib: figure and axes, plot() a loss curve, labels and legend,
// train vs validation (overfitting), scatter, bar, histogram, a subplots
// grid, imshow for a confusion matrix, and savefig.
//
// Every snippet below was run with matplotlib 3.11 (Agg backend), NumPy 1.25
// and Python 3.11, in order, in one session (so `rng` keeps drawing the same
// numbers). The outputs are pasted as printed, and every chart image in
// /lessons/matplotlib/ is the real figure that snippet made, saved as PNG
// with bbox_inches="tight" (the way Jupyter shows it). Only anatomy.png has
// extra coloured labels drawn on top for this page.

import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row } from '../views';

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

// ---------------------------------------------------------------- code panel
// One program: the snippets above, in the order they ran.
const parts: [key: string, head: string, src: string][] = [
  ['fig', '# 1. a figure holds axes; each axes is one plot', PY_FIG],
  ['line', '# 2. a line: training loss over 20 epochs', PY_LINE],
  ['labels', '# 3. labels, title, ticks, legend, grid', PY_LABELS],
  ['val', '# 4. train vs validation: spot overfitting', PY_VAL],
  ['scatter', '# 5. scatter: two features, coloured by class', PY_SCATTER],
  ['bar', '# 6. bar: how many examples per label', PY_BAR],
  ['hist', '# 7. histogram: how long are the texts?', PY_HIST],
  ['grid', '# 8. a 2 x 2 grid of plots', PY_GRID],
  ['cm', '# 9. imshow: a confusion matrix with numbers', PY_CM],
  ['save', '# 10. save to a file', PY_SAVE],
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
  ],
};
