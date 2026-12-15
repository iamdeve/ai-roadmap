// 05 · Hyperparameter Tuning: the settings you choose before training, and
// how to choose them well. Parameters vs hyperparameters, the validation
// curve, the test-set trap, grid search, random search and why it often wins,
// log scales, successive halving, Bayesian search with Optuna, tuning a whole
// pipeline, nested cross-validation, and the knobs that matter in deep
// learning and LLM apps.
//
// Drawn as flat 2D diagrams: the validation curve, the 4 × 4 grid of scores,
// grid vs random tries on a log-log plane, the halving rounds, Optuna's best
// score so far. Every output below was printed by Python 3.13 with NumPy
// 2.5.5, scikit-learn 1.10.0, SciPy 1.18.1 and Optuna 5.1.0 (run, not typed).
// The snippets ran one after another in one Python session, so later ones
// reuse X_tr, SVC, grid, search, dist and rng.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_DATA = `from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
X, y = make_moons(n_samples=600, noise=0.3,
                  random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=0)
print(X_tr.shape, X_te.shape)`;
const OUT_DATA = `(450, 2) (150, 2)`;
const PY_PARAMS = `from sklearn.tree import DecisionTreeClassifier
for depth in (2, 8):
    tree = DecisionTreeClassifier(max_depth=depth,
                                  random_state=0)
    tree.fit(X_tr, y_tr)        # learns the splits
    print("max_depth", depth, "->",
          tree.tree_.node_count, "nodes,",
          "first split x%d <= %.2f" % (
              tree.tree_.feature[0],
              tree.tree_.threshold[0]),
          "| test", round(tree.score(X_te, y_te), 3))`;
const OUT_PARAMS = `max_depth 2 -> 7 nodes, first split x1 <= 0.31 | test 0.847
max_depth 8 -> 61 nodes, first split x1 <= 0.31 | test 0.887`;
const PY_VC = `from sklearn.model_selection import validation_curve
depths = [1, 2, 3, 4, 6, 8, 12, 16]
tr, va = validation_curve(
    DecisionTreeClassifier(random_state=0),
    X_tr, y_tr, param_name="max_depth",
    param_range=depths, cv=5)
print("depth train  valid")
for d, a, b in zip(depths, tr.mean(1), va.mean(1)):
    print(f"{d:5} {a:.3f}  {b:.3f}")`;
const OUT_VC = `depth train  valid
    1 0.806  0.778
    2 0.916  0.902
    3 0.916  0.902
    4 0.921  0.896
    6 0.953  0.898
    8 0.978  0.896
   12 1.000  0.896
   16 1.000  0.896`;
const PY_TRAP = `import numpy as np
from sklearn.svm import SVC
rng = np.random.default_rng(0)
X_new, y_new = make_moons(n_samples=5000,
    noise=0.3, random_state=1)   # fresh data
peek, fresh = [], []
for seed in range(20):           # 20 small projects
    a, b, c, d = train_test_split(X, y,
        test_size=0.1, random_state=seed)
    tries = [SVC(C=10 ** rng.uniform(-2, 3),
                 gamma=10 ** rng.uniform(-3, 2))
             .fit(a, c) for _ in range(100)]
    best = max(tries, key=lambda m: m.score(b, d))
    peek.append(best.score(b, d))    # peeking!
    fresh.append(best.score(X_new, y_new))
print("test score of the pick:", round(np.mean(peek), 3))
print("same pick, new data:   ", round(np.mean(fresh), 3))
print("picks that looked better than they are:",
      sum(p > f for p, f in zip(peek, fresh)), "of 20")`;
const OUT_TRAP = `test score of the pick: 0.922
same pick, new data:    0.903
picks that looked better than they are: 15 of 20`;
const PY_GRID = `from sklearn.model_selection import GridSearchCV
grid = {"C": [0.1, 1, 10, 100],
        "gamma": [0.01, 0.1, 1, 10]}
search = GridSearchCV(SVC(), grid, cv=5)
search.fit(X_tr, y_tr)
res = search.cv_results_
print(len(res["params"]), "combos x 5 folds =",
      len(res["params"]) * 5, "fits")
print(res["mean_test_score"].reshape(4, 4).round(3))
print(search.best_params_,
      round(search.best_score_, 3))`;
const OUT_GRID = `16 combos x 5 folds = 80 fits
[[0.753 0.833 0.902 0.918]
 [0.838 0.873 0.907 0.918]
 [0.869 0.893 0.92  0.913]
 [0.876 0.9   0.916 0.893]]
{'C': 10, 'gamma': 1} 0.92`;
const PY_RAND = `from scipy.stats import loguniform
from sklearn.model_selection import (
    RandomizedSearchCV)
dist = {"C": loguniform(1e-2, 1e3),
        "gamma": loguniform(1e-3, 1e2)}
rs = RandomizedSearchCV(SVC(), dist, n_iter=16,
                        cv=5, random_state=0)
rs.fit(X_tr, y_tr)
print({k: round(float(v), 3) for k, v in
       rs.best_params_.items()},
      round(rs.best_score_, 3))`;
const OUT_RAND = `{'C': 90.913, 'gamma': 0.441} 0.924`;
const PY_GVR = `# 9 tries each: how many different C values?
grid9 = [(c, g) for c in (0.1, 10, 1000)
                for g in (0.01, 1, 100)]
rng = np.random.default_rng(1)
rand9 = list(zip(10 ** rng.uniform(-1, 3, 9),
                 10 ** rng.uniform(-2, 2, 9)))
print("grid  : C values tried =",
      len({c for c, g in grid9}))
print("random: C values tried =",
      len({round(c, 6) for c, g in rand9}))`;
const OUT_GVR = `grid  : C values tried = 3
random: C values tried = 9`;
const PY_LOG = `u = rng.uniform(0.001, 100, 10000)
lg = 10 ** rng.uniform(-3, 2, 10000)
print("uniform    below 1:", (u < 1).mean())
print("log-uniform below 1:", (lg < 1).mean())
print(np.logspace(-3, 2, 6))`;
const OUT_LOG = `uniform    below 1: 0.0098
log-uniform below 1: 0.6067
[1.e-03 1.e-02 1.e-01 1.e+00 1.e+01 1.e+02]`;
const PY_HALF = `from sklearn.experimental import (
    enable_halving_search_cv)  # noqa: F401
from sklearn.model_selection import (
    HalvingRandomSearchCV)
hs = HalvingRandomSearchCV(SVC(), dist,
    n_candidates=27, factor=3, min_resources=50,
    cv=5, random_state=0)
hs.fit(X_tr, y_tr)
print("candidates:", hs.n_candidates_)
print("rows each: ", hs.n_resources_)
print({k: round(float(v), 3) for k, v in
       hs.best_params_.items()},
      round(hs.best_score_, 3))`;
const OUT_HALF = `candidates: [27, 9, 3]
rows each:  [50, 150, 450]
{'C': 90.913, 'gamma': 0.441} 0.924`;
const PY_OPT = `import optuna
from sklearn.model_selection import cross_val_score
optuna.logging.set_verbosity(optuna.logging.WARNING)
def objective(trial):
    C = trial.suggest_float("C", 1e-2, 1e3, log=True)
    g = trial.suggest_float("gamma", 1e-3, 1e2,
                            log=True)
    return cross_val_score(SVC(C=C, gamma=g),
                           X_tr, y_tr, cv=5).mean()
study = optuna.create_study(direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=40)
vals = [t.value for t in study.trials]
for n in (5, 10, 20, 40):
    print(n, "trials: best", round(max(vals[:n]), 3))
print({k: round(v, 3) for k, v in
       study.best_params.items()})`;
const OUT_OPT = `5 trials: best 0.918
10 trials: best 0.924
20 trials: best 0.924
40 trials: best 0.929
{'C': 328.634, 'gamma': 0.256}`;
const PY_PIPE = `from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
Xc, yc = load_breast_cancer(return_X_y=True)
print(Xc.shape, Xc[:, 3].max(), Xc[:, 9].max())
pipe = make_pipeline(StandardScaler(), SVC())
print(list(pipe.named_steps))
grid_c = {"svc__C": [0.1, 1, 10, 100],
          "svc__gamma": [0.001, 0.01, 0.1]}
raw = GridSearchCV(SVC(), {"C": [0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1]}, cv=5).fit(Xc, yc)
piped = GridSearchCV(pipe, grid_c, cv=5).fit(Xc, yc)
print("no scaling:", round(raw.best_score_, 3))
print("pipeline:  ", round(piped.best_score_, 3),
      piped.best_params_)`;
const OUT_PIPE = `(569, 30) 2501.0 0.09744
['standardscaler', 'svc']
no scaling: 0.923
pipeline:   0.979 {'svc__C': 10, 'svc__gamma': 0.01}`;
const PY_NEST = `inner = GridSearchCV(SVC(), grid, cv=5)
outer = cross_val_score(inner, X_tr, y_tr, cv=5)
print("best_score_ (picked):",
      round(search.best_score_, 3))
print("nested CV (honest):  ",
      round(outer.mean(), 3), "±",
      round(outer.std(), 3))
final = search.best_estimator_     # refit on all
print("test, once:", round(final.score(X_te, y_te), 3))`;
const OUT_NEST = `best_score_ (picked): 0.92
nested CV (honest):   0.911 ± 0.035
test, once: 0.873`;
const PY_PRACTICE = `# P1. a validation curve for k in KNN
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
X, y = make_moons(n_samples=600, noise=0.3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
for k in [1, 5, 15, 31, 75, 151]:
    s = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_tr, y_tr, cv=5).mean()
    print("k =", k, "cv accuracy", round(float(s), 3))

# P2. count the fits before you press run
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
grid = {"C": [0.1, 1, 10, 100], "gamma": [0.01, 0.1, 0.3, 1, 3]}
gs = GridSearchCV(SVC(), grid, cv=5).fit(X_tr, y_tr)
print("combinations", len(gs.cv_results_["params"]), "| fits", len(gs.cv_results_["params"]) * 5, "+ 1 refit")

# P3. random search on a random forest
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
space = {"n_estimators": randint(50, 400), "max_depth": randint(2, 12), "min_samples_leaf": randint(1, 20)}
rs = RandomizedSearchCV(RandomForestClassifier(random_state=0), space, n_iter=20, cv=5, random_state=0).fit(X_tr, y_tr)
print("best", rs.best_params_, "| cv", round(float(rs.best_score_), 3), "| test", round(float(rs.score(X_te, y_te)), 3))

# P4. sample a learning rate on a log scale
from scipy.stats import loguniform
lr = loguniform(1e-5, 1e-1).rvs(10_000, random_state=0)
print("share below 1e-3:", round(float((lr < 1e-3).mean()), 3), "| median:", f"{np.median(lr):.1e}")

# P5. leakage: choose features before or inside cross-validation
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(0)
Xn, yn = rng.normal(size=(100, 10_000)), rng.integers(0, 2, 100)   # pure noise
X_sel = SelectKBest(f_classif, k=20).fit_transform(Xn, yn)          # looked at all rows
print("leaky   ", round(float(cross_val_score(LogisticRegression(), X_sel, yn, cv=5).mean()), 3))
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
print("pipeline", round(float(cross_val_score(pipe, Xn, yn, cv=5).mean()), 3))`;
const OUT_PRACTICE = `k = 1 cv accuracy 0.898
k = 5 cv accuracy 0.907
k = 15 cv accuracy 0.918
k = 31 cv accuracy 0.913
k = 75 cv accuracy 0.909
k = 151 cv accuracy 0.893
combinations 20 | fits 100 + 1 refit
best {'max_depth': 7, 'min_samples_leaf': 1, 'n_estimators': 373} | cv 0.916 | test 0.873
share below 1e-3: 0.506 | median: 9.4e-04
leaky    0.87
pipeline 0.48`;

// ---------------------------------------------------------------- code panel: every snippet, in run order
const PARTS = [
  ['the data: 600 noisy moons', PY_DATA], ['hyperparameter vs parameter', PY_PARAMS],
  ['validation curve: one knob', PY_VC], ['the trap: tuning on the test set', PY_TRAP],
  ['grid search', PY_GRID], ['random search', PY_RAND], ['grid vs random, 9 tries', PY_GVR],
  ['log scale', PY_LOG], ['successive halving', PY_HALF], ['Bayesian search (Optuna)', PY_OPT],
  ['tune the whole pipeline', PY_PIPE], ['nested CV, then test once', PY_NEST],
  ['practice: solutions', PY_PRACTICE],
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

const HP_QA = [
  card('1. Parameter or hyperparameter?', 'A parameter is learned from the data during fit (a tree’s split at x1 ≤ 0.31, a network’s weights). A hyperparameter is set before training and controls how it learns (max_depth, C, learning rate, batch size).'),
  card('2. Why a validation set, if I already have a test set?', 'Every score you choose by is used up. Pick among 100 settings using the test set and the winner looks better than it is (step 4: 0.922 on test, 0.903 on fresh data). Tune on validation or cross-validation; open the test set once, at the end.'),
  card('3. Grid search or random search?', 'Grid tries every combination; cost multiplies with each knob. Random search samples the space: with the same budget it tries many more values of each knob (step 7: 9 values of C instead of 3), and usually only a few knobs matter. Random is the better default for more than two knobs.'),
  card('4. Why search the learning rate or C on a log scale?', 'They act by order of magnitude: 0.001 and 0.01 differ as much as 1 and 10. Uniform sampling between 0.001 and 100 puts 99% of tries above 1 (step 8: 0.98% below 1); log-uniform spreads them evenly across the five decades.'),
  card('5. What is Bayesian optimisation (Optuna)?', 'It uses the scores of earlier trials to choose the next one, spending more tries near good regions. Optuna’s default (TPE) models which settings scored well vs badly. Best when each trial is expensive, like training a network (step 10).'),
  card('6. What is successive halving / Hyperband?', 'Start many candidates on a little data or few epochs, keep the best third, give them more, repeat (step 9: 27 → 9 → 3 candidates on 50 → 150 → 450 rows). It cuts cost because bad settings are dropped early.'),
  card('7. How can tuning leak information?', 'Any step that learns from data (scaling, feature selection, filling gaps) must be fit inside each fold. Put it in a Pipeline and tune the pipeline (step 11). Fitting it on all rows first lets validation rows shape training, and scores come out too high.'),
  card('8. What is nested cross-validation, and when do you need it?', 'An outer CV loop around the whole tuning search, so each outer fold scores a model whose settings were chosen without it (step 12: 0.911 ± 0.035 vs 0.920 picked). Use it to report an honest score when data is small and you cannot spare a test set.'),
  card('9. Which knobs do you tune first on a neural network?', 'Learning rate first, then batch size and the number of epochs (or early stopping), then model size and regularisation (dropout, weight decay). For fine-tuning: BERT around 2e-5 to 5e-5; LoRA around 1e-4 to 2e-4 with rank r of 8 to 64.'),
  card('10. Tuning made only +0.5%. What now?', 'Normal. Tuning rarely beats better data, better features or a better model family. Check the gap between training and validation score first: a big gap means overfitting (regularise, get data); both low means underfitting (a bigger model or better features).'),
];

const HP_PRACTICE = [
  card('1. A validation curve for k', 'KNN on the same moons: try n_neighbors 1, 5, 15, 31, 75, 151 with 5-fold CV. Which k wins? Which values underfit and which overfit?'),
  card('2. Count the fits first', 'GridSearchCV with C in 4 values, gamma in 5 values and cv = 5. How many fits before you press run?'),
  card('3. Random search on a forest', 'RandomizedSearchCV on a RandomForest: n_estimators 50 to 400, max_depth 2 to 12, min_samples_leaf 1 to 20, 20 tries. Report the best setting, its CV score and the test score once.'),
  card('4. Sample a learning rate', 'Draw 10,000 learning rates log-uniformly between 1e-5 and 1e-1. What share fall below 1e-3? Why is that the answer you expect?'),
  card('5. Catch a leak', 'Random noise: 100 rows, 10,000 columns, random labels. Pick the 20 “best” columns using all rows, then cross-validate. Then do the same inside a Pipeline. Explain the gap.'),
  card('6. Say it out loud', 'Explain to a teammate, in two sentences, why the score of the setting you picked is too optimistic.', 'keep'),
];

// ---------------------------------------------------------------- data for the drawings (from the runs)
const DEPTHS = [1, 2, 3, 4, 6, 8, 12, 16];
const VC_TR = [0.806, 0.916, 0.916, 0.921, 0.953, 0.978, 1, 1];
const VC_VA = [0.778, 0.902, 0.902, 0.896, 0.898, 0.896, 0.896, 0.896];
const CS = [0.1, 1, 10, 100], GS = [0.01, 0.1, 1, 10];
/** GridSearchCV mean_test_score, rows = C, columns = gamma. */
const GRID = [[0.753, 0.833, 0.902, 0.918], [0.838, 0.873, 0.907, 0.918], [0.869, 0.893, 0.92, 0.913], [0.876, 0.9, 0.916, 0.893]];
/** log10(C), log10(gamma) of the 9 random tries in part 7. */
const RAND9: [number, number][] = [[1.05, -1.89], [2.8, 1.01], [-0.42, 0.15], [2.79, -0.68], [0.25, 1.15], [0.69, -0.79], [2.31, -0.19], [0.64, -1.46], [1.2, -0.39]];

// ---------------------------------------------------------------- views
type XY = [number, number];

/** A line chart over named x positions. `dash` draws a series dashed (the training score). */
function lineChart(o: { cats: string[]; series: { name: string; vals: number[]; tone: Tone; dash?: boolean; dy?: number }[]; y: XY; yStep: number; w: number; h: number; xLabel: string; title?: string; caption?: string; mark?: number }): string {
  const L = 44, R = 84, T = 12, B = 38, n = o.cats.length;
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
    g += `<polyline class="cv t-${s.tone}${s.dash ? ' dash' : ''}" points="${s.vals.map((v, i) => `${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(' ')}"/>`;
    s.vals.forEach((v, i) => { g += `<circle class="pp t-${s.tone}" cx="${px(i).toFixed(1)}" cy="${py(v).toFixed(1)}" r="3.5"/>`; });
    g += `<text class="lb t-${s.tone}" x="${px(n - 1) + 9}" y="${py(s.vals[n - 1]) + (s.dy ?? 0)}">${s.name}</text>`;
  });
  return `<figure class="plane">${o.title ? `<figcaption><b>${o.title}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${o.w} ${o.h}" width="${o.w}" height="${o.h}" role="img">${g}</svg>
    ${o.caption ? `<p class="cap">${o.caption}</p>` : ''}</figure>`;
}

/** The 4 × 4 grid of cross-validation scores, best cell marked. */
const gridTable = (o: Partial<Parameters<typeof table>[0]> = {}) => table({
  title: 'mean CV accuracy', sub: 'rows = C, columns = gamma',
  cols: GS.map((g) => `γ ${g}`), rows: GRID.map((r) => r.map((v) => v.toFixed(3))),
  lead: (i) => `C ${CS[i]}`,
  cellTone: (i, j) => (GRID[i][j] === 0.92 ? 'keep' : GRID[i][j] < 0.85 ? 'null' : ''), ...o,
});

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '05-hyperparameter-tuning',
  code,
  factsTitle: 'The search',
  factsFoot: 'Tune on validation folds, sample on a log scale, and look at the test set once, at the end.',
  steps: [
  {
    label: 'Knobs',
    title: 'Hyperparameters: the settings you choose before training',
    kind: 'Concept',
    body: [
      'A model has two kinds of numbers. <strong>Parameters</strong> are learned from the data by <code>fit()</code>: the split points of a tree, the weights of a linear model or a neural network. <strong>Hyperparameters</strong> are chosen by <em>you</em> before <code>fit()</code> runs: how deep the tree may grow, how strong the regularisation is, how big each learning step is.',
      'The data for this lesson is <code>make_moons</code>: 600 points in two interleaved half-moons, with noise, so no model can be perfect. 450 rows train, 150 rows are the test set (Model Evaluation lesson).',
      'Same data, same algorithm, one hyperparameter changed: <code>max_depth=2</code> grows a tree of 7 nodes, <code>max_depth=8</code> a tree of 61 nodes, and the test score moves from 0.847 to 0.887. The first split, <code>x1 ≤ 0.31</code>, is a parameter: the tree found it, nobody typed it. <strong>Hyperparameter tuning</strong> is the search for the settings that make the model do best on data it has not seen.',
    ],
    example: { title: 'Which is which?', steps: [
      'Decision tree: <code>max_depth</code>, <code>min_samples_leaf</code> → hyperparameters. The split features and thresholds → parameters.',
      'SVM (<code>SVC</code>): <code>C</code> and <code>gamma</code> → hyperparameters. The support vectors and their weights → parameters.',
      'Neural network: learning rate, layers, batch size → hyperparameters. The millions of weights → parameters.',
      'Rule of thumb: if you pass it to the constructor, it is a hyperparameter; if it appears after <code>fit()</code> (names ending in <code>_</code>, like <code>coef_</code>), it was learned.',
    ] },
    note: { title: 'In AI', text: 'An LLM has billions of parameters, learned in pre-training. You never set those. What you do set are hyperparameters: the learning rate and LoRA rank when you fine-tune, and temperature or top_p when you call it.' },
    plain: [
      { term: 'parameter', means: 'A number the model learns from the data during fit().', everyday: 'How far a recipe’s oven dial ended up after many test bakes.', ai: 'The weights of a neural network; an LLM has billions.' },
      { term: 'hyperparameter', means: 'A setting you choose before training that controls how the model learns.', everyday: 'Deciding how many test bakes to do and how big each dial turn is.', ai: 'Learning rate, number of layers, max_depth, C, temperature.' },
      { term: 'hyperparameter tuning', means: 'Trying settings and keeping the ones that score best on held-out data.', everyday: 'Adjusting the bike seat a few times until the ride feels right.', ai: 'Often worth more accuracy than switching to a fancier model.' },
      { term: 'make_moons', means: 'A scikit-learn helper that makes two curved, overlapping classes in 2D.', everyday: 'Two crescent-shaped flower beds that run into each other.', ai: 'A small test where straight lines fail and settings matter.' },
    ],
    lines: [...part(1), ...part(2)],
    facts: [
      { label: 'Train / test', value: '450 / 150' },
      { label: 'max_depth 2', value: '7 nodes', hint: 'test 0.847' },
      { label: 'max_depth 8', value: '61 nodes', hint: 'test 0.887', hot: true },
      { label: 'Learned split', value: 'x1 ≤ 0.31', hint: 'a parameter' },
    ],
    view: () => row(
      table({ title: 'you choose vs it learns', cols: ['hyperparameter (you)', 'parameter (fit)'],
        rows: [['max_depth = 8', 'split x1 ≤ 0.31, …'], ['C = 10, gamma = 1', 'support vectors, weights'], ['learning rate 0.001', 'every weight w, bias b'], ['temperature 0.2', '(LLM weights, fixed)']],
        lead: (i) => ['tree', 'SVM', 'neural net', 'LLM call'][i], colTone: (j) => (j === 0 ? 'hot' : '') }),
      col(
        codeBox(PY_DATA, 'python', 'data.py'), output(OUT_DATA, { title: 'Output · data.py' }),
        codeBox(PY_PARAMS, 'python', 'params.py'), output(OUT_PARAMS, { title: 'Output · params.py', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Validation curve',
    title: 'Turn one knob and watch two scores',
    kind: 'Step',
    body: [
      'Start with one hyperparameter. <code>validation_curve</code> tries each value of <code>max_depth</code> with 5-fold cross-validation and returns two scores per value: on the rows the tree was <em>trained</em> on, and on the held-out <em>validation</em> fold.',
      'The training score climbs to 1.000: a deep enough tree memorises every row. The validation score peaks early, 0.902 at depth 2 and 3, then slips to 0.896. The gap between the two lines is <strong>overfitting</strong> (Supervised Learning lesson); at depth 1 both are low, which is <strong>underfitting</strong>.',
      'Pick the value with the best <strong>validation</strong> score, never the training score. When two values tie, take the <strong>simpler</strong> one: depth 2 is a smaller tree that scores the same, so it is cheaper and less likely to be fooled by noise.',
    ],
    example: { title: 'Read the curve', steps: [
      'Depth 1: train 0.806, valid 0.778 → too simple, both low.',
      'Depth 2: train 0.916, valid <strong>0.902</strong> → the best validation score, small gap.',
      'Depth 12: train 1.000, valid 0.896 → perfect on its own rows, worse on new ones.',
      'Choice: <code>max_depth=2</code> (3 ties, but 2 is simpler).',
    ] },
    note: { title: 'Watch out', text: 'A validation score of 0.902 vs 0.896 is about one row in a fold of 90. Differences that small are noise. When a curve is flat near the top, any value on the flat part is fine: pick the simplest or the fastest.' },
    plain: [
      { term: 'validation curve', means: 'Train and validation score plotted against one hyperparameter.', everyday: 'Testing coffee strength: 1 to 5 scoops, taste each cup.', ai: 'The first plot to make when a model has one main knob.' },
      { term: 'validation fold', means: 'The part of the training data held out in one round of cross-validation.', everyday: 'A practice exam taken from the course questions you skipped.', ai: 'Where tuning decisions are made, so the test set stays clean.' },
      { term: 'overfitting gap', means: 'Training score minus validation score; a big gap means memorising.', everyday: 'Acing the homework you copied, failing the quiz.', ai: 'In deep learning you watch the same gap as train vs validation loss.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Values tried', value: '8', hint: '× 5 folds = 40 fits' },
      { label: 'Best valid', value: '0.902', hint: 'depth 2 and 3', hot: true },
      { label: 'Depth 16 train', value: '1.000', hint: 'memorised' },
      { label: 'Pick', value: 'max_depth = 2' },
    ],
    view: () => row(
      lineChart({ w: 420, h: 300, cats: DEPTHS.map(String), y: [0.75, 1], yStep: 0.05, xLabel: 'max_depth', mark: 1,
        title: 'accuracy vs max_depth (5 folds)',
        series: [
          { name: 'train', vals: VC_TR, tone: 'a', dash: true },
          { name: 'validation', vals: VC_VA, tone: 'keep', dy: 10 },
        ],
        caption: 'Dashed: rows the tree was fit on. Solid: held-out fold. Line: the pick.' }),
      col(codeBox(PY_VC, 'python', 'validation_curve.py'),
        output(OUT_VC, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i >= 7 ? 'a' : '') })),
    ),
  },
  {
    label: 'The trap',
    title: 'The trap: tuning on the test set',
    kind: 'Concept',
    body: [
      'It is tempting to try many settings and keep the one with the best <strong>test</strong> score. Then the test set has helped choose the model, and its score is no longer an honest estimate. With enough tries, some setting gets lucky on those exact 150 rows.',
      'The run below shows it. Twenty small projects, each with a 60-row test set. Each one tries 100 random SVM settings and keeps the best <em>test</em> score. Then the same chosen model is scored on 5,000 fresh moons. On average the test score said <strong>0.922</strong>; the real score was <strong>0.903</strong>. In 15 of the 20 projects, the pick looked better than it was.',
      'The fix is the three-way split from Model Evaluation: tune on <strong>validation</strong> folds (cross-validation inside the training rows), and score the test set <strong>once</strong>, after every choice is made. Every tool in this lesson (GridSearchCV, RandomizedSearchCV, Optuna) follows that rule when you hand it only <code>X_tr</code>.',
    ],
    example: { title: 'Why the best-looking pick is optimistic', steps: [
      'Each setting’s test score = true skill + luck on these 60 rows (one row = 1.7 points).',
      'Keeping the maximum of 100 scores keeps the luckiest one, not only the most skilled.',
      'Fresh data has no luck in your favour: 0.922 → 0.903, about 1 row in 60 lost.',
      'The same thing happens with validation scores, which is why step 10 measures the tuning itself.',
    ] },
    note: { title: 'Watch out', text: 'Public leaderboards and benchmark tables suffer from this too: when many teams tune against the same test set, the top scores drift up without the models getting better. Report a score from data that played no part in any choice.' },
    plain: [
      { term: 'data leakage (through tuning)', means: 'Information from the test set slips into choices about the model.', everyday: 'Seeing the exam questions before deciding what to revise.', ai: 'Makes a model look ready for launch when it is not.' },
      { term: 'selection bias / optimism', means: 'The best of many noisy scores is higher than the true score of that option.', everyday: 'The best of 100 coin-flip runs looks like a skilled flipper.', ai: 'The reason benchmark winners often score lower on new data.' },
      { term: 'fresh data', means: 'Rows from the same source that no step of the work has seen.', everyday: 'A new batch of customers after launch.', ai: 'What production traffic is; the score that really counts.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Tries per project', value: '100' },
      { label: 'Test score of pick', value: '0.922' },
      { label: 'Fresh data', value: '0.903', hot: true },
      { label: 'Looked too good', value: '15 of 20' },
    ],
    view: () => row(
      col(codeBox(PY_TRAP, 'python', 'trap.py'), output(OUT_TRAP, { title: 'Output', tone: (i) => (i === 1 ? 'null' : i === 2 ? 'hot' : '') })),
      col(
        table({ title: 'who does what', cols: ['used for', 'how often'],
          rows: [['fit the parameters', 'every fit'], ['choose hyperparameters', 'every try'], ['final score', 'once']],
          lead: (i) => ['train', 'validation', 'test'][i], rowTone: (i) => (i === 2 ? 'a' : 'keep') }),
        callout('Tune on validation folds. The test set only <strong>reports</strong>; it never <strong>chooses</strong>.'),
      ),
    ),
  },
  {
    label: 'Grid search',
    title: 'Grid search: try every combination',
    kind: 'Step',
    body: [
      'Most models have more than one knob, and the knobs interact. An SVM with an RBF kernel has two: <strong>C</strong> (how much it is punished for misclassified training points: high C bends the boundary to fit them) and <strong>gamma</strong> (how far one training point’s influence reaches: high gamma makes the boundary wiggle around single points).',
      '<code>GridSearchCV</code> takes a list of values per knob and tries <strong>every combination</strong>: 4 values of C × 4 of gamma = 16 combinations, each scored with 5-fold cross-validation = 80 fits. Then it refits the best setting on all 450 training rows, ready to use as <code>search.best_estimator_</code>.',
      'The table is the whole search. Low C with low gamma (top left, 0.753) is too smooth: underfit. The best cell is C = 10, gamma = 1 (<strong>0.920</strong>). High C with high gamma (bottom right, 0.893) starts to overfit. The good settings sit on a diagonal ridge: more C wants less gamma, which is why you tune them together, not one at a time.',
    ],
    example: { title: 'Count the cost', steps: [
      '2 knobs × 4 values = 4² = 16 combinations; × 5 folds = 80 fits, + 1 refit.',
      'Add a third knob with 4 values: 4³ = 64 combinations, 320 fits.',
      'Five knobs: 4⁵ = 1,024 combinations. Grid search grows exponentially with the number of knobs.',
      'So a grid is fine for 1 to 3 knobs. For more, use random search (next).',
    ] },
    note: { title: 'In AI', text: 'cv_results_ holds every score, fit time and parameter set; load it into a DataFrame (pd.DataFrame(search.cv_results_)) to see the whole picture, not just the winner. Pass n_jobs=-1 to run the fits on all CPU cores.' },
    plain: [
      { term: 'GridSearchCV', means: 'scikit-learn’s tool that scores every combination of listed values with cross-validation.', everyday: 'Trying every shirt with every pair of trousers.', ai: 'The default tool for 1–3 hyperparameters on small models.' },
      { term: 'C (SVM)', means: 'How hard the model tries to classify every training point right; high C = less regularisation.', everyday: 'A strict teacher who takes off marks for every tiny mistake.', ai: 'The same idea as 1 / alpha in ridge regression.' },
      { term: 'gamma (RBF kernel)', means: 'How local each training point’s influence is; high gamma = very local, wiggly boundary.', everyday: 'A torch with a narrow beam vs a floodlight.', ai: 'Too high memorises points; too low can’t follow curves.' },
      { term: 'best_estimator_', means: 'The model refit on all training rows with the best settings found.', everyday: 'The winning recipe, cooked once more for the real dinner.', ai: 'What you save with joblib and score on the test set.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Combinations', value: '16', hint: '4 × 4' },
      { label: 'Fits', value: '80', hint: '+ 1 refit' },
      { label: 'Best', value: 'C 10, γ 1', hot: true },
      { label: 'Best CV score', value: '0.920' },
    ],
    view: () => row(
      col(gridTable(), callout('Top left underfits (0.753). Bottom right starts to overfit (0.893). The ridge of good cells runs diagonally.', 'keep')),
      col(codeBox(PY_GRID, 'python', 'grid.py'), output(OUT_GRID, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Random search',
    title: 'Random search: same budget, more values tried',
    kind: 'Step',
    body: [
      '<code>RandomizedSearchCV</code> does not list values. You give it a <strong>distribution</strong> per knob and a budget, <code>n_iter</code>, and it samples that many random settings. Here it gets the same 16 tries as the grid, and finds C ≈ 90.9, gamma ≈ 0.441 with <strong>0.924</strong>: a setting no grid row or column contained.',
      'Why random often wins was shown by Bergstra and Bengio (2012): in most problems only a few knobs really matter. A 3 × 3 grid spends 9 tries but tests only <strong>3 values</strong> of each knob. Nine random tries test <strong>9 different values</strong> of each. If C is the knob that matters, random search has looked at it three times as closely, for free.',
      'Random search also scales: adding a knob does not multiply the cost, you just keep the same <code>n_iter</code>. And you can stop at any time and keep the best so far.',
    ],
    example: { title: 'Grid vs random, 9 tries each (the plane)', steps: [
      'Grid: C ∈ {0.1, 10, 1000} × gamma ∈ {0.01, 1, 100}. Seen from the C axis, the 9 points stack into 3 columns.',
      'Random: 9 points scattered; every one has its own C and its own gamma.',
      'Project the points onto the C axis: grid covers 3 values, random covers 9.',
      'With 16 tries on the moons, random found 0.924 vs the grid’s 0.920: a small win, typical for 2 knobs. With 5+ knobs the gap usually grows.',
    ] },
    note: { title: 'In AI', text: 'Random search is a strong default for model families with many knobs (gradient boosting, neural networks). Set a fixed random_state so the search can be repeated, and give it a budget you can afford: n_iter × folds fits.' },
    plain: [
      { term: 'RandomizedSearchCV', means: 'Samples n_iter random settings from distributions and cross-validates each.', everyday: 'Tasting 16 random dishes from a huge menu instead of a fixed row of it.', ai: 'Scales to many hyperparameters with a fixed budget.' },
      { term: 'distribution (scipy.stats)', means: 'A rule for drawing random values, e.g. loguniform(0.01, 1000).', everyday: 'A bag of numbered balls, drawn with replacement.', ai: 'Passed per knob instead of a list of values.' },
      { term: 'budget (n_iter)', means: 'How many settings the search may try.', everyday: 'You have time to test-drive 16 cars, no more.', ai: 'Set by compute and time; more tries, diminishing returns.' },
    ],
    lines: [...part(6), ...part(7)],
    facts: [
      { label: 'Tries', value: '16', hint: 'same as the grid' },
      { label: 'Best', value: 'C 90.9, γ 0.441' },
      { label: 'Best CV score', value: '0.924', hot: true },
      { label: 'C values in 9 tries', value: '3 vs 9', hint: 'grid vs random' },
    ],
    view: () => row(
      plane({ x: [-2, 3], y: [-2, 2], unit: 62, unitY: 62, padL: 26,
        title: '9 tries each · axes are log₁₀',
        points: [
          ...[-1, 1, 3].flatMap((c) => [-2, 0, 2].map((g) => ({ at: [c, g] as XY, tone: 'a' as Tone }))),
          ...RAND9.map((p) => ({ at: p, tone: 'keep' as Tone })),
        ],
        caption: 'x = log₁₀ C, y = log₁₀ gamma. Amber: the grid, 3 columns of C. Teal: random, 9 different C values.' }),
      col(codeBox(PY_RAND, 'python', 'random_search.py'), output(OUT_RAND, { title: 'Output', tone: () => 'keep' }),
        codeBox(PY_GVR, 'python', 'grid_vs_random.py'), output(OUT_GVR, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'a') })),
    ),
  },
  {
    label: 'Log scale',
    title: 'Search on a log scale',
    kind: 'Concept',
    body: [
      'C, gamma, regularisation strength (alpha) and the learning rate all matter by their <strong>order of magnitude</strong>: going from 0.001 to 0.01 changes a model as much as going from 10 to 100. So the search should spend as many tries between 0.001 and 0.01 as between 10 and 100.',
      'A plain uniform draw between 0.001 and 100 does the opposite: it lands below 1 only <strong>about 1%</strong> of the time (0.0098 in the run), so four whole decades get almost no tries. A <strong>log-uniform</strong> draw spreads tries evenly over each power of ten: 61% land below 1, because 3 of its 5 decades are below 1.',
      'In code: <code>loguniform(1e-3, 1e2)</code> in scikit-learn, <code>suggest_float(…, log=True)</code> in Optuna, and <code>np.logspace(-3, 2, 6)</code> for a grid: 0.001, 0.01, 0.1, 1, 10, 100. Use a plain (linear) scale for knobs like dropout rate (0 to 0.5) or the fraction of features, where each step adds the same amount.',
    ],
    example: { title: 'Where 10,000 draws land, 0.001 to 100', steps: [
      'Uniform: the interval 0.001 to 1 is 1 / 100 of the range → about 1% of draws (98 of 10,000).',
      'Log-uniform: 5 decades (0.001–0.01–0.1–1–10–100), equal share each → 3 / 5 = 60% below 1 (6,067 drawn).',
      'np.logspace(-3, 2, 6): exponents −3 … 2 → six evenly spaced powers of ten.',
      'Rule: if you would describe the knob as “try 0.01, 0.1, 1”, it needs a log scale.',
    ] },
    note: { title: 'In AI', text: 'The learning rate of a neural network is always searched on a log scale, typically between 1e-5 and 1e-1. A first sweep of 1e-4, 3e-4, 1e-3, 3e-3 (roughly ×3 apart) is a common habit.' },
    plain: [
      { term: 'order of magnitude', means: 'A factor of ten; 0.01 and 0.1 are one order of magnitude apart.', everyday: 'A ₨10 note vs a ₨100 note.', ai: 'Most knobs that scale strength (C, alpha, learning rate) work this way.' },
      { term: 'log-uniform', means: 'Random values whose logarithm is evenly spread: equal chance per decade.', everyday: 'Asking 5 people from each income band, not 5 people at random.', ai: 'The right sampling for C, gamma, alpha, learning rate, weight decay.' },
      { term: 'np.logspace', means: 'Evenly spaced powers of ten between two exponents.', everyday: 'Rulers marked 1, 10, 100, 1000 at equal gaps.', ai: 'A quick log grid for a validation curve.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Uniform < 1', value: '0.98%' },
      { label: 'Log-uniform < 1', value: '60.7%', hot: true },
      { label: 'Decades covered', value: '5', hint: '0.001 → 100' },
    ],
    view: () => row(
      table({ title: 'share of 10,000 draws per decade', sub: 'expected', cols: ['uniform', 'log-uniform'],
        rows: [['0.009%', '20%'], ['0.09%', '20%'], ['0.9%', '20%'], ['9%', '20%'], ['90%', '20%']],
        lead: (i) => ['0.001 – 0.01', '0.01 – 0.1', '0.1 – 1', '1 – 10', '10 – 100'][i],
        cellTone: (i, j) => (j === 1 ? 'keep' : i >= 3 ? 'a' : 'null'), caption: 'Uniform puts 90% of tries in the top decade and 9% in the next one.' }),
      col(codeBox(PY_LOG, 'python', 'log_scale.py'), output(OUT_LOG, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'null' : '') })),
    ),
  },
  {
    label: 'Halving',
    title: 'Successive halving: drop the losers early',
    kind: 'Step',
    body: [
      'Most settings in a search are clearly bad after a quick look. <strong>Successive halving</strong> uses that: score <em>many</em> candidates on a <em>small</em> part of the data, keep the best third, give the survivors three times as much data, and repeat.',
      'The run: 27 random candidates scored on 50 rows each, the best 9 on 150 rows, the best 3 on all 450. The winner is the same setting random search found (C ≈ 90.9, gamma ≈ 0.441, 0.924), but most of the work happened on small, cheap slices.',
      'In scikit-learn it is <code>HalvingGridSearchCV</code> and <code>HalvingRandomSearchCV</code>, still marked experimental, so you first import <code>enable_halving_search_cv</code>. The “resource” does not have to be rows: for a neural network it is usually <strong>epochs</strong>, which is the idea behind <strong>Hyperband</strong> and the pruners in Optuna and Ray Tune.',
    ],
    example: { title: 'The rounds (factor = 3)', steps: [
      'Round 1: 27 candidates × 50 rows. Keep the top 27 / 3 = 9.',
      'Round 2: 9 candidates × 150 rows (50 × 3). Keep the top 3.',
      'Round 3: 3 candidates × 450 rows (all of them). The best of these wins.',
      'Rows used: 27 × 50 + 9 × 150 + 3 × 450 = 4,050, vs 27 × 450 = 12,150 for a full random search of 27: one third of the work.',
    ] },
    note: { title: 'Watch out', text: 'Halving assumes that a setting that is bad on little data stays bad on more. That mostly holds, but not always: some settings (strong regularisation, small learning rates) start slow and finish well. Do not make the first round too small.' },
    plain: [
      { term: 'successive halving', means: 'Score many candidates cheaply, keep the best fraction, give them more resources, repeat.', everyday: 'A talent show: many acts in round 1, a few in the final.', ai: 'Cuts tuning cost a lot when most settings are clearly bad.' },
      { term: 'resource', means: 'What grows each round: number of rows, epochs, or trees.', everyday: 'More stage time for the acts that go through.', ai: 'For deep learning, usually epochs of training.' },
      { term: 'Hyperband', means: 'A method that runs successive halving several times with different starting sizes.', everyday: 'Running both a quick heat and a long heat, then comparing.', ai: 'Built into Optuna, Ray Tune and Keras Tuner.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Candidates', value: '27 → 9 → 3' },
      { label: 'Rows each', value: '50 → 150 → 450' },
      { label: 'Best CV score', value: '0.924', hot: true },
      { label: 'Work vs full search', value: '≈ 1 / 3' },
    ],
    view: () => row(
      table({ title: 'halving rounds', sub: 'factor 3', cols: ['candidates', 'rows each', 'row-fits'],
        rows: [[27, 50, '1,350'], [9, 150, '1,350'], [3, 450, '1,350'], ['', '', '4,050']],
        lead: (i) => (i < 3 ? `round ${i + 1}` : 'total'), cutAfter: 3,
        cellTone: (i, j) => (i === 2 && j === 0 ? 'keep' : i === 3 ? 'hot' : ''),
        caption: 'Each round costs the same; a full search of 27 on 450 rows would cost 12,150.' }),
      col(codeBox(PY_HALF, 'python', 'halving.py'), output(OUT_HALF, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Bayesian search',
    title: 'Bayesian search with Optuna: learn where to look',
    kind: 'Step',
    body: [
      'Grid and random search never learn: try 30 does not use what tries 1 to 29 found. <strong>Bayesian optimisation</strong> does. It builds a cheap guess of “score as a function of the settings” from the trials so far, and picks the next trial where that guess says a good score is likely.',
      '<strong>Optuna</strong> is the popular Python library for this. You write an <code>objective(trial)</code> function: ask the trial for values (<code>suggest_float</code>, <code>suggest_int</code>, <code>suggest_categorical</code>), train, return the score. Its default sampler, <strong>TPE</strong> (Tree-structured Parzen Estimator), splits past trials into good and bad ones and samples where good ones are dense.',
      'On the moons: best 0.918 after 5 trials (still random warm-up), 0.924 after 10, <strong>0.929</strong> after 40, at C ≈ 329, gamma ≈ 0.256. On a 2-knob problem that is a small gain over random search; its real value shows when each trial is expensive (a neural network that trains for an hour) and every saved trial counts.',
    ],
    example: { title: 'The objective, line by line', steps: [
      '<code>trial.suggest_float("C", 1e-2, 1e3, log=True)</code>: a C value, on a log scale (step 6).',
      'Train and score it: the mean of 5-fold cross-validation on the training rows only.',
      'Return the score; <code>direction="maximize"</code> tells Optuna bigger is better (use minimize for a loss).',
      '<code>TPESampler(seed=0)</code> fixes the random start, so the run can be repeated exactly.',
    ] },
    note: { title: 'In AI', text: 'Optuna adds pruning (stop a bad trial after a few epochs, like halving), runs trials in parallel, and saves studies to a database. Ray Tune and Weights & Biases sweeps offer the same ideas at cluster scale. The MLOps section comes back to tracking these experiments.' },
    plain: [
      { term: 'Bayesian optimisation', means: 'A search that models score vs settings from past trials to choose the next trial.', everyday: 'Looking for the best tea shop by going near the good ones you already found.', ai: 'Saves trials when each one is slow, e.g. training a network.' },
      { term: 'Optuna study / trial', means: 'A study is one search; each trial tries one setting and reports its score.', everyday: 'A study is the whole tasting; a trial is one cup.', ai: 'study.best_params gives the winner; study.trials the history.' },
      { term: 'TPE', means: 'Optuna’s default sampler: compares where good and bad trials fell and samples near the good.', everyday: 'Fishing where you caught the most, not where you caught none.', ai: 'Handles mixed knobs (numbers, choices) and many dimensions.' },
      { term: 'objective function', means: 'Your function that trains with the trial’s settings and returns one number.', everyday: 'The judge’s score card for each attempt.', ai: 'Return a validation score, never a test score.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Trials', value: '40' },
      { label: 'Best after 10', value: '0.924' },
      { label: 'Best after 40', value: '0.929', hot: true },
      { label: 'Best setting', value: 'C 329, γ 0.256' },
    ],
    view: () => row(
      lineChart({ w: 380, h: 280, cats: ['5', '10', '20', '40'], y: [0.9, 0.94], yStep: 0.01, xLabel: 'trials so far',
        title: 'Optuna: best CV score so far',
        series: [
          { name: 'Optuna', vals: [0.918, 0.924, 0.924, 0.929], tone: 'keep' },
          { name: 'grid (16)', vals: [0.92, 0.92, 0.92, 0.92], tone: 'a', dash: true, dy: 10 },
        ],
        caption: 'The dashed line is the grid’s best of 16 combinations, for reference.' }),
      col(codeBox(PY_OPT, 'python', 'optuna_search.py'), output(OUT_OPT, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Pipelines',
    title: 'Tune the whole pipeline, not just the model',
    kind: 'Step',
    body: [
      'Preprocessing has settings too, and it must be fitted <em>inside</em> each fold. If you scale all 569 rows first and then cross-validate, the scaler has seen the validation rows: a small leak. Put the steps in a <code>Pipeline</code> (Scikit-learn lesson) and tune the pipeline: each fold then fits the scaler on its own training part only.',
      'The breast-cancer data shows why it matters: 30 features on wildly different scales (one column reaches 2,501, another stays below 0.1). An RBF SVM measures distances, so the big columns drown the small ones. Tuned without scaling: <strong>0.923</strong>. Tuned as <code>StandardScaler → SVC</code>: <strong>0.979</strong>.',
      'To reach a knob inside a pipeline, write the step’s name, two underscores, and the knob: <code>svc__C</code>, <code>svc__gamma</code>. The same syntax tunes preprocessing choices, for example <code>"standardscaler": [StandardScaler(), "passthrough"]</code> lets the search decide whether to scale at all.',
    ],
    example: { title: 'Naming the knobs', steps: [
      '<code>make_pipeline(StandardScaler(), SVC())</code> names its steps from the class names, lower case: <code>standardscaler</code>, <code>svc</code>.',
      'Knob path: <code>step name</code> + <code>__</code> + <code>parameter</code> → <code>svc__C</code>.',
      'Best found: <code>svc__C = 10</code>, <code>svc__gamma = 0.01</code> → 0.979 accuracy (5-fold).',
      'Gain from scaling inside the search: 0.979 − 0.923 = about 5.6 points, or ~32 more of the 569 tumours classified right.',
    ] },
    note: { title: 'In AI', text: 'The same rule holds for text and LLM pipelines: a vocabulary, an embedding normaliser or a retrieval index built on all the data before splitting leaks into evaluation. Build every learned step inside the training part of each split.' },
    plain: [
      { term: 'Pipeline', means: 'A chain of preprocessing steps and a model that is fit and scored as one object.', everyday: 'A washing machine program: wash, rinse, spin, always in order.', ai: 'Prevents leakage and makes tuning preprocessing possible.' },
      { term: 'step__param', means: 'scikit-learn’s way to name a setting inside a pipeline step.', everyday: 'An address: building name, then flat number.', ai: 'Used in every param_grid that tunes a pipeline.' },
      { term: 'StandardScaler', means: 'Shifts and scales each column to mean 0 and standard deviation 1.', everyday: 'Converting kg and grams to the same unit before comparing.', ai: 'Needed for distance and gradient based models: SVM, k-NN, neural nets.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Data', value: '569 × 30', hint: 'breast cancer' },
      { label: 'No scaling', value: '0.923' },
      { label: 'Pipeline', value: '0.979', hot: true },
      { label: 'Best', value: 'svc__C 10, svc__gamma 0.01' },
    ],
    view: () => row(
      col(
        table({ title: 'one fold, done right', cols: ['fit on', 'applied to'],
          rows: [['train part', 'train + validation part'], ['train part (scaled)', '—'], ['—', 'validation part (scaled)']],
          lead: (i) => ['scaler.fit', 'svc.fit', 'score'][i], cellTone: (i, j) => (j === 0 && i < 2 ? 'keep' : '') }),
        callout('The scaler never sees the validation rows while it learns its means and spreads.', 'keep'),
      ),
      col(codeBox(PY_PIPE, 'python', 'pipeline_search.py'), output(OUT_PIPE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'null' : '') })),
    ),
  },
  {
    label: 'Nested CV',
    title: 'Nested cross-validation: an honest score for the tuning itself',
    kind: 'Step',
    body: [
      '<code>search.best_score_</code> is the best of 16 cross-validation scores, so it has a little of the step 3 optimism in it: the search chose it <em>because</em> it was high. To estimate how well “grid search + SVM” works as a whole procedure, wrap the search in a second, outer cross-validation: <strong>nested CV</strong>.',
      'Each outer fold runs a complete grid search on its 4 / 5 of the training rows and scores the winner on the 1 / 5 it never saw. Result: <strong>0.911 ± 0.035</strong>, slightly below the picked 0.920, as expected. The ± tells you how much the score moves from fold to fold.',
      'Then the end: refit the chosen setting on all training rows (GridSearchCV already did, as <code>best_estimator_</code>) and score the test set <strong>once</strong>: 0.873. That is within the spread you would expect from 150 rows (one row = 0.67 points; the outer folds ranged about ±3.5 points). You report it and stop; going back to tune again would turn the test set into a validation set.',
    ],
    example: { title: 'How many fits?', steps: [
      'Inner: 16 combinations × 5 folds = 80 fits, + 1 refit = 81 per outer fold.',
      'Outer: 5 folds × 81 = 405 fits for one honest number.',
      'Expensive, so use nested CV to <em>report</em> or to compare whole procedures (SVM search vs forest search), not inside every experiment.',
      'Summary: picked 0.920 → nested 0.911 ± 0.035 → test once 0.873.',
    ] },
    note: { title: 'Watch out', text: 'A test score below the CV score is not a reason to keep tuning. With a small test set it moves a lot by chance. If you need a more precise final number, you need more test data, not more looks at the same rows.' },
    plain: [
      { term: 'nested cross-validation', means: 'An outer CV loop that scores a whole tuning procedure run inside each outer fold.', everyday: 'Judging a hiring process by how its hires do, not by the interview scores.', ai: 'The honest number when a paper or report says “tuned model scores X”.' },
      { term: 'best_score_', means: 'The mean CV score of the best setting a search found; slightly optimistic.', everyday: 'Your best practice lap, not your race time.', ai: 'Good for choosing; not a final report.' },
      { term: 'refit', means: 'Train the chosen setting again on all training rows before the test.', everyday: 'After choosing a recipe on small test batches, cook the full pot.', ai: 'GridSearchCV(refit=True) does it by default.' },
    ],
    lines: part(12),
    facts: [
      { label: 'Picked score', value: '0.920' },
      { label: 'Nested CV', value: '0.911 ± 0.035', hot: true },
      { label: 'Test, once', value: '0.873', hint: '150 rows' },
      { label: 'Fits', value: '405' },
    ],
    view: () => row(
      table({ title: 'nested CV', sub: 'outer 5 folds × inner grid search', cols: ['inner (on 360 rows)', 'outer score on'],
        rows: [1, 2, 3, 4, 5].map((k) => ['grid search, 80 fits', `fold ${k} (90 rows)`]),
        lead: (i) => `outer ${i + 1}`, colTone: (j) => (j === 1 ? 'keep' : ''),
        caption: 'Every outer score comes from rows its own search never touched.' }),
      col(codeBox(PY_NEST, 'python', 'nested.py'), output(OUT_NEST, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'In deep learning',
    title: 'The knobs that matter in deep learning and LLM apps',
    kind: 'Why it matters',
    body: [
      'Neural networks (the next section) have more knobs and each trial costs more, so order matters. The <strong>learning rate</strong> comes first: Goodfellow, Bengio and Courville’s <em>Deep Learning</em> book calls it perhaps the most important hyperparameter. Then batch size, number of epochs (usually decided by <strong>early stopping</strong>: stop when the validation loss stops improving), weight decay and dropout, then the size of the network.',
      'When you <strong>fine-tune</strong> a pre-trained model, the ranges are well known and much smaller than when training from scratch: BERT’s authors tried learning rates of 5e-5, 3e-5 and 2e-5, batch sizes 16 and 32, for 2 to 4 epochs. LoRA fine-tuning of LLMs typically uses higher rates (around 1e-4 to 2e-4) and a rank r between 8 and 64; the QLoRA paper used 2e-4 for its smaller models.',
      'Even with no training at all, an LLM app has knobs: <strong>temperature</strong> and <strong>top_p</strong> (how random the next word is), <strong>max_tokens</strong>, the prompt wording, how many retrieved chunks to include. Tune them exactly as in this lesson: an eval set (Model Evaluation lesson) as the validation data, a held-back set for the final check, and never pick by the examples you report on.',
    ],
    example: { title: 'A tuning order for a small neural network', steps: [
      'Fix a reasonable network size and batch size (e.g. 32). Sweep the learning rate on a log scale: 1e-4, 3e-4, 1e-3, 3e-3, 1e-2.',
      'Turn on early stopping on the validation loss, so epochs choose themselves.',
      'If it overfits (train loss ≪ validation loss), add weight decay or dropout and search their strength.',
      'Only then try a bigger or smaller network, with Optuna and pruning if each trial is slow.',
    ] },
    note: { title: 'In AI', text: 'These ranges are starting points from papers and library defaults, not laws. A short learning-rate sweep on your own data beats any number from a blog. The Fine-Tuning lesson (section 08) and MLOps (section 15) return to this with real runs.' },
    plain: [
      { term: 'learning rate', means: 'How big a step gradient descent takes each update (Optimization lesson).', everyday: 'Stride length when walking down a hill in fog.', ai: 'Too high: loss explodes. Too low: training crawls. Tune it first.' },
      { term: 'early stopping', means: 'Stop training when the validation score has not improved for a few epochs.', everyday: 'Taking the cake out when the skewer comes out clean, not at a fixed time.', ai: 'Decides the number of epochs automatically and limits overfitting.' },
      { term: 'LoRA rank (r)', means: 'The size of the small add-on matrices trained in LoRA fine-tuning.', everyday: 'How many adjustment screws you give yourself on a big machine.', ai: 'Bigger r = more capacity, more memory; 8–64 is common.' },
      { term: 'temperature / top_p', means: 'Settings that control how random an LLM’s word choices are.', everyday: 'A strict recipe follower (low) vs an improvising cook (high).', ai: 'Low for facts and code, higher for brainstorming; check on your eval set.' },
    ],
    facts: [
      { label: 'Tune first', value: 'learning rate', hot: true },
      { label: 'BERT fine-tune', value: '2e-5 … 5e-5', hint: '2–4 epochs' },
      { label: 'LoRA', value: '≈ 1e-4 … 2e-4', hint: 'r 8–64' },
      { label: 'LLM app', value: 'temperature, top_p', hint: 'tuned on an eval set' },
    ],
    view: () => row(
      table({ title: 'common starting points', sub: 'from papers and library defaults', cols: ['knob', 'typical start', 'scale'],
        rows: [
          ['learning rate (Adam)', '1e-3', 'log'],
          ['learning rate (full fine-tune)', '2e-5 … 5e-5', 'log'],
          ['learning rate (LoRA)', '1e-4 … 2e-4', 'log'],
          ['batch size', '16 · 32 · 64', 'powers of 2'],
          ['weight decay (AdamW)', '0.01', 'log'],
          ['dropout', '0.0 … 0.3', 'linear'],
          ['temperature (LLM call)', '0 … 1', 'linear'],
        ],
        lead: (i) => ['net', 'BERT', 'LLM', 'net', 'net', 'net', 'app'][i],
        cellTone: (i, j) => (i === 0 && j === 1 ? 'hot' : j === 2 ? 'keep' : '') }),
      col(
        callout('Same method everywhere: a validation set (or eval set) chooses, a held-back set reports, once.', 'keep'),
        callout('Order: learning rate → early stopping → regularisation → network size.'),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about tuning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'The questions that catch people most often are 2, 7 and 8: they are all about the same idea, that every score you choose by is used up and stops being an honest estimate.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: '“I tuned on the test set” is the most common red flag in take-home tasks. Say out loud which data you tuned on and which data you scored on once, and interviewers relax.' },
    view: () => row(col(...HP_QA.slice(0, 5)), col(...HP_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (part 13 of the code panel); the solutions run on their own, from the same moons split as step 1.',
      'Exercise 5 is the one to remember: on pure noise, choosing columns before cross-validation scores 0.87, and the honest pipeline scores 0.48, a coin flip.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Write the code yourself; the solutions are short.',
      'Compare with the output line for that exercise.',
      'Change one thing (the range, the number of tries, the seed) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Rewrite exercise 3 with Optuna, 20 trials, and compare its best CV score with the random search. Then wrap exercise 1 in nested CV and see how far the honest score drops below the picked one.' },
    lines: part(13),
    view: () => row(
      col(...HP_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 2 || i === 10 ? 'keep' : i === 9 ? 'drop' : '') })),
    ),
  },
  ],
};
