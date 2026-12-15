// 05 · Regression & Classification: a line y = wx + b, residuals and MSE,
// the best line by hand, the same line by gradient descent, many features,
// polynomial regression, Ridge / Lasso, the sigmoid and logistic regression,
// log loss, threshold and decision boundary, softmax for many classes (and
// for an LLM's next token). Also: ten interview questions with model answers
// and five practice exercises with checked answers.
//
// Two small datasets are used throughout: 5 cars (speed → stopping distance,
// plus 5 more on a wet road) for regression, and 12 shop visitors (minutes,
// pages → bought or not) for classification. Drawn as flat 2D diagrams: the
// data as real tables, lines and curves on a coordinate plane, each step with
// its code and the exact output. Every snippet below was run in order, in one
// Python session (like notebook cells), by Python 3.11 with NumPy 1.25 and
// scikit-learn 1.3.0 (run, not typed).

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, bar, callout, code as codeBox, col, fn, graph, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
type XY = [number, number];
const SPEED = [20, 40, 60, 80, 100];
const DIST = [10, 22, 36, 55, 75];
const WET_DIST = [14, 30, 49, 73, 99];
const GUESS = SPEED.map((s) => 0.8 * s - 8); // 8, 24, 40, 56, 72
const MINUTES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14];
const PAGES = [1, 2, 1, 4, 6, 3, 5, 7, 4, 8, 7, 9];
const BOUGHT = [0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1];
/** Real outputs of step 9: P(true answer) and −log of it, per visitor. */
const P_TRUE = [0.97, 0.95, 0.92, 0.87, 0.2, 0.71, 0.59, 0.53, 0.34, 0.76, 0.9, 0.96];
const NLL = [0.03, 0.05, 0.09, 0.14, 1.62, 0.35, 0.52, 0.63, 1.07, 0.27, 0.11, 0.04];

const m = (n: number | string) => String(n).replace('-', '−');
const sig = (z: number) => 1 / (1 + Math.exp(-z));
const boughtTone = (b: number): Tone => (b === 1 ? 'keep' : 'drop');

// ---------------------------------------------------------------- snippets (run in this order)
const S01 = `import numpy as np
speed = np.array([20, 40, 60, 80, 100])  # km/h
dist = np.array([10, 22, 36, 55, 75])    # metres

w, b = 0.8, -8          # a first guess
pred = w * speed + b
print(pred)
print(w * 70 + b)       # a new car at 70 km/h`;
const OUT01 = `[ 8. 24. 40. 56. 72.]
48.0`;

const S02 = `resid = dist - pred     # actual − predicted
print(resid)
print(resid ** 2)
print(np.mean(resid ** 2))   # MSE`;
const OUT02 = `[ 2. -2. -4. -1.  3.]
[ 4.  4. 16.  1.  9.]
6.8`;

const S03 = `dx = speed - speed.mean()    # mean speed: 60
dy = dist - dist.mean()      # mean dist: 39.6
print(np.sum(dx * dy), np.sum(dx ** 2))
w = np.sum(dx * dy) / np.sum(dx ** 2)
b = dist.mean() - w * speed.mean()
print(round(w, 3), round(b, 2))
print(round(np.mean((dist - (w * speed + b)) ** 2), 2))

from sklearn.linear_model import LinearRegression
lin = LinearRegression().fit(speed.reshape(-1, 1), dist)
print(lin.coef_, lin.intercept_.round(2))`;
const OUT03 = `3260.0 4000.0
0.815 -9.3
6.46
[0.815] -9.3`;

const S04 = `x = speed / 100          # 0.2 … 1.0: an easy scale
w, b, lr = 0.0, 0.0, 0.5
for step in range(301):
    err = (w * x + b) - dist
    if step in (0, 1, 2, 5, 10, 50, 100, 300):
        print(step, round(w, 2), round(b, 2),
              round(np.mean(err ** 2), 2))
    w -= lr * 2 * np.mean(err * x)   # dMSE/dw
    b -= lr * 2 * np.mean(err)       # dMSE/db`;
const OUT04 = `0 0.0 0.0 2106.0
1 30.28 39.6 546.42
2 23.48 21.43 292.46
5 35.49 20.35 179.95
10 47.24 12.52 101.97
50 78.34 -7.29 7.27
100 81.34 -9.2 6.46
300 81.5 -9.3 6.46`;

const S05 = `speed2 = np.array([20, 40, 60, 80, 100] * 2)
wet = np.array([0] * 5 + [1] * 5)     # 1 = wet road
dist2 = np.array([10, 22, 36, 55, 75,
                  14, 30, 49, 73, 99])
X = np.column_stack([speed2, wet])
multi = LinearRegression().fit(X, dist2)
print(multi.coef_.round(2), multi.intercept_.round(2))
print(multi.predict([[70, 0], [70, 1]]).round(1))`;
const OUT05 = `[ 0.94 13.4 ] -16.8
[49.  62.4]`;

const S06 = `X_sq = np.column_stack([speed, speed ** 2])
poly = LinearRegression().fit(X_sq, dist)
print(poly.coef_.round(5), poly.intercept_.round(2))
pred2 = poly.predict(X_sq)
print(pred2.round(1))
print(round(np.mean((dist - pred2) ** 2), 2))`;
const OUT06 = `[0.365   0.00375] 1.2
[10.  21.8 36.6 54.4 75.2]
0.16`;

const S07 = `from sklearn.linear_model import Ridge, Lasso
plate = np.array([3, 7, 1, 8, 2, 9, 4, 6, 0, 5])
X3 = np.column_stack([speed2, wet, plate])
for m in [LinearRegression(), Ridge(alpha=1),
          Lasso(alpha=1)]:
    m.fit(X3, dist2)
    print(type(m).__name__, m.coef_.round(2))`;
const OUT07 = `LinearRegression [ 0.93 13.52 -0.19]
Ridge [ 0.94  9.62 -0.11]
Lasso [ 0.94  9.4  -0.  ]`;

const S08 = `minutes = np.array([1, 2, 3, 4, 5, 6,
                    7, 8, 9, 10, 12, 14])
bought = np.array([0, 0, 0, 0, 1, 0,
                   0, 1, 0, 1, 1, 1])
M = minutes.reshape(-1, 1)
line = LinearRegression().fit(M, bought)
print(line.predict([[0], [30]]).round(2))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))
print(sigmoid(np.array([-4, 0, 4])).round(3))

from sklearn.linear_model import LogisticRegression
clf = LogisticRegression().fit(M, bought)
print(clf.coef_.round(3), clf.intercept_.round(3))
print(clf.predict_proba([[3], [8], [14]]).round(2))`;
const OUT08 = `[-0.16  2.41]
[0.018 0.5   0.982]
[[0.51]] [-3.944]
[[0.92 0.08]
 [0.47 0.53]
 [0.04 0.96]]`;

const S09 = `p = clf.predict_proba(M)[:, 1]         # P(bought)
p_true = np.where(bought == 1, p, 1 - p)
print(p_true.round(2))
print((-np.log(p_true)).round(2))
print(round(np.mean(-np.log(p_true)), 3))

from sklearn.metrics import log_loss
print(round(log_loss(bought, p), 3))`;
const OUT09 = `[0.97 0.95 0.92 0.87 0.2  0.71 0.59 0.53 0.34 0.76 0.9  0.96]
[0.03 0.05 0.09 0.14 1.62 0.35 0.52 0.63 1.07 0.27 0.11 0.04]
0.409
0.409`;

const S10 = `for cut in [0.5, 0.15]:
    guess = (p >= cut).astype(int)
    print(cut, guess, round((guess == bought).mean(), 2))

pages = np.array([1, 2, 1, 4, 6, 3,
                  5, 7, 4, 8, 7, 9])
X2 = np.column_stack([minutes, pages])
clf2 = LogisticRegression().fit(X2, bought)
print(clf2.coef_.round(3), clf2.intercept_.round(3))
print(clf2.predict_proba([[6, 5]])[:, 1].round(2))`;
const OUT10 = `0.5 [0 0 0 0 0 0 0 1 1 1 1 1] 0.83
0.15 [0 0 0 0 1 1 1 1 1 1 1 1] 0.75
[[0.075 1.285]] [-7.607]
[0.32]`;

const S11 = `outcome = np.array([0, 0, 0, 1, 2, 1,   # 0 left
                    1, 2, 1, 2, 2, 2])  # 1 cart, 2 bought
clf3 = LogisticRegression().fit(X2, outcome)
z = clf3.decision_function([[6, 5]])[0]  # 3 scores
print(z.round(2))
e = np.exp(z)
print((e / e.sum()).round(3))            # softmax
print(clf3.predict_proba([[6, 5]]).round(3))
print(round(-np.log(e[1] / e.sum()), 3)) # true: cart`;
const OUT11 = `[-2.21  1.41  0.79]
[0.017 0.639 0.344]
[[0.017 0.639 0.344]]
0.448`;

// Added later: practice solutions, each run on its own (Python 3.13, NumPy 2.5.5, scikit-learn 1.10.0).
const S12 = `# P1. predict and a residual by hand
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
speed = np.array([20, 40, 60, 80, 100])
dist = np.array([10, 22, 36, 55, 75])
w, b = 0.815, -9.3
print("P1 at 70 km/h:", round(w * 70 + b, 2), "| residual at 60:", round(36 - (w * 60 + b), 2))

# P2. one outlier pulls a least-squares line
bad = dist.copy(); bad[-1] = 150              # a typo: 150 m, not 75
for name, y in [("clean", dist), ("outlier", bad)]:
    m = LinearRegression().fit(speed.reshape(-1, 1), y)
    print("P2", name, "slope", round(m.coef_[0], 3), "intercept", round(m.intercept_, 1))

# P3. a logistic prediction by hand
z = 0.51 * 8 - 3.944
print("P3 z", round(z, 3), "p", round(1 / (1 + np.exp(-z)), 3))

# P4. odds: what one more minute does
minutes = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14])
bought = np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1])
clf = LogisticRegression().fit(minutes.reshape(-1, 1), bought)
print("P4 odds multiply by", round(float(np.exp(clf.coef_[0, 0])), 3), "per extra minute")

# P5. Ridge shrinks weights as alpha grows
speed2 = np.array([20, 40, 60, 80, 100] * 2)
wet = np.array([0] * 5 + [1] * 5)
dist2 = np.array([10, 22, 36, 55, 75, 14, 30, 49, 73, 99])
X = np.column_stack([speed2, wet])
for a in [0.01, 1, 10, 100]:
    print("P5 alpha", a, "weights", Ridge(alpha=a).fit(X, dist2).coef_.round(2))`;
const OUT12 = `P1 at 70 km/h: 47.75 | residual at 60: -3.6
P2 clean slope 0.815 intercept -9.3
P2 outlier slope 1.565 intercept -39.3
P3 z 0.136 p 0.534
P4 odds multiply by 1.666 per extra minute
P5 alpha 0.01 weights [ 0.94 13.35]
P5 alpha 1 weights [0.94 9.57]
P5 alpha 10 weights [0.94 2.68]
P5 alpha 100 weights [0.93 0.33]`;

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const RC_QA = [
  card('1. What is linear regression? What do w and b mean?', 'It predicts a number as a weighted sum: y = w·x + b, with w and b chosen to make the squared error smallest. For the cars, w = 0.815: each extra km/h adds about 0.8 m of stopping distance; b = −9.3 is where the line crosses 0 (step 3).'),
  card('2. Why square the errors (MSE)?', 'Plain residuals cancel out (+2 and −2 sum to 0). Squares are always positive, punish big misses more, and give a smooth slope for gradient descent. The cost: outliers pull hard (practice 2: one typo moved the slope from 0.815 to 1.565). MAE or Huber loss are more robust.'),
  card('3. Closed form or gradient descent?', 'For linear regression a formula gives the exact best line (step 3). Gradient descent reaches the same MSE, 6.46, by steps (step 4), and it scales to millions of rows and to models with no formula, such as neural networks.'),
  card('4. What does linear regression assume?', 'A straight-line relation between features and target, independent errors with similar spread everywhere, and features that are not near-copies of each other (multicollinearity makes weights unstable). Check with a residual plot: residuals should look like random noise.'),
  card('5. Is polynomial regression still linear?', 'Yes: it is linear in the weights; you add new columns such as speed². It fit the cars almost perfectly (MSE 0.16, step 6), but a high degree overfits, so pick the degree by validation.'),
  card('6. Ridge vs Lasso?', 'Both add a penalty on weight size. Ridge (L2) shrinks all weights smoothly; Lasso (L1) can push useless ones to exactly 0, so it also selects features (the plate number went to −0.0, step 7). alpha sets the strength; scale features first.'),
  card('7. Why not use linear regression for yes/no?', 'Its output is not a probability: it predicted −0.16 and 2.41 for the shop visitors (step 8). Logistic regression passes the weighted sum through a sigmoid, so the output is always between 0 and 1.'),
  card('8. How do you read a logistic regression weight?', 'It changes the log-odds. exp(weight) is the odds multiplier: exp(0.51) = 1.67, so each extra minute on the site multiplies the odds of buying by about 1.67 (practice 4).'),
  card('9. Why log loss instead of MSE for classification?', 'It punishes confident wrong answers hard (−log 0.2 = 1.62 for the buyer the model gave 0.2, step 9), it matches the maths of probabilities, and with a sigmoid it gives a convex loss with one minimum.'),
  card('10. How does it handle more than two classes?', 'One score per class, then softmax turns the scores into probabilities that sum to 1 (0.017, 0.639, 0.344, step 11), trained with cross-entropy. An LLM does exactly this over its whole vocabulary for the next token.'),
];

const RC_PRACTICE = [
  card('1. Predict by hand', 'With w = 0.815 and b = −9.3, predict the stopping distance at 70 km/h, and the residual of the car at 60 km/h (actual 36 m).'),
  card('2. One outlier', 'Change the last car’s distance from 75 m to 150 m (a typo) and refit. What happens to the slope? Which loss would be less upset?'),
  card('3. A logistic prediction by hand', 'Weight 0.51, intercept −3.944. A visitor stays 8 minutes. Compute z, then the probability of buying.'),
  card('4. Odds per minute', 'Fit logistic regression on minutes → bought and compute exp(weight). Say in words what it means.'),
  card('5. Ridge strength', 'Fit Ridge on speed and wet with alpha 0.01, 1, 10, 100. Which weight shrinks fastest, and why does speed’s weight barely move?'),
  card('6. Say it out loud', 'Explain to a friend why we use the sigmoid and log loss for “will they buy?” instead of a straight line and MSE.', 'keep'),
];

// ---------------------------------------------------------------- code panel
// The whole program is the 11 snippets in order, each under a heading, then
// the practice solutions.
const PARTS: [string, string][] = [
  ['# 1. a line: y = w * x + b', S01],
  ['# 2. residuals and the MSE', S02],
  ['# 3. the best line, by hand', S03],
  ['# 4. the same line by gradient descent', S04],
  ['# 5. many features', S05],
  ['# 6. a curve: add speed ** 2', S06],
  ['# 7. Ridge and Lasso', S07],
  ['# 8. classes: the sigmoid, logistic regression', S08],
  ['# 9. log loss (cross-entropy)', S09],
  ['# 10. threshold and decision boundary', S10],
  ['# 11. many classes: softmax', S11],
  ['# 12. practice: solutions (each runs on its own)', S12],
];
const code = PARTS.map(([h, s]) => `${h}\n${s}`).join('\n\n');
const part = (k: number) => span(code, PARTS[k - 1][0], PARTS[k - 1][1].split('\n').pop());

// ---------------------------------------------------------------- views
/** Speed (→) vs stopping distance (↑). */
const carPlane = (o: Partial<Parameters<typeof plane>[0]>) => plane({
  x: [0, 120], y: [0, 100], unit: 2.2, unitY: 2.3, step: 20, stepY: 20, padL: 26, ...o,
});
const carDots = (tone: Tone = 'a') => SPEED.map((s, i) => ({ at: [s, DIST[i]] as XY, tone }));
const lineXY = (w: number, b: number, a = 0, z = 110): XY[] => [[a, w * a + b], [z, w * z + b]];

/** Minutes (→) vs pages (↑) for the 12 visitors. */
const shopPlane = (o: Partial<Parameters<typeof plane>[0]>) => plane({
  x: [0, 15], y: [0, 10], unit: 20, unitY: 21, step: 3, stepY: 2, padL: 22, ...o,
});

/** A row of boxes joined by arrows: a flow. */
const chain = (items: { label: string; w: number; tone?: Tone }[], title?: string, gap = 36) => {
  let x = 8;
  const nodes = items.map((it, k) => {
    const n = { id: `n${k}`, x: x + it.w / 2, y: 22, box: it.w, label: it.label, tone: it.tone };
    x += it.w + gap;
    return n;
  });
  return graph({ title, nodes, w: x - gap + 8, h: 44, edges: nodes.slice(1).map((n, k) => ({ from: nodes[k].id, to: n.id, dir: true })) });
};

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '05-regression-classification',
  code,
  factsTitle: 'The model',
  factsFoot: 'Regression predicts a number with a line or curve. Classification turns a score into a probability, then into a class.',
  steps: [
  {
    label: 'A line',
    title: 'Regression: draw a line, read off a number',
    kind: 'Concept',
    body: [
      '<strong>Regression</strong> means predicting a <strong>number</strong>. Our task: how many metres does a car need to stop at a given speed? We have 5 measured cars (the table).',
      'The simplest model is a straight line: <code>y = w·x + b</code>. Here <code>x</code> is the speed, <code>y</code> the distance. The <strong>weight</strong> <code>w</code> is the slope (metres added per extra km/h); the <strong>bias</strong> <code>b</code> is where the line crosses the y axis.',
      'Learning means finding good <code>w</code> and <code>b</code>. Start with a guess: <code>w = 0.8</code>, <code>b = −8</code>. The line already passes close to every point, and it can answer for speeds nobody measured, like 70 km/h.',
    ],
    example: { title: 'Predict with the guess', steps: [
      'Car at 20 km/h: 0.8 × 20 − 8 = 16 − 8 = <strong>8</strong> m (real: 10).',
      'Car at 100 km/h: 0.8 × 100 − 8 = <strong>72</strong> m (real: 75).',
      'New car at 70 km/h: 0.8 × 70 − 8 = 56 − 8 = <strong>48</strong> m: a prediction for a speed not in the data.',
    ] },
    note: { title: 'In AI', text: 'This line is one artificial neuron without the squashing: weights times inputs, plus a bias. A neural network stacks millions of them.' },
    plain: [
      { term: 'regression', means: 'Predicting a number on a scale, not a category.', everyday: 'Guessing how long the bus ride will take: 23 minutes.', ai: 'House prices, delivery times, how many tokens a reply will use.' },
      { term: 'y = w·x + b', means: 'A straight line: x goes in, is multiplied by w (the slope) and b is added. y comes out.', everyday: 'A taxi fare: 2 per km (w) plus 3 to start (b).', ai: 'Every layer of a neural network computes this, with many x’s at once.' },
      { term: 'weight w / bias b', means: 'w: how much y changes when x goes up by 1. b: the value of y when x is 0.', everyday: 'w = 0.8: each extra km/h adds 0.8 m of braking.', ai: '“Training a model” means setting its weights and biases.' },
      { term: 'prediction ŷ (“y-hat”)', means: 'The model’s answer for one input; the hat marks “predicted”, y alone is the real value.', everyday: 'The weather app says 21° (ŷ); the thermometer later says 19° (y).', ai: 'Loss functions compare ŷ with y.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Cars', value: '5' },
      { label: 'Guess', value: 'w 0.8 · b −8' },
      { label: '70 km/h →', value: '48 m', hot: true },
    ],
    view: () => row(
      table({ title: 'cars (dry road)', sub: '5 rows', cols: ['speed', 'dist', 'ŷ'], types: ['km/h', 'm', 'guess'],
        rows: SPEED.map((s, i) => [s, DIST[i], GUESS[i]]), colTone: (j) => (j === 2 ? 'hot' : ''), wave: true,
        caption: 'ŷ = 0.8 × speed − 8' }),
      carPlane({ title: 'speed (→) vs metres to stop (↑)',
        paths: [{ pts: lineXY(0.8, -8, 10, 110), tone: 'hot' }],
        points: [...carDots(), { at: [70, 48], tone: 'hot', label: '70 → 48', side: 'left' }],
        caption: 'Amber: real cars. Line: the guess.' }),
      col(
        codeBox(S01, 'python', 'line.py'),
        output(OUT01, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Residuals + MSE',
    title: 'How wrong is the line? Residuals and the MSE',
    kind: 'Step',
    body: [
      'A <strong>residual</strong> is the miss for one row: real value minus predicted, <code>y − ŷ</code>. Positive means the line is too low, negative too high. The <strong>residual plot</strong> draws each miss as a stick up or down from 0.',
      'To get one score for the whole line, square each residual and take the average: the <strong>mean squared error</strong>, MSE. Squaring makes every miss positive (so +2 and −2 do not cancel) and punishes big misses much more than small ones.',
      'Our guess scores <strong>MSE = 6.8</strong>. A better line has a smaller MSE; a perfect one has 0. This one number is the <strong>loss</strong> that training makes small.',
    ],
    example: { steps: [
      'Residuals: 10 − 8 = 2, 22 − 24 = −2, 36 − 40 = −4, 55 − 56 = −1, 75 − 72 = 3.',
      'Squared: 4, 4, 16, 1, 9. The −4 miss costs 16: four times a miss of 2.',
      'MSE = (4 + 4 + 16 + 1 + 9) ÷ 5 = 34 ÷ 5 = <strong>6.8</strong>.',
    ] },
    note: { title: 'In AI', text: 'MSE is the standard loss for any model that outputs numbers. The Model Evaluation lesson adds others (MAE, R²) for reporting results.' },
    plain: [
      { term: 'residual (y − ŷ)', means: 'Real value minus predicted value for one row: the size and direction of the miss.', everyday: 'You guessed 8 sweets in the jar, there were 10: residual +2.', ai: 'Plotting residuals shows where a model is wrong (step 6).' },
      { term: 'squared (²)', means: 'A number times itself: (−4)² = 16. It is never negative.', everyday: 'Missing by 4 m hurts more than twice as much as missing by 2 m.', ai: 'Squared errors make big mistakes dominate the loss.' },
      { term: 'MSE (mean squared error)', means: 'The average of all squared residuals: one score for the whole model.', everyday: 'A golfer’s average of (distance from hole)² over 5 shots.', ai: 'The loss most regression models are trained to make small.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Residuals', value: '2, −2, −4, −1, 3' },
      { label: 'Biggest miss', value: '−4', hint: 'at 60 km/h' },
      { label: 'MSE', value: '6.8', hot: true },
    ],
    view: () => {
      const res = DIST.map((d, i) => d - GUESS[i]);
      return row(
        plane({ x: [0, 120], y: [-5, 5], unit: 2.2, unitY: 26, step: 20, stepY: 1, padL: 26, title: 'residual plot: y − ŷ per car',
          paths: SPEED.map((s, i) => ({ pts: [[s, 0], [s, res[i]]] as XY[], tone: (res[i] > 0 ? 'keep' : 'b') as Tone })),
          points: SPEED.map((s, i) => ({ at: [s, res[i]] as XY, tone: (res[i] > 0 ? 'keep' : 'hot') as Tone, label: m(res[i] > 0 ? `+${res[i]}` : res[i]), side: (res[i] > 0 ? 'above' : 'below') as 'above' | 'below' })),
          caption: 'Above 0: the line was too low. Below 0: too high.' }),
        table({ title: 'residuals', cols: ['y', 'ŷ', 'y − ŷ', '(y − ŷ)²'],
          rows: [...DIST.map((d, i) => [d, GUESS[i], m(res[i]), res[i] ** 2]), ['', '', 'mean', 6.8]],
          rowTone: (i) => (i === 5 ? 'hot' : ''), cellTone: (i, j) => (j === 2 && i < 5 ? (res[i] > 0 ? 'keep' : 'b') : ''),
          caption: 'Mean of the last column = MSE.' }),
        col(
          codeBox(S02, 'python', 'mse.py'),
          output(OUT02, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') }),
        ),
      );
    },
  },
  {
    label: 'Best line',
    title: 'The best line, by hand',
    kind: 'Step',
    body: [
      'For one feature there is a formula for the line with the <strong>lowest possible MSE</strong> (it comes from setting the slope of the MSE to zero, as in the Calculus lesson). First centre the data: subtract the mean speed (60) and the mean distance (39.6).',
      'Then <code>w = Σ(dx·dy) ÷ Σ(dx²)</code> and <code>b = ȳ − w·x̄</code>. In words: how much speed and distance move together, divided by how much speed moves on its own.',
      'We get <code>w = 0.815</code>, <code>b = −9.3</code>, and MSE drops from 6.8 to <strong>6.46</strong>. scikit-learn’s <code>LinearRegression</code> finds exactly the same numbers; it solves the general form of this formula (the <strong>normal equation</strong>) for any number of features.',
    ],
    example: { steps: [
      'dx = −40, −20, 0, 20, 40 and dy = −29.6, −17.6, −3.6, 15.4, 35.4.',
      'Σ(dx·dy) = 1184 + 352 + 0 + 308 + 1416 = <strong>3260</strong>; Σ(dx²) = 1600 + 400 + 0 + 400 + 1600 = <strong>4000</strong>.',
      'w = 3260 ÷ 4000 = <strong>0.815</strong> m per km/h.',
      'b = 39.6 − 0.815 × 60 = 39.6 − 48.9 = <strong>−9.3</strong>. (A negative distance at 0 km/h is a hint the data is curved: step 6.)',
    ] },
    note: { title: 'Why not always the formula?', text: 'It needs all the data at once and gets slow with many features. Neural networks have no such formula at all, so they use gradient descent (next step).' },
    plain: [
      { term: 'mean x̄, ȳ (“x-bar”)', means: 'The average: add all values, divide by how many. The bar on top means “mean of”.', everyday: 'Speeds 20, 40, 60, 80, 100: x̄ = 300 ÷ 5 = 60.', ai: 'Centring data on its mean is a standard preprocessing step.' },
      { term: 'Σ (sigma)', means: 'Greek capital S: “add up this for every row”.', everyday: 'Σ of your receipts = what you spent this week.', ai: 'Most loss formulas are a Σ over the training rows.' },
      { term: 'normal equation', means: 'A formula that gives the lowest-MSE weights in one go, with no trial steps.', everyday: 'Looking up the answer in a table instead of guessing and checking.', ai: 'Used for small linear models; big models use gradient descent.' },
      { term: 'coef_ / intercept_', means: 'scikit-learn’s names for the learned w (one per feature) and b.', everyday: 'The two numbers on the taxi’s fare sticker.', ai: 'Reading them tells you what the model learned.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Σ dx·dy', value: '3260' },
      { label: 'Σ dx²', value: '4000' },
      { label: 'Best line', value: 'w 0.815 · b −9.3', hot: true },
      { label: 'MSE', value: '6.8 → 6.46' },
    ],
    view: () => {
      const dx = SPEED.map((s) => s - 60), dy = DIST.map((d) => +(d - 39.6).toFixed(1));
      return row(
        col(
          table({ title: 'centre, multiply, add up', cols: ['speed', 'dist', 'dx', 'dy', 'dx·dy', 'dx²'],
            rows: [...SPEED.map((s, i) => [s, DIST[i], m(dx[i]), m(dy[i]), m(+(dx[i] * dy[i]).toFixed(1)), dx[i] ** 2]), ['', '', '', 'Σ', 3260, 4000]],
            rowTone: (i) => (i === 5 ? 'hot' : ''), colTone: (j) => (j >= 4 ? 'a' : ''), wave: true }),
          callout('w = 3260 ÷ 4000 = <strong>0.815</strong> · b = 39.6 − 0.815 × 60 = <strong>−9.3</strong>', 'keep'),
        ),
        col(
          codeBox(S03, 'python', 'best_line.py'),
          output(OUT03, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'keep' : i === 2 ? 'hot' : '') }),
        ),
      );
    },
  },
  {
    label: 'Gradient descent',
    title: 'The same line, found by gradient descent',
    kind: 'Step',
    body: [
      'Now forget the formula and find <code>w</code> and <code>b</code> the way neural networks do: start at 0, measure which way the MSE goes down, take a small step, repeat. You met this walk in the Optimization lesson; here it runs on a real loss.',
      'The slope of the MSE for each weight is <code>2 · mean(err · x)</code> for <code>w</code> and <code>2 · mean(err)</code> for <code>b</code>, where <code>err = ŷ − y</code>. Each step moves both weights a little against their slope.',
      'Speed is divided by 100 first, so <code>x</code> runs from 0.2 to 1.0 and one learning rate suits both weights. After 100 steps the loss is 6.46, the same as the formula. <code>w = 81.5</code> per 100 km/h is 0.815 per km/h.',
    ],
    example: { steps: [
      'Step 0: w = 0, b = 0 → every prediction is 0 → MSE = (10² + 22² + 36² + 55² + 75²) ÷ 5 = <strong>2106</strong>.',
      'Step 10: MSE 101.97. Step 50: 7.27. Step 100: <strong>6.46</strong>.',
      'Step 300: w 81.5, b −9.3: the formula’s line again.',
    ] },
    note: { title: 'In AI', text: 'This exact loop (predict, measure the error, step each weight against its slope) trains every neural network, including LLMs, with billions of weights instead of 2.' },
    plain: [
      { term: 'gradient descent', means: 'Repeat: find the slope of the loss for each weight, step the other way.', everyday: 'Walking down a hill in fog by always stepping where the ground drops.', ai: 'How all deep learning models are trained.' },
      { term: 'dMSE/dw', means: '“How much the MSE changes when w grows a little”: the slope (derivative) of the loss for w.', everyday: 'If turning the tap right makes it hotter, turn left to cool it.', ai: 'Backpropagation computes this for every weight in a network.' },
      { term: 'learning rate lr', means: 'How big a step each update takes: weight −= lr × slope.', everyday: 'Small careful steps vs big leaps down the hill.', ai: 'Too big and training blows up; too small and it crawls.' },
      { term: 'feature scaling', means: 'Shrinking a feature to a small range (here ÷ 100) so all weights learn at a similar pace.', everyday: 'Measuring in metres instead of millimetres so the numbers are easy.', ai: 'Standard before gradient descent (Data Preprocessing lesson).' },
    ],
    lines: part(4),
    facts: [
      { label: 'Start', value: 'MSE 2106' },
      { label: 'Step 10', value: 'MSE 101.97' },
      { label: 'Step 100', value: 'MSE 6.46', hot: true },
      { label: 'Learning rate', value: '0.5' },
    ],
    view: () => row(
      carPlane({ title: 'the line after 1, 10, 50, 300 steps',
        paths: [
          { pts: lineXY(0.3028, 39.6), tone: 'b', dash: true, thin: true },
          { pts: lineXY(0.4724, 12.52), tone: 'b', dash: true, thin: true },
          { pts: lineXY(0.7834, -7.29, 10, 110), tone: 'a', thin: true },
          { pts: lineXY(0.815, -9.3, 12, 110), tone: 'hot' },
        ],
        points: [...carDots('keep'),
          { at: [2, 40.2], label: 'step 1', tone: 'b', side: 'right', ghost: true, lift: 10 },
          { at: [2, 13.5], label: 'step 10', tone: 'b', side: 'right', ghost: true, lift: 10 }],
        caption: 'Grey dashed: steps 1 and 10. Amber: step 50. Blue: step 300, the best line.' }),
      col(
        codeBox(S04, 'python', 'descent.py'),
        output(OUT04, { title: 'Output: step, w, b, MSE', tone: (i) => (i === 0 ? 'drop' : i >= 6 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Many features',
    title: 'Many features: one weight each',
    kind: 'Step',
    body: [
      'Real targets depend on more than one thing. Add 5 cars on a <strong>wet road</strong>, with a feature <code>wet</code> that is 1 for wet and 0 for dry. The model becomes <code>ŷ = w₁·speed + w₂·wet + b</code>: one weight per feature.',
      'Each weight reads as “what this feature adds, <strong>with the others held still</strong>”. <code>w₁ = 0.94</code>: each extra km/h adds 0.94 m. <code>w₂ = 13.4</code>: a wet road adds 13.4 m at the same speed.',
      'On the chart that is two parallel lines, 13.4 m apart. scikit-learn code does not change: <code>X</code> just has 2 columns now.',
    ],
    example: { title: 'A car at 70 km/h', steps: [
      'Dry: 0.94 × 70 + 13.4 × 0 − 16.8 = 65.8 − 16.8 = <strong>49.0</strong> m.',
      'Wet: 49.0 + 13.4 = <strong>62.4</strong> m.',
      'Same speed, one feature flipped: the gap is exactly w₂.',
    ] },
    note: { title: 'Watch out', text: 'Compare weights only when features share a scale: a weight per km/h and a weight per “wet” are in different units. Scale features first if you want to rank them.' },
    plain: [
      { term: 'multiple linear regression', means: 'A line with several inputs: ŷ = w₁x₁ + w₂x₂ + … + b.', everyday: 'Price = base + per-km rate × km + per-minute rate × minutes.', ai: 'A neural layer is many of these, run side by side.' },
      { term: 'w₁, w₂ (subscripts)', means: 'The small number says which feature the weight belongs to.', everyday: 'Player 1 and player 2 on a score sheet.', ai: 'A model with 768 features has w₁ … w₇₆₈.' },
      { term: '0 / 1 feature', means: 'A yes/no fact written as 1 (yes) or 0 (no), so it can be multiplied.', everyday: 'A tick box on a form.', ai: 'One-hot encoding turns categories into such columns (Feature Engineering).' },
    ],
    lines: part(5),
    facts: [
      { label: 'Rows', value: '10', hint: '5 dry + 5 wet' },
      { label: 'Per km/h', value: '0.94 m' },
      { label: 'Wet road', value: '+13.4 m', hot: true },
      { label: '70 km/h', value: '49.0 / 62.4 m' },
    ],
    view: () => row(
      col(
        carPlane({ title: 'dry (amber) and wet (blue) cars', unitY: 2.1,
          paths: [{ pts: lineXY(0.94, -16.8, 18, 110), tone: 'a' }, { pts: lineXY(0.94, -3.4, 4, 110), tone: 'hot' }],
          points: [...carDots(), ...SPEED.map((s, i) => ({ at: [s, WET_DIST[i]] as XY, tone: 'hot' as Tone })),
            { at: [70, 49], label: '49.0', tone: 'a', side: 'right', ghost: true }, { at: [70, 62.4], label: '62.4', tone: 'hot', side: 'left', ghost: true }] }),
        table({ title: 'multi.coef_, multi.intercept_', cols: ['feature', 'weight', 'meaning'],
          rows: [['speed', 0.94, '+0.94 m per km/h'], ['wet', 13.4, '+13.4 m if wet'], ['(bias)', '−16.8', 'start value']],
          rowTone: (i) => (i === 1 ? 'hot' : '') }),
      ),
      col(
        codeBox(S05, 'python', 'multi.py'),
        output(OUT05, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : 'keep') }),
      ),
    ),
  },
  {
    label: 'Polynomial',
    title: 'A curve from a line: polynomial regression',
    kind: 'Step',
    body: [
      'Look at the residuals of the best line: +, −, −, −, + (step 2 had the same shape). The misses form a <strong>U</strong>: the line is too high in the middle and too low at both ends. A pattern in the residuals means the model is missing something.',
      'Braking distance grows with speed <strong>squared</strong>. So give the model a new column, <code>speed²</code>. The model is still “linear” in its weights, <code>ŷ = w₁·speed + w₂·speed² + b</code>, but its graph is a curve. This trick is <strong>polynomial regression</strong>.',
      'MSE falls from 6.46 to <strong>0.16</strong>. But more powers (speed³, speed⁴ …) can bend the curve through every point and fit noise: that is <strong>overfitting</strong> (Supervised Learning lesson). The next step keeps that in check.',
    ],
    example: { title: '60 km/h', steps: [
      'Line: 0.815 × 60 − 9.3 = 39.6 m (real 36: miss −3.6).',
      'Curve: 0.365 × 60 + 0.00375 × 3600 + 1.2 = 21.9 + 13.5 + 1.2 = <strong>36.6</strong> m (miss −0.6).',
      'At 0 km/h the curve gives 1.2 m, close to the right answer 0, while the line gave −9.3.',
    ] },
    note: { title: 'In AI', text: 'Adding new columns built from old ones is feature engineering. Neural networks do this automatically: their hidden layers learn the curved features themselves.' },
    plain: [
      { term: 'polynomial regression', means: 'Linear regression on powers of a feature (x, x², x³ …), so the fit can curve.', everyday: 'Bending a ruler into an arc to trace a curved road.', ai: 'A cheap way to model curves before reaching for a neural network.' },
      { term: 'x² (“x squared”)', means: 'x times x. Speed 60 → speed² = 3600.', everyday: 'Double the speed, four times the braking distance.', ai: 'Squares and products of features let simple models see curves.' },
      { term: 'residual pattern', means: 'Misses that follow a shape (like a U) instead of random scatter.', everyday: 'A clock always wrong by more each hour: the error has a pattern.', ai: 'Plotting residuals is the first check of a regression model.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Line MSE', value: '6.46' },
      { label: 'Curve MSE', value: '0.16', hot: true },
      { label: 'Curve', value: '0.365 v + 0.00375 v² + 1.2' },
    ],
    view: () => row(
      col(
        carPlane({ title: 'best line (dashed) vs curve', unit: 1.75,
          paths: [{ pts: lineXY(0.815, -9.3, 12, 110), tone: 'b', dash: true },
            { pts: fn((v) => 0.00375 * v * v + 0.365 * v + 1.2, 0, 110), tone: 'hot' }],
          points: carDots() }),
        callout('MSE: line <strong>6.46</strong> → curve <strong>0.16</strong>', 'keep'),
      ),
      table({ title: 'residuals', cols: ['speed', 'y', 'line', 'curve'],
        rows: [[20, 10, '+3.0', '0.0'], [40, 22, '−1.3', '+0.2'], [60, 36, '−3.6', '−0.6'], [80, 55, '−0.9', '+0.6'], [100, 75, '+2.8', '−0.2']],
        cellTone: (i, j) => (j === 2 ? (i === 0 || i === 4 ? 'keep' : 'b') : j === 3 ? 'hot' : ''),
        caption: 'Line misses: + − − − + (a U). Curve misses: small, no pattern.' }),
      col(
        codeBox(S06, 'python', 'poly.py'),
        output(OUT06, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Ridge / Lasso',
    title: 'Regularization: Ridge and Lasso keep weights small',
    kind: 'Step',
    body: [
      'Add a useless feature: the last digit of each car’s number plate. Plain regression still gives it a weight (−0.19), because on 10 rows random digits always line up with the noise a little. With many useless features, this is how a model overfits.',
      '<strong>Regularization</strong> adds a penalty for big weights to the loss. <strong>Ridge</strong> adds <code>α × Σw²</code>: every weight shrinks a bit. <strong>Lasso</strong> adds <code>α × Σ|w|</code>: weights that do not earn their keep are pushed to <strong>exactly 0</strong>.',
      'Result: Ridge shrinks the plate weight to −0.11; Lasso sets it to 0 (printed <code>-0.</code>, which is just zero). Both also shrink the wet weight. <code>alpha</code> sets how strong the penalty is; finding a good value is Hyperparameter Tuning.',
    ],
    example: { steps: [
      'Plain: speed 0.93, wet 13.52, plate −0.19.',
      'Ridge (α = 1): 0.94, 9.62, −0.11: everything pulled toward 0.',
      'Lasso (α = 1): 0.94, 9.4, <strong>0</strong>: the plate feature is dropped.',
    ] },
    note: { title: 'In AI', text: 'Ridge’s penalty is called weight decay in deep learning, and it is on by default in most LLM training setups (AdamW).' },
    plain: [
      { term: 'regularization', means: 'A penalty for large weights added to the loss, so the model stays simple.', everyday: 'A word limit on an essay: you keep only the points that matter.', ai: 'Fights overfitting in everything from linear models to LLMs.' },
      { term: 'Ridge (L2)', means: 'Penalty α × Σw²: shrinks all weights smoothly, rarely to exactly 0.', everyday: 'A tax on every purchase: you buy a bit less of everything.', ai: 'Same idea as weight decay in neural networks.' },
      { term: 'Lasso (L1)', means: 'Penalty α × Σ|w| (|w| = size without the sign): sets weak weights to exactly 0.', everyday: 'A fixed fee per item: you drop the items you barely need.', ai: 'Picks features: a 0 weight means the feature is ignored.' },
      { term: 'α (alpha)', means: 'The penalty strength. 0 = plain regression; bigger = smaller weights.', everyday: 'How strict the word limit is.', ai: 'A hyperparameter, chosen by trying values on held-out data.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Plate, plain', value: '−0.19' },
      { label: 'Plate, Ridge', value: '−0.11' },
      { label: 'Plate, Lasso', value: '0', hint: 'dropped', hot: true },
      { label: 'alpha', value: '1' },
    ],
    view: () => {
      const rows: [string, number, number, number][] = [['LinearRegression', 0.93, 13.52, -0.19], ['Ridge(alpha=1)', 0.94, 9.62, -0.11], ['Lasso(alpha=1)', 0.94, 9.4, 0]];
      return row(
        col(
          table({ title: 'learned weights', sub: 'features: speed, wet, plate digit', cols: ['model', 'speed', 'wet'],
            rows: rows.map((r) => [r[0], r[1], r[2]]),
            check: { head: 'plate', cell: (i) => bar(Math.abs(rows[i][3]) / 0.2, rows[i][3] === 0 ? '0' : m(rows[i][3]), rows[i][3] === 0 ? 'keep' : 'null') },
            rowTone: (i) => (i === 2 ? 'keep' : '') }),
          callout('loss = MSE + α·Σw² (Ridge) &nbsp;·&nbsp; loss = MSE + α·Σ|w| (Lasso)'),
        ),
        col(
          codeBox(S07, 'python', 'regularize.py'),
          output(OUT07, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'Sigmoid',
    title: 'Classification: why a line fails, and the sigmoid',
    kind: 'Concept',
    body: [
      'New task: did a shop visitor <strong>buy</strong> (1) or not (0)? The answer is a <strong>class</strong>, so this is <strong>classification</strong>. Fit a straight line to the 0s and 1s and it gives −0.16 at 0 minutes and 2.41 at 30 minutes: not a yes/no and not a probability.',
      'The fix: keep the line’s score <code>z = w·x + b</code>, then squash it with the <strong>sigmoid</strong> <code>σ(z) = 1 ÷ (1 + e⁻ᶻ)</code>. Any z goes in; a number between 0 and 1 comes out: σ(−4) = 0.018, σ(0) = 0.5, σ(4) = 0.982.',
      'Line + sigmoid is <strong>logistic regression</strong>. Fitted on our 12 visitors: <code>z = 0.51·minutes − 3.944</code>. Its output is read as <strong>P(bought)</strong>, a probability.',
    ],
    example: { title: 'A visitor who stays 8 minutes', steps: [
      'Score: z = 0.51 × 8 − 3.944 = 4.08 − 3.944 = <strong>0.136</strong>.',
      'Squash: σ(0.136) = 1 ÷ (1 + e^−0.136) = 1 ÷ 1.873 ≈ <strong>0.53</strong>.',
      'predict_proba prints [0.47 0.53]: 47% not bought, 53% bought.',
    ] },
    note: { title: 'In AI', text: 'The sigmoid turns any score into a probability. It ends every yes/no classifier: spam or not, toxic or not, click or not.' },
    plain: [
      { term: 'classification', means: 'Predicting a class from a fixed list (bought / not bought) instead of a number.', everyday: 'Sorting post into bins: letters, parcels, adverts.', ai: 'Spam filters, sentiment, content moderation.' },
      { term: 'sigmoid σ(z)', means: '1 ÷ (1 + e⁻ᶻ): squashes any number into the range 0 to 1, with σ(0) = 0.5.', everyday: 'A dimmer switch: turn as far as you like, the light stays between off and full.', ai: 'Turns a model’s score into a probability.' },
      { term: 'e (≈ 2.718)', means: 'A fixed number used for growth; e⁻ᶻ is e to the power −z, tiny for big z.', everyday: 'Like π, a constant from nature you look up, not choose.', ai: 'Appears in sigmoid, softmax and log loss.' },
      { term: 'logistic regression', means: 'A line score z = w·x + b passed through the sigmoid: outputs P(class 1).', everyday: 'Points for each sign of interest, turned into “chance they buy”.', ai: 'The standard baseline classifier; also the last layer of many networks.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Line at 30 min', value: '2.41', hint: 'not a probability' },
      { label: 'Weights', value: 'w 0.51 · b −3.944' },
      { label: 'P(bought), 8 min', value: '0.53', hot: true },
    ],
    view: () => row(
      col(
        plane({ x: [0, 20], y: [-0.5, 1.5], unit: 15, unitY: 84, step: 5, stepY: 0.5, padL: 30, title: 'minutes (→) vs bought (↑)',
          paths: [
            { pts: [[0, -0.16], [19.4, 1.5]], tone: 'drop', dash: true },
            { pts: fn((x) => sig(0.51 * x - 3.944), 0, 20), tone: 'hot' },
          ],
          points: [...MINUTES.map((x, i) => ({ at: [x, BOUGHT[i]] as XY, tone: boughtTone(BOUGHT[i]) })),
            { at: [12.5, 1.38], label: 'line: above 1 →', tone: 'drop', side: 'left', ghost: true },
            { at: [20, 0.997], label: 'sigmoid: stays ≤ 1', tone: 'hot', side: 'left', ghost: true, lift: -30 }],
          caption: 'Green = bought, rose = not. The line leaves 0–1; the sigmoid cannot.' }),
        output(OUT08, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 4 ? 'hot' : '') }),
      ),
      codeBox(S08, 'python', 'logistic.py'),
    ),
  },
  {
    label: 'Log loss',
    title: 'Log loss: scoring probabilities',
    kind: 'Step',
    body: [
      'MSE fits numbers. For probabilities we use <strong>log loss</strong> (also called <strong>cross-entropy</strong>): for each row, take the probability the model gave the <strong>true answer</strong>, and score it <code>−log p</code>.',
      'If the model gave the truth 0.97, the cost is only 0.03. If it gave 0.2, the cost is 1.62. If it gave 0.01, the cost would be 4.6: being <strong>sure and wrong</strong> is punished hardest. The average over all rows is the loss; ours is <strong>0.409</strong>.',
      'Logistic regression is trained to make exactly this number small (with gradient descent, like step 4). scikit-learn’s <code>log_loss</code> gives the same 0.409.',
    ],
    example: { steps: [
      'Visitor at 5 minutes bought. The model gave P(bought) = 0.2 → cost −log 0.2 = <strong>1.62</strong> (the worst row).',
      'Visitor at 1 minute did not buy. P(not bought) = 0.97 → cost −log 0.97 = <strong>0.03</strong>.',
      'Mean of all 12 costs = <strong>0.409</strong>.',
    ] },
    note: { title: 'In AI', text: 'Cross-entropy is the loss of nearly every classifier and of every LLM: pre-training minimises −log P(true next token), averaged over trillions of tokens.' },
    plain: [
      { term: 'log loss / cross-entropy', means: 'The average of −log(probability given to the true answer).', everyday: 'A quiz where you bet on answers: confident wrong bets cost the most.', ai: 'The training loss of classifiers and language models.' },
      { term: 'log (natural log)', means: 'The power you raise e to, to get a number: log 1 = 0, log 0.2 ≈ −1.61.', everyday: 'It turns “how many times smaller” into “how many steps down”.', ai: 'Small probabilities become big, readable costs.' },
      { term: '−log p', means: 'The cost of one row: 0 if p = 1, growing without limit as p → 0.', everyday: 'p 0.97 → 0.03, p 0.5 → 0.69, p 0.01 → 4.6.', ai: 'An LLM’s loss on one token is exactly this.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Best row', value: '0.97 → 0.03' },
      { label: 'Worst row', value: '0.2 → 1.62', hint: '5 min, bought' },
      { label: 'Log loss', value: '0.409', hot: true },
    ],
    view: () => row(
      table({ title: 'cost per visitor', cols: ['min', 'bought', 'P(true)'],
        rows: MINUTES.map((x, i) => [x, BOUGHT[i], P_TRUE[i].toFixed(2)]),
        check: { head: '−log P(true)', cell: (i) => bar(NLL[i] / 1.7, NLL[i].toFixed(2), NLL[i] > 1 ? 'null' : 'keep') },
        cellTone: (i, j) => (j === 1 ? boughtTone(BOUGHT[i]) : ''), rowTone: (i) => (NLL[i] > 1 ? 'null' : '') }),
      col(
        codeBox(S09, 'python', 'log_loss.py'),
        output(OUT09, { title: 'Output', tone: (i) => (i >= 2 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Threshold + boundary',
    title: 'From probability to class: threshold and boundary',
    kind: 'Step',
    body: [
      'A probability is not yet a decision. The <strong>threshold</strong> turns it into one: predict “bought” if P ≥ 0.5. At 0.5, 10 of 12 visitors are right (<strong>accuracy</strong> 0.83). Lower it to 0.15 and every buyer is caught, but 3 non-buyers are flagged too: accuracy 0.75. Which is better depends on the cost of each mistake.',
      'With two features (minutes and pages viewed), the points where P = 0.5 form a straight line: the <strong>decision boundary</strong>, where <code>0.075·minutes + 1.285·pages − 7.607 = 0</code>. A lower threshold moves the line (dashed).',
      'A new visitor (6 minutes, 5 pages) gets P = 0.32: “no” at 0.5, “yes” at 0.15. Other classifiers draw other boundaries: <strong>k-nearest neighbours</strong> and <strong>decision trees</strong> make bumpy or boxy ones (see Supervised Learning).',
    ],
    example: { title: 'The new visitor', steps: [
      'z = 0.075 × 6 + 1.285 × 5 − 7.607 = 0.45 + 6.425 − 7.607 = <strong>−0.73</strong>.',
      'σ(−0.73) ≈ <strong>0.32</strong>: below the solid line on the chart.',
      'Threshold 0.5 → not bought. Threshold 0.15 → bought (above the dashed line).',
    ] },
    note: { title: 'In AI', text: 'Teams tune the threshold, not the model, to trade misses against false alarms: a fraud filter may flag at 0.1, an auto-ban at 0.99. Model Evaluation covers how to choose.' },
    plain: [
      { term: 'threshold (cut-off)', means: 'The probability above which you answer “yes”. Default 0.5.', everyday: 'Take an umbrella only if rain is over 30%.', ai: 'Moving it trades missed cases against false alarms.' },
      { term: 'decision boundary', means: 'The border in feature space where the predicted class switches.', everyday: 'A line on a map: one side is one county, the other side the next.', ai: 'Drawing it shows what a classifier learned.' },
      { term: 'accuracy', means: 'Share of rows predicted right: 10 right of 12 = 0.83.', everyday: 'A test score: 10 out of 12.', ai: 'Easy to read, but misleading when one class is rare (Model Evaluation).' },
      { term: 'kNN / decision tree', means: 'kNN copies the class of the closest examples; a tree asks yes/no questions about features.', everyday: 'Ask your 3 nearest neighbours / play 20 questions.', ai: 'Quick, explainable baselines next to logistic regression.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Cut 0.5', value: 'accuracy 0.83' },
      { label: 'Cut 0.15', value: 'accuracy 0.75', hint: 'all buyers caught' },
      { label: 'New (6, 5)', value: 'P 0.32', hot: true },
    ],
    view: () => row(
      shopPlane({ title: 'minutes (→) vs pages (↑)',
        polys: [{ pts: [[0, 5.92], [15, 5.04], [15, 10], [0, 10]], tone: 'keep' }],
        paths: [
          { pts: [[0, 5.92], [15, 5.04]], tone: 'hot' },
          { pts: [[0, 4.57], [15, 3.69]], tone: 'a', dash: true },
        ],
        points: [...MINUTES.map((x, i) => ({ at: [x, PAGES[i]] as XY, tone: boughtTone(BOUGHT[i]) })),
          { at: [6, 5], tone: 'hot', label: 'new: P 0.32', side: 'left' },
          { at: [15, 6.3], label: 'P = 0.5', tone: 'hot', side: 'left', ghost: true },
          { at: [15, 3.2], label: 'P = 0.15', tone: 'a', side: 'left', ghost: true }],
        caption: 'Green = bought, rose = not. Shaded: predicted “bought” at 0.5.' }),
      col(
        codeBox(S10, 'python', 'threshold.py'),
        output(OUT10, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Softmax',
    title: 'Many classes: softmax, and an LLM’s next token',
    kind: 'Why it matters',
    body: [
      'Now three classes: <strong>left</strong>, <strong>cart</strong> (added to cart, no purchase), <strong>bought</strong>. Logistic regression learns one score per class, then <strong>softmax</strong> turns the scores into probabilities: <code>e^score ÷ sum of all e^score</code>. All positive, adding to 1.',
      'For the new visitor the scores are −2.21, 1.41, 0.79 → probabilities 0.017, 0.639, 0.344: “cart” wins. Our softmax by hand matches <code>predict_proba</code> exactly. The loss is cross-entropy again: if the truth is cart, −log 0.639 = 0.448.',
      'An LLM does the same at every step. It gives one score (a <strong>logit</strong>) to every token in its vocabulary, about 50,000; softmax turns them into P(next token); training lowers −log P(the real next token). Picking the next word is a 50,000-class classification.',
    ],
    example: { title: 'Softmax by hand', steps: [
      'e^−2.21 ≈ 0.110, e^1.41 ≈ 4.096, e^0.79 ≈ 2.203. Sum ≈ 6.409.',
      'Divide: 0.110 ÷ 6.409 = <strong>0.017</strong>, 4.096 ÷ 6.409 = <strong>0.639</strong>, 2.203 ÷ 6.409 = <strong>0.344</strong>.',
      'Check: 0.017 + 0.639 + 0.344 = 1.000.',
    ] },
    note: { title: 'In AI', text: 'Softmax and cross-entropy are the last two steps of every LLM. The Probability & Statistics lesson shows them on a next-word example, with temperature.' },
    plain: [
      { term: 'softmax', means: 'e^each score ÷ the sum of all e^scores: turns any scores into probabilities that add to 1.', everyday: 'Turning votes into vote shares, after boosting the leaders.', ai: 'Picks the class, and the next token in an LLM.' },
      { term: 'score / logit', means: 'The raw number a model gives each class before softmax; bigger means more likely.', everyday: 'Points on a judge’s card before they become a ranking.', ai: 'An LLM outputs one logit per vocabulary token.' },
      { term: 'multi-class', means: 'More than two possible classes; exactly one is right per row.', everyday: 'A form with three boxes, tick one.', ai: 'Image labels, intent detection, next-token prediction.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Classes', value: 'left · cart · bought' },
      { label: 'P(cart)', value: '0.639', hot: true },
      { label: 'Loss if cart', value: '0.448' },
      { label: 'LLM classes', value: '≈ 50,000 tokens' },
    ],
    view: () => {
      const cls: [string, string, string, number][] = [['left', '−2.21', '0.110', 0.017], ['cart', '1.41', '4.096', 0.639], ['bought', '0.79', '2.203', 0.344]];
      return row(
        col(
          table({ title: 'new visitor (6 min, 5 pages)', cols: ['class', 'score z', 'e^z ≈'],
            rows: cls.map((c) => [c[0], c[1], c[2]]),
            check: { head: 'P = e^z ÷ 6.409', cell: (i) => bar(cls[i][3], cls[i][3].toFixed(3), i === 1 ? 'keep' : '') },
            rowTone: (i) => (i === 1 ? 'keep' : '') }),
          chain([{ label: 'visitor', w: 72 }, { label: '3 scores', w: 80 }, { label: 'softmax', w: 76, tone: 'hot' }, { label: 'P(class)', w: 80, tone: 'keep' }], 'this lesson', 26),
          chain([{ label: 'text so far', w: 104 }, { label: '50k logits', w: 86 }, { label: 'softmax', w: 76, tone: 'hot' }, { label: 'P(token)', w: 80, tone: 'keep' }], 'an LLM, every token', 26),
        ),
        col(
          codeBox(S11, 'python', 'softmax.py'),
          arrow('', true),
          output(OUT11, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : i === 3 ? 'hot' : '') }),
        ),
      );
    },
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about regression and classification',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'Questions 6 and 8 (Ridge vs Lasso, reading a logistic weight) are favourites for data-science and ML-engineer roles. Questions 9 and 10 connect straight to how neural networks and LLMs are trained.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Logistic regression is a classification model despite its name. Say so when you introduce it; interviewers sometimes check.' },
    view: () => row(col(...RC_QA.slice(0, 5)), col(...RC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); they run on their own.',
      'Exercise 5 shows why scale matters for regularisation too: the wet weight falls from 13.35 to 0.33 as alpha grows, while speed’s barely moves, because speed’s large numbers need only a small weight to matter.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output lines for that exercise (they start P1 … P5).',
      'Change one thing (a weight, the outlier, alpha) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Repeat exercise 2 with sklearn’s HuberRegressor and compare the slope. Then standardise speed and wet before Ridge in exercise 5 and see how differently the two weights shrink.' },
    lines: part(12),
    view: () => row(
      col(...RC_PRACTICE),
      col(codeBox(S12, 'python', 'practice.py'), output(OUT12, { title: 'Answers', tone: (i) => (i === 2 ? 'drop' : i === 4 ? 'keep' : i === 8 ? 'a' : '') })),
    ),
  },
  ],
};
