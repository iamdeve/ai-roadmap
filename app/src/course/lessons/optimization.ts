// 01 · Optimization: the loss, the gradient, gradient descent, the learning
// rate, local minima, mini-batch SGD, two weights, momentum, Adam, and a
// learning-rate schedule.
//
// Drawn as flat 2D diagrams: the loss is a real curve on a coordinate plane,
// each walk is a trace table plus the points it visits, and each step has
// code with its output. Every output below was printed by Python 3.11 with
// NumPy 1.25 (run, not typed). PyTorch is not installed here, so it is only
// named in the notes; the NumPy code does the same maths.

import { span } from '../lines';
import type { Lesson } from '../types';
import { code as codeBox, col, fn, output, plane, row, table } from '../views';

// ---------------------------------------------------------------- code panel
const code = `import numpy as np

def loss(w):
    return (w - 3) ** 2

def grad(w):
    return 2 * (w - 3)          # the slope of the loss

w, lr = 0.0, 0.25
for step in range(6):
    w = w - lr * grad(w)        # walk downhill
# w: 1.5, 2.25, 2.625, 2.81, 2.91, 2.95

# too big a step overshoots and blows up
lr = 1.05                       # w: 6.3, -0.63, 6.99, -1.39

# a bumpy loss: where you start decides where you end
# start -0.5 → 0.82 (deep valley), start 6.5 → 4.76 (stuck)

# mini-batch SGD: a gradient from 32 examples, not all 1000
b = rng.choice(1000, size=32)
w = w - 0.2 * grad_on(w, X[b], y[b])

# two weights: the gradient is a vector
p = p - 0.8 * grad(p)

# momentum: keep a running direction
v = beta * v + grad(p)
p = p - lr * v

# Adam: momentum, scaled per weight
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g ** 2
p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)

# schedule: warm up, then cosine decay
def lr_at(e):
    if e < warm:
        return peak * (e + 1) / warm
    t = (e - warm) / (epochs - warm - 1)
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))`;

// ---------------------------------------------------------------- snippets + real outputs
const PY_LOSS = `def loss(w):
    return (w - 3) ** 2

for w in [0, 1, 2, 3, 4, 5, 6]:
    print(w, loss(w))`;
const OUT_LOSS = `0 9
1 4
2 1
3 0
4 1
5 4
6 9`;

const PY_GRAD = `def grad(w):
    return 2 * (w - 3)

for w in [0, 2, 3, 5]:
    print(w, grad(w))

w, lr = 0.0, 0.25
print(w - lr * grad(w))`;
const OUT_GRAD = `0 -6
2 -2
3 0
5 4
1.5`;

const PY_DESCENT = `w, lr = 0.0, 0.25
for step in range(6):
    g = grad(w)
    w = w - lr * g
    print(step + 1, g, w, loss(w))`;
const OUT_DESCENT = `1 -6.0 1.5 2.25
2 -3.0 2.25 0.5625
3 -1.5 2.625 0.140625
4 -0.75 2.8125 0.03515625
5 -0.375 2.90625 0.0087890625
6 -0.1875 2.953125 0.002197265625`;

const PY_LR = `for lr in [0.05, 0.25, 1.05]:
    w = 0.0
    for step in range(4):
        w = w - lr * grad(w)
    print(lr, round(w, 2), round(loss(w), 2))`;
const OUT_LR = `0.05 1.03 3.87
0.25 2.81 0.04
1.05 -1.39 19.29`;

const PY_BUMPY = `def bumpy(w):
    return (w - 1) ** 2 * (w - 5) ** 2 / 16 + 0.4 * w

def dbumpy(w, h=1e-6):
    return (bumpy(w + h) - bumpy(w)) / h

for start in [-0.5, 6.5]:
    w = start
    for step in range(30):
        w = w - 0.1 * dbumpy(w)
    print(start, round(w, 2), round(bumpy(w), 2))`;
const OUT_BUMPY = `-0.5 0.82 0.36
6.5 4.76 1.95`;

const PY_SGD = `rng = np.random.default_rng(0)
X = rng.uniform(0, 2, 1000)
y = 3 * X + rng.normal(0, 0.5, 1000)

def grad_on(w, x, y):
    return np.mean(2 * (w * x - y) * x)

print(round(grad_on(0.0, X, y), 3))
for k in range(3):
    b = rng.choice(1000, size=32)
    print(round(grad_on(0.0, X[b], y[b]), 3))

w = 0.0
for step in range(8):
    b = rng.choice(1000, size=32)
    w = w - 0.2 * grad_on(w, X[b], y[b])
    print(step + 1, round(w, 3))`;
const OUT_SGD = `-8.341
-8.248
-8.3
-8.609
1 2.302
2 2.719
3 2.812
4 2.951
5 2.96
6 3.023
7 2.934
8 2.971`;

const PY_BOWL = `def L(p):
    a, b = p
    return a ** 2 / 10 + b ** 2

def grad(p):
    a, b = p
    return np.array([a / 5, 2 * b])

p = np.array([-4.0, 2.0])
print(L(p), grad(p))
for step in range(10):
    p = p - 0.8 * grad(p)
    print(step + 1, p.round(2), round(L(p), 3))`;
const OUT_BOWL = `5.6 [-0.8  4. ]
1 [-3.36 -1.2 ] 2.569
2 [-2.82  0.72] 1.315
3 [-2.37 -0.43] 0.749
4 [-1.99  0.26] 0.464
5 [-1.67 -0.16] 0.304
6 [-1.41  0.09] 0.206
7 [-1.18 -0.06] 0.142
8 [-0.99  0.03] 0.099
9 [-0.83 -0.02] 0.07
10 [-0.7   0.01] 0.049`;

const PY_MOM = `p = np.array([-4.0, 2.0])
v = np.zeros(2)
beta, lr = 0.5, 0.8
for step in range(10):
    v = beta * v + grad(p)     # keep half the old direction
    p = p - lr * v
    print(step + 1, p.round(2), round(L(p), 4))`;
const OUT_MOM = `1 [-3.36 -1.2 ] 2.569
2 [-2.5  -0.88] 1.4006
3 [-1.67  0.69] 0.7533
4 [-0.99  0.37] 0.236
5 [-0.49 -0.38] 0.1694
6 [-0.16 -0.15] 0.0244
7 [0.03 0.21] 0.0422
8 [0.12 0.05] 0.0042
9 [ 0.14 -0.11] 0.0138
10 [ 0.13 -0.02] 0.0021`;

const PY_ADAM = `p = np.array([-4.0, 2.0])
m, v = np.zeros(2), np.zeros(2)
b1, b2, lr = 0.9, 0.999, 0.5
for t in range(1, 7):
    g = grad(p)
    m = b1 * m + (1 - b1) * g         # momentum
    v = b2 * v + (1 - b2) * g ** 2    # size of recent gradients
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    print(t, g.round(2), p.round(2), round(L(p), 3))`;
const OUT_ADAM = `1 [-0.8  4. ] [-3.5  1.5] 3.475
2 [-0.7  3. ] [-3.    1.01] 1.919
3 [-0.6   2.02] [-2.51  0.54] 0.919
4 [-0.5   1.07] [-2.03  0.1 ] 0.422
5 [-0.41  0.2 ] [-1.56 -0.28] 0.319
6 [-0.31 -0.55] [-1.1  -0.57] 0.453`;

const PY_SCHED = `import math

peak, warm, epochs = 3e-4, 3, 20

def lr_at(e):
    if e < warm:
        return peak * (e + 1) / warm               # warm up
    t = (e - warm) / (epochs - warm - 1)
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))

for e in [0, 1, 2, 3, 5, 10, 15, 19]:
    print(e, f"{lr_at(e):.1e}")`;
const OUT_SCHED = `0 1.0e-04
1 2.0e-04
2 3.0e-04
3 3.0e-04
5 2.9e-04
10 1.9e-04
15 5.7e-05
19 1.5e-05`;

// ---------------------------------------------------------------- data
type XY = [number, number];
const loss = (w: number) => (w - 3) ** 2;
const m = (n: number) => String(n).replace('-', '−');
const WS = [0, 1, 2, 3, 4, 5, 6];
/** The walk with lr 0.25, from the output above. */
const GOOD = [0, 1.5, 2.25, 2.625, 2.8125, 2.90625, 2.953125];
const SLOW = [0, 0.3, 0.57, 0.81, 1.03];
const WILD = [0, 6.3, -0.63, 6.99, -1.39];
const onCurve = (ws: number[]): XY[] => ws.map((w) => [w, loss(w)]);

const bumpy = (w: number) => ((w - 1) ** 2 * (w - 5) ** 2) / 16 + 0.4 * w;
function bumpyWalk(start: number, n = 30): number[] {
  const path = [start];
  let w = start;
  for (let k = 0; k < n; k += 1) { w -= 0.1 * ((bumpy(w + 1e-6) - bumpy(w)) / 1e-6); path.push(w); }
  return path;
}
const LEFT = bumpyWalk(-0.5).slice(0, 8);
const RIGHT = bumpyWalk(6.5).slice(0, 8);

const SGD = [0, 2.302, 2.719, 2.812, 2.951, 2.96, 3.023, 2.934, 2.971];
const FULL = [0, 1.668, 2.407, 2.734, 2.879, 2.943, 2.972, 2.984, 2.99];

/** Two weights: L = a²/10 + b², walks from the outputs above. */
const PLAIN: XY[] = [[-4, 2], [-3.36, -1.2], [-2.82, 0.72], [-2.37, -0.43], [-1.99, 0.26], [-1.67, -0.16], [-1.41, 0.09], [-1.18, -0.06], [-0.99, 0.03], [-0.83, -0.02], [-0.7, 0.01]];
const MOM: XY[] = [[-4, 2], [-3.36, -1.2], [-2.5, -0.88], [-1.67, 0.69], [-0.99, 0.37], [-0.49, -0.38], [-0.16, -0.15], [0.03, 0.21], [0.12, 0.05], [0.14, -0.11], [0.13, -0.02]];
const ADAM: XY[] = [[-4, 2], [-3.5, 1.5], [-3, 1.01], [-2.51, 0.54], [-2.03, 0.1], [-1.56, -0.28], [-1.1, -0.57]];
const ellipse = (c: number): XY[] => Array.from({ length: 73 }, (_, i) => [Math.sqrt(10 * c) * Math.cos((i * Math.PI) / 36), Math.sqrt(c) * Math.sin((i * Math.PI) / 36)] as XY);
const CONTOURS = [0.1, 0.4, 0.9, 1.6, 2.5].map((c) => ({ pts: ellipse(c), tone: 'b' as const, thin: true }));
const bowlPlane = (title: string, paths: { pts: XY[]; tone: '' | 'a' | 'b' | 'keep' | 'drop'; dash?: boolean; thin?: boolean }[], points: { at: XY; label?: string; tone?: 'a' | 'keep' | 'drop' | 'hot'; ghost?: boolean; side?: 'left' | 'right' | 'above' | 'below' }[], u = 32) =>
  plane({ x: [-5, 5], y: [-2, 3], unit: u, title, paths: [...CONTOURS, ...paths], points });

const PEAK = 3, WARM = 3, EPOCHS = 20;
const lrAt = (e: number) => (e < WARM ? (PEAK * (e + 1)) / WARM
  : PEAK * (0.05 + 0.95 * 0.5 * (1 + Math.cos((Math.PI * (e - WARM)) / (EPOCHS - WARM - 1)))));

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '01-optimization',
  code,
  factsTitle: 'The walk',
  factsFoot: 'Each step: w ← w − learning rate × gradient.',
  steps: [
  {
    label: 'Loss',
    title: 'Training means making one number small',
    kind: 'Concept',
    body: [
      'A model has a <strong>weight</strong> w, a number it can change. The <strong>loss</strong> says how wrong the model is for each value of w. Here the loss is <code>(w − 3)²</code>: the table lists a few weights and their losses, and the plane draws the curve.',
      'The best weight is the one at the bottom of the valley: <strong>w = 3</strong>, where the loss is 0. We start somewhere else, at <strong>w = 0</strong>, where the loss is 9.',
      '<strong>Optimization</strong> means getting from the start to the bottom. The model cannot see the whole curve; it can only check the loss and its slope where it stands. Every step of this lesson is about using that slope well.',
    ],
    example: { title: 'Read the curve', steps: [
      'loss(0) = (0 − 3)² = 9: the start.',
      'loss(2) = (2 − 3)² = 1: closer, smaller loss.',
      'loss(3) = 0: the bottom. loss(4) = 1 again: going past it makes things worse.',
    ] },
    note: { title: 'In AI', text: 'A real loss, such as the average error over a training set, has one input per weight, often millions. The idea of walking downhill stays the same.' },
    plain: [
      { term: 'weight (w)', means: 'A number inside the model that training is allowed to change.', everyday: 'The volume knob on a radio: you turn it until it sounds right.', ai: 'A model is just its weights; big language models have billions of them.' },
      { term: 'loss', means: 'One number that says how wrong the model is; smaller is better.', everyday: 'Your golf score: the lower it is, the better you played.', ai: 'Training is nothing more than pushing the loss down.' },
      { term: '(w − 3)² (squared)', means: 'Take w minus 3 and multiply it by itself; the result is never negative.', everyday: 'w = 1: (1 − 3)² = (−2) × (−2) = 4. w = 5 gives 4 too.', ai: 'Squared error: the usual loss when a model predicts a number.' },
      { term: 'optimization', means: 'Finding the input that makes a number as small (or as large) as it can be.', everyday: 'Trying oven times until the cake comes out just right.', ai: 'Every model is trained by optimization of its loss.' },
    ],
    lines: span(code, 'def loss', 'return (w - 3) ** 2'),
    facts: [
      { label: 'Loss', value: '(w − 3)²' },
      { label: 'Start', value: 'w = 0', hint: 'loss 9' },
      { label: 'Best', value: 'w = 3', hint: 'loss 0', hot: true },
      { label: 'Goal', value: 'lowest loss' },
    ],
    view: () => row(
      table({ title: 'loss(w) = (w − 3)²', cols: ['w', 'loss'], rows: WS.map((w) => [w, loss(w)]), wave: true,
        rowTone: (i) => (WS[i] === 3 ? 'keep' : WS[i] === 0 ? 'a' : ''), colTone: (j) => (j === 1 ? 'hot' : '') }),
      plane({ x: [-1, 7], y: [0, 9], unit: 40, unitY: 26, title: 'the loss curve',
        paths: [{ pts: fn(loss, 0, 6) }],
        points: [
          { at: [0, 9], tone: 'a', label: 'start: w = 0', side: 'right' },
          { at: [3, 0], tone: 'keep' },
          { at: [3, 0.9], label: 'best: w = 3', tone: 'keep', ghost: true, side: 'right' },
        ] }),
      col(
        codeBox(PY_LOSS, 'python', 'loss.py'),
        output(OUT_LOSS, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 0 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Gradient',
    title: 'The gradient points uphill',
    kind: 'Step',
    body: [
      'The <strong>gradient</strong> is the slope of the loss where you stand: the derivative from the Calculus lesson. For <code>(w − 3)²</code> it is <code>2(w − 3)</code>. At the start, w = 0, it is <strong>−6</strong>.',
      'The sign tells you the way. <strong>Negative</strong>: the loss goes down as w grows, so step right. <strong>Positive</strong> (at w = 5 it is 4): the loss goes up as w grows, so step left. <strong>Zero</strong>: you are at a flat spot, the bottom.',
      'So the rule is always the same: step <strong>against</strong> the gradient. The size of the gradient also tells you how steep it is: −6 is much steeper than −2.',
    ],
    example: { title: 'One step from w = 0', steps: [
      'Gradient: 2 · (0 − 3) = <strong>−6</strong>.',
      'Step against it, scaled by 0.25: w − 0.25 · (−6) = 0 + 1.5 = <strong>1.5</strong>.',
      'The loss drops from 9 to (1.5 − 3)² = <strong>2.25</strong>.',
    ] },
    note: { title: 'Rule of thumb', text: 'The gradient points uphill. Always step the other way: that is the minus sign in w − lr · gradient.' },
    plain: [
      { term: 'gradient', means: 'The slope of the loss where you stand: how fast it rises as w grows.', everyday: 'A road sign saying “6% uphill”: steepness and direction in one number.', ai: 'Each training step computes one gradient per weight.' },
      { term: 'derivative', means: 'The rule that gives the slope at any point; the gradient is its value at your w.', everyday: 'For (w − 3)² the rule is 2(w − 3), so at w = 0 the slope is −6.', ai: 'Libraries such as PyTorch work out derivatives for you.' },
      { term: 'sign of the gradient', means: 'Negative: loss falls as w grows, go right. Positive: go left. Zero: flat.', everyday: 'Feeling the floor with your feet in the dark to know which way is down.', ai: 'Every weight is nudged the opposite way to its gradient’s sign.' },
    ],
    lines: span(code, 'def grad', 'return 2 * (w - 3)'),
    facts: [
      { label: 'grad(w)', value: '2(w − 3)' },
      { label: 'At w = 0', value: '−6', hint: 'step right', hot: true },
      { label: 'At w = 5', value: '4', hint: 'step left' },
      { label: 'At w = 3', value: '0', hint: 'flat: the bottom' },
    ],
    view: () => row(
      table({ title: 'gradient at each w', cols: ['w', 'grad', 'step'], wave: true,
        rows: [[0, m(-6), 'right →'], [2, m(-2), 'right →'], [3, 0, 'stop'], [5, 4, '← left']],
        cellTone: (i, j) => (j === 0 ? '' : i < 2 ? 'keep' : i === 2 ? 'a' : 'null') }),
      plane({ x: [-1, 7], y: [0, 9], unit: 40, unitY: 26, title: 'slope at w = 0 and w = 5',
        paths: [
          { pts: fn(loss, 0, 6) },
          { pts: [[0, 9], [1, 3]], tone: 'drop', thin: true },
          { pts: [[4.2, 0.8], [5.8, 7.2]], tone: 'drop', thin: true },
        ],
        arrows: [
          { from: [0, 9], to: [1.5, 9], label: 'step right', tone: 'keep', side: 'right' },
          { from: [5, 4], to: [3.8, 4], label: 'step left', tone: 'keep', side: 'left' },
        ],
        points: [
          { at: [0, 9], tone: 'a' },
          { at: [5, 4], tone: 'a' },
          { at: [1, 3], label: 'slope −6', tone: 'drop', side: 'right' },
          { at: [5.8, 7.2], label: 'slope 4', tone: 'drop', side: 'left' },
        ] }),
      col(
        codeBox(PY_GRAD, 'python', 'gradient.py'),
        output(OUT_GRAD, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Descent',
    title: 'Gradient descent: step, look, repeat',
    kind: 'Step',
    body: [
      'Repeat that one step and you have <strong>gradient descent</strong>: work out the gradient, move <code>w ← w − lr · gradient</code>, and do it again. <code>lr</code> is the <strong>learning rate</strong>, how big each step is; here 0.25.',
      'The table traces the walk: w goes 0 → 1.5 → 2.25 → 2.625 → 2.81 → 2.91 → 2.95, and the loss falls from 9 to 0.002. The points on the curve are where it lands each time.',
      'Notice the steps get <strong>smaller on their own</strong>: 1.5, then 0.75, then 0.375. Nothing changed the learning rate; the gradient shrinks as the curve flattens near the bottom.',
    ],
    example: { title: 'Step 2, from w = 1.5', steps: [
      'Gradient: 2 · (1.5 − 3) = <strong>−3</strong>.',
      'New w: 1.5 − 0.25 · (−3) = 1.5 + 0.75 = <strong>2.25</strong>.',
      'Loss: (2.25 − 3)² = 0.75² = <strong>0.5625</strong>.',
    ] },
    note: { title: 'When to stop', text: 'In practice you stop after a fixed number of steps, or when the loss stops going down on data the model has not seen.' },
    plain: [
      { term: 'gradient descent', means: 'Repeat: find the slope, take a small step downhill, look again.', everyday: 'Walking down a foggy hill one careful step at a time.', ai: 'The basic method behind training almost every neural network.' },
      { term: 'learning rate (lr)', means: 'How big each step is: the gradient is multiplied by it before moving.', everyday: 'Gradient −6 with lr 0.25 means a step of 1.5.', ai: 'The most important setting to choose when training.' },
      { term: 'w ← w − lr · gradient', means: 'The arrow means “replace w with”: the new w is the old w minus the step.', everyday: 'w = 1.5, gradient −3, lr 0.25: new w = 1.5 + 0.75 = 2.25.', ai: 'This one line, run billions of times, is how models learn.' },
    ],
    lines: span(code, 'w, lr = 0.0', '# w: 1.5'),
    facts: [
      { label: 'Learning rate', value: '0.25' },
      { label: 'Steps', value: '6' },
      { label: 'w', value: '0 → 2.95', hot: true },
      { label: 'Loss', value: '9 → 0.002' },
    ],
    view: () => row(
      table({ title: 'the walk, lr = 0.25', cols: ['step', 'grad', 'w', 'loss'], wave: true,
        rows: [[0, '', 0, 9], ...GOOD.slice(1).map((w, k) => [k + 1, m(-6 / 2 ** k), w, +loss(w).toFixed(4)])],
        rowTone: (i) => (i === GOOD.length - 1 ? 'keep' : ''), colTone: (j) => (j === 2 ? 'hot' : '') }),
      plane({ x: [-1, 7], y: [0, 9], unit: 32, unitY: 26, title: 'six steps down the curve',
        paths: [{ pts: fn(loss, 0, 6) }],
        arrows: GOOD.slice(1, 4).map((w, k) => ({ from: [GOOD[k], loss(GOOD[k])] as XY, to: [w, loss(w)] as XY, tone: 'a' as const })),
        points: [
          ...GOOD.map((w, k) => ({ at: [w, loss(w)] as XY, tone: k === GOOD.length - 1 ? 'keep' as const : 'a' as const, ghost: k > 0 && k < GOOD.length - 1 })),
          { at: [0, 9], label: 'start', tone: 'a', side: 'right' },
          { at: [1.5, 2.25], label: '1.5', tone: 'a', side: 'left' },
          { at: [2.953125, loss(2.953125)], label: '2.95', tone: 'keep', side: 'above' },
        ] }),
      col(
        codeBox(PY_DESCENT, 'python', 'descent.py'),
        output(OUT_DESCENT, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Learning rate',
    title: 'The learning rate: too small, right, too big',
    kind: 'Step',
    body: [
      'Run the same 4 steps with three learning rates. <strong>0.05</strong> is too small: w only reaches 1.03 and the loss is still 3.87. <strong>0.25</strong> works: w = 2.81, loss 0.04.',
      '<strong>1.05</strong> is too big. Each jump flies past the bottom and lands <em>higher</em> on the other side: 0 → 6.3 → −0.63 → 6.99 → −1.39. The loss grows to 19.29 instead of shrinking. The run <strong>diverges</strong>.',
      'On the plane, the rose zigzag is the 1.05 walk bouncing between the two walls; the green points are the 0.25 walk settling at the bottom.',
    ],
    example: { title: 'Why 1.05 blows up', steps: [
      'From w = 0: 0 − 1.05 · (−6) = <strong>6.3</strong>, already further from 3 than the start (3.3 vs 3).',
      'From 6.3: gradient 6.6, so 6.3 − 1.05 · 6.6 = <strong>−0.63</strong>, 3.63 away.',
      'Each jump lands 1.1 times further away: the walk grows instead of settling.',
    ] },
    note: { title: 'In practice', text: 'Learning rate is the first setting to tune. If the loss explodes or turns into NaN (not a number), lower it first.' },
    plain: [
      { term: 'overshoot', means: 'A step so big it jumps past the bottom to the other side.', everyday: 'Pushing a swing too hard so it flies past where you wanted it.', ai: 'A sign the learning rate is too high.' },
      { term: 'diverge', means: 'Each step lands further from the bottom, so the loss grows instead of falling.', everyday: 'lr 1.05 from w = 0: 3 away, then 3.3, then 3.63, growing every jump.', ai: 'A diverging run is wasted; you restart it with a smaller learning rate.' },
      { term: 'NaN (not a number)', means: 'What the computer shows when a number grows too big or breaks, like 0 ÷ 0.', everyday: 'A calculator showing “Error” after you divide by zero.', ai: 'A loss of NaN means training blew up and must be stopped.' },
    ],
    lines: span(code, '# too big a step', 'lr = 1.05'),
    facts: [
      { label: 'lr 0.05', value: 'loss 3.87', hint: 'too slow' },
      { label: 'lr 0.25', value: 'loss 0.04', hint: 'good', hot: true },
      { label: 'lr 1.05', value: 'loss 19.29', hint: 'diverges' },
      { label: 'Steps', value: '4 each' },
    ],
    view: () => row(
      col(
        plane({ x: [-2, 8], y: [0, 20], unit: 32, unitY: 11, stepY: 5, title: '4 steps: lr 0.25 (green), 1.05 (rose)',
          paths: [
            { pts: fn(loss, -1.4, 7.4) },
            { pts: onCurve(WILD), tone: 'drop', thin: true },
          ],
          points: [
            ...onCurve(WILD).map((at) => ({ at, tone: 'drop' as const })),
            ...onCurve(GOOD.slice(0, 5)).map((at) => ({ at, tone: 'keep' as const })),
          ] }),
        table({ title: 'w after each step', cols: ['lr', '1', '2', '3', '4', 'loss'], wave: true,
        rows: [
          [0.05, ...SLOW.slice(1), 3.87],
          [0.25, ...GOOD.slice(1, 5).map((w) => +w.toFixed(2)), 0.04],
          [1.05, ...WILD.slice(1).map(m), 19.29],
        ],
        rowTone: (i) => (i === 1 ? 'keep' : ''), cellTone: (i, j) => (i === 2 ? 'null' : i === 0 && j === 5 ? 'a' : ''),
        caption: 'Best w is 3. Too small crawls; too big bounces away.' }),
      ),
      col(
        codeBox(PY_LR, 'python', 'learning_rate.py'),
        output(OUT_LR, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : 'a') }),
      ),
    ),
  },
  {
    label: 'Local minima',
    title: 'Bumpy losses: local minima',
    kind: 'Concept',
    body: [
      'Real losses are not one clean bowl. This one has a <strong>deep valley</strong> near w = 0.8 and a <strong>shallow valley</strong> near w = 4.8, with a hill between them.',
      'Gradient descent only sees the slope where it stands. Start at <strong>−0.5</strong> and it rolls into the deep valley: loss <strong>0.36</strong>. Start at <strong>6.5</strong> and it rolls into the shallow one and stops there: loss <strong>1.95</strong>. The slope is 0 there too, so it has no reason to leave.',
      'The deepest point overall is the <strong>global minimum</strong>. A bottom that is only the lowest nearby is a <strong>local minimum</strong>. Which one you reach depends on where you start.',
    ],
    example: { title: 'Same rule, two starts', steps: [
      'Start −0.5: w goes −0.5 → 0.18 → 0.42 → 0.55 → … → <strong>0.82</strong> (loss 0.36).',
      'Start 6.5: w goes 6.5 → 5.74 → 5.46 → 5.29 → … → <strong>4.76</strong> (loss 1.95).',
      'Both end where the slope is 0. Only one of them is the best.',
    ] },
    note: { title: 'Good news', text: 'In networks with millions of weights, most local minima are almost as good as the best one, and the noise of mini-batches (next step) helps roll out of shallow ones.' },
    plain: [
      { term: 'global minimum', means: 'The lowest point of the whole loss curve.', everyday: 'The deepest point of a whole lake.', ai: 'The best weights possible, which training rarely finds exactly.' },
      { term: 'local minimum', means: 'A bottom that is lowest only nearby; the slope is 0, so the walk stops there.', everyday: 'A small dip in a hillside: lowest around you, but not the valley floor.', ai: 'Big models usually land in local minima that are still very good.' },
      { term: 'starting point', means: 'The first value of w before any step; it decides which valley you roll into.', everyday: 'Rain on one side of a roof ridge ends in a different gutter.', ai: 'Weights start random, so two runs can end up in different places.' },
    ],
    lines: span(code, '# a bumpy loss', '# start -0.5'),
    facts: [
      { label: 'Start −0.5 →', value: '0.82', hint: 'global minimum', hot: true },
      { label: 'Its loss', value: '0.36' },
      { label: 'Start 6.5 →', value: '4.76', hint: 'local minimum' },
      { label: 'Its loss', value: '1.95' },
    ],
    view: () => row(
      plane({ x: [-1, 7], y: [0, 8], unit: 46, unitY: 30, step: 1, stepY: 2, title: 'two starts, two valleys',
        paths: [{ pts: fn(bumpy, -0.7, 6.6) }],
        points: [
          ...LEFT.map((w, k) => ({ at: [w, bumpy(w)] as XY, tone: 'keep' as const, ghost: k > 0 && k < LEFT.length - 1 })),
          ...RIGHT.map((w, k) => ({ at: [w, bumpy(w)] as XY, tone: 'drop' as const, ghost: k > 0 && k < RIGHT.length - 1 })),
          { at: [-0.5, bumpy(-0.5)], label: 'start −0.5', tone: 'keep', side: 'right' },
          { at: [6.5, bumpy(6.5)], label: 'start 6.5', tone: 'drop', side: 'left' },
        ],
        caption: 'Green ends in the deep valley (global minimum), rose in the shallow one (local minimum).' }),
      col(
        table({ title: 'where each walk ends', cols: ['start', 'end w', 'loss', ''], wave: true,
          rows: [[m(-0.5), 0.82, 0.36, 'global'], [6.5, 4.76, 1.95, 'local']],
          rowTone: (i) => (i === 0 ? 'keep' : ''), cellTone: (i) => (i === 1 ? 'null' : '') }),
        codeBox(PY_BUMPY, 'python', 'bumpy.py'),
        output(OUT_BUMPY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') }),
      ),
    ),
  },
  {
    label: 'Mini-batches',
    title: 'Mini-batch SGD: cheap, noisy steps',
    kind: 'Step',
    body: [
      'Now real data: 1000 examples where y is about 3 · x, plus noise. The model is <code>y = w · x</code>, and the loss is the average squared error over the examples, so the true gradient needs <strong>all 1000</strong>. With millions of examples that is far too slow for every step.',
      'Instead each step uses a random <strong>mini-batch</strong> of 32 examples. Its gradient is close to the real one but not equal: the full data gives −8.341, three batches give −8.248, −8.3 and −8.609.',
      'So the walk <strong>wobbles</strong> (amber): at step 6 it overshoots to 3.023, then drops back to 2.934. But each step costs 32 examples instead of 1000, and it still ends near 3. This is <strong>stochastic gradient descent</strong> (SGD).',
    ],
    example: { title: 'Cost of 8 steps', steps: [
      'Full data: 8 × 1000 = <strong>8000</strong> example gradients, ends at w = 2.99.',
      'Mini-batches: 8 × 32 = <strong>256</strong> example gradients, ends at w = 2.971.',
      'About 31 times cheaper, nearly the same answer.',
    ] },
    note: { title: 'Words you will hear', text: 'Batch size: examples per step. Epoch: one full pass over the training data. Here one epoch is 1000 ÷ 32 ≈ 31 steps.' },
    plain: [
      { term: 'mini-batch', means: 'A small random handful of examples used for one step instead of all of them.', everyday: 'Tasting one spoonful to judge a whole pot of soup.', ai: 'Language models train on batches of a few thousand sequences.' },
      { term: 'SGD (stochastic gradient descent)', means: 'Gradient descent where each step uses a random mini-batch; stochastic means “random”.', everyday: '32 examples instead of 1000 makes a step about 31 times cheaper.', ai: 'The base of every optimizer used to train neural networks.' },
      { term: 'noise', means: 'Small random wobbles that make each value a little off from the true one.', everyday: 'Batches gave −8.248, −8.3, −8.609 when the true gradient is −8.341.', ai: 'Batch noise makes training wobble but also helps escape shallow dips.' },
      { term: 'batch size / epoch', means: 'Batch size: examples per step. Epoch: one full pass through all the data.', everyday: 'Reading a 1000-page book 32 pages a day takes about 31 days.', ai: 'Training length is counted in epochs; big language models see their data about once.' },
    ],
    lines: span(code, '# mini-batch SGD', 'w = w - 0.2 * grad_on'),
    facts: [
      { label: 'Examples', value: '1000' },
      { label: 'Batch size', value: '32' },
      { label: 'Full gradient', value: '−8.341' },
      { label: 'SGD end w', value: '2.971', hint: 'true w = 3', hot: true },
    ],
    view: () => row(
      col(
        plane({ x: [0, 8], y: [0, 3.5], unit: 30, unitY: 60, stepY: 0.5, padL: 30, title: 'w after each step',
          paths: [
            { pts: [[0, 3], [8, 3]], tone: 'keep', dash: true, thin: true },
            { pts: FULL.map((w, k) => [k, w] as XY), tone: 'b', thin: true },
            { pts: SGD.map((w, k) => [k, w] as XY), tone: 'a' },
          ],
          points: [
            ...SGD.map((w, k) => ({ at: [k, w] as XY, tone: 'a' as const })),
            { at: [1, 1.668], label: 'all 1000', tone: 'b', ghost: true, side: 'right' },
            { at: [1, 2.302], label: 'batches of 32', tone: 'a', side: 'right' },
          ] }),
        table({ title: 'gradient at w = 0', cols: ['data', 'gradient'], wave: true,
          rows: [['all 1000', m(-8.341)], ['batch 1', m(-8.248)], ['batch 2', m(-8.3)], ['batch 3', m(-8.609)]],
          rowTone: (i) => (i === 0 ? 'b' : '') }),
      ),
      codeBox(PY_SGD, 'python', 'sgd.py'),
      output(OUT_SGD, { title: 'Output', tone: (i) => (i === 0 ? 'b' : i === 9 || i === 10 ? 'a' : i === 11 ? 'keep' : '') }),
    ),
  },
  {
    label: 'Two weights',
    title: 'Two weights: a long, narrow valley',
    kind: 'Concept',
    body: [
      'With two weights a and b the loss is a surface: <code>L = a²/10 + b²</code>. The plane shows it from above. Each oval is a <strong>contour</strong>, all points with the same loss. The valley is long along a and narrow along b.',
      'The gradient is now a vector, <code>[a/5, 2b]</code>. At the start (−4, 2) it is [−0.8, 4]: the b side is <strong>5 times steeper</strong>. So each step mostly moves across the valley, overshoots, and comes back: the <strong>zigzag</strong> on the plane.',
      'A bigger learning rate would make the b zigzag blow up, so we cannot go faster. Meanwhile a only creeps: after 10 steps it is still at −0.7, and the loss is 0.049.',
    ],
    example: { title: 'Step 1, lr 0.8', steps: [
      'Gradient at (−4, 2): [−4/5, 2 · 2] = <strong>[−0.8, 4]</strong>.',
      'a: −4 − 0.8 · (−0.8) = −4 + 0.64 = <strong>−3.36</strong>. A small move.',
      'b: 2 − 0.8 · 4 = 2 − 3.2 = <strong>−1.2</strong>. Jumped right across the valley.',
    ] },
    note: { title: 'In AI', text: 'Real losses are full of valleys like this: some weights matter far more than others. The next two steps fix it.' },
    plain: [
      { term: 'contour', means: 'A line joining all points with the same loss, seen from above.', everyday: 'Height lines on a hiking map: the same height all along each line.', ai: 'Used to draw how a loss with two weights looks.' },
      { term: 'gradient as a vector [a/5, 2b]', means: 'A list with one slope per weight; here a/5 for a and 2b for b.', everyday: 'At (−4, 2): a slope −4/5 = −0.8, b slope 2 · 2 = 4.', ai: 'A real model’s gradient has one entry per weight, millions long.' },
      { term: 'zigzag', means: 'Steps that bounce from one side of a narrow valley to the other.', everyday: 'b goes 2 → −1.2 → 0.72 → −0.43: the sign flips each step.', ai: 'Why plain gradient descent is slow and better optimizers exist.' },
    ],
    lines: span(code, '# two weights', 'p = p - 0.8 * grad(p)'),
    facts: [
      { label: 'Loss', value: 'a²/10 + b²' },
      { label: 'Gradient at start', value: '[−0.8, 4]' },
      { label: 'Start loss', value: '5.6' },
      { label: 'After 10 steps', value: '0.049', hint: 'a still −0.7', hot: true },
    ],
    view: () => row(
      col(
        bowlPlane('plain descent, lr 0.8', [{ pts: PLAIN, tone: 'a' }], [
          ...PLAIN.map((at, k) => ({ at, tone: 'a' as const, ghost: k > 0 && k < PLAIN.length - 1 })),
          { at: [-4, 2], label: 'start', tone: 'a', side: 'left' },
          { at: [0, 0], tone: 'keep' },
        ], 26),
      ),
      codeBox(PY_BOWL, 'python', 'two_weights.py'),
      output(OUT_BOWL, { title: 'Output', tone: (i) => (i === 10 ? 'a' : '') }),
    ),
  },
  {
    label: 'Momentum',
    title: 'Momentum: a ball that remembers',
    kind: 'Step',
    body: [
      '<strong>Momentum</strong> keeps a running direction <code>v</code>. Each step adds the new gradient to half of the old direction (β = 0.5), and moves along v instead of the raw gradient.',
      'The pushes across the valley flip sign every step, so they <strong>cancel out</strong> in v. The push along the valley always points the same way, so it <strong>adds up</strong> and the ball speeds up along a.',
      'Same start, same learning rate 0.8, same 10 steps. Plain descent (grey) ends at loss <strong>0.049</strong> with a still at −0.7. Momentum (amber) ends at <strong>0.0021</strong>, about 23 times lower. It even overshoots the bottom a little, to a = 0.14, and comes back.',
    ],
    example: { title: 'Step 2', steps: [
      'After step 1 both are at (−3.36, −1.2); v = [−0.8, 4].',
      'New gradient: [−0.672, −2.4]. v = 0.5 · [−0.8, 4] + [−0.672, −2.4] = <strong>[−1.072, −0.4]</strong>.',
      'The b push mostly cancelled (4 vs −2.4); the a push grew from 0.8 to 1.07.',
      'p = (−3.36, −1.2) − 0.8 · v = <strong>(−2.5, −0.88)</strong>, as printed.',
    ] },
    note: { title: 'Typical value', text: 'β = 0.9 is the usual setting: keep 90% of the old direction each step. 0.5 keeps this small example easy to follow.' },
    plain: [
      { term: 'momentum', means: 'Each move mixes the new slope with the direction of past moves.', everyday: 'A ball rolling downhill keeps its speed and is not stopped by small bumps.', ai: 'Almost every modern optimizer uses momentum.' },
      { term: 'v (velocity)', means: 'The running direction: v = β · old v + new gradient; the weights move along v.', everyday: 'b part: 0.5 · 4 + (−2.4) = −0.4, so the bounce mostly cancels.', ai: 'Stored for every weight, next to the weight itself.' },
      { term: 'β (beta)', means: 'The share of the old direction kept each step, a number from 0 to 1.', everyday: 'β = 0.9: keep 90% of the last direction, add the new push.', ai: 'β = 0.9 is the usual choice when training with momentum.' },
    ],
    lines: span(code, '# momentum', 'p = p - lr * v'),
    facts: [
      { label: 'β (keep)', value: '0.5' },
      { label: 'Learning rate', value: '0.8', hint: 'same as plain' },
      { label: 'Plain, 10 steps', value: '0.049' },
      { label: 'Momentum, 10 steps', value: '0.0021', hot: true },
    ],
    view: () => row(
      col(
        bowlPlane('plain (grey) vs momentum (amber)', [{ pts: PLAIN, tone: 'b', thin: true }, { pts: MOM, tone: 'a' }], [
          ...MOM.map((at, k) => ({ at, tone: 'a' as const, ghost: k > 0 && k < MOM.length - 1 })),
          { at: [-4, 2], label: 'start', tone: 'a', side: 'left' },
          { at: [-0.7, 0.01], ghost: true },
        ]),
        table({ title: 'loss by step', cols: ['', '2', '4', '6', '10'], wave: true,
          rows: [['plain', 1.315, 0.464, 0.206, 0.049], ['momentum', 1.4006, 0.236, 0.0244, 0.0021]],
          rowTone: (i) => (i === 1 ? 'keep' : '') }),
      ),
      col(
        codeBox(PY_MOM, 'python', 'momentum.py'),
        output(OUT_MOM, { title: 'Output', tone: (i) => (i === 9 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Adam',
    title: 'Adam: a step size for each weight',
    kind: 'Step',
    body: [
      '<strong>Adam</strong> keeps two running averages per weight: <code>m</code>, the momentum, and <code>v</code>, the average <em>squared</em> gradient, a measure of how big that weight’s gradients usually are. The step is <code>m / √v</code>.',
      'Dividing by √v cancels the size. Weight b has gradients 5 times bigger than a, yet both move by <strong>0.5</strong> per step at first: a goes −4 → −3.5 → −3, and b goes 2 → 1.5 → 1.01. Steep and flat weights get the same push, so the narrow valley stops being a problem.',
      'Keep the rate fixed, though, and Adam overshoots near the bottom: the loss falls to 0.319 at step 5, then <strong>rises</strong> to 0.453. The steps need to get smaller as training goes on. That is the last step.',
    ],
    example: { title: 'Step 1', steps: [
      'g = [−0.8, 4]. m̂ = g and v̂ = g² (the hat versions correct for starting at 0).',
      'Step = 0.5 · m̂ / √v̂ = 0.5 · [−0.8/0.8, 4/4] = <strong>[−0.5, 0.5]</strong>.',
      'p = (−4, 2) − (−0.5, 0.5) = <strong>(−3.5, 1.5)</strong>, as printed.',
    ] },
    note: { title: 'In PyTorch', text: 'torch.optim.AdamW(model.parameters(), lr=3e-4) does this for every weight at once. AdamW is Adam plus weight decay, and the default for transformers.' },
    plain: [
      { term: 'Adam', means: 'An optimizer that uses momentum and gives every weight its own step size.', everyday: 'A hiker who takes small steps on steep ground and long ones on flat ground.', ai: 'Adam and AdamW train nearly every large language model.' },
      { term: 'm and v', means: 'm: running average of gradients (momentum). v: running average of squared gradients.', everyday: 'v tracks how big a weight’s slopes usually are, ignoring their sign.', ai: 'Adam stores both for every weight, so it needs extra memory.' },
      { term: 'm / √v (√ is square root)', means: 'Divide momentum by the usual size of the gradient, so every weight moves by a similar amount.', everyday: '√16 = 4. Step 1: −0.8/0.8 = −1 and 4/4 = 1, the same size for both.', ai: 'Lets steep and flat weights learn at the same speed.' },
      { term: 'm̂, v̂ (hat) and AdamW', means: 'Hat: m and v fixed for starting at 0. AdamW: Adam plus pulling every weight slightly toward 0.', everyday: 'AdamW is like trimming a hedge a little each week so nothing grows too wild.', ai: 'AdamW is the default optimizer for transformers.' },
    ],
    lines: span(code, '# Adam', 'p = p - lr * m_hat'),
    facts: [
      { label: 'Gradient at start', value: '[−0.8, 4]' },
      { label: 'First step', value: '[−0.5, 0.5]', hint: 'same size', hot: true },
      { label: 'Loss, step 5', value: '0.319' },
      { label: 'Loss, step 6', value: '0.453', hint: 'overshoots' },
    ],
    view: () => row(
      col(
        bowlPlane('Adam, lr 0.5', [{ pts: ADAM, tone: 'keep' }], [
          ...ADAM.map((at, k) => ({ at, tone: k === ADAM.length - 1 ? 'drop' as const : 'keep' as const, ghost: k > 0 && k < ADAM.length - 1 })),
          { at: [-4, 2], label: 'start', tone: 'keep', side: 'left' },
          { at: [-1.1, -0.57], label: 'overshoots', tone: 'drop', side: 'right' },
        ]),
        table({ title: 'one step size per weight', cols: ['', 'grad a', 'grad b', 'step a', 'step b'], wave: true,
          rows: [['step 1', m(-0.8), 4, m(-0.5), 0.5], ['step 2', m(-0.7), 3, m(-0.5), 0.49]],
          colTone: (j) => (j >= 3 ? 'keep' : '') }),
      ),
      col(
        codeBox(PY_ADAM, 'python', 'adam.py'),
        output(OUT_ADAM, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Schedule',
    title: 'A learning-rate schedule: warm up, then decay',
    kind: 'Why it matters',
    body: [
      'The learning rate does not have to stay fixed. A <strong>schedule</strong> changes it each epoch. The common one has two parts: a <strong>warm-up</strong>, where the rate climbs from small to its peak, then a smooth <strong>cosine decay</strong> down to a small value.',
      'Warm-up protects the start: the weights are random, the gradients are wild, and full-size steps can throw the model off. Decay fixes what we just saw with Adam: large steps early to cover ground, small steps at the end to settle into the bottom instead of bouncing around it.',
      'The bars are this schedule for 20 epochs with a peak of 3e-4: 1e-4, 2e-4, 3e-4 for the warm-up (amber), then down to 1.5e-5 at the last epoch.',
    ],
    example: { title: 'Epoch 10', steps: [
      'Past warm-up, so t = (10 − 3) / (20 − 3 − 1) = 7/16 = 0.4375.',
      'cos(π · 0.4375) ≈ 0.195, so 0.5 · (1 + 0.195) ≈ 0.598.',
      'lr = 3e-4 · (0.05 + 0.95 · 0.598) ≈ 3e-4 · 0.618 ≈ <strong>1.9e-4</strong>, as printed.',
    ] },
    note: { title: 'Starting point', text: 'AdamW with a peak lr of 3e-4, a short warm-up and cosine decay is a safe first choice for most deep-learning projects. In PyTorch the schedule is a scheduler you call once per epoch: sched.step().' },
    plain: [
      { term: 'learning-rate schedule', means: 'A plan that changes the learning rate as training goes on.', everyday: 'A run: jog to warm up, go fast, slow down at the end.', ai: 'Almost every large training run uses one.' },
      { term: 'warm-up', means: 'The first few epochs, where the learning rate climbs from small to its peak.', everyday: 'Here: 1e-4, then 2e-4, then the peak 3e-4 over 3 epochs.', ai: 'Stops wild early gradients from wrecking random starting weights.' },
      { term: 'cosine decay', means: 'Lowering the rate along half a cosine wave: slowly, then faster, then slowly.', everyday: 'A car braking gently, then firmly, then easing to a stop.', ai: 'The most common way to shrink the learning rate in modern training.' },
      { term: '3e-4 (e notation)', means: 'Short for 3 × 10⁻⁴: move the point 4 places left.', everyday: '3e-4 = 0.0003 and 1.5e-5 = 0.000015.', ai: '3e-4 is a common starting learning rate for Adam.' },
    ],
    lines: span(code, '# schedule', 'return peak * (0.05'),
    facts: [
      { label: 'Peak lr', value: '3e-4', hot: true },
      { label: 'Warm-up', value: '3 epochs' },
      { label: 'Decay', value: 'cosine', hint: '17 epochs' },
      { label: 'Last epoch', value: '1.5e-5' },
    ],
    view: () => row(
      col(
        plane({ x: [0, 20], y: [0, 3], unit: 14, unitY: 50, step: 5, stepY: 1, title: 'lr per epoch (× 1e-4)', caption: 'Amber: warm-up. Green: cosine decay.',
          polys: Array.from({ length: EPOCHS }, (_, e) => ({
            pts: [[e + 0.15, 0], [e + 0.85, 0], [e + 0.85, lrAt(e)], [e + 0.15, lrAt(e)]] as XY[],
            tone: e < WARM ? 'a' as const : 'keep' as const })) }),
      ),
      col(
        codeBox(PY_SCHED, 'python', 'schedule.py'),
        output(OUT_SCHED, { title: 'Output', tone: (i) => (i < 3 ? 'a' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  ],
};
