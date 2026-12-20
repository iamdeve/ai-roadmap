// 01 · Calculus: functions, slope, the derivative, a slope for every x, the
// rules, partial derivatives, the gradient, the chain rule, vanishing
// gradients, backprop on one neuron by hand, integrals as area, then ten
// interview questions and five practice exercises.
//
// Drawn as flat 2D diagrams: functions are real curves on a coordinate plane,
// every number is shown in a table, and each step has code with its output.
// Every output below was printed by Python 3.11 with NumPy 1.25 and
// SymPy 1.14 (run, not typed); the backprop step and the practice ran with
// NumPy 2.5.5 on Python 3.13.
//
// Added in December 2026 after a math gap check: the Jacobian, the Hessian,
// Taylor approximations and convexity; the softmax + cross-entropy gradient
// and gradient checking; 3 interview questions and practice 6 to 8, run with
// NumPy 2.5.5 and SymPy on Python 3.13.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, code as codeBox, col, fn, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- practice solutions (ran with Python 3.13, NumPy 2.5.5)
const PY_PRACTICE = `import numpy as np

# P1. a derivative by hand: f(x) = 3x² + 2x at x = 1
f = lambda x: 3 * x**2 + 2 * x
h = 1e-6
print("P1 rule 6x + 2 =", 6 * 1 + 2, "tiny gap", round((f(1 + h) - f(1)) / h, 3))

# P2. chain rule: y = (2x + 1)³ at x = 1
y = lambda x: (2 * x + 1) ** 3
u = 2 * 1 + 1
print("P2 chain 3u² · 2 =", 3 * u**2 * 2, "tiny gap", round((y(1 + h) - y(1)) / h, 2))

# P3. partial derivatives: g(x, y) = x²y + y at (2, 3)
g = lambda x, y: x**2 * y + y
print("P3 gradient by rule", [2 * 2 * 3, 2**2 + 1],
      "tiny gap", [round((g(2 + h, 3) - g(2, 3)) / h, 3), round((g(2, 3 + h) - g(2, 3)) / h, 3)])

# P4. flat points: minimum, maximum or neither?  f(x) = x³ − 3x
d1 = lambda x: 3 * x**2 - 3      # first derivative
d2 = lambda x: 6 * x             # second derivative
for x in [-1, 1]:
    print("P4 x", x, "slope", d1(x), "curvature", d2(x), "->", "minimum" if d2(x) > 0 else "maximum")
c = lambda x: x**3               # flat at 0, but not a min or a max
print("P4 x³ near 0:", round(c(-0.1), 3), c(0), round(c(0.1), 3), "-> neither (a flat step)")

# P5. gradient descent on (x − 3)², start at 0
for lr in [0.1, 1.1]:
    x = 0.0
    for _ in range(20):
        x -= lr * 2 * (x - 3)    # slope of (x − 3)² is 2(x − 3)
    print("P5 lr", lr, "x after 20 steps", round(x, 3))

# P6. Jacobian of g(x, y) = (x * y, x + y) at (1, 2), by finite differences
g = lambda v: np.array([v[0] * v[1], v[0] + v[1]])
v, eps = np.array([1.0, 2.0]), 1e-6
J = np.column_stack([(g(v + eps * e) - g(v - eps * e)) / (2 * eps) for e in np.eye(2)])
print("P6", J.round(4).tolist())

# P7. softmax + cross-entropy gradient for logits [0, 0, 0] and true class 2
z = np.zeros(3); p = np.exp(z) / np.exp(z).sum()
print("P7", (p - np.eye(3)[2]).round(4).tolist())

# P8. Taylor of ln(1 + h) to second order (h - h²/2) at h = 0.1, against the true value
h = 0.1
print("P8", round(h - h * h / 2, 5), round(float(np.log1p(h)), 5))`;
const OUT_PRACTICE = `P1 rule 6x + 2 = 8 tiny gap 8.0
P2 chain 3u² · 2 = 54 tiny gap 54.0
P3 gradient by rule [12, 5] tiny gap [12.0, 5.0]
P4 x -1 slope 0 curvature -6 -> maximum
P4 x 1 slope 0 curvature 6 -> minimum
P4 x³ near 0: -0.001 0 0.001 -> neither (a flat step)
P5 lr 0.1 x after 20 steps 2.965
P5 lr 1.1 x after 20 steps -112.013
P6 [[2.0, 1.0], [1.0, 1.0]]
P7 [0.3333, 0.3333, -0.6667]
P8 0.095 0.09531`;

// ---------------------------------------------------------------- code panel
const code = `import numpy as np

def f(x):
    return x ** 2

# slope between two points: rise / run
(f(2) - f(1)) / (2 - 1)        # 3.0

# shrink the gap h: the derivative
h = 0.001
(f(1 + h) - f(1)) / h          # 2.001 → 2

# the rule for every x
def df(x):
    return 2 * x               # f′(-2) = -4, f′(0) = 0

# rules do the work: sympy applies them
import sympy as sp
x = sp.symbols('x')
sp.diff(x**3 + sp.exp(x), x)   # 3*x**2 + exp(x)

# two inputs: one partial derivative each
def g(x, y):
    return x ** 2 + y ** 2
grad = np.array([2 * 1, 2 * 2])  # ∇g at (1, 2) = [2, 4]
p = np.array([1.0, 2.0]) - 0.1 * grad   # step downhill

# chain rule: y = (3x)², multiply the slopes
u = 3 * 2                      # inner: u = 3x = 6
dy_dx = (2 * u) * 3            # 12 × 3 = 36

# sigmoid: its slope is at most 0.25
sig = 1 / (1 + np.exp(-xs))
dsig = sig * (1 - sig)
0.25 ** 10                     # ≈ 1e-06: vanishing

# one neuron: forward, backward, one step
p = 1 / (1 + np.exp(-(w * x + b)))
dL_dw = 2 * (p - t) * p * (1 - p) * x
w = w - lr * dL_dw             # 0.5 -> 0.712, loss 0.0723 -> 0.0317

# integral = area under the curve
dx = 0.5
mid = np.arange(0, 3, dx) + dx / 2
(f(mid) * dx).sum()            # 8.9375, exact 9

# Jacobian, Hessian, Taylor
import numpy as np, sympy as sp
x, y = sp.symbols('x y')
g = sp.Matrix([x * y, sp.sin(x) + y ** 2])              # 2 inputs -> 2 outputs
J = g.jacobian([x, y])                                   # every output's slope for every input
print(J.tolist(), J.subs({x: 0, y: 2}).tolist())
f = x ** 2 + x * y + 2 * y ** 2                          # a bowl-shaped loss
H = sp.hessian(f, (x, y))                                # second derivatives: the curvature
print(H.tolist(), [round(float(v), 3) for v in H.eigenvals()])   # all positive -> convex bowl
print(sp.diff(x ** 2 * sp.sin(x), x), '|', sp.simplify(sp.diff(sp.exp(x) / (1 + sp.exp(x)), x)))   # product rule | quotient rule
h = np.array([0.1, 0.5, 1.0])
for n, approx in [(1, 1 + h), (2, 1 + h + h ** 2 / 2)]:   # Taylor: e^h near 0
    print('order', n, (np.exp(h) - approx).round(4).tolist())

# softmax + cross-entropy gradient, and a gradient check
import numpy as np
z = np.array([2.0, 1.0, 0.1]); y = np.array([0.0, 1.0, 0.0])      # logits, true class 1
def loss(z):
    p = np.exp(z - z.max()); p /= p.sum()
    return -np.log(p @ y)
p = np.exp(z - z.max()); p /= p.sum()
analytic = p - y                                                    # the famous result: softmax + cross-entropy
eps = 1e-5
numeric = np.array([(loss(z + eps * e) - loss(z - eps * e)) / (2 * eps) for e in np.eye(3)])
print(p.round(4), round(loss(z), 4))
print(analytic.round(4), numeric.round(4))
print('relative error %.1e' % (np.linalg.norm(analytic - numeric) / np.linalg.norm(analytic + numeric)))
s = lambda t: 1 / (1 + np.exp(-t))
t = np.array([-4.0, 0.0, 4.0])
print((s(t) * (1 - s(t))).round(4), ((s(t + eps) - s(t - eps)) / (2 * eps)).round(4))   # sigmoid' = s(1 - s)

# practice: solutions (each runs on its own)
${PY_PRACTICE}`;

// ---------------------------------------------------------------- snippets + real outputs
const PY_FN = `def f(x):
    return x ** 2

for x in [-3, -2, -1, 0, 1, 2, 3]:
    print(x, f(x))`;
const OUT_FN = `-3 9
-2 4
-1 1
0 0
1 1
2 4
3 9`;

const PY_SLOPE = `rise = f(2) - f(1)
run = 2 - 1
print(rise, run, rise / run)
print((f(3) - f(1)) / (3 - 1))`;
const OUT_SLOPE = `3 1 3.0
4.0`;

const PY_LIMIT = `for h in [1, 0.5, 0.1, 0.01, 0.001]:
    slope = (f(1 + h) - f(1)) / h
    print(h, round(slope, 6))`;
const OUT_LIMIT = `1 3.0
0.5 2.5
0.1 2.1
0.01 2.01
0.001 2.001`;

const PY_EVERY = `def slope(f, x, h=1e-6):
    return (f(x + h) - f(x)) / h

for x in [-2, -1, 0, 1, 2]:
    print(x, round(slope(f, x), 3), 2 * x)`;
const OUT_EVERY = `-2 -4.0 -4
-1 -2.0 -2
0 0.0 0
1 2.0 2
2 4.0 4`;

const PY_RULES = `import sympy as sp
x = sp.symbols('x')
print(sp.diff(x**3, x))
print(sp.diff(sp.exp(x), x))
print(sp.diff(sp.log(x), x))
print(sp.diff(5*x, x))
print(sp.diff(x**3 + sp.exp(x), x))`;
const OUT_RULES = `3*x**2
exp(x)
1/x
5
3*x**2 + exp(x)`;

const PY_PART = `def g(x, y):
    return x ** 2 + y ** 2

h = 1e-6
print(g(1, 2))
dx = (g(1 + h, 2) - g(1, 2)) / h   # move x, freeze y
dy = (g(1, 2 + h) - g(1, 2)) / h   # move y, freeze x
print(round(dx, 3), round(dy, 3))`;
const OUT_PART = `5
2.0 4.0`;

const PY_GRAD = `grad = np.array([2 * 1, 2 * 2])   # at (1, 2)
print(grad)
print(np.linalg.norm(grad).round(2))
p = np.array([1.0, 2.0])
step = p - 0.1 * grad             # small step downhill
print(step, step @ step)          # g = x² + y²`;
const OUT_GRAD = `[2 4]
4.47
[0.8 1.6] 3.2000000000000006`;

const PY_CHAIN = `x = 2
u = 3 * x        # inner: u = 3x
y = u ** 2       # outer: y = u²
du_dx = 3
dy_du = 2 * u
print(u, y)
print(dy_du, du_dx, dy_du * du_dx)

s = sp.symbols('x')
print(sp.diff((3 * s) ** 2, s))
h = 1e-6
print(round((((3 * (2 + h)) ** 2) - 36) / h, 3))`;
const OUT_CHAIN = `6 36
12 3 36
18*x
36.0`;

const PY_SIG = `def sigmoid(x):
    return 1 / (1 + np.exp(-x))

xs = np.array([-4, -2, 0, 2, 4])
s = sigmoid(xs)
print(s.round(3))
print((s * (1 - s)).round(3))
for n in [1, 2, 5, 10]:
    print(n, 0.25 ** n)`;
const OUT_SIG = `[0.018 0.119 0.5   0.881 0.982]
[0.018 0.105 0.25  0.105 0.018]
1 0.25
2 0.0625
5 0.0009765625
10 9.5367431640625e-07`;

const PY_BP = `def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x, t = 2.0, 1.0          # input and target
w, b = 0.5, 0.0          # weights to learn

def loss(w, b):
    p = sigmoid(w * x + b)
    return (p - t) ** 2

# forward
z = w * x + b
p = sigmoid(z)
L = (p - t) ** 2
print(round(z, 3), round(p, 3), round(L, 4))

# backward: one local slope per link, multiplied
dL_dp = 2 * (p - t)
dp_dz = p * (1 - p)
dz_dw, dz_db = x, 1.0
dL_dw = dL_dp * dp_dz * dz_dw
dL_db = dL_dp * dp_dz * dz_db
print(round(dL_dp, 3), round(dp_dz, 3), round(dL_dw, 4), round(dL_db, 4))

# check with a tiny gap
h = 1e-6
print(round((loss(w + h, b) - loss(w, b)) / h, 4), round((loss(w, b + h) - loss(w, b)) / h, 4))

# one step downhill, learning rate 1
w2, b2 = w - 1.0 * dL_dw, b - 1.0 * dL_db
print(round(w2, 3), round(b2, 3), round(loss(w2, b2), 4))`;
const OUT_BP = `1.0 0.731 0.0723
-0.538 0.197 -0.2115 -0.1058
-0.2115 -0.1058
0.712 0.106 0.0317`;

const PY_AREA = `dx = 0.5
mid = np.arange(0, 3, dx) + dx / 2
print(mid)
print((f(mid) * dx).sum())
dx = 0.01
mid = np.arange(0, 3, dx) + dx / 2
print((f(mid) * dx).sum().round(6))`;
const OUT_AREA = `[0.25 0.75 1.25 1.75 2.25 2.75]
8.9375
8.999975`;

// ---------------------------------------------------------------- interview and practice
// added in December 2026 after a gap check (Python 3.13, NumPy 2.5.5, SciPy 1.18.1, SymPy)
const PY_JAC = `import numpy as np, sympy as sp
x, y = sp.symbols('x y')
g = sp.Matrix([x * y, sp.sin(x) + y ** 2])              # 2 inputs -> 2 outputs
J = g.jacobian([x, y])                                   # every output's slope for every input
print(J.tolist(), J.subs({x: 0, y: 2}).tolist())
f = x ** 2 + x * y + 2 * y ** 2                          # a bowl-shaped loss
H = sp.hessian(f, (x, y))                                # second derivatives: the curvature
print(H.tolist(), [round(float(v), 3) for v in H.eigenvals()])   # all positive -> convex bowl
print(sp.diff(x ** 2 * sp.sin(x), x), '|', sp.simplify(sp.diff(sp.exp(x) / (1 + sp.exp(x)), x)))   # product rule | quotient rule
h = np.array([0.1, 0.5, 1.0])
for n, approx in [(1, 1 + h), (2, 1 + h + h ** 2 / 2)]:   # Taylor: e^h near 0
    print('order', n, (np.exp(h) - approx).round(4).tolist())`;
const OUT_JAC = `[[y, x], [cos(x), 2*y]] [[2, 0], [1, 4]]
[[2, 1], [1, 4]] [1.586, 4.414]
x**2*cos(x) + 2*x*sin(x) | exp(x)/(exp(2*x) + 2*exp(x) + 1)
order 1 [0.0052, 0.1487, 0.7183]
order 2 [0.0002, 0.0237, 0.2183]`;
const PY_SMGRAD = `import numpy as np
z = np.array([2.0, 1.0, 0.1]); y = np.array([0.0, 1.0, 0.0])      # logits, true class 1
def loss(z):
    p = np.exp(z - z.max()); p /= p.sum()
    return -np.log(p @ y)
p = np.exp(z - z.max()); p /= p.sum()
analytic = p - y                                                    # the famous result: softmax + cross-entropy
eps = 1e-5
numeric = np.array([(loss(z + eps * e) - loss(z - eps * e)) / (2 * eps) for e in np.eye(3)])
print(p.round(4), round(loss(z), 4))
print(analytic.round(4), numeric.round(4))
print('relative error %.1e' % (np.linalg.norm(analytic - numeric) / np.linalg.norm(analytic + numeric)))
s = lambda t: 1 / (1 + np.exp(-t))
t = np.array([-4.0, 0.0, 4.0])
print((s(t) * (1 - s(t))).round(4), ((s(t + eps) - s(t - eps)) / (2 * eps)).round(4))   # sigmoid' = s(1 - s)`;
const OUT_SMGRAD = `[0.659  0.2424 0.0986] 1.417
[ 0.659  -0.7576  0.0986] [ 0.659  -0.7576  0.0986]
relative error 4.4e-12
[0.0177 0.25   0.0177] [0.0177 0.25   0.0177]`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const CA_QA = [
  card('1. What is a derivative, in plain words?', 'The slope of a function at one point: how fast the output changes when the input moves a tiny bit. For x² at x = 1 the gap slopes 3, 2.5, 2.1, 2.01 close in on 2 (step 3); the rule 2x gives it for every x (step 4).'),
  card('2. Why does machine learning need derivatives?', 'Training means lowering a loss. The derivative of the loss with respect to each weight says which way to nudge that weight and how hard. Without it you would have to guess. One step on one neuron cut the loss from 0.0723 to 0.0317 (step 10).'),
  card('3. What is a partial derivative?', 'The slope along one input while the others stay frozen. For g = x² + y² at (1, 2): 2 along x and 4 along y (step 6). A model has one partial derivative per weight.'),
  card('4. What is the gradient, and why step against it?', 'The vector of all partial derivatives, [2, 4] at (1, 2) (step 7). It points uphill, the way the function grows fastest. Gradient descent steps the other way: (1, 2) − 0.1 · [2, 4] = (0.8, 1.6), and g falls from 5 to 3.2.'),
  card('5. State the chain rule and why it matters.', 'The slope of functions inside functions is the product of the local slopes: for y = (3x)², 12 × 3 = 36 at x = 2 (step 8). Backpropagation is the chain rule applied from the loss back to every weight.'),
  card('6. Walk me through backprop on one neuron.', 'Forward: z = wx + b, p = σ(z), L = (p − t)². Backward: dL/dp · dp/dz · dz/dw = −0.538 × 0.197 × 2 = −0.2115 (step 10). Update: w ← w − lr · dL/dw. Then repeat for every batch.'),
  card('7. What is the vanishing gradient problem, and the fixes?', 'Backprop multiplies one slope per layer; sigmoid’s slope is at most 0.25, so 10 layers give at most 0.25¹⁰ ≈ 1e-6 (step 9). Fixes: ReLU (slope 1), careful weight initialisation, batch or layer normalisation, and residual connections.'),
  card('8. How do you tell a minimum from a maximum?', 'At both the slope is 0. The second derivative tells them apart: positive means curving up, a minimum; negative means a maximum. x³ − 3x has a maximum at −1 and a minimum at 1 (practice 4). In many dimensions, a flat point that curves up one way and down another is a saddle point.'),
  card('9. What is a gradient check?', 'Compare the slope from your formula with a tiny-gap estimate, (L(w + h) − L(w)) / h. On the neuron both gave −0.2115 (step 10). It catches wrong derivatives in hand-written layers.'),
  card('10. Which derivatives should you know by heart?', 'xⁿ → n·xⁿ⁻¹, eˣ → eˣ, ln x → 1/x (step 5); sigmoid σ → σ(1 − σ) (step 9); ReLU → 1 for x > 0, else 0; (p − t)² → 2(p − t). And the integral is the area under a curve, used for probabilities and AUC (step 11).'),
  card('11. What are the Jacobian and the Hessian?', 'The Jacobian is the matrix of first derivatives of several outputs with respect to several inputs; backprop chains Jacobians. The Hessian is the matrix of second derivatives of one output; its eigenvalues tell you the curvature: all positive means a convex bowl, mixed means a saddle (step 12).'),
  card('12. What is the gradient of softmax followed by cross-entropy?', 'p − y: predicted probabilities minus the one-hot label. For logits [2, 1, 0.1] and true class 1 it is [0.659, −0.758, 0.099] (step 13).'),
  card('13. How do you check that a gradient is right?', 'Finite differences: (loss(x + ε) − loss(x − ε)) / 2ε for each input, then compare with your formula by relative error. Here it was 4.4e−12; above about 1e−5 usually means a bug (step 13).'),
];

const CA_PRACTICE = [
  card('1. A derivative by hand', 'f(x) = 3x² + 2x. Use the rules to find f′(1), then check with a tiny gap.'),
  card('2. Chain rule', 'y = (2x + 1)³. Find dy/dx at x = 1 by multiplying the outer and inner slopes.'),
  card('3. Partial derivatives', 'g(x, y) = x²y + y. Find both partial derivatives at (2, 3), then check them with tiny gaps.'),
  card('4. Minimum, maximum or neither?', 'f(x) = x³ − 3x. Find where the slope is 0 and use the second derivative to say which is which. Then look at x³ near 0: why is it neither?'),
  card('5. Gradient descent on a parabola', 'Minimise (x − 3)² from x = 0 for 20 steps with learning rates 0.1 and 1.1. Where does each end up, and why?'),
  card('6. A Jacobian', 'Find the Jacobian of g(x, y) = (xy, x + y) at (1, 2) with finite differences.'),
  card('7. p − y', 'Logits [0, 0, 0] and true class 2. What is the softmax + cross-entropy gradient?'),
  card('8. Taylor', 'Approximate ln(1 + h) at h = 0.1 with h − h²/2 and compare with the true value.'),
  card('9. Say it out loud', 'Explain to a web developer, with no symbols, how a network learns from one wrong answer: forward, loss, backward, update.', 'keep'),
];

// ---------------------------------------------------------------- data
type XY = [number, number];
const f = (x: number) => x * x;
const XS = [-3, -2, -1, 0, 1, 2, 3];
const m = (n: number) => String(n).replace('-', '−');
const CURVE = fn(f, -3, 3);
/** The tangent to x² at a: slope 2a, drawn from a − w to a + w. */
const tangent = (a: number, w: number): XY[] => [[a - w, f(a) - 2 * a * w], [a + w, f(a) + 2 * a * w]];
const g2 = (x: number, y: number) => x * x + y * y;
const circle = (r: number): XY[] => Array.from({ length: 73 }, (_, i) => [r * Math.cos((i * Math.PI) / 36), r * Math.sin((i * Math.PI) / 36)] as XY);
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const HS = [1, 0.5, 0.1, 0.01, 0.001];
const MIDS = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '01-calculus',
  code,
  factsTitle: 'Slope at a point',
  factsFoot: 'The derivative is the slope you get as the gap h shrinks to zero.',
  steps: [
  {
    label: 'A function',
    title: 'A function turns a number into a number',
    kind: 'Concept',
    body: [
      'A <strong>function</strong> takes a number in and gives a number out. Here <code>f(x) = x²</code>: put in 3, get 9; put in −2, get 4. The table lists a few inputs and outputs, and the plane draws them as points.',
      'Fill in every x between those points and you get the smooth <strong>curve</strong>, a valley with its lowest point at x = 0. Calculus is the maths of how such a curve <em>changes</em>: where it goes up, where it goes down, and how fast.',
      'In AI the function is usually the <strong>loss</strong>: one number that says how wrong the model is. The input is the model’s weights. Training means finding the inputs where the loss is lowest, the bottom of the valley.',
    ],
    example: { title: 'Read the curve', steps: [
      'f(−3) = (−3)² = <strong>9</strong>: a negative times a negative is positive.',
      'f(0) = 0: the lowest point of the curve.',
      'f(2) = f(−2) = 4: the curve is the same on both sides of 0.',
    ] },
    note: { title: 'In AI', text: 'A real loss has millions of inputs, one per weight, but the questions are the same: which way is down, and how steep is it?' },
    plain: [
      { term: 'function, f(x)', means: 'A rule that takes a number in and gives one number out; f(x) means “f applied to x”.', everyday: 'A taxi rule: pay 2 plus 1 per km. A 3 km ride costs f(3) = 5.', ai: 'A model is a function: pixels in, a “cat” score out.' },
      { term: 'x² (x squared)', means: 'x times itself. The small raised 2 is a power: how many copies of x are multiplied.', everyday: 'A square tile 3 m wide covers 3² = 9 square metres.', ai: 'Squared error, (guess − answer)², is a common loss.' },
      { term: 'curve', means: 'The line you get by drawing every (x, f(x)) point and joining them up.', everyday: 'The up-and-down height line of a hiking trail on a map.', ai: 'Loss curves show how the error falls as training goes on.' },
      { term: 'loss / weights', means: 'Weights: the model’s adjustable numbers. Loss: one number for how wrong the model is with them.', everyday: 'Weights are the oven knobs; loss is how burnt the cake came out.', ai: 'Training turns the weights to make the loss as small as it can.' },
    ],
    lines: span(code, 'def f(x)', 'return x ** 2'),
    facts: [
      { label: 'f(x)', value: 'x²', hint: 'the function' },
      { label: 'f(3)', value: '9' },
      { label: 'f(−2)', value: '4' },
      { label: 'Lowest', value: 'x = 0', hint: 'f = 0', hot: true },
    ],
    view: () => row(
      table({ title: 'f(x) = x²', cols: ['x', 'f(x)'], rows: XS.map((x) => [m(x), f(x)]), wave: true,
        rowTone: (i) => (XS[i] === 0 ? 'keep' : ''), colTone: (j) => (j === 1 ? 'hot' : '') }),
      plane({ x: [-3, 3], y: [0, 9], unit: 40, unitY: 26, title: 'y = x²',
        paths: [{ pts: CURVE }],
        points: XS.map((x) => ({ at: [x, f(x)] as XY, tone: x === 0 ? 'keep' as const : 'hot' as const })) }),
      col(
        codeBox(PY_FN, 'python', 'function.py'),
        output(OUT_FN, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Slope',
    title: 'Slope: how fast it climbs',
    kind: 'Step',
    body: [
      'Pick two points on the curve: A at x = 1 (height 1) and B at x = 2 (height 4). Going from A to B you move <strong>1 to the right</strong> (the <em>run</em>) and <strong>3 up</strong> (the <em>rise</em>).',
      'The <strong>slope</strong> is rise divided by run: <code>(f(2) − f(1)) / (2 − 1) = 3 / 1 = 3</code>. It says “for every step right, the curve climbs 3”. The straight line through A and B is called a <em>chord</em>.',
      'But this is only an <strong>average</strong> over the whole gap. From x = 1 to x = 3 the average is 4, a different answer, because the curve gets steeper as it goes. We want the slope <em>at</em> one point.',
    ],
    example: { steps: [
      'Rise: f(2) − f(1) = 4 − 1 = <strong>3</strong>.',
      'Run: 2 − 1 = <strong>1</strong>.',
      'Slope: 3 / 1 = <strong>3</strong>.',
      'Wider gap, 1 → 3: (9 − 1) / 2 = <strong>4</strong>. Same start, different slope.',
    ] },
    note: { title: 'Sign', text: 'A positive slope means the curve goes up as x grows, a negative slope means it goes down, and 0 means flat.' },
    plain: [
      { term: 'slope', means: 'How much the output goes up for each 1 step right in x; negative means it goes down.', everyday: 'A road that climbs 10 m for every 100 m forward has slope 0.1.', ai: 'The slope of the loss tells training which way to turn each weight.' },
      { term: 'rise / run', means: 'Rise: how far up you move. Run: how far right. Slope = rise ÷ run.', everyday: 'A ramp rising 1 m over 4 m of floor: slope 1 ÷ 4 = 0.25.', ai: 'Each training step uses the rise ÷ run of the loss for a tiny run.' },
      { term: 'chord', means: 'A straight line joining two points on a curve.', everyday: 'A rope pulled tight between two hilltops.', ai: 'A rough slope from two nearby points, used to check computed gradients.' },
      { term: 'average slope', means: 'The slope over a whole stretch, not at one spot; it hides changes in between.', everyday: '120 km in 2 hours averages 60 km/h, even if you stopped once.', ai: 'Loss change over many steps shows the trend, not the slope right now.' },
    ],
    lines: span(code, '# slope between', '(f(2) - f(1))'),
    facts: [
      { label: 'A', value: '(1, 1)' },
      { label: 'B', value: '(2, 4)' },
      { label: 'Rise ÷ run', value: '3 ÷ 1' },
      { label: 'Slope', value: '3', hint: 'an average', hot: true },
    ],
    view: () => row(
      plane({ x: [0, 3], y: [0, 9], unit: 70, unitY: 26, title: 'chord from A to B',
        paths: [
          { pts: fn(f, 0, 3) },
          { pts: [[0.5, -0.5], [2.6, 5.8]], tone: 'a' },
          { pts: [[1, 1], [2, 1]], tone: 'b', dash: true, thin: true },
          { pts: [[2, 1], [2, 4]], tone: 'keep', dash: true, thin: true },
        ],
        points: [
          { at: [1, 1], label: 'A (1, 1)', side: 'left', tone: 'hot' },
          { at: [2, 4], label: 'B (2, 4)', side: 'left', tone: 'hot' },
          { at: [1.5, 1], label: 'run 1', side: 'below', ghost: true },
          { at: [2, 2.5], label: 'rise 3', side: 'right', tone: 'keep', ghost: true },
        ] }),
      col(
        table({ title: 'rise ÷ run', cols: ['from', 'to', 'rise', 'run', 'slope'], wave: true,
          rows: [['x = 1', 'x = 2', 3, 1, 3], ['x = 1', 'x = 3', 8, 2, 4]],
          rowTone: (i) => (i === 0 ? 'a' : ''), colTone: (j) => (j === 4 ? 'hot' : '') }),
        codeBox(PY_SLOPE, 'python', 'slope.py'),
        output(OUT_SLOPE, { title: 'Output', tone: (i) => (i === 0 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Derivative',
    title: 'Shrink the gap: the derivative',
    kind: 'Step',
    body: [
      'Keep A at x = 1 and move B closer: the gap <code>h</code> goes 1, 0.5, 0.1, 0.01, 0.001. Each time, work out the slope of the chord again. The table shows the slope going <strong>3, 2.5, 2.1, 2.01, 2.001</strong>.',
      'It gets closer and closer to <strong>2</strong>. That value is the <strong>derivative</strong> of f at x = 1, written <code>f′(1) = 2</code>: the slope of the curve exactly at that point.',
      'On the plane, the chords (dashed) tilt down as B moves in, until the line only touches the curve at A. That touching line is the <strong>tangent</strong>, and its slope is the derivative.',
    ],
    example: { title: 'h = 0.1', steps: [
      'f(1 + 0.1) = 1.1² = 1.21.',
      'Rise: 1.21 − 1 = 0.21. Run: 0.1.',
      'Slope: 0.21 / 0.1 = <strong>2.1</strong>.',
      'In general (f(1 + h) − f(1)) / h = 2 + h, so as h → 0 the slope → <strong>2</strong>.',
    ] },
    note: { title: 'Picture it', text: 'Zoom in far enough on any smooth curve and it looks like a straight line. The derivative is the slope of that line.' },
    plain: [
      { term: 'h (the gap)', means: 'A small distance added to x to get a second point, x + h.', everyday: 'Timing your speed over the last 1 second instead of the last hour.', ai: 'Code checks gradients with a tiny h, such as 0.001.' },
      { term: 'h → 0 (a limit)', means: 'The arrow means “gets closer and closer to”. The limit is the value the answer settles on.', everyday: 'Slopes 2.1, 2.01, 2.001 head for 2, though no step lands exactly on it.', ai: 'Derivatives, the core of training, are defined by this limit.' },
      { term: 'derivative, f′(1)', means: 'The slope at exactly one point. The mark ′ (“f prime”) means “derivative of f”; f′(1) is it at x = 1.', everyday: 'A speedometer: your speed right now, not your average for the trip.', ai: 'Training uses the derivative of the loss for every weight.' },
      { term: 'tangent', means: 'The straight line that just touches the curve at one point, with the same slope there.', everyday: 'A ruler resting on a ball touches it at one spot.', ai: 'Gradient descent follows the tangent’s tilt for one small step.' },
    ],
    lines: span(code, '# shrink the gap', '(f(1 + h) - f(1)) / h'),
    facts: [
      { label: 'At x', value: '1' },
      { label: 'Gap h', value: '→ 0', hint: 'run' },
      { label: 'Slope', value: '2 + h' },
      { label: 'f′(1)', value: '2', hint: 'the derivative', hot: true },
    ],
    view: () => row(
      table({ title: 'shrinking h', cols: ['h', 'f(1 + h)', 'slope'], wave: true,
        rows: HS.map((h) => [h, +f(1 + h).toFixed(6), +(2 + h).toFixed(3)]),
        rowTone: (i) => (i === HS.length - 1 ? 'keep' : ''), colTone: (j) => (j === 2 ? 'hot' : '') }),
      plane({ x: [0, 3], y: [0, 5], unit: 76, unitY: 46, title: 'chords → tangent at x = 1',
        paths: [
          { pts: fn(f, 0, 2.25) },
          { pts: [[0.5, -0.5], [2.15, 4.45]], tone: 'b', dash: true, thin: true },
          { pts: [[0.5, -0.25], [2.2, 4.0]], tone: 'b', dash: true, thin: true },
          { pts: [[0.5, 0], [2.5, 4]], tone: 'keep' },
        ],
        points: [
          { at: [2, 4], ghost: true, label: 'h = 1', side: 'left' },
          { at: [1.5, 2.25], ghost: true, label: 'h = 0.5', side: 'left' },
          { at: [1, 1], tone: 'hot', label: 'A', side: 'left' },
          { at: [1.5, 2], label: 'tangent', side: 'right', tone: 'keep', ghost: true },
        ] }),
      col(
        codeBox(PY_LIMIT, 'python', 'derivative.py'),
        output(OUT_LIMIT, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Every x',
    title: 'A slope for every x',
    kind: 'Result',
    body: [
      'Do the same at every x and a pattern shows: the slope is always <strong>2x</strong>. So the derivative is itself a function, <code>f′(x) = 2x</code>. Put in any x and it gives you the slope of x² there.',
      'Left of 0 the slope is <strong>negative</strong> (the curve goes down), right of 0 it is <strong>positive</strong> (up), and at x = 0 it is exactly <strong>0</strong>: the tangent is flat. The three short lines on the plane are the tangents at −2, 0 and 2.',
      'The code checks the rule: a tiny gap (h = 0.000001) gives the same slopes as <code>2 * x</code>.',
    ],
    example: { steps: [
      'f′(−2) = 2 · (−2) = <strong>−4</strong>: steep, going down.',
      'f′(0) = 2 · 0 = <strong>0</strong>: flat, the bottom of the valley.',
      'f′(2) = 2 · 2 = <strong>4</strong>: steep, going up.',
    ] },
    note: { title: 'Key idea', text: 'Slope 0 marks a flat spot. Training a model is a search for the flat spot at the bottom of the loss.' },
    plain: [
      { term: 'f′(x) (the slope rule)', means: 'A function that gives the slope of f at any x you put in.', everyday: 'For x², f′(x) = 2x: at x = 3 the slope is 6, at x = −1 it is −2.', ai: 'Libraries build the slope rule of the loss for each weight automatically.' },
      { term: 'flat spot (slope 0)', means: 'A point where the tangent is level: often the bottom of a valley or the top of a hill.', everyday: 'The lowest point of a bowl, where a marble comes to rest.', ai: 'Training stops improving when the loss reaches a flat spot.' },
      { term: '· (times)', means: 'A raised dot means multiply: 2 · x is 2 times x.', everyday: '3 boxes · 4 eggs = 12 eggs.', ai: 'Neuron formulas are full of weight · input.' },
      { term: '1e-6', means: 'Short for 1 × 10⁻⁶ = 0.000001: the number after e says how many places the point moves.', everyday: '1e-6 of a metre is a micrometre, far thinner than a hair.', ai: 'Learning rates like 1e-4 and tiny gaps like 1e-6 are written this way.' },
    ],
    lines: span(code, '# the rule for every x', 'return 2 * x'),
    facts: [
      { label: 'f(x)', value: 'x²' },
      { label: 'f′(x)', value: '2x', hint: 'the slope rule', hot: true },
      { label: 'f′(−2)', value: '−4', hint: 'down' },
      { label: 'f′(0)', value: '0', hint: 'flat' },
    ],
    view: () => row(
      table({ title: 'slope at each x', cols: ['x', 'f(x)', 'f′(x) = 2x'], wave: true,
        rows: [-2, -1, 0, 1, 2].map((x) => [m(x), f(x), m(2 * x)]),
        cellTone: (i, j) => (j < 2 ? '' : i < 2 ? 'null' : i > 2 ? 'keep' : 'a'),
        check: { head: 'curve', cell: (i) => (i < 2 ? 'down' : i > 2 ? 'up' : 'flat'), tone: (i) => (i < 2 ? 'null' : i > 2 ? 'keep' : 'a') } }),
      plane({ x: [-4, 3], y: [0, 9], unit: 36, unitY: 26, title: 'tangents at −2, 0, 2',
        paths: [
          { pts: CURVE },
          { pts: tangent(-2, 0.9), tone: 'drop' },
          { pts: tangent(0, 0.9), tone: 'a' },
          { pts: tangent(2, 0.9), tone: 'keep' },
        ],
        points: [
          { at: [-2, 4], tone: 'drop', label: 'slope −4', side: 'left' },
          { at: [0, 0], tone: 'a', label: 'slope 0', side: 'above' },
          { at: [2, 4], tone: 'keep', label: 'slope 4', side: 'right' },
        ] }),
      col(
        codeBox(PY_EVERY, 'python', 'every_x.py'),
        output(OUT_EVERY, { title: 'Output', tone: (i) => (i < 2 ? 'drop' : i > 2 ? 'keep' : 'a') }),
      ),
    ),
  },
  {
    label: 'Rules',
    title: 'A few rules cover almost everything',
    kind: 'Concept',
    body: [
      'You rarely shrink gaps by hand. A few <strong>rules of differentiation</strong> give the derivative straight away, and four of them cover most functions in AI.',
      '<strong>Power</strong>: bring the power down in front and lower it by one, so x³ → 3x². <strong>Exponential</strong>: eˣ is its own derivative. <strong>Log</strong>: ln x → 1/x. <strong>Sum</strong>: differentiate each part on its own and add; a constant in front just comes along, (5x)′ = 5.',
      '<strong>SymPy</strong> is a Python library that does algebra with symbols. <code>sp.diff</code> applies these rules for you and prints the result as a formula.',
    ],
    example: { title: 'x³ + eˣ', steps: [
      'Power rule on x³: 3 · x³⁻¹ = <strong>3x²</strong>.',
      'Exponential rule on eˣ: <strong>eˣ</strong>.',
      'Sum rule: add them → <strong>3x² + eˣ</strong>, which is what SymPy prints as <code>3*x**2 + exp(x)</code>.',
    ] },
    note: { title: 'Check', text: 'The power rule also gives last step’s answer: x² → 2 · x¹ = 2x.' },
    plain: [
      { term: 'power rule: xⁿ → n · xⁿ⁻¹', means: 'Bring the power n down in front, then lower the power by 1.', everyday: 'x³ → 3x², so at x = 2 the slope of x³ is 3 · 4 = 12.', ai: 'Gives the slope of a squared-error loss in one move.' },
      { term: 'eˣ (exponential)', means: 'e is a fixed number, about 2.718. eˣ grows faster and faster, and its slope equals itself.', everyday: 'Money that doubles each year: 1, 2, 4, 8; the growth itself keeps growing.', ai: 'Softmax uses eˣ to turn model scores into probabilities.' },
      { term: 'ln x (natural log)', means: 'The power you put on e to get x: ln(e) = 1, ln(1) = 0. Its slope is 1/x.', everyday: 'Like “how many doublings reach 8?” (3), but counting in e instead of 2.', ai: 'Cross-entropy loss takes −ln of the probability given to the right answer.' },
      { term: 'SymPy, sp.diff', means: 'A Python library that works with symbols like x; sp.diff(expr, x) returns the derivative as a formula.', everyday: 'A calculator that answers with a formula instead of a number.', ai: 'Handy for checking a slope worked out by hand before trusting your code.' },
    ],
    lines: span(code, '# rules do the work', 'sp.diff'),
    facts: [
      { label: 'x³ →', value: '3x²' },
      { label: 'eˣ →', value: 'eˣ' },
      { label: 'ln x →', value: '1/x' },
      { label: 'x³ + eˣ →', value: '3x² + eˣ', hot: true },
    ],
    view: () => row(
      table({ title: 'four rules', cols: ['rule', 'function', 'derivative', 'example'], wave: true,
        rows: [
          ['power', 'xⁿ', 'n · xⁿ⁻¹', 'x³ → 3x²'],
          ['exponential', 'eˣ', 'eˣ', 'eˣ → eˣ'],
          ['log', 'ln x', '1 / x', 'ln x → 1/x'],
          ['sum', 'f + g', 'f′ + g′', '5x → 5'],
        ],
        colTone: (j) => (j === 2 ? 'hot' : ''), caption: 'Together: x³ + eˣ → <strong>3x² + eˣ</strong>.' }),
      col(
        codeBox(PY_RULES, 'python', 'rules.py'),
        output(OUT_RULES, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Partials',
    title: 'Two inputs: partial derivatives',
    kind: 'Concept',
    body: [
      'Now the function has two inputs: <code>g(x, y) = x² + y²</code>, a bowl. The grid shows its value for each pair; the point we look at is (1, 2), where g = 5.',
      'A <strong>partial derivative</strong> changes one input and <strong>freezes</strong> the others. Freeze y = 2 and move along the amber row: only x² changes, so the slope is <code>∂g/∂x = 2x = 2</code>. Freeze x = 1 and move along the green column: <code>∂g/∂y = 2y = 4</code>.',
      'The ∂ sign (a curly d) just means “partial”: the derivative in one direction, with everything else held still.',
    ],
    example: { steps: [
      'g(1, 2) = 1 + 4 = <strong>5</strong>.',
      'Freeze y = 2: g = x² + 4. The 4 is a constant, so ∂g/∂x = 2x = 2 · 1 = <strong>2</strong>.',
      'Freeze x = 1: g = 1 + y². ∂g/∂y = 2y = 2 · 2 = <strong>4</strong>.',
      'The code moves one input by a tiny h and gets the same: 2.0 and 4.0.',
    ] },
    note: { title: 'In AI', text: 'A model’s loss has one input per weight, often billions. Backprop finds the partial derivative for every one of them.' },
    plain: [
      { term: 'g(x, y) (two inputs)', means: 'A function that needs two inputs, x and y, to give one output.', everyday: 'Area of a rectangle: g(3, 2) = 3 × 2 = 6.', ai: 'A loss takes every weight as an input, often billions of them.' },
      { term: 'partial derivative', means: 'The slope when you change one input and keep all the others frozen.', everyday: 'Rectangle 3 × 2: widen it by 1 and the area grows by 2, the frozen height.', ai: 'Tells how the loss changes if just one weight is nudged.' },
      { term: '∂g/∂x, ∂g/∂y', means: '∂ is a curly d meaning “partial”. ∂g/∂x is the slope of g when only x moves.', everyday: 'For x² + y² at (1, 2): ∂g/∂x = 2 and ∂g/∂y = 4.', ai: 'Code names like dW stand for ∂loss/∂W, the partial for weight W.' },
      { term: 'backprop', means: 'Short for backpropagation: the method that finds the partial derivative of the loss for every weight.', everyday: 'Tracing a wrong bill back line by line to see which item caused it.', ai: 'Runs on every training batch of every neural network.' },
    ],
    lines: span(code, '# two inputs', 'return x ** 2 + y ** 2'),
    facts: [
      { label: 'g(x, y)', value: 'x² + y²' },
      { label: 'At (1, 2)', value: 'g = 5' },
      { label: '∂g/∂x', value: '2', hint: '2x, y frozen', hot: true },
      { label: '∂g/∂y', value: '4', hint: '2y, x frozen', hot: true },
    ],
    view: () => {
      const gx = [-1, 0, 1, 2, 3], gy = [3, 2, 1, 0];
      return row(
        table({ title: 'g(x, y) = x² + y²', cols: gx.map((x) => `x = ${m(x)}`), lead: (i) => `y = ${gy[i]}`, wave: true,
          rows: gy.map((y) => gx.map((x) => g2(x, y))),
          cellTone: (i, j) => (gy[i] === 2 && gx[j] === 1 ? 'hot' : gy[i] === 2 ? 'a' : gx[j] === 1 ? 'keep' : ''),
          caption: 'Amber row: y frozen at 2. Green column: x frozen at 1. Blue: the point (1, 2).' }),
        col(
          codeBox(PY_PART, 'python', 'partials.py'),
          output(OUT_PART, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
        ),
      );
    },
  },
  {
    label: 'Gradient',
    title: 'The gradient: all partials in one vector',
    kind: 'Result',
    body: [
      'Put the partial derivatives in a vector and you get the <strong>gradient</strong>, written ∇g (“del g”). At (1, 2) it is <code>∇g = [2, 4]</code>.',
      'The plane looks at the bowl from above. Each circle is a <strong>contour</strong>: all points with the same height (g = 1, 4, 5, 9). The gradient arrow points straight across the circles, the way of <strong>steepest climb</strong>. Its opposite, −∇g, is the fastest way down, towards the bottom at (0, 0).',
      'Take a small step against the gradient: (1, 2) − 0.1 · [2, 4] = (0.8, 1.6), and g drops from 5 to 3.2. Repeat that and you have <strong>gradient descent</strong>, the Optimization lesson.',
    ],
    example: { steps: [
      '∇g = [∂g/∂x, ∂g/∂y] = [2, 4].',
      'Length: √(2² + 4²) = √20 ≈ <strong>4.47</strong>: how steep it is there.',
      'Step: [1, 2] − 0.1 · [2, 4] = [1 − 0.2, 2 − 0.4] = <strong>[0.8, 1.6]</strong>.',
      'New height: 0.8² + 1.6² = 0.64 + 2.56 = <strong>3.2</strong> (Python prints 3.2000000000000006: float rounding).',
    ] },
    note: { title: 'Size matters too', text: 'The longer the gradient, the steeper the slope. At the bottom of the bowl it is [0, 0]: nowhere left to go down.' },
    plain: [
      { term: 'vector, and its length', means: 'A list of numbers in order, like [2, 4]. Its length √(2² + 4²) ≈ 4.47 (√ = square root) is its size.', everyday: 'Directions “2 blocks east, 4 blocks north” form the vector [2, 4].', ai: 'Weights, word meanings and gradients are all stored as vectors.' },
      { term: 'gradient, ∇g', means: 'The vector of all partial derivatives; ∇ (“del”) means “gradient of”. It points the steepest way up.', everyday: 'On a hillside, the arrow pointing straight uphill from where you stand.', ai: 'Each training step computes the gradient of the loss for all weights.' },
      { term: 'contour', means: 'A line joining all points that have the same height.', everyday: 'Rings on a hiking map: every point on one ring is, say, 500 m high.', ai: 'Loss plots use contours to show the valley training walks down.' },
      { term: 'gradient descent', means: 'Take a small step (here 0.1 · ∇g) against the gradient, again and again, to walk downhill.', everyday: 'Walking down a foggy hill by always stepping where it drops most.', ai: 'The basic way nearly every neural network is trained.' },
    ],
    lines: span(code, 'grad = np.array', 'p = np.array'),
    facts: [
      { label: '∇g at (1, 2)', value: '[2, 4]', hot: true },
      { label: 'Length', value: '4.47', hint: '√20' },
      { label: 'After a step', value: '(0.8, 1.6)' },
      { label: 'g', value: '5 → 3.2', hint: 'went down' },
    ],
    view: () => row(
      plane({ x: [-3, 4], y: [-3, 4], unit: 38, title: 'contours of g, seen from above',
        paths: [
          { pts: circle(1), tone: 'b', thin: true },
          { pts: circle(2), tone: 'b', thin: true },
          { pts: circle(Math.sqrt(5)), tone: 'hot', thin: true, dash: true },
          { pts: circle(3), tone: 'b', thin: true },
        ],
        arrows: [
          { from: [1, 2], to: [1.8, 3.6], label: '∇g = [2, 4]', tone: 'drop', side: 'right' },
          { from: [1, 2], to: [0.4, 0.8], label: '−∇g', tone: 'keep', side: 'right' },
        ],
        points: [
          { at: [1, 2], tone: 'hot', label: '(1, 2)', side: 'right' },
          { at: [0.8, 1.6], tone: 'keep', ghost: true },
          { at: [0, 0], tone: 'a', label: 'bottom', side: 'below' },
        ] }),
      col(
        table({ title: 'one step downhill', cols: ['', 'x', 'y', 'g'], wave: true,
          rows: [['start', 1, 2, 5], ['∇g', 2, 4, ''], ['− 0.1 · ∇g', 0.8, 1.6, 3.2]],
          rowTone: (i) => (i === 1 ? 'b' : i === 2 ? 'keep' : '') }),
        codeBox(PY_GRAD, 'python', 'gradient.py'),
        output(OUT_GRAD, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Chain rule',
    title: 'The chain rule: how backprop works',
    kind: 'Why it matters',
    body: [
      'A model is functions inside functions. Here x = 2 goes through <strong>×3</strong> to make u = 6, then through <strong>square</strong> to make y = 36. So y = (3x)².',
      'The <strong>chain rule</strong> says: the slope of the whole chain is the slopes of the links <strong>multiplied</strong>. The inner link u = 3x has slope 3. The outer link y = u² has slope 2u = 12. So dy/dx = 12 × 3 = <strong>36</strong>.',
      'Neural networks learn by doing exactly this, link by link, from the loss back to every weight. Going backwards through the chain is called <strong>backpropagation</strong>.',
    ],
    example: { title: 'Forward, then back', steps: [
      'Forward: x = 2 → u = 3 · 2 = 6 → y = 6² = <strong>36</strong>.',
      'Local slopes: du/dx = 3; dy/du = 2u = 2 · 6 = 12.',
      'Back: dy/dx = dy/du · du/dx = 12 · 3 = <strong>36</strong>.',
      'Check: (3x)² = 9x², whose derivative is 18x; at x = 2 that is 36. SymPy and a tiny-gap test agree.',
    ] },
    note: { title: 'In practice', text: 'You never do this by hand: PyTorch records the chain while the model runs and multiplies the slopes backwards when you call loss.backward().' },
    plain: [
      { term: 'functions inside functions', means: 'The output of one function is the input of the next: y = (3x)² is “× 3”, then “square”.', everyday: 'Price → add 10% tax → add 5 for delivery: each step feeds the next.', ai: 'A network is a stack of layers, each a function feeding the next.' },
      { term: 'chain rule', means: 'The slope of a chain is the slopes of its links multiplied together.', everyday: 'Gears: A spins B 3× as fast, B spins C 2× as fast, so A spins C 6× as fast.', ai: 'The maths backprop uses to reach every weight.' },
      { term: 'dy/dx, dy/du, du/dx', means: 'd means “a tiny change in”; dy/dx is the slope of y as x moves. Not a real fraction, but it chains like one.', everyday: 'dy/du = 12 and du/dx = 3 give dy/dx = 12 × 3 = 36, as if du cancels.', ai: 'Gradients in papers are written this way, like dLoss/dw.' },
      { term: 'PyTorch, loss.backward()', means: 'PyTorch is a Python library for neural networks; loss.backward() runs backprop for you.', everyday: 'A spreadsheet that remembers every formula and can trace any cell back.', ai: 'One line that fills in the gradient of every weight before an update.' },
    ],
    lines: span(code, '# chain rule', 'dy_dx ='),
    facts: [
      { label: 'x', value: '2', hint: 'input' },
      { label: 'u = 3x', value: '6', hint: 'du/dx = 3' },
      { label: 'y = u²', value: '36', hint: 'dy/du = 12' },
      { label: 'dy/dx', value: '36', hint: '12 × 3', hot: true },
    ],
    view: () => row(
      col(
        row(
          callout('x = <strong>2</strong>', 'a'),
          arrow('× 3'),
          callout('u = <strong>6</strong>', 'a'),
          arrow('square'),
          callout('y = <strong>36</strong>', 'a'),
        ),
        table({ title: 'link by link', cols: ['link', 'value', 'local slope'], wave: true,
          rows: [['u = 3x', 6, 'du/dx = 3'], ['y = u²', 36, 'dy/du = 2u = 12'], ['whole chain', '', 'dy/dx = 12 × 3 = 36']],
          rowTone: (i) => (i === 2 ? 'keep' : ''), colTone: (j) => (j === 2 ? 'hot' : '') }),
      ),
      col(
        codeBox(PY_CHAIN, 'python', 'chain.py'),
        output(OUT_CHAIN, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Vanishing',
    title: 'Sigmoid and the vanishing gradient',
    kind: 'Concept',
    body: [
      'The <strong>sigmoid</strong> σ(x) = 1 / (1 + e⁻ˣ) squashes any number into the range 0 … 1 (blue curve). It was the classic activation in neural networks.',
      'Its slope is σ′ = σ · (1 − σ) (amber curve). It is highest at x = 0, and even there it is only <strong>0.25</strong>; far from 0 it is almost flat.',
      'Backprop multiplies one slope per layer (the chain rule). Through 10 sigmoid layers that is at most 0.25¹⁰ ≈ <strong>0.000001</strong>. The first layers get almost no signal and barely learn: the gradient has <em>vanished</em>.',
    ],
    example: { steps: [
      'σ(0) = 1 / (1 + 1) = 0.5, so σ′(0) = 0.5 · 0.5 = <strong>0.25</strong>.',
      'σ(4) ≈ 0.982, so σ′(4) ≈ 0.982 · 0.018 ≈ <strong>0.018</strong>.',
      '0.25 × 0.25 = 0.0625 (2 layers); 0.25¹⁰ ≈ <strong>9.5 × 10⁻⁷</strong> (10 layers).',
    ] },
    note: { title: 'The fix', text: 'ReLU, max(0, x), has slope 1 for positive inputs, so the product does not shrink. That is a big reason deep networks became trainable.' },
    plain: [
      { term: 'sigmoid, σ(x)', means: 'σ (sigma) is the squash 1 / (1 + e⁻ˣ), where e⁻ˣ means 1 / eˣ. The output is always between 0 and 1.', everyday: 'A dimmer: σ(−4) ≈ 0.02 (almost off), σ(0) = 0.5, σ(4) ≈ 0.98 (almost on).', ai: 'Turns a score into a probability, such as “80% spam”.' },
      { term: 'layer / activation', means: 'A layer is one stage of a network; its activation is the bend applied to each of its outputs.', everyday: 'A factory line: each station (layer) works on the item, then passes it on.', ai: 'Without activations, many stacked layers would act like just one.' },
      { term: 'vanishing gradient', means: 'Slopes multiplied over many layers shrink towards 0, so the early layers barely learn.', everyday: '0.25 multiplied by itself 10 times ≈ 0.000001: a whisper passed through 10 rooms.', ai: 'Made deep sigmoid networks hard to train for years.' },
      { term: 'ReLU, max(0, x)', means: 'Keep x if it is positive, else give 0; max picks the larger of the two.', everyday: 'max(0, −3) = 0 and max(0, 5) = 5, like a balance that never shows below zero.', ai: 'The usual activation in deep networks; slope 1 keeps the signal strong.' },
    ],
    lines: span(code, '# sigmoid', '0.25 ** 10'),
    facts: [
      { label: 'σ(0)', value: '0.5' },
      { label: 'Max σ′', value: '0.25', hint: 'at x = 0', hot: true },
      { label: '10 layers', value: '≤ 0.25¹⁰', hint: '≈ 1e-6' },
      { label: 'ReLU slope', value: '1', hint: 'for x > 0' },
    ],
    view: () => row(
      col(
        plane({ x: [-6, 6], y: [0, 1], unit: 24, unitY: 180, step: 2, stepY: 0.25, title: 'σ(x) and its slope σ′(x)',
          paths: [
            { pts: fn(sigmoid, -6, 6) },
            { pts: fn((x) => sigmoid(x) * (1 - sigmoid(x)), -6, 6), tone: 'a' },
          ],
          points: [
            { at: [0, 0.5], tone: 'hot', label: 'σ(0) = 0.5', side: 'right' },
            { at: [0, 0.25], tone: 'a', label: 'σ′(0) = 0.25', side: 'right' },
          ] }),
        table({ title: 'slope after n layers', cols: ['layers', '0.25ⁿ'], wave: true,
          rows: [[1, '0.25'], [2, '0.0625'], [5, '0.00098'], [10, '0.00000095']],
          cellTone: (i) => (i === 3 ? 'null' : '') }),
      ),
      col(
        codeBox(PY_SIG, 'python', 'sigmoid.py'),
        output(OUT_SIG, { title: 'Output', tone: (i) => (i === 1 ? 'a' : i === 5 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Backprop by hand',
    title: 'Backprop by hand: one neuron, one step downhill',
    kind: 'Why it matters',
    body: [
      'Now put the pieces together on the smallest possible network: <strong>one neuron</strong>. It takes x = 2, computes <code>z = w·x + b</code>, squashes it with the sigmoid into a prediction p, and the <strong>loss</strong> L = (p − t)² says how far p is from the target t = 1. The weights start at w = 0.5, b = 0.',
      '<strong>Forward pass</strong>: z = 0.5 · 2 + 0 = 1, p = σ(1) = 0.731, L = (0.731 − 1)² = <strong>0.0723</strong>. <strong>Backward pass</strong>: the chain rule, one local slope per link: dL/dp = 2(p − t) = −0.538, dp/dz = p(1 − p) = 0.197 (the sigmoid slope from the last step), dz/dw = x = 2. Multiply: <strong>dL/dw = −0.2115</strong>. For the bias dz/db = 1, so dL/db = −0.1058.',
      'Both slopes are negative, so raising w and b lowers the loss. One <strong>gradient descent</strong> step with learning rate 1 (the Gradient step, and the Optimization lesson): w = 0.5 + 0.2115 = 0.712, b = 0.106, and the loss falls from 0.0723 to <strong>0.0317</strong>. A real network repeats exactly this for millions of weights.',
    ],
    example: { title: 'The whole loop in four lines', steps: [
      'Forward: x = 2 → z = 1 → p = 0.731 → L = 0.0723.',
      'Back: −0.538 × 0.197 × 2 = <strong>−0.2115</strong> = dL/dw.',
      'Check: the tiny-gap slope (L(w + h) − L(w)) / h also gives −0.2115. This is a <strong>gradient check</strong>.',
      'Update: w ← w − 1 · (−0.2115) = 0.712; new loss 0.0317, less than half.',
    ] },
    note: { title: 'In practice', text: 'PyTorch does the backward pass for you (loss.backward()), then an optimizer does the update. When you write a layer yourself, a gradient check against the tiny-gap slope is how you prove your derivative is right.' },
    plain: [
      { term: 'forward pass', means: 'Run the input through the model to get a prediction, then the loss.', everyday: 'Bake the cake, then taste it.', ai: 'model(x) in PyTorch, then loss_fn(prediction, target).' },
      { term: 'loss', means: 'One number that says how wrong the prediction is; lower is better. Here the squared gap (p − t)².', everyday: 'How far your dart landed from the bullseye.', ai: 'Training means pushing this number down.' },
      { term: 'backward pass', means: 'The chain rule from the loss back to every weight: multiply the local slopes along the way.', everyday: 'Tracing a burnt cake back: oven too hot? left in too long?', ai: 'loss.backward() fills in dL/dw for every weight.' },
      { term: 'gradient check', means: 'Compare the slope from the chain rule with a tiny-gap estimate; they should match.', everyday: 'Checking a sum on a calculator after doing it by hand.', ai: 'The standard test for a hand-written layer or loss.' },
    ],
    lines: span(code, '# one neuron', 'w = w - lr'),
    facts: [
      { label: 'p = σ(wx + b)', value: '0.731' },
      { label: 'Loss', value: '0.0723' },
      { label: 'dL/dw', value: '−0.2115', hot: true },
      { label: 'Loss after 1 step', value: '0.0317' },
    ],
    view: () => row(
      col(
        row(
          callout('x = <strong>2</strong>', 'a'),
          arrow('w·x + b'),
          callout('z = <strong>1</strong>', 'a'),
          arrow('σ'),
          callout('p = <strong>0.731</strong>', 'a'),
          arrow('(p − t)²'),
          callout('L = <strong>0.0723</strong>', 'a'),
        ),
        table({ title: 'backward, link by link', cols: ['link', 'local slope', 'value'], wave: true,
          rows: [['L = (p − t)²', 'dL/dp = 2(p − t)', '−0.538'], ['p = σ(z)', 'dp/dz = p(1 − p)', '0.197'], ['z = w·x + b', 'dz/dw = x', '2'],
            ['whole chain', 'dL/dw = product', '−0.2115'], ['after one step', 'w 0.5 → 0.712, b 0 → 0.106', 'L 0.0317']],
          rowTone: (i) => (i === 3 ? 'hot' : i === 4 ? 'keep' : '') }),
      ),
      col(
        codeBox(PY_BP, 'python', 'backprop.py'),
        output(OUT_BP, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Integral',
    title: 'Integrals: adding up the area',
    kind: 'Concept',
    body: [
      'The <strong>integral</strong> asks the opposite question: not the slope, but the <strong>area under the curve</strong>. Written ∫₀³ x² dx, read “the area under x² from 0 to 3”.',
      'Cut the area into thin bars. Each bar is 0.5 wide and as tall as the curve at its middle, so its area is height × width. Add the 6 bars: <strong>8.9375</strong>.',
      'Thinner bars fit the curve better: 300 bars of width 0.01 give 8.999975. The exact answer, which they get closer and closer to, is <strong>9</strong>.',
    ],
    example: { title: 'Bar by bar', steps: [
      'First bar: middle 0.25, height 0.25² = 0.0625, area 0.0625 · 0.5 = 0.03125.',
      'Last bar: middle 2.75, height 7.5625, area <strong>3.78125</strong>.',
      'All 6: 0.03125 + 0.28125 + 0.78125 + 1.53125 + 2.53125 + 3.78125 = <strong>8.9375</strong>.',
    ] },
    note: { title: 'In AI', text: 'Probabilities of continuous values are areas under a curve, and an average (expected value) is an integral. You will meet both in the next lesson.' },
    plain: [
      { term: 'integral', means: 'The total area between a curve and the x axis over a stretch.', everyday: 'Adding up speed × time, second by second, gives the distance travelled.', ai: 'Used for probabilities and averages of continuous values.' },
      { term: '∫₀³ x² dx', means: '∫ is a stretched S for “sum”; 0 and 3 are where it starts and ends; dx means thin slices along x.', everyday: 'Read it as: add up x² over thin slices from x = 0 to x = 3, which gives 9.', ai: 'Papers write the expected loss as an ∫ over all possible inputs.' },
      { term: 'bars (midpoint sum)', means: 'Fill the area with bars as tall as the curve at their middle; thinner bars fit better.', everyday: '6 bars of width 0.5 give 8.9375; 300 of width 0.01 give 8.999975; exact is 9.', ai: 'Computers estimate integrals they cannot solve by formula this way.' },
      { term: 'expected value', means: 'The long-run average result. For continuous values, chances are areas under a curve.', everyday: 'A fair die averages (1 + 2 + 3 + 4 + 5 + 6) / 6 = 3.5 over many rolls.', ai: 'Training lowers the expected loss over all the data.' },
    ],
    lines: span(code, '# integral = area', '(f(mid) * dx).sum()'),
    facts: [
      { label: 'Bar width', value: '0.5' },
      { label: 'Bars', value: '6' },
      { label: 'Sum of areas', value: '8.9375', hot: true },
      { label: 'Exact ∫₀³ x² dx', value: '9' },
    ],
    view: () => row(
      plane({ x: [0, 3], y: [0, 9], unit: 60, unitY: 24, title: '6 bars under x²',
        polys: MIDS.map((c) => ({ pts: [[c - 0.25, 0], [c + 0.25, 0], [c + 0.25, f(c)], [c - 0.25, f(c)]] as XY[], tone: 'keep' as const })),
        paths: [{ pts: fn(f, 0, 3) }],
        points: MIDS.map((c) => ({ at: [c, f(c)] as XY, tone: 'keep' as const, ghost: true })) }),
      col(
        table({ title: 'area = height × 0.5', cols: ['middle', 'height', 'area'], wave: true,
          rows: [...MIDS.map((c) => [c, f(c), f(c) * 0.5]), ['total', '', 8.9375]],
          rowTone: (i) => (i === MIDS.length ? 'keep' : ''), colTone: (j) => (j === 2 ? 'hot' : '') }),
      ),
      col(
        codeBox(PY_AREA, 'python', 'area.py'),
        output(OUT_AREA, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Jacobian & Hessian',
    title: 'Jacobian, Hessian, Taylor and convexity',
    kind: 'Concept',
    body: [
      'When a function has several outputs, the <strong>Jacobian</strong> collects every output’s slope for every input in a matrix. For g(x, y) = (xy, sin x + y²) it is [[y, x], [cos x, 2y]], which at (0, 2) is [[2, 0], [1, 4]]. Backprop multiplies Jacobians layer by layer; that is the chain rule for vectors.',
      'The <strong>Hessian</strong> holds the second derivatives, the curvature. For the loss x² + xy + 2y² it is [[2, 1], [1, 4]] with eigenvalues 1.586 and 4.414, all positive, so the surface is a bowl: <strong>convex</strong>, with one minimum. Mixed-sign eigenvalues mean a saddle point. The product rule gives d(x² sin x) = x² cos x + 2x sin x, and the quotient rule turns eˣ/(1 + eˣ) into the sigmoid’s slope.',
      'A <strong>Taylor</strong> approximation builds a function near a point from its slopes: eʰ ≈ 1 + h is off by 0.0052 at h = 0.1, and adding h²/2 cuts the error to 0.0002. Gradient descent trusts the first-order version for a small step, which is why big learning rates fail.',
    ],
    example: { title: 'Hessian of x² + xy + 2y²', steps: [
      '∂²/∂x² = 2, ∂²/∂y² = 4, ∂²/∂x∂y = 1.',
      'H = [[2, 1], [1, 4]].',
      'Eigenvalues 1.586 and 4.414: both positive.',
      'So the loss is a convex bowl with a single minimum.',
    ] },
    note: { title: 'In AI', text: 'Neural-network losses are not convex, but near a good minimum they look like a bowl. Optimisers like Adam use a rough per-weight estimate of curvature, and the gap between large and small Hessian eigenvalues is why some directions train much slower than others (01 Optimization).' },
    plain: [
      { term: 'Jacobian', means: 'The matrix of every output’s derivative for every input.', everyday: 'A table of how each dial moves each gauge.', ai: 'Backprop through a layer.' },
      { term: 'Hessian', means: 'The matrix of second derivatives: curvature.', everyday: 'How sharply a road bends.', ai: 'Convexity, Newton’s method.' },
      { term: 'Taylor approximation', means: 'A function written near a point using its slopes.', everyday: 'Guessing tomorrow’s price from today’s price and trend.', ai: 'Why small steps work.' },
    ],
    lines: span(code, '# Jacobian, Hessian, Taylor', "print('order', n"),
    facts: [
      { label: 'Jacobian at (0, 2)', value: '[[2, 0], [1, 4]]' },
      { label: 'Hessian eigenvalues', value: '1.586, 4.414', hot: true },
      { label: 'Convex?', value: 'yes: all positive' },
      { label: 'Taylor error at 0.1', value: '0.0052 → 0.0002' },
    ],
    view: () => row(
      table({ title: 'Taylor for eʰ: error', cols: ['h = 0.1', 'h = 0.5', 'h = 1'], lead: (i) => ['1 + h', '1 + h + h²/2'][i],
        rows: [['0.0052', '0.1487', '0.7183'], ['0.0002', '0.0237', '0.2183']], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_JAC, 'python', 'jacobian_hessian.py'), output(OUT_JAC, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Softmax gradient',
    title: 'The softmax + cross-entropy gradient, and checking any gradient',
    kind: 'Why it matters',
    body: [
      'Almost every classifier ends with softmax and cross-entropy, and their combined gradient is very simple: <strong>p − y</strong>, the predicted probabilities minus the one-hot truth. For logits [2, 1, 0.1] and true class 1, p = [0.659, 0.242, 0.099] and the gradient is [0.659, −0.758, 0.099]: push the true class up, the others down.',
      'Always <strong>check a gradient you derive</strong> with finite differences: nudge each input by a tiny ε both ways and divide the change in loss by 2ε. The two answers matched to a relative error of 4.4e−12. Anything above about 1e−5 usually means a bug.',
      'The same check confirms the sigmoid’s slope σ(1 − σ): 0.25 at 0 and 0.0177 at ±4, which is why sigmoids in deep networks make gradients vanish (step 9).',
    ],
    example: { title: 'Gradient check', steps: [
      'Compute the gradient by your formula.',
      'For each input, (loss(x + ε) − loss(x − ε)) / 2ε.',
      'Relative error = |a − n| / |a + n|.',
      'Under 1e−7 great; over 1e−5 look for a bug.',
    ] },
    note: { title: 'In AI', text: 'Frameworks fuse softmax and cross-entropy into one function (CrossEntropyLoss) for exactly this reason: the combined gradient p − y is simple and numerically stable, while computing them separately can overflow (06 PyTorch, losses).' },
    plain: [
      { term: 'p − y', means: 'Gradient of cross-entropy with softmax: predictions minus truth.', everyday: 'How far each guess was from the answer.', ai: 'Every classifier’s last layer.' },
      { term: 'finite difference', means: 'Estimate a slope by nudging the input a tiny bit.', everyday: 'Test-driving a slope by taking one step.', ai: 'Gradient checking.' },
      { term: 'relative error', means: 'Difference scaled by size.', everyday: '1 rupee off on 10 vs on 10,000.', ai: '4.4e−12 here.' },
    ],
    lines: span(code, '# softmax + cross-entropy gradient', 'sigmoid'),
    facts: [
      { label: 'p', value: '[0.659, 0.242, 0.099]' },
      { label: 'Gradient p − y', value: '[0.659, −0.758, 0.099]', hot: true },
      { label: 'Check, relative error', value: '4.4e−12' },
      { label: 'Sigmoid slope at 0', value: '0.25' },
    ],
    view: () => row(
      table({ title: 'logits [2, 1, 0.1], true class 1', cols: ['p', 'y', 'p − y'], lead: (i) => 'class ' + i,
        rows: [['0.659', '0', '0.659'], ['0.242', '1', '−0.758'], ['0.099', '0', '0.099']], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SMGRAD, 'python', 'softmax_grad.py'), output(OUT_SMGRAD, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Thirteen questions interviewers ask about calculus for AI',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'The most asked are 4 (the gradient), 5 (the chain rule) and 6 (backprop on one neuron). Practise 6 on a whiteboard until you can do it from memory: forward, loss, three slopes multiplied, update.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'The gradient points uphill. Gradient descent subtracts it: w ← w − lr · gradient. Saying “we move along the gradient” is a classic slip.' },
    view: () => row(col(...CA_QA.slice(0, 7)), col(...CA_QA.slice(7))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (the last part of the code panel); they run on their own.',
      'Exercise 5 is the one you said was weak, gradient descent, on the simplest possible loss. With learning rate 0.1 x creeps to 2.965, close to the bottom at 3. With 1.1 every step overshoots further and x flies off to −112.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand, then check with the tiny-gap slope.',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one number and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add a second neuron to step 10: p = σ(w₂ · σ(w₁x + b₁) + b₂). Write dL/dw₁ with the chain rule, check it with a tiny gap, and watch how much smaller it is than dL/dw₂.' },
    lines: span(code, '# practice', 'print("P8"'),
    view: () => row(
      col(...CA_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 6 ? 'keep' : i === 7 ? 'drop' : '') })),
    ),
  },
  ],
};
