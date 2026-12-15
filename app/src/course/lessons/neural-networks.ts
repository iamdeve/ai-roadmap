// 06 · Neural Networks: from one neuron to a trained network. A neuron by
// hand, activation functions and why they are needed, layers as matrix
// multiplications, XOR (what one neuron cannot do), loss functions (binary
// cross-entropy, softmax), backpropagation by the chain rule with a numeric
// check, a training loop from scratch in NumPy, learning rate and
// initialisation, the same network in PyTorch with mini-batches and Adam,
// overfitting with dropout / weight decay / early stopping, and how all of
// this scales up to LLMs.
//
// Drawn as flat 2D diagrams: the neuron and the 2-4-1 network as graphs, the
// activation curves, the backprop graph with forward values and gradients,
// the loss curves, and the PyTorch model's coloured regions on the moons
// (its own predictions on a 0.1 grid). Every output below was printed by
// Python 3.13 with NumPy 2.5.5, scikit-learn 1.10.0 and PyTorch 2.15.0 on a
// CPU (run, not typed). The snippets ran one after another in one Python
// session, so later ones reuse x, w, b, sigmoid, X, y, W1, bce, train, Xt,
// loss_fn.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, fn, graph, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_NEURON = `import numpy as np
x = np.array([2.0, 3.0])     # inputs
w = np.array([0.5, -1.0])    # weights
b = 1.0                      # bias
z = x @ w + b                # weighted sum
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
print("z =", z)
print("sigmoid(z) =", round(float(sigmoid(z)), 3))
print("relu(z) =", max(0.0, float(z)))`;
const OUT_NEURON = `z = -1.0
sigmoid(z) = 0.269
relu(z) = 0.0`;
const PY_ACT = `zs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("z       ", zs)
print("sigmoid ", sigmoid(zs).round(3))
print("tanh    ", np.tanh(zs).round(3))
print("relu    ", np.maximum(0, zs))
# without an activation, 2 layers = 1 layer
rng = np.random.default_rng(0)
A, B = rng.normal(size=(2, 3)), rng.normal(size=(3, 1))
X4 = rng.normal(size=(4, 2))
print(np.allclose((X4 @ A) @ B, X4 @ (A @ B)),
      (A @ B).shape)`;
const OUT_ACT = `z        [-2. -1.  0.  1.  2.]
sigmoid  [0.119 0.269 0.5   0.731 0.881]
tanh     [-0.964 -0.762  0.     0.762  0.964]
relu     [0. 0. 0. 1. 2.]
True (2, 1)`;
const PY_FWD = `X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]],
             dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)
rng = np.random.default_rng(1)
W1 = rng.normal(0, 1, (2, 4)); b1 = np.zeros(4)
W2 = rng.normal(0, 1, (4, 1)); b2 = np.zeros(1)
H = np.tanh(X @ W1 + b1)       # hidden layer
p = sigmoid(H @ W2 + b2)       # output layer
print(X.shape, "@", W1.shape, "->", H.shape)
print(H.shape, "@", W2.shape, "->", p.shape)
print("parameters:", W1.size + b1.size
      + W2.size + b2.size)
print("p =", p.ravel().round(3))`;
const OUT_FWD = `(4, 2) @ (2, 4) -> (4, 4)
(4, 4) @ (4, 1) -> (4, 1)
parameters: 17
p = [0.5   0.659 0.464 0.554]`;
const PY_XOR = `from sklearn.linear_model import LogisticRegression
lin = LogisticRegression().fit(X, y.ravel())
print("one neuron (logistic):", lin.predict(X),
      "accuracy", lin.score(X, y.ravel()))
# two hidden ReLU neurons, weights set by hand
h1 = np.maximum(0, X @ [1, 1])       # x1 + x2
h2 = np.maximum(0, X @ [1, 1] - 1)   # x1 + x2 - 1
out = h1 - 2 * h2
print("h1 ", h1, "\\nh2 ", h2, "\\nout", out)`;
const OUT_XOR = `one neuron (logistic): [0. 0. 0. 0.] accuracy 0.5
h1  [0. 1. 1. 2.] 
h2  [0. 0. 0. 1.] 
out [0. 1. 1. 0.]`;
const PY_LOSS = `def bce(y, p):                 # binary cross-entropy
    p = np.clip(p, 1e-12, 1 - 1e-12)   # never log(0)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))
for p_ in (0.9, 0.5, 0.1):
    print(f"truth 1, p={p_}: loss {bce(1, p_):.3f}")
print("start loss:", round(float(bce(y, p).mean()), 3))
# 3 classes: softmax turns scores into probabilities
logits = np.array([2.0, 1.0, 0.1])
probs = np.exp(logits) / np.exp(logits).sum()
print("softmax:", probs.round(3), probs.sum())
print("loss if class 0 is right:",
      round(float(-np.log(probs[0])), 3))`;
const OUT_LOSS = `truth 1, p=0.9: loss 0.105
truth 1, p=0.5: loss 0.693
truth 1, p=0.1: loss 2.303
start loss: 0.671
softmax: [0.659 0.242 0.099] 1.0
loss if class 0 is right: 0.417`;
const PY_BACK = `# one neuron, truth y = 1 (x, w, b from part 1)
p1 = sigmoid(x @ w + b)
loss = -np.log(p1)
dz = p1 - 1                 # dLoss/dz = p - y
dw, db = dz * x, dz         # chain rule: dz/dw = x
print("p =", round(float(p1), 3),
      " loss =", round(float(loss), 3))
print("dw =", dw.round(3), " db =", round(float(db), 3))
eps = 1e-6                  # check numerically
num = [(-np.log(sigmoid(x @ (w + e) + b))
        + np.log(sigmoid(x @ (w - e) + b))) / (2 * eps)
       for e in np.eye(2) * eps]
print("numeric dw =", np.round(num, 3))`;
const OUT_BACK = `p = 0.269  loss = 1.313
dw = [-1.462 -2.193]  db = -0.731
numeric dw = [-1.462 -2.193]`;
const PY_TRAIN = `def train(lr, epochs, W1, b1, W2, b2, log=()):
    W1, b1, W2, b2 = (a.copy() for a in (W1, b1, W2, b2))
    for epoch in range(epochs + 1):
        H = np.tanh(X @ W1 + b1)          # forward
        p = sigmoid(H @ W2 + b2)
        loss = bce(y, p).mean()
        if epoch in log:
            print(f"epoch {epoch:4}  loss {loss:.4f}")
        dZ2 = (p - y) / len(X)            # backward
        dW2, db2 = H.T @ dZ2, dZ2.sum(0)
        dZ1 = (dZ2 @ W2.T) * (1 - H ** 2)
        dW1, db1 = X.T @ dZ1, dZ1.sum(0)
        W1 -= lr * dW1; b1 -= lr * db1    # update
        W2 -= lr * dW2; b2 -= lr * db2
    return loss, p, W1
start = (W1, b1, W2, b2)
loss, p_end, _ = train(1.0, 2000, *start,
    log=(0, 100, 250, 500, 1000, 2000))
print("predictions:", p_end.ravel().round(3))`;
const OUT_TRAIN = `epoch    0  loss 0.6712
epoch  100  loss 0.0379
epoch  250  loss 0.0113
epoch  500  loss 0.0051
epoch 1000  loss 0.0024
epoch 2000  loss 0.0012
predictions: [0.    0.999 0.999 0.002]`;
const PY_LR = `for lr in (0.01, 1.0, 50.0):
    l, _, _ = train(lr, 2000, *start)
    print(f"lr {lr:5}: loss after 2000 epochs {l:.4f}")
same = (np.full((2, 4), 0.5), b1,
        np.full((4, 1), 0.5), b2)   # every weight equal
l, _, Ws = train(1.0, 2000, *same)
print("equal start: loss", round(float(l), 4))
print(Ws.round(3))`;
const OUT_LR = `lr  0.01: loss after 2000 epochs 0.4718
lr   1.0: loss after 2000 epochs 0.0012
lr  50.0: loss after 2000 epochs 6.2306
equal start: loss 0.4792
[[3.886 3.886 3.886 3.886]
 [3.886 3.886 3.886 3.886]]`;
const PY_TORCH = `import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
Xm, ym = make_moons(n_samples=600, noise=0.3,
                    random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(
    Xm, ym, test_size=0.25, random_state=0)
def t(a):
    return torch.tensor(a, dtype=torch.float32)
Xt, yt = t(X_tr), t(y_tr).unsqueeze(1)
Xv, yv = t(X_te), t(y_te).unsqueeze(1)
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(2, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 1))            # a logit, no sigmoid
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loader = DataLoader(TensorDataset(Xt, yt),
                    batch_size=32, shuffle=True)
print("parameters:",
      sum(q.numel() for q in model.parameters()))
print("batches per epoch:", len(loader))
for epoch in range(1, 101):
    total = 0.0
    for xb, yb in loader:
        opt.zero_grad()              # clear old grads
        loss = loss_fn(model(xb), yb)
        loss.backward()              # backprop
        opt.step()                   # update weights
        total += loss.item() * len(xb)
    if epoch in (1, 10, 50, 100):
        print(f"epoch {epoch:3}  train loss"
              f" {total / len(Xt):.3f}")
model.eval()
with torch.no_grad():
    acc = ((model(Xv) > 0).float() == yv).float().mean()
print("test accuracy:", round(acc.item(), 3))`;
const OUT_TORCH = `parameters: 337
batches per epoch: 15
epoch   1  train loss 0.642
epoch  10  train loss 0.272
epoch  50  train loss 0.182
epoch 100  train loss 0.220
test accuracy: 0.88`;
const PY_OVER = `Xs, ys = Xt[:60], yt[:60]        # only 60 rows
Xval, yval = Xt[60:], yt[60:]    # 390 for validation
def run(drop, wd, epochs=1000):
    torch.manual_seed(0)
    m = nn.Sequential(
        nn.Linear(2, 128), nn.ReLU(), nn.Dropout(drop),
        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(drop),
        nn.Linear(128, 1))
    opt = torch.optim.AdamW(m.parameters(), lr=0.01,
                            weight_decay=wd)
    hist = []
    for epoch in range(1, epochs + 1):
        m.train()                      # dropout on
        opt.zero_grad()
        loss = loss_fn(m(Xs), ys)
        loss.backward(); opt.step()
        m.eval()                       # dropout off
        with torch.no_grad():
            val = loss_fn(m(Xval), yval).item()
        hist.append((epoch, loss.item(), val))
    return hist
plain = run(drop=0.0, wd=0.0)
reg = run(drop=0.5, wd=1.0)
print("epoch  plain train/val   dropout+wd train/val")
for (e, a, b), (_, c, d) in zip(plain, reg):
    if e in (1, 22, 100, 500, 1000):
        print(f"{e:5}   {a:.3f} / {b:.3f}"
              f"      {c:.3f} / {d:.3f}")
best = min(plain, key=lambda r: r[2])
print("early stopping: best epoch", best[0],
      "val loss", round(best[2], 3))`;
const OUT_OVER = `epoch  plain train/val   dropout+wd train/val
    1   0.692 / 0.528      0.697 / 0.546
   22   0.155 / 0.218      0.252 / 0.264
  100   0.059 / 0.544      0.156 / 0.249
  500   0.001 / 1.028      0.142 / 0.239
 1000   0.000 / 1.230      0.143 / 0.250
early stopping: best epoch 22 val loss 0.218`;
const PY_PRACTICE = `# P1. one neuron by hand
import numpy as np
x, w, b = np.array([1.0, -2.0]), np.array([0.3, 0.8]), 0.1
z = x @ w + b
print("z =", round(float(z), 3),
      "sigmoid =", round(float(1 / (1 + np.exp(-z))), 3),
      "relu =", max(0.0, float(z)))

# P2. count the parameters
from torch import nn
net = nn.Sequential(nn.Linear(784, 128), nn.ReLU(),
                    nn.Linear(128, 64), nn.ReLU(),
                    nn.Linear(64, 10))
print(sum(p.numel() for p in net.parameters()))

# P3. softmax and cross-entropy
import numpy as np
logits = np.array([1.0, 2.0, 3.0])
p = np.exp(logits) / np.exp(logits).sum()
print(p.round(3), "loss if class 2:", round(float(-np.log(p[2])), 3))

# P4. XOR with ReLU, from scratch
import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y = np.array([[0], [1], [1], [0]], float)
rng = np.random.default_rng(1)
W1 = rng.normal(0, 1, (2, 8)); b1 = np.zeros(8)
W2 = rng.normal(0, 1, (8, 1)); b2 = np.zeros(1)
sig = lambda z: 1 / (1 + np.exp(-z))
for epoch in range(2001):
    Z1 = X @ W1 + b1; H = np.maximum(0, Z1)   # ReLU
    p = sig(H @ W2 + b2)
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()
    dZ2 = (p - y) / 4
    dW2, db2 = H.T @ dZ2, dZ2.sum(0)
    dZ1 = (dZ2 @ W2.T) * (Z1 > 0)              # ReLU slope
    dW1, db1 = X.T @ dZ1, dZ1.sum(0)
    W1 -= 0.5 * dW1; b1 -= 0.5 * db1; W2 -= 0.5 * dW2; b2 -= 0.5 * db2
print("final loss", round(float(loss), 4), "pred", p.ravel().round(2))

# P5. early stopping with patience
import torch
from torch import nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
Xm, ym = make_moons(n_samples=600, noise=0.3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(Xm, ym, test_size=0.25, random_state=0)
t = lambda a: torch.tensor(a, dtype=torch.float32)
Xs, ys = t(X_tr[:60]), t(y_tr[:60]).unsqueeze(1)
Xv, yv = t(X_tr[60:]), t(y_tr[60:]).unsqueeze(1)
torch.manual_seed(0)
m = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
opt = torch.optim.AdamW(m.parameters(), lr=0.01, weight_decay=0.0)
f = nn.BCEWithLogitsLoss()
best, best_epoch, wait, patience = float("inf"), 0, 0, 20
for epoch in range(1, 1001):
    m.train(); opt.zero_grad(); f(m(Xs), ys).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        val = f(m(Xv), yv).item()
    if val < best:
        best, best_epoch, wait = val, epoch, 0
        state = {k: v.clone() for k, v in m.state_dict().items()}
    else:
        wait += 1
        if wait == patience:
            break
m.load_state_dict(state)
print("stopped at epoch", epoch, "| best epoch", best_epoch, "| val loss", round(best, 3))`;
const OUT_PRACTICE = `z = -1.2 sigmoid = 0.231 relu = 0.0
109386
[0.09  0.245 0.665] loss if class 2: 0.408
final loss 0.0006 pred [0. 1. 1. 0.]
stopped at epoch 42 | best epoch 22 | val loss 0.218`;

// ---------------------------------------------------------------- code panel: every snippet, in run order
const PARTS = [
  ['one neuron', PY_NEURON], ['activations', PY_ACT], ['a 2-4-1 network, forward', PY_FWD],
  ['XOR', PY_XOR], ['loss', PY_LOSS], ['backpropagation, one neuron', PY_BACK],
  ['training loop from scratch', PY_TRAIN], ['learning rate and start values', PY_LR],
  ['the same in PyTorch', PY_TORCH], ['overfitting and regularisation', PY_OVER],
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

const NN_QA = [
  card('1. What does one neuron compute?', 'A weighted sum of its inputs plus a bias, passed through an activation: a = f(w·x + b). In step 1, z = −1.0 and sigmoid(z) = 0.269. The weights and bias are what training learns.'),
  card('2. Why do we need non-linear activations?', 'Without them, stacked linear layers collapse into one linear layer (step 2 printed True), so depth adds nothing. A straight line cannot separate XOR (step 4: accuracy 0.5); one hidden layer with ReLU or tanh can.'),
  card('3. ReLU, sigmoid, tanh: where do you use each?', 'ReLU (or GELU) in hidden layers: cheap, and its slope is 1 for positive inputs, so gradients do not shrink. Sigmoid at the output for a yes/no probability; softmax for several classes. Risk of ReLU: “dead” neurons stuck at 0.'),
  card('4. Explain backpropagation in one minute.', 'Run the forward pass and keep every value. Then apply the chain rule from the loss backwards, layer by layer, to get the gradient of the loss for every weight. The optimizer moves each weight a small step against its gradient. Step 6 checks one gradient against a numeric estimate.'),
  card('5. What are vanishing and exploding gradients?', 'Backprop multiplies one slope per layer. Sigmoid’s slope is at most 0.25, so after many layers the product is tiny and early layers stop learning; slopes above 1 can blow up instead. Fixes: ReLU, He or Xavier start values, normalisation layers, residual connections, gradient clipping.'),
  card('6. Why not start every weight at 0, or at the same value?', 'Every hidden neuron then gets the same gradient and stays identical, so a layer of 4 acts like 1 neuron (step 8: all of W1 ended at 3.886). Small random values break the symmetry; He or Xavier scaling keeps the signal the right size.'),
  card('7. Epoch, batch, iteration: what is the difference?', 'An epoch is one pass over all training rows; a mini-batch is the slice used for one update; an iteration is one update. 450 rows in batches of 32 is 15 iterations per epoch (step 9). Smaller batches give noisier but more frequent updates.'),
  card('8. What happens if the learning rate is too high or too low?', 'Too low: loss falls very slowly (lr 0.01 still at 0.472 in step 8). Too high: it jumps past the minimum and diverges (lr 50 ended at 6.23). Tune it first, on a log scale, often with a warm-up and decay schedule.'),
  card('9. How do you spot and fix overfitting in a network?', 'Training loss keeps falling while validation loss turns up (step 10: best at epoch 22, 0.218, then 1.230). Fixes: early stopping, weight decay, dropout, more or augmented data, a smaller network. Call model.eval() when measuring so dropout is off.'),
  card('10. Why do BCEWithLogitsLoss and CrossEntropyLoss take raw scores?', 'They apply sigmoid or softmax inside, in a numerically stable way (no log of 0). Applying softmax yourself first squashes twice and gives wrong, flat gradients, a classic bug. Also: Adam adapts each weight’s step size; plain SGD uses one rate for all.'),
];

const NN_PRACTICE = [
  card('1. One neuron by hand', 'x = [1, −2], w = [0.3, 0.8], b = 0.1. Find z, sigmoid(z) and ReLU(z).'),
  card('2. Count the parameters', 'A 784 → 128 → 64 → 10 network for 28×28 digit images. Count weights plus biases, layer by layer.'),
  card('3. Softmax and cross-entropy', 'Scores (logits) [1, 2, 3]. Find the softmax probabilities, then the loss if the true class is the last one.'),
  card('4. XOR with ReLU', 'Change the from-scratch loop of step 7: 8 ReLU hidden neurons, lr 0.5, 2,000 epochs. In the backward pass the ReLU slope is (Z1 > 0). Does it still solve XOR?'),
  card('5. Early stopping with patience', 'On the big network of step 10, stop when validation loss has not improved for 20 epochs and restore the best weights. At which epoch does it stop, and with what loss?'),
  card('6. Say it out loud', 'Explain to a friend, in two sentences and with no maths, why validation loss can rise while training loss keeps falling.', 'keep'),
];

// ---------------------------------------------------------------- data for the drawings (from the runs)
type XY = [number, number];
/** The trained PyTorch model's prediction on a 0.1 grid, x −2…3, y 2…−1.5, top row first (1 = class 1). */
const MOON_NET: string[] = ["00000000000000000000000000000000000000000011111111","00000000000000000000000000000000000000000011111111","00000000000000000000000000000000000000000111111111","00000000000000000000000000000000000000001111111111","00000000000000000000000000000000000000011111111111","00000000000000000000000000000000000000111111111111","00000000000000000000000000000000000000111111111111","00000000000000000000000000000000000000111111111111","00000000000000000000000000000000000001111111111111","00000000000000000000000000000000000001111111111111","00000000000000000000000000000000000011111111111111","00000000000000000000000000000000000011111111111111","00000000000000000000000000000000000111111111111111","00000000000000000000000000000000000111111111111111","00000000000000000000000000000000001111111111111111","00000000000000000111110000000000001111111111111111","00000000000000000111111100000000001111111111111111","00000000000000001111111110000000011111111111111111","00000000000000001111111111100000011111111111111111","00000000000000011111111111111000111111111111111111","00000000000000011111111111111111111111111111111111","00000000000000011111111111111111111111111111111111","00000000000000011111111111111111111111111111111111","00000000000000011111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000000111111111111111111111111111111111111","00000000000001111111111111111111111111111111111111","00000000000001111111111111111111111111111111111111"];
/** The first 150 training rows: x, y, class. */
const MOON_PTS: [number, number, number][] = [[0.4,-0.04,1],[-0.66,-0.04,0],[0.04,0.58,0],[1.28,0.2,0],[0.34,-0.7,1],[-0.67,0.78,0],[0.38,1.0,0],[0.71,-0.57,1],[-0.54,0.32,0],[0.16,1.12,0],[1.92,0.1,1],[1.03,-0.64,1],[0.36,-0.44,1],[2.57,0.24,1],[1.83,-0.13,1],[0.76,1.13,0],[-0.18,0.1,1],[2.15,0.44,1],[1.5,0.02,1],[0.04,-0.11,1],[-0.05,0.63,0],[0.9,0.66,0],[-0.74,0.34,0],[0.61,0.66,0],[-0.11,0.53,1],[-0.5,1.25,0],[-0.28,0.78,0],[1.38,-0.76,1],[-0.75,-0.03,0],[0.36,1.25,0],[-0.24,0.07,1],[0.54,0.92,0],[0.49,-0.77,1],[-0.21,0.34,1],[0.09,0.37,1],[1.48,0.58,1],[0.22,0.68,0],[0.8,-0.47,1],[2.03,-0.56,1],[-0.35,0.6,0],[1.55,-0.08,1],[1.79,-0.97,1],[-0.87,0.58,0],[-0.08,0.43,0],[-0.89,1.04,0],[-0.06,-0.16,1],[1.74,0.17,1],[1.38,0.24,1],[0.6,-0.35,1],[-0.72,0.0,0],[-1.06,0.17,0],[0.51,-0.06,0],[-0.5,0.94,0],[-0.74,0.53,0],[0.87,0.71,0],[0.02,0.05,1],[0.68,-0.36,1],[1.93,-0.51,1],[0.74,1.09,0],[0.62,0.53,0],[-1.02,0.83,0],[0.07,0.31,1],[-0.61,0.91,0],[0.77,-0.08,1],[1.81,-0.58,1],[1.08,0.51,0],[1.45,-0.2,1],[2.17,0.4,1],[1.54,-0.3,1],[0.76,-0.03,0],[0.25,0.42,0],[1.63,-0.33,1],[1.79,-0.46,1],[-0.04,0.95,0],[0.39,1.38,0],[0.76,-0.22,1],[2.1,0.85,1],[1.57,-0.25,1],[-0.44,0.11,0],[0.33,0.48,1],[1.58,-0.01,1],[1.22,-0.12,1],[-0.07,1.32,0],[0.86,1.08,0],[-0.72,0.4,0],[-0.09,0.54,0],[0.04,1.09,0],[0.61,0.2,1],[0.4,-0.11,1],[-1.01,0.14,0],[1.87,-0.41,1],[-0.61,-0.41,0],[0.93,0.12,0],[1.72,-0.71,1],[-0.66,-0.03,0],[-0.7,0.62,0],[-0.41,0.12,1],[0.42,0.29,1],[0.14,0.01,1],[0.79,0.0,1],[0.88,-0.07,0],[1.29,0.44,0],[0.59,-0.72,1],[2.42,-0.13,1],[-0.51,0.76,0],[0.5,0.75,0],[-1.08,-0.32,0],[1.17,0.28,1],[1.48,-0.31,1],[0.28,0.0,1],[1.45,0.15,0],[0.45,-0.33,1],[0.63,-0.42,1],[-0.36,0.67,1],[0.54,0.16,1],[-0.23,1.04,0],[1.83,-0.05,1],[0.33,1.22,0],[0.67,0.8,0],[0.26,0.34,0],[0.35,-0.64,1],[0.53,1.06,0],[1.22,-0.38,1],[0.06,0.04,1],[0.84,0.43,0],[0.7,-0.69,1],[-0.75,0.5,0],[-0.62,0.37,0],[-0.58,0.6,1],[1.36,0.23,1],[1.6,-0.81,1],[1.11,1.01,0],[-0.14,0.63,0],[0.08,0.82,0],[-0.41,0.94,0],[1.39,0.05,1],[1.51,0.02,1],[1.76,0.03,1],[1.59,0.16,1],[1.28,0.36,0],[1.85,0.17,1],[1.17,-0.42,1],[-0.72,0.87,0],[0.61,0.08,1],[-0.35,0.53,0],[1.14,-1.1,1],[-0.8,0.04,0],[-1.32,0.08,0],[0.56,0.35,0],[1.17,-0.46,1]];
const sig = (z: number) => 1 / (1 + Math.exp(-z));

// ---------------------------------------------------------------- views
type PlaneSpec = Parameters<typeof plane>[0];

/** A line chart over named x positions. `dash` draws a series dashed. */
function lineChart(o: { cats: string[]; series: { name: string; vals: number[]; tone: Tone; dash?: boolean; dy?: number }[]; y: XY; yStep: number; w: number; h: number; xLabel: string; title?: string; caption?: string; mark?: number; digits?: number }): string {
  const L = 44, R = 96, T = 12, B = 38, n = o.cats.length;
  const px = (i: number) => L + 16 + (i * (o.w - L - R - 32)) / (n - 1);
  const py = (v: number) => T + ((o.y[1] - v) / (o.y[1] - o.y[0])) * (o.h - T - B);
  let g = '';
  for (let v = o.y[0]; v <= o.y[1] + 1e-9; v += o.yStep) {
    g += `<line class="grid" x1="${L}" y1="${py(v)}" x2="${o.w - R + 10}" y2="${py(v)}"/><text class="tk" style="text-anchor:end" x="${L - 6}" y="${py(v)}">${v.toFixed(o.digits ?? 1)}</text>`;
  }
  g += `<line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${o.w - R + 10}" y2="${py(o.y[0])}"/><line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${L}" y2="${T}"/>`;
  o.cats.forEach((c, i) => { g += `<text class="tk" x="${px(i)}" y="${o.h - B + 13}">${c}</text>`; });
  g += `<text class="tk" style="font-weight:600" x="${(L + o.w - R) / 2}" y="${o.h - 8}">${o.xLabel}</text>`;
  if (o.mark !== undefined) g += `<g class="ln t-keep"><line x1="${px(o.mark)}" y1="${T}" x2="${px(o.mark)}" y2="${py(o.y[0])}"/></g>`;
  o.series.forEach((s) => {
    g += `<polyline class="cv t-${s.tone}${s.dash ? ' dash' : ''}" points="${s.vals.map((v, i) => `${px(i).toFixed(1)},${py(Math.min(v, o.y[1])).toFixed(1)}`).join(' ')}"/>`;
    s.vals.forEach((v, i) => { g += `<circle class="pp t-${s.tone}" cx="${px(i).toFixed(1)}" cy="${py(Math.min(v, o.y[1])).toFixed(1)}" r="3.5"/>`; });
    g += `<text class="lb t-${s.tone}" x="${px(n - 1) + 9}" y="${py(Math.min(s.vals[n - 1], o.y[1])) + (s.dy ?? 0)}">${s.name}</text>`;
  });
  return `<figure class="plane">${o.title ? `<figcaption><b>${o.title}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${o.w} ${o.h}" width="${o.w}" height="${o.h}" role="img">${g}</svg>
    ${o.caption ? `<p class="cap">${o.caption}</p>` : ''}</figure>`;
}

/** A plane whose background is coloured by the model's prediction on a grid, plus small dots for training rows. */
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

/** The single neuron of part 1: inputs, weights, sum, activation. */
const neuronGraph = (o: { title?: string; caption?: string; grads?: boolean } = {}) => graph({
  w: 520, h: 210, r: 20, title: o.title, caption: o.caption,
  nodes: [
    { id: 'x1', x: 40, y: 50, label: '2', sub: 'x1', subUp: true },
    { id: 'x2', x: 40, y: 160, label: '3', sub: 'x2' },
    { id: 'b', x: 160, y: 185, label: '1', sub: 'bias b', subRight: true, tone: 'b' },
    { id: 'z', x: 250, y: 105, box: 96, label: 'z = −1', tone: 'hot', sub: o.grads ? 'dL/dz = −0.731' : 'Σ w·x + b', subUp: true },
    { id: 'p', x: 400, y: 105, box: 96, label: 'p = 0.269', tone: 'keep', sub: o.grads ? 'loss = 1.313' : 'sigmoid(z)' },
  ],
  edges: [
    { from: 'x1', to: 'z', dir: true, label: o.grads ? 'w1 = 0.5 · dw −1.462' : 'w1 = 0.5', tone: 'a' },
    { from: 'x2', to: 'z', dir: true, label: o.grads ? 'w2 = −1 · dw −2.193' : 'w2 = −1', tone: 'a' },
    { from: 'b', to: 'z', dir: true, dash: true },
    { from: 'z', to: 'p', dir: true },
  ],
});

/** The 2-4-1 network of parts 3–8. */
const netGraph = (title: string, caption?: string) => {
  const ins = [0, 1].map((i) => ({ id: `i${i}`, x: 50, y: 70 + i * 90, label: `x${i + 1}` }));
  const hid = [0, 1, 2, 3].map((j) => ({ id: `h${j}`, x: 210, y: 30 + j * 56, label: `h${j + 1}`, tone: 'b' as Tone }));
  const out = [{ id: 'o', x: 370, y: 115, label: 'p', tone: 'keep' as Tone }];
  return graph({ w: 470, h: 230, title, caption,
    nodes: [...ins, ...hid, ...out,
      { id: 'L1', x: 130, y: 220, box: 130, label: 'W1 2×4 · b1 4', dim: true },
      { id: 'L2', x: 300, y: 220, box: 130, label: 'W2 4×1 · b2 1', dim: true }],
    edges: [...ins.flatMap((a) => hid.map((h) => ({ from: a.id, to: h.id, tone: 'a' as Tone }))), ...hid.map((h) => ({ from: h.id, to: 'o', tone: 'keep' as Tone }))] });
};

/** The 4 XOR rows. */
const XOR_ROWS: [number, number, number][] = [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '06-neural-networks',
  code,
  factsTitle: 'The network',
  factsFoot: 'Forward: multiply, add, bend. Backward: the chain rule. Update: a small step downhill. Repeat.',
  steps: [
  {
    label: 'Neuron',
    title: 'One neuron: a weighted sum, a bias, and a bend',
    kind: 'Concept',
    body: [
      'A <strong>neural network</strong> is built from one small part, repeated many times. A <strong>neuron</strong> takes some numbers in, multiplies each by a <strong>weight</strong>, adds them up, adds a <strong>bias</strong>, and passes the total <code>z</code> through an <strong>activation function</strong> that bends it.',
      'Here: inputs x = (2, 3), weights w = (0.5, −1), bias b = 1. The weighted sum is z = 2 × 0.5 + 3 × (−1) + 1 = <strong>−1</strong>. In NumPy that is one line: <code>x @ w + b</code>, the dot product from the Linear Algebra lesson.',
      'The activation decides what comes out. <strong>Sigmoid</strong> squeezes any z into 0 … 1: sigmoid(−1) = <strong>0.269</strong>, which can be read as a probability. <strong>ReLU</strong> just cuts negatives to 0: relu(−1) = 0. One neuron with a sigmoid is exactly <strong>logistic regression</strong> (Regression & Classification lesson); networks get their power by stacking many of them.',
    ],
    example: { title: 'z by hand', steps: [
      'x1 × w1 = 2 × 0.5 = 1.',
      'x2 × w2 = 3 × (−1) = −3.',
      'Sum + bias: 1 − 3 + 1 = <strong>−1</strong>.',
      'sigmoid(−1) = 1 / (1 + e¹) = 1 / 3.718 = <strong>0.269</strong>. relu(−1) = max(0, −1) = 0.',
    ] },
    note: { title: 'In AI', text: 'The weights and bias are the parameters (Hyperparameter Tuning lesson): training is the search for values of w and b that make the outputs right. GPT-style models have billions of these weights; each one plays the same role as w1 here.' },
    plain: [
      { term: 'neuron (unit)', means: 'Computes a weighted sum of its inputs plus a bias, then applies an activation.', everyday: 'A judge who weighs several opinions, some more than others, then gives one verdict.', ai: 'The building block of every neural network, from a 17-weight toy to an LLM.' },
      { term: 'weight', means: 'A number that says how much one input matters, and in which direction.', everyday: 'How much you trust each friend’s restaurant tip.', ai: 'The learned parameters; training adjusts them.' },
      { term: 'bias', means: 'A number added to the sum, so the neuron can fire even when inputs are 0.', everyday: 'A starting mood before any news comes in.', ai: 'One per neuron; moves its threshold left or right.' },
      { term: 'activation function', means: 'A fixed function applied to z, like sigmoid or ReLU, that bends the straight-line sum.', everyday: 'A dimmer that clips at off and full brightness.', ai: 'Without it, a deep network collapses into one linear model (next step).' },
    ],
    lines: part(1),
    facts: [
      { label: 'Inputs', value: '(2, 3)' },
      { label: 'Weights · bias', value: '(0.5, −1) · 1' },
      { label: 'z', value: '−1' },
      { label: 'sigmoid(z)', value: '0.269', hot: true },
    ],
    view: () => row(
      neuronGraph({ title: 'one neuron', caption: 'Weights on the arrows; z in the middle; the activation on the right.' }),
      col(codeBox(PY_NEURON, 'python', 'neuron.py'), output(OUT_NEURON, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Activations',
    title: 'Activation functions, and why a network needs them',
    kind: 'Step',
    body: [
      'Three activations cover most of what you will meet. <strong>Sigmoid</strong> maps z to 0 … 1 (0.5 at z = 0). <strong>tanh</strong> maps to −1 … 1, centred on 0, which often helps hidden layers learn. <strong>ReLU</strong>, max(0, z), is the default for hidden layers in modern networks: it is cheap and its slope does not fade for large z.',
      'Why bend at all? Because without a bend, layers add nothing. Two layers with weight matrices A and B compute (X A) B, which is the same as X (A B): a single layer with the matrix A B. The run checks it: <code>np.allclose</code> says <strong>True</strong>, and A B is just one 2 × 1 matrix. A hundred linear layers are still one straight line.',
      'With an activation between layers, the network can bend, fold and combine lines into curves. That is what lets it separate the moons, or XOR in step 4.',
    ],
    example: { title: 'Read the table at z = 2', steps: [
      'sigmoid(2) = 0.881: close to 1, and flattening out.',
      'tanh(2) = 0.964: also flattening; its slope there is 1 − 0.964² = 0.07.',
      'relu(2) = 2: still a straight line with slope 1.',
      'Flat parts mean tiny slopes, and tiny slopes mean tiny weight updates: the <strong>vanishing gradient</strong> problem that made ReLU the default for deep networks.',
    ] },
    note: { title: 'In AI', text: 'Transformers use smooth relatives of ReLU: GPT-2 uses GELU, Llama models use SwiGLU. Output layers pick the activation by the task: sigmoid for yes / no, softmax for one of many classes (step 5), none for a number.' },
    plain: [
      { term: 'sigmoid', means: '1 / (1 + e^(−z)): squeezes any number into 0 … 1.', everyday: 'A grade curve that can never go below 0% or above 100%.', ai: 'Output layer for yes / no questions; gates inside LSTMs.' },
      { term: 'tanh', means: 'A sigmoid stretched to −1 … 1 and centred on 0.', everyday: 'A tug-of-war score: negative, zero or positive.', ai: 'Common in older networks and RNNs.' },
      { term: 'ReLU', means: 'max(0, z): negatives become 0, positives pass unchanged.', everyday: 'A one-way valve: water flows forward, never back.', ai: 'Default hidden activation; fast and trains well in deep nets.' },
      { term: 'linear collapse', means: 'Stacking layers with no activation equals one layer, because matrix products combine.', everyday: 'Two discounts of 10% and 20% are just one discount of 28%.', ai: 'The reason every hidden layer needs a non-linear activation.' },
    ],
    lines: part(2),
    facts: [
      { label: 'sigmoid(0)', value: '0.5' },
      { label: 'tanh range', value: '−1 … 1' },
      { label: 'ReLU', value: 'max(0, z)', hot: true },
      { label: 'Linear × linear', value: 'one linear', hint: 'allclose → True' },
    ],
    view: () => row(
      plane({ x: [-3, 3], y: [-1, 3], unit: 56, unitY: 56, padL: 24, title: 'three activations',
        paths: [
          { pts: fn((z) => sig(z), -3, 3), tone: 'keep' },
          { pts: fn((z) => Math.tanh(z), -3, 3), tone: 'a' },
          { pts: fn((z) => Math.max(0, z), -3, 3), tone: 'hot' },
        ],
        points: [{ at: [2, 0.881], tone: 'keep', label: 'sigmoid', side: 'below' }, { at: [2.6, 0.989], tone: 'a', label: 'tanh', side: 'above' }, { at: [2.5, 2.5], tone: 'hot', label: 'ReLU', side: 'left' }],
        caption: 'Teal: sigmoid. Amber: tanh. Purple: ReLU.' }),
      col(codeBox(PY_ACT, 'python', 'activations.py'), output(OUT_ACT, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Layers',
    title: 'Layers: the forward pass is matrix multiplication',
    kind: 'Concept',
    body: [
      'A <strong>layer</strong> is many neurons that read the same inputs. Put each neuron’s weights in a column and you get a weight matrix: the hidden layer here has 4 neurons reading 2 inputs, so <code>W1</code> is 2 × 4, with one bias per neuron, <code>b1</code> of length 4. The output layer reads the 4 hidden values: <code>W2</code> is 4 × 1.',
      'The <strong>forward pass</strong> is then two lines, for all rows at once: <code>H = tanh(X @ W1 + b1)</code> and <code>p = sigmoid(H @ W2 + b2)</code>. With the 4 XOR rows, X is 4 × 2, H is 4 × 4, p is 4 × 1: one probability per row. Checking these <strong>shapes</strong> is the first debugging step for any network.',
      'Count the parameters: 2 × 4 + 4 + 4 × 1 + 1 = <strong>17</strong>. The weights start as small random numbers, so the first outputs (0.5, 0.659, 0.464, 0.554) are guesses. A network with an input layer, one or more <strong>hidden layers</strong> and an output layer, every neuron connected to every neuron of the next layer, is called a <strong>multilayer perceptron</strong> (MLP), or a fully connected / dense network.',
    ],
    example: { title: 'Shapes and parameters', steps: [
      'X (4 × 2) @ W1 (2 × 4) → 4 × 4; + b1 adds the same 4 biases to every row (broadcasting, NumPy lesson).',
      'H (4 × 4) @ W2 (4 × 1) → 4 × 1 → sigmoid → p.',
      'Rule: (rows × a) @ (a × b) → rows × b. The inner sizes must match.',
      'Parameters per dense layer = inputs × outputs + outputs: 2 × 4 + 4 = 12, 4 × 1 + 1 = 5, total 17.',
    ] },
    note: { title: 'In AI', text: 'Batches work the same way: 32 rows or 32 sentences go through as one matrix, which is why GPUs (fast at matrix multiplication) are what deep learning runs on. The GPU Computing lesson comes back to this.' },
    plain: [
      { term: 'layer (dense / fully connected)', means: 'A set of neurons that all read every output of the previous layer.', everyday: 'A panel of judges, each scoring every contestant.', ai: 'nn.Linear in PyTorch, Dense in Keras.' },
      { term: 'hidden layer', means: 'A layer between input and output; its values are not shown to you.', everyday: 'The kitchen between the order and the plate.', ai: 'Where the network builds its own features.' },
      { term: 'forward pass', means: 'Running inputs through every layer to get outputs.', everyday: 'An assembly line from raw parts to the finished item.', ai: 'Every prediction, and every LLM token, is one forward pass.' },
      { term: 'MLP', means: 'Multilayer perceptron: dense layers with activations in between.', everyday: 'Several panels of judges, each reading the panel before.', ai: 'Inside every Transformer block sits an MLP.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Layout', value: '2 → 4 → 1' },
      { label: 'W1 · W2', value: '2×4 · 4×1' },
      { label: 'Parameters', value: '17', hot: true },
      { label: 'Batch', value: '4 rows at once' },
    ],
    view: () => row(
      netGraph('a 2-4-1 network', 'Every input feeds every hidden neuron (amber), every hidden neuron feeds the output (teal).'),
      col(codeBox(PY_FWD, 'python', 'forward.py'), output(OUT_FWD, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'XOR',
    title: 'XOR: what one neuron cannot learn and two layers can',
    kind: 'Step',
    body: [
      '<strong>XOR</strong> (“exclusive or”) is 1 when exactly one input is 1: (0, 1) and (1, 0) give 1; (0, 0) and (1, 1) give 0. Plot the four points and the 1s sit on one diagonal, the 0s on the other. No single straight line can put both 1s on one side and both 0s on the other.',
      'One neuron draws exactly one straight line, so it fails: logistic regression predicts 0 for all four rows, accuracy <strong>0.5</strong>. This limit, pointed out by Minsky and Papert in 1969, slowed neural network research for years.',
      'Add a hidden layer and it works. Two ReLU neurons, with weights set by hand: h1 = relu(x1 + x2) counts the ones, h2 = relu(x1 + x2 − 1) fires only when both are on. Output = h1 − 2 × h2 gives <strong>0, 1, 1, 0</strong>. The hidden layer has made a new feature (“both on”) in which the problem is easy. Training (step 7) finds such weights by itself.',
    ],
    example: { title: 'Row (1, 1), by hand', steps: [
      'h1 = relu(1 + 1) = 2.',
      'h2 = relu(1 + 1 − 1) = 1.',
      'out = 2 − 2 × 1 = <strong>0</strong> ✓.',
      'Row (0, 1): h1 = 1, h2 = relu(0) = 0, out = 1 ✓.',
    ] },
    note: { title: 'In AI', text: 'The universal approximation theorem (Cybenko 1989, Hornik 1991) says one hidden layer with enough neurons can approximate any smooth function. In practice, deeper networks need far fewer neurons to do it, which is why modern networks are deep.' },
    plain: [
      { term: 'XOR', means: 'Exclusive or: true when exactly one of two inputs is true.', everyday: 'A hallway light with two switches: flip either one and it changes.', ai: 'The classic test that a model can learn non-linear patterns.' },
      { term: 'linearly separable', means: 'The classes can be split by one straight line (or flat plane).', everyday: 'Separating red and blue marbles with one ruler on the table.', ai: 'Linear models need it; neural networks do not.' },
      { term: 'learned feature', means: 'A new value a hidden neuron computes that makes the task easier.', everyday: 'Noticing “both lights are on” instead of checking each one.', ai: 'Hidden layers learn features automatically instead of by hand.' },
    ],
    lines: part(4),
    facts: [
      { label: 'One neuron', value: 'accuracy 0.5' },
      { label: 'Hidden ReLUs', value: '2' },
      { label: 'Output', value: '0, 1, 1, 0', hot: true },
    ],
    view: () => row(
      col(
        plane({ x: [-0.5, 1.5], y: [-0.5, 1.5], unit: 110, step: 0.5, padL: 30, title: 'XOR: no single line splits it',
          points: XOR_ROWS.map(([a, b2, c]) => ({ at: [a, b2] as XY, tone: (c ? 'keep' : 'a') as Tone, label: `(${a}, ${b2}) → ${c}`, side: (a ? 'left' : 'right') as 'left' | 'right' })),
          paths: [{ pts: [[-0.5, 1.0], [1.0, -0.5]], tone: 'b', dash: true }, { pts: [[0, 1.5], [1.5, 0]], tone: 'b', dash: true }],
          caption: 'Teal = 1, amber = 0. The two dashed lines are what the hidden neurons draw: h1 and h2.' }),
      ),
      col(
        table({ title: 'hand-set network', cols: ['x1', 'x2', 'h1', 'h2', 'out'],
          rows: XOR_ROWS.map(([a, b2]) => { const h1 = Math.max(0, a + b2), h2 = Math.max(0, a + b2 - 1); return [a, b2, h1, h2, h1 - 2 * h2]; }),
          cellTone: (i, j) => (j === 4 ? (XOR_ROWS[i][2] ? 'keep' : 'a') : j === 3 && i === 3 ? 'hot' : '') }),
        codeBox(PY_XOR, 'python', 'xor.py'), output(OUT_XOR, { title: 'Output', tone: (i) => (i === 0 ? 'null' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Loss',
    title: 'The loss: one number for how wrong the network is',
    kind: 'Step',
    body: [
      'To learn, the network needs a score to push down: the <strong>loss</strong>. For yes / no outputs it is <strong>binary cross-entropy</strong>: −log(p) when the truth is 1, −log(1 − p) when it is 0. Sure and right costs little (p = 0.9 → 0.105); unsure costs 0.693; sure and wrong costs a lot (p = 0.1 → 2.303) and grows without limit as p → 0.',
      'The random 2-4-1 network from step 3 has a mean loss of <strong>0.671</strong> on the 4 XOR rows, close to the 0.693 of pure guessing. Training will drive it toward 0. (The <code>np.clip</code> stops <code>log(0)</code> from giving infinity when a network becomes completely sure.)',
      'For <strong>more than two classes</strong> the output layer has one neuron per class, producing raw scores called <strong>logits</strong>. <strong>Softmax</strong> turns them into probabilities that sum to 1: logits (2, 1, 0.1) → (0.659, 0.242, 0.099). The loss is −log of the probability of the right class: 0.417 here. For a number to predict (a price), use mean squared error instead (Regression lesson).',
    ],
    example: { title: 'Softmax by hand', steps: [
      'e² = 7.389, e¹ = 2.718, e^0.1 = 1.105. Sum = 11.212.',
      'Divide each by the sum: 0.659, 0.242, 0.099. They add to 1.0.',
      'If class 0 is right: loss = −log(0.659) = <strong>0.417</strong>.',
      'If class 2 were right: −log(0.099) = 2.31. The loss punishes giving the right answer a low probability.',
    ] },
    note: { title: 'In AI', text: 'An LLM is trained with exactly this softmax + cross-entropy loss: at every position, its logits cover the whole vocabulary (50,257 tokens in GPT-2), and the loss is −log of the probability it gave the real next token.' },
    plain: [
      { term: 'loss function', means: 'A formula that gives one number for how wrong the predictions are; training lowers it.', everyday: 'The penalty points in a driving test.', ai: 'Cross-entropy for classes, MSE for numbers.' },
      { term: 'binary cross-entropy', means: '−log of the probability given to the true answer, for yes / no outputs.', everyday: 'A betting loss: confident wrong bets cost far more.', ai: 'BCEWithLogitsLoss in PyTorch (step 9).' },
      { term: 'logits', means: 'The raw output scores before sigmoid or softmax.', everyday: 'Raw votes before they are turned into percentages.', ai: 'LLMs output one logit per vocabulary token.' },
      { term: 'softmax', means: 'Turns a list of scores into probabilities: e^score / sum of e^scores.', everyday: 'Turning vote counts into vote shares.', ai: 'The last step before an LLM picks its next token; temperature divides the logits before it.' },
    ],
    lines: part(5),
    facts: [
      { label: 'p = 0.9 (right)', value: '0.105' },
      { label: 'p = 0.1 (wrong)', value: '2.303' },
      { label: 'Random net, XOR', value: '0.671', hot: true },
      { label: 'Softmax (2, 1, 0.1)', value: '0.659, 0.242, 0.099' },
    ],
    view: () => row(
      plane({ x: [0, 1], y: [0, 4], unit: 260, unitY: 55, step: 0.2, stepY: 1, padL: 30, title: 'loss when the truth is 1',
        paths: [{ pts: fn((p) => -Math.log(p), 0.02, 1), tone: 'a' }],
        points: [{ at: [0.9, 0.105], tone: 'keep', label: 'p 0.9 → 0.105', side: 'above' }, { at: [0.5, 0.693], tone: 'hot', label: 'p 0.5 → 0.693', side: 'right' }, { at: [0.1, 2.303], tone: 'drop', label: 'p 0.1 → 2.303', side: 'right' }],
        caption: 'x = the probability the network gave the right answer. y = −log(p).' }),
      col(codeBox(PY_LOSS, 'python', 'loss.py'), output(OUT_LOSS, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Backprop',
    title: 'Backpropagation: the chain rule, run backwards',
    kind: 'Concept',
    body: [
      'Training needs to know, for every weight: if I nudge it up a little, does the loss go up or down, and by how much? That number is the <strong>gradient</strong> dLoss/dw (Calculus lesson). <strong>Backpropagation</strong> computes all of them in one backward sweep, using the <strong>chain rule</strong>: multiply the local slopes along the path from the loss back to the weight.',
      'For the neuron of step 1 with truth y = 1: p = 0.269, loss = −log(0.269) = 1.313. For sigmoid + cross-entropy the slope of the loss with respect to z is simply <strong>p − y = −0.731</strong>. Then z = w1·x1 + w2·x2 + b, so dz/dw1 = x1 = 2 and dz/db = 1. Chain: dLoss/dw1 = −0.731 × 2 = <strong>−1.462</strong>, dLoss/dw2 = −0.731 × 3 = −2.193, dLoss/db = −0.731.',
      'Always check gradients numerically once: nudge each weight by ±0.000001 and measure the change in loss. The numeric answer (−1.462, −2.193) matches. Negative gradients say “raise these weights to lower the loss”, which makes sense: the truth is 1 and p is only 0.269.',
    ],
    example: { title: 'The chain, link by link', steps: [
      'dLoss/dp = −1 / p = −3.72 (from −log p).',
      'dp/dz = p (1 − p) = 0.269 × 0.731 = 0.197 (the sigmoid’s slope).',
      'dLoss/dz = −3.72 × 0.197 = −0.731 = p − y ✓.',
      'dLoss/dw2 = dLoss/dz × dz/dw2 = −0.731 × 3 = <strong>−2.193</strong>.',
    ] },
    note: { title: 'In AI', text: 'Nobody writes backprop by hand for real models. PyTorch records every operation in the forward pass and loss.backward() applies the chain rule through all of them (automatic differentiation, step 9). Knowing what it computes is what lets you debug vanishing or exploding gradients.' },
    plain: [
      { term: 'gradient', means: 'How much the loss changes when one weight changes a little; its sign gives the direction.', everyday: 'The slope under your feet on a hill.', ai: 'One gradient per weight, every training step.' },
      { term: 'chain rule', means: 'The slope through a chain of steps is the product of each step’s slope.', everyday: 'Rupees per dollar × dollars per euro = rupees per euro.', ai: 'The maths inside backpropagation.' },
      { term: 'backpropagation', means: 'Computing every gradient by going backwards from the loss through the network.', everyday: 'Tracing a late delivery back through each stop to see where time was lost.', ai: 'loss.backward() in PyTorch.' },
      { term: 'gradient check', means: 'Comparing backprop’s gradients with tiny numeric nudges.', everyday: 'Checking a calculator’s answer by rough hand maths.', ai: 'The standard test when you write a new layer.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Loss', value: '1.313' },
      { label: 'dLoss/dz', value: 'p − y = −0.731' },
      { label: 'dw', value: '(−1.462, −2.193)', hot: true },
      { label: 'Numeric check', value: 'matches' },
    ],
    view: () => row(
      neuronGraph({ grads: true, title: 'forward values and backward gradients', caption: 'Forward (left to right): z, p, loss. Backward (right to left): dL/dz, then dw = dL/dz × x.' }),
      col(codeBox(PY_BACK, 'python', 'backprop.py'), output(OUT_BACK, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Training loop',
    title: 'The training loop, from scratch',
    kind: 'Step',
    body: [
      'Training repeats three moves. <strong>Forward</strong>: compute predictions and the loss. <strong>Backward</strong>: compute every gradient with the chain rule. <strong>Update</strong>: move each weight a small step against its gradient, <code>W -= lr * dW</code>. That update is <strong>gradient descent</strong> from the Optimization lesson; <code>lr</code> is the <strong>learning rate</strong>.',
      'The backward lines follow step 6, one layer at a time. Output layer: dZ2 = p − y (averaged over the rows). Its weights: dW2 = Hᵀ dZ2. Pass the error back to the hidden layer through W2, and multiply by tanh’s slope, 1 − H²: dZ1 = (dZ2 W2ᵀ) × (1 − H²). Then dW1 = Xᵀ dZ1. Each pass over all the data is one <strong>epoch</strong>.',
      'On XOR, with learning rate 1.0: loss 0.671 at the start, 0.038 after 100 epochs, <strong>0.0012</strong> after 2,000. The predictions are 0.000, 0.999, 0.999, 0.002: XOR, learned from 4 examples, with weights nobody set by hand.',
    ],
    example: { title: 'One update, in words', steps: [
      'Forward: H = tanh(X W1 + b1), p = sigmoid(H W2 + b2), loss = mean cross-entropy.',
      'Backward: dZ2 → dW2, db2 → dZ1 → dW1, db1 (the error flows right to left).',
      'Update: each of the 17 parameters moves by −1.0 × its gradient.',
      'Repeat 2,000 times: the loss falls 0.671 → 0.0012.',
    ] },
    note: { title: 'Watch out', text: 'The loss falling on the training rows only shows the network can fit them. With 4 rows there is nothing left to test on; with real data, always watch a validation loss too (step 10).' },
    plain: [
      { term: 'gradient descent step', means: 'weight ← weight − learning rate × gradient.', everyday: 'Taking a step downhill, sized by how steep it is.', ai: 'Every optimiser (SGD, Adam) is a variant of this.' },
      { term: 'epoch', means: 'One full pass over the training data.', everyday: 'Reading the whole textbook once.', ai: 'Small models train for many epochs; LLMs often for about one.' },
      { term: 'transpose (Hᵀ)', means: 'Flipping a matrix so rows become columns.', everyday: 'Turning a class list from rows of students to columns.', ai: 'Appears in every backward pass to line the shapes up.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Learning rate', value: '1.0' },
      { label: 'Epochs', value: '2,000' },
      { label: 'Loss', value: '0.671 → 0.0012', hot: true },
      { label: 'Predictions', value: '0.000 0.999 0.999 0.002' },
    ],
    view: () => row(
      lineChart({ w: 400, h: 280, cats: ['0', '100', '250', '500', '1000', '2000'], y: [0, 0.7], yStep: 0.1, xLabel: 'epoch', title: 'training loss on XOR',
        series: [{ name: 'loss', vals: [0.6712, 0.0379, 0.0113, 0.0051, 0.0024, 0.0012], tone: 'keep' }],
        caption: 'Most of the drop happens in the first 100 epochs.' }),
      col(codeBox(PY_TRAIN, 'python', 'train.py'), output(OUT_TRAIN, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Learning rate',
    title: 'Learning rate and starting weights can make or break training',
    kind: 'Step',
    body: [
      'Same network, same start, three learning rates, 2,000 epochs each. <strong>0.01</strong>: steps too small, the loss only reaches 0.472: it would get there, slowly. <strong>1.0</strong>: 0.0012. <strong>50</strong>: steps so big the network jumps past every valley and saturates; the loss ends at 6.23, far worse than guessing. This is why the learning rate is the first hyperparameter to tune (Hyperparameter Tuning lesson).',
      'Start values matter too. If every weight starts equal (all 0.5 here), every hidden neuron computes the same thing, gets the same gradient and gets the same update. They stay identical forever: after 2,000 epochs all of W1 is 3.886, and the network behaves like it has one hidden neuron. The loss stalls at 0.479. This is the <strong>symmetry</strong> problem.',
      'The fix is <strong>random initialisation</strong>, scaled to the layer size so signals neither shrink nor blow up from layer to layer: <strong>Xavier / Glorot</strong> initialisation for tanh and sigmoid, <strong>He</strong> (Kaiming) initialisation for ReLU. PyTorch’s <code>nn.Linear</code> already starts with a scaled random init.',
    ],
    example: { title: 'Three learning rates', steps: [
      'lr 0.01 → loss 0.472: too slow.',
      'lr 1.0 → loss 0.0012: good for this tiny problem.',
      'lr 50 → loss 6.23: too big; it overshoots.',
      'Equal start → every column of W1 is 3.886: the 4 hidden neurons are clones.',
    ] },
    note: { title: 'In AI', text: 'Large models add a learning-rate schedule: a short warm-up from 0, then a slow decay (often cosine). A loss that suddenly becomes NaN or shoots up is usually a learning rate that is too high.' },
    plain: [
      { term: 'learning rate', means: 'The size of each update step.', everyday: 'Stride length walking down a hill in fog: tiny is slow, huge falls off.', ai: 'Typical starts: 1e-3 for Adam; much smaller to fine-tune LLMs.' },
      { term: 'symmetry problem', means: 'Neurons that start equal stay equal, so the layer acts as one neuron.', everyday: 'Four interns given identical instructions do identical work.', ai: 'Why weights never start at the same value.' },
      { term: 'Xavier / He initialisation', means: 'Random start weights scaled by the number of inputs to a layer.', everyday: 'Setting each tap’s pressure so the whole building gets water.', ai: 'Keeps deep networks trainable; built into PyTorch layers.' },
      { term: 'learning-rate schedule', means: 'Changing the learning rate during training, e.g. warm up then decay.', everyday: 'Running fast at first, then slowing near the finish line.', ai: 'Standard in Transformer training.' },
    ],
    lines: part(8),
    facts: [
      { label: 'lr 0.01', value: 'loss 0.472', hint: 'too slow' },
      { label: 'lr 1.0', value: 'loss 0.0012', hot: true },
      { label: 'lr 50', value: 'loss 6.23', hint: 'overshoots' },
      { label: 'Equal start', value: 'loss 0.479', hint: '4 clones' },
    ],
    view: () => row(
      table({ title: 'same network, 2,000 epochs', cols: ['start', 'learning rate', 'final loss'],
        rows: [['random', '0.01', '0.4718'], ['random', '1.0', '0.0012'], ['random', '50', '6.2306'], ['all 0.5', '1.0', '0.4792']],
        rowTone: (i) => (i === 1 ? 'keep' : i === 2 ? 'a' : ''), cellTone: (i, j) => (i === 3 && j === 0 ? 'null' : '') }),
      col(codeBox(PY_LR, 'python', 'lr_init.py'), output(OUT_LR, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'null' : i >= 4 ? 'a' : '') })),
    ),
  },
  {
    label: 'PyTorch',
    title: 'The same network in PyTorch: mini-batches and Adam',
    kind: 'Step',
    body: [
      'Real projects use a framework that does the backward pass for you. In <strong>PyTorch</strong> the network is <code>nn.Sequential</code> of <code>nn.Linear</code> layers and <code>nn.ReLU</code>. Here 2 → 16 → 16 → 1, which is <strong>337</strong> parameters, on the 450 training moons from the Hyperparameter Tuning lesson. The last layer outputs a logit; <code>BCEWithLogitsLoss</code> applies the sigmoid inside the loss, which is more stable.',
      'Each step uses a <strong>mini-batch</strong> of 32 rows instead of all 450: 15 updates per epoch instead of 1. Each gradient is a bit noisy, but many cheap steps beat a few exact ones, and the noise even helps escape bad spots. That is <strong>stochastic gradient descent</strong>. The optimiser is <strong>Adam</strong>, which gives every weight its own step size from the running average of its gradients.',
      'The loop is always the same four lines: <code>opt.zero_grad()</code>, compute the loss, <code>loss.backward()</code>, <code>opt.step()</code>. After 100 epochs the test accuracy is <strong>0.88</strong>, in line with the tuned SVM (0.873) and tree (0.887) on the same 150 rows. The picture is the network’s own prediction on a 0.1 grid: a smooth curved boundary.',
    ],
    example: { title: 'Count the updates', steps: [
      '450 rows / 32 per batch = 14 full batches + 1 batch of 2 → 15 batches per epoch.',
      '100 epochs × 15 = 1,500 weight updates.',
      'Training loss: 0.642 (epoch 1) → 0.272 (10) → 0.182 (50) → 0.220 (100): it wiggles, because every batch is different and lr 0.01 is a big step for Adam.',
      '<code>model.eval()</code> and <code>torch.no_grad()</code> for testing: no dropout, no gradient bookkeeping.',
    ] },
    note: { title: 'In AI', text: 'This four-line loop is the same one that trains image models and LLMs; what changes is the model inside nn.Sequential and the data in the loader. The PyTorch lesson later in this section goes through tensors, autograd and the training loop in depth.' },
    plain: [
      { term: 'mini-batch', means: 'A small random group of rows used for one update.', everyday: 'Tasting a spoonful instead of the whole pot before adding salt.', ai: 'Batch sizes of 16 to 512 are common; LLMs use far larger.' },
      { term: 'stochastic gradient descent (SGD)', means: 'Gradient descent on random mini-batches instead of all the data.', everyday: 'Steering by quick glances rather than stopping to read a full map.', ai: 'The way every deep network is trained.' },
      { term: 'Adam', means: 'An optimiser that adapts each weight’s step size using averages of its past gradients.', everyday: 'A hiker who takes longer strides on gentle, steady slopes.', ai: 'The default optimiser; AdamW adds weight decay (next step).' },
      { term: 'autograd', means: 'PyTorch’s automatic differentiation: it records operations and runs the chain rule for you.', everyday: 'A receipt of every step, read backwards.', ai: 'loss.backward() fills .grad for every parameter.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Layers', value: '2 → 16 → 16 → 1' },
      { label: 'Parameters', value: '337' },
      { label: 'Updates', value: '15 × 100 = 1,500' },
      { label: 'Test accuracy', value: '0.88', hot: true },
    ],
    view: () => row(
      regions({ x: [-2, 3], y: [-1.5, 2], unit: 52, step: 0.5, padL: 30,
        title: 'the trained network’s answer everywhere',
        caption: 'Background: the PyTorch model’s prediction on a 0.1 grid. Dots: the first 150 training rows.' },
      MOON_NET, 0.1, ['keep', 'a'], MOON_PTS),
      col(codeBox(PY_TORCH, 'python', 'torch_moons.py'), output(OUT_TORCH, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Overfitting',
    title: 'Overfitting, and three ways to stop it',
    kind: 'Step',
    body: [
      'A big network can memorise a small dataset. Give a 2 → 128 → 128 → 1 network (about 17,000 parameters) only <strong>60</strong> training rows and hold out the other 390 as a validation set. Its training loss falls to 0.000. Its validation loss is best at epoch 22 (0.218), then climbs to <strong>1.230</strong> by epoch 1,000: it has become very sure of wrong answers between the training points.',
      'Three standard fixes, often used together. <strong>Early stopping</strong>: keep the weights from the epoch with the best validation loss (epoch 22 here) and stop. <strong>Weight decay</strong>: pull every weight a little toward 0 at each step (AdamW’s <code>weight_decay</code>), the L2 regularisation of the Regression lesson. <strong>Dropout</strong>: during training, randomly switch off a share of neurons (here 50%), so no neuron can rely on any other.',
      'With dropout 0.5 and weight decay 1.0, the same big network’s validation loss stays flat at about <strong>0.25</strong> all the way to epoch 1,000. Note <code>m.train()</code> and <code>m.eval()</code>: dropout is on while training and off while measuring.',
    ],
    example: { title: 'Read the two runs', steps: [
      'Plain, epoch 22: train 0.155, val 0.218 → the best moment.',
      'Plain, epoch 1,000: train 0.000, val 1.230 → memorised; the gap is overfitting.',
      'Regularised, epoch 1,000: train 0.143, val 0.250 → it never memorises.',
      'Early stopping on the plain run gives the lowest val loss of all (0.218), for free: stop when validation stops improving.',
    ] },
    note: { title: 'In AI', text: 'More data is the strongest regulariser of all, and data augmentation (flipped images, reworded sentences) is a cheap way to get it. Large language models train on so much text that they rarely overfit in pre-training; fine-tuning on small data is where these tools matter again.' },
    plain: [
      { term: 'validation loss', means: 'The loss on held-out rows, measured during training.', everyday: 'Practice exams with new questions, taken during the term.', ai: 'The curve to watch; it decides when to stop.' },
      { term: 'early stopping', means: 'Stop (or keep the best weights) when validation loss stops improving.', everyday: 'Taking the bread out when it is golden, not when the timer says.', ai: 'An easy, effective default in every training loop.' },
      { term: 'weight decay', means: 'Shrinking weights a little each step; a penalty on large weights.', everyday: 'A gym that charges for every kilo of luggage you carry.', ai: 'AdamW(weight_decay=…) is standard for Transformers.' },
      { term: 'dropout', means: 'Randomly zeroing a share of neuron outputs during training.', everyday: 'Training a team where random players sit out each practice.', ai: 'nn.Dropout(p); turned off by model.eval().' },
    ],
    lines: part(10),
    facts: [
      { label: 'Training rows', value: '60', hint: '390 validation' },
      { label: 'Best epoch', value: '22', hint: 'val 0.218', hot: true },
      { label: 'Plain at 1,000', value: 'val 1.230' },
      { label: 'Dropout + wd', value: 'val 0.250' },
    ],
    view: () => row(
      lineChart({ w: 430, h: 300, cats: ['1', '22', '100', '500', '1000'], y: [0, 1.4], yStep: 0.2, xLabel: 'epoch', title: 'big network, 60 training rows', mark: 1,
        series: [
          { name: 'plain train', vals: [0.692, 0.155, 0.059, 0.001, 0], tone: 'a', dash: true, dy: 8 },
          { name: 'plain val', vals: [0.528, 0.218, 0.544, 1.028, 1.23], tone: 'a' },
          { name: 'reg. train', vals: [0.697, 0.252, 0.156, 0.142, 0.143], tone: 'keep', dash: true, dy: -6 },
          { name: 'reg. val', vals: [0.546, 0.264, 0.249, 0.239, 0.25], tone: 'keep', dy: 8 },
        ],
        caption: 'Dashed: training loss. Solid: validation loss. Line: epoch 22, where early stopping would stop the plain run.' }),
      col(codeBox(PY_OVER, 'python', 'overfit.py'), output(OUT_OVER, { title: 'Output', tone: (i) => (i === 2 || i === 6 ? 'keep' : i === 5 ? 'null' : '') })),
    ),
  },
  {
    label: 'In AI',
    title: 'From 17 weights to an LLM',
    kind: 'Why it matters',
    body: [
      'Everything in this lesson scales up unchanged. A network is layers of weighted sums and activations; training is forward pass, loss, backpropagation, update, over and over. The 2-4-1 net has 17 parameters; the PyTorch moons net 337; GPT-2 small about <strong>124 million</strong>; GPT-3 <strong>175 billion</strong>. The loop is the same.',
      'What changes from model to model is the <strong>architecture</strong>: how the layers are wired to suit the data. <strong>CNNs</strong> (next lesson) share weights across an image to find edges and shapes. <strong>RNNs and LSTMs</strong> carry a memory along a sequence. <strong>Transformers</strong> use attention to let every word look at every other word; inside each Transformer block is an MLP exactly like the one in step 3.',
      'And the practical lessons carry over too: check shapes first; watch training and validation loss; tune the learning rate before anything else; start from random, scaled weights; regularise when data is small. When an LLM is fine-tuned, all of these show up again.',
    ],
    example: { title: 'Where each step of this lesson lives in an LLM', steps: [
      'Neuron and layers (steps 1, 3): the MLP inside every Transformer block, with GELU or SwiGLU activations.',
      'Softmax + cross-entropy (step 5): the next-token loss over the whole vocabulary.',
      'Backprop and Adam (steps 6, 9): how all the weights are trained, with AdamW and a learning-rate schedule.',
      'Dropout, weight decay, early stopping (step 10): standard tools when fine-tuning on small data.',
    ] },
    note: { title: 'In AI', text: 'Parameter counts from the GPT-2 and GPT-3 papers. Modern open models (Llama, Mistral, Qwen) range from about 1 billion to several hundred billion parameters; the Open-Source LLMs lesson compares them.' },
    plain: [
      { term: 'architecture', means: 'How a network’s layers are arranged and connected.', everyday: 'A building’s floor plan, not the bricks.', ai: 'MLP, CNN, RNN, Transformer: same parts, different wiring.' },
      { term: 'deep learning', means: 'Machine learning with neural networks of many layers.', everyday: 'An assembly line with many stations, each refining the work.', ai: 'The basis of modern vision, speech and language models.' },
      { term: 'parameter count', means: 'The total number of weights and biases in a network.', everyday: 'The number of dials on a mixing desk.', ai: 'GPT-2 small ≈ 124 million; GPT-3 = 175 billion.' },
    ],
    facts: [
      { label: 'XOR net', value: '17' },
      { label: 'Moons net', value: '337' },
      { label: 'GPT-2 small', value: '≈ 124 million' },
      { label: 'GPT-3', value: '175 billion', hot: true },
    ],
    view: () => row(
      table({ title: 'same loop, bigger networks', cols: ['parameters', 'built from'],
        rows: [['17', '2 dense layers, tanh'], ['337', '3 dense layers, ReLU'], ['≈ 124 million', '12 Transformer blocks'], ['175 billion', '96 Transformer blocks']],
        lead: (i) => ['XOR net (step 7)', 'moons net (step 9)', 'GPT-2 small', 'GPT-3'][i],
        rowTone: (i) => (i >= 2 ? 'b' : 'keep') }),
      col(
        callout('Forward → loss → backward → update. Every network in this course trains this way.', 'keep'),
        callout('Next: CNNs, RNNs & LSTMs, Transformers: the wiring changes, the loop does not.'),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about neural networks',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Every answer points back to a step of this lesson, so you can back it with a number you have seen printed.',
      'Questions 6, 9 and 10 are the ones people most often get half right: why random start values matter, what overfitting looks like on a loss curve, and why PyTorch losses want raw scores (logits).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Interviewers often ask “why?” twice in a row. An answer that rests on something you can rerun (the 17 parameters, the learning rate of 50 that blew up) lets you keep going.' },
    view: () => row(col(...NN_QA.slice(0, 5)), col(...NN_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper or in a notebook before you look at the output. The answers were printed by running the solutions (part 11 of the code panel); each solution runs on its own.',
      'Exercises 1 to 3 are by hand: they are the sums interviewers ask you to do on a whiteboard. Exercises 4 and 5 change the code from steps 7 and 10.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output line for that exercise.',
      'Change one thing (a weight, the learning rate, the patience) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Rerun step 9 with torch.optim.SGD(lr=0.1) instead of Adam and compare the loss after 30 epochs. Then add one nn.Dropout(0.2) layer and see whether test accuracy moves. Explain each result in two sentences.' },
    lines: part(11),
    view: () => row(
      col(...NN_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers, one line per exercise', tone: () => 'keep' })),
    ),
  },
  ],
};
