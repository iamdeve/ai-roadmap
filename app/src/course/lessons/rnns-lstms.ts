// 06 · RNNs & LSTMs: networks with a memory, for sequences. Why order
// matters, one RNN step by hand, shapes and weight sharing across time,
// backpropagation through time and vanishing gradients, LSTM and GRU gates
// by hand, a memory test that only an LSTM with an open forget gate passes,
// padding and packing variable-length batches, forecasting against a naive
// baseline, a character-level language model (next-token prediction, the
// idea behind LLMs), stacked and bidirectional layers, and why attention
// replaced recurrence.
//
// Drawn as flat 2D diagrams: the unrolled RNN with its real hidden values,
// the LSTM gate table, and tables of the measured gradients and accuracies.
// Every output below was printed by Python 3.13 with NumPy 2.5.5 and
// PyTorch 2.15.0 on a CPU (run, not typed). The snippets ran one after
// another in one Python session, so later ones reuse np, torch, nn and count.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SEQ = String.raw`import numpy as np, torch, torch.nn as nn
from collections import Counter
a, b = "dog bites man".split(), "man bites dog".split()
print("same word counts:", Counter(a) == Counter(b))
print("same order:      ", a == b)
batch = torch.zeros(32, 15, 8)    # 32 sequences, 15 steps, 8 numbers each
print("sequence batch (batch, time, features):", tuple(batch.shape))`;
const OUT_SEQ = String.raw`same word counts: True
same order:       False
sequence batch (batch, time, features): (32, 15, 8)`;
const PY_STEP = String.raw`Wx = np.array([[0.5], [-1.0]])          # input -> hidden (2 x 1)
Wh = np.array([[0.1, 0.4], [-0.3, 0.2]])  # hidden -> hidden (2 x 2)
b = np.zeros(2)
h = np.zeros(2)                         # the memory starts empty
for t, x in enumerate([1.0, 0.0, 2.0]):
    h = np.tanh(Wx @ [x] + Wh @ h + b)
    print(f"t={t} x={x}  h={h.round(3)}")
rnn = nn.RNN(1, 2, batch_first=True)
with torch.no_grad():                   # same weights in PyTorch
    rnn.weight_ih_l0.copy_(torch.tensor(Wx)); rnn.weight_hh_l0.copy_(torch.tensor(Wh))
    rnn.bias_ih_l0.zero_(); rnn.bias_hh_l0.zero_()
    out, h_n = rnn(torch.tensor([[[1.0], [0.0], [2.0]]]))
print("PyTorch h:", [[round(v, 3) for v in r] for r in out[0].tolist()])`;
const OUT_STEP = String.raw`t=0 x=1.0  h=[ 0.462 -0.762]
t=1 x=0.0  h=[-0.253 -0.283]
t=2 x=2.0  h=[ 0.697 -0.963]
PyTorch h: [[0.462, -0.762], [-0.253, -0.283], [0.697, -0.963]]`;
const PY_SHAPES = String.raw`count = lambda m: sum(p.numel() for p in m.parameters())
torch.manual_seed(0)
rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True)
x = torch.randn(4, 7, 10)               # 4 sequences, 7 steps
out, h_n = rnn(x)
print("out:", tuple(out.shape), " h_n:", tuple(h_n.shape))
print("last step of out == h_n:", torch.allclose(out[:, -1], h_n[0]))
print("parameters:", count(rnn), "= 20*10 + 20*20 + 20 + 20")
print("for 7 steps or 700:", count(rnn), "(the same weights each step)")`;
const OUT_SHAPES = String.raw`out: (4, 7, 20)  h_n: (1, 4, 20)
last step of out == h_n: True
parameters: 640 = 20*10 + 20*20 + 20 + 20
for 7 steps or 700: 640 (the same weights each step)`;
const PY_VANISH = String.raw`def first_step_grad(model, T):
    torch.manual_seed(1)
    x = torch.randn(1, T, 1, requires_grad=True)
    out, _ = model(x)
    out[0, -1].sum().backward()          # the last output ...
    return x.grad[0, 0].abs().item()     # ... how much does step 0 move it?
torch.manual_seed(0)
rnn, lstm = nn.RNN(1, 16, batch_first=True), nn.LSTM(1, 16, batch_first=True)
with torch.no_grad():                    # gates are i, f, g, o in PyTorch
    lstm.bias_ih_l0[16:32] = 3.0         # forget gate near 1: keep the memory
for T in (5, 20, 50, 100):
    print(f"T={T:3}  RNN {first_step_grad(rnn, T):.1e}"
          f"   LSTM {first_step_grad(lstm, T):.1e}")`;
const OUT_VANISH = String.raw`T=  5  RNN 1.5e-02   LSTM 1.1e-01
T= 20  RNN 4.9e-07   LSTM 4.2e-02
T= 50  RNN 1.4e-14   LSTM 2.5e-03
T=100  RNN 3.5e-28   LSTM 1.3e-03`;
const PY_GATES = String.raw`sig = lambda z: 1 / (1 + np.exp(-z))
x, h_prev, c_prev = 1.0, 0.0, 2.0       # the cell already holds 2.0
i = sig(0.5 * x)                        # input gate: how much new to write
f = sig(2.0 * x)                        # forget gate: how much old to keep
g = np.tanh(1.0 * x)                    # candidate value to write
o = sig(0.0 * x)                        # output gate: how much to show
c = f * c_prev + i * g                  # new cell state
h = o * np.tanh(c)                      # new hidden state (the output)
print(f"i={i:.3f} f={f:.3f} g={g:.3f} o={o:.3f}")
print(f"c = {f:.3f}*{c_prev} + {i:.3f}*{g:.3f} = {c:.3f}   h = {h:.3f}")
cell = nn.LSTM(1, 1, batch_first=True)
with torch.no_grad():                   # PyTorch order: i, f, g, o
    cell.weight_ih_l0.copy_(torch.tensor([[0.5], [2.0], [1.0], [0.0]]))
    cell.weight_hh_l0.zero_(); cell.bias_ih_l0.zero_(); cell.bias_hh_l0.zero_()
    _, (h_n, c_n) = cell(torch.tensor([[[x]]]),
                         (torch.zeros(1, 1, 1), torch.full((1, 1, 1), c_prev)))
print(f"PyTorch: c={c_n.item():.3f} h={h_n.item():.3f}")
print("parameters RNN / LSTM / GRU (10 -> 20):", count(nn.RNN(10, 20)),
      count(nn.LSTM(10, 20)), count(nn.GRU(10, 20)))`;
const OUT_GATES = String.raw`i=0.622 f=0.881 g=0.762 o=0.500
c = 0.881*2.0 + 0.622*0.762 = 2.236   h = 0.489
PyTorch: c=2.236 h=0.489
parameters RNN / LSTM / GRU (10 -> 20): 640 2560 1920`;
const PY_MEMORY = String.raw`def memory_data(n, T, seed):            # label = was the FIRST value +1?
    g = torch.Generator().manual_seed(seed)
    X = 0.3 * torch.randn(n, T, 1, generator=g)   # distracting noise
    first = torch.randint(0, 2, (n,), generator=g)
    X[:, 0, 0] = first * 2.0 - 1.0                # +1 or -1 at step 0
    return X, first
class Classifier(nn.Module):            # many-to-one: read all, answer once
    def __init__(self, cell, forget_bias=None):
        super().__init__()
        self.rnn = cell(1, 32, batch_first=True)
        if forget_bias is not None:     # open the LSTM forget gate at the start
            with torch.no_grad():
                self.rnn.bias_ih_l0[32:64] = forget_bias
        self.head = nn.Linear(32, 2)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])     # the last hidden state
def train_eval(cell, T, forget_bias=None, epochs=10):
    Xtr, ytr = memory_data(2000, T, 0); Xte, yte = memory_data(500, T, 1)
    torch.manual_seed(0)
    model = Classifier(cell, forget_bias)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(epochs):
        for idx in torch.randperm(2000).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    with torch.no_grad():
        return (model(Xte).argmax(1) == yte).float().mean().item()
for T in (5, 20, 50):
    print(f"T={T:2}: RNN {train_eval(nn.RNN, T):.2f}"
          f"  GRU {train_eval(nn.GRU, T):.2f}"
          f"  LSTM {train_eval(nn.LSTM, T):.2f}"
          f"  LSTM, forget bias 3: {train_eval(nn.LSTM, T, 3.0):.2f}")`;
const OUT_MEMORY = String.raw`T= 5: RNN 1.00  GRU 1.00  LSTM 1.00  LSTM, forget bias 3: 1.00
T=20: RNN 1.00  GRU 0.44  LSTM 0.54  LSTM, forget bias 3: 1.00
T=50: RNN 0.49  GRU 0.52  LSTM 0.49  LSTM, forget bias 3: 1.00`;
const PY_PACK = String.raw`from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
seqs = [torch.tensor([[1.], [2.], [3.]]), torch.tensor([[4.], [5.]])]
padded = pad_sequence(seqs, batch_first=True)    # zeros fill the gap
lengths = torch.tensor([3, 2])
print("padded batch:", padded.squeeze(-1).tolist())
torch.manual_seed(0)
gru = nn.GRU(1, 4, batch_first=True)
_, h_pad = gru(padded)
packed = pack_padded_sequence(padded, lengths, batch_first=True,
                              enforce_sorted=False)
_, h_pack = gru(packed)
_, h_alone = gru(seqs[1].unsqueeze(0))           # the short one on its own
r = lambda t: [round(v, 3) for v in t.tolist()]
print("short sequence, padded:", r(h_pad[0, 1]))
print("short sequence, packed:", r(h_pack[0, 1]))
print("short sequence, alone: ", r(h_alone[0, 0]))`;
const OUT_PACK = String.raw`padded batch: [[1.0, 2.0, 3.0], [4.0, 5.0, 0.0]]
short sequence, padded: [-0.205, 0.586, -0.42, -0.354]
short sequence, packed: [-0.233, 0.626, -0.566, -0.206]
short sequence, alone:  [-0.233, 0.626, -0.566, -0.206]`;
const PY_FORECAST = String.raw`g = torch.Generator().manual_seed(0)
t = torch.arange(700) * 0.1
series = torch.sin(t) + 0.1 * torch.randn(700, generator=g)
W = 20                                           # look back 20 steps
Xw = torch.stack([series[i:i + W] for i in range(700 - W)]).unsqueeze(-1)
yw = series[W:]                                  # the next value
Xtr, ytr, Xte, yte = Xw[:500], yw[:500], Xw[500:], yw[500:]  # time order
class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.head = nn.Linear(16, 1)
    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).squeeze(-1)
torch.manual_seed(0)
model = Forecaster()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(200):                          # full batch
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(Xtr), ytr)
    loss.backward(); opt.step()
with torch.no_grad():
    mae = (model(Xte) - yte).abs().mean().item()
naive = (Xte[:, -1, 0] - yte).abs().mean().item()  # "same as last step"
print(f"test MAE: naive {naive:.3f}   LSTM {mae:.3f}")
print(f"the noise alone: {0.1 * (2 / np.pi) ** 0.5:.3f} (the best any model can do)")`;
const OUT_FORECAST = String.raw`test MAE: naive 0.139   LSTM 0.095
the noise alone: 0.080 (the best any model can do)`;
const PY_CHARLM = String.raw`text = "the cat sat on the mat. the dog sat on the log. " * 4
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])
print("text length", len(text), " vocabulary", len(chars), "characters")
class CharLM(nn.Module):                         # many-to-many
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 16)
        self.lstm = nn.LSTM(16, 64, batch_first=True)
        self.head = nn.Linear(64, V)
    def forward(self, x, state=None):
        out, state = self.lstm(self.emb(x), state)
        return self.head(out), state
torch.manual_seed(0)
lm = CharLM(len(chars))
opt = torch.optim.Adam(lm.parameters(), lr=0.01)
x_in, y_next = ids[:-1].unsqueeze(0), ids[1:].unsqueeze(0)   # shift by one
for step in range(151):
    logits, _ = lm(x_in)
    loss = nn.functional.cross_entropy(logits[0], y_next[0])
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 50, 150):
        print(f"step {step:3}  loss {loss.item():.3f}")
with torch.no_grad():                            # generate, one char at a time
    out, state = "the d", None
    logits, state = lm(torch.tensor([[stoi[c] for c in out]]))
    for _ in range(30):
        nxt = logits[0, -1].argmax().item()      # greedy: most likely char
        out += chars[nxt]
        logits, state = lm(torch.tensor([[nxt]]), state)
print("generated:", repr(out))`;
const OUT_CHARLM = String.raw`text length 192  vocabulary 14 characters
step   0  loss 2.644
step  50  loss 0.065
step 150  loss 0.016
generated: 'the dog sat on the log. the cat sat'`;
const PY_STACK = String.raw`deep = nn.LSTM(10, 20, num_layers=2, bidirectional=True, batch_first=True)
out, (h_n, c_n) = deep(torch.randn(4, 7, 10))
print("out:", tuple(out.shape), " h_n:", tuple(h_n.shape))
print("parameters:", count(deep))
print("layer 1 forward:", count(nn.LSTM(10, 20)),
      " layer 2 forward:", count(nn.LSTM(40, 20)))`;
const OUT_STACK = String.raw`out: (4, 7, 40)  h_n: (4, 4, 20)
parameters: 15040
layer 1 forward: 2560  layer 2 forward: 4960`;
const PY_ATTN = String.raw`torch.manual_seed(0)
attn = nn.MultiheadAttention(16, num_heads=1, batch_first=True)
embed = nn.Linear(1, 16)                 # lift each number to 16 dims
for T in (5, 20, 50, 100):
    x = torch.randn(1, T, 1, requires_grad=True)
    e = embed(x)
    out, _ = attn(e, e, e)               # every step looks at every step
    out[0, -1].sum().backward()
    print(f"T={T:3}  step 0 -> last output: {x.grad[0, 0].abs().item():.1e}"
          f"   sequential steps: RNN {T}, attention 1")`;
const OUT_ATTN = String.raw`T=  5  step 0 -> last output: 9.1e-02   sequential steps: RNN 5, attention 1
T= 20  step 0 -> last output: 1.4e-02   sequential steps: RNN 20, attention 1
T= 50  step 0 -> last output: 3.9e-03   sequential steps: RNN 50, attention 1
T=100  step 0 -> last output: 1.6e-03   sequential steps: RNN 100, attention 1`;
const RNN_PY_PRACTICE = String.raw`import numpy as np, torch, torch.nn as nn
# P1. an RNN with one hidden number, by hand
h = 0.0
for x in [1.0, -1.0, 2.0]:
    h = np.tanh(0.5 * x + 0.8 * h)
    print("P1", round(float(h), 3))
# P2. parameter counts
count = lambda m: sum(p.numel() for p in m.parameters())
print("P2", count(nn.LSTM(32, 64)), count(nn.GRU(32, 64)),
      count(nn.LSTM(32, 64, num_layers=2)))
# P3. shapes
m = nn.LSTM(8, 16, num_layers=3, bidirectional=True, batch_first=True)
out, (h_n, c_n) = m(torch.randn(5, 12, 8))
print("P3", tuple(out.shape), tuple(h_n.shape))
# P4. another baseline: the mean of the last 3 values
g = torch.Generator().manual_seed(0)
series = torch.sin(torch.arange(700) * 0.1) + 0.1 * torch.randn(700, generator=g)
W = 20
Xw = torch.stack([series[i:i + W] for i in range(700 - W)])
yw = series[W:]
Xte, yte = Xw[500:], yw[500:]
print("P4", round((Xte[:, -3:].mean(1) - yte).abs().mean().item(), 3),
      round((Xte[:, -1] - yte).abs().mean().item(), 3))
# P5. one LSTM step from gate values
f, i, g_, o, c_prev = 0.9, 0.2, -0.5, 0.8, 1.5
c = f * c_prev + i * g_
print("P5", round(c, 3), round(o * float(np.tanh(c)), 3))`;
const RNN_OUT_PRACTICE = String.raw`P1 0.462
P1 -0.13
P1 0.715
P2 25088 18816 58368
P3 (5, 12, 32) (6, 5, 16)
P4 0.153 0.139
P5 1.25 0.679`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['sequences: order matters', PY_SEQ],
  ['one RNN step by hand', PY_STEP],
  ['shapes and parameters', PY_SHAPES],
  ['vanishing gradients through time', PY_VANISH],
  ['LSTM gates by hand', PY_GATES],
  ['memory test: RNN, GRU, LSTM', PY_MEMORY],
  ['padding and packing', PY_PACK],
  ['forecasting against a naive baseline', PY_FORECAST],
  ['a character-level language model', PY_CHARLM],
  ['stacked and bidirectional', PY_STACK],
  ['attention reaches back in one step', PY_ATTN],
  ['practice: solutions', RNN_PY_PRACTICE],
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

const RNN_QA = [
  card('1. What problem do RNNs solve?', 'Inputs where order matters and length varies: text, speech, time series. They read one step at a time and keep a hidden state, using the same weights at every step, so any length works with a fixed number of parameters (640 for RNN(10, 20), step 3).'),
  card('2. Write the RNN update and explain it.', 'h_t = tanh(Wx·x_t + Wh·h_(t−1) + b). The new memory mixes the current input with the old memory; tanh keeps it bounded. Step 2 computes three steps by hand and matches nn.RNN.'),
  card('3. Why do plain RNNs struggle with long sequences?', 'Backpropagation through time multiplies one factor per step, so gradients vanish (or explode) exponentially. Step 4: the first input’s effect on the last output was 3.5e-28 after 100 steps. In practice, memory beyond a few dozen steps is lost.'),
  card('4. Explain the LSTM gates.', 'Forget gate: how much old cell state to keep. Input gate: how much new candidate to write. Output gate: how much memory to expose. c = f·c_old + i·g; h = o·tanh(c). The additive cell update lets gradients flow when f ≈ 1 (step 5).'),
  card('5. LSTM or GRU?', 'GRU has two gates and no separate cell state: 3 weight blocks instead of 4, about 25% fewer parameters (1,920 against 2,560). Accuracy is usually similar; try both, GRU first if speed or data is limited.'),
  card('6. How do you fix exploding gradients? Vanishing ones?', 'Exploding: gradient clipping (clip_grad_norm_). Vanishing: gated cells (LSTM, GRU), a forget-gate bias that starts open (step 6: 1.00 against 0.49 at 50 steps), good initialisation, shorter sequences, or attention.'),
  card('7. How do you batch sequences of different lengths?', 'Pad to the longest, then pack with the true lengths so the RNN skips the padding (step 7: padded state was wrong, packed matched). For per-step losses, ignore padded positions with ignore_index or a mask.'),
  card('8. What is teacher forcing?', 'During training, feed the true previous token rather than the model’s own prediction. It trains every position in parallel and fast (step 9), but at generation time the model must use its own outputs, so errors can compound (exposure bias).'),
  card('9. When can you use a bidirectional RNN?', 'When the whole input is available, as in classification, tagging or speech recognition on a finished clip. Not for generation or live forecasting, where the future is unknown. It doubles the output size and the parameters (step 10).'),
  card('10. Why did Transformers replace RNNs?', 'Attention connects any two positions in one step (step 11: 1.6e-03 at 100 steps against 3.5e-28) and processes all positions in parallel, which suits GPUs. RNNs still win on memory at inference: one fixed state, no growing cache, which is why Mamba and RWKV revisit recurrence.'),
];

const RNN_PRACTICE_CARDS = [
  card('1. An RNN by hand', 'One hidden number: h = tanh(0.5 x + 0.8 h_old), starting at h = 0. Inputs 1, −1, 2. Write h after each step.'),
  card('2. Count the parameters', 'nn.LSTM(32, 64), nn.GRU(32, 64), and nn.LSTM(32, 64, num_layers=2). Use 4 blocks for LSTM, 3 for GRU, and remember layer 2 reads 64 inputs.'),
  card('3. Predict the shapes', 'nn.LSTM(8, 16, num_layers=3, bidirectional=True, batch_first=True) on a (5, 12, 8) batch. What are the shapes of out and h_n?'),
  card('4. Another baseline', 'On the sine series of step 8, forecast the next value as the mean of the last 3 values. Is it better or worse than “same as last value” (0.139)? Why?'),
  card('5. One LSTM step from the gates', 'f = 0.9, i = 0.2, g = −0.5, o = 0.8, c_old = 1.5. Find the new c and h.'),
  card('6. Say it out loud', 'Explain to a friend, in two sentences and with no maths, why a plain RNN forgets the start of a long sentence and how an LSTM keeps it.', 'keep'),
];

// ---------------------------------------------------------------- views
/** The RNN of part 2, unrolled over its three steps, with the real hidden states. */
const unrolled = () => graph({
  w: 560, h: 230, r: 20, title: 'one RNN, unrolled over 3 steps', caption: 'The same Wx and Wh at every step. Each h carries the memory forward to the next step.',
  nodes: [
    { id: 'x0', x: 110, y: 200, label: '1', sub: 'x0', subRight: true },
    { id: 'x1', x: 280, y: 200, label: '0', sub: 'x1', subRight: true },
    { id: 'x2', x: 450, y: 200, label: '2', sub: 'x2', subRight: true },
    { id: 'hs', x: 30, y: 90, label: '0', sub: 'start', subUp: true, tone: 'null' },
    { id: 'h0', x: 110, y: 90, box: 120, label: '(0.462, −0.762)', tone: 'b', sub: 'h0', subUp: true },
    { id: 'h1', x: 280, y: 90, box: 120, label: '(−0.253, −0.283)', tone: 'b', sub: 'h1', subUp: true },
    { id: 'h2', x: 450, y: 90, box: 120, label: '(0.697, −0.963)', tone: 'keep', sub: 'h2 = final', subUp: true },
  ],
  edges: [
    { from: 'x0', to: 'h0', dir: true, label: 'Wx', tone: 'a' }, { from: 'x1', to: 'h1', dir: true, label: 'Wx', tone: 'a' }, { from: 'x2', to: 'h2', dir: true, label: 'Wx', tone: 'a' },
    { from: 'hs', to: 'h0', dir: true }, { from: 'h0', to: 'h1', dir: true, label: 'Wh', tone: 'hot' }, { from: 'h1', to: 'h2', dir: true, label: 'Wh', tone: 'hot' },
  ],
});
const MEMORY: string[][] = [['1.00', '1.00', '1.00', '1.00'], ['1.00', '0.44', '0.54', '1.00'], ['0.49', '0.52', '0.49', '1.00']];
const acc = (v: string): Tone => (+v >= 0.95 ? 'keep' : +v <= 0.6 ? 'drop' : '');

export const lesson: Lesson = {
  id: '06-rnns-lstms',
  code,
  factsTitle: 'The sequence model',
  factsFoot: 'Read one step, update the memory, pass it on; the same weights at every step.',
  steps: [
  {
    label: 'Sequences',
    title: 'Sequences: when the order is the meaning',
    kind: 'Concept',
    body: [
      'Text, speech, sensor readings, prices and clicks all arrive as <strong>sequences</strong>: the same kind of item, one after another, where order matters. “dog bites man” and “man bites dog” contain exactly the same words (the counts are equal), but they are not the same news.',
      'The models so far take a fixed-size input and ignore order. A bag-of-words model sees those two sentences as identical, and a dense layer needs every input to have the same length, while sentences do not.',
      'A <strong>recurrent neural network (RNN)</strong> reads a sequence one step at a time and keeps a running <strong>hidden state</strong>, a memory of what it has seen so far. In PyTorch a batch of sequences is a 3-D tensor <code>(batch, time, features)</code>: here 32 sequences, 15 steps each, 8 numbers per step (for text, those 8 numbers would be a word’s embedding).',
    ],
    example: { title: 'Read the tensor shape', steps: [
      '32 = how many sequences are processed together (the batch).',
      '15 = how many steps each one has (time, or sequence length).',
      '8 = how many numbers describe one step (features).',
      'With <code>batch_first=True</code> PyTorch expects exactly this order; without it, time comes first.',
    ] },
    note: { title: 'Watch out', text: 'PyTorch’s RNN layers default to batch_first=False, meaning (time, batch, features). Passing a batch-first tensor without setting it gives no error, just wrong results. Set batch_first=True and keep it everywhere.' },
    plain: [
      { term: 'sequence', means: 'Ordered items where position carries meaning.', everyday: 'The notes of a song: same notes, other order, other song.', ai: 'Sentences, audio frames, time series, user sessions.' },
      { term: 'hidden state', means: 'A vector the network updates at every step to remember the past.', everyday: 'Your running summary while reading a story.', ai: 'The RNN’s only memory; its size is hidden_size.' },
      { term: 'time step', means: 'One position in the sequence.', everyday: 'One word of a sentence, one day of prices.', ai: 'An RNN does one update per time step.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Same counts', value: 'True' },
      { label: 'Same order', value: 'False', hot: true },
      { label: 'Batch tensor', value: '(32, 15, 8)' },
      { label: 'Axes', value: 'batch, time, features' },
    ],
    view: () => row(
      table({ title: 'two sentences, one bag of words', cols: ['dog', 'bites', 'man', 'meaning'],
        rows: [[1, 1, 1, 'the dog did it'], [1, 1, 1, 'the man did it']], lead: (i) => ['dog bites man', 'man bites dog'][i],
        colTone: (j) => (j === 3 ? 'hot' : '') , caption: 'Equal counts, different meaning: order carries information.' }),
      col(codeBox(PY_SEQ, 'python', 'sequences.py'), output(OUT_SEQ, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'RNN step',
    title: 'One RNN step by hand: new memory from input and old memory',
    kind: 'Step',
    body: [
      'At every step an RNN computes <strong>h_t = tanh(Wx · x_t + Wh · h_(t−1) + b)</strong>: the new hidden state mixes the current input (through weights Wx) with the previous hidden state (through Wh), and tanh keeps it between −1 and 1. That is a dense layer with one extra input: its own last output.',
      'Here the hidden state has 2 numbers, the input 1, and the sequence is 1, 0, 2. The memory starts at 0. After step 0 it is (0.462, −0.762). At step 1 the input is 0, yet h changes to (−0.253, −0.283): that change comes only from the memory term Wh · h. After step 2 it is (0.697, −0.963), a summary of all three inputs.',
      'PyTorch’s <code>nn.RNN</code> with the same weights prints the same three states. The loop is the whole idea; everything else in this lesson is about making that memory last longer and train better.',
    ],
    example: { title: 'Step 0, first hidden number', steps: [
      'Wx row 1 × x = 0.5 × 1 = 0.5.',
      'Wh row 1 · h = (0.1, 0.4) · (0, 0) = 0, since the memory starts empty.',
      'tanh(0.5 + 0) = <strong>0.462</strong>.',
      'Second number: tanh(−1.0 × 1) = −0.762.',
    ] },
    note: { title: 'In AI', text: 'PyTorch keeps two biases (bias_ih and bias_hh) that are simply added together; they are both zeroed here. tanh, not ReLU, is the default because the memory is fed back many times and must stay bounded.' },
    plain: [
      { term: 'recurrence', means: 'Feeding a layer’s output back in as an input at the next step.', everyday: 'Adding today’s news to yesterday’s summary to get today’s summary.', ai: 'The defining loop of RNNs, LSTMs and GRUs.' },
      { term: 'Wh (recurrent weights)', means: 'The matrix that carries the old hidden state into the new one.', everyday: 'How much yesterday’s mood colours today’s.', ai: 'Its size decides whether gradients shrink or blow up (step 4).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Rule', value: 'h = tanh(Wx·x + Wh·h + b)' },
      { label: 'Inputs', value: '1, 0, 2' },
      { label: 'Final h', value: '(0.697, −0.963)', hot: true },
      { label: 'PyTorch', value: 'same values' },
    ],
    view: () => row(
      unrolled(),
      col(codeBox(PY_STEP, 'python', 'rnn_step.py'), output(OUT_STEP, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Shapes',
    title: 'Shapes and parameters: the same weights at every step',
    kind: 'Concept',
    body: [
      '<code>nn.RNN(input_size=10, hidden_size=20, batch_first=True)</code> on 4 sequences of 7 steps returns two things. <strong>out</strong>, shape (4, 7, 20): the hidden state at every step, for tasks that need an answer per step (tagging each word). <strong>h_n</strong>, shape (1, 4, 20): only the final hidden state, for tasks that need one answer per sequence (sentiment). The last step of out equals h_n.',
      'The parameters: Wx is 20 × 10 = 200, Wh is 20 × 20 = 400, plus two biases of 20: <strong>640</strong>. The count does not depend on the sequence length, because the same weights are reused at every step. That is <strong>weight sharing across time</strong>, the sequence version of a CNN sharing its filter across space.',
      'h_n has a leading 1 because it stacks one state per layer and direction. With 2 layers it would be (2, 4, 20); bidirectional doubles it again (step 10).',
    ],
    example: { title: 'Count the 640', steps: [
      'weight_ih: hidden × input = 20 × 10 = 200.',
      'weight_hh: hidden × hidden = 20 × 20 = 400.',
      'bias_ih + bias_hh: 20 + 20 = 40.',
      'Total <strong>640</strong>, for 7 steps or 700.',
    ] },
    note: { title: 'Watch out', text: 'For many-to-one tasks, use h_n or out[:, -1] only when every sequence has the same length. With padded batches the last position may be padding; step 7 shows the fix.' },
    plain: [
      { term: 'many-to-one', means: 'Read a whole sequence, give one answer.', everyday: 'Reading a review, then giving it a star rating.', ai: 'Sentiment, spam detection, sequence classification.' },
      { term: 'many-to-many', means: 'Give an answer at every step.', everyday: 'Underlining each word’s part of speech as you read.', ai: 'Tagging, and next-token prediction in language models (step 9).' },
      { term: 'weight sharing across time', means: 'Using the same weights at every position in the sequence.', everyday: 'One reader reading every word, not a new reader per word.', ai: 'Lets an RNN handle any length with a fixed number of parameters.' },
    ],
    lines: part(3),
    facts: [
      { label: 'out', value: '(4, 7, 20)' },
      { label: 'h_n', value: '(1, 4, 20)' },
      { label: 'Parameters', value: '640', hot: true },
      { label: 'Depends on length?', value: 'no' },
    ],
    view: () => row(
      table({ title: 'nn.RNN(10, 20) on a (4, 7, 10) batch', cols: ['shape', 'holds'],
        rows: [['(4, 7, 20)', 'hidden state at every step'], ['(1, 4, 20)', 'final hidden state only'], ['20 × 10', 'input → hidden'], ['20 × 20', 'hidden → hidden']],
        lead: (i) => ['out', 'h_n', 'weight_ih', 'weight_hh'][i], rowTone: (i) => (i < 2 ? 'b' : 'a') }),
      col(codeBox(PY_SHAPES, 'python', 'shapes.py'), output(OUT_SHAPES, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Vanishing',
    title: 'Backpropagation through time, and the vanishing gradient',
    kind: 'Concept',
    body: [
      'To train an RNN, PyTorch unrolls it (as in the step 2 diagram) and runs ordinary backpropagation through the chain of steps: <strong>backpropagation through time (BPTT)</strong>. The gradient that tells step 0 how it affected the last output has to pass back through every step, and each step multiplies it by a factor from Wh and tanh’s slope.',
      'When those factors are below 1, the product shrinks exponentially. The code measures how much the first input moves the last output: for a plain RNN it falls from 1.5 × 10⁻² at 5 steps to <strong>3.5 × 10⁻²⁸</strong> at 100 steps. In practice the RNN cannot learn anything that depends on inputs more than a few dozen steps back. When the factors are above 1, the product explodes instead.',
      'The LSTM was built to fix this (next step). With its forget gate starting open, the same measurement gives 1.3 × 10⁻³ at 100 steps: smaller than at the start, but 10²⁵ times larger than the RNN’s.',
    ],
    example: { title: 'Why exponential?', steps: [
      'Say each step multiplies the gradient by 0.5.',
      'After 10 steps: 0.5¹⁰ ≈ 0.001.',
      'After 100 steps: 0.5¹⁰⁰ ≈ 8 × 10⁻³¹, numerically nothing.',
      'With factor 1.5 instead: 1.5¹⁰⁰ ≈ 4 × 10¹⁷, an exploding gradient.',
    ] },
    note: { title: 'In AI', text: 'Exploding gradients are fixed with gradient clipping: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) before opt.step(). Vanishing ones need a different architecture: gates (LSTM, GRU), or attention, which connects distant steps directly (step 11).' },
    plain: [
      { term: 'BPTT', means: 'Backpropagation run through the unrolled steps of an RNN.', everyday: 'Retracing a chain of whispers back to the first person.', ai: 'How every RNN, LSTM and GRU is trained.' },
      { term: 'gradient clipping', means: 'Scaling the gradient down when its size passes a limit.', everyday: 'A speed limiter on a car.', ai: 'Standard in RNN and LLM training to stop exploding gradients.' },
    ],
    lines: part(4),
    facts: [
      { label: 'RNN, 5 steps', value: '1.5e-02' },
      { label: 'RNN, 100 steps', value: '3.5e-28', hot: true },
      { label: 'LSTM, 100 steps', value: '1.3e-03' },
      { label: 'Fix for exploding', value: 'gradient clipping' },
    ],
    view: () => row(
      table({ title: 'how much step 0 moves the last output', cols: ['steps', 'RNN', 'LSTM (forget gate open)'],
        rows: [[5, '1.5e-02', '1.1e-01'], [20, '4.9e-07', '4.2e-02'], [50, '1.4e-14', '2.5e-03'], [100, '3.5e-28', '1.3e-03']],
        cellTone: (i, j) => (j === 1 && i >= 1 ? 'drop' : j === 2 ? 'keep' : '') }),
      col(codeBox(PY_VANISH, 'python', 'vanishing.py'), output(OUT_VANISH, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'LSTM gates',
    title: 'The LSTM: a memory cell with three gates',
    kind: 'Concept',
    body: [
      'An <strong>LSTM</strong> (long short-term memory, 1997) adds a second state, the <strong>cell state c</strong>, a memory lane that runs through the steps with only small, controlled edits. Three <strong>gates</strong>, each a sigmoid between 0 and 1, decide the edits. The <strong>forget gate f</strong>: how much of the old c to keep. The <strong>input gate i</strong>: how much of a new candidate g to write. The <strong>output gate o</strong>: how much of the memory to show as h.',
      'Two lines do the work: <strong>c = f · c_old + i · g</strong> and <strong>h = o · tanh(c)</strong>. Here the cell holds 2.0; f = 0.881 keeps most of it, i = 0.622 writes part of g = 0.762, so c = 2.236; o = 0.5 shows half, h = 0.489. PyTorch, given the same weights, agrees.',
      'Why this fixes vanishing gradients: c is updated by multiplying with f and adding, not by squashing through tanh at every step. When f is near 1, the gradient flows back along c almost unchanged. The <strong>GRU</strong> (2014) merges the gates into two and drops the separate cell; it has 3 weight blocks to the LSTM’s 4 (1,920 against 2,560 parameters here) and often works as well.',
    ],
    example: { title: 'The cell update', steps: [
      'Keep: f × c_old = 0.881 × 2.0 = 1.762.',
      'Write: i × g = 0.622 × 0.762 = 0.474.',
      'c = 1.762 + 0.474 = <strong>2.236</strong>.',
      'Show: h = o × tanh(c) = 0.5 × 0.977 = <strong>0.489</strong>.',
    ] },
    note: { title: 'Watch out', text: 'PyTorch stacks the four gate weights in the order input, forget, cell (g), output. To set the forget-gate bias of an LSTM with hidden size H, change bias_ih_l0[H:2H]; that is what steps 4 and 6 do.' },
    plain: [
      { term: 'cell state', means: 'The LSTM’s long-term memory, edited a little at each step.', everyday: 'A notebook you add to and cross things out of, rather than rewriting.', ai: 'Lets gradients travel back many steps.' },
      { term: 'gate', means: 'A sigmoid between 0 and 1 that scales how much of something passes.', everyday: 'A tap that can be off, on, or partly open.', ai: 'Forget, input and output gates in an LSTM; update and reset in a GRU.' },
      { term: 'GRU', means: 'A simpler gated RNN with two gates and no separate cell state.', everyday: 'A notebook and summary combined in one page.', ai: '25% fewer parameters than an LSTM, often similar accuracy.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Gates i, f, o', value: '0.622, 0.881, 0.5' },
      { label: 'New cell c', value: '2.236', hot: true },
      { label: 'Output h', value: '0.489' },
      { label: 'RNN / GRU / LSTM', value: '640 / 1,920 / 2,560' },
    ],
    view: () => row(
      table({ title: 'one LSTM step (the cell held 2.0)', cols: ['formula', 'value', 'job'],
        rows: [['σ(0.5 x)', '0.622', 'how much new to write'], ['σ(2 x)', '0.881', 'how much old to keep'], ['tanh(1 x)', '0.762', 'the new candidate'], ['σ(0 x)', '0.500', 'how much to show'], ['f·c + i·g', '2.236', 'new memory'], ['o·tanh(c)', '0.489', 'new output']],
        lead: (i) => ['input i', 'forget f', 'candidate g', 'output o', 'cell c', 'hidden h'][i], rowTone: (i) => (i === 4 ? 'keep' : i === 5 ? 'b' : ''), gapAfter: [3] }),
      col(codeBox(PY_GATES, 'python', 'lstm_gates.py'), output(OUT_GATES, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Memory test',
    title: 'A memory test: remember the first value for 50 steps',
    kind: 'Step',
    body: [
      'A task built to need long memory: each sequence starts with +1 or −1, followed by small random noise; the label is the sign of the very first value. A model must carry one bit through every later step. Four models (hidden size 32, Adam, 10 epochs, 2,000 training sequences) read the sequence and answer from their last hidden state.',
      'At 5 steps everyone gets 1.00. At 20, the plain RNN still does, but the default GRU and LSTM sit near chance (0.44, 0.54): in 10 epochs they never found the signal. At <strong>50 steps</strong> the RNN falls to chance too (0.49). Only the LSTM whose forget-gate bias starts at 3, so f starts near 0.95 and the memory is kept by default, gets <strong>1.00</strong> at every length.',
      'Two lessons. Gates make long memory possible, but training must be able to find them, and a forget gate that starts open is the standard trick (Keras adds 1 to it by default; PyTorch does not). And a result like this depends on the training budget, so compare models on the same budget and say what it was.',
    ],
    example: { title: 'Read the table', steps: [
      'Chance on two classes is 0.50.',
      'RNN: 1.00, 1.00, then 0.49 at 50 steps: the memory faded.',
      'GRU and LSTM with default start values: at chance from 20 steps on, within 10 epochs.',
      'LSTM, forget bias 3: <strong>1.00</strong> at all three lengths.',
    ] },
    note: { title: 'Watch out', text: 'Even this LSTM failed at 100 steps within 10 epochs in a trial run. Gated RNNs push the limit out; they do not remove it. That is part of why long documents moved to attention.' },
    plain: [
      { term: 'long-term dependency', means: 'An output that depends on an input many steps earlier.', everyday: 'A twist at the end of a novel that only makes sense if you remember chapter one.', ai: 'The hard case for RNNs, the easy case for attention.' },
      { term: 'forget-gate bias', means: 'The starting offset of the forget gate; large means “keep the memory”.', everyday: 'Defaulting to keeping notes unless told to throw them out.', ai: 'Set to 1 or more at the start to help LSTMs learn long memory.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Chance', value: '0.50' },
      { label: 'RNN at 50 steps', value: '0.49' },
      { label: 'LSTM, default, 50', value: '0.49' },
      { label: 'LSTM, forget bias 3', value: '1.00', hot: true },
    ],
    view: () => row(
      table({ title: 'test accuracy: remember step 0', cols: ['RNN', 'GRU', 'LSTM', 'LSTM, forget bias 3'],
        rows: MEMORY, lead: (i) => ['5 steps', '20 steps', '50 steps'][i], cellTone: (i, j) => acc(MEMORY[i][j]) }),
      col(codeBox(PY_MEMORY, 'python', 'memory_test.py'), output(OUT_MEMORY, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Padding',
    title: 'Batches of different lengths: padding and packing',
    kind: 'Step',
    body: [
      'Sentences have different lengths, but a batch must be one rectangular tensor. <code>pad_sequence</code> fills the short ones with zeros: [4, 5] becomes [4, 5, 0]. The catch: the RNN then reads the 0 as a real input, and the final state of the short sequence is wrong.',
      'Measured: the GRU’s final state for [4, 5] on its own is (−0.233, 0.626, −0.566, −0.206). Read from the padded batch it is (−0.205, 0.586, −0.42, −0.354), different, because the zero changed the memory. <code>pack_padded_sequence</code> with the true lengths tells the RNN where each sequence ends, and the packed result matches the sequence on its own exactly.',
      'So: pad to batch, pack to run, and if you need the per-step outputs, unpack with <code>pad_packed_sequence</code>. Losses for per-step tasks must also ignore the padding positions, which <code>CrossEntropyLoss(ignore_index=…)</code> does.',
    ],
    example: { title: 'The three numbers to compare', steps: [
      'Alone: −0.233 in the first position.',
      'Padded: −0.205, because the GRU read one extra 0.',
      'Packed: −0.233, the same as alone.',
      'Packing also saves compute: no work is spent on padding.',
    ] },
    note: { title: 'In AI', text: 'Transformers have the same problem and solve it with an attention mask: padded positions get a score of minus infinity, so no token attends to them. Tokenizers return this mask as attention_mask.' },
    plain: [
      { term: 'padding', means: 'Filler values added so sequences in a batch have equal length.', everyday: 'Blank lines added so every form has the same number of rows.', ai: 'Needed for batching; must be masked or packed so it is not read as data.' },
      { term: 'packing', means: 'Telling an RNN the real length of each sequence in a padded batch.', everyday: 'Marking where each form actually ends.', ai: 'pack_padded_sequence in PyTorch.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Padded batch', value: '[[1, 2, 3], [4, 5, 0]]' },
      { label: 'Padded state', value: 'wrong' },
      { label: 'Packed = alone', value: 'yes', hot: true },
      { label: 'Transformers', value: 'attention_mask' },
    ],
    view: () => row(
      table({ title: 'final GRU state of the short sequence [4, 5]', cols: ['1', '2', '3', '4'],
        rows: [[-0.233, 0.626, -0.566, -0.206], [-0.205, 0.586, -0.42, -0.354], [-0.233, 0.626, -0.566, -0.206]],
        lead: (i) => ['on its own', 'padded, not packed', 'packed'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_PACK, 'python', 'padding.py'), output(OUT_PACK, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Forecasting',
    title: 'Forecasting a time series, against a naive baseline',
    kind: 'Step',
    body: [
      'A noisy sine wave, 700 points. Each training example is a window of the last 20 values, and the target is the next value. The split is by time: the first 500 windows train, the last 180 test, so the model never sees the future during training (Feature Engineering lesson).',
      'Before trusting any model, compare it with the <strong>naive forecast</strong>: “the next value equals the last one”. Its test MAE is 0.139. The LSTM (hidden size 16, 200 full-batch Adam steps) gets <strong>0.095</strong>, a real improvement. The floor is the noise itself: even a model that knew the true sine would be off by 0.080 on average.',
      'So the LSTM closed (0.139 − 0.095) / (0.139 − 0.080) ≈ 75% of the gap between the naive guess and the best possible. Many published “deep” forecasts never show that comparison; on real business data, simple baselines and gradient-boosted trees often win.',
    ],
    example: { title: 'Three numbers that frame any forecast', steps: [
      'Naive baseline (last value): MAE 0.139.',
      'Model (LSTM): MAE <strong>0.095</strong>.',
      'Noise floor: 0.1 × √(2/π) ≈ 0.080.',
      'Report the model against the first, and know that it cannot beat the third.',
    ] },
    note: { title: 'Watch out', text: 'Never shuffle before splitting a time series, and never scale with statistics from the whole series. Both leak the future into training and make the test score look better than it will be.' },
    plain: [
      { term: 'naive forecast', means: 'Predicting that the next value equals the last one.', everyday: 'Saying tomorrow’s weather will be like today’s.', ai: 'The first baseline every forecasting model must beat.' },
      { term: 'sliding window', means: 'Turning a series into examples of “last W values → next value”.', everyday: 'Looking at the last 20 days to guess day 21.', ai: 'How a series becomes a supervised learning problem.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Window', value: '20 steps' },
      { label: 'Naive MAE', value: '0.139' },
      { label: 'LSTM MAE', value: '0.095', hot: true },
      { label: 'Noise floor', value: '0.080' },
    ],
    view: () => row(
      table({ title: 'test MAE, last 180 windows', cols: ['MAE', 'meaning'],
        rows: [['0.139', 'next = last value'], ['0.095', 'LSTM, 16 hidden'], ['0.080', 'noise floor, unbeatable']],
        lead: (i) => ['naive', 'LSTM', 'floor'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 2 ? 'b' : '') }),
      col(codeBox(PY_FORECAST, 'python', 'forecast.py'), output(OUT_FORECAST, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Char model',
    title: 'A character-level language model: next-token prediction',
    kind: 'Step',
    body: [
      'A <strong>language model</strong> predicts the next token from the ones before it. Here the tokens are characters: 14 distinct ones in a 192-character text. Each character id goes through an <strong>embedding</strong> (a learned vector of 16 numbers), then an LSTM, then a linear layer that scores all 14 possible next characters.',
      'Training uses the text shifted by one: input “the cat sa”, target “he cat sat”. At every position the loss is cross-entropy on the true next character, so one sequence gives 191 training examples at once. Feeding the true previous character during training, rather than the model’s own guess, is called <strong>teacher forcing</strong>. The loss falls from 2.644 (about log 14, random guessing) to 0.016.',
      'To generate, give it a start, “the d”, take the most likely next character (greedy decoding), feed it back in with the LSTM’s state, and repeat. It writes <strong>“the dog sat on the log. the cat sat”</strong>: it learned that after “the d” comes “og”, and what follows.',
    ],
    example: { title: 'Why the start loss is 2.644', steps: [
      'An untrained model spreads its guess over 14 characters.',
      'Cross-entropy of a uniform guess: −log(1/14) = log 14 = 2.639.',
      'The measured 2.644 is just that, plus noise.',
      'At 0.016 it puts about 98% probability on the right next character.',
    ] },
    note: { title: 'In AI', text: 'This is exactly how GPT-style LLMs are trained and used: tokens instead of characters (about 50,000 to 200,000 of them), a Transformer instead of an LSTM, and sampling with temperature instead of always taking the top choice. Before 2017, the best language models were LSTMs.' },
    plain: [
      { term: 'language model', means: 'A model that gives probabilities for the next token.', everyday: 'Your phone keyboard suggesting the next word.', ai: 'GPT, Claude and Llama are very large language models.' },
      { term: 'embedding', means: 'A learned vector that represents a token.', everyday: 'A short profile card for each word.', ai: 'nn.Embedding: a lookup table trained with the rest of the model.' },
      { term: 'teacher forcing', means: 'Training on the true previous tokens, not the model’s own guesses.', everyday: 'A driving instructor putting the car back on the road after each mistake.', ai: 'Lets one sequence train every position in parallel.' },
      { term: 'greedy decoding', means: 'Always picking the most likely next token.', everyday: 'Always taking the most popular dish on the menu.', ai: 'Simple but repetitive; real LLMs usually sample.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Vocabulary', value: '14 characters' },
      { label: 'Start loss', value: '2.644 ≈ log 14' },
      { label: 'Loss after 150', value: '0.016' },
      { label: 'From “the d”', value: '“…og sat on the log.”', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'training loss', cols: ['step', 'loss'], rows: [[0, 2.644], [50, 0.065], [150, 0.016]], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('Prompt “the d” → “the dog sat on the log. the cat sat”', 'keep'),
      ),
      col(codeBox(PY_CHARLM, 'python', 'char_lm.py'), output(OUT_CHARLM, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Stacked',
    title: 'Stacked and bidirectional layers',
    kind: 'Step',
    body: [
      '<strong>Stacked</strong> (num_layers=2): the second LSTM reads the first one’s outputs as its sequence. More layers give more capacity, as with depth in any network; 2 to 4 layers was typical for LSTM systems.',
      '<strong>Bidirectional</strong>: one LSTM reads left to right, a second reads right to left, and their outputs are joined, so out has 2 × 20 = 40 numbers per step. Each position then knows its future as well as its past, which helps tagging and classification. It cannot be used to generate text, because when writing the next word the future does not exist yet.',
      'The shapes follow: out (4, 7, 40); h_n (4, 4, 20) for 2 layers × 2 directions. The parameters: layer 1 has 2,560 per direction; layer 2 reads 40 inputs, so 4,960 per direction; total <strong>15,040</strong>.',
    ],
    example: { title: 'Count the 15,040', steps: [
      'Layer 1, one direction: 4 × (20 × 10 + 20 × 20 + 40) = 2,560; two directions: 5,120.',
      'Layer 2 input is 40 (both directions joined): 4 × (20 × 40 + 20 × 20 + 40) = 4,960; two directions: 9,920.',
      '5,120 + 9,920 = <strong>15,040</strong>.',
      'h_n: num_layers × directions = 4 states of size 20 per sequence.',
    ] },
    note: { title: 'In AI', text: 'BERT is the Transformer version of bidirectional: every token sees both sides, good for understanding, not for writing. GPT is one-directional (causal), which is what generation needs. The Transformers lesson returns to this split.' },
    plain: [
      { term: 'stacked RNN', means: 'Several recurrent layers, each reading the one below.', everyday: 'A first reader takes notes; a second reads the notes.', ai: 'num_layers in PyTorch.' },
      { term: 'bidirectional', means: 'Reading the sequence both forwards and backwards and joining the results.', everyday: 'Reading a sentence, then reading it again from the end.', ai: 'Good for tagging and classification; not for generation.' },
    ],
    lines: part(10),
    facts: [
      { label: 'out', value: '(4, 7, 40)' },
      { label: 'h_n', value: '(4, 4, 20)' },
      { label: 'Parameters', value: '15,040', hot: true },
      { label: 'For generation?', value: 'not bidirectional' },
    ],
    view: () => row(
      table({ title: 'LSTM(10, 20, num_layers=2, bidirectional=True)', cols: ['input', 'parameters'],
        rows: [[10, '2 × 2,560 = 5,120'], [40, '2 × 4,960 = 9,920'], ['', '15,040']],
        lead: (i) => ['layer 1', 'layer 2', 'total'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_STACK, 'python', 'stacked_bidir.py'), output(OUT_STACK, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'In AI',
    title: 'Why attention replaced recurrence, and where RNNs still live',
    kind: 'Why it matters',
    body: [
      'An RNN has two built-in limits. Information from step 0 reaches step 100 only through 100 updates (step 4: a gradient of 3.5 × 10⁻²⁸). And the steps must run one after another, so a 100-step sequence needs 100 sequential updates, which keeps GPUs, built for big parallel matrix multiplications, mostly idle during training.',
      '<strong>Self-attention</strong> lets every position look at every other position directly, in one parallel step. The same measurement through one attention layer gives 1.6 × 10⁻³ at 100 steps: it shrinks roughly like 1/T as attention spreads over more positions, not exponentially. That is why the 2017 Transformer replaced LSTMs for language within a few years, and why every LLM today is a Transformer.',
      'Recurrence has not disappeared. It is cheap at inference: an RNN keeps one fixed-size state, while a Transformer’s memory (its key-value cache) grows with every token. Newer models such as Mamba (state-space models) and RWKV bring back recurrent designs for very long inputs, and small GRUs and LSTMs still run on phones and sensors.',
    ],
    example: { title: 'Compare at 100 steps', steps: [
      'Plain RNN: 3.5e-28, and 100 updates in a row.',
      'LSTM with an open forget gate: 1.3e-03, still 100 updates in a row.',
      'One attention layer: 1.6e-03, and one parallel step.',
      'Same reach as the best LSTM, with no sequential chain.',
    ] },
    note: { title: 'In AI', text: 'Attention first appeared on top of RNNs, in machine translation (Bahdanau and others, 2014). The 2017 paper “Attention Is All You Need” removed the RNN entirely. The next lesson builds attention step by step.' },
    plain: [
      { term: 'self-attention', means: 'Each position computes a weighted mix of all positions, with weights from how well they match.', everyday: 'In a meeting, everyone can listen to anyone directly, not just the person next to them.', ai: 'The core of Transformers and every modern LLM.' },
      { term: 'state-space model', means: 'A sequence model with a fixed-size state updated step by step, designed to train in parallel.', everyday: 'A running summary that can also be computed in one sweep.', ai: 'Mamba and similar models for very long sequences.' },
    ],
    lines: part(11),
    facts: [
      { label: 'RNN, 100 steps', value: '3.5e-28' },
      { label: 'Attention, 100 steps', value: '1.6e-03', hot: true },
      { label: 'Sequential steps', value: '100 against 1' },
      { label: 'Transformer paper', value: '2017' },
    ],
    view: () => row(
      table({ title: 'how much step 0 moves the last output', cols: ['RNN', 'LSTM (open)', 'attention', 'steps in a row: RNN / attention'],
        rows: [['1.5e-02', '1.1e-01', '9.1e-02', '5 / 1'], ['4.9e-07', '4.2e-02', '1.4e-02', '20 / 1'], ['1.4e-14', '2.5e-03', '3.9e-03', '50 / 1'], ['3.5e-28', '1.3e-03', '1.6e-03', '100 / 1']],
        lead: (i) => `${[5, 20, 50, 100][i]} steps`, colTone: (j) => (j === 0 ? 'drop' : j === 2 ? 'keep' : '') }),
      col(codeBox(PY_ATTN, 'python', 'attention_reach.py'), output(OUT_ATTN, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about RNNs and LSTMs',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4 and 10 are the ones people most often get half right: why the gradient vanishes (a product of many factors), what each LSTM gate does, and what attention changed.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Interviewers like to ask “why not just use an LSTM?” and then “why not just use a Transformer?”. Answer both with the trade-off: reach and parallel training against a fixed-size memory at inference.' },
    view: () => row(col(...RNN_QA.slice(0, 5)), col(...RNN_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper or in a notebook before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); the file runs on its own.',
      'Exercises 1, 2 and 5 are whiteboard sums. Exercise 3 is the shape question that comes up in every coding interview with PyTorch; exercise 4 reuses the series of step 8.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'In the memory test of step 6, try GRU and LSTM with 30 epochs instead of 10, and the LSTM with forget bias 1 instead of 3. Which ones find the signal at 20 and 50 steps? Then add clip_grad_norm_ and see if anything changes.' },
    lines: part(12),
    view: () => row(
      col(...RNN_PRACTICE_CARDS),
      col(
        codeBox(RNN_PY_PRACTICE, 'python', 'practice.py'),
        output(RNN_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
