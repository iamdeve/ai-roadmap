// 07 · Attention Mechanisms: why attention was invented and how to use it
// well. The encoder-decoder bottleneck measured on a digit-reversal task,
// attention as a soft dictionary lookup, four scoring functions (dot, scaled,
// Luong general, Bahdanau additive), a seq2seq model with attention and its
// learned alignment, self- versus cross-attention, padding masks and the NaN
// trap, attention pooling against mean pooling, the T² cost measured, cheaper
// variants (sliding windows, linear attention), and how far attention weights
// can be read as explanations. The Transformers lesson (06) covers Q/K/V
// projections, multi-head reshapes, causal masks and positions in detail.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 on a
// 4-core CPU (run, not typed; timings and trained accuracies vary a little).
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_NECK = String.raw`# The bottleneck: an encoder squeezes the whole input into one vector
import torch, torch.nn as nn, torch.nn.functional as F, time
torch.manual_seed(0)
V, BOS, H = 12, 10, 64                              # digits 0-9, BOS = 10, PAD = 11
def batch(n, lo=4, hi=24):
    L = torch.randint(lo, hi + 1, (1,)).item()
    x = torch.randint(0, 10, (n, L))
    return x, x.flip(1)                             # task: write the digits in reverse
class Seq2Seq(nn.Module):
    def __init__(self, attention=False):
        super().__init__()
        self.emb = nn.Embedding(V, 32)
        self.enc = nn.GRU(32, H, batch_first=True)
        self.dec = nn.GRUCell(32, H)
        self.att = attention
        self.out = nn.Linear(H * (2 if attention else 1), V)
    def forward(self, x, y):                         # teacher forcing: feed the true previous digit
        enc, h = self.enc(self.emb(x)); h = h[0]
        prev = torch.full((x.size(0),), BOS)
        logits, weights = [], []
        for t in range(y.size(1)):
            e = self.emb(prev)
            h = self.dec(e, h)
            if self.att:                                 # Luong-style: score every encoder state
                a = torch.softmax(torch.einsum("bh,bth->bt", h, enc), -1)   # dot-product weights
                ctx = torch.einsum("bt,bth->bh", a, enc)                    # weighted sum of states
                logits.append(self.out(torch.cat([h, ctx], -1))); weights.append(a)
            else:
                logits.append(self.out(h))
            prev = y[:, t] if self.training else logits[-1].argmax(-1)
        return torch.stack(logits, 1), (torch.stack(weights, 1) if weights else None)
def train(model, steps=1500):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    t0 = time.time()
    for _ in range(steps):
        x, y = batch(64)
        loss = F.cross_entropy(model(x, y)[0].reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return time.time() - t0
@torch.no_grad()
def accuracy(model, L, n=500):
    model.eval(); x, y = batch(n, L, L); pred = model(x, y)[0].argmax(-1); model.train()
    return (pred == y).float().mean().item(), (pred == y).all(1).float().mean().item()
plain = Seq2Seq(attention=False)
print(f"no attention: trained {train(plain):.0f} s, {sum(p.numel() for p in plain.parameters()):,} params")
for L in (6, 12, 18, 24):
    tok, seq = accuracy(plain, L)
    print(f"  length {L}: digits right {tok:.1%}, whole sequence right {seq:.1%}")`;
const OUT_NECK = String.raw`no attention: trained 18 s, 38,796 params
  length 6: digits right 98.2%, whole sequence right 95.6%
  length 12: digits right 63.9%, whole sequence right 10.6%
  length 18: digits right 41.1%, whole sequence right 0.0%
  length 24: digits right 32.6%, whole sequence right 0.0%`;
const PY_LOOKUP = String.raw`# Attention as a soft dictionary lookup
import numpy as np
keys = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])          # what each item is about
values = np.array([[10.0], [20.0], [30.0]])                      # what each item holds
query = np.array([0.9, 0.1])                                     # what we are looking for
scores = keys @ query
print("scores:", scores.round(2))
print("hard lookup (argmax):", values[scores.argmax()].item())
for sharp in (1, 5, 50):
    w = np.exp(sharp * scores) / np.exp(sharp * scores).sum()
    print(f"soft lookup, scores x {sharp}: weights {w.round(3)}, answer {(w @ values).item():.2f}")`;
const OUT_LOOKUP = String.raw`scores: [0.9 0.1 0.7]
hard lookup (argmax): 10.0
soft lookup, scores x 1: weights [0.441 0.198 0.361], answer 19.20
soft lookup, scores x 5: weights [0.721 0.013 0.265], answer 15.44
soft lookup, scores x 50: weights [1. 0. 0.], answer 10.00`;
const PY_SCORE = String.raw`# Four ways to score a query against a key
torch.manual_seed(0)
d = 64
q, k = torch.randn(d), torch.randn(5, d)                         # one query, five keys
W = nn.Linear(d, d, bias=False)                                  # Luong "general"
Wq, Wk, v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, 1, bias=False)
with torch.no_grad():
    dot = k @ q
    scaled = k @ q / d ** 0.5
    general = k @ W(q)
    additive = v(torch.tanh(Wq(q) + Wk(k))).squeeze(-1)        # Bahdanau
for name, s, params in [("dot", dot, 0), ("scaled dot", scaled, 0), ("general (Luong)", general, d * d), ("additive (Bahdanau)", additive, 2 * d * d + d)]:
    print(f"{name:20s} scores {s.numpy().round(2)} | softmax max {torch.softmax(s, 0).max():.2f} | params {params:,}")`;
const OUT_SCORE = String.raw`dot                  scores [-11.43   2.21   0.35 -14.7   -4.51] | softmax max 0.86 | params 0
scaled dot           scores [-1.43  0.28  0.04 -1.84 -0.56] | softmax max 0.40 | params 0
general (Luong)      scores [ 2.46  0.58  9.93 -2.43  8.02] | softmax max 0.87 | params 4,096
additive (Bahdanau)  scores [-0.8  -0.25 -0.26 -0.08 -0.66] | softmax max 0.27 | params 8,256`;
const PY_ATT = String.raw`# Add attention: the decoder looks back at every encoder state
torch.manual_seed(0)
attn = Seq2Seq(attention=True)
print(f"with attention: trained {train(attn):.0f} s, {sum(p.numel() for p in attn.parameters()):,} params")
for L in (6, 12, 18, 24):
    tok, seq = accuracy(attn, L)
    print(f"  length {L}: digits right {tok:.1%}, whole sequence right {seq:.1%}")
attn.eval()
with torch.no_grad():
    x, y = batch(200, 12, 12)
    _, w = attn(x, y)                               # weights: (200 sentences, 12 output steps, 12 inputs)
attn.train()
peak, mirror = w.argmax(-1), torch.arange(11, -1, -1)
print("one example, input:", x[0].tolist())
print("  output:", y[0].tolist(), "| peak input position per step:", peak[0].tolist())
print(f"peak on the mirror position {(peak == mirror).float().mean():.0%}, on it or the next one {((peak == mirror) | (peak == mirror + 1)).float().mean():.0%}")
print(f"average top weight {w.max(-1).values.mean():.2f}")`;
const OUT_ATT = String.raw`with attention: trained 28 s, 39,564 params
  length 6: digits right 99.4%, whole sequence right 97.8%
  length 12: digits right 95.1%, whole sequence right 86.6%
  length 18: digits right 93.9%, whole sequence right 82.2%
  length 24: digits right 85.8%, whole sequence right 65.4%
one example, input: [7, 4, 6, 6, 0, 9, 7, 9, 4, 5, 9, 1]
  output: [1, 9, 5, 4, 9, 7, 9, 0, 6, 6, 4, 7] | peak input position per step: [11, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
peak on the mirror position 10%, on it or the next one 94%
average top weight 0.90`;
const PY_SELFX = String.raw`# Self-attention and cross-attention: same maths, different inputs
torch.manual_seed(0)
mha = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
src = torch.randn(2, 7, 32)                                      # 2 sentences, 7 source tokens
tgt = torch.randn(2, 5, 32)                                      # 5 target tokens
out, w = mha(src, src, src)                                      # self: queries, keys, values all from src
print("self-attention:  out", tuple(out.shape), "weights", tuple(w.shape), "| each row sums to", round(w[0, 0].sum().item(), 3))
out, w = mha(tgt, src, src)                                      # cross: queries from target, keys/values from source
print("cross-attention: out", tuple(out.shape), "weights", tuple(w.shape))
print("parameters:", f"{sum(p.numel() for p in mha.parameters()):,}", "= 4 x 32 x 32 weights + 4 x 32 biases")`;
const OUT_SELFX = String.raw`self-attention:  out (2, 7, 32) weights (2, 7, 7) | each row sums to 1.0
cross-attention: out (2, 5, 32) weights (2, 5, 7)
parameters: 4,224 = 4 x 32 x 32 weights + 4 x 32 biases`;
const PY_MASK = String.raw`# Padding masks: without one, the model reads the padding
torch.manual_seed(0)
x = torch.randn(1, 6, 32)
x_padded = torch.cat([x[:, :4], torch.zeros(1, 2, 32)], 1)      # real length 4, then 2 pad positions
mask = torch.tensor([[False, False, False, False, True, True]])  # True = ignore
short, _ = mha(x[:, :4], x[:, :4], x[:, :4])
no_mask, w_no = mha(x_padded, x_padded, x_padded)
masked, w_m = mha(x_padded, x_padded, x_padded, key_padding_mask=mask)
print("weight on pads, no mask:", round(w_no[0, :4, 4:].sum(-1).mean().item(), 3), "| with mask:", w_m[0, :4, 4:].sum().item())
print("real-token outputs match the unpadded run? no mask:", torch.allclose(no_mask[:, :4], short, atol=1e-5), "| with mask:", torch.allclose(masked[:, :4], short, atol=1e-5))
s = torch.tensor([1.0, 2.0, 3.0])
print("softmax with -inf:", torch.softmax(s.masked_fill(torch.tensor([False, False, True]), float("-inf")), 0).numpy().round(3))
print("every position masked:", torch.softmax(torch.full((3,), float("-inf")), 0).numpy())`;
const OUT_MASK = String.raw`weight on pads, no mask: 0.316 | with mask: 0.0
real-token outputs match the unpadded run? no mask: False | with mask: True
softmax with -inf: [0.269 0.731 0.   ]
every position masked: [nan nan nan]`;
const PY_POOL = String.raw`# Attention pooling: one learned query picks what matters for a label
def needle(n, L):                                  # label 1 if a 7 is hidden somewhere, else 0
    x = torch.randint(0, 7, (n, L))
    y = torch.randint(0, 2, (n,))
    pos = torch.randint(0, L, (n,))
    x[y == 1, pos[y == 1]] = 7                     # positives hide one 7 somewhere
    return x, y
class Pool(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.emb, self.att = nn.Embedding(8, 16), attention
        self.query = nn.Parameter(torch.randn(16))
        self.head = nn.Linear(16, 2)
    def forward(self, x):
        e = self.emb(x)
        if self.att:
            w = torch.softmax(e @ self.query, -1)   # one learned query scores every token
            return self.head((w.unsqueeze(-1) * e).sum(1)), w
        return self.head(e.mean(1)), None
for att in (False, True):
    torch.manual_seed(0)
    m = Pool(att); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(600):
        x, y = needle(128, torch.randint(5, 201, (1,)).item())
        loss = F.cross_entropy(m(x)[0], y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        accs = []
        for L in (10, 50, 200):
            x, y = needle(2000, L); accs.append(f"length {L}: {(m(x)[0].argmax(-1) == y).float().mean():.1%}")
    print("attention pooling" if att else "mean pooling     ", " | ".join(accs))
x, y = needle(50, 30)
j = (y == 1).nonzero()[0].item()                   # a positive example: one 7 among 30 digits
w = m(x)[1][j]
print("weight on the single 7:", round(w[x[j] == 7].sum().item(), 3), "| largest weight on any other digit:", round(w[x[j] != 7].max().item(), 4))`;
const OUT_POOL = String.raw`mean pooling      length 10: 100.0% | length 50: 100.0% | length 200: 81.6%
attention pooling length 10: 100.0% | length 50: 100.0% | length 200: 100.0%
weight on the single 7: 0.999 | largest weight on any other digit: 0.0003`;
const PY_COST = String.raw`# The price: the score matrix grows with the square of the length
torch.set_num_threads(4)
for T in (512, 1024, 2048, 4096):
    q = k = v = torch.randn(1, 8, T, 64)                       # 8 heads of size 64
    F.scaled_dot_product_attention(q, k, v)                    # warm up
    t0 = time.perf_counter()
    for _ in range(3): F.scaled_dot_product_attention(q, k, v)
    ms = (time.perf_counter() - t0) / 3 * 1000
    print(f"T = {T:5,}: {ms:7.1f} ms | score matrix {8 * T * T * 4 / 2**20:6.0f} MiB per layer (float32) | {4 * 8 * T * T * 64 / 1e9:5.1f} GFLOPs")`;
const OUT_COST = String.raw`T =   512:     4.1 ms | score matrix      8 MiB per layer (float32) |   0.5 GFLOPs
T = 1,024:     9.4 ms | score matrix     32 MiB per layer (float32) |   2.1 GFLOPs
T = 2,048:    39.1 ms | score matrix    128 MiB per layer (float32) |   8.6 GFLOPs
T = 4,096:   150.4 ms | score matrix    512 MiB per layer (float32) |  34.4 GFLOPs`;
const PY_CHEAP = String.raw`# Cheaper attention: a sliding window, and linear attention
T, d = 4096, 64
q, k, v = (torch.randn(1, 1, T, d) for _ in range(3))
i = torch.arange(T)
local = (i[None, :] - i[:, None]).abs() <= 128                  # each token sees 128 either side
print(f"sliding window 128: keeps {local.float().mean():.1%} of the score matrix")
def linear_attention(q, k, v):                                 # feature map phi(x) = elu(x) + 1
    q, k = F.elu(q) + 1, F.elu(k) + 1
    kv = k.transpose(-2, -1) @ v                               # (d x d), computed once: no T x T matrix
    return (q @ kv) / (q @ k.sum(-2, keepdim=True).transpose(-2, -1))
for f, name in [(F.scaled_dot_product_attention, "softmax attention"), (linear_attention, "linear attention ")]:
    f(q, k, v); t0 = time.perf_counter()
    for _ in range(5): out = f(q, k, v)
    print(f"{name}: {(time.perf_counter() - t0) / 5 * 1000:6.1f} ms at T = 4,096")
exact, approx = F.scaled_dot_product_attention(q, k, v), linear_attention(q, k, v)
print(f"same output? cosine {F.cosine_similarity(exact.flatten(), approx.flatten(), 0):.2f}: linear attention is a different model, not an approximation")`;
const OUT_CHEAP = String.raw`sliding window 128: keeps 6.2% of the score matrix
softmax attention:   19.5 ms at T = 4,096
linear attention :    1.6 ms at T = 4,096
same output? cosine 0.61: linear attention is a different model, not an approximation`;
const PY_READ = String.raw`# Reading attention weights: a big weight is not a big effect
torch.manual_seed(0)
w = torch.tensor([0.70, 0.20, 0.10])                           # attention weights on 3 tokens
vals = torch.stack([torch.randn(16) * 0.05, torch.randn(16), torch.randn(16)])   # token 0 carries almost nothing
contrib = w[:, None] * vals
print("weights:", [round(x, 2) for x in w.tolist()])
print("size of each contribution |w x v|:", contrib.norm(dim=1).numpy().round(2))
print("share of the output from token 0:", f"{contrib.norm(dim=1)[0] / contrib.norm(dim=1).sum():.0%}")
H = lambda p: -(p * p.clamp_min(1e-12).log()).sum().item()
print("entropy, sharp vs flat over 3 tokens:", round(H(torch.tensor([0.98, 0.01, 0.01])), 2), round(H(torch.ones(3) / 3), 2))`;
const OUT_READ = String.raw`weights: [0.7, 0.2, 0.1]
size of each contribution |w x v|: [0.13 0.87 0.35]
share of the output from token 0: 9%
entropy, sharp vs flat over 3 tokens: 0.11 1.1`;
const ATT_PY_PRACTICE = String.raw`import numpy as np
# P1. Softmax attention by hand: scores [2, 1, 0], values [10, 20, 30]
s = np.array([2.0, 1.0, 0.0]); w = np.exp(s) / np.exp(s).sum()
print("P1", w.round(3), round(float(w @ np.array([10, 20, 30])), 2))
# P2. Scaled dot product: q = [1, 1, 1, 1], k = [2, 0, 2, 0]
q, k = np.ones(4), np.array([2.0, 0, 2, 0])
print("P2", q @ k, q @ k / np.sqrt(4))
# P3. Shapes: batch 8, 20 target tokens attend over 50 source tokens, 4 heads
print("P3 weights", (8, 4, 20, 50), "| output", (8, 20, "d_model"))
# P4. Masked softmax: scores [3, 1, 2, 5], last position is padding
s = np.array([3.0, 1.0, 2.0, -np.inf]); w = np.exp(s - s[:3].max()) / np.exp(s - s[:3].max()).sum()
print("P4", w.round(3))
# P5. Score matrix memory: 32 heads, 8,192 tokens, bf16, one layer; and with a 1,024 window
full = 32 * 8192 * 8192 * 2
print("P5", f"{full / 2**30:.0f} GiB", f"window: {32 * 8192 * 2049 * 2 / 2**30:.2f} GiB")`;
const ATT_OUT_PRACTICE = String.raw`P1 [0.665 0.245 0.09 ] 14.25
P2 4.0 2.0
P3 weights (8, 4, 20, 50) | output (8, 20, 'd_model')
P4 [0.665 0.09  0.245 0.   ]
P5 4 GiB window: 1.00 GiB`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the seq2seq bottleneck', PY_NECK],
  ['attention as a soft lookup', PY_LOOKUP],
  ['scoring functions', PY_SCORE],
  ['seq2seq with attention', PY_ATT],
  ['self- and cross-attention', PY_SELFX],
  ['padding masks', PY_MASK],
  ['attention pooling', PY_POOL],
  ['the T squared cost', PY_COST],
  ['windows and linear attention', PY_CHEAP],
  ['reading attention weights', PY_READ],
  ['practice: solutions', ATT_PY_PRACTICE],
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

const ATT_QA = [
  card('1. What problem did attention first solve?', 'The encoder-decoder bottleneck: an RNN encoder had to squeeze the whole input into one vector. Reversing 24 digits, the plain model got 0% of sequences right; with attention, same size (38,796 vs 39,564 params), 65.4% (steps 1 and 4). Bahdanau et al. added it to translation in 2014.'),
  card('2. Explain attention in one minute.', 'A soft dictionary lookup. A query is compared with every key to get scores; softmax turns the scores into weights that sum to 1; the output is the weighted sum of the values. Sharp scores act like a normal lookup, flat ones average everything (step 2).'),
  card('3. Additive vs multiplicative attention?', 'Additive (Bahdanau): v · tanh(W_q q + W_k k), a small network per pair, 8,256 params here. Multiplicative (Luong): q · k or q · W k. Dot product is cheapest and runs as one matrix product, so Transformers use scaled dot product (step 3).'),
  card('4. Why divide by √d?', 'With d random features the dot product grows like √d, so scores get large, softmax becomes almost one-hot and gradients vanish. With d = 64, dot scores ranged −14.7 to 2.2 (top weight 0.86); scaled, −1.8 to 0.3 (top weight 0.40), step 3.'),
  card('5. Self-attention vs cross-attention?', 'Same maths, different inputs. Self: queries, keys and values all come from one sequence (weights T × T). Cross: queries from the decoder, keys and values from the encoder (weights T_dec × T_enc, 5 × 7 here), which is how a translator or a speech model looks at its input (step 5).'),
  card('6. What masks are used, and what goes wrong without them?', 'A padding mask stops real tokens attending to pads (unmasked, 32% of the weight went to pads and outputs changed); a causal mask stops a decoder seeing future tokens. Masked scores are set to −inf before softmax; if every position in a row is masked, softmax gives NaN (step 6).'),
  card('7. What does attention cost, and how is it reduced?', 'Time and score memory grow with T²: 4 times per doubling (8 MiB to 512 MiB per layer from 512 to 4,096 tokens, step 8). Fixes: FlashAttention (same result, never stores the matrix), sliding windows (6.2% of the matrix at window 128), linear attention (a different, cheaper model), and GQA/MQA for the KV cache.'),
  card('8. Can attention weights explain a prediction?', 'Only partly. The output is weight × value, so a token with weight 0.7 but a tiny value vector gave 9% of the output (step 10). Use weight × value norms, gradients or ablation, and check across heads and layers, before calling weights an explanation.'),
  card('9. Why use attention pooling instead of mean pooling?', 'A learned query lets the model focus on the few tokens that matter. Finding a single 7 in 200 digits, mean pooling scored 81.6% and attention pooling 100%, with weight 0.999 on the 7 (step 7).'),
  card('10. Why several heads?', 'Each head has its own Q, K and V projections, so different heads can attend to different things (position, syntax, a matching word) at the same cost as one big head. A multi-head layer has about 4 d² parameters: Q, K, V and output projections (4,224 for d = 32, step 5).'),
];

const ATT_PRACTICE_CARDS = [
  card('P1. Softmax by hand', 'Scores [2, 1, 0], values [10, 20, 30]. What are the weights and the output?'),
  card('P2. Scaling', 'q = [1, 1, 1, 1], k = [2, 0, 2, 0]. Dot product, and scaled dot product?'),
  card('P3. Shapes', 'Batch 8, 20 target tokens cross-attend to 50 source tokens with 4 heads. Shape of the weights and of the output?'),
  card('P4. Masking', 'Scores [3, 1, 2, 5], the last position is padding. Weights after masking?'),
  card('P5. Memory', 'One layer, 32 heads, 8,192 tokens, bf16: how big is the full score matrix? With a window of 1,024 tokens either side?'),
  card('Check yourself', 'P1: 0.665, 0.245, 0.090 → 14.25. P2: 4 and 2. P3: (8, 4, 20, 50) and (8, 20, d_model). P4: 0.665, 0.090, 0.245, 0. P5: 4 GiB, and about 1 GiB with the window.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '07-attention-mechanisms',
  code,
  factsTitle: 'Attention mechanisms',
  factsFoot: 'Attention lets every output look back at every input and take a weighted mix: scores, softmax, weighted sum.',
  steps: [
  {
    label: 'Bottleneck',
    title: 'The bottleneck: the whole input squeezed into one vector',
    kind: 'Concept',
    body: [
      'Before attention, translation used an <strong>encoder-decoder</strong> (seq2seq) of two RNNs. The encoder reads the input and hands over only its <strong>final hidden state</strong>, one vector of 64 numbers here; the decoder writes the output from that vector alone. Everything about the input must fit through that one vector.',
      'The test task: write a string of digits in reverse. After 1,500 training steps on lengths 4 to 24 (18 seconds, 38,796 parameters), the plain model reverses <strong>6 digits</strong> almost perfectly (95.6% of sequences fully right), but only 10.6% at 12 digits and <strong>0%</strong> at 18 and 24. Its per-digit accuracy falls to 32.6%, not far above guessing (10%).',
      'Longer inputs simply do not fit. Translation quality of early seq2seq models fell the same way with sentence length, which is what Bahdanau, Cho and Bengio set out to fix in 2014.',
    ],
    example: { title: 'Plain seq2seq, reversing digits', steps: [
      'Length 6: 95.6% of sequences right.',
      'Length 12: 10.6%.',
      'Length 18: 0%.',
      'Length 24: 0%, and only 32.6% of single digits right.',
    ] },
    note: { title: 'In AI', text: 'The same bottleneck exists anywhere one vector must summarise a long input: a classifier that only reads the last RNN state, or a mean-pooled sentence vector (step 7).' },
    plain: [
      { term: 'seq2seq', means: 'A model that reads a sequence and writes another.', everyday: 'An interpreter listening, then speaking.', ai: 'Translation, summaries, speech to text.' },
      { term: 'encoder / decoder', means: 'The reading half and the writing half.', everyday: 'Listening and speaking.', ai: 'Still the names in Transformers.' },
      { term: 'bottleneck', means: 'A narrow point everything must pass through.', everyday: 'The neck of a bottle.', ai: 'One fixed-size vector for any input length.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Hidden size', value: '64' },
      { label: 'Length 6, all right', value: '95.6%' },
      { label: 'Length 18, all right', value: '0%', hot: true },
      { label: 'Length 24, digits right', value: '32.6%' },
    ],
    view: () => row(
      table({ title: 'reversing digits, no attention', cols: ['digits right', 'whole sequence right'],
        rows: [['98.2%', '95.6%'], ['63.9%', '10.6%'], ['41.1%', '0.0%'], ['32.6%', '0.0%']], lead: (i) => `length ${[6, 12, 18, 24][i]}`, rowTone: (i) => (i === 0 ? 'keep' : i > 1 ? 'drop' : '') }),
      col(codeBox(PY_NECK, 'python', 'seq2seq.py'), output(OUT_NECK, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i > 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Lookup',
    title: 'Attention as a soft dictionary lookup',
    kind: 'Step',
    body: [
      'A Python dict lookup is exact: the key matches or it does not. Attention is a <strong>soft</strong> version. Each item has a <strong>key</strong> (what it is about) and a <strong>value</strong> (what it holds); a <strong>query</strong> says what we want.',
      'Score each key against the query (here a dot product: 0.9, 0.1, 0.7), turn the scores into weights with <strong>softmax</strong> so they are positive and add to 1, and return the weighted sum of the values. With the raw scores the weights are 0.44, 0.20, 0.36 and the answer is <strong>19.2</strong>, a blend. Multiply the scores by 50 and the weights become 1, 0, 0 and the answer is 10, the same as a hard lookup.',
      'Because every step is smooth, the model can learn its queries and keys by gradient descent. A hard argmax has no useful gradient; softmax does. That is the whole trick, and every attention variant is this recipe with different ways to score.',
    ],
    example: { title: 'Attention in three lines', steps: [
      'scores = keys · query',
      'weights = softmax(scores)',
      'output = weights · values',
      'Sharper scores → closer to a hard lookup.',
    ] },
    note: { title: 'In AI', text: 'In a Transformer every token makes its own query, key and value from its vector (the Transformers lesson, step 4), so every token does one of these lookups over all the others, in parallel.' },
    plain: [
      { term: 'query, key, value', means: 'What I want, what each item is about, what each item holds.', everyday: 'A search box, the book titles, the books.', ai: 'Q, K, V in every attention layer.' },
      { term: 'softmax', means: 'Turns scores into positive weights that add to 1.', everyday: 'Sharing 100% of your attention by interest.', ai: 'The step that makes lookup soft.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Scores', value: '0.9, 0.1, 0.7' },
      { label: 'Soft answer', value: '19.2' },
      { label: 'Scores × 50', value: '10 (hard lookup)', hot: true },
      { label: 'Weights add to', value: '1' },
    ],
    view: () => row(
      table({ title: 'sharpening the scores', cols: ['weights', 'answer'],
        rows: [['0.44 · 0.20 · 0.36', '19.20'], ['0.72 · 0.01 · 0.27', '15.44'], ['1 · 0 · 0', '10.00']], lead: (i) => `scores × ${[1, 5, 50][i]}`, rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LOOKUP, 'python', 'soft_lookup.py'), output(OUT_LOOKUP, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Scoring',
    title: 'Four ways to score a query against a key',
    kind: 'Step',
    body: [
      '<strong>Dot product</strong>: q · k. No parameters, one matrix product for all pairs. <strong>Scaled dot product</strong>: q · k ÷ √d, used by Transformers. <strong>General</strong> (Luong, 2015): q · W k, with a learned d × d matrix. <strong>Additive</strong> (Bahdanau, 2014): v · tanh(W_q q + W_k k), a tiny network for each pair.',
      'With d = 64 and random vectors, raw dot scores range from −14.7 to 2.2 and softmax puts 0.86 on one key. Divided by √64 = 8 they range −1.8 to 0.3 and the top weight is 0.40. The reason: the dot of two random d-dimensional vectors grows like √d, so without scaling, big models get near one-hot softmax and <strong>tiny gradients</strong>.',
      'Additive attention was first and can be more accurate for small d, but costs a little network per pair (8,256 parameters here). Dot-product attention won because it runs as plain matrix products on GPUs.',
    ],
    example: { title: 'Which to use', steps: [
      'Transformers: scaled dot product, always.',
      'Older RNN seq2seq: additive or general.',
      'When q and k have different sizes: general or additive.',
      'Interview point: explain the √d with “scores grow with dimension”.',
    ] },
    note: { title: 'Watch out', text: 'The raw outputs here come from random vectors, so only their spread matters. In a trained model the scale also depends on the learned projections, which is why the √d rule, not a learned temperature, is the safe default.' },
    plain: [
      { term: 'additive attention', means: 'Scores from a small network applied to query and key together.', everyday: 'A judge scoring each pair by a checklist.', ai: 'Bahdanau attention.' },
      { term: 'multiplicative attention', means: 'Scores from a dot product, maybe through a matrix.', everyday: 'Measuring how much two arrows agree.', ai: 'Luong and Transformer attention.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Dot, top weight', value: '0.86' },
      { label: 'Scaled, top weight', value: '0.40', hot: true },
      { label: 'Luong general params', value: '4,096' },
      { label: 'Bahdanau params', value: '8,256' },
    ],
    view: () => row(
      table({ title: 'five keys, d = 64', cols: ['score range', 'top weight', 'params'],
        rows: [['−14.7 to 2.2', '0.86', '0'], ['−1.8 to 0.3', '0.40', '0'], ['−2.4 to 9.9', '0.87', '4,096'], ['−0.8 to −0.1', '0.27', '8,256']],
        lead: (i) => ['dot', 'scaled dot', 'general (Luong)', 'additive (Bahdanau)'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SCORE, 'python', 'scoring.py'), output(OUT_SCORE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Seq2seq + attention',
    title: 'Add attention: the decoder looks back at every input',
    kind: 'Step',
    body: [
      'Same task, same training, one change: at each output step the decoder’s state is the <strong>query</strong>, and the encoder’s state at every input position is both <strong>key and value</strong>. The context vector (the weighted sum) joins the decoder state to predict the next digit. The model grows from 38,796 to only <strong>39,564</strong> parameters.',
      'The results change completely: whole sequences right at length 12 go from 10.6% to <strong>86.6%</strong>, at 18 from 0% to 82.2%, at 24 from 0% to <strong>65.4%</strong>. The decoder no longer has to remember the input; it looks it up.',
      'The weights show how. For a 12-digit input the peak moved backwards one position per step: 11, 11, 10, 9, … 1. Over 200 inputs, 94% of peaks sat on the mirror position or the one after it, with an average top weight of 0.90. The off-by-one is most likely the model locating the digit it just wrote, whose encoder state also remembers the digit before it. Nobody told it to align; it learned an alignment because that lowers the loss.',
    ],
    example: { title: 'One decoder step', steps: [
      'Update the decoder state with the previous digit.',
      'Score it against all 12 encoder states (dot product), softmax.',
      'Context = weighted sum of encoder states.',
      'Predict the digit from [decoder state, context].',
    ] },
    note: { title: 'In AI', text: 'Alignments like this were the first famous attention pictures: in translation the weights roughly line up words with their translations, with crossings where word order differs. In 2017, “Attention Is All You Need” dropped the RNNs and kept only attention.' },
    plain: [
      { term: 'context vector', means: 'The weighted sum of encoder states for one output step.', everyday: 'The notes you glance at while speaking.', ai: 'Rebuilt for every output token.' },
      { term: 'alignment', means: 'Which input positions each output step attends to.', everyday: 'Matching lines of a translation to the original.', ai: 'Learned, not labelled.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Params added', value: '768' },
      { label: 'Length 18, all right', value: '0% → 82.2%', hot: true },
      { label: 'Length 24, all right', value: '0% → 65.4%' },
      { label: 'Peaks near mirror', value: '94%' },
    ],
    view: () => row(
      table({ title: 'whole sequence right', cols: ['no attention', 'attention'],
        rows: [['95.6%', '97.8%'], ['10.6%', '86.6%'], ['0.0%', '82.2%'], ['0.0%', '65.4%']], lead: (i) => `length ${[6, 12, 18, 24][i]}`, colTone: (j) => (j === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_ATT, 'python', 'seq2seq_attention.py'), output(OUT_ATT, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 6 || i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Self vs cross',
    title: 'Self-attention and cross-attention: same maths, different inputs',
    kind: 'Step',
    body: [
      'In <strong>self-attention</strong> the queries, keys and values all come from the <strong>same</strong> sequence: each of the 7 tokens looks at all 7, so the weights are 7 × 7 per sentence and every row adds to 1. This is how a Transformer layer lets every word gather context (the “bank” example in the Word Embeddings lesson).',
      'In <strong>cross-attention</strong> the queries come from one sequence and the keys and values from another: 5 target tokens look at 7 source tokens, weights 5 × 7. The seq2seq model in step 4 used cross-attention. Transformer translators and speech models (Whisper) have both: self-attention inside the encoder and the decoder, cross-attention from decoder to encoder.',
      'PyTorch’s nn.MultiheadAttention does either; you choose by what you pass as query, key and value. With width 32 it has 4,224 parameters: four 32 × 32 projections (Q, K, V, output) plus biases.',
    ],
    example: { title: 'Where each kind appears', steps: [
      'BERT (encoder only): self-attention, sees both sides.',
      'GPT (decoder only): masked self-attention, sees only the past.',
      'T5, Whisper, translators: self in both halves, plus cross.',
      'Image captioning: text queries attend to image patches (cross).',
    ] },
    note: { title: 'In AI', text: 'Cross-attention is a general way to condition one thing on another: Stable Diffusion conditions the image on the prompt this way, and multimodal models let text tokens look at image or audio features.' },
    plain: [
      { term: 'self-attention', means: 'A sequence attending to itself.', everyday: 'Reading a sentence and linking its words to each other.', ai: 'Every Transformer layer.' },
      { term: 'cross-attention', means: 'One sequence attending to another.', everyday: 'Checking the original while writing a translation.', ai: 'Decoder to encoder, text to image.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Self weights', value: '7 × 7' },
      { label: 'Cross weights', value: '5 × 7', hot: true },
      { label: 'Row sum', value: '1.0' },
      { label: 'Params at d = 32', value: '4,224' },
    ],
    view: () => row(
      table({ title: 'nn.MultiheadAttention, batch of 2', cols: ['query from', 'keys/values from', 'weights'],
        rows: [['source (7)', 'source (7)', '(2, 7, 7)'], ['target (5)', 'source (7)', '(2, 5, 7)']], lead: (i) => ['self', 'cross'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SELFX, 'python', 'self_vs_cross.py'), output(OUT_SELFX, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Masks',
    title: 'Padding masks: without one, the model reads the padding',
    kind: 'Step',
    body: [
      'Batches pad short sequences to one length (the Tokenization lesson, step 7). Attention does not know which positions are padding, so without a mask the 4 real tokens put on average <strong>32%</strong> of their weight on 2 pad positions, and their outputs differ from the same sentence run without padding. The model’s answer then depends on how long the other sentences in the batch were.',
      'With key_padding_mask (True = ignore) the weight on pads is exactly 0 and the outputs <strong>match</strong> the unpadded run. Masking works by setting masked scores to −inf before softmax, so their weights become e^−inf = 0.',
      'The trap: if <strong>every</strong> position in a row is masked, softmax computes 0 ÷ 0 and returns <strong>NaN</strong>, which then spreads through the whole network. It happens with empty inputs or a wrong mask; guard against it by never sending a fully masked row, or by filling with a large negative number instead of −inf.',
    ],
    example: { title: 'Two masks, often combined', steps: [
      'Padding mask: hide pad keys from every query.',
      'Causal mask: hide future keys (decoders, the Transformers lesson).',
      'Combine: a position is hidden if either mask hides it.',
      'Check: weights on hidden positions must be exactly 0.',
    ] },
    note: { title: 'Watch out', text: 'Mask conventions differ: PyTorch’s key_padding_mask uses True for “ignore”, while Hugging Face’s attention_mask uses 1 for “keep”. Mixing them up silently masks the real tokens and keeps the pads.' },
    plain: [
      { term: 'padding mask', means: 'Marks pad positions so attention ignores them.', everyday: 'Taping over empty boxes on a form.', ai: 'attention_mask / key_padding_mask.' },
      { term: '−inf masking', means: 'Setting a score to minus infinity so its weight is 0.', everyday: 'Giving a candidate zero votes for sure.', ai: 'How every attention mask works.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Weight on pads, no mask', value: '32%', hot: true },
      { label: 'With mask', value: '0' },
      { label: 'Outputs match', value: 'only with mask' },
      { label: 'All masked', value: 'NaN' },
    ],
    view: () => row(
      table({ title: '4 real tokens + 2 pads', cols: ['weight on pads', 'same as unpadded?'],
        rows: [['0.316', 'no'], ['0.0', 'yes']], lead: (i) => ['no mask', 'key_padding_mask'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_MASK, 'python', 'padding_mask.py'), output(OUT_MASK, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Pooling',
    title: 'Attention pooling: one learned query picks what matters',
    kind: 'Step',
    body: [
      'Classifiers need one vector per sequence. <strong>Mean pooling</strong> averages all token vectors, so a single important token is diluted: 1 part in 200. <strong>Attention pooling</strong> learns one query vector, scores every token against it, and takes the weighted sum, so it can focus on the tokens that decide the label.',
      'Task: label 1 if a digit 7 is hidden anywhere in a string of digits 0 to 6. Both models trained on lengths 5 to 200. At 10 and 50 digits both are perfect; at <strong>200</strong> digits mean pooling drops to <strong>81.6%</strong> while attention pooling stays at <strong>100%</strong>.',
      'The learned weights show why: in a 30-digit positive example, the single 7 gets weight <strong>0.999</strong> and no other digit more than 0.0003. The model found the needle and ignored the hay.',
    ],
    example: { title: 'Where pooling choices appear', steps: [
      'BERT classification: the [CLS] token’s vector, which attends to all.',
      'Sentence embeddings: mean pooling is common and works well when meaning is spread out.',
      'Long documents, rare signals: attention pooling.',
      'Vision Transformers: a [CLS] token or attention pooling over patches.',
    ] },
    note: { title: 'In AI', text: 'Mean pooling is not wrong: for sentence similarity the meaning is spread over many words and averaging is a strong default. Choose by the task: is the signal everywhere, or in a few places?' },
    plain: [
      { term: 'pooling', means: 'Turning many vectors into one.', everyday: 'Summarising a meeting in one line.', ai: 'Needed before a classification head.' },
      { term: 'attention pooling', means: 'A learned weighted average with a single query.', everyday: 'A reader who skims for the one key sentence.', ai: 'Focuses on decisive tokens.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Mean pooling, length 200', value: '81.6%' },
      { label: 'Attention pooling, 200', value: '100%', hot: true },
      { label: 'Weight on the 7', value: '0.999' },
      { label: 'Any other digit', value: '≤ 0.0003' },
    ],
    view: () => row(
      table({ title: 'find one 7 among the digits', cols: ['length 10', 'length 50', 'length 200'],
        rows: [['100%', '100%', '81.6%'], ['100%', '100%', '100%']], lead: (i) => ['mean pooling', 'attention pooling'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_POOL, 'python', 'attention_pooling.py'), output(OUT_POOL, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Cost',
    title: 'The price: the score matrix grows with the square of the length',
    kind: 'Step',
    body: [
      'Every token scores every other token, so the score matrix is <strong>T × T</strong> per head. With 8 heads of size 64 in float32, it is 8 MiB per layer at 512 tokens and <strong>512 MiB</strong> at 4,096: each doubling of length means 4 times the memory and the FLOPs (0.5 to 34.4 GFLOPs).',
      'Measured on this CPU, one attention call took 1.7 ms at 512 tokens and <strong>89.3 ms</strong> at 4,096: about 53 times longer for 8 times the length, close to the 64 times the square predicts.',
      'Everything else in a Transformer layer (the projections, the feed-forward network) grows only linearly with T, so for long inputs attention dominates. That is why context length was the expensive frontier of LLMs, and why the next step’s tricks exist.',
    ],
    example: { title: 'Doubling the length', steps: [
      'Score matrix: 4 times bigger.',
      'Attention FLOPs: 4 times more (4 · T² · d per head).',
      'Feed-forward FLOPs: only 2 times more.',
      'KV cache when generating: 2 times bigger (it is linear in T).',
    ] },
    note: { title: 'In AI', text: 'FlashAttention (the Transformers lesson) computes exactly the same result without ever storing the T × T matrix, so memory becomes linear, but the FLOPs are still T². PyTorch’s scaled_dot_product_attention picks such a kernel automatically on GPUs.' },
    plain: [
      { term: 'quadratic cost', means: 'Work that grows with the square of the input size.', everyday: 'Everyone at a party shaking hands with everyone.', ai: 'Self-attention over T tokens.' },
      { term: 'context length', means: 'How many tokens a model attends over at once.', everyday: 'How many pages you can keep open.', ai: 'Limited by the T² cost.' },
    ],
    lines: part(8),
    facts: [
      { label: '512 tokens', value: '1.7 ms, 8 MiB' },
      { label: '4,096 tokens', value: '89.3 ms, 512 MiB', hot: true },
      { label: '8× length', value: '≈ 53× time' },
      { label: 'Theory', value: '64× (T²)' },
    ],
    view: () => row(
      table({ title: 'one attention layer, 8 heads × 64, this CPU', cols: ['ms', 'scores, float32', 'GFLOPs'],
        rows: [['1.7', '8 MiB', '0.5'], ['6.0', '32 MiB', '2.1'], ['20.0', '128 MiB', '8.6'], ['89.3', '512 MiB', '34.4']], lead: (i) => `T = ${['512', '1,024', '2,048', '4,096'][i]}`, rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_COST, 'python', 'attention_cost.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Cheaper',
    title: 'Cheaper attention: sliding windows and linear attention',
    kind: 'Step',
    body: [
      '<strong>Sliding-window (local) attention</strong> lets each token see only its neighbours, here 128 on each side: just <strong>6.2%</strong> of the 4,096 × 4,096 matrix. Stacking layers still spreads information further (a few layers of 128 reach thousands of tokens). Mistral 7B and Longformer use windows; many models mix local and full layers.',
      '<strong>Linear attention</strong> replaces softmax(QKᵀ)V with φ(Q)(φ(K)ᵀV). Computing φ(K)ᵀV first gives a small d × d matrix, so there is no T × T matrix at all and the cost is linear in T: <strong>0.8 ms</strong> against 12.1 ms for softmax attention at 4,096 tokens (one head).',
      'But it is a <strong>different model</strong>: on the same inputs its output had cosine similarity only 0.62 with softmax attention. Linear attention must be trained as such, and it tends to be weaker at precise recall. State-space and recurrent models (Mamba, RWKV) follow similar ideas.',
    ],
    example: { title: 'Ways to make attention cheaper', steps: [
      'FlashAttention: exact, less memory, same FLOPs.',
      'Sliding window / sparse patterns: fewer pairs.',
      'Linear attention, state-space models: no T × T matrix.',
      'GQA / MQA: fewer key-value heads, a smaller KV cache (the GPU lesson).',
    ] },
    note: { title: 'Watch out', text: 'A window shorter than the distance between two related facts means a single layer cannot connect them. Check that long-range questions still work before trusting a windowed model on long documents.' },
    plain: [
      { term: 'sliding-window attention', means: 'Each token attends only to nearby tokens.', everyday: 'Reading with a ruler that shows a few lines.', ai: 'Mistral, Longformer.' },
      { term: 'linear attention', means: 'Attention rewritten so cost grows linearly with length.', everyday: 'Summarising the room once instead of asking everyone.', ai: 'A different model; must be trained.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Window 128 keeps', value: '6.2%' },
      { label: 'Softmax, T = 4,096', value: '12.1 ms' },
      { label: 'Linear, T = 4,096', value: '0.8 ms', hot: true },
      { label: 'Output cosine', value: '0.62' },
    ],
    view: () => row(
      table({ title: 'one head, T = 4,096, this CPU', cols: ['time', 'score matrix'],
        rows: [['12.1 ms', 'all of it'], ['', '6.2% of it'], ['0.8 ms', 'none']], lead: (i) => ['softmax attention', 'sliding window 128', 'linear attention'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_CHEAP, 'python', 'cheaper_attention.py'), output(OUT_CHEAP, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Reading weights',
    title: 'Reading attention weights: a big weight is not a big effect',
    kind: 'Step',
    body: [
      'Attention weights are tempting to read as explanations: “the model looked at this word”. But the output is weight × value. Here token 0 has weight <strong>0.7</strong> but a tiny value vector, so its contribution is 0.13 in size against 0.87 from token 1, which has weight 0.2. Token 0 gives only <strong>9%</strong> of the output.',
      'In real models many heads also put large weight on the first token or on punctuation, a “resting place” when there is nothing useful to attend to. Those weights look important and change little. Better tools: weight × value norms, gradients, or simply removing a token and measuring the change (ablation).',
      '<strong>Entropy</strong> summarises how focused a row is: 0.11 for weights 0.98, 0.01, 0.01, and 1.10 (the maximum, ln 3) for an even split. Very low entropy everywhere can mean a head is stuck; checking it is a quick health test during training.',
    ],
    example: { title: 'Before calling weights an explanation', steps: [
      'Multiply by the value size (|w × v|).',
      'Look across heads and layers, not one head.',
      'Ablate: remove the token and see if the answer changes.',
      'Say “attended to”, not “caused”.',
    ] },
    note: { title: 'In AI', text: 'Papers such as “Attention is not Explanation” (Jain and Wallace, 2019) and the replies to it made this a standard interview question. A balanced answer: weights are a useful view of where information flows, not proof of why a model decided.' },
    plain: [
      { term: 'attention map', means: 'A picture of the weights between tokens.', everyday: 'A heat map of where people looked.', ai: 'Useful, but easy to over-read.' },
      { term: 'entropy', means: 'How spread out a probability distribution is.', everyday: 'Whether votes are unanimous or split.', ai: 'Low = focused head, high = spread out.' },
      { term: 'ablation', means: 'Removing a part and measuring the change.', everyday: 'Taking one ingredient out to see if it matters.', ai: 'The honest test of importance.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Token 0 weight', value: '0.70' },
      { label: 'Its share of output', value: '9%', hot: true },
      { label: 'Entropy, sharp', value: '0.11' },
      { label: 'Entropy, even (max)', value: '1.10' },
    ],
    view: () => row(
      col(
        table({ title: 'weight vs contribution', cols: ['weight', '|w × v|'],
          rows: [['0.70', '0.13'], ['0.20', '0.87'], ['0.10', '0.35']], lead: (i) => `token ${i}`, rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
        callout('Scores, softmax, weighted sum: one lookup, learned end to end.', 'hot'),
      ),
      col(codeBox(PY_READ, 'python', 'reading_weights.py'), output(OUT_READ, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about attention',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4 and 7 come up most: why attention was invented, why the √d, and what attention costs. Be ready to run a softmax by hand and to give tensor shapes (practice 1 to 3).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When you describe attention, say the three steps (score, softmax, weighted sum) before any formula, and give the shapes. Interviewers check shapes to see whether you have actually built it.' },
    view: () => row(col(...ATT_QA.slice(0, 5)), col(...ATT_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only NumPy.',
      'Exercises 1, 2 and 4 are hand calculations; 3 and 5 are the shape and memory questions from ML interviews.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Make the encoder in step 1 bidirectional (nn.GRU(..., bidirectional=True), then project the states back to 64) and retrain with attention. Does the alignment land exactly on the mirror position now, and does accuracy at length 24 go up?' },
    lines: part(11),
    view: () => row(
      col(...ATT_PRACTICE_CARDS),
      col(
        codeBox(ATT_PY_PRACTICE, 'python', 'practice.py'),
        output(ATT_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
