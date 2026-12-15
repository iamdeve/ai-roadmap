// 06 · Transformers: attention from scratch to a tiny GPT. Tokens and
// embeddings, scaled dot-product attention by hand (with why we divide by
// √d), learned queries / keys / values and their parameter count, multi-head
// attention as a reshape, the causal mask, positional encoding and the
// permutation test, the pre-norm Transformer block, a tiny GPT trained on
// characters, temperature and top-k sampling, and GPT-2 small counted to the
// last parameter, with the cost of long contexts and the KV cache.
//
// Drawn as flat 2D diagrams: attention-weight grids, the causal mask, the
// block as a graph with its residual paths, and parameter tables. Every
// output below was printed by Python 3.13 with PyTorch 2.15.0 on a CPU (run,
// not typed). The snippets ran one after another in one Python session, so
// later ones reuse math, torch, nn, F, count, r, x, sa and Block.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TOK = String.raw`import math, numpy as np, torch, torch.nn as nn
F = nn.functional
count = lambda m: sum(p.numel() for p in m.parameters())
sentence = "the cat sat on the mat".split()
vocab = sorted(set(sentence))
ids = torch.tensor([vocab.index(w) for w in sentence])
print("vocab:", vocab)
print("token ids:", ids.tolist())
torch.manual_seed(0)
emb = nn.Embedding(len(vocab), 8)          # one learned vector per token
x = emb(ids)
print("embeddings:", tuple(x.shape), " parameters:", count(emb))
print("both 'the' get the same vector:", torch.equal(x[0], x[4]))`;
const OUT_TOK = String.raw`vocab: ['cat', 'mat', 'on', 'sat', 'the']
token ids: [4, 0, 3, 2, 4, 1]
embeddings: (6, 8)  parameters: 40
both 'the' get the same vector: True`;
const PY_ATT = String.raw`Q = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])   # what each token looks for
K = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])   # what each token offers
V = torch.tensor([[10., 0.], [0., 10.], [5., 5.]]) # what each token passes on
scores = Q @ K.T / math.sqrt(2)                    # 3 x 3: every pair
weights = torch.softmax(scores, dim=-1)            # each row sums to 1
out = weights @ V
r = lambda t, n=3: [[round(v, n) for v in row] for row in t.tolist()]
print("scores: ", r(scores))
print("weights:", r(weights))
print("output: ", r(out, 2))
print("PyTorch agrees:", torch.allclose(
    out, F.scaled_dot_product_attention(Q, K, V)))`;
const OUT_ATT = String.raw`scores:  [[0.707, 0.0, 0.707], [0.0, 0.707, 0.707], [0.707, 0.707, 1.414]]
weights: [[0.401, 0.198, 0.401], [0.198, 0.401, 0.401], [0.248, 0.248, 0.503]]
output:  [[6.02, 3.98], [3.98, 6.02], [5.0, 5.0]]
PyTorch agrees: True`;
const PY_SCALE = String.raw`torch.manual_seed(0)
for d in (4, 64, 512):
    q = torch.randn(1000, 1, d)                    # 1,000 queries ...
    keys = torch.randn(1000, 10, d)                # ... 10 keys each
    dots = (q * keys).sum(-1)
    top = lambda s: torch.softmax(s, -1).max(-1).values.mean().item()
    print(f"d={d:3}: dot std {dots.std():5.2f} | largest weight:"
          f" raw {top(dots):.2f}, scaled by sqrt(d) {top(dots / math.sqrt(d)):.2f}")`;
const OUT_SCALE = String.raw`d=  4: dot std  1.98 | largest weight: raw 0.49, scaled by sqrt(d) 0.30
d= 64: dot std  7.99 | largest weight: raw 0.86, scaled by sqrt(d) 0.32
d=512: dot std 22.71 | largest weight: raw 0.95, scaled by sqrt(d) 0.32`;
const PY_QKV = String.raw`class SelfAttention(nn.Module):             # one head, learned Q, K, V
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
    def forward(self, x):
        Q, K, V = self.q(x), self.k(x), self.v(x)
        w = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(x.shape[-1]), -1)
        return w @ V, w
torch.manual_seed(0)
sa = SelfAttention(8)
out, w = sa(x.unsqueeze(0))                 # x: the 6 embeddings of part 1
print("in", tuple(x.shape), "-> out", tuple(out.shape[1:]),
      " weights", tuple(w.shape[1:]))
print("row sums:", w[0].sum(-1).round(decimals=3).tolist())
print("parameters:", count(sa), "= 3 x (8*8 + 8)")
mha = nn.MultiheadAttention(64, num_heads=8, batch_first=True)
print("nn.MultiheadAttention(64, 8):", count(mha), "= 4 x (64*64 + 64)")`;
const OUT_QKV = String.raw`in (6, 8) -> out (6, 8)  weights (6, 6)
row sums: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
parameters: 216 = 3 x (8*8 + 8)
nn.MultiheadAttention(64, 8): 16640 = 4 x (64*64 + 64)`;
const PY_HEADS = String.raw`B, T, d, h = 2, 6, 64, 8                    # batch, tokens, width, heads
xs = torch.randn(B, T, d)
heads = xs.view(B, T, h, d // h).transpose(1, 2)
print("split into heads:", tuple(heads.shape), "(batch, heads, tokens, 8)")
scores = heads @ heads.transpose(-2, -1)
print("one score matrix per head:", tuple(scores.shape))
merged = heads.transpose(1, 2).reshape(B, T, d)
print("merged back:", tuple(merged.shape), torch.equal(merged, xs))`;
const OUT_HEADS = String.raw`split into heads: (2, 8, 6, 8) (batch, heads, tokens, 8)
one score matrix per head: (2, 8, 6, 6)
merged back: (2, 6, 64) True`;
const PY_MASK = String.raw`T = 4
allowed = torch.tril(torch.ones(T, T, dtype=torch.bool))   # row i sees 0..i
equal = torch.zeros(T, T)                  # equal scores: see the mask alone
w = torch.softmax(equal.masked_fill(~allowed, float("-inf")), -1)
print("causal weights:", r(w, 2))
torch.manual_seed(0)
q = k = v = torch.randn(1, T, 8)
a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
q2, k2, v2 = q.clone(), k.clone(), v.clone()
for t_ in (q2, k2, v2):
    t_[0, 3] += 5.0                        # change only the last token
b = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
print("outputs 0-2 unchanged:", torch.allclose(a[0, :3], b[0, :3]),
      " output 3 changed:", not torch.allclose(a[0, 3], b[0, 3]))`;
const OUT_MASK = String.raw`causal weights: [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.33, 0.33, 0.33, 0.0], [0.25, 0.25, 0.25, 0.25]]
outputs 0-2 unchanged: True  output 3 changed: True`;
const PY_POS = String.raw`def sinusoidal(T, d):                      # the 2017 paper's position code
    pos = torch.arange(T).unsqueeze(1)
    angle = pos / 10000 ** (torch.arange(0, d, 2) / d)
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe
swap = torch.tensor([1, 0, 2, 3, 4, 5])    # "cat the sat on the mat"
pe = sinusoidal(6, 8)
with torch.no_grad():
    o1, _ = sa(x.unsqueeze(0)); o2, _ = sa(x[swap].unsqueeze(0))
    p1, _ = sa((x + pe).unsqueeze(0)); p2, _ = sa((x[swap] + pe).unsqueeze(0))
print("no positions:   swapped words -> just swapped outputs:",
      torch.allclose(o1[0][swap], o2[0], atol=1e-6))
print("with positions: swapped words -> just swapped outputs:",
      torch.allclose(p1[0][swap], p2[0], atol=1e-6))
print("position 0:", [round(v, 2) for v in pe[0].tolist()])
print("position 1:", [round(v, 2) for v in pe[1].tolist()])`;
const OUT_POS = String.raw`no positions:   swapped words -> just swapped outputs: True
with positions: swapped words -> just swapped outputs: False
position 0: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
position 1: [0.84, 0.54, 0.1, 1.0, 0.01, 1.0, 0.0, 1.0]`;
const PY_BLOCK = String.raw`class Block(nn.Module):                    # one GPT-style (pre-norm) block
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
    def forward(self, x):
        T = x.shape[1]
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)  # blocked
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=future, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))   # residual around both parts
torch.manual_seed(0)
blk = Block(64, 8)
print("in/out:", tuple(blk(torch.randn(2, 10, 64)).shape))
print("attention", count(blk.attn), " MLP", count(blk.mlp),
      " 2 LayerNorms", count(blk.ln1) + count(blk.ln2), " total", count(blk))`;
const OUT_BLOCK = String.raw`in/out: (2, 10, 64)
attention 16640  MLP 33088  2 LayerNorms 256  total 49984`;
const PY_GPT = String.raw`class TinyGPT(nn.Module):
    def __init__(self, V, d=64, heads=4, layers=2, ctx=64):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight      # share in- and output tables
        for e in (self.tok, self.pos):          # small start values, as in GPT-2
            nn.init.normal_(e.weight, std=0.02)
    def forward(self, idx):
        h = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        return self.head(self.ln(self.blocks(h)))
text = "the cat sat on the mat. the dog sat on the log. " * 4
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
torch.manual_seed(0)
gpt = TinyGPT(len(chars))
print("parameters:", count(gpt))
opt = torch.optim.AdamW(gpt.parameters(), lr=3e-3)
for step in range(201):
    starts = torch.randint(0, len(data) - 33, (16,))
    xb = torch.stack([data[s:s + 32] for s in starts])
    yb = torch.stack([data[s + 1:s + 33] for s in starts])   # shifted by one
    loss = F.cross_entropy(gpt(xb).reshape(-1, len(chars)), yb.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 50, 200):
        print(f"step {step:3}  loss {loss.item():.3f}")
gpt.eval()
with torch.no_grad():
    idx = torch.tensor([[stoi[c] for c in "the d"]])
    for _ in range(30):
        nxt = gpt(idx[:, -gpt.ctx:])[0, -1].argmax()      # greedy
        idx = torch.cat([idx, nxt.view(1, 1)], 1)
print("generated:", repr("".join(chars[i] for i in idx[0].tolist())))`;
const OUT_GPT = String.raw`parameters: 105088
step   0  loss 2.676
step  50  loss 0.445
step 200  loss 0.048
generated: 'the dog sat on the log. the cat sat'`;
const PY_SAMPLE = String.raw`logits = torch.tensor([2.0, 1.0, 0.5, -1.0])   # scores for 4 next tokens
for temp in (0.5, 1.0, 2.0):
    p = torch.softmax(logits / temp, -1)
    print(f"temperature {temp}: {[round(v, 3) for v in p.tolist()]}")
top2 = logits.clone()
top2[top2 < torch.topk(logits, 2).values[-1]] = float("-inf")
print("top-k = 2:     ", [round(v, 3) for v in torch.softmax(top2, -1).tolist()])
g = torch.Generator().manual_seed(0)
draws = torch.multinomial(torch.softmax(logits, -1), 1000, replacement=True, generator=g)
print("1,000 samples at temperature 1:", torch.bincount(draws, minlength=4).tolist())`;
const OUT_SAMPLE = String.raw`temperature 0.5: [0.842, 0.114, 0.042, 0.002]
temperature 1.0: [0.609, 0.224, 0.136, 0.03]
temperature 2.0: [0.434, 0.263, 0.205, 0.097]
top-k = 2:      [0.731, 0.269, 0.0, 0.0]
1,000 samples at temperature 1: [611, 232, 112, 45]`;
const PY_GPT2 = String.raw`d, L, V, ctx = 768, 12, 50257, 1024          # GPT-2 small
per_block = count(Block(d, 12))
total = V * d + ctx * d + L * per_block + 2 * d   # head shares the token table
print(f"one block {per_block:,}  x {L} = {L * per_block:,}")
print(f"embeddings {V * d + ctx * d:,}  ->  GPT-2 small total {total:,}")
for T in (1_024, 8_192, 131_072):            # one T x T score matrix, float32
    print(f"T={T:>7,}: one head's score matrix {T * T * 4 / 2**20:>9,.0f} MB")
kv = 2 * L * ctx * d * 2                     # K and V, every layer, fp16
print(f"KV cache, GPT-2 small, 1,024 tokens: {kv / 2**20:.1f} MB per sequence")`;
const OUT_GPT2 = String.raw`one block 7,087,872  x 12 = 85,054,464
embeddings 39,383,808  ->  GPT-2 small total 124,439,808
T=  1,024: one head's score matrix         4 MB
T=  8,192: one head's score matrix       256 MB
T=131,072: one head's score matrix    65,536 MB
KV cache, GPT-2 small, 1,024 tokens: 36.0 MB per sequence`;
const TF_PY_PRACTICE = String.raw`import math, torch, torch.nn as nn
count = lambda m: sum(p.numel() for p in m.parameters())
# P1. one query, two keys, by hand
Q = torch.tensor([[1., 0.]]); K = torch.tensor([[1., 0.], [0., 1.]])
V = torch.tensor([[2., 0.], [0., 4.]])
w = torch.softmax(Q @ K.T / math.sqrt(2), -1)
print("P1", [round(v, 3) for v in w[0].tolist()],
      [round(v, 3) for v in (w @ V)[0].tolist()])
# P2. parameters of a d=512, 8-head block
attn = nn.MultiheadAttention(512, 8)
mlp = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
print("P2", count(attn), count(mlp), count(attn) + count(mlp) + 2 * 2 * 512)
# P3. causal softmax of equal rows
scores = torch.tensor([[1., 2., 3.]] * 3)
future = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
w3 = torch.softmax(scores.masked_fill(future, float("-inf")), -1)
print("P3", [[round(v, 3) for v in row] for row in w3.tolist()])
# P4. temperature at the extremes
logits = torch.tensor([3., 1., 0.])
for t in (0.1, 10.0):
    print("P4", t, [round(v, 3) for v in torch.softmax(logits / t, -1).tolist()])
# P5. GPT-2 medium from the formula: 12 d^2 + 13 d per block
d, L, Vb, ctx = 1024, 24, 50257, 1024
print("P5", f"{Vb * d + ctx * d + L * (12 * d * d + 13 * d) + 2 * d:,}")`;
const TF_OUT_PRACTICE = String.raw`P1 [0.67, 0.33] [1.34, 1.321]
P2 1050624 2099712 3152384
P3 [[1.0, 0.0, 0.0], [0.269, 0.731, 0.0], [0.09, 0.245, 0.665]]
P4 0.1 [1.0, 0.0, 0.0]
P4 10.0 [0.391, 0.32, 0.289]
P5 354,823,168`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['tokens and embeddings', PY_TOK],
  ['attention by hand', PY_ATT],
  ['why divide by sqrt(d)', PY_SCALE],
  ['learned queries, keys and values', PY_QKV],
  ['multi-head attention is a reshape', PY_HEADS],
  ['the causal mask', PY_MASK],
  ['positional encoding', PY_POS],
  ['one Transformer block', PY_BLOCK],
  ['a tiny GPT trained on characters', PY_GPT],
  ['temperature and top-k sampling', PY_SAMPLE],
  ['GPT-2 small, counted; the cost of long contexts', PY_GPT2],
  ['practice: solutions', TF_PY_PRACTICE],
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

const TF_QA = [
  card('1. Explain attention in one sentence, then the formula.', 'Each token builds its new vector as a weighted mix of the other tokens’ values, weighted by how well its query matches their keys. Formula: softmax(Q Kᵀ / √d) V. Step 2 does it by hand: token 0 took 0.401, 0.198, 0.401 and got (6.02, 3.98).'),
  card('2. Why divide by √d?', 'Dot products of size-d vectors spread like √d, so large scores push softmax to one-hot, where gradients vanish. Step 3: unscaled, the top weight was 0.95 at d = 512; scaled, 0.32 at every size.'),
  card('3. What are Q, K and V, and where do they come from?', 'Three learned linear projections of the same input (self-attention): query = what a token looks for, key = what it offers, value = what it passes on. With an output projection, an attention layer has about 4d² parameters (16,640 at d = 64, step 4).'),
  card('4. Why multi-head attention?', 'One weight grid can show only one pattern of who-looks-at-whom. h heads of size d/h attend separately (previous token, pronoun to noun, copying), at the same cost as one head of size d. It is a reshape: (B, T, d) → (B, h, T, d/h), step 5.'),
  card('5. What is the causal mask, and which models use it?', 'Scores for future positions are set to −∞ before softmax, so each token sees only itself and the past (step 6). Decoder-only models (GPT, Llama, Claude) use it to generate; encoder-only models (BERT) do not, so they see both sides.'),
  card('6. Why do Transformers need positional encoding?', 'Attention ignores order: swapping two input tokens just swaps their outputs (step 7). Positions are added as fixed sinusoids (2017 paper), a learned table (GPT-2), or rotations of Q and K (RoPE, used by Llama and most current LLMs).'),
  card('7. Walk through one Transformer block.', 'x + Attention(LayerNorm(x)), then x + MLP(LayerNorm(x)), the MLP 4× wider with GELU. Residuals let gradients pass through deep stacks; pre-norm keeps training stable. About 12·d² parameters, two thirds in the MLP (49,984 at d = 64, step 8).'),
  card('8. How is a GPT trained, and how does it generate?', 'Next-token prediction with cross-entropy: the targets are the inputs shifted by one, and the causal mask trains every position at once (step 9: loss 2.676 → 0.048). To generate, predict one token, append it, repeat, with a KV cache so the past is not recomputed.'),
  card('9. What do temperature, top-k and top-p do?', 'Temperature divides the logits: lower is sharper and more predictable, higher is flatter and more varied (step 10: 0.842 at 0.5, 0.434 at 2). Top-k keeps the k best tokens, top-p the smallest set with total probability p; both cut off the unlikely tail.'),
  card('10. What limits context length, and how is it handled?', 'Attention scores every pair, so cost grows with T² (step 11: one head’s grid is 64 GB at 131,072 tokens), and the KV cache grows with T. FlashAttention avoids storing the grid; positions must also generalise (RoPE scaling); GQA and quantisation shrink the cache.'),
];

const TF_PRACTICE_CARDS = [
  card('1. Attention by hand', 'One query (1, 0), keys (1, 0) and (0, 1), values (2, 0) and (0, 4), d = 2. Find the two weights and the output.'),
  card('2. Count a block', 'Width 512, 8 heads, MLP 4× wide. Count the attention, the MLP, and the whole block with its two LayerNorms.'),
  card('3. Apply a causal mask', 'Every row of a 3 × 3 score grid is (1, 2, 3). Apply the causal mask and the softmax. Write the weight grid.'),
  card('4. Temperature at the extremes', 'Logits (3, 1, 0). Find the probabilities at temperature 0.1 and at 10. Which one behaves like greedy decoding?'),
  card('5. Size GPT-2 medium', 'Width 1,024, 24 blocks, vocabulary 50,257, 1,024 positions, tied output layer. Use 12·d² + 13·d per block. How many parameters?'),
  card('6. Say it out loud', 'Explain to a friend, with no maths, how a chatbot decides which word to write next, and why the same question can get different answers.', 'keep'),
];

// ---------------------------------------------------------------- data for the drawings (from the runs)
const ATT_W: number[][] = [[0.401, 0.198, 0.401], [0.198, 0.401, 0.401], [0.248, 0.248, 0.503]];
const CAUSAL: number[][] = [[1, 0, 0, 0], [0.5, 0.5, 0, 0], [0.33, 0.33, 0.33, 0], [0.25, 0.25, 0.25, 0.25]];
/** Darker for bigger attention weights. */
const heat = (v: number): Tone => (v === 0 ? 'null' : v >= 0.4 ? 'hot' : v >= 0.3 ? 'b' : 'a');

// ---------------------------------------------------------------- views
/** One pre-norm Transformer block (part 8), with its two residual paths. */
const blockGraph = () => graph({
  w: 600, h: 200, r: 18, title: 'one Transformer block (pre-norm, as in GPT-2)', caption: 'Two sub-layers, each wrapped as x + f(LayerNorm(x)). The green paths carry x past them unchanged.',
  nodes: [
    { id: 'x', x: 30, y: 140, label: 'x' },
    { id: 'n1', x: 105, y: 140, box: 52, label: 'LN', tone: 'a' },
    { id: 'at', x: 195, y: 140, box: 100, label: 'attention', tone: 'b', sub: '16,640', subUp: false },
    { id: 'p1', x: 285, y: 140, label: '+', tone: 'hot' },
    { id: 'n2', x: 355, y: 140, box: 52, label: 'LN', tone: 'a' },
    { id: 'ml', x: 445, y: 140, box: 100, label: 'MLP 4×', tone: 'b', sub: '33,088' },
    { id: 'p2', x: 535, y: 140, label: '+', tone: 'hot' },
    { id: 's1', x: 160, y: 40, box: 110, label: 'residual', tone: 'keep' },
    { id: 's2', x: 420, y: 40, box: 110, label: 'residual', tone: 'keep' },
  ],
  edges: [
    { from: 'x', to: 'n1', dir: true }, { from: 'n1', to: 'at', dir: true }, { from: 'at', to: 'p1', dir: true },
    { from: 'p1', to: 'n2', dir: true }, { from: 'n2', to: 'ml', dir: true }, { from: 'ml', to: 'p2', dir: true },
    { from: 'x', to: 's1', tone: 'keep' }, { from: 's1', to: 'p1', dir: true, tone: 'keep' },
    { from: 'p1', to: 's2', tone: 'keep' }, { from: 's2', to: 'p2', dir: true, tone: 'keep' },
  ],
});

export const lesson: Lesson = {
  id: '06-transformers',
  code,
  factsTitle: 'The Transformer',
  factsFoot: 'Every token asks (Q), every token answers (K), the answers are mixed by match (V); add, normalise, repeat.',
  steps: [
  {
    label: 'Tokens',
    title: 'Tokens and embeddings: text becomes vectors',
    kind: 'Concept',
    body: [
      'A Transformer never sees letters. Text is first split into <strong>tokens</strong> and each token gets an integer id from a fixed <strong>vocabulary</strong>. Here the tokens are whole words: “the cat sat on the mat” has 6 tokens and 5 different words, so the ids are [4, 0, 3, 2, 4, 1]. Real tokenizers (BPE) split into word pieces, and GPT-2’s vocabulary has 50,257 of them.',
      'An <strong>embedding</strong> table turns each id into a learned vector: <code>nn.Embedding(5, 8)</code> holds 5 × 8 = 40 numbers, one row per word, and the sentence becomes a (6, 8) tensor. Both “the” tokens get exactly the same vector, because the table knows nothing about context.',
      'That is the job of the rest of the model: after attention, the first “the” and the second will carry different information (which noun follows them, where they are). An embedding is where a token starts; the layers above decide what it means here.',
    ],
    example: { title: 'From words to a tensor', steps: [
      'Vocabulary, sorted: cat 0, mat 1, on 2, sat 3, the 4.',
      '“the cat sat on the mat” → [4, 0, 3, 2, 4, 1].',
      'Each id picks one row of the 5 × 8 table.',
      'Result: 6 tokens × 8 numbers = a (6, 8) tensor.',
    ] },
    note: { title: 'In AI', text: 'Token counts drive cost: API prices and context limits are in tokens, and in English one token is roughly three quarters of a word. The LLM Fundamentals lessons cover BPE tokenizers in detail.' },
    plain: [
      { term: 'token', means: 'One unit of text the model reads: a word, part of a word, or a symbol.', everyday: 'The pieces you cut a sentence into before sorting them.', ai: 'What context windows and API bills are counted in.' },
      { term: 'vocabulary', means: 'The fixed list of all tokens a model knows, each with an id.', everyday: 'A numbered dictionary.', ai: 'GPT-2: 50,257 tokens; newer models use 100,000 or more.' },
      { term: 'embedding', means: 'A learned vector for each token id.', everyday: 'A profile card for each word, filled in during training.', ai: 'The first layer of every language model.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Tokens', value: '6' },
      { label: 'Vocabulary', value: '5 words' },
      { label: 'Embedding table', value: '5 × 8 = 40' },
      { label: 'Both “the”', value: 'same vector', hot: true },
    ],
    view: () => row(
      table({ title: 'the cat sat on the mat', cols: ['token', 'id', 'row of the table'],
        rows: [['the', 4, 'row 4'], ['cat', 0, 'row 0'], ['sat', 3, 'row 3'], ['on', 2, 'row 2'], ['the', 4, 'row 4'], ['mat', 1, 'row 1']],
        lead: (i) => String(i), rowTone: (i) => (i === 0 || i === 4 ? 'hot' : '') }),
      col(codeBox(PY_TOK, 'python', 'tokens.py'), output(OUT_TOK, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Attention',
    title: 'Scaled dot-product attention, by hand',
    kind: 'Step',
    body: [
      'Attention lets each token build its new vector from the others. Every token has three vectors: a <strong>query</strong> Q (what it is looking for), a <strong>key</strong> K (what it offers to be found by) and a <strong>value</strong> V (what it passes on if chosen). The formula: <strong>softmax(Q Kᵀ / √d) V</strong>.',
      'Q Kᵀ scores every pair at once: a 3 × 3 grid of dot products, divided by √d = √2. Softmax turns each row into weights that sum to 1. Token 0’s query (1, 0) matches keys 0 and 2 best (0.707 each), so it takes 0.401 of each of their values and 0.198 of token 1’s. Its output is the weighted mix: <strong>(6.02, 3.98)</strong>.',
      'Token 2’s query (1, 1) matches its own key most (1.414), so it gives itself half the weight (0.503). PyTorch’s <code>F.scaled_dot_product_attention</code> returns exactly the same numbers. That one line, plus learned matrices that make Q, K and V, is the core of every Transformer.',
    ],
    example: { title: 'Output of token 0', steps: [
      'Scores: (0.707, 0, 0.707). Softmax: e^0.707 = 2.03, e^0 = 1; total 5.06.',
      'Weights: 2.03 / 5.06 = 0.401, 1 / 5.06 = 0.198, 0.401.',
      'First number: 0.401 × 10 + 0.198 × 0 + 0.401 × 5 = 6.02.',
      'Second: 0.401 × 0 + 0.198 × 10 + 0.401 × 5 = <strong>3.98</strong>.',
    ] },
    note: { title: 'Watch out', text: 'Softmax runs along the last axis (dim=-1): each query’s row sums to 1, not each key’s column. Getting the axis wrong still runs and still gives numbers between 0 and 1, so check that rows sum to 1.' },
    plain: [
      { term: 'query, key, value', means: 'Three vectors per token: what it looks for, what it offers, what it passes on.', everyday: 'A library search: your question, the labels on the books, the books’ contents.', ai: 'Made from each token by three learned linear layers (step 4).' },
      { term: 'attention weights', means: 'The softmax of query-key scores; how much each token takes from each other token.', everyday: 'How much attention you give each person in a meeting.', ai: 'A T × T grid per head per layer.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Formula', value: 'softmax(QKᵀ/√d)·V' },
      { label: 'Token 0 weights', value: '0.401, 0.198, 0.401' },
      { label: 'Token 0 output', value: '(6.02, 3.98)', hot: true },
      { label: 'PyTorch', value: 'agrees' },
    ],
    view: () => row(
      table({ title: 'attention weights: rows = who asks, columns = who answers', cols: ['token 0', 'token 1', 'token 2'], rows: ATT_W,
        lead: (i) => `token ${i}`, cellTone: (i, j) => heat(ATT_W[i][j]), check: { head: 'output', cell: (i) => ['(6.02, 3.98)', '(3.98, 6.02)', '(5, 5)'][i] } }),
      col(codeBox(PY_ATT, 'python', 'attention.py'), output(OUT_ATT, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: '√d',
    title: 'Why divide by √d: keeping the softmax soft',
    kind: 'Concept',
    body: [
      'A dot product of two random vectors of size d adds up d products, so its spread grows like √d: measured 1.98 at d = 4, 7.99 at d = 64, 22.71 at d = 512. Real models use d = 64 to 128 per head.',
      'Softmax of large numbers becomes nearly one-hot. Unscaled, the largest of 10 weights averages <strong>0.95</strong> at d = 512: each query looks at one key and ignores the rest, and the gradient through a saturated softmax is almost zero, so training stalls. Dividing by √d brings the spread back to about 1 and the largest weight to about <strong>0.32</strong> at every size.',
      'That is the whole reason for the “scaled” in scaled dot-product attention. It is an interview favourite because it tests whether you know what softmax does with large inputs.',
    ],
    example: { title: 'd = 512', steps: [
      'Spread of a raw dot product: about √512 ≈ 22.6 (measured 22.71).',
      'Softmax of scores that far apart: the biggest weight is 0.95.',
      'Divide by √512: spread about 1.',
      'Biggest weight drops to 0.32: several keys share the attention.',
    ] },
    note: { title: 'In AI', text: 'Other ways to keep scores in range are used too, such as normalising queries and keys before the dot product (QK-norm) in some recent large models. All aim at the same thing: a softmax that is not saturated.' },
    plain: [
      { term: 'saturated softmax', means: 'A softmax so peaked that one weight is near 1 and the rest near 0.', everyday: 'A vote where one loud voice drowns out everyone.', ai: 'Its gradients vanish; scaling by √d prevents it.' },
      { term: 'head dimension', means: 'The size d of each head’s queries and keys.', everyday: 'How many questions each search can ask at once.', ai: 'Usually 64 or 128.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Dot spread, d=512', value: '22.71' },
      { label: 'Top weight, raw', value: '0.95' },
      { label: 'Top weight, scaled', value: '0.32', hot: true },
      { label: 'Scaled spread', value: '≈ 1 at every d' },
    ],
    view: () => row(
      table({ title: 'largest of 10 attention weights, averaged over 1,000 queries', cols: ['dot spread', 'raw', '÷ √d'],
        rows: [['1.98', '0.49', '0.30'], ['7.99', '0.86', '0.32'], ['22.71', '0.95', '0.32']],
        lead: (i) => `d = ${[4, 64, 512][i]}`, colTone: (j) => (j === 1 ? 'drop' : j === 2 ? 'keep' : '') }),
      col(codeBox(PY_SCALE, 'python', 'why_sqrt_d.py'), output(OUT_SCALE, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Q, K, V',
    title: 'Learned queries, keys and values: self-attention as a layer',
    kind: 'Step',
    body: [
      'In a real model nobody writes Q, K and V by hand. Three linear layers make them from the same input x: Q = x W_q, K = x W_k, V = x W_v. That is <strong>self-attention</strong>: the sequence attends to itself. Training adjusts the three matrices so that useful matches get high scores.',
      'On the 6 word embeddings from step 1 (width 8), the layer returns 6 new vectors of width 8 and a 6 × 6 weight grid whose rows each sum to 1. It has 3 × (8 × 8 + 8) = <strong>216</strong> parameters, and none of them depend on the sentence length: the same layer reads 6 tokens or 6,000.',
      'PyTorch’s <code>nn.MultiheadAttention(64, 8)</code> adds a fourth matrix, the output projection that mixes the heads (next step): 4 × (64 × 64 + 64) = <strong>16,640</strong>. In general, an attention layer has about <strong>4d²</strong> parameters.',
    ],
    example: { title: 'Count both layers', steps: [
      'One projection, width 8: 8 × 8 weights + 8 biases = 72.',
      'Q, K, V: 3 × 72 = <strong>216</strong>.',
      'Width 64 with output projection: 4 × (4,096 + 64) = <strong>16,640</strong>.',
      'GPT-2 small, width 768: 4 × (589,824 + 768) = 2,362,368 per layer.',
    ] },
    note: { title: 'In AI', text: 'Cross-attention is the same layer with Q from one sequence and K, V from another: a translator’s decoder attending to the source sentence, or an image model’s text prompt guiding the picture.' },
    plain: [
      { term: 'self-attention', means: 'Attention where queries, keys and values all come from the same sequence.', everyday: 'Members of one group comparing notes with each other.', ai: 'The main layer of GPT and BERT.' },
      { term: 'projection', means: 'A learned linear layer that maps a vector to a new space.', everyday: 'Translating the same idea into three different forms for three jobs.', ai: 'W_q, W_k, W_v and the output projection W_o.' },
    ],
    lines: part(4),
    facts: [
      { label: 'In → out', value: '(6, 8) → (6, 8)' },
      { label: 'Weight grid', value: '6 × 6, rows sum to 1' },
      { label: 'One head, d=8', value: '216' },
      { label: 'MHA(64, 8)', value: '16,640', hot: true },
    ],
    view: () => row(
      table({ title: 'parameters of attention layers', cols: ['matrices', 'parameters'],
        rows: [['Q, K, V', '3 × (8·8 + 8) = 216'], ['Q, K, V, out', '4 × (64·64 + 64) = 16,640'], ['Q, K, V, out', '4 × (768·768 + 768) = 2,362,368']],
        lead: (i) => ['ours, d = 8', 'nn.MultiheadAttention(64, 8)', 'GPT-2 small, d = 768'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_QKV, 'python', 'self_attention.py'), output(OUT_QKV, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Heads',
    title: 'Multi-head attention: several small attentions side by side',
    kind: 'Concept',
    body: [
      'One attention grid can only express one pattern of “who looks at whom”. <strong>Multi-head attention</strong> splits the width d into h smaller heads that attend independently: with d = 64 and 8 heads, each head works with vectors of 8 numbers and makes its own T × T weight grid.',
      'It is only a reshape. A (batch 2, tokens 6, width 64) tensor is viewed as (2, 6, 8 heads, 8) and transposed to <strong>(2, 8, 6, 8)</strong>, so the matrix product runs for all heads at once and gives (2, 8, 6, 6) score grids. Afterwards the heads are put back side by side, (2, 6, 64), and the output projection mixes them. Nothing is lost: merging the split tensor gives back the original exactly.',
      'Studies of trained models find heads with distinct jobs, for example one that looks at the previous token, one that links a pronoun to its noun, one that copies a pattern seen earlier (“induction heads”). The cost is the same as one big head, because the widths add up to d.',
    ],
    example: { title: 'The shapes, one by one', steps: [
      'Start: (2, 6, 64).',
      'view(2, 6, 8, 8): split the 64 into 8 heads of 8.',
      'transpose(1, 2): (2, 8, 6, 8), heads before tokens.',
      'Scores: (2, 8, 6, 6), one 6 × 6 grid per head; merge back to (2, 6, 64).',
    ] },
    note: { title: 'Watch out', text: 'After transpose, a tensor is not contiguous in memory, so .view() fails; use .reshape() (or .contiguous().view()). This is one of the most common errors when writing attention by hand.' },
    plain: [
      { term: 'attention head', means: 'One independent attention computation on a slice of the width.', everyday: 'One of several readers, each looking for something different.', ai: 'GPT-2 small: 12 heads of 64 per layer.' },
      { term: 'induction head', means: 'A head pair that finds an earlier copy of the current token and predicts what followed it.', everyday: 'Noticing “we saw ‘Harry’ before, followed by ‘Potter’”.', ai: 'Thought to drive in-context learning in LLMs.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Width, heads', value: '64, 8' },
      { label: 'Split', value: '(2, 8, 6, 8)' },
      { label: 'Score grids', value: '(2, 8, 6, 6)', hot: true },
      { label: 'Merge back', value: 'exact' },
    ],
    view: () => row(
      table({ title: 'one tensor, four views', cols: ['shape', 'meaning'],
        rows: [['(2, 6, 64)', 'batch, tokens, width'], ['(2, 8, 6, 8)', 'batch, heads, tokens, head width'], ['(2, 8, 6, 6)', 'one score grid per head'], ['(2, 6, 64)', 'heads side by side again']],
        lead: (i) => ['input', 'split', 'scores', 'merged'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_HEADS, 'python', 'heads.py'), output(OUT_HEADS, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Causal mask',
    title: 'The causal mask: no peeking at the future',
    kind: 'Step',
    body: [
      'A model that writes text one token at a time must not use tokens that come later. Training uses the whole sentence at once (step 9), so the rule is enforced with a <strong>causal mask</strong>: before the softmax, every score where the key comes after the query is set to −∞, which softmax turns into a weight of exactly 0.',
      'With all scores equal, the mask alone shapes the weights: token 0 sees only itself (1.0), token 1 splits 0.5 / 0.5, token 3 spreads 0.25 over all four. The test makes the rule concrete: changing only the last token leaves outputs 0 to 2 unchanged, and changes output 3.',
      'This one mask is the difference between the two big families. <strong>Decoder-only</strong> models (GPT, Llama, Claude) use it and generate text. <strong>Encoder-only</strong> models (BERT) drop it, so every token sees both sides, which suits classification and search but not writing. <strong>Encoder-decoder</strong> models (the original Transformer, T5) use both.',
    ],
    example: { title: 'Row 2 of the grid', steps: [
      'Token 2 may look at tokens 0, 1, 2; token 3 is the future.',
      'Score for token 3 is set to −∞; e^(−∞) = 0.',
      'The other three equal scores share the weight: 1/3 each.',
      'So row 2 is (0.33, 0.33, 0.33, 0).',
    ] },
    note: { title: 'Watch out', text: 'Two mask conventions exist. In F.scaled_dot_product_attention a boolean mask means True = may attend; in nn.MultiheadAttention’s attn_mask, True = blocked. Mixing them up masks the past instead of the future, and the model learns to cheat.' },
    plain: [
      { term: 'causal mask', means: 'A mask that hides every later position from each token.', everyday: 'Covering the rest of the page while you guess the next word.', ai: 'What makes GPT-style models generative.' },
      { term: 'decoder-only', means: 'A Transformer with only causally masked blocks.', everyday: 'A writer who only knows what has been written so far.', ai: 'GPT, Llama, Claude and most chat LLMs.' },
      { term: 'encoder-only', means: 'A Transformer where every token sees the whole input.', everyday: 'A reader who sees the full sentence before deciding.', ai: 'BERT; used for classification and embeddings for search.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Masked score', value: '−∞ → weight 0' },
      { label: 'Row 1', value: '0.5, 0.5, 0, 0' },
      { label: 'Change token 3', value: 'outputs 0-2 same', hot: true },
      { label: 'Used by', value: 'GPT, Llama, Claude' },
    ],
    view: () => row(
      table({ title: 'causal weights (all scores equal)', cols: ['0', '1', '2', '3'], rows: CAUSAL,
        lead: (i) => `token ${i}`, cellTone: (i, j) => (j > i ? 'null' : 'keep'), caption: 'Grey: the future, weight exactly 0.' }),
      col(codeBox(PY_MASK, 'python', 'causal_mask.py'), output(OUT_MASK, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Positions',
    title: 'Positional encoding: telling attention where each word is',
    kind: 'Concept',
    body: [
      'Attention compares every token with every other, and nothing in that computation knows their order. The test: swap the first two words (“cat the sat on the mat”) and the outputs are just the old outputs, swapped. Without position information, a Transformer reads a bag of words, like the model in the RNN lesson’s first step.',
      'The fix is to add a <strong>position vector</strong> to each token’s embedding. The 2017 paper used fixed sine and cosine waves of different speeds: position 0 is (0, 1, 0, 1, …), position 1 is (0.84, 0.54, 0.1, 1.0, …). With them added, the swapped sentence gives genuinely different outputs: the test prints False.',
      'Other choices: GPT-2 <strong>learns</strong> a position table (step 9 does too), which caps the length at the table size (1,024 for GPT-2). Most current LLMs, Llama among them, use <strong>RoPE</strong>, which rotates queries and keys by an angle that depends on position, so the scores depend on how far apart two tokens are.',
    ],
    example: { title: 'Position 1, first two numbers', steps: [
      'Pair 0 uses frequency 1: angle = 1 × 1 = 1 radian.',
      'sin(1) = 0.84, cos(1) = 0.54.',
      'Later pairs use slower waves (angle 0.1, 0.01, …), so they change little between neighbours.',
      'Fast and slow waves together give every position a unique code.',
    ] },
    note: { title: 'In AI', text: 'Context length is tied to positions: a model trained on 4,000-token positions does poorly beyond them. RoPE scaling tricks (such as YaRN) stretch the rotations so models can be extended to 100,000 tokens or more.' },
    plain: [
      { term: 'positional encoding', means: 'A vector added to each token that says where it is.', everyday: 'Seat numbers on concert tickets.', ai: 'Sinusoidal, learned, or rotary (RoPE).' },
      { term: 'permutation-equivariant', means: 'Shuffling the input only shuffles the output the same way.', everyday: 'Re-ordering students does not change any single student’s grade.', ai: 'Attention without positions; why positions must be added.' },
      { term: 'RoPE', means: 'Rotary position embedding: rotate queries and keys by position-dependent angles.', everyday: 'Setting clock hands by position; the angle between two clocks tells the distance.', ai: 'Used by Llama, Mistral, Qwen and many others.' },
    ],
    lines: part(7),
    facts: [
      { label: 'No positions', value: 'swap in = swap out' },
      { label: 'With positions', value: 'order matters', hot: true },
      { label: 'Position 1', value: '0.84, 0.54, 0.1, 1.0 …' },
      { label: 'Modern choice', value: 'RoPE' },
    ],
    view: () => row(
      table({ title: 'sinusoidal codes, first 4 of 8 numbers', cols: ['sin', 'cos', 'sin (slow)', 'cos (slow)'],
        rows: [[0, 1, 0, 1], [0.84, 0.54, 0.1, 1.0]], lead: (i) => `position ${i}`, colTone: (j) => (j < 2 ? 'hot' : 'a') }),
      col(codeBox(PY_POS, 'python', 'positions.py'), output(OUT_POS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Block',
    title: 'The Transformer block: attention, MLP, residuals, LayerNorm',
    kind: 'Concept',
    body: [
      'A <strong>block</strong> has two sub-layers. Attention lets tokens exchange information; the <strong>MLP</strong> (a dense layer 4 times wider, GELU, then back) works on each token on its own, and is where much of a model’s stored knowledge is thought to live. Each sub-layer is wrapped as <strong>x + f(LayerNorm(x))</strong>: a residual connection (CNNs lesson) plus normalisation.',
      'At width 64 with 8 heads: attention 16,640 parameters, MLP 33,088, two LayerNorms 256, total <strong>49,984</strong>. Two thirds of the block is the MLP, and that ratio holds in big models too. A block maps (2, 10, 64) to (2, 10, 64), so blocks can be stacked as deep as you like.',
      '<strong>LayerNorm</strong> rescales each token’s vector to mean 0 and spread 1, then applies a learned scale and shift. Putting it before each sub-layer (pre-norm, as GPT-2 and later models do) instead of after (post-norm, the 2017 original) makes deep stacks much more stable to train.',
    ],
    example: { title: 'Count the 49,984', steps: [
      'Attention: 4 × (64 × 64 + 64) = 16,640.',
      'MLP: 64 × 256 + 256 = 16,640, then 256 × 64 + 64 = 16,448; together 33,088.',
      'LayerNorm: 64 scales + 64 shifts = 128, twice = 256.',
      'Total <strong>49,984</strong>, about 12 × 64² = 49,152 plus biases.',
    ] },
    note: { title: 'In AI', text: 'Llama-style models change the details, not the plan: RMSNorm instead of LayerNorm, SwiGLU instead of GELU in the MLP, RoPE for positions, no biases. A rule worth memorising: one block has about 12·d² parameters.' },
    plain: [
      { term: 'LayerNorm', means: 'Normalises each token’s vector to mean 0 and spread 1, then rescales.', everyday: 'Converting every exam to the same scale before comparing.', ai: 'Keeps activations in range through deep stacks.' },
      { term: 'MLP (feed-forward) layer', means: 'Two dense layers applied to each token separately.', everyday: 'Each student thinking alone after the group discussion.', ai: 'About two thirds of a Transformer’s parameters.' },
      { term: 'pre-norm', means: 'Normalising the input of each sub-layer rather than its output.', everyday: 'Tuning the instrument before each song, not after.', ai: 'Standard since GPT-2; easier to train deep.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Attention', value: '16,640' },
      { label: 'MLP', value: '33,088' },
      { label: 'Block total', value: '49,984', hot: true },
      { label: 'Rule of thumb', value: '≈ 12·d²' },
    ],
    view: () => row(
      blockGraph(),
      col(codeBox(PY_BLOCK, 'python', 'block.py'), output(OUT_BLOCK, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Tiny GPT',
    title: 'A tiny GPT: two blocks, trained on characters',
    kind: 'Step',
    body: [
      'Put it together: token embeddings plus learned position embeddings, two blocks, a final LayerNorm, and an output layer that scores every character. The output layer <strong>shares its weights</strong> with the token embedding table (weight tying, as in GPT-2), so the model has <strong>105,088</strong> parameters.',
      'Training is next-token prediction on the same text as the RNN lesson’s character model. Each step takes 16 random windows of 32 characters; the targets are the same windows shifted by one, and thanks to the causal mask all 32 positions train at once. The loss falls from 2.676 (about log 14, guessing) to <strong>0.048</strong> in 200 steps.',
      'Generation is a loop: run the model, take the most likely next character, append it, run again. From “the d” it writes <strong>“the dog sat on the log. the cat sat”</strong>, the same as the LSTM did, now with the architecture that real LLMs use.',
    ],
    example: { title: 'Count the 105,088', steps: [
      'Token table 14 × 64 = 896; position table 64 × 64 = 4,096.',
      'Two blocks: 2 × 49,984 = 99,968.',
      'Final LayerNorm: 128. Output layer: shared with the token table, 0 extra.',
      '896 + 4,096 + 99,968 + 128 = <strong>105,088</strong>.',
    ] },
    note: { title: 'Watch out', text: 'Start values matter. With PyTorch’s default embedding values (spread 1) and a tied output layer, the first loss was 45.8 instead of 2.6, because the starting scores were huge. GPT-2 starts embeddings with spread 0.02, and so does this code.' },
    plain: [
      { term: 'weight tying', means: 'Using the same matrix for the input embedding and the output layer.', everyday: 'One dictionary used both to read words and to choose them.', ai: 'Saves V × d parameters; used in GPT-2.' },
      { term: 'context length', means: 'The most tokens the model reads at once.', everyday: 'How many pages fit on your desk.', ai: '64 here; 1,024 in GPT-2; 100,000 or more in current LLMs.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Blocks × width', value: '2 × 64' },
      { label: 'Parameters', value: '105,088' },
      { label: 'Loss', value: '2.676 → 0.048' },
      { label: 'From “the d”', value: '“…og sat on the log.”', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'where the 105,088 parameters are', cols: ['parameters'],
          rows: [['896'], ['4,096'], ['99,968'], ['128'], ['0 (tied)']], lead: (i) => ['token table', 'position table', '2 blocks', 'final LayerNorm', 'output layer'][i], rowTone: (i) => (i === 2 ? 'b' : '') }),
        callout('Prompt “the d” → “the dog sat on the log. the cat sat”', 'keep'),
      ),
      col(codeBox(PY_GPT, 'python', 'tiny_gpt.py'), output(OUT_GPT, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Sampling',
    title: 'Choosing the next token: temperature, top-k, sampling',
    kind: 'Step',
    body: [
      'The model outputs scores (logits) for every token; how you pick one changes the text a lot. <strong>Greedy</strong> takes the highest score every time: safe, but repetitive. <strong>Sampling</strong> draws a token at random according to the softmax probabilities: from logits (2, 1, 0.5, −1), 1,000 draws gave 611, 232, 112 and 45, close to the probabilities 0.609, 0.224, 0.136, 0.03.',
      '<strong>Temperature</strong> divides the logits before the softmax. At 0.5 the top token rises to 0.842 (more focused, more predictable); at 2.0 it falls to 0.434 (flatter, more varied, more mistakes). Temperature near 0 is greedy. <strong>Top-k</strong> keeps only the k best tokens and renormalises: with k = 2, the last two get exactly 0 and the first two become 0.731 and 0.269.',
      '<strong>Top-p</strong> (nucleus sampling) is similar but keeps the smallest set whose probabilities add up to p, say 0.9, so the number kept adapts to how sure the model is. These are the “temperature” and “top_p” settings in every LLM API.',
    ],
    example: { title: 'Temperature 0.5 by hand', steps: [
      'Logits ÷ 0.5 = (4, 2, 1, −2).',
      'e⁴ = 54.6, e² = 7.39, e¹ = 2.72, e⁻² = 0.14; total 64.8.',
      'Top token: 54.6 / 64.8 = <strong>0.842</strong>.',
      'At temperature 1 it was 0.609: lower temperature sharpens.',
    ] },
    note: { title: 'In AI', text: 'For extraction, classification or code, use low temperature (0 to 0.3) so answers are stable; for brainstorming or stories, higher (0.7 to 1). Even at temperature 0, API outputs can vary slightly between calls because of how batches run on the hardware.' },
    plain: [
      { term: 'temperature', means: 'A number that divides the logits: low sharpens, high flattens.', everyday: 'How adventurous a diner is when choosing from the menu.', ai: 'The most used generation setting in LLM APIs.' },
      { term: 'top-k / top-p', means: 'Sample only from the k most likely tokens, or from the smallest set covering probability p.', everyday: 'Only considering the dishes most people order.', ai: 'Cut off the long tail of unlikely, often wrong tokens.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Temperature 0.5', value: 'top 0.842' },
      { label: 'Temperature 2', value: 'top 0.434' },
      { label: 'Top-k 2', value: '0.731, 0.269, 0, 0', hot: true },
      { label: '1,000 samples', value: '611, 232, 112, 45' },
    ],
    view: () => row(
      table({ title: 'probabilities for logits (2, 1, 0.5, −1)', cols: ['token A', 'token B', 'token C', 'token D'],
        rows: [[0.842, 0.114, 0.042, 0.002], [0.609, 0.224, 0.136, 0.03], [0.434, 0.263, 0.205, 0.097], [0.731, 0.269, 0, 0]],
        lead: (i) => ['T = 0.5', 'T = 1', 'T = 2', 'top-k = 2'][i], cellTone: (i, j) => (j === 0 ? 'hot' : i === 3 && j >= 2 ? 'null' : '') }),
      col(codeBox(PY_SAMPLE, 'python', 'sampling.py'), output(OUT_SAMPLE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'In AI',
    title: 'GPT-2 small, counted, and what long contexts cost',
    kind: 'Why it matters',
    body: [
      'The tiny GPT scales straight up to a real one. GPT-2 small is the same Block at width 768 with 12 heads, 12 blocks deep, a 50,257-token vocabulary and 1,024 positions. One block has <strong>7,087,872</strong> parameters (12·d² + 13·d); twelve have 85,054,464; the two embedding tables 39,383,808. Total: <strong>124,439,808</strong>, the published “124M”, rebuilt from the code of this lesson.',
      'Attention’s weak spot is length: every token scores every other, so memory and compute grow with T². One head’s float32 score grid is 4 MB at 1,024 tokens, 256 MB at 8,192 and 65,536 MB (64 GB) at 131,072. <strong>FlashAttention</strong> computes the same result in tiles without ever storing the full grid, which is what makes 100,000-token contexts practical.',
      'Generation adds a second cost: to avoid recomputing the past, models keep every earlier token’s keys and values, the <strong>KV cache</strong>. For GPT-2 small at 1,024 tokens in 16-bit numbers that is 36 MB per sequence, and it grows with every token, layer and conversation served. Much LLM serving engineering is about this cache.',
    ],
    example: { title: 'One GPT-2 block, d = 768', steps: [
      'Attention 4 × (768² + 768) = 2,362,368.',
      'MLP 768 × 3,072 + 3,072 + 3,072 × 768 + 768 = 4,722,432.',
      'Two LayerNorms: 3,072.',
      'Total 7,087,872; × 12 blocks + embeddings + final LayerNorm = <strong>124,439,808</strong>.',
    ] },
    note: { title: 'In AI', text: 'Exercise 5 does the same count for GPT-2 medium (24 blocks, width 1,024). The next lessons, PyTorch and GPU Computing, cover how such models are trained and run efficiently.' },
    plain: [
      { term: 'quadratic cost', means: 'Work that grows with the square of the length: double the tokens, four times the work.', everyday: 'Introducing everyone at a party to everyone else.', ai: 'Why long-context attention needs tricks like FlashAttention.' },
      { term: 'KV cache', means: 'Stored keys and values of all earlier tokens, reused at each new step.', everyday: 'Keeping your notes so you do not reread the whole book for each new page.', ai: 'Speeds up generation; its memory limits how many users a GPU can serve.' },
    ],
    lines: part(11),
    facts: [
      { label: 'One block', value: '7,087,872' },
      { label: 'GPT-2 small', value: '124,439,808', hot: true },
      { label: 'Scores at 131k tokens', value: '64 GB per head' },
      { label: 'KV cache, 1,024 tokens', value: '36 MB' },
    ],
    view: () => row(
      col(
        table({ title: 'GPT-2 small, rebuilt from this lesson’s Block', cols: ['parameters'],
          rows: [['38,597,376'], ['786,432'], ['85,054,464'], ['1,536'], ['124,439,808']],
          lead: (i) => ['tokens 50,257 × 768', 'positions 1,024 × 768', '12 blocks × 7,087,872', 'final LayerNorm', 'total'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
        table({ title: 'one head’s score grid (float32)', cols: ['memory'], rows: [['4 MB'], ['256 MB'], ['65,536 MB']],
          lead: (i) => ['1,024 tokens', '8,192 tokens', '131,072 tokens'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      ),
      col(codeBox(PY_GPT2, 'python', 'gpt2_count.py'), output(OUT_GPT2, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Transformers',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2 and 7 come up in almost every ML interview: say the formula, say why √d, and walk through a block with its residuals and LayerNorms. Practise saying them aloud with the numbers from this lesson.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'A common follow-up is “what is the complexity of attention?”. Answer O(T²·d) time and O(T²) memory for the score grid, then name the fixes: FlashAttention for memory, the KV cache for generation, and sparse or linear attention for very long inputs.' },
    view: () => row(col(...TF_QA.slice(0, 5)), col(...TF_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper or in a notebook before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); the file runs on its own.',
      'Exercises 1, 3 and 4 are softmax sums you can do by hand. Exercises 2 and 5 use the 12·d² rule from steps 8 and 11, which is how interviewers expect you to size a model.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Retrain the tiny GPT of step 9 with 1 block, then with 4, and with 1 head instead of 4. Compare the loss at step 200 and the generated text. Then remove the position embedding and see what it writes.' },
    lines: part(12),
    view: () => row(
      col(...TF_PRACTICE_CARDS),
      col(
        codeBox(TF_PY_PRACTICE, 'python', 'practice.py'),
        output(TF_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
