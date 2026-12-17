// 07 · Transformer Architecture: the whole model, not just attention. The
// three families (encoder-only, decoder-only, encoder-decoder) and their
// masks, their training objectives (causal LM, masked LM, span corruption),
// an encoder and a decoder trained on the same fill-in task, which token to
// read for classification, the residual stream, post-norm against pre-norm
// and warmup, RMSNorm, GELU against SwiGLU, RoPE worked through, a
// Llama-style block written out, and real configs (Llama 3 8B, Llama 3.2 1B,
// BERT-base) turned into parameter counts. The Transformers lesson (06)
// covers attention by hand, Q/K/V, multi-head, the causal mask, positions,
// the basic block and a tiny GPT.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 on a
// 4-core CPU (run, not typed; timings and trained losses vary a little).
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_FAMILY = String.raw`# Three families, told apart by who may attend to whom
import torch
T = 5
everyone = torch.ones(T, T, dtype=torch.bool)       # row = query token, column = key token
causal = torch.tril(everyone)                       # token i sees tokens 0..i
def show(name, m):
    print(name)
    for r in m.int().tolist():
        print("   " + " ".join("x" if v else "." for v in r))
show("encoder-only (BERT): every token sees every token", everyone)
show("decoder-only (GPT, Llama): token i sees tokens 0..i", causal)
S, U = 4, 3                                         # 4 source tokens, 3 target tokens
show("encoder-decoder (T5), decoder self-attention: causal", torch.tril(torch.ones(U, U, dtype=torch.bool)))
show("encoder-decoder (T5), cross-attention: every target token sees all 4 source tokens",
     torch.ones(U, S, dtype=torch.bool))
print(f"visible pairs at T = {T}: encoder {int(everyone.sum())}, decoder {int(causal.sum())}")`;
const OUT_FAMILY = String.raw`encoder-only (BERT): every token sees every token
   x x x x x
   x x x x x
   x x x x x
   x x x x x
   x x x x x
decoder-only (GPT, Llama): token i sees tokens 0..i
   x . . . .
   x x . . .
   x x x . .
   x x x x .
   x x x x x
encoder-decoder (T5), decoder self-attention: causal
   x . .
   x x .
   x x x
encoder-decoder (T5), cross-attention: every target token sees all 4 source tokens
   x x x x
   x x x x
   x x x x
visible pairs at T = 5: encoder 25, decoder 15`;
const PY_OBJ = String.raw`# Three training objectives, made from one sentence
import random
random.seed(3)
words = "every token in a transformer looks at the other tokens through attention".split()

# Causal LM (GPT): input is the text, label is the same text moved one place left
print("causal LM   input :", " ".join(words[:-1]))
print("causal LM   labels:", " ".join(words[1:]))

# Masked LM (BERT): pick 15% of positions; of those 80% -> [MASK], 10% -> a random word, 10% unchanged
def mlm(ws, rate=0.15):
    inp, lab = list(ws), ["-"] * len(ws)            # "-" = no loss at this position
    for i, w in enumerate(ws):
        if random.random() < rate:
            lab[i] = w
            r = random.random()
            inp[i] = "[MASK]" if r < 0.8 else random.choice(ws) if r < 0.9 else w
    return inp, lab
inp, lab = mlm(words, rate=0.3)                     # 30% here so a short sentence shows a few
print("masked LM   input :", " ".join(inp))
print("masked LM   labels:", " ".join(lab))

# Span corruption (T5): drop whole spans, mark each with a sentinel; the target lists the spans
inp = words[:2] + ["<X>"] + words[4:8] + ["<Y>"] + words[10:]
tgt = ["<X>"] + words[2:4] + ["<Y>"] + words[8:10] + ["<Z>"]
print("span corr.  input :", " ".join(inp))
print("span corr.  target:", " ".join(tgt))

# How many positions give a training signal, on 100,000 tokens of the course text
toks = open("corpus.txt").read().split()[:100_000]
picked = sum(random.random() < 0.15 for _ in toks)
print(f"positions with a loss: causal LM {len(toks) - 1:,}, masked LM {picked:,} ({picked / len(toks):.1%})")`;
const OUT_OBJ = String.raw`causal LM   input : every token in a transformer looks at the other tokens through
causal LM   labels: token in a transformer looks at the other tokens through attention
masked LM   input : [MASK] token in a [MASK] looks [MASK] the other tokens through attention
masked LM   labels: every - - - transformer - at - - - - -
span corr.  input : every token <X> transformer looks at the <Y> through attention
span corr.  target: <X> in a <Y> other tokens <Z>
positions with a loss: causal LM 99,999, masked LM 15,003 (15.0%)`;
const PY_BIDIR = String.raw`# Same network, two masks: fill in a hidden digit of a palindrome
import time, torch.nn as nn
torch.set_num_threads(4)
MASK = 10                                           # token 10 = [MASK]; digits are 0..9

class Tiny(nn.Module):                              # 2 pre-norm blocks, width 64, 4 heads
    def __init__(self, causal, T=12, d=64, classes=10):
        super().__init__()
        self.causal, self.T = causal, T
        self.emb, self.pos = nn.Embedding(11, d), nn.Embedding(T, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d, classes)
    def forward(self, x):                           # (batch, T) -> (batch, T, d)
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        m = nn.Transformer.generate_square_subsequent_mask(x.shape[1]) if self.causal else None
        return self.blocks(h, mask=m, is_causal=self.causal)

def palindromes(n):                                 # 6 random digits, then the same 6 reversed
    half = torch.randint(0, 10, (n, 6))
    seq = torch.cat([half, half.flip(1)], 1)
    where = torch.randint(0, 12, (n,))
    x = seq.clone(); x[torch.arange(n), where] = MASK
    return x, seq[torch.arange(n), where], where

def fit(model, data, steps=600, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr)
    for _ in range(steps):
        x, y, w = data(256)
        h = model(x)[torch.arange(len(x)), w]       # the vector at the hidden position
        loss = nn.functional.cross_entropy(model.head(h), y)
        opt.zero_grad(); loss.backward(); opt.step()

torch.manual_seed(0)
x, y, w = palindromes(4000)
for name, causal in (("encoder (sees both sides)", False), ("decoder (sees only the left)", True)):
    torch.manual_seed(1)
    model = Tiny(causal); t = time.time(); fit(model, palindromes)
    with torch.no_grad():
        right = model.head(model(x)[torch.arange(len(x)), w]).argmax(-1) == y
    first, second = right[w < 6].float().mean(), right[w >= 6].float().mean()
    print(f"{name}: {sum(p.numel() for p in model.parameters()):,} params, {time.time() - t:.0f} s")
    print(f"   hidden digit in first half (its twin is to the right): {first:.1%} right")
    print(f"   hidden digit in second half (its twin is to the left): {second:.1%} right")`;
const OUT_BIDIR = String.raw`encoder (sees both sides): 69,066 params, 14 s
   hidden digit in first half (its twin is to the right): 100.0% right
   hidden digit in second half (its twin is to the left): 100.0% right
decoder (sees only the left): 69,066 params, 11 s
   hidden digit in first half (its twin is to the right): 9.4% right
   hidden digit in second half (its twin is to the left): 100.0% right`;
const PY_POOL = String.raw`# Using a model for classification: which token's vector do you read?
def sevens(n):                                      # label: is there a 7 in the last 4 of 12 digits?
    x = torch.randint(0, 10, (n, 12))
    return x, (x[:, 8:] == 7).any(1).long()

POOL = {"first token": lambda h: h[:, 0], "mean of all": lambda h: h.mean(1), "last token": lambda h: h[:, -1]}

def fit_cls(model, pool, steps=400):
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(steps):
        x, y = sevens(256)
        loss = nn.functional.cross_entropy(model.head(pool(model(x))), y)
        opt.zero_grad(); loss.backward(); opt.step()

torch.manual_seed(0)
x, y = sevens(4000)
print(f"share of positives: {y.float().mean():.1%} (always answering no scores {1 - y.float().mean():.1%})")
for name, causal in (("encoder", False), ("decoder", True)):
    for pname, pool in POOL.items():
        torch.manual_seed(1)
        model = Tiny(causal, classes=2); fit_cls(model, pool)
        with torch.no_grad():
            acc = (model.head(pool(model(x))).argmax(-1) == y).float().mean()
        print(f"{name}, {pname:<11}: {acc:.1%}")`;
const OUT_POOL = String.raw`share of positives: 34.5% (always answering no scores 65.5%)
encoder, first token: 100.0%
encoder, mean of all: 100.0%
encoder, last token : 100.0%
decoder, first token: 65.5%
decoder, mean of all: 100.0%
decoder, last token : 100.0%`;
const PY_RESID = String.raw`# The residual stream: each block adds to x instead of replacing it
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, d=64, heads=4, residual=True, pre=True, norm=nn.LayerNorm, ffn=None):
        super().__init__()
        self.residual, self.pre, self.heads = residual, pre, heads
        self.n1, self.n2 = norm(d), norm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = ffn(d) if ffn else nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def attn(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
    def forward(self, x):
        for f, n in ((self.attn, self.n1), (self.ffn, self.n2)):
            if self.pre:   x = x + f(n(x)) if self.residual else f(n(x))   # pre-norm: x + f(norm(x))
            else:          x = n(x + f(x))                                  # post-norm: norm(x + f(x))
        return x

def repeats(n):                                     # 6 random digits, then the same 6 again
    half = torch.randint(0, 10, (n, 6)); s = torch.cat([half, half], 1)
    return s[:, :-1], s[:, 1:]                      # predict the next digit at every position

class LM(nn.Module):                                # a small causal LM made of depth Blocks
    def __init__(self, depth, **kw):
        super().__init__()
        self.emb, self.pos = nn.Embedding(10, 64), nn.Embedding(11, 64)
        self.blocks = nn.Sequential(*[Block(**kw) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 10))
    def forward(self, x):
        return self.out(self.blocks(self.emb(x) + self.pos(torch.arange(x.shape[1]))))

def train_lm(model, steps=300, lr=1e-3, warmup=0):  # returns the final loss on the repeated half
    opt = torch.optim.AdamW(model.parameters(), lr)
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (s + 1) / warmup) if warmup else lr
        x, y = repeats(128)
        loss = F.cross_entropy(model(x)[:, 5:].reshape(-1, 10), y[:, 5:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

print("guessing 1 of 10 digits gives a loss of ln 10 = 2.303")
for residual in (True, False):
    torch.manual_seed(0)
    print(f"12 blocks, residual={residual!s:<5}: loss after 300 steps {train_lm(LM(12, residual=residual)):.3f}")

torch.manual_seed(0)                                # what each block writes into the stream
blocks, x = nn.Sequential(*[Block() for _ in range(24)]), torch.randn(16, 32, 64)
with torch.no_grad():
    sizes = [x.norm(dim=-1).mean().item()]
    for b in blocks:
        x = b(x); sizes.append(x.norm(dim=-1).mean().item())
print("size of each token's vector after blocks 0, 6, 12, 18, 24:", ", ".join(f"{s:.1f}" for s in sizes[::6]))`;
const OUT_RESID = String.raw`guessing 1 of 10 digits gives a loss of ln 10 = 2.303
12 blocks, residual=True : loss after 300 steps 0.002
12 blocks, residual=False: loss after 300 steps 2.273
size of each token's vector after blocks 0, 6, 12, 18, 24: 7.9, 9.4, 10.9, 11.9, 13.5`;
const PY_NORM = String.raw`# Where the norm goes: post-norm (2017) vs pre-norm (GPT-2 on), then RMSNorm
for pre, lr, warmup in ((True, 3e-3, 0), (False, 3e-3, 0), (False, 3e-3, 150), (True, 1e-2, 0)):
    torch.manual_seed(0)
    loss = train_lm(LM(24, pre=pre), lr=lr, warmup=warmup)
    print(f"24 blocks, {'pre-norm ' if pre else 'post-norm'}, lr {lr:g}, warmup {warmup:>3} steps: loss {loss:.3f}")

# RMSNorm: LayerNorm without the mean
x = torch.tensor([[2.0, 4.0, 6.0, 8.0]])
ln, rms = nn.LayerNorm(4), nn.RMSNorm(4)
print("x          ", x.tolist()[0])
print("LayerNorm  ", [round(v, 3) for v in ln(x).tolist()[0]], " subtract mean 5, divide by spread 2.236")
print("RMSNorm    ", [round(v, 3) for v in rms(x).tolist()[0]], " divide by root-mean-square 5.477")
print("by hand    ", [round(v, 3) for v in (x / x.pow(2).mean().sqrt()).tolist()[0]])
print(f"learned numbers at width 4,096: LayerNorm {sum(p.numel() for p in nn.LayerNorm(4096).parameters()):,}, "
      f"RMSNorm {sum(p.numel() for p in nn.RMSNorm(4096).parameters()):,}")
big = torch.randn(32, 512, 4096)
for name, f in (("LayerNorm", nn.LayerNorm(4096)), ("RMSNorm", nn.RMSNorm(4096))):
    with torch.no_grad():
        f(big); t = time.time()
        for _ in range(10): f(big)
    print(f"{name:<9} on (32, 512, 4096): {(time.time() - t) / 10 * 1000:.0f} ms")`;
const OUT_NORM = String.raw`24 blocks, pre-norm , lr 0.003, warmup   0 steps: loss 0.001
24 blocks, post-norm, lr 0.003, warmup   0 steps: loss 2.301
24 blocks, post-norm, lr 0.003, warmup 150 steps: loss 0.001
24 blocks, pre-norm , lr 0.01, warmup   0 steps: loss 0.000
x           [2.0, 4.0, 6.0, 8.0]
LayerNorm   [-1.342, -0.447, 0.447, 1.342]  subtract mean 5, divide by spread 2.236
RMSNorm     [0.365, 0.73, 1.095, 1.461]  divide by root-mean-square 5.477
by hand     [0.365, 0.73, 1.095, 1.461]
learned numbers at width 4,096: LayerNorm 8,192, RMSNorm 4,096
LayerNorm on (32, 512, 4096): 60 ms
RMSNorm   on (32, 512, 4096): 167 ms`;
const PY_FFN = String.raw`# The feed-forward layer: GELU (GPT-2, BERT) vs SwiGLU (Llama, Mistral, Qwen)
z = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
for name, f in (("ReLU", F.relu), ("GELU", F.gelu), ("SiLU", F.silu)):
    print(f"{name:<5}", " ".join(f"{v:6.2f}" for v in f(z)))

class GeluMLP(nn.Module):                           # d -> 4d -> d
    def __init__(self, d):
        super().__init__(); self.a, self.b = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)
    def forward(self, x): return self.b(F.gelu(self.a(x)))

class SwiGLU(nn.Module):                            # two d -> h maps, one gates the other, then h -> d
    def __init__(self, d):
        super().__init__(); h = int(8 * d / 3)      # 8/3·d keeps the parameter count equal to the 4d MLP
        self.gate, self.up, self.down = (nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False))
    def forward(self, x): return self.down(F.silu(self.gate(x)) * self.up(x))

for cls in (GeluMLP, SwiGLU):
    print(f"{cls.__name__:<8} at d = 768: {sum(p.numel() for p in cls(768).parameters()):,} params")

text = open("corpus.txt").read()[:300_000]          # a small character-level LM on the course text
chars = sorted(set(text)); ids = torch.tensor([chars.index(c) for c in text])
def chunks(n, T=64):
    i = torch.randint(0, len(ids) - T - 1, (n,))
    return torch.stack([ids[j:j + T] for j in i]), torch.stack([ids[j + 1:j + T + 1] for j in i])
class CharLM(nn.Module):
    def __init__(self, ffn):
        super().__init__()
        self.emb, self.pos = nn.Embedding(len(chars), 64), nn.Embedding(64, 64)
        self.blocks = nn.Sequential(*[Block(ffn=ffn) for _ in range(2)])
        self.out = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, len(chars)))
    def forward(self, x): return self.out(self.blocks(self.emb(x) + self.pos(torch.arange(x.shape[1]))))
for ffn in (GeluMLP, SwiGLU):
    losses = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed); m = CharLM(ffn); opt = torch.optim.AdamW(m.parameters(), 3e-3)
        for _ in range(500):
            x, y = chunks(64)
            loss = F.cross_entropy(m(x).reshape(-1, len(chars)), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        torch.manual_seed(99); x, y = chunks(512)
        with torch.no_grad(): losses.append(F.cross_entropy(m(x).reshape(-1, len(chars)), y.reshape(-1)).item())
    print(f"{ffn.__name__:<8} char LM, 500 steps, 3 seeds: loss " + ", ".join(f"{l:.3f}" for l in losses))`;
const OUT_FFN = String.raw`ReLU    0.00   0.00   0.00   0.00   0.50   1.00   2.00
GELU   -0.05  -0.16  -0.15   0.00   0.35   0.84   1.95
SiLU   -0.24  -0.27  -0.19   0.00   0.31   0.73   1.76
GeluMLP  at d = 768: 4,718,592 params
SwiGLU   at d = 768: 4,718,592 params
GeluMLP  char LM, 500 steps, 3 seeds: loss 1.952, 1.979, 1.945
SwiGLU   char LM, 500 steps, 3 seeds: loss 1.873, 1.906, 1.870`;
const PY_ROPE = String.raw`# RoPE: rotate queries and keys by an angle that grows with position
def rope(x, pos, base=10_000.0):                    # x: (..., d), pos: position of each row
    d = x.shape[-1]
    freq = base ** (-torch.arange(0, d, 2) / d)     # one speed per pair of numbers: 1, 0.75, ..., 0.0001
    ang = pos[:, None].float() * freq               # (T, d/2) angles
    a, b = x[..., 0::2], x[..., 1::2]               # split into pairs (a, b)
    out = torch.empty_like(x)
    out[..., 0::2] = a * ang.cos() - b * ang.sin()  # rotate each pair like a point on a circle
    out[..., 1::2] = a * ang.sin() + b * ang.cos()
    return out

torch.manual_seed(0)
q, k = torch.randn(64), torch.randn(64)
def score(m, n):                                    # query at position m, key at position n
    return (rope(q[None], torch.tensor([m])) @ rope(k[None], torch.tensor([n])).T).item()
print(f"query at 3, key at 1: {score(3, 1):.4f}")
print(f"query at 13, key at 11: {score(13, 11):.4f}   (same distance, same score)")
print(f"query at 1003, key at 1001: {score(1003, 1001):.4f}")
print(f"query at 3, key at 2: {score(3, 2):.4f}   (different distance, different score)")
print(f"length before {q.norm():.4f}, after rotating to position 500 {rope(q[None], torch.tensor([500])).norm():.4f}")

freq = 10_000.0 ** (-torch.arange(0, 64, 2) / 64)
print("tokens per full turn, pairs 0, 8, 16, 24, 31:", ", ".join(f"{2 * torch.pi / f:,.0f}" for f in freq[[0, 8, 16, 24, 31]]))
v = torch.ones(64)                                  # the same vector as query and key, moved apart
sim = [(rope(v[None], torch.tensor([0])) @ rope(v[None], torch.tensor([t])).T).item() for t in (0, 1, 4, 16, 64, 256)]
print("score of a vector with itself at distance 0, 1, 4, 16, 64, 256:", ", ".join(f"{s:.1f}" for s in sim))`;
const OUT_ROPE = String.raw`query at 3, key at 1: -10.1427
query at 13, key at 11: -10.1427   (same distance, same score)
query at 1003, key at 1001: -10.1427
query at 3, key at 2: -11.4563   (different distance, different score)
length before 8.3705, after rotating to position 500 8.3705
tokens per full turn, pairs 0, 8, 16, 24, 31: 6, 63, 628, 6,283, 47,117
score of a vector with itself at distance 0, 1, 4, 16, 64, 256: 64.0, 61.8, 47.9, 38.7, 27.8, 22.6`;
const PY_BLOCK = String.raw`# A modern decoder block in the Llama style: RMSNorm, RoPE, grouped-query attention, SwiGLU, no biases
class LlamaBlock(nn.Module):
    def __init__(self, d=256, heads=8, kv_heads=2, hidden=688):
        super().__init__()
        self.h, self.kv, self.hd = heads, kv_heads, d // heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kv_heads * self.hd, bias=False)    # only 2 key heads ...
        self.wv = nn.Linear(d, kv_heads * self.hd, bias=False)    # ... and 2 value heads, shared by 8 query heads
        self.wo = nn.Linear(d, d, bias=False)
        self.gate, self.up = nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
    def forward(self, x):
        B, T, D = x.shape
        h, pos = self.n1(x), torch.arange(T)
        q = rope(self.wq(h).view(B, T, self.h, self.hd).transpose(1, 2), pos)
        k = rope(self.wk(h).view(B, T, self.kv, self.hd).transpose(1, 2), pos)
        v = self.wv(h).view(B, T, self.kv, self.hd).transpose(1, 2)
        k, v = k.repeat_interleave(self.h // self.kv, 1), v.repeat_interleave(self.h // self.kv, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(a.transpose(1, 2).reshape(B, T, D))      # residual 1
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))  # residual 2: SwiGLU feed-forward

blk = LlamaBlock()
x = torch.randn(2, 10, 256)
print("in", tuple(x.shape), "-> out", tuple(blk(x).shape))
for name, m in (("attention q, o", [blk.wq, blk.wo]), ("attention k, v", [blk.wk, blk.wv]),
                ("SwiGLU gate, up, down", [blk.gate, blk.up, blk.down]), ("two RMSNorms", [blk.n1, blk.n2])):
    print(f"  {name:<22} {sum(p.numel() for mod in m for p in mod.parameters()):>8,}")
total = sum(p.numel() for p in blk.parameters())
print(f"  total {total:,}; formula 2d² + 2·d·(kv·hd) + 3·d·hidden + 2d = {2*256**2 + 2*256*64 + 3*256*688 + 2*256:,}")
gpt = Block(d=256, heads=8)                         # the GPT-2-style block from step 5, same width
print(f"GPT-2-style block at width 256: {sum(p.numel() for p in gpt.parameters()):,} params")`;
const OUT_BLOCK = String.raw`in (2, 10, 256) -> out (2, 10, 256)
  attention q, o          131,072
  attention k, v           32,768
  SwiGLU gate, up, down   528,384
  two RMSNorms                512
  total 692,736; formula 2d² + 2·d·(kv·hd) + 3·d·hidden + 2d = 692,736
GPT-2-style block at width 256: 789,760 params`;
const PY_CONFIG = String.raw`# Reading a real config.json: count the parameters from the numbers alone
llama3_8b = dict(hidden_size=4096, intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32,
                 num_key_value_heads=8, vocab_size=128256, tie_word_embeddings=False, rope_theta=500000.0,
                 max_position_embeddings=8192, hidden_act="silu", rms_norm_eps=1e-05)
llama32_1b = dict(llama3_8b, hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
                  num_key_value_heads=8, tie_word_embeddings=True)

def llama_params(c):
    d, L, hd = c["hidden_size"], c["num_hidden_layers"], c["hidden_size"] // c["num_attention_heads"]
    kv = c["num_key_value_heads"] * hd
    attn = 2 * d * d + 2 * d * kv                   # q and o are d x d; k and v are d x kv
    mlp = 3 * d * c["intermediate_size"]            # SwiGLU: gate, up, down
    emb = c["vocab_size"] * d * (1 if c["tie_word_embeddings"] else 2)   # input table (+ output head)
    total = L * (attn + mlp + 2 * d) + emb + d      # + final RMSNorm
    return total, L * attn, L * mlp, emb

for name, c in (("Llama 3 8B", llama3_8b), ("Llama 3.2 1B", llama32_1b)):
    t, a, m, e = llama_params(c)
    print(f"{name}: {t:,} params = attention {a / t:.0%}, MLP {m / t:.0%}, embeddings {e / t:.0%}")
    print(f"   head size {c['hidden_size'] // c['num_attention_heads']}, {c['num_attention_heads']} query heads share "
          f"{c['num_key_value_heads']} key/value heads, KV cache {2 * c['num_hidden_layers'] * c['num_key_value_heads'] * (c["hidden_size"] // c["num_attention_heads"]) * 2 / 1024:.0f} KiB per token in bf16")

bert_base = dict(vocab_size=30522, hidden_size=768, num_hidden_layers=12, intermediate_size=3072,
                 max_position_embeddings=512, type_vocab_size=2)
def bert_params(c):
    d, L, f = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"]
    emb = (c["vocab_size"] + c["max_position_embeddings"] + c["type_vocab_size"]) * d + 2 * d   # + LayerNorm
    layer = 4 * (d * d + d) + (d * f + f) + (f * d + d) + 2 * 2 * d                           # with biases
    return emb + L * layer + d * d + d                                                        # + pooler
print(f"BERT-base: {bert_params(bert_base):,} params")`;
const OUT_CONFIG = String.raw`Llama 3 8B: 8,030,261,248 params = attention 17%, MLP 70%, embeddings 13%
   head size 128, 32 query heads share 8 key/value heads, KV cache 128 KiB per token in bf16
Llama 3.2 1B: 1,235,814,400 params = attention 14%, MLP 65%, embeddings 21%
   head size 64, 32 query heads share 8 key/value heads, KV cache 32 KiB per token in bf16
BERT-base: 109,482,240 params`;
const TFA_PY_PRACTICE = String.raw`import numpy as np

# P1. Visible query-key pairs: encoder (all) vs decoder (causal)
for T in (6, 1000):
    print(f"P1. T = {T}: encoder {T * T:,} pairs, decoder {T * (T + 1) // 2:,} pairs")

# P2. Masked LM on 2,000 tokens at 15%, split 80/10/10; causal LM for comparison
picked = int(2000 * 0.15)
print(f"P2. predicted {picked}: [MASK] {int(picked * 0.8)}, random word {int(picked * 0.1)}, unchanged {int(picked * 0.1)}; causal LM predicts {2000 - 1:,}")

# P3. SwiGLU width that matches a 4d GELU MLP at d = 4,096, rounded up to a multiple of 256
d = 4096
h = 8 * d / 3
h256 = int(np.ceil(h / 256) * 256)
print(f"P3. 8/3·d = {h:,.1f} -> {h256:,}; SwiGLU {3 * d * h256:,} params vs GELU MLP {2 * d * 4 * d:,}")

# P4. RoPE angles at position 3, d = 8, base 10,000; rotate the pair (1, 0) by the first angle
speeds = 10_000.0 ** (-np.arange(0, 8, 2) / 8)
ang = 3 * speeds
print("P4. speeds", np.round(speeds, 4).tolist(), "angles", np.round(ang, 4).tolist(),
      "pair 0 -> (%.3f, %.3f)" % (np.cos(ang[0]), np.sin(ang[0])))

# P5. Parameters and KV cache from a config (Llama 3.2 1B shape, tied embeddings)
d, L, heads, kv_heads, inter, vocab = 2048, 16, 32, 8, 8192, 128256
hd = d // heads
attn = 2 * d * d + 2 * d * kv_heads * hd
total = L * (attn + 3 * d * inter + 2 * d) + vocab * d + d
kv_bytes = 2 * L * kv_heads * hd * 2                # keys and values, every layer, bf16
print(f"P5. {total:,} params; KV cache {kv_bytes // 1024} KiB per token, {kv_bytes * 8192 / 2**20:.0f} MiB for 8,192 tokens")`;
const TFA_OUT_PRACTICE = String.raw`P1. T = 6: encoder 36 pairs, decoder 21 pairs
P1. T = 1000: encoder 1,000,000 pairs, decoder 500,500 pairs
P2. predicted 300: [MASK] 240, random word 30, unchanged 30; causal LM predicts 1,999
P3. 8/3·d = 10,922.7 -> 11,008; SwiGLU 135,266,304 params vs GELU MLP 134,217,728
P4. speeds [1.0, 0.1, 0.01, 0.001] angles [3.0, 0.3, 0.03, 0.003] pair 0 -> (-0.990, 0.141)
P5. 1,235,814,400 params; KV cache 32 KiB per token, 256 MiB for 8,192 tokens`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['three families and their masks', PY_FAMILY],
  ['training objectives', PY_OBJ],
  ['encoder vs decoder on a fill-in task', PY_BIDIR],
  ['pooling for classification', PY_POOL],
  ['the residual stream', PY_RESID],
  ['pre-norm, post-norm and RMSNorm', PY_NORM],
  ['GELU vs SwiGLU', PY_FFN],
  ['RoPE', PY_ROPE],
  ['a Llama-style block', PY_BLOCK],
  ['reading a config', PY_CONFIG],
  ['practice: solutions', TFA_PY_PRACTICE],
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

const TFA_QA = [
  card('1. Encoder-only, decoder-only, encoder-decoder: what is the difference?', 'Who may attend to whom. Encoder-only (BERT): every token sees every token, good for understanding (classification, embeddings, NER). Decoder-only (GPT, Llama): token i sees 0..i, good for generation. Encoder-decoder (T5, Whisper): a bidirectional encoder plus a causal decoder with cross-attention, good for input-to-output tasks such as translation (steps 1 and 3).'),
  card('2. Why are most LLMs decoder-only?', 'One simple objective (predict the next token) trains on every position, so 99,999 of 100,000 tokens give a loss versus about 15% for masked LM (step 2). The same model generates any text, so every task becomes text in, text out, and it scales cleanly. Encoders are still the better tool for cheap classification and embeddings.'),
  card('3. Explain masked LM and the 80/10/10 rule.', 'Pick 15% of tokens; replace 80% of those with [MASK], 10% with a random token, keep 10% unchanged; the loss is only on the picked tokens. The random and unchanged cases stop the model relying on seeing [MASK], which never appears when it is used later (step 2, practice 2).'),
  card('4. What is span corruption?', 'T5’s objective: drop whole spans of the input, put a sentinel (<X>, <Y>) in each gap, and train the decoder to write out the missing spans after their sentinels. It suits an encoder-decoder and teaches filling in several tokens at once (step 2).'),
  card('5. Pre-norm vs post-norm?', 'Post-norm (2017) puts LayerNorm after the residual add: norm(x + f(x)). Pre-norm (GPT-2 on) puts it inside: x + f(norm(x)), leaving a clean path for x. With 24 blocks at learning rate 3e-3, post-norm stayed at guessing (loss 2.301) unless I added 150 warmup steps; pre-norm trained even at 1e-2 with no warmup (step 6).'),
  card('6. What is the residual stream?', 'The running vector x that every block reads from and adds to; nothing replaces it. Attention moves information between positions, the MLP processes it in place. It gives gradients a direct path: 12 blocks without residuals stayed at guessing (loss 2.273), with them reached 0.002 (step 5).'),
  card('7. RMSNorm vs LayerNorm?', 'RMSNorm only divides by the root-mean-square; it does not subtract the mean and has no bias, so it has d learned numbers instead of 2d and does a little less work. Quality is about the same, which is why Llama, Mistral and Qwen use it (step 6).'),
  card('8. What is SwiGLU and why 8/3·d?', 'A gated feed-forward layer: down(SiLU(gate(x)) × up(x)). It has three matrices instead of two, so the hidden width is cut from 4d to 8/3·d to keep the same parameters; Llama rounds it (11,008 at d = 4,096). On a small character model of the course text it reached a loss of 1.87 to 1.91 against 1.95 to 1.98 for GELU, in all three seeds (step 7).'),
  card('9. How does RoPE work, and why is it popular?', 'It rotates each pair of numbers in q and k by position × a speed (speeds from 1 down to 1/10,000). Rotations keep length, and the score then depends only on the distance between tokens: positions (3, 1), (13, 11) and (1003, 1001) gave the same score. Nothing is added to the embeddings, and raising the base (500,000 in Llama 3) helps longer contexts (step 8).'),
  card('10. How do you estimate a model’s size from its config?', 'Per layer: attention 2d² + 2·d·(kv heads × head size), SwiGLU MLP 3·d·intermediate, two norms 2d; times layers; plus vocab × d for the embeddings (twice if not tied). Llama 3 8B comes to 8,030,261,248, of which the MLP is 70% (step 10, practice 5).'),
];

const TFA_PRACTICE_CARDS = [
  card('P1. Masks', 'How many query-key pairs can attend at T = 6 in an encoder and in a decoder? At T = 1,000?'),
  card('P2. Masked LM', 'A 2,000-token text, 15% picked, split 80/10/10. How many become [MASK], a random word, or stay? How many positions does causal LM train on?'),
  card('P3. SwiGLU width', 'At d = 4,096, what hidden width keeps SwiGLU the same size as a 4d GELU MLP? Round up to a multiple of 256 and count both.'),
  card('P4. RoPE angles', 'd = 8, base 10,000. What are the four speeds, the angles at position 3, and where does the pair (1, 0) go with the first angle?'),
  card('P5. Size from config', 'd 2,048, 16 layers, 32 heads, 8 KV heads, intermediate 8,192, vocab 128,256, tied embeddings. Parameters? KV cache per token and for 8,192 tokens in bf16?'),
  card('Check yourself', 'P1: 36 and 21; 1,000,000 and 500,500. P2: 240, 30, 30; 1,999. P3: 10,922.7 → 11,008; 135,266,304 vs 134,217,728. P4: 1, 0.1, 0.01, 0.001; 3, 0.3, 0.03, 0.003; (−0.990, 0.141). P5: 1,235,814,400; 32 KiB and 256 MiB.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '07-transformer-architecture',
  code,
  factsTitle: 'Transformer architecture',
  factsFoot: 'Same block, three shapes: who may attend to whom, what the model is trained to predict, and the small design choices (norms, FFN, positions) that make it train well.',
  steps: [
  {
    label: 'Three families',
    title: 'Three families of Transformer, told apart by the mask',
    kind: 'Concept',
    body: [
      'Every Transformer is a stack of the same block (the Transformers lesson built one). What makes a model an <strong>encoder</strong>, a <strong>decoder</strong> or both is mostly one thing: which tokens each token may attend to. Draw it as a grid, rows are the token asking and columns the tokens it may look at.',
      '<strong>Encoder-only</strong> (BERT, RoBERTa, ModernBERT): every token sees every other token, 25 pairs at 5 tokens. <strong>Decoder-only</strong> (GPT, Llama, most chat models): token i sees only tokens 0 to i, 15 pairs at 5 tokens, so it can generate one token at a time. <strong>Encoder-decoder</strong> (the original 2017 model, T5, BART, Whisper): a full-view encoder reads the input, and a causal decoder writes the output while it <strong>cross-attends</strong> to every input token.',
      'The rule of thumb that follows: encoders are for understanding a text you already have (classification, named entities, search embeddings), decoders for writing new text, and encoder-decoders for turning one sequence into another (translation, speech to text, summaries).',
    ],
    example: { title: 'Pick a family', steps: [
      'Label support tickets fast and cheap: encoder (BERT-style).',
      'Chat, write code, answer anything: decoder (GPT, Llama).',
      'Speech to text, translation: encoder-decoder (Whisper, T5).',
      'Embeddings for search: usually an encoder.',
    ] },
    note: { title: 'In AI', text: 'Large decoder-only models now do most tasks through prompting, including classification. Encoders survive where cost and speed matter: a 110M-parameter BERT labels thousands of texts a second on one GPU.' },
    plain: [
      { term: 'encoder', means: 'A stack that reads the whole input at once, every token seeing every other.', everyday: 'Reading a whole sentence before you judge it.', ai: 'BERT, embedding models.' },
      { term: 'decoder', means: 'A stack where each token sees only earlier tokens.', everyday: 'Writing a sentence word by word.', ai: 'GPT, Llama, chat models.' },
      { term: 'cross-attention', means: 'Attention from the decoder’s tokens to the encoder’s tokens.', everyday: 'An interpreter glancing back at the speaker’s notes.', ai: 'T5, Whisper, the 2017 translator.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Encoder pairs, 5 tokens', value: '25' },
      { label: 'Decoder pairs, 5 tokens', value: '15' },
      { label: 'Cross-attention grid', value: '3 × 4' },
      { label: 'Most LLMs today', value: 'decoder-only', hot: true },
    ],
    view: () => row(
      table({ title: 'three families', cols: ['attention', 'examples', 'best at'],
        rows: [['all to all', 'BERT, RoBERTa', 'understanding'], ['each sees the past', 'GPT, Llama', 'generation'], ['both + cross', 'T5, BART, Whisper', 'input to output']],
        lead: (i) => ['encoder-only', 'decoder-only', 'encoder-decoder'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_FAMILY, 'python', 'families.py'), output(OUT_FAMILY, { title: 'Output', tone: (i) => (i === 20 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Objectives',
    title: 'What each family is trained to predict',
    kind: 'Concept',
    body: [
      '<strong>Causal language modelling</strong> (decoders): the labels are the input moved one place left, so every position predicts the next token. On 100,000 tokens of the course text that is <strong>99,999</strong> training signals from one pass.',
      '<strong>Masked language modelling</strong> (BERT): pick 15% of tokens, replace 80% of them with [MASK], 10% with a random word and leave 10% unchanged, then predict the originals. Only the picked positions count in the loss: <strong>15,003</strong> of 100,000 here. The 10% random and 10% unchanged cases exist because [MASK] never appears when the model is used later, so it must not learn to look only at [MASK] tokens.',
      '<strong>Span corruption</strong> (T5): cut out whole spans, leave a sentinel such as &lt;X&gt; in each gap, and train the decoder to write the missing spans after their sentinels. The input gets shorter and the model learns to fill in several words at once.',
    ],
    example: { title: 'One sentence, three objectives', steps: [
      'Causal: “every token in a” → predict “token in a transformer”.',
      'Masked: “[MASK] token in a [MASK] looks [MASK] …” → predict every, transformer, at.',
      'Span: “every token &lt;X&gt; transformer …” → “&lt;X&gt; in a &lt;Y&gt; other tokens &lt;Z&gt;”.',
      'Signals per 100,000 tokens: 99,999 vs about 15,000.',
    ] },
    note: { title: 'In AI', text: 'Causal LM is one reason decoders took over: every token trains the model, and the trained model can already generate. Instruction tuning and RLHF (the LLM lessons) are later stages on top of the same causal objective.' },
    plain: [
      { term: 'causal LM', means: 'Predict the next token from the ones before it.', everyday: 'Finishing someone’s sentence.', ai: 'GPT, Llama pre-training.' },
      { term: 'masked LM', means: 'Hide some tokens and predict them from both sides.', everyday: 'A fill-in-the-blanks exercise.', ai: 'BERT pre-training.' },
      { term: 'span corruption', means: 'Hide whole stretches and write them back out.', everyday: 'Restoring missing lines of a torn letter.', ai: 'T5 pre-training.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Causal LM signals', value: '99,999' },
      { label: 'Masked LM signals', value: '15,003', hot: true },
      { label: 'MLM split', value: '80 / 10 / 10' },
      { label: 'Masked share', value: '15%' },
    ],
    view: () => row(
      table({ title: 'training signals in 100,000 tokens', cols: ['positions with a loss', 'model'],
        rows: [['99,999', 'GPT, Llama'], ['15,003', 'BERT'], ['the dropped spans', 'T5']], lead: (i) => ['causal LM', 'masked LM', 'span corruption'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_OBJ, 'python', 'objectives.py'), output(OUT_OBJ, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Both sides',
    title: 'Same network, two masks: why encoders see more',
    kind: 'Step',
    body: [
      'To see the difference rather than take it on trust, train the same network twice: two pre-norm blocks, width 64, 69,066 parameters. The task is a <strong>palindrome</strong> of 12 digits (6 random digits, then the same 6 reversed) with one digit hidden. The hidden digit always has a twin on the other side.',
      'The <strong>encoder</strong> (no mask) gets <strong>100%</strong> wherever the digit is hidden. The <strong>decoder</strong> (causal mask) gets 100% when the twin is to its left, but only <strong>9.4%</strong> when the twin is to its right: it cannot see it, so it guesses (1 in 10). Same weights, same training; only the mask changed.',
      'This is the whole trade. A decoder pays for its ability to generate by never looking ahead, and that hurts tasks where the answer depends on what comes later in the text, such as tagging a word from the words after it.',
    ],
    example: { title: 'Hidden digit at position 2 of 12', steps: [
      'Its twin is at position 9.',
      'Encoder: position 2 attends to 9 and copies it.',
      'Decoder: position 2 sees 0 to 2 only.',
      'Result: 100% against 9.4%.',
    ] },
    note: { title: 'Watch out', text: 'A decoder can still classify a whole text well: the last token has seen everything (next step). The limit bites when each token needs its own label from context on both sides, as in named entity recognition.' },
    lines: part(3),
    facts: [
      { label: 'Parameters (both)', value: '69,066' },
      { label: 'Encoder, twin to the right', value: '100%' },
      { label: 'Decoder, twin to the right', value: '9.4%', hot: true },
      { label: 'Decoder, twin to the left', value: '100%' },
    ],
    view: () => row(
      table({ title: 'hidden digit right', cols: ['twin to the right', 'twin to the left'],
        rows: [['100.0%', '100.0%'], ['9.4%', '100.0%']], lead: (i) => ['encoder', 'decoder'][i], colTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_BIDIR, 'python', 'encoder_vs_decoder.py'), output(OUT_BIDIR, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Pooling',
    title: 'Using a Transformer to classify: which token do you read?',
    kind: 'Step',
    body: [
      'A Transformer gives one vector per token. To classify a whole text you <strong>pool</strong> them into one: read the first token (BERT puts a [CLS] token there), average them all, or read the last token.',
      'The test: does a 7 appear in the last 4 of 12 digits? 34.5% of sequences say yes, so always answering no scores 65.5%. The encoder gets <strong>100%</strong> with any pooling, because every token sees everything. The decoder gets 100% from the last token or the mean, but exactly <strong>65.5%</strong> from the first token: that token saw only itself, so the model learned to answer no every time.',
      'So with a decoder, read the <strong>last</strong> token. With padding on the right, that means the last <strong>real</strong> token, not the last pad, which is a common bug when people fine-tune a GPT-style model as a classifier.',
    ],
    example: { title: 'Pooling rules', steps: [
      'Encoder: [CLS] token or the mean; both see everything.',
      'Decoder: the last real token.',
      'Mean pooling: skip pads (use the attention mask).',
      'Check against “always the majority class” first.',
    ] },
    note: { title: 'In AI', text: 'Hugging Face’s GPT2ForSequenceClassification finds the last non-pad token using the pad token id; if the tokenizer has no pad token set, batching fails or reads the wrong position. Sentence-embedding models usually use mean pooling over real tokens.' },
    plain: [
      { term: 'pooling', means: 'Turning many token vectors into one.', everyday: 'Summing up a meeting in one line.', ai: '[CLS], mean, or last token.' },
      { term: '[CLS] token', means: 'A special first token whose vector stands for the whole text.', everyday: 'The headline of an article.', ai: 'BERT’s classification input.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Majority baseline', value: '65.5%' },
      { label: 'Encoder, any pooling', value: '100%' },
      { label: 'Decoder, first token', value: '65.5%', hot: true },
      { label: 'Decoder, last token', value: '100%' },
    ],
    view: () => row(
      table({ title: 'is there a 7 in the last 4 digits?', cols: ['first token', 'mean', 'last token'],
        rows: [['100.0%', '100.0%', '100.0%'], ['65.5%', '100.0%', '100.0%']], lead: (i) => ['encoder', 'decoder'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_POOL, 'python', 'pooling.py'), output(OUT_POOL, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Residual stream',
    title: 'The residual stream: every block adds, none replaces',
    kind: 'Concept',
    body: [
      'Inside a block, each sub-layer is written <strong>x = x + f(norm(x))</strong>. The running vector x is called the <strong>residual stream</strong>: every attention layer and every MLP reads from it and adds its result back. Attention moves information between positions; the MLP works on each position in place.',
      'Take the + away and each block must rebuild x from scratch. The test: predict the next digit of “6 random digits, then the same 6 again” with 12 blocks. With residuals the loss falls to <strong>0.002</strong> in 300 steps. Without them it stays at <strong>2.273</strong>, almost exactly ln 10 = 2.303, which is what guessing scores. Same blocks, same data.',
      'Because blocks only add, the stream grows as it goes: the average size of a token vector went 7.9, 9.4, 10.9, 11.9, 13.5 over 24 untrained blocks. That is one reason a final norm sits before the output layer, and why the norm inside each block matters (next step).',
    ],
    example: { title: 'Reading a block as additions', steps: [
      'x₀ = token embedding + position.',
      'x₁ = x₀ + attention(norm(x₀)).',
      'x₂ = x₁ + MLP(norm(x₁)).',
      'The output layer reads norm(x) after the last block.',
    ] },
    note: { title: 'In AI', text: 'Interpretability research (for example Anthropic’s circuits work) reads a model as layers writing to and reading from this shared stream. The residual path is also what lets gradients reach the first block of a 100-layer model.' },
    plain: [
      { term: 'residual connection', means: 'Adding a layer’s input to its output.', everyday: 'Editing a draft instead of rewriting it.', ai: 'Every Transformer sub-layer.' },
      { term: 'residual stream', means: 'The vector that runs through the whole stack, collecting every block’s additions.', everyday: 'A shared notebook each person adds a line to.', ai: 'What interpretability tools read.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Blocks', value: '12' },
      { label: 'With residuals', value: '0.002' },
      { label: 'Without residuals', value: '2.273', hot: true },
      { label: 'Guessing (ln 10)', value: '2.303' },
    ],
    view: () => row(
      table({ title: '12 blocks, 300 steps', cols: ['final loss'],
        rows: [['0.002'], ['2.273'], ['2.303']], lead: (i) => ['x + f(norm(x))', 'f(norm(x))', 'guessing'][i], rowTone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_RESID, 'python', 'residual_stream.py'), output(OUT_RESID, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Norms',
    title: 'Where the norm goes (pre vs post), and RMSNorm',
    kind: 'Step',
    body: [
      'The 2017 Transformer used <strong>post-norm</strong>: norm(x + f(x)). Since GPT-2 almost every model uses <strong>pre-norm</strong>: x + f(norm(x)), which leaves the residual path untouched. With 24 blocks and learning rate 0.003, pre-norm trained to a loss of <strong>0.001</strong>; post-norm stayed at <strong>2.301</strong>, guessing. Post-norm only trained once I added a 150-step <strong>warmup</strong> (the learning rate rising from 0 to 0.003), and pre-norm trained even at 0.01 with no warmup.',
      '<strong>RMSNorm</strong> is LayerNorm without the mean. LayerNorm turns [2, 4, 6, 8] into [−1.34, −0.45, 0.45, 1.34] (subtract 5, divide by 2.24); RMSNorm only divides by the root-mean-square 5.48, giving [0.37, 0.73, 1.10, 1.46]. It has one learned scale per feature and no shift: 4,096 numbers at width 4,096 instead of 8,192.',
      'RMSNorm is often called faster. In this PyTorch CPU build it was the opposite (167 ms against 60 ms) because LayerNorm has a fused kernel and RMSNorm here does not. The saving is real but small, and only shows when both are equally well implemented, as in GPU inference engines.',
    ],
    example: { title: '24 blocks, final loss', steps: [
      'Pre-norm, lr 0.003: 0.001.',
      'Post-norm, lr 0.003: 2.301 (did not train).',
      'Post-norm + 150 warmup steps: 0.001.',
      'Pre-norm, lr 0.01, no warmup: 0.000.',
    ] },
    note: { title: 'Watch out', text: 'Pre-norm is not free: the stream keeps growing (previous step), so pre-norm models need a final norm before the output layer, and very deep ones add tricks such as scaled initialisation. Warmup is still standard practice for both.' },
    plain: [
      { term: 'pre-norm / post-norm', means: 'Normalising inside the residual branch, or after the add.', everyday: 'Tidying each note before adding it, or tidying the whole page after.', ai: 'Pre-norm: GPT-2, Llama. Post-norm: 2017, original BERT.' },
      { term: 'warmup', means: 'Starting with a tiny learning rate and raising it over the first steps.', everyday: 'Easing into a run instead of sprinting.', ai: 'Standard in Transformer training.' },
      { term: 'RMSNorm', means: 'Divide by the root-mean-square; no mean, no shift.', everyday: 'Rescaling a recipe without changing its balance.', ai: 'Llama, Mistral, Qwen.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Pre-norm, lr 0.003', value: '0.001' },
      { label: 'Post-norm, lr 0.003', value: '2.301', hot: true },
      { label: 'Post-norm + warmup', value: '0.001' },
      { label: 'RMSNorm numbers, d 4,096', value: '4,096' },
    ],
    view: () => row(
      table({ title: '24 blocks, 300 steps', cols: ['lr', 'warmup', 'final loss'],
        rows: [['0.003', '0', '0.001'], ['0.003', '0', '2.301'], ['0.003', '150', '0.001'], ['0.01', '0', '0.000']],
        lead: (i) => ['pre-norm', 'post-norm', 'post-norm', 'pre-norm'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_NORM, 'python', 'norms.py'), output(OUT_NORM, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 0 ? 'keep' : i === 10 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Feed-forward',
    title: 'The feed-forward layer: GELU vs SwiGLU',
    kind: 'Step',
    body: [
      'About two thirds of a Transformer’s parameters sit in the feed-forward layer (FFN), the per-token MLP. GPT-2 and BERT use d → 4d → d with <strong>GELU</strong>, a smooth ReLU that lets small negative values through (−0.16 at −1). Llama, Mistral and Qwen use <strong>SwiGLU</strong>: two maps up from d, one passed through <strong>SiLU</strong> (x × sigmoid(x)) and used to <strong>gate</strong> the other by multiplying, then one map down.',
      'Three matrices instead of two would cost 50% more, so the hidden width drops from 4d to <strong>8/3·d</strong>. At d = 768 both versions have exactly <strong>4,718,592</strong> parameters. Llama rounds the width up to a hardware-friendly number: 11,008 at d = 4,096 (practice 3).',
      'Does the gate help? On a small character model of the course text (2 blocks, 500 steps), SwiGLU reached a loss of <strong>1.87 to 1.91</strong> against 1.95 to 1.98 for GELU, in all three seeds, at the same size. Shazeer’s 2020 paper found the same direction at scale; nobody has a full explanation, which is a fine thing to admit in an interview.',
    ],
    example: { title: 'SwiGLU in one line', steps: [
      'g = SiLU(x · W_gate)',
      'u = x · W_up',
      'out = (g × u) · W_down',
      'Width 8/3·d keeps it the same size as a 4d MLP.',
    ] },
    note: { title: 'In AI', text: 'When you read a config, intermediate_size is this hidden width: 14,336 for Llama 3 8B (3.5 × 4,096). With SwiGLU there are three matrices of d × intermediate_size per layer, not two.' },
    plain: [
      { term: 'FFN / MLP', means: 'The per-token two-layer network inside each block.', everyday: 'Each person thinking alone after a group discussion.', ai: 'Most of a model’s parameters.' },
      { term: 'GELU, SiLU', means: 'Smooth versions of ReLU that pass small negative values.', everyday: 'A dimmer switch instead of on/off.', ai: 'GELU: GPT-2, BERT. SiLU: Llama.' },
      { term: 'gating (GLU)', means: 'One branch multiplies another, deciding how much passes.', everyday: 'A tap controlling a flow.', ai: 'SwiGLU, GeGLU, LSTM gates.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Params at d 768 (both)', value: '4,718,592' },
      { label: 'SwiGLU hidden width', value: '8/3·d' },
      { label: 'GELU loss, 3 seeds', value: '1.95 to 1.98' },
      { label: 'SwiGLU loss, 3 seeds', value: '1.87 to 1.91', hot: true },
    ],
    view: () => row(
      table({ title: 'char LM, 500 steps, same size', cols: ['seed 0', 'seed 1', 'seed 2'],
        rows: [['1.952', '1.979', '1.945'], ['1.873', '1.906', '1.870']], lead: (i) => ['GELU MLP', 'SwiGLU'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_FFN, 'python', 'swiglu.py'), output(OUT_FFN, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'RoPE',
    title: 'RoPE: positions as rotations',
    kind: 'Step',
    body: [
      'The Transformers lesson added position vectors to the embeddings. <strong>RoPE</strong> (rotary position embedding) adds nothing. It splits each query and key into pairs of numbers and rotates each pair, like a point on a circle, by <strong>position × speed</strong>. The first pair turns 1 radian per token, later pairs slower and slower, down to 1/10,000 radian.',
      'Two properties make it work. A rotation keeps length (8.3705 before and after rotating to position 500). And the score between a rotated query and key depends only on how far apart they are: positions (3, 1), (13, 11) and (1003, 1001) all score <strong>−10.1427</strong>, while (3, 2) scores −11.4563. Attention sees <strong>relative</strong> position for free.',
      'The fast pairs repeat every 6 tokens and track word order nearby; the slowest repeat every 47,117 tokens and track long distances. The same vector scored against itself falls from 64.0 at distance 0 to 22.6 at 256: far tokens start with less pull. Raising the base stretches every wavelength, which is why Llama 3 uses 500,000 instead of 10,000 for longer contexts.',
    ],
    example: { title: 'Rotating one pair', steps: [
      'Pair (a, b), position 3, speed 1: angle 3 radians.',
      'a′ = a·cos 3 − b·sin 3, b′ = a·sin 3 + b·cos 3.',
      '(1, 0) → (−0.990, 0.141).',
      'Do this to q and k, never to v.',
    ] },
    note: { title: 'In AI', text: 'Context extension methods (position interpolation, NTK scaling, YaRN) all work by changing these rotation speeds so a model trained on, say, 8,000 tokens can read 128,000. rope_theta in a config is the base.' },
    plain: [
      { term: 'RoPE', means: 'Rotating pairs of numbers in q and k by an angle set by position.', everyday: 'Clock hands at different speeds telling the time.', ai: 'Llama, Mistral, Qwen, GPT-NeoX.' },
      { term: 'relative position', means: 'How far apart two tokens are, not where each sits.', everyday: '“Two seats to my left” instead of “seat 14”.', ai: 'What RoPE scores encode.' },
      { term: 'rope_theta (base)', means: 'Sets how slow the slowest rotation is.', everyday: 'The slowest hand on the clock.', ai: '10,000 (Llama 2), 500,000 (Llama 3).' },
    ],
    lines: part(8),
    facts: [
      { label: 'Score at (3, 1)', value: '−10.1427' },
      { label: 'Score at (1003, 1001)', value: '−10.1427', hot: true },
      { label: 'Length after rotating', value: 'unchanged' },
      { label: 'Slowest pair repeats every', value: '47,117 tokens' },
    ],
    view: () => row(
      table({ title: 'd = 64, base 10,000', cols: ['tokens per full turn'],
        rows: [['6'], ['63'], ['628'], ['6,283'], ['47,117']], lead: (i) => `pair ${[0, 8, 16, 24, 31][i]}` }),
      col(codeBox(PY_ROPE, 'python', 'rope.py'), output(OUT_ROPE, { title: 'Output', tone: (i) => (i < 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Modern block',
    title: 'A modern decoder block, written out (Llama style)',
    kind: 'Step',
    body: [
      'Put the pieces together and you have the block used by Llama, Mistral and Qwen: <strong>pre-norm with RMSNorm</strong>, attention with <strong>RoPE</strong> on q and k, <strong>grouped-query attention</strong> (8 query heads sharing 2 key/value heads), a <strong>SwiGLU</strong> FFN, and <strong>no biases</strong> anywhere. It maps (2, 10, 256) to (2, 10, 256), so blocks stack.',
      'At width 256 it has <strong>692,736</strong> parameters: q and o 131,072, k and v only 32,768 (a quarter, because of the shared heads), SwiGLU 528,384, norms 512. The formula 2d² + 2·d·(kv heads × head size) + 3·d·hidden + 2d gives exactly the same. The GPT-2-style block from step 5 at the same width has 789,760: the difference is mostly the smaller k and v.',
      'Compared with the 2017 block nothing big has changed: attention plus an MLP, each in a residual branch. Every change is one of the small fixes from the last four steps, each for stability, speed or a smaller KV cache.',
    ],
    example: { title: 'From GPT-2 to Llama, one swap at a time', steps: [
      'LayerNorm → RMSNorm.',
      'Learned positions → RoPE.',
      'GELU MLP → SwiGLU.',
      'Multi-head → grouped-query; biases removed.',
    ] },
    note: { title: 'In AI', text: 'Grouped-query attention mainly shrinks the KV cache during generation (the GPU Computing lesson worked through the memory). With 8 query heads and 2 KV heads the cache is 4 times smaller.' },
    plain: [
      { term: 'grouped-query attention', means: 'Several query heads share one key/value head.', everyday: 'Several people reading the same copy of a book.', ai: 'Llama 3, Mistral: smaller KV cache.' },
      { term: 'no bias', means: 'Linear layers with only a weight matrix.', everyday: 'A recipe with no fixed extra pinch.', ai: 'Fewer parameters, same quality at scale.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Llama-style block, d 256', value: '692,736' },
      { label: 'k and v together', value: '32,768' },
      { label: 'GPT-2-style block, d 256', value: '789,760' },
      { label: 'Formula matches', value: 'exactly', hot: true },
    ],
    view: () => row(
      table({ title: 'width 256, 8 query heads, 2 KV heads', cols: ['parameters'],
        rows: [['131,072'], ['32,768'], ['528,384'], ['512'], ['692,736']], lead: (i) => ['q, o', 'k, v', 'SwiGLU', 'RMSNorms', 'total'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_BLOCK, 'python', 'llama_block.py'), output(OUT_BLOCK, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Reading a config',
    title: 'Reading a real config.json',
    kind: 'Step',
    body: [
      'Every model on Hugging Face ships a <strong>config.json</strong>. Llama 3 8B’s says: hidden_size 4,096, intermediate_size 14,336, num_hidden_layers 32, num_attention_heads 32, num_key_value_heads 8, vocab_size 128,256, rope_theta 500,000, hidden_act silu. Those few numbers fix the whole model.',
      'With the formula from step 9: attention (2d² + 2·d·1,024) and SwiGLU (3·d·14,336) per layer, times 32, plus two 128,256 × 4,096 tables (input and output, not tied). Total: <strong>8,030,261,248</strong>, the published “8B”. The MLP is <strong>70%</strong> of it, attention 17%, embeddings 13%. The KV cache is 128 KiB per token in bf16.',
      'Smaller models change the balance. Llama 3.2 1B shares one table for input and output (tie_word_embeddings) and still spends <strong>21%</strong> on embeddings, because the vocabulary did not shrink. BERT-base, with biases, learned positions and a pooler, comes to 109,482,240, its familiar “110M”.',
    ],
    example: { title: 'Read these fields first', steps: [
      'hidden_size, num_hidden_layers: width and depth.',
      'num_attention_heads vs num_key_value_heads: GQA?',
      'intermediate_size, hidden_act: FFN size and type.',
      'vocab_size, tie_word_embeddings, rope_theta, max_position_embeddings.',
    ] },
    note: { title: 'In AI', text: 'Parameters × bytes per parameter is the first memory check: 8.03B × 2 bytes ≈ 16 GB in bf16 before any KV cache. The LLM lessons build on this for quantisation and serving.' },
    lines: part(10),
    facts: [
      { label: 'Llama 3 8B', value: '8,030,261,248', hot: true },
      { label: 'Its MLP share', value: '70%' },
      { label: 'Llama 3.2 1B', value: '1,235,814,400' },
      { label: 'BERT-base', value: '109,482,240' },
    ],
    view: () => row(
      col(
        table({ title: 'where the parameters go', cols: ['attention', 'MLP', 'embeddings'],
          rows: [['17%', '70%', '13%'], ['14%', '65%', '21%']], lead: (i) => ['Llama 3 8B', 'Llama 3.2 1B'][i], colTone: (i) => (i === 1 ? 'keep' : '') }),
        callout('Same block, three shapes: the mask picks the family, the objective trains it, and the small choices make it train.', 'hot'),
      ),
      col(codeBox(PY_CONFIG, 'python', 'read_config.py'), output(OUT_CONFIG, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Transformer architecture',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2 and 5 come up most: the three families, why LLMs are decoder-only, and pre-norm against post-norm. Be ready to count parameters from a config (practice 5); it shows you know where every matrix sits.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When you compare families, start from the mask (who may attend to whom), then the objective, then the jobs each is good at. Interviewers listen for that order.' },
    view: () => row(col(...TFA_QA.slice(0, 5)), col(...TFA_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only NumPy.',
      'Exercises 1, 3 and 4 are hand calculations; 5 is the config-reading question asked in LLM engineering interviews.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Give the decoder in step 3 a second pass: feed the sequence, then the sequence again, and read the hidden position in the second copy. Does it now reach 100% everywhere? That trick is how decoder-only embedding models recover both-sided context.' },
    lines: part(11),
    view: () => row(
      col(...TFA_PRACTICE_CARDS),
      col(
        codeBox(TFA_PY_PRACTICE, 'python', 'practice.py'),
        output(TFA_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
