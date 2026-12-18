// 08 · GPT Architecture: what is inside a GPT and how the parts work. GPT-1,
// GPT-2 and GPT-3 counted from their configs, one prompt traced shape by
// shape, where the parameters go and weight tying, what attention heads look
// at, induction heads (1 layer vs 2), the logit lens, loss by position,
// mixture of experts with Mixtral counted, speculative decoding, and top-k,
// top-p, min-p and repetition penalty.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). The GPT is the one
// trained in the LLM Fundamentals lesson, loaded from its saved weights.
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_LINE = String.raw`# GPT-1, GPT-2 and GPT-3 are the same design at three sizes.
# Parameters of a decoder-only Transformer, counted from its config:
#   token table V*d + position table ctx*d
#   per block: attention 4*d*d (+4d bias), MLP 8*d*d (+5d bias), two LayerNorms 4d
configs = {                     # layers, width, vocab, context  (published)
    'GPT-1 (2018)':    (12,   768, 40478,  512),
    'GPT-2 XL (2019)': (48,  1600, 50257, 1024),
    'GPT-3 (2020)':    (96, 12288, 50257, 2048),
}

def gpt_params(L, d, V, ctx):
    block = 4 * d * d + 4 * d + 8 * d * d + 5 * d + 4 * d
    return V * d + ctx * d + L * block + 2 * d              # last LayerNorm; output head shares the token table

for name, (L, d, V, ctx) in configs.items():
    p = gpt_params(L, d, V, ctx)
    print(f'{name:<16} {L:>3} layers  width {d:>6}  context {ctx:>5}  -> {p / 1e6:>9,.1f}M parameters')
print('blocks hold', f'{12 * 96 * 12288 ** 2 / gpt_params(96, 12288, 50257, 2048):.1%}', 'of GPT-3 (12 * layers * width^2)')`;
const OUT_LINE = String.raw`GPT-1 (2018)      12 layers  width    768  context   512  ->     116.5M parameters
GPT-2 XL (2019)   48 layers  width   1600  context  1024  ->   1,557.6M parameters
GPT-3 (2020)      96 layers  width  12288  context  2048  -> 174,604.3M parameters
blocks hold 99.6% of GPT-3 (12 * layers * width^2)`;
const PY_SHAPE = String.raw`# The small GPT from the LLM Fundamentals lesson, loaded from its saved weights.
# Follow one prompt through it and print the shape at every stage.
import math, torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
torch.manual_seed(0); torch.set_num_threads(4)

text = open('corpus.txt').read()
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.train_from_iterator([text], trainers.BpeTrainer(vocab_size=2048, special_tokens=['<|end|>', '<|system|>', '<|user|>', '<|assistant|>'],
                              show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
ids = torch.tensor(tokenizer.encode(text).ids); V = tokenizer.get_vocab_size()
val_ids = ids[int(0.9 * len(ids)):]                             # held-out text

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), h
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def attend(self, x):                                       # returns output and the attention weights
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        w = (q @ k.transpose(-1, -2) / math.sqrt(D // self.h)).masked_fill(torch.ones(T, T).triu(1).bool(), -float('inf')).softmax(-1)
        return self.out((w @ v).transpose(1, 2).reshape(B, T, D)), w
    def forward(self, x):
        x = x + self.attend(x)[0]                              # pre-norm residual: x + attention(norm(x))
        return x + self.mlp(self.n2(x))                        #                    x + MLP(norm(x))

class GPT(nn.Module):
    def __init__(self, V, d=128, layers=4, heads=4, ctx=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight                       # weight tying
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))

def load(name, **size):
    m = GPT(V, **size); m.load_state_dict(torch.load(f'ckpt/{name}.pt')); return m.eval()

gpt = load('base')
idx = torch.tensor([tokenizer.encode('The learning rate sets how big each').ids])
with torch.no_grad():
    print('token ids        ', tuple(idx.shape), idx[0].tolist())
    x = gpt.tok(idx) + gpt.pos(torch.arange(idx.shape[1]))
    print('embeddings       ', tuple(x.shape), '= token vector + position vector')
    for i, b in enumerate(gpt.blocks):
        x = b(x); print(f'after block {i + 1}    ', tuple(x.shape))
    logits = gpt.head(gpt.norm(x))
    print('logits           ', tuple(logits.shape), '= one score per vocabulary token at each position')
    p = logits[0, -1].softmax(-1); top = p.topk(3)
    print('next after "each":', ', '.join(f'{tokenizer.decode([int(i)])!r} {v:.2f}' for v, i in zip(top.values, top.indices)))`;
const OUT_SHAPE = String.raw`token ids         (1, 7) [347, 836, 1016, 1678, 546, 699, 376]
embeddings        (1, 7, 128) = token vector + position vector
after block 1     (1, 7, 128)
after block 2     (1, 7, 128)
after block 3     (1, 7, 128)
after block 4     (1, 7, 128)
logits            (1, 7, 2048) = one score per vocabulary token at each position
next after "each": ' one' 0.05, ' step' 0.05, ' weight' 0.03`;
const PY_PARAMS = String.raw`# Where the parameters go: embeddings, attention, MLP, norms.
groups = {'token table (shared with output)': 0, 'position table': 0, 'attention': 0, 'MLP': 0, 'LayerNorms': 0}
for name, p in gpt.named_parameters():                          # tied weights are listed once
    key = ('token table (shared with output)' if name.startswith('tok') else 'position table' if name.startswith('pos')
           else 'attention' if '.qkv' in name or '.out' in name else 'MLP' if 'mlp' in name else 'LayerNorms')
    groups[key] += p.numel()
total = sum(groups.values())
for k, v in groups.items():
    print(f'{k:<34} {v:>9,}  {v / total:6.1%}')
print(f'{"total":<34} {total:>9,}')
print(f'without weight tying the output layer would add {V * 128:,} more ({V * 128 / total:.0%})')

# the same split for GPT-2 small (12 layers, width 768, vocab 50257)
L, d = 12, 768
emb, att, mlp = 50257 * d + 1024 * d, L * 4 * d * d, L * 8 * d * d
print(f'GPT-2 small: embeddings {emb / 1e6:.1f}M, attention {att / 1e6:.1f}M, MLP {mlp / 1e6:.1f}M (MLP = 2 x attention)')`;
const OUT_PARAMS = String.raw`token table (shared with output)     262,144   24.5%
position table                        16,384    1.5%
attention                            264,192   24.6%
MLP                                  526,848   49.2%
LayerNorms                             2,304    0.2%
total                              1,071,872
without weight tying the output layer would add 262,144 more (24%)
GPT-2 small: embeddings 39.4M, attention 28.3M, MLP 56.6M (MLP = 2 x attention)`;
const PY_HEADS = String.raw`# What do the attention heads look at? Over 32 held-out windows, the share of
# each head's attention that lands on the last 4 tokens (including itself).
g = torch.Generator().manual_seed(1)
starts = torch.randint(len(val_ids) - 129, (32,), generator=g)
X = torch.stack([val_ids[s:s + 128] for s in starts])
with torch.no_grad():
    x = gpt.tok(X) + gpt.pos(torch.arange(128)); maps = []
    for b in gpt.blocks:
        maps.append(b.attend(x)[1]); x = b(x)                   # (batch, heads, query, key)
q = torch.arange(128)[:, None]; k = torch.arange(128)[None]
near = ((q - k) >= 0) & ((q - k) < 4)                          # key within 4 tokens of the query
even = (near.float() / (q + 1).float()).sum(1)[16:].mean()     # share if attention were spread evenly
for l, w in enumerate(maps):
    share = (w * near).sum(-1)[:, :, 16:].mean((0, 2))
    print(f'layer {l + 1}: share on the last 4 tokens, per head:', ' '.join(f'{v:.2f}' for v in share))
print(f'spread evenly over the past, the share would be {even:.2f}')`;
const OUT_HEADS = String.raw`layer 1: share on the last 4 tokens, per head: 0.10 0.25 0.24 0.11
layer 2: share on the last 4 tokens, per head: 0.23 0.17 0.19 0.22
layer 3: share on the last 4 tokens, per head: 0.09 0.11 0.10 0.11
layer 4: share on the last 4 tokens, per head: 0.09 0.08 0.08 0.09
spread evenly over the past, the share would be 0.07`;
const PY_IND = String.raw`# Induction heads: after "... A B ... A", predict "B" by copying from earlier.
# Our GPT, on 64 random tokens repeated twice:
g = torch.Generator().manual_seed(2)
rand = torch.randint(300, V, (64, 64), generator=g)
seq = torch.cat([rand, rand], 1)
with torch.no_grad():
    loss = F.cross_entropy(gpt(seq[:, :-1]).transpose(1, 2), seq[:, 1:], reduction='none')
print(f'course GPT: first copy loss {loss[:, :63].mean():.2f}, second copy {loss[:, 64:].mean():.2f}  (no copying learned)')

# A tiny attention-only model trained on exactly this skill: random tokens where a
# 12-token span reappears later at a random distance. 1 layer vs 2 layers.
class AttnOnly(nn.Module):
    def __init__(self, layers, V=64, d=64, h=2, ctx=64):
        super().__init__()
        self.tok, self.pos, self.h = nn.Embedding(V, d), nn.Embedding(ctx, d), h
        self.qkv = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(layers))
        self.out = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.head = nn.Linear(d, V)
    def forward(self, idx):
        B, T = idx.shape; x = self.tok(idx) + self.pos(torch.arange(T))
        for qkv, out in zip(self.qkv, self.out):
            q, k, v = qkv(x).view(B, T, 3, self.h, -1).permute(2, 0, 3, 1, 4)
            x = x + out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1))
        return self.head(x)

def copy_batch(B=64, V=64, T=65, n=12):
    s = torch.randint(V, (B, T)); copied = torch.zeros(B, T - 1, dtype=torch.bool)
    for i in range(B):
        a = int(torch.randint(0, 20, ())); b = a + n + int(torch.randint(0, 20, ()))
        s[i, b:b + n] = s[i, a:a + n]; copied[i, b:b + n - 1] = True   # tokens 2..12 of the copy are predictable
    return s[:, :-1], s[:, 1:], copied

for layers in (1, 2):
    torch.manual_seed(0); m = AttnOnly(layers); opt = torch.optim.AdamW(m.parameters(), 3e-3); log = []
    for step in range(1, 1501):
        x, y, c = copy_batch(); loss = F.cross_entropy(m(x).transpose(1, 2), y, reduction='none')
        opt.zero_grad(); loss.mean().backward(); opt.step()
        if step % 300 == 0: log.append(f'{loss[c].mean():.2f}')
    print(f'{layers} layer{"s" if layers > 1 else " "}: loss on copied tokens every 300 steps:', ' '.join(log), f'(guessing: {math.log(64):.2f})')`;
const OUT_IND = String.raw`course GPT: first copy loss 11.94, second copy 12.14  (no copying learned)
1 layer : loss on copied tokens every 300 steps: 4.15 4.13 4.07 4.00 3.99 (guessing: 4.16)
2 layers: loss on copied tokens every 300 steps: 4.15 4.12 1.46 1.05 1.11 (guessing: 4.16)`;
const PY_LENS = String.raw`# The logit lens: read the residual stream after each block through the final
# norm and output layer, as if the model stopped there.
with torch.no_grad():
    Xv = torch.stack([val_ids[s:s + 129] for s in starts])
    inp, tgt = Xv[:, :-1], Xv[:, 1:]
    x = gpt.tok(inp) + gpt.pos(torch.arange(128))
    stages = [('embeddings only', x)]
    for i, b in enumerate(gpt.blocks):
        x = b(x); stages.append((f'after block {i + 1}', x))
    for name, h in stages:
        lg = gpt.head(gpt.norm(h))
        l = F.cross_entropy(lg.flatten(0, 1), tgt.flatten()).item()
        acc = (lg.argmax(-1) == tgt).float().mean().item()
        print(f'{name:<16} loss {l:.3f}  top-1 right {acc:.1%}')
prompt = torch.tensor([tokenizer.encode('The learning rate sets how big each').ids])
with torch.no_grad():
    x = gpt.tok(prompt) + gpt.pos(torch.arange(prompt.shape[1])); guesses = []
    for b in gpt.blocks:
        x = b(x); guesses.append(tokenizer.decode([int(gpt.head(gpt.norm(x))[0, -1].argmax())]))
print('top guess after "each", block by block:', guesses)`;
const OUT_LENS = String.raw`embeddings only  loss 54.809  top-1 right 0.2%
after block 1    loss 13.720  top-1 right 8.5%
after block 2    loss 7.466  top-1 right 12.7%
after block 3    loss 6.033  top-1 right 14.1%
after block 4    loss 4.935  top-1 right 16.8%
top guess after "each", block by block: [' exercise', ' exercise', ' step', ' one']`;
const PY_POS = String.raw`# Loss by position: more context in the window, better predictions.
with torch.no_grad():
    per = F.cross_entropy(gpt(inp).transpose(1, 2), tgt, reduction='none').mean(0)
for a, b in [(0, 1), (1, 4), (4, 16), (16, 64), (64, 128)]:
    print(f'positions {a:>3}-{b - 1:<3} loss {per[a:b].mean():.3f}')
print(f'first position {per[0]:.3f} vs last 64 {per[64:].mean():.3f}: the first prediction only sees one token')`;
const OUT_POS = String.raw`positions   0-0   loss 5.707
positions   1-3   loss 5.139
positions   4-15  loss 5.143
positions  16-63  loss 4.886
positions  64-127 loss 4.911
first position 5.707 vs last 64 4.911: the first prediction only sees one token`;
const PY_MOE = String.raw`# Mixture of experts (MoE): each MLP is replaced by 8 experts and a router that
# sends every token to 2 of them. Mixtral 8x7B, counted from its config:
L, d, ffn, E, V_m, kv = 32, 4096, 14336, 8, 32000, 1024        # layers, width, expert width, experts, vocab, K/V width (GQA)
attn = d * d + d * kv + d * kv + d * d                         # q, k, v, out projections
expert = 3 * d * ffn                                           # SwiGLU MLP: gate, up, down
emb = 2 * V_m * d                                              # input table + separate output layer
total = L * (attn + E * expert + d * E) + emb
active = L * (attn + 2 * expert + d * E) + emb
print(f'Mixtral 8x7B: {total / 1e9:.1f}B parameters stored, {active / 1e9:.1f}B used per token ({active / total:.0%})')

# A toy MoE layer: route 4,096 token vectors to the top 2 of 8 experts.
torch.manual_seed(0)
x = torch.randn(4096, 128)
router = nn.Linear(128, 8, bias=False)
experts = nn.ModuleList(nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128)) for _ in range(8))
with torch.no_grad():
    probs = router(x).softmax(-1)
    w, chosen = probs.topk(2, -1); w = w / w.sum(-1, keepdim=True)   # renormalise the two weights
    y = torch.zeros_like(x)
    for e in range(8):
        rows, slot = (chosen == e).nonzero(as_tuple=True)
        if len(rows): y[rows] += w[rows, slot, None] * experts[e](x[rows])
share = torch.bincount(chosen.flatten(), minlength=8) / chosen.numel()
print('share of routed tokens per expert:', ' '.join(f'{v:.2f}' for v in share))
aux = 8 * (share * probs.mean(0)).sum()                         # Switch Transformer balancing loss; 1.0 = perfectly even
print(f'load-balancing loss {aux:.3f} (1.000 when tokens spread evenly); output shape {tuple(y.shape)}')`;
const OUT_MOE = String.raw`Mixtral 8x7B: 46.7B parameters stored, 12.9B used per token (28%)
share of routed tokens per expert: 0.12 0.12 0.13 0.12 0.13 0.13 0.12 0.13
load-balancing loss 1.001 (1.000 when tokens spread evenly); output shape (4096, 128)`;
const PY_SPEC = String.raw`# Speculative decoding: a small draft model guesses 4 tokens, the big model
# checks all 4 in ONE pass and keeps the guesses up to the first mismatch.
# With greedy decoding the output is exactly what the big model alone would write.
import time
draft = load('small', d=64, layers=2, heads=2)                 # the 239k-parameter model from scaling

@torch.no_grad()
def greedy_plain(model, idx, n):
    passes = 0
    for _ in range(n):
        idx = torch.cat([idx, model(idx[:, -128:])[:, -1:].argmax(-1)], 1); passes += 1
    return idx, passes

@torch.no_grad()
def greedy_speculative(target, draft, idx, n, k=4):
    passes, accepted, proposed, start = 0, 0, 0, idx.shape[1]
    while idx.shape[1] - start < n:
        guess = idx
        for _ in range(k):                                     # draft proposes k tokens, one by one (cheap)
            guess = torch.cat([guess, draft(guess[:, -128:])[:, -1:].argmax(-1)], 1)
        check = target(guess[:, -128:])[:, -(k + 1):].argmax(-1)   # target: its own choice at each of the k+1 spots
        passes += 1; proposed += k
        new = guess[:, -k:]; m = 0
        while m < k and new[0, m] == check[0, m]: m += 1       # keep guesses until the first disagreement
        accepted += m
        idx = torch.cat([idx, new[:, :m], check[:, m:m + 1]], 1)   # plus the target's own next token, free
    return idx[:, :start + n], passes, accepted / proposed

prompt = val_ids[:60][None]
t0 = time.perf_counter(); a, p_plain = greedy_plain(gpt, prompt, 64); t1 = time.perf_counter()
b, p_spec, rate = greedy_speculative(gpt, draft, prompt, 64); t2 = time.perf_counter()
print(f'plain greedy:       {p_plain} big-model passes, {(t1 - t0) * 1000:.0f} ms')
print(f'speculative (k=4):  {p_spec} big-model passes, {(t2 - t1) * 1000:.0f} ms, draft guesses accepted {rate:.0%}')
print('same 64 tokens as plain greedy:', torch.equal(a, b))`;
const OUT_SPEC = String.raw`plain greedy:       64 big-model passes, 319 ms
speculative (k=4):  30 big-model passes, 388 ms, draft guesses accepted 28%
same 64 tokens as plain greedy: True`;
const PY_SAMP = String.raw`# Which tokens may be sampled? Three ways to cut the tail of the distribution,
# then a repetition penalty against greedy loops.
prompt = torch.tensor([tokenizer.encode('The learning rate sets how big each').ids])
with torch.no_grad():
    p = gpt(prompt)[0, -1].softmax(-1)
sp, _ = p.sort(descending=True)
print(f'top token {sp[0]:.3f}; tokens above 1%: {(p > 0.01).sum().item()}')
print('top-k 40   keeps', 40, f'tokens, {sp[:40].sum():.0%} of the probability')
n_p = int((sp.cumsum(0) < 0.9).sum()) + 1
print(f'top-p 0.9  keeps {n_p} tokens (smallest set reaching 90%)')
n_m = int((sp >= 0.1 * sp[0]).sum())
print(f'min-p 0.1  keeps {n_m} tokens (each at least 10% of the top one)')

def distinct2(s):
    w = s.split(); pairs = list(zip(w, w[1:])); return len(set(pairs)) / max(1, len(pairs))

@torch.no_grad()
def greedy_penalty(prompt, n=60, penalty=1.0):
    idx = torch.tensor([tokenizer.encode(prompt).ids])
    for _ in range(n):
        logits = gpt(idx[:, -128:])[0, -1]
        seen = idx[0].unique()                                 # CTRL-style: push down tokens already used
        logits[seen] = torch.where(logits[seen] > 0, logits[seen] / penalty, logits[seen] * penalty)
        idx = torch.cat([idx, logits.argmax()[None, None]], 1)
    return tokenizer.decode(idx[0].tolist())

for pen in (1.0, 1.3):
    t = greedy_penalty('A model', penalty=pen)
    print(f'greedy, repetition penalty {pen}: distinct pairs {distinct2(t):.2f}  |', t[:70].replace('\n', ' '), '...')`;
const OUT_SAMP = String.raw`top token 0.050; tokens above 1%: 14
top-k 40   keeps 40 tokens, 44% of the probability
top-p 0.9  keeps 410 tokens (smallest set reaching 90%)
min-p 0.1  keeps 33 tokens (each at least 10% of the top one)
greedy, repetition penalty 1.0: distinct pairs 0.16  | A model is a model. A model that is a model. A model that is a model t ...
greedy, repetition penalty 1.3: distinct pairs 1.00  | A model is a fewer. The first, so the same way to change in one linear ...`;
const GPTA_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only the math module).
import math

# P1. parameters of GPT-2 medium: 24 layers, width 1024, vocab 50257, context 1024 (12*L*d^2 + embeddings)
L, d = 24, 1024
print('P1 blocks', round(12 * L * d * d / 1e6, 1), 'M + embeddings', round((50257 + 1024) * d / 1e6, 1), 'M =',
      round((12 * L * d * d + (50257 + 1024) * d) / 1e6), 'M (published: 355M)')

# P2. weight tying saving for vocab 128,000 and width 4096
print('P2 untied output layer adds', round(128000 * 4096 / 1e6), 'M parameters')

# P3. MoE: 16 experts of 1.5B each, top-2 routing, 3B shared (attention + embeddings)
print('P3 stored', 16 * 1.5 + 3, 'B, active per token', 2 * 1.5 + 3, 'B')

# P4. speculative decoding: each guess accepted with probability a, k guesses per pass
def tokens_per_pass(a, k): return (1 - a ** (k + 1)) / (1 - a)
print('P4 a=0.8, k=4:', round(tokens_per_pass(0.8, 4), 2), ' a=0.5, k=4:', round(tokens_per_pass(0.5, 4), 2), 'tokens per big-model pass')

# P5. min-p 0.1 and top-p 0.8 on probabilities 0.5, 0.2, 0.1, 0.08, 0.06, 0.04, 0.02
p = [0.5, 0.2, 0.1, 0.08, 0.06, 0.04, 0.02]
keep_min = [x for x in p if x >= 0.1 * p[0]]
acc, keep_top = 0, []
for x in p:
    keep_top.append(x); acc += x
    if acc >= 0.8 - 1e-9: break
print('P5 min-p keeps', len(keep_min), 'tokens; top-p keeps', len(keep_top), 'tokens')`;
const GPTA_OUT_PRACTICE = String.raw`P1 blocks 302.0 M + embeddings 52.5 M = 355 M (published: 355M)
P2 untied output layer adds 524 M parameters
P3 stored 27.0 B, active per token 6.0 B
P4 a=0.8, k=4: 3.36  a=0.5, k=4: 1.94 tokens per big-model pass
P5 min-p keeps 5 tokens; top-p keeps 3 tokens`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['GPT-1 to GPT-3 counted', PY_LINE],
  ['forward pass shapes', PY_SHAPE],
  ['where the parameters go', PY_PARAMS],
  ['what attention heads look at', PY_HEADS],
  ['induction heads', PY_IND],
  ['the logit lens', PY_LENS],
  ['loss by position', PY_POS],
  ['mixture of experts', PY_MOE],
  ['speculative decoding', PY_SPEC],
  ['top-k, top-p, min-p and repetition penalty', PY_SAMP],
  ['practice: solutions', GPTA_PY_PRACTICE],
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

const GPTA_QA = [
  card('1. Describe the GPT architecture.', 'A decoder-only Transformer: token embeddings plus position information, then a stack of identical blocks (each: LayerNorm, causal multi-head self-attention, residual add; LayerNorm, MLP, residual add), a final LayerNorm, and a linear layer to vocabulary logits. Shapes: (batch, tokens) → (batch, tokens, width) through every block → (batch, tokens, vocab) (step 2).'),
  card('2. How do GPT-1, GPT-2 and GPT-3 differ?', 'Mostly size: GPT-1 12 layers, width 768, 117M; GPT-2 XL 48 layers, width 1,600, 1.5B; GPT-3 96 layers, width 12,288, 175B, with longer contexts (512, 1,024, 2,048). GPT-2 moved LayerNorm before each sub-layer (pre-norm). Parameters ≈ 12 × layers × width² plus embeddings, which is 99.6% blocks for GPT-3 (step 1).'),
  card('3. Where do a Transformer’s parameters go?', 'About two thirds of each block is the MLP (8d²) and one third attention (4d²). In small models embeddings are a big share (24.5% here, 39.4M of GPT-2 small’s 124M); in big models blocks dominate (step 3).'),
  card('4. What is weight tying?', 'Using the token-embedding table, transposed, as the output layer. It saves vocab × width parameters (262,144 here, 24%; 524M for a 128k vocabulary at width 4,096) and often helps small models. Many large models (Llama 3 8B, Mixtral) keep them separate (step 3, practice 2).'),
  card('5. Why pre-norm and residual connections?', 'The residual stream x + f(x) lets gradients pass straight through many layers, and each block only adds a correction. Pre-norm (normalise the input of each sub-layer) keeps training stable in deep stacks without careful warm-up; post-norm (original Transformer) is harder to train deep.'),
  card('6. What is an induction head?', 'A two-layer attention circuit that copies: a head in an earlier layer marks each token with the token before it, and a later head finds the earlier place where the current token appeared and copies what came next. A 2-layer attention-only model learned it (copied-token loss 4.15 → 1.11, with a sudden drop) and a 1-layer model could not (3.99) (step 5). It is a main mechanism behind in-context learning.'),
  card('7. What is the logit lens?', 'Decoding the residual stream after each block with the final norm and output layer. It shows the prediction being built up layer by layer: loss 13.7 after block 1, 7.5, 6.0, then 4.9 after block 4 (step 6). It is a simple interpretability tool.'),
  card('8. What is a mixture of experts?', 'Each MLP is replaced by several expert MLPs and a router that sends each token to the top k (often 2). Parameters stored grow, compute per token does not: Mixtral 8x7B stores 46.7B and uses 12.9B per token. Memory still has to hold all experts. A balancing loss keeps the router from sending everything to a few experts (step 8).'),
  card('9. How does speculative decoding work?', 'A small draft model proposes k tokens; the big model scores all of them in one pass and keeps them up to the first disagreement, plus its own next token. Output is unchanged (exactly greedy here; with sampling an acceptance rule keeps the distribution). Gain depends on acceptance rate and how cheap the draft is: here 64 tokens took 30 big passes instead of 64, but no time was saved because the draft was not cheap enough (step 9).'),
  card('10. Top-k, top-p, min-p and repetition penalty?', 'All shape which tokens can be sampled. Top-k keeps a fixed count; top-p the smallest set reaching probability p (410 tokens at 0.9 on a flat distribution here); min-p keeps tokens at least a fraction of the top one (33 here), adapting to how sure the model is. A repetition penalty lowers tokens already used: it took greedy from 0.16 to 1.00 distinct pairs (step 10).'),
];

const GPTA_PRACTICE_CARDS = [
  card('P1. Count GPT-2 medium', '24 layers, width 1,024, vocabulary 50,257, context 1,024. Estimate the parameters with 12 × layers × width² plus embeddings.'),
  card('P2. Weight tying', 'Vocabulary 128,000, width 4,096. How many parameters does an untied output layer add?'),
  card('P3. Mixture of experts', '16 experts of 1.5B parameters each, top-2 routing, 3B shared (attention and embeddings). Stored and active parameters?'),
  card('P4. Speculative decoding', 'Each draft guess is accepted with probability a; k = 4 guesses per pass. Expected tokens per big-model pass is (1 − a^(k+1)) / (1 − a). Work it out for a = 0.8 and a = 0.5.'),
  card('P5. min-p and top-p', 'Probabilities 0.5, 0.2, 0.1, 0.08, 0.06, 0.04, 0.02. How many tokens does min-p 0.1 keep? And top-p 0.8?'),
  card('Check yourself', 'P1: 302M + 52.5M ≈ 355M. P2: about 524M. P3: 27B stored, 6B active. P4: 3.36 and 1.94. P5: 5 and 3.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-gpt-architecture',
  code,
  factsTitle: 'GPT architecture',
  factsFoot: 'A GPT is embeddings, a stack of identical pre-norm blocks (attention then MLP, each added to a residual stream), and an output layer; size, MoE and decoding tricks change cost, not the design.',
  steps: [
  {
    label: 'GPT lineage',
    title: 'GPT-1 to GPT-3: one design, three sizes',
    kind: 'Concept',
    body: [
      'GPT stands for <strong>generative pre-trained Transformer</strong>: a <strong>decoder-only</strong> Transformer (causal self-attention, no encoder) trained to predict the next token. GPT-1 (2018) showed that pre-training then fine-tuning works; GPT-2 (2019) showed a bigger one could do tasks from the prompt alone; GPT-3 (2020) showed few-shot learning at 175 billion parameters.',
      'Their configs differ mainly in <strong>layers</strong>, <strong>width</strong> (the vector size d) and <strong>context length</strong>. Each block holds about 12 × d² parameters (4d² attention, 8d² MLP), so the count is roughly 12 × layers × d² plus the embedding tables. That formula gives 116.5M, 1,557.6M and 174,604.3M, matching the published 117M, 1.5B and 175B.',
      'For GPT-3 the blocks are <strong>99.6%</strong> of all parameters. Width matters most: doubling d quadruples each block. Later models (Llama, Mistral, GPT-4-class) keep this skeleton and swap parts: RoPE positions, RMSNorm, SwiGLU MLPs, grouped-query attention (07 Transformer Architecture).',
    ],
    example: { title: 'Count GPT-2 small in your head', steps: [
      '12 layers, width 768.',
      'Blocks: 12 × 12 × 768² ≈ 85M.',
      'Embeddings: (50,257 + 1,024) × 768 ≈ 39M.',
      'Total ≈ 124M (published: 124M).',
    ] },
    note: { title: 'In AI', text: 'Labs rarely publish configs for their newest closed models now, but open models (Llama, Qwen, Mistral, Gemma) ship a config.json with exactly these numbers. Reading one tells you the model’s size and memory needs before you download it.' },
    plain: [
      { term: 'decoder-only', means: 'A Transformer with only causal (look-back) self-attention.', everyday: 'Writing a sentence without peeking ahead.', ai: 'GPT, Llama, Mistral, Qwen.' },
      { term: 'width (d)', means: 'The size of each token’s vector inside the model.', everyday: 'How many numbers describe each word.', ai: 'hidden_size in config.json.' },
    ],
    lines: part(1),
    facts: [
      { label: 'GPT-1', value: '116.5M (117M)' },
      { label: 'GPT-2 XL', value: '1.56B (1.5B)' },
      { label: 'GPT-3', value: '174.6B (175B)', hot: true },
      { label: 'Blocks share, GPT-3', value: '99.6%' },
    ],
    view: () => row(
      table({ title: 'counted from config', cols: ['layers', 'width', 'context', 'params'],
        rows: [['12', '768', '512', '116.5M'], ['48', '1,600', '1,024', '1,557.6M'], ['96', '12,288', '2,048', '174,604.3M']], lead: (i) => ['GPT-1', 'GPT-2 XL', 'GPT-3'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LINE, 'python', 'gpt_sizes.py'), output(OUT_LINE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Forward pass',
    title: 'One prompt through a GPT, shape by shape',
    kind: 'Step',
    body: [
      'The prompt “The learning rate sets how big each” becomes <strong>7 token ids</strong>, shape (1, 7). Each id picks a row of the token table and each position a row of the position table; their sum is (1, 7, 128): one 128-number vector per token.',
      'Each <strong>block</strong> keeps that shape. Inside it: LayerNorm, causal self-attention (each token mixes in information from earlier tokens), add back to the input; LayerNorm, MLP (each token on its own), add back again. This running sum is the <strong>residual stream</strong>, and every block reads from it and writes a correction into it. Putting the norm before each part (<strong>pre-norm</strong>, from GPT-2 on) keeps deep stacks stable.',
      'A final LayerNorm and the output layer turn each vector into <strong>2,048 scores</strong>, one per vocabulary token: shape (1, 7, 2048). Only the last position matters for generation; here it gives “ one” 0.05, “ step” 0.05, “ weight” 0.03. During training all 7 positions are used at once.',
    ],
    example: { title: 'Shapes to say in an interview', steps: [
      'Input ids: (batch, T).',
      'Embeddings and every block: (batch, T, d).',
      'Attention weights: (batch, heads, T, T).',
      'Logits: (batch, T, vocab).',
    ] },
    note: { title: 'Watch out', text: 'The attention weights are T × T per head, so they grow with the square of the context; that is the cost long-context models fight (06 GPU Computing, Context Windows lesson).' },
    plain: [
      { term: 'residual stream', means: 'The running vector per token that every block adds to.', everyday: 'A shared notebook each expert writes notes in.', ai: 'x = x + block(x).' },
      { term: 'logits', means: 'Raw scores for every vocabulary token, before softmax.', everyday: 'Votes before turning them into percentages.', ai: 'Model output, shape (batch, T, vocab).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Input', value: '(1, 7)' },
      { label: 'Through blocks', value: '(1, 7, 128)' },
      { label: 'Logits', value: '(1, 7, 2048)', hot: true },
      { label: 'Top next token', value: '“ one” 0.05' },
    ],
    view: () => row(
      table({ title: 'shape at each stage', cols: ['shape'],
        rows: [['(1, 7)'], ['(1, 7, 128)'], ['(1, 7, 128)'], ['(1, 7, 2048)']], lead: (i) => ['token ids', 'embeddings', 'after each block', 'logits'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_SHAPE, 'python', 'forward_shapes.py'), output(OUT_SHAPE, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Parameters',
    title: 'Where the parameters go, and weight tying',
    kind: 'Step',
    body: [
      'In the small GPT, the <strong>MLPs hold 49.2%</strong> of the 1,071,872 parameters, attention 24.6%, the token table 24.5%, positions 1.5% and LayerNorms 0.2%. Per block the MLP is always about twice attention (8d² vs 4d²), because it expands each vector to 4d and back.',
      '<strong>Weight tying</strong> uses the token table again, transposed, as the output layer: the vector that means “rate” on the way in also scores “rate” on the way out. Without it this model would need <strong>262,144</strong> more parameters (24%). GPT-2 ties; many large models (Llama 3 8B, Mixtral) keep two tables because at their size the saving is small.',
      'Small models are embedding-heavy: in GPT-2 small, 39.4M of 124M parameters are tables. Big models are block-heavy. That is why vocabulary size matters a lot for a 1B model and little for a 70B one.',
    ],
    example: { title: 'Reading the split', steps: [
      'MLP 526,848: the model’s per-token “knowledge” layers.',
      'Attention 264,192: mixing information between tokens.',
      'Token table 262,144: input and output, shared.',
      'Norms 2,304: tiny, but needed.',
    ] },
    note: { title: 'In AI', text: 'Research on where facts live points at the MLP layers (they act like key-value memories), while attention moves information between positions. Editing or pruning methods often target one or the other.' },
    plain: [
      { term: 'weight tying', means: 'Sharing the input embedding table with the output layer.', everyday: 'Using one dictionary to read and to write.', ai: 'tie_word_embeddings in config.json.' },
      { term: 'MLP', means: 'Two linear layers with a nonlinearity between, applied per token.', everyday: 'Each word thinking on its own.', ai: 'The feed-forward network (FFN).' },
    ],
    lines: part(3),
    facts: [
      { label: 'MLP', value: '49.2%' },
      { label: 'Attention', value: '24.6%' },
      { label: 'Token table', value: '24.5%' },
      { label: 'Saved by tying', value: '262,144', hot: true },
    ],
    view: () => row(
      table({ title: 'small GPT parameters', cols: ['count', 'share'],
        rows: [['262,144', '24.5%'], ['16,384', '1.5%'], ['264,192', '24.6%'], ['526,848', '49.2%'], ['2,304', '0.2%']], lead: (i) => ['token table', 'positions', 'attention', 'MLP', 'LayerNorms'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_PARAMS, 'python', 'parameter_split.py'), output(OUT_PARAMS, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Heads',
    title: 'What attention heads look at',
    kind: 'Step',
    body: [
      'Each layer has 4 heads, and each head has its own attention pattern. Averaged over 32 held-out windows, the share of attention a head puts on the <strong>last 4 tokens</strong> (its own token included) ranges from 0.08 to <strong>0.25</strong>. Spread evenly over the past it would be 0.07.',
      'So the early heads in layers 1 and 2 (0.10 to 0.25) are clearly <strong>local</strong>: they read the nearby words, which is what you need for grammar and phrases. Heads in layers 3 and 4 (0.08 to 0.11) look much more widely.',
      'Studies of large models find heads with clear jobs: previous-token heads, heads that track syntax, copy heads, and “attention sinks” that park attention on the first token. Interpretability work reads these patterns, but most heads do several things at once.',
    ],
    example: { title: 'How the share is measured', steps: [
      'Run 32 windows of 128 tokens.',
      'Keep each head’s weights, shape (32, 4, 128, 128).',
      'Sum the weights on keys 0 to 3 tokens back.',
      'Average over positions 16 onward.',
    ] },
    note: { title: 'In AI', text: 'Tools like BertViz or TransformerLens show these maps for real models. They are good for building intuition, but a pretty attention map is not proof of why a model answered as it did.' },
    plain: [
      { term: 'attention head', means: 'One of several parallel attention computations in a layer.', everyday: 'One of several readers each looking for different things.', ai: 'num_attention_heads.' },
      { term: 'attention pattern', means: 'How much each token looks at each earlier token.', everyday: 'Where your eyes go while reading.', ai: 'The softmax weights, T × T per head.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Most local head', value: '0.25', hot: true },
      { label: 'Even spread', value: '0.07' },
      { label: 'Layer 4 heads', value: '0.08–0.09' },
      { label: 'Windows', value: '32 × 128 tokens' },
    ],
    view: () => row(
      table({ title: 'share on the last 4 tokens', cols: ['head 1', 'head 2', 'head 3', 'head 4'],
        rows: [['0.10', '0.25', '0.24', '0.11'], ['0.23', '0.17', '0.19', '0.22'], ['0.09', '0.11', '0.10', '0.11'], ['0.09', '0.08', '0.08', '0.09']], lead: (i) => `layer ${i + 1}`, rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_HEADS, 'python', 'attention_heads.py'), output(OUT_HEADS, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Induction',
    title: 'Induction heads: copying from the context needs two layers',
    kind: 'Concept',
    body: [
      'Give a model 64 random tokens and then the same 64 again. A model with in-context copying predicts the second copy almost perfectly. Ours does not: loss 11.94 on the first copy and 12.14 on the second. At 1 million parameters and 237,000 training tokens it never learned to copy.',
      'An <strong>induction head</strong> does the copying: “the last time I saw token A, B came next, so predict B”. It needs two steps. A head in an earlier layer writes “the token before me was A” into each position; a later head searches for that mark. So one layer cannot build it.',
      'Trained on random tokens where a 12-token span reappears at a random distance, a <strong>1-layer</strong> attention-only model only gets from 4.15 to <strong>3.99</strong> (guessing is 4.16). A <strong>2-layer</strong> model drops to <strong>1.11</strong>, and the drop is sudden, between step 600 and 900: the circuit forms all at once, a “phase change”.',
    ],
    example: { title: 'The two-head circuit', steps: [
      'Layer 1 head: copy “previous token = A” into B’s vector.',
      'Now: the current token is A again.',
      'Layer 2 head: attend to the position marked “previous = A”.',
      'Copy its token, B, into the prediction.',
    ] },
    note: { title: 'In AI', text: 'Anthropic’s 2022 induction-heads work linked this circuit to in-context learning in large models. It is why an LLM can repeat a name, follow a pattern from a few examples, or continue a list format it has only seen in your prompt.' },
    plain: [
      { term: 'induction head', means: 'A head that finds the earlier copy of the current token and predicts what followed it.', everyday: '“Last time someone said A, they said B next.”', ai: 'A key part of in-context learning.' },
      { term: 'in-context learning', means: 'Picking up a pattern from the prompt without changing weights.', everyday: 'Learning a game by watching two rounds.', ai: 'Few-shot prompting.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Course GPT, second copy', value: '12.14' },
      { label: '1 layer', value: '3.99' },
      { label: '2 layers', value: '1.11', hot: true },
      { label: 'Guessing', value: '4.16' },
    ],
    view: () => row(
      table({ title: 'loss on copied tokens', cols: ['300', '600', '900', '1200', '1500'],
        rows: [['4.15', '4.13', '4.07', '4.00', '3.99'], ['4.15', '4.12', '1.46', '1.05', '1.11']], lead: (i) => ['1 layer', '2 layers'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_IND, 'python', 'induction_heads.py'), output(OUT_IND, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Logit lens',
    title: 'The logit lens: watching the prediction form, layer by layer',
    kind: 'Step',
    body: [
      'Stop the model after any block and read its residual stream through the final norm and output layer. This is the <strong>logit lens</strong>. On held-out text, loss goes 13.72 after block 1, 7.47, 6.03, then <strong>4.94</strong> after block 4; top-1 accuracy climbs 8.5%, 12.7%, 14.1%, <strong>16.8%</strong>.',
      'With no blocks at all the loss is 54.8. Because the input and output tables are tied, the raw embedding scores best against <strong>itself</strong>, so it predicts the current token again, almost never right.',
      'For the prompt ending “each”, the top guess goes “ exercise”, “ exercise”, “ step”, “ one”: early layers give a rough guess, later layers refine it. In big models the right answer often appears in the middle layers and the last ones sharpen it.',
    ],
    example: { title: 'Using it', steps: [
      'Run the model, keep the residual after each block.',
      'Apply the final norm and output layer to each.',
      'Compare losses or top tokens by layer.',
      'Find where the answer first shows up.',
    ] },
    note: { title: 'In AI', text: 'Layer-wise reading is behind early-exit decoding (stop at a middle layer when it is already sure) and some pruning work: layers that change little can sometimes be removed.' },
    plain: [
      { term: 'logit lens', means: 'Decoding a middle layer as if it were the last.', everyday: 'Reading a draft halfway through editing.', ai: 'Interpretability tool (nostalgebraist, 2020).' },
      { term: 'top-1 accuracy', means: 'How often the highest-scored token is the right one.', everyday: 'First guess right.', ai: 'A simple LM metric.' },
    ],
    lines: part(6),
    facts: [
      { label: 'After block 1', value: '13.72' },
      { label: 'After block 2', value: '7.47' },
      { label: 'After block 4', value: '4.94', hot: true },
      { label: 'Embeddings only', value: '54.81' },
    ],
    view: () => row(
      table({ title: 'reading each layer', cols: ['loss', 'top-1 right'],
        rows: [['54.809', '0.2%'], ['13.720', '8.5%'], ['7.466', '12.7%'], ['6.033', '14.1%'], ['4.935', '16.8%']], lead: (i) => (i === 0 ? 'embeddings only' : `after block ${i}`), rowTone: (i) => (i === 0 ? 'drop' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_LENS, 'python', 'logit_lens.py'), output(OUT_LENS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Position',
    title: 'Loss by position: what context buys',
    kind: 'Step',
    body: [
      'Average the loss at each position of 32 windows. The <strong>first</strong> prediction, which sees one token, has loss <strong>5.707</strong>. Positions 1 to 3 drop to 5.139, positions 16 to 63 to <strong>4.886</strong>, and positions 64 to 127 stay about the same at 4.911.',
      'So this small model gets nearly all its benefit from the first 16 or so tokens of context. It cannot use distant text because it never learned to copy (step 5). In large models the loss keeps falling over thousands of tokens, which is the evidence that they really use long context.',
      'This plot is how long-context claims are checked: if loss stops improving after some length, the model is not using the rest of the window even if it accepts it.',
    ],
    example: { title: 'Reading the curve', steps: [
      'Position 0: one token of context, 5.707.',
      'Positions 16–63: 4.886.',
      'Positions 64–127: 4.911.',
      'Flat after about 16: short memory.',
    ] },
    note: { title: 'Watch out', text: 'A model that accepts a 128k-token prompt is not the same as a model that uses all of it. Check with loss by position or needle-in-a-haystack tests (Context Windows lesson).' },
    plain: [
      { term: 'context', means: 'The earlier tokens the model can see.', everyday: 'How much of the conversation you remember.', ai: 'The context window.' },
      { term: 'position', means: 'A token’s index in the window.', everyday: 'Word number in the sentence.', ai: 'Used for positional encoding.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Position 0', value: '5.707' },
      { label: 'Positions 16–63', value: '4.886', hot: true },
      { label: 'Positions 64–127', value: '4.911' },
      { label: 'Window', value: '128 tokens' },
    ],
    view: () => row(
      table({ title: 'held-out loss by position', cols: ['loss'],
        rows: [['5.707'], ['5.139'], ['5.143'], ['4.886'], ['4.911']], lead: (i) => ['0', '1–3', '4–15', '16–63', '64–127'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_POS, 'python', 'loss_by_position.py'), output(OUT_POS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'MoE',
    title: 'Mixture of experts: many parameters, little compute per token',
    kind: 'Concept',
    body: [
      'A <strong>mixture-of-experts</strong> (MoE) model replaces each MLP with several expert MLPs plus a small <strong>router</strong>. The router scores the experts for each token, keeps the top k (often 2), and mixes their outputs with the renormalised scores. Attention is shared.',
      'Counted from its config, <strong>Mixtral 8x7B</strong> stores <strong>46.7B</strong> parameters but uses only <strong>12.9B</strong> per token (28%): 32 layers, 8 experts of 3 × 4,096 × 14,336 each, 2 used per token. It runs about as fast as a 13B dense model, yet all 46.7B must sit in memory.',
      'If the router sends most tokens to a few experts, the rest are wasted and those few become a bottleneck. A <strong>load-balancing loss</strong> (Switch Transformer) pushes towards even use; it is 1.0 when spread is even. The toy layer here routes 4,096 tokens with each expert getting 12% to 13%, loss 1.001.',
    ],
    example: { title: 'One MoE layer', steps: [
      'Router: token vector → 8 scores → softmax.',
      'Keep the top 2; renormalise their weights.',
      'Run only those 2 expert MLPs on this token.',
      'Output = weighted sum of the 2 results.',
    ] },
    note: { title: 'In AI', text: 'Many large recent models are MoE (Mixtral, DeepSeek-V3, Qwen3 MoE, Llama 4, gpt-oss). When you read “120B total, 5B active”, plan the GPU memory for the total and the speed for the active.' },
    plain: [
      { term: 'mixture of experts', means: 'Several MLPs per layer, with a router picking a few per token.', everyday: 'A clinic sending each patient to two specialists.', ai: 'Mixtral, DeepSeek-V3.' },
      { term: 'active parameters', means: 'Parameters actually used for one token.', everyday: 'Staff on duty, not staff on payroll.', ai: 'Sets compute per token.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Mixtral stored', value: '46.7B' },
      { label: 'Mixtral active', value: '12.9B', hot: true },
      { label: 'Experts used per token', value: '2 of 8' },
      { label: 'Balancing loss', value: '1.001' },
    ],
    view: () => row(
      table({ title: 'Mixtral 8x7B, counted', cols: ['parameters'],
        rows: [['46.7B'], ['12.9B'], ['28%']], lead: (i) => ['stored', 'used per token', 'share used'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_MOE, 'python', 'mixture_of_experts.py'), output(OUT_MOE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Speculative',
    title: 'Speculative decoding: guess cheap, check in one pass',
    kind: 'Step',
    body: [
      'Decoding is slow because the big model makes one pass per token (LLM Fundamentals, step 8). <strong>Speculative decoding</strong> lets a small <strong>draft</strong> model guess the next k tokens; the big model scores all k in <strong>one</strong> pass, keeps the guesses up to the first one it disagrees with, and adds its own next token for free.',
      'With greedy decoding the result is exactly the big model’s own output: here the same 64 tokens. It took <strong>30</strong> big-model passes instead of 64, with 28% of draft guesses accepted (about 2.1 tokens per pass).',
      'It was not faster here (388 ms vs 319 ms): the draft (239,360 parameters) is not cheap enough next to a 1M-parameter target on a CPU, and 28% acceptance is low. Real setups pair, say, a 1B draft with a 70B target on a GPU, where acceptance of 60% to 80% gives 2 to 3 times faster decoding.',
    ],
    example: { title: 'One round, k = 4', steps: [
      'Draft writes 4 tokens: a b c d.',
      'Target, in one pass, would have written: a b x …',
      'Keep a b, then the target’s own x.',
      '3 tokens for one big pass.',
    ] },
    note: { title: 'In AI', text: 'With sampling, an acceptance rule (accept with probability min(1, p_target / p_draft)) keeps the output distribution exactly the same. vLLM, TensorRT-LLM and llama.cpp support it; some models ship their own small draft heads (Medusa, EAGLE).' },
    plain: [
      { term: 'speculative decoding', means: 'A draft model proposes tokens; the big model verifies several at once.', everyday: 'An intern drafts, the boss approves in one read.', ai: 'Faster decoding, same output.' },
      { term: 'acceptance rate', means: 'Share of draft tokens the big model agrees with.', everyday: 'How often the intern’s draft is kept.', ai: 'Sets the speedup.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Big passes, plain', value: '64' },
      { label: 'Big passes, speculative', value: '30', hot: true },
      { label: 'Accepted', value: '28%' },
      { label: 'Same output', value: 'yes' },
    ],
    view: () => row(
      table({ title: '64 tokens, greedy', cols: ['big passes', 'time'],
        rows: [['64', '319 ms'], ['30', '388 ms']], lead: (i) => ['plain', 'speculative, k = 4'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_SPEC, 'python', 'speculative_decoding.py'), output(OUT_SPEC, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Sampling',
    title: 'Top-k, top-p, min-p and repetition penalty',
    kind: 'Step',
    body: [
      'After “The learning rate sets how big each”, the model is unsure: its top token has only 0.050 and just 14 tokens are above 1%. <strong>Top-k 40</strong> keeps 40 tokens, only 44% of the probability. <strong>Top-p 0.9</strong> (nucleus) keeps the smallest set reaching 90%, here <strong>410</strong> tokens, including many poor ones. <strong>Min-p 0.1</strong> keeps tokens with at least 10% of the top one’s probability: <strong>33</strong> here, and only a few when the model is sure.',
      'A <strong>repetition penalty</strong> divides the scores of tokens already used (multiplies negative ones). With penalty 1.3, greedy decoding went from 0.16 to <strong>1.00</strong> distinct word pairs, no loops, though the text drifts. Frequency and presence penalties in APIs are the same idea, subtracting from repeated tokens.',
      'Defaults that work: temperature 0.7 with top-p 0.9 or min-p 0.05 to 0.1 for chat; temperature 0 for extraction. Change one setting at a time and judge on real outputs.',
    ],
    example: { title: 'Order of operations', steps: [
      'Logits from the model.',
      'Apply repetition penalties.',
      'Divide by temperature.',
      'Cut with top-k / top-p / min-p, renormalise, sample.',
    ] },
    note: { title: 'In AI', text: 'Hosted APIs usually expose temperature, top_p and penalties; open-model servers (llama.cpp, vLLM) also offer min_p and top_k. Too strong a repetition penalty hurts code and lists, where repeated tokens are correct.' },
    plain: [
      { term: 'top-p', means: 'Sample from the smallest set of tokens whose probabilities reach p.', everyday: 'Shortlist until 90% of the votes are covered.', ai: 'Nucleus sampling.' },
      { term: 'min-p', means: 'Keep tokens at least a fraction of the top token’s probability.', everyday: 'Only candidates near the front-runner.', ai: 'Adapts to the model’s confidence.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Top-k 40 covers', value: '44%' },
      { label: 'Top-p 0.9 keeps', value: '410 tokens' },
      { label: 'Min-p 0.1 keeps', value: '33 tokens', hot: true },
      { label: 'Penalty 1.3', value: '1.00 distinct' },
    ],
    view: () => row(
      col(
        table({ title: 'tokens kept, flat distribution', cols: ['tokens'],
          rows: [['40'], ['410'], ['33']], lead: (i) => ['top-k 40', 'top-p 0.9', 'min-p 0.1'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
        callout('Embeddings, pre-norm blocks of attention and MLP on a residual stream, an output layer. Scale, experts and decoding tricks change the cost, not the design.', 'hot'),
      ),
      col(codeBox(PY_SAMP, 'python', 'sampling_methods.py'), output(OUT_SAMP, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about GPT architecture',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 6 and 8 come up most: draw the block, say where parameters go, explain induction heads and MoE. Be ready to count a model’s parameters from its config on a whiteboard (practice 1 and 3).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Say the shapes out loud as you draw: (batch, T) in, (batch, T, d) through every block, (batch, T, vocab) out, and (batch, heads, T, T) for attention. It shows you have built one.' },
    view: () => row(col(...GPTA_QA.slice(0, 5)), col(...GPTA_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only the math module.',
      'Exercises 1 to 3 are counting; 4 is the speculative decoding speedup; 5 checks you can apply top-p and min-p by hand.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Train the 2-layer attention-only model again and save each head’s attention map at steps 600 and 900. Find the previous-token head in layer 1 and the induction head in layer 2, and check that they appear together with the drop in loss.' },
    lines: part(11),
    view: () => row(
      col(...GPTA_PRACTICE_CARDS),
      col(
        codeBox(GPTA_PY_PRACTICE, 'python', 'practice.py'),
        output(GPTA_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
