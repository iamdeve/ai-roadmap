// 08 · Context Windows: how much text a model can read at once, and what long
// context costs. Token budgets, why attention grows with the square of the
// length, why a learned position table stops at its last row, RoPE and
// relative distance, stretching RoPE past its training length (position
// interpolation, NTK base scaling, a short fine-tune), trimming chat history,
// long documents (stuffing vs map-reduce vs RAG), needle-in-a-haystack tests,
// and KV cache memory with GQA and sliding windows.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). The models are small ones
// trained on this course's own text; prices marked ASSUMED are inputs for the
// sum, not quotes. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_BUDGET = String.raw`# The context window is the most tokens a model can take in one request:
# system prompt + history + documents + the new question + the answer it writes.
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
text = open('corpus.txt').read()
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tokenizer.decoder = decoders.ByteLevel()
tokenizer.train_from_iterator([text], trainers.BpeTrainer(vocab_size=2048, special_tokens=['<|end|>', '<|system|>', '<|user|>', '<|assistant|>'],
                              show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
count = lambda s: len(tokenizer.encode(s).ids)

def budget(window, system, history, docs, question, max_output):
    used = system + history + docs + question
    left = window - used - max_output
    status = 'fits' if left >= 0 else f'over by {-left:,}'
    print(f'window {window:>7,}: input {used:>7,} + reserved output {max_output:>5,} -> {status}')
paragraphs = text.split('\n')                                  # one paragraph per line
docs = count('\n\n'.join(paragraphs[:400]))                       # 400 paragraphs of course text as "documents"
print(f'course text: {count(text):,} tokens; 400 paragraphs: {docs:,} tokens')
for window in (8_192, 32_768, 131_072):
    budget(window, system=400, history=2_500, docs=docs, question=60, max_output=1_000)`;
const OUT_BUDGET = String.raw`course text: 263,332 tokens; 400 paragraphs: 17,643 tokens
window   8,192: input  20,603 + reserved output 1,000 -> over by 13,411
window  32,768: input  20,603 + reserved output 1,000 -> fits
window 131,072: input  20,603 + reserved output 1,000 -> fits`;
const PY_COST = String.raw`# Why long context is expensive: attention compares every token with every
# earlier token, so its work grows with the square of the length.
import time, math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
q = k = v = None
prev = None
for T in (512, 1024, 2048, 4096):
    q, k, v = (torch.randn(1, 4, T, 64) for _ in range(3))
    F.scaled_dot_product_attention(q, k, v, is_causal=True)      # warm up
    t0 = time.perf_counter()
    for _ in range(5): F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ms = (time.perf_counter() - t0) / 5 * 1000
    print(f'T = {T:>5}: attention {ms:7.1f} ms' + (f'  ({ms / prev:.1f}x the time for 2x the tokens)' if prev else ''))
    prev = ms
for T in (8_192, 131_072):
    print(f'T = {T:>7,}: score matrix per head per layer = {T * T * 2 / 1e9:6.2f} GB if stored in 16-bit (FlashAttention avoids storing it)')`;
const OUT_COST = String.raw`T =   512: attention     1.2 ms
T =  1024: attention     4.0 ms  (3.2x the time for 2x the tokens)
T =  2048: attention     9.9 ms  (2.5x the time for 2x the tokens)
T =  4096: attention    33.8 ms  (3.4x the time for 2x the tokens)
T =   8,192: score matrix per head per layer =   0.13 GB if stored in 16-bit (FlashAttention avoids storing it)
T = 131,072: score matrix per head per layer =  34.36 GB if stored in 16-bit (FlashAttention avoids storing it)`;
const PY_TABLE = String.raw`# A GPT with LEARNED position embeddings has a fixed table: one row per position.
# The small GPT from LLM Fundamentals has 128 rows, so position 128 does not exist.
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), h
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))
class GPT(nn.Module):
    def __init__(self, V=2048, d=128, layers=4, heads=4, ctx=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))
gpt = GPT(); gpt.load_state_dict(torch.load('ckpt/base.pt')); gpt.eval()
ids = torch.tensor(tokenizer.encode(text).ids); val = ids[int(0.9 * len(ids)):]
print('position table:', tuple(gpt.pos.weight.shape))
for T in (128, 129):
    try:
        with torch.no_grad(): gpt(val[:T][None]); print(f'{T} tokens: ok')
    except IndexError as e:
        print(f'{T} tokens: IndexError ({str(e)[:40]}...)')
print('so a 300-token text must be cut, or read in overlapping windows of 128')`;
const OUT_TABLE = String.raw`position table: (128, 128)
128 tokens: ok
129 tokens: IndexError (index out of range in self...)
so a 300-token text must be cut, or read in overlapping windows of 128`;
const PY_ROPE = String.raw`# RoPE (rotary position embedding): rotate each pair of numbers in q and k by
# an angle proportional to the position. Then q.k depends only on the DISTANCE.
def rope(x, pos, base=10000.0):
    d = x.shape[-1]; inv = base ** (-torch.arange(0, d, 2).float() / d)   # one speed per pair of dimensions
    ang = pos[:, None].float() * inv[None]; c, s = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
qv, kv = torch.randn(64), torch.randn(64)
for m, n in [(5, 2), (105, 102), (1005, 1002), (5, 4)]:
    score = (rope(qv[None], torch.tensor([m])) @ rope(kv[None], torch.tensor([n])).T).item()
    print(f'query at {m:>4}, key at {n:>4} (distance {m - n}): score {score:+.4f}')
d = 64; inv = 10000 ** (-torch.arange(0, d, 2).float() / d)
print(f'fastest pair turns once every {2 * math.pi / inv[0]:.1f} positions, slowest once every {2 * math.pi / inv[-1]:,.0f}')`;
const OUT_ROPE = String.raw`query at    5, key at    2 (distance 3): score +5.3440
query at  105, key at  102 (distance 3): score +5.3440
query at 1005, key at 1002 (distance 3): score +5.3441
query at    5, key at    4 (distance 1): score +7.4654
fastest pair turns once every 6.3 positions, slowest once every 47,117`;
const PY_STRETCH = String.raw`# Train a small RoPE GPT on 64-token windows only, then test it on longer text.
# Loss is measured on the LAST 64 positions of the same 16 held-out windows.
import os, copy
class RBlock(Block):
    def forward(self, x, pos, base):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos, base), rope(k, pos, base)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))
class RoPEGPT(nn.Module):
    def __init__(self, V=2048, d=128, layers=4, heads=4):
        super().__init__()
        self.tok = nn.Embedding(V, d); self.blocks = nn.ModuleList(RBlock(d, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False); self.head.weight = self.tok.weight
    def forward(self, idx, scale=1.0, base=10000.0):              # scale < 1: position interpolation; base: NTK-style
        x = self.tok(idx); pos = torch.arange(idx.shape[1]) * scale
        for b in self.blocks: x = b(x, pos, base)
        return self.head(self.norm(x))

train_ids = ids[:int(0.9 * len(ids))]
def fit(model, steps, T, B, lr, **kw):
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        i = torch.randint(len(train_ids) - T - 1, (B,))
        x = torch.stack([train_ids[j:j + T] for j in i]); y = torch.stack([train_ids[j + 1:j + T + 1] for j in i])
        loss = F.cross_entropy(model(x, **kw).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    return model.eval()
torch.manual_seed(0); rope_gpt = RoPEGPT()
if os.path.exists('ckpt/rope64.pt'): rope_gpt.load_state_dict(torch.load('ckpt/rope64.pt')); rope_gpt.eval()
else: fit(rope_gpt, 1500, 64, 32, 3e-3); torch.save(rope_gpt.state_dict(), 'ckpt/rope64.pt')

g = torch.Generator().manual_seed(1); starts = torch.randint(len(val) - 513, (16,), generator=g)
@torch.no_grad()
def last64(model, L, **kw):
    x = torch.stack([val[j:j + L] for j in starts]); y = torch.stack([val[j + 1:j + L + 1] for j in starts])
    return F.cross_entropy(model(x, **kw).transpose(1, 2), y, reduction='none')[:, -64:].mean().item()
print('length   plain RoPE   interpolation   NTK base')
for L in (64, 128, 256, 512):
    print(f'{L:>6}   {last64(rope_gpt, L):10.3f}   {last64(rope_gpt, L, scale=64 / L):13.3f}   {last64(rope_gpt, L, base=10000 * (L / 64) ** (32 / 30)):8.3f}')`;
const OUT_STRETCH = String.raw`length   plain RoPE   interpolation   NTK base
    64        5.291           5.291      5.291
   128        4.877           4.974      4.820
   256        5.111           5.284      4.911
   512        5.699           5.844      5.791`;
const PY_FT = String.raw`# Fine-tuning briefly at the longer length fixes most of it. 150 steps at 256
# tokens, with interpolated positions (scale 1/4) and without.
torch.manual_seed(0); pi = fit(copy.deepcopy(rope_gpt).train(), 150, 256, 16, 1e-3, scale=0.25)
torch.manual_seed(0); plain = fit(copy.deepcopy(rope_gpt).train(), 150, 256, 16, 1e-3)
print(f'256 tokens, no fine-tuning:                    {last64(rope_gpt, 256):.3f}')
print(f'256 tokens, 150 steps fine-tuning, plain:      {last64(plain, 256):.3f}')
print(f'256 tokens, 150 steps fine-tuning, interpolated: {last64(pi, 256, scale=0.25):.3f}')`;
const OUT_FT = String.raw`256 tokens, no fine-tuning:                    5.111
256 tokens, 150 steps fine-tuning, plain:      4.577
256 tokens, 150 steps fine-tuning, interpolated: 4.553`;
const PY_CHAT = String.raw`# A chat that grows past its budget: keep the system prompt, drop the oldest
# turns first, or replace them with a short summary.
turns = [(f'user: question {i} about gradient descent and learning rates?', 'assistant: ' + ' '.join(paragraphs[i].split()[:80])) for i in range(30)]
SYSTEM = 'You are a patient tutor for an AI course.'
def fit_history(turns, budget, summary=None):
    kept, used = [], count(SYSTEM) + (count(summary) if summary else 0)
    for u, a in reversed(turns):                                   # newest first
        cost = count(u) + count(a)
        if used + cost > budget: break
        kept.insert(0, (u, a)); used += cost
    return kept, used
full = count(SYSTEM) + sum(count(u) + count(a) for u, a in turns)
kept, used = fit_history(turns, 1_200)
print(f'30 turns = {full:,} tokens; budget 1,200 keeps the last {len(kept)} turns ({used:,} tokens)')
summary = 'Summary of earlier turns: the student asked about gradient descent, learning rates and loss curves; key points were explained with examples.'
kept2, used2 = fit_history(turns, 1_200, summary)
print(f'with a {count(summary)}-token summary of older turns: last {len(kept2)} turns + summary ({used2:,} tokens)')`;
const OUT_CHAT = String.raw`30 turns = 2,029 tokens; budget 1,200 keeps the last 21 turns (1,195 tokens)
with a 38-token summary of older turns: last 20 turns + summary (1,113 tokens)`;
const PY_LONG = String.raw`# A document too long for the window: three ways to answer a question about it.
# Token counts are real; the price per million input tokens is ASSUMED.
price = 1.00
whole = count(text); chunk = 8_000
n_chunks = math.ceil(whole / chunk)
ways = {
    'stuff it all in one prompt':       (1, whole, 'needs a window over 263k tokens'),
    'map-reduce over 8k chunks':        (n_chunks + 1, whole + n_chunks * 150, f'{n_chunks} chunk calls + 1 combine call'),
    'retrieve the top 5 chunks (RAG)':  (1, 5 * 500 + 200, 'one call, needs a search index'),
}
for name, (calls, tokens, note) in ways.items():
    print(f'{name:<32} {calls:>3} calls  {tokens:>8,} input tokens  {tokens * price / 1e6 * 1000:>7.2f} dollars per 1,000 questions  | {note}')`;
const OUT_LONG = String.raw`stuff it all in one prompt         1 calls   263,332 input tokens   263.33 dollars per 1,000 questions  | needs a window over 263k tokens
map-reduce over 8k chunks         34 calls   268,282 input tokens   268.28 dollars per 1,000 questions  | 33 chunk calls + 1 combine call
retrieve the top 5 chunks (RAG)    1 calls     2,700 input tokens     2.70 dollars per 1,000 questions  | one call, needs a search index`;
const PY_NEEDLE = String.raw`# Needle in a haystack: hide one fact at different depths of long filler text
# and ask for it. This builds the test grid; run it against the model you use.
import random
random.seed(0)
needle = 'The secret project code is BLUE-HERON-42.'
question = 'What is the secret project code?'
filler = paragraphs[:4000]
def haystack(n_tokens, depth):
    body, used = [], 0
    for p in filler:
        if used >= n_tokens: break
        body.append(p); used += count(p)
    body.insert(int(depth * len(body)), needle)
    return '\n\n'.join(body), used
grid = [(n, d) for n in (1_000, 4_000, 16_000) for d in (0.0, 0.25, 0.5, 0.75, 1.0)]
for n in (1_000, 4_000, 16_000):
    sizes = [count(haystack(n, d)[0]) for d in (0.0, 0.5, 1.0)]
    print(f'target {n:>6,} tokens: prompts of {min(sizes):,}-{max(sizes):,} tokens, needle at depths 0%, 25%, 50%, 75%, 100%')
score = lambda reply: 'BLUE-HERON-42' in reply.upper()
print(f'{len(grid)} test prompts; score = exact code in the reply, e.g. {score("It is blue-heron-42.")} / {score("It is BLUE-HERON-24.")}')`;
const OUT_NEEDLE = String.raw`target  1,000 tokens: prompts of 1,070-1,070 tokens, needle at depths 0%, 25%, 50%, 75%, 100%
target  4,000 tokens: prompts of 4,248-4,248 tokens, needle at depths 0%, 25%, 50%, 75%, 100%
target 16,000 tokens: prompts of 16,860-16,860 tokens, needle at depths 0%, 25%, 50%, 75%, 100%
15 test prompts; score = exact code in the reply, e.g. True / False`;
const PY_KV = String.raw`# Memory for long context: the KV cache grows linearly with the length.
# Llama 3.1 8B config: 32 layers, 32 query heads, 8 KV heads, head size 128, 16-bit.
def kv_gb(tokens, kv_heads, window=None):
    kept = min(tokens, window) if window else tokens
    return 2 * 32 * kv_heads * 128 * kept * 2 / 1e9
print('tokens      full MHA (32 KV heads)   GQA (8)   GQA + 4k sliding window')
for T in (8_192, 32_768, 131_072):
    print(f'{T:>7,}   {kv_gb(T, 32):>14.1f} GB   {kv_gb(T, 8):>8.1f} GB   {kv_gb(T, 8, 4096):>8.2f} GB')
mask_full = torch.ones(8, 8).tril(); mask_win = mask_full.triu(-2)  # window of 3: itself + 2 before
print('keys each query sees, full causal:', mask_full.sum(1).int().tolist(), ' window 3:', mask_win.sum(1).int().tolist())`;
const OUT_KV = String.raw`tokens      full MHA (32 KV heads)   GQA (8)   GQA + 4k sliding window
  8,192              4.3 GB        1.1 GB       0.54 GB
 32,768             17.2 GB        4.3 GB       0.54 GB
131,072             68.7 GB       17.2 GB       0.54 GB
keys each query sees, full causal: [1, 2, 3, 4, 5, 6, 7, 8]  window 3: [1, 2, 3, 3, 3, 3, 3, 3]`;
const CTX_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. 131,072-token window: 2,000 system, 5 chunks of 800, 100 question, 4,000 reserved for output
print(f'P1 room for history: {131_072 - 2_000 - 5 * 800 - 100 - 4_000:,} tokens')

# P2. attention takes 34 ms at 4,096 tokens and grows with the square of the length
print(f'P2 at 32,768 tokens: about {34 * (32_768 / 4_096) ** 2:,.0f} ms')

# P3. KV cache: 32 layers, 8 KV heads, head size 128, 2 bytes, 32,768 tokens, 4 users
gb = 2 * 32 * 8 * 128 * 2 * 32_768 * 4 / 1e9
print(f'P3 {gb:.1f} GB')

# P4. trained at 4,096 positions, run at 16,384 with position interpolation
scale = 4_096 / 16_384
print(f'P4 scale {scale}; position 10,000 is fed in as {10_000 * scale:,.0f}')

# P5. 100,000-token document, 1,000 questions, 3.00 dollars per million input tokens
stuff, rag = 100_000 * 1_000 * 3.00 / 1e6, 4_000 * 1_000 * 3.00 / 1e6
print(f'P5 stuffing {stuff:,.0f} dollars, RAG with 4,000 tokens {rag:,.0f} dollars')`;
const CTX_OUT_PRACTICE = String.raw`P1 room for history: 120,972 tokens
P2 at 32,768 tokens: about 2,176 ms
P3 17.2 GB
P4 scale 0.25; position 10,000 is fed in as 2,500
P5 stuffing 300 dollars, RAG with 4,000 tokens 12 dollars`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['a token budget', PY_BUDGET],
  ['the cost of long context', PY_COST],
  ['a learned position table', PY_TABLE],
  ['RoPE and relative distance', PY_ROPE],
  ['past the trained length', PY_STRETCH],
  ['a short long-context fine-tune', PY_FT],
  ['trimming chat history', PY_CHAT],
  ['a document bigger than the window', PY_LONG],
  ['needle in a haystack', PY_NEEDLE],
  ['KV cache, GQA and sliding windows', PY_KV],
  ['practice: solutions', CTX_PY_PRACTICE],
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

const CTX_QA = [
  card('1. What is a context window?', 'The most tokens a model can handle in one request, counting everything: system prompt, chat history, retrieved documents, the question and the answer it writes. Input plus output must fit, so you reserve room for the output. 400 paragraphs of course text (17,643 tokens) plus the rest did not fit in 8,192 but fit in 32,768 (step 1).'),
  card('2. Why is long context expensive?', 'Self-attention compares every token with every earlier one, so compute grows with the square of the length: doubling from 2,048 to 4,096 tokens took about 3.4 times as long (step 2). FlashAttention avoids storing the T×T score matrix, but the work is still quadratic. The KV cache also grows linearly with length (step 10).'),
  card('3. Why can’t a model just read more tokens than it was trained on?', 'With a learned position table there is no row for a later position: the course GPT has 128 rows and fails at token 129 (step 3). With RoPE the maths runs at any length, but the model has never seen those angles or distances, so quality drops: loss rose from 4.877 at 128 tokens to 5.699 at 512 for a model trained on 64 (step 5).'),
  card('4. How does RoPE encode position?', 'It rotates each pair of numbers in the query and key by an angle proportional to the token’s position, with a different speed for each pair. The dot product then depends only on the distance between query and key: the same score at positions 5/2, 105/102 and 1005/1002 (step 4). No position table, so no hard limit.'),
  card('5. How do models get longer context windows?', 'Train on short text, then extend: position interpolation squeezes new positions into the trained range (scale = trained length / new length); NTK-aware scaling raises the RoPE base so the slow pairs stretch more than the fast ones; YaRN combines these. All work best with a short fine-tune at the new length: 150 steps took loss at 256 tokens from 5.111 to about 4.55 (steps 5 and 6).'),
  card('6. What is lost in the middle?', 'Long-context models use information at the start and end of the prompt better than in the middle (Liu et al., 2023, a U-shaped curve). So put the most important text first or last, keep prompts short with retrieval, and test your own model with a needle-in-a-haystack grid of lengths and depths (step 9).'),
  card('7. How do you handle a chat that outgrows the window?', 'Keep the system prompt, keep the newest turns, and drop or summarise the oldest. With a 1,200-token budget, 30 turns (2,029 tokens) were cut to the last 21; with a 38-token summary of older turns, the last 20 fit plus the summary (step 7). Store long-term facts outside the prompt and retrieve them when needed.'),
  card('8. Long context or RAG?', 'Stuffing a whole 263k-token corpus costs about 263 dollars per 1,000 questions at an assumed 1 dollar per million input tokens; map-reduce over 8k chunks costs as much and needs 34 calls; retrieving 5 chunks costs about 2.70 (step 8). Long context is simpler for one long document read a few times; RAG wins on cost, speed and huge or changing collections. Many systems combine them.'),
  card('9. What is a needle-in-a-haystack test, and its limits?', 'Hide one fact at different depths of filler text of different lengths and ask for it; score exact retrieval for each cell of the grid (15 prompts in step 9). It shows whether the model can find a fact, not whether it can reason over many facts spread through the text, so add multi-fact and summarisation tests too.'),
  card('10. How do GQA and sliding-window attention help with long context?', 'Grouped-query attention shares key and value heads between query heads, cutting the KV cache: for a Llama 3.1 8B-sized model at 131,072 tokens, 68.7 GB with 32 KV heads vs 17.2 GB with 8. A sliding window keeps only the last W keys per layer, so memory stops growing (0.54 GB with a 4k window) but distant tokens are reached only indirectly through layers (step 10).'),
];

const CTX_PRACTICE_CARDS = [
  card('P1. Token budget', 'A 131,072-token window. System prompt 2,000 tokens, 5 retrieved chunks of 800, a 100-token question, and 4,000 reserved for the answer. How many tokens are left for chat history?'),
  card('P2. Quadratic cost', 'Attention takes 34 ms at 4,096 tokens. Assuming time grows with the square of the length, about how long at 32,768 tokens?'),
  card('P3. KV cache', 'A model with 32 layers, 8 KV heads, head size 128, 16-bit values. KV cache size for 4 users at 32,768 tokens each?'),
  card('P4. Position interpolation', 'A model trained on 4,096 positions is run at 16,384 with position interpolation. What is the scale, and what position is token 10,000 fed in as?'),
  card('P5. Stuff or retrieve', 'A 100,000-token document, 1,000 questions, 3.00 dollars per million input tokens. Cost of sending the whole document each time vs retrieving 4,000 tokens?'),
  card('Check yourself', 'P1: 120,972 tokens. P2: about 2,176 ms (64 times). P3: 17.2 GB. P4: 0.25, fed in as 2,500. P5: 300 vs 12 dollars.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-context-windows',
  code,
  factsTitle: 'Context windows',
  factsFoot: 'Budget every token, reserve room for the answer, remember that attention is quadratic and the KV cache grows with length, and test long prompts instead of trusting the advertised window.',
  steps: [
  {
    label: 'Budget',
    title: 'What a context window is: a token budget',
    kind: 'Concept',
    body: [
      'The <strong>context window</strong> is the most tokens a model can handle in one request. It counts <strong>everything</strong>: the system prompt, the chat history, any documents you paste or retrieve, the new question, and the answer the model writes.',
      'So you budget like money: input + reserved output ≤ window. The whole course text is 263,332 tokens. 400 of its paragraphs are 17,643 tokens; with a 400-token system prompt, 2,500 of history, a 60-token question and 1,000 reserved for the answer, that is <strong>over an 8,192 window by 13,411</strong> but fits in 32,768.',
      'If you forget to reserve output room, the answer is cut off mid-sentence (finish reason “length”) or the API refuses the request. Count tokens with the model’s own tokenizer, not words or characters (07 Tokenization).',
    ],
    example: { title: 'Typical windows (late 2026)', steps: [
      'Small local models: 4k–32k tokens.',
      'Most open models: 32k–128k (Llama 3.1: 128k).',
      'Large hosted models: 200k to 1M or more.',
      'The usable window is often smaller than the advertised one (step 9).',
    ] },
    note: { title: 'In AI', text: 'Output limits are separate and smaller: a model with a 128k window may write at most 4k–16k tokens per reply. Check both numbers on the model card.' },
    plain: [
      { term: 'context window', means: 'The most tokens a model reads and writes in one request.', everyday: 'The size of the desk you work on.', ai: 'max_position_embeddings, context length.' },
      { term: 'max output tokens', means: 'The cap on the answer’s length.', everyday: 'A word limit on an essay.', ai: 'max_tokens in an API call.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Course text', value: '263,332 tokens' },
      { label: 'This request', value: '20,603 + 1,000' },
      { label: '8,192 window', value: 'over by 13,411', hot: true },
      { label: '32,768 window', value: 'fits' },
    ],
    view: () => row(
      table({ title: 'one request, three windows', cols: ['result'],
        rows: [['over by 13,411'], ['fits'], ['fits']], lead: (i) => ['8,192', '32,768', '131,072'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_BUDGET, 'python', 'token_budget.py'), output(OUT_BUDGET, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i > 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Cost',
    title: 'Why long context is expensive',
    kind: 'Concept',
    body: [
      'Self-attention compares every token with every earlier token, so the work grows with the <strong>square</strong> of the length: twice the tokens means about four times the attention work (06 Transformers).',
      'Measured on this CPU, doubling the length took between about 2.5 and 3.4 times as long (small sizes have fixed overheads, so the ratio climbs towards 4 as T grows). At 4,096 tokens one attention call for 4 heads took <strong>33.8 ms</strong>.',
      'Stored naively, the score matrix for one head in one layer would be 0.13 GB at 8,192 tokens and <strong>34 GB at 131,072</strong>. FlashAttention computes it in tiles and never stores it, which is what makes long windows possible, but the compute is still quadratic.',
    ],
    example: { title: 'Where the time goes in a long request', steps: [
      'Prefill: read the whole prompt once (attention is quadratic here).',
      'Decode: each new token attends to all earlier ones (linear per token).',
      'Long prompts → slow time to first token.',
      'Long prompts → a big KV cache (step 10).',
    ] },
    note: { title: 'Interview tip', text: 'Say both costs: compute grows with T² in prefill, memory for the KV cache grows with T. Then name the fixes: FlashAttention (memory of the scores), GQA and quantised KV cache (cache size), sliding windows (both).' },
    plain: [
      { term: 'quadratic', means: 'Growing with the square of the size.', everyday: 'Handshakes in a room: double the people, about four times the handshakes.', ai: 'O(T²) attention.' },
      { term: 'FlashAttention', means: 'Computing attention in tiles without storing the full score matrix.', everyday: 'Adding up a big table one block at a time.', ai: 'Fused attention kernels.' },
    ],
    lines: part(2),
    facts: [
      { label: '512 tokens', value: '1.2 ms' },
      { label: '4,096 tokens', value: '33.8 ms', hot: true },
      { label: 'Scores, 8,192', value: '0.13 GB' },
      { label: 'Scores, 131,072', value: '34.36 GB' },
    ],
    view: () => row(
      table({ title: 'attention time (4 heads, size 64)', cols: ['ms'],
        rows: [['1.2'], ['4.0'], ['9.9'], ['33.8']], lead: (i) => ['512', '1,024', '2,048', '4,096'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_COST, 'python', 'attention_cost.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Table',
    title: 'A learned position table has a hard limit',
    kind: 'Step',
    body: [
      'GPT-2 style models add a <strong>learned position embedding</strong>: a table with one row per position. The small course GPT from LLM Fundamentals has 128 rows, so a 128-token input works and a <strong>129-token input crashes</strong> with an index error.',
      'Even if you added rows, they would be untrained random vectors. That is why such models have a fixed context length and why longer text must be cut or read in overlapping windows (a sliding window with a stride).',
      'Modern LLMs (Llama, Mistral, Qwen, Gemma) use <strong>RoPE</strong> instead: no table, positions enter as rotations (step 4). There is no crash at any length, but quality still depends on the lengths seen in training (step 5).',
    ],
    example: { title: 'Reading 300 tokens with a 128-token model', steps: [
      'Window 1: tokens 0–127.',
      'Window 2: tokens 64–191 (stride 64).',
      'Window 3: tokens 128–255, window 4: 192–299.',
      'Each token keeps some earlier context; nothing sees all 300.',
    ] },
    note: { title: 'In AI', text: 'BERT has the same limit (512 positions), which is why long documents are split into chunks for classification and embeddings (07 Semantic Search).' },
    plain: [
      { term: 'learned position embedding', means: 'A trained vector for each position, added to the token embedding.', everyday: 'Numbered seats in a cinema.', ai: 'nn.Embedding(context, d).' },
      { term: 'stride', means: 'How far each window moves.', everyday: 'Steps when reading with a ruler under the lines.', ai: 'Overlapping chunks.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Table rows', value: '128' },
      { label: '128 tokens', value: 'ok' },
      { label: '129 tokens', value: 'IndexError', hot: true },
      { label: 'Fix', value: 'cut or slide' },
    ],
    view: () => row(
      table({ title: 'course GPT (learned positions)', cols: ['result'],
        rows: [['ok'], ['IndexError']], lead: (i) => ['128 tokens', '129 tokens'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_TABLE, 'python', 'position_table.py'), output(OUT_TABLE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'RoPE',
    title: 'RoPE: scores that depend on distance',
    kind: 'Concept',
    body: [
      '<strong>Rotary position embedding</strong> rotates each pair of numbers in the query and key vectors by an angle equal to position × a speed. Each pair has its own speed, from fast to very slow.',
      'Rotating both by their own positions means the dot product depends only on the <strong>difference</strong>: the same query and key give <strong>+5.3440</strong> at positions 5 and 2 and at 105 and 102, and +5.3441 at 1005 and 1002 (rounding error only), all distance 3. At distance 1 the score is different.',
      'With base 10,000 and head size 64, the fastest pair turns once every 6.3 positions and the slowest once every <strong>47,117</strong>. Fast pairs tell near neighbours apart; slow pairs carry long-range position. That spread is what the tricks in step 5 change.',
    ],
    example: { title: 'Clock hands', steps: [
      'Each pair is a clock hand turning at its own speed.',
      'Position = where all the hands point.',
      'Distance = how far each hand turned between two tokens.',
      'Attention reads the distance, not the absolute time.',
    ] },
    note: { title: 'Interview tip', text: 'RoPE is applied to queries and keys only, inside every attention layer, not added to the input. You met the code in 07 Transformer Architecture; here the point is what happens beyond the trained length.' },
    plain: [
      { term: 'RoPE', means: 'Encoding position by rotating query and key pairs.', everyday: 'Telling time by clock hands.', ai: 'Llama, Mistral, Qwen.' },
      { term: 'rope base', means: 'Sets the range of rotation speeds.', everyday: 'Gear ratio.', ai: 'rope_theta (10,000; Llama 3: 500,000).' },
    ],
    lines: part(4),
    facts: [
      { label: 'Distance 3 (three places)', value: '+5.3440' },
      { label: 'Distance 1', value: '+7.4654' },
      { label: 'Fastest pair', value: '6.3 positions' },
      { label: 'Slowest pair', value: '47,117', hot: true },
    ],
    view: () => row(
      table({ title: 'same q and k, different positions', cols: ['score'],
        rows: [['+5.3440'], ['+5.3440'], ['+5.3441'], ['+7.4654']], lead: (i) => ['5 → 2', '105 → 102', '1005 → 1002', '5 → 4'][i], rowTone: (i) => (i < 3 ? 'keep' : '') }),
      col(codeBox(PY_ROPE, 'python', 'rope_distance.py'), output(OUT_ROPE, { title: 'Output', tone: (i) => (i < 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Stretch',
    title: 'Reading past the trained length',
    kind: 'Step',
    body: [
      'A small RoPE GPT trained only on <strong>64-token</strong> windows is tested on longer text, scoring the last 64 tokens of the same held-out windows. More context first helps (loss 5.291 → 4.877 at 128), then hurts: <strong>5.699 at 512</strong>, worse than at 64. The model meets distances it never saw.',
      '<strong>Position interpolation</strong> multiplies positions by trained / new length, so they stay in the trained range. Without fine-tuning it was worse here (5.844 at 512): the model has never seen fractional positions. <strong>NTK-aware scaling</strong> raises the base instead, stretching slow pairs more than fast ones; it was best at 128 and 256 (4.911) but not at 512.',
      'The lesson: these tricks are <strong>starting points</strong>. Real models are fine-tuned at the new length after changing the positions (step 6). YaRN and Llama 3.1’s rope scaling are refined versions of the same idea.',
    ],
    example: { title: 'The three numbers to compare', steps: [
      'Plain: positions 0…L−1 as they are.',
      'Interpolation: positions × 64 / L.',
      'NTK: base × (L / 64)^(32/30).',
      'Same model, same text, last 64 tokens scored.',
    ] },
    note: { title: 'Watch out', text: 'This is a 4-layer model trained for 1,500 steps; big models behave more smoothly but show the same pattern. Always measure on your own long inputs before trusting a stretched window.' },
    plain: [
      { term: 'extrapolation', means: 'Running beyond the range seen in training.', everyday: 'Driving faster than you ever practised.', ai: 'Context-length extrapolation.' },
      { term: 'position interpolation', means: 'Squeezing new positions into the trained range.', everyday: 'Shrinking a big map to fit the old frame.', ai: 'PI, linear rope scaling.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Trained on', value: '64 tokens' },
      { label: 'Plain at 128', value: '4.877' },
      { label: 'Plain at 512', value: '5.699', hot: true },
      { label: 'NTK at 256', value: '4.911' },
    ],
    view: () => row(
      table({ title: 'loss on last 64 tokens', cols: ['plain', 'interp.', 'NTK'],
        rows: [['5.291', '5.291', '5.291'], ['4.877', '4.974', '4.820'], ['5.111', '5.284', '4.911'], ['5.699', '5.844', '5.791']], lead: (i) => ['64', '128', '256', '512'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_STRETCH, 'python', 'rope_stretch.py'), output(OUT_STRETCH, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Fine-tune',
    title: 'A short fine-tune at the new length',
    kind: 'Step',
    body: [
      'Long-context models are made in two stages: pretrain on short text (cheap), then <strong>continue training on long text</strong> for a small fraction of the steps. Llama 3.1, for example, extended from 8k to 128k in a late stage of pretraining.',
      'Here 150 steps at 256 tokens (a tenth of the original training) take loss at 256 tokens from 5.111 to <strong>4.577</strong> with plain positions and <strong>4.553</strong> with interpolated positions (scale 1/4).',
      'On this small model the two end close; on large models interpolation (or YaRN) usually needs far fewer steps because the model starts from angles it already knows. Long-context fine-tuning also needs <strong>long training texts</strong> (books, code repositories), not short chats padded together.',
    ],
    example: { title: 'A context extension recipe', steps: [
      'Pick the new length and a rope scaling method.',
      'Collect long documents of that length.',
      'Train a few hundred to a few thousand steps.',
      'Check short-text quality has not dropped, then test long prompts (step 9).',
    ] },
    note: { title: 'In AI', text: 'In Hugging Face configs this shows up as rope_scaling (type linear, dynamic, yarn or llama3) and max_position_embeddings. Changing them without fine-tuning is possible but usually costs quality.' },
    plain: [
      { term: 'continued pretraining', means: 'More training on new data with the same objective.', everyday: 'A refresher course.', ai: 'Long-context stage.' },
      { term: 'YaRN', means: 'A rope scaling method mixing interpolation and NTK by frequency.', everyday: 'Stretching each gear differently.', ai: 'rope_scaling type yarn.' },
    ],
    lines: part(6),
    facts: [
      { label: 'No fine-tune', value: '5.111' },
      { label: 'Plain, 150 steps', value: '4.577' },
      { label: 'Interpolated, 150 steps', value: '4.553', hot: true },
      { label: 'Steps used', value: '150 of 1,650' },
    ],
    view: () => row(
      table({ title: 'loss at 256 tokens', cols: ['loss'],
        rows: [['5.111'], ['4.577'], ['4.553']], lead: (i) => ['no fine-tune', 'fine-tune, plain', 'fine-tune, interpolated'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_FT, 'python', 'long_finetune.py'), output(OUT_FT, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Chat',
    title: 'Keeping a long chat inside the budget',
    kind: 'Step',
    body: [
      'Chat APIs are <strong>stateless</strong>: your app sends the whole history every turn, so a long conversation eventually overflows the window and costs more each turn.',
      'The simplest policy: always keep the system prompt, then add turns from the <strong>newest backwards</strong> until the budget is full. 30 turns of 2,029 tokens in a 1,200-token budget keep the last <strong>21</strong>.',
      'Better: replace the dropped turns with a short <strong>summary</strong> (written by the model when turns fall out). A 38-token summary plus the last 20 turns fit in 1,113 tokens and keep the gist. For facts that must survive (a name, a preference), store them outside the prompt and retrieve them.',
    ],
    example: { title: 'Memory layers in a chat app', steps: [
      'Always: system prompt.',
      'Recent: last N turns word for word.',
      'Older: a running summary.',
      'Long-term: facts in a database, retrieved when relevant.',
    ] },
    note: { title: 'Watch out', text: 'Never drop half of a turn, a tool call without its result, or the message the model is answering. Trim whole turns, and keep tool call and result together.' },
    plain: [
      { term: 'stateless API', means: 'The server keeps nothing between calls.', everyday: 'Re-explaining the story to a new listener each time.', ai: 'Chat completions.' },
      { term: 'conversation summary', means: 'A short text standing in for older turns.', everyday: 'Minutes of a meeting.', ai: 'Summary memory.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Whole chat', value: '2,029 tokens' },
      { label: 'Budget', value: '1,200' },
      { label: 'Newest turns kept', value: '21', hot: true },
      { label: 'With summary', value: '20 + summary' },
    ],
    view: () => row(
      table({ title: '30 turns, 1,200-token budget', cols: ['kept', 'tokens'],
        rows: [['last 21 turns', '1,195'], ['summary + last 20', '1,113']], lead: (i) => ['drop oldest', 'summarise oldest'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_CHAT, 'python', 'trim_history.py'), output(OUT_CHAT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Long docs',
    title: 'A document bigger than the window',
    kind: 'Step',
    body: [
      'Three ways to answer questions about the 263k-token course text, at an <strong>assumed</strong> 1 dollar per million input tokens: <strong>stuff</strong> it all in one prompt (needs a 263k+ window, about 263 dollars per 1,000 questions), <strong>map-reduce</strong> over 8k chunks (34 calls, about 268 dollars, slow but works with any window), or <strong>retrieve</strong> the top 5 chunks (one call, about 2.70 dollars).',
      'Retrieval is about <strong>100 times cheaper</strong> here and faster, but it can miss the right chunk. Stuffing sees everything but costs most and can still miss facts in the middle (step 9). Map-reduce suits “summarise all of it”; retrieval suits “find this answer”.',
      'With prompt caching (08 Prompt Engineering), repeated questions over the same long document get much cheaper, which makes stuffing reasonable for one document asked about many times.',
    ],
    example: { title: 'Which one when', steps: [
      'One contract, a few questions → stuff it.',
      'Summarise a whole book → map-reduce.',
      'Thousands of documents, many users → RAG.',
      'One long document, many questions → stuff + prompt caching.',
    ] },
    note: { title: 'Interview tip', text: '“Long context makes RAG obsolete” is a common question. Answer with cost, latency, freshness and access control: RAG retrieves only what this user may see, from data that changes daily.' },
    plain: [
      { term: 'stuffing', means: 'Putting the whole text into the prompt.', everyday: 'Handing over the whole binder.', ai: 'Long-context prompting.' },
      { term: 'map-reduce', means: 'Process chunks separately, then combine the results.', everyday: 'Each person reads a chapter, then the group compares notes.', ai: 'Chunked summarisation.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Stuffing', value: '263.33' },
      { label: 'Map-reduce, 34 calls', value: '268.28' },
      { label: 'RAG, top 5', value: '2.70', hot: true },
      { label: 'Price', value: 'ASSUMED' },
    ],
    view: () => row(
      table({ title: 'dollars per 1,000 questions', cols: ['calls', 'dollars'],
        rows: [['1', '263.33'], ['34', '268.28'], ['1', '2.70']], lead: (i) => ['stuff', 'map-reduce', 'RAG top 5'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LONG, 'python', 'long_document.py'), output(OUT_LONG, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Needle',
    title: 'Testing the window: needle in a haystack',
    kind: 'Step',
    body: [
      'An advertised window is a limit, not a promise of quality. The standard check: hide one fact (the <strong>needle</strong>) at different depths of filler text (the <strong>haystack</strong>) of different lengths, ask for it, and score each cell of the grid.',
      'The code builds 15 prompts: about 1k, 4k and 16k tokens, with the needle at 0%, 25%, 50%, 75% and 100% depth. The score is exact: “blue-heron-42” passes, “BLUE-HERON-24” fails. Run the grid against the model you actually use; no hosted model is called here.',
      'Research found a <strong>U shape</strong>: models use facts at the start and end better than in the middle (“Lost in the Middle”, Liu et al., 2023). Newer models pass simple needles well, so also test several needles, reasoning across far-apart facts, and long summaries.',
    ],
    example: { title: 'Reading a needle grid', steps: [
      'Rows: prompt length. Columns: depth.',
      'All green → the model finds single facts.',
      'Red in the middle → put key text first or last.',
      'Red at long lengths → the usable window is shorter.',
    ] },
    note: { title: 'In AI', text: 'Benchmarks such as RULER add harder long-context tasks (several needles, tracing variables, aggregation) and often show an effective length well below the advertised window.' },
    plain: [
      { term: 'needle in a haystack', means: 'A test that hides one fact in long text.', everyday: 'Finding one sentence in a book.', ai: 'NIAH test.' },
      { term: 'lost in the middle', means: 'Weaker use of facts in the middle of a long prompt.', everyday: 'Remembering the start and end of a talk.', ai: 'U-shaped accuracy curve.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Lengths', value: '1k, 4k, 16k' },
      { label: 'Depths', value: '0–100%, 5 steps' },
      { label: 'Prompts', value: '15', hot: true },
      { label: 'Score', value: 'exact match' },
    ],
    view: () => row(
      table({ title: 'test grid', cols: ['prompt tokens'],
        rows: [['1,070'], ['4,248'], ['16,860']], lead: (i) => ['about 1k', 'about 4k', 'about 16k'][i] }),
      col(codeBox(PY_NEEDLE, 'python', 'needle_test.py'), output(OUT_NEEDLE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'KV memory',
    title: 'KV cache memory, GQA and sliding windows',
    kind: 'Step',
    body: [
      'Every token in the context keeps its keys and values in every layer: the <strong>KV cache</strong>. Size = 2 × layers × KV heads × head size × tokens × bytes. It grows linearly with length and with the number of users served at once.',
      'For a Llama 3.1 8B-sized model in 16-bit, at 131,072 tokens: <strong>68.7 GB</strong> if every head kept its own keys and values, <strong>17.2 GB</strong> with grouped-query attention (8 KV heads), and 0.54 GB if each layer kept only the last 4,096 tokens (a <strong>sliding window</strong>, as in Mistral 7B and some Gemma layers).',
      'A sliding window of 3 lets each query see at most 3 keys; information from further back still travels through the layers, but only indirectly. <strong>Attention sinks</strong>: models put a lot of attention on the first few tokens, so streaming methods keep them along with the window.',
    ],
    example: { title: 'Fitting a 128k context', steps: [
      'GQA: 4× smaller cache than full multi-head.',
      'Quantise the KV cache to 8-bit: 2× smaller again.',
      'Paged attention: no wasted padding between users.',
      'Sliding window: fixed memory, weaker long-range recall.',
    ] },
    note: { title: 'Interview tip', text: 'Do the KV cache sum out loud: layers × 2 (K and V) × KV heads × head size × bytes per value, per token. Then multiply by tokens and by concurrent users. 06 GPU Computing has the same formula for serving.' },
    plain: [
      { term: 'KV cache', means: 'Stored keys and values of earlier tokens.', everyday: 'Notes you keep so you do not reread the book.', ai: 'past_key_values.' },
      { term: 'sliding-window attention', means: 'Each token attends only to the last W tokens.', everyday: 'Remembering only the last few pages.', ai: 'Mistral 7B, window 4,096.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Full MHA, 131k', value: '68.7 GB' },
      { label: 'GQA 8 heads, 131k', value: '17.2 GB', hot: true },
      { label: 'GQA + 4k window', value: '0.54 GB' },
      { label: 'Keys per query, window 3', value: 'at most 3' },
    ],
    view: () => row(
      col(
        table({ title: 'KV cache at 131,072 tokens', cols: ['GB'],
          rows: [['68.7'], ['17.2'], ['0.54']], lead: (i) => ['32 KV heads', '8 KV heads (GQA)', 'GQA + 4k window'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
        callout('Budget every token, reserve room for the answer, retrieve instead of stuffing when you can, and test the window you rely on.', 'hot'),
      ),
      col(codeBox(PY_KV, 'python', 'kv_cache.py'), output(OUT_KV, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about context windows',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 5, 8 and 10 come up most: why long context is costly, how windows are extended, long context vs RAG, and KV cache memory. Be ready to do the KV cache sum and to explain RoPE scaling in two sentences.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Give numbers when you can: “doubling the length roughly quadruples attention work” and “the KV cache of an 8B model at 128k tokens is about 17 GB with GQA” show you have worked with it.' },
    view: () => row(col(...CTX_QA.slice(0, 5)), col(...CTX_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercises 1 and 5 are budgets and costs; 2 is the square law; 3 is the KV cache formula; 4 is the interpolation scale.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a model you use and build the needle grid from step 9 at four lengths up to its window. Run it, colour the grid, then add a second needle and a question that needs both facts. Note the length where answers start to fail.' },
    lines: part(11),
    view: () => row(
      col(...CTX_PRACTICE_CARDS),
      col(
        codeBox(CTX_PY_PRACTICE, 'python', 'practice.py'),
        output(CTX_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
