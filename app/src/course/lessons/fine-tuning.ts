// 08 · Fine-Tuning: teaching a pretrained LLM a new behaviour from examples.
// A chat-format dataset with loss masking, full supervised fine-tuning, LoRA
// written from scratch (rank, alpha, target modules), merging adapters,
// catastrophic forgetting and replay, the GPU memory of full fine-tuning vs
// LoRA vs QLoRA, data quality vs quantity, and overfitting with early stopping.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). The model is the small GPT
// trained on this course's text in LLM Fundamentals; the task is made up so
// it trains in seconds. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_DATA = String.raw`# Fine-tuning teaches a pretrained model a new behaviour from examples.
# Task: "Last word: <words>" -> "Answer: <the last word>". The base GPT from
# LLM Fundamentals has never seen it. First, the data in chat format.
import math, random, time, copy, torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
torch.manual_seed(0); torch.set_num_threads(4); random.seed(0)
text = open('corpus.txt').read()
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tokenizer.decoder = decoders.ByteLevel()
tokenizer.train_from_iterator([text], trainers.BpeTrainer(vocab_size=2048, special_tokens=['<|end|>', '<|system|>', '<|user|>', '<|assistant|>'],
                              show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
enc = lambda s: tokenizer.encode(s).ids
END = 0
words = [w for w in text.split() if w.isalpha() and w.islower() and 3 <= len(w) <= 10]
def example():
    span = random.sample(words, random.randint(3, 7))
    prompt = enc(f'<|user|>\nLast word: {" ".join(span)}<|end|>\n<|assistant|>\nAnswer:')
    answer = enc(' ' + span[-1]) + [END]
    return prompt, answer
train_set = [example() for _ in range(2000)]; test_set = [example() for _ in range(200)]
p, a = train_set[0]
print(tokenizer.decode(p + a, skip_special_tokens=False).replace('\n', ' / '))
print(f'{len(train_set):,} training and {len(test_set)} test examples; prompt {len(p)} tokens, answer {len(a)} tokens (loss only on the answer)')`;
const OUT_DATA = String.raw`<|user|> / Last word: one differ provider about text what<|end|> / <|assistant|> / Answer: what<|end|>
2,000 training and 200 test examples; prompt 23 tokens, answer 2 tokens (loss only on the answer)`;
const PY_BASE = String.raw`# The base model, and a helper that scores exact-match accuracy with greedy decoding.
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
base = GPT(); base.load_state_dict(torch.load('ckpt/base.pt')); base.eval()

@torch.no_grad()
def accuracy(model, data=test_set):
    model.eval(); right = 0
    for prompt, answer in data:
        idx = list(prompt)
        for _ in range(len(answer) + 2):
            nxt = model(torch.tensor([idx]))[0, -1].argmax().item(); idx.append(nxt)
            if nxt == END: break
        right += idx[len(prompt):] == answer
    return right / len(data)
print(f'base model, no fine-tuning: exact match {accuracy(base):.1%}')
ex = test_set[0][0]
with torch.no_grad():
    out = list(ex)
    for _ in range(6): out.append(base(torch.tensor([out]))[0, -1].argmax().item())
print('base model answers:', repr(tokenizer.decode(out[len(ex):])))`;
const OUT_BASE = String.raw`base model, no fine-tuning: exact match 0.0%
base model answers: ' a model that is a model'`;
const PY_FULL = String.raw`# Supervised fine-tuning (SFT) of EVERY weight. Labels are -100 (ignored) on
# the prompt, so the loss only teaches the answer.
def batch(data, B=32):
    rows = random.sample(data, B); L = max(len(p) + len(a) for p, a in rows)
    x = torch.full((B, L), END); y = torch.full((B, L), -100)
    for r, (p, a) in enumerate(rows):
        seq = p + a; x[r, :len(seq)] = torch.tensor(seq)
        y[r, len(p) - 1:len(seq) - 1] = torch.tensor(a)          # predict answer tokens only
    return x, y
def finetune(model, steps=300, lr=1e-3, data=None, log_every=None):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0); model.train(); hist = []
    for s in range(steps):
        x, y = batch(data or train_set)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if log_every and (s + 1) % log_every == 0: hist.append(loss.item())
    model.eval(); return hist
torch.manual_seed(0); random.seed(1)
full = copy.deepcopy(base); t0 = time.time(); finetune(full, steps=600); full_time = time.time() - t0
n_all = sum(p.numel() for p in full.parameters())
print(f'full fine-tuning: {n_all:,} trainable parameters (100%), {full_time:.0f} s, exact match {accuracy(full):.1%}')`;
const OUT_FULL = String.raw`full fine-tuning: 1,071,872 trainable parameters (100%), 22 s, exact match 67.5%`;
const PY_LORA = String.raw`# LoRA: freeze every original weight W and learn a small low-rank change
# B @ A (rank r) beside chosen layers: y = W x + (alpha / r) * B A x.
class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base_layer, alpha / r
        self.A = nn.Parameter(torch.randn(r, base_layer.in_features) / math.sqrt(base_layer.in_features))
        self.B = nn.Parameter(torch.zeros(base_layer.out_features, r))   # zero: training starts from the base model
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
def add_lora(model, r=8, alpha=16, mlp=True):
    m = copy.deepcopy(model)
    for p in m.parameters(): p.requires_grad = False
    for b in m.blocks:
        b.qkv, b.out = LoRALinear(b.qkv, r, alpha), LoRALinear(b.out, r, alpha)
        if mlp: b.mlp[0], b.mlp[2] = LoRALinear(b.mlp[0], r, alpha), LoRALinear(b.mlp[2], r, alpha)
    return m
trainable = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
for name, mlp in (('attention only', False), ('attention + MLP', True)):
    torch.manual_seed(0); random.seed(1)
    m = add_lora(base, r=8, mlp=mlp); t0 = time.time(); finetune(m, steps=600, lr=5e-3)
    print(f'LoRA r=8, {name:<15}: {trainable(m):>6,} trainable ({trainable(m) / n_all:.1%}), {time.time() - t0:.0f} s, exact match {accuracy(m):.1%}')
lora = m`;
const OUT_LORA = String.raw`LoRA r=8, attention only : 24,576 trainable (2.3%), 15 s, exact match 46.5%
LoRA r=8, attention + MLP: 65,536 trainable (6.1%), 20 s, exact match 58.5%`;
const PY_RANK = String.raw`# Rank r sets how much the adapter can change. alpha = 2r keeps the scale fixed.
for r in (1, 4, 16, 64):
    torch.manual_seed(0); random.seed(1)
    m = add_lora(base, r=r, alpha=2 * r); finetune(m, steps=600, lr=5e-3)
    print(f'r = {r:>2}: {trainable(m):>7,} trainable parameters, exact match {accuracy(m):.1%}')`;
const OUT_RANK = String.raw`r =  1:   8,192 trainable parameters, exact match 12.5%
r =  4:  32,768 trainable parameters, exact match 46.5%
r = 16: 131,072 trainable parameters, exact match 63.5%
r = 64: 524,288 trainable parameters, exact match 63.5%`;
const PY_MERGE = String.raw`# Merging: fold B A into W once, and the adapter costs nothing at inference.
merged = copy.deepcopy(lora)
for b in merged.blocks:
    for name in ('qkv', 'out'):
        l = getattr(b, name); l.base.weight.data += l.scale * l.B @ l.A; setattr(b, name, l.base)
    for i in (0, 2):
        l = b.mlp[i]; l.base.weight.data += l.scale * l.B @ l.A; b.mlp[i] = l.base
x = torch.tensor([test_set[0][0]])
with torch.no_grad(): diff = (lora(x) - merged(x)).abs().max().item()
print(f'adapter vs merged model: max logit difference {diff:.1e}; merged parameters {sum(p.numel() for p in merged.parameters()):,}')
print(f'adapter file in 16-bit: {trainable(lora) * 2 / 1024:.0f} KB vs whole model {n_all * 2 / 1024:.0f} KB')
# The same sum for a Llama-3-8B-shaped model: 32 layers, LoRA r=16 on all 7 projections.
shapes = [(4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 14336), (4096, 14336), (14336, 4096)]
n8 = 32 * sum(16 * (i + o) for i, o in shapes)
print(f'8B model, r=16 on q,k,v,o,gate,up,down: {n8 / 1e6:.1f}M trainable ({n8 / 8.03e9:.2%}), adapter {n8 * 2 / 1e6:.0f} MB')`;
const OUT_MERGE = String.raw`adapter vs merged model: max logit difference 2.3e-05; merged parameters 1,071,872
adapter file in 16-bit: 128 KB vs whole model 2094 KB
8B model, r=16 on q,k,v,o,gate,up,down: 41.9M trainable (0.52%), adapter 84 MB`;
const PY_FORGET = String.raw`# Catastrophic forgetting: does the fine-tuned model still model ordinary text?
ids = torch.tensor(enc(text)); val = ids[int(0.9 * len(ids)):]
@torch.no_grad()
def text_loss(model, T=128):
    g = torch.Generator().manual_seed(1); i = torch.randint(len(val) - T - 1, (64,), generator=g)
    x = torch.stack([val[j:j + T] for j in i]); y = torch.stack([val[j + 1:j + T + 1] for j in i])
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
for name, m in (('base model', base), ('full fine-tune', full), ('LoRA (merged)', merged)):
    print(f'{name:<15} held-out course text loss {text_loss(m):.3f}')
# The usual fix: mix some ordinary text back in ("replay"). 25% of batches here.
train_text = ids[:int(0.9 * len(ids))]
def plain_batch(B=32, T=32):
    i = torch.randint(len(train_text) - T - 1, (B,))
    return torch.stack([train_text[j:j + T] for j in i]), torch.stack([train_text[j + 1:j + T + 1] for j in i])
torch.manual_seed(0); random.seed(1); mixed = copy.deepcopy(base).train()
opt = torch.optim.AdamW(mixed.parameters(), lr=1e-3, weight_decay=0.0)
for s in range(600):
    x, y = plain_batch() if random.random() < 0.25 else batch(train_set)
    loss = F.cross_entropy(mixed(x).flatten(0, 1), y.flatten(), ignore_index=-100)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(mixed.parameters(), 1.0); opt.step()
mixed.eval()
print(f'full + 25% replay held-out course text loss {text_loss(mixed):.3f}, exact match {accuracy(mixed):.1%}')`;
const OUT_FORGET = String.raw`base model      held-out course text loss 4.892
full fine-tune  held-out course text loss 16.786
LoRA (merged)   held-out course text loss 14.146
full + 25% replay held-out course text loss 5.195, exact match 71.0%`;
const PY_MEM = String.raw`# GPU memory to fine-tune an 8B model (weights + gradients + optimizer state;
# activations come on top and depend on batch size and sequence length).
N, n_lora = 8.03e9, n8
full_ft = N * (2 + 2 + 4 + 8)                      # bf16 weights + bf16 grads + fp32 master + Adam m and v
lora_ft = N * 2 + n_lora * (2 + 2 + 4 + 8)          # frozen bf16 base + the small trainable part
qlora_ft = N * 0.53 + n_lora * (2 + 2 + 4 + 8)      # 4-bit base (~0.53 bytes with scales) + same adapter
for name, b in (('full fine-tuning', full_ft), ('LoRA', lora_ft), ('QLoRA (4-bit base)', qlora_ft)):
    print(f'{name:<19} {b / 1e9:6.1f} GB')`;
const OUT_MEM = String.raw`full fine-tuning     128.5 GB
LoRA                  16.7 GB
QLoRA (4-bit base)     4.9 GB`;
const PY_DATAQ = String.raw`# Data quality vs quantity. Same 600 steps of full fine-tuning each time.
def noisy(data, frac):
    out = []
    for p, a in data:
        if random.random() < frac:                      # wrong label: another word from the prompt
            w = random.choice(tokenizer.decode(p).split('Last word:')[1].split('\n')[0].split()[:-1])
            a = enc(' ' + w) + [END]
        out.append((p, a))
    return out
random.seed(2)
runs = {'2,000 clean': train_set, '2,000, 30% wrong': noisy(train_set, 0.3), '200 clean': train_set[:200]}
for name, data in runs.items():
    torch.manual_seed(0); random.seed(1); m = copy.deepcopy(base); finetune(m, steps=600, data=data)
    print(f'{name:<17} exact match {accuracy(m):.1%}')`;
const OUT_DATAQ = String.raw`2,000 clean       exact match 67.5%
2,000, 30% wrong  exact match 38.0%
200 clean         exact match 12.5%`;
const PY_OVERFIT = String.raw`# Overfitting on a tiny set: training loss keeps falling, held-out loss turns up.
@torch.no_grad()
def answer_loss(model, data):
    random.seed(5); model.eval(); x, y = batch(data, B=min(len(data), 128))
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).item()
small = train_set[:64]
torch.manual_seed(0); random.seed(1); m = copy.deepcopy(base); done = 0
print('steps   train loss   held-out loss')
for k in (0, 2, 5, 10, 20, 40, 80, 160):
    if k > done: finetune(m, steps=k - done, data=small); done = k
    print(f'{k:>5}   {answer_loss(m, small):10.3f}   {answer_loss(m, test_set):13.3f}')`;
const OUT_OVERFIT = String.raw`steps   train loss   held-out loss
    0       13.101          12.769
    2        7.954           8.275
    5        2.970           4.534
   10        2.101           3.807
   20        0.277           6.007
   40        0.001           7.364
   80        0.000           9.244
  160        0.000           8.823`;
const FT_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. LoRA r=8 on one 4,096 x 4,096 layer
lora, full = 8 * (4096 + 4096), 4096 * 4096
print(f'P1 {lora:,} vs {full:,} parameters ({lora / full:.2%})')

# P2. full fine-tuning of a 3B model at 16 bytes per parameter
print(f'P2 {3e9 * 16 / 1e9:.0f} GB')

# P3. QLoRA base of a 70B model at 0.53 bytes per parameter
print(f'P3 {70e9 * 0.53 / 1e9:.1f} GB')

# P4. 5,000 examples x 400 tokens x 3 epochs, ASSUMED 3.00 dollars per million training tokens
tokens = 5_000 * 400 * 3
print(f'P4 {tokens / 1e6:.0f}M tokens, {tokens / 1e6 * 3.00:.0f} dollars')

# P5. LoRA scale alpha / r
print(f'P5 alpha 32, r 16: {32 / 16}; alpha 32, r 64: {32 / 64}')`;
const FT_OUT_PRACTICE = String.raw`P1 65,536 vs 16,777,216 parameters (0.39%)
P2 48 GB
P3 37.1 GB
P4 6M tokens, 18 dollars
P5 alpha 32, r 16: 2.0; alpha 32, r 64: 0.5`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['a fine-tuning dataset', PY_DATA],
  ['baseline: the base model', PY_BASE],
  ['full supervised fine-tuning', PY_FULL],
  ['LoRA from scratch', PY_LORA],
  ['LoRA rank', PY_RANK],
  ['merging adapters', PY_MERGE],
  ['forgetting and replay', PY_FORGET],
  ['fine-tuning memory', PY_MEM],
  ['data quality vs quantity', PY_DATAQ],
  ['overfitting and early stopping', PY_OVERFIT],
  ['practice: solutions', FT_PY_PRACTICE],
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

const FT_QA = [
  card('1. When should you fine-tune instead of prompting or using RAG?', 'Prompt first: it is cheap and quick to change. Use RAG when the model needs facts it does not have, or facts that change. Fine-tune when you need a behaviour, format or style that prompting cannot make reliable, a smaller cheaper model doing one task well, or shorter prompts at high volume. Fine-tuning teaches how to answer far better than it teaches new facts. The base model scored 0% on the task; 600 steps of SFT gave 67.5% (steps 2–3).'),
  card('2. What is supervised fine-tuning (SFT), and why mask the prompt?', 'Training on (prompt, ideal answer) pairs with the usual next-token loss. Labels on the prompt are set to −100 so only the answer is learned: the model should learn to answer, not to write user messages. Here the prompt was 23 tokens and the loss used only the 2 answer tokens (steps 1 and 3).'),
  card('3. How does LoRA work?', 'Freeze the pretrained weight W and learn a low-rank update: y = Wx + (α/r)·BAx, with A (r × in) and B (out × r), B starting at zero so training starts from the base model. Only A and B train: 65,536 parameters (6.1%) here, reaching 58.5% against 67.5% for full fine-tuning; on an 8B model, rank 16 on all projections is 41.9M parameters (0.52%) (steps 4 and 6).'),
  card('4. How do you choose LoRA rank, alpha and target modules?', 'Rank sets capacity: r = 1 gave 12.5%, r = 4 46.5%, r = 16 and r = 64 both 63.5% (step 5), so returns flatten. Alpha scales the update (α/r); a common choice is α = r or 2r. Target all linear layers, not only attention: attention-only gave 46.5% vs 58.5% with the MLP too (step 4). LoRA usually wants a higher learning rate than full fine-tuning.'),
  card('5. What does merging a LoRA adapter mean?', 'Adding (α/r)·BA into W once. The merged model has exactly the original size and speed, with outputs equal to the adapter version (max difference 2.3e-05, step 6). Unmerged adapters are small files (128 KB here, about 84 MB for an 8B model at rank 16) that can be swapped per customer or task on one base model.'),
  card('6. What is catastrophic forgetting and how do you limit it?', 'Training only on the new task can wreck general ability: held-out course-text loss went from 4.892 to 16.786 after full fine-tuning and 14.146 with LoRA. Mixing 25% ordinary text back in kept it at 5.195 and the task score rose to 71.0% (step 7). Also: fewer steps, a lower learning rate, LoRA, and a general eval alongside the task eval.'),
  card('7. How much GPU memory does fine-tuning need?', 'Full fine-tuning with Adam needs about 16 bytes per parameter (bf16 weights and gradients, fp32 master weights, two Adam moments): 128.5 GB for an 8B model, before activations. LoRA keeps the base frozen in 16-bit: 16.7 GB. QLoRA stores the base in 4-bit: 4.9 GB (step 8).'),
  card('8. What is QLoRA?', 'LoRA on top of a base model quantised to 4-bit NF4, with the adapter in 16-bit. Weights are dequantised on the fly for each matrix multiply, gradients flow into the adapter only, and paged optimizers handle memory spikes. It made fine-tuning a 65B model possible on one 48 GB GPU with quality close to 16-bit LoRA. See 08 Model Quantization for NF4.'),
  card('9. What matters most in a fine-tuning dataset?', 'Quality, then coverage, then size. With 30% wrong answers the score fell from 67.5% to 38.0%; with only 200 clean examples it was 12.5% (step 9). Clean, consistent, varied examples in the exact format you will use, with a held-out test set made before training. A few thousand good examples often beat many noisy ones.'),
  card('10. How do you spot overfitting when fine-tuning?', 'Track held-out loss, not just training loss. On 64 examples, training loss went to 0.000 while held-out loss was lowest (3.807) at step 10 and then climbed to 9.244 (step 10). Use early stopping on the held-out loss, fewer epochs (1–3 is typical), more data, or a lower learning rate.'),
];

const FT_PRACTICE_CARDS = [
  card('P1. LoRA size', 'LoRA with rank 8 on one 4,096 × 4,096 linear layer. How many trainable parameters, compared with the full layer?'),
  card('P2. Full fine-tuning memory', 'Full fine-tuning with Adam at about 16 bytes per parameter. Memory for a 3B model, before activations?'),
  card('P3. QLoRA base', 'A 70B model stored in 4-bit at about 0.53 bytes per parameter (with scales). How many GB for the base weights?'),
  card('P4. Training tokens', '5,000 examples of 400 tokens each, trained for 3 epochs, at an assumed 3.00 dollars per million training tokens. Tokens and cost?'),
  card('P5. LoRA scale', 'The update is multiplied by alpha / r. What is the scale for alpha 32, r 16, and for alpha 32, r 64?'),
  card('Check yourself', 'P1: 65,536 vs 16,777,216 (0.39%). P2: 48 GB. P3: 37.1 GB. P4: 6M tokens, 18 dollars. P5: 2.0 and 0.5.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-fine-tuning',
  code,
  factsTitle: 'Fine-tuning',
  factsFoot: 'Prompt first, retrieve facts, fine-tune behaviour. Mask the prompt, use LoRA on all linear layers, keep some ordinary data in the mix, and stop when held-out loss turns up.',
  steps: [
  {
    label: 'Data',
    title: 'What fine-tuning is, and the data it needs',
    kind: 'Concept',
    body: [
      '<strong>Fine-tuning</strong> continues training a pretrained model on your own examples so it learns a behaviour: a format, a style, a task. Pretraining gave it language; fine-tuning shapes how it answers.',
      'The data is (prompt, ideal answer) pairs in the model’s <strong>chat format</strong>. Here the made-up task is “Last word: one differ provider about text what” → “Answer: what”: 2,000 training and 200 test examples, built before any training.',
      'Each example is a 23-token prompt and a 2-token answer (the word and &lt;|end|&gt;). The loss will use only those 2 tokens (step 3).',
    ],
    example: { title: 'Prompt, RAG or fine-tune?', steps: [
      'Missing facts, or facts that change → RAG.',
      'Behaviour you can describe in a few lines → prompt.',
      'Format or style prompts cannot make reliable → fine-tune.',
      'One narrow task at high volume, cheaper model → fine-tune.',
    ] },
    note: { title: 'Interview tip', text: 'Say it plainly: fine-tuning teaches how to answer, not what is true. To give a model new facts, retrieve them (07 Semantic Search) rather than train them in.' },
    plain: [
      { term: 'fine-tuning', means: 'More training of a pretrained model on your examples.', everyday: 'An experienced cook learning one restaurant’s menu.', ai: 'SFT, instruction tuning.' },
      { term: 'instruction dataset', means: 'Pairs of instructions and good answers.', everyday: 'Worked examples in a textbook.', ai: 'JSONL of chat messages.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Training examples', value: '2,000' },
      { label: 'Test examples', value: '200' },
      { label: 'Prompt', value: '23 tokens' },
      { label: 'Answer (trained)', value: '2 tokens', hot: true },
    ],
    view: () => row(
      table({ title: 'one training example', cols: ['text'],
        rows: [['Last word: one differ provider about text what'], ['Answer: what<|end|>']], lead: (i) => ['user', 'assistant'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_DATA, 'python', 'sft_data.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Baseline',
    title: 'Measure the base model first',
    kind: 'Step',
    body: [
      'Before training, score the model you start from on the test set. The metric here is <strong>exact match</strong>: greedy decoding until &lt;|end|&gt;, and the answer must equal the expected tokens exactly.',
      'The base GPT scores <strong>0.0%</strong>. It just continues text: its answer is “ a model that is a model”. It has learned language from the course text but never this task or this chat format.',
      'A baseline tells you whether fine-tuning is needed at all. With a large instruction-tuned model, a good prompt with a few examples may already score well; then you skip training.',
    ],
    example: { title: 'Good task metrics', steps: [
      'Exact match for short answers and labels.',
      'Accuracy or F1 for classification.',
      'Valid JSON rate plus field accuracy for extraction.',
      'An LLM judge only for open-ended answers (08 Prompt Engineering).',
    ] },
    note: { title: 'Watch out', text: 'Build the test set before you look at any results, and never train on it. Otherwise the score measures memory, not skill.' },
    plain: [
      { term: 'baseline', means: 'The score before any change.', everyday: 'Weighing yourself before a diet.', ai: 'Zero-shot score.' },
      { term: 'exact match', means: 'The output must equal the expected answer exactly.', everyday: 'A spelling test.', ai: 'EM metric.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Base model', value: '0.0%', hot: true },
      { label: 'Its answer', value: '“ a model that is…”' },
      { label: 'Metric', value: 'exact match' },
      { label: 'Decoding', value: 'greedy' },
    ],
    view: () => row(
      table({ title: 'before training', cols: ['result'],
        rows: [['0.0%'], ['“ a model that is a model”']], lead: (i) => ['exact match', 'sample answer'][i], rowTone: () => 'drop' }),
      col(codeBox(PY_BASE, 'python', 'baseline.py'), output(OUT_BASE, { title: 'Output', tone: () => 'drop' })),
    ),
  },
  {
    label: 'Full SFT',
    title: 'Full supervised fine-tuning, with the prompt masked',
    kind: 'Step',
    body: [
      '<strong>Supervised fine-tuning</strong> uses the normal next-token loss on the example. Labels for the prompt tokens are set to <strong>−100</strong>, which cross-entropy ignores, so the model is only taught to produce the answer, not to write user messages.',
      '<strong>Full fine-tuning</strong> updates every weight: 1,071,872 parameters here. 600 steps of batches of 32 took 22 s on the CPU and lifted exact match from 0% to <strong>67.5%</strong>.',
      'Full fine-tuning is the most flexible and usually the most accurate, but on a real LLM it needs memory for gradients and optimizer state of every weight (step 8) and leaves you a whole new copy of the model.',
    ],
    example: { title: 'Typical SFT settings', steps: [
      'Learning rate about 1e-5 to 2e-5 for a full 7B fine-tune.',
      '1–3 epochs over the data.',
      'Prompt tokens masked with −100.',
      'Evaluate on held-out examples every few hundred steps.',
    ] },
    note: { title: 'In AI', text: 'Hugging Face TRL’s SFTTrainer does the chat formatting and can mask the prompt for you. The idea is exactly this loop: format, mask, next-token loss.' },
    plain: [
      { term: 'SFT', means: 'Supervised fine-tuning on prompt-answer pairs.', everyday: 'Practising with an answer key.', ai: 'Instruction tuning.' },
      { term: 'label −100', means: 'A label value the loss ignores.', everyday: 'Questions crossed off the marking sheet.', ai: 'ignore_index in cross_entropy.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Trainable', value: '1,071,872 (100%)' },
      { label: 'Steps', value: '600 × 32 examples' },
      { label: 'Time (CPU)', value: '22 s' },
      { label: 'Exact match', value: '67.5%', hot: true },
    ],
    view: () => row(
      table({ title: 'exact match on 200 test examples', cols: ['score'],
        rows: [['0.0%'], ['67.5%']], lead: (i) => ['base model', 'full fine-tune'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_FULL, 'python', 'full_sft.py'), output(OUT_FULL, { title: 'Output', tone: () => 'keep' })),
    ),
  },
  {
    label: 'LoRA',
    title: 'LoRA: a small low-rank update beside frozen weights',
    kind: 'Concept',
    body: [
      '<strong>LoRA</strong> (low-rank adaptation) freezes every original weight W and learns a small update beside it: y = Wx + (α/r)·B·A·x. A is r × in, B is out × r, with rank r much smaller than the layer. B starts at zero, so training starts exactly from the base model.',
      'With rank 8 on the attention projections only, 24,576 parameters (2.3%) train and exact match is 46.5%. Adding the two <strong>MLP</strong> layers too gives 65,536 parameters (6.1%) and <strong>58.5%</strong>, close to full fine-tuning’s 67.5%.',
      'So target all linear layers, not just attention. LoRA usually wants a larger learning rate than full fine-tuning (5e-3 vs 1e-3 here), because the update starts at zero and is small.',
    ],
    example: { title: 'One layer, 4,096 × 4,096', steps: [
      'Full update: 16.8M numbers.',
      'LoRA rank 8: A is 8 × 4,096, B is 4,096 × 8.',
      'Together 65,536 numbers, 0.39% of the layer.',
      'The product B·A is still a full 4,096 × 4,096 change.',
    ] },
    note: { title: 'In AI', text: 'With the PEFT library: LoraConfig(r=16, lora_alpha=32, target_modules="all-linear") and get_peft_model(model, config). The LoRALinear class here is what that builds.' },
    plain: [
      { term: 'LoRA', means: 'Training a small low-rank update while freezing the model.', everyday: 'Sticky notes on a textbook instead of reprinting it.', ai: 'Parameter-efficient fine-tuning (PEFT).' },
      { term: 'rank', means: 'The inner size r of the two small matrices.', everyday: 'How many knobs the adjustment has.', ai: 'r in LoraConfig.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Attention only', value: '24,576 → 46.5%' },
      { label: 'Attention + MLP', value: '65,536 → 58.5%', hot: true },
      { label: 'Full fine-tune', value: '67.5%' },
      { label: 'LoRA learning rate', value: '5e-3' },
    ],
    view: () => row(
      table({ title: 'LoRA rank 8', cols: ['trainable', 'exact match'],
        rows: [['24,576 (2.3%)', '46.5%'], ['65,536 (6.1%)', '58.5%'], ['1,071,872', '67.5%']], lead: (i) => ['attention only', 'attention + MLP', 'full fine-tune'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_LORA, 'python', 'lora.py'), output(OUT_LORA, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Rank',
    title: 'Choosing rank and alpha',
    kind: 'Step',
    body: [
      'Rank sets how much the adapter can change. Same data, same 600 steps, alpha = 2r so the scale α/r stays at 2: rank 1 scores 12.5%, rank 4 46.5%, rank 16 <strong>63.5%</strong>, and rank 64 also 63.5% with four times the parameters.',
      'Returns flatten: past some rank, more parameters do not help, and the limit is the data or the number of steps. Common starting points are r = 8 to 16 with α = r or 2r.',
      'Alpha scales the update. If you change r but keep α fixed, the effective learning rate changes too, which is why people tune them together (rsLoRA uses α/√r to make this steadier).',
    ],
    example: { title: 'A tuning order', steps: [
      'Start: r = 16, α = 32, all linear layers.',
      'Tune the learning rate first.',
      'Then try r = 8 and r = 64.',
      'Keep the smallest rank that matches the best score.',
    ] },
    note: { title: 'Interview tip', text: 'The LoRA paper’s insight: the weight change needed for a new task has low “intrinsic rank”, so a small B·A can express most of it. That is why rank 16 can come close to updating everything.' },
    plain: [
      { term: 'alpha', means: 'A multiplier on the LoRA update, used as α/r.', everyday: 'A volume knob.', ai: 'lora_alpha.' },
      { term: 'diminishing returns', means: 'Each extra unit helps less than the last.', everyday: 'A second dessert is less exciting than the first.', ai: 'Rank 16 vs 64.' },
    ],
    lines: part(5),
    facts: [
      { label: 'r = 1', value: '12.5%' },
      { label: 'r = 4', value: '46.5%' },
      { label: 'r = 16', value: '63.5%', hot: true },
      { label: 'r = 64', value: '63.5%' },
    ],
    view: () => row(
      table({ title: 'rank sweep (α = 2r)', cols: ['trainable', 'exact match'],
        rows: [['8,192', '12.5%'], ['32,768', '46.5%'], ['131,072', '63.5%'], ['524,288', '63.5%']], lead: (i) => ['r = 1', 'r = 4', 'r = 16', 'r = 64'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_RANK, 'python', 'lora_rank.py'), output(OUT_RANK, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Merge',
    title: 'Merging adapters, and swapping them',
    kind: 'Step',
    body: [
      'Because the update is linear, you can <strong>merge</strong> it: W ← W + (α/r)·B·A, once. The merged model has the original 1,071,872 parameters and the same speed, and its outputs match the adapter version (max difference 2.3e-05, rounding only).',
      'Or keep the adapter separate: <strong>128 KB</strong> in 16-bit here vs 2,094 KB for the whole model. For a Llama-3-8B-shaped model, rank 16 on all seven projections is 41.9M parameters (0.52%), an <strong>84 MB</strong> file instead of 16 GB.',
      'Separate adapters let one server hold one base model and many adapters, one per customer or task, and pick one per request (multi-LoRA serving in vLLM and others).',
    ],
    example: { title: 'Merge or keep separate?', steps: [
      'One task, fastest inference → merge.',
      'Many tasks or customers → keep adapters, share the base.',
      'Want to undo it later → keep the adapter.',
      'Quantised base → merge carefully (precision loss).',
    ] },
    note: { title: 'In AI', text: 'In PEFT: model.merge_and_unload() returns a plain model with the update folded in. Adapter files are saved as adapter_model.safetensors next to adapter_config.json.' },
    plain: [
      { term: 'merge', means: 'Adding the adapter’s update into the original weights.', everyday: 'Copying sticky notes into the book itself.', ai: 'merge_and_unload.' },
      { term: 'adapter', means: 'The small trained part that sits beside a frozen model.', everyday: 'A plug adapter for a foreign socket.', ai: 'LoRA weights file.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Merged vs adapter', value: 'diff 2.3e-05' },
      { label: 'Adapter here', value: '128 KB' },
      { label: '8B, r = 16', value: '41.9M (0.52%)' },
      { label: '8B adapter file', value: '84 MB', hot: true },
    ],
    view: () => row(
      table({ title: 'size in 16-bit', cols: ['size'],
        rows: [['128 KB'], ['2,094 KB'], ['84 MB'], ['about 16 GB']], lead: (i) => ['adapter here', 'whole model here', '8B adapter, r = 16', '8B model'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_MERGE, 'python', 'merge_lora.py'), output(OUT_MERGE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Forgetting',
    title: 'Catastrophic forgetting, and replay',
    kind: 'Concept',
    body: [
      'Training only on the new task can damage what the model knew. Loss on held-out course text was 4.892 for the base model, <strong>16.786</strong> after full fine-tuning and 14.146 after LoRA: both now expect “Answer:” everywhere.',
      'The usual fix is <strong>replay</strong>: mix some ordinary data back in. With 25% of batches taken from plain course text, held-out text loss stayed at <strong>5.195</strong>, and the task score even rose to 71.0%.',
      'Real recipes mix general instruction data with the task data, train for fewer steps, use a lower learning rate, and always run a general eval (not just the task eval) before shipping.',
    ],
    example: { title: 'Two evals for every fine-tune', steps: [
      'Task eval: is the new skill there?',
      'General eval: is the old skill still there?',
      'Compare both with the base model.',
      'Ship only if the task gain is worth any general loss.',
    ] },
    note: { title: 'Watch out', text: 'Safety behaviour can be forgotten too: research has shown that a small fine-tune on harmless data can weaken a model’s refusals. Keep safety examples in the mix and test them.' },
    plain: [
      { term: 'catastrophic forgetting', means: 'Losing old skills while learning a new one.', everyday: 'Forgetting your old phone number after learning a new one.', ai: 'Capability regression after fine-tuning.' },
      { term: 'replay', means: 'Mixing old or general data into new training.', everyday: 'Revising old chapters while learning new ones.', ai: 'Data mixing.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Base model', value: '4.892' },
      { label: 'Full fine-tune', value: '16.786' },
      { label: 'LoRA', value: '14.146' },
      { label: 'Full + 25% replay', value: '5.195', hot: true },
    ],
    view: () => row(
      table({ title: 'held-out course text loss', cols: ['text loss', 'task'],
        rows: [['4.892', '0.0%'], ['16.786', '67.5%'], ['14.146', '58.5%'], ['5.195', '71.0%']], lead: (i) => ['base', 'full fine-tune', 'LoRA', 'full + replay'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 1 || i === 2 ? 'drop' : '') }),
      col(codeBox(PY_FORGET, 'python', 'forgetting.py'), output(OUT_FORGET, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 || i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Memory',
    title: 'GPU memory: full fine-tuning, LoRA, QLoRA',
    kind: 'Concept',
    body: [
      'Full fine-tuning with Adam stores, per parameter: bf16 weights (2 bytes), bf16 gradients (2), fp32 master weights (4) and two Adam moments (8): about <strong>16 bytes</strong>. For an 8B model that is <strong>128.5 GB</strong> before activations, more than one 80 GB GPU.',
      '<strong>LoRA</strong> keeps the base frozen in bf16 (no gradients or optimizer state for it) and pays the 16 bytes only for the 41.9M adapter parameters: <strong>16.7 GB</strong>.',
      '<strong>QLoRA</strong> stores the frozen base in 4-bit NF4 (about 0.53 bytes per parameter with its scales): <strong>4.9 GB</strong>. That is why people fine-tune 7–8B models on one consumer GPU. Activations add more, growing with batch size and sequence length; gradient checkpointing trades compute for that memory.',
    ],
    example: { title: 'What fits where (weights + optimizer, 8B)', steps: [
      'Full fine-tune: several 80 GB GPUs with ZeRO/FSDP (06 GPU Computing).',
      'LoRA: one 24–40 GB GPU.',
      'QLoRA: one 12–16 GB GPU.',
      'Add room for activations in each case.',
    ] },
    note: { title: 'In AI', text: 'QLoRA (Dettmers et al., 2023) fine-tuned a 65B model on one 48 GB GPU with quality close to 16-bit LoRA. 08 Model Quantization explains NF4 and the scales.' },
    plain: [
      { term: 'optimizer state', means: 'Extra numbers Adam keeps per weight.', everyday: 'A running notebook per student.', ai: 'Adam m and v.' },
      { term: 'QLoRA', means: 'LoRA on a 4-bit quantised base model.', everyday: 'Sticky notes on a pocket edition.', ai: 'bitsandbytes NF4 + PEFT.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Full fine-tune, 8B', value: '128.5 GB' },
      { label: 'LoRA, 8B', value: '16.7 GB' },
      { label: 'QLoRA, 8B', value: '4.9 GB', hot: true },
      { label: 'Bytes per trained weight', value: 'about 16' },
    ],
    view: () => row(
      table({ title: '8B model, before activations', cols: ['GB'],
        rows: [['128.5'], ['16.7'], ['4.9']], lead: (i) => ['full fine-tune', 'LoRA', 'QLoRA'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_MEM, 'python', 'finetune_memory.py'), output(OUT_MEM, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Data quality',
    title: 'Data quality beats data quantity',
    kind: 'Step',
    body: [
      'Same model, same 600 steps, three datasets. 2,000 clean examples: <strong>67.5%</strong>. The same 2,000 with 30% wrong answers: <strong>38.0%</strong>; the model learns the noise too. Only 200 clean examples: 12.5%, too few for this small model.',
      'For real LLMs, a few thousand clean, varied, consistent examples often beat far more noisy ones. Check a sample by hand, remove duplicates and contradictions, and make sure every answer is in the exact format you want back.',
      'Cover the cases you care about, including edge cases and refusals (“I don’t know”). A model fine-tuned only on confident answers learns to always sound confident.',
    ],
    example: { title: 'A data checklist', steps: [
      'Read 50 random examples yourself.',
      'Deduplicate, including near-duplicates.',
      'One consistent format and tone.',
      'Keep a held-out test set from the same source.',
    ] },
    note: { title: 'In AI', text: 'Synthetic data (examples written by a stronger model) is common now. Filter it with checks and spot reviews, and check the stronger model’s licence allows training on its outputs.' },
    plain: [
      { term: 'label noise', means: 'Wrong answers in the training data.', everyday: 'An answer key with mistakes.', ai: 'Noisy supervision.' },
      { term: 'synthetic data', means: 'Training examples generated by a model.', everyday: 'Practice questions written by a tutor.', ai: 'Distillation data.' },
    ],
    lines: part(9),
    facts: [
      { label: '2,000 clean', value: '67.5%', hot: true },
      { label: '2,000, 30% wrong', value: '38.0%' },
      { label: '200 clean', value: '12.5%' },
      { label: 'Steps each', value: '600' },
    ],
    view: () => row(
      table({ title: 'exact match', cols: ['score'],
        rows: [['67.5%'], ['38.0%'], ['12.5%']], lead: (i) => ['2,000 clean', '2,000, 30% wrong', '200 clean'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_DATAQ, 'python', 'data_quality.py'), output(OUT_DATAQ, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Overfitting',
    title: 'Overfitting and early stopping',
    kind: 'Step',
    body: [
      'With only 64 examples, training loss falls to 0.000: the model has <strong>memorised</strong> them. Held-out loss tells the real story: it falls from 12.769 to its lowest, <strong>3.807 at step 10</strong>, then climbs to 9.244 by step 80.',
      'That turn is overfitting (05 Model Evaluation): after it, more training makes the model worse on new inputs. <strong>Early stopping</strong> keeps the checkpoint with the lowest held-out loss.',
      'For LLM fine-tuning this usually means 1–3 epochs, evaluating every few hundred steps, and saving the best checkpoint, not the last.',
    ],
    example: { title: 'Fighting overfitting', steps: [
      'More (and more varied) data.',
      'Fewer epochs, early stopping.',
      'Lower learning rate, or LoRA with a smaller rank.',
      'Dropout on the LoRA layers (lora_dropout).',
    ] },
    note: { title: 'Interview tip', text: 'Draw the two curves: training loss going down forever, held-out loss shaped like a U. Point at the bottom of the U and say “stop here”. This is the same picture for any model.' },
    plain: [
      { term: 'overfitting', means: 'Doing well on training data but worse on new data.', everyday: 'Memorising past papers without understanding.', ai: 'Train loss ≪ validation loss.' },
      { term: 'early stopping', means: 'Stopping, or keeping the checkpoint, where held-out loss is lowest.', everyday: 'Taking the cake out before it burns.', ai: 'load_best_model_at_end.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Examples', value: '64' },
      { label: 'Best held-out', value: '3.807 at step 10', hot: true },
      { label: 'Step 80 held-out', value: '9.244' },
      { label: 'Training loss', value: '0.000' },
    ],
    view: () => row(
      col(
        table({ title: '64 examples, full fine-tune', cols: ['train', 'held-out'],
          rows: [['13.101', '12.769'], ['2.101', '3.807'], ['0.001', '7.364'], ['0.000', '9.244']], lead: (i) => ['step 0', 'step 10', 'step 40', 'step 80'][i], rowTone: (i) => (i === 1 ? 'keep' : i > 1 ? 'drop' : '') }),
        callout('Prompt first, retrieve facts, fine-tune behaviour: mask the prompt, LoRA all linear layers, mix in general data, and stop at the lowest held-out loss.', 'hot'),
      ),
      col(codeBox(PY_OVERFIT, 'python', 'overfitting.py'), output(OUT_OVERFIT, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i > 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about fine-tuning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 6 and 7 come up most: when to fine-tune, how LoRA works, forgetting, and memory. Be ready to write y = Wx + (α/r)·BAx and to do the 16-bytes-per-parameter sum.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Mention evaluation every time: a baseline before training, a held-out task set, a general eval for forgetting, and the best checkpoint by held-out loss. That is what separates real fine-tuning experience from a tutorial.' },
    view: () => row(col(...FT_QA.slice(0, 5)), col(...FT_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is LoRA parameter counting; 2 and 3 are memory sums; 4 is training tokens and cost; 5 is the LoRA scale.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Fine-tune a small open model (0.5B–1.5B) with LoRA on 500 examples of a task from your own work, for example turning support emails into JSON. Score the base model, a prompt-only version and the fine-tuned model on 100 held-out examples, and check a general benchmark before and after.' },
    lines: part(11),
    view: () => row(
      col(...FT_PRACTICE_CARDS),
      col(
        codeBox(FT_PY_PRACTICE, 'python', 'practice.py'),
        output(FT_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
