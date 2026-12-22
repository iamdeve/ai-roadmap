// 08 · Small Models: SLMs, Distillation & Pruning. Why small language models
// (about 0.1B to 4B parameters) matter, what they need in memory, knowledge
// distillation from a teacher (soft labels and teacher-written data), pruning
// (unstructured vs structured, with a short "healing" fine-tune), and what
// actually gets faster on a CPU. Model Quantization, the third way to shrink
// a model, has its own lesson.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). The teacher is the small
// GPT from LLM Fundamentals fine-tuned on the "Last word" task from 08
// Fine-Tuning; the student is a smaller copy of the same design. Model sizes in
// step 2 are published parameter counts; memory is computed from them.
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SETUP = String.raw`# Small models. Setup (as in 08 Fine-Tuning): the course tokenizer, the small
# GPT from LLM Fundamentals, the "Last word" task, and a big model to learn from.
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
    return enc(f'<|user|>\nLast word: {" ".join(span)}<|end|>\n<|assistant|>\nAnswer:'), enc(' ' + span[-1]) + [END], span
train_set = [example() for _ in range(2000)]; test_set = [example() for _ in range(200)]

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

@torch.no_grad()
def generate(model, prompt, greedy=True, max_new=6):
    idx = list(prompt)
    for _ in range(max_new):
        logits = model(torch.tensor([idx]))[0, -1]
        nxt = logits.argmax().item() if greedy else torch.multinomial(F.softmax(logits, -1), 1).item()
        idx.append(nxt)
        if nxt == END: break
    return idx[len(prompt):]
def accuracy(model, data=test_set):
    model.eval(); return sum(generate(model, p) == a for p, a, _ in data) / len(data)

# Supervised fine-tuning on (prompt, answer) pairs, labels only on the answer.
def sft(model, steps, lr=1e-3, B=32, data=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0); model.train()
    for _ in range(steps):
        rows = random.sample(data or train_set, B); L = max(len(p) + len(a) for p, a, _ in rows)
        x = torch.full((B, L), END); y = torch.full((B, L), -100)
        for r, (p, a, _) in enumerate(rows):
            x[r, :len(p) + len(a)] = torch.tensor(p + a); y[r, len(p) - 1:len(p) + len(a) - 1] = torch.tensor(a)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
n_params = lambda m: sum(p.numel() for p in m.parameters())
base = GPT(); base.load_state_dict(torch.load('ckpt/base.pt'))
teacher = copy.deepcopy(base); random.seed(1); torch.manual_seed(0); sft(teacher, 600)
print(f'teacher: pretrained GPT, {n_params(teacher):,} parameters, fine-tuned 600 steps: exact match {accuracy(teacher):.1%}')`;
const OUT_SETUP = String.raw`teacher: pretrained GPT, 1,071,872 parameters, fine-tuned 600 steps: exact match 67.5%`;
const PY_SIZES = String.raw`# Small language models (SLMs): roughly 0.1B to 4B parameters. Memory for the
# weights alone is parameters x bytes per weight: 2 in 16-bit, about 0.5 in 4-bit.
models = [('SmolLM2-360M', 0.36), ('Qwen2.5-0.5B', 0.5), ('Llama 3.2 1B', 1.24), ('Gemma 2 2B', 2.6),
          ('Phi-3-mini', 3.8), ('Llama 3.1 8B', 8.0), ('Llama 3.1 70B', 70.6)]
for name, b in models:
    print(f'{name:<14} {b:5.2f}B  16-bit {b * 2:6.1f} GB   4-bit {b * 0.5:5.1f} GB', '  <- under 2 GB in 4-bit: phone-sized' if b * 0.5 <= 2 else '')`;
const OUT_SIZES = String.raw`SmolLM2-360M    0.36B  16-bit    0.7 GB   4-bit   0.2 GB   <- under 2 GB in 4-bit: phone-sized
Qwen2.5-0.5B    0.50B  16-bit    1.0 GB   4-bit   0.2 GB   <- under 2 GB in 4-bit: phone-sized
Llama 3.2 1B    1.24B  16-bit    2.5 GB   4-bit   0.6 GB   <- under 2 GB in 4-bit: phone-sized
Gemma 2 2B      2.60B  16-bit    5.2 GB   4-bit   1.3 GB   <- under 2 GB in 4-bit: phone-sized
Phi-3-mini      3.80B  16-bit    7.6 GB   4-bit   1.9 GB   <- under 2 GB in 4-bit: phone-sized
Llama 3.1 8B    8.00B  16-bit   16.0 GB   4-bit   4.0 GB
Llama 3.1 70B  70.60B  16-bit  141.2 GB   4-bit  35.3 GB`;
const PY_DISTIL = String.raw`# Knowledge distillation: train a small student to copy a big teacher.
# Student: the same design, 64 wide and 2 layers instead of 128 and 4.
# Labels are scarce (200), but the teacher can answer as many prompts as we like.
def make_batch(rows):
    L = max(len(p) + len(a) for p, a, *_ in rows); B = len(rows)
    x = torch.full((B, L), END); y = torch.full((B, L), -100)
    for r, (p, a, *_) in enumerate(rows):
        x[r, :len(p) + len(a)] = torch.tensor(p + a); y[r, len(p) - 1:len(p) + len(a) - 1] = torch.tensor(a)
    return x, y
def train_student(data, steps=1500, teacher_model=None, T=2.0, alpha=0.5, lr=3e-3, seed=0, d=64, layers=2, heads=2):
    torch.manual_seed(seed); random.seed(seed)
    s = GPT(d=d, layers=layers, heads=heads); opt = torch.optim.AdamW(s.parameters(), lr=lr); s.train()
    for _ in range(steps):
        x, y = make_batch(random.sample(data, 32)); logits = s(x); mask = y != -100
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)            # hard labels
        if teacher_model is not None:                                                            # + soft labels: the teacher's whole distribution
            with torch.no_grad(): t_logits = teacher_model(x)
            kd = F.kl_div(F.log_softmax(logits[mask] / T, -1), F.softmax(t_logits[mask] / T, -1), reduction='batchmean') * T * T
            loss = alpha * loss + (1 - alpha) * kd
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(s.parameters(), 1.0); opt.step()
    s.eval(); return s
few = train_set[:200]
hard = train_student(few)
print(f'student: {n_params(hard):,} parameters ({n_params(hard) / n_params(teacher):.0%} of the teacher), trained from scratch')
print(f'  200 labels only                       : {accuracy(hard):.1%}')
print(f'  200 labels + teacher soft labels      : {accuracy(train_student(few, teacher_model=teacher)):.1%}')
random.seed(9); extra = [example() for _ in range(5_000)]                                       # new prompts, no labels
seq_kd = [(p, generate(teacher, p), span) for p, _, span in extra]                               # the teacher writes the answers
student = train_student(few + seq_kd, teacher_model=teacher)
print(f'  + 5,000 teacher-written examples      : {accuracy(student):.1%}   (teacher {accuracy(teacher):.1%})')
print(f'  for comparison, 2,000 real labels only: {accuracy(train_student(train_set)):.1%}')`;
const OUT_DISTIL = String.raw`student: 239,360 parameters (22% of the teacher), trained from scratch
  200 labels only                       : 13.5%
  200 labels + teacher soft labels      : 16.5%
  + 5,000 teacher-written examples      : 68.5%   (teacher 67.5%)
  for comparison, 2,000 real labels only: 72.0%`;
const PY_UNSTRUCT = String.raw`# Pruning: remove weights the model barely uses. Unstructured pruning zeroes the
# smallest individual weights; the matrices keep their shape.
def prune_unstructured(model, sparsity):
    m = copy.deepcopy(model)
    ws = [mod.weight for b in m.blocks for mod in b.modules() if isinstance(mod, nn.Linear)]   # the transformer blocks' matrices
    cut = torch.cat([w.detach().abs().flatten() for w in ws]).quantile(sparsity)                # one threshold for all
    with torch.no_grad():
        for w in ws: w[w.abs() < cut] = 0
    return m
print(f'teacher, no pruning      : {accuracy(teacher):.1%}')
for sp in (0.3, 0.5, 0.7, 0.9):
    print(f'{sp:.0%} of block weights zeroed: {accuracy(prune_unstructured(teacher, sp)):.1%}')`;
const OUT_UNSTRUCT = String.raw`teacher, no pruning      : 67.5%
30% of block weights zeroed: 67.0%
50% of block weights zeroed: 66.5%
70% of block weights zeroed: 50.0%
90% of block weights zeroed: 0.0%`;
const PY_STRUCT = String.raw`# Structured pruning removes whole parts (here MLP neurons), so the matrices
# really shrink. It hurts more at first, so a short fine-tune ("healing") follows.
def prune_mlp(model, keep):
    m = copy.deepcopy(model)
    for b in m.blocks:
        up, down = b.mlp[0], b.mlp[2]
        score = up.weight.norm(dim=1) * down.weight.norm(dim=0)                    # how much each neuron matters
        idx = score.argsort(descending=True)[:int(keep * up.out_features)].sort().values
        new_up, new_down = nn.Linear(up.in_features, len(idx)), nn.Linear(len(idx), down.out_features)
        with torch.no_grad():
            new_up.weight.copy_(up.weight[idx]); new_up.bias.copy_(up.bias[idx])
            new_down.weight.copy_(down.weight[:, idx]); new_down.bias.copy_(down.bias)
        b.mlp[0], b.mlp[2] = new_up, new_down
    return m
healed = {}
for keep in (0.5, 0.25):
    pruned = healed[keep] = prune_mlp(teacher, keep); before = accuracy(pruned)
    random.seed(2); torch.manual_seed(2); sft(pruned, 150, lr=5e-4)
    print(f'keep {keep:.0%} of MLP neurons: {n_params(pruned):,} parameters ({n_params(pruned) / n_params(teacher):.0%}); '
          f'exact match {before:.1%} -> {accuracy(pruned):.1%} after 150 healing steps')`;
const OUT_STRUCT = String.raw`keep 50% of MLP neurons: 808,704 parameters (75%); exact match 30.0% -> 67.5% after 150 healing steps
keep 25% of MLP neurons: 677,120 parameters (63%); exact match 1.0% -> 64.5% after 150 healing steps`;
const PY_SPEED = String.raw`# Speed on a CPU, one prompt at a time: what users feel. Zeroed weights do not
# make dense matrix maths faster; smaller matrices do.
@torch.no_grad()
def tokens_per_second(model, n=40, reps=5):
    p = test_set[0][0]; t0 = time.time()
    for _ in range(reps):
        idx = list(p)
        for _ in range(n): idx.append(model(torch.tensor([idx[-64:]]))[0, -1].argmax().item())
    return n * reps / (time.time() - t0)
torch.set_num_threads(1)
rows = [('teacher', teacher), ('teacher, 50% weights zeroed', prune_unstructured(teacher, 0.5)),
        ('teacher, 50% MLP neurons cut', healed[0.5]), ('distilled student', student)]
for name, m in rows:
    print(f'{name:<29} {n_params(m):>9,} parameters  {n_params(m) * 4 / 2**20:4.1f} MB  {tokens_per_second(m):5.0f} tokens/s  exact match {accuracy(m):.1%}')
torch.set_num_threads(4)`;
const OUT_SPEED = String.raw`teacher                       1,071,872 parameters   4.1 MB    635 tokens/s  exact match 67.5%
teacher, 50% weights zeroed   1,071,872 parameters   4.1 MB    651 tokens/s  exact match 66.5%
teacher, 50% MLP neurons cut    808,704 parameters   3.1 MB    775 tokens/s  exact match 67.5%
distilled student               239,360 parameters   0.9 MB   2012 tokens/s  exact match 68.5%`;
const SM_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math
softmax = lambda z, T: [math.exp(v / T) / sum(math.exp(u / T) for u in z) for v in z]

# P1. Teacher logits [4, 2, 0]: probabilities at temperature 1 and 2.
print('P1 T=1', [round(p, 3) for p in softmax([4, 2, 0], 1)], 'T=2', [round(p, 3) for p in softmax([4, 2, 0], 2)])

# P2. Weights of a 3B model in 16-bit (2 bytes) and 4-bit (about 0.5 bytes).
print(f'P2 16-bit {3e9 * 2 / 1e9:.1f} GB, 4-bit {3e9 * 0.5 / 1e9:.1f} GB')

# P3. A 1B model with 50% of weights zeroed, 16-bit. Dense storage, and sparse storage
#     with a 2-byte value plus a 4-byte position for each weight kept.
print(f'P3 dense {1e9 * 2 / 1e9:.1f} GB, sparse {1e9 * 0.5 * (2 + 4) / 1e9:.1f} GB')

# P4. An MLP with gate, up and down matrices, 4,096 wide with 14,336 hidden neurons. Cut half the neurons.
before = 3 * 4096 * 14336
print(f'P4 {before / 1e6:.0f}M -> {3 * 4096 * 7168 / 1e6:.0f}M parameters per layer')

# P5. 50,000 prompts x 600 output tokens from a teacher API at an ASSUMED 10 dollars per million output
#     tokens, versus people writing answers at 2 minutes each and an ASSUMED 20 dollars an hour.
print(f'P5 teacher {50_000 * 600 / 1e6 * 10:,.0f} dollars, people {50_000 * 2 / 60 * 20:,.0f} dollars')`;
const SM_OUT_PRACTICE = String.raw`P1 T=1 [0.867, 0.117, 0.016] T=2 [0.665, 0.245, 0.09]
P2 16-bit 6.0 GB, 4-bit 1.5 GB
P3 dense 2.0 GB, sparse 3.0 GB
P4 176M -> 88M parameters per layer
P5 teacher 300 dollars, people 33,333 dollars`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['setup and the teacher', PY_SETUP],
  ['memory of real small models', PY_SIZES],
  ['knowledge distillation', PY_DISTIL],
  ['unstructured (magnitude) pruning', PY_UNSTRUCT],
  ['structured pruning and healing', PY_STRUCT],
  ['speed on a CPU', PY_SPEED],
  ['practice: solutions', SM_PY_PRACTICE],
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

const SM_QA = [
  card('1. What is a small language model, and when would you choose one?', 'A model of roughly 0.1B to 4B parameters, like Qwen2.5-0.5B, Llama 3.2 1B, Gemma 2 2B or Phi-3-mini (3.8B). Choose one for a narrow task at high volume, low latency, a phone or laptop, private data that must stay on the device, or low cost. In 4-bit, Phi-3-mini needs about 1.9 GB for its weights; an 8B model needs 4.0 GB (step 2).'),
  card('2. How do small models stay good despite their size?', 'More and better training data per parameter (trained far past the “compute-optimal” amount), carefully filtered and synthetic data, and distillation from bigger models. Then fine-tuning for one task: a small specialist often beats a big generalist on that task.'),
  card('3. What is knowledge distillation?', 'Training a small student to copy a big teacher. The student learns from the teacher’s outputs instead of, or as well as, human labels. With only 200 labels a student at 22% of the teacher’s size scored 13.5%; with 5,000 teacher-written examples it scored 68.5%, matching the 67.5% teacher (step 3).'),
  card('4. What are soft labels, and why does temperature matter?', 'Soft labels are the teacher’s full probability distribution, not just its top answer: they show which wrong answers are nearly right. Dividing logits by a temperature T > 1 flattens them so the student sees that detail; the KL loss is multiplied by T² to keep its scale. Logits [4, 2, 0] give 0.867, 0.117, 0.016 at T = 1 and 0.665, 0.245, 0.090 at T = 2 (exercise 1).'),
  card('5. Logit distillation vs sequence-level distillation: what is the difference?', 'Logit (word-level) distillation matches the teacher’s probabilities at each position and needs access to its logits, so a model you run yourself. Sequence-level distillation just trains on text the teacher wrote, so it works with an API. Here soft labels on 200 examples gave 16.5%; 5,000 teacher-written examples gave 68.5% (step 3).'),
  card('6. What is pruning? Unstructured vs structured.', 'Removing parts of a trained model it barely uses. Unstructured pruning zeroes single small weights: 50% zeroed kept 66.5% of 67.5% (step 4), but the matrices keep their shape. Structured pruning removes whole neurons, heads or layers, so the model really shrinks: cutting half the MLP neurons dropped it to 30.0%, and 150 healing steps brought it back to 67.5% (step 5).'),
  card('7. Does pruning make a model faster?', 'Only if the hardware or library uses the shape you removed. Zeroed weights in dense matrices are still multiplied: 635 vs 651 tokens/s here. Structured pruning shrinks the matrices: 775 tokens/s. GPUs speed up only special patterns like 2:4 sparsity. The distilled student, smaller in every matrix, ran at 2,012 tokens/s (step 6).'),
  card('8. Distillation, pruning or quantization: how do you choose?', 'Quantization (fewer bits per weight) is the quickest win and needs no training. Pruning removes parts and needs healing. Distillation trains a smaller model and gives the biggest speed-up, but costs a training run and data. They stack: NVIDIA’s Minitron models were pruned from bigger ones and then distilled.'),
  card('9. Why can a student match or beat its teacher on one task?', 'The teacher spreads its capacity over everything; the student spends all of its on one task, and the teacher’s soft labels and extra examples are cleaner than scarce human labels. Here the 22%-size student scored 68.5% against the teacher’s 67.5% (step 3). It won’t match the teacher on things it was never shown.'),
  card('10. What do you check before shipping a small model?', 'Quality on your task against the big model on the same held-out set, speed and memory on the real device (step 6), behaviour on unusual inputs and safety tests, and the licences of both the student’s base and the teacher whose outputs you trained on: some providers’ terms forbid training competing models on their outputs.'),
];

const SM_PRACTICE_CARDS = [
  card('P1. Temperature', 'A teacher gives logits [4, 2, 0]. What are the softmax probabilities at temperature 1, and at temperature 2?'),
  card('P2. SLM memory', 'How much memory do the weights of a 3B model need in 16-bit (2 bytes each) and in 4-bit (about 0.5 bytes)?'),
  card('P3. Sparse storage', 'A 1B model in 16-bit has 50% of its weights zeroed. Size stored dense, and stored sparse with a 2-byte value plus a 4-byte position for each kept weight?'),
  card('P4. Structured cut', 'An MLP layer has gate, up and down matrices, 4,096 wide with 14,336 hidden neurons. How many parameters before and after cutting half the hidden neurons?'),
  card('P5. Distillation data', '50,000 prompts with 600-token answers from a teacher API at an assumed 10 dollars per million output tokens, or people at 2 minutes per answer and an assumed 20 dollars an hour. Cost of each?'),
  card('Say it out loud', 'In one minute: “How would you make an LLM feature cheaper and faster with a smaller model, and how would you know it is still good enough?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-small-models',
  code,
  factsTitle: 'Small models',
  factsFoot: 'Small models win on narrow, high-volume, private or on-device tasks. Distil to transfer skill, prune whole parts and heal, quantize for memory, and measure speed on the real hardware.',
  steps: [
  {
    label: 'Why small',
    title: 'Small models: cheaper, faster, private',
    kind: 'Concept',
    body: [
      'Not every feature needs the biggest model. A <strong>small language model (SLM)</strong>, roughly 0.1B to 4B parameters, can run on a phone or laptop, answer in milliseconds, keep data on the device and cost a fraction per request.',
      'Three ways to get a smaller model that is still good: <strong>distillation</strong> (train a small model to copy a big one), <strong>pruning</strong> (cut parts a trained model barely uses) and <strong>quantization</strong> (store each weight in fewer bits, see 08 Model Quantization).',
      'The demo: the teacher is the small GPT from LLM Fundamentals, 1,071,872 parameters, fine-tuned for 600 steps on the “Last word” task: <strong>67.5%</strong> exact match. Everything below tries to keep that score with less.',
    ],
    example: { title: 'When a small model is the right choice', steps: [
      'One narrow task at high volume (classify, extract, route).',
      'Tight latency, like autocomplete or voice.',
      'On-device or offline, or data that must not leave.',
      'Cost per request matters more than broad knowledge.',
    ] },
    note: { title: 'In AI', text: 'Many products route requests: a small model handles the easy majority and passes hard ones to a big model. That keeps quality high and the average cost low.' },
    plain: [
      { term: 'SLM', means: 'A language model small enough for cheap or on-device use.', everyday: 'A city car instead of a lorry.', ai: 'Phi, Gemma, Llama 3.2 1B and 3B, Qwen small sizes.' },
      { term: 'teacher and student', means: 'The big model that knows, and the small one learning from it.', everyday: 'A master chef and an apprentice.', ai: 'Knowledge distillation.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Teacher size', value: '1,071,872 parameters' },
      { label: 'Fine-tune', value: '600 steps' },
      { label: 'Teacher score', value: '67.5%', hot: true },
      { label: 'Test prompts', value: '200' },
    ],
    view: () => row(
      table({ title: 'Three ways to shrink', cols: ['how', 'needs training?'],
        rows: [['train a small model to copy a big one', 'yes'], ['remove weights or whole parts', 'a short heal'], ['fewer bits per weight', 'usually no']], lead: (i) => ['distillation', 'pruning', 'quantization'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_SETUP, 'python', 'setup_teacher.py'), output(OUT_SETUP, { title: 'Output', tone: () => 'keep' })),
    ),
  },
  {
    label: 'SLM sizes',
    title: 'How small is small: memory of real models',
    kind: 'Concept',
    body: [
      'Memory for the weights is parameters × bytes per weight: 2 bytes in 16-bit, about 0.5 in 4-bit. That one sum decides where a model can run.',
      'SmolLM2-360M, Qwen2.5-0.5B, Llama 3.2 1B, Gemma 2 2B and Phi-3-mini (3.8B) all need <strong>under 2 GB in 4-bit</strong>: phone or laptop size. Llama 3.1 8B needs 4.0 GB in 4-bit; the 70B version needs 35.3 GB even in 4-bit and 141.2 GB in 16-bit.',
      'Small models are good because they are trained on <strong>far more data per parameter</strong> than older models, with heavy filtering, synthetic data (08 Synthetic Data) and distillation from bigger models. They know less about the world, so they shine on focused tasks, often after fine-tuning.',
    ],
    example: { title: 'Rough guide to where models run', steps: [
      'Under 2 GB (4-bit): phones, browsers, small laptops.',
      '4–8 GB: laptops and consumer GPUs.',
      '16–80 GB: one data-centre GPU.',
      'Above that: several GPUs (16 Distributed Training).',
    ] },
    note: { title: 'Watch out', text: 'Weights are not the whole bill: the KV cache grows with context length and users (08 Context Windows). A 1B model with a long context can need more memory than its weights.' },
    lines: part(2),
    facts: [
      { label: 'Phi-3-mini, 4-bit', value: '1.9 GB' },
      { label: 'Gemma 2 2B, 4-bit', value: '1.3 GB' },
      { label: 'Llama 3.1 8B, 4-bit', value: '4.0 GB' },
      { label: 'Llama 3.1 70B, 16-bit', value: '141.2 GB', hot: true },
    ],
    view: () => row(
      table({ title: 'Weights only', cols: ['params', '16-bit', '4-bit'],
        rows: [['0.5B', '1.0 GB', '0.2 GB'], ['1.24B', '2.5 GB', '0.6 GB'], ['3.8B', '7.6 GB', '1.9 GB'], ['8B', '16.0 GB', '4.0 GB'], ['70.6B', '141.2 GB', '35.3 GB']], lead: (i) => ['Qwen2.5-0.5B', 'Llama 3.2 1B', 'Phi-3-mini', 'Llama 3.1 8B', 'Llama 3.1 70B'][i], rowTone: (i) => (i < 3 ? 'keep' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_SIZES, 'python', 'slm_memory.py'), output(OUT_SIZES, { title: 'Output', tone: (i) => (i < 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Distillation',
    title: 'Knowledge distillation: a small student learns from the teacher',
    kind: 'Step',
    body: [
      'The student has the same design but is 64 wide with 2 layers instead of 128 and 4: <strong>239,360 parameters, 22% of the teacher</strong>, trained from scratch. Human labels are scarce: only 200.',
      'On the 200 labels alone it scores <strong>13.5%</strong>. Adding the teacher’s <strong>soft labels</strong> (its whole probability distribution at temperature 2) helps a little: 16.5%. Letting the teacher <strong>write answers to 5,000 new prompts</strong> (sequence-level distillation) lifts it to <strong>68.5%</strong>, matching the teacher.',
      'For comparison, 2,000 real labels alone gave 72.0%: this task is easy, so plenty of real data works too. Distillation pays when real labels are scarce or costly and the teacher can label as much as you need.',
    ],
    example: { title: 'Two kinds of distillation', steps: [
      'Logits (soft labels): match the teacher’s probabilities; needs its logits.',
      'Loss: α × CE(labels) + (1 − α) × T² × KL(teacher ‖ student).',
      'Sequence-level: train on text the teacher wrote; works with an API.',
      'Most LLM distillation today is sequence-level, at scale.',
    ] },
    note: { title: 'In AI', text: 'DistilBERT kept most of BERT’s accuracy at 60% of its size. Many small open models are trained partly on outputs of bigger ones. Check the teacher’s licence: some API terms forbid training competing models on their outputs.' },
    plain: [
      { term: 'soft labels', means: 'The teacher’s full probability for every possible answer.', everyday: 'A teacher saying “B, but C was close”, not just “B”.', ai: 'KL loss at a temperature.' },
      { term: 'temperature', means: 'A number dividing logits; above 1 it flattens the probabilities.', everyday: 'Turning up the contrast on faint details.', ai: 'T = 2 to 5 in distillation.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Student size', value: '239,360 (22%)' },
      { label: '200 labels only', value: '13.5%' },
      { label: '+ soft labels', value: '16.5%' },
      { label: '+ 5,000 teacher answers', value: '68.5%', hot: true },
    ],
    view: () => row(
      table({ title: 'Student, 22% of the teacher', cols: ['exact match'],
        rows: [['13.5%'], ['16.5%'], ['68.5%'], ['67.5%']], lead: (i) => ['200 labels', '+ soft labels', '+ 5,000 teacher answers', 'teacher'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_DISTIL, 'python', 'distillation.py'), output(OUT_DISTIL, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Unstructured pruning',
    title: 'Unstructured pruning: zero the smallest weights',
    kind: 'Step',
    body: [
      '<strong>Pruning</strong> removes what a trained model barely uses. The simplest form, <strong>magnitude pruning</strong>, sets the smallest weights to zero, here across all the transformer blocks’ matrices with one threshold.',
      'Zeroing 30% of the block weights cost almost nothing: 67.5% → 67.0%. 50%: <strong>66.5%</strong>. Then it breaks: 70% gave 50.0% and 90% gave <strong>0.0%</strong>.',
      'Models really do carry many near-useless weights. But the matrices keep their full shape, so the file and the maths are just as big unless you store and compute them as sparse (step 6, exercise 3).',
    ],
    example: { title: 'Reading the curve', steps: [
      'Up to about half: free, the model barely notices.',
      'Past that: accuracy falls fast.',
      'A short fine-tune after pruning moves the cliff further out.',
      'Big models usually tolerate more pruning than small ones.',
    ] },
    note: { title: 'In AI', text: 'Methods like SparseGPT and Wanda prune large LLMs to about 50% in one shot with little loss. GPUs speed up only special patterns, such as 2:4 sparsity (2 of every 4 weights zero).' },
    plain: [
      { term: 'sparsity', means: 'The share of weights that are zero.', everyday: 'How many seats in a cinema are empty.', ai: '50% sparse, 2:4 sparse.' },
    ],
    lines: part(4),
    facts: [
      { label: 'No pruning', value: '67.5%' },
      { label: '50% zeroed', value: '66.5%', hot: true },
      { label: '70% zeroed', value: '50.0%' },
      { label: '90% zeroed', value: '0.0%' },
    ],
    view: () => row(
      table({ title: 'Block weights zeroed', cols: ['exact match'],
        rows: [['67.5%'], ['67.0%'], ['66.5%'], ['50.0%'], ['0.0%']], lead: (i) => ['0%', '30%', '50%', '70%', '90%'][i], rowTone: (i) => (i <= 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_UNSTRUCT, 'python', 'magnitude_pruning.py'), output(OUT_UNSTRUCT, { title: 'Output', tone: (i) => (i <= 2 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Structured pruning',
    title: 'Structured pruning: cut whole neurons, then heal',
    kind: 'Step',
    body: [
      '<strong>Structured pruning</strong> removes whole parts, here MLP neurons, scored by how big their in and out weights are. The matrices really get smaller, so memory and time drop with no special hardware.',
      'Keeping 50% of the MLP neurons left 808,704 parameters (75%; the word table, not touched here, is a large share of this tiny model). Right after the cut it scored only <strong>30.0%</strong>. A short <strong>healing</strong> fine-tune of 150 steps brought it back to <strong>67.5%</strong>.',
      'Keeping only 25% fell to 1.0%, and healing recovered 64.5%. Structured pruning hurts more at first than zeroing weights, which is why healing (or distillation from the original) always follows.',
    ],
    example: { title: 'What can be cut', steps: [
      'MLP neurons (width).',
      'Attention heads.',
      'Whole layers (depth): often the middle ones matter least.',
      'Then heal: fine-tune or distil from the unpruned model.',
    ] },
    note: { title: 'In AI', text: 'NVIDIA’s Minitron models were made by pruning width and depth from a bigger model and then distilling from it; this needed far fewer training tokens than training the small model from scratch.' },
    plain: [
      { term: 'healing', means: 'A short fine-tune after pruning to recover accuracy.', everyday: 'Physio after an operation.', ai: 'Recovery training, often with distillation.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Keep 50%: right after', value: '30.0%' },
      { label: 'Keep 50%: healed', value: '67.5%', hot: true },
      { label: 'Keep 25%: healed', value: '64.5%' },
      { label: 'Healing', value: '150 steps' },
    ],
    view: () => row(
      table({ title: 'MLP neurons kept', cols: ['parameters', 'after cut', 'healed'],
        rows: [['808,704 (75%)', '30.0%', '67.5%'], ['677,120 (63%)', '1.0%', '64.5%']], lead: (i) => ['50%', '25%'][i], cellTone: (_i, j) => (j === 1 ? 'drop' : j === 2 ? 'keep' : '') }),
      col(codeBox(PY_STRUCT, 'python', 'structured_pruning.py'), output(OUT_STRUCT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Speed',
    title: 'What actually gets faster',
    kind: 'Result',
    body: [
      'Speed measured on one CPU thread, one prompt at a time, as users feel it. The teacher ran at <strong>635 tokens/s</strong>. With 50% of its weights zeroed: <strong>651</strong>, no real change, because dense matrix maths multiplies the zeros anyway.',
      'With half its MLP neurons cut and healed: <strong>775 tokens/s</strong>, with the same 67.5%. The distilled student, smaller in every matrix: <strong>2,012 tokens/s</strong> and 0.9 MB instead of 4.1 MB, at 68.5%.',
      'So: distillation gives the biggest speed-up, structured pruning a solid one, unstructured pruning almost none without special kernels. Quantization stacks on top of all of them.',
    ],
    example: { title: 'Measure it properly', steps: [
      'On the real device: phone, laptop or the serving GPU.',
      'Batch 1 for latency, big batches for throughput.',
      'Time to first token and tokens per second.',
      'Quality on the same test set beside every speed number.',
    ] },
    note: { title: 'Interview tip', text: '“We pruned 50% so it is twice as fast” is a red flag answer. Say which kind of pruning, and what the hardware does with it.' },
    lines: part(6),
    facts: [
      { label: 'Teacher', value: '635 tokens/s' },
      { label: '50% zeroed', value: '651 tokens/s' },
      { label: 'MLP cut + healed', value: '775 tokens/s' },
      { label: 'Distilled student', value: '2,012 tokens/s', hot: true },
    ],
    view: () => row(
      table({ title: 'One CPU thread, batch 1', cols: ['MB', 'tokens/s', 'exact match'],
        rows: [['4.1', '635', '67.5%'], ['4.1', '651', '66.5%'], ['3.1', '775', '67.5%'], ['0.9', '2,012', '68.5%']], lead: (i) => ['teacher', '50% zeroed', 'MLP cut + healed', 'distilled student'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_SPEED, 'python', 'speed.py'), output(OUT_SPEED, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Choosing',
    title: 'Distil, prune or quantize: choosing and combining',
    kind: 'Concept',
    body: [
      '<strong>Quantize first</strong>: fewer bits per weight (08 Model Quantization) cuts memory 2–4× with no training and little loss. It is the cheapest win and works on any model you can download.',
      '<strong>Distil</strong> when you need a much smaller or faster model for one task: it gave the biggest speed-up here (3× the teacher’s tokens per second at 22% of the size), but needs a teacher, data and a training run. <strong>Prune</strong> (structured, then heal) to trim a model you already have.',
      'They stack. A common recipe: prune a bigger model, distil from the original to heal it, then quantize for serving. Whatever you choose, compare against the big model on the same held-out set, and keep it as a fallback for hard cases.',
    ],
    example: { title: 'A decision path', steps: [
      'Does a small open model already do the task well enough? Use it.',
      'Too much memory? Quantize.',
      'Still too slow or costly at scale? Distil a smaller student.',
      'Have a model and some training budget? Prune structurally and heal.',
    ] },
    note: { title: 'Interview tip', text: 'Lead with measurement: “I’d build a held-out set from real traffic, score the big model, then try quantization, then a distilled student, and ship the smallest that stays within one or two points.”' },
    facts: [
      { label: 'Cheapest', value: 'quantization' },
      { label: 'Biggest speed-up', value: 'distillation', hot: true },
      { label: 'Trim what you have', value: 'structured pruning + heal' },
      { label: 'Combine', value: 'prune → distil → quantize' },
    ],
    view: () => row(
      table({ title: 'Three ways to shrink, compared', cols: ['memory', 'speed', 'training cost'],
        rows: [['2–4× less', 'often faster', 'none or small'], ['any size you train', 'up to many × faster', 'a full training run'], ['some less', 'only if structured', 'a short heal']], lead: (i) => ['quantization', 'distillation', 'pruning'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      callout('Measure first, shrink second: the smallest model that stays within a point or two of the big one on your test set wins.', 'hot'),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about small models, distillation and pruning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 6 and 7 come up most: when to use a small model, how distillation works, the two kinds of pruning, and whether pruning really speeds things up.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Every “smaller” claim needs two numbers beside it: quality on the same test set as the big model, and speed or memory measured on the real hardware. Without both, “we made it smaller” means nothing.' },
    view: () => row(col(...SM_QA.slice(0, 5)), col(...SM_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 7 of the code panel), which only import math.',
      'Exercise 1 is temperature in soft labels; 2 is SLM memory; 3 is why unstructured sparsity can make files bigger; 4 is a structured cut; 5 is the cost of distillation data.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Pick a task from your work (for example, tagging support messages). Label 300 examples with a big API model and check 50 by hand. Fine-tune a 0.5B–1.5B open model on them with LoRA, quantize it to 4-bit, and compare its accuracy, latency and cost per 1,000 requests against the big model on 100 held-out examples.' },
    lines: part(7),
    view: () => row(
      col(...SM_PRACTICE_CARDS),
      col(
        codeBox(SM_PY_PRACTICE, 'python', 'practice.py'),
        output(SM_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
