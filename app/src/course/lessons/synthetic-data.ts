// 08 · Synthetic Data: training data written by models. Generating examples
// with a teacher model, how its mistakes carry over, filtering with a verifier,
// why variety matters more than volume, model collapse when models train on
// their own output, and the recipes and risks (self-instruct, rejection
// sampling, licences, privacy, test contamination).
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). The teacher is the small
// GPT from LLM Fundamentals fine-tuned on the "Last word" task from 08
// Fine-Tuning; students are a smaller copy trained from scratch. Model collapse
// uses a word-pair model on the course text as a fast stand-in for an LLM.
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SETUP = String.raw`# Synthetic data. Setup (as in 08 Fine-Tuning): the course tokenizer, the small
# GPT from LLM Fundamentals, the "Last word" task, and a teacher model that will write data.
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
const PY_GEN = String.raw`# Generating synthetic data: write new prompts in code, let the teacher answer
# them. Cheap and unlimited, but the answers carry the teacher's mistakes.
def make_batch(rows):
    L = max(len(p) + len(a) for p, a, *_ in rows); B = len(rows)
    x = torch.full((B, L), END); y = torch.full((B, L), -100)
    for r, (p, a, *_) in enumerate(rows):
        x[r, :len(p) + len(a)] = torch.tensor(p + a); y[r, len(p) - 1:len(p) + len(a) - 1] = torch.tensor(a)
    return x, y
def train_student(data, steps=1500, lr=3e-3, seed=0):          # a small model (64 wide, 2 layers) trained from scratch
    torch.manual_seed(seed); random.seed(seed)
    s = GPT(d=64, layers=2, heads=2); opt = torch.optim.AdamW(s.parameters(), lr=lr); s.train()
    for _ in range(steps):
        x, y = make_batch(random.sample(data, 32))
        loss = F.cross_entropy(s(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(s.parameters(), 1.0); opt.step()
    s.eval(); return s
real = train_set[:200]                                          # the only human-labelled examples we have
random.seed(9); prompts = [example() for _ in range(5_000)]     # new prompts, generated in code
synthetic = [(p, generate(teacher, p), span) for p, _, span in prompts]
wrong = sum(y != enc(' ' + span[-1]) + [END] for _, y, span in synthetic)
print(f'{len(synthetic):,} synthetic examples written by the teacher ({accuracy(teacher):.1%} accurate); {wrong:,} answers are wrong ({wrong / len(synthetic):.1%})')
p, y, span = next(s for s in synthetic if s[1] != enc(' ' + s[2][-1]) + [END])
print(f'a wrong one: last word {span[-1]!r}, teacher wrote {tokenizer.decode(y).strip()!r}')`;
const OUT_GEN = String.raw`5,000 synthetic examples written by the teacher (67.5% accurate); 1,511 answers are wrong (30.2%)
a wrong one: last word 'shopping', teacher wrote 'part'`;
const PY_VERIFY = String.raw`# Filtering with a verifier. Many tasks can be checked by code (tests pass, the
# maths is right, the JSON parses). Here the check is "the answer is the last
# word of the prompt". Keep only examples that pass.
verify = lambda p, y, span: tokenizer.decode(y).strip() == span[-1]
clean = [s for s in synthetic if verify(*s)]
print(f'verifier keeps {len(clean):,} of {len(synthetic):,}')
for name, data in [('200 real only', real), ('200 real + 5,000 raw synthetic', real + synthetic),
                   (f'200 real + {len(clean):,} verified synthetic', real + clean)]:
    print(f'  student trained on {name:<34}: exact match {accuracy(train_student(data)):.1%}')`;
const OUT_VERIFY = String.raw`verifier keeps 3,489 of 5,000
  student trained on 200 real only                     : exact match 13.5%
  student trained on 200 real + 5,000 raw synthetic    : exact match 65.5%
  student trained on 200 real + 3,489 verified synthetic: exact match 77.5%`;
const PY_VARIETY = String.raw`# Diversity: synthetic data tends to repeat itself (models have favourite
# phrasings). A "lazy" generator that draws from 30 favourite words, against one
# that uses the whole vocabulary; both answers are checked, so only variety differs.
def synth(n, vocab, seed):
    r = random.Random(seed); out = []
    for _ in range(n):
        span = r.sample(vocab, r.randint(3, 7))
        out.append((enc(f'<|user|>\nLast word: {" ".join(span)}<|end|>\n<|assistant|>\nAnswer:'), enc(' ' + span[-1]) + [END], span))
    return out
lazy, varied = synth(3_000, words[:30], 1), synth(3_000, words, 2)
for name, data in [('lazy (30 words)', lazy), ('varied (all words)', varied)]:
    dup = 1 - len({tuple(p) for p, _, _ in data}) / len(data)
    distinct = len({w for _, _, s in data for w in s})
    print(f'{name:<19} {distinct:5,} distinct words, {dup:.1%} duplicate prompts; student: exact match {accuracy(train_student(real + data)):.1%}')`;
const OUT_VARIETY = String.raw`lazy (30 words)        26 distinct words, 1.0% duplicate prompts; student: exact match 40.0%
varied (all words)  2,152 distinct words, 0.0% duplicate prompts; student: exact match 77.5%`;
const PY_COLLAPSE = String.raw`# Model collapse: train each new model only on the previous model's output.
# Rare words get sampled less, then never, and the next model can't learn them.
# A word-pair (bigram) model on the course text stands in for an LLM: fast to retrain.
from collections import Counter, defaultdict
toks = [w for w in text.lower().split() if w.isalpha()]
held_out, real_text = toks[-20_000:], toks[:-20_000]
def fit(seq):
    pairs = defaultdict(Counter)
    for a, b in zip(seq, seq[1:]): pairs[a][b] += 1
    return pairs
def sample(model, n, r):
    w, out = r.choice(list(model)), []
    for _ in range(n):
        nxt = model.get(w)
        w = r.choice(list(model)) if not nxt else r.choices(list(nxt), weights=nxt.values())[0]
        out.append(w)
    return out
def coverage(model): return sum(w in model for w in set(held_out)) / len(set(held_out))   # share of held-out words it still knows
for real_share in (0.0, 0.5):
    r = random.Random(0); model = fit(real_text); row = [f'{coverage(model):.0%}']
    for gen in range(1, 9):
        data = sample(model, len(real_text), r)
        if real_share: data = data[:int(len(data) * (1 - real_share))] + real_text[:int(len(real_text) * real_share)]
        model = fit(data)
        if gen in (2, 4, 8): row.append(f'gen {gen}: {coverage(model):.0%}')
    print(f'{"only synthetic" if not real_share else "half real each time":<20} vocabulary kept: start {row[0]}, ' + ', '.join(row[1:]))`;
const OUT_COLLAPSE = String.raw`only synthetic       vocabulary kept: start 83%, gen 2: 75%, gen 4: 69%, gen 8: 62%
half real each time  vocabulary kept: start 83%, gen 2: 77%, gen 4: 74%, gen 8: 74%`;
const SY_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. The teacher is right 67.5% of the time and the verifier keeps only right answers.
#     How many examples must it write to keep 10,000?
need = 10_000 / 0.675
print(f'P1 about {need:,.0f} examples')

# P2. Those examples at about 500 output tokens each and an ASSUMED 10 dollars per million output tokens.
print(f'P2 about {need * 500 / 1e6 * 10:,.0f} dollars')

# P3. 3,000 generated prompts, of which 900 are unique.
print(f'P3 {1 - 900 / 3_000:.0%} are duplicates')

# P4. You want 30% real examples in the mix and have 1,200 real ones. Largest mix, and how much synthetic?
total = 1_200 / 0.30
print(f'P4 {total:,.0f} examples in all, {total - 1_200:,.0f} synthetic')

# P5. Training only on its own output, a model keeps 96% of its vocabulary each generation. From 83%, after 8?
print(f'P5 {0.83 * 0.96 ** 8:.1%}')`;
const SY_OUT_PRACTICE = String.raw`P1 about 14,815 examples
P2 about 74 dollars
P3 70% are duplicates
P4 4,000 examples in all, 2,800 synthetic
P5 59.9%`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['setup and the teacher', PY_SETUP],
  ['generating synthetic data', PY_GEN],
  ['filtering with a verifier', PY_VERIFY],
  ['variety', PY_VARIETY],
  ['model collapse', PY_COLLAPSE],
  ['practice: solutions', SY_PY_PRACTICE],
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

const SY_QA = [
  card('1. What is synthetic data, and why use it for LLMs?', 'Training examples written by a model instead of people: instructions, answers, conversations, reasoning traces. It is fast, cheap and unlimited, covers cases real data lacks, and avoids exposing real users’ data. With only 200 human labels a student scored 13.5%; adding verified synthetic examples took it to 77.5% (step 3).'),
  card('2. How do you generate synthetic data?', 'Write or generate the prompts (templates, seed tasks expanded by a model, personas, real user questions), then have a strong model answer them. Self-instruct grows a few seed tasks into thousands; Evol-Instruct makes them harder step by step. Here prompts came from code and a teacher answered 5,000 of them (step 2).'),
  card('3. What is the biggest risk of synthetic data, and how do you handle it?', 'It carries the generator’s mistakes: 1,511 of 5,000 teacher answers (30.2%) were wrong here, and a student trained on them reached only 65.5%. Filter it: checks by code where possible, an LLM judge or reward model otherwise, and spot checks by people. Keeping only the 3,489 verified examples gave 77.5% (steps 2–3).'),
  card('4. What is rejection sampling?', 'Generate several answers per prompt and keep only those that pass a check, like unit tests, a correct maths answer or a high reward-model score. It is how many reasoning and coding datasets are built, and it is why a student can beat its teacher: it learns only from the teacher’s best answers, as the 77.5% student did against a 67.5% teacher (step 3).'),
  card('5. Why does variety matter so much?', 'Models repeat favourite phrasings and topics, so synthetic sets can be large but narrow. A generator limited to 30 favourite words gave a student 40.0%; the same number of examples over all 2,152 words gave 77.5% (step 4). Vary prompts with seeds, personas and topics, and measure distinct n-grams and duplicates.'),
  card('6. What is model collapse?', 'When models are trained on the output of earlier models, rare things get sampled less, then never, and each generation knows less. A word-pair model trained only on its own text kept 83% → 62% of the held-out vocabulary over 8 generations; with half real data each time it held at 74% (step 5). Always keep real data in the mix.'),
  card('7. How do you mix real and synthetic data?', 'Keep a solid share of real data, especially real user inputs, and treat synthetic as an addition, not a replacement. Weight or cap synthetic sources, deduplicate, and always evaluate on real held-out data, never on synthetic. Tune the ratio on that real test set.'),
  card('8. What is test contamination, and how does synthetic data cause it?', 'Test questions leaking into training data, so scores look better than real ability. A generator that has seen a benchmark can reproduce its questions. Check overlap (exact and n-gram) between synthetic data and your test sets, remove matches, and keep a private test set the generator never saw.'),
  card('9. What legal and privacy issues come with synthetic data?', 'Licences: some model providers’ terms forbid using their outputs to train competing models, so check before you distil from an API. Privacy: a generator can copy real personal data from its training or prompts into “synthetic” examples, so scan for it. Bias: a generator’s biases are copied and can grow.'),
  card('10. How would you build a synthetic dataset for a support-ticket classifier?', 'Start from real tickets (anonymised) to learn the categories and style; generate new tickets per category with varied personas, products and tones; have a strong model label them; check labels with a second judge and people on a sample; deduplicate and remove anything too close to the test set; train on real plus synthetic and evaluate only on real held-out tickets.'),
];

const SY_PRACTICE_CARDS = [
  card('P1. Yield', 'The teacher is right 67.5% of the time and the verifier keeps only right answers. How many examples must it write to keep 10,000?'),
  card('P2. Cost', 'Those examples at about 500 output tokens each and an assumed 10 dollars per million output tokens. About how much?'),
  card('P3. Duplicates', 'A generator wrote 3,000 prompts, of which 900 are unique. What share are duplicates?'),
  card('P4. The mix', 'You want 30% real examples in the training mix and you have 1,200 real ones. What is the largest mix, and how many synthetic examples go in it?'),
  card('P5. Collapse', 'Training only on its own output, a model keeps 96% of its vocabulary each generation. Starting from 83%, what is left after 8 generations?'),
  card('Say it out loud', 'In one minute: “How would you use synthetic data to fine-tune a model, and what could go wrong?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-synthetic-data',
  code,
  factsTitle: 'Synthetic data',
  factsFoot: 'Generate widely, verify strictly, deduplicate, keep real data in the mix, and evaluate only on real held-out data.',
  steps: [
  {
    label: 'Why synthetic',
    title: 'Synthetic data: training examples written by models',
    kind: 'Concept',
    body: [
      'Good human-written training data is slow and expensive. <strong>Synthetic data</strong> is written by a model instead: instructions, answers, whole conversations, reasoning steps. It is fast, cheap and nearly unlimited, it can cover rare cases on purpose, and it keeps real users’ data out of training.',
      'Most modern LLMs use a lot of it: in fine-tuning, in alignment pairs (08 Alignment) and to train small models (08 Small Models). The catch is that a model can only write what it knows, mistakes included.',
      'The demo: a teacher (the small GPT from LLM Fundamentals, fine-tuned for 600 steps, <strong>67.5%</strong> on the “Last word” task) writes training data for a smaller student that has only 200 human-labelled examples.',
    ],
    example: { title: 'Where synthetic data is used', steps: [
      'Instruction tuning: prompts and answers.',
      'Preference pairs for DPO or reward models.',
      'Reasoning and code, checked by tests or maths.',
      'Training small models from a big one (distillation).',
    ] },
    note: { title: 'In AI', text: 'Phi models were famously trained on “textbook-quality” synthetic text; Alpaca was fine-tuned on 52,000 instructions written by a larger model; reasoning models are trained on model-written solutions that passed checks.' },
    plain: [
      { term: 'synthetic data', means: 'Training examples generated by a model.', everyday: 'Practice questions written by a tutor.', ai: 'Self-instruct, distillation data.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Teacher', value: '67.5% exact match' },
      { label: 'Human labels', value: '200' },
      { label: 'Student', value: '64 wide, 2 layers' },
      { label: 'Task', value: '“Last word”', hot: true },
    ],
    view: () => row(
      table({ title: 'Human vs synthetic data', cols: ['human', 'synthetic'],
        rows: [['slow, costly', 'fast, cheap'], ['limited', 'as much as you want'], ['people’s mistakes', 'the model’s mistakes'], ['may hold personal data', 'can avoid it (check!)']], lead: (i) => ['speed', 'amount', 'errors', 'privacy'][i] }),
      col(codeBox(PY_SETUP, 'python', 'setup_teacher.py'), output(OUT_SETUP, { title: 'Output', tone: () => 'keep' })),
    ),
  },
  {
    label: 'Generate',
    title: 'Generating examples, mistakes included',
    kind: 'Step',
    body: [
      'Two parts: the <strong>prompts</strong> and the <strong>answers</strong>. Prompts here are made in code (random word lists); in real projects they come from templates, seed tasks a model expands (self-instruct), personas or real user questions. A teacher model writes the answers.',
      'The teacher answered <strong>5,000</strong> new prompts in seconds. But it is only 67.5% accurate, and that shows: <strong>1,511 answers (30.2%) are wrong</strong>. For “shopping” it wrote “part”.',
      'A student trained on this raw data learns those mistakes as if they were right. Here we can count them because the task has a known answer; in real projects you need a way to find them, which is the next step.',
    ],
    example: { title: 'Ways to get prompts', steps: [
      'Templates filled in code (as here).',
      'Self-instruct: a model writes new tasks from a few seeds.',
      'Personas: “write a question a nurse would ask about…”.',
      'Real user questions, anonymised (best for realism).',
    ] },
    note: { title: 'Watch out', text: 'A generator writes confidently whether it is right or not. Never assume generated answers are correct because they read well.' },
    plain: [
      { term: 'self-instruct', means: 'A model writing new training tasks from a few examples.', everyday: 'A teacher inventing more exercises like the ones in the book.', ai: 'Alpaca, Evol-Instruct.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Examples written', value: '5,000' },
      { label: 'Teacher accuracy', value: '67.5%' },
      { label: 'Wrong answers', value: '1,511 (30.2%)', hot: true },
      { label: 'Example mistake', value: '“shopping” → “part”' },
    ],
    view: () => row(
      table({ title: '5,000 teacher-written examples', cols: ['count'],
        rows: [['3,489'], ['1,511']], lead: (i) => ['right', 'wrong'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_GEN, 'python', 'generate.py'), output(OUT_GEN, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Verify',
    title: 'Filter with a verifier: fewer but right examples win',
    kind: 'Result',
    body: [
      'Many tasks can be checked by code: tests pass, the maths is right, the JSON parses, the SQL returns the expected rows. Here the <strong>verifier</strong> checks that the answer is the last word of the prompt. It kept <strong>3,489 of 5,000</strong>.',
      'Students trained from scratch: on the 200 real labels only, <strong>13.5%</strong>. Plus all 5,000 raw synthetic examples, <strong>65.5%</strong>: it learned the teacher’s mistakes too. Plus only the 3,489 verified ones, <strong>77.5%</strong>, better than the teacher itself.',
      'This is <strong>rejection sampling</strong>: generate, check, keep the good ones. When no code can check, use an LLM judge or a reward model, and have people review a sample.',
    ],
    example: { title: 'Filters, strongest first', steps: [
      'Checks by code: tests, exact answers, schemas.',
      'A second model as judge, with a rubric.',
      'Rules: length, language, banned content.',
      'People reviewing a random sample.',
    ] },
    note: { title: 'In AI', text: 'Reasoning models are trained this way at scale: generate many solutions, keep those with the right final answer or passing tests. 08 Alignment calls this RL with verifiable rewards (RLVR).' },
    plain: [
      { term: 'verifier', means: 'Code or a model that checks whether an answer is right.', everyday: 'An answer key.', ai: 'Unit tests, maths checkers, reward models.' },
      { term: 'rejection sampling', means: 'Generating several answers and keeping only the ones that pass a check.', everyday: 'Taking ten photos and keeping the sharp one.', ai: 'Building reasoning and code datasets.' },
    ],
    lines: part(3),
    facts: [
      { label: '200 real only', value: '13.5%' },
      { label: '+ 5,000 raw', value: '65.5%' },
      { label: '+ 3,489 verified', value: '77.5%', hot: true },
      { label: 'Teacher', value: '67.5%' },
    ],
    view: () => row(
      table({ title: 'Student trained on', cols: ['exact match'],
        rows: [['13.5%'], ['65.5%'], ['77.5%'], ['67.5%']], lead: (i) => ['200 real', '+ 5,000 raw synthetic', '+ 3,489 verified synthetic', '(the teacher)'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_VERIFY, 'python', 'verify.py'), output(OUT_VERIFY, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Variety',
    title: 'Variety beats volume',
    kind: 'Step',
    body: [
      'Models have favourites: phrasings, names, topics. Generated data can be huge and still narrow. Here two generators wrote 3,000 checked examples each; only their variety differs.',
      'The “lazy” one drew from 30 favourite words (26 distinct): a student trained on it scored <strong>40.0%</strong>, because the test uses words it never saw. The varied one used <strong>2,152 distinct words</strong>: <strong>77.5%</strong>.',
      'Real generators are subtler, so measure variety: distinct words and n-grams, duplicate rate, topic and length spread, and compare them with real data. Vary prompts with seeds, personas, topics and temperatures on purpose.',
    ],
    example: { title: 'Ways to add variety', steps: [
      'Seed each prompt with a topic, persona or document.',
      'Sample with temperature, several generators if you can.',
      'Deduplicate exact and near-duplicate examples.',
      'Check coverage against real data (topics, lengths, languages).',
    ] },
    note: { title: 'Watch out', text: 'Duplicates were only 1.0% in the lazy set, yet it was far worse: low duplication does not mean good coverage. Look at what is missing, not just what repeats.' },
    lines: part(4),
    facts: [
      { label: 'Lazy, distinct words', value: '26' },
      { label: 'Lazy student', value: '40.0%' },
      { label: 'Varied, distinct words', value: '2,152' },
      { label: 'Varied student', value: '77.5%', hot: true },
    ],
    view: () => row(
      table({ title: '3,000 checked examples each', cols: ['distinct words', 'student'],
        rows: [['26', '40.0%'], ['2,152', '77.5%']], lead: (i) => ['lazy (30 words)', 'varied (all words)'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_VARIETY, 'python', 'variety.py'), output(OUT_VARIETY, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Collapse',
    title: 'Model collapse: models trained on their own output',
    kind: 'Step',
    body: [
      'If each new model is trained only on text from the previous one, rare things are sampled a bit less each time, then not at all, and the next model can’t learn them. Quality and variety shrink: <strong>model collapse</strong>.',
      'A word-pair model trained on the course text knew 83% of the words in held-out text. Retrained 8 times, each time only on its own samples: 75% after 2 generations, 69% after 4, <strong>62% after 8</strong>, and still falling.',
      'With <strong>half real text</strong> in each generation it held at <strong>74%</strong>. The lesson for LLMs: keep real, human data in every training mix, and be careful as more of the web is written by models.',
    ],
    example: { title: 'Avoiding collapse', steps: [
      'Keep a fixed share of real data in every round.',
      'Don’t train repeatedly on a model’s own unfiltered output.',
      'Filter and deduplicate synthetic data each round.',
      'Track variety (distinct words, rare-case accuracy) over time.',
    ] },
    note: { title: 'In AI', text: 'A 2024 Nature paper (Shumailov et al.) showed this for language models: the tails of the distribution disappear first. Mixing in real data slows or stops it.' },
    plain: [
      { term: 'model collapse', means: 'Models getting worse and narrower when trained on model output, generation after generation.', everyday: 'A photocopy of a photocopy of a photocopy.', ai: 'Lost rare words, facts and styles.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Start', value: '83% of words' },
      { label: 'Only synthetic, gen 8', value: '62%', hot: true },
      { label: 'Half real, gen 8', value: '74%' },
      { label: 'Stand-in model', value: 'word pairs' },
    ],
    view: () => row(
      table({ title: 'Held-out vocabulary kept', cols: ['start', 'gen 2', 'gen 4', 'gen 8'],
        rows: [['83%', '75%', '69%', '62%'], ['83%', '77%', '74%', '74%']], lead: (i) => ['only synthetic', 'half real'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_COLLAPSE, 'python', 'model_collapse.py'), output(OUT_COLLAPSE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Recipes & risks',
    title: 'Recipes, and what can go wrong',
    kind: 'Concept',
    body: [
      'Common recipes: <strong>self-instruct</strong> and <strong>Evol-Instruct</strong> (grow and harden tasks from seeds), <strong>persona-driven</strong> generation (the same task from thousands of points of view), <strong>rejection sampling</strong> with checks (step 3), <strong>simulated conversations</strong> between a user model and an assistant, and <strong>AI feedback</strong> for preference pairs (RLAIF).',
      'Risks: copied <strong>mistakes and bias</strong>; narrow data (step 4); <strong>collapse</strong> (step 5); <strong>test contamination</strong>, when a generator reproduces benchmark questions; <strong>privacy</strong>, when real personal data slips into “synthetic” examples; and <strong>licences</strong>: some providers’ terms forbid training competing models on their outputs.',
      'The safe pattern: generate widely, verify strictly, deduplicate, scan for personal data and test overlap, keep real data in the mix, and evaluate only on real held-out data.',
    ],
    example: { title: 'A synthetic-data checklist', steps: [
      'Licence of the generator allows training on its output?',
      'Verified (code, judge, people) and deduplicated?',
      'No overlap with test sets; no personal data?',
      'Evaluated on real data, with real data in the mix?',
    ] },
    note: { title: 'Interview tip', text: 'When asked about synthetic data, say both halves: it is how most modern models get enough good data, and it only works with verification, variety and real-data evaluation.' },
    facts: [
      { label: 'Biggest lever', value: 'verification', hot: true },
      { label: 'Second', value: 'variety' },
      { label: 'Always', value: 'real data in the mix' },
      { label: 'Evaluate on', value: 'real held-out data' },
    ],
    view: () => row(
      table({ title: 'Risks and fixes', cols: ['fix'],
        rows: [['verifier, judge, review'], ['seeds, personas, dedupe'], ['keep real data'], ['overlap checks, private test set'], ['scan and remove'], ['read the terms']], lead: (i) => ['copied mistakes', 'narrow data', 'collapse', 'test contamination', 'personal data', 'licences'][i] }),
      callout('Generate widely, verify strictly, keep it varied, keep real data in, and judge it on real data.', 'hot'),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about synthetic data',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 5 and 6 come up most: copied mistakes and filtering, variety, and model collapse. Be ready to design a synthetic dataset for a task the interviewer names (question 10).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Always end with evaluation on real data. A model trained on synthetic data and tested on synthetic data can look perfect and fail on the first real user.' },
    view: () => row(col(...SY_QA.slice(0, 5)), col(...SY_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 6 of the code panel), which need no imports.',
      'Exercises 1 and 2 are the yield and cost of verified data; 3 is duplicates; 4 is the real-to-synthetic mix; 5 is collapse over generations.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take 50 real examples of a task from your work (for example, extracting order details from WhatsApp messages). Have a strong model write 1,000 more with varied personas, check them with code (the JSON parses, required fields present) and by reading 50, then fine-tune a small model on real + synthetic and test it only on 100 real held-out messages.' },
    lines: part(6),
    view: () => row(
      col(...SY_PRACTICE_CARDS),
      col(
        codeBox(SY_PY_PRACTICE, 'python', 'practice.py'),
        output(SY_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
