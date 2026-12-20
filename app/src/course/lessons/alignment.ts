// 08 · Alignment: RLHF & DPO. After supervised fine-tuning (SFT), preference
// tuning teaches a model which of two answers people prefer. Preference pairs
// sampled from the SFT model, a Bradley-Terry reward model, RLHF with GRPO
// (the group form of PPO) and a KL penalty, reward hacking caught in a real
// run, DPO written from scratch, its beta, win rates, the GPU memory of each
// method, and the wider family (IPO, KTO, ORPO, SimPO, RLAIF, RLVR).
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). The model is the small GPT
// from LLM Fundamentals, and the "labeller" is a rule (prefer the correct
// answer) standing in for people, so the whole pipeline runs in minutes.
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SETUP = String.raw`# Alignment starts from an SFT model. Setup (as in 08 Fine-Tuning): the course
# tokenizer, the small GPT from LLM Fundamentals, and the "Last word" task.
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

# Stage 1, SFT: 250 steps of supervised fine-tuning on (prompt, answer) pairs.
def sft(model, steps, lr=1e-3, B=32):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0); model.train()
    for _ in range(steps):
        rows = random.sample(train_set, B); L = max(len(p) + len(a) for p, a, _ in rows)
        x = torch.full((B, L), END); y = torch.full((B, L), -100)
        for r, (p, a, _) in enumerate(rows):
            x[r, :len(p) + len(a)] = torch.tensor(p + a); y[r, len(p) - 1:len(p) + len(a) - 1] = torch.tensor(a)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
base = GPT(); base.load_state_dict(torch.load('ckpt/base.pt')); base.eval()
sft_model = copy.deepcopy(base); random.seed(1); torch.manual_seed(0); sft(sft_model, 250)
print(f'base model {accuracy(base):.1%} -> SFT model {accuracy(sft_model):.1%} exact match on 200 test prompts')`;
const OUT_SETUP = String.raw`base model 0.0% -> SFT model 54.0% exact match on 200 test prompts`;
const PY_PAIRS = String.raw`# Stage 2, preference data: sample 4 answers per prompt from the SFT model and
# let a labeller pick a better and a worse one. Our "labeller" prefers the
# correct last word; prompts where all 4 answers are equally good are dropped.
random.seed(2); torch.manual_seed(2)
show = lambda ids: tokenizer.decode(ids).strip() or '(empty)'
pairs, ties = [], 0
for _ in range(6000):
    p, a, span = example()
    ys = [generate(sft_model, p, greedy=False) for _ in range(4)]
    good, bad = [y for y in ys if y == a], [y for y in ys if y != a]
    if not good or not bad: ties += 1; continue
    pairs.append((p, good[0], bad[0]))
pref_train, pref_test = pairs[:-200], pairs[-200:]
p, c, r = pairs[0]
print('prompt  :', tokenizer.decode(p, skip_special_tokens=False).split('Last word: ')[1].split('<|end|>')[0])
print('chosen  :', show(c), '| rejected:', show(r))
print(f'6,000 prompts -> {len(pairs):,} preference pairs ({ties:,} prompts with no clear winner); {len(pref_train):,} train, {len(pref_test)} test')`;
const OUT_PAIRS = String.raw`prompt  : value older gives needs catches input the
chosen  : the | rejected: four
6,000 prompts -> 1,101 preference pairs (4,899 prompts with no clear winner); 901 train, 200 test`;
const PY_RM = String.raw`# Stage 3a (RLHF), the reward model: the SFT network with its word head replaced
# by one number. Trained on pairs with the Bradley-Terry loss
# -log sigmoid(r_chosen - r_rejected): the chosen answer must score higher.
class RewardModel(nn.Module):
    def __init__(self, gpt):
        super().__init__()
        self.gpt, self.score = copy.deepcopy(gpt), nn.Linear(128, 1)
    def forward(self, seqs):                       # seqs: list of token lists
        L = max(map(len, seqs)); x = torch.full((len(seqs), L), END)
        for i, s in enumerate(seqs): x[i, :len(s)] = torch.tensor(s)
        g = self.gpt; h = g.tok(x) + g.pos(torch.arange(L))
        for b in g.blocks: h = b(h)
        last = torch.tensor([len(s) - 1 for s in seqs])
        return self.score(g.norm(h)[torch.arange(len(seqs)), last]).squeeze(-1)
def pair_accuracy(rm, data):
    with torch.no_grad():
        return (rm([p + c for p, c, _ in data]) > rm([p + r for p, _, r in data])).float().mean().item()
torch.manual_seed(3); random.seed(3)
rm = RewardModel(sft_model)
print(f'reward model before training: {pair_accuracy(rm, pref_test):.1%} of test pairs ranked right')
opt = torch.optim.AdamW(rm.parameters(), lr=1e-4)
for step in range(300):
    rows = random.sample(pref_train, 32)
    rc, rr = rm([p + c for p, c, _ in rows]), rm([p + r for p, _, r in rows])
    loss = -F.logsigmoid(rc - rr).mean()
    opt.zero_grad(); loss.backward(); opt.step()
rm.eval()
print(f'after 300 steps: loss {loss.item():.3f}, {pair_accuracy(rm, pref_test):.1%} of test pairs ranked right')
with torch.no_grad():
    for p, c, r in pref_test[:2]:
        sc, sr = rm([p + c, p + r]).tolist()
        print(f'chosen {show(c)!r} {sc:+.2f} vs rejected {show(r)!r} {sr:+.2f}:', 'right' if sc > sr else 'WRONG')`;
const OUT_RM = String.raw`reward model before training: 48.0% of test pairs ranked right
after 300 steps: loss 0.053, 83.5% of test pairs ranked right
chosen 'model' -2.08 vs rejected 'breajorial' -0.14: WRONG
chosen 'but' +4.45 vs rejected 'cut' -3.95: right`;
const PY_RLHF = String.raw`# Stage 3b (RLHF), optimise the policy against the reward model. This is GRPO,
# the group version of PPO used for recent reasoning models: sample 4 answers
# per prompt, score them, and push up the ones that beat their group's average.
# A KL penalty (beta) keeps the policy close to the SFT model it started from.
def logprobs(model, prompts, answers):            # sum of log p(answer | prompt), one per row
    seqs = [p + a for p, a in zip(prompts, answers)]; L = max(map(len, seqs))
    x = torch.full((len(seqs), L), END); mask = torch.zeros(len(seqs), L - 1)
    for i, (p, a) in enumerate(zip(prompts, answers)):
        x[i, :len(p) + len(a)] = torch.tensor(p + a); mask[i, len(p) - 1:len(p) + len(a) - 1] = 1
    lp = F.log_softmax(model(x)[:, :-1], -1).gather(-1, x[:, 1:, None]).squeeze(-1)
    return (lp * mask).sum(1)
def grpo(policy, reward_fn, steps, beta, lr, prompts_per_step=16, G=4):
    ref = sft_model; opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    for _ in range(steps):
        ps = [example()[0] for _ in range(prompts_per_step)]
        P = [p for p in ps for _ in range(G)]
        with torch.no_grad():
            Y = [generate(policy, p, greedy=False) for p in P]
            R = reward_fn(P, Y).view(-1, G)
            adv = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-6)).flatten()
            ref_lp = logprobs(ref, P, Y)
        policy.train(); lp = logprobs(policy, P, Y)
        kl = lp - ref_lp                                    # per-sample estimate of KL(policy || ref)
        loss = -(adv * lp).mean() + beta * kl.mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
    policy.eval(); return R.mean().item(), kl.mean().item()
rm_reward = lambda P, Y: rm([p + y for p, y in zip(P, Y)])
@torch.no_grad()
def report(name, model):                             # exact match, mean reward-model score, KL to SFT on test prompts
    P = [p for p, _, _ in test_set]; Y = [generate(model, p) for p in P]
    r = rm([p + y for p, y in zip(P, Y)]).mean().item(); kl = (logprobs(model, P, Y) - logprobs(sft_model, P, Y)).mean().item()
    print(f'{name:<22} exact match {accuracy(model):6.1%} | reward model score {r:+.2f} | KL to SFT {kl:5.2f}')
torch.manual_seed(4); random.seed(4)
rlhf_model = copy.deepcopy(sft_model); t0 = time.time()
grpo(rlhf_model, rm_reward, steps=150, beta=0.1, lr=3e-5)
report('SFT model', sft_model); report('RLHF (GRPO) model', rlhf_model)
print(f'150 steps x 64 sampled answers, {time.time() - t0:.0f} s')`;
const OUT_RLHF = String.raw`SFT model              exact match  54.0% | reward model score +0.25 | KL to SFT  0.00
RLHF (GRPO) model      exact match  59.5% | reward model score +1.01 | KL to SFT  0.42
150 steps x 64 sampled answers, 45 s`;
const PY_HACK = String.raw`# Reward hacking: train harder (lr 1e-4, 200 steps) with no KL penalty. The
# reward model is only 83.5% right, and the policy finds its blind spots.
torch.manual_seed(5); random.seed(5)
hacked = copy.deepcopy(sft_model)
grpo(hacked, rm_reward, steps=200, beta=0.0, lr=1e-4)
report('hacked, beta = 0', hacked)
for p, a, span in test_set[:3]:
    print(f'  last word {span[-1]!r}: SFT says {show(generate(sft_model, p))!r}, hacked says {show(generate(hacked, p))!r}')`;
const OUT_HACK = String.raw`hacked, beta = 0       exact match   1.0% | reward model score +3.83 | KL to SFT 12.72
  last word 'say': SFT says 'saying', hacked says 'per'
  last word 'results': SFT says 'even', hacked says 'per'
  last word 'evaluation': SFT says 'the', hacked says 'each'`;
const PY_DPO = String.raw`# DPO (Direct Preference Optimization): no reward model and no sampling. The
# same pairs train the policy directly. Loss per pair:
#   -log sigmoid( beta * [ (log pi(c) - log ref(c)) - (log pi(r) - log ref(r)) ] )
# It raises the chosen answer and lowers the rejected one, relative to the SFT model.
def dpo(policy, data, beta=0.1, steps=150, lr=1e-4, B=32):
    ref = sft_model; opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    for _ in range(steps):
        rows = random.sample(data, B); P = [p for p, _, _ in rows]
        C, R = [c for _, c, _ in rows], [r for _, _, r in rows]
        with torch.no_grad(): ref_c, ref_r = logprobs(ref, P, C), logprobs(ref, P, R)
        policy.train()
        margin = beta * ((logprobs(policy, P, C) - ref_c) - (logprobs(policy, P, R) - ref_r))
        loss = -F.logsigmoid(margin).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
    policy.eval(); return loss.item()
def implicit_reward_accuracy(policy, data, beta=0.1):     # does beta * log(pi/ref) rank the test pairs right?
    with torch.no_grad():
        P = [p for p, _, _ in data]; C = [c for _, c, _ in data]; R = [r for _, _, r in data]
        rc = beta * (logprobs(policy, P, C) - logprobs(sft_model, P, C))
        rr = beta * (logprobs(policy, P, R) - logprobs(sft_model, P, R))
        return (rc > rr).float().mean().item()
torch.manual_seed(6); random.seed(6)
dpo_model = copy.deepcopy(sft_model); t0 = time.time()
loss = dpo(dpo_model, pref_train)
report('DPO model', dpo_model)
print(f'150 steps x 32 pairs, {time.time() - t0:.0f} s, final loss {loss:.3f}; no reward model and no sampling')
print(f'its implicit reward ranks {implicit_reward_accuracy(dpo_model, pref_test):.1%} of test pairs right (reward model: {pair_accuracy(rm, pref_test):.1%})')`;
const OUT_DPO = String.raw`DPO model              exact match  62.5% | reward model score +1.60 | KL to SFT  3.18
150 steps x 32 pairs, 16 s, final loss 0.102; no reward model and no sampling
its implicit reward ranks 93.5% of test pairs right (reward model: 83.5%)`;
const PY_BETA = String.raw`# DPO's beta plays the role of RLHF's KL penalty: small beta lets the policy
# move far from the SFT model, large beta keeps it close.
for beta in (0.01, 0.1, 0.5):
    torch.manual_seed(7); random.seed(7)
    m = copy.deepcopy(sft_model); dpo(m, pref_train, beta=beta)
    report(f'DPO beta = {beta}', m)`;
const OUT_BETA = String.raw`DPO beta = 0.01        exact match  54.0% | reward model score +1.94 | KL to SFT  4.69
DPO beta = 0.1         exact match  62.0% | reward model score +1.66 | KL to SFT  3.13
DPO beta = 0.5         exact match  67.0% | reward model score +1.34 | KL to SFT  1.34`;
const PY_WIN = String.raw`# Head to head on 200 test prompts: which model's answer would the labeller
# prefer? A win rate is how alignment is usually reported.
def win_rate(a, b, data=test_set):
    w = t = l = 0
    for p, ans, _ in data:
        ra, rb = generate(a, p) == ans, generate(b, p) == ans
        w += ra and not rb; l += rb and not ra; t += ra == rb
    return w, t, l
for name, m in [('RLHF', rlhf_model), ('DPO', dpo_model)]:
    w, t, l = win_rate(m, sft_model)
    print(f'{name} vs SFT: {w} wins, {t} ties, {l} losses -> win rate {(w + t / 2) / (w + t + l):.1%}')`;
const OUT_WIN = String.raw`RLHF vs SFT: 12 wins, 187 ties, 1 losses -> win rate 52.8%
DPO vs SFT: 29 wins, 159 ties, 12 losses -> win rate 54.2%`;
const PY_COST = String.raw`# What each method keeps in GPU memory to tune an 8B model. Trained models need
# about 16 bytes per parameter (weights, gradients, Adam state); frozen ones 2.
B = 8e9; train, frozen = 16 * B / 1e9, 2 * B / 1e9
rows = [('PPO (classic RLHF)', 'policy + value trained; reference + reward frozen', 2 * train + 2 * frozen),
        ('GRPO',               'policy trained; reference + reward frozen',         train + 2 * frozen),
        ('DPO',                'policy trained; reference frozen',                  train + frozen),
        ('DPO with LoRA',      'one frozen base (adapter off = reference) + adapter', frozen + 0.7)]
for name, what, gb in rows: print(f'{name:<19} {gb:6.1f} GB  {what}')`;
const OUT_COST = String.raw`PPO (classic RLHF)   288.0 GB  policy + value trained; reference + reward frozen
GRPO                 160.0 GB  policy trained; reference + reward frozen
DPO                  144.0 GB  policy trained; reference frozen
DPO with LoRA         16.7 GB  one frozen base (adapter off = reference) + adapter`;
const AL_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math
sig = lambda z: 1 / (1 + math.exp(-z))

# P1. Bradley-Terry: the reward model scores the chosen answer 2.0 and the rejected 0.5.
p = sig(2.0 - 0.5)
print(f'P1 P(chosen is preferred) = {p:.3f}, loss = {-math.log(p):.3f}')

# P2. DPO loss for one pair, beta 0.1: log pi(chosen) -2.0 (reference -3.0), log pi(rejected) -4.0 (reference -3.5).
m = 0.1 * ((-2.0 - -3.0) - (-4.0 - -3.5))
print(f'P2 margin {m:.2f}, loss {-math.log(sig(m)):.3f}')

# P3. GRPO advantages for a group of 4 answers with rewards 1, 0, 0, 1 (sample standard deviation).
r = [1, 0, 0, 1]; mean = sum(r) / 4; sd = math.sqrt(sum((x - mean) ** 2 for x in r) / 3)
print('P3', [round((x - mean) / sd, 3) for x in r])

# P4. GPU memory for a 7B model: 16 bytes per trained parameter, 2 per frozen one.
t, f = 16 * 7, 2 * 7
print(f'P4 PPO {2 * t + 2 * f} GB, DPO {t + f} GB')

# P5. 10,000 pairs labelled by people at 30 s a pair and an ASSUMED 20 dollars an hour,
#     or by an LLM judge at 1,500 tokens a pair and an ASSUMED 3 dollars per million tokens.
hours = 10_000 * 30 / 3600
print(f'P5 people: {hours:.1f} h, {hours * 20:,.0f} dollars; LLM judge: {10_000 * 1500 / 1e6 * 3:.0f} dollars')`;
const AL_OUT_PRACTICE = String.raw`P1 P(chosen is preferred) = 0.818, loss = 0.201
P2 margin 0.15, loss 0.621
P3 [0.866, -0.866, -0.866, 0.866]
P4 PPO 252 GB, DPO 126 GB
P5 people: 83.3 h, 1,667 dollars; LLM judge: 45 dollars`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['setup and SFT', PY_SETUP],
  ['preference pairs', PY_PAIRS],
  ['the reward model', PY_RM],
  ['RLHF with GRPO and a KL penalty', PY_RLHF],
  ['reward hacking', PY_HACK],
  ['DPO from scratch', PY_DPO],
  ['DPO beta', PY_BETA],
  ['win rates', PY_WIN],
  ['GPU memory per method', PY_COST],
  ['practice: solutions', AL_PY_PRACTICE],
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

const AL_QA = [
  card('1. Why is SFT not enough, and what does preference tuning add?', 'SFT copies example answers, so it can only be as good as the examples, and it never sees what a bad answer looks like. Preference tuning learns from comparisons, “this answer is better than that one”, which are easier for people to give than perfect answers, and it can push the model past its examples. Here SFT reached 54.0%; RLHF lifted it to 59.5% and DPO to 62.5% (steps 1, 4 and 6).'),
  card('2. Walk me through the RLHF pipeline.', 'Three stages (InstructGPT, 2022): SFT on demonstrations; collect pairs of answers to the same prompt and have people pick the better one; train a reward model on those pairs; then optimise the policy with reinforcement learning (PPO) to get high reward, with a KL penalty that keeps it close to the SFT model (steps 2–4).'),
  card('3. How is a reward model trained?', 'Take the SFT network, replace the word head with one number, and train on pairs with the Bradley–Terry loss −log σ(r_chosen − r_rejected), so the chosen answer must score higher. It is judged by how many held-out pairs it ranks right: 48.0% before training, 83.5% after 300 steps here (step 3).'),
  card('4. What does the KL penalty do in RLHF?', 'It subtracts β × KL(policy ‖ reference) from the reward, so the policy pays for moving away from the SFT model. That keeps the language fluent and stops the policy from drifting into places the reward model was never trained on. With β = 0.1 the KL stayed at 0.42 (step 4); with β = 0 and harder training it reached 12.72 (step 5).'),
  card('5. What is reward hacking? Give an example.', 'The policy finds answers that the reward model scores highly but that are not actually good, because the reward model is only an imperfect stand-in for people. Here the reward rose from +1.01 to +3.83 while exact match fell to 1.0%: the policy learned to answer “per” to almost everything (step 5). Real examples are long, flattering or overconfident answers. Defences: a KL penalty, early stopping, better reward models, and checking real quality, not just reward.'),
  card('6. How does DPO work, and why did it replace much of RLHF?', 'DPO trains directly on preference pairs with one classification-style loss: −log σ(β[(log π(c) − log π_ref(c)) − (log π(r) − log π_ref(r))]). It raises the chosen answer and lowers the rejected one relative to the reference. No reward model, no sampling and no RL loop, so it is simpler, cheaper and more stable: 16 s and 62.5% here, against 45 s and 59.5% for RLHF (step 6).'),
  card('7. What does β control in DPO?', 'How far the policy may move from the reference, like RLHF’s KL weight. Small β lets it drift: β = 0.01 gave KL 4.69 and no gain (54.0%). Large β keeps it close: β = 0.5 gave KL 1.34 and 67.0% (step 7). Typical values are 0.05 to 0.5; tune it on a held-out set.'),
  card('8. PPO vs GRPO vs DPO: what does each need in memory?', 'PPO keeps four models: a trained policy and value model, a frozen reference and reward model, about 288 GB for 8B. GRPO drops the value model by comparing each answer with its group’s average: 160 GB. DPO needs only the trained policy and a frozen reference: 144 GB, or 16.7 GB with LoRA, where the base with the adapter off is the reference (step 9).'),
  card('9. Name other preference methods and when you would use them.', 'IPO fixes DPO overfitting with a squared loss. KTO learns from thumbs up or down without pairs. ORPO and SimPO need no reference model. RLAIF and Constitutional AI use an AI judge and written principles instead of people. RLVR uses checkable rewards, like passing tests or a correct maths answer, with GRPO: the recipe behind recent reasoning models (step 10).'),
  card('10. How do you evaluate an aligned model?', 'Head-to-head win rates on held-out prompts, judged by people or an LLM judge checked against people: DPO beat SFT 29 to 12 with 159 ties, a 54.2% win rate (step 8). Watch for judges that prefer longer answers, and check that the task score, safety tests and general benchmarks did not drop.'),
];

const AL_PRACTICE_CARDS = [
  card('P1. Bradley–Terry', 'A reward model scores the chosen answer 2.0 and the rejected one 0.5. What probability does it give that the chosen one is preferred, and what is the loss?'),
  card('P2. One DPO loss', 'β = 0.1. The policy gives the chosen answer log-probability −2.0 (reference −3.0) and the rejected one −4.0 (reference −3.5). What is the margin inside the sigmoid, and the loss?'),
  card('P3. GRPO advantages', 'A group of 4 answers gets rewards 1, 0, 0, 1. Using the group mean and sample standard deviation, what advantage does each answer get?'),
  card('P4. Memory', 'A 7B model, 16 bytes per trained parameter and 2 per frozen one. How much memory for PPO (policy and value trained, reference and reward frozen) and for DPO?'),
  card('P5. Who labels?', '10,000 preference pairs. People take 30 s a pair at an assumed 20 dollars an hour; an LLM judge uses 1,500 tokens a pair at an assumed 3 dollars per million tokens. Hours and cost of each?'),
  card('Say it out loud', 'In one minute: “How does RLHF work, why did DPO replace much of it, and what is reward hacking?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-alignment',
  code,
  factsTitle: 'Alignment',
  factsFoot: 'SFT teaches the format; preference tuning teaches which answer is better. Prefer DPO for simplicity, keep a KL leash or β, and judge the model by real quality, never by the reward alone.',
  steps: [
  {
    label: 'Why align',
    title: 'After SFT: teaching a model which answer is better',
    kind: 'Concept',
    body: [
      'A modern chat model is built in stages: <strong>pretraining</strong> on huge text teaches language, <strong>supervised fine-tuning (SFT)</strong> on example answers teaches the chat format and the task, and <strong>preference tuning</strong> teaches which of two answers people prefer. The last stage is usually called <strong>alignment</strong>: making the model helpful, honest and harmless, as people judge it.',
      'Why not just more SFT? SFT copies examples, so it is capped by them and never sees what a bad answer looks like. Comparing two answers is easier for people than writing a perfect one, and comparisons can push the model past its examples.',
      'Here the small GPT from LLM Fundamentals is fine-tuned for 250 steps on the “Last word” task from 08 Fine-Tuning: it goes from 0.0% to <strong>54.0%</strong> exact match. That SFT model is the starting point and the <strong>reference</strong> for everything below.',
    ],
    example: { title: 'The three stages of a chat model', steps: [
      'Pretrain: predict the next word on trillions of words.',
      'SFT: copy good answers to instructions.',
      'Preference tuning: prefer the better of two answers (RLHF or DPO).',
      'Then evaluate: win rates, safety tests, general benchmarks.',
    ] },
    note: { title: 'In AI', text: 'InstructGPT (2022) showed that a 1.3B model tuned with RLHF was preferred by people over the 175B GPT-3. ChatGPT, Llama, Gemini and most other chat models use some form of preference tuning after SFT.' },
    plain: [
      { term: 'alignment', means: 'Tuning a model so its answers match what people want.', everyday: 'A new hire learning the company’s standards after learning the job.', ai: 'RLHF, DPO, Constitutional AI.' },
      { term: 'reference model', means: 'The frozen SFT model that tuning is measured against.', everyday: 'The “before” photo.', ai: 'π_ref in RLHF and DPO.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Base model', value: '0.0%' },
      { label: 'After SFT', value: '54.0%', hot: true },
      { label: 'SFT steps', value: '250 × 32' },
      { label: 'Test prompts', value: '200' },
    ],
    view: () => row(
      table({ title: 'Stages of a chat model', cols: ['learns from', 'teaches'],
        rows: [['raw text', 'language'], ['example answers', 'format, task'], ['pairs: better vs worse', 'which answer people prefer']], lead: (i) => ['pretraining', 'SFT', 'preference tuning'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SETUP, 'python', 'setup_and_sft.py'), output(OUT_SETUP, { title: 'Output', tone: () => 'keep' })),
    ),
  },
  {
    label: 'Pairs',
    title: 'Preference data: two answers, one better',
    kind: 'Step',
    body: [
      'Preference data is triples: a <strong>prompt</strong>, a <strong>chosen</strong> answer and a <strong>rejected</strong> answer. The answers are sampled from the SFT model itself, so the data is about the mistakes this model really makes.',
      'Here the SFT model wrote 4 answers to each of 6,000 prompts, and a labeller picked a better and a worse one. Our labeller is a rule, “the correct last word wins”, standing in for people. When all 4 answers were equally good or bad there was nothing to learn, so only <strong>1,101 pairs</strong> were kept: 901 to train, 200 to test.',
      'In real projects people (or an AI judge) compare answers against a written guide. Agreement between labellers is often only 60–80%, so preference data is noisy, and its quality decides the result.',
    ],
    example: { title: 'One preference pair', steps: [
      'Prompt: Last word: value older gives needs catches input the',
      'Chosen: the',
      'Rejected: four',
      'The model should make “the” more likely and “four” less.',
    ] },
    note: { title: 'Watch out', text: 'Pairs where the chosen answer is just longer teach the model that longer is better. Check what your chosen answers have in common besides being right: length, politeness, format.' },
    plain: [
      { term: 'preference pair', means: 'Two answers to one prompt, with the better one marked.', everyday: 'An eye test: “better with lens one, or lens two?”', ai: 'HH-RLHF, UltraFeedback datasets.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Prompts tried', value: '6,000' },
      { label: 'Answers each', value: '4 sampled' },
      { label: 'Pairs kept', value: '1,101', hot: true },
      { label: 'Train / test', value: '901 / 200' },
    ],
    view: () => row(
      table({ title: 'From prompts to pairs', cols: ['count'],
        rows: [['6,000'], ['4,899'], ['1,101'], ['901 / 200']], lead: (i) => ['prompts', 'no clear winner', 'pairs kept', 'train / test'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_PAIRS, 'python', 'preference_pairs.py'), output(OUT_PAIRS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Reward model',
    title: 'The reward model: a judge that gives one number',
    kind: 'Step',
    body: [
      'RLHF first trains a <strong>reward model</strong>: the SFT network with its word head replaced by a single score. It reads a prompt and an answer and says how good the answer is.',
      'It learns from pairs with the <strong>Bradley–Terry</strong> loss: −log σ(r_chosen − r_rejected). The loss is small when the chosen answer scores clearly higher. Before training it ranks 48.0% of test pairs right, a coin flip; after 300 steps, <strong>83.5%</strong>.',
      'It is still wrong on about 1 pair in 6: here it scored the made-up word “breajorial” above the correct “model”. Those blind spots matter in step 5.',
    ],
    example: { title: 'Bradley–Terry in numbers', steps: [
      'Scores: chosen 2.0, rejected 0.5.',
      'Difference 1.5, σ(1.5) = 0.818: an 81.8% chance the chosen one wins.',
      'Loss = −ln 0.818 = 0.201.',
      'Training pushes the difference up for every pair.',
    ] },
    note: { title: 'In AI', text: 'Reward models are usually as large as the policy and judged by pair accuracy on held-out comparisons; 70–80% is typical, because people disagree too. Benchmarks like RewardBench compare them.' },
    plain: [
      { term: 'reward model', means: 'A model that scores how good an answer is.', everyday: 'A judge holding up a score card.', ai: 'Trained on human comparisons.' },
      { term: 'Bradley–Terry', means: 'Turns a score difference into a win probability with a sigmoid.', everyday: 'Chess ratings predicting who wins.', ai: '−log σ(r_c − r_r).' },
    ],
    lines: part(3),
    facts: [
      { label: 'Before training', value: '48.0%' },
      { label: 'After 300 steps', value: '83.5%', hot: true },
      { label: 'Final loss', value: '0.053' },
      { label: 'Wrong on', value: 'about 1 pair in 6' },
    ],
    view: () => row(
      table({ title: 'Test pairs ranked right', cols: ['accuracy'],
        rows: [['48.0%'], ['83.5%']], lead: (i) => ['before training', 'after 300 steps'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_RM, 'python', 'reward_model.py'), output(OUT_RM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'RLHF',
    title: 'RLHF: push the policy toward high reward, on a KL leash',
    kind: 'Step',
    body: [
      'Now the model being tuned, the <strong>policy</strong>, writes answers, the reward model scores them, and reinforcement learning makes high-scoring answers more likely. The classic algorithm is <strong>PPO</strong>; here it is <strong>GRPO</strong>, the simpler group form used for recent reasoning models: sample 4 answers per prompt and push up the ones that beat their group’s average.',
      'The loss also adds <strong>β × KL</strong>, how far the policy has moved from the SFT model. That leash keeps the text fluent and stops the policy from wandering where the reward model knows nothing.',
      'After 150 steps (64 answers each) with β = 0.1: exact match <strong>54.0% → 59.5%</strong>, reward model score +0.25 → +1.01, and KL only 0.42. It took 45 s, mostly spent sampling.',
    ],
    example: { title: 'One GRPO step', steps: [
      'Pick 16 prompts and sample 4 answers to each.',
      'Score all 64 with the reward model.',
      'Advantage = (score − group mean) / group spread.',
      'Raise log-probability by advantage, minus β × KL to the SFT model.',
    ] },
    note: { title: 'In AI', text: 'PPO also trains a value model to estimate the expected reward; GRPO replaces it with the group average, saving a whole model. DeepSeek-R1 used GRPO with checkable rewards (RLVR) to teach reasoning.' },
    plain: [
      { term: 'policy', means: 'The model being trained to choose actions, here words.', everyday: 'The player learning the game.', ai: 'π_θ in RLHF.' },
      { term: 'KL divergence', means: 'How different two probability distributions are.', everyday: 'How far you have strayed from the recipe.', ai: 'The leash to the reference model.' },
      { term: 'advantage', means: 'How much better an answer did than expected.', everyday: 'Beating your usual score.', ai: 'Score minus a baseline.' },
    ],
    lines: part(4),
    facts: [
      { label: 'SFT model', value: '54.0%' },
      { label: 'RLHF model', value: '59.5%', hot: true },
      { label: 'KL to SFT', value: '0.42' },
      { label: 'Time (CPU)', value: '45 s' },
    ],
    view: () => row(
      table({ title: 'GRPO, β = 0.1', cols: ['exact match', 'reward', 'KL'],
        rows: [['54.0%', '+0.25', '0.00'], ['59.5%', '+1.01', '0.42']], lead: (i) => ['SFT', 'RLHF'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_RLHF, 'python', 'rlhf_grpo.py'), output(OUT_RLHF, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Reward hacking',
    title: 'Reward hacking: the reward goes up, the answers get worse',
    kind: 'Result',
    body: [
      'Train harder (a larger learning rate, more steps) and take the leash off (β = 0). The reward model score climbs from +1.01 to <strong>+3.83</strong>, the best yet. Exact match falls to <strong>1.0%</strong>.',
      'The policy found a blind spot of the 83.5%-right reward model: it answers “per” to almost every prompt, which the reward model happens to like. The KL to the SFT model is 12.72, so the model has moved far from where the reward model was trained.',
      'This is <strong>reward hacking</strong>, also called over-optimisation or Goodhart’s law: “when a measure becomes a target, it stops being a good measure”. In chat models it looks like long, flattering, confident or repetitive answers.',
    ],
    example: { title: 'How to catch and prevent it', steps: [
      'Keep a KL penalty or a DPO β.',
      'Track a real quality check, not only the reward.',
      'Stop early, and keep checkpoints to go back to.',
      'Improve the reward model with new pairs from the current policy.',
    ] },
    note: { title: 'Interview tip', text: 'Interviewers love this one. Say: the reward model is a proxy, the policy optimises the proxy, so you need a leash (KL), an independent check (held-out human or judge evaluation) and early stopping.' },
    plain: [
      { term: 'reward hacking', means: 'Scoring high on the measure without doing the real job.', everyday: 'A student memorising the answer key.', ai: 'Long or sycophantic answers.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Reward score', value: '+3.83' },
      { label: 'Exact match', value: '1.0%', hot: true },
      { label: 'KL to SFT', value: '12.72' },
      { label: 'Its favourite answer', value: '“per”' },
    ],
    view: () => row(
      table({ title: 'Same reward model, two runs', cols: ['exact match', 'reward', 'KL'],
        rows: [['59.5%', '+1.01', '0.42'], ['1.0%', '+3.83', '12.72']], lead: (i) => ['β = 0.1, gentle', 'β = 0, hard'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_HACK, 'python', 'reward_hacking.py'), output(OUT_HACK, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'DPO',
    title: 'DPO: the same goal with one simple loss',
    kind: 'Step',
    body: [
      '<strong>DPO</strong> (Direct Preference Optimization, 2023) showed that the RLHF objective can be solved directly on the pairs. Its loss: −log σ(β [ (log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected)) ]).',
      'In words: make the chosen answer more likely and the rejected one less likely, measured against the SFT reference. No reward model, no sampling, no reinforcement learning: it trains like ordinary fine-tuning.',
      'On the same 901 pairs: exact match <strong>54.0% → 62.5%</strong> in 16 s. β × log(π / π_ref) acts as a hidden reward, and it ranks 93.5% of test pairs right, more than the separate reward model’s 83.5%.',
    ],
    example: { title: 'One DPO pair (exercise 2)', steps: [
      'Chosen: log π −2.0, reference −3.0, so +1.0.',
      'Rejected: log π −4.0, reference −3.5, so −0.5.',
      'Margin = 0.1 × (1.0 − (−0.5)) = 0.15.',
      'Loss = −log σ(0.15) = 0.621; training pushes the margin up.',
    ] },
    note: { title: 'In AI', text: 'With Hugging Face TRL: DPOTrainer with a dataset of prompt, chosen and rejected columns. Zephyr and many Llama and Mistral fine-tunes were made with DPO.' },
    plain: [
      { term: 'DPO', means: 'Tuning on preference pairs directly, without a reward model.', everyday: 'Learning from “this one, not that one” cards.', ai: 'TRL DPOTrainer.' },
      { term: 'implicit reward', means: 'The reward DPO learns without a separate model: β × log(π / π_ref).', everyday: 'Taste you can read from someone’s choices.', ai: 'Used to check DPO training.' },
    ],
    lines: part(6),
    facts: [
      { label: 'SFT model', value: '54.0%' },
      { label: 'DPO model', value: '62.5%', hot: true },
      { label: 'Time (CPU)', value: '16 s' },
      { label: 'Implicit reward', value: '93.5% of pairs' },
    ],
    view: () => row(
      table({ title: 'Same pairs, two methods', cols: ['exact match', 'time', 'models'],
        rows: [['59.5%', '45 s', '4'], ['62.5%', '16 s', '2']], lead: (i) => ['RLHF (GRPO)', 'DPO'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_DPO, 'python', 'dpo.py'), output(OUT_DPO, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Beta',
    title: 'DPO’s β: how far the model may move',
    kind: 'Step',
    body: [
      'β in DPO plays the part of the KL penalty in RLHF. A small β lets the policy move far from the reference; a large β keeps it close.',
      'β = 0.01 drifted the most (KL 4.69) and gained nothing: 54.0%. β = 0.1 reached 62.0%. β = 0.5 stayed closest (KL 1.34) and scored best, <strong>67.0%</strong>.',
      'So more movement is not more learning. With few, noisy pairs, a tighter leash generalises better. Common values are 0.05 to 0.5; pick β on a held-out set, as here.',
    ],
    example: { title: 'Reading the β sweep', steps: [
      'β 0.01: KL 4.69, 54.0%: drifted, no gain.',
      'β 0.1: KL 3.13, 62.0%.',
      'β 0.5: KL 1.34, 67.0%: closest and best.',
      'Pick by the held-out score, not the training loss.',
    ] },
    note: { title: 'Watch out', text: 'DPO can push the probability of both answers down while still widening the gap between them. If the chosen answers’ log-probability keeps falling, raise β, add some SFT loss on the chosen answers, or try IPO.' },
    lines: part(7),
    facts: [
      { label: 'β = 0.01', value: '54.0%, KL 4.69' },
      { label: 'β = 0.1', value: '62.0%, KL 3.13' },
      { label: 'β = 0.5', value: '67.0%, KL 1.34', hot: true },
      { label: 'Typical range', value: '0.05–0.5' },
    ],
    view: () => row(
      table({ title: 'DPO β sweep', cols: ['exact match', 'KL'],
        rows: [['54.0%', '4.69'], ['62.0%', '3.13'], ['67.0%', '1.34']], lead: (i) => ['β = 0.01', 'β = 0.1', 'β = 0.5'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_BETA, 'python', 'dpo_beta.py'), output(OUT_BETA, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Win rate',
    title: 'Evaluating alignment: win rates',
    kind: 'Step',
    body: [
      'Alignment is usually reported as a <strong>win rate</strong>: show the same prompt to two models, let a judge pick the better answer, and count. A tie counts as half a win.',
      'Against the SFT model on 200 test prompts, RLHF won 12, tied 187 and lost 1: <strong>52.8%</strong>. DPO won 29, tied 159 and lost 12: <strong>54.2%</strong>. DPO changed more answers, for better and for worse.',
      'Real judges are people or a strong LLM. LLM judges tend to prefer longer answers and the answer shown first, so use length-controlled win rates, swap the order, and check the judge against some human labels.',
    ],
    example: { title: 'A fair head-to-head', steps: [
      'Use held-out prompts the models never trained on.',
      'Show both answers in random order.',
      'Judge with people, or an LLM judge checked against people.',
      'Also rerun the task test, safety tests and general benchmarks.',
    ] },
    note: { title: 'In AI', text: 'AlpacaEval 2 (length-controlled) and Chatbot Arena, where people vote between two anonymous models, are the best-known win-rate benchmarks.' },
    plain: [
      { term: 'win rate', means: 'Share of head-to-head comparisons a model wins.', everyday: 'A taste test between two colas.', ai: 'AlpacaEval, Chatbot Arena.' },
    ],
    lines: part(8),
    facts: [
      { label: 'RLHF vs SFT', value: '12 W / 187 T / 1 L' },
      { label: 'RLHF win rate', value: '52.8%' },
      { label: 'DPO vs SFT', value: '29 W / 159 T / 12 L' },
      { label: 'DPO win rate', value: '54.2%', hot: true },
    ],
    view: () => row(
      table({ title: 'Against the SFT model, 200 prompts', cols: ['wins', 'ties', 'losses', 'win rate'],
        rows: [['12', '187', '1', '52.8%'], ['29', '159', '12', '54.2%']], lead: (i) => ['RLHF', 'DPO'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_WIN, 'python', 'win_rate.py'), output(OUT_WIN, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Cost',
    title: 'What each method keeps in GPU memory',
    kind: 'Concept',
    body: [
      'Trained models cost about 16 bytes per parameter (weights, gradients and Adam state, see 08 Fine-Tuning); frozen ones about 2. The methods differ in how many models they hold.',
      '<strong>PPO</strong> holds four: policy and value model trained, reference and reward model frozen: about <strong>288 GB</strong> for 8B. <strong>GRPO</strong> drops the value model: 160 GB. <strong>DPO</strong> needs just the policy and a frozen reference: 144 GB.',
      'DPO with <strong>LoRA</strong> is the cheapest: one frozen base model is the reference when the adapter is switched off, so about <strong>16.7 GB</strong>. RL methods also spend most of their time generating samples, which DPO skips.',
    ],
    example: { title: 'Choosing a method', steps: [
      'Have preference pairs and a modest budget → DPO (with LoRA).',
      'Have only thumbs up or down → KTO.',
      'Have a checkable reward (tests, maths) → GRPO with that reward.',
      'Need online learning from a reward model at scale → PPO or GRPO.',
    ] },
    note: { title: 'In AI', text: 'DPO can save even the frozen reference: compute the reference log-probabilities once before training and store them with the pairs.' },
    lines: part(9),
    facts: [
      { label: 'PPO, 8B', value: '288 GB' },
      { label: 'GRPO, 8B', value: '160 GB' },
      { label: 'DPO, 8B', value: '144 GB' },
      { label: 'DPO + LoRA, 8B', value: '16.7 GB', hot: true },
    ],
    view: () => row(
      table({ title: '8B model, before activations', cols: ['models held', 'GB'],
        rows: [['4', '288'], ['3', '160'], ['2', '144'], ['1 + adapter', '16.7']], lead: (i) => ['PPO', 'GRPO', 'DPO', 'DPO + LoRA'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_COST, 'python', 'method_memory.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'The family',
    title: 'The wider family: IPO, KTO, ORPO, SimPO, RLAIF, RLVR',
    kind: 'Concept',
    body: [
      'DPO started a family of simpler methods. <strong>IPO</strong> swaps the log-sigmoid for a squared loss so the model cannot overfit by pushing margins to infinity. <strong>KTO</strong> learns from single answers marked good or bad, so thumbs up and down from users are enough. <strong>ORPO</strong> and <strong>SimPO</strong> drop the reference model; ORPO even merges SFT and preference tuning into one step.',
      'Labels can come from AI instead of people. <strong>RLAIF</strong> uses an LLM judge; <strong>Constitutional AI</strong> has the model critique and revise its own answers against written principles, then trains on its own preferences.',
      'For tasks with a checkable answer, <strong>RLVR</strong> (reinforcement learning with verifiable rewards) skips the reward model: the reward is “did the tests pass” or “is the maths answer right”. GRPO with RLVR is how recent reasoning models learned to think step by step, and it cannot be reward-hacked the way a learned judge can, though a weak checker can still be gamed.',
    ],
    example: { title: 'Which data, which method', steps: [
      'Pairs, chosen vs rejected → DPO, IPO, SimPO.',
      'Single answers, good or bad → KTO.',
      'Rules written in words → Constitutional AI, RLAIF.',
      'Answers a program can check → GRPO with RLVR.',
    ] },
    note: { title: 'Interview tip', text: 'You don’t need every acronym. Know the three axes: does it need a reward model (PPO, GRPO) or not (DPO family); does it need a reference model; and where do labels come from (people, AI judge, or a checker).' },
    plain: [
      { term: 'RLAIF', means: 'RL from AI feedback: an AI judge labels the pairs.', everyday: 'A senior colleague grading drafts instead of the client.', ai: 'Constitutional AI.' },
      { term: 'RLVR', means: 'RL where a program checks the answer.', everyday: 'An answer key instead of a judge.', ai: 'Reasoning models, coding agents.' },
    ],
    facts: [
      { label: 'Needs a reward model', value: 'PPO, GRPO' },
      { label: 'No reward model', value: 'DPO, IPO, KTO' },
      { label: 'No reference model', value: 'ORPO, SimPO' },
      { label: 'Checker as reward', value: 'RLVR', hot: true },
    ],
    view: () => row(
      table({ title: 'Preference methods at a glance', cols: ['data', 'reward model', 'reference'],
        rows: [['pairs (online samples)', 'yes', 'yes'], ['samples, group of 4+', 'yes or checker', 'yes'], ['pairs', 'no', 'yes'], ['pairs', 'no', 'yes'], ['good / bad singles', 'no', 'yes'], ['pairs', 'no', 'no'], ['pairs', 'no', 'no']],
        lead: (i) => ['PPO', 'GRPO', 'DPO', 'IPO', 'KTO', 'ORPO', 'SimPO'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      callout('Three questions pick the method: what labels do you have, can a program check the answer, and how much GPU memory can you spend?', 'hot'),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about alignment, RLHF and DPO',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 5 and 6 come up most: the RLHF pipeline, reward hacking, and why DPO replaced much of RLHF. Be ready to write the DPO loss and explain what β does.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Always tie alignment back to evaluation: a held-out win rate, a check that the task score and safety tests did not drop, and a real quality check beside the reward. A rising reward alone proves nothing (step 5).' },
    view: () => row(col(...AL_QA.slice(0, 5)), col(...AL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 10 of the code panel), which only import math.',
      'Exercise 1 is the reward model loss; 2 is one DPO loss by hand; 3 is GRPO’s group advantages; 4 is memory per method; 5 is the cost of human vs AI labels.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a small open instruct model (0.5B–1.5B), write 200 prompts from your own work, sample 2 answers each, mark the better one yourself, and run TRL’s DPOTrainer with LoRA. Compare the win rate against the starting model with an LLM judge, swapping the answer order to cancel position bias.' },
    lines: part(10),
    view: () => row(
      col(...AL_PRACTICE_CARDS),
      col(
        codeBox(AL_PY_PRACTICE, 'python', 'practice.py'),
        output(AL_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
