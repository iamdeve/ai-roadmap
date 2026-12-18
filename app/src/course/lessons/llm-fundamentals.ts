// 08 · LLM Fundamentals: what a large language model is and how it becomes
// an assistant. Next-token probabilities from counts, cross-entropy and
// perplexity, a small GPT trained on this course's own text, scaling with
// parameters and data, chat templates and loss masking for fine-tuning,
// reward models and DPO by hand, calibration and why models hallucinate,
// prefill vs decode latency, API requests and conversation cost, and
// generation settings.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). Training runs once and
// saves the weights; later runs load them and print the saved training log.
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_NEXT = String.raw`# A language model gives a probability to every possible next token.
# The simplest one: count which word follows which in the course text.
import re
from collections import Counter, defaultdict

text = open('corpus.txt').read()
words = re.findall(r"[a-z']+|[.,]", text.lower())
follow = defaultdict(Counter)
for a, b in zip(words, words[1:]):
    follow[a][b] += 1

def next_word_probs(w, k=5):
    c = follow[w]; total = sum(c.values())
    return [(nxt, n / total) for nxt, n in c.most_common(k)]

print(f'{len(words):,} words, {len(set(words)):,} different')
for w in ('the', 'gradient', 'learning'):
    print(f'after "{w}":', ', '.join(f'{n} {p:.2f}' for n, p in next_word_probs(w)))

# generate by always taking the most likely next word
w, out = 'the', ['the']
for _ in range(10):
    w = next_word_probs(w, 1)[0][0]; out.append(w)
print('greedy:', ' '.join(out))`;
const OUT_NEXT = String.raw`158,366 words, 5,621 different
after "the": same 0.06, model 0.02, first 0.02, last 0.02, loss 0.01
after "gradient": descent 0.20, . 0.09, , 0.08, is 0.07, of 0.06
after "learning": rate 0.43, rates 0.09, . 0.03, curve 0.03, from 0.03
greedy: the same way to the same way to the same way`;
const PY_PPL = String.raw`# Cross-entropy and perplexity: how surprised the model is by text it has not seen.
# Same BPE tokens the GPT in step 3 uses, so the numbers can be compared.
import math, torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.train_from_iterator([text], trainers.BpeTrainer(vocab_size=2048, special_tokens=['<|end|>', '<|system|>', '<|user|>', '<|assistant|>'],
                              show_progress=False,
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
ids = torch.tensor(tokenizer.encode(text).ids)
V = tokenizer.get_vocab_size()
n = int(0.9 * len(ids)); train_ids, val_ids = ids[:n], ids[n:]   # last 10% = held-out text
print(f'{len(ids):,} tokens, vocabulary {V}; held out {len(val_ids):,}')

def report(name, loss):
    print(f'{name:<10} loss {loss:.3f} nats/token   perplexity {math.exp(loss):7.1f}')

report('uniform', math.log(V))                      # every token equally likely

uni = torch.bincount(train_ids, minlength=V).float() + 0.1
report('unigram', -(uni / uni.sum()).log()[val_ids].mean().item())

big = torch.full((V, V), 0.1)
big.index_put_((train_ids[:-1], train_ids[1:]), torch.ones(n - 1), accumulate=True)
P = big / big.sum(1, keepdim=True)
report('bigram', -P[val_ids[:-1], val_ids[1:]].log().mean().item())`;
const OUT_PPL = String.raw`263,332 tokens, vocabulary 2048; held out 26,334
uniform    loss 7.625 nats/token   perplexity  2048.0
unigram    loss 6.417 nats/token   perplexity   612.3
bigram     loss 5.124 nats/token   perplexity   168.0`;
const PY_GPT = String.raw`# A small GPT (4 blocks, 128 wide, 128-token context) trained on the same tokens.
# Training takes a few minutes on a CPU, so the weights are saved and reused.
import os, time, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), h
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))

class GPT(nn.Module):
    def __init__(self, V, d=128, layers=4, heads=4, ctx=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight                       # input and output share one table
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))                           # logits: (batch, time, vocab)

def get_batch(data, B=32, T=128):
    i = torch.randint(len(data) - T - 1, (B,))
    return torch.stack([data[j:j + T] for j in i]), torch.stack([data[j + 1:j + T + 1] for j in i])

@torch.no_grad()
def val_loss(model, T=128, n=40):
    g = torch.Generator().manual_seed(1); model.eval(); out = []
    for _ in range(n):
        i = torch.randint(len(val_ids) - T - 1, (16,), generator=g)
        x = torch.stack([val_ids[j:j + T] for j in i]); y = torch.stack([val_ids[j + 1:j + T + 1] for j in i])
        out.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    model.train(); return sum(out) / len(out)

def train(model, steps, data, lr=3e-3, log=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for s in range(steps):
        x, y = get_batch(data)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())   # next-token loss at all 128 positions
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if log is not None and (s + 1) % (steps // 4) == 0:
            log.append(f'  step {s + 1:>4}: train {loss.item():.3f}  held-out {val_loss(model):.3f}')
    return model

def trained(name, steps, data=None, **size):
    torch.manual_seed(0); model = GPT(V, **size)
    path = f'ckpt/{name}.pt'
    if os.path.exists(path):                                     # trained before: reuse
        model.load_state_dict(torch.load(path))
    else:
        os.makedirs('ckpt', exist_ok=True); t0 = time.time(); log = []
        train(model, steps, train_ids if data is None else data, log=log)
        log.append(f'  ({name}: trained in {time.time() - t0:.0f} s)')
        torch.save(model.state_dict(), path); open(path + '.log', 'w').write('\n'.join(log))
    print(f'{name} training log:'); print(open(path + '.log').read())
    return model.eval()

gpt = trained('base', 1500)
print(f'parameters {sum(p.numel() for p in gpt.parameters()):,}')
report('GPT', val_loss(gpt))

@torch.no_grad()
def generate(model, prompt, n=30, temperature=0.8, top_k=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([tokenizer.encode(prompt).ids])
    for _ in range(n):
        logits = model(idx[:, -128:])[0, -1] / temperature
        logits[logits < logits.topk(top_k).values[-1]] = -float('inf')
        idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1, generator=g)[None]], 1)
    return tokenizer.decode(idx[0].tolist())

print('sample:', generate(gpt, 'The learning rate'))`;
const OUT_GPT = String.raw`base training log:
  step  375: train 5.557  held-out 5.704
  step  750: train 4.515  held-out 5.045
  step 1125: train 4.318  held-out 4.891
  step 1500: train 4.276  held-out 4.859
  (base: trained in 253 s)
parameters 1,071,872
GPT        loss 4.859 nats/token   perplexity   128.9
sample: The learning rate to every next to the same way.
Bevert: the last one line between toward: for a pipping, never edit`;
const PY_SCALE = String.raw`# Scaling: more parameters and more data both lower the held-out loss.
small = trained('small', 1500, d=64, layers=2, heads=2)
quarter = trained('base-quarter-data', 1500, data=train_ids[:len(train_ids) // 4])
count = lambda m: sum(p.numel() for p in m.parameters())
for name, m, tokens in [('small, all data', small, len(train_ids)),
                        ('base, quarter of the data', quarter, len(train_ids) // 4),
                        ('base, all data', gpt, len(train_ids))]:
    print(f'{name:<26} {count(m):>9,} params  {tokens:>7,} tokens  held-out loss {val_loss(m):.3f}')

# Chinchilla rule of thumb: about 20 training tokens per parameter for the best use of compute
for name, params, tokens in [('this GPT', count(gpt), len(train_ids)),
                             ('Chinchilla 70B', 70e9, 1.4e12), ('Llama 3 8B', 8e9, 15e12)]:
    print(f'{name:<15} {tokens / params:8.1f} tokens per parameter')`;
const OUT_SCALE = String.raw`small training log:
  step  375: train 6.020  held-out 6.158
  step  750: train 5.461  held-out 5.674
  step 1125: train 5.115  held-out 5.386
  step 1500: train 5.061  held-out 5.338
  (small: trained in 76 s)
base-quarter-data training log:
  step  375: train 4.880  held-out 5.976
  step  750: train 3.215  held-out 6.461
  step 1125: train 1.695  held-out 8.375
  step 1500: train 1.471  held-out 8.934
  (base-quarter-data: trained in 282 s)
small, all data              239,360 params  236,998 tokens  held-out loss 5.338
base, quarter of the data  1,071,872 params   59,249 tokens  held-out loss 8.934
base, all data             1,071,872 params  236,998 tokens  held-out loss 4.859
this GPT             0.2 tokens per parameter
Chinchilla 70B      20.0 tokens per parameter
Llama 3 8B        1875.0 tokens per parameter`;
const PY_CHAT = String.raw`# From base model to assistant: a chat template turns messages into one token
# stream, and supervised fine-tuning (SFT) only trains on the assistant's part.
chat = [
    {'role': 'system', 'content': 'You are a helpful tutor.'},
    {'role': 'user', 'content': 'What does a learning rate do?'},
    {'role': 'assistant', 'content': 'It sets how big each weight update is. Too big diverges, too small crawls.'},
]

def render(messages):
    out, mask = [], []
    for m in messages:
        head = tokenizer.encode(f'<|{m["role"]}|>\n').ids
        body = tokenizer.encode(m['content']).ids + tokenizer.encode('<|end|>').ids
        train_on = m['role'] == 'assistant'
        out += head + body
        mask += [0] * len(head) + [int(train_on)] * len(body)
    return out, mask

toks, mask = render(chat)
print(tokenizer.decode(toks, skip_special_tokens=False))
print(f'{len(toks)} tokens; loss is computed on {sum(mask)} of them (the answer and its end token)')
labels = [t if m else -100 for t, m in zip(toks, mask)]      # -100 = ignored by cross_entropy
print('labels start:', labels[:6], '...', labels[-4:])`;
const OUT_CHAT = String.raw`<|system|>
You are a helpful tutor.<|end|><|user|>
What does a learning rate do?<|end|><|assistant|>
It sets how big each weight update is. Too big diverges, too small crawls.<|end|>
53 tokens; loss is computed on 26 of them (the answer and its end token)
labels start: [-100, -100, -100, -100, -100, -100] ... [79, 86, 17, 0]`;
const PY_PREF = String.raw`# Preference tuning by hand. People pick the better of two answers; a reward
# model learns scores so that P(chosen beats rejected) = sigmoid(r_chosen - r_rejected).
import math
sig = lambda x: 1 / (1 + math.exp(-x))

for r_c, r_r in [(2.0, 0.0), (0.5, 0.0), (0.0, 1.0)]:
    p = sig(r_c - r_r)
    print(f'reward chosen {r_c:+.1f}, rejected {r_r:+.1f}: P(chosen wins) {p:.3f}, loss {-math.log(p):.3f}')

# DPO skips the reward model: it compares how much more the new model likes
# each answer than the frozen reference model does (log-probabilities of the whole answer).
def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1):
    margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
    return -math.log(sig(margin)), margin

print()
for name, pol_c, pol_r in [('start (policy = reference)', -42.0, -40.0),
                           ('chosen made likelier', -38.0, -40.0),
                           ('rejected made less likely', -38.0, -48.0)]:
    loss, m = dpo_loss(pol_c, pol_r, ref_c=-42.0, ref_r=-40.0)
    print(f'{name:<27} margin {m:+.2f}  DPO loss {loss:.3f}')`;
const OUT_PREF = String.raw`reward chosen +2.0, rejected +0.0: P(chosen wins) 0.881, loss 0.127
reward chosen +0.5, rejected +0.0: P(chosen wins) 0.622, loss 0.474
reward chosen +0.0, rejected +1.0: P(chosen wins) 0.269, loss 1.313

start (policy = reference)  margin +0.00  DPO loss 0.693
chosen made likelier        margin +0.40  DPO loss 0.513
rejected made less likely   margin +1.20  DPO loss 0.263`;
const PY_CALIB = String.raw`# Hallucination starts here: the model always produces a confident-looking next
# token, even when it is guessing. Check confidence against being right.
@torch.no_grad()
def calibration(model, T=128, n=40):
    g = torch.Generator().manual_seed(2); conf, right = [], []
    for _ in range(n):
        i = torch.randint(len(val_ids) - T - 1, (16,), generator=g)
        x = torch.stack([val_ids[j:j + T] for j in i]); y = torch.stack([val_ids[j + 1:j + T + 1] for j in i])
        p = model(x).softmax(-1).max(-1)
        conf.append(p.values.flatten()); right.append((p.indices == y).flatten().float())
    return torch.cat(conf), torch.cat(right)

conf, right = calibration(gpt)
print(f'top-1 accuracy on held-out text {right.mean():.1%}, average confidence {conf.mean():.1%}')
ece = 0.0
for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
    sel = (conf >= lo) & (conf < lo + 0.2)
    if sel.sum() == 0: continue
    ece += sel.float().mean() * (conf[sel].mean() - right[sel].mean()).abs()
    print(f'confidence {lo:.1f}-{lo + 0.2:.1f}: {int(sel.sum()):>6} tokens, right {right[sel].mean():.1%}')
print(f'expected calibration error {ece:.3f}')
wrong_sure = ((conf > 0.8) & (right == 0)).sum().item()
print(f'tokens predicted with over 80% confidence and wrong: {wrong_sure}')`;
const OUT_CALIB = String.raw`top-1 accuracy on held-out text 16.8%, average confidence 20.6%
confidence 0.0-0.2:  54836 tokens, right 9.0%
confidence 0.2-0.4:  16788 tokens, right 21.2%
confidence 0.4-0.6:   5581 tokens, right 38.1%
confidence 0.6-0.8:   2991 tokens, right 58.1%
confidence 0.8-1.0:   1724 tokens, right 80.5%
expected calibration error 0.038
tokens predicted with over 80% confidence and wrong: 336`;
const PY_LAT = String.raw`# Latency has two parts. Prefill reads the whole prompt in one parallel pass;
# decode makes one pass per new token. Time to first token vs tokens per second.
prompt = val_ids[:120][None]

@torch.no_grad()
def timed_generation(model, prompt, new=64):
    t0 = time.perf_counter()
    logits = model(prompt)                                   # prefill: 120 tokens at once
    ttft = time.perf_counter() - t0
    idx = torch.cat([prompt, logits[:, -1].argmax(-1, keepdim=True)], 1)
    t1 = time.perf_counter()
    for _ in range(new - 1):                                 # decode: one token per pass
        idx = torch.cat([idx, model(idx[:, -128:])[:, -1].argmax(-1, keepdim=True)], 1)
    per_tok = (time.perf_counter() - t1) / (new - 1)
    return ttft, per_tok

for _ in range(3): timed_generation(gpt, prompt, 4)          # warm up
ttft, per_tok = timed_generation(gpt, prompt)
print(f'prefill 120 tokens: {ttft * 1000:.1f} ms  ({120 / ttft:,.0f} tokens/s)')
print(f'decode: {per_tok * 1000:.1f} ms per token  ({1 / per_tok:,.0f} tokens/s)')
print(f'64-token answer: {(ttft + 63 * per_tok) * 1000:.0f} ms, of which decode {63 * per_tok / (ttft + 63 * per_tok):.0%}')`;
const OUT_LAT = String.raw`prefill 120 tokens: 2.9 ms  (41,655 tokens/s)
decode: 3.0 ms per token  (332 tokens/s)
64-token answer: 193 ms, of which decode 99%`;
const PY_API = String.raw`# Calling an LLM API: the request is a list of messages plus settings.
# The API keeps no memory, so every turn sends the whole conversation again.
import json

request = {
    'model': 'your-model-name',
    'max_tokens': 300,              # cap on the answer length (output tokens)
    'temperature': 0.2,             # low for facts and code, higher for ideas
    'stop': ['\nUser:'],            # stop early if this text appears
    'messages': [
        {'role': 'system', 'content': 'You are a helpful tutor. Answer in two sentences.'},
        {'role': 'user', 'content': 'What does a learning rate do?'},
    ],
}
settings = {k: v for k, v in request.items() if k != 'messages'}
print(json.dumps(settings))
print(len(request['messages']), 'messages, roles:', [m['role'] for m in request['messages']])

count = lambda s: len(tokenizer.encode(s).ids)
system = request['messages'][0]['content']
question = 'Can you explain the next idea in this lesson with a short example?'
answer = 'Sure. ' + 'Here is a short worked example with one number changed at a time. ' * 6

history, total_in, total_out = count(system), 0, 0
for turn in range(1, 11):
    sent = history + count(question)            # everything so far + the new question
    total_in += sent; total_out += count(answer)
    history = sent + count(answer)
    if turn in (1, 2, 5, 10):
        print(f'turn {turn:>2}: sends {sent:>5} input tokens; total so far in {total_in:>6}, out {total_out:>5}')`;
const OUT_API = String.raw`{"model": "your-model-name", "max_tokens": 300, "temperature": 0.2, "stop": ["\nUser:"]}
2 messages, roles: ['system', 'user']
turn  1: sends    35 input tokens; total so far in     35, out    94
turn  2: sends   145 input tokens; total so far in    180, out   188
turn  5: sends   475 input tokens; total so far in   1275, out   470
turn 10: sends  1025 input tokens; total so far in   5300, out   940`;
const PY_GEN = String.raw`# Generation settings that matter in practice: greedy decoding repeats itself,
# sampling varies, and stop sequences and max_tokens end the answer.
def distinct2(s):
    w = s.split(); pairs = list(zip(w, w[1:]))
    return len(set(pairs)) / max(1, len(pairs))

@torch.no_grad()
def greedy(model, prompt, n=60):
    idx = torch.tensor([tokenizer.encode(prompt).ids])
    for _ in range(n):
        idx = torch.cat([idx, model(idx[:, -128:])[:, -1].argmax(-1, keepdim=True)], 1)
    return tokenizer.decode(idx[0].tolist())

g_text = greedy(gpt, 'A model')
s_text = generate(gpt, 'A model', n=60, temperature=0.8)
print('greedy :', g_text[:110].replace('\n', ' '), '...')
print('sampled:', s_text[:110].replace('\n', ' '), '...')
print(f'distinct word pairs: greedy {distinct2(g_text):.2f}, sampled {distinct2(s_text):.2f}')

def stop_at(text, stops, max_chars):
    cut = min([text.find(s) for s in stops if s in text] + [max_chars])
    return text[:cut], ('stop sequence' if cut < max_chars else 'max length')
answer, reason = stop_at(s_text, stops=['. '], max_chars=200)
print(f'with stop [". "]: {answer!r} (ended by {reason})')`;
const OUT_GEN = String.raw`greedy : A model is a model. A model that is a model. A model that is a model that is a model that is a model. A model  ...
sampled: A model to every next to every step, and a model. The step is how wrong line that toward it is a pipping. Each ...
distinct word pairs: greedy 0.16, sampled 0.94
with stop [". "]: 'A model to every next to every step, and a model.\nThe step is how wrong line that toward it is a pipping' (ended by stop sequence)`;
const LLM_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only the math module).
import math

# P1. perplexity from loss, and loss from perplexity
print('P1 perplexity of loss 2.0:', round(math.exp(2.0), 2), '  loss of perplexity 50:', round(math.log(50), 3))

# P2. loss of one prediction
print('P2 loss when the right token gets p = 0.25:', round(-math.log(0.25), 3))

# P3. tokens per parameter and the Chinchilla-optimal data for 3B parameters
print('P3 7B on 2T tokens:', round(2e12 / 7e9), 'tokens per parameter;  3B x 20 =', round(3e9 * 20 / 1e9), 'billion tokens')

# P4. Bradley-Terry: reward margin 1.5
p = 1 / (1 + math.exp(-1.5))
print('P4 P(chosen wins) =', round(p, 3), ' loss =', round(-math.log(p), 3))

# P5. a 6-turn chat, 40-token system prompt, 30-token questions, 100-token answers
history, total = 40, 0
for _ in range(6):
    sent = history + 30; total += sent; history = sent + 100
print('P5 input tokens sent in total:', total, ' in the last turn:', sent)`;
const LLM_OUT_PRACTICE = String.raw`P1 perplexity of loss 2.0: 7.39   loss of perplexity 50: 3.912
P2 loss when the right token gets p = 0.25: 1.386
P3 7B on 2T tokens: 286 tokens per parameter;  3B x 20 = 60 billion tokens
P4 P(chosen wins) = 0.818  loss = 0.201
P5 input tokens sent in total: 2370  in the last turn: 720`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['next-word counts', PY_NEXT],
  ['cross-entropy and perplexity', PY_PPL],
  ['a small GPT', PY_GPT],
  ['scaling with parameters and data', PY_SCALE],
  ['chat template and loss mask', PY_CHAT],
  ['reward model and DPO', PY_PREF],
  ['calibration', PY_CALIB],
  ['prefill vs decode', PY_LAT],
  ['an API request and conversation cost', PY_API],
  ['generation settings', PY_GEN],
  ['practice: solutions', LLM_PY_PRACTICE],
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

const LLM_QA = [
  card('1. What is a large language model, in one sentence?', 'A neural network (a decoder-only Transformer) trained to predict the next token of text, made large in parameters and training data; everything else (answering, coding, chatting) comes from doing that one task very well and from later tuning (steps 1 and 3).'),
  card('2. What is perplexity?', 'exp(average cross-entropy per token). It is the number of equally likely choices the model is effectively picking from. Uniform over 2,048 tokens: 2,048; bigram counts: 168; the small GPT: 129 on held-out text (steps 2 and 3). Only compare perplexities measured with the same tokenizer on the same text.'),
  card('3. What are the training stages of a chat model?', 'Pre-training on a huge amount of text (next-token prediction), then supervised fine-tuning on example conversations (loss only on the assistant’s tokens), then preference tuning (RLHF with a reward model, or DPO) so answers match what people prefer. A chat template turns messages into one token stream (steps 5 and 6).'),
  card('4. Explain RLHF and DPO.', 'RLHF: collect pairs of answers where people chose the better one, train a reward model so P(chosen wins) = sigmoid(r_chosen − r_rejected), then optimise the LLM against that reward with PPO while staying close to the reference model. DPO gets the same effect with one loss on the pairs directly, using log-probability ratios against the frozen reference; no reward model and no RL loop (step 6).'),
  card('5. What do scaling laws say?', 'Held-out loss falls smoothly as parameters, data and compute grow. Chinchilla found about 20 training tokens per parameter is compute-optimal; modern small models are trained far past that (Llama 3 8B: about 1,875) because they are cheaper to run. Too little data overfits: the same GPT on a quarter of the data went from 4.859 to 8.934 held-out loss (step 4).'),
  card('6. Why do LLMs hallucinate?', 'Training rewards a plausible next token, not a true one, and the model must always output some token. Its confidence can be well calibrated on average (ECE 0.038 here) and still be confidently wrong: 336 held-out tokens at over 80% confidence were wrong (step 7). Fixes: retrieval (RAG), asking for sources, letting it say “I don’t know”, checking outputs, lower temperature for facts.'),
  card('7. What drives LLM latency?', 'Prefill processes the prompt in parallel (fast per token); decode makes one forward pass per output token (slow per token). Time = time to first token + output tokens × time per token. Here a 64-token answer spent 99% of its time decoding (step 8). So long answers cost more time than long prompts; streaming hides the wait.'),
  card('8. Why does a chat get more expensive with every turn?', 'The API is stateless: each request resends the whole conversation. Input tokens per turn grow linearly and the total grows roughly with the square of the number of turns: 35 tokens on turn 1, 1,025 on turn 10, 5,300 in total (step 9). Trim or summarise history, and use prompt caching where the provider offers it.'),
  card('9. What do temperature, max_tokens and stop do?', 'Temperature scales the logits before sampling: low for facts and code, higher for variety. Greedy decoding (temperature 0) can loop: distinct word pairs 0.16 vs 0.94 when sampling (step 10). max_tokens caps the answer length (and cost); stop sequences end it when a marker appears.'),
  card('10. Base model vs chat model: when would you use each?', 'A base model continues text; it is good for completion, few-shot patterns and as a starting point for your own fine-tuning. A chat (instruct) model has been tuned to follow instructions in a chat template; use it for assistants and most API work, and always use its own template (step 5).'),
];

const LLM_PRACTICE_CARDS = [
  card('P1. Perplexity', 'A model’s held-out loss is 2.0 nats per token. Perplexity? And what loss gives perplexity 50?'),
  card('P2. One token’s loss', 'The right next token gets probability 0.25. Cross-entropy loss for that position?'),
  card('P3. Tokens per parameter', 'A 7B model trained on 2 trillion tokens: tokens per parameter? Chinchilla-optimal tokens for a 3B model?'),
  card('P4. Reward model', 'Reward margin chosen − rejected = 1.5. P(chosen wins) and the loss?'),
  card('P5. Chat cost', 'System prompt 40 tokens, each question 30, each answer 100. Total input tokens over 6 turns, and in the last turn?'),
  card('Check yourself', 'P1: 7.39 and 3.912. P2: 1.386. P3: 286; 60 billion. P4: 0.818 and 0.201. P5: 2,370 in total, 720 in the last turn.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-llm-fundamentals',
  code,
  factsTitle: 'LLM fundamentals',
  factsFoot: 'An LLM predicts the next token; scale and data make it good, tuning makes it an assistant, and every answer costs prefill plus one pass per output token.',
  steps: [
  {
    label: 'Next token',
    title: 'A language model predicts the next token',
    kind: 'Concept',
    body: [
      'A <strong>language model</strong> gives a probability to every possible next token, given the text so far. The simplest one counts which word follows which. In the course text, after “learning” comes “rate” 43% of the time; after “gradient”, “descent” 20%.',
      'Generating text is just repeating that: pick a next token, add it, ask again. Always taking the most likely word gives “the same way to the same way to …”: a count model only sees one word back, so it loops.',
      'A <strong>large</strong> language model does the same job with a Transformer that looks at thousands of earlier tokens, has billions of parameters, and was trained on trillions of tokens. Answering questions, writing code and chatting all come out of getting this one prediction very right.',
    ],
    example: { title: 'Generating, one token at a time', steps: [
      'Text so far: “The learning”.',
      'Model: rate 0.43, rates 0.09, … (a probability for every token).',
      'Pick one (greedy or sampled).',
      'Append it and ask again.',
    ] },
    note: { title: 'In AI', text: 'When an API says a model produced 500 tokens, it ran 500 of these predictions in a row. That is why output tokens cost more than input tokens and why long answers are slow (step 8).' },
    plain: [
      { term: 'language model', means: 'A model of which token comes next.', everyday: 'Your phone keyboard’s next-word suggestions.', ai: 'GPT, Llama, Gemini, Mistral.' },
      { term: 'token', means: 'A piece of text the model reads and writes (a word or part of one).', everyday: 'Syllables, roughly.', ai: 'BPE pieces (Tokenization lesson).' },
    ],
    lines: part(1),
    facts: [
      { label: 'Words in the course', value: '158,366' },
      { label: 'P(rate | learning)', value: '0.43' },
      { label: 'P(descent | gradient)', value: '0.20' },
      { label: 'Greedy counts', value: 'loop', hot: true },
    ],
    view: () => row(
      table({ title: 'after “learning”', cols: ['probability'],
        rows: [['0.43'], ['0.09'], ['0.03'], ['0.03'], ['0.03']], lead: (i) => ['rate', 'rates', '.', 'curve', 'from'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_NEXT, 'python', 'next_word.py'), output(OUT_NEXT, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Perplexity',
    title: 'The loss: cross-entropy, and perplexity',
    kind: 'Concept',
    body: [
      'The model is trained and judged by <strong>cross-entropy</strong>: −log of the probability it gave the token that really came next, averaged over tokens. If the right token got 0.25, that position costs −ln 0.25 = 1.386. Lower is better; 0 would mean always 100% sure and right.',
      '<strong>Perplexity</strong> = e<sup>loss</sup>: the number of equally likely options the model is effectively choosing between. Guessing uniformly over 2,048 tokens: loss 7.625, perplexity <strong>2,048</strong>. Counting single-token frequencies: 612. Counting pairs (bigram): <strong>168</strong>, measured on the last 10% of the course, which the counts never saw.',
      'Compare perplexities only on the same text with the same tokenizer. A tokenizer with bigger pieces has fewer, harder predictions, so its per-token numbers are not comparable.',
    ],
    example: { title: 'From probability to perplexity', steps: [
      'Right token gets p = 0.25 → loss 1.386.',
      'Average the loss over all held-out tokens.',
      'Perplexity = e^loss.',
      'Loss 2.0 → perplexity 7.39 (practice 1).',
    ] },
    note: { title: 'Watch out', text: 'Low perplexity means good at predicting text like the test text, not good at following instructions or telling the truth. Chat models are judged with task benchmarks and human preference as well.' },
    plain: [
      { term: 'cross-entropy', means: 'Average −log probability of the right answer.', everyday: 'How surprised you were, on average.', ai: 'The pre-training loss.' },
      { term: 'perplexity', means: 'e to the loss: effective number of choices.', everyday: 'How many options it is torn between.', ai: 'A standard language-model metric.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Uniform', value: '2,048' },
      { label: 'Unigram', value: '612.3' },
      { label: 'Bigram', value: '168.0', hot: true },
      { label: 'Held-out tokens', value: '26,334' },
    ],
    view: () => row(
      table({ title: 'held-out perplexity', cols: ['loss', 'perplexity'],
        rows: [['7.625', '2,048'], ['6.417', '612.3'], ['5.124', '168.0']], lead: (i) => ['uniform', 'unigram counts', 'bigram counts'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_PPL, 'python', 'perplexity.py'), output(OUT_PPL, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Small GPT',
    title: 'A small GPT trained on the course text',
    kind: 'Step',
    body: [
      'The same job done by a Transformer: 4 blocks, 128 wide, a 128-token context, weights shared between the input and output tables, about <strong>1.07 million</strong> parameters. It is trained with AdamW on random 128-token windows, and the loss is computed at every position at once (the causal mask makes each position predict its own next token).',
      'After 1,500 steps (about 4 minutes on a CPU) its held-out loss is <strong>4.859</strong>, perplexity <strong>129</strong>, better than the bigram’s 168 because it uses up to 128 tokens of context. Its sample, “The learning rate to every next to the same way.”, has the right look and no sense.',
      'The gap to a real LLM is size: about 1 million parameters and 237,000 training tokens here, against billions of parameters and trillions of tokens. The next step shows what those two numbers do.',
    ],
    example: { title: 'One training step', steps: [
      'Take 32 windows of 128 tokens.',
      'Targets: the same windows shifted by one.',
      'Cross-entropy at all 4,096 positions.',
      'Backward, clip gradients, AdamW step.',
    ] },
    note: { title: 'In AI', text: 'This is the same recipe as pre-training GPT-3 or Llama, at a tiny scale. The 06 Transformers lesson builds the attention block by hand; this lesson treats it as a part.' },
    plain: [
      { term: 'pre-training', means: 'Training on raw text to predict the next token.', everyday: 'Reading a whole library before any job.', ai: 'The first and most expensive stage.' },
      { term: 'held-out loss', means: 'Loss on text the model never trained on.', everyday: 'The exam, not the homework.', ai: 'Validation loss.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Parameters', value: '1,071,872' },
      { label: 'Training time', value: 'about 4 min' },
      { label: 'Held-out perplexity', value: '128.9', hot: true },
      { label: 'Bigram perplexity', value: '168.0' },
    ],
    view: () => row(
      table({ title: 'training log', cols: ['train', 'held-out'],
        rows: [['5.557', '5.704'], ['4.515', '5.045'], ['4.318', '4.891'], ['4.276', '4.859']], lead: (i) => `step ${[375, 750, 1125, 1500][i]}` }),
      col(codeBox(PY_GPT, 'python', 'small_gpt.py'), output(OUT_GPT, { title: 'Output', tone: (i) => (i === 7 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Scaling',
    title: 'Scaling: parameters and data',
    kind: 'Step',
    body: [
      'Shrinking the model to 239,360 parameters raises held-out loss from 4.859 to <strong>5.338</strong>: more parameters, better predictions. Keeping the model and training on a <strong>quarter of the data</strong> is far worse: training loss falls to 1.47 while held-out loss climbs to <strong>8.934</strong>. The model memorised 59,000 tokens instead of learning language.',
      'Scaling laws say held-out loss falls smoothly and predictably as parameters, data and compute grow together. <strong>Chinchilla</strong> (2022) found about 20 training tokens per parameter is the best use of a fixed compute budget. This GPT has 0.2: it is starved of data.',
      'Today small models are trained far past 20 tokens per parameter (Llama 3 8B: about 15 trillion tokens, roughly 1,875 per parameter), because a smaller model that saw more data is cheaper to run for every user afterwards.',
    ],
    example: { title: 'Reading the three runs', steps: [
      'Small model, all data: 5.338.',
      'Base model, quarter data: 8.934 (overfit).',
      'Base model, all data: 4.859.',
      'More data helped more than more size here.',
    ] },
    note: { title: 'In AI', text: 'Training compute is about 6 × parameters × tokens FLOPs (06 GPU Computing). Scaling laws let labs predict a big model’s loss from small runs before spending that compute.' },
    plain: [
      { term: 'scaling laws', means: 'Loss falls predictably with parameters, data and compute.', everyday: 'More study and a bigger brain both help.', ai: 'Kaplan 2020, Chinchilla 2022.' },
      { term: 'tokens per parameter', means: 'Training tokens divided by model size.', everyday: 'Pages read per brain cell.', ai: 'About 20 is compute-optimal.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Small model', value: '5.338' },
      { label: 'Quarter of the data', value: '8.934', hot: true },
      { label: 'Base, all data', value: '4.859' },
      { label: 'Chinchilla ratio', value: '20 tokens/param' },
    ],
    view: () => row(
      table({ title: 'held-out loss', cols: ['params', 'tokens', 'loss'],
        rows: [['239,360', '236,998', '5.338'], ['1,071,872', '59,249', '8.934'], ['1,071,872', '236,998', '4.859']], lead: (i) => ['small', 'base, ¼ data', 'base'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SCALE, 'python', 'scaling.py'), output(OUT_SCALE, { title: 'Output', tone: (i) => (i === 13 || i === 9 || i === 10 ? 'drop' : i === 14 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Chat template',
    title: 'From base model to assistant: chat templates and loss masks',
    kind: 'Concept',
    body: [
      'A pre-trained (<strong>base</strong>) model continues text; it does not know it should answer. Chat models get two more stages. First, <strong>supervised fine-tuning</strong> (SFT) on example conversations. Then <strong>preference tuning</strong> (next step).',
      'A <strong>chat template</strong> turns a list of messages into one token stream with special tokens marking each role: <code>&lt;|system|&gt;</code>, <code>&lt;|user|&gt;</code>, <code>&lt;|assistant|&gt;</code>, <code>&lt;|end|&gt;</code>. Here the conversation is 53 tokens, and the loss is computed on only <strong>26</strong> of them, the answer and its end token. The rest get label −100, which cross-entropy ignores.',
      'Masking matters: train on the user’s turns too and the model learns to write questions as well as answers. And every model family has its own template; sending the wrong one makes a good model answer badly.',
    ],
    example: { title: 'The three stages', steps: [
      'Pre-training: trillions of tokens of raw text.',
      'SFT: tens of thousands of good conversations.',
      'Preference tuning: pairs of answers, one preferred.',
      'Result: a chat (instruct) model.',
    ] },
    note: { title: 'In AI', text: 'In Hugging Face, tokenizer.apply_chat_template(messages) produces the exact template a model was trained with. When an API takes a messages list, the provider applies the template for you.' },
    plain: [
      { term: 'SFT', means: 'Supervised fine-tuning on example conversations.', everyday: 'Learning a job from worked examples.', ai: 'Instruction tuning.' },
      { term: 'chat template', means: 'The exact text format for roles and turns.', everyday: 'A form with labelled boxes.', ai: 'ChatML, Llama 3 headers.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Conversation', value: '53 tokens' },
      { label: 'Trained on', value: '26 tokens', hot: true },
      { label: 'Ignored label', value: '−100' },
      { label: 'Roles', value: 'system, user, assistant' },
    ],
    view: () => row(
      table({ title: 'which tokens are trained', cols: ['in the loss?'],
        rows: [['no'], ['no'], ['no'], ['yes'], ['yes']], lead: (i) => ['system header + text', 'user header', 'user question', 'assistant answer', 'its <|end|>'][i], rowTone: (i) => (i >= 3 ? 'keep' : '') }),
      col(codeBox(PY_CHAT, 'python', 'chat_template.py'), output(OUT_CHAT, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'RLHF and DPO',
    title: 'Preference tuning: reward models and DPO, by hand',
    kind: 'Concept',
    body: [
      'People compare two answers and pick the better one. A <strong>reward model</strong> learns a score r for each answer so that P(chosen wins) = sigmoid(r<sub>chosen</sub> − r<sub>rejected</sub>) (the Bradley-Terry model). A margin of 2.0 gives 0.881 and loss 0.127; if the rejected answer scores higher, loss jumps to 1.313. <strong>RLHF</strong> then trains the LLM with reinforcement learning (PPO) to earn high reward while staying close to the SFT model.',
      '<strong>DPO</strong> (direct preference optimisation) skips the reward model and the RL loop. It compares how much more the model being trained likes each answer than the frozen reference does, as log-probability ratios. At the start they are equal: loss ln 2 = <strong>0.693</strong>. Making the chosen answer likelier drops it to 0.513; also making the rejected one less likely drops it to <strong>0.263</strong>.',
      'β (0.1 here) controls how far the model may move from the reference. Too far and it learns odd habits that please the scorer (“reward hacking”), such as very long answers.',
    ],
    example: { title: 'DPO margin', steps: [
      'Chosen: policy −38 vs reference −42 → +4.',
      'Rejected: policy −48 vs reference −40 → −8.',
      'Margin = 0.1 × (4 − (−8)) = 1.2.',
      'Loss = −log sigmoid(1.2) = 0.263.',
    ] },
    note: { title: 'In AI', text: 'InstructGPT (2022) made RLHF the standard recipe; DPO (2023) is now common for open models because it is a plain supervised loss. Many recent models also use RL on checkable tasks (maths, code) to train reasoning.' },
    plain: [
      { term: 'reward model', means: 'A model that scores how good an answer is.', everyday: 'A judge trained on many past judgements.', ai: 'Used in RLHF.' },
      { term: 'DPO', means: 'Direct preference optimisation: train on preferred pairs without a reward model.', everyday: 'Learn from “this one, not that one”.', ai: 'TRL’s DPOTrainer.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Margin 2.0', value: 'P 0.881' },
      { label: 'DPO start', value: '0.693' },
      { label: 'DPO after', value: '0.263', hot: true },
      { label: 'β', value: '0.1' },
    ],
    view: () => row(
      table({ title: 'DPO loss (β = 0.1)', cols: ['margin', 'loss'],
        rows: [['+0.00', '0.693'], ['+0.40', '0.513'], ['+1.20', '0.263']], lead: (i) => ['start', 'chosen likelier', 'rejected less likely too'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_PREF, 'python', 'reward_and_dpo.py'), output(OUT_PREF, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Hallucination',
    title: 'Confidence is not truth: calibration and hallucination',
    kind: 'Step',
    body: [
      'The model must output some token every time, so it never says “I don’t know” unless it was trained to. On held-out text the small GPT is right 16.8% of the time. Its confidence tracks that well on average: tokens predicted at 80% to 100% confidence were right 80.5% of the time, an expected calibration error of only <strong>0.038</strong>.',
      'Even so, <strong>336</strong> tokens were predicted with over 80% confidence and were wrong. That is the root of <strong>hallucination</strong>: a fluent, confident continuation that is false. Training rewards plausible text, not true text, and preference tuning can make answers sound more sure than they should.',
      'What helps in applications: give the model the facts (RAG, section 10), ask it to quote its sources, allow and reward “I don’t know”, use low temperature for facts, and check outputs automatically where you can (tests, schemas, a second model as a judge).',
    ],
    example: { title: 'Measuring hallucination in an app', steps: [
      'Build a test set of questions with known answers.',
      'Run the model; check answers against them.',
      'Count confident wrong answers separately.',
      'Track the rate when you change prompts or models.',
    ] },
    note: { title: 'In AI', text: 'The GPT-4 technical report showed the pre-trained model was well calibrated and that preference tuning made it less so. Confidence from the model’s own words (“I am sure”) is weaker evidence than its token probabilities.' },
    plain: [
      { term: 'hallucination', means: 'Fluent output that is false or unsupported.', everyday: 'Confidently giving wrong directions.', ai: 'The main risk in LLM apps.' },
      { term: 'calibration', means: 'Confidence matching how often the model is right.', everyday: 'A forecaster whose 70% days rain 70% of the time.', ai: 'Expected calibration error.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Top-1 accuracy', value: '16.8%' },
      { label: 'Right at 80–100% confidence', value: '80.5%' },
      { label: 'Calibration error', value: '0.038' },
      { label: 'Confident and wrong', value: '336 tokens', hot: true },
    ],
    view: () => row(
      table({ title: 'confidence vs right', cols: ['tokens', 'right'],
        rows: [['54,836', '9.0%'], ['16,788', '21.2%'], ['5,581', '38.1%'], ['2,991', '58.1%'], ['1,724', '80.5%']], lead: (i) => ['0.0–0.2', '0.2–0.4', '0.4–0.6', '0.6–0.8', '0.8–1.0'][i] }),
      col(codeBox(PY_CALIB, 'python', 'calibration.py'), output(OUT_CALIB, { title: 'Output', tone: (i) => (i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Latency',
    title: 'Prefill and decode: where the time goes',
    kind: 'Step',
    body: [
      'An answer has two phases. <strong>Prefill</strong> runs the whole prompt through the model in one parallel pass: 120 tokens in about 3 ms here, tens of thousands of tokens per second. <strong>Decode</strong> then makes one pass per new token: about 3 ms each, a few hundred tokens per second.',
      'For a 64-token answer, decoding took <strong>99%</strong> of the time. That is why the two numbers providers quote are <strong>time to first token</strong> (TTFT, mostly prefill and queueing) and <strong>tokens per second</strong> (decode speed), and why output tokens are priced higher than input tokens.',
      'This loop re-reads the whole context for every token to keep the code short. Real servers keep a KV cache (06 GPU Computing) so each decode pass only processes the new token, and they batch many users’ decode steps together.',
    ],
    example: { title: 'Estimating response time', steps: [
      'TTFT: 0.4 s (example).',
      '500-token answer at 50 tokens/s: 10 s.',
      'Total: about 10.4 s.',
      'Stream tokens so the user reads while it writes.',
    ] },
    note: { title: 'In AI', text: 'For a MERN app, stream the response (server-sent events or WebSockets) and show tokens as they arrive. Cap max_tokens: it limits both the worst-case wait and the cost.' },
    plain: [
      { term: 'prefill', means: 'Processing the prompt in one parallel pass.', everyday: 'Reading the question.', ai: 'Sets time to first token.' },
      { term: 'decode', means: 'Generating output one token per pass.', everyday: 'Writing the answer word by word.', ai: 'Sets tokens per second.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Prefill', value: 'about 3 ms / 120 tokens' },
      { label: 'Decode', value: 'about 3 ms / token' },
      { label: 'Decode share', value: '99%', hot: true },
      { label: 'Quoted as', value: 'TTFT, tokens/s' },
    ],
    view: () => row(
      table({ title: '64-token answer', cols: ['passes', 'share of time'],
        rows: [['1', '1%'], ['63', '99%']], lead: (i) => ['prefill (120 tokens)', 'decode'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_LAT, 'python', 'prefill_decode.py'), output(OUT_LAT, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'API',
    title: 'Calling an LLM API: messages, settings and the cost of history',
    kind: 'Step',
    body: [
      'An API call sends a list of <strong>messages</strong> (system, user, assistant) and settings: model, max_tokens, temperature, stop sequences. The provider applies the chat template, runs prefill and decode, and returns the text plus token counts that you are billed for.',
      'The API is <strong>stateless</strong>: it remembers nothing between calls, so your server resends the whole conversation each turn. In a 10-turn chat the input grows from 35 tokens on turn 1 to <strong>1,025</strong> on turn 10, and the total input across the chat is <strong>5,300</strong> tokens, more than five times the output. Cost grows roughly with the square of the number of turns.',
      'Ways to control it: keep the system prompt short, drop or summarise old turns (Context Windows lesson), and use prompt caching where the provider offers it, which bills a repeated prefix at a lower rate.',
    ],
    example: { title: 'A chat backend, per request', steps: [
      'Load this conversation’s messages from the database.',
      'Trim to the token budget.',
      'Call the API with messages + settings; stream the reply.',
      'Save the reply and its token counts.',
    ] },
    note: { title: 'Watch out', text: 'Never put your API key in browser code; call the LLM from your server. And log token counts per request from the first day; they are your cost and latency numbers.' },
    plain: [
      { term: 'stateless API', means: 'Each request stands alone; nothing is remembered.', everyday: 'Re-explaining the whole story each call.', ai: 'Chat completion / messages APIs.' },
      { term: 'system prompt', means: 'Instructions that apply to the whole conversation.', everyday: 'The brief before the meeting.', ai: 'The system role.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Turn 1 input', value: '35 tokens' },
      { label: 'Turn 10 input', value: '1,025 tokens' },
      { label: 'Total input, 10 turns', value: '5,300', hot: true },
      { label: 'Total output', value: '940' },
    ],
    view: () => row(
      table({ title: 'input tokens sent', cols: ['this turn', 'total so far'],
        rows: [['35', '35'], ['145', '180'], ['475', '1,275'], ['1,025', '5,300']], lead: (i) => `turn ${[1, 2, 5, 10][i]}`, rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_API, 'python', 'api_request.py'), output(OUT_API, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Settings',
    title: 'Generation settings: greedy loops, sampling, stop and max_tokens',
    kind: 'Step',
    body: [
      '<strong>Greedy</strong> decoding (always the top token, temperature 0) is repeatable but can loop: “A model is a model. A model that is a model …”, with only <strong>16%</strong> distinct word pairs. Sampling at temperature 0.8 with top-k 40 gives <strong>94%</strong> distinct pairs. Big models loop far less, but the effect is real for long outputs.',
      'Use low temperature (0 to 0.3) for extraction, classification and code, where you want the same answer each time; higher (0.7 to 1.0) for brainstorming. Frequency or repetition penalties lower the chance of tokens already used.',
      'An answer ends when the model emits its end token, hits a <strong>stop sequence</strong> you gave, or reaches <strong>max_tokens</strong>. Check the finish reason in the API response: an answer cut off by max_tokens is incomplete, and half a JSON object will not parse.',
    ],
    example: { title: 'Settings by task', steps: [
      'Classify or extract: temperature 0, short max_tokens.',
      'Code: temperature 0 to 0.2.',
      'Chat: temperature about 0.7.',
      'Ideas: temperature 1.0, ask for several.',
    ] },
    note: { title: 'In AI', text: 'Temperature 0 is not always perfectly repeatable on hosted APIs (batching and floating point vary), so do not build tests that need identical text; test the meaning or the structure instead.' },
    plain: [
      { term: 'greedy decoding', means: 'Always picking the most likely token.', everyday: 'Always the safest word.', ai: 'temperature = 0.' },
      { term: 'finish reason', means: 'Why generation stopped.', everyday: 'Finished, or ran out of paper.', ai: 'stop, length, end_turn.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Distinct pairs, greedy', value: '0.16' },
      { label: 'Distinct pairs, sampled', value: '0.94', hot: true },
      { label: 'Sampling', value: 'T 0.8, top-k 40' },
      { label: 'Ends on', value: 'end token, stop, max' },
    ],
    view: () => row(
      col(
        table({ title: 'same prompt, two decoders', cols: ['distinct word pairs'],
          rows: [['0.16'], ['0.94']], lead: (i) => ['greedy', 'sampled'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
        callout('Predict the next token, scale data and parameters, tune into an assistant, and measure cost and latency per token.', 'hot'),
      ),
      col(codeBox(PY_GEN, 'python', 'generation_settings.py'), output(OUT_GEN, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about LLM fundamentals',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 6 and 8 come up most: the training stages, RLHF vs DPO, hallucination, and why chats get expensive. Be ready to turn a loss into a perplexity and to estimate a chat’s token cost on a whiteboard (practice 1 and 5).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When you talk about an LLM feature, mention cost and latency in tokens (input, output, time to first token). It shows you have shipped one, not only read about it.' },
    view: () => row(col(...LLM_QA.slice(0, 5)), col(...LLM_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only the math module.',
      'Exercises 1 and 2 are the loss questions; 3 is scaling; 5 is the cost sum you will do for every chat feature you build.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Train the small GPT for 3,000 steps instead of 1,500 and plot held-out loss every 250 steps. At what step does it start to overfit, and does adding dropout 0.1 to the blocks move that point?' },
    lines: part(11),
    view: () => row(
      col(...LLM_PRACTICE_CARDS),
      col(
        codeBox(LLM_PY_PRACTICE, 'python', 'practice.py'),
        output(LLM_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
