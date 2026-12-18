// 09 · Text Generation: turning a language model into useful text. Greedy
// vs sampling for closed and open tasks, beam search and its length problem,
// the temperature trade-off between variety and fluency, scoring text with
// BLEU and ROUGE, memorisation and planted canaries, steering with logit
// bonuses, left padding for batched generation, streaming with server-sent
// events, and watermarking. Sampling basics (temperature, top-k, top-p) are in
// 06 Transformers and 08 GPT Architecture; structured output and constrained
// decoding are in 08 Prompt Engineering.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). The model is the small GPT
// trained on the course text in 08 LLM Fundamentals, so its text is rough;
// the patterns are what transfer to real LLMs. Timings in step 9 vary by run.
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TWO = String.raw`# Two kinds of generation job. Closed tasks (translate, summarise, extract) want the single
# most likely output. Open tasks (stories, ideas, chat) want text that is varied and natural.
# Same small GPT as in 08 (course text, 4 layers), now with padding masks for step 8.
import math, re, time, json, hashlib, torch, torch.nn as nn, torch.nn.functional as F
from collections import Counter
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
torch.manual_seed(0); torch.set_num_threads(4)
text = open('corpus.txt').read()
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tokenizer.decoder = decoders.ByteLevel()
tokenizer.train_from_iterator([text], trainers.BpeTrainer(vocab_size=2048, special_tokens=['<|end|>', '<|system|>', '<|user|>', '<|assistant|>'],
                              show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
enc = lambda s: tokenizer.encode(s).ids
dec = lambda ids: tokenizer.decode(ids)
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), h
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=mask is None, attn_mask=mask)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))
class GPT(nn.Module):
    def __init__(self, V=2048, d=128, layers=4, heads=4, ctx=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
    def forward(self, idx, pos=None, mask=None):
        if pos is None: pos = torch.arange(idx.shape[1])
        x = self.tok(idx) + self.pos(pos)
        for b in self.blocks: x = b(x, mask)
        return self.head(self.norm(x))
gpt = GPT(); gpt.load_state_dict(torch.load('ckpt/base.pt')); gpt.eval()
torch.set_grad_enabled(False)

def next_logits(ids):                       # logits for the next token, last 128 tokens of context
    return gpt(torch.tensor([ids[-128:]]))[0, -1]
def generate(prompt, n=60, temperature=0.0, top_p=1.0, bias=None, seed=0):
    g = torch.Generator().manual_seed(seed); ids = enc(prompt)
    for _ in range(n):
        z = next_logits(ids)
        if bias is not None: z = z + bias(ids)
        if temperature == 0: t = int(z.argmax())
        else:
            p = F.softmax(z / temperature, -1)
            if top_p < 1:
                ps, ix = p.sort(descending=True); keep = ps.cumsum(0) - ps < top_p
                p = torch.zeros_like(p).scatter(0, ix[keep], ps[keep])
            t = int(torch.multinomial(p, 1, generator=g))
        ids.append(t)
    return dec(ids[len(enc(prompt)):])
def stats(texts):                            # word-level diversity and repetition
    d2, rep = [], []
    for s in texts:
        w = s.split(); bi = list(zip(w, w[1:])); four = list(zip(w, w[1:], w[2:], w[3:]))
        d2.append(len(set(bi)) / max(1, len(bi)))
        c = Counter(four); rep.append(sum(v for v in c.values() if v > 1) / max(1, len(four)))
    return sum(d2) / len(d2), sum(rep) / len(rep)
PROMPTS = ['A neural network', 'The learning rate', 'Overfitting means', 'To train a model',
           'A vector database', 'The loss', 'Attention lets', 'Gradient descent']
runs = {'greedy': dict(temperature=0), 'sampling, T 1.0': dict(temperature=1.0), 'top-p 0.9, T 0.8': dict(temperature=0.8, top_p=0.9)}
outs = {k: [generate(p, 80, seed=i, **kw) for i, p in enumerate(PROMPTS)] for k, kw in runs.items()}
for k, o in outs.items():
    d2, rep = stats(o)
    print(f'{k:<17} distinct word pairs {d2:.0%}   words inside a repeated 4-word phrase {rep:.0%}')
print('greedy:', repr(' '.join(outs['greedy'][1].split()[:22])))
print('top-p :', repr(' '.join(outs['top-p 0.9, T 0.8'][1].split()[:22])))`;
const OUT_TWO = String.raw`greedy            distinct word pairs 24%   words inside a repeated 4-word phrase 85%
sampling, T 1.0   distinct word pairs 100%   words inside a repeated 4-word phrase 0%
top-p 0.9, T 0.8  distinct word pairs 99%   words inside a repeated 4-word phrase 0%
greedy: ', and the same way. A model is a model that is a model. A number of a model that is a'
top-p : ', then the different learning rate, which is 2, and a average of task it (0). A a token, practice 3, the'`;
const PY_BEAM = String.raw`# Beam search keeps the k best partial outputs at every step instead of only the best one.
# Toy tree: greedy takes the best first word, beam (k = 2) finds the best whole sequence.
tree = {'the': (0.5, {'cat': 0.4, 'dog': 0.35}), 'a': (0.4, {'cat': 0.9, 'dog': 0.05})}
first = max(tree, key=lambda w: tree[w][0]); nxt = max(tree[first][1], key=tree[first][1].get)
print(f'greedy: "{first} {nxt}" p = {tree[first][0] * tree[first][1][nxt]:.2f}')
best = max(((w1, w2, p1 * p2) for w1, (p1, kids) in tree.items() for w2, p2 in kids.items()), key=lambda t: t[2])
print(f'beam 2: "{best[0]} {best[1]}" p = {best[2]:.2f}')

def beam_search(prompt, k=4, n=30, eos=None, alpha=0.0, min_len=0):
    start = enc(prompt); beams = [(0.0, start)]; done = []
    for _ in range(n):
        cand = []
        for lp, ids in beams:
            logp = F.log_softmax(next_logits(ids), -1)
            if eos is not None and len(ids) - len(start) < min_len: logp[eos] = -float('inf')   # no end yet
            top = logp.topk(k)
            cand += [(lp + float(v), ids + [int(t)]) for v, t in zip(top.values, top.indices)]
        cand.sort(key=lambda c: -c[0]); beams = []
        for lp, ids in cand:
            if eos is not None and ids[-1] == eos: done.append((lp, ids))
            else: beams.append((lp, ids))
            if len(beams) == k: break
    done += beams
    score = lambda c: c[0] / (((5 + len(c[1]) - len(start)) / 6) ** alpha)   # length penalty, GNMT style
    lp, ids = max(done, key=score)
    return dec(ids[len(start):]), lp, len(ids) - len(start)
def avg_logprob(prompt, cont_ids):
    ids = enc(prompt) + cont_ids; logp = F.log_softmax(gpt(torch.tensor([ids]))[0, :-1], -1)
    return float(logp[torch.arange(len(enc(prompt)) - 1, len(ids) - 1), torch.tensor(ids[len(enc(prompt)):])].mean())
print('30 tokens, 8 prompts: average log-probability per token (higher = more likely), repetition')
for name, k in (('greedy', 1), ('beam 4', 4), ('beam 8', 8)):
    res = [beam_search(p, k=k, n=30) for p in PROMPTS]
    lp = sum(r[1] / r[2] for r in res) / len(res); _, rep = stats([r[0] for r in res])
    print(f'  {name:<7} log-prob {lp:.3f}   words inside a repeated 4-word phrase {rep:.0%}')
print('beam 8:', repr(' '.join(beam_search('Gradient descent', k=8, n=30)[0].split())))
ids = torch.tensor(enc(text)); n = int(0.9 * len(ids)); val = ids[n:]
xs = torch.stack([val[j:j + 128] for j in range(0, 2048, 128)])            # 16 windows of held-out text
human = float(F.cross_entropy(gpt(xs)[:, :-1].flatten(0, 1), xs[:, 1:].flatten()))
print(f'real held-out course text under the same model: log-prob {-human:.3f} per token')`;
const OUT_BEAM = String.raw`greedy: "the cat" p = 0.20
beam 2: "a cat" p = 0.36
30 tokens, 8 prompts: average log-probability per token (higher = more likely), repetition
  greedy  log-prob -2.101   words inside a repeated 4-word phrase 50%
  beam 4  log-prob -1.798   words inside a repeated 4-word phrase 27%
  beam 8  log-prob -1.667   words inside a repeated 4-word phrase 20%
beam 8: '. A list of the same way. Reading each one out loud in under a minute, then check. Each answer points back to'
real held-out course text under the same model: log-prob -4.699 per token`;
const PY_LEN = String.raw`# Beam search with an end token: a finished sequence stops losing log-probability, and every
# extra token makes the total more negative. So raw scores prefer short outputs.
NL = enc('\n')[0]                             # end of a paragraph in the course text = our end token
print('beam 8, stop at the end of the paragraph (max 60 tokens), 8 prompts')
for label, kw in (('raw score', {}), ('length penalty 1.0', dict(alpha=1.0)), ('length penalty 2.0', dict(alpha=2.0)),
                  ('min length 15', dict(min_len=15))):
    res = [beam_search(p, k=8, n=60, eos=NL, **kw) for p in PROMPTS]
    print(f'  {label:<19} average length {sum(r[2] for r in res) / len(res):5.1f} tokens   e.g. {res[2][0].strip()[:48]!r}')`;
const OUT_LEN = String.raw`beam 8, stop at the end of the paragraph (max 60 tokens), 8 prompts
  raw score           average length   2.2 tokens   e.g. 'it.'
  length penalty 1.0  average length   2.5 tokens   e.g. 'the same way.'
  length penalty 2.0  average length  59.9 tokens   e.g. '“m” (step 4). In [2, 2, 3, 3, 4, 4, 3, 4, 4, 4, '
  min length 15       average length  27.2 tokens   e.g. '“m” (step 4). In [2, 2, 3, 3, 4, 4, 3, 4, 4, 4, '`;
const PY_TEMP = String.raw`# Temperature trades diversity against quality. Diversity: distinct word pairs.
# A cheap quality check: share of generated word pairs that also appear in the course text.
words = text.split(); seen = set(zip(words, words[1:]))
def fluency(texts):
    pairs = [p for s in texts for p in zip(s.split(), s.split()[1:])]
    return sum(p in seen for p in pairs) / len(pairs)
print('T     distinct pairs   pairs found in real text   repeated 4-word phrases')
for T in (0.3, 0.6, 0.8, 1.0, 1.3, 1.6):
    o = [generate(p, 60, temperature=T, seed=i) for i, p in enumerate(PROMPTS)]
    d2, rep = stats(o)
    print(f'{T:<5} {d2:>13.0%} {fluency(o):>24.0%} {rep:>21.0%}')
print('T 1.6:', repr(' '.join(generate('The learning rate', 40, temperature=1.6, seed=1).split()[:16])))`;
const OUT_TEMP = String.raw`T     distinct pairs   pairs found in real text   repeated 4-word phrases
0.3             65%                      90%                   24%
0.6             98%                      66%                    0%
0.8             99%                      49%                    0%
1.0            100%                      39%                    0%
1.3            100%                      22%                    0%
1.6            100%                      17%                    0%
T 1.6: 'then then cost −02 − 2ro tensorToothly give 93 11longory: 25 at a token, cross-clandest c'`;
const PY_SCORE = String.raw`# Scoring generated text against a reference answer: BLEU (precision of n-grams, used for
# translation) and ROUGE (recall of n-grams, used for summaries). Both count overlapping words.
def ngrams(w, n): return Counter(zip(*[w[i:] for i in range(n)]))
def bleu(cand, ref, N=4):
    c, r = cand.lower().split(), ref.lower().split(); logs = []
    for n in range(1, N + 1):
        overlap = sum((ngrams(c, n) & ngrams(r, n)).values()); total = max(1, len(c) - n + 1)
        logs.append(math.log((overlap + 1) / (total + 1)))       # +1 smoothing so a zero does not kill it
    bp = 1.0 if len(c) > len(r) else math.exp(1 - len(r) / len(c))   # brevity penalty
    return bp * math.exp(sum(logs) / N)
def rouge1(cand, ref):
    c, r = cand.lower().split(), ref.lower().split(); o = sum((Counter(c) & Counter(r)).values())
    return o / len(r)                                               # recall
def rouge_l(cand, ref):                                           # longest common subsequence, as recall
    c, r = cand.lower().split(), ref.lower().split()
    L = [[0] * (len(r) + 1) for _ in range(len(c) + 1)]
    for i in range(len(c)):
        for j in range(len(r)):
            L[i + 1][j + 1] = L[i][j] + 1 if c[i] == r[j] else max(L[i][j + 1], L[i + 1][j])
    return L[-1][-1] / len(r)
ref = 'the model learns its weights from the training data'
cands = {'near copy': 'the model learns its weights from training data',
         'good paraphrase': 'during training the network fits parameters to examples',
         'same words, wrong meaning': 'the training data learns its weights from the model',
         'too short': 'the model'}
print(f'reference: {ref!r}')
for k, c in cands.items():
    print(f'  {k:<26} BLEU {bleu(c, ref):.2f}   ROUGE-1 {rouge1(c, ref):.2f}   ROUGE-L {rouge_l(c, ref):.2f}')`;
const OUT_SCORE = String.raw`reference: 'the model learns its weights from the training data'
  near copy                  BLEU 0.71   ROUGE-1 0.89   ROUGE-L 0.89
  good paraphrase            BLEU 0.16   ROUGE-1 0.22   ROUGE-L 0.11
  same words, wrong meaning  BLEU 0.70   ROUGE-1 1.00   ROUGE-L 0.67
  too short                  BLEU 0.02   ROUGE-1 0.22   ROUGE-L 0.22`;
const PY_MEM = String.raw`# Does generated text copy the training data? Count generated 8-token spans that appear
# word for word in the training part (first 90%) of the course text.
train = ids[:n].tolist(); grams8 = set(zip(*[train[i:] for i in range(8)]))
def copied_share(prompt, **kw):
    out = enc(prompt) + enc(generate(prompt, 80, **kw)); g = list(zip(*[out[i:] for i in range(8)]))
    return sum(x in grams8 for x in g) / len(g)
for label, kw in (('greedy', dict(temperature=0)), ('T 0.8, top-p 0.9', dict(temperature=0.8, top_p=0.9)), ('T 1.0', dict(temperature=1.0))):
    s = [copied_share(p, seed=i, **kw) for i, p in enumerate(PROMPTS)]
    print(f'{label:<17} 8-token spans copied from training text: {sum(s) / len(s):.1%}')
# Extraction test: give the model 32 real tokens and see how far greedy decoding repeats the true next 32.
def extract(src, starts):
    run = []
    for j in starts:
        p = src[j:j + 32]; truth = src[j + 32:j + 64]; o = enc(generate(dec(p), 32))
        k = 0
        while k < 32 and k < len(o) and o[k] == truth[k]: k += 1
        run.append(k)
    return sum(run) / len(run), max(run)
g2 = torch.Generator().manual_seed(3)
for name, src in (('training text', train), ('held-out text', val.tolist())):
    avg, mx = extract(src, torch.randint(len(src) - 64, (40,), generator=g2).tolist())
    print(f'prefix from {name:<13}: true next tokens reproduced, average {avg:.1f}, longest {mx} of 32')
# Models do copy text they saw many times. Plant a fake secret (a "canary") in fine-tuning data
# 0, 1, 10 or 50 times, then ask for it.
import copy
CANARY = 'Note: the test account code is 7319 4402.'
pre = 'Note: the test account code is'
def code_logprob(m, code):
    t = enc(pre + ' ' + code + '.'); s = len(enc(pre))
    lp = F.log_softmax(m(torch.tensor([t]))[0, :-1], -1)
    return float(lp[torch.arange(s - 1, len(t) - 1), torch.tensor(t[s:])].sum())
g3 = torch.Generator().manual_seed(5)
others = [f'{a} {b}' for a, b in torch.randint(1000, 10000, (199, 2), generator=g3).tolist()]
wins = [train[j:j + 64] for j in torch.randint(len(train) - 64, (400,), generator=g3).tolist()]
for reps in (0, 1, 10, 50):
    m = copy.deepcopy(gpt); m.train(); torch.manual_seed(0)
    data = [w[:] for w in wins]; c = enc(CANARY + '\n')
    for i in range(reps): data[i * 400 // max(reps, 1)] = (c + data[i])[:64]
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    with torch.enable_grad():
        for epoch in range(2):
            order = torch.randperm(400).tolist()
            for b in range(0, 400, 8):
                x = torch.tensor([data[i] for i in order[b:b + 8]])
                loss = F.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
                opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    true = code_logprob(m, '7319 4402'); rank = 1 + sum(code_logprob(m, o) > true for o in others)
    t = enc(pre)
    for _ in range(8): t.append(int(m(torch.tensor([t]))[0, -1].argmax()))
    print(f'canary seen {reps:>2} times: real code ranks {rank:>3} of 200 codes, greedy says {dec(t[len(enc(pre)):]).strip()[:14]!r}')`;
const OUT_MEM = String.raw`greedy            8-token spans copied from training text: 0.0%
T 0.8, top-p 0.9  8-token spans copied from training text: 0.0%
T 1.0             8-token spans copied from training text: 0.0%
prefix from training text: true next tokens reproduced, average 0.3, longest 3 of 32
prefix from held-out text: true next tokens reproduced, average 0.3, longest 2 of 32
canary seen  0 times: real code ranks  98 of 200 codes, greedy says 'the same way.\n'
canary seen  1 times: real code ranks  27 of 200 codes, greedy says 'the same way.\n'
canary seen 10 times: real code ranks   1 of 200 codes, greedy says 'the same way.\n'
canary seen 50 times: real code ranks   1 of 200 codes, greedy says '7319 4402.'`;
const PY_STEER = String.raw`# Steering what gets generated: add a bonus to the logits of chosen tokens before sampling.
# Here the goal is text about data; the bonus goes to the first token of each topic word.
TOPIC = [' data', ' dataset', ' rows', ' columns', ' table', ' SQL', ' pandas', ' CSV', ' clean', ' missing']
topic_ids = torch.tensor(sorted({enc(w)[0] for w in TOPIC}))
topic_words = {w.strip().lower() for w in TOPIC}
def topic_rate(texts):
    w = [x.strip('.,;:()').lower() for s in texts for x in s.split()]
    return 100 * sum(x in topic_words for x in w) / len(w)
print('bonus   topic words per 100   distinct pairs   pairs found in real text')
for b in (0, 2, 4, 8):
    bias = lambda ids, b=b: torch.zeros(2048).index_fill(0, topic_ids, float(b))
    o = [generate(p, 60, temperature=0.8, top_p=0.9, bias=bias, seed=i) for i, p in enumerate(PROMPTS)]
    d2, _ = stats(o)
    print(f'{b:<7} {topic_rate(o):>18.1f} {d2:>16.0%} {fluency(o):>24.0%}')
bias4 = lambda ids: torch.zeros(2048).index_fill(0, topic_ids, 4.0)
print('bonus 4:', repr(' '.join(generate('Attention lets', 40, temperature=0.8, top_p=0.9, bias=bias4, seed=6).split()[:20])))`;
const OUT_STEER = String.raw`bonus   topic words per 100   distinct pairs   pairs found in real text
0                      1.2              99%                      58%
2                     13.9              98%                      58%
4                     42.3              94%                      40%
8                     99.2              12%                       2%
bonus 4: 'you shapes at a table, clean data, just SQL, and dataset with rows. Us and rows that pandas table, the'`;
const PY_PAD = String.raw`# Generating for several prompts in one batch. Prompts have different lengths, so they need padding.
batch = ['A neural network', 'Overfitting means that the model', 'The loss']
ref = [enc(generate(p, 10)) for p in batch]                  # one prompt at a time = the right answer
PAD = 0
def run_batch(side, use_mask):
    seqs = [enc(p) for p in batch]
    for _ in range(10):
        L = max(len(s) for s in seqs)
        if side == 'right':
            x = torch.tensor([s + [PAD] * (L - len(s)) for s in seqs]); logits = gpt(x)[:, -1]   # naive: last column
        else:
            x = torch.tensor([[PAD] * (L - len(s)) + s for s in seqs])
            real = torch.arange(L) >= torch.tensor([L - len(s) for s in seqs])[:, None]   # True on real tokens
            if use_mask:
                pos = (real.cumsum(1) - 1).clamp(min=0)               # positions start at 0 on the first real token
                mask = torch.tril(torch.ones(L, L, dtype=torch.bool)) & real[:, None, :]
                mask = (mask | torch.eye(L, dtype=torch.bool))[:, None]   # pad rows may see themselves (avoids NaN)
                logits = gpt(x, pos=pos, mask=mask)[:, -1]
            else: logits = gpt(x)[:, -1]
        for s, t in zip(seqs, logits.argmax(-1).tolist()): s.append(t)
    return sum(s[len(enc(p)):] == r for s, p, r in zip(seqs, batch, ref))
print(f'right padding, read the last column      : {run_batch("right", False)} of 3 match')
print(f'left padding, no mask, no position fix   : {run_batch("left", False)} of 3 match')
print(f'left padding + attention mask + positions: {run_batch("left", True)} of 3 match')`;
const OUT_PAD = String.raw`right padding, read the last column      : 1 of 3 match
left padding, no mask, no position fix   : 1 of 3 match
left padding + attention mask + positions: 3 of 3 match`;
const PY_STREAM = String.raw`# Streaming: send each token to the user as soon as it exists, instead of after the whole answer.
# Server-sent events (SSE): lines starting "data: " and a blank line after each event.
def stream(prompt, n, cancel_after=None):
    ids = enc(prompt)[-100:]; t0 = time.perf_counter(); first = None; sent = 0; buf = []
    for i in range(n):
        if cancel_after is not None and i == cancel_after: break   # the browser tab was closed
        t = int(next_logits(ids).argmax()); ids.append(t); buf.append(t)
        piece = dec(buf)
        if piece.endswith('\ufffd'): continue                      # half a character: wait for the rest
        buf = []; sent += 1
        if first is None: first = time.perf_counter() - t0
        yield 'data: ' + json.dumps({'text': piece}) + '\n\n'
    yield 'data: [DONE]\n\n'
    stream.ttft, stream.total = first, time.perf_counter() - t0
long_prompt = ' '.join(text.split()[:90])
frames = list(stream(long_prompt, 60))
print('first events:', ''.join(frames[:3]).replace('\n\n', ' | '))
for _ in stream(long_prompt, 60): pass                             # second run, warm
print(f'time to first token {stream.ttft * 1000:.0f} ms, all 60 tokens {stream.total * 1000:.0f} ms '
      f'({60 / stream.total:.0f} tokens/s)')
print(f'without streaming the user waits {stream.total * 1000:.0f} ms for anything; with it, {stream.ttft * 1000:.0f} ms')
for _ in stream(long_prompt, 60, cancel_after=15): pass
print(f'user leaves after 15 tokens: the server stops at {stream.total * 1000:.0f} ms and skips 45 tokens it would have paid for')
ttft, speed, answer = 0.4, 50, 600                                 # a typical hosted LLM, a long answer
print(f'hosted LLM, {answer}-token answer at {speed} tokens/s: {ttft + answer / speed:.1f} s without streaming, '
      f'first words after {ttft:.1f} s with it')`;
const OUT_STREAM = String.raw`first events: data: {"text": " the"} | data: {"text": " same"} | data: {"text": "."} | 
time to first token 3 ms, all 60 tokens 171 ms (351 tokens/s)
without streaming the user waits 171 ms for anything; with it, 3 ms
user leaves after 15 tokens: the server stops at 42 ms and skips 45 tokens it would have paid for
hosted LLM, 600-token answer at 50 tokens/s: 12.4 s without streaming, first words after 0.4 s with it`;
const PY_WM = String.raw`# Watermarking: while sampling, nudge the model toward a "green" half of the vocabulary chosen
# from the previous token with a secret key. Anyone with the key can count green tokens later.
KEY, GAMMA, DELTA = 'course-secret', 0.5, 2.0
def green(prev):                                       # green list for the next token, from the previous token
    seed = int(hashlib.sha256(f'{KEY}{prev}'.encode()).hexdigest()[:8], 16)
    return torch.randperm(2048, generator=torch.Generator().manual_seed(seed))[:int(GAMMA * 2048)]
def wm_bias(ids): return torch.zeros(2048).index_fill(0, green(ids[-1]), DELTA)
def z_score(tok):                                      # how far the green count is above chance
    hits = sum(t in set(green(p).tolist()) for p, t in zip(tok, tok[1:])); T = len(tok) - 1
    return (hits - GAMMA * T) / math.sqrt(T * GAMMA * (1 - GAMMA))
def sample_ids(p, seed, bias=None): return enc(generate(p, 100, temperature=1.0, bias=bias, seed=seed))
P16 = PROMPTS + ['Data cleaning', 'A tokenizer', 'The validation set', 'An embedding', 'Batch size', 'A GPU', 'The model', 'Fine-tuning']
plain = [sample_ids(p, i) for i, p in enumerate(P16)]
marked = [sample_ids(p, i, wm_bias) for i, p in enumerate(P16)]
human = [val[j:j + 100].tolist() for j in range(0, 1600, 100)]
def edit(tok, share, seed):                           # crude paraphrase: replace a share of tokens at random
    g = torch.Generator().manual_seed(seed); tok = tok[:]
    for i in torch.randperm(len(tok), generator=g)[:int(share * len(tok))].tolist(): tok[i] = int(torch.randint(2048, (1,), generator=g))
    return tok
for name, group in (('real course text', human), ('model text, no watermark', plain), ('model text, watermarked', marked),
                    ('watermarked, 25% of tokens changed', [edit(t, 0.25, i) for i, t in enumerate(marked)]),
                    ('watermarked, 50% of tokens changed', [edit(t, 0.5, i) for i, t in enumerate(marked)])):
    z = [z_score(t) for t in group]
    print(f'{name:<35} average z {sum(z) / len(z):5.1f}   flagged (z > 4): {sum(v > 4 for v in z):>2} of {len(z)}')
def text_loss(tok): return float(F.cross_entropy(gpt(torch.tensor([tok[:128]]))[0, :-1], torch.tensor(tok[1:128])))
print(f'loss of the text under the plain model {sum(map(text_loss, plain)) / 16:.2f} without, '
      f'{sum(map(text_loss, marked)) / 16:.2f} with the watermark (no visible cost here)')`;
const OUT_WM = String.raw`real course text                    average z   0.3   flagged (z > 4):  0 of 16
model text, no watermark            average z  -0.4   flagged (z > 4):  0 of 16
model text, watermarked             average z   7.0   flagged (z > 4): 16 of 16
watermarked, 25% of tokens changed  average z   3.7   flagged (z > 4):  5 of 16
watermarked, 50% of tokens changed  average z   1.8   flagged (z > 4):  0 of 16
loss of the text under the plain model 4.67 without, 4.62 with the watermark (no visible cost here)`;
const TGEN_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. first word: "I" 0.6, "We" 0.4. After "I": "agree" 0.3, "think" 0.3. After "We": "agree" 0.8.
greedy = 0.6 * 0.3; beam = max(0.6 * 0.3, 0.6 * 0.3, 0.4 * 0.8)
print(f'P1 greedy "I agree" {greedy:.2f}, beam 2 "We agree" {beam:.2f}')

# P2. two finished beams: A log-prob -2.0 with 3 tokens, B log-prob -5.0 with 12 tokens
for name, lp, n in (('A', -2.0, 3), ('B', -5.0, 12)):
    print(f'P2 {name}: raw {lp:.2f}, GNMT alpha 1 {lp / ((5 + n) / 6):.3f}, per token {lp / n:.3f}')

# P3. reference "the cat sat on the mat", candidate "the cat is on the mat"
ref, cand = 'the cat sat on the mat'.split(), 'the cat is on the mat'.split()
overlap = sum(min(cand.count(w), ref.count(w)) for w in set(cand))
print(f'P3 overlap {overlap}: ROUGE-1 recall {overlap / len(ref):.2f}, unigram precision {overlap / len(cand):.2f}')

# P4. watermark check with gamma 0.5 on 200 tokens
for green in (130, 108):
    z = (green - 0.5 * 200) / (200 * 0.5 * 0.5) ** 0.5
    print(f'P4 {green} green of 200: z = {z:.2f} ({"flagged" if z > 4 else "not flagged"})')

# P5. first token after 0.5 s, then 40 tokens/s; an 800-token answer; output costs 10 dollars per million tokens
print(f'P5 no streaming: {0.5 + 800 / 40:.1f} s before anything shows')
saved = (800 - 120) * 10_000
print(f'P5 users stop after 120 tokens in 10,000 chats: {saved:,} tokens saved = {saved / 1e6 * 10:.0f} dollars if you stop on disconnect')`;
const TGEN_OUT_PRACTICE = String.raw`P1 greedy "I agree" 0.18, beam 2 "We agree" 0.32
P2 A: raw -2.00, GNMT alpha 1 -1.500, per token -0.667
P2 B: raw -5.00, GNMT alpha 1 -1.765, per token -0.417
P3 overlap 5: ROUGE-1 recall 0.83, unigram precision 0.83
P4 130 green of 200: z = 4.24 (flagged)
P4 108 green of 200: z = 1.13 (not flagged)
P5 no streaming: 20.5 s before anything shows
P5 users stop after 120 tokens in 10,000 chats: 6,800,000 tokens saved = 68 dollars if you stop on disconnect`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['closed and open tasks', PY_TWO],
  ['beam search', PY_BEAM],
  ['length in beam search', PY_LEN],
  ['temperature', PY_TEMP],
  ['BLEU and ROUGE', PY_SCORE],
  ['memorisation and canaries', PY_MEM],
  ['steering with logit bonuses', PY_STEER],
  ['left padding', PY_PAD],
  ['streaming', PY_STREAM],
  ['watermarking', PY_WM],
  ['practice: solutions', TGEN_PY_PRACTICE],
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

const TGEN_QA = [
  card('1. Greedy decoding, sampling or beam search: when do you use each?', 'Closed tasks with one right answer (translation, extraction, short summaries, classification-style outputs) want the most likely output: greedy or beam search, or temperature 0 on an API. Open tasks (chat, stories, ideas) want variety: sampling with temperature and top-p. On the course GPT greedy text had 85% of its words inside repeated phrases, top-p sampling 0% (step 1).'),
  card('2. How does beam search work, and why can it beat greedy?', 'It keeps the k best partial sequences at each step, scores each by total log-probability, and expands only those. Greedy commits to the best first token and can miss a better path: in the toy tree greedy got 0.20, beam 2 found 0.36 (step 2). On the course GPT beam 8 raised log-probability per token from −2.10 to −1.67.'),
  card('3. Why is the most likely text not the best text?', 'Real text is not the most probable sequence: held-out course text scored −4.70 per token, far below beam search’s −1.67 (step 2). Maximising probability gives bland, repetitive text, so open-ended generation samples instead. This gap is why likelihood alone is a poor quality score.'),
  card('4. What is the length problem in beam search, and the fixes?', 'Each token adds a negative log-probability, so finished short outputs win: with an end token, beam 8 produced 2.2 tokens on average (step 3). Fixes: divide the score by a length penalty ((5 + length) / 6)^α, set a minimum length (27.2 tokens with min length 15), or set max_new_tokens. Too strong a penalty (α 2) ran to the 60-token limit.'),
  card('5. What does temperature trade off?', 'Low temperature makes text safe but repetitive; high temperature makes it varied but less fluent. From T 0.3 to 1.6, distinct word pairs rose from 65% to 100% while pairs found in real text fell from 90% to 17% (step 4). Typical: 0–0.3 for factual or code tasks, 0.7–1.0 for creative ones, usually with top-p 0.9–0.95.'),
  card('6. BLEU vs ROUGE, and their limits?', 'Both count n-grams shared with a reference. BLEU is precision with a brevity penalty (translation); ROUGE is recall (summaries), ROUGE-L uses the longest common subsequence. They miss meaning: a good paraphrase scored BLEU 0.16, while the same words in the wrong order scored 0.70 and ROUGE-1 1.00 (step 5). For LLM output use task checks, embedding scores or an LLM judge, with human spot checks.'),
  card('7. Can a model leak its training data?', 'Yes, especially text it saw many times. The small model copied no 8-token spans in normal use, but a fake secret seen 50 times in fine-tuning came back word for word, and after 10 times it already ranked first of 200 candidate codes (step 6). Remove secrets and personal data before training, deduplicate, and test with planted canaries.'),
  card('8. How can you control what a model generates?', 'In order of effort: the prompt and system message, examples, stop sequences and logit bias, constrained decoding for formats, then fine-tuning. Logit bonuses show the trade-off: +4 on topic tokens raised topic words from 1.2 to 42.3 per 100, but +8 broke the text (distinct pairs 12%) (step 7).'),
  card('9. Why left padding for batched generation?', 'A decoder appends new tokens on the right, so every prompt must end at the same position. With right padding, reading the last column gave 1 of 3 correct; left padding also needs an attention mask over the pads and positions that start at the first real token: then 3 of 3 matched the one-at-a-time outputs (step 8). Hugging Face: tokenizer.padding_side = "left".'),
  card('10. Why stream, and what is a watermark?', 'Streaming sends tokens as they are made (server-sent events), so a 600-token answer shows its first words after 0.4 s instead of 12.4 s, and you can stop generating when the user leaves (step 9). A watermark nudges sampling toward a secret “green” half of the vocabulary; a detector counts green tokens: z 7.0 on watermarked text, 0.3 on real text, but 1.8 after half the tokens were changed (step 10).'),
];

const TGEN_PRACTICE_CARDS = [
  card('P1. Greedy vs beam', 'First word: “I” 0.6, “We” 0.4. After “I”: “agree” 0.3 or “think” 0.3. After “We”: “agree” 0.8. What do greedy and beam 2 pick, with what probability?'),
  card('P2. Length penalty', 'Finished beams: A has log-prob −2.0 over 3 tokens, B has −5.0 over 12 tokens. Which wins with the raw score, with the GNMT penalty at α = 1, and per token?'),
  card('P3. ROUGE-1 by hand', 'Reference “the cat sat on the mat”, candidate “the cat is on the mat”. Count the overlap and give ROUGE-1 recall and unigram precision.'),
  card('P4. Watermark z-score', 'γ = 0.5. A 200-token text has 130 green tokens; another has 108. Compute z for each. Which is flagged at z > 4?'),
  card('P5. Streaming sums', 'First token after 0.5 s, then 40 tokens/s, 800-token answers, 10 dollars per million output tokens. How long without streaming? Users read 120 tokens and leave in 10,000 chats: what does stopping on disconnect save?'),
  card('Say it out loud', 'In one minute: “How do you choose decoding settings for a product feature, and how do you evaluate the generated text?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '09-text-generation',
  code,
  factsTitle: 'Text generation',
  factsFoot: 'Pick the decoder for the job, bound the length, sample with moderate temperature for open tasks, check outputs with task-level evals rather than n-gram overlap alone, keep secrets out of training data, pad on the left for batches, stream to users and stop when they leave.',
  steps: [
  {
    label: 'Two jobs',
    title: 'Closed tasks and open tasks need different decoding',
    kind: 'Concept',
    body: [
      '<strong>Text generation</strong> is the loop from 08 LLM Fundamentals: predict the next token, choose one, append it, repeat. What changes from task to task is <strong>how you choose</strong>.',
      '<strong>Closed tasks</strong> have one right answer or close to it: translation, extraction, short summaries, code fixes. You want the most likely output, so greedy decoding or temperature 0. <strong>Open tasks</strong> have many good answers: chat replies, stories, ideas. You want natural, varied text, so you sample.',
      'On the course GPT with 8 prompts and 80 tokens each, greedy decoding fell into loops: <strong>85%</strong> of its words sat inside a repeated 4-word phrase (“A model is a model that is a model”). Sampling with top-p 0.9 at T 0.8 had <strong>0%</strong> repeats and 99% distinct word pairs.',
    ],
    example: { title: 'Which decoder for which job', steps: [
      'Pull a date out of an email → temperature 0.',
      'Translate a sentence → beam search or temperature 0.',
      'Write a product description → T 0.7–0.9, top-p 0.9.',
      'Brainstorm 10 names → higher T, several samples.',
    ] },
    note: { title: 'In AI', text: 'Hosted APIs (OpenAI-style, Anthropic and others) expose temperature and top_p rather than beam search. Beam search is still common in translation and speech systems and in Hugging Face generate(num_beams=...).' },
    plain: [
      { term: 'decoding', means: 'The rule that turns next-token probabilities into the chosen token.', everyday: 'How you pick from a menu once you know what you like.', ai: 'greedy, sampling, beam' },
      { term: 'degeneration', means: 'Generated text falling into loops or blandness.', everyday: 'A song stuck on repeat.', ai: 'Common with greedy decoding.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Greedy, repeated phrases', value: '85%' },
      { label: 'Greedy, distinct pairs', value: '24%' },
      { label: 'Top-p, repeated phrases', value: '0%', hot: true },
      { label: 'Top-p, distinct pairs', value: '99%' },
    ],
    view: () => row(
      table({ title: '8 prompts × 80 tokens', cols: ['distinct word pairs', 'words in repeated phrases'],
        rows: [['24%', '85%'], ['100%', '0%'], ['99%', '0%']], lead: (i) => ['greedy', 'sampling, T 1.0', 'top-p 0.9, T 0.8'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_TWO, 'python', 'two_jobs.py'), output(OUT_TWO, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Beam search',
    title: 'Beam search: keep the k best partial answers',
    kind: 'Step',
    body: [
      'Greedy decoding commits to the best token at each step and can miss a better whole sentence. <strong>Beam search</strong> keeps the <strong>k</strong> best partial sequences (the beam width), expands each by its top tokens, scores every candidate by its total log-probability, and keeps the best k again.',
      'In the toy tree greedy takes “the” (0.5) and ends at <strong>0.20</strong>; beam 2 also keeps “a” (0.4), whose next word is almost certain, and finds “a cat” at <strong>0.36</strong>. On the course GPT, log-probability per token rose from −2.10 (greedy) to −1.80 (beam 4) and −1.67 (beam 8).',
      'But likely is not the same as human: real held-out course text scored <strong>−4.70</strong> per token under the same model. People do not write the most probable sentence, which is why beam search suits closed tasks and sampling suits open ones.',
    ],
    example: { title: 'One beam step, k = 2', steps: [
      'Beams: “the” (log 0.5), “a” (log 0.4).',
      'Expand each with its top 2 next tokens: 4 candidates.',
      'Score = log p(first) + log p(next).',
      'Keep the best 2, repeat until done.',
    ] },
    note: { title: 'Interview tip', text: 'Say the cost: beam width k means about k times the compute per step, and k = 4–5 is typical. Larger beams are not always better; they push further toward bland, short outputs.' },
    plain: [
      { term: 'beam width', means: 'How many partial outputs beam search keeps.', everyday: 'How many routes a sat-nav compares at once.', ai: 'num_beams' },
      { term: 'log-probability', means: 'The log of a probability; sums replace products.', everyday: 'Adding decibels instead of multiplying volumes.', ai: 'Score of a sequence.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Toy: greedy', value: '0.20' },
      { label: 'Toy: beam 2', value: '0.36', hot: true },
      { label: 'Beam 8, per token', value: '−1.67' },
      { label: 'Real text, per token', value: '−4.70' },
    ],
    view: () => row(
      table({ title: 'log-probability per token, 30 tokens', cols: ['score', 'repeated phrases'],
        rows: [['−2.101', '50%'], ['−1.798', '27%'], ['−1.667', '20%'], ['−4.699', '—']], lead: (i) => ['greedy', 'beam 4', 'beam 8', 'real held-out text'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') }),
      col(codeBox(PY_BEAM, 'python', 'beam_search.py'), output(OUT_BEAM, { title: 'Output', tone: (i) => (i === 1 || i === 5 ? 'keep' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Length',
    title: 'Beam search prefers short answers, and the fixes',
    kind: 'Step',
    body: [
      'Every token multiplies the probability by a number below 1, so a sequence that ends early stops losing score. With the end of a paragraph as the end token, beam 8 picked outputs of <strong>2.2 tokens</strong> on average, such as “it.”',
      'The usual fix is a <strong>length penalty</strong>: divide the score by ((5 + length) / 6)<sup>α</sup>. Here α = 1 barely helped (2.5 tokens) and α = 2 overshot to the 60-token limit. A <strong>minimum length</strong> of 15 (the end token is blocked until then) gave 27.2 tokens.',
      'Every generation call also needs a <strong>maximum</strong> length (max_tokens or max_new_tokens) and stop sequences, so a loop cannot run forever or cost too much.',
    ],
    example: { title: 'Length controls', steps: [
      'max_new_tokens: hard upper limit.',
      'min_new_tokens: block the end token until then.',
      'length_penalty (α): favour longer or shorter beams.',
      'Stop sequences: end on a marker you choose.',
    ] },
    note: { title: 'Watch out', text: 'Sampling has the mirror problem: nothing pushes it to stop, so it runs to max_tokens unless the model learned to emit an end token. Chat models are trained to end their turn; base models often are not.' },
    plain: [
      { term: 'length penalty', means: 'A divisor that reduces the advantage of short outputs.', everyday: 'Judging a runner per kilometre, not per race.', ai: 'length_penalty' },
      { term: 'end token', means: 'A token that marks the output as finished.', everyday: 'The full stop at the end of a letter.', ai: 'eos_token_id' },
    ],
    lines: part(3),
    facts: [
      { label: 'Raw score', value: '2.2 tokens' },
      { label: 'Penalty α 1', value: '2.5 tokens' },
      { label: 'Penalty α 2', value: '59.9 tokens' },
      { label: 'Min length 15', value: '27.2 tokens', hot: true },
    ],
    view: () => row(
      table({ title: 'beam 8, average output length', cols: ['tokens'],
        rows: [['2.2'], ['2.5'], ['59.9'], ['27.2']], lead: (i) => ['raw score', 'length penalty 1.0', 'length penalty 2.0', 'min length 15'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_LEN, 'python', 'beam_length.py'), output(OUT_LEN, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Temperature',
    title: 'Temperature: variety against fluency',
    kind: 'Step',
    body: [
      'Two cheap checks on sampled text: <strong>diversity</strong> (share of distinct word pairs) and a fluency stand-in (share of generated word pairs that also appear in the real course text).',
      'From T 0.3 to T 1.6, distinct pairs rose from <strong>65% to 100%</strong>, while pairs found in real text fell from <strong>90% to 17%</strong>. At T 0.3, 24% of words were inside repeated phrases; at T 1.6 the text fell apart (“tensorToothly give 93 11longory”).',
      'There is no single best temperature: it depends on how much variety the task can use. Pick it on a small eval of your own outputs, together with top-p.',
    ],
    example: { title: 'Starting points', steps: [
      'Code, SQL, extraction: 0 to 0.2.',
      'Chat answers: about 0.5 to 0.8.',
      'Creative writing, ideas: 0.8 to 1.1.',
      'Then adjust from your own eval.',
    ] },
    note: { title: 'In AI', text: 'Temperature 0 is not always fully repeatable on hosted APIs: batching and GPU arithmetic can change the last digits of logits, so near-ties may flip. Use a seed parameter where the API offers one, and still expect small differences.' },
    plain: [
      { term: 'diversity', means: 'How varied the generated text is.', everyday: 'How many different dishes are on the menu.', ai: 'distinct-n' },
      { term: 'distinct-2', means: 'Unique word pairs divided by all word pairs.', everyday: 'How often you avoid saying the same two words again.', ai: 'Diversity metric.' },
    ],
    lines: part(4),
    facts: [
      { label: 'T 0.3', value: '65% distinct, 90% real pairs' },
      { label: 'T 0.8', value: '99% distinct, 49% real pairs', hot: true },
      { label: 'T 1.6', value: '100% distinct, 17% real pairs' },
      { label: 'Repeats at T 0.3', value: '24%' },
    ],
    view: () => row(
      table({ title: '8 prompts × 60 tokens', cols: ['distinct pairs', 'pairs in real text', 'repeated'],
        rows: [['65%', '90%', '24%'], ['98%', '66%', '0%'], ['99%', '49%', '0%'], ['100%', '39%', '0%'], ['100%', '22%', '0%'], ['100%', '17%', '0%']], lead: (i) => ['T 0.3', 'T 0.6', 'T 0.8', 'T 1.0', 'T 1.3', 'T 1.6'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 5 ? 'drop' : '') }),
      col(codeBox(PY_TEMP, 'python', 'temperature.py'), output(OUT_TEMP, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 6 || i === 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Scoring',
    title: 'Scoring text against a reference: BLEU and ROUGE',
    kind: 'Step',
    body: [
      '<strong>BLEU</strong> (translation) counts how many of the output’s 1- to 4-word sequences appear in the reference (precision), with a <strong>brevity penalty</strong> for short outputs. <strong>ROUGE</strong> (summaries) counts how much of the reference appears in the output (recall); <strong>ROUGE-L</strong> uses the longest common subsequence.',
      'Against “the model learns its weights from the training data”: a near copy scored BLEU 0.71. A good paraphrase (“during training the network fits parameters to examples”) scored only <strong>0.16</strong>, while the same words with the wrong meaning (“the training data learns its weights from the model”) scored <strong>0.70</strong> and ROUGE-1 1.00.',
      'So n-gram scores measure word overlap, not meaning. They are cheap and useful for tracking a fixed system over time; for LLM output, add task checks (does the JSON parse, is the answer correct), embedding similarity such as BERTScore, or an LLM judge (08 Prompt Engineering), and read samples yourself.',
    ],
    example: { title: 'Ways to evaluate generated text', steps: [
      'Exact checks: valid format, right answer, tests pass.',
      'Overlap: BLEU, ROUGE (cheap, shallow).',
      'Meaning: embedding similarity, LLM judge.',
      'People: a small human review, still the reference.',
    ] },
    note: { title: 'Interview tip', text: 'A strong answer names a limit: “ROUGE rewards copying the reference’s words, so an abstractive summary that is correct can score low; I’d pair it with a faithfulness check.”' },
    plain: [
      { term: 'BLEU', means: 'n-gram precision against references, with a brevity penalty.', everyday: 'How many of your phrases the examiner also used.', ai: 'Machine translation.' },
      { term: 'ROUGE', means: 'n-gram recall against a reference.', everyday: 'How much of the model answer you covered.', ai: 'Summarisation.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Near copy, BLEU', value: '0.71' },
      { label: 'Good paraphrase, BLEU', value: '0.16' },
      { label: 'Wrong meaning, BLEU', value: '0.70', hot: true },
      { label: 'Wrong meaning, ROUGE-1', value: '1.00' },
    ],
    view: () => row(
      table({ title: 'scores against one reference', cols: ['BLEU', 'ROUGE-1', 'ROUGE-L'],
        rows: [['0.71', '0.89', '0.89'], ['0.16', '0.22', '0.11'], ['0.70', '1.00', '0.67'], ['0.02', '0.22', '0.22']], lead: (i) => ['near copy', 'good paraphrase', 'same words, wrong meaning', 'too short'][i], rowTone: (i) => (i === 1 || i === 2 ? 'drop' : '') }),
      col(codeBox(PY_SCORE, 'python', 'bleu_rouge.py'), output(OUT_SCORE, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Memorisation',
    title: 'Memorisation: models can repeat what they were trained on',
    kind: 'Step',
    body: [
      'A model that copies its training data can leak private text, secrets or copyrighted passages. Check by looking for long spans of generated text that appear word for word in the training data.',
      'The small course GPT copied <strong>no</strong> 8-token spans, and given 32 real tokens it repeated at most 3 of the true next 32: it learned patterns, not text. Then a fake secret, “the test account code is 7319 4402”, was planted in fine-tuning data (a <strong>canary</strong>).',
      'Seen once, the real code ranked 27th of 200 candidate codes; seen <strong>10 times</strong>, it ranked first; seen <strong>50 times</strong>, greedy decoding wrote it out in full. Repetition drives memorisation, so deduplicate data and keep secrets and personal data out of it.',
    ],
    example: { title: 'Reducing leaks', steps: [
      'Remove keys, passwords and personal data before training.',
      'Deduplicate the training data.',
      'Plant canaries and test whether they come back.',
      'Filter outputs that match known secrets.',
    ] },
    note: { title: 'In AI', text: 'Research on GPT-2 and later models extracted memorised training text, including contact details, by sampling a lot and checking which outputs the model was unusually sure of. Larger models memorise more.' },
    plain: [
      { term: 'memorisation', means: 'A model reproducing training text word for word.', everyday: 'Reciting an answer instead of understanding it.', ai: 'Privacy and copyright risk.' },
      { term: 'canary', means: 'A unique fake secret planted to test for leaks.', everyday: 'A marked banknote.', ai: 'Exposure testing.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Normal use, copied spans', value: '0.0%' },
      { label: 'Canary seen once', value: 'rank 27 of 200' },
      { label: 'Seen 10 times', value: 'rank 1' },
      { label: 'Seen 50 times', value: 'written out in full', hot: true },
    ],
    view: () => row(
      table({ title: 'planted code after fine-tuning', cols: ['rank of real code', 'greedy output'],
        rows: [['98 of 200', 'no'], ['27 of 200', 'no'], ['1 of 200', 'no'], ['1 of 200', 'yes, 7319 4402']], lead: (i) => ['seen 0 times', 'seen once', 'seen 10 times', 'seen 50 times'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_MEM, 'python', 'memorisation.py'), output(OUT_MEM, { title: 'Output', tone: (i) => (i === 8 ? 'drop' : i < 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Steering',
    title: 'Steering the output, and its price',
    kind: 'Step',
    body: [
      'Controlled generation means getting text with a chosen property: a topic, a tone, a length, a format. The simplest knob below the prompt is a <strong>logit bonus</strong>: add a number to chosen tokens’ logits before sampling (logit_bias in many APIs).',
      'Adding +4 to the first tokens of ten data words (data, rows, SQL…) raised topic words from <strong>1.2 to 42.3 per 100</strong> words. At +8 the text was 99% topic words and fell apart: distinct pairs dropped to 12% and real-text pairs to 2%.',
      'In practice, steer from the cheapest and safest end: the prompt and system message, then examples, then stop sequences and logit bias, then constrained decoding for formats, then fine-tuning. Push one knob too far and quality collapses.',
    ],
    example: { title: 'Control knobs, cheapest first', steps: [
      'Instructions and a system message.',
      'A few examples of the wanted style.',
      'Logit bias, stop sequences, max length.',
      'Constrained decoding, then fine-tuning.',
    ] },
    note: { title: 'Watch out', text: 'A logit bonus works on tokens, not words: “data” and “Data” and “ data” can be different tokens, and a word may span several. Bias the exact token ids, and check them with the model’s tokenizer (08 Tokenization).' },
    plain: [
      { term: 'controlled generation', means: 'Steering output toward a property you choose.', everyday: 'Telling a writer the topic and tone.', ai: 'Prompting, logit bias, guidance.' },
      { term: 'logit bias', means: 'A fixed number added to a token’s logit.', everyday: 'Putting your thumb on the scale.', ai: 'logit_bias in APIs.' },
    ],
    lines: part(7),
    facts: [
      { label: 'No bonus', value: '1.2 topic words / 100' },
      { label: '+4', value: '42.3 / 100', hot: true },
      { label: '+8', value: '99.2 / 100' },
      { label: '+8 distinct pairs', value: '12%' },
    ],
    view: () => row(
      table({ title: 'bonus on topic tokens', cols: ['topic / 100', 'distinct', 'real pairs'],
        rows: [['1.2', '99%', '58%'], ['13.9', '98%', '58%'], ['42.3', '94%', '40%'], ['99.2', '12%', '2%']], lead: (i) => ['0', '+2', '+4', '+8'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_STEER, 'python', 'steering.py'), output(OUT_STEER, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Batching',
    title: 'Batched generation needs left padding',
    kind: 'Step',
    body: [
      'Serving many prompts at once is far cheaper per token (06 GPU Computing), but prompts have different lengths, so the short ones are padded. A decoder adds new tokens <strong>on the right</strong>, so the padding must go on the <strong>left</strong>: then every prompt ends in the last column.',
      'With right padding, reading the last column worked for <strong>1 of 3</strong> prompts (the longest). Left padding alone also gave 1 of 3, because the model attended to the pads and saw shifted positions. Left padding plus an attention mask over the pads and positions that start at the first real token: <strong>3 of 3</strong> matched the one-at-a-time outputs.',
      'Training is the opposite case: there you pad on the right and mask the loss on pads (08 Tokenization). Serving engines such as vLLM avoid padding altogether with continuous batching and paged KV memory.',
    ],
    example: { title: 'Batched generation checklist', steps: [
      'padding_side = "left".',
      'Pass the attention mask.',
      'Positions count from the first real token.',
      'Compare a few outputs with single runs.',
    ] },
    note: { title: 'In AI', text: 'Hugging Face warns “A decoder-only architecture is being used, but right-padding was detected!” Fix it with tokenizer.padding_side = "left" and pass attention_mask to generate().' },
    plain: [
      { term: 'left padding', means: 'Filler tokens put before the prompt.', everyday: 'Right-aligning numbers so the last digits line up.', ai: 'padding_side="left"' },
      { term: 'attention mask', means: 'Marks which positions are real and which are padding.', everyday: 'Greying out empty seats.', ai: 'attention_mask' },
    ],
    lines: part(8),
    facts: [
      { label: 'Right padding', value: '1 of 3 correct' },
      { label: 'Left, no mask', value: '1 of 3' },
      { label: 'Left + mask + positions', value: '3 of 3', hot: true },
      { label: 'Batch', value: '3 prompts' },
    ],
    view: () => row(
      table({ title: 'match one-at-a-time output, 10 tokens', cols: ['prompts correct'],
        rows: [['1 of 3'], ['1 of 3'], ['3 of 3']], lead: (i) => ['right padding', 'left, no mask', 'left + mask + positions'][i], rowTone: (i) => (i === 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_PAD, 'python', 'left_padding.py'), output(OUT_PAD, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming tokens to the user',
    kind: 'Step',
    body: [
      'Users judge speed by when the first words appear, the <strong>time to first token</strong> (TTFT). <strong>Streaming</strong> sends each token as soon as it exists. Over HTTP this is usually <strong>server-sent events</strong> (SSE): lines that start with “data: ” and a blank line after each event, ending with a done marker.',
      'For a typical hosted model (0.4 s to the first token, 50 tokens/s), a 600-token answer shows nothing for <strong>12.4 s</strong> without streaming and starts after <strong>0.4 s</strong> with it. The course GPT is tiny, so its numbers are milliseconds, but the shape is the same.',
      'Two more details: hold back half a character (a byte-level token can split an emoji or Urdu letter, 08 Tokenization), and <strong>stop generating when the client disconnects</strong>: a user who leaves after 15 tokens should not cost you 60.',
    ],
    example: { title: 'Streaming in a MERN app', steps: [
      'Express: set Content-Type: text/event-stream.',
      'For each chunk from the LLM SDK: res.write("data: …\\n\\n").',
      'React: read the response body stream and append text.',
      'req.on("close") → abort the LLM call.',
    ] },
    note: { title: 'In AI', text: 'Most LLM SDKs return an async iterator when you pass stream: true. Pass an AbortSignal (or the SDK’s cancel method) so a closed browser tab really stops the model and the billing.' },
    plain: [
      { term: 'TTFT', means: 'Time from request to the first generated token.', everyday: 'How long until the waiter brings anything.', ai: 'Main latency metric for chat.' },
      { term: 'SSE', means: 'Server-sent events: a one-way stream over HTTP.', everyday: 'A news ticker.', ai: 'text/event-stream' },
    ],
    lines: part(9),
    facts: [
      { label: 'Without streaming', value: '12.4 s to see text' },
      { label: 'With streaming', value: '0.4 s', hot: true },
      { label: 'Event format', value: 'data: …' },
      { label: 'On disconnect', value: 'stop generating' },
    ],
    view: () => row(
      table({ title: '600-token answer, 0.4 s TTFT, 50 tokens/s', cols: ['first words after'],
        rows: [['12.4 s'], ['0.4 s']], lead: (i) => ['no streaming', 'streaming'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 1 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Watermarks',
    title: 'Watermarking generated text',
    kind: 'Step',
    body: [
      'A <strong>watermark</strong> lets the model owner detect their model’s text later. At each step a secret key and the previous token pick a random “green” half of the vocabulary, and a small bonus (here +2) is added to green tokens. The detector counts green tokens and computes a <strong>z-score</strong>: how far above the expected half the count is.',
      'Over 16 texts of 100 tokens: real course text averaged z <strong>0.3</strong>, unwatermarked model text −0.4, watermarked text <strong>7.0</strong>, and all 16 watermarked texts were flagged at z > 4. The text quality did not change visibly here (loss 4.67 without, 4.62 with).',
      'Edits weaken it: with 25% of tokens changed, z fell to 3.7 and 5 of 16 were flagged; with 50% changed, 1.8 and none. Watermarks work only for models that apply them, and paraphrasing removes them, so “AI text detectors” without a watermark are unreliable.',
    ],
    example: { title: 'The detection sum', steps: [
      'Count green tokens among T tokens.',
      'Expected by chance: γT, with γ = 0.5.',
      'z = (green − γT) / √(T γ (1 − γ)).',
      'Flag when z > 4: false alarms are very rare.',
    ] },
    note: { title: 'Watch out', text: 'Do not treat a detector score as proof that a person used AI, for example in hiring or school. Short texts give weak evidence, and unwatermarked detectors make many false accusations.' },
    plain: [
      { term: 'watermark', means: 'A hidden statistical signal added during generation.', everyday: 'The faint pattern on a banknote.', ai: 'Green-list watermark.' },
      { term: 'z-score', means: 'How many standard deviations a count is above chance.', everyday: 'How unusual a coin that lands heads 130 of 200 times is.', ai: 'Detection statistic.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Real text', value: 'z 0.3' },
      { label: 'Watermarked', value: 'z 7.0, 16 of 16', hot: true },
      { label: '25% changed', value: 'z 3.7, 5 of 16' },
      { label: '50% changed', value: 'z 1.8, 0 of 16' },
    ],
    view: () => row(
      col(
        table({ title: '16 texts of 100 tokens', cols: ['average z', 'flagged'],
          rows: [['0.3', '0'], ['−0.4', '0'], ['7.0', '16'], ['3.7', '5'], ['1.8', '0']], lead: (i) => ['real course text', 'model, no watermark', 'model, watermarked', '25% of tokens changed', '50% of tokens changed'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 4 ? 'drop' : '') }),
        callout('Choose the decoder for the job, bound the length, evaluate with task checks rather than word overlap alone, keep secrets out of training data, pad on the left, stream, and stop when the user leaves.', 'hot'),
      ),
      col(codeBox(PY_WM, 'python', 'watermark.py'), output(OUT_WM, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about text generation',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 6 and 9 come up most: choosing a decoder, why the most likely text is not the best, the limits of BLEU and ROUGE, and batched generation. For a full-stack role, be ready to sketch streaming from an Express server to React (question 10).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Tie each answer to a product decision: which settings you would ship for extraction vs chat, how you would evaluate them, and what you would log.' },
    view: () => row(col(...TGEN_QA.slice(0, 5)), col(...TGEN_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercises 1 and 2 are beam search sums; 3 is ROUGE by hand; 4 is the watermark z-score; 5 is streaming time and cost.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Call any chat model API twice on the same 20 prompts: temperature 0 and temperature 0.8. Score both with ROUGE against your own reference answers and with a short LLM-judge rubric, then stream one answer to a small Express + React page and cancel it from the browser.' },
    lines: part(11),
    view: () => row(
      col(...TGEN_PRACTICE_CARDS),
      col(
        codeBox(TGEN_PY_PRACTICE, 'python', 'practice.py'),
        output(TGEN_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
