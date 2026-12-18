// 09 · Vision-Language Models: models that read pictures and answer in text,
// built and tested for real at toy scale. The encoder-projector-LLM design
// and image token counts, a frozen vision encoder, stage 1 alignment on
// captions, stage 2 visual instruction tuning, projectors versus resamplers,
// hallucination and POPE-style tests, the blind test for language priors,
// scoring free-text answers, sending pictures to a hosted VLM, and choosing
// what to fine-tune. 09 Multimodal AI covers CLIP, fusion and search.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// NumPy 2.5 on a 4-core CPU (run, not typed). The pictures are made in
// code: 6 x 6 scenes with up to four coloured shapes, one per corner, and
// the "language model" is a 3-layer transformer trained from scratch, so
// nothing is downloaded. No request is sent to any API; part 9 only builds
// the message. Timings vary by run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_ANATOMY = String.raw`# Vision-language models (VLMs) read pictures and answer in text: GPT-4o, Claude, Gemini, LLaVA, Qwen-VL.
# Almost all share one design: a vision encoder cuts the picture into patch vectors, a small projector
# maps them into the language model's token space, and the language model reads them like words.
import copy, math, time, base64, json, struct, zlib, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
for side, patch in ((224, 14), (336, 14), (448, 14), (896, 14)):
    n = (side // patch) ** 2; print(f'{side} x {side} picture, {patch} px patches -> {n:>5,} image tokens')
# Toy world: a 6 x 6 picture with up to 4 coloured shapes, one per corner (each corner filled 60% of the time).
COLOURS = ['red', 'green', 'blue', 'yellow']; SHAPES = ['plus', 'ring', 'cross', 'bar']; PLACES = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
RGB = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=torch.float)
PAT = torch.tensor([[[0, 1, 0], [1, 1, 1], [0, 1, 0]], [[1, 1, 1], [1, 0, 1], [1, 1, 1]], [[1, 0, 1], [0, 1, 0], [1, 0, 1]], [[0, 0, 0], [1, 1, 1], [0, 0, 0]]], dtype=torch.float)
def scenes(n, g, fill=0.6):          # returns pictures and, per corner, colour and shape (-1 = empty)
    col = torch.randint(4, (n, 4), generator=g); shp = torch.stack([torch.randperm(4, generator=g) for _ in range(n)])
    there = torch.rand(n, 4, generator=g) < fill; col, shp = torch.where(there, col, -1), torch.where(there, shp, -1)
    img = torch.zeros(n, 3, 6, 6)
    for p in range(4):
        r, k = 3 * (p // 2), 3 * (p % 2); on = (col[:, p] >= 0)
        img[on, :, r:r + 3, k:k + 3] = RGB[col[on, p]][:, :, None, None] * PAT[shp[on, p]][:, None]
    return img + 0.1 * torch.randn(n, 3, 6, 6, generator=g), col, shp
def to_patches(x): return x.unfold(2, 3, 3).unfold(3, 3, 3).permute(0, 2, 3, 1, 4, 5).reshape(len(x), 4, 27)
img, col, shp = scenes(1, torch.Generator().manual_seed(1))
print('example:', ', '.join(f'{PLACES[p]} {"empty" if col[0, p] < 0 else COLOURS[col[0, p]] + " " + SHAPES[shp[0, p]]}' for p in range(4)))`;
const OUT_ANATOMY = String.raw`224 x 224 picture, 14 px patches ->   256 image tokens
336 x 336 picture, 14 px patches ->   576 image tokens
448 x 448 picture, 14 px patches -> 1,024 image tokens
896 x 896 picture, 14 px patches -> 4,096 image tokens
example: top-left empty, top-right yellow cross, bottom-left red plus, bottom-right empty`;
const PY_ENCODER = String.raw`# Step 1 of a VLM: a vision encoder pre-trained on its own (CLIP or SigLIP in real models), then frozen.
# Ours learns to name what is in each 3 x 3 patch: one of 16 colour-shape pairs, or empty.
enc = nn.Sequential(nn.Linear(27, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU()); head = nn.Linear(64, 17)
opt = torch.optim.Adam([*enc.parameters(), *head.parameters()], 1e-3); g = torch.Generator().manual_seed(2)
def patch_labels(col, shp): return torch.where(col >= 0, col * 4 + shp, 16)
for _ in range(1500):
    x, c, s = scenes(256, g); loss = F.cross_entropy(head(enc(to_patches(x))).reshape(-1, 17), patch_labels(c, s).reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
x, c, s = scenes(2000, torch.Generator().manual_seed(3))
with torch.no_grad(): acc = (head(enc(to_patches(x))).argmax(-1) == patch_labels(c, s)).float().mean()
for p in enc.parameters(): p.requires_grad = False   # frozen from here on
print(f'vision encoder: patch contents named right {acc:.1%}; frozen ({sum(p.numel() for p in enc.parameters()):,} parameters)')`;
const OUT_ENCODER = String.raw`vision encoder: patch contents named right 100.0%; frozen (11,840 parameters)`;
const PY_STAGE1 = String.raw`# A tiny VLM: frozen encoder -> projector -> a small decoder-only transformer (our "language model").
# The picture's 4 patch vectors become 4 tokens in front of the text; the model predicts the answer.
VOCAB = COLOURS + SHAPES + PLACES + ['empty', 'none', 'yes', 'no', '0', '1', '2', '3', '4', 'describe', 'what', 'colour', 'is',
         'the', 'where', 'there', 'a', 'how', 'many', 'objects', '?', '<sep>', '<eos>', '<pad>']
V = {w: i for i, w in enumerate(VOCAB)}; PAD, SEP, EOS = V['<pad>'], V['<sep>'], V['<eos>']
def caption(c, s): return sum(([COLOURS[c[p]], SHAPES[s[p]]] if c[p] >= 0 else ['empty'] for p in range(4)), [])
def make_qa(c, s, kind, g, bias_yes=0.5):            # one question and its answer for one picture
    c, s = c.tolist(), s.tolist(); pick = int(torch.randint(4, (1,), generator=g)); where = s.index(pick) if pick in s else -1
    if kind == 'describe': return ['describe'], caption(c, s)
    if kind == 'colour': return ['what', 'colour', 'is', 'the', SHAPES[pick], '?'], [COLOURS[c[where]] if where >= 0 else 'none']
    if kind == 'where': return ['where', 'is', 'the', SHAPES[pick], '?'], [PLACES[where] if where >= 0 else 'none']
    if kind == 'count': return ['how', 'many', 'objects', '?'], [str(sum(x >= 0 for x in c))]
    present = [(c[p], s[p]) for p in range(4) if c[p] >= 0]
    if present and float(torch.rand(1, generator=g)) < bias_yes: cc, ss = present[int(torch.randint(len(present), (1,), generator=g))]
    else:
        while True:
            cc, ss = int(torch.randint(4, (1,), generator=g)), int(torch.randint(4, (1,), generator=g))
            if (cc, ss) not in present: break
    return ['is', 'there', 'a', COLOURS[cc], SHAPES[ss], '?'], ['yes' if (cc, ss) in present else 'no']
def make_batch(n, g, kinds, bias_yes=0.5, fill=0.6):
    x, c, s = scenes(n, g, fill); rows = [make_qa(c[i], s[i], kinds[int(torch.randint(len(kinds), (1,), generator=g))], g, bias_yes) for i in range(n)]
    return x, rows
def encode(rows, L=18):
    seq = torch.full((len(rows), L), PAD); tgt = torch.full((len(rows), L), -100)
    for i, (q, a) in enumerate(rows):
        ids = [V[w] for w in q] + [SEP] + [V[w] for w in a] + [EOS]; seq[i, :len(ids)] = torch.tensor(ids)
        tgt[i, len(q):len(ids) - 1] = torch.tensor(ids[len(q) + 1:])          # learn only the answer
    return seq, tgt
class VLM(nn.Module):
    def __init__(s, d=96, n_img=4, resampler=False):
        super().__init__(); s.n_img = n_img; s.resampler = resampler
        s.proj = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))      # LLaVA-1.5 style MLP projector
        if resampler: s.queries = nn.Parameter(torch.randn(n_img, d) * 0.1); s.att = nn.MultiheadAttention(d, 4, batch_first=True)
        s.emb = nn.Embedding(len(VOCAB), d); s.pos = nn.Parameter(torch.randn(40, d) * 0.02)
        s.lm = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), 3, enable_nested_tensor=False)
        s.out = nn.Linear(d, len(VOCAB))
    def image_tokens(s, x):
        h = s.proj(enc(to_patches(x)))
        if s.resampler: h = s.att(s.queries.expand(len(x), -1, -1), h, h)[0]     # K learned queries read the patches
        return h
    def forward(s, x, seq):
        h = torch.cat([s.image_tokens(x), s.emb(seq)], 1); h = h + s.pos[:h.shape[1]]
        mask = nn.Transformer.generate_square_subsequent_mask(h.shape[1])
        return s.out(s.lm(h, mask=mask, is_causal=True))[:, s.n_img:]
def train_vlm(m, kinds, steps, params=None, seed=0, bias_yes=0.5, lr=1e-3):
    opt = torch.optim.Adam(params or [p for p in m.parameters() if p.requires_grad], lr); g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, rows = make_batch(128, g, kinds, bias_yes); seq, tgt = encode(rows)
        loss = F.cross_entropy(m(x, seq).reshape(-1, len(VOCAB)), tgt.reshape(-1), ignore_index=-100); opt.zero_grad(); loss.backward(); opt.step()
    return m
@torch.no_grad()
def answer(m, x, rows, blank=False):                  # greedy decoding after <sep>
    m.eval(); x = torch.zeros_like(x) if blank else x; out = []
    for i in range(0, len(rows), 500):
        qs = [r[0] for r in rows[i:i + 500]]; L = max(len(q) for q in qs) + 1
        seq = torch.full((len(qs), L), PAD)
        for j, q in enumerate(qs): ids = [V[w] for w in q] + [SEP]; seq[j, L - len(ids):] = torch.tensor(ids)   # left-pad
        gen = []
        for _ in range(9):
            nxt = m(x[i:i + 500], seq)[:, -1].argmax(-1); gen.append(nxt); seq = torch.cat([seq, nxt[:, None]], 1)
        gen = torch.stack(gen, 1).tolist()
        out += [[VOCAB[t] for t in (gseq[:gseq.index(EOS)] if EOS in gseq else gseq)] for gseq in gen]
    m.train(); return out
def score(m, kinds, n=1000, seed=50, blank=False, bias_yes=0.5):
    res = {}
    for k in kinds:
        x, rows = make_batch(n, torch.Generator().manual_seed(seed), [k], bias_yes); pred = answer(m, x, rows, blank)
        res[k] = sum(p == r[1] for p, r in zip(pred, rows)) / n
    return res
def show(name, res): print(f'{name:<34}' + ', '.join(f'{k} {v:.0%}' for k, v in res.items()))
QUESTIONS = ['colour', 'where', 'exists', 'count']
torch.manual_seed(0); vlm = VLM(); t0 = time.time()
# Stage 1, alignment: only captions ("describe"). LLaVA trains just the projector here, on 558k caption pairs.
train_vlm(vlm, ['describe'], 2000); print(f'stage 1 (captions only) trained in {time.time() - t0:.0f} s')
show('after stage 1: ', {'describe': score(vlm, ['describe'])['describe'], **score(vlm, QUESTIONS)})
x, rows = make_batch(1, torch.Generator().manual_seed(4), ['colour']); print(f'Q: {" ".join(rows[0][0])}  A: {" ".join(answer(vlm, x, rows)[0])}  (right: {rows[0][1][0]})')`;
const OUT_STAGE1 = String.raw`stage 1 (captions only) trained in 108 s
after stage 1:                    describe 100%, colour 0%, where 0%, exists 0%, count 0%
Q: what colour is the plus ?  A: empty green cross  (right: none)`;
const PY_STAGE2 = String.raw`# Stage 2, visual instruction tuning: train on questions and answers about pictures (LLaVA used 665k
# mixed examples), keeping some captions in the mix. Now the same model follows instructions.
t0 = time.time(); train_vlm(vlm, QUESTIONS + ['describe'], 3000, seed=1); print(f'stage 2 (instructions) trained in {time.time() - t0:.0f} s')
show('after stage 2: ', {'describe': score(vlm, ['describe'])['describe'], **score(vlm, QUESTIONS)})
x, rows = make_batch(3, torch.Generator().manual_seed(4), QUESTIONS)
for (q, a), p in zip(rows, answer(vlm, x, rows)): print(f'Q: {" ".join(q):<30} A: {" ".join(p):<12} (right: {" ".join(a)})')`;
const OUT_STAGE2 = String.raw`stage 2 (instructions) trained in 162 s
after stage 2:                    describe 100%, colour 100%, where 100%, exists 100%, count 100%
Q: how many objects ?             A: 2            (right: 2)
Q: what colour is the plus ?      A: none         (right: none)
Q: how many objects ?             A: 2            (right: 2)`;
const PY_RESAMPLER = String.raw`# Fewer image tokens. A projector keeps one token per patch (576 for LLaVA-1.5). A resampler (Flamingo's
# Perceiver, BLIP-2's Q-Former) lets K learned queries read all patches and passes on only K tokens.
for name, kw in (('MLP projector, 4 tokens', dict()), ('resampler, 4 queries', dict(resampler=True)), ('resampler, 1 query', dict(resampler=True, n_img=1))):
    torch.manual_seed(0); m = VLM(**kw); t0 = time.time(); train_vlm(m, QUESTIONS, 2500, seed=2)
    show(f'{name} ({time.time() - t0:.0f} s): ', score(m, QUESTIONS))`;
const OUT_RESAMPLER = String.raw`MLP projector, 4 tokens (135 s):  colour 100%, where 100%, exists 100%, count 100%
resampler, 4 queries (147 s):     colour 95%, where 51%, exists 94%, count 95%
resampler, 1 query (125 s):       colour 51%, where 39%, exists 80%, count 100%`;
const PY_HALLU = String.raw`# Hallucination: the model says something is there when it is not. POPE-style test: "is there a <colour>
# <shape>?", half yes and half no. Training data built from captions mostly asks about things that ARE
# there; here 90% "yes". On clear pictures both models are fine; when the picture is unclear, the biased
# one falls back on "yes".
torch.manual_seed(0); biased = VLM(); train_vlm(biased, QUESTIONS, 3000, seed=3, bias_yes=0.9)
def pope(m, noise):
    g = torch.Generator().manual_seed(60); x, rows = make_batch(2000, g, ['exists']); x = x + noise * torch.randn(x.shape, generator=g)
    pred = answer(m, x, rows); yes = [p == ['yes'] for p in pred]; truth = [r[1] == ['yes'] for r in rows]
    acc = sum(a == b for a, b in zip(yes, truth)) / len(rows); halluc = sum(y and not t for y, t in zip(yes, truth)) / max(1, sum(not t for t in truth))
    return f'accuracy {acc:6.1%}, says yes {sum(yes) / len(yes):5.1%}, yes to absent objects {halluc:5.1%}'
for noise in (0.0, 0.5, 1.0):
    for name, m in (('balanced training', vlm), ('90% yes training', biased)):
        print(f'picture noise +{noise}: {name:<18} {pope(m, noise)}')`;
const OUT_HALLU = String.raw`picture noise +0.0: balanced training  accuracy 100.0%, says yes 47.9%, yes to absent objects  0.0%
picture noise +0.0: 90% yes training   accuracy  99.4%, says yes 48.4%, yes to absent objects  1.2%
picture noise +0.5: balanced training  accuracy  85.8%, says yes 38.5%, yes to absent objects  4.6%
picture noise +0.5: 90% yes training   accuracy  83.7%, says yes 39.6%, yes to absent objects  7.8%
picture noise +1.0: balanced training  accuracy  67.3%, says yes 25.2%, yes to absent objects  9.7%
picture noise +1.0: 90% yes training   accuracy  65.5%, says yes 29.0%, yes to absent objects 15.1%`;
const PY_BLIND = String.raw`# The blind test: take the picture away and ask again. If accuracy barely drops, the model answers from
# the question (language priors), not from what it sees. Two ways: a blank picture, or another scene's picture.
show('with the picture:    ', score(vlm, QUESTIONS))
show('picture blanked:     ', score(vlm, QUESTIONS, blank=True))
def score_swapped(m, kinds, n=1000, seed=50):
    res = {}
    for k in kinds:
        x, rows = make_batch(n, torch.Generator().manual_seed(seed), [k]); pred = answer(m, x.roll(1, 0), rows)   # each question gets the next picture
        res[k] = sum(p == r[1] for p, r in zip(pred, rows)) / n
    return res
show('another scene shown: ', score_swapped(vlm, QUESTIONS))`;
const OUT_BLIND = String.raw`with the picture:                 colour 100%, where 100%, exists 100%, count 100%
picture blanked:                  colour 37%, where 37%, exists 49%, count 1%
another scene shown:              colour 23%, where 24%, exists 49%, count 30%`;
const PY_SCORING = String.raw`# Scoring free-text answers. Exact match is strict; benchmarks normalise first (case, punctuation, a/the,
# number words), use multiple choice (MMMU, MMBench) or an LLM judge for long answers.
NUM = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4'}
def norm(s):
    s = ''.join(ch for ch in s.lower() if ch.isalnum() or ch == ' ').split()
    return ' '.join(NUM.get(w, w) for w in s if w not in ('a', 'an', 'the'))
preds = ['Red.', 'red', 'There are two objects.', '2', 'The ring is top-left', 'blue', 'Yes', 'No, there is not.']
golds = ['red', 'red', '2', '2', 'top-left', 'green', 'yes', 'no']
exact = sum(p == g for p, g in zip(preds, golds)) / len(golds); normal = sum(norm(p) == norm(g) for p, g in zip(preds, golds)) / len(golds)
contains = sum(norm(g) in norm(p).split() or norm(g) == norm(p) for p, g in zip(preds, golds)) / len(golds)
print(f'exact match {exact:.0%} | normalised match {normal:.0%} | gold word found in answer {contains:.0%}')
for p, g in zip(preds, golds): print(f'  {p!r:<26} gold {g!r:<11} exact {p == g!s:<5} normalised {norm(p) == norm(g)!s:<5} contains {norm(g) in norm(p).split()}')`;
const OUT_SCORING = String.raw`exact match 25% | normalised match 50% | gold word found in answer 88%
  'Red.'                     gold 'red'       exact False normalised True  contains True
  'red'                      gold 'red'       exact True  normalised True  contains True
  'There are two objects.'   gold '2'         exact False normalised False contains True
  '2'                        gold '2'         exact True  normalised True  contains True
  'The ring is top-left'     gold 'top-left'  exact False normalised False contains True
  'blue'                     gold 'green'     exact False normalised False contains False
  'Yes'                      gold 'yes'       exact False normalised True  contains True
  'No, there is not.'        gold 'no'        exact False normalised False contains True`;
const PY_API = String.raw`# Calling a hosted VLM. The picture goes into the message as a file, usually base64 text inside JSON,
# next to the question. Here: a real PNG built from one toy picture, then the two common message shapes.
def png(img, scale=8):                                # tensor (3, H, W) in 0..1 -> PNG bytes, standard library only
    a = (img.clamp(0, 1) * 255).byte().repeat_interleave(scale, 1).repeat_interleave(scale, 2).permute(1, 2, 0).numpy()
    raw = b''.join(b'\x00' + row.tobytes() for row in a)
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', a.shape[1], a.shape[0], 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')
x, rows = make_batch(1, torch.Generator().manual_seed(4), ['colour']); data = png(x[0]); b64 = base64.b64encode(data).decode()
print(f'PNG {len(data):,} bytes -> base64 {len(b64):,} characters ({len(b64) / len(data):.2f}x)')
question = ' '.join(rows[0][0]).replace(' ?', '?') + ' Answer with one word.'
msg_a = {'role': 'user', 'content': [{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': b64}}, {'type': 'text', 'text': question}]}
msg_b = {'role': 'user', 'content': [{'type': 'text', 'text': question}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}}]}
for name, m in (('Anthropic Messages style', msg_a), ('OpenAI Chat style', msg_b)):
    print(f'{name:<25} {len(json.dumps(m)):,} characters of JSON; keys {list(m["content"][0])} / {list(m["content"][1])}')
print(f'question sent: "{question}"; the model sees the picture, the toy VLM answers: {" ".join(answer(vlm, x, rows)[0])}')`;
const OUT_API = String.raw`PNG 227 bytes -> base64 304 characters (1.34x)
Anthropic Messages style  497 characters of JSON; keys ['type', 'source'] / ['type', 'text']
OpenAI Chat style         480 characters of JSON; keys ['type', 'text'] / ['type', 'image_url']
question sent: "what colour is the plus? Answer with one word."; the model sees the picture, the toy VLM answers: none`;
const PY_FINETUNE = String.raw`# Fine-tuning a VLM for a new task: "how many <colour> objects?" Which parts to train? The vision encoder
# stays frozen (as in most recipes); compare training only the projector with training projector + LLM.
def make_count_colour(n, g):
    x, c, s = scenes(n, g); k = torch.randint(4, (n,), generator=g)
    rows = [(['how', 'many', COLOURS[k[i]], 'objects', '?'], [str(int((c[i] == k[i]).sum()))]) for i in range(n)]
    return x, rows
def acc_new(m):
    x, rows = make_count_colour(1000, torch.Generator().manual_seed(70)); return sum(p == r[1] for p, r in zip(answer(m, x, rows), rows)) / 1000

print(f'before fine-tuning: new task {acc_new(vlm):.0%}')
for name, part, mix in (('projector only', lambda m: m.proj.parameters(), False), ('projector + LLM', lambda m: m.parameters(), False),
                        ('projector + LLM, old data mixed in', lambda m: m.parameters(), True)):
    m = copy.deepcopy(vlm); opt = torch.optim.Adam(part(m), 5e-4); g = torch.Generator().manual_seed(8); t0 = time.time()
    for _ in range(600):
        x, rows = make_count_colour(128 if not mix else 64, g)
        if mix: x2, rows2 = make_batch(64, g, QUESTIONS); x, rows = torch.cat([x, x2]), rows + rows2     # replay old tasks
        seq, tgt = encode(rows)
        loss = F.cross_entropy(m(x, seq).reshape(-1, len(VOCAB)), tgt.reshape(-1), ignore_index=-100); opt.zero_grad(); loss.backward(); opt.step()
    print(f'{name:<34} 600 steps ({time.time() - t0:.0f} s): new task {acc_new(m):.0%} | old tasks ' + ', '.join(f'{k} {v:.0%}' for k, v in score(m, QUESTIONS).items()))`;
const OUT_FINETUNE = String.raw`before fine-tuning: new task 9%
projector only                     600 steps (38 s): new task 89% | old tasks colour 37%, where 37%, exists 49%, count 22%
projector + LLM                    600 steps (39 s): new task 100% | old tasks colour 49%, where 43%, exists 55%, count 18%
projector + LLM, old data mixed in 600 steps (38 s): new task 100% | old tasks colour 100%, where 100%, exists 100%, count 100%`;
const VLM_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Image tokens: 14 px patches, then a 2 x 2 merge (as Qwen2-VL does) before the language model
for side in (336, 672):
    n = (side // 14) ** 2
    print(f'P1 {side} x {side}: {n:,} patch tokens; after a 2 x 2 merge {n // 4:,}')

# P2. Tiling a wide picture: 336 px tiles of 576 tokens each, plus one 336 px thumbnail of the whole
w, h, t = 1344, 672, 336
tiles = -(-w // t) * -(-h // t)
print(f'P2 {w} x {h}: {tiles} tiles + 1 thumbnail = {(tiles + 1) * 576:,} image tokens')

# P3. A POPE-style hallucination test: 500 objects present, 500 absent
tp, fn, fp, tn = 470, 30, 120, 380                    # yes/no answers against the truth
acc = (tp + tn) / 1000; prec = tp / (tp + fp); rec = tp / (tp + fn); yes = (tp + fp) / 1000
print(f'P3 accuracy {acc:.1%}, precision {prec:.1%}, recall {rec:.1%}, says yes {yes:.1%} (a fair model is near 50%)')

# P4. Base64 grows data by 4/3; how many 750 KB photos fit under a 5 MB request limit?
photo = 750 * 1024; b64 = -(-photo // 3) * 4; limit = 5 * 1024 * 1024
print(f'P4 one photo as base64 {b64:,} bytes; {limit // b64} photos fit under 5 MB')

# P5. Normalised scoring of free-text answers
def norm(s): return ' '.join(w for w in ''.join(ch for ch in s.lower() if ch.isalnum() or ch == ' ').split() if w not in ('a', 'an', 'the'))
pairs = [('The Ring.', 'ring'), ('blue', 'Blue'), ('top left', 'top-left'), ('three', '3')]
print(f'P5 exact {sum(p == g for p, g in pairs)} of 4, normalised {sum(norm(p) == norm(g) for p, g in pairs)} of 4: '
      + ', '.join(f'{norm(p)!r} vs {norm(g)!r}' for p, g in pairs))`;
const VLM_OUT_PRACTICE = String.raw`P1 336 x 336: 576 patch tokens; after a 2 x 2 merge 144
P1 672 x 672: 2,304 patch tokens; after a 2 x 2 merge 576
P2 1344 x 672: 8 tiles + 1 thumbnail = 5,184 image tokens
P3 accuracy 85.0%, precision 79.7%, recall 94.0%, says yes 59.0% (a fair model is near 50%)
P4 one photo as base64 1,024,000 bytes; 5 photos fit under 5 MB
P5 exact 0 of 4, normalised 2 of 4: 'ring' vs 'ring', 'blue' vs 'blue', 'top left' vs 'topleft', 'three' vs '3'`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['encoder, projector, LLM', PY_ANATOMY],
  ['a frozen vision encoder', PY_ENCODER],
  ['stage 1: alignment', PY_STAGE1],
  ['stage 2: instruction tuning', PY_STAGE2],
  ['projector or resampler', PY_RESAMPLER],
  ['hallucination (POPE)', PY_HALLU],
  ['the blind test', PY_BLIND],
  ['scoring free-text answers', PY_SCORING],
  ['sending a picture to an API', PY_API],
  ['fine-tuning without forgetting', PY_FINETUNE],
  ['practice: solutions', VLM_PY_PRACTICE],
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

const VLM_QA = [
  card('1. How is a vision-language model like LLaVA built?', 'Three parts: a vision encoder (a CLIP or SigLIP ViT) turns picture patches into vectors; a projector (linear or a 2-layer MLP) maps them into the LLM’s token space; the LLM reads those image tokens in front of the text and writes the answer. At 336 × 336 with 14 px patches that is 576 image tokens (step 1).'),
  card('2. How are VLMs trained?', 'Usually in two stages after a pre-trained encoder and LLM. Stage 1 aligns: captions only, often training just the projector. Stage 2 is visual instruction tuning: mixed questions, OCR, charts and chats, training the projector and the LLM. Our model after stage 1 wrote captions perfectly but scored 0% on questions; after stage 2 it scored 100% (steps 3–4).'),
  card('3. Why is the vision encoder usually frozen?', 'It is already good at seeing, it was aligned with language by contrastive training, and a small VLM dataset can damage it. Freezing also saves memory and compute. Some recipes unfreeze it late, at a low learning rate, for fine detail like small text (step 2).'),
  card('4. What is the difference between an MLP projector and a Q-Former or resampler?', 'An MLP projector keeps one token per patch, so every detail reaches the LLM but token counts grow with resolution. A resampler uses K learned queries to read all patches and passes on only K tokens. In our test a 4-token projector scored 100% on all questions, while resamplers lost detail and position: “where” fell to 51% with 4 queries and 39% with 1 (step 5).'),
  card('5. How do VLMs handle high-resolution images?', 'More patches (and tokens), tiling (split the picture into crops plus a low-resolution thumbnail), native-resolution encoders (Qwen2-VL), and merging neighbouring patches (2 × 2 → 1) to cut tokens. The trade-off is cost: 896 × 896 is 4,096 tokens at 14 px patches against 576 at 336 × 336 (step 1 and practice 1–2).'),
  card('6. What is object hallucination and how do you measure it?', 'The model confirms or describes objects that are not there. POPE asks balanced yes/no questions about present and absent objects; report accuracy and the yes-ratio. In our test, training data with 90% “yes” answers raised false yes on unclear pictures from 9.7% to 15.1% (step 6). Fixes: balanced negatives, higher resolution, preference tuning, allowing “not visible”.'),
  card('7. How do you check that a VLM is actually using the image?', 'Ablate it: ask with no picture, a blank picture, or another scene’s picture. If accuracy barely drops, it answers from language priors. Ours fell from 100% to 23–30% with another scene and 49% (chance) on yes/no, so it was really looking. A blank picture can look like an empty scene, so the swap is the cleaner test (step 7).'),
  card('8. How are VLM answers evaluated?', 'Exact match is too strict for free text (25% on our sample); normalising case, punctuation, articles and number words helped (50%); a “contains the gold word” check is too lenient (88%). Benchmarks use multiple choice (MMMU, MMBench), normalised short answers (VQAv2, DocVQA, ChartQA) or an LLM judge (step 8).'),
  card('9. How do you send an image to a hosted VLM?', 'As a content block in the user message, next to a text block: base64 data with a media type, a URL, or a file ID. Anthropic uses type image with a source; OpenAI uses type image_url with a data URL. Base64 is about 4/3 the size of the file (227 → 304 here). Resize first, ask for a fixed output format, and respect size limits (step 9).'),
  card('10. How would you fine-tune a VLM for a new task?', 'Freeze the vision encoder, train the projector and LoRA on the LLM, and mix in general instruction data. Without the mix our model learned the new task (89–100%) but forgot old ones (37–55%); with old data replayed it kept 100% on everything (step 10). Try few-shot prompting first, and always re-test old tasks.'),
];

const VLM_PRACTICE_CARDS = [
  card('P1. Image tokens', 'A ViT uses 14 px patches, then merges each 2 × 2 group into one token. How many tokens for 336 × 336 and 672 × 672, before and after the merge?'),
  card('P2. Tiling', 'A 1344 × 672 picture is cut into 336 px tiles of 576 tokens each, plus one thumbnail of the whole picture. How many image tokens?'),
  card('P3. POPE metrics', '500 objects present, 500 absent. The model said yes to 470 present and 120 absent ones. Find accuracy, precision, recall and the yes-ratio.'),
  card('P4. Request size', 'Base64 turns 3 bytes into 4 characters. How big is a 750 KB photo as base64, and how many fit under a 5 MB request limit?'),
  card('P5. Normalised scoring', 'Write a normaliser (lower case, no punctuation, drop a/an/the) and score four pairs: “The Ring.”/“ring”, “blue”/“Blue”, “top left”/“top-left”, “three”/“3”. Which still fail, and why?'),
  card('Say it out loud', 'In one minute: “How does a model like LLaVA or GPT-4o answer a question about a photo, and how would you test that it isn’t hallucinating?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '09-vision-language-models',
  code,
  factsTitle: 'Vision-language models',
  factsFoot: 'A VLM is a vision encoder, a projector and a language model: picture patches become tokens the LLM reads like words. Train in two stages, alignment then visual instruction tuning, and test for hallucination, blind answering and forgetting. Image tokens drive cost, so resolution is a trade-off.',
  steps: [
  {
    label: 'Anatomy',
    title: 'Encoder, projector, language model',
    kind: 'Concept',
    body: [
      'A <strong>vision-language model</strong> takes a picture and text and answers in text: GPT-4o, Claude, Gemini, LLaVA, Qwen2-VL, Llama 3.2 Vision. Most open models share one design. A <strong>vision encoder</strong> (a ViT, usually from CLIP or SigLIP) cuts the picture into patches and turns each into a vector. A small <strong>projector</strong> maps those vectors into the language model’s token space. The <strong>language model</strong> reads them in front of the text, like extra words.',
      'Image tokens add up fast. With 14 px patches, a 224 × 224 picture is <strong>256 tokens</strong>, 336 × 336 is <strong>576</strong> (LLaVA-1.5), 448 × 448 is 1,024 and 896 × 896 is 4,096. Every one of them costs compute and context, which is why resolution is a design decision.',
      'The toy world: a 6 × 6 picture with up to four coloured shapes, one per corner. Each corner is one 3 × 3 patch, so each picture is 4 image tokens. Questions: what colour is a shape, where is it, is there a given shape, and how many objects there are.',
    ],
    example: { title: 'A VLM, left to right', steps: [
      'Picture → patches → vision encoder.',
      'Patch vectors → projector → image tokens.',
      'Image tokens + question tokens → LLM.',
      'LLM writes the answer token by token.',
    ] },
    note: { title: 'In AI', text: 'Typical sizes: a SigLIP or CLIP ViT-L encoder has about 300–400 million parameters, the projector a few million to tens of millions, the language model billions. Most of the cost is the LLM reading the image tokens.' },
    plain: [
      { term: 'vision encoder', means: 'A network that turns a picture into a set of patch vectors.', everyday: 'Eyes that notice what is in each part of a scene.', ai: 'CLIP or SigLIP ViT.' },
      { term: 'projector', means: 'A small layer that maps picture vectors into the LLM’s token space.', everyday: 'An interpreter between two languages.', ai: 'Linear or 2-layer MLP.' },
    ],
    lines: part(1),
    facts: [
      { label: '224 × 224', value: '256 tokens' },
      { label: '336 × 336', value: '576 tokens', hot: true },
      { label: '896 × 896', value: '4,096 tokens' },
      { label: 'Toy picture', value: '4 tokens' },
    ],
    view: () => row(
      table({ title: '14 px patches', cols: ['image tokens'],
        rows: [['256'], ['576'], ['1,024'], ['4,096']], lead: (i) => ['224 × 224', '336 × 336', '448 × 448', '896 × 896'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_ANATOMY, 'python', 'vlm_anatomy.py'), output(OUT_ANATOMY, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Encoder',
    title: 'A vision encoder trained first, then frozen',
    kind: 'Step',
    body: [
      'The vision encoder is trained before the VLM exists. Real ones are CLIP or SigLIP models trained on hundreds of millions of picture-caption pairs (09 Multimodal AI). Their patch vectors already say what is where, which is the hard part of seeing.',
      'Ours learns to name the contents of each 3 × 3 patch: one of 16 colour-shape pairs or empty. It got <strong>100%</strong> right, with 11,840 parameters. Then it is <strong>frozen</strong>: no later training step changes it.',
      'Freezing is the usual choice because the encoder is already good, training it is expensive, and small VLM datasets can damage it. Some recipes unfreeze it at the end, at a low learning rate, to read fine detail such as small text better.',
    ],
    example: { title: 'Common vision encoders', steps: [
      'CLIP ViT-L/14 (LLaVA-1.5).',
      'SigLIP (PaliGemma, many recent VLMs).',
      'InternViT, larger, trained with the LLM.',
      'Native-resolution ViTs (Qwen2-VL).',
    ] },
    note: { title: 'Interview tip', text: 'If asked why VLMs reuse CLIP-style encoders: contrastive training already aligned the picture features with language, so a small projector is enough to connect them to an LLM.' },
    plain: [
      { term: 'frozen', means: 'Weights that are not updated during training.', everyday: 'A finished part bolted on as is.', ai: 'requires_grad = False.' },
      { term: 'ViT', means: 'Vision Transformer: a transformer over picture patches.', everyday: 'Reading a picture tile by tile.', ai: 'The standard image encoder.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Patch contents right', value: '100%', hot: true },
      { label: 'Encoder size', value: '11,840 parameters' },
      { label: 'Classes', value: '16 pairs + empty' },
      { label: 'After this', value: 'frozen' },
    ],
    view: () => row(
      table({ title: 'pre-trained vision encoder', cols: ['value'],
        rows: [['100.0%'], ['11,840'], ['frozen']], lead: (i) => ['patches named right', 'parameters', 'in the VLM'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_ENCODER, 'python', 'vision_encoder.py'), output(OUT_ENCODER, { title: 'Output', tone: () => 'keep' })),
    ),
  },
  {
    label: 'Stage 1',
    title: 'Stage 1: align pictures with words',
    kind: 'Step',
    body: [
      'The VLM is the frozen encoder, an MLP projector and a decoder-only transformer, our stand-in for the LLM. The picture’s 4 patch vectors become 4 tokens in front of the text, and the model is trained to predict the answer tokens only, with the usual next-token loss.',
      '<strong>Stage 1</strong> trains on captions alone: the prompt is “describe”, the answer lists each corner. LLaVA does this with 558,000 caption pairs and trains only the projector, since its LLM already knows language; ours trains the projector and the small decoder together, because the decoder starts knowing nothing. After stage 1 our model wrote <strong>100%</strong> of captions right.',
      'But it cannot follow instructions. Asked “what colour is the plus?”, it answered “empty green cross”: a caption, not an answer. It scored <strong>0%</strong> on all four question types. Alignment teaches the model to see; it does not teach it to answer.',
    ],
    example: { title: 'Stage 1 in LLaVA', steps: [
      'Data: picture + short caption.',
      'Frozen: vision encoder and LLM.',
      'Trained: projector only.',
      'Goal: image tokens the LLM understands.',
    ] },
    note: { title: 'In AI', text: 'The loss is masked so only the answer counts: the picture tokens and the question are context, not targets. In Hugging Face this is done by setting their labels to −100.' },
    plain: [
      { term: 'alignment (stage 1)', means: 'Teaching the projector to turn picture features into tokens the LLM can use.', everyday: 'Learning which words go with which things.', ai: 'Caption pretraining.' },
      { term: 'answer-only loss', means: 'Computing the loss only on the tokens the model should write.', everyday: 'Marking the answer, not the copied question.', ai: 'labels = −100 elsewhere.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Captions right', value: '100%' },
      { label: 'Questions right', value: '0%', hot: true },
      { label: 'Asked a question, it', value: 'wrote a caption' },
      { label: 'LLaVA stage 1', value: '558k captions' },
    ],
    view: () => row(
      table({ title: 'after stage 1', cols: ['right'],
        rows: [['100%'], ['0%'], ['0%'], ['0%'], ['0%']], lead: (i) => ['describe', 'colour', 'where', 'exists', 'count'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_STAGE1, 'python', 'stage1_alignment.py'), output(OUT_STAGE1, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Stage 2',
    title: 'Stage 2: visual instruction tuning',
    kind: 'Step',
    body: [
      '<strong>Stage 2</strong> trains on questions and answers about pictures, with some captions kept in the mix. LLaVA-1.5 used 665,000 mixed examples: conversations, short-answer VQA, OCR and region questions. The LLM is now trained too, usually fully or with LoRA.',
      'After stage 2 the same model scored <strong>100%</strong> on every question type and still wrote captions right. Asked “what colour is the plus?” on a picture with no plus, it answered “none”, which it only learned from instruction data.',
      'This is the visual version of turning a base LLM into a chat model (08 Fine-Tuning): the knowledge was there after stage 1, and instruction tuning taught the format and the task. Data quality matters more than size here; real datasets mix many task types so the model does not overfit to one.',
    ],
    example: { title: 'What instruction data looks like', steps: [
      '“What colour is the car?” → “Red.”',
      '“Read the sign.” → OCR text.',
      '“Describe the chart.” → a paragraph.',
      'Multi-turn chats about one picture.',
    ] },
    note: { title: 'Interview tip', text: 'Name the two stages and what each trains: stage 1 aligns (projector only, captions), stage 2 instruction-tunes (projector + LLM, mixed Q&A). That is the LLaVA recipe most open VLMs follow.' },
    plain: [
      { term: 'visual instruction tuning', means: 'Training a VLM on instructions and answers about pictures.', everyday: 'Learning to answer exam questions about pictures.', ai: 'LLaVA stage 2.' },
      { term: 'VQA', means: 'Visual question answering: short answers to questions about a picture.', everyday: 'A picture quiz.', ai: 'VQAv2, GQA.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Questions right', value: '100%', hot: true },
      { label: 'Captions right', value: 'still 100%' },
      { label: 'Absent shape', value: 'answers “none”' },
      { label: 'LLaVA-1.5 stage 2', value: '665k examples' },
    ],
    view: () => row(
      table({ title: 'question accuracy', cols: ['stage 1', 'stage 2'],
        rows: [['0%', '100%'], ['0%', '100%'], ['0%', '100%'], ['0%', '100%']], lead: (i) => ['colour', 'where', 'exists', 'count'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_STAGE2, 'python', 'stage2_instructions.py'), output(OUT_STAGE2, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Resampler',
    title: 'Fewer image tokens: projector or resampler',
    kind: 'Step',
    body: [
      'An MLP projector keeps <strong>one token per patch</strong>, so every patch reaches the LLM. A <strong>resampler</strong> (Flamingo’s Perceiver Resampler, BLIP-2’s Q-Former) instead lets K learned query vectors read all the patches through attention and passes on only K tokens, however big the picture.',
      'Trained the same way, the projector with 4 tokens scored <strong>100%</strong> on every question. A resampler with 4 queries dropped to <strong>51%</strong> on “where”, and one with a single query fell to 51% on colour and 39% on where. Counting, which needs no detail, stayed at 95–100%.',
      'Two lessons. Squeezing a picture into few tokens throws detail away. And attention ignores order, so our resampler lost track of which patch was where: we gave the patches no position embedding. Real resamplers add one. Many recent VLMs went back to MLP projectors and save tokens another way, by merging neighbouring patches (2 × 2 → 1 in Qwen2-VL).',
    ],
    example: { title: 'Ways to cut image tokens', steps: [
      'Lower resolution: fewer patches.',
      'Merge 2 × 2 neighbours: 4× fewer.',
      'Resampler: a fixed K queries.',
      'Drop or prune unimportant tokens.',
    ] },
    note: { title: 'Interview tip', text: 'Compare them in one line each: MLP projector, simple and keeps all detail but many tokens; Q-Former or resampler, a fixed small token count but can lose fine detail and position unless designed for it.' },
    plain: [
      { term: 'resampler', means: 'A module where a few learned queries summarise many picture tokens.', everyday: 'A reporter summarising a long meeting in four bullet points.', ai: 'Perceiver Resampler, Q-Former.' },
      { term: 'position embedding', means: 'Extra numbers that tell attention where each token came from.', everyday: 'Seat numbers on concert tickets.', ai: 'Needed for “where” questions.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Projector, 4 tokens', value: '100% on all' },
      { label: 'Resampler, 4 queries', value: 'where 51%' },
      { label: 'Resampler, 1 query', value: 'colour 51%, where 39%' },
      { label: 'Count needs little detail', value: '95–100%', hot: true },
    ],
    view: () => row(
      table({ title: 'same training, different connector', cols: ['colour', 'where', 'exists', 'count'],
        rows: [['100%', '100%', '100%', '100%'], ['95%', '51%', '94%', '95%'], ['51%', '39%', '80%', '100%']], lead: (i) => ['projector, 4', 'resampler, 4', 'resampler, 1'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_RESAMPLER, 'python', 'projector_vs_resampler.py'), output(OUT_RESAMPLER, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Hallucination',
    title: 'Hallucination: saying yes to things that are not there',
    kind: 'Step',
    body: [
      '<strong>Object hallucination</strong> is a VLM describing or confirming something that is not in the picture. <strong>POPE</strong> tests it with yes/no questions, “is there a &lt;object&gt;?”, half about objects that are there and half about ones that are not. A fair model says yes about half the time.',
      'Instruction data built from captions mostly asks about things that <strong>are</strong> there. We trained a second model where 90% of “is there” questions had the answer yes. On clear pictures both models were near perfect. As the pictures got noisier, both made more mistakes, but the biased one said yes to absent objects more: <strong>7.8% vs 4.6%</strong> at noise 0.5 and <strong>15.1% vs 9.7%</strong> at noise 1.0.',
      'That is the pattern in real VLMs: when the picture is unclear, small or unusual, the model falls back on what its training data made likely. Fixes include balanced negative questions in training, higher resolution for small objects, preference tuning against hallucinated answers, and prompts that allow “I can’t tell”.',
    ],
    example: { title: 'Reducing hallucination in an app', steps: [
      'Ask about what is visible, not what “should” be.',
      'Allow and reward “not visible” answers.',
      'Use enough resolution for small details.',
      'Check key facts with OCR or a detector.',
    ] },
    note: { title: 'Interview tip', text: 'Report POPE-style results as accuracy plus the yes-ratio. A model that says yes 80% of the time can look fine on present objects while hallucinating on absent ones.' },
    plain: [
      { term: 'hallucination', means: 'A confident answer not supported by the input.', everyday: 'A witness “remembering” a detail that was never there.', ai: 'Objects, text or numbers made up.' },
      { term: 'POPE', means: 'Polling-based Object Probing Evaluation: yes/no questions about objects.', everyday: 'A line-up of “was this there?” questions.', ai: 'Hallucination benchmark.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Clear pictures', value: '99–100% both' },
      { label: 'Noise 0.5, absent “yes”', value: '4.6% vs 7.8%' },
      { label: 'Noise 1.0, absent “yes”', value: '9.7% vs 15.1%', hot: true },
      { label: 'Biased training', value: '90% yes answers' },
    ],
    view: () => row(
      table({ title: 'yes to absent objects', cols: ['balanced', '90% yes'],
        rows: [['0.0%', '1.2%'], ['4.6%', '7.8%'], ['9.7%', '15.1%']], lead: (i) => ['clear', 'noise 0.5', 'noise 1.0'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_HALLU, 'python', 'hallucination_pope.py'), output(OUT_HALLU, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Blind test',
    title: 'The blind test: is the model really looking?',
    kind: 'Step',
    body: [
      'A VLM can score well while mostly ignoring the picture, answering from the question’s wording. The check is simple: take the picture away and ask again. If accuracy barely drops, the model is not looking.',
      'With the picture our model scored 100% on every type. With a <strong>blank</strong> picture, colour and where fell to 37%: it answered “none”, which was right only when the shape was really absent. It counted 0 objects, right 1% of the time. Shown <strong>another scene’s</strong> picture, it fell to 23–30%, and yes/no to 49%, a coin flip. So it really reads the picture.',
      'Note what a blank picture means to a model: here it looked like an empty scene, so the model answered for an empty scene. Swapping in an unrelated picture is the cleaner test. Real VQA datasets were found to be partly answerable blind (“what colour is the banana?”), which is why VQAv2 pairs similar questions with different pictures and answers.',
    ],
    example: { title: 'Blind tests to run', steps: [
      'No picture: text-only answers.',
      'Another picture: swapped inputs.',
      'Cropped picture: hide the key region.',
      'Compare each with the full result.',
    ] },
    note: { title: 'In AI', text: 'Run the same test on a product prompt: if a receipt reader gives the same total with a blank image, the prompt or examples are leaking the answer, and real receipts will fail.' },
    plain: [
      { term: 'language prior', means: 'What a model guesses from the words alone.', everyday: 'Guessing bananas are yellow without looking.', ai: 'A shortcut that hides blindness.' },
      { term: 'ablation', means: 'Removing one input or part to see how much it matters.', everyday: 'Cooking without salt to see what it adds.', ai: 'Blind and swapped tests.' },
    ],
    lines: part(7),
    facts: [
      { label: 'With the picture', value: '100% on all' },
      { label: 'Blank picture', value: 'colour 37%, count 1%' },
      { label: 'Another scene', value: '23–30%, yes/no 49%', hot: true },
      { label: 'Verdict', value: 'it really looks' },
    ],
    view: () => row(
      table({ title: 'same questions', cols: ['colour', 'where', 'exists', 'count'],
        rows: [['100%', '100%', '100%', '100%'], ['37%', '37%', '49%', '1%'], ['23%', '24%', '49%', '30%']], lead: (i) => ['with picture', 'blank picture', 'another scene'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_BLIND, 'python', 'blind_test.py'), output(OUT_BLIND, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Scoring',
    title: 'Scoring free-text answers',
    kind: 'Step',
    body: [
      'A VLM answers in free text, so “is the answer right?” is harder than it looks. On eight sample answers, <strong>exact match</strong> gave 25%: “Red.” and “Yes” failed only on a full stop and a capital. <strong>Normalising</strong> first (lower case, no punctuation, drop a/an/the, number words to digits) gave 50%.',
      'Checking whether the gold word appears in the answer gave <strong>88%</strong>, catching “There are two objects.” and “No, there is not.”, but that check is too kind on long answers that mention several options. That is why benchmarks prefer <strong>multiple choice</strong> (MMMU, MMBench), short-answer formats with normalisation (VQAv2, DocVQA, ChartQA), or an <strong>LLM judge</strong> with a rubric for long answers.',
      'Know the main benchmarks by what they test: MMMU for college-level reasoning over charts and diagrams, DocVQA and OCRBench for reading documents, ChartQA for charts, POPE for object hallucination, MMBench and MME for broad skills. For your own app, build a small test set of real pictures and questions and score it the same way every time.',
    ],
    example: { title: 'Building a VLM test set', steps: [
      '50–200 real pictures from your use case.',
      'Questions with short, checkable answers.',
      'A fixed normaliser or multiple choice.',
      'Re-run on every model or prompt change.',
    ] },
    note: { title: 'In AI', text: 'Ask the model for a fixed format in the prompt (“Answer with one word.” or JSON) and your scoring gets much simpler. Structured output is as useful for VLMs as for text LLMs.' },
    plain: [
      { term: 'exact match', means: 'The answer must equal the gold answer character for character.', everyday: 'A strict spelling test.', ai: 'Simple but harsh.' },
      { term: 'LLM judge', means: 'A language model grading answers against a rubric.', everyday: 'A teacher marking an essay.', ai: 'For long answers.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Exact match', value: '25%' },
      { label: 'Normalised', value: '50%', hot: true },
      { label: 'Gold word found', value: '88% (too kind)' },
      { label: 'Hallucination benchmark', value: 'POPE' },
    ],
    view: () => row(
      table({ title: 'same 8 answers, three scorers', cols: ['score'],
        rows: [['25%'], ['50%'], ['88%']], lead: (i) => ['exact match', 'normalised match', 'gold word found'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SCORING, 'python', 'scoring_answers.py'), output(OUT_SCORING, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'API',
    title: 'Sending a picture to a hosted VLM',
    kind: 'Step',
    body: [
      'In an app you will mostly call a hosted VLM. The picture goes into the message next to the text, usually as <strong>base64</strong> text inside the JSON (or as a URL or an uploaded file ID). Base64 makes data about a third bigger: the 227-byte toy PNG became <strong>304 characters</strong> (1.34×).',
      'The two common message shapes differ in names, not ideas. Anthropic’s Messages API takes a content block of type <code>image</code> with a <code>source</code> holding the media type and data. OpenAI’s Chat API takes a block of type <code>image_url</code> holding a data URL. Both put the picture and the question as separate blocks in one user message. No request is sent here; the code only builds the JSON.',
      'Practical rules: resize before upload (09 Multimodal AI showed the token savings), check the provider’s size and count limits, put the picture before the question, ask for a fixed answer format, and never send pictures with personal data the user did not agree to share.',
    ],
    example: { title: 'A picture request from Node', steps: [
      'Read and resize the upload (sharp).',
      'Base64-encode the buffer.',
      'One user message: image block + text block.',
      'Ask for JSON; validate it before use.',
    ] },
    note: { title: 'Interview tip', text: 'Be ready to say what affects VLM cost and latency: picture size (tokens), number of pictures, output length, and whether the same picture is resent each turn. Caching or describing a picture once can save a lot in long chats.' },
    plain: [
      { term: 'base64', means: 'A way to write any bytes as plain text characters.', everyday: 'Spelling out a photo in letters so it fits in a text message.', ai: '4 characters per 3 bytes.' },
      { term: 'data URL', means: 'A URL that holds the file itself: data:image/png;base64,....', everyday: 'An envelope with the photo inside instead of an address.', ai: 'OpenAI image_url.' },
    ],
    lines: part(9),
    facts: [
      { label: 'PNG', value: '227 bytes' },
      { label: 'As base64', value: '304 characters (1.34×)', hot: true },
      { label: 'Anthropic block', value: 'type image, source' },
      { label: 'OpenAI block', value: 'type image_url' },
    ],
    view: () => row(
      table({ title: 'the same picture and question', cols: ['JSON size', 'picture block'],
        rows: [['497', 'image + source'], ['480', 'image_url (data URL)']], lead: (i) => ['Anthropic Messages', 'OpenAI Chat'][i], rowTone: () => '' }),
      col(codeBox(PY_API, 'python', 'vlm_request.py'), output(OUT_API, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Fine-tune',
    title: 'Fine-tuning a VLM without forgetting',
    kind: 'Step',
    body: [
      'A new task: “how many &lt;colour&gt; objects?” The model had never seen it and scored <strong>9%</strong>. With the vision encoder frozen, we fine-tuned for 600 steps in three ways.',
      'Training only the <strong>projector</strong> reached 89% on the new task. Training the <strong>projector and the LLM</strong> reached 100%. But both <strong>forgot</strong> the old tasks: colour, where and yes/no fell to 37–55%. This is catastrophic forgetting, and changing only the projector was enough to cause it, because every old answer depends on the image tokens it makes.',
      'The fix is cheap: <strong>mix old data in</strong>. With half of each batch replaying the old questions, the model reached 100% on the new task and kept <strong>100%</strong> on every old one. In practice: freeze the vision encoder, use LoRA on the LLM, train the projector, mix general instruction data with yours, and re-run your old test set after training.',
    ],
    example: { title: 'A safe VLM fine-tune', steps: [
      'Freeze the vision encoder.',
      'LoRA on the LLM, train the projector.',
      'Mix in general instruction data.',
      'Test new and old tasks after training.',
    ] },
    note: { title: 'In AI', text: 'Before fine-tuning at all, try prompting with a few example pictures and answers, or a bigger model: fine-tuning pays off when the task is narrow, frequent and needs a format or skill that prompting cannot get reliably.' },
    plain: [
      { term: 'catastrophic forgetting', means: 'Losing old skills when trained only on a new task.', everyday: 'Forgetting French after a summer of only Spanish.', ai: 'Fixed by replaying old data.' },
      { term: 'replay', means: 'Mixing old training examples into new training.', everyday: 'Revising old chapters while learning new ones.', ai: 'Data mixing.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Before', value: 'new task 9%' },
      { label: 'Projector only', value: '89%, old tasks forgotten' },
      { label: 'Projector + LLM', value: '100%, old tasks forgotten' },
      { label: 'With old data mixed in', value: '100% new and old', hot: true },
    ],
    view: () => row(
      col(
        table({ title: '600 fine-tuning steps', cols: ['new task', 'old colour', 'old where'],
          rows: [['89%', '37%', '37%'], ['100%', '49%', '43%'], ['100%', '100%', '100%']], lead: (i) => ['projector only', 'projector + LLM', '+ old data mixed'][i], rowTone: (i) => (i === 2 ? 'keep' : 'drop') }),
        callout('A VLM is a frozen vision encoder, a projector and an LLM, trained to align and then to follow instructions. Test it for hallucination and blind answering, watch the image-token count, and mix old data in when you fine-tune.', 'hot'),
      ),
      col(codeBox(PY_FINETUNE, 'python', 'finetune_vlm.py'), output(OUT_FINETUNE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 || i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about vision-language models',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 4 and 6 come up most: the encoder-projector-LLM design, the two training stages, projector versus Q-Former, and hallucination. Be ready to count image tokens for a given resolution and patch size.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to product choices: which hosted or open VLM to use, how to send and resize pictures, how to get structured output, how to build a small test set with blind and hallucination checks, and when fine-tuning beats prompting.' },
    view: () => row(col(...VLM_QA.slice(0, 5)), col(...VLM_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is image tokens; 2 is tiling; 3 is POPE metrics; 4 is request size; 5 is answer scoring.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a receipt or screenshot reader: send 30 of your own pictures to a hosted VLM with a JSON schema in the prompt, score the fields against answers you write by hand, then run the blind test (blank picture) and a hallucination check (ask about fields that are not on the receipt). Compare two models and two picture sizes on accuracy, cost and latency.' },
    lines: part(11),
    view: () => row(
      col(...VLM_PRACTICE_CARDS),
      col(
        codeBox(VLM_PY_PRACTICE, 'python', 'practice.py'),
        output(VLM_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
