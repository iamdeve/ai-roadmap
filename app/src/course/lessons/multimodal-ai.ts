// 09 · Multimodal AI: models that work across text, pictures and audio, each
// idea run for real on small data. Turning every modality into tokens,
// early, middle and late fusion, contrastive learning (CLIP) and where it
// fails, zero-shot classification and linear probes, the InfoNCE knobs
// (temperature and batch size), multimodal search, cross-attention, missing
// modalities and modality dropout, cascades versus end-to-end models, and
// what pictures and audio cost in tokens. 09 Vision-Language Models goes
// deeper into models that read images and answer in text.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// NumPy 2.5 on a 4-core CPU (run, not typed). The data is made in code:
// 6 x 6 pictures of coloured shapes with captions such as "red plus
// top-left", and short tones standing in for speech, so nothing is
// downloaded and every model trains in under a minute. Token prices in the
// last part are typical published figures, not one provider's. Timings vary
// by run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TOKENS = String.raw`# Multimodal AI: models that take in (or give out) more than one kind of data. The first step is always
# the same: turn every modality into a sequence of vectors. Toy world, made in code: a 6 x 6 RGB picture
# with a coloured shape in one corner, and a caption like "red plus top-left".
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
COLOURS = {'red': (1, 0, 0), 'green': (0, 1, 0), 'blue': (0, 0, 1), 'yellow': (1, 1, 0)}
SHAPES = {'plus': [[0, 1, 0], [1, 1, 1], [0, 1, 0]], 'ring': [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
          'cross': [[1, 0, 1], [0, 1, 0], [1, 0, 1]], 'bar': [[0, 0, 0], [1, 1, 1], [0, 0, 0]]}
PLACES = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
WORDS = list(COLOURS) + list(SHAPES) + PLACES; W2I = {w: i for i, w in enumerate(WORDS)}
C_T = torch.tensor(list(COLOURS.values()), dtype=torch.float); S_T = torch.tensor(list(SHAPES.values()), dtype=torch.float)
def draw(c, s, p, img=None):                         # put shape s in colour c at corner p
    img = torch.zeros(3, 6, 6) if img is None else img; r, k = 3 * (p // 2), 3 * (p % 2)
    img[:, r:r + 3, k:k + 3] = C_T[c][:, None, None] * S_T[s]; return img
def batch(n, g, combos=None):                         # n pictures, their captions and their (c, s, p) labels
    if combos is None: lab = torch.stack([torch.randint(4, (n,), generator=g) for _ in range(3)], 1)
    else: lab = combos[torch.randint(len(combos), (n,), generator=g)]
    imgs = torch.stack([draw(*l.tolist()) for l in lab]) + 0.1 * torch.randn(n, 3, 6, 6, generator=g)
    caps = torch.stack([lab[:, 0], 4 + lab[:, 1], 8 + lab[:, 2]], 1)     # word ids: colour, shape, place
    return imgs, caps, lab
g = torch.Generator().manual_seed(1); imgs, caps, lab = batch(4, g)
for i in range(2): print(f'picture {i}: tensor {tuple(imgs[i].shape)}, caption "{" ".join(WORDS[w] for w in caps[i])}" -> ids {caps[i].tolist()}')
# Every modality becomes a sequence of vectors of the same width d, so one transformer can read them all.
d = 32
patches = imgs.unfold(2, 3, 3).unfold(3, 3, 3).permute(0, 2, 3, 1, 4, 5).reshape(4, 4, 27)   # 4 patches of 3x3x3
img_tokens = nn.Linear(27, d)(patches); txt_tokens = nn.Embedding(len(WORDS), d)(caps)
wave = torch.randn(4, 16000)                          # 1 s of audio at 16 kHz
frames = wave.unfold(1, 400, 320)                     # 25 ms windows every 20 ms
aud_tokens = nn.Linear(400, d)(frames)
for name, t in (('image', img_tokens), ('text', txt_tokens), ('audio', aud_tokens)):
    print(f'{name:<5} -> {tuple(t.shape)}  (batch, tokens, width {d})')
seq = torch.cat([img_tokens, txt_tokens, aud_tokens], 1); print(f'one joint sequence: {tuple(seq.shape)}')`;
const OUT_TOKENS = String.raw`picture 0: tensor (3, 6, 6), caption "green bar bottom-right" -> ids [1, 7, 11]
picture 1: tensor (3, 6, 6), caption "yellow ring top-left" -> ids [3, 5, 8]
image -> (4, 4, 32)  (batch, tokens, width 32)
text  -> (4, 3, 32)  (batch, tokens, width 32)
audio -> (4, 49, 32)  (batch, tokens, width 32)
one joint sequence: (4, 56, 32)`;
const PY_FUSION = String.raw`# Fusion: where do the modalities meet? Task: "does this caption match this picture?" Half the captions
# are true; in the other half one word is swapped. Neither input alone can answer, only the pair can.
def pairs(n, g):
    imgs, caps, lab = batch(n, g); y = (torch.rand(n, generator=g) < 0.5).long(); caps = caps.clone()
    slot = torch.randint(3, (n,), generator=g); shift = torch.randint(1, 4, (n,), generator=g)
    wrong = 4 * slot + (caps[torch.arange(n), slot] - 4 * slot + shift) % 4
    caps[torch.arange(n), slot] = torch.where(y == 1, caps[torch.arange(n), slot], wrong)
    return imgs.flatten(1), F.one_hot(caps, len(WORDS)).sum(1).float(), y
def mlp(i, o, h=128): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
class Late(nn.Module):          # each modality decides alone; the two votes are averaged
    def __init__(s): super().__init__(); s.a, s.b = mlp(108, 2), mlp(12, 2)
    def forward(s, x, t): return (s.a(x) + s.b(t)) / 2
class Early(nn.Module):         # raw inputs glued together at the start
    def __init__(s): super().__init__(); s.m = mlp(120, 2)
    def forward(s, x, t): return s.m(torch.cat([x, t], 1))
class Middle(nn.Module):        # each modality encoded first, then the codes are joined
    def __init__(s): super().__init__(); s.a, s.b, s.m = mlp(108, 32), mlp(12, 32), mlp(64, 2)
    def forward(s, x, t): return s.m(torch.cat([s.a(x), s.b(t)], 1))
def fit(model, make, steps=3000, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(model.parameters(), 1e-3); g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        *inp, y = make(256, g); loss = F.cross_entropy(model(*inp), y); opt.zero_grad(); loss.backward(); opt.step()
    return model
test = pairs(4000, torch.Generator().manual_seed(99))
for name, M in (('late fusion (vote)', Late), ('early fusion (concat raw)', Early), ('middle fusion (concat codes)', Middle)):
    t0 = time.time(); m = fit(M(), pairs)
    with torch.no_grad(): acc = (m(*test[:2]).argmax(1) == test[2]).float().mean()
    print(f'{name:<29} match accuracy {acc:6.1%}  ({time.time() - t0:.0f} s)')`;
const OUT_FUSION = String.raw`late fusion (vote)            match accuracy  49.1%  (20 s)
early fusion (concat raw)     match accuracy  99.9%  (15 s)
middle fusion (concat codes)  match accuracy 100.0%  (22 s)`;
const PY_CLIP = String.raw`# Contrastive learning (CLIP, 2021): two encoders, one per modality, trained so a picture and its own
# caption get similar vectors and every other pairing in the batch gets dissimilar ones (InfoNCE loss).
# 16 of the 64 colour-shape-place combinations are never shown in training, to test zero-shot transfer.
ALL = torch.tensor([[c, s, p] for c in range(4) for s in range(4) for p in range(4)])
held = (ALL.sum(1) % 4 == 0); SEEN, UNSEEN = ALL[~held], ALL[held]
def caption_ids(lab): return torch.stack([lab[:, 0], 4 + lab[:, 1], 8 + lab[:, 2]], 1)
class Clip(nn.Module):
    def __init__(s, d=64, temp=0.07, learn=True):
        super().__init__(); s.img = mlp(108, d, 256); s.emb = nn.Embedding(len(WORDS), 64); s.txt = mlp(64, d, 256)
        s.logit_scale = nn.Parameter(torch.tensor(math.log(1 / temp)), requires_grad=learn)
    def enc_img(s, x): return F.normalize(s.img(x.flatten(1)), dim=-1)
    def enc_txt(s, ids): return F.normalize(s.txt(s.emb(ids).sum(1)), dim=-1)          # bag of words
    def loss(s, x, ids):
        logits = s.logit_scale.exp().clamp(max=100) * s.enc_img(x) @ s.enc_txt(ids).T
        y = torch.arange(len(x)); return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
def train_clip(steps=3000, bs=128, seed=0, **kw):
    torch.manual_seed(seed); m = Clip(**kw); opt = torch.optim.Adam(m.parameters(), 1e-3); g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, ids, _ = batch(bs, g, SEEN); l = m.loss(x, ids); opt.zero_grad(); l.backward(); opt.step()
    return m
def recall(m, combos, n=2000, seed=5):                 # picture -> which of all 64 captions is closest?
    x, _, lab = batch(n, torch.Generator().manual_seed(seed), combos)
    with torch.no_grad(): best = (m.enc_img(x) @ m.enc_txt(caption_ids(ALL)).T).argmax(1)
    return (ALL[best] == lab).all(1).float().mean().item()
print(f'untrained encoders: picture -> right caption out of 64: {recall(Clip(), SEEN):.1%} (chance 1.6%)')
t0 = time.time(); clip = train_clip(); print(f'trained in {time.time() - t0:.0f} s; temperature learned {1 / clip.logit_scale.exp():.3f}')
print(f'seen combinations   : {recall(clip, SEEN):.1%}')
print(f'unseen combinations : {recall(clip, UNSEEN):.1%}  (never paired in training)')
def per_part(m, combos):                              # which parts of the caption came out right?
    x, _, lab = batch(2000, torch.Generator().manual_seed(5), combos)
    with torch.no_grad(): best = ALL[(m.enc_img(x) @ m.enc_txt(caption_ids(ALL)).T).argmax(1)]
    return ', '.join(f'{n} {(best[:, k] == lab[:, k]).float().mean():.0%}' for k, n in enumerate(('colour', 'shape', 'place')))
print(f'unseen, part by part: {per_part(clip, UNSEEN)}')`;
const OUT_CLIP = String.raw`untrained encoders: picture -> right caption out of 64: 1.6% (chance 1.6%)
trained in 18 s; temperature learned 0.061
seen combinations   : 100.0%
unseen combinations : 15.8%  (never paired in training)
unseen, part by part: colour 74%, shape 42%, place 100%`;
const PY_ZERO = String.raw`# Zero-shot classification: no classifier is trained. Write the class names as text, embed them, and pick
# the closest one. A single word is a short, unusual "prompt"; averaging over many full captions that
# contain the word (prompt ensembling, as in the CLIP paper) matches how the text encoder was trained.
x, _, lab = batch(3000, torch.Generator().manual_seed(6))
with torch.no_grad():
    zi = clip.enc_img(x)
    for k, (name, first) in enumerate((('colour', 0), ('shape', 4), ('place', 8))):
        single = clip.enc_txt(torch.arange(first, first + 4)[:, None])
        ens = torch.stack([clip.enc_txt(caption_ids(ALL[ALL[:, k] == v])).mean(0) for v in range(4)])
        a1 = ((zi @ single.T).argmax(1) == lab[:, k]).float().mean(); a2 = ((zi @ F.normalize(ens, dim=-1).T).argmax(1) == lab[:, k]).float().mean()
        print(f'zero-shot {name:<6}: one-word prompt {a1:6.1%} | ensemble of captions {a2:6.1%}')
# Linear probe: freeze the picture encoder and train only a linear layer on a few labelled examples.
for per_class in (1, 4, 16):
    xs, _, ls = batch(4000, torch.Generator().manual_seed(7)); idx = torch.cat([torch.where(ls[:, 1] == v)[0][:per_class] for v in range(4)])
    with torch.no_grad(): feats = clip.enc_img(xs[idx])
    probe = nn.Linear(64, 4); opt = torch.optim.Adam(probe.parameters(), 1e-2)
    for _ in range(300): l = F.cross_entropy(probe(feats), ls[idx, 1]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): acc = (probe(zi).argmax(1) == lab[:, 1]).float().mean()
    print(f'linear probe on shape, {per_class:>2} labelled pictures per class: {acc:6.1%}')`;
const OUT_ZERO = String.raw`zero-shot colour: one-word prompt  92.6% | ensemble of captions  94.5%
zero-shot shape : one-word prompt  85.7% | ensemble of captions  89.1%
zero-shot place : one-word prompt  97.2% | ensemble of captions  99.4%
linear probe on shape,  1 labelled pictures per class:  43.0%
linear probe on shape,  4 labelled pictures per class:  78.4%
linear probe on shape, 16 labelled pictures per class:  83.8%`;
const PY_KNOBS = String.raw`# Inside the InfoNCE loss: each picture must pick its own caption out of the whole batch, a classification
# over N options. Two knobs: the temperature (how sharply the softmax picks) and the batch size N.
sims = torch.tensor([0.90, 0.80, 0.30, 0.10])         # cosine to the right caption first, then 3 wrong ones
for T in (1.0, 0.07, 0.01):
    p = F.softmax(sims / T, 0); print(f'temperature {T:<4}: probability on the right caption {p[0]:.2f}, loss {-p[0].log():.3f}')
print(f'learned temperature in our model: {1 / clip.logit_scale.exp():.3f} (CLIP starts at 0.07; its scale is capped at 100, so 0.01)')
for n in (8, 128, 32768):
    print(f'batch of {n:>6}: loss of a model that guesses = log(N) = {math.log(n):.2f}; negatives per picture {n - 1:,}')`;
const OUT_KNOBS = String.raw`temperature 1.0 : probability on the right caption 0.34, loss 1.066
temperature 0.07: probability on the right caption 0.81, loss 0.215
temperature 0.01: probability on the right caption 1.00, loss 0.000
learned temperature in our model: 0.061 (CLIP starts at 0.07; its scale is capped at 100, so 0.01)
batch of      8: loss of a model that guesses = log(N) = 2.08; negatives per picture 7
batch of    128: loss of a model that guesses = log(N) = 4.85; negatives per picture 127
batch of  32768: loss of a model that guesses = log(N) = 10.40; negatives per picture 32,767`;
const PY_SEARCH = String.raw`# Multimodal search: embed every picture once, store the unit vectors, and search by text or by picture
# with one matrix multiply (cosine similarity). A hit is a picture of the same colour, shape and place.
gal_x, _, gal_lab = batch(3000, torch.Generator().manual_seed(9))
with torch.no_grad(): index = clip.enc_img(gal_x)                         # 3,000 x 64 unit vectors
q_lab = ALL[torch.randint(64, (500,), generator=torch.Generator().manual_seed(10))]
qx = torch.stack([draw(*l.tolist()) for l in q_lab]) + 0.1 * torch.randn(500, 3, 6, 6, generator=torch.Generator().manual_seed(11))
def hit_rate(q, k):
    top = (q @ index.T).topk(k, dim=1).indices; same = (gal_lab[top] == q_lab[:, None]).all(-1)
    return same[:, 0].float().mean().item(), same.float().mean().item()
with torch.no_grad():
    for name, q in (('text -> picture', clip.enc_txt(caption_ids(q_lab))), ('picture -> picture', clip.enc_img(qx))):
        t0 = time.perf_counter(); top1, prec5 = hit_rate(q, 5); ms = 1000 * (time.perf_counter() - t0) / 500
        print(f'{name:<18}: top result right {top1:6.1%}, right among top 5 {prec5:6.1%}, {ms:.3f} ms per query')
    u = held[(q_lab[:, 0] * 16 + q_lab[:, 1] * 4 + q_lab[:, 2])]          # was this combination held out?
    top = (clip.enc_txt(caption_ids(q_lab)) @ index.T).argmax(1); ok = (gal_lab[top] == q_lab).all(1).float()
    print(f'text -> picture, top result right: seen combinations {ok[~u].mean():.1%}, unseen {ok[u].mean():.1%}')`;
const OUT_SEARCH = String.raw`text -> picture   : top result right  91.0%, right among top 5  90.6%, 0.007 ms per query
picture -> picture: top result right 100.0%, right among top 5 100.0%, 0.004 ms per query
text -> picture, top result right: seen combinations 100.0%, unseen 64.6%`;
const PY_ATTN = String.raw`# Cross-attention: let the question choose which parts of the picture to read. Now every picture has 4
# objects, one in each corner, with 4 different shapes. Question: "what colour is the <shape>?"
def scenes(n, g):
    shp = torch.stack([torch.randperm(4, generator=g) for _ in range(n)]); col = torch.randint(4, (n, 4), generator=g)
    imgs = torch.zeros(n, 3, 6, 6)
    for i in range(n):
        for p in range(4): draw(col[i, p], shp[i, p], p, imgs[i])
    imgs += 0.1 * torch.randn(n, 3, 6, 6, generator=g); q = torch.randint(4, (n,), generator=g)
    where = (shp == q[:, None]).float().argmax(1); return imgs, q, col[torch.arange(n), where], where
def to_patches(x): return x.unfold(2, 3, 3).unfold(3, 3, 3).permute(0, 2, 3, 1, 4, 5).reshape(len(x), 4, 27)
class Pool(nn.Module):          # squeeze the picture into ONE vector first, then look at the question
    def __init__(s, d=32):
        super().__init__(); s.p = mlp(27, d, 64); s.pos = nn.Parameter(torch.randn(4, d) * 0.1); s.q = nn.Embedding(4, d); s.out = mlp(2 * d, 4)
    def forward(s, x, q): return s.out(torch.cat([(s.p(to_patches(x)) + s.pos).mean(1), s.q(q)], 1)), None
class Cross(nn.Module):         # the question is a query; the picture patches are keys and values
    def __init__(s, d=32):
        super().__init__(); s.p = mlp(27, d, 64); s.pos = nn.Parameter(torch.randn(4, d) * 0.1); s.q = nn.Embedding(4, d)
        s.k, s.v, s.out = nn.Linear(d, d), nn.Linear(d, d), mlp(d, 4)
    def forward(s, x, q):
        h = s.p(to_patches(x)) + s.pos; att = F.softmax((s.q(q)[:, None] * s.k(h)).sum(-1) / math.sqrt(h.shape[-1]), 1)
        return s.out((att[..., None] * s.v(h)).sum(1)), att
test7 = scenes(3000, torch.Generator().manual_seed(12))
for name, M in (('pool, then answer', Pool), ('cross-attention', Cross)):
    torch.manual_seed(0); m = M(); opt = torch.optim.Adam(m.parameters(), 1e-3); g = torch.Generator().manual_seed(0); t0 = time.time()
    for step in range(1, 3001):
        x, q, y, _ = scenes(256, g); loss = F.cross_entropy(m(x, q)[0], y); opt.zero_grad(); loss.backward(); opt.step()
        if step in (500, 3000):
            with torch.no_grad(): out, att = m(test7[0], test7[1])
            extra = '' if att is None else f', attention on the right corner {att[torch.arange(3000), test7[3]].mean():.0%}'
            print(f'{name:<18} after {step:>4} steps: colour right {(out.argmax(1) == test7[2]).float().mean():6.1%}{extra}')`;
const OUT_ATTN = String.raw`pool, then answer  after  500 steps: colour right  96.1%
pool, then answer  after 3000 steps: colour right 100.0%
cross-attention    after  500 steps: colour right 100.0%, attention on the right corner 89%
cross-attention    after 3000 steps: colour right 100.0%, attention on the right corner 91%`;
const PY_MISSING = String.raw`# Missing modalities. Task: name the shape, given the picture AND the caption. The caption says it
# plainly, so a model trained with both always present leans on the caption. Then the caption is missing.
def shape_task(n, g):
    imgs, caps, lab = batch(n, g); return imgs.flatten(1), F.one_hot(caps, len(WORDS)).sum(1).float(), lab[:, 1]
class Fuse(nn.Module):
    def __init__(s, drop=0.0): super().__init__(); s.a, s.b, s.m, s.drop = mlp(108, 32), mlp(12, 32), mlp(64, 4), drop
    def forward(s, x, t):
        if s.training and s.drop:                      # modality dropout: hide one input at random
            r = torch.rand(len(x)); x = x * (r >= s.drop)[:, None]; t = t * ((r < s.drop) | (r >= 2 * s.drop))[:, None]
        return s.m(torch.cat([s.a(x), s.b(t)], 1))
tx, tt, ty = shape_task(3000, torch.Generator().manual_seed(13))
for name, drop in (('trained with both always', 0.0), ('trained with modality dropout', 0.25)):
    m = fit(Fuse(drop), shape_task, steps=2000); m.eval(); res = []
    with torch.no_grad():
        for x, t in ((tx, tt), (tx, torch.zeros_like(tt)), (torch.zeros_like(tx), tt)):
            res.append(f'{(m(x, t).argmax(1) == ty).float().mean():6.1%}')
    print(f'{name:<30} both {res[0]} | caption missing {res[1]} | picture missing {res[2]}')`;
const OUT_MISSING = String.raw`trained with both always       both 100.0% | caption missing  75.2% | picture missing  96.7%
trained with modality dropout  both 100.0% | caption missing 100.0% | picture missing 100.0%`;
const PY_CASCADE = String.raw`# Cascade or end to end? A voice assistant can transcribe speech to text and hand the text to a text model
# (a cascade), or one model can hear the audio itself. Toy speech: the pitch says the word, the loudness
# says the tone. Task: is it sarcastic? (a positive word said in a falling, flat tone, or the reverse)
SAY = ['great', 'lovely', 'awful', 'terrible']; POSITIVE = torch.tensor([1, 1, 0, 0])
def speech(n, g):
    w = torch.randint(4, (n,), generator=g); tone = torch.randint(2, (n,), generator=g)      # 1 = rising, warm
    t = torch.arange(1600) / 16000; f = (300 + 100 * w)[:, None]                               # 0.1 s at 16 kHz
    env = torch.where(tone[:, None] == 1, torch.linspace(0.3, 1, 1600), torch.linspace(1, 0.3, 1600))
    wave = env * torch.sin(2 * math.pi * f * t) + 0.05 * torch.randn(n, 1600, generator=g)
    sarcastic = (POSITIVE[w] != tone).long(); return wave, w, sarcastic
def features(wave): return torch.cat([torch.fft.rfft(wave).abs()[:, 25:65] / 100, wave.abs().unfold(1, 400, 400).mean(-1)], 1)
def asr(wave): return features(wave)[:, :40].argmax(1).div(10, rounding_mode='floor').clamp(max=3)   # pitch -> word
wv, wd, ys = speech(3000, torch.Generator().manual_seed(14))
print(f'speech-to-text step: word right {(asr(wv) == wd).float().mean():.1%}')
text_only = mlp(4, 2); e2e = mlp(44, 2)
for name, m, inp in (('cascade: transcript -> text model', text_only, lambda w: F.one_hot(asr(w), 4).float()),
                     ('end to end: model hears the audio', e2e, features)):
    opt = torch.optim.Adam(m.parameters(), 1e-3); g = torch.Generator().manual_seed(0)
    for _ in range(1500):
        w, _, y = speech(256, g); loss = F.cross_entropy(m(inp(w)), y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): print(f'{name:<34}: sarcasm right {(m(inp(wv)).argmax(1) == ys).float().mean():6.1%}')`;
const OUT_CASCADE = String.raw`speech-to-text step: word right 100.0%
cascade: transcript -> text model : sarcasm right  48.7%
end to end: model hears the audio : sarcasm right 100.0%`;
const PY_COST = String.raw`# What multimodal inputs cost. Every picture, page or second of audio becomes tokens in the context, and
# you pay for them like text. Typical published figures (check your own model's docs, they change):
IMG_TILE = 512; PER_TILE = 170; BASE = 85              # a tiled vision API: tokens per 512 px tile + a base
def image_tokens(w, h):
    tiles = math.ceil(w / IMG_TILE) * math.ceil(h / IMG_TILE); return BASE + PER_TILE * tiles
AUDIO_PER_S = 25                                       # a speech encoder often gives ~25 tokens per second
for name, toks in (('one 512 x 512 picture', image_tokens(512, 512)), ('one 1024 x 768 photo', image_tokens(1024, 768)),
                   ('one 2048 x 1536 photo', image_tokens(2048, 1536)), ('a 10-page PDF as page images', 10 * image_tokens(1024, 1324)),
                   ('one minute of audio', 60 * AUDIO_PER_S), ('a 300-word prompt', 400)):
    print(f'{name:<30} {toks:>6,} tokens')
shrink = image_tokens(2048, 1536) / image_tokens(1024, 768)
print(f'resizing the 2048 x 1536 photo to 1024 x 768 before upload saves {1 - 1 / shrink:.0%} of its tokens')`;
const OUT_COST = String.raw`one 512 x 512 picture             255 tokens
one 1024 x 768 photo              765 tokens
one 2048 x 1536 photo           2,125 tokens
a 10-page PDF as page images   11,050 tokens
one minute of audio             1,500 tokens
a 300-word prompt                 400 tokens
resizing the 2048 x 1536 photo to 1024 x 768 before upload saves 64% of its tokens`;
const MMA_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Image tokens from patches: a ViT cuts the picture into square patches, one token each
for side, patch in ((224, 16), (224, 14), (336, 14)):
    n = (side // patch) ** 2
    print(f'P1 {side} x {side} picture, {patch} px patches: {side // patch} x {side // patch} = {n} tokens')

# P2. Softmax with a temperature: cosine to the right caption 0.9, to three wrong ones 0.8, 0.3, 0.1
e = 2.718281828459045; sims = [0.9, 0.8, 0.3, 0.1]
for T in (1.0, 0.1):
    w = [e ** (s / T) for s in sims]
    print(f'P2 temperature {T}: probability on the right caption {w[0] / sum(w):.2f}')

# P3. Cost of photos in a tiled vision API: 85 base tokens + 170 per 512 px tile, $3 per million input tokens
def tiles(w, h): return -(-w // 512) * -(-h // 512)
for w, h in ((1600, 1200), (800, 600)):
    tok = 85 + 170 * tiles(w, h)
    print(f'P3 {w} x {h}: {tiles(w, h)} tiles, {tok} tokens; 1,000 photos {tok * 1000:,} tokens = {tok * 1000 * 3 / 1e6:.2f} dollars')

# P4. Audio in the context: 25 tokens per second of speech
mins = 30; tok = mins * 60 * 25
print(f'P4 a {mins}-minute call = {tok:,} tokens; fits a 128,000-token context {128000 // tok} times')

# P5. Search quality: the rank of the right picture for 8 text queries
ranks = [1, 3, 1, 7, 2, 1, 12, 1]
r1 = sum(r <= 1 for r in ranks) / len(ranks); r5 = sum(r <= 5 for r in ranks) / len(ranks); mrr = sum(1 / r for r in ranks) / len(ranks)
print(f'P5 recall@1 {r1:.0%}, recall@5 {r5:.0%}, MRR {mrr:.3f}')`;
const MMA_OUT_PRACTICE = String.raw`P1 224 x 224 picture, 16 px patches: 14 x 14 = 196 tokens
P1 224 x 224 picture, 14 px patches: 16 x 16 = 256 tokens
P1 336 x 336 picture, 14 px patches: 24 x 24 = 576 tokens
P2 temperature 1.0: probability on the right caption 0.34
P2 temperature 0.1: probability on the right caption 0.73
P3 1600 x 1200: 12 tiles, 2125 tokens; 1,000 photos 2,125,000 tokens = 6.38 dollars
P3 800 x 600: 4 tiles, 765 tokens; 1,000 photos 765,000 tokens = 2.29 dollars
P4 a 30-minute call = 45,000 tokens; fits a 128,000-token context 2 times
P5 recall@1 50%, recall@5 75%, MRR 0.632`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['every modality as tokens', PY_TOKENS],
  ['early, middle and late fusion', PY_FUSION],
  ['contrastive learning', PY_CLIP],
  ['zero-shot labels and linear probes', PY_ZERO],
  ['temperature and batch size', PY_KNOBS],
  ['multimodal search', PY_SEARCH],
  ['cross-attention', PY_ATTN],
  ['missing modalities', PY_MISSING],
  ['cascade or end to end', PY_CASCADE],
  ['what inputs cost', PY_COST],
  ['practice: solutions', MMA_PY_PRACTICE],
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

const MMA_QA = [
  card('1. What makes a model multimodal, and what is the first step?', 'It takes in or gives out more than one kind of data: text, pictures, audio, video. The first step is always to turn each modality into a sequence of vectors of the same width: picture patches, audio frames every 20 ms, word tokens. Then one network can read them all, as one joint sequence (4 + 3 + 49 = 56 tokens here, step 1).'),
  card('2. What are early, late and middle fusion?', 'Early fusion joins the raw inputs; late fusion lets each modality decide alone and combines the decisions; middle fusion encodes each first and joins the codes. Late fusion cannot see how the inputs relate: on “does this caption match this picture?” it scored 49.1%, chance, while early and middle fusion scored 99.9% and 100% (step 2). Most modern models fuse in the middle with attention.'),
  card('3. How does CLIP learn, and what is the loss?', 'Two encoders, one for pictures and one for text, map into one space. In each batch, every picture must pick its own caption out of all the captions and the other way round: a cross-entropy over the batch, called InfoNCE or a contrastive loss. Trained this way, the toy model went from 1.6% (chance) to 100% at matching pictures to captions it had seen (step 3).'),
  card('4. What is zero-shot classification, and how does prompt ensembling help?', 'Write the class names as text, embed them, and pick the one closest to the picture: no classifier is trained. A one-word prompt got the shape right 85.7% of the time; averaging many full captions containing the word got 89.1%, because it matches how the text encoder was trained (step 4). CLIP uses templates like “a photo of a {label}”. A linear probe with 16 labelled pictures per class reached 83.8%.'),
  card('5. What do the temperature and batch size do in contrastive training?', 'The temperature sets how sharply the softmax picks the best match: with the same similarities, the right caption got probability 0.34 at temperature 1.0 and 0.81 at 0.07 (step 5). CLIP learns it, starting at 0.07. Every other item in the batch is a negative, so a bigger batch is a harder test (CLIP used 32,768); a guessing model’s loss is log N.'),
  card('6. Where do contrastive models fail?', 'On new combinations and on binding words together. Our model matched every seen colour-shape-place combination but only 15.8% of unseen ones, getting the place always right, the colour 74% and the shape 42% (step 3). Real CLIP models are known to treat captions like bags of words, so “a red cube on a blue ball” and the reverse look alike. Benchmarks such as Winoground test this.'),
  card('7. How would you build multimodal search?', 'Embed every picture once with the image encoder and store the unit vectors (a vector database at scale). Embed the query, text or picture, with the matching encoder and rank by cosine similarity. Here picture → picture search was right 100% of the time and text → picture 91%, with the misses on unseen combinations (step 6). Evaluate with recall@k and MRR on real queries.'),
  card('8. Why use cross-attention instead of one pooled vector?', 'Pooling squeezes the whole picture into one vector before the question is known. Cross-attention lets the question query the picture patches and read only the relevant ones. With 4 objects, both reached 100% eventually, but cross-attention got there faster (100% vs 96.1% after 500 steps) and put 89–91% of its attention on the right corner (step 7). With hundreds of patches and long prompts the gap grows; it is how text steers image generators and how many VLMs read images.'),
  card('9. What happens when a modality is missing, and how do you prepare for it?', 'A model trained with every input always present leans on the easiest one. With the caption removed, it fell from 100% to 75.2% (step 8). Modality dropout, hiding an input at random during training, kept it at 100% with either input missing. Real systems lose camera frames, microphones and transcripts, so test each modality removed.'),
  card('10. Cascade or end-to-end, and what do multimodal inputs cost?', 'A cascade (speech → text → text model) is simple and debuggable but loses what the transcript drops: with a perfect transcript it still scored 48.7% on sarcasm, which lives in the tone, against 100% for a model that heard the audio (step 9). On cost: pictures, pages and audio become tokens; a 2048 × 1536 photo was 2,125 tokens in a typical tiled API, and resizing it to 1024 × 768 saved 64% (step 10).'),
];

const MMA_PRACTICE_CARDS = [
  card('P1. Image tokens', 'A ViT cuts a picture into square patches, one token each. How many tokens for 224 × 224 with 16 px patches, 224 × 224 with 14 px, and 336 × 336 with 14 px?'),
  card('P2. Temperature', 'The cosine to the right caption is 0.9 and to three wrong ones 0.8, 0.3 and 0.1. Without importing math, find the probability on the right caption at temperature 1.0 and 0.1.'),
  card('P3. Photo cost', 'An API charges 85 base tokens + 170 per 512 px tile, at $3 per million input tokens. What do 1,000 photos cost at 1600 × 1200, and at 800 × 600?'),
  card('P4. Audio in context', 'Speech costs 25 tokens per second. How many tokens is a 30-minute call, and how many fit in a 128,000-token context?'),
  card('P5. Search metrics', 'For 8 text queries the right picture came at ranks 1, 3, 1, 7, 2, 1, 12, 1. Compute recall@1, recall@5 and MRR.'),
  card('Say it out loud', 'In one minute: “How does CLIP work, and how would you use it to build image search for an online shop?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '09-multimodal-ai',
  code,
  factsTitle: 'Multimodal AI',
  factsFoot: 'Multimodal models turn text, pictures and audio into vectors in one space or one sequence. Contrastive training (CLIP) aligns the spaces for search and zero-shot use; cross-attention and joint transformers fuse them for reasoning. Plan for missing inputs, check what a cascade throws away, and count the tokens.',
  steps: [
  {
    label: 'Tokens',
    title: 'Every modality becomes a sequence of vectors',
    kind: 'Concept',
    body: [
      'A <strong>modality</strong> is a kind of data: text, pictures, audio, video, sensor readings. A <strong>multimodal</strong> model takes in or produces more than one. GPT-4o, Gemini and Claude read pictures; Whisper hears speech; Stable Diffusion turns text into pictures.',
      'The first step is always the same: turn each input into a <strong>sequence of vectors of one width</strong>. Text becomes word tokens. A picture is cut into square <strong>patches</strong>, each flattened and projected (here 4 patches of 3 × 3 × 3 numbers). Audio is cut into short <strong>frames</strong>, 25 ms windows every 20 ms, so 1 second gives 49 tokens.',
      'Once everything is vectors of width d, the sequences can be joined: 4 picture tokens + 3 word tokens + 49 audio tokens = <strong>one sequence of 56</strong>, which a single transformer can read. Each modality keeps its own encoder or projection in front.',
    ],
    example: { title: 'From raw data to tokens', steps: [
      'Text: tokenizer → word pieces → embeddings.',
      'Picture: patches → linear layer (a ViT).',
      'Audio: frames or spectrogram → encoder.',
      'All: same width, so they can be joined.',
    ] },
    note: { title: 'In AI', text: 'The toy world for this lesson: a 6 × 6 picture with a coloured shape in one corner and a caption such as “green bar bottom-right”. 4 colours × 4 shapes × 4 places make 64 possible pictures.' },
    plain: [
      { term: 'modality', means: 'One kind of data, such as text, image or sound.', everyday: 'Reading a letter versus hearing a voicemail.', ai: 'Each has its own encoder.' },
      { term: 'patch', means: 'A small square piece of a picture treated as one token.', everyday: 'One tile of a mosaic.', ai: '14 or 16 px in a ViT.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Picture', value: '4 patch tokens' },
      { label: 'Caption', value: '3 word tokens' },
      { label: '1 s of audio', value: '49 frame tokens' },
      { label: 'Joint sequence', value: '56 tokens', hot: true },
    ],
    view: () => row(
      table({ title: 'one example in tokens', cols: ['tokens', 'from'],
        rows: [['4', '3 × 3 × 3 patches'], ['3', 'colour, shape, place'], ['49', '25 ms frames'], ['56', 'joined']], lead: (i) => ['picture', 'caption', 'audio', 'all'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_TOKENS, 'python', 'modalities_as_tokens.py'), output(OUT_TOKENS, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Fusion',
    title: 'Fusion: where the modalities meet',
    kind: 'Step',
    body: [
      'Once each input is encoded, it has to be combined. <strong>Late fusion</strong> lets each modality decide alone and averages the votes. <strong>Early fusion</strong> joins the raw inputs before any processing. <strong>Middle fusion</strong> encodes each one first, then joins the codes.',
      'The test: “does this caption match this picture?” Half the captions are true; in the other half one word is swapped. Neither input alone can answer. Late fusion scored <strong>49.1%</strong>, a coin flip, because its two halves never see each other. Early fusion scored 99.9% and middle fusion <strong>100%</strong>.',
      'Late fusion still has uses: it is cheap and works when each modality is useful on its own (a video classifier voting on audio and frames). But anything that depends on how inputs relate needs them to meet inside the model. Modern systems mostly fuse in the middle, with attention between the modalities.',
    ],
    example: { title: 'Choosing a fusion point', steps: [
      'Inputs useful alone: late fusion is fine.',
      'Inputs that must be compared: middle fusion.',
      'Same kind of raw data: early fusion works.',
      'Large models: attention across modalities.',
    ] },
    note: { title: 'Interview tip', text: 'Give the matching task as your example: if the answer depends on the relationship between the inputs, late fusion cannot work, because each half decides without seeing the other.' },
    plain: [
      { term: 'late fusion', means: 'Separate models per input, with their decisions combined at the end.', everyday: 'Two judges scoring separately, then averaging.', ai: 'Ensembles across modalities.' },
      { term: 'middle fusion', means: 'Encode each input, then let the codes interact.', everyday: 'Two judges discussing before scoring.', ai: 'Most multimodal transformers.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Late fusion', value: '49.1% (chance)' },
      { label: 'Early fusion', value: '99.9%' },
      { label: 'Middle fusion', value: '100%', hot: true },
      { label: 'Task', value: 'caption matches picture?' },
    ],
    view: () => row(
      table({ title: 'caption matches picture?', cols: ['accuracy'],
        rows: [['49.1%'], ['99.9%'], ['100.0%']], lead: (i) => ['late (vote)', 'early (raw)', 'middle (codes)'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_FUSION, 'python', 'fusion.py'), output(OUT_FUSION, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Contrastive',
    title: 'Contrastive learning: CLIP puts pictures and text in one space',
    kind: 'Step',
    body: [
      '<strong>CLIP</strong> (OpenAI, 2021) trains two encoders, one for pictures and one for text, so that a picture and its own caption get <strong>similar vectors</strong> and every other pairing in the batch gets dissimilar ones. The loss, <strong>InfoNCE</strong>, is cross-entropy where each picture must pick its own caption out of the batch, and each caption its own picture.',
      'Before training, picking the right caption out of 64 was <strong>1.6%</strong>, pure chance. After 18 seconds of training it was <strong>100%</strong> on every combination it had seen. CLIP did the same with 400 million web pairs, which is why its encoders are reused everywhere: search, zero-shot labels, and the text encoder of Stable Diffusion.',
      'The weak spot shows on <strong>16 combinations held out</strong> of training: only 15.8% right. The place was always right, the colour 74%, the shape 42%. The model learned whole combinations more than their parts. Real CLIP models show the same weakness on new combinations and word order, which benchmarks such as Winoground and ARO measure.',
    ],
    example: { title: 'One CLIP training step', steps: [
      'Batch of N picture-caption pairs.',
      'Encode both; normalise to unit length.',
      'N × N cosine table, divided by temperature.',
      'Cross-entropy both ways: the diagonal is right.',
    ] },
    note: { title: 'In AI', text: 'Open versions: OpenCLIP and SigLIP (which swaps the softmax for a per-pair sigmoid loss and needs no huge batch). In Python, open_clip or transformers’ CLIPModel give get_image_features and get_text_features.' },
    plain: [
      { term: 'contrastive learning', means: 'Learning by pulling matching pairs together and pushing others apart.', everyday: 'Learning faces by comparing who is who in a group photo.', ai: 'CLIP, SigLIP.' },
      { term: 'shared embedding space', means: 'One vector space where different modalities can be compared.', everyday: 'A price tag in one currency for goods from many countries.', ai: 'Cosine works across modalities.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Untrained', value: '1.6% (chance)' },
      { label: 'Seen combinations', value: '100%', hot: true },
      { label: 'Unseen combinations', value: '15.8%' },
      { label: 'Unseen, by part', value: 'place 100%, shape 42%' },
    ],
    view: () => row(
      table({ title: 'picture → right caption of 64', cols: ['right'],
        rows: [['1.6%'], ['100.0%'], ['15.8%']], lead: (i) => ['untrained', 'seen combinations', 'unseen combinations'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_CLIP, 'python', 'contrastive.py'), output(OUT_CLIP, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Zero-shot',
    title: 'Zero-shot labels and linear probes',
    kind: 'Step',
    body: [
      'A shared space gives classification for free. <strong>Zero-shot</strong>: write each class as text, embed it, and give the picture the label whose text is closest. No classifier is trained, so new labels cost nothing. With one-word prompts the model named the colour 92.6%, shape 85.7% and place 97.2% of the time.',
      '<strong>Prompt ensembling</strong> helps: average the embeddings of many full captions that contain the word, which looks more like what the text encoder was trained on. That raised shape to <strong>89.1%</strong> and place to 99.4%. The CLIP paper does the same with templates such as “a photo of a {label}” and “a blurry photo of a {label}”.',
      'When you have a few labels, a <strong>linear probe</strong> trains only a linear layer on the frozen picture vectors. With 1, 4 and 16 labelled pictures per class it reached 43.0%, 78.4% and 83.8% on shape: still below zero-shot with good prompts. With hundreds of labels, probes and fine-tuning usually win.',
    ],
    example: { title: 'Zero-shot in an app', steps: [
      'Write labels as short captions.',
      'Embed them once, keep the vectors.',
      'Embed each picture, take the closest label.',
      'Add a “none of these” threshold on cosine.',
    ] },
    note: { title: 'Interview tip', text: 'Compare the three: zero-shot needs no labels but depends on prompt wording; a linear probe needs a few labels and is cheap; full fine-tuning needs many labels and can damage the shared space.' },
    plain: [
      { term: 'zero-shot', means: 'Doing a task with no examples of it in training.', everyday: 'Recognising a zebra from the words “a horse with stripes”.', ai: 'Labels as text prompts.' },
      { term: 'linear probe', means: 'A linear classifier trained on frozen features.', everyday: 'A simple rule on top of an expert’s notes.', ai: 'Tests how good the features are.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Shape, one word', value: '85.7%' },
      { label: 'Shape, ensemble', value: '89.1%', hot: true },
      { label: 'Place, ensemble', value: '99.4%' },
      { label: 'Probe, 16 per class', value: '83.8%' },
    ],
    view: () => row(
      table({ title: 'zero-shot accuracy', cols: ['one word', 'ensemble'],
        rows: [['92.6%', '94.5%'], ['85.7%', '89.1%'], ['97.2%', '99.4%']], lead: (i) => ['colour', 'shape', 'place'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_ZERO, 'python', 'zero_shot.py'), output(OUT_ZERO, { title: 'Output', tone: (i) => (i < 3 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Knobs',
    title: 'Inside InfoNCE: temperature and batch size',
    kind: 'Step',
    body: [
      'InfoNCE is a classification over the batch, so two settings matter. The <strong>temperature</strong> divides the cosines before the softmax. Cosines live between −1 and 1, so without it the softmax is too soft: with cosines 0.9 (right) and 0.8, 0.3, 0.1 (wrong), the right caption got probability <strong>0.34</strong> at temperature 1.0 and <strong>0.81</strong> at 0.07.',
      'CLIP <strong>learns</strong> the temperature, starting at 0.07 and capping the scale at 100 (temperature 0.01); our model settled at 0.061. Too low makes training unstable: tiny differences become huge gradients.',
      'The <strong>batch size</strong> sets how many negatives each picture faces. A model that guesses has loss log N: 2.08 for a batch of 8, 10.40 for 32,768, CLIP’s batch. Bigger batches give harder, more useful negatives but need many GPUs. SigLIP replaces the softmax with a sigmoid per pair, so the batch size matters less.',
    ],
    example: { title: 'Tuning contrastive training', steps: [
      'Learn the temperature; start near 0.07.',
      'Use the biggest batch you can afford.',
      'Watch for duplicate captions (false negatives).',
      'Small budget: try a sigmoid loss (SigLIP).',
    ] },
    note: { title: 'In AI', text: 'The same loss trains text embedding models for RAG (section 10): a question and its passage are a pair, and other passages in the batch are negatives. Hard negatives, passages that look right but are not, make those models much better.' },
    plain: [
      { term: 'temperature', means: 'A number that sharpens or softens a softmax.', everyday: 'How strict a teacher is about the best answer.', ai: 'logit_scale = 1 / temperature.' },
      { term: 'negative', means: 'An example that should not match the query.', everyday: 'The wrong suspects in a line-up.', ai: 'In-batch negatives.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Temperature 1.0', value: 'p = 0.34' },
      { label: 'Temperature 0.07', value: 'p = 0.81', hot: true },
      { label: 'Learned here', value: '0.061' },
      { label: 'Batch 32,768', value: 'guess loss 10.40' },
    ],
    view: () => row(
      table({ title: 'probability on the right caption', cols: ['p', 'loss'],
        rows: [['0.34', '1.066'], ['0.81', '0.215'], ['1.00', '0.000']], lead: (i) => ['T = 1.0', 'T = 0.07', 'T = 0.01'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_KNOBS, 'python', 'infonce_knobs.py'), output(OUT_KNOBS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Search',
    title: 'Multimodal search: one matrix multiply',
    kind: 'Step',
    body: [
      'The most common product use of a shared space is <strong>search</strong>. Embed every picture once, store the unit vectors, and rank them by cosine similarity to the query, which for unit vectors is one matrix multiply. The query can be text (“blue ring top-left”) or another picture (“more like this”).',
      'Over a gallery of 3,000 pictures, <strong>picture → picture</strong> search put a right picture first 100% of the time. <strong>Text → picture</strong> did so 91.0% of the time: 100% for combinations seen in training and 64.6% for unseen ones. Each query took well under a millisecond.',
      'At real scale the same design runs on a vector database with an approximate index (HNSW), metadata filters (size, price, in stock) and often a reranker. Section 10 covers these in detail; the only multimodal part is using the matching encoder for each kind of query.',
    ],
    example: { title: 'Image search for a shop', steps: [
      'Embed product photos with the image encoder.',
      'Store vectors plus metadata in a vector DB.',
      'Text query → text encoder; photo → image encoder.',
      'Filter, rank by cosine, measure recall@k.',
    ] },
    note: { title: 'In AI', text: 'For a MERN app: run the encoder in a Python service or call a hosted embedding API, store vectors in MongoDB Atlas Vector Search or pgvector, and keep the same model version for indexing and querying, or the vectors will not match.' },
    plain: [
      { term: 'cosine similarity', means: 'How closely two vectors point the same way, from −1 to 1.', everyday: 'Two arrows pointing nearly the same direction.', ai: 'Dot product of unit vectors.' },
      { term: 'recall@k', means: 'How often a right answer is in the top k results.', everyday: 'Finding your keys within the first 5 places you look.', ai: 'The main search metric.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Picture → picture', value: '100% first', hot: true },
      { label: 'Text → picture', value: '91.0% first' },
      { label: 'Seen vs unseen', value: '100% vs 64.6%' },
      { label: 'Gallery', value: '3,000 pictures' },
    ],
    view: () => row(
      table({ title: 'search 3,000 pictures', cols: ['first right', 'top 5 right'],
        rows: [['91.0%', '90.6%'], ['100.0%', '100.0%']], lead: (i) => ['text → picture', 'picture → picture'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SEARCH, 'python', 'multimodal_search.py'), output(OUT_SEARCH, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Attention',
    title: 'Cross-attention: the question chooses where to look',
    kind: 'Step',
    body: [
      'CLIP squeezes a whole picture into <strong>one vector</strong> before it knows the question. <strong>Cross-attention</strong> keeps the picture as a set of patch vectors: the question becomes a query, the patches become keys and values, and the model reads mostly the patches that match. Stable Diffusion uses it to let words steer the picture; Flamingo and many VLMs use it to let text read images.',
      'Test: every picture now has 4 objects, one per corner, and the question is “what colour is the &lt;shape&gt;?” With only 4 patches a pooled vector can hold the answer too: both models reached 100%. Cross-attention learned faster, <strong>100% vs 96.1%</strong> after 500 steps.',
      'And it shows its work: <strong>89–91%</strong> of its attention went to the corner with the asked shape. With hundreds of patches and long questions, one pooled vector has to drop detail, while attention can still pick out the few patches that matter.',
    ],
    example: { title: 'Cross-attention in one line', steps: [
      'Query: from the text (the question).',
      'Keys and values: from picture patches.',
      'Weights: softmax of query · key.',
      'Output: weighted sum of values.',
    ] },
    note: { title: 'Interview tip', text: 'Separate the two families: dual encoders (CLIP) are fast for search because each side is encoded once; fusion models with cross-attention are better at questions about the picture but must run picture and text together for every query.' },
    plain: [
      { term: 'cross-attention', means: 'Attention where queries come from one input and keys and values from another.', everyday: 'Reading a map while asking “where is the station?”', ai: 'Text reading image patches.' },
      { term: 'pooling', means: 'Combining many vectors into one, for example by averaging.', everyday: 'Summing up a meeting in one sentence.', ai: 'Mean or [CLS] pooling.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Pool, 500 steps', value: '96.1%' },
      { label: 'Attention, 500 steps', value: '100%', hot: true },
      { label: 'Both, 3,000 steps', value: '100%' },
      { label: 'Attention on right corner', value: '89–91%' },
    ],
    view: () => row(
      table({ title: 'what colour is the asked shape?', cols: ['500 steps', '3,000 steps'],
        rows: [['96.1%', '100.0%'], ['100.0%', '100.0%']], lead: (i) => ['pool, then answer', 'cross-attention'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_ATTN, 'python', 'cross_attention.py'), output(OUT_ATTN, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Missing',
    title: 'Missing modalities and modality dropout',
    kind: 'Step',
    body: [
      'Real inputs go missing: a camera frame drops, a user sends text with no photo, a transcript fails. Task: name the shape from the picture <strong>and</strong> the caption. A model trained with both always present scored 100% with both, but <strong>75.2%</strong> with the caption missing and 96.7% with the picture missing.',
      'The fix is <strong>modality dropout</strong>: during training, hide one input at random (here each 25% of the time). The same model then scored <strong>100%</strong> with both, with the caption missing, and with the picture missing. It had learned to use each input, not only the easiest one.',
      'The same check catches <strong>shortcuts</strong>. A model can score well while ignoring a modality, for example a VLM answering from the question alone. Blank each input in turn on your test set; if accuracy barely moves when the picture is gone, the model is not looking at it.',
    ],
    example: { title: 'Robustness checklist', steps: [
      'Test with each modality blanked.',
      'Train with modality dropout.',
      'Compare against a text-only baseline.',
      'Log which inputs each request had.',
    ] },
    note: { title: 'In AI', text: 'Visual question answering datasets were found to be answerable from the question alone surprisingly often (“what colour is the banana?” → yellow). VQA v2 was rebuilt with balanced pairs for exactly this reason.' },
    plain: [
      { term: 'modality dropout', means: 'Randomly hiding whole inputs during training.', everyday: 'Practising driving with the radio off and on.', ai: 'Robust to missing inputs.' },
      { term: 'shortcut', means: 'An easy cue a model uses instead of the real signal.', everyday: 'Guessing a test answer from the question’s wording.', ai: 'Found by ablation tests.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Both inputs', value: '100%' },
      { label: 'Caption missing', value: '75.2%' },
      { label: 'With dropout, caption missing', value: '100%', hot: true },
      { label: 'Dropout rate', value: '25% each' },
    ],
    view: () => row(
      table({ title: 'name the shape', cols: ['both', 'no caption', 'no picture'],
        rows: [['100.0%', '75.2%', '96.7%'], ['100.0%', '100.0%', '100.0%']], lead: (i) => ['always both', 'modality dropout'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_MISSING, 'python', 'missing_modality.py'), output(OUT_MISSING, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Cascade',
    title: 'Cascade or end to end: what the transcript throws away',
    kind: 'Step',
    body: [
      'A voice assistant can be a <strong>cascade</strong>: speech-to-text, then a text model, then text-to-speech. Or one <strong>end-to-end</strong> model can hear audio and speak, as GPT-4o and Gemini Live do. Cascades are easy to build, debug and swap parts in; end-to-end models are faster and keep more information.',
      'Toy speech: the pitch carries the word (“great”, “lovely”, “awful”, “terrible”) and the loudness carries the tone. The task is sarcasm: a positive word in a cold tone, or the reverse. The speech-to-text step was <strong>100%</strong> right, yet the cascade scored <strong>48.7%</strong>, because tone is not in a transcript. The model that heard the audio scored <strong>100%</strong>.',
      'The same holds for pictures: a caption-then-LLM pipeline loses layout, small text and anything the captioner did not mention. Cascades are still a sound first version. Add what the next stage needs (timestamps, speaker labels, OCR text, detected objects) and measure where information is lost.',
    ],
    example: { title: 'Two voice assistant designs', steps: [
      'Cascade: ASR → LLM → TTS, each replaceable.',
      'End to end: one audio-in, audio-out model.',
      'Cascade loses tone, pauses, overlap.',
      'End to end: lower latency, harder to control.',
    ] },
    note: { title: 'Interview tip', text: 'A balanced answer: “I would start with a cascade, because each part can be tested and swapped, then move to an end-to-end model where latency or tone matters, and keep a transcript for logging either way.”' },
    plain: [
      { term: 'cascade', means: 'A chain of separate models, each passing its output on.', everyday: 'A message passed through translators.', ai: 'ASR → LLM → TTS.' },
      { term: 'end to end', means: 'One model from raw input to final output.', everyday: 'Talking to someone who speaks your language.', ai: 'Native audio models.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Speech-to-text', value: '100% words right' },
      { label: 'Cascade, sarcasm', value: '48.7%' },
      { label: 'End to end, sarcasm', value: '100%', hot: true },
      { label: 'Lost in the transcript', value: 'tone' },
    ],
    view: () => row(
      table({ title: 'is it sarcastic?', cols: ['accuracy'],
        rows: [['48.7%'], ['100.0%']], lead: (i) => ['cascade (transcript)', 'end to end (audio)'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_CASCADE, 'python', 'cascade_vs_end_to_end.py'), output(OUT_CASCADE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Cost',
    title: 'What pictures and audio cost in tokens',
    kind: 'Step',
    body: [
      'In a hosted model every picture, page and second of audio becomes <strong>tokens</strong>, billed and counted against the context like text. With typical tiled-API figures (85 base tokens plus 170 per 512 px tile), a 512 × 512 picture was 255 tokens, a 1024 × 768 photo 765, and a 2048 × 1536 photo <strong>2,125</strong>.',
      'A 10-page PDF sent as page images was <strong>11,050 tokens</strong>, and one minute of audio at 25 tokens a second was 1,500, both far more than the 400 tokens of a 300-word prompt. Resizing the 2048 × 1536 photo to 1024 × 768 before upload saved <strong>64%</strong> of its tokens.',
      'Each provider counts differently and changes its figures, so read the current docs and measure with the token-count endpoint. Then design for it: resize, crop to the part that matters, send text extracted from PDFs when layout does not matter, and cache repeated images.',
    ],
    example: { title: 'Keeping multimodal costs down', steps: [
      'Resize to the smallest size that works.',
      'Crop to the region that matters.',
      'Send extracted text when layout is not needed.',
      'Cache repeated images and prompts.',
    ] },
    note: { title: 'In AI', text: 'Latency follows tokens too: a request with five large photos can take seconds longer before the first word appears. Test with realistic uploads, not tiny sample images.' },
    plain: [
      { term: 'tile', means: 'A fixed-size square the API cuts a large picture into.', everyday: 'Pages of a large map.', ai: 'Each tile costs tokens.' },
      { term: 'context budget', means: 'How many tokens a request can hold in total.', everyday: 'The size of a suitcase.', ai: 'Text, pictures and audio share it.' },
    ],
    lines: part(10),
    facts: [
      { label: '2048 × 1536 photo', value: '2,125 tokens' },
      { label: '10 PDF pages as images', value: '11,050 tokens' },
      { label: '1 minute of audio', value: '1,500 tokens' },
      { label: 'Resize to 1024 × 768', value: '64% saved', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'typical token counts', cols: ['tokens'],
          rows: [['255'], ['765'], ['2,125'], ['11,050'], ['1,500'], ['400']], lead: (i) => ['512 × 512 picture', '1024 × 768 photo', '2048 × 1536 photo', '10-page PDF as images', '1 min of audio', '300-word prompt'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
        callout('Multimodal AI turns every input into tokens in one space or one sequence. Align with contrastive training for search and zero-shot labels, fuse with attention for questions, train for missing inputs, and count what each picture and second of audio costs.', 'hot'),
      ),
      col(codeBox(PY_COST, 'python', 'multimodal_cost.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about multimodal AI',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 6 and 8 come up most: fusion choices, how CLIP is trained, where contrastive models fail, and dual encoders versus cross-attention. Be ready to write the InfoNCE loss and explain why late fusion cannot match a caption to a picture.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to product choices: image search with CLIP-style embeddings in a vector database, when to call a multimodal LLM instead, how to keep upload costs down, and how to test that the model really uses every input.' },
    view: () => row(col(...MMA_QA.slice(0, 5)), col(...MMA_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is image tokens; 2 is temperature; 3 is photo cost; 4 is audio in context; 5 is search metrics.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a small image search: embed 500 of your own photos with an open CLIP model, store the vectors in MongoDB Atlas Vector Search or pgvector, add a text box and a “more like this” button, and measure recall@5 on 20 queries you label by hand. Then try prompt ensembling for zero-shot tags.' },
    lines: part(11),
    view: () => row(
      col(...MMA_PRACTICE_CARDS),
      col(
        codeBox(MMA_PY_PRACTICE, 'python', 'practice.py'),
        output(MMA_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
