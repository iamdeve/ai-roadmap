// 08 · Model Quantization: making LLMs smaller and faster by storing numbers
// with fewer bits. Symmetric and zero-point int8 by hand, per-tensor vs
// per-row vs per-group scales, activation outliers, quality at 8/4/3/2 bits on
// a real (small) GPT, NF4 from QLoRA, bits per weight and file sizes, AWQ's
// activation-aware scaling, KV cache quantization, why decode gets faster, and
// measuring agreement on your own data. 06 GPU Computing introduced int8.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// tokenizers 0.23 on a 4-core CPU (run, not typed). Quantization is simulated
// (quantize, then dequantize) to measure quality; speeds in step 9 are
// bandwidth upper bounds, not measurements. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_BASICS = String.raw`# Quantization stores numbers with fewer bits plus a scale to map them back.
# Symmetric (absmax): scale = max|x| / 127, q = round(x / scale), x ~ q * scale.
import math, time, torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
torch.manual_seed(0); torch.set_num_threads(4)
x = torch.tensor([0.42, -1.30, 0.07, 2.54, -0.66, 0.00])
scale = x.abs().max() / 127
q = torch.round(x / scale).to(torch.int8)
print('int8 values:', q.tolist(), f' scale {scale:.5f}')
print('restored   :', [round(v, 4) for v in (q.float() * scale).tolist()], f' max error {(q.float() * scale - x).abs().max():.4f}')
# Asymmetric (zero-point) uses the full range when values are all positive, e.g. after ReLU.
a = torch.rand(10_000) * 6                                       # values in [0, 6)
sym = torch.round(a / (a.abs().max() / 127)) * (a.abs().max() / 127)        # only 0..127 of the 256 codes used
s, z = (a.max() - a.min()) / 255, torch.round(-a.min() / ((a.max() - a.min()) / 255))
asym = (torch.clamp(torch.round(a / s) + z, 0, 255) - z) * s
print(f'all-positive data: symmetric mean error {(sym - a).abs().mean():.4f}, zero-point {(asym - a).abs().mean():.4f}')`;
const OUT_BASICS = String.raw`int8 values: [21, -65, 4, 127, -33, 0]  scale 0.02000
restored   : [0.42, -1.3, 0.08, 2.54, -0.66, 0.0]  max error 0.0100
all-positive data: symmetric mean error 0.0119, zero-point 0.0059`;
const PY_GRAN = String.raw`# The small GPT from LLM Fundamentals, and helpers to fake-quantize weights
# (quantize then dequantize) so we can measure the quality loss directly.
text = open('corpus.txt').read()
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tokenizer.decoder = decoders.ByteLevel()
tokenizer.train_from_iterator([text], trainers.BpeTrainer(vocab_size=2048, special_tokens=['<|end|>', '<|system|>', '<|user|>', '<|assistant|>'],
                              show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), h
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.kv_bits = None
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.kv_bits: k, v = fq(k, self.kv_bits, group=D // self.h), fq(v, self.kv_bits, group=D // self.h)   # step 8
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

def fq(w, bits, group=None):
    """Symmetric fake-quantization. group=None: one scale per row; else one per group of values."""
    shape = w.shape; g = w.reshape(-1, group) if group else w.reshape(shape[0], -1)
    qmax = 2 ** (bits - 1) - 1
    scale = g.abs().amax(1, keepdim=True).clamp(min=1e-8) / qmax
    return (torch.clamp(torch.round(g / scale), -qmax - 1, qmax) * scale).reshape(shape)

W = gpt.blocks[0].mlp[0].weight.detach()                         # 512 x 128
print(f'one MLP weight {tuple(W.shape)}, 4-bit, mean squared error:')
for name, out in (('one scale for the tensor', fq(W.reshape(1, -1), 4).reshape(W.shape)),
                  ('one scale per row', fq(W, 4)), ('one scale per 32 values', fq(W, 4, group=32))):
    print(f'  {name:<26} {((out - W) ** 2).mean():.2e}')`;
const OUT_GRAN = String.raw`one MLP weight (512, 128), 4-bit, mean squared error:
  one scale for the tensor   5.06e-04
  one scale per row          2.21e-04
  one scale per 32 values    1.50e-04`;
const PY_OUTLIER = String.raw`# Outliers. LLM activations have a few features hundreds of times larger than
# the rest. One outlier stretches the scale, and the small values round to 0.
torch.manual_seed(0)
act = torch.randn(4096) * 0.5
act_out = act.clone(); act_out[7] = 60.0                          # one outlier feature
for name, v in (('no outlier', act), ('one outlier of 60', act_out)):
    deq = fq(v[None], 8)[0]
    small = v.abs() < 1
    print(f'{name:<18} int8 per-tensor: {(deq[small] == 0).float().mean():.0%} of small values become 0, mean error {(deq - v).abs()[small].mean():.4f}')
# LLM.int8() keeps outlier columns in 16-bit and quantizes the rest:
keep = act_out.abs() > 6
mixed = act_out.clone(); mixed[~keep] = fq(act_out[~keep][None], 8)[0]
print(f'outlier kept in 16-bit: mean error on small values {(mixed - act_out).abs()[small].mean():.4f}')`;
const OUT_OUTLIER = String.raw`no outlier         int8 per-tensor: 2% of small values become 0, mean error 0.0041
one outlier of 60  int8 per-tensor: 39% of small values become 0, mean error 0.1166
outlier kept in 16-bit: mean error on small values 0.0041`;
const PY_BITS = String.raw`# Quantize every Linear weight inside the blocks (embeddings and LayerNorms
# stay in float, as most tools do) and measure held-out loss.
import copy
ids = torch.tensor(tokenizer.encode(text).ids); val = ids[int(0.9 * len(ids)):]
g = torch.Generator().manual_seed(1); starts = torch.randint(len(val) - 129, (64,), generator=g)
X = torch.stack([val[j:j + 128] for j in starts]); Y = torch.stack([val[j + 1:j + 129] for j in starts])
@torch.no_grad()
def loss_of(model): return F.cross_entropy(model(X).flatten(0, 1), Y.flatten()).item()
def quantized(bits, group=None, fn=None):
    m = copy.deepcopy(gpt)
    for b in m.blocks:
        for lin in (b.qkv, b.out, b.mlp[0], b.mlp[2]):
            lin.weight.data = (fn or fq)(lin.weight.data, bits, group)
    return m
base_loss = loss_of(gpt)
print(f'float32: loss {base_loss:.3f}, perplexity {math.exp(base_loss):.1f}')
print('bits   per row          per group of 32')
for bits in (8, 4, 3, 2):
    a, b = loss_of(quantized(bits)), loss_of(quantized(bits, 32))
    print(f'{bits:>4}   {a:.3f} ({math.exp(a):6.1f})   {b:.3f} ({math.exp(b):6.1f})')`;
const OUT_BITS = String.raw`float32: loss 4.892, perplexity 133.2
bits   per row          per group of 32
   8   4.892 ( 133.2)   4.892 ( 133.2)
   4   4.929 ( 138.3)   4.915 ( 136.3)
   3   5.172 ( 176.3)   5.029 ( 152.8)
   2   8.586 (5358.5)   6.202 ( 493.9)`;
const PY_NF4 = String.raw`# NF4 (QLoRA): 16 levels placed at quantiles of a normal distribution, because
# trained weights are roughly normal. More levels where most weights are.
N = torch.distributions.Normal(0.0, 1.0)
pos = N.icdf(torch.linspace(0.9677083, 0.5, 9)[:-1]); neg = -N.icdf(torch.linspace(0.9677083, 0.5, 8)[:-1])
NF4 = torch.cat([pos, torch.zeros(1), neg]).sort().values; NF4 = NF4 / NF4.abs().max()
print('NF4 levels:', [round(v, 3) for v in NF4.tolist()])
def fq_nf4(w, bits=4, group=64):
    g = w.reshape(-1, group); absmax = g.abs().amax(1, keepdim=True)
    idx = ((g / absmax)[..., None] - NF4).abs().argmin(-1)        # nearest level
    return (NF4[idx] * absmax).reshape(w.shape)
fq_int4 = lambda w, bits=4, group=64: fq(w, 4, group)
for name, fn in (('int4, group 64', fq_int4), ('NF4,  group 64', fq_nf4)):
    print(f'{name}: weight error {((fn(W) - W) ** 2).mean():.2e}, model loss {loss_of(quantized(4, 64, fn)):.3f}')`;
const OUT_NF4 = String.raw`NF4 levels: [-1.0, -0.696, -0.525, -0.395, -0.284, -0.185, -0.091, 0.0, 0.08, 0.161, 0.246, 0.338, 0.441, 0.563, 0.723, 1.0]
int4, group 64: weight error 1.85e-04, model loss 4.917
NF4,  group 64: weight error 1.35e-04, model loss 4.915`;
const PY_BPW = String.raw`# Bits per weight: every group also stores its scale. Then the file sizes.
for group in (32, 64, 128):
    print(f'4-bit, fp16 scale per {group:>3} weights: {4 + 16 / group:.3f} bits per weight')
dq = 4 + 8 / 64 + 32 / (64 * 256)                                # QLoRA double quantization: 8-bit scales, fp32 per 256 scales
print(f'4-bit, group 64, scales quantized again (QLoRA): {dq:.3f} bits per weight')
for name, bpw in (('bf16', 16), ('int8 (Q8_0)', 8.5), ('4-bit (Q4_0)', 4.5), ('NF4 + double quant', dq)):
    print(f'8.03B weights in {name:<19} {8.03e9 * bpw / 8 / 1e9:5.1f} GB')`;
const OUT_BPW = String.raw`4-bit, fp16 scale per  32 weights: 4.500 bits per weight
4-bit, fp16 scale per  64 weights: 4.250 bits per weight
4-bit, fp16 scale per 128 weights: 4.125 bits per weight
4-bit, group 64, scales quantized again (QLoRA): 4.127 bits per weight
8.03B weights in bf16                 16.1 GB
8.03B weights in int8 (Q8_0)           8.5 GB
8.03B weights in 4-bit (Q4_0)          4.5 GB
8.03B weights in NF4 + double quant    4.1 GB`;
const PY_AWQ = String.raw`# AWQ's idea: a few input channels carry large activations, so their weights
# matter more. Scale those columns up before quantizing (and the inputs down);
# the maths is unchanged, but those weights now get finer steps.
lin = gpt.blocks[2].mlp[2]                                       # 512 inputs (after GELU) -> 128
acts = []
h = lin.register_forward_hook(lambda m, i, o: acts.append(i[0].detach()))
with torch.no_grad(): gpt(X[:16])                                # calibration: 16 windows of text
h.remove()
xs = torch.cat(acts).reshape(-1, lin.in_features); y_ref = xs @ lin.weight.T
mag = xs.abs().mean(0)                                           # average size of each input channel
print(f'input channels: largest average size {mag.max():.3f}, median {mag.median():.3f} ({mag.max() / mag.median():.1f}x)')
errs = {}
for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
    s = mag ** alpha
    Wq = fq(lin.weight.detach() * s, 3, group=32) / s            # 3-bit: quantize scaled weights, undo the scale
    errs[alpha] = ((xs @ Wq.T - y_ref) ** 2).mean().item()
    print(f'alpha {alpha:.2f}: layer output error {errs[alpha]:.5f}' + ('   <- plain rounding' if alpha == 0 else ''))
best = min(errs, key=errs.get)
print(f'best alpha {best}: {1 - errs[best] / errs[0.0]:.0%} less error than plain rounding')`;
const OUT_AWQ = String.raw`input channels: largest average size 0.845, median 0.165 (5.1x)
alpha 0.00: layer output error 0.00418   <- plain rounding
alpha 0.25: layer output error 0.00333
alpha 0.50: layer output error 0.00334
alpha 0.75: layer output error 0.00475
alpha 1.00: layer output error 0.01149
best alpha 0.25: 20% less error than plain rounding`;
const PY_KV = String.raw`# KV cache quantization: store keys and values with fewer bits during generation.
for bits in (None, 8, 4, 2):
    for b in gpt.blocks: b.kv_bits = bits
    print(f'KV cache {str(bits or 32) + "-bit":>7}: loss {loss_of(gpt):.3f}')
for b in gpt.blocks: b.kv_bits = None
for name, bytes_ in (('bf16', 2), ('int8', 1), ('int4', 0.5)):
    print(f'8B model (GQA, 8 KV heads), 131,072 tokens, {name}: {2 * 32 * 8 * 128 * 131_072 * bytes_ / 1e9:.1f} GB')`;
const OUT_KV = String.raw`KV cache  32-bit: loss 4.892
KV cache   8-bit: loss 4.892
KV cache   4-bit: loss 4.894
KV cache   2-bit: loss 4.991
8B model (GQA, 8 KV heads), 131,072 tokens, bf16: 17.2 GB
8B model (GQA, 8 KV heads), 131,072 tokens, int8: 8.6 GB
8B model (GQA, 8 KV heads), 131,072 tokens, int4: 4.3 GB`;
const PY_SPEED = String.raw`# Why quantization makes generation faster: each new token reads every weight
# once, so decode speed is limited by memory bandwidth / bytes of weights.
gb = {'bf16': 16.06, 'int8': 8.53, '4-bit': 4.52}
print('upper bound, tokens per second, 8B model, batch 1')
for device, bw in (('laptop, 100 GB/s', 100), ('RTX 4090, 1,008 GB/s', 1008), ('H100, 3,350 GB/s', 3350)):
    print(f'{device:<22}' + ''.join(f'  {k} {bw / v:6.0f}' for k, v in gb.items()))`;
const OUT_SPEED = String.raw`upper bound, tokens per second, 8B model, batch 1
laptop, 100 GB/s        bf16      6  int8     12  4-bit     22
RTX 4090, 1,008 GB/s    bf16     63  int8    118  4-bit    223
H100, 3,350 GB/s        bf16    209  int8    393  4-bit    741`;
const PY_AGREE = String.raw`# Measure on your own data. Top-1 agreement: how often the quantized model's
# most likely next token equals the float model's, over 8,192 held-out positions.
with torch.no_grad(): ref = gpt(X).argmax(-1)
for name, m in (('int8, per row', quantized(8)), ('int4, group 32', quantized(4, 32)), ('NF4, group 64', quantized(4, 64, fq_nf4)),
                ('int3, group 32', quantized(3, 32)), ('int2, group 32', quantized(2, 32))):
    with torch.no_grad(): agree = (m(X).argmax(-1) == ref).float().mean().item()
    print(f'{name:<15} same top token {agree:.1%}, loss {loss_of(m):.3f}')`;
const OUT_AGREE = String.raw`int8, per row   same top token 98.6%, loss 4.892
int4, group 32  same top token 83.2%, loss 4.915
NF4, group 64   same top token 84.2%, loss 4.915
int3, group 32  same top token 65.8%, loss 5.029
int2, group 32  same top token 21.2%, loss 6.202`;
const QNT_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. symmetric int8; the largest |value| in the tensor is 3.81
scale = 3.81 / 127; q = round(1.00 / scale)
print(f'P1 scale {scale:.3f}, 1.00 -> {q} -> {q * scale:.2f}')

# P2. 70B weights at 4.5 bits per weight
gb = 70e9 * 4.5 / 8 / 1e9
print(f'P2 {gb:.1f} GB: fits in 48 GB with {48 - gb:.1f} GB left for the KV cache')

# P3. 4-bit, groups of 128, each group stores an fp16 scale and an fp16 zero-point
print(f'P3 {4 + (16 + 16) / 128} bits per weight')

# P4. 7B model at 4.5 bits per weight, 400 GB/s memory bandwidth
gb7 = 7e9 * 4.5 / 8 / 1e9
print(f'P4 {gb7:.2f} GB per token read -> at most {400 / gb7:.0f} tokens per second')

# P5. signed integer codes
for bits in (8, 4, 3):
    print(f'P5 {bits}-bit: {2 ** bits} codes, from {-2 ** (bits - 1)} to {2 ** (bits - 1) - 1}')`;
const QNT_OUT_PRACTICE = String.raw`P1 scale 0.030, 1.00 -> 33 -> 0.99
P2 39.4 GB: fits in 48 GB with 8.6 GB left for the KV cache
P3 4.25 bits per weight
P4 3.94 GB per token read -> at most 102 tokens per second
P5 8-bit: 256 codes, from -128 to 127
P5 4-bit: 16 codes, from -8 to 7
P5 3-bit: 8 codes, from -4 to 3`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['scales and zero-points', PY_BASICS],
  ['per tensor, row or group', PY_GRAN],
  ['outliers', PY_OUTLIER],
  ['quality at 8, 4, 3 and 2 bits', PY_BITS],
  ['NF4', PY_NF4],
  ['bits per weight and sizes', PY_BPW],
  ['activation-aware scaling', PY_AWQ],
  ['KV cache quantization', PY_KV],
  ['decode speed', PY_SPEED],
  ['measuring agreement', PY_AGREE],
  ['practice: solutions', QNT_PY_PRACTICE],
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

const QNT_QA = [
  card('1. What is quantization and why use it for LLMs?', 'Storing weights (and sometimes activations or the KV cache) with fewer bits plus a scale to map them back. An 8B model is 16.1 GB in bf16, 8.5 GB in int8 and 4.5 GB at 4 bits (step 6), so it fits smaller GPUs or a laptop and decodes faster, since generation is limited by reading weights from memory (step 9).'),
  card('2. Symmetric vs asymmetric quantization?', 'Symmetric (absmax): scale = max|x| / 127, zero maps to zero, simple and fast; good for weights centred on zero. Asymmetric adds a zero-point so the codes cover [min, max]; better for skewed data such as post-ReLU activations: on values in [0, 6) the mean error halved, 0.0119 → 0.0059 (step 1).'),
  card('3. Per-tensor, per-channel or per-group scales?', 'Finer scales follow the data better. On one MLP weight at 4 bits the error was 5.06e-04 with one scale, 2.21e-04 per row and 1.50e-04 per 32 values (step 2). Groups of 32–128 are standard for 4-bit LLM weights; each group’s scale costs extra bits (4.25 bits per weight with groups of 64).'),
  card('4. Why are outliers a problem, and how are they handled?', 'One large value stretches the scale, so small values round to zero: with one outlier of 60, 39% of small activations became 0 in int8 (step 3). LLMs have such outlier features in activations. LLM.int8() keeps outlier columns in 16-bit; SmoothQuant moves the difficulty from activations into weights; AWQ protects the weights that meet large activations (step 7).'),
  card('5. How much quality do you lose at 8, 4, 3 and 2 bits?', 'On the course GPT (loss 4.892): int8 per row lost nothing; 4-bit with groups of 32 gave 4.915; 3-bit 5.029; 2-bit 6.202, and 8.586 with only per-row scales (step 4). 8-bit is near lossless, 4-bit with groups is the usual sweet spot, 3-bit needs better methods, 2-bit breaks most models. Bigger models tolerate low bits better.'),
  card('6. What is NF4?', 'NormalFloat 4-bit, from QLoRA: 16 levels placed at quantiles of a normal distribution (scaled to ±1, with an exact zero), since trained weights are roughly normal. On the same weight with groups of 64 it gave 1.35e-04 error vs 1.85e-04 for uniform int4 (step 5). QLoRA also quantizes the scales again (double quantization): about 4.127 bits per weight.'),
  card('7. GPTQ vs AWQ vs round-to-nearest?', 'Round-to-nearest (RTN) quantizes each weight independently. GPTQ quantizes column by column and adjusts the remaining weights to cancel the error, using second-order information from calibration data. AWQ finds input channels with large activations and scales their weights up before quantizing; a search over the scaling strength cut layer error by 20% at 3 bits here (step 7). Both need a small calibration set.'),
  card('8. What is KV cache quantization?', 'Storing keys and values in 8 or 4 bits during generation. It halves or quarters the cache (17.2 GB → 8.6 or 4.3 GB for an 8B model at 131,072 tokens), so longer contexts and more users fit. Here 8-bit changed nothing and 4-bit raised loss only from 4.892 to 4.894; 2-bit hurt (4.991) (step 8).'),
  card('9. Why does quantization speed up generation?', 'Decoding one token reads every weight once, so at batch 1 speed is bounded by memory bandwidth ÷ model bytes. For an 8B model on an RTX 4090 (1,008 GB/s): about 63 tokens/s in bf16, 118 in int8, 223 at 4 bits (step 9, upper bounds). Large-batch prefill is compute-bound, so the gain there depends on low-bit maths kernels.'),
  card('10. How do you choose a quantization format?', 'By hardware and use: GGUF (for example Q4_K_M) for llama.cpp and Ollama on laptops and CPUs; AWQ or GPTQ int4 for GPU serving with vLLM; FP8 on H100-class GPUs; NF4 with QLoRA for fine-tuning on small GPUs. Then measure on your task: int4 kept the same top token 83.2% of the time and int8 98.6% (step 10).'),
];

const QNT_PRACTICE_CARDS = [
  card('P1. Absmax by hand', 'Symmetric int8, and the largest absolute value in the tensor is 3.81. What is the scale, and what do 1.00 quantize and restore to?'),
  card('P2. Will it fit?', 'A 70B model at 4.5 bits per weight. How many GB, and how much of a 48 GB GPU is left for the KV cache?'),
  card('P3. Bits per weight', '4-bit weights in groups of 128, each group storing an fp16 scale and an fp16 zero-point. Bits per weight?'),
  card('P4. Decode speed', 'A 7B model at 4.5 bits per weight on a machine with 400 GB/s memory bandwidth. Upper bound on tokens per second at batch 1?'),
  card('P5. Integer codes', 'How many codes, and what range of signed integers, do 8-bit, 4-bit and 3-bit give?'),
  card('Check yourself', 'P1: 0.030, 33, 0.99. P2: 39.4 GB, 8.6 GB left. P3: 4.25. P4: 3.94 GB, about 102 tokens/s. P5: 256 (−128 to 127), 16 (−8 to 7), 8 (−4 to 3).', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-model-quantization',
  code,
  factsTitle: 'Model quantization',
  factsFoot: 'Use 8-bit when you want no visible loss, 4-bit with small groups as the usual trade-off, protect outliers, quantize the KV cache for long contexts, and measure agreement on your own data before you ship.',
  steps: [
  {
    label: 'Basics',
    title: 'Fewer bits plus a scale',
    kind: 'Concept',
    body: [
      '<strong>Quantization</strong> stores each number as a small integer plus a shared <strong>scale</strong>. Symmetric (absmax) int8: scale = max|x| / 127, q = round(x / scale), and x is restored as q × scale.',
      'For [0.42, −1.30, 0.07, 2.54, −0.66, 0.00] the scale is 0.02, the codes are [21, −65, 4, 127, −33, 0], and the worst restored value is off by <strong>0.01</strong> (0.07 came back as 0.08): half a step at most.',
      'Symmetric codes waste half the range on all-positive data such as ReLU outputs. <strong>Asymmetric</strong> quantization adds a zero-point so the 256 codes cover [min, max]: on values in [0, 6) the mean error halved, <strong>0.0119 → 0.0059</strong>.',
    ],
    example: { title: 'What gets quantized in an LLM', steps: [
      'Weights: the big win, almost always.',
      'KV cache: for long contexts (step 8).',
      'Activations: needed for integer maths (W8A8, FP8).',
      'Embeddings and norms: usually left in 16-bit.',
    ] },
    note: { title: 'In AI', text: '06 GPU Computing measured dynamic int8 on a small network: 4 times smaller and 3 times faster on a CPU. This lesson is about how LLMs go much further, to 4 bits and below.' },
    plain: [
      { term: 'scale', means: 'The step size between two integer codes.', everyday: 'The size of one tick on a ruler.', ai: 'Stored per tensor, row or group.' },
      { term: 'zero-point', means: 'The integer code that stands for 0.', everyday: 'A thermometer that starts at −20.', ai: 'Asymmetric quantization.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Scale', value: '0.02' },
      { label: 'Max error', value: '0.01', hot: true },
      { label: 'Positive data, symmetric', value: '0.0119' },
      { label: 'Positive data, zero-point', value: '0.0059' },
    ],
    view: () => row(
      table({ title: 'int8 by hand', cols: ['code', 'restored'],
        rows: [['21', '0.42'], ['−65', '−1.30'], ['4', '0.08'], ['127', '2.54']], lead: (i) => ['0.42', '−1.30', '0.07', '2.54'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_BASICS, 'python', 'quant_basics.py'), output(OUT_BASICS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Granularity',
    title: 'One scale per tensor, row or group',
    kind: 'Step',
    body: [
      'A scale is shared by many numbers, and one large number forces a coarse step on all of them. So finer sharing gives less error, at the cost of storing more scales.',
      'On one 512 × 128 MLP weight of the course GPT at 4 bits: one scale for the whole tensor gives a mean squared error of 5.06e-04, one scale <strong>per row</strong> (per output channel) 2.21e-04, and one <strong>per group of 32</strong> values 1.50e-04.',
      'Per-channel is standard for int8; for 4-bit LLM weights, groups of 32 to 128 are standard (GPTQ and AWQ often use 128, GGUF blocks are 32).',
    ],
    example: { title: 'Three granularities', steps: [
      'Per tensor: 1 scale for 65,536 weights.',
      'Per row: 512 scales.',
      'Per group of 32: 2,048 scales.',
      'More scales: less error, more bits (step 6).',
    ] },
    note: { title: 'Interview tip', text: 'When asked “why group-wise?”, say: weight magnitudes vary along a row, and 4 bits only gives 16 levels, so each small block needs its own scale to use them well.' },
    plain: [
      { term: 'per-channel', means: 'One scale for each output row of a weight matrix.', everyday: 'A separate ruler for each shelf.', ai: 'Standard for int8 weights.' },
      { term: 'group-wise', means: 'One scale for each small block of weights.', everyday: 'A separate ruler for each box on the shelf.', ai: 'group_size=128.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Per tensor', value: '5.06e-04' },
      { label: 'Per row', value: '2.21e-04' },
      { label: 'Per group of 32', value: '1.50e-04', hot: true },
      { label: 'Bits', value: '4' },
    ],
    view: () => row(
      table({ title: '4-bit error on one weight', cols: ['mean squared error'],
        rows: [['5.06e-04'], ['2.21e-04'], ['1.50e-04']], lead: (i) => ['per tensor', 'per row', 'per group of 32'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_GRAN, 'python', 'granularity.py'), output(OUT_GRAN, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Outliers',
    title: 'Outliers: one big value ruins the scale',
    kind: 'Concept',
    body: [
      'LLM activations have a few <strong>outlier features</strong>, sometimes 100 times larger than the rest, in the same channels for every token. They appear in models above a few billion parameters.',
      'With 4,096 normal values, int8 per-tensor rounds 2% of the small ones to zero. Add one value of 60 and the scale stretches: <strong>39%</strong> of the small values become 0, and their mean error goes from 0.0041 to 0.1166.',
      'Keeping the outlier in 16-bit and quantizing the rest brings the error back to 0.0041. That is <strong>LLM.int8()</strong>. SmoothQuant instead divides outlier channels down and multiplies the matching weights up, so both quantize well; AWQ uses the same trick for weights (step 7).',
    ],
    example: { title: 'Handling outliers', steps: [
      'Keep them in 16-bit (LLM.int8).',
      'Move them into the weights (SmoothQuant).',
      'Protect the weights they meet (AWQ).',
      'Rotate the space so no channel stands out (QuaRot, SpinQuant).',
    ] },
    note: { title: 'Watch out', text: 'This is why weight-only quantization (activations stay 16-bit) is the easy, common case, and why int8 activations need extra care.' },
    plain: [
      { term: 'outlier feature', means: 'A channel with values far larger than the others.', everyday: 'One shouting voice in a quiet room.', ai: 'Emergent in large LLMs.' },
      { term: 'weight-only quantization', means: 'Low-bit weights, 16-bit activations.', everyday: 'Compressing the book, not your notes.', ai: 'W4A16.' },
    ],
    lines: part(3),
    facts: [
      { label: 'No outlier: zeroed', value: '2%' },
      { label: 'One outlier: zeroed', value: '39%', hot: true },
      { label: 'Error with outlier', value: '0.1166' },
      { label: 'Outlier kept in 16-bit', value: '0.0041' },
    ],
    view: () => row(
      table({ title: 'small values after int8', cols: ['set to 0', 'mean error'],
        rows: [['2%', '0.0041'], ['39%', '0.1166'], ['—', '0.0041']], lead: (i) => ['no outlier', 'one outlier of 60', 'outlier kept 16-bit'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_OUTLIER, 'python', 'outliers.py'), output(OUT_OUTLIER, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Bits',
    title: 'Quality at 8, 4, 3 and 2 bits',
    kind: 'Step',
    body: [
      'Every Linear weight inside the course GPT’s blocks is quantized (embeddings and LayerNorms stay in float, as most tools do), then held-out loss is measured. Float32: <strong>4.892</strong> (perplexity 133.2).',
      '8-bit per row: 4.892, no change. 4-bit: 4.929 per row, <strong>4.915 with groups of 32</strong>. 3-bit: 5.172 per row, 5.029 with groups. 2-bit: 8.586 per row (perplexity over 5,000, broken) and 6.202 with groups.',
      'So: 8-bit is effectively free, 4-bit with groups costs a little, 3-bit needs better methods (GPTQ, AWQ), and 2-bit needs special techniques. Large models lose less than this small one at the same bits.',
    ],
    example: { title: 'Rules of thumb', steps: [
      '8-bit: near lossless.',
      '4-bit, group 128 or less: small loss, the default for local use.',
      '3-bit: noticeable, use GPTQ/AWQ.',
      '2-bit: only with special methods, and test hard.',
    ] },
    note: { title: 'In AI', text: 'A bigger model at 4 bits usually beats a smaller model at 16 bits for the same memory, which is why people run 4-bit 70B models instead of 16-bit 13B ones.' },
    plain: [
      { term: 'perplexity', means: 'exp(loss): how many choices the model is effectively unsure between.', everyday: 'A multiple-choice test with that many options.', ai: 'Standard quantization check.' },
      { term: 'round-to-nearest', means: 'Quantizing each weight independently to the nearest code.', everyday: 'Rounding prices to the nearest rupee.', ai: 'RTN baseline.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Float32', value: '4.892' },
      { label: '8-bit', value: '4.892' },
      { label: '4-bit, group 32', value: '4.915', hot: true },
      { label: '2-bit, per row', value: '8.586' },
    ],
    view: () => row(
      table({ title: 'held-out loss (perplexity)', cols: ['per row', 'group of 32'],
        rows: [['4.892 (133)', '4.892 (133)'], ['4.929 (138)', '4.915 (136)'], ['5.172 (176)', '5.029 (153)'], ['8.586 (5,359)', '6.202 (494)']], lead: (i) => ['8-bit', '4-bit', '3-bit', '2-bit'][i], rowTone: (i) => (i < 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_BITS, 'python', 'bits_vs_quality.py'), output(OUT_BITS, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'NF4',
    title: 'NF4: levels shaped like the weights',
    kind: 'Concept',
    body: [
      'Uniform int4 spaces its 16 levels evenly. Trained weights are roughly <strong>normal</strong>: most are near zero, few are large. <strong>NF4</strong> (NormalFloat 4, from QLoRA) puts the 16 levels at quantiles of a normal distribution, scaled to ±1 with an exact zero.',
      'The levels come out close together near zero (0.08, 0.161, 0.246…) and far apart at the ends (0.723, 1.0). On the same weight with groups of 64, NF4 gives <strong>1.35e-04</strong> error vs 1.85e-04 for uniform int4.',
      'On this small model the whole-model loss is almost the same (4.915 vs 4.917). NF4 is mainly used to store the frozen base in QLoRA fine-tuning (08 Fine-Tuning), where the weights are dequantized to bf16 for every matrix multiply.',
    ],
    example: { title: 'Number formats with 4 bits', steps: [
      'INT4: 16 evenly spaced levels.',
      'NF4: 16 normal-quantile levels.',
      'FP4 (E2M1): a tiny float, used on newest GPUs.',
      'All need a scale per group.',
    ] },
    note: { title: 'In AI', text: 'bitsandbytes provides NF4: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True). The 16 levels printed here are the same ones it uses.' },
    plain: [
      { term: 'NF4', means: '4-bit codes placed at normal-distribution quantiles.', everyday: 'More ruler ticks where you measure most.', ai: 'QLoRA’s data type.' },
      { term: 'quantile', means: 'The value below which a given share of data falls.', everyday: 'The height that 90% of people are under.', ai: 'Normal icdf.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Levels', value: '16, with exact 0' },
      { label: 'int4 error', value: '1.85e-04' },
      { label: 'NF4 error', value: '1.35e-04', hot: true },
      { label: 'Model loss', value: '4.917 vs 4.915' },
    ],
    view: () => row(
      table({ title: '4-bit, group 64', cols: ['weight error', 'model loss'],
        rows: [['1.85e-04', '4.917'], ['1.35e-04', '4.915']], lead: (i) => ['uniform int4', 'NF4'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_NF4, 'python', 'nf4.py'), output(OUT_NF4, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Sizes',
    title: 'Bits per weight and file sizes',
    kind: 'Step',
    body: [
      '“4-bit” is never exactly 4 bits: every group also stores its scale. With an fp16 scale per group that is 4.5 bits per weight for groups of 32, 4.25 for 64 and 4.125 for 128. QLoRA’s <strong>double quantization</strong> stores the scales in 8 bits too: 4.127 with groups of 64.',
      'For an 8.03B model: <strong>16.1 GB</strong> in bf16, 8.5 GB in int8 with block scales (GGUF Q8_0), <strong>4.5 GB</strong> at 4.5 bits (Q4_0) and 4.1 GB in NF4 with double quantization.',
      'GGUF names show the scheme: Q8_0 and Q4_0 are simple block formats; “K” formats such as Q4_K_M mix bit widths across layers and use nested scales, around 4.8 bits per weight on average.',
    ],
    example: { title: 'Size of any model', steps: [
      'Parameters × bits per weight ÷ 8 = bytes.',
      '7B at 4.5 bits: about 3.9 GB.',
      '70B at 4.5 bits: about 39 GB.',
      'Then add the KV cache (step 8).',
    ] },
    note: { title: 'Interview tip', text: 'Do the sum out loud: “8 billion × 4.5 bits ÷ 8 is 4.5 GB, so it fits on a 6 GB card with a little room for the cache.” Interviewers want the method, not the exact number.' },
    plain: [
      { term: 'bits per weight', means: 'Average storage per weight, scales included.', everyday: 'The real cost including the packaging.', ai: 'bpw.' },
      { term: 'GGUF', means: 'The single-file model format of llama.cpp.', everyday: 'A zip file with everything needed.', ai: 'Q4_K_M, Q8_0.' },
    ],
    lines: part(6),
    facts: [
      { label: 'bf16', value: '16.1 GB' },
      { label: 'Q8_0', value: '8.5 GB' },
      { label: 'Q4_0, 4.5 bpw', value: '4.5 GB', hot: true },
      { label: 'NF4 + double quant', value: '4.1 GB' },
    ],
    view: () => row(
      table({ title: '8.03B weights', cols: ['bits per weight', 'GB'],
        rows: [['16', '16.1'], ['8.5', '8.5'], ['4.5', '4.5'], ['4.127', '4.1']], lead: (i) => ['bf16', 'Q8_0', 'Q4_0', 'NF4 + double quant'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_BPW, 'python', 'bits_per_weight.py'), output(OUT_BPW, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'AWQ',
    title: 'Activation-aware quantization (the AWQ idea)',
    kind: 'Step',
    body: [
      'Not all weights matter equally. A weight multiplied by a large activation affects the output more. <strong>AWQ</strong> measures how large each input channel is on a little calibration text, multiplies those weight columns by s (and the inputs by 1/s) before quantizing: the maths is unchanged, but important weights get finer steps.',
      'On one MLP layer (512 inputs, largest channel 5.1 times the median) at 3 bits, the scale s = size<sup>α</sup> is searched over α: plain rounding (α = 0) gives error 0.00418, α = 0.25 gives <strong>0.00333, 20% less</strong>. Too strong (α = 1) is much worse: 0.01149.',
      '<strong>GPTQ</strong> takes another route: it quantizes one column at a time and adjusts the not-yet-quantized weights to cancel the error, using calibration activations. Both need only a few hundred calibration samples and no training.',
    ],
    example: { title: 'Calibration data', steps: [
      'A few hundred text samples.',
      'Similar to what the model will see.',
      'Run them once to record activations.',
      'Wrong-domain calibration can hurt quality.',
    ] },
    note: { title: 'In AI', text: 'vLLM serves AWQ and GPTQ checkpoints directly; AutoAWQ and GPTQModel (or llm-compressor) produce them. Many open models are published with ready-made AWQ/GPTQ/GGUF versions.' },
    plain: [
      { term: 'AWQ', means: 'Scaling important weight channels before quantizing, using activation sizes.', everyday: 'Using a finer ruler for the measurements that matter most.', ai: 'Activation-aware weight quantization.' },
      { term: 'GPTQ', means: 'Quantizing column by column and correcting the rest.', everyday: 'Adjusting the next brick to make up for the last one.', ai: 'Second-order post-training quantization.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Largest channel', value: '5.1× median' },
      { label: 'Plain rounding', value: '0.00418' },
      { label: 'Best, α = 0.25', value: '0.00333 (−20%)', hot: true },
      { label: 'α = 1', value: '0.01149' },
    ],
    view: () => row(
      table({ title: '3-bit, group 32, layer error', cols: ['error'],
        rows: [['0.00418'], ['0.00333'], ['0.00334'], ['0.00475'], ['0.01149']], lead: (i) => ['α 0 (plain)', 'α 0.25', 'α 0.5', 'α 0.75', 'α 1'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_AWQ, 'python', 'awq_idea.py'), output(OUT_AWQ, { title: 'Output', tone: (i) => (i === 2 || i === 6 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'KV cache',
    title: 'Quantizing the KV cache',
    kind: 'Step',
    body: [
      'For long contexts and many users, the <strong>KV cache</strong> can be larger than the weights (08 Context Windows). Storing keys and values in fewer bits shrinks it the same way.',
      'In the course GPT, with keys and values quantized per head vector: 8-bit leaves loss at 4.892, 4-bit <strong>4.894</strong>, 2-bit 4.991. For an 8B model with GQA at 131,072 tokens the cache drops from 17.2 GB to 8.6 GB (int8) or <strong>4.3 GB</strong> (int4).',
      'FP8 KV cache is a common one-line setting in serving engines; lower bits need care with keys, which have outlier channels like activations do.',
    ],
    example: { title: 'Memory for long context, 8B model', steps: [
      'Weights at 4 bits: about 4.5 GB.',
      'KV cache at 128k tokens, bf16: 17.2 GB.',
      'KV cache in int8: 8.6 GB.',
      'Together they decide which GPU you need.',
    ] },
    note: { title: 'In AI', text: 'In vLLM: kv_cache_dtype="fp8". In llama.cpp: --cache-type-k q8_0 and --cache-type-v q8_0.' },
    plain: [
      { term: 'KV cache quantization', means: 'Storing past keys and values with fewer bits.', everyday: 'Writing your notes in shorthand.', ai: 'kv_cache_dtype.' },
      { term: 'FP8', means: 'An 8-bit floating-point format.', everyday: 'A tiny scientific-notation number.', ai: 'E4M3 and E5M2 on H100.' },
    ],
    lines: part(8),
    facts: [
      { label: '8-bit KV', value: '4.892 (no change)' },
      { label: '4-bit KV', value: '4.894', hot: true },
      { label: '2-bit KV', value: '4.991' },
      { label: '8B, 131k, int4', value: '4.3 GB' },
    ],
    view: () => row(
      table({ title: 'course GPT loss', cols: ['loss', '8B cache, 131k'],
        rows: [['4.892', '17.2 GB (bf16)'], ['4.892', '8.6 GB'], ['4.894', '4.3 GB'], ['4.991', '—']], lead: (i) => ['full precision', '8-bit', '4-bit', '2-bit'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_KV, 'python', 'kv_quant.py'), output(OUT_KV, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Speed',
    title: 'Why fewer bits means faster generation',
    kind: 'Concept',
    body: [
      'Generating one token reads <strong>every weight once</strong>. At batch size 1 the GPU spends its time waiting for memory, not computing (06 GPU Computing, roofline). So tokens per second ≤ memory bandwidth ÷ bytes of weights.',
      'For an 8B model on an RTX 4090 (1,008 GB/s): about <strong>63</strong> tokens/s in bf16, 118 in int8 and <strong>223</strong> at 4 bits. On a 100 GB/s laptop: 6, 12 and 22. These are upper bounds; real numbers are lower.',
      'With large batches, prefill and serving become compute-bound, and speed then depends on whether the hardware has fast low-bit maths (int8, FP8 tensor cores). Weight-only 4-bit helps most for small batches and local use.',
    ],
    example: { title: 'Speed sum for any setup', steps: [
      'Model bytes = parameters × bits ÷ 8.',
      'Tokens/s ≤ bandwidth ÷ model bytes.',
      '8B, 4.5 GB, 1,008 GB/s → at most about 220.',
      'Expect 50–80% of that in practice.',
    ] },
    note: { title: 'Interview tip', text: 'If asked “why is the quantized model faster?”, the strong answer is “decode is memory-bandwidth-bound, and quantization cuts the bytes read per token”, not “integer maths is faster”.' },
    plain: [
      { term: 'memory-bound', means: 'Limited by moving data, not by arithmetic.', everyday: 'A fast cook waiting for ingredients.', ai: 'Batch-1 decoding.' },
      { term: 'bandwidth', means: 'How many bytes per second memory can deliver.', everyday: 'The width of a water pipe.', ai: 'GB/s of HBM or RAM.' },
    ],
    lines: part(9),
    facts: [
      { label: 'RTX 4090, bf16', value: '63 tokens/s' },
      { label: 'RTX 4090, 4-bit', value: '223 tokens/s', hot: true },
      { label: 'Laptop, 4-bit', value: '22 tokens/s' },
      { label: 'Kind of number', value: 'upper bound' },
    ],
    view: () => row(
      table({ title: '8B model, batch 1, upper bound', cols: ['bf16', 'int8', '4-bit'],
        rows: [['6', '12', '22'], ['63', '118', '223'], ['209', '393', '741']], lead: (i) => ['laptop 100 GB/s', 'RTX 4090', 'H100'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SPEED, 'python', 'decode_speed.py'), output(OUT_SPEED, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Measure',
    title: 'Measure it on your own data',
    kind: 'Step',
    body: [
      'Average loss can hide changes in what the model actually says. <strong>Top-1 agreement</strong> checks how often the quantized model’s most likely next token equals the original’s, over 8,192 held-out positions.',
      'int8 per row: <strong>98.6%</strong> the same. int4 (group 32): 83.2%; NF4 (group 64): 84.2%; int3: 65.8%; int2: 21.2%. The 4-bit losses barely moved (4.915), yet about one in six top choices changed, because this small model is unsure between close candidates.',
      'For a real app, run your own task eval (accuracy, valid JSON, a judge) on the original and the quantized model. Pick the smallest format whose score you can accept.',
    ],
    example: { title: 'Choosing a format', steps: [
      'Laptop or CPU, llama.cpp/Ollama → GGUF Q4_K_M or Q5_K_M.',
      'GPU serving with vLLM → AWQ or GPTQ int4, or FP8 on H100.',
      'Fine-tuning on a small GPU → NF4 + LoRA (QLoRA).',
      'No visible loss allowed → int8 or FP8.',
    ] },
    note: { title: 'Watch out', text: 'Quantization can hurt some skills more than others: long reasoning, maths, code and non-English text often drop first. Include them in your eval if you need them.' },
    plain: [
      { term: 'top-1 agreement', means: 'How often two models pick the same most likely token.', everyday: 'Two judges giving the same winner.', ai: 'A quick quantization check.' },
      { term: 'post-training quantization', means: 'Quantizing a finished model without retraining.', everyday: 'Compressing a photo after taking it.', ai: 'PTQ (vs quantization-aware training).' },
    ],
    lines: part(10),
    facts: [
      { label: 'int8', value: '98.6% same' },
      { label: 'int4, group 32', value: '83.2%', hot: true },
      { label: 'NF4, group 64', value: '84.2%' },
      { label: 'int2', value: '21.2%' },
    ],
    view: () => row(
      col(
        table({ title: 'same top token as float32', cols: ['agree', 'loss'],
          rows: [['98.6%', '4.892'], ['83.2%', '4.915'], ['84.2%', '4.915'], ['65.8%', '5.029'], ['21.2%', '6.202']], lead: (i) => ['int8, per row', 'int4, group 32', 'NF4, group 64', 'int3, group 32', 'int2, group 32'][i], rowTone: (i) => (i === 0 ? 'keep' : i === 4 ? 'drop' : '') }),
        callout('8-bit for no visible loss, 4-bit with small groups as the default trade-off, protect outliers, and measure on your own task.', 'hot'),
      ),
      col(codeBox(PY_AGREE, 'python', 'agreement.py'), output(OUT_AGREE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about model quantization',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 5 and 9 come up most: what quantization is, group-wise scales, how much quality each bit width costs, and why it speeds up decoding. Be ready to compute a model’s size from bits per weight.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Show judgement, not just facts: name the format you would pick for a laptop, for vLLM on a GPU and for fine-tuning, and say you would confirm it with a task eval.' },
    view: () => row(col(...QNT_QA.slice(0, 5)), col(...QNT_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is absmax by hand; 2 and 4 are size and speed sums; 3 is scale overhead; 5 is integer ranges.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Download a small open model (0.5B–3B) in GGUF at Q8_0, Q4_K_M and Q2_K and run it with llama.cpp or Ollama. Time tokens per second and score 30 questions from your own work for each, then pick the smallest version you would actually use.' },
    lines: part(11),
    view: () => row(
      col(...QNT_PRACTICE_CARDS),
      col(
        codeBox(QNT_PY_PRACTICE, 'python', 'practice.py'),
        output(QNT_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
