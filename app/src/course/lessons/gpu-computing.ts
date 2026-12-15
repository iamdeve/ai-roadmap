// 06 · GPU Computing: why deep learning runs on GPUs and how to reason about
// speed and memory. Parallelism (vectorising, threads), counting FLOPs and
// measuring them, memory bandwidth and arithmetic intensity (the roofline),
// number formats (float16 overflow, bfloat16 precision), how much memory a
// model needs to run and to train, the KV cache, writing device code and
// timing it correctly, why batching raises utilisation, training compute
// (6·N·D), gradient accumulation and splitting training state over GPUs
// (ZeRO / FSDP), and int8 quantisation measured.
//
// This machine has no GPU. Every output below was printed by Python 3.13
// with PyTorch 2.15.0 on a 4-core CPU (run, not typed; timings vary). GPU
// figures are published specifications (NVIDIA's H100 page: 67 TFLOP/s FP32,
// 1,979 TFLOP/s BF16 with sparsity so 989 dense, 3.35 TB/s, 80 GB; RTX 4090:
// 16,384 cores at 2.52 GHz, about 82.6 TFLOP/s FP32, 1,008 GB/s, 24 GB),
// used in arithmetic, not measured. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_PAR = String.raw`import time, math, numpy as np, torch, torch.nn as nn
def timed(fn, reps=5):
    fn(); t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps
xs = list(range(1_000_000)); xa = np.arange(1_000_000, dtype=np.float32)
t_loop = timed(lambda: [v * 2.0 + 1.0 for v in xs], 3)
t_vec = timed(lambda: xa * 2.0 + 1.0)
print(f"1M items: Python loop {t_loop * 1000:.1f} ms, vectorised {t_vec * 1000:.2f} ms, {t_loop / t_vec:.0f}x faster")
A = torch.randn(1024, 1024); B = torch.randn(1024, 1024)
for n in (1, 2, 4):
    torch.set_num_threads(n)
    print(f"1024x1024 matmul on {n} thread(s): {timed(lambda: A @ B) * 1000:.1f} ms")
torch.set_num_threads(4)
print("CPU cores used here: 4.  An RTX 4090 has 16,384 CUDA cores; an H100 SXM has 16,896.")`;
const OUT_PAR = String.raw`1M items: Python loop 47.4 ms, vectorised 0.81 ms, 59x faster
1024x1024 matmul on 1 thread(s): 16.4 ms
1024x1024 matmul on 2 thread(s): 8.4 ms
1024x1024 matmul on 4 thread(s): 4.3 ms
CPU cores used here: 4.  An RTX 4090 has 16,384 CUDA cores; an H100 SXM has 16,896.`;
const PY_FLOPS = String.raw`def matmul_flops(m, k, n):
    return 2 * m * k * n                       # one multiply + one add per term
print("FLOPs of a 1024 x 1024 @ 1024 x 1024 matmul:", f"{matmul_flops(1024, 1024, 1024):,}")
for size in (256, 1024, 2048):
    A = torch.randn(size, size); B = torch.randn(size, size)
    s = timed(lambda: A @ B)
    print(f"size {size:4}: {s * 1000:7.2f} ms  ->  {matmul_flops(size, size, size) / s / 1e9:6.1f} GFLOP/s")
specs = {"this CPU (measured, float32)": 0, "RTX 4090 FP32": 82.6, "H100 SXM FP32": 67, "H100 SXM BF16 tensor cores": 989}
A = torch.randn(2048, 2048); B = torch.randn(2048, 2048)
specs["this CPU (measured, float32)"] = matmul_flops(2048, 2048, 2048) / timed(lambda: A @ B) / 1e12
for name, tf in specs.items():
    print(f"{name:30} {tf:8.2f} TFLOP/s")`;
const OUT_FLOPS = String.raw`FLOPs of a 1024 x 1024 @ 1024 x 1024 matmul: 2,147,483,648
size  256:    0.07 ms  ->   447.5 GFLOP/s
size 1024:    4.19 ms  ->   512.3 GFLOP/s
size 2048:   39.04 ms  ->   440.1 GFLOP/s
this CPU (measured, float32)       0.50 TFLOP/s
RTX 4090 FP32                     82.60 TFLOP/s
H100 SXM FP32                     67.00 TFLOP/s
H100 SXM BF16 tensor cores       989.00 TFLOP/s`;
const PY_BW = String.raw`n = 50_000_000
a, b = torch.randn(n), torch.randn(n)
s_add = timed(lambda: a + b)
bytes_moved = 3 * n * 4                       # read a, read b, write the result
print(f"vector add, 50M floats: {s_add * 1000:.1f} ms -> {bytes_moved / s_add / 1e9:.1f} GB/s, "
      f"{n / s_add / 1e9:.2f} GFLOP/s")
def intensity_add(n): return n / (3 * n * 4)
def intensity_matmul(s): return 2 * s**3 / (3 * s * s * 4)
print(f"arithmetic intensity (FLOPs per byte): add {intensity_add(n):.3f}, "
      f"matmul 256 {intensity_matmul(256):.0f}, matmul 4096 {intensity_matmul(4096):.0f}")
ridge = 989e12 / 3.35e12
print(f"H100 ridge point: 989 TFLOP/s / 3.35 TB/s = {ridge:.0f} FLOPs per byte")
for name, ai in (("vector add", intensity_add(n)), ("matmul 4096", intensity_matmul(4096))):
    attainable = min(989, ai * 3.35)
    print(f"  {name:12} on H100: at most {attainable:8.2f} TFLOP/s ({'memory' if ai < ridge else 'compute'}-bound)")`;
const OUT_BW = String.raw`vector add, 50M floats: 36.4 ms -> 16.5 GB/s, 1.37 GFLOP/s
arithmetic intensity (FLOPs per byte): add 0.083, matmul 256 43, matmul 4096 683
H100 ridge point: 989 TFLOP/s / 3.35 TB/s = 295 FLOPs per byte
  vector add   on H100: at most     0.28 TFLOP/s (memory-bound)
  matmul 4096  on H100: at most   989.00 TFLOP/s (compute-bound)`;
const PY_DTYPE = String.raw`for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int8):
    info = torch.finfo(dt) if dt.is_floating_point else torch.iinfo(dt)
    print(f"{str(dt):15} {torch.tensor([], dtype=dt).element_size()} bytes  max {float(info.max):.3g}")
big = torch.tensor([70000.0])
print("70,000 as float16:", big.half().item(), "  as bfloat16:", big.bfloat16().item())
small = torch.tensor([1.001])
print("1.001 as float16:", small.half().item(), "  as bfloat16:", small.bfloat16().item())
W = torch.randn(512, 512); x = torch.randn(64, 512)
ref = x @ W
for dt in (torch.float16, torch.bfloat16):
    err = ((x.to(dt) @ W.to(dt)).float() - ref).abs().max().item()
    print(f"matmul in {str(dt)[6:]:9}: max error {err:.3f} on values up to {ref.abs().max().item():.0f}")`;
const OUT_DTYPE = String.raw`torch.float32   4 bytes  max 3.4e+38
torch.float16   2 bytes  max 6.55e+04
torch.bfloat16  2 bytes  max 3.39e+38
torch.int8      1 bytes  max 127
70,000 as float16: inf   as bfloat16: 70144.0
1.001 as float16: 1.0009765625   as bfloat16: 1.0
matmul in float16  : max error 0.042 on values up to 117
matmul in bfloat16 : max error 0.314 on values up to 117`;
const PY_MEM = String.raw`def gb(n_bytes): return n_bytes / 1e9
for name, params in (("GPT-2 small", 124e6), ("7B model", 7e9), ("70B model", 70e9)):
    w16 = params * 2; w4 = params * 0.5
    train = params * 16                       # bf16 weights + fp32 master + grads + Adam m, v
    print(f"{name:11}  weights bf16 {gb(w16):7.1f} GB | 4-bit {gb(w4):6.1f} GB | train with Adam ~{gb(train):8.1f} GB")
print("bytes per parameter when training with Adam in mixed precision:")
for part, b in (("bf16 weights", 2), ("bf16 gradients", 2), ("fp32 master weights", 4), ("Adam m (fp32)", 4), ("Adam v (fp32)", 4)):
    print(f"  {part:20} {b}")
print("  total               ", 2 + 2 + 4 + 4 + 4, "(activations come on top)")`;
const OUT_MEM = String.raw`GPT-2 small  weights bf16     0.2 GB | 4-bit    0.1 GB | train with Adam ~     2.0 GB
7B model     weights bf16    14.0 GB | 4-bit    3.5 GB | train with Adam ~   112.0 GB
70B model    weights bf16   140.0 GB | 4-bit   35.0 GB | train with Adam ~  1120.0 GB
bytes per parameter when training with Adam in mixed precision:
  bf16 weights         2
  bf16 gradients       2
  fp32 master weights  4
  Adam m (fp32)        4
  Adam v (fp32)        4
  total                16 (activations come on top)`;
const PY_KV = String.raw`def kv_bytes(layers, kv_heads, head_dim, tokens, batch=1, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per    # 2 = keys and values
per_token = kv_bytes(32, 32, 128, 1)
print(f"7B-style model (32 layers, 32 heads x 128): {per_token / 2**20:.2f} MiB per token")
for tokens in (4096, 32768):
    print(f"  {tokens:6,} tokens: {kv_bytes(32, 32, 128, tokens) / 2**30:5.1f} GiB per sequence")
print(f"with grouped-query attention (8 KV heads): {kv_bytes(32, 8, 128, 32768) / 2**30:.1f} GiB at 32,768 tokens")
free = 80 - 14                                 # H100 80 GB minus 14 GB of bf16 weights
print(f"users at 4,096 tokens on one 80 GB GPU: {int(free * 1e9 // kv_bytes(32, 32, 128, 4096))} (full heads), "
      f"{int(free * 1e9 // kv_bytes(32, 8, 128, 4096))} (8 KV heads)")`;
const OUT_KV = String.raw`7B-style model (32 layers, 32 heads x 128): 0.50 MiB per token
   4,096 tokens:   2.0 GiB per sequence
  32,768 tokens:  16.0 GiB per sequence
with grouped-query attention (8 KV heads): 4.0 GiB at 32,768 tokens
users at 4,096 tokens on one 80 GB GPU: 30 (full heads), 122 (8 KV heads)`;
const PY_DEV = String.raw`device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
model = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).to(device)
xb = torch.randn(256, 1024).to(device, non_blocking=True)   # non_blocking pairs with pinned memory
t = time.perf_counter(); model(xb); first = time.perf_counter() - t
t = time.perf_counter()
for _ in range(10): model(xb)
if device.type == "cuda":
    torch.cuda.synchronize()                   # GPU work is queued; wait before reading the clock
later = (time.perf_counter() - t) / 10
print(f"first call {first * 1000:.1f} ms, later calls {later * 1000:.1f} ms each  (always warm up before timing)")
print("parameters on", next(model.parameters()).device, "| batch on", xb.device)
try:
    torch.randn(2, 2, device="meta") + torch.randn(2, 2)
except Exception as e:
    print("mixing devices fails:", type(e).__name__)`;
const OUT_DEV = String.raw`device: cpu
first call 15.1 ms, later calls 9.9 ms each  (always warm up before timing)
parameters on cpu | batch on cpu
mixing devices fails: RuntimeError`;
const PY_BATCH = String.raw`lin = nn.Linear(4096, 4096, bias=False)
with torch.inference_mode():
    for bs in (1, 8, 64, 512):
        x = torch.randn(bs, 4096)
        s = timed(lambda: lin(x), 10)
        flops = 2 * bs * 4096 * 4096
        moved = (4096 * 4096 + 2 * bs * 4096) * 4
        print(f"batch {bs:3}: {flops / s / 1e9:6.1f} GFLOP/s  intensity {flops / moved:6.1f} FLOPs/byte")`;
const OUT_BATCH = String.raw`batch   1:   36.4 GFLOP/s  intensity    0.5 FLOPs/byte
batch   8:  103.1 GFLOP/s  intensity    4.0 FLOPs/byte
batch  64:  339.8 GFLOP/s  intensity   31.0 FLOPs/byte
batch 512:  465.5 GFLOP/s  intensity  204.8 FLOPs/byte`;
const PY_COST = String.raw`def train_flops(params, tokens): return 6 * params * tokens       # 2 forward + 4 backward per param per token
def gpu_hours(flops, tflops=989, mfu=0.4): return flops / (tflops * 1e12 * mfu) / 3600
for name, N, D in (("GPT-2 small, 10B tokens", 124e6, 10e9), ("7B model, 2T tokens", 7e9, 2e12), ("70B model, 15T tokens", 70e9, 15e12)):
    f = train_flops(N, D)
    print(f"{name:24} {f:.2e} FLOPs  ->  {gpu_hours(f):12,.0f} H100-hours at 40% utilisation")
f = train_flops(7e9, 2e12)
print(f"the 7B run on 1,024 H100s: {gpu_hours(f) / 1024:.1f} hours of wall-clock time ({gpu_hours(f) / 1024 / 24:.1f} days)")
print(f"one token through a 7B model at inference: {2 * 7e9:.1e} FLOPs")
print(f"generating 1 token reads all 14 GB of weights: at 3.35 TB/s that is at most {3.35e12 / 14e9:.0f} tokens/s per sequence")`;
const OUT_COST = String.raw`GPT-2 small, 10B tokens  7.44e+18 FLOPs  ->             5 H100-hours at 40% utilisation
7B model, 2T tokens      8.40e+22 FLOPs  ->        58,982 H100-hours at 40% utilisation
70B model, 15T tokens    6.30e+24 FLOPs  ->     4,423,660 H100-hours at 40% utilisation
the 7B run on 1,024 H100s: 57.6 hours of wall-clock time (2.4 days)
one token through a 7B model at inference: 1.4e+10 FLOPs
generating 1 token reads all 14 GB of weights: at 3.35 TB/s that is at most 239 tokens/s per sequence`;
const PY_MULTI = String.raw`torch.manual_seed(0)
net = nn.Linear(10, 1); X = torch.randn(64, 10); Y = torch.randn(64, 1)
loss_fn = nn.MSELoss()
net.zero_grad(); loss_fn(net(X), Y).backward()
full = net.weight.grad.clone()
net.zero_grad()
for i in range(4):                               # 4 micro-batches of 16
    xb, yb = X[i * 16:(i + 1) * 16], Y[i * 16:(i + 1) * 16]
    (loss_fn(net(xb), yb) / 4).backward()        # divide so the sum is an average
print("gradient accumulation, 4 x 16 == 64 at once:", torch.allclose(full, net.weight.grad, atol=1e-6))
P, gpus = 7e9, 8
plain = P * 16
print(f"7B training state {plain / 1e9:.0f} GB; per GPU with {gpus} GPUs:")
for name, per in (("data parallel (full copy each)", plain),
                  ("ZeRO-1 (split optimizer)", P * 4 + P * 12 / gpus),
                  ("ZeRO-2 (+ split gradients)", P * 2 + P * 14 / gpus),
                  ("ZeRO-3 / FSDP (split all)", plain / gpus)):
    print(f"  {name:32} {per / 1e9:6.1f} GB")`;
const OUT_MULTI = String.raw`gradient accumulation, 4 x 16 == 64 at once: True
7B training state 112 GB; per GPU with 8 GPUs:
  data parallel (full copy each)    112.0 GB
  ZeRO-1 (split optimizer)           38.5 GB
  ZeRO-2 (+ split gradients)         26.2 GB
  ZeRO-3 / FSDP (split all)          14.0 GB`;
const PY_QUANT = String.raw`import io
def size_mb(m):
    buf = io.BytesIO(); torch.save(m.state_dict(), buf); return buf.getbuffer().nbytes / 1e6
torch.manual_seed(0)
fp32 = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(), nn.Linear(4096, 1024)).eval()
int8 = torch.ao.quantization.quantize_dynamic(fp32, {nn.Linear}, dtype=torch.qint8)
x = torch.randn(64, 1024)
with torch.inference_mode():
    a, b = fp32(x), int8(x)
    t32, t8 = timed(lambda: fp32(x), 20), timed(lambda: int8(x), 20)
print(f"size: float32 {size_mb(fp32):.1f} MB, int8 {size_mb(int8):.1f} MB")
print(f"speed on this CPU: float32 {t32 * 1000:.2f} ms, int8 {t8 * 1000:.2f} ms")
print(f"max difference in outputs: {(a - b).abs().max().item():.3f} on values up to {a.abs().max().item():.2f}")`;
const OUT_QUANT = String.raw`size: float32 33.6 MB, int8 8.4 MB
speed on this CPU: float32 4.36 ms, int8 1.44 ms
max difference in outputs: 0.023 on values up to 1.08`;
const GPU_PY_PRACTICE = String.raw`# P1. FLOPs of one layer, and its time on an H100 at full BF16 speed
flops = 2 * 64 * 4096 * 4096
print("P1", f"{flops:,}", f"{flops / 989e12 * 1e6:.2f} microseconds")
# P2. memory of a 13B model
P = 13e9
print("P2", f"bf16 {P * 2 / 1e9:.0f} GB", f"4-bit {P * 0.5 / 1e9:.1f} GB", f"Adam training {P * 16 / 1e9:.0f} GB")
# P3. KV cache: 40 layers, 40 heads x 128, 8,192 tokens, fp16
kv = 2 * 40 * 40 * 128 * 8192 * 2
print("P3", f"{kv / 2**30:.2f} GiB")
# P4. training compute for 1B parameters on 20B tokens
f = 6 * 1e9 * 20e9
print("P4", f"{f:.1e} FLOPs", f"{f / (989e12 * 0.4) / 3600:.0f} H100-hours")
# P5. roofline: 50 FLOPs per byte on an H100
ai = 50
print("P5", f"{min(989, ai * 3.35):.1f} TFLOP/s", "memory-bound" if ai < 989 / 3.35 else "compute-bound")`;
const GPU_OUT_PRACTICE = String.raw`P1 2,147,483,648 2.17 microseconds
P2 bf16 26 GB 4-bit 6.5 GB Adam training 208 GB
P3 6.25 GiB
P4 1.2e+20 FLOPs 84 H100-hours
P5 167.5 TFLOP/s memory-bound`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['parallelism: vectorising and threads', PY_PAR],
  ['counting and measuring FLOPs', PY_FLOPS],
  ['bandwidth, arithmetic intensity, roofline', PY_BW],
  ['number formats', PY_DTYPE],
  ['model memory: run and train', PY_MEM],
  ['the KV cache', PY_KV],
  ['device code and timing', PY_DEV],
  ['batching and utilisation', PY_BATCH],
  ['training cost: 6 N D', PY_COST],
  ['accumulation, data parallel, ZeRO', PY_MULTI],
  ['int8 quantisation', PY_QUANT],
  ['practice: solutions', GPU_PY_PRACTICE],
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

const GPU_QA = [
  card('1. Why are GPUs faster than CPUs for deep learning?', 'Neural networks are mostly matrix products: the same multiply-add on millions of independent numbers. GPUs have thousands of simple cores and tensor cores for exactly that (H100: 989 TFLOP/s in bf16, against about 0.5 measured on this 4-core CPU), plus much higher memory bandwidth.'),
  card('2. How many FLOPs is a matrix product? A forward pass?', 'An (m × k) by (k × n) product is 2·m·k·n FLOPs. A Transformer forward pass is about 2 FLOPs per parameter per token; training about 6 (forward 2, backward 4), so training ≈ 6·N·D (step 9).'),
  card('3. What is arithmetic intensity, and what does memory-bound mean?', 'FLOPs per byte moved. If it is below the chip’s ridge point (H100: 989 ÷ 3.35 = 295), memory bandwidth limits speed and the cores wait: element-wise ops, LayerNorm, and generating tokens one at a time. Above it, compute limits speed (step 3).'),
  card('4. bfloat16 or float16?', 'Both use 2 bytes. float16 has more precision but overflows above 65,504 (70,000 became inf), so training needs loss scaling. bfloat16 keeps float32’s range with less precision (1.001 became 1.0), so it trains stably without scaling; it is the default for LLMs (step 4).'),
  card('5. How much GPU memory does a 7B model need?', 'To run: 2 bytes per parameter in bf16, 14 GB, plus the KV cache (0.5 MiB per token in a 7B-style model, 16 GiB at 32k tokens). To train with Adam: about 16 bytes per parameter, 112 GB, plus activations (steps 5 and 6).'),
  card('6. What is the KV cache and how do you shrink it?', 'Stored keys and values of earlier tokens, 2 × layers × KV heads × head size × bytes per token. Shrink it with grouped- or multi-query attention (8 KV heads: 4× smaller), 8-bit cache, sliding windows and paged storage (vLLM).'),
  card('7. How do you time GPU code correctly?', 'Warm up first (first call 15.1 ms against 9.9 here), and call torch.cuda.synchronize() before reading the clock, because GPU work is asynchronous. Avoid .item() and prints inside the loop, since each forces a wait (step 7).'),
  card('8. Why does batching speed things up, and what is the cost?', 'Each weight read is reused for every row, raising arithmetic intensity: on this CPU a Linear layer went from 36 to 466 GFLOP/s between batch 1 and 512. The cost is latency per request, so servers balance the two with continuous batching (step 8).'),
  card('9. A model does not fit on one GPU. What are your options?', 'For training: gradient accumulation for batch size, activation checkpointing, ZeRO / FSDP to split state (7B: 112 → 14 GB per GPU on 8), then tensor and pipeline parallelism. For inference: quantise (4-bit 7B ≈ 3.5 GB) or split across GPUs (step 10).'),
  card('10. Estimate the cost of training a 1B model on 20B tokens.', '6 × 10⁹ × 2 × 10¹⁰ = 1.2 × 10²⁰ FLOPs. At 40% of 989 TFLOP/s, about 84 H100-hours (exercise 4). Then multiply by the hourly price, and add time for experiments and failed runs.'),
];

const GPU_PRACTICE_CARDS = [
  card('1. FLOPs and time', 'A batch of 64 through Linear(4096, 4096). How many FLOPs? How long on an H100 at 989 TFLOP/s?'),
  card('2. Size a 13B model', 'Memory for bf16 weights, for 4-bit weights, and for training with Adam at 16 bytes per parameter.'),
  card('3. KV cache', '40 layers, 40 heads of 128, 8,192 tokens, 16-bit. How big is the cache for one sequence?'),
  card('4. Training cost', '1B parameters, 20B tokens, H100 at 989 TFLOP/s and 40% utilisation. How many FLOPs and H100-hours?'),
  card('5. Roofline', 'A kernel does 50 FLOPs per byte. On an H100 (989 TFLOP/s, 3.35 TB/s), what speed can it reach at most, and what limits it?'),
  card('6. Say it out loud', 'Explain to a friend why a chatbot answers one user at about the same cost per word as many users at once.', 'keep'),
];

// ---------------------------------------------------------------- views
/** Bound of a kernel on an H100: memory or compute. */
const bound = (i: number): Tone => (i < 2 ? 'drop' : 'keep');

export const lesson: Lesson = {
  id: '06-gpu-computing',
  code,
  factsTitle: 'GPU computing',
  factsFoot: 'Count the FLOPs, count the bytes, and the slower of the two sets your speed; count the bytes per parameter, and that sets your memory.',
  steps: [
  {
    label: 'Parallelism',
    title: 'Why GPUs: many simple workers doing the same thing at once',
    kind: 'Concept',
    body: [
      'Neural networks are mostly the same small sum repeated millions of times: multiply, add, repeat. Such work splits into independent pieces. Even on a CPU this shows: doubling 1 million numbers in a Python loop took 47.4 ms, and as one vectorised operation 0.81 ms, about <strong>59 times faster</strong>, because the whole array is handed to fast compiled code that uses wide CPU instructions.',
      'More workers help too. A 1024 × 1024 matrix product took 16.4 ms on 1 thread, 8.4 ms on 2 and <strong>4.3 ms on 4</strong>: almost perfect scaling, because each thread computes its own block of the answer.',
      'A CPU has a handful of strong cores built for complicated, branching work. A GPU has thousands of simple ones: <strong>16,384</strong> CUDA cores on an RTX 4090 and 16,896 on an H100 SXM, all running the same instruction on different numbers. That design is a poor fit for a web server and an excellent fit for matrix products.',
    ],
    example: { title: 'Threads, measured', steps: [
      '1 thread: 16.4 ms.',
      '2 threads: 8.4 ms, 1.95 times faster.',
      '4 threads: 4.3 ms, 3.8 times faster.',
      'A GPU takes this to thousands of workers.',
    ] },
    note: { title: 'In AI', text: 'This lesson runs on a CPU because no GPU was available here, so GPU numbers come from published specifications and are used in arithmetic. The methods (counting FLOPs and bytes) are exactly what you would use on a GPU.' },
    plain: [
      { term: 'vectorisation', means: 'Running one operation on a whole array instead of a Python loop.', everyday: 'Stamping a whole sheet of labels at once.', ai: 'Why NumPy and PyTorch code avoids Python loops.' },
      { term: 'CUDA core', means: 'One of the simple arithmetic units on an NVIDIA GPU.', everyday: 'One worker on a huge assembly line.', ai: 'Thousands of them run matrix products in parallel.' },
      { term: 'data parallelism (in hardware)', means: 'Doing the same operation on many numbers at once.', everyday: 'A class all solving the same sum with different numbers.', ai: 'SIMD on CPUs, SIMT on GPUs.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Loop vs vectorised', value: '59× faster' },
      { label: '4 threads vs 1', value: '3.8× faster' },
      { label: 'RTX 4090 cores', value: '16,384', hot: true },
      { label: 'This machine', value: '4 CPU threads' },
    ],
    view: () => row(
      table({ title: '1024 × 1024 matrix product, this CPU', cols: ['ms', 'speed-up'],
        rows: [['16.4', '1.0×'], ['8.4', '1.95×'], ['4.3', '3.8×']], lead: (i) => `${[1, 2, 4][i]} thread${i ? 's' : ''}`, rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_PAR, 'python', 'parallel.py'), output(OUT_PAR, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'FLOPs',
    title: 'Counting FLOPs: how much work a model does',
    kind: 'Step',
    body: [
      'Speed is measured in <strong>FLOP/s</strong>, floating-point operations per second. A matrix product of (m × k) by (k × n) does <strong>2·m·k·n</strong> FLOPs: each of the m·n answers needs k multiplies and k adds. A 1024 × 1024 product is 2,147,483,648 FLOPs, about 2.1 GFLOPs.',
      'Divide FLOPs by the time measured to get the speed achieved. This CPU reached about 512 GFLOP/s at size 1024, or <strong>0.5 TFLOP/s</strong>. Small products (size 256) are less efficient, because there is too little work to keep all the cores busy and overheads dominate.',
      'Published peaks for comparison: RTX 4090 about 82.6 TFLOP/s in float32; H100 SXM 67 TFLOP/s in float32 and <strong>989 TFLOP/s</strong> in bfloat16 on its tensor cores (NVIDIA lists 1,979 “with sparsity”, which only applies to specially pruned weights). That is roughly 2,000 times this CPU, and why one GPU replaces a rack of CPUs for training.',
    ],
    example: { title: 'Time for one layer on an H100', steps: [
      'Batch 64 through Linear(4096, 4096): 2 × 64 × 4096 × 4096 = 2,147,483,648 FLOPs.',
      'At 989 × 10¹² FLOP/s: 2.15 × 10⁹ ÷ 9.89 × 10¹⁴.',
      '= about <strong>2.2 microseconds</strong> (exercise 1).',
      'Real runs reach only part of the peak (step 9 uses 40%).',
    ] },
    note: { title: 'Watch out', text: 'Spec sheets quote the best case: special number formats, sparsity, perfect sizes. When comparing hardware, check which number format and whether “with sparsity” applies, or you will overestimate by 2× or more.' },
    plain: [
      { term: 'FLOP', means: 'One floating-point operation: an add or a multiply.', everyday: 'One sum on a calculator.', ai: 'Models are sized in FLOPs per token.' },
      { term: 'tensor cores', means: 'GPU units that do small matrix products in one step in low precision.', everyday: 'A machine that stamps a whole grid of sums at once.', ai: 'Where most of an H100’s 989 TFLOP/s comes from.' },
      { term: 'peak vs achieved', means: 'The maximum on paper versus what real code reaches.', everyday: 'A car’s top speed versus your average on a commute.', ai: 'Measured as utilisation (MFU).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Matmul FLOPs', value: '2·m·k·n' },
      { label: 'This CPU', value: '≈ 0.5 TFLOP/s' },
      { label: 'H100 BF16 (dense)', value: '989 TFLOP/s', hot: true },
      { label: 'RTX 4090 FP32', value: '≈ 82.6 TFLOP/s' },
    ],
    view: () => row(
      table({ title: 'peak speed, TFLOP/s', cols: ['TFLOP/s', 'source'],
        rows: [['0.5', 'measured here'], ['82.6', '16,384 cores × 2 × 2.52 GHz'], ['67', 'NVIDIA spec'], ['989', 'NVIDIA spec, 1,979 ÷ 2']],
        lead: (i) => ['4-core CPU, float32', 'RTX 4090, float32', 'H100 SXM, float32', 'H100 SXM, bfloat16 tensor cores'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 0 ? 'a' : '') }),
      col(codeBox(PY_FLOPS, 'python', 'flops.py'), output(OUT_FLOPS, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 7 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Bandwidth',
    title: 'Memory bandwidth and arithmetic intensity: the roofline',
    kind: 'Concept',
    body: [
      'Arithmetic is not always the limit. Every number must also be <strong>moved</strong> from memory to the cores. Adding two vectors of 50 million floats does one FLOP per 12 bytes moved (read a, read b, write the result): this CPU moved 16.5 GB/s and so reached only 1.37 GFLOP/s, hundreds of times below its matmul speed. The cores were waiting for data.',
      'The ratio FLOPs ÷ bytes is the <strong>arithmetic intensity</strong>. Vector add: 0.083. A 4096 matrix product: 683, because each number read is reused thousands of times. A chip has a <strong>ridge point</strong> where the two limits meet: H100 = 989 TFLOP/s ÷ 3.35 TB/s = <strong>295 FLOPs per byte</strong>. Below it, a kernel is <strong>memory-bound</strong>; above it, compute-bound.',
      'This is the roofline model: attainable speed = min(peak FLOP/s, intensity × bandwidth). On an H100 the vector add reaches at most 0.28 TFLOP/s, while the big matmul can reach the full 989. Element-wise operations (activations, LayerNorm, adding residuals) are memory-bound, which is why frameworks <strong>fuse</strong> them into one pass and why FlashAttention avoids writing the attention grid to memory.',
    ],
    example: { title: 'Intensity of a 4096 matmul', steps: [
      'FLOPs: 2 × 4096³ = 1.37 × 10¹¹.',
      'Bytes: three 4096 × 4096 float32 matrices = 3 × 4096² × 4 = 2.0 × 10⁸.',
      'Intensity: 1.37 × 10¹¹ ÷ 2.0 × 10⁸ = 683 FLOPs per byte.',
      '683 > 295, so it is compute-bound on an H100.',
    ] },
    note: { title: 'In AI', text: 'When people say “LLM inference is memory-bound”, this is what they mean: generating one token reads every weight once but does only about 2 FLOPs per weight, far below the ridge point (step 9).' },
    plain: [
      { term: 'memory bandwidth', means: 'How many bytes per second can move between memory and the cores.', everyday: 'How wide the road to the factory is.', ai: 'H100: 3.35 TB/s; RTX 4090: 1,008 GB/s.' },
      { term: 'arithmetic intensity', means: 'FLOPs done per byte moved.', everyday: 'How much cooking you do per trip to the shop.', ai: 'Decides whether a kernel is memory- or compute-bound.' },
      { term: 'kernel fusion', means: 'Combining several operations into one pass over memory.', everyday: 'Doing all your errands in one trip.', ai: 'torch.compile and FlashAttention do this.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Vector add here', value: '16.5 GB/s, 1.37 GFLOP/s' },
      { label: 'Intensity, add', value: '0.083' },
      { label: 'Intensity, matmul 4096', value: '683' },
      { label: 'H100 ridge point', value: '295 FLOPs/byte', hot: true },
    ],
    view: () => row(
      table({ title: 'roofline on an H100: min(989, intensity × 3.35)', cols: ['FLOPs per byte', 'at most TFLOP/s', 'limited by'],
        rows: [['0.083', '0.28', 'memory'], ['50', '167.5', 'memory'], ['683', '989', 'compute']],
        lead: (i) => ['vector add', 'exercise 5', 'matmul 4096'][i], rowTone: (i) => bound(i === 2 ? 2 : 0) }),
      col(codeBox(PY_BW, 'python', 'roofline.py'), output(OUT_BW, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Number formats',
    title: 'Number formats: float32, float16, bfloat16, int8',
    kind: 'Concept',
    body: [
      'Fewer bytes per number means half the memory, half the data to move and, on tensor cores, much faster maths. float32 takes 4 bytes; <strong>float16</strong> and <strong>bfloat16</strong> take 2; int8 takes 1. The two 16-bit formats spend their bits differently.',
      '<strong>float16</strong> keeps more precision but its largest value is 65,504: 70,000 became <strong>inf</strong>. A large activation or loss overflows, which is why float16 training needs loss scaling. <strong>bfloat16</strong> keeps float32’s range (up to 3.4 × 10³⁸, so 70,000 became 70,144) and gives up precision: 1.001 became exactly 1.0, while float16 kept 1.00098.',
      'In a matrix product, bfloat16 was about 8 times less precise than float16 here (max error 0.31 against 0.04 on values up to 117), and still fine for neural networks, which tolerate noise. Its range makes training stable without loss scaling, so bfloat16 is the standard for training LLMs. Lower still, FP8 and int8/4-bit formats are used for inference (step 11).',
    ],
    example: { title: 'Why 70,000 became 70,144', steps: [
      'bfloat16 has only 8 bits of precision (7 stored).',
      'Between 65,536 and 131,072 it can only store multiples of 512.',
      '70,000 ÷ 512 = 136.7, rounds to 137; 137 × 512 = 70,144.',
      'float16 cannot reach 70,000 at all: inf.',
    ] },
    note: { title: 'Watch out', text: 'Mixed precision keeps sensitive parts in float32: the master copy of the weights, the optimizer state, softmax and loss sums. torch.autocast picks the format per operation for you.' },
    plain: [
      { term: 'float16', means: '16-bit float with more precision but a maximum of 65,504.', everyday: 'A fine ruler that is only 65 cm long.', ai: 'Needs loss scaling when training.' },
      { term: 'bfloat16', means: '16-bit float with float32’s range and less precision.', everyday: 'A long tape measure with coarse marks.', ai: 'The standard format for LLM training.' },
      { term: 'mixed precision', means: 'Doing most maths in 16-bit while keeping key values in 32-bit.', everyday: 'Rough sketches, careful final drawing.', ai: 'torch.autocast; about 2× faster training.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Bytes', value: '4 / 2 / 2 / 1' },
      { label: '70,000 in float16', value: 'inf', hot: true },
      { label: '70,000 in bfloat16', value: '70,144' },
      { label: '1.001 in bfloat16', value: '1.0' },
    ],
    view: () => row(
      table({ title: 'number formats', cols: ['bytes', 'largest value', 'note'],
        rows: [['4', '3.4 × 10³⁸', 'reference'], ['2', '65,504', 'overflows; loss scaling'], ['2', '3.4 × 10³⁸', 'coarse; LLM training'], ['1', '127', 'inference, with scales']],
        lead: (i) => ['float32', 'float16', 'bfloat16', 'int8'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DTYPE, 'python', 'dtypes.py'), output(OUT_DTYPE, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Model memory',
    title: 'How much memory a model needs: to run, and to train',
    kind: 'Step',
    body: [
      'Running a model needs at least its weights in memory: <strong>parameters × bytes per parameter</strong>. A 7B model in bfloat16 is 7 × 10⁹ × 2 = <strong>14 GB</strong>; quantised to 4 bits, 3.5 GB. A 70B model is 140 GB in bfloat16, more than one 80 GB H100 holds, so it must be split or quantised.',
      'Training needs far more. With Adam in mixed precision each parameter carries about <strong>16 bytes</strong>: bf16 weights 2, bf16 gradients 2, a float32 master copy 4, and Adam’s two running averages 4 + 4. A 7B model needs about 112 GB before counting activations: more than any single GPU, which is why training is spread over many (step 10).',
      'Activations (the values saved during the forward pass for backward) come on top and grow with batch size and sequence length. <strong>Activation checkpointing</strong> saves only some of them and recomputes the rest during backward, trading about 30% more compute for much less memory.',
    ],
    example: { title: 'A 7B model', steps: [
      'Inference, bf16: 7 × 10⁹ × 2 bytes = 14 GB (plus the KV cache, step 6).',
      'Inference, 4-bit: 7 × 10⁹ × 0.5 = 3.5 GB: fits a laptop GPU.',
      'Training with Adam: 7 × 10⁹ × 16 = 112 GB plus activations.',
      'Rule of thumb: run ≈ 2 bytes/param, train ≈ 16 bytes/param.',
    ] },
    note: { title: 'In AI', text: 'Fine-tuning methods such as LoRA freeze the base weights and train small added matrices, so gradients and Adam state are needed only for those: a 7B model can then be fine-tuned on one 24 GB GPU, especially with a 4-bit base (QLoRA).' },
    plain: [
      { term: 'bytes per parameter', means: 'The memory each weight costs, including its training state.', everyday: 'Rent per room, including furniture and storage.', ai: '2 to run in bf16, about 16 to train with Adam.' },
      { term: 'activations', means: 'Intermediate values saved in the forward pass for backward.', everyday: 'Notes kept so you can retrace your steps.', ai: 'Grow with batch size and sequence length.' },
      { term: 'activation checkpointing', means: 'Saving fewer activations and recomputing the rest.', everyday: 'Keeping only chapter summaries and rereading when needed.', ai: 'Fits bigger models or batches in memory.' },
    ],
    lines: part(5),
    facts: [
      { label: '7B, bf16', value: '14 GB' },
      { label: '7B, 4-bit', value: '3.5 GB' },
      { label: '7B, training', value: '≈ 112 GB', hot: true },
      { label: 'Bytes per param (Adam)', value: '16' },
    ],
    view: () => row(
      table({ title: 'memory before activations', cols: ['bf16 weights', '4-bit weights', 'training (Adam)'],
        rows: [['0.25 GB', '0.06 GB', '2.0 GB'], ['14 GB', '3.5 GB', '112 GB'], ['140 GB', '35 GB', '1,120 GB']],
        lead: (i) => ['GPT-2 small (124M)', '7B', '70B'][i], colTone: (j) => (j === 2 ? 'hot' : '') }),
      col(codeBox(PY_MEM, 'python', 'model_memory.py'), output(OUT_MEM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 9 ? 'hot' : '') })),
    ),
  },
  {
    label: 'KV cache',
    title: 'The KV cache: memory that grows with every token',
    kind: 'Step',
    body: [
      'During generation each layer keeps the keys and values of all earlier tokens (Transformers lesson, step 11). Size = <strong>2 × layers × KV heads × head size × tokens × bytes</strong>. For a 7B-style model (32 layers, 32 heads of 128, 16-bit) that is 0.5 MiB per token: 2 GiB for a 4,096-token conversation and <strong>16 GiB</strong> at 32,768 tokens, more than the 14 GB of weights.',
      'This is what limits how many users one GPU can serve. With 66 GB left after the weights on an 80 GB card, about <strong>30</strong> conversations of 4,096 tokens fit.',
      '<strong>Grouped-query attention</strong> (GQA) lets several query heads share one set of keys and values. With 8 KV heads instead of 32, the cache is 4 times smaller (4 GiB at 32,768 tokens) and the same GPU holds about <strong>122</strong> conversations. Most current open models use GQA; serving systems such as vLLM also store the cache in pages so memory is not wasted.',
    ],
    example: { title: '0.5 MiB per token', steps: [
      '2 (keys and values) × 32 layers × 32 heads × 128 numbers = 262,144 numbers.',
      '× 2 bytes = 524,288 bytes = 0.5 MiB.',
      '× 4,096 tokens = 2 GiB per conversation.',
      'With 8 KV heads: ÷ 4.',
    ] },
    note: { title: 'In AI', text: 'Long context windows are expensive mainly because of this cache. Quantising the cache to 8 bits, sliding-window attention and GQA (or its stronger form, multi-query attention with one KV head) are the usual ways to shrink it.' },
    plain: [
      { term: 'KV cache', means: 'Saved keys and values of earlier tokens, reused for each new token.', everyday: 'Notes from the conversation so far, so you do not replay it.', ai: 'Its size limits users per GPU and context length.' },
      { term: 'grouped-query attention', means: 'Several query heads sharing the same keys and values.', everyday: 'Four students sharing one textbook.', ai: 'Cuts the KV cache by the group size.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Per token', value: '0.5 MiB' },
      { label: '32,768 tokens', value: '16 GiB', hot: true },
      { label: 'With GQA (8 KV heads)', value: '4 GiB' },
      { label: 'Users at 4,096 tokens', value: '30 → 122' },
    ],
    view: () => row(
      table({ title: 'KV cache of a 7B-style model, 16-bit', cols: ['4,096 tokens', '32,768 tokens', 'users at 4,096 on 80 GB'],
        rows: [['2 GiB', '16 GiB', '30'], ['0.5 GiB', '4 GiB', '122']], lead: (i) => ['32 KV heads', '8 KV heads (GQA)'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_KV, 'python', 'kv_cache.py'), output(OUT_KV, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Device code',
    title: 'Writing and timing device code',
    kind: 'Step',
    body: [
      'Device-agnostic PyTorch picks the device once, then moves the model and every batch there with <code>.to(device)</code>. Mixing devices raises a RuntimeError. Copying from CPU to GPU is slow compared with GPU maths, so load data with <code>pin_memory=True</code> and copy with <code>non_blocking=True</code>, and keep tensors on the GPU between steps.',
      'Timing has two traps. First, the <strong>first call is slow</strong>: here 15.1 ms against 9.9 ms for later calls, because of memory allocation and library setup (on a GPU, also kernel loading and tuning). Always warm up before measuring.',
      'Second, GPU work is <strong>asynchronous</strong>: Python queues the kernels and moves on at once, so a timer can stop before the GPU has finished. Call <code>torch.cuda.synchronize()</code> before reading the clock, or use CUDA events. Anything that needs a value on the CPU, such as <code>loss.item()</code> or printing, also forces a wait, so avoid it inside tight loops.',
    ],
    example: { title: 'Correct GPU timing', steps: [
      'Run the step a few times to warm up.',
      'torch.cuda.synchronize(); t = time.perf_counter().',
      'Run the step N times.',
      'torch.cuda.synchronize(); elapsed = (time.perf_counter() − t) / N.',
    ] },
    note: { title: 'Watch out', text: 'Calling loss.item() every step makes the CPU wait for the GPU each time and can cut throughput noticeably. Add up losses as tensors and read them every few hundred steps.' },
    plain: [
      { term: 'asynchronous execution', means: 'The CPU queues GPU work and continues without waiting.', everyday: 'Dropping off laundry and leaving before it is done.', ai: 'Why GPU timing needs synchronize().' },
      { term: 'pinned memory', means: 'CPU memory locked in place so the GPU can copy from it directly.', everyday: 'A loading dock reserved for one truck.', ai: 'Faster, overlappable CPU-to-GPU copies.' },
      { term: 'warm-up', means: 'Running code once before timing it.', everyday: 'Letting the engine warm before a race.', ai: 'Avoids counting one-time setup.' },
    ],
    lines: part(7),
    facts: [
      { label: 'First call', value: '15.1 ms', hot: true },
      { label: 'Later calls', value: '9.9 ms' },
      { label: 'Mixing devices', value: 'RuntimeError' },
      { label: 'GPU timing', value: 'synchronize first' },
    ],
    view: () => row(
      table({ title: 'device habits', cols: ['why'],
        rows: [['works with or without a GPU'], ['one setting moves all weights'], ['faster copies that overlap compute'], ['GPU work is queued, not finished'], ['each one waits for the GPU']],
        lead: (i) => ['device = cuda if available else cpu', 'model.to(device)', 'pin_memory + non_blocking', 'synchronize before timing', 'avoid .item() in hot loops'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_DEV, 'python', 'device.py'), output(OUT_DEV, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Batching',
    title: 'Batching: the cheapest way to use the hardware well',
    kind: 'Step',
    body: [
      'A Linear(4096, 4096) layer must read its 16.8 million weights for every call, whatever the batch size. With one row, that is 0.5 FLOPs per byte: memory-bound, and this CPU reached only <strong>36.4 GFLOP/s</strong>. With 512 rows the same weights serve 512 rows: intensity 205, and <strong>465.5 GFLOP/s</strong>, nearly the matmul peak of step 2.',
      'Throughput climbed 13 times between batch 1 and batch 512 because each weight read is reused more. On a GPU the effect is larger still, because the ridge point is higher (295 on an H100). This is the reason for training with batches and for serving systems that group many users’ requests (“continuous batching”).',
      'The cost is <strong>latency</strong>: a request may wait for a batch to fill, and a big batch takes longer per call. Interactive serving balances the two; offline jobs such as embedding millions of documents use the largest batch that fits in memory.',
    ],
    example: { title: 'Intensity at batch 64', steps: [
      'FLOPs: 2 × 64 × 4096 × 4096 = 2.15 × 10⁹.',
      'Bytes: weights 4096² × 4 = 67 MB, plus inputs and outputs 2 × 64 × 4096 × 4 = 2.1 MB.',
      'Intensity: 2.15 × 10⁹ ÷ 6.9 × 10⁷ = 31 FLOPs per byte.',
      'Measured: 339.8 GFLOP/s, between batch 8 and batch 512.',
    ] },
    note: { title: 'In AI', text: 'This explains why generating text for one user is memory-bound (batch 1, every weight read per token) and why LLM providers can serve many users nearly as cheaply as one.' },
    plain: [
      { term: 'batch size', means: 'How many examples are processed in one call.', everyday: 'How many cookies go in the oven at once.', ai: 'Bigger batches raise intensity and throughput.' },
      { term: 'continuous batching', means: 'Adding and removing requests from a running batch as they arrive and finish.', everyday: 'A bus that picks people up without waiting at the depot.', ai: 'How vLLM and similar servers keep GPUs busy.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Batch 1', value: '36.4 GFLOP/s' },
      { label: 'Batch 512', value: '465.5 GFLOP/s', hot: true },
      { label: 'Intensity 1 → 512', value: '0.5 → 205' },
      { label: 'Trade-off', value: 'latency' },
    ],
    view: () => row(
      table({ title: 'Linear(4096, 4096), this CPU', cols: ['GFLOP/s', 'FLOPs per byte'],
        rows: [['36.4', '0.5'], ['103.1', '4.0'], ['339.8', '31.0'], ['465.5', '204.8']], lead: (i) => `batch ${[1, 8, 64, 512][i]}`, rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_BATCH, 'python', 'batching.py'), output(OUT_BATCH, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Training compute',
    title: 'Estimating training cost: 6·N·D',
    kind: 'Step',
    body: [
      'Training a Transformer costs about <strong>6 FLOPs per parameter per token</strong>: 2 for the forward pass and 4 for backward. So total FLOPs ≈ 6 × N parameters × D tokens. GPT-2 small on 10 billion tokens: 7.4 × 10¹⁸. A 7B model on 2 trillion tokens: 8.4 × 10²². A 70B model on 15 trillion: 6.3 × 10²⁴.',
      'Divide by achieved speed. Real training reaches about 30-50% of peak (<strong>MFU</strong>, model FLOPs utilisation); at 40% of 989 TFLOP/s, GPT-2 small takes about 5 H100-hours, the 7B model about <strong>59,000</strong>, the 70B model about 4.4 million. On 1,024 H100s the 7B run takes about 58 hours, 2.4 days.',
      'Inference is different: about 2·N FLOPs per token (1.4 × 10¹⁰ for 7B), small, but every weight must be read for each generated token. At 3.35 TB/s, reading 14 GB caps one sequence at about <strong>239 tokens per second</strong>, whatever the FLOP/s. That memory limit, not arithmetic, sets the speed of a chatbot answering one user.',
    ],
    example: { title: 'The 7B run', steps: [
      '6 × 7 × 10⁹ × 2 × 10¹² = 8.4 × 10²² FLOPs.',
      'One H100 at 40%: 989 × 10¹² × 0.4 = 3.96 × 10¹⁴ FLOP/s.',
      '8.4 × 10²² ÷ 3.96 × 10¹⁴ = 2.1 × 10⁸ s = 58,982 hours.',
      '÷ 1,024 GPUs = 57.6 hours.',
    ] },
    note: { title: 'In AI', text: 'Scaling-law studies (such as Chinchilla) use the same formula to choose model size and data for a fixed budget; a common rule is about 20 tokens per parameter for compute-optimal training, though today’s models are trained on far more to make them cheaper to run.' },
    plain: [
      { term: '6·N·D', means: 'Training FLOPs ≈ 6 × parameters × training tokens.', everyday: 'Cost = price per item × items × a fixed factor.', ai: 'The standard back-of-envelope for training cost.' },
      { term: 'MFU', means: 'Model FLOPs utilisation: achieved FLOP/s ÷ peak.', everyday: 'How full the factory’s lines actually run.', ai: '30-50% is typical for large training runs.' },
      { term: 'GPU-hours', means: 'Number of GPUs × hours.', everyday: 'Person-hours for a project.', ai: 'How training budgets are quoted.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Training', value: '≈ 6·N·D FLOPs' },
      { label: '7B on 2T tokens', value: '≈ 59,000 H100-hours', hot: true },
      { label: 'On 1,024 GPUs', value: '≈ 2.4 days' },
      { label: 'One 7B sequence', value: '≤ 239 tokens/s' },
    ],
    view: () => row(
      table({ title: 'training cost at 40% of 989 TFLOP/s', cols: ['FLOPs', 'H100-hours'],
        rows: [['7.4 × 10¹⁸', '5'], ['8.4 × 10²²', '58,982'], ['6.3 × 10²⁴', '4,423,660']],
        lead: (i) => ['GPT-2 small, 10B tokens', '7B, 2T tokens', '70B, 15T tokens'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_COST, 'python', 'training_cost.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 1 || i === 5 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Many GPUs',
    title: 'Beyond one GPU: accumulation, data parallel, ZeRO and FSDP',
    kind: 'Concept',
    body: [
      '<strong>Gradient accumulation</strong> gets a big batch on a small GPU: run several micro-batches, add their gradients (dividing each loss by their number), then take one optimizer step. Four micro-batches of 16 gave exactly the same gradient as one batch of 64. It trades time for memory.',
      '<strong>Data parallel</strong> training puts a full copy of the model on each GPU, gives each a different slice of the batch, and averages the gradients across GPUs every step (an all-reduce, over fast links such as NVLink at 900 GB/s on the H100). It is simple, but every GPU must hold the full 112 GB of training state of a 7B model, which does not fit.',
      '<strong>ZeRO</strong> (DeepSpeed) and PyTorch’s <strong>FSDP</strong> split that state across the GPUs instead of copying it. With 8 GPUs: splitting the optimizer state leaves 38.5 GB each, also splitting gradients 26.2 GB, splitting everything (ZeRO-3 / FSDP) <strong>14 GB</strong>, at the cost of more communication. The largest models add tensor parallelism (splitting each matrix) and pipeline parallelism (splitting the layers).',
    ],
    example: { title: 'ZeRO-1 per GPU, 8 GPUs', steps: [
      'Weights and gradients, full copies: 2 + 2 = 4 bytes per parameter.',
      'Optimizer state 12 bytes, split 8 ways: 1.5 bytes.',
      '5.5 bytes × 7 × 10⁹ = 38.5 GB.',
      'ZeRO-3 splits all 16 bytes: 2 bytes × 7 × 10⁹ = 14 GB.',
    ] },
    note: { title: 'Watch out', text: 'When accumulating gradients, divide each micro-batch loss by the number of micro-batches (or scale the learning rate). Otherwise the gradient is 4 times too big and training behaves as if the learning rate were 4 times higher.' },
    plain: [
      { term: 'gradient accumulation', means: 'Adding gradients over several small batches before one update.', everyday: 'Saving coins in a jar, then paying once.', ai: 'Simulates large batches on small GPUs.' },
      { term: 'all-reduce', means: 'Combining values from every GPU and giving each the result.', everyday: 'Everyone reports their number and everyone gets the total.', ai: 'Averages gradients in data-parallel training.' },
      { term: 'FSDP / ZeRO', means: 'Splitting weights, gradients and optimizer state across GPUs.', everyday: 'Sharing one heavy load among several carriers.', ai: 'How models bigger than one GPU are trained.' },
    ],
    lines: part(10),
    facts: [
      { label: '4 × 16 vs 64', value: 'same gradient', hot: true },
      { label: 'Data parallel, 7B', value: '112 GB per GPU' },
      { label: 'ZeRO-1 / 2', value: '38.5 / 26.2 GB' },
      { label: 'ZeRO-3 / FSDP', value: '14 GB per GPU' },
    ],
    view: () => row(
      table({ title: '7B model with Adam, memory per GPU (8 GPUs)', cols: ['split', 'GB per GPU'],
        rows: [['nothing', '112.0'], ['optimizer state', '38.5'], ['+ gradients', '26.2'], ['+ weights', '14.0']],
        lead: (i) => ['data parallel', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3 / FSDP'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_MULTI, 'python', 'many_gpus.py'), output(OUT_MULTI, { title: 'Output', tone: (i) => (i === 0 || i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'In AI',
    title: 'Quantisation: smaller, faster models for inference',
    kind: 'Why it matters',
    body: [
      '<strong>Quantisation</strong> stores weights in fewer bits, with a scale factor to map them back. Dynamic int8 quantisation of the Linear layers of a small model, measured here: size 33.6 MB → <strong>8.4 MB</strong> (4 times smaller), time per batch 4.36 ms → <strong>1.44 ms</strong> on this CPU (3 times faster), and outputs within 0.023 of the original on values up to 1.08.',
      'For LLMs the same idea runs further: 8-bit, 4-bit (GPTQ, AWQ, the GGUF formats used by llama.cpp) and FP8 on new GPUs. A 7B model drops from 14 GB to about 3.5 GB at 4 bits, small enough for a laptop, usually with a small quality loss that should be measured on your own task.',
      'Putting the lesson together: to choose hardware, count the <strong>memory</strong> (weights + KV cache to serve, about 16 bytes per parameter to train), then the <strong>compute</strong> (6·N·D to train, 2·N per token to run), then check whether the work is memory- or compute-bound. Those three numbers answer most “which GPU and how many?” questions in interviews and in practice.',
    ],
    example: { title: 'Which GPU to serve a 7B model?', steps: [
      'Weights: 14 GB in bf16, or 3.5 GB in 4-bit.',
      'KV cache: 2 GiB per 4,096-token user (0.5 with GQA).',
      'A 24 GB RTX 4090: bf16 weights plus a few users, or 4-bit and many more.',
      'Speed for one user: bandwidth ÷ weight bytes: 1,008 GB/s ÷ 14 GB ≈ 72 tokens/s at most.',
    ] },
    note: { title: 'Watch out', text: 'PyTorch’s older torch.ao quantisation API used here warns that it is being retired; new projects use the torchao library, or the quantisation built into tools like Hugging Face transformers, vLLM and llama.cpp. The ideas are the same.' },
    plain: [
      { term: 'quantisation', means: 'Storing numbers in fewer bits, with a scale to recover their size.', everyday: 'Rounding prices to whole dollars to fit them on a small tag.', ai: 'int8, 4-bit and FP8 models.' },
      { term: 'dynamic quantisation', means: 'Weights stored in int8 ahead of time, activations quantised on the fly.', everyday: 'Pre-cut ingredients, the sauce mixed to order.', ai: 'An easy speed-up for Linear layers on CPU.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Size', value: '33.6 → 8.4 MB' },
      { label: 'CPU time', value: '4.36 → 1.44 ms', hot: true },
      { label: 'Max output change', value: '0.023' },
      { label: '7B at 4 bits', value: '≈ 3.5 GB' },
    ],
    view: () => row(
      col(
        table({ title: 'int8 dynamic quantisation, measured', cols: ['float32', 'int8'],
          rows: [['33.6 MB', '8.4 MB'], ['4.36 ms', '1.44 ms'], ['', 'within 0.023']], lead: (i) => ['size', 'time, batch 64', 'outputs'][i], colTone: (j) => (j === 1 ? 'keep' : '') }),
        callout('Count memory, then compute, then check memory- or compute-bound.', 'hot'),
      ),
      col(codeBox(PY_QUANT, 'python', 'quantise.py'), output(OUT_QUANT, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : 'hot') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about GPU computing',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 5 and 10 are the back-of-envelope questions ML engineers get: memory-bound or compute-bound, how much memory, how much compute. Practise the three formulas until you can do them in your head: 2·m·k·n, bytes per parameter, 6·N·D.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Interviewers rarely want exact figures. They want the method: say the formula, put in round numbers, state your assumptions (number format, utilisation), and sanity-check the order of magnitude.' },
    view: () => row(col(...GPU_QA.slice(0, 5)), col(...GPU_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); the file runs on its own and needs no GPU.',
      'All five are the kind of sizing sums asked in ML engineering interviews. Round numbers are fine; the method matters.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'If you get access to a GPU (Google Colab’s free tier has one), run steps 2, 3 and 8 there with device="cuda" and torch.cuda.synchronize(). Compare the measured TFLOP/s and GB/s with the published peaks, and with the CPU numbers here.' },
    lines: part(12),
    view: () => row(
      col(...GPU_PRACTICE_CARDS),
      col(
        codeBox(GPU_PY_PRACTICE, 'python', 'practice.py'),
        output(GPU_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
