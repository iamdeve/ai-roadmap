// 16 · GPU infrastructure for AI: choosing GPUs by memory and bandwidth,
// why decode is memory-bound, links between GPUs for tensor parallelism,
// monitoring with nvidia-smi and DCGM, sharing GPUs with MIG, the driver and
// CUDA stack, capacity planning, cost per million tokens, failures and
// checkpoint intervals at scale, and keeping GPUs fed with data. GPU figures
// are from NVIDIA datasheets (dense, without sparsity); the failure count is
// from the Llama 3 paper. There is no GPU on the machine that made this lesson:
// part 2 measures its CPU, part 10 uses real threads with sleeps as stand-ins,
// the nvidia-smi sample, benchmark throughputs and prices are stand-ins, and
// link latencies are examples. Basics are in 06 GPU Computing and 12 vLLM.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_CHOOSE = String.raw`# 1. Choosing a GPU for a model: does it fit, and how fast can it decode? (published datasheet numbers, dense, no sparsity)
import math
GPUS = {  # name: (memory GB, bandwidth GB/s, BF16 dense TFLOPS, max watts, link between GPUs GB/s)
    'L4':        (24,  300,   121,  72,  64),
    'L40S':      (48,  864,   362, 350,  64),
    'A100 80GB': (80,  2039,  312, 400, 600),
    'H100 SXM':  (80,  3350,  989, 700, 900),
    'H200 SXM':  (141, 4800,  989, 700, 900)}
MODELS = {'8B in bf16': 16, '8B in 4-bit': 5, '70B in bf16': 140, '70B in 4-bit': 40}   # weights in GB
print('%-10s %-30s' % ('', '   '.join('%-12s' % m for m in MODELS)))
for g, (mem, bw, tf, w, link) in GPUS.items():
    cells = []
    for m, gb in MODELS.items():
        n = math.ceil(gb * 1.2 / mem)                                       # 20% headroom for KV cache and activations
        tok = bw * n / gb                                                    # batch 1: every token reads all weights once
        cells.append('%dx %5.0f t/s' % (n, tok) if n <= 8 else 'no')
    print('%-10s %s' % (g, '   '.join('%-12s' % c for c in cells)))
print('cells: GPUs needed (20% headroom) and the batch-1 decode ceiling = bandwidth / weight bytes;')
print('       several GPUs assume perfect tensor parallelism, part 3 adds the cost of the link between them')
print('H100 vs L40S: %.1fx the bandwidth and %.1fx the BF16 compute, at about 2x the power' % (3350 / 864, 989 / 362))`;
const OUT_CHOOSE = String.raw`           8B in bf16     8B in 4-bit    70B in bf16    70B in 4-bit
L4         1x    19 t/s   1x    60 t/s   7x    15 t/s   2x    15 t/s
L40S       1x    54 t/s   1x   173 t/s   4x    25 t/s   1x    22 t/s
A100 80GB  1x   127 t/s   1x   408 t/s   3x    44 t/s   1x    51 t/s
H100 SXM   1x   209 t/s   1x   670 t/s   3x    72 t/s   1x    84 t/s
H200 SXM   1x   300 t/s   1x   960 t/s   2x    69 t/s   1x   120 t/s
cells: GPUs needed (20% headroom) and the batch-1 decode ceiling = bandwidth / weight bytes;
       several GPUs assume perfect tensor parallelism, part 3 adds the cost of the link between them
H100 vs L40S: 3.9x the bandwidth and 2.7x the BF16 compute, at about 2x the power`;
const PY_DECODE = String.raw`# 2. Decode is memory-bound: measured on this CPU, one token reads every weight, and batching reuses each read
import numpy as np, time
W = np.random.default_rng(0).standard_normal((8192, 16384), dtype=np.float32)   # 512 MB of stand-in weights
gb = W.nbytes / 1e9
def timed(x, reps):
    W @ x; t = time.perf_counter()
    for _ in range(reps): W @ x
    return (time.perf_counter() - t) / reps
for batch in (1, 8, 64):
    x = np.ones((16384, batch), dtype=np.float32)
    s = timed(x, 10)
    print('batch %3d: %5.1f ms per step, %6.0f tokens/s in total, %6.1f GFLOP/s of compute' % (batch, s * 1000, batch / s, 2 * W.size * batch / s / 1e9))
x1 = np.ones((16384, 1), dtype=np.float32); bw1 = gb / timed(x1, 10)
print('batch-1 reads %.0f GB/s here; an H100 reads 3,350 GB/s, about %.0fx more, so it decodes about that much faster' % (bw1, 3350 / bw1))
print('batching shares one read of the weights across many tokens: per-step time grows far slower than the batch')`;
const OUT_DECODE = String.raw`batch   1:  12.6 ms per step,     79 tokens/s in total,   21.3 GFLOP/s of compute
batch   8:  27.4 ms per step,    292 tokens/s in total,   78.4 GFLOP/s of compute
batch  64:  49.8 ms per step,   1285 tokens/s in total,  345.0 GFLOP/s of compute
batch-1 reads 43 GB/s here; an H100 reads 3,350 GB/s, about 78x more, so it decodes about that much faster
batching shares one read of the weights across many tokens: per-step time grows far slower than the batch`;
const PY_LINK = String.raw`# 3. The link between GPUs: tensor parallelism adds two all-reduces per layer; small for decode, large for long prompts over PCIe
HIDDEN, LAYERS, PARAMS, WEIGHTS_GB = 8192, 80, 70e9, 140                   # a 70B model in bf16, split over 4 GPUs
LINKS = {'PCIe Gen4 (L40S)': (32, 15e-6, 864, 362), 'NVLink (H100 SXM)': (450, 5e-6, 3350, 989)}   # GB/s per direction, example latency, HBM GB/s, TFLOPS
def step_ms(link, tokens, prefill, n=4):
    bw, lat, hbm, tf = LINKS[link]
    ring = 2 * (n - 1) / n * HIDDEN * tokens * 2                           # bytes each GPU sends per all-reduce (bf16 activations)
    comm = 2 * LAYERS * (lat + ring / (bw * 1e9))                          # two all-reduces per layer
    work = 2 * PARAMS * tokens / n / (tf * 1e12) if prefill else (WEIGHTS_GB / n) / hbm   # prefill: compute-bound; decode: memory-bound
    return work * 1000, comm * 1000
for link in LINKS:
    for label, tokens, prefill in [('decode, batch 32', 32, False), ('prefill, 2,000-token prompt', 2000, True)]:
        w, c = step_ms(link, tokens, prefill)
        print('%-18s %-28s work %6.1f ms + link %6.1f ms -> %3.0f%% waiting on the link' % (link, label, w, c, 100 * c / (w + c)))
print('so over PCIe, run one model copy per GPU (replicas) when it fits; split big models on NVLink or NVSwitch machines')`;
const OUT_LINK = String.raw`PCIe Gen4 (L40S)   decode, batch 32             work   40.5 ms + link    6.3 ms ->  14% waiting on the link
PCIe Gen4 (L40S)   prefill, 2,000-token prompt  work  193.4 ms + link  248.2 ms ->  56% waiting on the link
NVLink (H100 SXM)  decode, batch 32             work   10.4 ms + link    1.1 ms ->   9% waiting on the link
NVLink (H100 SXM)  prefill, 2,000-token prompt  work   70.8 ms + link   18.3 ms ->  21% waiting on the link
so over PCIe, run one model copy per GPU (replicas) when it fits; split big models on NVLink or NVSwitch machines`;
const PY_MONITOR = String.raw`# 4. Watching GPUs: what nvidia-smi and DCGM report, and the rules that find waste and trouble (a stand-in sample from one node)
import csv, io
SAMPLE = '''index,name,utilization.gpu [%],memory.used [MiB],memory.total [MiB],temperature.gpu,power.draw [W],clocks_throttle_reasons.active,sm_active,ecc.errors.uncorrected.volatile.total,process
0,H100 SXM,98,71200,81559,71,655,0x0000000000000000,0.91,0,vllm (chat-70b)
1,H100 SXM,97,71180,81559,70,650,0x0000000000000000,0.90,0,vllm (chat-70b)
2,H100 SXM,100,30500,81559,63,240,0x0000000000000000,0.18,0,train.py (team search)
3,H100 SXM,0,64000,81559,34,72,0x0000000000000000,0.00,0,jupyter (idle 3 days)
4,H100 SXM,99,70800,81559,88,560,0x0000000000000040,0.71,0,vllm (chat-8b)
5,H100 SXM,0,0,81559,30,65,0x0000000000000000,0.00,0,
6,H100 SXM,96,69900,81559,69,640,0x0000000000000000,0.88,2,vllm (chat-8b)
7,H100 SXM,95,70100,81559,70,645,0x0000000000000000,0.89,0,vllm (chat-8b)'''
rows = list(csv.DictReader(io.StringIO(SAMPLE)))
THROTTLE = {0x40: 'hardware thermal slowdown', 0x20: 'software thermal slowdown', 0x4: 'power cap'}
for r in rows:
    i, util, sm, mem = r['index'], int(r['utilization.gpu [%]']), float(r['sm_active']), int(r['memory.used [MiB]']) / int(r['memory.total [MiB]'])
    flags = []
    if util >= 90 and sm < 0.3: flags.append('"%d%% busy" but SMs active only %.0f%% of the time: tiny kernels or waiting on data' % (util, 100 * sm))
    if util == 0 and mem > 0.5: flags.append('holds %.0f%% of memory doing nothing: %s' % (100 * mem, r['process']))
    if util == 0 and mem == 0: flags.append('empty: free capacity, or a scheduling gap')
    reasons = [v for k, v in THROTTLE.items() if int(r['clocks_throttle_reasons.active'], 16) & k]
    if reasons: flags.append('clocks slowed (%s) at %s C' % (', '.join(reasons), r['temperature.gpu']))
    if int(r['ecc.errors.uncorrected.volatile.total']): flags.append('%s uncorrectable memory errors: drain the node and reset or replace the GPU' % r['ecc.errors.uncorrected.volatile.total'])
    for f in flags: print('GPU %s: %s' % (i, f))
busy = sum(float(r['sm_active']) for r in rows) / len(rows)
print('node average: nvidia-smi says %.0f%% busy, SM activity says %.0f%%' % (sum(int(r['utilization.gpu [%]']) for r in rows) / len(rows), 100 * busy))`;
const OUT_MONITOR = String.raw`GPU 2: "100% busy" but SMs active only 18% of the time: tiny kernels or waiting on data
GPU 3: holds 78% of memory doing nothing: jupyter (idle 3 days)
GPU 4: clocks slowed (hardware thermal slowdown) at 88 C
GPU 5: empty: free capacity, or a scheduling gap
GPU 6: 2 uncorrectable memory errors: drain the node and reset or replace the GPU
node average: nvidia-smi says 73% busy, SM activity says 56%`;
const PY_SHARE = String.raw`# 5. Sharing GPUs: small models wasting whole 80 GB GPUs, packed into MIG slices instead (H100/A100 80GB profiles)
PROFILES = [('1g.10gb', 1, 1, 10), ('1g.20gb', 1, 2, 20), ('2g.20gb', 2, 2, 20), ('3g.40gb', 3, 4, 40), ('4g.40gb', 4, 4, 40), ('7g.80gb', 7, 8, 80)]
# name, compute slices (of 7), memory slices (of 8), GB
services = [('embeddings', 3, 1), ('reranker', 2, 1), ('whisper speech-to-text', 6, 2), ('8B chat, 4-bit', 9, 2), ('8B chat, bf16', 22, 3), ('moderation', 4, 1)]
# name, GB needed with headroom, compute slices it needs to meet its latency target
gpus = []                                                                  # each GPU: [free compute, free memory slices, contents]
for name, gb, comp in sorted(services, key=lambda s: -s[1]):
    prof = next(p for p in PROFILES if p[3] >= gb and p[1] >= comp)       # smallest profile with enough memory and compute
    for g in gpus:                                                         # first GPU with room (real placement rules are stricter)
        if g[0] >= prof[1] and g[1] >= prof[2]: break
    else:
        g = [7, 8, []]; gpus.append(g)
    g[0] -= prof[1]; g[1] -= prof[2]; g[2].append('%s on %s' % (name, prof[0]))
print('one whole GPU each: %d GPUs, %.0f of %d GB used (%.0f%%)' % (len(services), sum(s[1] for s in services), 80 * len(services), 100 * sum(s[1] for s in services) / (80 * len(services))))
print('MIG packing: %d GPUs' % len(gpus))
for i, g in enumerate(gpus): print('  GPU %d: %s  (left: %d compute, %d memory slices)' % (i, '; '.join(g[2]), g[0], g[1]))
print('MIG slices are isolated (own memory, own faults); time-slicing shares a GPU with no memory isolation; MPS shares compute between processes')`;
const OUT_SHARE = String.raw`one whole GPU each: 6 GPUs, 46 of 480 GB used (10%)
MIG packing: 2 GPUs
  GPU 0: 8B chat, bf16 on 3g.40gb; 8B chat, 4-bit on 2g.20gb; whisper speech-to-text on 2g.20gb  (left: 0 compute, 0 memory slices)
  GPU 1: moderation on 1g.10gb; embeddings on 1g.10gb; reranker on 1g.10gb  (left: 4 compute, 5 memory slices)
MIG slices are isolated (own memory, own faults); time-slicing shares a GPU with no memory isolation; MPS shares compute between processes`;
const PY_STACK = String.raw`# 6. The software stack: driver, CUDA and framework versions must line up (rules from NVIDIA's compatibility notes)
DRIVER_MAX_CUDA = {535: (12, 2), 550: (12, 4), 560: (12, 6), 570: (12, 8), 575: (12, 9), 580: (13, 0)}   # newest CUDA each branch was released with
def check(driver_branch, image_cuda):
    major, minor = image_cuda
    native = DRIVER_MAX_CUDA[driver_branch]
    if (major, minor) <= native: return 'runs (driver is new enough)'
    if major == 12 and driver_branch >= 525:
        return 'runs with minor-version compatibility, but code needing newer driver features or PTX JIT can fail'
    return 'fails: CUDA %d.%d needs driver branch 580 or newer' % (major, minor) if major == 13 else 'fails'
cases = [('node pool A', 535, (12, 1), 'PyTorch wheel cu121'), ('node pool A', 535, (12, 8), 'vLLM image built on CUDA 12.8'),
         ('node pool B', 570, (12, 8), 'vLLM image built on CUDA 12.8'), ('node pool B', 570, (13, 0), 'new image on CUDA 13.0'),
         ('node pool C', 580, (13, 0), 'new image on CUDA 13.0')]
for pool, drv, cuda, img in cases:
    print('%-11s driver %d + %-31s -> %s' % (pool, drv, img, check(drv, cuda)))
print('the container brings the CUDA runtime and libraries; the host brings the kernel driver, so upgrade drivers before images')
print('on Kubernetes the GPU Operator installs the driver, container toolkit and device plugin on each GPU node')`;
const OUT_STACK = String.raw`node pool A driver 535 + PyTorch wheel cu121             -> runs (driver is new enough)
node pool A driver 535 + vLLM image built on CUDA 12.8   -> runs with minor-version compatibility, but code needing newer driver features or PTX JIT can fail
node pool B driver 570 + vLLM image built on CUDA 12.8   -> runs (driver is new enough)
node pool B driver 570 + new image on CUDA 13.0          -> fails: CUDA 13.0 needs driver branch 580 or newer
node pool C driver 580 + new image on CUDA 13.0          -> runs (driver is new enough)
the container brings the CUDA runtime and libraries; the host brings the kernel driver, so upgrade drivers before images
on Kubernetes the GPU Operator installs the driver, container toolkit and device plugin on each GPU node`;
const PY_CAPACITY = String.raw`# 7. Capacity planning: from users to GPUs, with a utilisation target and spare capacity for failures
peak_users, msgs_per_user_min, out_tok, in_tok = 2000, 1.0, 400, 1500
req_s = peak_users * msgs_per_user_min / 60
print('peak: %d active users x %.0f message a minute = %.1f requests/s, %s output tokens/s, %s prompt tokens/s' % (peak_users, msgs_per_user_min, req_s, f'{req_s * out_tok:,.0f}', f'{req_s * in_tok:,.0f}'))
BENCH = {'8B bf16 on L40S': 2400, '8B bf16 on H100': 7800, '70B 4-bit on H100': 1500}   # stand-in: output tokens/s per GPU at p95 TTFT under 1 s
for name, tps in BENCH.items():
    need = req_s * out_tok / (tps * 0.7)                                     # run at 70% of the measured ceiling
    per_zone = math.ceil(need / 2) + 1                                       # two zones, each able to lose one GPU
    print('  %-18s %5s tok/s per GPU -> %4.1f GPUs of work: %2d for N+1 per zone, %2d to survive losing a zone' % (name, f'{tps:,}', need, 2 * per_zone, 2 * math.ceil(need)))
print('benchmark your own prompts: throughput at an acceptable latency, not the peak number on a vendor slide')`;
const OUT_CAPACITY = String.raw`peak: 2000 active users x 1 message a minute = 33.3 requests/s, 13,333 output tokens/s, 50,000 prompt tokens/s
  8B bf16 on L40S    2,400 tok/s per GPU ->  7.9 GPUs of work: 10 for N+1 per zone, 16 to survive losing a zone
  8B bf16 on H100    7,800 tok/s per GPU ->  2.4 GPUs of work:  6 for N+1 per zone,  6 to survive losing a zone
  70B 4-bit on H100  1,500 tok/s per GPU -> 12.7 GPUs of work: 16 for N+1 per zone, 26 to survive losing a zone
benchmark your own prompts: throughput at an acceptable latency, not the peak number on a vendor slide`;
const PY_COSTTOK = String.raw`# 8. Cost per million tokens: self-hosting is cheap when GPUs are busy and expensive when they are idle (example prices)
PRICE_H = {'8B bf16 on L40S': (150, 2400), '8B bf16 on H100': (290, 7800), '70B 4-bit on H100': (290, 1500)}   # rupees per GPU-hour, output tok/s
API_PER_M = {'small model API': 170, 'large model API': 2800}                                                  # example rupees per 1M output tokens
for name, (price, tps) in PRICE_H.items():
    cells = ['%5.0f' % (price / (tps * 3600 * u) * 1e6) for u in (0.1, 0.3, 0.7)]
    print('%-18s rupees per 1M output tokens at 10%% / 30%% / 70%% busy: %s' % (name, ' / '.join(cells)))
for name, p in API_PER_M.items(): print('%-18s %s rupees per 1M output tokens, at any utilisation' % (name, f'{p:,}'))
be = 290 / (7800 * 3600 * 170 / 1e6)
print('the 8B model on an H100 beats the small model API above %.0f%% utilisation (output tokens only; ops staff and idle nights cost extra)' % (100 * be))`;
const OUT_COSTTOK = String.raw`8B bf16 on L40S    rupees per 1M output tokens at 10% / 30% / 70% busy:   174 /    58 /    25
8B bf16 on H100    rupees per 1M output tokens at 10% / 30% / 70% busy:   103 /    34 /    15
70B 4-bit on H100  rupees per 1M output tokens at 10% / 30% / 70% busy:   537 /   179 /    77
small model API    170 rupees per 1M output tokens, at any utilisation
large model API    2,800 rupees per 1M output tokens, at any utilisation
the 8B model on an H100 beats the small model API above 6% utilisation (output tokens only; ops staff and idle nights cost extra)`;
const PY_FAIL = String.raw`# 9. Failures at scale: a big training cluster loses a GPU every few hours, so checkpoint at the right interval (Young's formula)
interruptions, days, cluster = 419, 54, 16384                              # unexpected interruptions reported for Llama 3 training on 16,384 H100s
mtbf_cluster_h = days * 24 / interruptions
mtbf_gpu_h = mtbf_cluster_h * cluster
print('reported: %d unexpected interruptions in %d days on %s GPUs -> one every %.1f hours, that is one per %s GPU-hours' % (
      interruptions, days, f'{cluster:,}', mtbf_cluster_h, f'{mtbf_gpu_h:,.0f}'))
save_min = 5                                                                # time to write one checkpoint (example)
for gpus in (64, 512, 4096, 16384):
    M = mtbf_gpu_h / gpus                                                   # failures scale with the number of GPUs
    tau = math.sqrt(2 * (save_min / 60) * M)                                # Young: best interval = sqrt(2 x save time x MTBF)
    waste = (save_min / 60) / tau + tau / (2 * M)                           # time spent saving + work redone after a failure
    print('  %6s GPUs: a failure every %6.1f h, checkpoint every %5.0f min, about %4.1f%% of time lost' % (f'{gpus:,}', M, tau * 60, 100 * waste))
print('faster saves (asynchronous, to local disk first) shrink both the interval and the loss; health checks catch bad GPUs before jobs start')`;
const OUT_FAIL = String.raw`reported: 419 unexpected interruptions in 54 days on 16,384 GPUs -> one every 3.1 hours, that is one per 50,677 GPU-hours
      64 GPUs: a failure every  791.8 h, checkpoint every   689 min, about  1.5% of time lost
     512 GPUs: a failure every   99.0 h, checkpoint every   244 min, about  4.1% of time lost
   4,096 GPUs: a failure every   12.4 h, checkpoint every    86 min, about 11.6% of time lost
  16,384 GPUs: a failure every    3.1 h, checkpoint every    43 min, about 23.2% of time lost
faster saves (asynchronous, to local disk first) shrink both the interval and the loss; health checks catch bad GPUs before jobs start`;
const PY_FEED = String.raw`# 10. Keep the GPU fed: overlap data loading with compute (real threads; sleeps stand in for disk reads and GPU steps)
import queue, threading
LOAD_S, STEP_S, BATCHES = 0.030, 0.020, 40                                 # read + decode a batch 30 ms, one GPU step 20 ms
def sequential():
    t = time.perf_counter(); busy = 0.0
    for _ in range(BATCHES):
        time.sleep(LOAD_S)                                                 # the GPU waits while the batch is loaded
        s = time.perf_counter(); time.sleep(STEP_S); busy += time.perf_counter() - s
    return time.perf_counter() - t, busy
def prefetched(workers):
    q = queue.Queue(maxsize=8)
    def loader(n):
        for _ in range(n): time.sleep(LOAD_S); q.put(1)
    share = [BATCHES // workers + (i < BATCHES % workers) for i in range(workers)]
    th = [threading.Thread(target=loader, args=(n,)) for n in share]
    t = time.perf_counter(); [x.start() for x in th]; busy = 0.0
    for _ in range(BATCHES):
        q.get(); s = time.perf_counter(); time.sleep(STEP_S); busy += time.perf_counter() - s
    [x.join() for x in th]
    return time.perf_counter() - t, busy
for name, fn in [('load, then compute', sequential), ('1 loader thread, prefetch', lambda: prefetched(1)), ('2 loader threads, prefetch', lambda: prefetched(2))]:
    wall, busy = fn()
    print('%-27s %4.2f s for %d batches, GPU busy %3.0f%% of the time' % (name, wall, BATCHES, 100 * busy / wall))
print('with one loader the GPU still waits (30 ms load > 20 ms step); two loaders keep up: in PyTorch, DataLoader(num_workers=..., prefetch_factor=...)')`;
const OUT_FEED = String.raw`load, then compute          2.01 s for 40 batches, GPU busy  40% of the time
1 loader thread, prefetch   1.23 s for 40 batches, GPU busy  66% of the time
2 loader threads, prefetch  0.84 s for 40 batches, GPU busy  96% of the time
with one loader the GPU still waits (30 ms load > 20 ms step); two loaders keep up: in PyTorch, DataLoader(num_workers=..., prefetch_factor=...)`;
const GPUI_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Fit and speed: a 14B model in bf16 (2 bytes per parameter). How many GB of weights? With 20% headroom, does it fit on
#     a 24 GB L4 or a 48 GB L40S? What is the batch-1 decode ceiling on the L40S (864 GB/s)?
gb = 14e9 * 2 / 1e9
print(f'P1 {gb:.0f} GB; needs {gb * 1.2:.1f} GB: not on an L4, fits an L40S; ceiling {864 / gb:.0f} tokens/s')

# P2. Capacity: peak 60 requests/s, 300 output tokens each. A GPU gives 6,000 output tokens/s at your latency target.
#     Run at 70%. How many GPUs of work, and how many with N+1 in each of 2 zones?
need = 60 * 300 / (6000 * 0.7)
print(f'P2 {need:.1f} GPUs of work; {2 * (math.ceil(need / 2) + 1)} deployed (2 zones x {math.ceil(need / 2) + 1})')

# P3. Cost per million tokens: a GPU costs 290 rupees an hour and makes 7,800 output tokens/s when busy.
#     Cost per 1M tokens at 20% and at 80% utilisation?
for u in (0.2, 0.8): print(f'P3 at {u:.0%}: {290 / (7800 * 3600 * u) * 1e6:.1f} rupees per 1M tokens')

# P4. Checkpoints: a cluster fails every 10 hours and a checkpoint takes 6 minutes to save. Young's interval
#     sqrt(2 x save x MTBF)? Roughly what share of time is lost?
tau = math.sqrt(2 * 0.1 * 10)
print(f'P4 every {tau * 60:.0f} minutes; about {0.1 / tau + tau / 20:.1%} of time lost')

# P5. MIG: an 80 GB GPU has 7 compute and 8 memory slices. Services need 3g.40gb (3, 4), 2g.20gb (2, 2) and three 1g.10gb (1, 1).
#     Do they fit on one GPU?
c, m = 3 + 2 + 3 * 1, 4 + 2 + 3 * 1
print(f'P5 {c} compute and {m} memory slices needed, 7 and 8 available: they do not fit; move one 1g.10gb to another GPU')`;
const GPUI_OUT_PRACTICE = String.raw`P1 28 GB; needs 33.6 GB: not on an L4, fits an L40S; ceiling 31 tokens/s
P2 4.3 GPUs of work; 8 deployed (2 zones x 4)
P3 at 20%: 51.6 rupees per 1M tokens
P3 at 80%: 12.9 rupees per 1M tokens
P4 every 85 minutes; about 14.1% of time lost
P5 8 compute and 9 memory slices needed, 7 and 8 available: they do not fit; move one 1g.10gb to another GPU`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['choosing a GPU', PY_CHOOSE],
  ['memory-bound decode', PY_DECODE],
  ['links between GPUs', PY_LINK],
  ['monitoring GPUs', PY_MONITOR],
  ['sharing GPUs with MIG', PY_SHARE],
  ['driver and CUDA', PY_STACK],
  ['capacity planning', PY_CAPACITY],
  ['cost per million tokens', PY_COSTTOK],
  ['failures at scale', PY_FAIL],
  ['keep GPUs fed', PY_FEED],
  ['practice: solutions', GPUI_PY_PRACTICE],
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

const GPUI_QA = [
  card('1. How do you choose a GPU for serving a model?', 'First check that the weights plus headroom for the KV cache fit in GPU memory, then look at memory bandwidth, because decode reads every weight for each token: the batch-1 ceiling is bandwidth divided by weight bytes (step 1). An 8B model in bf16 (16 GB) fits one L4, L40S or H100, with ceilings of about 19, 54 and 209 tokens/s; a 70B model in bf16 needs 3 or more 80 GB GPUs, or one in 4-bit. Then weigh compute for long prompts, the link between GPUs, power and price.'),
  card('2. Why is LLM decoding memory-bound, and what does batching change?', 'Each new token needs a pass over all the weights, but only a little arithmetic per byte read, so the speed is set by memory bandwidth (step 2). On this CPU a 512 MB layer took 12.6 ms for one token and 49.8 ms for a batch of 64, so throughput went from 79 to 1,285 tokens/s: one read of the weights served many tokens. 06 GPU Computing covers the roofline behind this.'),
  card('3. When does the interconnect between GPUs matter?', 'Tensor parallelism splits each layer over GPUs and adds two all-reduces per layer (step 3). For decode at batch 32 the link was a small share (14% on PCIe, 9% on NVLink), but for a 2,000-token prompt over PCIe it was 56% of the time against 21% on NVLink. So PCIe GPUs suit one model copy per GPU, and models that must be split belong on NVLink or NVSwitch machines; real kernels hide some of this by overlapping.'),
  card('4. How do you monitor GPUs, and why is GPU utilisation misleading?', 'Collect nvidia-smi and DCGM metrics: memory used, SM activity, temperature, power, clock throttle reasons and ECC errors (step 4). “Utilisation” only means a kernel was running: GPU 2 showed 100% while its SMs were active 18% of the time. The rules also found a notebook holding 78% of memory idle for 3 days, thermal throttling at 88 C and uncorrectable memory errors that mean draining the node.'),
  card('5. How can several small models share one GPU?', 'MIG splits an A100 or H100 into isolated slices with their own memory (profiles such as 1g.10gb, 2g.20gb, 3g.40gb); time-slicing shares a GPU without memory isolation; MPS shares compute between processes (step 5). Six small services that used 46 of 480 GB on six whole GPUs fit on 2 GPUs with MIG. Choose MIG for isolation and predictable latency.'),
  card('6. How do drivers, CUDA and frameworks fit together?', 'The host provides the kernel driver; the container brings the CUDA runtime and libraries, so the driver must support the image’s CUDA version (step 6). A driver 535 node ran a CUDA 12.1 wheel natively and a CUDA 12.8 image only through minor-version compatibility, with caveats; CUDA 13.0 needs driver branch 580 or newer. Upgrade drivers before images, and on Kubernetes let the GPU Operator manage the driver, toolkit and device plugin.'),
  card('7. How would you size a GPU fleet for a chatbot?', 'Turn users into tokens per second, divide by the measured throughput per GPU at your latency target, run below the ceiling, and add spare capacity (step 7). 2,000 users sending a message a minute with 400-token answers make 13,333 output tokens/s: 7.9 L40S GPUs of work at 70%, deployed as 10 for one spare per zone, or 16 to survive losing a whole zone. Benchmark with your own prompts.'),
  card('8. When is self-hosting cheaper than a model API?', 'Self-hosting cost per token falls as utilisation rises; an API charges the same per token whatever your traffic (step 8). With example prices, an 8B model on an H100 cost 103 rupees per million output tokens at 10% busy and 15 at 70%, beating a 170-rupee small-model API above about 6% utilisation, before counting staff and idle nights. A 70B model cost 537 rupees at 10% busy. Low or spiky traffic favours APIs or scale-to-zero.'),
  card('9. How do failures affect large training runs?', 'Failures scale with GPU count: the Llama 3 paper reported 419 unexpected interruptions in 54 days on 16,384 GPUs, one every 3.1 hours (step 9). Young’s formula, interval = sqrt(2 x save time x MTBF), gave checkpoints every 43 minutes at that scale with 5-minute saves, still losing about 23% of time; at 512 GPUs, every 244 minutes and about 4%. Faster asynchronous checkpoints and health checks before jobs start reduce the loss.'),
  card('10. Your GPU is underused during training. What do you check?', 'Whether it waits for data (step 10): loading then computing kept the GPU busy 40% of the time; one prefetching loader 66%; two loaders 96%, because loading a batch (30 ms) took longer than a GPU step (20 ms). Use DataLoader workers and prefetching, faster formats and local caching, pinned memory, larger batches, and check SM activity and the timeline in a profiler.'),
];

const GPUI_PRACTICE_CARDS = [
  card('P1. Fit and speed', 'A 14B model in bf16. How many GB of weights? With 20% headroom, does it fit a 24 GB L4 or a 48 GB L40S? What is the batch-1 ceiling at 864 GB/s?'),
  card('P2. Capacity', 'Peak 60 requests/s with 300 output tokens each; a GPU gives 6,000 tokens/s at your latency target; run at 70%. GPUs of work, and how many with N+1 in each of 2 zones?'),
  card('P3. Cost per million tokens', 'A GPU costs 290 rupees an hour and makes 7,800 output tokens/s when busy. What is the cost per 1M tokens at 20% and at 80% utilisation?'),
  card('P4. Checkpoints', 'A cluster fails every 10 hours and a checkpoint takes 6 minutes. What interval does Young’s formula give, and roughly what share of time is lost?'),
  card('P5. MIG', 'An 80 GB GPU has 7 compute and 8 memory slices. Do a 3g.40gb (3, 4), a 2g.20gb (2, 2) and three 1g.10gb (1, 1 each) fit on one GPU?'),
  card('Say it out loud', 'In one minute: “We want to self-host an open 8B model for our chatbot. How do you choose the GPUs, how many, and how do you know it is worth it?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-gpu-infrastructure',
  code,
  factsTitle: 'GPU Infrastructure',
  factsFoot: 'Pick GPUs by whether the model fits and by memory bandwidth, because decode reads every weight per token; batching shares those reads. Splitting a model needs fast links. Watch SM activity, memory, heat and errors, not just “utilisation”; share small models with MIG; match drivers to CUDA; size fleets from tokens per second with spare capacity; compare cost per million tokens with APIs; checkpoint at the right interval; and keep GPUs fed with data.',
  steps: [
  {
    label: 'Choosing a GPU',
    title: 'Choosing a GPU for a model: does it fit, and how fast can it decode?',
    kind: 'Concept',
    body: [
      'Two numbers decide most serving choices: <strong>memory</strong> (do the weights plus room for the KV cache fit?) and <strong>memory bandwidth</strong> (how fast can the weights be read?). The table uses NVIDIA datasheet figures: L4 24 GB at 300 GB/s, L40S 48 GB at 864 GB/s, A100 80 GB at 2,039 GB/s, H100 80 GB at 3,350 GB/s, H200 141 GB at 4,800 GB/s.',
      'Generating one token at batch 1 reads every weight once, so the ceiling is <strong>bandwidth ÷ weight bytes</strong>. An 8B model in bf16 (16 GB) fits every card here, with ceilings of about <strong>19</strong> tokens/s on an L4, <strong>54</strong> on an L40S and <strong>209</strong> on an H100. In 4-bit (5 GB) the same cards reach 60, 173 and 670.',
      'A 70B model in bf16 (140 GB) needs 7 L4s, 4 L40S or 3 H100s; in 4-bit (40 GB) it fits one 48-80 GB card. The H100 has 3.9x the L40S’s bandwidth and 2.7x its BF16 compute, at about twice the power.',
    ],
    example: { title: 'Pick a GPU', steps: [
      'Weights + 20% headroom fit?',
      'Decode speed: bandwidth / bytes',
      'Long prompts: compute (TFLOPS)',
      'Several GPUs: the link (part 3)',
    ] },
    note: { title: 'In practice', text: 'Small models on cheap cards (L4, L40S) are often the best value for chat and embeddings; reserve H100-class GPUs for big models, long contexts and training. Quantization (08 Model Quantization) is usually the cheapest way to move a model down a tier.' },
    plain: [
      { term: 'HBM', means: 'Fast memory stacked next to the GPU.', everyday: 'A desk right beside you, not a shelf down the hall.', ai: '3,350 GB/s on H100.' },
      { term: 'decode ceiling', means: 'Max tokens/s for one stream.', everyday: 'Top speed on an empty road.', ai: '209 tokens/s.' },
      { term: 'headroom', means: 'Spare memory for the KV cache.', everyday: 'Space left in a suitcase.', ai: '20%.' },
    ],
    lines: part(1),
    facts: [
      { label: '8B bf16 on L4', value: '19 tokens/s max' },
      { label: '8B bf16 on H100', value: '209 tokens/s max', hot: true },
      { label: '70B bf16', value: '3+ H100s' },
      { label: '70B 4-bit', value: 'one 48-80 GB card' },
    ],
    view: () => row(
      table({ title: 'datasheet figures (dense BF16)', cols: ['memory', 'bandwidth', 'TFLOPS', 'watts'],
        rows: [['24 GB', '300 GB/s', '121', '72'], ['48 GB', '864 GB/s', '362', '350'], ['80 GB', '2,039 GB/s', '312', '400'], ['80 GB', '3,350 GB/s', '989', '700'], ['141 GB', '4,800 GB/s', '989', '700']],
        lead: (i) => ['L4', 'L40S', 'A100 80GB', 'H100 SXM', 'H200 SXM'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_CHOOSE, 'python', 'choose_gpu.py'), output(OUT_CHOOSE, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Memory-bound decode',
    title: 'Decode is memory-bound: measured on this CPU, one token reads every weight, and batching reuses each read',
    kind: 'Step',
    body: [
      'Decoding multiplies the weights by one vector per token: a lot of bytes and little arithmetic per byte. The same is true on a CPU, so it can be measured here on a 512 MB stand-in layer.',
      'One token took <strong>12.6 ms</strong> (79 tokens/s), reading the weights at about <strong>43 GB/s</strong>. A batch of 64 took 49.8 ms, only about 4 times longer, for <strong>1,285 tokens/s</strong>, because one read of the weights served 64 tokens and compute rose to 345 GFLOP/s.',
      'An H100 reads 3,350 GB/s, about <strong>78x</strong> this machine, which is roughly how much faster it decodes. That is why serving engines batch many users together (12 vLLM) and why bandwidth is the first spec to read.',
    ],
    example: { title: 'What limits a step', steps: [
      'Decode, small batch: bandwidth',
      'Decode, big batch: closer to compute',
      'Prefill (long prompt): compute',
      'Too big a batch: KV memory',
    ] },
    note: { title: 'In practice', text: 'Per-user speed and total throughput pull against each other: bigger batches raise total tokens/s but slow each user a little. Serving engines tune this automatically; you pick the latency target.' },
    plain: [
      { term: 'memory-bound', means: 'Limited by reading data, not maths.', everyday: 'A fast cook with a slow fridge.', ai: 'Batch-1 decode.' },
      { term: 'batching', means: 'Many requests in one pass.', everyday: 'One bus instead of many taxis.', ai: '79 -> 1,285 tokens/s.' },
      { term: 'throughput', means: 'Total work per second.', everyday: 'Passengers moved per hour.', ai: 'Tokens/s in total.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Batch 1', value: '12.6 ms, 79 tokens/s' },
      { label: 'Batch 64', value: '49.8 ms, 1,285 tokens/s', hot: true },
      { label: 'Read speed here', value: 'about 43 GB/s' },
      { label: 'H100 vs here', value: 'about 78x' },
    ],
    view: () => row(
      table({ title: 'one 512 MB layer on this CPU', cols: ['ms per step', 'tokens/s', 'GFLOP/s'],
        rows: [['12.6', '79', '21.3'], ['27.4', '292', '78.4'], ['49.8', '1,285', '345.0']],
        lead: (i) => ['batch 1', 'batch 8', 'batch 64'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DECODE, 'python', 'memory_bound.py'), output(OUT_DECODE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Links between GPUs',
    title: 'The link between GPUs: small for decode, large for long prompts when a model is split over PCIe',
    kind: 'Step',
    body: [
      'A model too big for one GPU is split with <strong>tensor parallelism</strong>: each GPU holds part of every layer, and after two steps of each layer the GPUs combine results with an <strong>all-reduce</strong>. For a 70B model on 4 GPUs that is 160 all-reduces per forward pass.',
      'During decode at batch 32, the link took <strong>14%</strong> of the step on PCIe Gen4 (L40S, 32 GB/s each way) and 9% on NVLink (H100, 450 GB/s each way). For a <strong>2,000-token prompt</strong> the messages are 2,000 times larger: PCIe waited <strong>56%</strong> of the time, NVLink 21%.',
      'So GPUs that talk over PCIe suit <strong>replicas</strong>, one full model copy per GPU, while models that must be split belong on NVLink or NVSwitch machines. Real kernels overlap some communication with work, so treat these as upper bounds; the latencies used are examples.',
    ],
    example: { title: 'Ways to use several GPUs', steps: [
      'Replicas: a full copy on each',
      'Tensor parallel: split each layer',
      'Pipeline parallel: split by layers',
      'Prefer TP inside one NVLink node',
    ] },
    note: { title: 'In practice', text: 'Run nvidia-smi topo -m on a node to see whether GPUs connect by NVLink or PCIe. Training across nodes adds the network (InfiniBand or RoCE), covered in 16 Distributed Training.' },
    plain: [
      { term: 'tensor parallelism', means: 'Each layer split across GPUs.', everyday: 'Four people each painting a quarter of every wall.', ai: '70B on 4 GPUs.' },
      { term: 'all-reduce', means: 'Combine and share partial results.', everyday: 'Everyone shares their sums.', ai: '160 per pass.' },
      { term: 'NVLink', means: 'Fast direct GPU-to-GPU link.', everyday: 'A private corridor between offices.', ai: '900 GB/s.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Decode, PCIe', value: '14% on the link' },
      { label: 'Decode, NVLink', value: '9%' },
      { label: '2,000-token prompt, PCIe', value: '56% on the link', hot: true },
      { label: '2,000-token prompt, NVLink', value: '21%' },
    ],
    view: () => row(
      table({ title: '70B over 4 GPUs, share of time on the link', cols: ['decode, batch 32', '2,000-token prompt'],
        rows: [['14%', '56%'], ['9%', '21%']],
        lead: (i) => ['PCIe Gen4 (L40S)', 'NVLink (H100)'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_LINK, 'python', 'gpu_links.py'), output(OUT_LINK, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Monitoring GPUs',
    title: 'Watching GPUs: what nvidia-smi and DCGM report, and the rules that find waste and trouble',
    kind: 'Step',
    body: [
      'nvidia-smi and NVIDIA’s DCGM exporter report memory used, temperature, power, clock throttle reasons, ECC memory errors, and DCGM’s <strong>SM activity</strong>. Feed them to Prometheus (15 Observability) and alert on rules like these. The sample is a stand-in for one 8-GPU node.',
      'The headline “GPU utilisation” only means some kernel was running. GPU 2 showed <strong>100%</strong> while its SMs were active only <strong>18%</strong> of the time: tiny kernels or a job waiting for data. Across the node nvidia-smi said 73% busy and SM activity said 56%.',
      'Other finds: a notebook holding <strong>78%</strong> of a GPU’s memory, idle for 3 days; an empty GPU; one GPU slowed by hardware thermal throttling at 88 C; and one with <strong>2 uncorrectable memory errors</strong>, which means draining the node and resetting or replacing the GPU.',
    ],
    example: { title: 'Alert on', steps: [
      'Memory held, SM activity near 0',
      'Throttle reasons set',
      'ECC or Xid errors',
      'Busy but low SM activity',
    ] },
    note: { title: 'In practice', text: 'Idle notebooks and forgotten jobs are among the most common GPU waste. Many teams stop notebooks after a few idle hours and report GPU-hours per team, as in 16 Cloud Computing.' },
    plain: [
      { term: 'SM activity', means: 'Share of time compute units are busy.', everyday: 'How often the workers are actually working.', ai: '18% vs 100%.' },
      { term: 'throttling', means: 'Clocks slowed for heat or power.', everyday: 'A runner slowing in the heat.', ai: '88 C.' },
      { term: 'ECC error', means: 'Memory error the GPU detected.', everyday: 'A misprint on a page.', ai: 'Drain the node.' },
    ],
    lines: part(4),
    facts: [
      { label: 'GPU 2 utilisation', value: '100%' },
      { label: 'GPU 2 SM activity', value: '18%', hot: true },
      { label: 'Idle notebook', value: '78% of memory' },
      { label: 'Node: smi vs SM', value: '73% vs 56%' },
    ],
    view: () => row(
      table({ title: 'what the rules found', cols: ['finding'],
        rows: [['busy, but SMs active 18%'], ['notebook holding 78%, idle'], ['thermal throttling at 88 C'], ['empty'], ['2 uncorrectable ECC errors']],
        lead: (i) => ['GPU 2', 'GPU 3', 'GPU 4', 'GPU 5', 'GPU 6'][i], rowTone: (i) => (i === 4 ? 'drop' : i === 1 ? 'hot' : '') }),
      col(codeBox(PY_MONITOR, 'python', 'gpu_monitoring.py'), output(OUT_MONITOR, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Sharing GPUs',
    title: 'Sharing GPUs: small models wasting whole 80 GB cards, packed into MIG slices instead',
    kind: 'Step',
    body: [
      'Many AI services are small: embeddings, a reranker, speech-to-text, moderation, a 4-bit chat model. Giving each a whole 80 GB GPU used <strong>46 of 480 GB</strong> (10%) on six GPUs.',
      '<strong>MIG</strong> (Multi-Instance GPU) on A100 and H100 splits one GPU into up to 7 isolated slices, each with its own compute and memory, in fixed profiles such as 1g.10gb, 2g.20gb and 3g.40gb. Choosing the smallest profile for each service and packing them fit all six on <strong>2 GPUs</strong>.',
      'MIG slices are isolated: one service cannot use another’s memory or crash it. <strong>Time-slicing</strong> shares a GPU in turns with no memory isolation; <strong>MPS</strong> lets processes share compute at once. MIG suits predictable latency; time-slicing suits development.',
    ],
    example: { title: 'Ways to share', steps: [
      'MIG: isolated slices',
      'Time-slicing: take turns',
      'MPS: share compute',
      'Or: one server hosting many models',
    ] },
    note: { title: 'In practice', text: 'On Kubernetes, the GPU Operator exposes MIG slices as resources such as nvidia.com/mig-1g.10gb, and pods request them like whole GPUs. Real MIG placement has more rules than this packer; check the valid layouts for your GPU.' },
    plain: [
      { term: 'MIG', means: 'Hardware split of one GPU.', everyday: 'One office divided into rooms with locks.', ai: '1g.10gb slices.' },
      { term: 'time-slicing', means: 'Processes take turns on a GPU.', everyday: 'Sharing a car by the hour.', ai: 'No memory isolation.' },
      { term: 'bin packing', means: 'Fitting items into few bins.', everyday: 'Packing boxes into a van.', ai: '6 GPUs -> 2.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Whole GPU each', value: '6 GPUs, 10% memory used' },
      { label: 'With MIG', value: '2 GPUs', hot: true },
      { label: 'Biggest slice used', value: '3g.40gb' },
      { label: 'Slices per GPU', value: 'up to 7' },
    ],
    view: () => row(
      table({ title: 'MIG layout found', cols: ['slices'],
        rows: [['8B bf16 3g.40gb, 8B 4-bit 2g.20gb, whisper 2g.20gb'], ['moderation, embeddings, reranker: 1g.10gb each']],
        lead: (i) => ['GPU 0', 'GPU 1'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_SHARE, 'python', 'mig_packing.py'), output(OUT_SHARE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Driver and CUDA',
    title: 'The software stack: driver, CUDA and framework versions must line up',
    kind: 'Step',
    body: [
      'A GPU container depends on two layers: the <strong>driver</strong>, installed on the host, and the <strong>CUDA runtime and libraries</strong>, shipped inside the image with PyTorch or vLLM. The driver must support the image’s CUDA version.',
      'Driver 535 shipped with CUDA 12.2, so a PyTorch cu121 wheel ran natively. A vLLM image built on CUDA 12.8 still ran there through <strong>minor-version compatibility</strong>, but code needing newer driver features or PTX JIT can fail. A CUDA 13.0 image on driver 570 <strong>failed</strong>: CUDA 13 needs driver branch 580 or newer.',
      'So upgrade drivers before images, keep node pools on known driver versions, and pin the CUDA build of your framework. On Kubernetes, the <strong>GPU Operator</strong> installs the driver, container toolkit and device plugin on each GPU node.',
    ],
    example: { title: 'Upgrade order', steps: [
      'Check the image’s CUDA version',
      'Upgrade node drivers first',
      'Roll images after',
      'Test on one node pool',
    ] },
    note: { title: 'In practice', text: 'Errors like “CUDA driver version is insufficient for CUDA runtime version” or a model that falls back to CPU usually mean this mismatch. torch.version.cuda and nvidia-smi show the two sides.' },
    plain: [
      { term: 'driver', means: 'Host software that runs the GPU.', everyday: 'The engine control unit.', ai: 'Branch 535, 570, 580.' },
      { term: 'CUDA runtime', means: 'Libraries apps use for GPUs.', everyday: 'The car’s dashboard controls.', ai: '12.8 in the image.' },
      { term: 'GPU Operator', means: 'Installs GPU software on Kubernetes nodes.', everyday: 'A mechanic who sets up each car.', ai: 'Driver + plugin.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Driver 535 + CUDA 12.1', value: 'runs' },
      { label: 'Driver 535 + CUDA 12.8', value: 'runs, with caveats' },
      { label: 'Driver 570 + CUDA 13.0', value: 'fails', hot: true },
      { label: 'CUDA 13 needs', value: 'driver 580+' },
    ],
    view: () => row(
      table({ title: 'node driver vs image CUDA', cols: ['image', 'result'],
        rows: [['CUDA 12.1', 'runs'], ['CUDA 12.8', 'minor-version compatibility'], ['CUDA 12.8', 'runs'], ['CUDA 13.0', 'fails'], ['CUDA 13.0', 'runs']],
        lead: (i) => ['535', '535', '570', '570', '580'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_STACK, 'python', 'cuda_stack.py'), output(OUT_STACK, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Capacity planning',
    title: 'Capacity planning: from users to GPUs, with a utilisation target and spare capacity for failures',
    kind: 'Step',
    body: [
      'Work from demand to hardware. 2,000 active users sending a message a minute is <strong>33.3 requests/s</strong>; with 400-token answers and 1,500-token prompts that is 13,333 output and 50,000 prompt tokens per second at peak.',
      'Divide by the throughput one GPU gives at your latency target (stand-in benchmarks here), and run at <strong>70%</strong> of that ceiling. An 8B model on L40S needed 7.9 GPUs of work: <strong>10</strong> with one spare per zone in two zones, or <strong>16</strong> to keep serving if a whole zone fails. On H100s: 6. A 70B 4-bit model on H100s: 16, or 26.',
      'The benchmark must use your own prompt and answer lengths and measure throughput at an acceptable latency, not the peak number on a vendor slide.',
    ],
    example: { title: 'Sizing steps', steps: [
      'Peak users -> requests/s',
      'Requests -> tokens/s',
      'Benchmark tokens/s per GPU at target latency',
      'Divide, add headroom and spares',
    ] },
    note: { title: 'In practice', text: 'Prompt tokens matter too: long RAG prompts make prefill the bottleneck. Track tokens per second, not just requests, in your dashboards and load tests.' },
    plain: [
      { term: 'capacity plan', means: 'How much hardware for peak demand.', everyday: 'Counting buses for rush hour.', ai: '10 L40S.' },
      { term: 'N+1', means: 'One spare beyond what is needed.', everyday: 'A spare tyre.', ai: 'Per zone.' },
      { term: 'utilisation target', means: 'How full you plan to run.', everyday: 'Not booking every seat.', ai: '70%.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Peak demand', value: '13,333 output tokens/s' },
      { label: '8B on L40S', value: '7.9 GPUs of work' },
      { label: 'Deploy, N+1 per zone', value: '10', hot: true },
      { label: 'Survive a zone loss', value: '16' },
    ],
    view: () => row(
      table({ title: 'GPUs for 13,333 output tokens/s', cols: ['work', 'N+1 per zone', 'zone loss'],
        rows: [['7.9', '10', '16'], ['2.4', '6', '6'], ['12.7', '16', '26']],
        lead: (i) => ['8B bf16, L40S', '8B bf16, H100', '70B 4-bit, H100'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_CAPACITY, 'python', 'capacity_plan.py'), output(OUT_CAPACITY, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Cost per token',
    title: 'Cost per million tokens: self-hosting is cheap when GPUs are busy and expensive when idle',
    kind: 'Step',
    body: [
      'A rented GPU costs the same per hour whether it is busy or not, so the cost per token depends on <strong>utilisation</strong>. With example prices, an 8B model on an H100 cost <strong>103</strong> rupees per million output tokens at 10% busy, 34 at 30% and <strong>15</strong> at 70%.',
      'A small-model API at an example 170 rupees per million costs the same at any traffic level. The self-hosted 8B model beat it above about <strong>6%</strong> utilisation, before counting engineers, monitoring and quiet nights. A 70B model cost 537 rupees at 10% busy and 77 at 70%, against 2,800 for a large-model API.',
      'Low or spiky traffic favours APIs or scale-to-zero; steady, high traffic and data that must stay in-house favour self-hosting. Many products use both: a self-hosted small model for most requests and an API for the hard ones.',
    ],
    example: { title: 'Cost per 1M tokens', steps: [
      'GPU price per hour',
      'Tokens per hour when busy',
      'Times real utilisation',
      'Plus people and idle time',
    ] },
    note: { title: 'In practice', text: 'Measure utilisation over a whole week, nights included. A fleet sized for the daily peak often averages 20-30% unless it scales down or runs batch work at night.' },
    plain: [
      { term: 'cost per million tokens', means: 'Price of a fixed amount of output.', everyday: 'Price per kilo, not per bag.', ai: '15 vs 103 rupees.' },
      { term: 'utilisation', means: 'Share of time doing useful work.', everyday: 'How full the bus runs.', ai: '10% vs 70%.' },
      { term: 'scale to zero', means: 'No servers when no traffic.', everyday: 'Turning off the lights.', ai: 'Quiet nights.' },
    ],
    lines: part(8),
    facts: [
      { label: '8B H100 at 10% busy', value: '103 rupees / 1M' },
      { label: '8B H100 at 70% busy', value: '15 rupees / 1M', hot: true },
      { label: 'Small model API', value: '170 rupees / 1M' },
      { label: 'Prices', value: 'examples' },
    ],
    view: () => row(
      table({ title: 'rupees per 1M output tokens (examples)', cols: ['10% busy', '30%', '70%'],
        rows: [['174', '58', '25'], ['103', '34', '15'], ['537', '179', '77']],
        lead: (i) => ['8B, L40S', '8B, H100', '70B 4-bit, H100'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_COSTTOK, 'python', 'cost_per_token.py'), output(OUT_COSTTOK, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Failures at scale',
    title: 'Failures at scale: a big cluster loses a GPU every few hours, so checkpoint at the right interval',
    kind: 'Step',
    body: [
      'GPUs, hosts and network links fail, and with thousands of them failures are routine. The Llama 3 paper reported <strong>419</strong> unexpected interruptions in 54 days on 16,384 H100s: one every <strong>3.1 hours</strong>, or one per about 50,677 GPU-hours.',
      'Each failure loses the work since the last checkpoint, and each checkpoint costs time. <strong>Young’s formula</strong> gives the best interval: the square root of 2 × save time × time between failures. With 5-minute saves, 64 GPUs should checkpoint about every 689 minutes and lose about 1.5% of their time.',
      'At 512 GPUs: every 244 minutes, about 4% lost. At 16,384: every <strong>43 minutes</strong>, and still about <strong>23%</strong> lost. Big labs fight this with asynchronous checkpoints written to local disk first, health checks before jobs start, and automatic restarts.',
    ],
    example: { title: 'Reduce lost time', steps: [
      'Checkpoint at Young’s interval',
      'Make saves fast and asynchronous',
      'Health-check GPUs before jobs',
      'Restart automatically on spares',
    ] },
    note: { title: 'In practice', text: 'The same maths applies to spot instances in 16 Cloud Computing: treat a reclaim like a failure. Test restores from checkpoints, because a checkpoint you cannot load is worthless.' },
    plain: [
      { term: 'MTBF', means: 'Mean time between failures.', everyday: 'How often the car breaks down.', ai: '3.1 h at 16,384 GPUs.' },
      { term: 'Young’s formula', means: 'Best checkpoint interval.', everyday: 'How often to save a long document.', ai: 'sqrt(2 x save x MTBF).' },
      { term: 'asynchronous checkpoint', means: 'Saving while training continues.', everyday: 'Autosave in the background.', ai: 'Shrinks the loss.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Reported interruptions', value: '419 in 54 days' },
      { label: '16,384 GPUs', value: 'one every 3.1 h' },
      { label: 'Best interval there', value: '43 min' },
      { label: 'Time lost there', value: 'about 23%', hot: true },
    ],
    view: () => row(
      table({ title: '5-minute saves, by cluster size', cols: ['failure every', 'checkpoint every', 'time lost'],
        rows: [['791.8 h', '689 min', '1.5%'], ['99.0 h', '244 min', '4.1%'], ['12.4 h', '86 min', '11.6%'], ['3.1 h', '43 min', '23.2%']],
        lead: (i) => ['64 GPUs', '512 GPUs', '4,096 GPUs', '16,384 GPUs'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_FAIL, 'python', 'checkpoint_interval.py'), output(OUT_FAIL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Keep GPUs fed',
    title: 'Keep the GPU fed: overlap data loading with compute, or the expensive part waits',
    kind: 'Step',
    body: [
      'A GPU that waits for data is money spent on nothing. Here, loading a batch takes <strong>30 ms</strong> and a GPU step 20 ms (real threads, with sleeps standing in for disk reads and GPU work).',
      'Loading and then computing kept the GPU busy only <strong>40%</strong> of the time: 2.01 s for 40 batches. One loader thread prefetching into a queue raised it to 66% (1.23 s), but one loader cannot keep up with a step shorter than a load.',
      'Two loader threads kept the GPU busy <strong>96%</strong> of the time and finished in 0.84 s. In PyTorch this is DataLoader with num_workers and prefetch_factor, plus pinned memory and fast, local data formats.',
    ],
    example: { title: 'GPU underused? Check', steps: [
      'Is it waiting for data?',
      'More loader workers, prefetch',
      'Faster formats, local cache',
      'Bigger batches, profile the timeline',
    ] },
    note: { title: 'Interview tip', text: 'Cover choosing GPUs by memory and bandwidth, why decode is memory-bound and how batching helps, tensor parallelism and NVLink vs PCIe, monitoring with SM activity and ECC, MIG and time-slicing, driver and CUDA compatibility, capacity planning with spares, cost per million tokens vs APIs, checkpoint intervals at scale, and data loading.' },
    plain: [
      { term: 'prefetching', means: 'Loading the next batch early.', everyday: 'Laying out the next ingredients while cooking.', ai: '40% -> 96%.' },
      { term: 'num_workers', means: 'Parallel data loader processes.', everyday: 'More kitchen helpers.', ai: '2 loaders.' },
      { term: 'GPU starvation', means: 'GPU idle waiting for input.', everyday: 'A chef waiting for deliveries.', ai: '40% busy.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Load then compute', value: '40% busy, 2.01 s' },
      { label: '1 prefetching loader', value: '66% busy' },
      { label: '2 prefetching loaders', value: '96% busy, 0.84 s', hot: true },
      { label: 'Load vs step', value: '30 ms vs 20 ms' },
    ],
    view: () => row(
      col(
        table({ title: '40 batches', cols: ['time', 'GPU busy'],
          rows: [['2.01 s', '40%'], ['1.23 s', '66%'], ['0.84 s', '96%']],
          lead: (i) => ['load, then compute', '1 loader, prefetch', '2 loaders, prefetch'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
        callout('Choose GPUs by fit and bandwidth, batch to share weight reads, split models only over fast links, watch SM activity and errors, share small models with MIG, keep drivers ahead of CUDA, size with spares, compare cost per token with APIs, checkpoint wisely, and keep GPUs fed.', 'hot'),
      ),
      col(codeBox(PY_FEED, 'python', 'keep_gpu_fed.py'), output(OUT_FEED, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about GPU Infrastructure',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 7 and 8 come up most: choosing a GPU by memory and bandwidth, why decode is memory-bound, sizing a fleet, and self-hosting vs an API. Expect a follow-up on monitoring (why utilisation misleads) or on driver and CUDA errors.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a GPU setup you ran or would run: the model and why it fits the chosen card, benchmarks at your latency target, the fleet size with spares across zones, MIG or a shared server for small models, DCGM metrics and alerts, a driver and CUDA upgrade process, cost per million tokens against an API, and checkpoints for training jobs.' },
    view: () => row(col(...GPUI_QA.slice(0, 5)), col(...GPUI_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is fit and speed; 2 is capacity; 3 is cost per token; 4 is a checkpoint interval; 5 is MIG packing.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Pick an open model you would like to serve, work out its weight size in bf16 and 4-bit, choose a GPU from the table, estimate the decode ceiling, size a fleet for a traffic level you choose, and compare the cost per million tokens with an API price. If you can rent a GPU for an hour, measure tokens/s with vLLM and compare with your estimate.' },
    lines: part(11),
    view: () => row(
      col(...GPUI_PRACTICE_CARDS),
      col(
        codeBox(GPUI_PY_PRACTICE, 'python', 'practice.py'),
        output(GPUI_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
