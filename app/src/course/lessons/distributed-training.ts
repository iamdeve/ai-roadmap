// 16 · Distributed training: why one GPU is not enough, collective
// operations, DDP, scaling efficiency, gradient accumulation with no_sync,
// ZeRO and FSDP, tensor parallelism, pipeline parallelism and the bubble,
// distributed checkpoints with resharding, and planning 3D parallelism.
// Parts 2 to 7 and 9 run real PyTorch 2.15 torch.distributed code (gloo
// backend, FSDP2, distributed checkpoint) on 4 CPU processes of one machine,
// standing in for GPUs; timings come from shared CPU cores, so scaling is
// worse than on real GPUs. Parts 1, 8 and 10 are calculations. The basics of
// 6ND and memory per parameter are in 06 GPU Computing.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why training is spread over many GPUs: one GPU is too slow and too small (6ND for time, 16 bytes per parameter for memory)
import math
def plan(params, tokens, gpus, tflops=989, mfu=0.40, gpu_gb=80):
    flops = 6 * params * tokens                                           # forward + backward, from 06 GPU Computing
    days = flops / (gpus * tflops * 1e12 * mfu) / 86400
    train_gb = params * 16 / 1e9                                          # bf16 weights + grads, fp32 master copy + Adam moments
    return days, train_gb, train_gb / gpu_gb
for name, p, t in [('1B model, 20B tokens', 1e9, 20e9), ('7B model, 2T tokens', 7e9, 2e12), ('70B model, 15T tokens', 70e9, 15e12)]:
    print(name)
    for g in (1, 64, 1024, 16384):
        days, gb, n = plan(p, t, g)
        when = '%s days' % f'{days:,.1f}' if days >= 1 else '%.1f hours' % (days * 24)
        print('  %6s H100s: %16s%s' % (f'{g:,}', when, '' if g > 1 else '   (training state %s GB = %.1f GPUs of memory before activations)' % (f'{gb:,.0f}', n)))
print('MFU (model FLOPs utilisation) of 40% is a good real-world figure; data loading, communication and failures eat the rest')`;
const OUT_WHY = String.raw`1B model, 20B tokens
       1 H100s:         3.5 days   (training state 16 GB = 0.2 GPUs of memory before activations)
      64 H100s:        1.3 hours
   1,024 H100s:        0.1 hours
  16,384 H100s:        0.0 hours
7B model, 2T tokens
       1 H100s:     2,457.6 days   (training state 112 GB = 1.4 GPUs of memory before activations)
      64 H100s:        38.4 days
   1,024 H100s:         2.4 days
  16,384 H100s:        3.6 hours
70B model, 15T tokens
       1 H100s:   184,319.2 days   (training state 1,120 GB = 14.0 GPUs of memory before activations)
      64 H100s:     2,880.0 days
   1,024 H100s:       180.0 days
  16,384 H100s:        11.2 days
MFU (model FLOPs utilisation) of 40% is a good real-world figure; data loading, communication and failures eat the rest`;
const PY_COLL = String.raw`# 2. Collective operations: how processes share tensors (real torch.distributed with the gloo backend, 4 CPU processes)
import os, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch, torch.distributed as dist, torch.multiprocessing as mp
torch.set_num_threads(1)
PORT = [29700]
def launch(fn, world=4, *args):                                          # like torchrun: start one process per rank, collect results
    PORT[0] += 1; ctx = mp.get_context('fork'); q = ctx.Queue()
    def wrap(rank):
        torch.set_num_threads(1)
        dist.init_process_group('gloo', init_method='tcp://127.0.0.1:%d' % PORT[0], rank=rank, world_size=world)
        q.put((rank, fn(rank, world, *args))); dist.barrier(); dist.destroy_process_group()
    ps = [ctx.Process(target=wrap, args=(r,)) for r in range(world)]; [p.start() for p in ps]
    out = dict(q.get(timeout=300) for _ in ps); [p.join() for p in ps]
    return [out[r] for r in range(world)]
def collectives(rank, world):
    res = {}
    t = torch.tensor([float(rank + 1)]); dist.all_reduce(t); res['all_reduce (sum)'] = t.item()
    t = torch.tensor([float(rank * 10)]); dist.broadcast(t, src=0); res['broadcast from 0'] = t.item()
    parts = [torch.zeros(1) for _ in range(world)]; dist.all_gather(parts, torch.tensor([float(rank)])); res['all_gather'] = [p.item() for p in parts]
    out = torch.zeros(1); dist.reduce_scatter_tensor(out, torch.arange(world, dtype=torch.float32) + rank); res['reduce_scatter'] = out.item()   # sum, then each rank keeps its slice
    big = torch.ones(25_000_000)                                          # 100 MB of float32 gradients
    dist.barrier(); t0 = time.perf_counter(); dist.all_reduce(big); secs = time.perf_counter() - t0
    res['100 MB all_reduce'] = secs
    return res
r = launch(collectives)
for k in ('all_reduce (sum)', 'broadcast from 0', 'all_gather', 'reduce_scatter'):
    print('%-17s every rank gets: %s' % (k, [x[k] for x in r]))
secs = max(x['100 MB all_reduce'] for x in r)
print('100 MB all_reduce over 4 processes: %.2f s, bus bandwidth %.2f GB/s (ring: each rank moves 2 x 3/4 of the data)' % (secs, 0.1 * 2 * 3 / 4 / secs))`;
const OUT_COLL = String.raw`all_reduce (sum)  every rank gets: [10.0, 10.0, 10.0, 10.0]
broadcast from 0  every rank gets: [0.0, 0.0, 0.0, 0.0]
all_gather        every rank gets: [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]
reduce_scatter    every rank gets: [6.0, 10.0, 14.0, 18.0]
100 MB all_reduce over 4 processes: 0.13 s, bus bandwidth 1.17 GB/s (ring: each rank moves 2 x 3/4 of the data)`;
const PY_DDP = String.raw`# 3. Data parallelism with DDP: every rank holds the whole model, trains on its own slice of data, and gradients are averaged
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
g = torch.Generator().manual_seed(0)
DATA_X = torch.randn(4096, 32, generator=g); DATA_Y = (DATA_X[:, :4].sum(1, keepdim=True) > 0).float()
def make_model():
    torch.manual_seed(42)                                                  # same starting weights on every rank
    return nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 1))
def train_ddp(rank, world, steps=50, per_rank=64):
    model = DDP(make_model()); opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for s in range(steps):
        idx = torch.arange(s * per_rank * world, (s + 1) * per_rank * world) % len(DATA_X)
        mine = idx[rank::world]                                            # a different slice of the global batch on each rank
        loss = nn.functional.binary_cross_entropy_with_logits(model(DATA_X[mine]), DATA_Y[mine])
        opt.zero_grad(); loss.backward(); opt.step()                       # backward() all-reduces (averages) the gradients
    w = torch.cat([p.detach().flatten() for p in model.parameters()])
    return w.numpy(), loss.item()                                         # plain numpy back to the parent
r = launch(train_ddp)
print('after 50 steps, largest weight difference between ranks: %.1e (every rank holds the same model)' % max(float(abs(x[0] - r[0][0]).max()) for x in r))
single = make_model(); opt = torch.optim.SGD(single.parameters(), lr=0.1)          # one process, the same global batch of 256
for s in range(50):
    idx = torch.arange(s * 256, (s + 1) * 256) % len(DATA_X)
    loss = nn.functional.binary_cross_entropy_with_logits(single(DATA_X[idx]), DATA_Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
w1 = torch.cat([p.detach().flatten() for p in single.parameters()])
print('versus one process with the same batch of 256: largest difference %.1e -> DDP is the same maths, split 4 ways' % float(abs(w1.numpy() - r[0][0]).max()))
print('final loss on each rank\'s own slice: %s' % ', '.join('%.4f' % x[1] for x in r))`;
const OUT_DDP = String.raw`after 50 steps, largest weight difference between ranks: 0.0e+00 (every rank holds the same model)
versus one process with the same batch of 256: largest difference 4.5e-08 -> DDP is the same maths, split 4 ways
final loss on each rank's own slice: 0.4013, 0.4398, 0.4086, 0.3809`;
const PY_SCALE = String.raw`# 4. Scaling: more ranks process more samples per second, but the gradient all-reduce costs more as you add them (measured)
def big_model():
    torch.manual_seed(1); return nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1))
def bench(rank, world, steps=20, per_rank=256, sync=True):
    model = DDP(big_model()); opt = torch.optim.SGD(model.parameters(), lr=0.01)
    x, y = torch.randn(per_rank, 256), torch.randn(per_rank, 1)
    for i in range(steps + 3):
        if i == 3: dist.barrier(); t0 = time.perf_counter()               # 3 warm-up steps
        if sync: loss = nn.functional.mse_loss(model(x), y); opt.zero_grad(); loss.backward()
        else:
            with model.no_sync(): loss = nn.functional.mse_loss(model(x), y); opt.zero_grad(); loss.backward()   # skip the all-reduce
        opt.step()
    return (time.perf_counter() - t0) / steps
params = sum(p.numel() for p in big_model().parameters())
print('model: %s parameters = %.1f MB of gradients to average every step' % (f'{params:,}', params * 4 / 1e6))
base = None
for world in (1, 2, 4):
    step = max(launch(bench, world)); compute = max(launch(bench, world, 20, 256, False))
    sps = world * 256 / step; base = base or sps
    print('%d rank(s): %.1f ms per step (%.1f ms of it in all-reduce), %6s samples/s, scaling efficiency %3.0f%%' % (world, step * 1000, (step - compute) * 1000, f'{sps:,.0f}', 100 * sps / (base * world)))
print('here 4 ranks also share 4 CPU cores and their memory, so compute slows too; on GPUs each rank has its own GPU')
print('and DDP overlaps the all-reduce with backward, in gradient buckets, so fast links (NVLink, InfiniBand) keep efficiency high')`;
const OUT_SCALE = String.raw`model: 1,313,793 parameters = 5.3 MB of gradients to average every step
1 rank(s): 17.6 ms per step (1.8 ms of it in all-reduce), 14,565 samples/s, scaling efficiency 100%
2 rank(s): 24.0 ms per step (9.4 ms of it in all-reduce), 21,326 samples/s, scaling efficiency  73%
4 rank(s): 31.3 ms per step (15.5 ms of it in all-reduce), 32,715 samples/s, scaling efficiency  56%
here 4 ranks also share 4 CPU cores and their memory, so compute slows too; on GPUs each rank has its own GPU
and DDP overlaps the all-reduce with backward, in gradient buckets, so fast links (NVLink, InfiniBand) keep efficiency high`;
const PY_ACCUM = String.raw`# 5. Gradient accumulation: a big effective batch from small micro-batches, and no_sync so you average gradients only once
def accumulate(rank, world, micro=64, accum=4, steps=10, skip_sync=True):
    model = DDP(big_model()); opt = torch.optim.SGD(model.parameters(), lr=0.01)
    calls = [0]
    def counting_hook(state, bucket):                                      # the default averaging, plus a counter
        calls[0] += 1
        return dist.all_reduce(bucket.buffer().div_(world), async_op=True).get_future().then(lambda f: f.value()[0])
    model.register_comm_hook(None, counting_hook)
    gen = torch.Generator().manual_seed(rank); x, y = torch.randn(micro * accum, 256, generator=gen), torch.randn(micro * accum, 1, generator=gen)
    dist.barrier(); t0 = time.perf_counter()
    for s in range(steps):
        opt.zero_grad()
        for k in range(accum):
            xb, yb = x[k * micro:(k + 1) * micro], y[k * micro:(k + 1) * micro]
            if skip_sync and k < accum - 1:
                with model.no_sync(): (nn.functional.mse_loss(model(xb), yb) / accum).backward()   # keep adding into .grad locally
            else: (nn.functional.mse_loss(model(xb), yb) / accum).backward()                           # last micro-batch: all-reduce once
        opt.step()
    w = torch.cat([p.detach().flatten() for p in model.parameters()]).numpy()
    return w, calls[0] / steps, (time.perf_counter() - t0) / steps
def full_batch(rank, world, steps=10):
    model = DDP(big_model()); opt = torch.optim.SGD(model.parameters(), lr=0.01)
    gen = torch.Generator().manual_seed(rank); x, y = torch.randn(256, 256, generator=gen), torch.randn(256, 1, generator=gen)
    for s in range(steps):
        opt.zero_grad(); nn.functional.mse_loss(model(x), y).backward(); opt.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()]).numpy()
a = launch(accumulate); b = launch(accumulate, 4, 64, 4, 10, False); f = launch(full_batch)
print('4 ranks x 4 micro-batches of 64 = effective batch of 1,024 per step')
print('  with no_sync:    %.0f bucket all-reduces per step, %.1f ms per step' % (a[0][1], a[0][2] * 1000))
print('  without no_sync: %.0f bucket all-reduces per step, %.1f ms per step' % (b[0][1], b[0][2] * 1000))
print('same weights as one batch of 256 per rank: largest difference %.1e' % float(abs(a[0][0] - f[0]).max()))`;
const OUT_ACCUM = String.raw`4 ranks x 4 micro-batches of 64 = effective batch of 1,024 per step
  with no_sync:    2 bucket all-reduces per step, 46.0 ms per step
  without no_sync: 8 bucket all-reduces per step, 95.1 ms per step
same weights as one batch of 256 per rank: largest difference 3.7e-09`;
const PY_FSDP = String.raw`# 6. Sharding with ZeRO / FSDP: split parameters, gradients and optimizer state across ranks (real FSDP2 on 4 processes)
from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
def train_fsdp(rank, world, steps=10):
    mesh = init_device_mesh('cpu', (world,))
    model = big_model()
    for layer in model:
        if isinstance(layer, nn.Linear): fully_shard(layer, mesh=mesh)        # each layer gathered just in time, then freed
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(rank); x, y = torch.randn(256, 256, generator=gen), torch.randn(256, 1, generator=gen)
    for s in range(steps):
        opt.zero_grad(); loss = nn.functional.mse_loss(model(x), y); loss.backward(); opt.step()
    local = sum(p.to_local().numel() for p in model.parameters())
    state = sum(v.to_local().numel() for st in opt.state.values() for v in st.values() if torch.is_tensor(v) and v.dim() > 0)
    return local, state, loss.item()
def train_ddp_adam(rank, world, steps=10):
    model = DDP(big_model()); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(rank); x, y = torch.randn(256, 256, generator=gen), torch.randn(256, 1, generator=gen)
    for s in range(steps):
        opt.zero_grad(); loss = nn.functional.mse_loss(model(x), y); loss.backward(); opt.step()
    state = sum(v.numel() for st in opt.state.values() for v in st.values() if torch.is_tensor(v) and v.dim() > 0)
    return sum(p.numel() for p in model.parameters()), state, loss.item()
fs, dd = launch(train_fsdp), launch(train_ddp_adam)
print('per rank        parameters held   Adam state held   loss after 10 steps (rank 0)')
print('DDP             %15s %17s   %.6f' % (f'{dd[0][0]:,}', f'{dd[0][1]:,}', dd[0][2]))
print('FSDP (ZeRO-3)   %15s %17s   %.6f' % (f'{fs[0][0]:,}', f'{fs[0][1]:,}', fs[0][2]))
P, N = 7e9, 8                                                              # 7B model on 8 GPUs, bytes per parameter: 2 weights + 2 grads + 12 Adam/master
for name, w, g, o in [('DDP', 2, 2, 12), ('ZeRO-1 (shard optimizer)', 2, 2, 12 / N), ('ZeRO-2 (+ gradients)', 2, 2 / N, 12 / N), ('ZeRO-3 / FSDP (+ weights)', 2 / N, 2 / N, 12 / N)]:
    print('  7B on 8 GPUs, %-26s %5.1f GB per GPU for training state' % (name, P * (w + g + o) / 1e9))`;
const OUT_FSDP = String.raw`per rank        parameters held   Adam state held   loss after 10 steps (rank 0)
DDP                   1,313,793         2,627,586   0.827901
FSDP (ZeRO-3)           329,217           658,434   0.827901
  7B on 8 GPUs, DDP                        112.0 GB per GPU for training state
  7B on 8 GPUs, ZeRO-1 (shard optimizer)    38.5 GB per GPU for training state
  7B on 8 GPUs, ZeRO-2 (+ gradients)        26.2 GB per GPU for training state
  7B on 8 GPUs, ZeRO-3 / FSDP (+ weights)   14.0 GB per GPU for training state`;
const PY_TP = String.raw`# 7. Tensor parallelism: split one layer's weight matrices across ranks (a Megatron-style MLP, checked against the full layer)
def tp_mlp(rank, world, d=512, hidden=2048):
    torch.manual_seed(7); x = torch.randn(8, d); A = torch.randn(d, hidden) / d ** 0.5; B = torch.randn(hidden, d) / hidden ** 0.5
    full = torch.nn.functional.gelu(x @ A) @ B                             # what one GPU would compute
    cols = hidden // world
    A_part, B_part = A[:, rank * cols:(rank + 1) * cols], B[rank * cols:(rank + 1) * cols, :]   # A split by columns, B by rows
    partial = torch.nn.functional.gelu(x @ A_part) @ B_part                # each rank: its quarter, no talking needed in between
    dist.all_reduce(partial)                                               # one all-reduce adds the four partial results
    return float((partial - full).abs().max()), A_part.numel() + B_part.numel(), A.numel() + B.numel(), partial.numel() * 4
r = launch(tp_mlp)
err, mine, total, msg = r[0]
print('MLP 512 -> 2048 -> 512 split over 4 ranks: each holds %s of %s weights (%.0f%%)' % (f'{mine:,}', f'{total:,}', 100 * mine / total))
print('largest difference from the full layer: %.1e -> the same result' % max(x[0] for x in r))
print('communication: one all-reduce of the output, %s bytes for 8 tokens, after every MLP and every attention block' % f'{msg:,}')
print('that happens twice per layer for every token, which is why tensor parallelism stays inside one NVLink machine')`;
const OUT_TP = String.raw`MLP 512 -> 2048 -> 512 split over 4 ranks: each holds 524,288 of 2,097,152 weights (25%)
largest difference from the full layer: 1.3e-06 -> the same result
communication: one all-reduce of the output, 16,384 bytes for 8 tokens, after every MLP and every attention block
that happens twice per layer for every token, which is why tensor parallelism stays inside one NVLink machine`;
const PY_PP = String.raw`# 8. Pipeline parallelism: split the layers into stages, and fill the pipeline with micro-batches to shrink the idle "bubble"
def schedule(p, m, f=1, b=2):                                              # GPipe: all forwards, then all backwards
    busy = {s: [] for s in range(p)}
    for i in range(m):
        for s in range(p): busy[s].append(('F%d' % i, s + i, f))            # stage s runs forward of micro-batch i at time s + i
    t_back = (m + p - 1) * f
    for i in range(m):
        for s in reversed(range(p)): busy[s].append(('B%d' % i, t_back + (p - 1 - s) * b + i * b, b))
    end = max(t + d for v in busy.values() for _, t, d in v)
    idle = sum(end - sum(d for _, _, d in v) for v in busy.values()) / (p * end)
    return busy, end, idle
busy, end, idle = schedule(4, 4)
print('4 stages, 4 micro-batches, forward pass (time ->):')
for s in range(4):
    row = ['..'] * 7
    for name, t, d in busy[s]:
        if name.startswith('F'): row[t] = name
    print('  stage %d  %s' % (s, ' '.join(row)))
for m in (1, 4, 16, 64):
    _, end, idle = schedule(4, m)
    print('4 stages, %2d micro-batches: idle %4.1f%% of GPU time (formula (p-1)/(m+p-1) = %4.1f%%)' % (m, 100 * idle, 100 * 3 / (m + 3)))
print('GPipe keeps activations for all micro-batches; 1F1B interleaves one forward and one backward, so a stage holds at most p of them')`;
const OUT_PP = String.raw`4 stages, 4 micro-batches, forward pass (time ->):
  stage 0  F0 F1 F2 F3 .. .. ..
  stage 1  .. F0 F1 F2 F3 .. ..
  stage 2  .. .. F0 F1 F2 F3 ..
  stage 3  .. .. .. F0 F1 F2 F3
4 stages,  1 micro-batches: idle 75.0% of GPU time (formula (p-1)/(m+p-1) = 75.0%)
4 stages,  4 micro-batches: idle 42.9% of GPU time (formula (p-1)/(m+p-1) = 42.9%)
4 stages, 16 micro-batches: idle 15.8% of GPU time (formula (p-1)/(m+p-1) = 15.8%)
4 stages, 64 micro-batches: idle  4.5% of GPU time (formula (p-1)/(m+p-1) =  4.5%)
GPipe keeps activations for all micro-batches; 1F1B interleaves one forward and one backward, so a stage holds at most p of them`;
const PY_CKPT = String.raw`# 9. Checkpoints for sharded training: every rank saves its own shard, and a restart can even use a different number of ranks
import shutil
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
CKPT = '/tmp/dist-ckpt'
def fsdp_setup(world):
    mesh = init_device_mesh('cpu', (world,)); model = big_model()
    for layer in model:
        if isinstance(layer, nn.Linear): fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3)
def batch(step):                                                           # the same global data whatever the world size
    gen = torch.Generator().manual_seed(1000 + step); return torch.randn(256, 256, generator=gen), torch.randn(256, 1, generator=gen)
def run(rank, world, start, stop, save=False, load=False):
    model, opt = fsdp_setup(world)
    if load:
        sd = {'model': get_state_dict(model, opt)[0], 'optim': get_state_dict(model, opt)[1]}
        dcp.load(sd, checkpoint_id=CKPT); set_state_dict(model, opt, model_state_dict=sd['model'], optim_state_dict=sd['optim'])
    losses = []
    for step in range(start, stop):
        x, y = batch(step); per = 256 // world
        xs, ys = x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per]
        opt.zero_grad(); loss = nn.functional.mse_loss(model(xs), ys); loss.backward(); opt.step()
        t = loss.detach().clone(); dist.all_reduce(t); losses.append(t.item() / world)
    if save:
        msd, osd = get_state_dict(model, opt); dcp.save({'model': msd, 'optim': osd}, checkpoint_id=CKPT)
    return losses
shutil.rmtree(CKPT, ignore_errors=True)
straight = launch(run, 4, 0, 20)[0]
first = launch(run, 4, 0, 10, True)[0]
files = sorted(os.listdir(CKPT))
resumed4 = launch(run, 4, 10, 20, False, True)[0]
resumed2 = launch(run, 2, 10, 20, False, True)[0]
print('checkpoint after step 10: %d files: %s' % (len(files), ', '.join(files)))
print('loss at steps 11-13: uninterrupted %s' % ', '.join('%.5f' % v for v in straight[10:13]))
print('                     resumed on 4  %s' % ', '.join('%.5f' % v for v in resumed4[:3]))
print('                     resumed on 2  %s  (resharded from 4 ranks to 2)' % ', '.join('%.5f' % v for v in resumed2[:3]))
print('largest loss difference over steps 11-20: on 4 ranks %.1e, on 2 ranks %.1e' % (max(abs(a - b) for a, b in zip(straight[10:], resumed4)), max(abs(a - b) for a, b in zip(straight[10:], resumed2))))`;
const OUT_CKPT = String.raw`checkpoint after step 10: 5 files: .metadata, __0_0.distcp, __1_0.distcp, __2_0.distcp, __3_0.distcp
loss at steps 11-13: uninterrupted 1.07945, 0.88168, 1.03203
                     resumed on 4  1.07945, 0.88168, 1.03203
                     resumed on 2  1.07945, 0.88168, 1.03203  (resharded from 4 ranks to 2)
largest loss difference over steps 11-20: on 4 ranks 0.0e+00, on 2 ranks 1.2e-07`;
const PY_PLAN = String.raw`# 10. Putting it together: choose data, tensor and pipeline parallel sizes for a 70B model on 64 GPUs (8 nodes x 8)
P, GPUS, PER_NODE, HBM = 70e9, 64, 8, 80
def state_gb(tp, pp, dp, shard_dp):                                       # training state per GPU, 16 bytes per parameter
    per = P / (tp * pp)                                                    # TP and PP split the model itself
    return per * (16 / dp if shard_dp else 16) / 1e9                       # FSDP/ZeRO-3 also splits it across the data-parallel ranks
plans = [('data parallel only (DDP)', 1, 1, 64, False), ('FSDP over all 64', 1, 1, 64, True),
         ('TP 8 in a node x FSDP 8', 8, 1, 8, True), ('TP 8 x PP 2 x DP 4', 8, 2, 4, False), ('TP 8 x PP 2 x FSDP 4', 8, 2, 4, True)]
for name, tp, pp, dp, shard in plans:
    gb = state_gb(tp, pp, dp, shard); assert tp * pp * dp == GPUS
    talk = 'TP inside one node over NVLink' if tp == PER_NODE else 'all traffic over the network'
    print('%-26s %6.1f GB per GPU %-16s %s' % (name, gb, '(fits)' if gb < HBM * 0.6 else '(does not fit)', talk))
print('(fits = under 60 percent of 80 GB, leaving room for activations)')
print('rule of thumb: TP within a node, PP across a few nodes if the model is still too big, FSDP or DP for the rest')
print('launch: torchrun --nnodes 8 --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint head:29500 train.py')`;
const OUT_PLAN = String.raw`data parallel only (DDP)   1120.0 GB per GPU (does not fit)   all traffic over the network
FSDP over all 64             17.5 GB per GPU (fits)           all traffic over the network
TP 8 in a node x FSDP 8      17.5 GB per GPU (fits)           TP inside one node over NVLink
TP 8 x PP 2 x DP 4           70.0 GB per GPU (does not fit)   TP inside one node over NVLink
TP 8 x PP 2 x FSDP 4         17.5 GB per GPU (fits)           TP inside one node over NVLink
(fits = under 60 percent of 80 GB, leaving room for activations)
rule of thumb: TP within a node, PP across a few nodes if the model is still too big, FSDP or DP for the rest
launch: torchrun --nnodes 8 --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint head:29500 train.py`;
const DIST_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Training time: a 3B model on 600B tokens, 6ND FLOPs, H100s at 989 TFLOPS and 40% MFU. How many days on 128 GPUs?
days = 6 * 3e9 * 600e9 / (128 * 989e12 * 0.4) / 86400
print(f'P1 {days:.1f} days')

# P2. ZeRO memory: a 13B model on 16 GPUs at 16 bytes per parameter (2 weights, 2 gradients, 12 optimizer).
#     Training state per GPU for DDP, ZeRO-1 and FSDP (ZeRO-3)?
P, N = 13e9, 16
print(f'P2 DDP {P * 16 / 1e9:.0f} GB, ZeRO-1 {P * (4 + 12 / N) / 1e9:.1f} GB, FSDP {P * 16 / N / 1e9:.1f} GB per GPU')

# P3. Pipeline bubble: 8 stages. What share of time is idle with 8 micro-batches, and how many micro-batches keep it under 10%?
p = 8
m = math.floor((p - 1) / 0.10 - (p - 1)) + 1
print(f'P3 with 8 micro-batches {(p - 1) / (8 + p - 1):.0%} idle; at least {m} micro-batches for under 10% ({(p - 1) / (m + p - 1):.1%})')

# P4. Effective batch: 32 GPUs, micro-batch 4 sequences, 8 accumulation steps. Sequences per optimizer step?
#     With no_sync, how many gradient all-reduces per step instead of 8?
print(f'P4 {32 * 4 * 8:,} sequences per step; 1 all-reduce per step instead of 8')

# P5. Ring all-reduce: each rank sends 2 x (n-1)/n of the data. For 14 GB of bf16 gradients on 8 GPUs at 400 GB/s per GPU,
#     how long does one all-reduce take at best?
print(f'P5 {2 * 7 / 8 * 14 / 400 * 1000:.0f} ms per all-reduce, before latency; overlap it with backward')`;
const DIST_OUT_PRACTICE = String.raw`P1 2.5 days
P2 DDP 208 GB, ZeRO-1 61.8 GB, FSDP 13.0 GB per GPU
P3 with 8 micro-batches 47% idle; at least 64 micro-batches for under 10% (9.9%)
P4 1,024 sequences per step; 1 all-reduce per step instead of 8
P5 61 ms per all-reduce, before latency; overlap it with backward`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why distribute', PY_WHY],
  ['collective operations', PY_COLL],
  ['data parallel with DDP', PY_DDP],
  ['scaling efficiency', PY_SCALE],
  ['gradient accumulation', PY_ACCUM],
  ['ZeRO and FSDP', PY_FSDP],
  ['tensor parallelism', PY_TP],
  ['pipeline parallelism', PY_PP],
  ['distributed checkpoints', PY_CKPT],
  ['combining methods', PY_PLAN],
  ['practice: solutions', DIST_PY_PRACTICE],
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

const DIST_QA = [
  card('1. Why is training split over many GPUs?', 'Two reasons: time and memory. Training takes about 6 x parameters x tokens FLOPs: a 7B model on 2T tokens would take about 2,458 days on one H100 at 40% MFU, 38 days on 64 and 2.4 on 1,024 (step 1). And training state costs about 16 bytes per parameter with Adam in mixed precision, 112 GB for 7B, more than one 80 GB GPU holds before activations.'),
  card('2. What are the main collective operations?', 'all_reduce sums (or averages) a tensor so every rank gets the result; broadcast copies from one rank to all; all_gather gives every rank everyone’s pieces; reduce_scatter sums and leaves each rank one slice (step 2). DDP uses all_reduce for gradients; FSDP uses all_gather for weights and reduce_scatter for gradients. NCCL runs them on NVIDIA GPUs, gloo on CPUs, usually in a ring or tree.'),
  card('3. How does DistributedDataParallel work?', 'Every rank holds a full copy of the model, gets a different slice of each batch, and during backward the gradients are averaged with all_reduce so every rank applies the same update (step 3). After 50 steps on 4 processes the weights on all ranks were identical, and matched one process training on the whole batch of 256 to within 4.5e-8. Start every rank from the same weights and give each rank different data (DistributedSampler).'),
  card('4. Why does adding GPUs not give perfectly linear speed-up?', 'Every step must average gradients, which costs time that grows with model size and is limited by the links (step 4). Here 1, 2 and 4 ranks gave 14,565, 21,326 and 32,715 samples/s, 73% and 56% scaling efficiency, with 15.5 ms of a 31.3 ms step in all-reduce at 4 ranks (on shared CPU cores). On GPUs, DDP overlaps the all-reduce with backward in buckets, and NVLink or InfiniBand keep efficiency high.'),
  card('5. What is gradient accumulation and why use no_sync?', 'Run several micro-batches, add their gradients, then take one optimizer step, to get a large batch without the memory (step 5). 4 ranks x 4 micro-batches of 64 gave an effective batch of 1,024 and the same weights as direct batches of 256 per rank (3.7e-9). With no_sync on all but the last micro-batch there were 2 bucket all-reduces per step instead of 8, and the step took 46.0 ms instead of 95.1.'),
  card('6. What do ZeRO and FSDP do?', 'They remove the duplication of data parallelism by sharding training state across ranks: ZeRO-1 shards optimizer state, ZeRO-2 also gradients, ZeRO-3 / FSDP also weights, gathering each layer only when needed (step 6). With real FSDP2 on 4 ranks each held 329,217 of 1,313,793 parameters and a quarter of the Adam state, with exactly the same loss as DDP. For 7B on 8 GPUs that is 112 GB per GPU with DDP vs 14 GB with FSDP.'),
  card('7. How does tensor parallelism split a layer?', 'Megatron-style: the first weight matrix of an MLP is split by columns and the second by rows, so each rank computes its part independently and one all-reduce adds the results (step 7). Over 4 ranks each held 25% of the weights and the output matched the full layer to 1.3e-6. It needs an all-reduce after every attention and MLP block for every token, so keep it within one NVLink node.'),
  card('8. What is pipeline parallelism and what is the bubble?', 'Layers are split into stages on different GPUs and micro-batches flow through them; at the start and end some stages wait, the bubble (step 8). With 4 stages the idle share was 75% with 1 micro-batch, 42.9% with 4, 15.8% with 16 and 4.5% with 64, matching (p-1)/(m+p-1). GPipe keeps activations for all micro-batches; 1F1B keeps at most p per stage.'),
  card('9. How do you checkpoint and resume sharded training?', 'Each rank saves its own shard in parallel with torch.distributed.checkpoint, with a metadata file describing the layout (step 9). A checkpoint after step 10 wrote 4 shard files and .metadata; resuming on 4 ranks gave exactly the same losses as an uninterrupted run, and resuming on 2 ranks (resharded) matched to 1.2e-7. Save model, optimizer, data position and random state, and test restores.'),
  card('10. How would you parallelise a 70B model on 64 GPUs?', 'Combine methods (3D parallelism): tensor parallel inside each 8-GPU node over NVLink, FSDP or data parallel across nodes, and pipeline parallel if the model still does not fit (step 10). Plain DDP needs 1,120 GB of training state per GPU, impossible; FSDP across all 64, or TP 8 x FSDP 8, needs 17.5 GB per GPU. Launch with torchrun on every node and check scaling efficiency before a long run.'),
];

const DIST_PRACTICE_CARDS = [
  card('P1. Training time', 'A 3B model on 600B tokens with 6ND FLOPs, on 128 H100s at 989 TFLOPS and 40% MFU. How many days?'),
  card('P2. ZeRO memory', 'A 13B model on 16 GPUs at 16 bytes per parameter. What is the training state per GPU with DDP, ZeRO-1 and FSDP?'),
  card('P3. Pipeline bubble', 'With 8 stages, what share of time is idle with 8 micro-batches, and how many micro-batches bring it under 10%?'),
  card('P4. Effective batch', '32 GPUs, micro-batch 4, 8 accumulation steps. How many sequences per optimizer step, and how many all-reduces per step with no_sync?'),
  card('P5. Ring all-reduce', 'Each rank sends 2 x (n-1)/n of the data. How long is one all-reduce of 14 GB on 8 GPUs at 400 GB/s per GPU, at best?'),
  card('Say it out loud', 'In one minute: “Your training job is too slow on one GPU and the model barely fits. How do you scale it to 32 GPUs, and what do you check?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-distributed-training',
  code,
  factsTitle: 'Distributed Training',
  factsFoot: 'Big models need many GPUs for time and for memory. Ranks share tensors with collectives (all-reduce, all-gather, reduce-scatter). DDP copies the model and averages gradients; ZeRO and FSDP shard training state; tensor parallelism splits layers inside a node; pipeline parallelism splits layers into stages and fills the bubble with micro-batches. Accumulate gradients with no_sync, checkpoint shards with distributed checkpoints, and combine methods for the largest models.',
  steps: [
  {
    label: 'Why distribute',
    title: 'Why training is spread over many GPUs: one GPU is too slow and too small',
    kind: 'Concept',
    body: [
      'Training cost follows <strong>6 × parameters × tokens</strong> FLOPs (06 GPU Computing). At 989 TFLOPS and a realistic 40% <strong>MFU</strong> (model FLOPs utilisation), a 1B model on 20B tokens takes 3.5 days on one H100 but 1.3 hours on 64.',
      'A 7B model on 2T tokens would take about <strong>2,458 days</strong> on one H100, 38.4 days on 64 and 2.4 days on 1,024. A 70B model on 15T tokens still takes 180 days on 1,024 GPUs and 11.2 days on 16,384.',
      'Memory is the second wall. Adam in mixed precision needs about <strong>16 bytes per parameter</strong> (bf16 weights and gradients, fp32 master weights and two moments): 112 GB for 7B, more than one 80 GB GPU before any activations. So we split the work, the data and the model itself.',
    ],
    example: { title: 'Ways to split', steps: [
      'Data parallel: copies, different data',
      'Sharded (ZeRO/FSDP): split the state',
      'Tensor parallel: split each layer',
      'Pipeline parallel: split by layers',
    ] },
    note: { title: 'In practice', text: 'Most teams fine-tune rather than pre-train; for that, one node of 8 GPUs with FSDP or DeepSpeed ZeRO is usually enough. The same ideas scale to thousands of GPUs.' },
    plain: [
      { term: 'MFU', means: 'Share of peak FLOPs a job really uses.', everyday: 'How much of the engine’s power reaches the wheels.', ai: '40%.' },
      { term: 'rank', means: 'One process in a distributed job.', everyday: 'One worker on a team.', ai: 'Usually one per GPU.' },
      { term: 'training state', means: 'Weights, gradients, optimizer moments.', everyday: 'Everything on the workbench.', ai: '16 bytes per parameter.' },
    ],
    lines: part(1),
    facts: [
      { label: '7B, 2T tokens, 1 GPU', value: '2,457.6 days' },
      { label: '7B on 1,024 GPUs', value: '2.4 days', hot: true },
      { label: '7B training state', value: '112 GB' },
      { label: 'MFU assumed', value: '40%' },
    ],
    view: () => row(
      table({ title: 'days at 40% MFU on H100s', cols: ['1 GPU', '64', '1,024'],
        rows: [['3.5', '1.3 hours', '0.1 hours'], ['2,457.6', '38.4', '2.4'], ['184,319.2', '2,880.0', '180.0']],
        lead: (i) => ['1B, 20B tokens', '7B, 2T tokens', '70B, 15T tokens'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_distribute.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 6 ? 'drop' : i === 8 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Collectives',
    title: 'Collective operations: how processes share tensors (real torch.distributed, 4 processes)',
    kind: 'Step',
    body: [
      'Distributed training is built on a few <strong>collective operations</strong> that every rank calls together. The code starts 4 processes with the gloo backend (NCCL plays this role on NVIDIA GPUs) and runs each one.',
      '<strong>all_reduce</strong> summed 1+2+3+4 so every rank got 10. <strong>broadcast</strong> copied rank 0’s value to all. <strong>all_gather</strong> gave every rank the list [0, 1, 2, 3]. <strong>reduce_scatter</strong> summed four vectors and left each rank one slice: 6, 10, 14 and 18.',
      'DDP averages gradients with all_reduce; FSDP gathers weights with all_gather and splits gradients with reduce_scatter. A 100 MB all_reduce here took 0.13 s, about 1.17 GB/s of bus bandwidth; NVLink moves hundreds of GB/s.',
    ],
    example: { title: 'Who uses which', steps: [
      'all_reduce: DDP gradients',
      'all_gather: FSDP weights',
      'reduce_scatter: FSDP gradients',
      'broadcast: initial weights',
    ] },
    note: { title: 'In practice', text: 'Collectives are usually done in a ring or a tree, so each rank sends about 2 × (n-1)/n of the data for an all-reduce whatever the number of ranks. Slow or uneven links between ranks slow everyone.' },
    plain: [
      { term: 'all-reduce', means: 'Combine values so all get the result.', everyday: 'Everyone adds their score to one total.', ai: 'Every rank got 10.' },
      { term: 'all-gather', means: 'Everyone gets everyone’s pieces.', everyday: 'Passing round all the pages.', ai: '[0, 1, 2, 3].' },
      { term: 'NCCL', means: 'NVIDIA’s library for GPU collectives.', everyday: 'The postal service between GPUs.', ai: 'gloo here.' },
    ],
    lines: part(2),
    facts: [
      { label: 'all_reduce of 1..4', value: '10 on every rank' },
      { label: 'reduce_scatter', value: '6, 10, 14, 18' },
      { label: '100 MB all_reduce', value: '0.13 s', hot: true },
      { label: 'Backend', value: 'gloo (CPU)' },
    ],
    view: () => row(
      table({ title: 'four collectives on 4 ranks', cols: ['what each rank ends with'],
        rows: [['10 (sum of 1..4)'], ['rank 0’s value'], ['[0, 1, 2, 3]'], ['its own slice of the sum']],
        lead: (i) => ['all_reduce', 'broadcast', 'all_gather', 'reduce_scatter'][i] }),
      col(codeBox(PY_COLL, 'python', 'collectives.py'), output(OUT_COLL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'DDP',
    title: 'Data parallelism with DDP: same model on every rank, different data, averaged gradients',
    kind: 'Step',
    body: [
      '<strong>DistributedDataParallel</strong> (DDP) is the workhorse. Every rank holds a full copy of the model, starts from the same weights, and processes a different slice of each batch. During backward, DDP averages the gradients across ranks, so every rank applies the same update.',
      'After 50 steps on 4 processes, the largest weight difference between ranks was <strong>0</strong>: they stayed identical. Compared with one process training on the whole batch of 256, the largest difference was <strong>4.5e-8</strong>, only float rounding. DDP is the same maths, split four ways.',
      'Each rank reported its loss on its own slice (0.40, 0.44, 0.41, 0.38), which is why logs usually average the loss across ranks before printing.',
    ],
    example: { title: 'A DDP script', steps: [
      'init_process_group, one rank per GPU',
      'Same seed for the model',
      'DistributedSampler for the data',
      'Wrap in DDP, train as usual',
    ] },
    note: { title: 'In practice', text: 'Launch with torchrun, which sets RANK, WORLD_SIZE and LOCAL_RANK for each process. Save checkpoints and print logs from rank 0 only, or every rank writes the same file.' },
    plain: [
      { term: 'DDP', means: 'Copies of the model, averaged gradients.', everyday: 'Four cooks following one recipe, comparing notes.', ai: 'Identical weights.' },
      { term: 'global batch', means: 'Samples per step across all ranks.', everyday: 'All plates served in one round.', ai: '256 = 4 x 64.' },
      { term: 'DistributedSampler', means: 'Gives each rank different data.', everyday: 'Dealing cards to each player.', ai: 'Slice per rank.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Ranks', value: '4' },
      { label: 'Weight difference between ranks', value: '0', hot: true },
      { label: 'vs one process, batch 256', value: '4.5e-8' },
      { label: 'Steps', value: '50' },
    ],
    view: () => row(
      table({ title: 'what each rank does per step', cols: ['action'],
        rows: [['forward on its 64 samples'], ['backward: local gradients'], ['all_reduce: average gradients'], ['same optimizer step everywhere']],
        lead: (i) => ['1', '2', '3', '4'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DDP, 'python', 'ddp.py'), output(OUT_DDP, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Scaling efficiency',
    title: 'Scaling: more ranks process more samples per second, but the all-reduce costs more as you add them',
    kind: 'Step',
    body: [
      'Ideal data parallelism would give N times the throughput on N ranks. In practice every step pays for the gradient all-reduce: here 5.3 MB of gradients for a 1.3M-parameter model.',
      'Measured with a fixed 256 samples per rank: 1 rank gave <strong>14,565</strong> samples/s, 2 ranks 21,326 (73% efficiency) and 4 ranks <strong>32,715</strong> (<strong>56%</strong>). At 4 ranks, 15.5 ms of each 31.3 ms step went to all-reduce. Here the ranks also shared 4 CPU cores, so compute slowed too.',
      'On GPUs, DDP splits gradients into <strong>buckets</strong> and starts all-reducing each bucket while backward is still computing the rest, hiding most of the cost. Fast links (NVLink inside a node, InfiniBand between nodes) and bigger per-rank batches keep efficiency high.',
    ],
    example: { title: 'Improve scaling', steps: [
      'Bigger batch per rank',
      'Overlap all-reduce with backward',
      'Faster links between nodes',
      'Fewer syncs (accumulation, part 5)',
    ] },
    note: { title: 'In practice', text: 'Measure samples per second per GPU before a long run and compare with a single GPU. A sudden drop when you add nodes usually means the network between nodes is the bottleneck.' },
    plain: [
      { term: 'scaling efficiency', means: 'Actual speed-up / ideal speed-up.', everyday: 'Four movers not moving four times faster.', ai: '56% at 4 ranks.' },
      { term: 'gradient bucket', means: 'A group of gradients reduced together.', everyday: 'Sending mail in bags, not letter by letter.', ai: 'Overlaps backward.' },
      { term: 'communication overhead', means: 'Time spent talking, not computing.', everyday: 'Meetings instead of work.', ai: '15.5 ms of 31.3.' },
    ],
    lines: part(4),
    facts: [
      { label: '1 rank', value: '14,565 samples/s' },
      { label: '4 ranks', value: '32,715 samples/s' },
      { label: 'Efficiency at 4', value: '56%', hot: true },
      { label: 'All-reduce share at 4', value: '15.5 of 31.3 ms' },
    ],
    view: () => row(
      table({ title: '256 samples per rank per step', cols: ['ms per step', 'samples/s', 'efficiency'],
        rows: [['17.6', '14,565', '100%'], ['24.0', '21,326', '73%'], ['31.3', '32,715', '56%']],
        lead: (i) => ['1 rank', '2 ranks', '4 ranks'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_SCALE, 'python', 'scaling.py'), output(OUT_SCALE, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Gradient accumulation',
    title: 'Gradient accumulation: a big effective batch from small micro-batches, averaging gradients only once',
    kind: 'Step',
    body: [
      'When a big batch does not fit in memory, run several <strong>micro-batches</strong>, add up their gradients, and take one optimizer step. 4 ranks × 4 micro-batches of 64 gave an <strong>effective batch of 1,024</strong> per step.',
      'The result matched direct batches of 256 per rank to within <strong>3.7e-9</strong>. Divide each micro-batch loss by the number of micro-batches, so the summed gradient is an average.',
      'By default DDP all-reduces after every backward. Wrapping all but the last micro-batch in <strong>no_sync()</strong> keeps adding locally and averages once: 2 bucket all-reduces per step instead of 8, and <strong>46.0 ms</strong> per step instead of 95.1.',
    ],
    example: { title: 'Accumulate correctly', steps: [
      'loss / accumulation_steps',
      'no_sync() on all but the last',
      'One optimizer step, then zero_grad',
      'Scale the learning rate for the batch',
    ] },
    note: { title: 'In practice', text: 'Hugging Face Accelerate and Lightning handle no_sync for you with gradient_accumulation_steps. Effective batch = GPUs × micro-batch × accumulation steps; keep it fixed when you change the number of GPUs, so results stay comparable.' },
    plain: [
      { term: 'micro-batch', means: 'A small batch inside a step.', everyday: 'Carrying shopping in several trips.', ai: '64 samples.' },
      { term: 'effective batch', means: 'Samples per optimizer step.', everyday: 'All the shopping, counted once.', ai: '1,024.' },
      { term: 'no_sync', means: 'Skip DDP’s all-reduce this backward.', everyday: 'Not phoning in after every trip.', ai: '8 -> 2 all-reduces.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Effective batch', value: '1,024' },
      { label: 'All-reduces with no_sync', value: '2 per step' },
      { label: 'Step time with no_sync', value: '46.0 ms', hot: true },
      { label: 'Step time without', value: '95.1 ms' },
    ],
    view: () => row(
      table({ title: '4 ranks x 4 micro-batches of 64', cols: ['all-reduces per step', 'ms per step'],
        rows: [['2', '46.0'], ['8', '95.1']],
        lead: (i) => ['with no_sync', 'without no_sync'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_ACCUM, 'python', 'accumulation.py'), output(OUT_ACCUM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'ZeRO and FSDP',
    title: 'Sharding with ZeRO and FSDP: split parameters, gradients and optimizer state across ranks',
    kind: 'Step',
    body: [
      'DDP keeps a full copy of everything on every rank, which wastes memory. <strong>ZeRO</strong> removes the copies in stages: ZeRO-1 shards the optimizer state, ZeRO-2 also the gradients, and ZeRO-3, which PyTorch calls <strong>FSDP</strong>, also the weights, gathering each layer just before it is needed and freeing it after.',
      'With real FSDP2 on 4 ranks, each rank held <strong>329,217</strong> of 1,313,793 parameters and a quarter of the Adam state, and the loss after 10 steps was exactly the same as DDP’s (0.827901). Same maths, a quarter of the memory per rank.',
      'For a 7B model on 8 GPUs, training state per GPU falls from <strong>112 GB</strong> with DDP to 38.5 GB with ZeRO-1, 26.2 GB with ZeRO-2 and <strong>14 GB</strong> with FSDP. The price is more communication: all_gather for weights and reduce_scatter for gradients every step.',
    ],
    example: { title: 'Which stage', steps: [
      'Fits with DDP: use DDP',
      'Optimizer too big: ZeRO-1',
      'Still too big: ZeRO-2',
      'Weights too big: FSDP / ZeRO-3',
    ] },
    note: { title: 'In practice', text: 'Wrap FSDP per transformer block, so one block is gathered at a time. DeepSpeed offers the same stages plus offloading to CPU memory, which trades speed for even less GPU memory.' },
    plain: [
      { term: 'ZeRO', means: 'Sharding training state in stages.', everyday: 'Splitting a library between flatmates.', ai: 'Stages 1, 2, 3.' },
      { term: 'FSDP', means: 'PyTorch’s fully sharded data parallel.', everyday: 'Borrowing a book only when you read it.', ai: '329,217 per rank.' },
      { term: 'sharding', means: 'Splitting data across ranks.', everyday: 'Cutting a cake into slices.', ai: 'A quarter each.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Parameters per rank, DDP', value: '1,313,793' },
      { label: 'Parameters per rank, FSDP', value: '329,217', hot: true },
      { label: 'Same loss', value: '0.827901' },
      { label: '7B on 8 GPUs, FSDP', value: '14 GB per GPU' },
    ],
    view: () => row(
      table({ title: '7B model on 8 GPUs, training state per GPU', cols: ['GB'],
        rows: [['112.0'], ['38.5'], ['26.2'], ['14.0']],
        lead: (i) => ['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3 / FSDP'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_FSDP, 'python', 'fsdp.py'), output(OUT_FSDP, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tensor parallelism',
    title: 'Tensor parallelism: split one layer’s weight matrices across ranks',
    kind: 'Step',
    body: [
      'When one layer is too big, or you want more speed per token, split the layer itself. In the <strong>Megatron</strong> style, an MLP’s first matrix is split by <strong>columns</strong> and the second by <strong>rows</strong>, so each rank computes a quarter of the work with no communication in between.',
      'For an MLP 512 → 2048 → 512 on 4 ranks, each rank held <strong>25%</strong> of the weights. One all_reduce added the four partial outputs, and the result matched the full layer to <strong>1.3e-6</strong>.',
      'The catch: an all-reduce after every MLP and every attention block, for every token, twice per layer. That traffic needs NVLink, so tensor parallelism normally stays inside one 8-GPU node (16 GPU Infrastructure showed the cost over PCIe).',
    ],
    example: { title: 'TP for a transformer block', steps: [
      'Attention: split heads across ranks',
      'MLP: columns, then rows',
      'One all-reduce per sub-block',
      'Keep TP within a node',
    ] },
    note: { title: 'In practice', text: 'PyTorch has tensor-parallel APIs (parallelize_module with ColwiseParallel and RowwiseParallel), and Megatron-LM and vLLM use the same split. Sequence parallelism splits the remaining layer norms and dropout along the sequence.' },
    plain: [
      { term: 'tensor parallelism', means: 'One layer split across GPUs.', everyday: 'Four people each solving part of one sum.', ai: '25% each.' },
      { term: 'column split', means: 'Each rank gets some output columns.', everyday: 'Each person fills some columns of a table.', ai: 'First matrix.' },
      { term: 'row split', means: 'Each rank gets some input rows.', everyday: 'Each person adds part of a total.', ai: 'Second matrix.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Weights per rank', value: '25%' },
      { label: 'Difference from full layer', value: '1.3e-6', hot: true },
      { label: 'All-reduces per block', value: '1' },
      { label: 'Best inside', value: 'one NVLink node' },
    ],
    view: () => row(
      table({ title: 'MLP split over 4 ranks', cols: ['each rank holds'],
        rows: [['512 x 512 columns'], ['512 rows x 512'], ['one all_reduce of the output']],
        lead: (i) => ['first matrix (512 x 2048)', 'second matrix (2048 x 512)', 'then'][i] }),
      col(codeBox(PY_TP, 'python', 'tensor_parallel.py'), output(OUT_TP, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Pipeline parallelism',
    title: 'Pipeline parallelism: stages of layers, and enough micro-batches to shrink the idle bubble',
    kind: 'Step',
    body: [
      '<strong>Pipeline parallelism</strong> splits the layers into stages on different GPUs: stage 0 has the first layers, stage 3 the last. A batch flows through like a factory line, and only activations travel between stages, a much smaller load than tensor parallelism.',
      'With one batch, each stage waits for the one before: with 4 stages, GPUs were idle <strong>75%</strong> of the time. Splitting the batch into micro-batches overlaps the stages: 4 micro-batches gave 42.9% idle, 16 gave 15.8% and 64 gave <strong>4.5%</strong>, matching the formula (p-1)/(m+p-1).',
      'GPipe runs all forwards, then all backwards, so it stores activations for every micro-batch. The <strong>1F1B</strong> schedule alternates one forward and one backward, so a stage holds at most p micro-batches of activations.',
    ],
    example: { title: 'Pipeline knobs', steps: [
      'Stages: balance layers evenly',
      'Micro-batches: many more than stages',
      'Schedule: 1F1B or interleaved',
      'Use across nodes, after TP',
    ] },
    note: { title: 'In practice', text: 'Uneven stages make the slowest one set the pace, so balance layers (and the embedding and output layers) by time, not by count. PyTorch’s torch.distributed.pipelining and DeepSpeed provide schedules.' },
    plain: [
      { term: 'pipeline stage', means: 'A group of layers on one GPU.', everyday: 'One station on an assembly line.', ai: '4 stages.' },
      { term: 'bubble', means: 'Idle time while the pipe fills and drains.', everyday: 'Workers waiting at the start of a shift.', ai: '75% -> 4.5%.' },
      { term: '1F1B', means: 'One forward, one backward schedule.', everyday: 'Washing and drying dishes in turns.', ai: 'Less memory.' },
    ],
    lines: part(8),
    facts: [
      { label: '1 micro-batch', value: '75% idle' },
      { label: '4 micro-batches', value: '42.9% idle' },
      { label: '64 micro-batches', value: '4.5% idle', hot: true },
      { label: 'Formula', value: '(p-1)/(m+p-1)' },
    ],
    view: () => row(
      table({ title: '4 stages, idle share', cols: ['idle'],
        rows: [['75.0%'], ['42.9%'], ['15.8%'], ['4.5%']],
        lead: (i) => ['1 micro-batch', '4', '16', '64'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_PP, 'python', 'pipeline_parallel.py'), output(OUT_PP, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : i === 8 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Distributed checkpoints',
    title: 'Checkpoints for sharded training: every rank saves its shard, and a restart can use a different number of ranks',
    kind: 'Step',
    body: [
      'With sharded training no single rank holds the whole model, so <strong>torch.distributed.checkpoint</strong> (DCP) has every rank write its own shard in parallel, plus a metadata file that records how the pieces fit. After step 10 the checkpoint held 4 shard files and .metadata.',
      'Resuming on 4 ranks gave exactly the same losses as a run that never stopped (1.07945, 0.88168, 1.03203 at steps 11-13). Resuming on <strong>2 ranks</strong> worked too: DCP <strong>resharded</strong> the 4-way checkpoint, and losses matched to 1.2e-7.',
      'Resharding matters in practice: after a failure you may get fewer nodes, or want to continue on a different cluster. Save the model, optimizer, learning-rate schedule, data position and random states, as 16 GPU Infrastructure explained for failure rates.',
    ],
    example: { title: 'Checkpoint contents', steps: [
      'Model and optimizer shards',
      'Scheduler and step number',
      'Data loader position',
      'Random states, config, code version',
    ] },
    note: { title: 'In practice', text: 'Save asynchronously (dcp.async_save) so training continues while the files are written, and to local disk first, then copy to object storage. Test a resume early in every long job.' },
    plain: [
      { term: 'distributed checkpoint', means: 'Each rank saves its own shard.', everyday: 'Each team member saving their chapter.', ai: '4 files + metadata.' },
      { term: 'resharding', means: 'Loading into a different layout.', everyday: 'Re-dealing the cards to fewer players.', ai: '4 ranks -> 2.' },
      { term: 'resume', means: 'Continue exactly where you stopped.', everyday: 'Opening the book at the bookmark.', ai: 'Same losses.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Files written', value: '4 shards + .metadata' },
      { label: 'Resume on 4 ranks', value: 'identical losses' },
      { label: 'Resume on 2 ranks', value: 'within 1.2e-7', hot: true },
      { label: 'Saved at', value: 'step 10' },
    ],
    view: () => row(
      table({ title: 'loss at steps 11-13', cols: ['step 11', 'step 12', 'step 13'],
        rows: [['1.07945', '0.88168', '1.03203'], ['1.07945', '0.88168', '1.03203'], ['1.07945', '0.88168', '1.03203']],
        lead: (i) => ['never stopped', 'resumed on 4', 'resumed on 2'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_CKPT, 'python', 'distributed_checkpoint.py'), output(OUT_CKPT, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Combining methods',
    title: 'Putting it together: choose data, tensor and pipeline sizes for a 70B model on 64 GPUs',
    kind: 'Step',
    body: [
      'The largest jobs combine methods, often called <strong>3D parallelism</strong>. The product of the tensor, pipeline and data-parallel sizes equals the number of GPUs: here 64, as 8 nodes of 8.',
      'For a 70B model, plain DDP needs <strong>1,120 GB</strong> of training state per GPU, impossible. FSDP across all 64 GPUs brings it to <strong>17.5 GB</strong>. Tensor parallel 8 inside each node with FSDP 8 across nodes also gives 17.5 GB, and keeps the chattiest traffic on NVLink. TP 8 × PP 2 × plain DP 4 still needs 70 GB, too much without sharding.',
      'The rule of thumb: tensor parallel within a node, pipeline across a few nodes only if the model still does not fit, and FSDP or data parallel for the rest. Launch the same script on every node with torchrun and measure scaling before committing to a long run.',
    ],
    example: { title: 'Plan a big job', steps: [
      'Memory: state per GPU with sharding',
      'TP = GPUs per node, if needed',
      'PP only if still too big',
      'DP/FSDP for the rest, then measure',
    ] },
    note: { title: 'Interview tip', text: 'Cover why one GPU is not enough (6ND and 16 bytes per parameter), the four collectives, how DDP keeps ranks in sync, scaling efficiency and overlap, gradient accumulation with no_sync, ZeRO stages and FSDP, Megatron tensor parallelism, pipeline bubbles and 1F1B, distributed checkpoints and resharding, and how you would combine them.' },
    plain: [
      { term: '3D parallelism', means: 'Data, tensor and pipeline together.', everyday: 'Teams, sub-teams and shifts.', ai: 'TP 8 x FSDP 8.' },
      { term: 'torchrun', means: 'PyTorch’s launcher for each rank.', everyday: 'A foreman starting every worker.', ai: '8 nodes x 8.' },
      { term: 'data parallel size', means: 'Number of model copies.', everyday: 'Number of identical teams.', ai: 'GPUs / (TP x PP).' },
    ],
    lines: part(10),
    facts: [
      { label: 'DDP only', value: '1,120 GB per GPU', hot: true },
      { label: 'FSDP over 64', value: '17.5 GB per GPU' },
      { label: 'TP 8 x FSDP 8', value: '17.5 GB, TP on NVLink' },
      { label: 'TP 8 x PP 2 x DP 4', value: '70 GB, too much' },
    ],
    view: () => row(
      col(
        table({ title: '70B model, 64 GPUs', cols: ['GB per GPU', 'fits?'],
          rows: [['1,120.0', 'no'], ['17.5', 'yes'], ['17.5', 'yes, TP on NVLink'], ['70.0', 'no']],
          lead: (i) => ['DDP', 'FSDP 64', 'TP 8 x FSDP 8', 'TP 8 x PP 2 x DP 4'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
        callout('Copy the model when it fits (DDP), shard the state when it does not (FSDP), split layers inside a node (TP), split stages across nodes with many micro-batches (PP), accumulate with no_sync, checkpoint shards, and measure scaling before a long run.', 'hot'),
      ),
      col(codeBox(PY_PLAN, 'python', 'parallel_plan.py'), output(OUT_PLAN, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Distributed Training',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 5, 6 and 8 come up most: how DDP keeps ranks in sync, gradient accumulation, ZeRO and FSDP memory savings, and the pipeline bubble. Expect a follow-up asking how you would spread a model that does not fit on one GPU across 8 or 64 GPUs.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a multi-GPU job you ran or would run: torchrun with FSDP or DeepSpeed ZeRO, the effective batch and accumulation steps, scaling efficiency you measured, how you kept tensor parallelism inside a node, distributed checkpoints with a tested resume, and what failed and how you recovered.' },
    view: () => row(col(...DIST_QA.slice(0, 5)), col(...DIST_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is training time; 2 is ZeRO memory; 3 is the pipeline bubble; 4 is the effective batch; 5 is all-reduce time.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Train a small model of yours with DDP on 2 processes on your laptop (gloo backend) and check that the weights match on both ranks; then switch to FSDP2 and compare memory per rank; add gradient accumulation with no_sync, save a distributed checkpoint, and resume it on 1 process.' },
    lines: part(11),
    view: () => row(
      col(...DIST_PRACTICE_CARDS),
      col(
        codeBox(DIST_PY_PRACTICE, 'python', 'practice.py'),
        output(DIST_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
