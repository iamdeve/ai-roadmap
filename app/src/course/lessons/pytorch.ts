// 06 · PyTorch: the tool behind most deep learning code and interviews.
// Tensors (dtype, device, shared memory), broadcasting and shape operations
// (view, reshape, permute, contiguous), autograd and why gradients add up,
// nn.Module with train and eval modes, Dataset and DataLoader, the five-line
// training loop on the digits data, loss-function traps (softmax before
// cross-entropy, target dtypes), optimizers, schedules and gradient clipping,
// saving and loading checkpoints, a debugging checklist (overfit one batch,
// forgotten zero_grad, forgotten eval), and speed basics (device-agnostic
// code, inference_mode, bfloat16 autocast, batching).
//
// Drawn as flat 2D diagrams: shape tables, the training loop as a cycle and
// results tables. Every output below was printed by Python 3.13 with PyTorch
// 2.15.0 on a 4-core CPU (run, not typed; timings vary from machine to
// machine). The snippets ran one after another in one Python session, so
// later ones reuse torch, nn, F, r, MLP, count, the data loaders, train and
// evaluate.
//
// Added in December 2026 after a gap check: a toolkit step (cat and stack,
// topk, gather, where, numpy sharing, random_split, Embedding, LayerNorm,
// BatchNorm, Dropout) and practice 6 to 8, run the same way with PyTorch 2.15.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TENSORS = String.raw`import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
r = lambda t, n=3: [round(v, n) for v in t.flatten().tolist()]
a = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
print("shape", tuple(a.shape), "dtype", a.dtype, "device", a.device)
print("int tensor dtype:", torch.tensor([1, 2]).dtype)
z, o = torch.zeros(2, 3), torch.ones(2, 3)
print("a * 2 + o:", (a * 2 + o).tolist())
print("a @ a.T:", (a @ a.T).tolist())
n = np.array([1., 2., 3.])
shared, copied = torch.from_numpy(n), torch.tensor(n)
n[0] = 99
print("from_numpy sees the change:", shared[0].item(), " torch.tensor copy:", copied[0].item())
v = a.view(3, 2); v[0, 0] = 100
print("view shares memory, a[0,0] is now", a[0, 0].item())
print("float32 bytes per number:", a.element_size(), " float16:", a.half().element_size())`;
const OUT_TENSORS = String.raw`shape (2, 3) dtype torch.float32 device cpu
int tensor dtype: torch.int64
a * 2 + o: [[3.0, 5.0, 7.0], [9.0, 11.0, 13.0]]
a @ a.T: [[14.0, 32.0], [32.0, 77.0]]
from_numpy sees the change: 99.0  torch.tensor copy: 1.0
view shares memory, a[0,0] is now 100.0
float32 bytes per number: 4  float16: 2`;
const PY_SHAPES = String.raw`x = torch.arange(6.).reshape(2, 3)          # (2, 3)
b = torch.tensor([10., 20., 30.])           # (3,)  -> stretched to (2, 3)
print("x + b:", (x + b).tolist())
col = torch.tensor([[1.], [2.]])            # (2, 1) -> stretched to (2, 3)
print("x * col:", (x * col).tolist())
p, q = torch.ones(3), torch.ones(3, 1)      # the classic trap
print("(3,) - (3,1) gives shape", tuple((p - q).shape), "not (3,)")
img = torch.randn(8, 32, 32, 3)             # batch, height, width, channels
chw = img.permute(0, 3, 1, 2)               # what conv layers want
print("permute:", tuple(chw.shape), " contiguous:", chw.is_contiguous())
try:
    chw.view(8, -1)
except RuntimeError as e:
    print("view fails:", str(e)[:45] + "...")
print("reshape works:", tuple(chw.reshape(8, -1).shape))
print("unsqueeze(0):", tuple(torch.zeros(3, 4).unsqueeze(0).shape), " squeeze:", tuple(torch.zeros(1, 3, 1).squeeze().shape))
print("batched matmul:", tuple((torch.randn(8, 5, 4) @ torch.randn(8, 4, 2)).shape))`;
const OUT_SHAPES = String.raw`x + b: [[10.0, 21.0, 32.0], [13.0, 24.0, 35.0]]
x * col: [[0.0, 1.0, 2.0], [6.0, 8.0, 10.0]]
(3,) - (3,1) gives shape (3, 3) not (3,)
permute: (8, 3, 32, 32)  contiguous: False
view fails: view size is not compatible with input tensor...
reshape works: (8, 3072)
unsqueeze(0): (1, 3, 4)  squeeze: (3,)
batched matmul: (8, 5, 2)`;
const PY_AUTOGRAD = String.raw`w = torch.tensor(3.0, requires_grad=True)
x = torch.tensor(2.0)
y = (w * x + 1) ** 2                       # y = (wx + 1)^2
y.backward()
print("y =", y.item(), " dy/dw =", w.grad.item(), " by hand 2(wx+1)x =", 2 * (3 * 2 + 1) * 2)
y = (w * x + 1) ** 2; y.backward()         # forgot to zero the gradient
print("second backward without zeroing:", w.grad.item(), "(added, not replaced)")
w.grad = None
print("grad_fn chain:", y.grad_fn.name(), "<-", y.grad_fn.next_functions[0][0].name())
with torch.no_grad():
    y2 = w * x
print("under no_grad requires_grad:", y2.requires_grad, " detach:", (w * x).detach().requires_grad)
v = torch.tensor([1., 2., 3.], requires_grad=True)
(v ** 2).sum().backward()
print("gradient of sum(v^2):", v.grad.tolist())`;
const OUT_AUTOGRAD = String.raw`y = 49.0  dy/dw = 28.0  by hand 2(wx+1)x = 28
second backward without zeroing: 56.0 (added, not replaced)
grad_fn chain: PowBackward0 <- AddBackward0
under no_grad requires_grad: False  detach: False
gradient of sum(v^2): [2.0, 4.0, 6.0]`;
const PY_MODULE = String.raw`class MLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(),
                                 nn.Dropout(p), nn.Linear(n_hidden, n_out))
    def forward(self, x):
        return self.net(x)
torch.manual_seed(0)
m = MLP(64, 32, 10)
count = lambda mod: sum(p.numel() for p in mod.parameters())
print("parameters:", count(m), "=", 64 * 32 + 32, "+", 32 * 10 + 10)
print("state_dict keys:", list(m.state_dict().keys()))
xb = torch.randn(4, 64)
print("out shape:", tuple(m(xb).shape))
m.train(); a1, a2 = m(xb), m(xb)
print("train mode, two calls equal:", torch.equal(a1, a2), "(dropout is random)")
m.eval(); e1, e2 = m(xb), m(xb)
print("eval mode, two calls equal:", torch.equal(e1, e2))`;
const OUT_MODULE = String.raw`parameters: 2410 = 2080 + 330
state_dict keys: ['net.0.weight', 'net.0.bias', 'net.3.weight', 'net.3.bias']
out shape: (4, 10)
train mode, two calls equal: False (dropout is random)
eval mode, two calls equal: True`;
const PY_DATA = String.raw`from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype("float32")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
class Digits(Dataset):
    def __init__(self, X, y):
        self.X, self.y = torch.from_numpy(X), torch.from_numpy(y).long()
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return self.X[i], self.y[i]
train_ds, test_ds = Digits(Xtr, ytr), Digits(Xte, yte)
g = torch.Generator().manual_seed(0)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, generator=g)
test_dl = DataLoader(test_ds, batch_size=256)
xb, yb = next(iter(train_dl))
print("train", len(train_ds), "test", len(test_ds), " batches per epoch:", len(train_dl))
print("one batch:", tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype)
print("last batch size:", len(train_ds) % 64)`;
const OUT_DATA = String.raw`train 1347 test 450  batches per epoch: 22
one batch: (64, 64) torch.float32 (64,) torch.int64
last batch size: 3`;
const PY_LOOP = String.raw`def evaluate(model, dl):
    model.eval(); right = 0
    with torch.no_grad():
        for xb, yb in dl:
            right += (model(xb).argmax(1) == yb).sum().item()
    return right / len(dl.dataset)
def train(model, opt, epochs=15, loss_fn=nn.CrossEntropyLoss(), log=True):
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        for xb, yb in train_dl:
            logits = model(xb)              # 1. forward
            loss = loss_fn(logits, yb)      # 2. loss
            opt.zero_grad()                 # 3. clear old gradients
            loss.backward()                 # 4. backward
            opt.step()                      # 5. update
            total += loss.item() * len(xb)
        if log and epoch in (1, 5, 15):
            print(f"epoch {epoch:2}  train loss {total / len(train_ds):.3f}  test acc {evaluate(model, test_dl):.3f}")
    return evaluate(model, test_dl)
torch.manual_seed(0)
model = MLP(64, 32, 10)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
acc = train(model, opt)`;
const OUT_LOOP = String.raw`epoch  1  train loss 1.888  test acc 0.833
epoch  5  train loss 0.307  test acc 0.938
epoch 15  train loss 0.158  test acc 0.969`;
const PY_LOSS = String.raw`logits = torch.tensor([[2.0, 0.5, -1.0]])
target = torch.tensor([0])
print("CE on logits:", round(F.cross_entropy(logits, target).item(), 3),
      " by hand -log softmax:", round(-torch.log_softmax(logits, 1)[0, 0].item(), 3))
print("CE after an extra softmax:", round(F.cross_entropy(logits.softmax(1), target).item(), 3), "(wrong, squashed)")
try:
    F.cross_entropy(logits, torch.tensor([0.]))
except RuntimeError as e:
    print("float target:", str(e)[:50] + "...")
class SoftmaxMLP(MLP):                       # the bug: softmax inside the model
    def forward(self, x):
        return self.net(x).softmax(1)
torch.manual_seed(0)
bug = SoftmaxMLP(64, 32, 10)
print("softmax-then-CE, test acc after 15 epochs:",
      round(train(bug, torch.optim.Adam(bug.parameters(), lr=1e-2), log=False), 3), "vs", round(acc, 3))
one = torch.tensor([1.5]); lbl = torch.tensor([1.])
print("binary: BCEWithLogits", round(F.binary_cross_entropy_with_logits(one, lbl).item(), 3),
      "= BCE(sigmoid)", round(F.binary_cross_entropy(one.sigmoid(), lbl).item(), 3))`;
const OUT_LOSS = String.raw`CE on logits: 0.241  by hand -log softmax: 0.241
CE after an extra softmax: 0.702 (wrong, squashed)
float target: expected target dtype to be Long or Byte, but got ...
softmax-then-CE, test acc after 15 epochs: 0.949 vs 0.969
binary: BCEWithLogits 0.201 = BCE(sigmoid) 0.201`;
const PY_OPTIM = String.raw`results = {}
for name, make in [("SGD lr 0.1", lambda p: torch.optim.SGD(p, lr=0.1)),
                   ("SGD + momentum 0.9", lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9)),
                   ("Adam lr 1e-3", lambda p: torch.optim.Adam(p, lr=1e-3)),
                   ("AdamW lr 1e-2", lambda p: torch.optim.AdamW(p, lr=1e-2, weight_decay=0.01))]:
    torch.manual_seed(0); m8 = MLP(64, 32, 10)
    results[name] = train(m8, make(m8.parameters()), epochs=5, log=False)
    print(f"{name:20} test acc after 5 epochs {results[name]:.3f}")
torch.manual_seed(0); m8 = MLP(64, 32, 10)
opt8 = torch.optim.AdamW(m8.parameters(), lr=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt8, T_max=10)
lrs = []
for epoch in range(10):
    lrs.append(round(opt8.param_groups[0]["lr"], 4)); opt8.step(); sched.step()
print("cosine schedule, lr per epoch:", lrs)
loss = F.cross_entropy(m8(torch.from_numpy(Xtr[:64]) * 50), torch.from_numpy(ytr[:64]).long())
opt8.zero_grad(); loss.backward()
before = nn.utils.clip_grad_norm_(m8.parameters(), max_norm=1.0)
after = torch.norm(torch.stack([p.grad.norm() for p in m8.parameters()]))
print(f"gradient norm {before.item():.1f} clipped to {after.item():.2f}")`;
const OUT_OPTIM = String.raw`SGD lr 0.1           test acc after 5 epochs 0.791
SGD + momentum 0.9   test acc after 5 epochs 0.916
Adam lr 1e-3         test acc after 5 epochs 0.838
AdamW lr 1e-2        test acc after 5 epochs 0.933
cosine schedule, lr per epoch: [0.01, 0.0098, 0.009, 0.0079, 0.0065, 0.005, 0.0035, 0.0021, 0.001, 0.0002]
gradient norm 46.0 clipped to 1.00`;
const PY_SAVE = String.raw`import os, tempfile
path = os.path.join(tempfile.mkdtemp(), "digits.pt")
torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": 15}, path)
print("checkpoint size:", round(os.path.getsize(path) / 1024, 1), "KB")
ck = torch.load(path, weights_only=True)          # safe: tensors only, no code
fresh = MLP(64, 32, 10)
print("fresh model test acc:", round(evaluate(fresh, test_dl), 3))
fresh.load_state_dict(ck["model"])
print("after load_state_dict:", round(evaluate(fresh, test_dl), 3), " epoch", ck["epoch"])
xb, _ = next(iter(test_dl)); fresh.eval(); model.eval()
print("same predictions:", torch.equal(fresh(xb), model(xb)))
print("Adam keeps 2 extra numbers per weight:",
      sum(v.numel() for s in ck["optimizer"]["state"].values() for k, v in s.items() if k != "step"), "for", count(model), "weights")`;
const OUT_SAVE = String.raw`checkpoint size: 33.2 KB
fresh model test acc: 0.047
after load_state_dict: 0.969  epoch 15
same predictions: True
Adam keeps 2 extra numbers per weight: 4820 for 2410 weights`;
const PY_DEBUG = String.raw`torch.manual_seed(0); m10 = MLP(64, 32, 10, p=0.0)
o10 = torch.optim.Adam(m10.parameters(), lr=1e-2)
xb, yb = next(iter(train_dl))
for i in range(201):                       # 1. overfit one batch
    loss = F.cross_entropy(m10(xb), yb)
    o10.zero_grad(); loss.backward(); o10.step()
    if i in (0, 100, 200):
        print(f"one batch, step {i:3}: loss {loss.item():.4f}")
class NoZero(torch.optim.Adam):            # 2. the forgotten zero_grad
    def zero_grad(self, set_to_none=True):
        pass
torch.manual_seed(0); m10 = MLP(64, 32, 10)
print("without zero_grad, test acc:", round(train(m10, NoZero(m10.parameters(), lr=1e-2), log=False), 3), "vs", round(acc, 3))
torch.manual_seed(0); m10 = MLP(64, 32, 10, p=0.5)
train(m10, torch.optim.Adam(m10.parameters(), lr=1e-2), log=False)
xt, yt = torch.from_numpy(Xte), torch.from_numpy(yte)
m10.train(); acc_train_mode = (m10(xt).argmax(1) == yt).float().mean().item()
m10.eval();  acc_eval_mode = (m10(xt).argmax(1) == yt).float().mean().item()
print(f"dropout 0.5, predicting in train mode {acc_train_mode:.3f} vs eval mode {acc_eval_mode:.3f}")
torch.manual_seed(42); a1 = torch.randn(3)
torch.manual_seed(42); a2 = torch.randn(3)
print("same seed, same numbers:", torch.equal(a1, a2))`;
const OUT_DEBUG = String.raw`one batch, step   0: loss 2.3293
one batch, step 100: loss 0.0047
one batch, step 200: loss 0.0017
without zero_grad, test acc: 0.1 vs 0.969
dropout 0.5, predicting in train mode 0.851 vs eval mode 0.942
same seed, same numbers: True`;
const PY_SPEED = String.raw`device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, " threads:", torch.get_num_threads())
big = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).to(device)
xbig = torch.randn(512, 1024, device=device)
def timed(fn, reps=10):
    fn(); t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps * 1000
t_grad = timed(lambda: big(xbig))
with torch.inference_mode():
    t_inf = timed(lambda: big(xbig))
print(f"forward with autograd {t_grad:.1f} ms, under inference_mode {t_inf:.1f} ms")
with torch.autocast(device_type=device, dtype=torch.bfloat16):
    out16 = big(xbig)
print("autocast output dtype:", out16.dtype, " max difference vs float32:",
      round((out16.float() - big(xbig)).abs().max().item(), 3))
for bs in (1, 64, 512):
    xs = torch.randn(bs, 1024)
    with torch.inference_mode():
        ms = timed(lambda: big(xs), reps=20)
    print(f"batch {bs:3}: {ms:6.2f} ms per call, {bs / ms * 1000:9,.0f} rows per second")`;
const OUT_SPEED = String.raw`device: cpu  threads: 4
forward with autograd 32.4 ms, under inference_mode 24.9 ms
autocast output dtype: torch.bfloat16  max difference vs float32: 0.004
batch   1:   0.55 ms per call,     1,806 rows per second
batch  64:   4.30 ms per call,    14,899 rows per second
batch 512:  23.37 ms per call,    21,913 rows per second`;
const PT_PY_PRACTICE = String.raw`import math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
# P1. predict the shapes
print("P1", tuple((torch.zeros(4, 1, 3) + torch.zeros(5, 3)).shape),
      tuple((torch.zeros(2, 3) @ torch.zeros(3, 4)).shape),
      tuple(torch.zeros(6, 2, 5).permute(2, 0, 1).shape))
# P2. autograd, then three backward calls without zeroing
x = torch.tensor(2.0, requires_grad=True)
(x ** 3 + 2 * x).backward(); first = x.grad.item()
for _ in range(2):
    (x ** 3 + 2 * x).backward()
print("P2", first, x.grad.item())
# P3. parameters and Adam's extra state
net = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
n = sum(p.numel() for p in net.parameters())
print("P3", n, 2 * n)
# P4. batches for 1,000 samples, batch size 64
ds = TensorDataset(torch.zeros(1000, 3))
print("P4", len(DataLoader(ds, batch_size=64)), len(DataLoader(ds, batch_size=64, drop_last=True)), 1000 - 15 * 64)
# P5. cross-entropy by hand
logits, target = torch.tensor([[1.0, 2.0, 0.0]]), torch.tensor([1])
hand = -math.log(math.exp(2) / (math.exp(1) + math.exp(2) + math.exp(0)))
print("P5", round(hand, 3), round(F.cross_entropy(logits, target).item(), 3))
# P6. stack 32 images of (3, 28, 28) into a batch, and join two batches of 32
imgs = [torch.zeros(3, 28, 28) for _ in range(32)]
batch = torch.stack(imgs)
print("P6", tuple(batch.shape), tuple(torch.cat([batch, batch]).shape))
# P7. parameters of nn.Embedding(50000, 768), and its size in float32 MB
e = nn.Embedding(50000, 768)
print("P7", e.weight.numel(), round(e.weight.numel() * 4 / 1e6, 1))
# P8. the top-3 classes for logits [0.2, 3.1, 1.7, 2.9, 0.5]
print("P8", torch.tensor([0.2, 3.1, 1.7, 2.9, 0.5]).topk(3).indices.tolist())`;
const PT_OUT_PRACTICE = String.raw`P1 (4, 5, 3) (2, 4) (5, 6, 2)
P2 14.0 42.0
P3 109386 218772
P4 16 15 40
P5 0.408 0.408
P6 (32, 3, 28, 28) (64, 3, 28, 28)
P7 38400000 153.6
P8 [1, 3, 2]`;

// ---------------------------------------------------------------- code panel
// toolkit additions, December 2026 (see the header)
const PY_TOOLKIT = String.raw`import torch, torch.nn as nn
from torch.utils.data import TensorDataset, random_split
torch.manual_seed(0)
a, b = torch.ones(2, 3), torch.zeros(2, 3)
print(tuple(torch.cat([a, b]).shape), tuple(torch.cat([a, b], dim=1).shape), tuple(torch.stack([a, b]).shape))
logits = torch.tensor([[0.1, 2.5, 0.3, 1.9], [1.2, 0.2, 3.1, 0.4]])
vals, idx = logits.topk(2, dim=1)                   # best 2 classes per row
print(idx.tolist(), [[round(v, 2) for v in r] for r in vals.tolist()])
labels = torch.tensor([1, 3])
print([round(v, 2) for v in logits.gather(1, labels[:, None]).squeeze(1).tolist()])   # the score of each true label
print([round(v, 2) for v in torch.where(logits > 1.0, logits, torch.zeros_like(logits))[0].tolist()])
n = torch.zeros(3); arr = n.numpy(); arr[0] = 7     # .numpy() shares memory on the CPU
print(n.tolist(), torch.from_numpy(arr).data_ptr() == n.data_ptr())
ds = TensorDataset(torch.arange(100).float()[:, None])
train, val = random_split(ds, [80, 20], generator=torch.Generator().manual_seed(42))
print(len(train), len(val), sorted(val.indices)[:5])
emb = nn.Embedding(num_embeddings=1000, embedding_dim=8)     # token id -> learned vector
print(tuple(emb(torch.tensor([[5, 42, 7]])).shape), sum(p.numel() for p in emb.parameters()))
x = torch.randn(4, 8) * 5 + 3
ln = nn.LayerNorm(8)
print(round(x[0].mean().item(), 2), round(ln(x)[0].mean().item(), 2), round(ln(x)[0].std(unbiased=False).item(), 2))
bn = nn.BatchNorm1d(8)
print(round(bn(x)[:, 0].mean().item(), 2), [round(v, 2) for v in bn.running_mean[:2].tolist()])   # running stats move 10 percent per batch
drop = nn.Dropout(p=0.5); ones = torch.ones(10)
drop.train(); print(drop(ones).tolist())
drop.eval(); print(drop(ones).tolist())`;
const OUT_TOOLKIT = String.raw`(4, 3) (2, 6) (2, 2, 3)
[[1, 3], [2, 0]] [[2.5, 1.9], [3.1, 1.2]]
[2.5, 0.4]
[0.0, 2.5, 0.0, 1.9]
[7.0, 0.0, 0.0] True
80 20 [0, 2, 8, 14, 23]
(1, 3, 8) 8000
3.71 0.0 1.0
0.0 [-0.21, 0.22]
[2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0, 0.0]
[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`;

const PARTS = [
  ['tensors: dtype, device, shared memory', PY_TENSORS],
  ['broadcasting and shape operations', PY_SHAPES],
  ['autograd and gradient accumulation', PY_AUTOGRAD],
  ['nn.Module, train and eval modes', PY_MODULE],
  ['Dataset and DataLoader', PY_DATA],
  ['the training loop', PY_LOOP],
  ['loss functions and their traps', PY_LOSS],
  ['optimizers, schedules, clipping', PY_OPTIM],
  ['saving and loading checkpoints', PY_SAVE],
  ['debugging: one batch and silent bugs', PY_DEBUG],
  ['speed: device, inference_mode, bfloat16, batching', PY_SPEED],
  ['toolkit: cat, stack, topk, gather, split, layers', PY_TOOLKIT],
  ['practice: solutions', PT_PY_PRACTICE],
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

const PT_QA = [
  card('1. Write a PyTorch training loop from memory.', 'For each batch: logits = model(xb); loss = loss_fn(logits, yb); opt.zero_grad(); loss.backward(); opt.step(). Call model.train() each epoch, and evaluate under model.eval() and torch.no_grad(). Step 6 reached 0.969 on digits with it.'),
  card('2. Why call zero_grad, and what happens if you forget?', 'backward adds to .grad instead of replacing it (step 3: 28 became 56). Without zero_grad, every update uses the sum of all past gradients and training breaks: 0.1 accuracy against 0.969 in step 10. Adding on purpose is gradient accumulation.'),
  card('3. What do model.train() and model.eval() change?', 'Dropout (on only in train mode) and batch-norm (batch statistics in train mode, stored averages in eval mode). They do not turn off gradients; that is torch.no_grad(). Forgetting eval cost 0.942 → 0.851 in step 10.'),
  card('4. no_grad, inference_mode, detach: what is the difference?', 'no_grad stops recording inside a block; inference_mode does the same and is faster but its tensors can never join a graph later; detach returns one tensor cut off from the graph. Use no_grad for validation, inference_mode for serving.'),
  card('5. view vs reshape; why is a tensor not contiguous?', 'view returns a new shape over the same memory and needs contiguous memory; reshape does that when it can and copies otherwise. permute and transpose only change how memory is read, so the result is not contiguous and view fails (step 2).'),
  card('6. Should the model apply softmax before CrossEntropyLoss?', 'No. CrossEntropyLoss takes logits and int64 class ids and applies log-softmax itself. An extra softmax squashes the loss (0.241 → 0.702) and slows learning (0.949 against 0.969, step 7). Apply softmax only when you need probabilities at prediction time.'),
  card('7. Adam vs SGD vs AdamW?', 'SGD with momentum is simple and generalises well when tuned; Adam adapts the step per weight and needs less tuning; AdamW fixes how weight decay works with Adam and is the default for Transformers. Adam-type optimizers keep 2 extra numbers per weight (step 9).'),
  card('8. How do you save and load a model correctly?', 'Save state_dicts (model, optimizer, epoch) with torch.save; rebuild the same class, then load_state_dict. Load with weights_only=True or safetensors, because pickles can run code. Step 9: a fresh model went from 0.047 to 0.969 with identical predictions.'),
  card('9. Your loss does not go down. What do you check?', 'Overfit one batch (step 10: loss 0.0017); check loss inputs (logits, int64 targets) and shapes; check zero_grad and the step order; try learning rates 10× up and down; look at the data and labels; for nan, lower the lr and clip gradients.'),
  card('10. How do you make inference fast?', 'Batch requests (12× more rows per second at batch 512, step 11), use inference_mode, half precision (bfloat16 autocast), a GPU, and torch.compile. Measure throughput and latency separately, because bigger batches can make each answer slower.'),
  card('11. torch.cat or torch.stack?', 'cat joins tensors along an axis they already have, (2, 3) and (2, 3) → (4, 3); stack adds a new axis, → (2, 2, 3). Turning 32 examples of (3, 28, 28) into a batch is stack → (32, 3, 28, 28) (step 12, practice 6).'),
  card('12. LayerNorm or BatchNorm, and how does Dropout differ at test time?', 'LayerNorm normalises each example over its features and works the same in training and inference, which suits transformers and batch size 1. BatchNorm normalises over the batch and keeps running statistics for eval. Dropout zeroes and rescales only in train mode (step 12).'),
];

const PT_PRACTICE_CARDS = [
  card('1. Predict the shapes', '(4, 1, 3) + (5, 3); (2, 3) @ (3, 4); a (6, 2, 5) tensor after .permute(2, 0, 1). Write all three shapes before running.'),
  card('2. Autograd, then the trap', 'y = x³ + 2x at x = 2. What is dy/dx? Then call backward three times without zeroing. What is x.grad?'),
  card('3. Count parameters', 'Linear(784, 128), ReLU, Linear(128, 64), ReLU, Linear(64, 10). How many parameters, and how many extra numbers does Adam keep?'),
  card('4. Count batches', '1,000 examples, batch size 64. How many batches, how many with drop_last=True, and how big is the last batch without it?'),
  card('5. Cross-entropy by hand', 'Logits (1, 2, 0), true class 1. Compute the loss by hand, then check it with F.cross_entropy.'),
  card('6. Make a batch', 'Stack 32 images of shape (3, 28, 28) into one batch, then join two such batches. Give both shapes.'),
  card('7. Embedding size', 'How many parameters does nn.Embedding(50000, 768) have, and how many MB in float32?'),
  card('8. Top 3', 'Which class indexes does topk(3) return for the logits [0.2, 3.1, 1.7, 2.9, 0.5]?'),
  card('9. Say it out loud', 'Explain to a friend what each of the five lines of a training loop does, and what goes wrong if you drop zero_grad.', 'keep'),
];

// ---------------------------------------------------------------- views
/** The training loop (part 6) as a cycle of five calls. */
const loopGraph = () => graph({
  w: 560, h: 230, r: 18, title: 'one training step, repeated for every batch', caption: 'Forget step 3 and gradients from every earlier batch pile up (step 10 shows what that does).',
  nodes: [
    { id: 'b', x: 70, y: 115, box: 96, label: 'batch', tone: 'a', sub: 'xb, yb' },
    { id: 'f', x: 200, y: 40, box: 110, label: '1. forward', tone: 'b', sub: 'model(xb)', subUp: true },
    { id: 'l', x: 370, y: 40, box: 96, label: '2. loss', tone: 'b', sub: 'loss_fn', subUp: true },
    { id: 'z', x: 480, y: 115, box: 120, label: '3. zero_grad', tone: 'hot' },
    { id: 'k', x: 370, y: 190, box: 110, label: '4. backward', tone: 'b', sub: 'loss.backward()' },
    { id: 's', x: 200, y: 190, box: 96, label: '5. step', tone: 'keep', sub: 'opt.step()' },
  ],
  edges: [
    { from: 'b', to: 'f', dir: true }, { from: 'f', to: 'l', dir: true }, { from: 'l', to: 'z', dir: true },
    { from: 'z', to: 'k', dir: true }, { from: 'k', to: 's', dir: true }, { from: 's', to: 'b', dir: true, dash: true, label: 'next batch' },
  ],
});

export const lesson: Lesson = {
  id: '06-pytorch',
  code,
  factsTitle: 'PyTorch',
  factsFoot: 'Tensors hold the numbers, autograd finds the gradients, nn.Module holds the weights, and five lines train it.',
  steps: [
  {
    label: 'Tensors',
    title: 'Tensors: NumPy arrays that can live on a GPU and track gradients',
    kind: 'Concept',
    body: [
      'A <strong>tensor</strong> is PyTorch’s array: a block of numbers with a <strong>shape</strong>, a <strong>dtype</strong> and a <strong>device</strong>. <code>torch.tensor([[1., 2., 3.], [4., 5., 6.]])</code> has shape (2, 3), dtype float32 and lives on the CPU. Maths works like NumPy: <code>a * 2 + 1</code> is element by element, <code>a @ a.T</code> is a matrix product, giving [[14, 32], [32, 77]].',
      'Two defaults to know: decimals become <strong>float32</strong> (NumPy uses float64), whole numbers become <strong>int64</strong>, which is what class labels must be. A float32 number takes 4 bytes, float16 and bfloat16 take 2, which is why models are often run in half precision.',
      'Some operations <strong>share memory</strong> instead of copying. <code>torch.from_numpy(n)</code> sees later changes to the NumPy array (it printed 99), while <code>torch.tensor(n)</code> makes a copy (still 1). A <code>.view()</code> is another window on the same numbers: changing the view changed <code>a</code> too. Shared memory is fast, and it is also a classic source of silent bugs.',
    ],
    example: { title: 'a @ a.T by hand', steps: [
      'a = [[1, 2, 3], [4, 5, 6]], a.T is 3 × 2.',
      'Row 0 · row 0: 1 + 4 + 9 = 14.',
      'Row 0 · row 1: 4 + 10 + 18 = 32.',
      'Row 1 · row 1: 16 + 25 + 36 = 77. Result (2, 2): [[14, 32], [32, 77]].',
    ] },
    note: { title: 'Watch out', text: 'Tensors on different devices cannot be combined: a CPU tensor plus a GPU tensor raises an error. Move the model and every batch to the same device with .to(device).' },
    plain: [
      { term: 'tensor', means: 'An array of numbers with any number of dimensions.', everyday: 'A spreadsheet that can have more than two directions.', ai: 'Every input, weight and output in PyTorch.' },
      { term: 'dtype', means: 'The number type: float32, float16, int64 and so on.', everyday: 'How many digits you write down for each number.', ai: 'Sets memory per number and precision; labels must be int64.' },
      { term: 'device', means: 'Where the tensor lives: CPU or a GPU.', everyday: 'Which desk the papers are on.', ai: 'Model and data must be on the same device.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Default float', value: 'float32 (4 bytes)' },
      { label: 'Default int', value: 'int64' },
      { label: 'from_numpy', value: 'shares memory', hot: true },
      { label: 'torch.tensor', value: 'copies' },
    ],
    view: () => row(
      table({ title: 'ways to make a tensor from data', cols: ['copies?', 'note'],
        rows: [['yes', 'safe default'], ['no', 'changes show on both sides'], ['no', 'same numbers, new shape'], ['yes', 'a real copy']],
        lead: (i) => ['torch.tensor(n)', 'torch.from_numpy(n)', 't.view(...)', 't.clone()'][i], rowTone: (i) => (i === 1 || i === 2 ? 'hot' : 'keep') }),
      col(codeBox(PY_TENSORS, 'python', 'tensors.py'), output(OUT_TENSORS, { title: 'Output', tone: (i) => (i === 4 || i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Shapes',
    title: 'Broadcasting and shape operations: where most bugs live',
    kind: 'Step',
    body: [
      '<strong>Broadcasting</strong> lets tensors of different shapes combine: shapes are compared from the right, and a size of 1 (or a missing dimension) is stretched to match. A (2, 3) tensor plus a (3,) row adds the row to each line; times a (2, 1) column multiplies each line by its own number.',
      'The trap: a (3,) tensor minus a (3, 1) tensor is not an error. It quietly becomes <strong>(3, 3)</strong>, every pair of values. A loss computed on that grid is wrong and still trains. When predictions come out as (N, 1) and targets as (N,), this is exactly what happens; squeeze one of them first.',
      'Reshaping: <code>view</code> needs the numbers in memory order, <code>reshape</code> copies when it has to. After <code>permute</code> (here (8, 32, 32, 3) → (8, 3, 32, 32), the channel-first layout conv layers expect) the tensor is not contiguous, so <code>view</code> fails and <code>reshape</code> works. <code>unsqueeze(0)</code> adds a batch dimension of 1; <code>squeeze()</code> removes all of them. <code>@</code> on 3D tensors does one matrix product per batch item.',
    ],
    example: { title: '(4, 1, 3) + (5, 3)', steps: [
      'Line them up from the right: (4, 1, 3) and (_, 5, 3).',
      'Last: 3 and 3 match.',
      'Middle: 1 stretches to 5. First: missing, so it takes 4.',
      'Result: (4, 5, 3). Exercise 1 asks this.',
    ] },
    note: { title: 'In AI', text: 'Print shapes at every step when writing a new model. Most PyTorch interview coding questions are shape questions in disguise: “what goes in, what comes out, which dimension does softmax run over?”' },
    plain: [
      { term: 'broadcasting', means: 'Stretching size-1 dimensions so two shapes can combine.', everyday: 'Giving everyone in the room the same handout without printing a copy each.', ai: 'Adding a bias vector to every row of a batch.' },
      { term: 'contiguous', means: 'The numbers sit in memory in the order the shape suggests.', everyday: 'Books on a shelf in the order of the catalogue.', ai: 'Needed by view; permute and transpose break it.' },
    ],
    lines: part(2),
    facts: [
      { label: '(2,3) + (3,)', value: 'row added to each line' },
      { label: '(3,) − (3,1)', value: '(3, 3), silently', hot: true },
      { label: 'After permute', value: 'view fails, reshape works' },
      { label: '(8,5,4) @ (8,4,2)', value: '(8, 5, 2)' },
    ],
    view: () => row(
      table({ title: 'shapes in, shape out', cols: ['result'],
        rows: [['(2, 3)'], ['(2, 3)'], ['(3, 3)  trap'], ['(8, 3, 32, 32)'], ['(1, 3, 4)'], ['(8, 5, 2)']],
        lead: (i) => ['(2, 3) + (3,)', '(2, 3) * (2, 1)', '(3,) − (3, 1)', '(8, 32, 32, 3).permute(0, 3, 1, 2)', '(3, 4).unsqueeze(0)', '(8, 5, 4) @ (8, 4, 2)'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_SHAPES, 'python', 'shapes.py'), output(OUT_SHAPES, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Autograd',
    title: 'Autograd: gradients for free, and why they add up',
    kind: 'Step',
    body: [
      'Mark a tensor with <code>requires_grad=True</code> and PyTorch records every operation on it in a graph. Calling <code>.backward()</code> on a single number walks that graph backwards with the chain rule and leaves the gradient in each leaf’s <code>.grad</code>. For y = (w·x + 1)² with w = 3, x = 2: y = 49 and dy/dw = 2(wx + 1)·x = <strong>28</strong>, exactly what autograd gives.',
      'The surprise: calling backward again <strong>adds</strong> to .grad instead of replacing it, so the gradient became 56. That is on purpose (it lets you add up gradients over several small batches) and it is why every training loop calls <code>zero_grad()</code> before backward.',
      'Each result remembers how it was made (<code>grad_fn</code>: PowBackward0 ← AddBackward0). Inside <code>torch.no_grad()</code> nothing is recorded, which saves memory at test time; <code>.detach()</code> gives a copy cut off from the graph. For a vector, backward needs one number, which is why losses are averages or sums: the gradient of sum(v²) is 2v = [2, 4, 6].',
    ],
    example: { title: 'dy/dw by the chain rule', steps: [
      'y = u² with u = w·x + 1 = 7.',
      'dy/du = 2u = 14.',
      'du/dw = x = 2.',
      'dy/dw = 14 × 2 = <strong>28</strong>; a second backward adds another 28: 56.',
    ] },
    note: { title: 'Watch out', text: 'Changing a tensor in place (x += 1, x.relu_()) that autograd still needs raises “one of the variables needed for gradient computation has been modified by an inplace operation”. Use the normal form (x = x + 1) inside models.' },
    plain: [
      { term: 'autograd', means: 'PyTorch’s automatic differentiation: it records operations and computes gradients.', everyday: 'A receipt of every step, read backwards to see who contributed what.', ai: 'Backpropagation, done for you.' },
      { term: 'gradient accumulation', means: 'Gradients from several backward calls are added together.', everyday: 'A tally that keeps counting until you reset it.', ai: 'Lets you train with a big effective batch on a small GPU.' },
      { term: 'no_grad / detach', means: 'Turn off recording / cut a tensor off from the graph.', everyday: 'Doing a calculation off the record.', ai: 'Used for evaluation, and for targets that should not be trained.' },
    ],
    lines: part(3),
    facts: [
      { label: 'y at w=3, x=2', value: '49' },
      { label: 'dy/dw', value: '28' },
      { label: 'Second backward', value: '56 (added)', hot: true },
      { label: 'grad of sum(v²)', value: '[2, 4, 6]' },
    ],
    view: () => row(
      table({ title: 'what each call does', cols: ['effect'],
        rows: [['records operations on w'], ['fills w.grad with dy/dw'], ['clears the old gradients'], ['stops recording inside the block'], ['copy with no history']],
        lead: (i) => ['requires_grad=True', 'y.backward()', 'opt.zero_grad()', 'with torch.no_grad():', 't.detach()'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_AUTOGRAD, 'python', 'autograd.py'), output(OUT_AUTOGRAD, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'nn.Module',
    title: 'nn.Module: a model is a class that holds weights',
    kind: 'Step',
    body: [
      'Every PyTorch model subclasses <strong>nn.Module</strong>: layers are created in <code>__init__</code> and used in <code>forward</code>. Any layer stored as an attribute is registered automatically, so <code>model.parameters()</code> finds all its weights for the optimizer, and <code>.to(device)</code> moves all of them. You call <code>model(x)</code>, never <code>model.forward(x)</code>, so hooks run.',
      'The MLP here (64 → 32 → 10 with dropout) has <strong>2,410</strong> parameters: 64 × 32 + 32 = 2,080 and 32 × 10 + 10 = 330. <code>state_dict()</code> is a plain dictionary from names (net.0.weight, net.3.bias …) to tensors; it is what gets saved (step 9). Index 1 and 2 are missing because ReLU and Dropout have no weights.',
      'Every module has two modes. In <code>model.train()</code>, dropout switches off random units, so two calls on the same batch give different answers. In <code>model.eval()</code>, dropout is off and batch-norm uses its stored averages, so outputs are repeatable. Forgetting to switch is a top-five PyTorch bug (step 10 measures it).',
    ],
    example: { title: 'Count the 2,410', steps: [
      'Linear(64, 32): 64 × 32 weights + 32 biases = 2,080.',
      'ReLU, Dropout: 0.',
      'Linear(32, 10): 32 × 10 + 10 = 330.',
      'Total <strong>2,410</strong>.',
    ] },
    note: { title: 'Watch out', text: 'Layers kept in a plain Python list are not registered: the optimizer never sees them and .to(device) skips them. Use nn.ModuleList or nn.Sequential.' },
    plain: [
      { term: 'nn.Module', means: 'The base class for layers and models; it tracks parameters and sub-modules.', everyday: 'A labelled box that knows every part inside it.', ai: 'Every PyTorch model, from an MLP to Llama.' },
      { term: 'state_dict', means: 'A dictionary of a model’s parameter names and tensors.', everyday: 'A full inventory list you can save and restore.', ai: 'What checkpoints and downloaded weights contain.' },
      { term: 'train / eval mode', means: 'A switch that changes how dropout and batch-norm behave.', everyday: 'Practice mode versus match mode.', ai: 'Call model.eval() before validation and serving.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Parameters', value: '2,410' },
      { label: 'state_dict keys', value: '4' },
      { label: 'train(): same input', value: 'different output', hot: true },
      { label: 'eval(): same input', value: 'same output' },
    ],
    view: () => row(
      table({ title: 'MLP(64, 32, 10)', cols: ['output shape', 'parameters'],
        rows: [['(4, 32)', '2,080'], ['(4, 32)', '0'], ['(4, 32)', '0'], ['(4, 10)', '330']],
        lead: (i) => ['net.0 Linear(64, 32)', 'net.1 ReLU', 'net.2 Dropout(0.2)', 'net.3 Linear(32, 10)'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_MODULE, 'python', 'module.py'), output(OUT_MODULE, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Data',
    title: 'Dataset and DataLoader: feeding batches',
    kind: 'Step',
    body: [
      'A <strong>Dataset</strong> answers two questions: how many examples (<code>__len__</code>) and what is example i (<code>__getitem__</code>). A <strong>DataLoader</strong> wraps it to give shuffled batches, and can load them in background worker processes (<code>num_workers</code>) so the GPU never waits for data.',
      'On the digits data (8 × 8 images, values scaled to 0-1): 1,347 training and 450 test examples. With batch size 64 an epoch is <strong>22 batches</strong>: 21 full ones and a last batch of 3. Use <code>drop_last=True</code> if a tiny last batch causes trouble (batch-norm needs more than one example).',
      'Each batch has inputs (64, 64) float32 and labels (64,) <strong>int64</strong>, the dtype cross-entropy needs. Shuffle the training loader so each epoch sees a new order; never shuffle the test loader’s meaning (shuffling it is harmless, but leaving it ordered makes results easier to inspect).',
    ],
    example: { title: 'Count the batches', steps: [
      '1,347 ÷ 64 = 21.05.',
      '21 full batches use 1,344 examples.',
      'The last batch holds 1,347 − 1,344 = 3.',
      'Total 22 batches; with drop_last=True, 21.',
    ] },
    note: { title: 'In AI', text: 'For text, a collate_fn pads each batch to its longest sequence (RNN lesson, step 7). For data too big for memory, an IterableDataset streams it from disk or the network.' },
    plain: [
      { term: 'Dataset', means: 'An object with a length and a way to get example i.', everyday: 'A numbered filing cabinet.', ai: 'Wraps images, text or tables for training.' },
      { term: 'DataLoader', means: 'Turns a Dataset into shuffled batches, optionally in parallel.', everyday: 'A clerk who brings files 64 at a time in random order.', ai: 'The input pipeline of every training loop.' },
      { term: 'epoch', means: 'One full pass over the training data.', everyday: 'Reading the whole textbook once.', ai: '22 batches here.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Train / test', value: '1,347 / 450' },
      { label: 'Batches per epoch', value: '22' },
      { label: 'Last batch', value: '3', hot: true },
      { label: 'Labels dtype', value: 'int64' },
    ],
    view: () => row(
      table({ title: 'one epoch at batch size 64', cols: ['batches', 'examples'],
        rows: [['21', '1,344'], ['1', '3'], ['22', '1,347']], lead: (i) => ['full batches', 'last batch', 'total'][i], rowTone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DATA, 'python', 'data.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Training loop',
    title: 'The training loop: five lines you should write from memory',
    kind: 'Step',
    body: [
      'Every PyTorch training loop is the same five calls per batch: <strong>forward</strong> (<code>model(xb)</code>), <strong>loss</strong>, <strong>zero_grad</strong>, <strong>backward</strong>, <strong>step</strong>. Around them: <code>model.train()</code> at the start of each epoch, and an evaluation function that switches to <code>model.eval()</code>, wraps everything in <code>torch.no_grad()</code> and counts correct answers.',
      'On the digits data with Adam (learning rate 0.01): after 1 epoch the training loss is 1.888 and test accuracy 0.833; after 5 epochs 0.307 and 0.938; after 15 epochs 0.158 and <strong>0.969</strong>. The same <code>train</code> and <code>evaluate</code> functions are reused by every later step of this lesson.',
      'The loss is added up as <code>loss.item() × len(xb)</code> so the epoch average is exact even with a short last batch. <code>.item()</code> turns a one-number tensor into a Python float; keeping the tensor instead would keep its whole graph alive and memory would grow every batch.',
    ],
    example: { title: 'Interview version, from memory', steps: [
      'for xb, yb in loader:',
      '    loss = loss_fn(model(xb), yb)',
      '    opt.zero_grad(); loss.backward(); opt.step()',
      'Then evaluate under model.eval() and torch.no_grad().',
    ] },
    note: { title: 'In AI', text: 'Libraries such as PyTorch Lightning and Hugging Face’s Trainer hide this loop, but interviewers ask you to write it by hand, and debugging a wrapped loop needs you to know what it does.' },
    plain: [
      { term: 'optimizer', means: 'The object that updates weights from their gradients.', everyday: 'The person who adjusts the knobs after each test.', ai: 'SGD, Adam, AdamW (step 8).' },
      { term: '.item()', means: 'Get a Python number out of a one-element tensor.', everyday: 'Reading the number off the display.', ai: 'Use it for logging, so graphs are not kept alive.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Epoch 1', value: 'loss 1.888, acc 0.833' },
      { label: 'Epoch 5', value: 'loss 0.307, acc 0.938' },
      { label: 'Epoch 15', value: 'acc 0.969', hot: true },
      { label: 'Calls per batch', value: '5' },
    ],
    view: () => row(
      loopGraph(),
      col(codeBox(PY_LOOP, 'python', 'train.py'), output(OUT_LOOP, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Losses',
    title: 'Loss functions: logits in, integer labels in',
    kind: 'Step',
    body: [
      '<code>nn.CrossEntropyLoss</code> expects raw scores (<strong>logits</strong>) and does the softmax itself, in a numerically safe way. For logits (2, 0.5, −1) and true class 0 it gives 0.241, the same as −log softmax by hand. Pass it probabilities instead and it applies softmax a second time: 0.702, a squashed loss with weaker gradients.',
      'The model with softmax inside still learned, but more slowly: <strong>0.949</strong> test accuracy after 15 epochs, against 0.969 for the same model returning logits. It is a bug that does not crash, which is why interviewers like it. Targets are class indices of dtype int64; a float target raises “expected target dtype to be Long”.',
      'For yes/no problems, use one logit and <code>BCEWithLogitsLoss</code>, which equals sigmoid followed by BCE (both 0.201 here) but is stable for large scores. For regression use <code>MSELoss</code> or <code>L1Loss</code>, and make sure predictions and targets have the same shape (step 2’s trap).',
    ],
    example: { title: 'Cross-entropy by hand', steps: [
      'Logits (2, 0.5, −1): e² = 7.39, e^0.5 = 1.65, e^−1 = 0.37; total 9.41.',
      'Probability of class 0: 7.39 / 9.41 = 0.786.',
      'Loss: −log 0.786 = <strong>0.241</strong>.',
      'An extra softmax first turns the logits into (0.786, 0.175, 0.039), and the loss becomes 0.702.',
    ] },
    note: { title: 'Watch out', text: 'nn.NLLLoss expects log-probabilities (after log_softmax); CrossEntropyLoss = log_softmax + NLLLoss. Mixing them up is the same bug as above.' },
    plain: [
      { term: 'logits', means: 'Raw model scores before softmax or sigmoid.', everyday: 'Points on a scoreboard before turning them into percentages.', ai: 'What the last layer should return for classification.' },
      { term: 'BCEWithLogitsLoss', means: 'Sigmoid plus binary cross-entropy in one stable function.', everyday: 'Yes/no grading, done carefully.', ai: 'Binary and multi-label classification.' },
    ],
    lines: part(7),
    facts: [
      { label: 'CE on logits', value: '0.241' },
      { label: 'CE on softmax', value: '0.702 (wrong)' },
      { label: 'Softmax in model', value: '0.949 vs 0.969', hot: true },
      { label: 'Target dtype', value: 'int64' },
    ],
    view: () => row(
      table({ title: 'which loss for which task', cols: ['model returns', 'target'],
        rows: [['logits (N, C)', 'class ids, int64 (N,)'], ['one logit (N,)', '0 or 1, float (N,)'], ['logits (N, C)', '0/1 per class, float (N, C)'], ['values (N,)', 'values, float (N,)']],
        lead: (i) => ['CrossEntropyLoss', 'BCEWithLogitsLoss', 'BCEWithLogitsLoss, multi-label', 'MSELoss'][i] }),
      col(codeBox(PY_LOSS, 'python', 'losses.py'), output(OUT_LOSS, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'drop' : i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Optimizers',
    title: 'Optimizers, learning-rate schedules and gradient clipping',
    kind: 'Concept',
    body: [
      'After 5 epochs on the same model: plain <strong>SGD</strong> (lr 0.1) reached 0.791; <strong>SGD with momentum 0.9</strong> 0.916; <strong>Adam</strong> at its default lr 0.001 only 0.838; <strong>AdamW</strong> at lr 0.01 0.933. The learning rate matters as much as the optimizer: Adam at 0.01 was the 0.938 of step 6.',
      'Momentum keeps a running average of past gradients, so steps speed up in steady directions. Adam also scales each weight’s step by the size of its recent gradients. <strong>AdamW</strong> applies weight decay directly to the weights instead of through the gradient, which is the correct form for Adam and the default for training Transformers.',
      'A <strong>scheduler</strong> changes the learning rate during training. Cosine annealing goes smoothly from 0.01 to near 0 over 10 epochs (0.01, 0.0098, 0.009 … 0.0002); call <code>sched.step()</code> once per epoch, after <code>opt.step()</code>. <strong>Gradient clipping</strong> caps the total gradient size: a batch scaled up 50 times gave a gradient norm of 46, clipped to 1.0 by <code>clip_grad_norm_</code> between backward and step.',
    ],
    example: { title: 'Where each call goes', steps: [
      'loss.backward()',
      'nn.utils.clip_grad_norm_(model.parameters(), 1.0)',
      'opt.step(); opt.zero_grad()',
      'Once per epoch (or per step, for warm-up schedules): sched.step().',
    ] },
    note: { title: 'In AI', text: 'Large models are usually trained with AdamW, a short linear warm-up, then cosine decay, and clipping at 1.0. Adam keeps two extra numbers per weight (step 9), which is why optimizer memory is often larger than the model itself.' },
    plain: [
      { term: 'momentum', means: 'Adding part of the previous step to the current one.', everyday: 'A ball rolling downhill keeps its speed.', ai: 'Speeds up SGD in steady directions.' },
      { term: 'AdamW', means: 'Adam with weight decay applied straight to the weights.', everyday: 'Adam plus a gentle pull of every weight towards zero.', ai: 'Default optimizer for Transformers.' },
      { term: 'gradient clipping', means: 'Shrinking the gradient when its total size passes a limit.', everyday: 'A speed limiter on a car.', ai: 'Protects RNNs and Transformers from exploding gradients.' },
    ],
    lines: part(8),
    facts: [
      { label: 'SGD', value: '0.791' },
      { label: 'SGD + momentum', value: '0.916' },
      { label: 'AdamW lr 0.01', value: '0.933', hot: true },
      { label: 'Clipping', value: 'norm 46 → 1.0' },
    ],
    view: () => row(
      table({ title: 'test accuracy after 5 epochs, same model and seed', cols: ['accuracy'],
        rows: [['0.791'], ['0.916'], ['0.838'], ['0.933']], lead: (i) => ['SGD lr 0.1', 'SGD + momentum 0.9', 'Adam lr 0.001', 'AdamW lr 0.01'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_OPTIM, 'python', 'optimizers.py'), output(OUT_OPTIM, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Saving',
    title: 'Saving and loading: state_dict and checkpoints',
    kind: 'Step',
    body: [
      'Save the <strong>state_dict</strong>, not the whole model object. A checkpoint is usually a dictionary with the model’s state_dict, the optimizer’s state_dict and the epoch, so training can resume exactly. Here it is 33.2 KB.',
      'To load, build the same class, then call <code>load_state_dict</code>. A fresh model scored 0.047 (random guessing); after loading it scored 0.969 and gave exactly the same predictions as the trained one. Load with <code>torch.load(path, weights_only=True)</code>: older pickle-based loading can run code hidden in a file, so only load full pickles you trust.',
      'The optimizer’s state is not small: Adam keeps two running averages per weight, 4,820 numbers for 2,410 weights. Without them, resumed training starts with a cold optimizer and the loss jumps. For serving, only the model state_dict is needed.',
    ],
    example: { title: 'Resume training', steps: [
      'ck = torch.load(path, weights_only=True)',
      'model.load_state_dict(ck["model"])',
      'opt.load_state_dict(ck["optimizer"]); start = ck["epoch"] + 1',
      'Call model.train() and carry on; for predictions, model.eval().',
    ] },
    note: { title: 'In AI', text: 'Downloaded model weights are state_dicts too. The safetensors format stores only tensors, so it cannot carry code; it is the standard on Hugging Face for that reason.' },
    plain: [
      { term: 'checkpoint', means: 'A saved snapshot of model, optimizer and progress.', everyday: 'A save point in a game.', ai: 'Lets long training runs survive crashes.' },
      { term: 'weights_only', means: 'Load only tensors and plain data, refusing code.', everyday: 'Accepting a parcel only if it holds documents.', ai: 'Safer loading of files from the internet.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Checkpoint', value: '33.2 KB' },
      { label: 'Fresh model', value: '0.047' },
      { label: 'After loading', value: '0.969, same predictions', hot: true },
      { label: 'Adam state', value: '4,820 numbers' },
    ],
    view: () => row(
      table({ title: 'what goes in a checkpoint', cols: ['size here', 'needed for'],
        rows: [['2,410 numbers', 'predictions and training'], ['4,820 numbers', 'resuming training'], ['1 number', 'resuming training']],
        lead: (i) => ['model.state_dict()', 'opt.state_dict()', 'epoch'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_SAVE, 'python', 'save_load.py'), output(OUT_SAVE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Debugging',
    title: 'Debugging: overfit one batch, and three silent bugs',
    kind: 'Why it matters',
    body: [
      'The first check for any new model: <strong>train on one batch</strong> until the loss is near zero. If it cannot memorise 64 examples, something is broken in the model, the loss or the loop, and more data will not help. Here the loss fell from 2.329 to 0.0047 in 100 steps and 0.0017 in 200.',
      'Three bugs that do not crash, measured: <strong>forgotten zero_grad</strong>: gradients pile up and test accuracy was <strong>0.1</strong>, random guessing, against 0.969. <strong>Forgotten model.eval()</strong> with dropout 0.5: 0.851 instead of 0.942 on the same trained weights. <strong>Softmax before cross-entropy</strong> (step 7): 0.949 instead of 0.969.',
      'For results you can repeat, set seeds (<code>torch.manual_seed</code>; the same seed gave the same numbers), and for the DataLoader pass a seeded generator. Full repeatability on a GPU also needs deterministic algorithms, which can be slower.',
    ],
    example: { title: 'A checklist when the loss will not go down', steps: [
      'Overfit one batch. Fails? Check the loss inputs (logits, int64 targets) and the five loop calls.',
      'Print shapes before the loss (step 2’s trap).',
      'Try a learning rate 10 times smaller and 10 times bigger.',
      'Check the data: show a few examples with their labels.',
    ] },
    note: { title: 'Watch out', text: 'A loss that becomes nan usually means the learning rate is too high, a log of zero, or exploding gradients. Lower the learning rate and add gradient clipping, and look for the first batch where it appears.' },
    plain: [
      { term: 'overfit one batch', means: 'Training on a single batch to check the model can learn at all.', everyday: 'Checking a new pen writes before using it for an exam.', ai: 'The standard first test of a new training script.' },
      { term: 'seed', means: 'The starting number of the random generator.', everyday: 'Shuffling a deck the same way each time.', ai: 'Makes experiments repeatable.' },
    ],
    lines: part(10),
    facts: [
      { label: 'One batch, 200 steps', value: 'loss 0.0017' },
      { label: 'No zero_grad', value: '0.1 accuracy', hot: true },
      { label: 'No eval()', value: '0.851 vs 0.942' },
      { label: 'Same seed', value: 'same numbers' },
    ],
    view: () => row(
      table({ title: 'silent bugs, measured on the digits test set', cols: ['with the bug', 'fixed'],
        rows: [['0.1', '0.969'], ['0.851', '0.942'], ['0.949', '0.969']],
        lead: (i) => ['forgot zero_grad', 'forgot model.eval() (dropout 0.5)', 'softmax before cross-entropy'][i], colTone: (j) => (j === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_DEBUG, 'python', 'debugging.py'), output(OUT_DEBUG, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'In AI',
    title: 'Speed basics: device, inference mode, half precision, batching',
    kind: 'Why it matters',
    body: [
      'Write code that runs anywhere: pick <code>device = "cuda" if torch.cuda.is_available() else "cpu"</code> once and move the model and every batch there. This machine has no GPU, so everything here ran on 4 CPU threads; the GPU Computing lesson measures the difference a GPU makes.',
      'At prediction time, <code>torch.inference_mode()</code> (a stricter no_grad) skips recording the graph: the same forward pass took 24.9 ms instead of 32.4 ms here, and saves the memory the graph would hold. <code>torch.autocast</code> runs matrix products in <strong>bfloat16</strong>, half the memory per number, with outputs within 0.004 of float32 on this layer; on GPUs it is also much faster.',
      '<strong>Batching</strong> is the biggest win: one row at a time gave about 1,800 rows per second, batches of 512 about <strong>21,900</strong>, 12 times more, because one large matrix product uses the hardware far better than many small ones. This is why LLM servers group users’ requests into batches.',
    ],
    example: { title: 'Rows per second', steps: [
      'Batch 1: 0.55 ms per call → about 1,800 rows/s.',
      'Batch 64: 4.3 ms → about 14,900 rows/s.',
      'Batch 512: 23.4 ms → about 21,900 rows/s.',
      'Bigger batches: more total speed, but each answer waits longer (latency).',
    ] },
    note: { title: 'In AI', text: 'torch.compile(model) turns a model into fused, faster code with one line, usually most useful on GPUs. Profile before optimising: torch.profiler shows which operations take the time.' },
    plain: [
      { term: 'inference_mode', means: 'A context that turns off gradient tracking completely, for prediction only.', everyday: 'Doing the sum without writing out the working.', ai: 'Use it in serving code.' },
      { term: 'bfloat16', means: 'A 16-bit float with float32’s range and less precision.', everyday: 'Rounding prices to the nearest ten cents.', ai: 'The standard number type for training and running LLMs.' },
      { term: 'throughput vs latency', means: 'Work done per second, versus time for one answer.', everyday: 'A bus carries more people; a taxi gets one person there sooner.', ai: 'Batching raises throughput and can raise latency.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Device here', value: 'CPU, 4 threads' },
      { label: 'inference_mode', value: '32.4 → 24.9 ms' },
      { label: 'bfloat16 difference', value: '≤ 0.004' },
      { label: 'Batch 512 vs 1', value: '≈ 12× rows/s', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'Linear 1,024 → 4,096 → 1,024, CPU', cols: ['ms per call', 'rows per second'],
          rows: [['0.55', '1,806'], ['4.30', '14,899'], ['23.37', '21,913']], lead: (i) => ['batch 1', 'batch 64', 'batch 512'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('Timings were measured on this machine and change from run to run; the ratios are the lesson.', 'a'),
      ),
      col(codeBox(PY_SPEED, 'python', 'speed.py'), output(OUT_SPEED, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Toolkit',
    title: 'Everyday tensor tools and the layers you meet in every model',
    kind: 'Toolkit',
    body: [
      '<code>torch.cat</code> joins along an existing axis (two (2, 3) tensors → (4, 3) or (2, 6)); <code>torch.stack</code> adds a new axis → (2, 2, 3), the way single examples become a batch. <code>topk(2)</code> gives the best 2 classes per row with their scores; <code>gather</code> picks one value per row by index, here the score of each true label; <code>torch.where</code> chooses per element.',
      '<code>tensor.numpy()</code> shares memory on the CPU: changing the array changed the tensor to [7, 0, 0]. <code>random_split</code> divides a Dataset into train and validation (80 and 20) with a seeded generator, so the split repeats.',
      'Layers you will meet everywhere: <code>nn.Embedding(1000, 8)</code> is a learnable table of 8,000 numbers that turns token ids into vectors; <code>nn.LayerNorm</code> rescales each example to mean 0 and spread 1 (transformers); <code>nn.BatchNorm1d</code> normalises over the batch and keeps running statistics (CNNs); <code>nn.Dropout(0.5)</code> zeroes about half the values and doubles the rest in train mode, and does nothing in eval mode.',
    ],
    example: { title: 'Where each one shows up', steps: [
      'Batching a list of examples: torch.stack.',
      'Top-5 accuracy, beam search: topk.',
      'The loss picks the true-class score: gather.',
      'Token ids into a transformer: nn.Embedding, then LayerNorm in every block.',
    ] },
    note: { title: 'Watch out', text: 'Dropout and BatchNorm behave differently in train and eval mode, which is why a forgotten model.eval() changes predictions from run to run (step 4 and step 10). LayerNorm has no such mode switch.' },
    plain: [
      { term: 'cat vs stack', means: 'cat joins along an existing axis; stack adds a new one.', everyday: 'Taping pages end to end vs piling them.', ai: 'Batching examples.' },
      { term: 'nn.Embedding', means: 'A lookup table from ids to learned vectors.', everyday: 'A phone book from name to number.', ai: 'Token and item embeddings.' },
      { term: 'LayerNorm vs BatchNorm', means: 'Normalise within each example vs across the batch.', everyday: 'Grading each student on their own scale vs the class curve.', ai: 'Transformers vs CNNs.' },
    ],
    lines: part(12),
    facts: [
      { label: 'stack two (2, 3)', value: '(2, 2, 3)' },
      { label: 'Embedding(1000, 8)', value: '8,000 parameters' },
      { label: 'LayerNorm output', value: 'mean 0.0, std 1.0', hot: true },
      { label: 'Dropout in eval', value: 'no change' },
    ],
    view: () => row(
      table({ title: 'pick the tool', cols: ['does'], lead: (i) => ['torch.cat', 'torch.stack', 'topk', 'gather', 'random_split', 'nn.Dropout'][i],
        rows: [['join on an axis'], ['add a new axis'], ['best k per row'], ['one value per row by index'], ['train / validation split'], ['zero half in train only']],
        rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_TOOLKIT, 'python', 'toolkit.py'), output(OUT_TOOLKIT, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 7 ? 'keep' : i === 10 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about PyTorch',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2 and 3 are asked in almost every hands-on interview: write the loop, explain zero_grad, explain train and eval. Write the loop on paper until you can do it without looking.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Coding interviews often hand you a broken training script. Look first for the silent bugs of step 10: a missing zero_grad, a missing model.eval(), softmax before CrossEntropyLoss, float targets, and a shape mismatch in the loss.' },
    view: () => row(col(...PT_QA.slice(0, 6)), col(...PT_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper or in a notebook before you look at the output. The answers were printed by running the solutions (part 13 of the code panel); the file runs on its own.',
      'Exercises 1, 2 and 5 are the shape, autograd and loss questions interviewers like. Exercises 3 and 4 are quick sums you should be able to do in your head.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P8 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take the training loop of step 6 and add three things: a validation split with early stopping, a cosine schedule, and a checkpoint saved whenever validation accuracy improves. Then break it on purpose with each bug from step 10 and check that you can spot each one from the numbers alone.' },
    lines: part(13),
    view: () => row(
      col(...PT_PRACTICE_CARDS),
      col(
        codeBox(PT_PY_PRACTICE, 'python', 'practice.py'),
        output(PT_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
