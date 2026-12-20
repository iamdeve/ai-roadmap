// 03 · NumPy: array vs list, dtype, shape and reshape, axis, indexing and
// slicing, views and copies, boolean masks, matrix product, stacking and
// sorting, broadcasting, vectorization, random with a seed, floats and NaN,
// two AI finishes (embedding similarity, softmax over a batch), a toolkit of
// everyday functions (making and saving arrays, reshape tools, stats and
// counting, linear algebra), then fourteen interview questions and eight
// practice exercises.
//
// Drawn as flat 2D diagrams: an array is a row of boxes with its indexes, a
// 2D array is a grid with row and column numbers, broadcasting is drawn cell
// by cell. Every output below was printed by NumPy 1.25.2 on Python 3.11
// (run, not typed); the views, sorting, floats and practice parts ran on
// NumPy 2.5 with Python 3.13. The timing step is one run on an Intel Core i7 Mac.
// The four toolkit steps and practice 6 to 8 ran on NumPy 2.5.5 with Python 3.13.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, bar, callout, cells, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- practice solutions (ran with NumPy 2.5 on Python 3.13)
const PY_PRACTICE = `# P1: standardise each column to mean 0, std 1
X = np.array([[1.0, 200.0], [2.0, 300.0], [3.0, 400.0]])
Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("P1", Z.mean(axis=0).round(6), Z.std(axis=0))

# P2: one-hot labels, and back again
y = np.array([2, 0, 1, 2])
Y = np.eye(3, dtype=int)[y]
print("P2", Y.tolist(), Y.argmax(axis=1))

# P3: every distance between 3 points and 2 centres
P = np.array([[0, 0], [3, 4], [6, 8]])
C = np.array([[0, 0], [6, 8]])
D = np.sqrt(((P[:, None, :] - C[None, :, :]) ** 2).sum(axis=2))
print("P3", D.shape, D.tolist(), D.argmin(axis=1))

# P4: top 3 scores, best first
s = np.array([0.2, 0.95, 0.4, 0.88, 0.1, 0.67])
top = np.argsort(s)[::-1][:3]
print("P4", top, s[top])

# P5: moving average over 3 days, no loop
v = np.array([10, 20, 30, 40, 50])
c = np.cumsum(np.insert(v, 0, 0))
print("P5", (c[3:] - c[:-3]) / 3, np.convolve(v, np.ones(3) / 3, mode="valid"))
# P6: p50, p95 and p99 of request latencies (ms)
lat = np.array([120, 95, 101, 3000, 110, 99, 130, 105, 98, 140])
print("P6", np.percentile(lat, [50, 95, 99]).round(1))

# P7: solve 2x + y = 5 and x + 3y = 10
print("P7", np.linalg.solve(np.array([[2.0, 1.0], [1.0, 3.0]]), np.array([5.0, 10.0])))

# P8: label scores as low (< 0.3), mid (< 0.7) or high, then count each
s = np.array([0.1, 0.5, 0.9, 0.65, 0.2, 0.95])
lab = np.select([s < 0.3, s < 0.7], ["low", "mid"], default="high")
print("P8", lab, np.unique(lab, return_counts=True)[1])`;
const OUT_PRACTICE = `P1 [0. 0.] [1. 1.]
P2 [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]] [2 0 1 2]
P3 (3, 2) [[0.0, 10.0], [5.0, 5.0], [10.0, 0.0]] [0 0 1]
P4 [1 3 5] [0.95 0.88 0.67]
P5 [20. 30. 40.] [20. 30. 40.]
P6 [ 107.5 1713.  2742.6]
P7 [1. 3.]
P8 ['low' 'mid' 'high' 'mid' 'low' 'high'] [2 2 2]`;

// ---------------------------------------------------------------- code panel
const code = `import numpy as np

# array vs list
nums = [1, 2, 3]
nums * 2                   # [1, 2, 3, 1, 2, 3]
a = np.array([1, 2, 3])
a * 2                      # array([2, 4, 6])

# dtype: one type for every entry
a.dtype                    # int64
w = np.array([0.1, 0.2, 0.3])
w32 = w.astype(np.float32) # 4 bytes each, not 8

# shape, ndim, reshape
x = np.arange(12)          # shape (12,)
X = x.reshape(3, 4)        # 3 rows, 4 columns
x.reshape(-1, 6)           # -1: work it out → (2, 6)

# axis: the direction you squash
X = np.array([[1, 0, 3, 2],
              [4, 2, 0, 1],
              [0, 5, 1, 2]])
X.sum(axis=0)              # per column: [5 7 4 5]
X.sum(axis=1)              # per row: [6 7 8]

# indexing and slicing
X[2, 1]                    # row 2, column 1 → 5
X[:, 1]                    # column 1 → [0 2 5]
X[0:2, 1:3]                # rows 0-1, columns 1-2

# views and copies
v = x[2:5]                 # slice: a view, same memory
v[0] = 99                  # x[2] is now 99 too
f = x[[2, 3]]              # fancy index: a copy
c = x[2:5].copy()          # your own copy

# boolean masks: keep what passes
probs = np.array([0.92, 0.41, 0.77, 0.15, 0.68])
mask = probs > 0.5
probs[mask]                # [0.92 0.77 0.68]

# matmul, stack, sort, where
A = np.array([[1, 2], [3, 4]]); B = A * 10
A @ B                      # matrix product; A * B: entry by entry
np.stack([A, B])           # new axis in front: (2, 2, 2)
order = np.argsort(probs)[::-1]    # best first
np.where(probs > 0.5, "pos", "neg")

# broadcasting: shapes stretch to fit
col = np.array([[0], [10], [20]])   # (3, 1)
row = np.array([1, 2, 3])           # (3,)
col + row                           # (3, 3) grid
X - X.mean(axis=0)                  # centre columns

# vectorize: no Python loop
big = np.arange(1_000_000)
(big * big).sum()          # ~24x faster than a loop

# random numbers, with a seed
rng = np.random.default_rng(42)
rng.random(3)              # same 3 numbers every run
idx = rng.permutation(6)   # shuffled row order

# floats, NaN and overflow
np.isclose(0.1 + 0.2, 0.3)       # True; == says False
np.nanmean([1.0, np.nan, 3.0])   # 2.0: skips NaN
np.log(np.clip(probs, 1e-7, 1))  # never log(0) = -inf

# embeddings → similarity matrix
E = np.array([[0.9, 0.4, 0.1],   # cat
              [0.8, 0.5, 0.2],   # kitten
              [0.1, 0.2, 0.9],   # car
              [0.2, 0.1, 0.8]])  # truck
n = np.linalg.norm(E, axis=1, keepdims=True)
U = E / n                  # every row has length 1
S = U @ U.T                # (4, 4): every pair

# softmax over a batch
logits = np.array([[2.0, 1.0, 0.1],
                   [0.5, 0.5, 3.0]])
z = logits - logits.max(axis=1, keepdims=True)
p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

# make arrays, save and load
import os
z = np.zeros((2, 3))              # float64 zeros
o = np.ones(3, dtype=np.int32)
f = np.full((2, 2), -1.0)
print(z.shape, o, f.tolist())
print(np.zeros_like(f).tolist(), np.eye(3, dtype=int).diagonal())
print(np.arange(0, 1, 0.25))      # step size: end is left out
print(np.linspace(0, 1, 5))       # count: end is included
print(len(np.arange(0, 1, 0.1)), len(np.arange(0, 1.1, 0.1)))   # float steps: count the results
E = np.random.default_rng(0).normal(size=(1000, 384)).astype(np.float32)
np.save("emb.npy", E)
np.savez_compressed("data.npz", X=E, ids=np.arange(1000))
back = np.load("emb.npy"); d = np.load("data.npz")
print(back.shape, back.dtype, np.array_equal(back, E), d.files)
print(os.path.getsize("emb.npy") // 1024, "KB npy")

# reshape tools: new axes, stack, split
v = np.array([1, 2, 3])
print(v[:, np.newaxis].shape, v[np.newaxis, :].shape, np.expand_dims(v, 0).shape)
batch = np.zeros((1, 28, 28, 1))
print(np.squeeze(batch).shape, batch.squeeze(axis=0).shape)
img = np.arange(24).reshape(2, 3, 4)          # (channels, height, width)
print(img.transpose(1, 2, 0).shape, np.moveaxis(img, 0, -1).shape)
M = np.array([[1, 2], [3, 4]])
r = M.ravel(); r[0] = 99; print(M[0, 0])      # ravel: a view when it can
f = M.flatten(); f[0] = -1; print(M[0, 0])    # flatten: always a copy
a, b = np.array([1, 2]), np.array([3, 4])
print(np.vstack([a, b]).shape, np.hstack([a, b]), np.column_stack([a, b]).tolist())
print([p.tolist() for p in np.array_split(np.arange(7), 3)])
print(np.tile([0, 1], 3), np.repeat([0, 1], 3))
print(np.pad([5, 6, 7], (2, 0), constant_values=0))    # left-pad a token sequence

# stats and counting
lat = np.array([120, 95, 101, 3000, 110, 99, 130, 105])   # request latencies in ms
print(lat.mean(), np.median(lat), np.percentile(lat, [50, 95, 99]))
sales = np.array([10, 12, 9, 15])
print(np.cumsum(sales), np.diff(sales))
probs = np.array([0.2, 0.9, 0.55, 0.7])
print((probs > 0.5).any(), (probs > 0.1).all(), np.count_nonzero(probs > 0.5))
print(np.logical_and(probs > 0.5, probs < 0.8))
age = np.array([15, 34, 67, 22, 45])
group = np.select([age < 18, age < 60], ['child', 'adult'], default='senior')
print(group)
print(np.digitize(age, [18, 30, 60]), np.bincount(np.digitize(age, [18, 30, 60])))
counts, edges = np.histogram(lat, bins=[0, 100, 200, 5000])
print(counts, edges)
h = np.array([150, 160, 170, 180]); w = np.array([50, 58, 69, 80])
print(np.corrcoef(h, w)[0, 1].round(3), np.cov(h, w)[0, 1].round(1))

# linear algebra
a, b = np.array([1, 2, 3]), np.array([4, 5, 6])
print(np.dot(a, b), a @ b, np.outer(a, b).shape)
A = np.array([[3.0, 1.0], [1.0, 2.0]]); y = np.array([9.0, 8.0])
x = np.linalg.solve(A, y)                     # solves A x = y, better than inv(A) @ y
print(x, np.allclose(A @ x, y), np.linalg.inv(A).round(2).tolist(), round(np.linalg.det(A), 2))
vals, vecs = np.linalg.eigh(A)                # eigh: for symmetric matrices, real results
print(vals.round(3))
g = np.random.default_rng(1)
X = g.normal(size=(100, 2)) @ g.normal(size=(2, 5)) + 0.05 * g.normal(size=(100, 5))   # 2 real patterns + noise
U, s, Vt = np.linalg.svd(X, full_matrices=False)
print(U.shape, s.round(1), Vt.shape)
X2 = (U[:, :2] * s[:2]) @ Vt[:2]               # best rank-2 copy of X
print(round(np.linalg.norm(X - X2) / np.linalg.norm(X), 3))
Q = np.random.default_rng(2).normal(size=(8, 4, 16))   # (batch, tokens, dim)
K = np.random.default_rng(3).normal(size=(8, 4, 16))
scores = np.einsum('btd,bsd->bts', Q, K)                # every token pair, per batch item
print(scores.shape, np.allclose(scores, Q @ K.transpose(0, 2, 1)))
Xd = np.column_stack([np.ones(5), np.arange(5)]); yd = 2 + 3 * np.arange(5)
coef, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
print(coef.round(3))

# practice: solutions (each runs on its own)
${PY_PRACTICE}`;

// ---------------------------------------------------------------- snippets + real outputs
const PY_ARR = `nums = [1, 2, 3]
print(nums * 2)
a = np.array([1, 2, 3])
print(a * 2)
print(np.array([1, 2.5, 3]))
print(np.array([1, "two", 3]))
print(type(a), a.size)`;
const OUT_ARR = `[1, 2, 3, 1, 2, 3]
[2 4 6]
[1.  2.5 3. ]
['1' 'two' '3']
<class 'numpy.ndarray'> 3`;

const PY_DTYPE = `a = np.array([1, 2, 3])
print(a.dtype)
w = np.array([0.1, 0.2, 0.3])
print(w.dtype, w.itemsize)
w32 = w.astype(np.float32)
print(w32.dtype, w32.itemsize)
print(np.float64(1/3), np.float32(1/3))
E = np.zeros((1_000_000, 768),
             dtype=np.float32)
print(E.nbytes / 1e9, "GB")`;
const OUT_DTYPE = `int64
float64 8
float32 4
0.3333333333333333 0.33333334
3.072 GB`;

const PY_SHAPE = `x = np.arange(12)
print(x, x.shape, x.ndim)
X = x.reshape(3, 4)
print(X)
print(X.shape, X.ndim, X.size)
print(x.reshape(-1, 6).shape)
print(x.reshape(2, 2, -1).shape)`;
const OUT_SHAPE = `[ 0  1  2  3  4  5  6  7  8  9 10 11] (12,) 1
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]
(3, 4) 2 12
(2, 6)
(2, 2, 3)`;

const PY_AXIS = `X = np.array([[1, 0, 3, 2],
              [4, 2, 0, 1],
              [0, 5, 1, 2]])
print(X.sum())
print(X.sum(axis=0))
print(X.sum(axis=1))
print(X.mean(axis=0))
print(X.max(axis=1))`;
const OUT_AXIS = `21
[5 7 4 5]
[6 7 8]
[1.66666667 2.33333333 1.33333333 1.66666667]
[3 4 5]`;

const PY_INDEX = `print(X[2, 1])
print(X[0])
print(X[:, 1])
print(X[0:2, 1:3])
print(X[-1, -1])`;
const OUT_INDEX = `5
[1 0 3 2]
[0 2 5]
[[0 3]
 [2 0]]
2`;

const PY_VIEW = `a = np.arange(6)
s = a[1:4]                 # slice: a view
s[0] = 99
print(a)
print(np.shares_memory(a, s))
f = a[[1, 2]]              # fancy index: a copy
f[0] = -1
print(a)
c = a[1:4].copy()          # ask for a copy
c[0] = 0
print(a[1], c[0])
M = a.reshape(2, 3)        # reshape: usually a view
M[0, 0] = 7
print(a[0], M.base is a)
print(M.T.flags["C_CONTIGUOUS"], np.ascontiguousarray(M.T).flags["C_CONTIGUOUS"])`;
const OUT_VIEW = `[ 0 99  2  3  4  5]
True
[ 0 99  2  3  4  5]
99 0
7 True
False True`;

const PY_MASK = `probs = np.array([0.92, 0.41, 0.77, 0.15, 0.68])
mask = probs > 0.5
print(mask)
print(probs[mask])
print(mask.sum())
labels = np.array(["pos", "neg", "pos", "neg", "pos"])
print(labels[probs < 0.5])
probs[probs < 0.5] = 0
print(probs)`;
const OUT_MASK = `[ True False  True False  True]
[0.92 0.77 0.68]
3
['neg' 'neg']
[0.92 0.   0.77 0.   0.68]`;

const PY_SORT = `A = np.array([[1, 2], [3, 4]])
B = np.array([[10, 20], [30, 40]])
print(A * B)               # entry by entry
print(A @ B)               # matrix product
print(np.concatenate([A, B]).shape, np.concatenate([A, B], axis=1).shape)
print(np.stack([A, B]).shape)
scores = np.array([0.3, 0.9, 0.1, 0.7, 0.5])
order = np.argsort(scores)[::-1]
print(order, scores[order])
top2 = np.argpartition(scores, -2)[-2:]
print(sorted(top2.tolist()))
print(np.where(scores > 0.4, "keep", "drop"))
print(np.where(scores > 0.4)[0])
vals, counts = np.unique(["cat", "dog", "cat", "cat"], return_counts=True)
print(vals, counts)`;
const OUT_SORT = `[[ 10  40]
 [ 90 160]]
[[ 70 100]
 [150 220]]
(4, 2) (2, 4)
(2, 2, 2)
[1 3 4 0 2] [0.9 0.7 0.5 0.3 0.1]
[1, 3]
['drop' 'keep' 'drop' 'keep' 'keep']
[1 3 4]
['cat' 'dog'] [3 1]`;

const PY_BCAST = `col = np.array([[0], [10], [20]])   # (3, 1)
row = np.array([1, 2, 3])           # (3,)
grid = col + row
print(grid)
print(grid.shape)
print((X - X.mean(axis=0)).round(2))`;
const OUT_BCAST = `[[ 1  2  3]
 [11 12 13]
 [21 22 23]]
(3, 3)
[[-0.67 -2.33  1.67  0.33]
 [ 2.33 -0.33 -1.33 -0.67]
 [-1.67  2.67 -0.33  0.33]]`;

const PY_TIME = `import time
n = 1_000_000
xs = list(range(n))
big = np.arange(n)

t = time.perf_counter()
total = 0
for x in xs:
    total += x * x
t_loop = time.perf_counter() - t

t = time.perf_counter()
total_np = (big * big).sum()
t_np = time.perf_counter() - t

print(total, total_np)
print(f"loop:  {t_loop*1000:.1f} ms")
print(f"numpy: {t_np*1000:.1f} ms")
print(f"{t_loop / t_np:.0f}x faster")`;
const OUT_TIME = `333332833333500000 333332833333500000
loop:  170.7 ms
numpy: 7.1 ms
24x faster`;

const PY_RAND = `rng = np.random.default_rng(42)
print(rng.random(3))
rng = np.random.default_rng(42)
print(rng.random(3))
print(rng.integers(1, 7, size=5))
W = rng.normal(0, 0.1, size=(2, 3))
print(W.round(3))
idx = rng.permutation(6)
print(idx, idx[:4], idx[4:])`;
const OUT_RAND = `[0.77395605 0.43887844 0.85859792]
[0.77395605 0.43887844 0.85859792]
[1 5 2 1 4]
[[ 0.013 -0.032 -0.002]
 [-0.085  0.088  0.078]]
[0 3 4 2 1 5] [0 3 4 2] [1 5]`;

const PY_FLOAT = `print(0.1 + 0.2 == 0.3)
print(np.isclose(0.1 + 0.2, 0.3))
x = np.array([1.0, np.nan, 3.0])
print(x.mean(), np.nanmean(x))
print(np.nan == np.nan, np.isnan(x))
print(np.array([127], dtype=np.int8) + 1)
print(int(np.float32(16_777_217)), int(np.float64(16_777_217)))
with np.errstate(divide="ignore", over="ignore"):
    print(np.log(np.array([1.0, 0.0])))
    print(np.exp(np.float32(100)))
p = np.array([0.9, 0.0])
print(-np.log(np.clip(p, 1e-7, 1)).round(3))`;
const OUT_FLOAT = `False
True
nan 2.0
False [False  True False]
[-128]
16777216 16777217
[  0. -inf]
inf
[ 0.105 16.118]`;

const PY_SIM = `n = np.linalg.norm(E, axis=1, keepdims=True)
print(n.shape, n.ravel().round(3))
U = E / n
print(np.linalg.norm(U, axis=1).round(3))
S = U @ U.T
print(S.shape)
print(S.round(2))
np.fill_diagonal(S, -1)    # skip "itself"
print(S.argmax(axis=1))`;
const OUT_SIM = `(4, 1) [0.99  0.964 0.927 0.831]
[1. 1. 1. 1.]
(4, 4)
[[1.   0.98 0.28 0.36]
 [0.98 1.   0.4  0.46]
 [0.28 0.4  1.   0.99]
 [0.36 0.46 0.99 1.  ]]
[1 0 3 2]`;

const PY_SOFT = `logits = np.array([[2.0, 1.0, 0.1],
                   [0.5, 0.5, 3.0]])
z = logits - logits.max(axis=1, keepdims=True)
e = np.exp(z)
p = e / e.sum(axis=1, keepdims=True)
print(z)
print(p.round(3))
print(p.sum(axis=1))
print(p.argmax(axis=1))`;
const OUT_SOFT = `[[ 0.  -1.  -1.9]
 [-2.5 -2.5  0. ]]
[[0.659 0.242 0.099]
 [0.071 0.071 0.859]]
[1. 1.]
[0 2]`;

// ---------------------------------------------------------------- interview and practice
// toolkit steps added Dec 2026 (NumPy 2.5.5, Python 3.13)
const PY_MAKE = String.raw`import os
z = np.zeros((2, 3))              # float64 zeros
o = np.ones(3, dtype=np.int32)
f = np.full((2, 2), -1.0)
print(z.shape, o, f.tolist())
print(np.zeros_like(f).tolist(), np.eye(3, dtype=int).diagonal())
print(np.arange(0, 1, 0.25))      # step size: end is left out
print(np.linspace(0, 1, 5))       # count: end is included
print(len(np.arange(0, 1, 0.1)), len(np.arange(0, 1.1, 0.1)))   # float steps: count the results
E = np.random.default_rng(0).normal(size=(1000, 384)).astype(np.float32)
np.save("emb.npy", E)
np.savez_compressed("data.npz", X=E, ids=np.arange(1000))
back = np.load("emb.npy"); d = np.load("data.npz")
print(back.shape, back.dtype, np.array_equal(back, E), d.files)
print(os.path.getsize("emb.npy") // 1024, "KB npy")`;
const OUT_MAKE = String.raw`(2, 3) [1 1 1] [[-1.0, -1.0], [-1.0, -1.0]]
[[0.0, 0.0], [0.0, 0.0]] [1 1 1]
[0.   0.25 0.5  0.75]
[0.   0.25 0.5  0.75 1.  ]
10 11
(1000, 384) float32 True ['X', 'ids']
1500 KB npy`;
const PY_RESHAPE = String.raw`v = np.array([1, 2, 3])
print(v[:, np.newaxis].shape, v[np.newaxis, :].shape, np.expand_dims(v, 0).shape)
batch = np.zeros((1, 28, 28, 1))
print(np.squeeze(batch).shape, batch.squeeze(axis=0).shape)
img = np.arange(24).reshape(2, 3, 4)          # (channels, height, width)
print(img.transpose(1, 2, 0).shape, np.moveaxis(img, 0, -1).shape)
M = np.array([[1, 2], [3, 4]])
r = M.ravel(); r[0] = 99; print(M[0, 0])      # ravel: a view when it can
f = M.flatten(); f[0] = -1; print(M[0, 0])    # flatten: always a copy
a, b = np.array([1, 2]), np.array([3, 4])
print(np.vstack([a, b]).shape, np.hstack([a, b]), np.column_stack([a, b]).tolist())
print([p.tolist() for p in np.array_split(np.arange(7), 3)])
print(np.tile([0, 1], 3), np.repeat([0, 1], 3))
print(np.pad([5, 6, 7], (2, 0), constant_values=0))    # left-pad a token sequence`;
const OUT_RESHAPE = String.raw`(3, 1) (1, 3) (1, 3)
(28, 28) (28, 28, 1)
(3, 4, 2) (3, 4, 2)
99
99
(2, 2) [1 2 3 4] [[1, 3], [2, 4]]
[[0, 1, 2], [3, 4], [5, 6]]
[0 1 0 1 0 1] [0 0 0 1 1 1]
[0 0 5 6 7]`;
const PY_STATS = String.raw`lat = np.array([120, 95, 101, 3000, 110, 99, 130, 105])   # request latencies in ms
print(lat.mean(), np.median(lat), np.percentile(lat, [50, 95, 99]))
sales = np.array([10, 12, 9, 15])
print(np.cumsum(sales), np.diff(sales))
probs = np.array([0.2, 0.9, 0.55, 0.7])
print((probs > 0.5).any(), (probs > 0.1).all(), np.count_nonzero(probs > 0.5))
print(np.logical_and(probs > 0.5, probs < 0.8))
age = np.array([15, 34, 67, 22, 45])
group = np.select([age < 18, age < 60], ['child', 'adult'], default='senior')
print(group)
print(np.digitize(age, [18, 30, 60]), np.bincount(np.digitize(age, [18, 30, 60])))
counts, edges = np.histogram(lat, bins=[0, 100, 200, 5000])
print(counts, edges)
h = np.array([150, 160, 170, 180]); w = np.array([50, 58, 69, 80])
print(np.corrcoef(h, w)[0, 1].round(3), np.cov(h, w)[0, 1].round(1))`;
const OUT_STATS = String.raw`470.0 107.5 [ 107.5 1995.5 2799.1]
[10 22 31 46] [ 2 -3  6]
True True 3
[False False  True  True]
['child' 'adult' 'senior' 'adult' 'adult']
[0 2 3 1 2] [1 1 2 1]
[2 5 1] [   0  100  200 5000]
0.997 168.3`;
const PY_LINALG = String.raw`a, b = np.array([1, 2, 3]), np.array([4, 5, 6])
print(np.dot(a, b), a @ b, np.outer(a, b).shape)
A = np.array([[3.0, 1.0], [1.0, 2.0]]); y = np.array([9.0, 8.0])
x = np.linalg.solve(A, y)                     # solves A x = y, better than inv(A) @ y
print(x, np.allclose(A @ x, y), np.linalg.inv(A).round(2).tolist(), round(np.linalg.det(A), 2))
vals, vecs = np.linalg.eigh(A)                # eigh: for symmetric matrices, real results
print(vals.round(3))
g = np.random.default_rng(1)
X = g.normal(size=(100, 2)) @ g.normal(size=(2, 5)) + 0.05 * g.normal(size=(100, 5))   # 2 real patterns + noise
U, s, Vt = np.linalg.svd(X, full_matrices=False)
print(U.shape, s.round(1), Vt.shape)
X2 = (U[:, :2] * s[:2]) @ Vt[:2]               # best rank-2 copy of X
print(round(np.linalg.norm(X - X2) / np.linalg.norm(X), 3))
Q = np.random.default_rng(2).normal(size=(8, 4, 16))   # (batch, tokens, dim)
K = np.random.default_rng(3).normal(size=(8, 4, 16))
scores = np.einsum('btd,bsd->bts', Q, K)                # every token pair, per batch item
print(scores.shape, np.allclose(scores, Q @ K.transpose(0, 2, 1)))
Xd = np.column_stack([np.ones(5), np.arange(5)]); yd = 2 + 3 * np.arange(5)
coef, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
print(coef.round(3))`;
const OUT_LINALG = String.raw`32 32 (3, 3)
[2. 3.] True [[0.4, -0.2], [-0.2, 0.6]] 5.0
[1.382 3.618]
(100, 5) [35.  14.2  0.6  0.5  0.5] (5, 5)
0.023
(8, 4, 4) True
[2. 3.]`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const NP_QA = [
  card('1. Why is a NumPy array faster than a Python list?', 'An array stores numbers of one dtype packed side by side, and its loops run in compiled C. A list stores pointers to separate Python objects and loops in Python. Summing a million squares: 170.7 ms with a loop, 7.1 ms with NumPy (steps 1 and 10).'),
  card('2. What are shape, ndim and size?', 'shape is the length along each axis, (3, 4); ndim is how many axes, 2; size is the total count, 12. reshape keeps the size the same, and −1 means “work this one out” (step 3).'),
  card('3. What does axis=0 mean?', 'It is the axis that gets squashed: for a (3, 4) table, sum(axis=0) adds down the rows and gives one result per column, [5 7 4 5]; axis=1 gives one per row, [6 7 8] (step 4).'),
  card('4. Explain the broadcasting rules.', 'Line the shapes up from the right. Each pair of sizes must be equal, or one of them must be 1 (a missing size counts as 1); the size 1 is stretched to fit. (3, 1) + (3,) → (3, 3). (3, 4) + (3,) fails because 4 and 3 differ (step 9).'),
  card('5. View or copy?', 'Slices and usually reshape give views that share memory, so editing them edits the original; fancy indexing and masks give copies. a[1:4] changed a; a[[1, 2]] did not. Call .copy() when you need your own data (step 6).'),
  card('6. What is the difference between * and @?', '* multiplies entry by entry and needs broadcastable shapes; @ is the matrix product and needs the inner sizes to match, (n, k) @ (k, m) → (n, m). For [[1, 2], [3, 4]] and [[10, 20], [30, 40]] the first entry is 10 with * and 70 with @ (step 8).'),
  card('7. How do you get the top k items?', 'np.argsort(scores)[::-1][:k] sorts everything, best first. np.argpartition(scores, -k)[-k:] finds the top k without a full sort, which is faster for millions of scores, then sort just those k (step 8, practice 4).'),
  card('8. Why subtract the max in softmax?', 'exp of a large logit overflows to inf, and inf / inf is NaN. Subtracting each row’s max makes the largest exponent exp(0) = 1 and leaves the probabilities unchanged (steps 12 and 14).'),
  card('9. How do you handle NaN, and why does 0.1 + 0.2 != 0.3?', 'Decimals are stored approximately, so compare with np.isclose. NaN spreads through sums and means and is not equal to itself: find it with np.isnan and use np.nanmean or fill it before training (step 12).'),
  card('10. How would you compute every pairwise distance without a loop?', 'Add a size-1 axis to each side so they broadcast: P[:, None, :] − C[None, :, :] has shape (3, 2, 2); square, sum over the last axis and take the root → a (3, 2) distance table. This is the inner loop of k-means and nearest-neighbour search (practice 3).'),
  card('11. arange or linspace?', 'arange(start, stop, step) counts by a step and leaves out the end; linspace(start, stop, n) gives exactly n points including the end. With float steps arange can give one more value than you expect, arange(0, 1.1, 0.1) gave 11, so use linspace for a fixed count (step 15).'),
  card('12. What do newaxis, squeeze and transpose do?', 'newaxis adds a size-1 axis, (3,) → (3, 1); squeeze removes size-1 axes, (1, 28, 28, 1) → (28, 28); transpose reorders axes, channels-first (3, 224, 224) → channels-last with transpose(1, 2, 0). ravel returns a view when it can, flatten always copies (step 16).'),
  card('13. Mean or median for latency?', 'Median and percentiles. One 3,000 ms request pushed the mean to 470 ms while the median stayed 107.5 and p95 was 1995.5. Report p50, p95 and p99 for skewed data (step 17).'),
  card('14. Why use np.linalg.solve instead of the inverse?', 'solve finds x in A x = y directly, with fewer operations and less rounding error; building inv(A) first is slower and less stable, and fails sooner for near-singular matrices. For least squares on non-square data use lstsq (step 18).'),
];

const NP_PRACTICE_CARDS = [
  card('1. Standardise columns', 'X = [[1, 200], [2, 300], [3, 400]]. Scale each column to mean 0 and standard deviation 1 in one line, then check the new means and stds.'),
  card('2. One-hot labels', 'Turn the labels [2, 0, 1, 2] into a one-hot table with 3 classes using np.eye, then turn the table back into labels.'),
  card('3. Pairwise distances', 'Points [[0, 0], [3, 4], [6, 8]] and centres [[0, 0], [6, 8]]. Use broadcasting to get every point-to-centre distance, then each point’s nearest centre.'),
  card('4. Top 3', 'From scores [0.2, 0.95, 0.4, 0.88, 0.1, 0.67], find the positions of the top 3, best first, and their scores.'),
  card('5. Moving average', 'Average [10, 20, 30, 40, 50] over every window of 3 days without a Python loop, once with np.cumsum and once with np.convolve.'),
  card('6. Latency percentiles', 'Latencies [120, 95, 101, 3000, 110, 99, 130, 105, 98, 140] ms. Find p50, p95 and p99 with one call.'),
  card('7. Solve a system', 'Solve 2x + y = 5 and x + 3y = 10 with np.linalg.solve.'),
  card('8. Score buckets', 'Label the scores [0.1, 0.5, 0.9, 0.65, 0.2, 0.95] as low (under 0.3), mid (under 0.7) or high with np.select, then count each label.'),
  card('9. Say it out loud', 'Explain to a junior developer, with shapes, why (3, 1) + (3,) works but (3, 4) + (3,) fails, and how you would fix the second one.', 'keep'),
];

// ---------------------------------------------------------------- data
const X = [[1, 0, 3, 2], [4, 2, 0, 1], [0, 5, 1, 2]];
const colSums = X[0].map((_, j) => X.reduce((s, r) => s + r[j], 0)); // [5, 7, 4, 5]
const rowSums = X.map((r) => r.reduce((s, v) => s + v, 0)); // [6, 7, 8]
const COLS4 = ['col 0', 'col 1', 'col 2', 'col 3'];
const rowName = (i: number) => `row ${i}`;
const probs = [0.92, 0.41, 0.77, 0.15, 0.68];
const labels = ['pos', 'neg', 'pos', 'neg', 'pos'];
const bcCol = [0, 10, 20];
const bcRow = [1, 2, 3];
const WORDS = ['cat', 'kitten', 'car', 'truck'];
const E = [[0.9, 0.4, 0.1], [0.8, 0.5, 0.2], [0.1, 0.2, 0.9], [0.2, 0.1, 0.8]];
/** U = E / row length, as NumPy printed it with .round(2). */
const U = [[0.91, 0.4, 0.1], [0.83, 0.52, 0.21], [0.11, 0.22, 0.97], [0.24, 0.12, 0.96]];
/** S = U @ U.T, as NumPy printed it with .round(2). */
const S = [[1, 0.98, 0.28, 0.36], [0.98, 1, 0.4, 0.46], [0.28, 0.4, 1, 0.99], [0.36, 0.46, 0.99, 1]];
const BEST = [1, 0, 3, 2];
const CLASSES = ['cat', 'dog', 'bird'];
const LOGITS = [[2.0, 1.0, 0.1], [0.5, 0.5, 3.0]];
/** z, exp(z) and p for each example, from the real run (rounded to 3). */
const Z = [['0.0', '−1.0', '−1.9'], ['−2.5', '−2.5', '0.0']];
const EXP = [['1.0', '0.368', '0.15'], ['0.082', '0.082', '1.0']];
const EXP_SUM = ['1.517', '1.164'];
const P = [['0.659', '0.242', '0.099'], ['0.071', '0.071', '0.859']];
const f2 = (v: number) => (Number.isInteger(v) ? `${v}.` : String(v));
const simTone = (v: number, i: number, j: number): Tone => (i === j ? '' : v >= 0.9 ? 'keep' : '');

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '03-numpy',
  code,
  factsTitle: 'Arrays and shapes',
  factsFoot: 'Check .shape first: most NumPy bugs are a shape you did not expect.',
  steps: [
  {
    label: 'Array vs list',
    title: 'An array is not a Python list',
    kind: 'Concept',
    body: [
      'A Python <strong>list</strong> can hold anything: numbers, text, other lists, all mixed. A NumPy <strong>array</strong> (<code>np.array</code>) holds numbers of <strong>one type</strong>, packed side by side in memory, and its size is fixed when it is made.',
      'That strictness buys speed and maths. <code>nums * 2</code> on a list <em>repeats</em> the list. <code>a * 2</code> on an array <em>doubles every number</em>, with no loop.',
      'Mix types and NumPy picks one type that fits them all: <code>[1, 2.5, 3]</code> becomes all decimals, and adding one word turns every entry into text. <code>a.size</code> is how many entries the array holds.',
    ],
    example: { title: 'Same numbers, two containers', steps: [
      'List: <code>[1, 2, 3] * 2</code> → <strong>[1, 2, 3, 1, 2, 3]</strong>: six items, the list written twice.',
      'Array: <code>np.array([1, 2, 3]) * 2</code> → <strong>[2 4 6]</strong>: each entry times 2.',
      '<code>np.array([1, 2.5, 3])</code> → <code>[1.  2.5 3. ]</code>: 1 and 3 became 1.0 and 3.0 so all three share one type.',
      'NumPy prints arrays with spaces and no commas; that is how you tell them apart from lists in output.',
    ] },
    note: { title: 'In AI', text: 'Every AI library takes arrays, not lists: pandas columns, scikit-learn inputs, images, embeddings. PyTorch tensors are the same idea and convert to and from NumPy arrays.' },
    plain: [
      { term: 'NumPy (np)', means: 'The Python library for fast number arrays; it is imported as np by habit.', everyday: 'A calculator that works on a whole column of a spreadsheet at once.', ai: 'pandas, scikit-learn and PyTorch are all built on it or copy its style.' },
      { term: 'array (ndarray)', means: 'A block of numbers that all share one type and sit side by side in memory; its size is fixed.', everyday: 'An egg box: every slot is the same size and holds one egg, no shoes.', ai: 'A batch of images, a table of features and an embedding are all arrays.' },
      { term: 'element-wise', means: 'An operation applied to every entry on its own: a * 2 doubles each number.', everyday: 'Adding 10% to every price on the shelf, one sticker each.', ai: 'Activation functions like ReLU are applied element-wise to a layer’s output.' },
      { term: 'size', means: 'How many entries an array holds in total.', everyday: 'An egg box of 2 rows × 6 holds 12 eggs.', ai: 'A layer’s weight count is the size of its weight array.' },
    ],
    lines: span(code, '# array vs list', 'a * 2'),
    facts: [
      { label: 'list * 2', value: '[1, 2, 3, 1, 2, 3]', hint: 'repeats' },
      { label: 'array * 2', value: '[2 4 6]', hint: 'every entry', hot: true },
      { label: 'Types inside', value: 'one' },
      { label: 'a.size', value: '3' },
    ],
    view: () => row(
      col(
        cells({ title: 'nums', sub: 'Python list · any types', items: [1, "'two'", 3.5, '[4]'], tone: (i) => (i === 0 ? '' : 'a'),
          caption: 'Each box can hold a different kind of thing.' }),
        cells({ title: 'a', sub: 'NumPy array · int64 · fixed size', items: [1, 2, 3], tone: () => 'b' }),
        arrow('a * 2', true),
        cells({ title: 'a * 2', sub: 'every entry doubled', items: [2, 4, 6], tone: () => 'keep' }),
      ),
      col(
        codeBox(PY_ARR, 'python', 'array.py'),
        output(OUT_ARR, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'dtype',
    title: 'dtype: the one type every entry shares',
    kind: 'Concept',
    body: [
      'Every array has a <strong>dtype</strong> (data type): the kind of number in every slot. Whole numbers default to <code>int64</code>, decimals to <code>float64</code>. The number at the end is the size in <strong>bits</strong>; divide by 8 for <strong>bytes</strong>, which <code>.itemsize</code> shows.',
      '<code>float32</code> uses half the memory of <code>float64</code> but keeps only about 7 correct digits instead of about 16: <code>1/3</code> prints as <code>0.33333334</code>. For model weights and embeddings that is plenty, so AI code uses <code>float32</code> (or even 16-bit types on GPUs).',
      '<code>.astype(np.float32)</code> makes a converted copy. Check the dtype when numbers come out strange: text-typed or integer arrays are a common surprise.',
    ],
    example: { title: 'Memory for 1 million embeddings', steps: [
      'Each embedding has 768 numbers → 1,000,000 × 768 = 768,000,000 numbers.',
      'float32: 4 bytes each → 3,072,000,000 bytes = <strong>3.072 GB</strong> (NumPy prints exactly this).',
      'float64: 8 bytes each → twice as much, 6.144 GB.',
      'Same search quality for most uses, half the RAM: that is why float32 wins.',
    ] },
    note: { title: 'In AI', text: 'Models are trained in float32 or 16-bit types and often run in 8-bit or 4-bit (“quantised”) to fit on smaller GPUs. The dtype decides how much memory a model needs.' },
    plain: [
      { term: 'dtype', means: 'The type shared by every entry of an array, like int64 or float32.', everyday: 'A box of only AA batteries: you know the size of every slot.', ai: 'Model weights are usually float32; labels and token ids are ints.' },
      { term: 'bit / byte', means: 'A bit is one 0-or-1; a byte is 8 bits. int64 uses 64 bits = 8 bytes per number.', everyday: 'A byte is like one letter on a page; 8 bytes is a short word.', ai: 'Model size in GB = number of weights × bytes per weight.' },
      { term: 'int64 / float64 / float32', means: 'int = whole numbers; float = numbers with decimals. 64 or 32 is the size in bits.', everyday: 'float64 is a ruler with 16 digits of detail; float32 has 7.', ai: 'float32 halves memory with almost no loss, so it is the AI default.' },
      { term: 'astype', means: 'Makes a copy of the array with a new dtype.', everyday: 'Pouring the same juice into smaller bottles.', ai: 'Converting data to float32 before it goes into a model.' },
    ],
    lines: span(code, '# dtype', 'w32 = w.astype'),
    facts: [
      { label: 'a.dtype', value: 'int64' },
      { label: 'float64', value: '8 bytes' },
      { label: 'float32', value: '4 bytes', hint: 'AI default', hot: true },
      { label: '1M × 768 float32', value: '3.072 GB' },
    ],
    view: () => row(
      col(
        table({ title: 'common dtypes', cols: ['dtype', 'bytes', 'holds', 'typical use'], wave: true,
          rows: [
            ['bool', 1, 'True / False', 'masks'],
            ['int64', 8, 'whole numbers', 'ids, counts, labels'],
            ['float64', 8, '≈ 16 digits', 'NumPy default'],
            ['float32', 4, '≈ 7 digits', 'weights, embeddings'],
            ['float16', 2, '≈ 3 digits', 'big models on GPU'],
          ],
          rowTone: (i) => (i === 3 ? 'keep' : '') }),
        callout('1,000,000 × 768 numbers × <strong>4 bytes</strong> = 3.072 GB · with 8 bytes: 6.144 GB', 'keep'),
      ),
      col(
        codeBox(PY_DTYPE, 'python', 'dtype.py'),
        output(OUT_DTYPE, { title: 'Output', tone: (i) => (i === 2 || i === 4 ? 'keep' : i === 3 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Shape',
    title: 'shape, ndim and reshape',
    kind: 'Concept',
    body: [
      '<code>np.arange(12)</code> makes the numbers 0 to 11 in one line. Its <strong>shape</strong> is <code>(12,)</code> and its <strong>ndim</strong> (number of dimensions, or <strong>axes</strong>) is 1.',
      '<code>reshape(3, 4)</code> lays the same 12 numbers out as 3 rows of 4, filling row by row. Nothing is copied or changed, only the way the numbers are read. The new shape must hold exactly the same count: 3 × 4 = 12.',
      'Write <code>-1</code> for one size and NumPy works it out: <code>reshape(-1, 6)</code> means “rows of 6, as many rows as needed” → 12 / 6 = 2 rows.',
    ],
    example: { steps: [
      '<code>x.shape</code> → (12,): one axis, 12 numbers.',
      '<code>x.reshape(3, 4)</code> → row 0 is 0–3, row 1 is 4–7, row 2 is 8–11.',
      '<code>reshape(-1, 6)</code>: 12 / 6 = 2 → shape <strong>(2, 6)</strong>.',
      '<code>reshape(2, 2, -1)</code>: 12 / (2 × 2) = 3 → shape <strong>(2, 2, 3)</strong>, a 3D array.',
      '<code>reshape(5, -1)</code> would fail: 12 does not split into 5 equal rows.',
    ] },
    note: { title: 'In AI', text: 'A batch of 32 colour images of 28×28 pixels has shape (32, 28, 28, 3). Flattening each image for a simple model is X.reshape(32, -1) → (32, 2352).' },
    plain: [
      { term: 'shape', means: 'The size along each axis, rows first: (3, 4) is 3 rows of 4.', everyday: 'A chocolate bar of 3 rows × 4 squares.', ai: 'Model layers check input shapes; a wrong shape is the most common error.' },
      { term: 'ndim / axis', means: 'An axis is one direction you can count along; ndim is how many there are.', everyday: 'A list has 1 axis, a spreadsheet 2, a stack of spreadsheets 3.', ai: 'Images are 3D (height, width, colour); a batch of them is 4D.' },
      { term: 'reshape and -1', means: 'reshape reads the same numbers in a new layout; -1 means “work this size out for me”.', everyday: '12 eggs as 3 × 4 or 2 × 6: same eggs, different box.', ai: 'X.reshape(len(X), -1) flattens every image into one row.' },
      { term: 'np.arange(n)', means: 'Makes the whole numbers 0, 1, …, n − 1 as an array.', everyday: 'Numbering 12 seats from 0 to 11.', ai: 'Used for positions of tokens and for row indexes.' },
    ],
    lines: span(code, '# shape, ndim', 'x.reshape(-1, 6)'),
    facts: [
      { label: 'x.shape', value: '(12,)', hint: 'ndim 1' },
      { label: 'X.shape', value: '(3, 4)', hint: 'ndim 2', hot: true },
      { label: 'reshape(-1, 6)', value: '(2, 6)' },
      { label: 'Rule', value: 'same size: 12' },
    ],
    view: () => col(
      row(cells({ title: 'x = np.arange(12)', sub: 'shape (12,) · ndim 1', items: Array.from({ length: 12 }, (_, i) => i), small: true,
        tone: (i) => (i < 4 ? 'a' : i < 8 ? 'b' : 'keep'), gapAfter: [3, 7] })),
      row(
        table({ title: 'x.reshape(3, 4)', sub: 'shape (3, 4) · ndim 2', cols: COLS4, lead: rowName, wave: true,
          rows: [0, 1, 2].map((i) => [0, 1, 2, 3].map((j) => i * 4 + j)),
          rowTone: (i) => (i === 0 ? 'a' : i === 1 ? 'b' : 'keep') }),
        table({ title: 'x.reshape(-1, 6)', sub: 'shape (2, 6)', cols: ['0', '1', '2', '3', '4', '5'], lead: rowName, wave: true,
          rows: [0, 1].map((i) => [0, 1, 2, 3, 4, 5].map((j) => i * 6 + j)),
          cellTone: (i, j) => { const v = i * 6 + j; return v < 4 ? 'a' : v < 8 ? 'b' : 'keep'; } }),
        callout('Same 12 numbers, same order<br>(colours): only the layout changes.'),
      ),
      row(
        codeBox(PY_SHAPE, 'python', 'shape.py'),
        output(OUT_SHAPE, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Axis',
    title: 'axis: which way you squash',
    kind: 'Concept',
    body: [
      'Take a small dataset <code>X</code>: 3 rows (examples) and 4 columns (features). <code>X.sum()</code> adds all 12 numbers. Pass an <strong>axis</strong> and NumPy adds along one direction only.',
      '<code>axis=0</code> runs <strong>down</strong> the rows: it squashes the rows away and leaves <strong>one number per column</strong> (the green row under the grid, marked axis=0 ↓). <code>axis=1</code> runs <strong>across</strong> the columns and leaves <strong>one number per row</strong> (the green column on the right, marked axis=1 →).',
      'Easy rule: the axis you name is the one that <em>disappears</em>. Shape (3, 4) with axis=0 → (4,); with axis=1 → (3,). <code>mean</code>, <code>max</code>, <code>min</code> and <code>argmax</code> take an axis the same way.',
    ],
    example: { steps: [
      'axis=0, column 1: 0 + 2 + 5 = <strong>7</strong>. All columns: [5 7 4 5].',
      'axis=1, row 2: 0 + 5 + 1 + 2 = <strong>8</strong>. All rows: [6 7 8].',
      'Both give the same grand total: 5 + 7 + 4 + 5 = 6 + 7 + 8 = 21 = <code>X.sum()</code>.',
      '<code>X.mean(axis=0)</code>: column 0 is (1 + 4 + 0) / 3 = 1.67, the average of feature 0.',
    ] },
    note: { title: 'In AI', text: 'X.mean(axis=0) is the average of each feature over all examples, the first step of scaling data. In a batch of model scores, argmax(axis=1) picks the best class for each example.' },
    plain: [
      { term: 'axis=0', means: 'Work down the rows; one result per column.', everyday: 'A teacher averaging each test over all pupils.', ai: 'The mean of each feature over the whole dataset.' },
      { term: 'axis=1', means: 'Work across the columns; one result per row.', everyday: 'Adding up each pupil’s marks into one total.', ai: 'One score or one predicted class per example in a batch.' },
      { term: 'sum / mean / max', means: 'Squash many numbers into one: total, average, largest.', everyday: 'Marks 1, 4, 0: sum 5, mean 1.67, max 4.', ai: 'Losses are a mean over a batch; pooling takes a max or mean.' },
    ],
    lines: span(code, '# axis', 'X.sum(axis=1)'),
    facts: [
      { label: 'X.shape', value: '(3, 4)' },
      { label: 'sum(axis=0)', value: '[5 7 4 5]', hint: 'per column', hot: true },
      { label: 'sum(axis=1)', value: '[6 7 8]', hint: 'per row' },
      { label: 'sum()', value: '21' },
    ],
    view: () => row(
      col(
        table({ title: 'X', sub: '3 examples × 4 features', cols: COLS4, lead: (i) => (i < 3 ? rowName(i) : 'axis=0 ↓'), wave: true,
          rows: [...X, colSums], gapAfter: [2],
          rowTone: (i) => (i === 3 ? 'keep' : ''),
          cellTone: (i, j) => (j === 1 && i < 3 ? 'hot' : ''),
          check: { head: 'axis=1 →', cell: (i) => (i < 3 ? String(rowSums[i]) : '21'), tone: (i) => (i < 3 ? 'keep' : '') } }),
        callout('Blue: column 1 squashed down → <strong>7</strong>. Right column: each row squashed across.'),
      ),
      col(
        codeBox(PY_AXIS, 'python', 'axis.py'),
        output(OUT_AXIS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Indexing',
    title: 'Indexing and slicing a 2D array',
    kind: 'Step',
    body: [
      'One number: <code>X[row, column]</code>, both counted from 0. <code>X[2, 1]</code> is row 2, column 1 → 5. Negative numbers count from the end: <code>X[-1, -1]</code> is the bottom-right corner.',
      'A whole row: <code>X[0]</code>. A whole column: <code>X[:, 1]</code>, where <code>:</code> alone means “every row”.',
      'A <strong>slice</strong> <code>start:stop</code> takes a range and stops <em>before</em> <code>stop</code>. <code>X[0:2, 1:3]</code> is rows 0–1 and columns 1–2: a 2 × 2 block. A slice is a <strong>view</strong> of the same memory, so changing it changes <code>X</code> too; use <code>.copy()</code> when you need a separate one.',
    ],
    example: { steps: [
      '<code>X[2, 1]</code>: go to row 2 → [0, 5, 1, 2], take column 1 → <strong>5</strong>.',
      '<code>X[:, 1]</code>: column 1 of rows 0, 1, 2 → <strong>[0 2 5]</strong>.',
      '<code>X[0:2, 1:3]</code>: rows 0 and 1 (not 2), columns 1 and 2 (not 3) → <strong>[[0 3] [2 0]]</strong>.',
    ] },
    note: { title: 'In AI', text: 'X[:, j] takes one feature from every example; X[:32] takes the first batch of 32 rows; images are cropped with slices like img[10:50, 20:60].' },
    plain: [
      { term: 'X[i, j]', means: 'The entry at row i, column j, both counted from 0.', everyday: 'A cinema ticket: row 2, seat 1.', ai: 'Reading one feature of one example.' },
      { term: 'colon : and slice start:stop', means: 'start:stop takes positions start up to stop − 1; a lone : means all of them.', everyday: '“Seats 1 to 2 in rows 0 to 1”: the stop seat is not included.', ai: 'X[:32] is the first batch; X[:, 1:3] keeps two feature columns.' },
      { term: 'view vs copy', means: 'A slice shares memory with the original (a view); .copy() makes a separate array.', everyday: 'A window into the same room vs a photo of it.', ai: 'Editing a slice of your data by mistake changes the original data too.' },
    ],
    lines: span(code, '# indexing and slicing', 'X[0:2, 1:3]'),
    facts: [
      { label: 'X[2, 1]', value: '5', hot: true },
      { label: 'X[0]', value: '[1 0 3 2]' },
      { label: 'X[:, 1]', value: '[0 2 5]' },
      { label: 'X[0:2, 1:3]', value: '2 × 2 block' },
    ],
    view: () => col(
      row(
        table({ title: 'X[2, 1] and X[0]', cols: COLS4, lead: rowName, rows: X,
          cellTone: (i, j) => (i === 2 && j === 1 ? 'a' : i === 0 ? 'hot' : '') }),
        table({ title: 'X[:, 1]', cols: COLS4, lead: rowName, rows: X,
          cellTone: (_, j) => (j === 1 ? 'keep' : '') }),
        table({ title: 'X[0:2, 1:3]', cols: COLS4, lead: rowName, rows: X,
          cellTone: (i, j) => (i < 2 && j >= 1 && j < 3 ? 'b' : '') }),
      ),
      row(
        codeBox(PY_INDEX, 'python', 'index.py'),
        arrow('run'),
        output(OUT_INDEX, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 1 ? 'hot' : i === 2 ? 'keep' : i === 3 || i === 4 ? 'b' : '') }),
      ),
    ),
  },
  {
    label: 'Views & copies',
    title: 'Views and copies: when a change leaks back',
    kind: 'Concept',
    body: [
      'A <strong>slice</strong> such as <code>a[1:4]</code> does not copy anything. It is a <strong>view</strong>: a new window onto the same memory. Change the view and the original changes too: <code>s[0] = 99</code> turned <code>a</code> into [0 99 2 3 4 5], and <code>np.shares_memory(a, s)</code> says True.',
      '<strong>Fancy indexing</strong> (a list of positions, <code>a[[1, 2]]</code>) and boolean masks always make a <strong>copy</strong>: setting <code>f[0] = -1</code> left <code>a</code> alone. When you want your own data from a slice, call <code>.copy()</code>.',
      '<code>reshape</code> usually returns a view too, so <code>M[0, 0] = 7</code> changed <code>a[0]</code>, and <code>M.base is a</code> is True. A transpose is a view whose rows are no longer next to each other in memory (“not contiguous”); <code>np.ascontiguousarray</code> makes a tidy copy when a library needs one.',
    ],
    example: { steps: [
      'a = [0 1 2 3 4 5]; s = a[1:4] → a view of 1, 2, 3.',
      's[0] = 99 → a is now [0 <strong>99</strong> 2 3 4 5].',
      'f = a[[1, 2]]; f[0] = −1 → a is unchanged: fancy indexing copied.',
      'c = a[1:4].copy(); c[0] = 0 → a[1] is still 99, c[0] is 0.',
    ] },
    note: { title: 'In AI', text: 'Views make slicing a batch out of a huge dataset instant and free. The same bug bites in PyTorch: editing a slice of a tensor edits the original, and tensor.view() needs contiguous memory, so you meet .contiguous() and .clone() there.' },
    plain: [
      { term: 'view', means: 'A new array object that looks at the same memory as another array.', everyday: 'A second window onto the same garden: water the plants and both windows show it.', ai: 'batch = X[0:32] is a view, so making batches costs no memory.' },
      { term: 'copy', means: 'A new array with its own memory; changing it never touches the original.', everyday: 'A photocopy: scribbling on it leaves the original clean.', ai: 'Copy before you edit data in place, so the raw data stays as it was.' },
      { term: 'fancy indexing', means: 'Picking entries with a list or array of positions, like a[[0, 2, 4]].', everyday: 'Pulling chosen pages out of a binder in any order.', ai: 'X[idx] picks a shuffled batch of rows; it is always a copy.' },
      { term: 'contiguous', means: 'Stored as one unbroken block in row order.', everyday: 'Books on one shelf in order, versus scattered round the room.', ai: 'Some operations need contiguous memory; transposes usually are not.' },
    ],
    lines: span(code, '# views and copies', 'c = x[2:5].copy()'),
    facts: [
      { label: 'a[1:4]', value: 'view', hint: 'shares memory', hot: true },
      { label: 'a[[1, 2]]', value: 'copy' },
      { label: 'reshape', value: 'usually a view' },
      { label: '.copy()', value: 'own memory' },
    ],
    view: () => col(row(
      col(
        cells({ title: 'a after s[0] = 99', sub: 's = a[1:4] is a view', items: [0, 99, 2, 3, 4, 5], tone: (i) => (i === 1 ? 'drop' : i < 4 && i > 0 ? 'b' : '') }),
        table({ title: 'view or copy?', cols: ['write', 'gives', 'edit changes a?'], wave: true,
          rows: [['a[1:4]', 'view', 'yes'], ['a.reshape(2, 3)', 'view (usually)', 'yes'], ['a.T', 'view', 'yes'], ['a[[1, 2]]', 'copy', 'no'], ['a[a > 2]', 'copy', 'no'], ['a[1:4].copy()', 'copy', 'no']],
          rowTone: (i) => (i < 3 ? 'drop' : 'keep') }),
      ),
      col(
        codeBox(PY_VIEW, 'python', 'views.py'),
        output(OUT_VIEW, { title: 'Output', tone: (i) => (i === 0 || i === 1 ? 'drop' : i === 2 || i === 3 ? 'keep' : '') }),
      ),
    )),
  },
  {
    label: 'Masks',
    title: 'Boolean masks: filter without a loop',
    kind: 'Step',
    body: [
      'A comparison on an array runs on <strong>every entry</strong> and gives an array of <code>True</code> / <code>False</code>: a <strong>boolean mask</strong>. <code>probs > 0.5</code> marks which predictions are confident.',
      'Put the mask inside square brackets and only the <code>True</code> places are kept: <code>probs[mask]</code>. The mask works on any array of the same length, so <code>labels[probs &lt; 0.5]</code> picks the labels of the weak predictions.',
      'Because <code>True</code> counts as 1, <code>mask.sum()</code> counts the passes. A mask can also be assigned to: <code>probs[probs &lt; 0.5] = 0</code> sets every weak score to 0 in one line. Combine tests with <code>&amp;</code> (and) and <code>|</code> (or), each test in brackets.',
    ],
    example: { steps: [
      '0.92 > 0.5 → True, 0.41 → False, 0.77 → True, 0.15 → False, 0.68 → True.',
      'Keep the True places → <strong>[0.92 0.77 0.68]</strong>.',
      'Count: True + False + True + False + True = <strong>3</strong>.',
      'Labels where the score is below 0.5 (index 1 and 3) → [\'neg\' \'neg\'].',
    ] },
    note: { title: 'In AI', text: 'Masks remove bad rows (NaN, too short, low confidence), pick one class out of a dataset, and in transformers an attention mask hides padding tokens.' },
    plain: [
      { term: 'boolean mask', means: 'An array of True / False, one per entry, that says which ones to keep.', everyday: 'A stencil: paint only goes through the holes.', ai: 'Attention masks tell a transformer which tokens to ignore.' },
      { term: 'X[mask]', means: 'Indexing with a mask keeps the entries where the mask is True.', everyday: 'Only guests with a ticket go through the door.', ai: 'Keeping only the confident predictions or the rows of one class.' },
      { term: '& and |', means: '& means both tests must be True; | means at least one. Put each test in ( ).', everyday: '(age ≥ 18) & (has ticket).', ai: '(probs > 0.5) & (labels == "pos") finds the correct confident ones.' },
    ],
    lines: span(code, '# boolean masks', 'probs[mask]'),
    facts: [
      { label: 'Entries', value: '5' },
      { label: 'mask.sum()', value: '3', hot: true },
      { label: 'Kept', value: '[0.92 0.77 0.68]' },
    ],
    view: () => row(
      col(
        table({ title: 'probs and labels', cols: ['probs', 'labels'], lead: (i) => `[${i}]`, wave: true,
          rows: probs.map((p, i) => [p, labels[i]]),
          rowTone: (i) => (probs[i] > 0.5 ? 'keep' : 'drop'),
          check: { head: 'mask = probs > 0.5', cell: (i) => (probs[i] > 0.5 ? `${probs[i]} > 0.5 → True` : `${probs[i]} > 0.5 → False`), tone: (i) => (probs[i] > 0.5 ? 'keep' : 'drop') } }),
        arrow('probs[mask]', true),
        row(cells({ title: 'probs[mask]', sub: '3 kept', items: probs.filter((p) => p > 0.5), tone: () => 'keep' })),
      ),
      col(
        codeBox(PY_MASK, 'python', 'mask.py'),
        output(OUT_MASK, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Sort & combine',
    title: 'Matrix product, stacking, sorting and np.where',
    kind: 'Step',
    body: [
      '<code>A * B</code> multiplies <strong>entry by entry</strong>; <code>A @ B</code> is the <strong>matrix product</strong> (rows times columns). Mixing them up gives an answer with the right shape and wrong numbers, so it is a favourite bug and a favourite question.',
      '<code>np.concatenate</code> joins arrays <strong>along an axis they already have</strong>: two (2, 2) become (4, 2) or (2, 4). <code>np.stack</code> adds a <strong>new axis</strong>: two (2, 2) become (2, 2, 2), the way single examples are stacked into a batch.',
      '<code>np.argsort</code> returns the <strong>positions</strong> that would sort the array; <code>[::-1]</code> flips it to best first. <code>np.argpartition</code> finds the top k without sorting everything, which is faster on millions of scores. <code>np.where(cond, a, b)</code> picks from a or b per entry, and <code>np.where(cond)</code> alone returns the positions where it is true. <code>np.unique(…, return_counts=True)</code> counts each value.',
    ],
    example: { steps: [
      'A = [[1, 2], [3, 4]], B = [[10, 20], [30, 40]].',
      'A * B → [[10 40] [90 160]]. A @ B → [[70 100] [150 220]]: the first entry is 1·10 + 2·30 = <strong>70</strong>.',
      'scores [0.3 0.9 0.1 0.7 0.5] → argsort, reversed → [1 3 4 0 2], so scores[order] runs 0.9, 0.7, 0.5, 0.3, 0.1.',
      'np.where(scores > 0.4)[0] → [1 3 4]; np.unique of cat, dog, cat, cat → counts [3 1].',
    ] },
    note: { title: 'In AI', text: 'Top-k retrieval is argsort or argpartition over similarity scores, every layer is an @, a batch is np.stack of examples, and np.unique with counts checks whether your classes are balanced.' },
    plain: [
      { term: '@ (matrix product)', means: 'Each output entry is a row of the left times a column of the right, added up.', everyday: 'Prices per item times quantities per order gives the cost of each order.', ai: 'A dense layer is X @ W + b.' },
      { term: 'concatenate / stack', means: 'concatenate joins along an existing axis; stack adds a new axis in front.', everyday: 'Taping two sheets end to end versus putting one sheet on top of the other.', ai: 'np.stack(images) turns many (28, 28) images into one (n, 28, 28) batch.' },
      { term: 'argsort', means: 'The positions that would put the array in order, smallest first.', everyday: 'A race result listing runner numbers in finishing order.', ai: 'Ranks documents by score to return the top matches.' },
      { term: 'np.where', means: 'With three arguments, picks per entry; with one, gives the positions where it is true.', everyday: 'A teacher writing pass or fail beside each mark.', ai: 'Thresholds probabilities into labels, or finds the wrong predictions.' },
    ],
    lines: span(code, '# matmul, stack, sort', 'np.where(probs > 0.5'),
    facts: [
      { label: 'A * B', value: 'entry by entry' },
      { label: '(A @ B)[0, 0]', value: '70', hint: '1·10 + 2·30', hot: true },
      { label: 'stack shape', value: '(2, 2, 2)' },
      { label: 'Best first', value: '[1 3 4 0 2]' },
    ],
    view: () => col(row(
      table({ title: 'A * B', sub: 'entry by entry', cols: ['c0', 'c1'], rows: [[10, 40], [90, 160]], wave: true }),
      table({ title: 'A @ B', sub: 'rows × columns', cols: ['c0', 'c1'], rows: [[70, 100], [150, 220]], wave: true, cellTone: (i, j) => (i === 0 && j === 0 ? 'hot' : '') }),
      table({ title: 'scores, best first', cols: ['position', 'score'], rows: [[1, 0.9], [3, 0.7], [4, 0.5], [0, 0.3], [2, 0.1]], wave: true, rowTone: (i) => (i < 2 ? 'keep' : '') }),
    ), row(
      codeBox(PY_SORT, 'python', 'combine.py'),
      output(OUT_SORT, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'hot' : i === 7 ? 'keep' : '') }),
    )),
  },
  {
    label: 'Broadcasting',
    title: 'Broadcasting: shapes stretch to fit',
    kind: 'Concept',
    body: [
      'Arrays of different shapes can still be added. NumPy <strong>broadcasts</strong>: it lines the shapes up from the right, and wherever one side has size 1 it repeats that side to match the other. No copies are made; it just reuses the same numbers.',
      'Here a column of shape (3, 1) plus a row of shape (3,) gives a full (3, 3) grid. Each cell is <em>that row’s column value</em> + <em>that column’s row value</em>, as the grid shows cell by cell.',
      'The everyday use: <code>X - X.mean(axis=0)</code>. The mean has shape (4,), one per column, and is subtracted from <strong>every row</strong> of <code>X</code> (3, 4). Every feature is now centred on 0.',
    ],
    example: { title: 'The shape rule, from the right', steps: [
      'col (3, 1) and row (3,): put them right-aligned → (3, 1) and (1, 3).',
      'Last sizes: 1 and 3 → stretch the 1 to 3. First sizes: 3 and 1 → stretch to 3. Result <strong>(3, 3)</strong>.',
      'Cell [2, 1] = 20 + 2 = <strong>22</strong>.',
      '(3, 4) and (3,): last sizes 4 and 3, neither is 1 → error: “operands could not be broadcast together with shapes (3,4) (3,)”.',
    ] },
    note: { title: 'Watch out', text: 'Running X + np.array([1, 2, 3]) really raises: ValueError: operands could not be broadcast together with shapes (3,4) (3,). Read the two shapes in the message, then fix one with reshape or keepdims.' },
    plain: [
      { term: 'broadcasting', means: 'NumPy repeats a size-1 side of an array so two different shapes can be combined.', everyday: 'One price list applied to every shop’s order, without writing it out per shop.', ai: 'Adding a bias vector to every row of a batch: W @ x + b for 32 examples at once.' },
      { term: 'shape (3, 1) vs (3,)', means: '(3, 1) is 3 rows of 1 (a column); (3,) is a flat list of 3 that acts like one row.', everyday: 'A stack of 3 plates vs 3 plates side by side.', ai: 'Many shape bugs are a (n,) where a (n, 1) was meant.' },
      { term: 'centring (X − mean)', means: 'Subtracting each column’s mean so every feature averages 0.', everyday: 'Saying “3 above average” instead of the raw mark.', ai: 'Standard scaling before training: (X − mean) / std, all by broadcasting.' },
    ],
    lines: span(code, '# broadcasting', 'X - X.mean(axis=0)'),
    facts: [
      { label: 'col', value: '(3, 1)' },
      { label: 'row', value: '(3,)' },
      { label: 'col + row', value: '(3, 3)', hot: true },
      { label: '(3, 4) + (3,)', value: 'error' },
    ],
    view: () => col(
      row(
        table({ title: 'col', sub: '(3, 1)', cols: ['0'], lead: rowName, rows: bcCol.map((v) => [v]), colTone: () => 'a' }),
        arrow('+'),
        table({ title: 'row', sub: '(3,)', cols: ['0', '1', '2'], rows: [bcRow], colTone: () => 'b' }),
        arrow('stretch both'),
        table({ title: 'col + row', sub: '(3, 3), cell by cell', cols: bcRow.map((r, j) => `col ${j}: +${r}`), lead: rowName, wave: true,
          rows: bcCol.map((c) => bcRow.map((r) => `${c} + ${r} = ${c + r}`)),
          cellTone: (i, j) => (i === 2 && j === 1 ? 'keep' : '') }),
      ),
      row(
        codeBox(PY_BCAST, 'python', 'broadcast.py'),
        output(OUT_BCAST, { title: 'Output', tone: (i) => (i < 3 ? 'keep' : i > 3 ? 'a' : '') }),
        table({ title: 'shape rule', sub: 'right-aligned', cols: ['axis 0', 'axis 1'], lead: (i) => ['col', 'row', 'result'][i],
          rows: [[3, 1], ['(1)', 3], [3, 3]], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Vectorize',
    title: 'Vectorization: let NumPy do the loop',
    kind: 'Step',
    body: [
      'A Python <code>for</code> loop handles one number at a time, and each step checks types and builds a new Python object. NumPy runs the whole loop in compiled C code over packed numbers of one dtype. Writing maths on whole arrays instead of loops is called <strong>vectorization</strong>.',
      'The test: add up the squares of 0 to 999,999. Both ways give the same answer, <code>333332833333500000</code>. On this Mac (Intel Core i7, one run) the loop took <strong>170.7 ms</strong> and NumPy <strong>7.1 ms</strong>: 24 times faster. Your numbers will differ, but the gap stays large.',
    ],
    example: { steps: [
      'Loop: 1,000,000 rounds of “take x, multiply, add to total”, all in Python.',
      'NumPy: <code>big * big</code> squares all 1,000,000 numbers in C, then <code>.sum()</code> adds them in C.',
      '170.7 / 7.1 ≈ <strong>24×</strong>.',
      'A model doing this for billions of numbers per step would be unusable with Python loops.',
    ] },
    note: { title: 'In AI', text: 'Rule of thumb: if you write a for loop over the numbers in an array, there is almost always a vectorised one-liner. GPUs push the same idea further, running thousands of numbers in parallel.' },
    plain: [
      { term: 'vectorization', means: 'Writing maths on whole arrays so NumPy runs the loop in fast compiled code.', everyday: 'Stamping a whole sheet of labels at once instead of writing each one by hand.', ai: 'Every layer of a neural network is vectorised maths over a batch.' },
      { term: 'time.perf_counter()', means: 'A precise stopwatch in seconds; subtract two readings to time code.', everyday: 'Pressing start and stop on a stopwatch.', ai: 'Timing a data step to find the slow part of a training pipeline.' },
      { term: 'ms (millisecond)', means: 'One thousandth of a second.', everyday: 'A blink takes about 100 to 150 ms.', ai: 'Model response times (latency) are measured in ms.' },
    ],
    lines: span(code, '# vectorize', '(big * big).sum()'),
    facts: [
      { label: 'Numbers', value: '1,000,000' },
      { label: 'Python loop', value: '170.7 ms' },
      { label: 'NumPy', value: '7.1 ms', hot: true },
      { label: 'Speed-up', value: '24×', hint: 'one run, this Mac' },
    ],
    view: () => row(
      col(
        table({ title: 'sum of squares, 1,000,000 numbers', sub: 'one run · Intel Core i7 Mac', cols: ['way', 'time'], wave: true,
          rows: [['Python for loop', '170.7 ms'], ['NumPy (big * big).sum()', '7.1 ms']],
          rowTone: (i) => (i === 1 ? 'keep' : ''),
          check: { head: '', cell: (i) => (i === 0 ? bar(1, '', 'null') : bar(7.1 / 170.7, '', 'keep')) } }),
        callout('Same answer both ways. NumPy was <strong>24×</strong> faster.', 'keep'),
        output(OUT_TIME, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'keep' : i === 1 ? 'drop' : '') }),
      ),
      codeBox(PY_TIME, 'python', 'speed.py'),
    ),
  },
  {
    label: 'Random',
    title: 'Random numbers, with a seed',
    kind: 'Step',
    body: [
      '<code>np.random.default_rng(42)</code> makes a <strong>random generator</strong>. The number 42 is the <strong>seed</strong>: it fixes where the random sequence starts. The same seed gives the same numbers every run, on any computer, so experiments can be repeated.',
      'The generator has a method for each kind of randomness: <code>random(3)</code> gives 3 numbers between 0 and 1, <code>integers(1, 7)</code> rolls dice (7 is not included), <code>normal(0, 0.1, size)</code> draws from a bell curve around 0, and <code>permutation(6)</code> shuffles 0–5.',
    ],
    example: { steps: [
      'Seed 42, <code>random(3)</code> → [0.774 0.439 0.859]. Make a new generator with seed 42 → the very same 3 numbers.',
      'Each call moves the sequence on: the next call gives new numbers, but the same ones every time you run the script.',
      '<code>permutation(6)</code> → [0 3 4 2 1 5]. The first 4 are training rows, the last 2 test rows: a repeatable split.',
    ] },
    note: { title: 'In AI', text: 'Models start from small random weights (like W above), data is shuffled before each epoch, and the train/test split is random. Fixing the seed makes a run repeatable, so a change in results means your change, not luck.' },
    plain: [
      { term: 'random generator (rng)', means: 'An object that produces a sequence of random-looking numbers.', everyday: 'A machine that deals cards from a shuffled deck.', ai: 'Used for initial weights, shuffling, dropout and data splits.' },
      { term: 'seed', means: 'A starting number for the generator; same seed → same sequence.', everyday: 'Shuffling a deck the exact same way each time from the same start.', ai: 'Setting the seed makes a training run repeatable for others.' },
      { term: 'normal(mean, std)', means: 'Random numbers on a bell curve: most near the mean, few far away; std sets the spread.', everyday: 'Adult heights: most near average, very few far off.', ai: 'Weights usually start as small normal values around 0.' },
      { term: 'permutation', means: 'A random reordering of 0 … n − 1, each number exactly once.', everyday: 'Drawing names from a hat until it is empty.', ai: 'Shuffled indexes split rows into train and test sets.' },
    ],
    lines: span(code, '# random numbers', 'idx = rng.permutation'),
    facts: [
      { label: 'Seed', value: '42' },
      { label: 'random(3)', value: '0.774 0.439 0.859', hint: 'both runs', hot: true },
      { label: 'Train rows', value: '0 3 4 2' },
      { label: 'Test rows', value: '1 5' },
    ],
    view: () => row(
      col(
        table({ title: 'rng.random(3), seed 42', cols: ['[0]', '[1]', '[2]'], lead: (i) => `run ${i + 1}`, wave: true,
          rows: [[0.77395605, 0.43887844, 0.85859792], [0.77395605, 0.43887844, 0.85859792]], rowTone: () => 'keep',
          caption: 'Two generators, same seed: the same numbers.' }),
        cells({ title: 'idx = rng.permutation(6)', sub: 'train | test', items: [0, 3, 4, 2, 1, 5], gapAfter: [3],
          tone: (i) => (i < 4 ? 'b' : 'a'), caption: 'Blue: idx[:4], the training rows. Amber: idx[4:], the test rows.' }),
      ),
      col(
        codeBox(PY_RAND, 'python', 'random.py'),
        output(OUT_RAND, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : i === 5 ? 'b' : '') }),
      ),
    ),
  },
  {
    label: 'Floats & NaN',
    title: 'Floats, NaN and overflow: numbers that lie quietly',
    kind: 'Concept',
    body: [
      'Computers store most decimals only approximately, so <code>0.1 + 0.2 == 0.3</code> is <strong>False</strong>. Compare floats with <code>np.isclose</code> or <code>np.allclose</code>, which allow a tiny tolerance.',
      '<strong>NaN</strong> (“not a number”) marks a missing or broken value, and it spreads: the mean of [1, NaN, 3] is NaN. <code>np.nanmean</code> skips it and gives 2.0. NaN is not even equal to itself, so test with <code>np.isnan</code>, never <code>== np.nan</code>.',
      'Fixed sizes overflow without an error. An <code>int8</code> holds −128 to 127, so 127 + 1 <strong>wraps round</strong> to −128. <code>float32</code> cannot hold every whole number above 16,777,216, so 16,777,217 becomes 16,777,216. <code>exp(100)</code> in float32 is <code>inf</code>, and <code>log(0)</code> is <code>-inf</code>. Clipping probabilities to at least 1e-7 before the log keeps a loss finite (16.118 instead of infinity).',
    ],
    example: { steps: [
      '0.1 + 0.2 → 0.30000000000000004, so == gives False and isclose gives True.',
      'mean([1, NaN, 3]) → nan; nanmean → <strong>2.0</strong>.',
      'int8: 127 + 1 → <strong>−128</strong>, no warning.',
      '−log(clip([0.9, 0.0], 1e-7, 1)) → [0.105 16.118]: a big loss, but a number.',
    ] },
    note: { title: 'In AI', text: 'A loss that turns NaN mid-training usually comes from log(0), exp of a huge logit or a division by zero. That is why softmax subtracts the row max (the last step) and why losses clip or add a tiny epsilon.' },
    plain: [
      { term: 'floating point', means: 'The way computers store decimals: very close, but often not exact.', everyday: 'Writing 1/3 as 0.333: close, never quite right.', ai: 'Small rounding errors add up over millions of training steps.' },
      { term: 'NaN', means: '“Not a number”: the result of something undefined, or a marker for missing data.', everyday: 'A blank cell in a spreadsheet that ruins the column total.', ai: 'One NaN in a batch makes the loss NaN and stops learning.' },
      { term: 'overflow', means: 'A result too big for its type: ints wrap round, floats become inf.', everyday: 'A car’s trip counter rolling from 999 back to 000.', ai: 'exp of a big logit overflows, so softmax subtracts the max first.' },
      { term: 'np.isclose', means: 'True when two numbers are equal within a small tolerance.', everyday: 'Two scales that agree to the nearest gram.', ai: 'Tests compare model outputs with isclose or allclose, never ==.' },
    ],
    lines: span(code, '# floats, NaN', 'np.log(np.clip'),
    facts: [
      { label: '0.1 + 0.2 == 0.3', value: 'False' },
      { label: 'np.nanmean', value: '2.0', hint: 'skips NaN', hot: true },
      { label: 'int8 127 + 1', value: '−128' },
      { label: 'log(0)', value: '-inf' },
    ],
    view: () => row(
      table({ title: 'quiet number traps', cols: ['write', 'gives', 'safe way'], wave: true,
        rows: [['0.1 + 0.2 == 0.3', 'False', 'np.isclose → True'], ['np.mean([1, nan, 3])', 'nan', 'np.nanmean → 2.0'], ['nan == nan', 'False', 'np.isnan(x)'], ['int8 127 + 1', '−128', 'a bigger dtype'], ['float32(16777217)', '16777216', 'float64'], ['log(0)', '-inf', 'clip to 1e-7 first']],
        colTone: (j) => (j === 1 ? 'drop' : j === 2 ? 'keep' : '') }),
      col(
        codeBox(PY_FLOAT, 'python', 'floats.py'),
        output(OUT_FLOAT, { title: 'Output', tone: (i) => (i === 0 || i === 4 || i === 6 ? 'drop' : i === 1 || i === 8 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Similarity',
    title: 'AI finish 1: a similarity matrix for a batch',
    kind: 'Why it matters',
    body: [
      'Here everything comes together. <code>E</code> holds 4 toy word <strong>embeddings</strong>, one per row, shape (4, 3). Real ones have hundreds of numbers per row; the code is the same.',
      '<strong>Normalise</strong> each row: <code>np.linalg.norm(E, axis=1, keepdims=True)</code> gives each row’s length with shape (4, 1), and <code>E / n</code> broadcasts it across each row. Now every row has length 1.',
      'Then <code>S = U @ U.T</code> takes the dot product of every row with every row: a (4, 4) grid of <strong>cosine similarities</strong>. Cat–kitten 0.98 and car–truck 0.99 are high; cat–car is 0.28.',
    ],
    example: { steps: [
      'Row “cat” = [0.9, 0.4, 0.1]: length √(0.81 + 0.16 + 0.01) = √0.98 ≈ <strong>0.99</strong>.',
      'Divide: [0.9, 0.4, 0.1] / 0.99 ≈ [0.91, 0.4, 0.1].',
      'S[0, 1] = U[cat] · U[kitten] ≈ 0.91·0.83 + 0.4·0.52 + 0.1·0.21 ≈ <strong>0.98</strong>.',
      'Set the diagonal (each word with itself) to −1, then <code>argmax(axis=1)</code> → [1 0 3 2]: cat → kitten, kitten → cat, car → truck, truck → car.',
    ] },
    note: { title: 'In AI', text: 'This is semantic search in a few lines: embed documents, normalise once, and one matrix product scores a whole batch of queries against all documents.' },
    plain: [
      { term: 'np.linalg.norm(…, axis=1)', means: 'The length of each row: square, add, square-root, one result per row.', everyday: 'Measuring each arrow in a bundle separately.', ai: 'Normalising embeddings before comparing them.' },
      { term: 'keepdims=True', means: 'Keeps the squashed axis as size 1, so the result is (4, 1), not (4,), and broadcasts along rows.', everyday: 'Writing each row’s total in a column beside it, not in a separate list.', ai: 'Needed for row-wise normalising and softmax, or the shapes do not line up.' },
      { term: 'U.T (transpose)', means: 'The array flipped so rows become columns: (4, 3) → (3, 4).', everyday: 'Turning a class list on its side so names run across the top.', ai: 'Q @ K.T in attention scores every word against every other word.' },
      { term: 'similarity matrix', means: 'A grid where cell [i, j] says how alike items i and j are.', everyday: 'A distance chart between cities in a road atlas.', ai: 'Finds duplicates, nearest neighbours and search results in one step.' },
    ],
    lines: span(code, '# embeddings', 'S = U @ U.T'),
    facts: [
      { label: 'E.shape', value: '(4, 3)' },
      { label: 'n.shape', value: '(4, 1)', hint: 'keepdims' },
      { label: 'S.shape', value: '(4, 4)', hot: true },
      { label: 'Best matches', value: '[1 0 3 2]' },
    ],
    view: () => col(
      row(
        table({ title: 'E', sub: '(4, 3)', cols: ['d0', 'd1', 'd2'], lead: (i) => WORDS[i], rows: E, wave: true }),
        arrow('÷ row length'),
        table({ title: 'U', sub: 'rows length 1', cols: ['d0', 'd1', 'd2'], lead: (i) => WORDS[i], rows: U.map((r) => r.map(f2)), wave: true }),
        arrow('U @ U.T'),
        table({ title: 'S', sub: '(4, 4) cosine', cols: WORDS, lead: (i) => WORDS[i], wave: true,
          rows: S.map((r) => r.map(f2)),
          cellTone: (i, j) => simTone(S[i][j], i, j) || (i === j ? 'b' : '') }),
      ),
      row(
        codeBox(PY_SIM, 'python', 'similar.py'),
        output(OUT_SIM, { title: 'Output', tone: (i) => (i >= 3 && i <= 6 ? 'keep' : i === 7 ? 'hot' : '') }),
      ),
      callout(`Nearest word: ${WORDS.map((w, i) => `${w} → <strong>${WORDS[BEST[i]]}</strong>`).join(' · ')}`, 'keep'),
    ),
  },
  {
    label: 'Softmax',
    title: 'AI finish 2: softmax over a batch',
    kind: 'Why it matters',
    body: [
      'A classifier outputs raw scores called <strong>logits</strong>, one per class. <strong>Softmax</strong> turns each row into probabilities: all positive, adding up to 1. Here a batch of 2 examples scores 3 classes (cat, dog, bird), shape (2, 3).',
      'Three vectorised steps, each along <code>axis=1</code> with <code>keepdims=True</code> so it broadcasts across its own row: subtract the row’s largest score (this keeps <code>exp</code> from overflowing and does not change the answer), take <code>exp</code>, divide by the row’s sum.',
      'Example 0 → 66% cat. Example 1 → 86% bird. <code>p.sum(axis=1)</code> is <code>[1. 1.]</code> and <code>argmax(axis=1)</code> gives the predicted classes, [0 2].',
    ],
    example: { title: 'Example 0, logits [2.0, 1.0, 0.1]', steps: [
      'Max is 2.0 → z = [0.0, −1.0, −1.9].',
      'exp(z) = [1.0, 0.368, 0.15]; their sum is 1.517.',
      'Divide: 1.0 / 1.517 ≈ <strong>0.659</strong>, 0.368 / 1.517 ≈ 0.242, 0.15 / 1.517 ≈ 0.099.',
      'Check: 0.659 + 0.242 + 0.099 = 1.0.',
    ] },
    note: { title: 'In AI', text: 'Every classifier and every LLM ends with this: an LLM’s logits have one column per token in its vocabulary (tens of thousands), and softmax picks the probabilities for the next token. PyTorch has it as torch.softmax (not installed here, so not run).' },
    plain: [
      { term: 'logits', means: 'Raw scores a model gives each class, before they are turned into probabilities.', everyday: 'Judges’ raw points before they become percentages.', ai: 'The last layer of a classifier or LLM outputs logits.' },
      { term: 'softmax', means: 'exp of each score divided by the sum of the exps: positive numbers that add to 1.', everyday: 'Turning vote counts into vote shares.', ai: 'Gives class probabilities and next-token probabilities.' },
      { term: 'exp(x) = eˣ', means: 'e (about 2.718) raised to the power x; always positive, grows fast.', everyday: 'exp(0) = 1, exp(−1) ≈ 0.368, exp(1) ≈ 2.718.', ai: 'Makes bigger logits win by a lot, but keeps every class above 0.' },
      { term: 'argmax', means: 'The index of the largest value (along an axis).', everyday: 'Which runner finished first, not their time.', ai: 'Turns probabilities into the predicted class.' },
    ],
    lines: span(code, '# softmax', 'p = np.exp(z)'),
    facts: [
      { label: 'logits.shape', value: '(2, 3)' },
      { label: 'Example 0', value: 'cat 0.659', hot: true },
      { label: 'Example 1', value: 'bird 0.859' },
      { label: 'Row sums', value: '[1. 1.]' },
    ],
    view: () => col(
      row(...[0, 1].map((k) => table({ title: `example ${k}`, sub: `logits[${k}]`, cols: ['logit', 'z = − max', 'e = exp(z)', 'p = e / sum'], wave: true,
        lead: (i) => (i < 3 ? CLASSES[i] : 'sum'),
        rows: [...CLASSES.map((_, i) => [LOGITS[k][i].toFixed(1), Z[k][i], EXP[k][i], P[k][i]]), ['', '', EXP_SUM[k], '1.0']],
        gapAfter: [2],
        rowTone: (i) => (i < 3 && P[k][i] === P[k].reduce((a, b) => (Number(b) > Number(a) ? b : a)) ? 'keep' : ''),
        colTone: (j) => (j === 3 ? 'hot' : '') }))),
      row(
        codeBox(PY_SOFT, 'python', 'softmax.py'),
        output(OUT_SOFT, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'hot' : i === 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Make & save',
    title: 'Making arrays, and saving them to disk',
    kind: 'Toolkit',
    body: [
      'Most arrays are not typed by hand. <code>np.zeros</code>, <code>np.ones</code> and <code>np.full</code> make an array of a given shape filled with one value; <code>np.zeros_like(a)</code> copies the shape and dtype of another array; <code>np.eye(n)</code> is the identity matrix.',
      '<code>np.arange(start, stop, step)</code> counts by a <strong>step</strong> and leaves out the end; <code>np.linspace(start, stop, n)</code> gives <strong>n points</strong> and includes the end. With float steps arange can surprise you: arange(0, 1.1, 0.1) gave 11 values, so use linspace when you need an exact count.',
      '<code>np.save</code> writes one array to a .npy file and <code>np.load</code> reads it back with its shape and dtype; <code>np.savez_compressed</code> stores several named arrays in one .npz. 1,000 embeddings of 384 float32 numbers took 1,500 KB as .npy.',
    ],
    example: { title: 'Pick the maker', steps: [
      'A weight matrix to fill later: np.zeros((784, 128)).',
      'A mask the same shape as X: np.ones_like(X, dtype=bool).',
      '50 learning rates from 0.001 to 0.1 on a log scale: np.logspace(-3, -1, 50).',
      'Cache embeddings between runs: np.save("emb.npy", E), then np.load.',
    ] },
    note: { title: 'In AI', text: 'Embeddings, image batches and features are cached as .npy or .npz so a notebook restart does not mean recomputing them. For huge arrays, np.load(path, mmap_mode="r") reads only the parts you touch.' },
    plain: [
      { term: 'arange vs linspace', means: 'arange counts by a step and stops before the end; linspace gives a fixed number of points including the end.', everyday: 'Walking in 25 cm steps vs placing 5 posts evenly on a fence.', ai: 'linspace for plot axes and sweeps; arange for indexes.' },
      { term: 'zeros_like', means: 'A new array with the same shape and dtype as another, filled with zeros.', everyday: 'A blank form copied from a filled one.', ai: 'Gradient buffers the shape of the weights.' },
      { term: '.npy / .npz', means: 'NumPy’s own file formats: one array, or several named arrays in a zip.', everyday: 'Saving a spreadsheet in its own format, not as a printout.', ai: 'Caching features and embeddings between runs.' },
    ],
    lines: span(code, '# make arrays, save and load', 'getsize("emb.npy")'),
    facts: [
      { label: 'arange(0, 1, 0.25)', value: '4 values', hint: 'end left out' },
      { label: 'linspace(0, 1, 5)', value: '5 values', hint: 'end included', hot: true },
      { label: 'arange(0, 1.1, 0.1)', value: '11 values' },
      { label: '1,000 × 384 float32', value: '1,500 KB .npy' },
    ],
    view: () => row(
      table({ title: 'which maker', cols: ['call', 'gives'], wave: true,
        rows: [['np.zeros((2, 3))', '2 × 3 of 0.0'], ['np.full((2, 2), -1.0)', 'all −1.0'], ['np.eye(3)', 'identity'], ['np.arange(0, 1, 0.25)', '0 … 0.75'], ['np.linspace(0, 1, 5)', '0 … 1.0'], ['np.save / np.load', '.npy file']],
        rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_MAKE, 'python', 'make_save.py'), output(OUT_MAKE, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Reshape tools',
    title: 'New axes, transpose, stack, split, tile and pad',
    kind: 'Toolkit',
    body: [
      '<code>v[:, np.newaxis]</code> (or <code>np.expand_dims</code>) adds a size-1 axis, turning shape (3,) into (3, 1); <code>squeeze</code> removes size-1 axes, so a batch of one image (1, 28, 28, 1) becomes (28, 28). <code>transpose(1, 2, 0)</code> or <code>np.moveaxis</code> reorders axes, for example channels-first to channels-last.',
      '<code>ravel</code> flattens and returns a <strong>view</strong> when it can, so editing it changed the original to 99; <code>flatten</code> always returns a <strong>copy</strong>. <code>vstack</code> stacks rows, <code>hstack</code> joins end to end, <code>column_stack</code> makes columns, and <code>array_split</code> cuts into nearly equal parts (7 items → 3, 2, 2).',
      '<code>np.tile</code> repeats the whole array ([0 1 0 1 0 1]); <code>np.repeat</code> repeats each item ([0 0 0 1 1 1]). <code>np.pad</code> adds values at the edges, such as padding a token sequence to a fixed length.',
    ],
    example: { title: 'Shapes you will meet', steps: [
      'Model wants (batch, features) but you have one example (4,): x[np.newaxis, :] → (1, 4).',
      'A prediction comes back as (1, 10): preds.squeeze() → (10,).',
      'PyTorch image (3, 224, 224) to Matplotlib (224, 224, 3): img.transpose(1, 2, 0).',
      'Split 10,000 rows into 4 batches: np.array_split(X, 4).',
    ] },
    note: { title: 'Watch out', text: 'np.squeeze() with no axis removes every size-1 axis, so a batch that happens to have 1 item loses its batch axis too. Name the axis, squeeze(axis=0), when the shape matters.' },
    plain: [
      { term: 'np.newaxis', means: 'Adds an axis of size 1 at that position.', everyday: 'Putting one paper in a folder so it can join a filing box.', ai: 'Turns one example into a batch of one.' },
      { term: 'squeeze', means: 'Removes axes of size 1.', everyday: 'Taking a single letter out of its envelope.', ai: '(1, 10) predictions → (10,).' },
      { term: 'tile vs repeat', means: 'tile repeats the whole array; repeat repeats each item in place.', everyday: 'Copying a pattern vs doubling each stitch.', ai: 'Repeating labels or positions to match a batch.' },
    ],
    lines: span(code, '# reshape tools: new axes, stack, split', 'np.pad('),
    facts: [
      { label: '(3,) + newaxis', value: '(3, 1)' },
      { label: 'squeeze (1, 28, 28, 1)', value: '(28, 28)' },
      { label: 'ravel', value: 'view when it can', hot: true },
      { label: 'flatten', value: 'always a copy' },
    ],
    view: () => row(
      table({ title: 'shape changes', cols: ['before', 'call', 'after'], wave: true,
        rows: [['(3,)', 'v[:, np.newaxis]', '(3, 1)'], ['(1, 28, 28, 1)', 'squeeze()', '(28, 28)'], ['(2, 3, 4)', 'transpose(1, 2, 0)', '(3, 4, 2)'], ['two (2,)', 'vstack', '(2, 2)'], ['(7,)', 'array_split(·, 3)', '3, 2, 2']],
        rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_RESHAPE, 'python', 'reshape_tools.py'), output(OUT_RESHAPE, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Stats & counting',
    title: 'Median, percentiles, running totals, conditions and counts',
    kind: 'Toolkit',
    body: [
      'One slow request at 3,000 ms pulled the <strong>mean</strong> latency up to 470 ms, while the <strong>median</strong> stayed at 107.5. <code>np.percentile(lat, [50, 95, 99])</code> gives the p50, p95 and p99 that monitoring dashboards and latency targets use.',
      '<code>np.cumsum</code> gives running totals and <code>np.diff</code> the change from one item to the next. <code>.any()</code>, <code>.all()</code> and <code>np.count_nonzero</code> answer “is any, are all, how many” for a mask; <code>np.logical_and</code> combines masks (the same as &amp;).',
      '<code>np.select</code> applies several conditions in order with a default, like a chain of if / elif / else on a whole array. <code>np.digitize</code> turns numbers into bin numbers, <code>np.bincount</code> counts them, <code>np.histogram</code> counts values per bin, and <code>np.corrcoef</code> gives the correlation (0.997 for heights and weights here).',
    ],
    example: { title: 'Latencies [120, 95, 101, 3000, 110, 99, 130, 105]', steps: [
      'Mean 470.0: one outlier dominates.',
      'Median 107.5: half the requests are faster.',
      'p95 1995.5 and p99 2799.1: the slow tail that users notice.',
      'Report p50 and p95, not the mean, for skewed data.',
    ] },
    note: { title: 'In AI', text: 'Percentiles describe latency and token counts, cumsum builds cumulative explained variance in PCA, np.select builds labelled buckets for features, and corrcoef is a quick check for features that carry the same information.' },
    plain: [
      { term: 'median', means: 'The middle value once sorted.', everyday: 'The typical house price, not pulled up by one mansion.', ai: 'Robust summary when there are outliers.' },
      { term: 'percentile (p95)', means: 'The value below which 95 percent of the data falls.', everyday: '95 percent of buses arrive within this many minutes.', ai: 'Latency targets for model APIs.' },
      { term: 'np.select', means: 'Pick a value per entry from a list of conditions, first match wins.', everyday: 'Sorting parcels by weight band.', ai: 'Turning scores into low, mid and high labels.' },
      { term: 'correlation', means: 'How closely two variables move together, from −1 to 1.', everyday: 'Taller people tend to weigh more.', ai: 'Spotting duplicate or leaking features.' },
    ],
    lines: span(code, '# stats and counting', 'np.corrcoef(h, w)'),
    facts: [
      { label: 'Mean', value: '470.0 ms' },
      { label: 'Median', value: '107.5 ms', hot: true },
      { label: 'p95', value: '1995.5 ms' },
      { label: 'corr(height, weight)', value: '0.997' },
    ],
    view: () => row(
      table({ title: 'one outlier, three summaries', cols: ['value (ms)'], wave: true, lead: (i) => ['mean', 'median (p50)', 'p95', 'p99'][i],
        rows: [['470.0'], ['107.5'], ['1995.5'], ['2799.1']], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_STATS, 'python', 'stats.py'), output(OUT_STATS, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Linear algebra',
    title: 'dot, solve, eigenvalues, SVD and einsum',
    kind: 'Toolkit',
    body: [
      'For 1D arrays <code>np.dot(a, b)</code> and <code>a @ b</code> give the same number, 32; <code>np.outer</code> gives every product pair. To solve A x = y, use <code>np.linalg.solve</code> (x = [2, 3]) rather than <code>inv(A) @ y</code>: it is faster and more accurate. <code>np.linalg.eigh</code> gives real eigenvalues for symmetric matrices like covariance matrices.',
      '<code>np.linalg.svd</code> splits any matrix into U, s and Vt. Data built from 2 real patterns plus noise showed it plainly: 2 large singular values (35.0 and 14.2) and the rest near 0.5. Keeping just 2 rebuilt the data with a 2.3 percent error. That is the idea behind PCA and low-rank compression.',
      '<code>np.einsum</code> writes a product by naming axes: <code>"btd,bsd-&gt;bts"</code> scores every pair of tokens for every item in a batch, the same as <code>Q @ K.transpose(0, 2, 1)</code>. <code>np.linalg.lstsq</code> fits least squares: intercept 2 and slope 3, exactly.',
    ],
    example: { title: 'Which function', steps: [
      'Similarity of two vectors: a @ b (or np.dot).',
      'Solve a system of equations: np.linalg.solve, never inv.',
      'Compress or denoise a matrix: SVD, keep the top k.',
      'Attention scores for a batch: einsum or @ with transpose.',
    ] },
    note: { title: 'In AI', text: 'Attention is Q @ Kᵀ per batch item, PCA is an SVD of centred data, LoRA fine-tuning adds a low-rank product of two thin matrices, and linear regression is a least-squares solve (06 Linear Algebra goes deeper).' },
    plain: [
      { term: 'solve vs inv', means: 'solve finds x in A x = y directly; inv builds the whole inverse first.', everyday: 'Asking for directions vs buying the whole map.', ai: 'Normal equations, Gaussian processes.' },
      { term: 'SVD', means: 'Any matrix = rotation × scaling × rotation.', everyday: 'Describing a stretched photo as turn, stretch, turn.', ai: 'PCA, compression, LoRA.' },
      { term: 'einsum', means: 'A product written by naming the axes to multiply and keep.', everyday: 'A recipe that names which ingredients to combine.', ai: 'Batch attention scores.' },
    ],
    lines: span(code, '# linear algebra', 'print(coef.round(3))'),
    facts: [
      { label: 'a @ b', value: '32' },
      { label: 'solve', value: 'x = [2, 3]' },
      { label: 'Singular values', value: '35.0, 14.2, then ~0.5', hot: true },
      { label: 'Rank-2 error', value: '2.3 percent' },
    ],
    view: () => row(
      table({ title: 'singular values of X', cols: ['s'], wave: true, lead: (i) => 's' + (i + 1),
        rows: [['35.0'], ['14.2'], ['0.6'], ['0.5'], ['0.5']], rowTone: (i) => (i < 2 ? 'keep' : '') }),
      col(codeBox(PY_LINALG, 'python', 'linalg.py'), output(OUT_LINALG, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Fourteen questions interviewers ask about NumPy',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose output proves it.',
      'The most asked are 3 (axis), 4 (broadcasting rules), 5 (view or copy) and 6 (* versus @). For an AI role, expect 8 and 10 too: they test whether you can write softmax and distances from scratch.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a value from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When an interviewer gives you shapes, write them down and line them up from the right before you answer. Most NumPy mistakes, and most trick questions, are about a shape you did not expect.' },
    view: () => row(col(...NP_QA.slice(0, 7)), col(...NP_QA.slice(7))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise in your own editor before you look at the output. The answers were printed by running the solutions (the last part of the code panel), with NumPy 2.5 on Python 3.13.',
      'Exercise 3 is the core of k-means and nearest-neighbour search: point [3, 4] is 5.0 from both centres, and argmin picks the first one on a tie. Exercise 2 is what a classifier’s labels look like before a cross-entropy loss.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down the shape of every array before you run anything.',
      'Write the code without looking at the solution.',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one thing and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Write softmax and cross-entropy for a batch from scratch: logits (4, 3) and labels [2, 0, 1, 2]. Use the one-hot table from exercise 2, subtract the row max, and clip before the log.' },
    lines: span(code, '# P1', 'print("P8"'),
    view: () => row(
      col(...NP_PRACTICE_CARDS),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 2 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  ],
};
