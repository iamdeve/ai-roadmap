// 01 · Linear Algebra: vectors, adding and scaling, length, similarity,
// matrices, row · vector, matrix · vector, matrix · matrix, transforms,
// eigenvectors, transpose / inverse / determinant / rank and batches, a
// neural-network layer, projection and rank, PCA and SVD, then thirteen
// interview questions and eight practice exercises.
//
// Drawn as flat 2D diagrams: a vector is a row of boxes with its index
// numbers, a matrix is a grid with row and column numbers, geometry is drawn
// on a real coordinate plane. Every output below was printed by NumPy 1.25 on
// Python 3.11 (run, not typed); the inverse step and the practice ran with
// NumPy 2.5.5 on Python 3.13.
//
// Added in December 2026 after a math gap check: projection, orthogonality,
// rank and bases; covariance, PCA and SVD; 3 interview questions and practice
// 6 to 8, run with NumPy 2.5.5 on Python 3.13.

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, cells, code as codeBox, col, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- practice solutions (ran with Python 3.13, NumPy 2.5.5)
const PY_PRACTICE = `import numpy as np

# P1. dot product, length and cosine by hand
a, b = np.array([1, 2, 2]), np.array([2, 0, 1])
print("P1 dot", a @ b, "lengths", np.linalg.norm(a), round(float(np.linalg.norm(b)), 3),
      "cosine", round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 3))

# P2. will the shapes fit?
X = np.zeros((32, 784))        # a batch of 32 images, 784 pixels each
W = np.zeros((784, 128))
print("P2 X @ W", (X @ W).shape)
try:
    W @ X
except ValueError:
    print("P2 W @ X fails: inner sizes", W.shape[1], "and", X.shape[0], "differ")

# P3. matrix times vector by hand
M = np.array([[2, 0, 1], [1, 3, 0]])
v = np.array([1, 2, 3])
print("P3 M @ v", M @ v)

# P4. solve a system: 2 apples + 1 banana cost 5, 1 apple + 3 bananas cost 10
A = np.array([[2, 1], [1, 3]])
cost = np.array([5, 10])
print("P4 apple, banana", np.linalg.solve(A, cost))

# P5. a rotation keeps length; find the nearest word
R = np.array([[0, -1], [1, 0]])          # turn 90 degrees
p = np.array([3, 4])
print("P5 rotated", R @ p, "length before", np.linalg.norm(p), "after", np.linalg.norm(R @ p))
words = {"king": [0.9, 0.4], "queen": [0.8, 0.55], "apple": [-0.2, 0.95], "car": [0.1, -0.9]}
q = np.array([0.85, 0.5])
cos = {w: float(q @ np.array(e) / (np.linalg.norm(q) * np.linalg.norm(e))) for w, e in words.items()}
print("P5 nearest to the query:", max(cos, key=cos.get), {w: round(c, 3) for w, c in cos.items()})

# P6. project a = [2, 3] onto d = [1, 0] and onto d = [1, 1]
a = np.array([2.0, 3.0])
for d in (np.array([1.0, 0.0]), np.array([1.0, 1.0])):
    print("P6", d.tolist(), "->", ((a @ d) / (d @ d) * d).tolist())

# P7. rank of a 3 x 3 matrix whose second row is twice the first
print("P7 rank", np.linalg.matrix_rank(np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]])))

# P8. LoRA rank 4 on a 768 x 768 matrix: trainable numbers and share
print("P8", 768 * 768, 2 * 768 * 4, round(100 * 2 * 768 * 4 / (768 * 768), 2), "percent")`;
const OUT_PRACTICE = `P1 dot 4 lengths 3.0 2.236 cosine 0.596
P2 X @ W (32, 128)
P2 W @ X fails: inner sizes 128 and 32 differ
P3 M @ v [5 7]
P4 apple, banana [1. 3.]
P5 rotated [-4  3] length before 5.0 after 5.0
P5 nearest to the query: queen {'king': 0.994, 'queen': 0.998, 'apple': 0.319, 'car': -0.409}
P6 [1.0, 0.0] -> [2.0, 0.0]
P6 [1.0, 1.0] -> [2.5, 2.5]
P7 rank 2
P8 589824 6144 1.04 percent`;

// ---------------------------------------------------------------- code panel
const code = `import numpy as np

v = np.array([3, 1, 2])        # a vector
u = np.array([1, 2, 1])
v + u                          # array([4, 3, 3])
2 * v                          # array([6, 2, 4])

np.linalg.norm(v)              # length: √14 ≈ 3.74
v / np.linalg.norm(v)          # unit vector, length 1

def cos_sim(a, b):             # 1 = same direction
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
cos_sim(king, queen)           # 0.98

M = np.array([[1, 0, 2],       # a 3×3 matrix
              [0, 1, 1],
              [2, 1, 0]])

# one row: multiply pairs, then add
r0 = M[0] @ v                  # 1·3 + 0·1 + 2·2 = 7

# every row at once
Mv = M @ v                     # array([7, 3, 7])

# matrix × matrix: (2×3) @ (3×2) → (2×2)
A = np.array([[1, 2, 0], [0, 1, 3]])
B = np.array([[1, 0], [2, 1], [0, 4]])
A @ B                          # [[5, 2], [2, 13]]

# a matrix moves points
T = np.array([[2, 1], [0, 1]])
T @ np.array([1, 1])           # array([3, 1])

# eigenvectors only stretch
vals, vecs = np.linalg.eig(T)  # 2 and 1, along [1, 0] and [1, -1]

# transpose, identity, inverse
A.T.shape                      # (3, 2): rows become columns
np.linalg.inv(T) @ np.array([3, 1])   # array([1., 1.]): undoes T
np.linalg.solve(T, np.array([5, 3]))  # array([1., 3.])
np.linalg.det(T)               # 2.0; a flattening matrix has 0
H = X @ W.T + b                # a batch of 4 rows -> (4, 3)

# a neural-network layer is the same step
h = np.maximum(0, W @ x + b)

# projection and orthogonality
import numpy as np
a, d = np.array([3.0, 4.0]), np.array([1.0, 1.0])
proj = (a @ d) / (d @ d) * d                 # the shadow of a on the direction d
rest = a - proj
print(proj, rest, round(float(rest @ d), 10))  # what is left is orthogonal to d: dot = 0
x, y = np.array([1, 2, 3]), np.array([4, 5, 6])
print(x * y, x @ y)                           # element-wise (Hadamard) vs dot product
B = np.array([[1, 2], [2, 4], [3, 6]])        # column 2 = 2 x column 1
print(np.linalg.matrix_rank(B), np.linalg.matrix_rank(np.eye(3)))
Q, R = np.linalg.qr(np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]))
print((np.round(Q.T @ Q, 6) + 0.0).tolist())          # orthonormal columns: Qᵀ Q = I
emb = np.array([[0.8, 0.6, 0.1], [0.7, 0.7, 0.2]])   # two embeddings
bias = np.array([1.0, 0.0, 0.0])               # a direction to remove (unit length)
clean = emb - np.outer(emb @ bias, bias)       # subtract each vector's projection on it
print(clean.tolist(), (clean @ bias).tolist())

# covariance, PCA and SVD
import numpy as np
rng = np.random.default_rng(0)
t = rng.normal(size=200)
X = np.column_stack([t, 0.5 * t + 0.1 * rng.normal(size=200)])   # 2 features that move together
Xc = X - X.mean(axis=0)                                          # centre first
C = Xc.T @ Xc / (len(Xc) - 1)                                     # covariance matrix
vals, vecs = np.linalg.eigh(C)                                    # symmetric -> eigh, values ascending
print(C.round(3).tolist(), vals.round(4), (vals >= 0).all())      # covariance: eigenvalues never negative
pc1 = vecs[:, -1]
print('PC1', pc1.round(3), 'explains %.1f percent' % (100 * vals[-1] / vals.sum()))
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print('SVD', Vt[0].round(3), (s ** 2 / (len(Xc) - 1)).round(4))   # same direction, same variances
X1 = np.outer(U[:, 0] * s[0], Vt[0])                               # rank-1 copy
print('rank-1 error %.1f percent' % (100 * np.linalg.norm(Xc - X1) / np.linalg.norm(Xc)))
d, r = 4096, 8
print('LoRA on a 4096 x 4096 matrix, rank 8:', d * d, 'vs', 2 * d * r, '=', round(100 * 2 * d * r / (d * d), 2), 'percent')

# practice: solutions (each runs on its own)
${PY_PRACTICE}`;

// ---------------------------------------------------------------- snippets + real outputs
const PY_VEC = `import numpy as np
v = np.array([3, 1, 2])
print(v)
print(v.shape)
print(v[0], v[-1])
house = np.array([3, 120, 15])   # rooms, m², age in years
print(house * 2)`;
const OUT_VEC = `[3 1 2]
(3,)
3 2
[  6 240  30]`;

const PY_ADD = `v = np.array([3, 1, 2])
u = np.array([1, 2, 1])
print(v + u)
print(2 * v)
print(v - u)
a, b = np.array([3, 1]), np.array([1, 2])
print(a + b)`;
const OUT_ADD = `[4 3 3]
[6 2 4]
[ 2 -1  1]
[4 3]`;

const PY_NORM = `v = np.array([3, 1, 2])
print(v ** 2, (v ** 2).sum())
print(np.linalg.norm(v))
unit = v / np.linalg.norm(v)
print(unit.round(2))
print(np.linalg.norm(unit))`;
const OUT_NORM = `[9 1 4] 14
3.7416573867739413
[0.8  0.27 0.53]
1.0`;

const PY_COS = `def cos_sim(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

king  = np.array([0.9, 0.4])
queen = np.array([0.8, 0.55])
apple = np.array([-0.2, 0.95])
print(king @ queen)
print(round(cos_sim(king, queen), 2))
print(round(cos_sim(king, apple), 2))`;
const OUT_COS = `0.9400000000000002
0.98
0.21`;

const PY_MAT = `M = np.array([[1, 0, 2],
              [0, 1, 1],
              [2, 1, 0]])
print(M.shape)
print(M[0])
print(M[:, 2])
print(M[2, 0])`;
const OUT_MAT = `(3, 3)
[1 0 2]
[2 1 0]
2`;

const PY_ROW = `print(M[0] * v)     # pairs multiplied
print(M[0] @ v)     # ... and added up`;
const OUT_ROW = `[3 0 4]
7`;

const PY_MV = `print([M[i] @ v for i in range(3)])
print(M @ v)`;
const OUT_MV = `[7, 3, 7]
[7 3 7]`;

const PY_MM = `A = np.array([[1, 2, 0],
              [0, 1, 3]])
B = np.array([[1, 0],
              [2, 1],
              [0, 4]])
print(A.shape, B.shape)
print(A @ B)
print((A @ B).shape)
print(A[1] @ B[:, 1])`;
const OUT_MM = `(2, 3) (3, 2)
[[ 5  2]
 [ 2 13]]
(2, 2)
13`;

const PY_T = `T = np.array([[2, 1],
              [0, 1]])
for p in [(1, 0), (0, 1), (1, 1), (-1, 1)]:
    print(p, "→", T @ np.array(p))`;
const OUT_T = `(1, 0) → [2 0]
(0, 1) → [1 1]
(1, 1) → [3 1]
(-1, 1) → [-1  1]`;

const PY_EIG = `vals, vecs = np.linalg.eig(T)
print(vals)
print(vecs.round(3))
print(T @ np.array([1, 0]))
print(T @ np.array([1, -1]))
print(T @ np.array([0, 1]))`;
const OUT_EIG = `[2. 1.]
[[ 1.    -0.707]
 [ 0.     0.707]]
[2 0]
[ 1 -1]
[1 1]`;

const PY_INV = `A = np.array([[1, 2, 0], [0, 1, 3]])
print(A.T.shape, (A @ A.T).shape, (A.T @ A).shape)
T = np.array([[2, 1], [0, 1]])
I = np.eye(2)
print(I @ np.array([3, 1]))
Tinv = np.linalg.inv(T)
print(Tinv)
print(Tinv @ np.array([3, 1]))          # undo the move
print(np.linalg.det(T).round(2))
S = np.array([[1, 2], [2, 4]])           # row 1 = 2 × row 0
print(np.linalg.det(S).round(2), np.linalg.matrix_rank(S))
b = np.array([5, 3])
print(np.linalg.solve(T, b))             # x with T @ x = b
X = np.array([[1.0, 2.0], [0.0, 1.0], [2.0, 2.0], [1.0, 0.0]])  # batch: 4 rows
W = np.array([[1.0, -1.0], [0.5, 0.5], [0.0, 1.0]])
bias = np.array([0.0, 1.0, -1.0])
H = X @ W.T + bias                       # (4, 2) @ (2, 3) + (3,)
print(H.shape)
print(H)`;
const OUT_INV = `(3, 2) (2, 2) (3, 3)
[3. 1.]
[[ 0.5 -0.5]
 [ 0.   1. ]]
[1. 1.]
2.0
0.0 1
[1. 3.]
(4, 3)
[[-1.   2.5  1. ]
 [-1.   1.5  0. ]
 [ 0.   3.   1. ]
 [ 1.   1.5 -1. ]]`;

const PY_LAYER = `x = np.array([1.0, 2.0])            # input: 2 features
W = np.array([[0.5, -1.0],
              [1.0,  0.5],
              [-0.5, 0.25]])        # 3 neurons × 2 inputs
b = np.array([0.5, 0.0, 0.0])
z = W @ x + b
print(z)
h = np.maximum(0, z)               # ReLU: negatives become 0
print(h)`;
const OUT_LAYER = `[-1.  2.  0.]
[0. 2. 0.]`;

// ---------------------------------------------------------------- interview and practice
// added in December 2026 after a gap check (Python 3.13, NumPy 2.5.5, SciPy 1.18.1, SymPy)
const PY_PROJ = `import numpy as np
a, d = np.array([3.0, 4.0]), np.array([1.0, 1.0])
proj = (a @ d) / (d @ d) * d                 # the shadow of a on the direction d
rest = a - proj
print(proj, rest, round(float(rest @ d), 10))  # what is left is orthogonal to d: dot = 0
x, y = np.array([1, 2, 3]), np.array([4, 5, 6])
print(x * y, x @ y)                           # element-wise (Hadamard) vs dot product
B = np.array([[1, 2], [2, 4], [3, 6]])        # column 2 = 2 x column 1
print(np.linalg.matrix_rank(B), np.linalg.matrix_rank(np.eye(3)))
Q, R = np.linalg.qr(np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]))
print((np.round(Q.T @ Q, 6) + 0.0).tolist())          # orthonormal columns: Qᵀ Q = I
emb = np.array([[0.8, 0.6, 0.1], [0.7, 0.7, 0.2]])   # two embeddings
bias = np.array([1.0, 0.0, 0.0])               # a direction to remove (unit length)
clean = emb - np.outer(emb @ bias, bias)       # subtract each vector's projection on it
print(clean.tolist(), (clean @ bias).tolist())`;
const OUT_PROJ = `[3.5 3.5] [-0.5  0.5] 0.0
[ 4 10 18] 32
1 3
[[1.0, 0.0], [0.0, 1.0]]
[[0.0, 0.6, 0.1], [0.0, 0.7, 0.2]] [0.0, 0.0]`;
const PY_SVD = `import numpy as np
rng = np.random.default_rng(0)
t = rng.normal(size=200)
X = np.column_stack([t, 0.5 * t + 0.1 * rng.normal(size=200)])   # 2 features that move together
Xc = X - X.mean(axis=0)                                          # centre first
C = Xc.T @ Xc / (len(Xc) - 1)                                     # covariance matrix
vals, vecs = np.linalg.eigh(C)                                    # symmetric -> eigh, values ascending
print(C.round(3).tolist(), vals.round(4), (vals >= 0).all())      # covariance: eigenvalues never negative
pc1 = vecs[:, -1]
print('PC1', pc1.round(3), 'explains %.1f percent' % (100 * vals[-1] / vals.sum()))
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print('SVD', Vt[0].round(3), (s ** 2 / (len(Xc) - 1)).round(4))   # same direction, same variances
X1 = np.outer(U[:, 0] * s[0], Vt[0])                               # rank-1 copy
print('rank-1 error %.1f percent' % (100 * np.linalg.norm(Xc - X1) / np.linalg.norm(Xc)))
d, r = 4096, 8
print('LoRA on a 4096 x 4096 matrix, rank 8:', d * d, 'vs', 2 * d * r, '=', round(100 * 2 * d * r / (d * d), 2), 'percent')`;
const OUT_SVD = `[[0.929, 0.458], [0.458, 0.236]] [0.0084 1.1563] True
PC1 [-0.895 -0.445] explains 99.3 percent
SVD [-0.895 -0.445] [1.1563 0.0084]
rank-1 error 8.5 percent
LoRA on a 4096 x 4096 matrix, rank 8: 16777216 vs 65536 = 0.39 percent`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const LA_QA = [
  card('1. What is a vector, and why does AI use them?', 'An ordered list of numbers, like [3, 1, 2] (step 1). Anything a model reads becomes vectors: a row of features, an image’s pixels, a word’s embedding. Adding and scaling them works entry by entry (step 2).'),
  card('2. What is the dot product, and what does it tell you?', 'Multiply matching entries and add: M[0] · v = 1·3 + 0·1 + 2·2 = 7 (step 6). It is large when two vectors point the same way, 0 when they are at right angles, negative when they point apart.'),
  card('3. What is cosine similarity, and why use it for embeddings?', 'The dot product divided by both lengths, so only direction counts: from −1 to 1. king vs queen 0.98, king vs apple 0.21 (step 4). It ignores length, so a long text and a short one on the same topic still match. If vectors are normalised to length 1, cosine is just the dot product.'),
  card('4. What is a norm?', 'A vector’s length. The L2 norm of [3, 1, 2] is √14 ≈ 3.74 (step 3); the L1 norm adds absolute values. Dividing by the norm gives a unit vector. Norms also measure the size of weights in regularisation (L1 = Lasso, L2 = Ridge).'),
  card('5. When can you multiply two matrices, and what shape comes out?', 'The inner sizes must match: (2, 3) @ (3, 2) works and gives (2, 2) (step 8). Each cell is row i of the first · column j of the second. Order matters: A @ B is usually not B @ A.'),
  card('6. What does a matrix do to a vector?', 'It moves it: every point lands somewhere new, and lines stay lines. T sends (1, 0) to [2, 0] and (0, 1) to [1, 1] (step 9). Its columns tell you where the basic directions go.'),
  card('7. What are eigenvectors and eigenvalues, and where are they used?', 'Directions a matrix only stretches: T v = λ v. For T, [1, 0] stretches by 2 and [1, −1] by 1 (step 10). PCA keeps the eigenvectors of the covariance matrix with the largest eigenvalues to cut dimensions.'),
  card('8. What is an inverse, and when does it not exist?', 'T⁻¹ undoes T: T⁻¹ @ [3, 1] = [1, 1] (step 11). It does not exist when the matrix flattens space: determinant 0, rank below full, as with S whose rows are copies. In code, use np.linalg.solve or least squares rather than inv.'),
  card('9. Write one neural-network layer in linear algebra.', 'h = ReLU(W @ x + b): each row of W is a neuron, b shifts each score, ReLU zeroes negatives. With x = [1, 2] the output was [0, 2, 0] (step 12). For a batch, X @ W.T + b runs every row at once.'),
  card('10. What are broadcasting, rank and low-rank, in one line each?', 'Broadcasting: NumPy stretches a smaller array to fit, such as adding a (3,) bias to every row of a (4, 3) batch. Rank: the number of independent directions a matrix keeps. Low-rank: a big matrix written as two thin ones, the idea behind LoRA fine-tuning (step 11).'),
  card('11. What is a projection, and when are two vectors orthogonal?', 'The projection of a on d is (a·d / d·d) d, the part of a along d; [3, 4] on [1, 1] is [3.5, 3.5]. Two vectors are orthogonal when their dot product is 0, as the leftover [−0.5, 0.5] is with d. Subtracting projections removes a direction from embeddings (step 13).'),
  card('12. What is the rank of a matrix, and why does low rank matter in AI?', 'The number of independent columns (or rows). A matrix with one column twice another has rank 1. LoRA learns a low-rank update B·A instead of a full matrix: rank 8 on 4,096 × 4,096 trains 0.39 percent of the numbers (steps 13 and 14).'),
  card('13. How does PCA work, and how is it related to SVD?', 'Centre the data, find the directions of greatest variance (eigenvectors of the covariance matrix, or the right singular vectors of the centred data from SVD), sort by variance and keep the top k. Both gave [−0.895, −0.445] explaining 99.3 percent (step 14).'),
];

const LA_PRACTICE = [
  card('1. Dot product, length and cosine', 'a = [1, 2, 2] and b = [2, 0, 1]. Compute a · b, both lengths and the cosine similarity on paper.'),
  card('2. Will the shapes fit?', 'A batch X is (32, 784) and weights W are (784, 128). What shape is X @ W? Why does W @ X fail?'),
  card('3. Matrix times vector by hand', 'M = [[2, 0, 1], [1, 3, 0]] and v = [1, 2, 3]. Compute M @ v row by row.'),
  card('4. Solve a system', '2 apples and 1 banana cost 5; 1 apple and 3 bananas cost 10. Write it as A @ x = cost and solve for each price.'),
  card('5. Rotate, then search', 'Turn p = (3, 4) by 90° with R = [[0, −1], [1, 0]]: is its length kept? Then find the word vector nearest to the query [0.85, 0.5] by cosine similarity.'),
  card('6. Projections', 'Project a = [2, 3] onto [1, 0] and onto [1, 1].'),
  card('7. Rank', 'What is the rank of [[1, 2, 3], [2, 4, 6], [1, 0, 1]]?'),
  card('8. LoRA size', 'A LoRA adapter of rank 4 on a 768 × 768 matrix: how many trainable numbers, and what share of the full matrix?'),
  card('9. Say it out loud', 'Explain to another web developer, with no symbols, how a search box can find “cheap flights” when you typed “budget airfare”, using vectors and cosine similarity.', 'keep'),
];

// ---------------------------------------------------------------- data
const v = [3, 1, 2];
const u = [1, 2, 1];
const M = [[1, 0, 2], [0, 1, 1], [2, 1, 0]];
const Mv = M.map((r) => r.reduce((s, m, j) => s + m * v[j], 0)); // [7, 3, 7]
const A = [[1, 2, 0], [0, 1, 3]];
const B = [[1, 0], [2, 1], [0, 4]];
const AB = A.map((r) => B[0].map((_, j) => r.reduce((s, x, k) => s + x * B[k][j], 0))); // [[5, 2], [2, 13]]
const T = [[2, 1], [0, 1]];
const move = ([x, y]: [number, number]): [number, number] => [T[0][0] * x + T[0][1] * y, T[1][0] * x + T[1][1] * y];
const rowName = (i: number) => `row ${i}`;
const PTS: [number, number][] = [[1, 0], [0, 1], [1, 1], [-1, 1]];
const words: [string, number, number, Tone][] = [['king', 0.9, 0.4, ''], ['queen', 0.8, 0.55, 'keep'], ['apple', -0.2, 0.95, 'a']];
const rowTerms = (r: number[]) => r.map((m, j) => `${m}·${v[j]}`).join(' + ');

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '01-linear-algebra',
  code,
  factsTitle: 'Shapes and results',
  factsFoot: 'An m × n matrix times an n-vector costs m · n multiplications.',
  steps: [
  {
    label: 'Vectors',
    title: 'A vector is a list of numbers',
    kind: 'Concept',
    body: [
      'A <strong>vector</strong> is an ordered list of numbers. <code>v = [3, 1, 2]</code> has 3 <strong>entries</strong> (or components); like a Python list, they are counted from index 0. In NumPy you make one with <code>np.array</code>, and <code>v.shape</code> tells you its size: <code>(3,)</code>, three numbers in one row.',
      'Each position has a fixed meaning that you decide. A house can be <code>[rooms, m², age]</code> = <code>[3, 120, 15]</code>. Two numbers can be read as a point on a flat plane, three as a point in space; with 768 numbers you cannot draw it any more, but all the maths stays the same.',
      'NumPy works on the whole vector at once: <code>house * 2</code> doubles every entry, with no loop.',
    ],
    example: { title: 'Read the vector', steps: [
      '<code>v[0]</code> is 3, <code>v[1]</code> is 1, <code>v[2]</code> is 2 (and <code>v[-1]</code> is also 2, the last one).',
      '<code>v.shape</code> is <code>(3,)</code>: one axis with 3 numbers.',
      '<code>house * 2</code> → [3·2, 120·2, 15·2] = <strong>[6, 240, 30]</strong>.',
    ] },
    note: { title: 'In AI', text: 'Models only ever see vectors: a word, an image, a user and a house all become lists of numbers before a model can use them.' },
    plain: [
      { term: 'vector', means: 'An ordered list of numbers, where each position means one thing.', everyday: 'A house written as [rooms, m², age] = [3, 120, 15].', ai: 'Every word, image or user becomes a vector before a model can use it.' },
      { term: 'entry / index (v[0], v[-1])', means: 'An entry is one number in the vector; its index is its position, counted from 0. v[-1] is the last one.', everyday: 'Seats numbered 0, 1, 2 in a row: in [3, 1, 2], seat 0 holds 3 and the last seat holds 2.', ai: 'A model reads the same index of every input as the same kind of fact.' },
      { term: 'shape (3,)', means: 'The size of an array. (3,) means one line of 3 numbers.', everyday: 'An egg box with one row of 3 eggs.', ai: 'Most AI code errors are shape mismatches, so checking .shape is a daily habit.' },
      { term: 'NumPy array', means: 'Python’s fast list of numbers that does maths on every entry at once, with no loop.', everyday: 'house * 2 turns [3, 120, 15] into [6, 240, 30] in one go.', ai: 'PyTorch and TensorFlow tensors work the same way.' },
    ],
    lines: span(code, 'v = np.array'),
    facts: [
      { label: 'v', value: '[3, 1, 2]' },
      { label: 'Entries', value: '3', hint: 'v.shape = (3,)', hot: true },
      { label: 'v[0]', value: '3' },
      { label: 'v[-1]', value: '2' },
    ],
    view: () => row(
      col(
        cells({ title: 'v', sub: 'vector · 3 entries', items: v, tone: (i) => (i === 0 ? 'hot' : '') }),
        cells({ title: 'house', sub: 'rooms, m², age', items: [3, 120, 15], tone: () => 'a',
          caption: 'Same idea, real meaning: each <strong>position</strong> is one fact about the house.' }),
      ),
      col(
        codeBox(PY_VEC, 'python', 'vectors.py'),
        output(OUT_VEC, { title: 'Output', tone: (i) => (i === 3 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Add & scale',
    title: 'Adding and scaling vectors',
    kind: 'Concept',
    body: [
      'Two vectors of the same length are added <strong>entry by entry</strong>: index 0 with index 0, index 1 with index 1, and so on. The table shows each index as a row. Subtraction works the same way.',
      '<strong>Scaling</strong> means multiplying by one number: <code>2 * v</code> multiplies every entry by 2. The vector points the same way and is twice as long.',
      'On the plane (with 2-number vectors so we can draw them): to add <code>b</code> to <code>a</code>, put the tail of <code>b</code> on the tip of <code>a</code>. Where it ends, <code>[4, 3]</code>, is <code>a + b</code>.',
    ],
    example: { steps: [
      'Index 0: 3 + 1 = 4. Index 1: 1 + 2 = 3. Index 2: 2 + 1 = 3 → v + u = <strong>[4, 3, 3]</strong>.',
      '2 * v → [2·3, 2·1, 2·2] = <strong>[6, 2, 4]</strong>.',
      'On the plane: walk 3 right and 1 up (a), then 1 right and 2 up (b) → you end at (4, 3).',
    ] },
    note: { title: 'In AI', text: 'Famous example: vector(king) − vector(man) + vector(woman) lands close to vector(queen). Adding and subtracting meaning really works on embeddings.' },
    plain: [
      { term: 'entry by entry', means: 'Add the numbers in the same position: first with first, second with second.', everyday: 'Two shopping trips: [3 apples, 1 pear] + [1 apple, 2 pears] = [4, 3].', ai: 'Models add a position vector to each word vector to mark where the word sits.' },
      { term: 'scaling (scalar)', means: 'Multiplying every entry by one plain number, called a scalar.', everyday: 'Doubling a recipe: [2 eggs, 1 cup] × 2 = [4 eggs, 2 cups].', ai: 'Training scales each correction by a small number before changing the model.' },
      { term: 'tip to tail', means: 'To add two arrows, start the second arrow where the first one ends.', everyday: 'Walk 3 right and 1 up, then 1 right and 2 up: you end at (4, 3).', ai: 'Shows how adding and subtracting meanings moves a word to a new spot.' },
      { term: 'embedding', means: 'A vector a model learns for a word or item, so similar things get similar numbers.', everyday: 'Map coordinates for words: king and queen sit close, apple far away.', ai: 'king − man + woman lands near queen because embeddings hold meaning.' },
    ],
    lines: span(code, 'u = np.array', '2 * v'),
    facts: [
      { label: 'v', value: '[3, 1, 2]' },
      { label: 'u', value: '[1, 2, 1]' },
      { label: 'v + u', value: '[4, 3, 3]', hot: true },
      { label: '2v', value: '[6, 2, 4]' },
    ],
    view: () => row(
      table({ title: 'entry by entry', cols: ['v', 'u', 'v + u', '2 * v'], lead: (i) => `[${i}]`, wave: true,
        rows: v.map((x, i) => [x, u[i], x + u[i], 2 * x]), colTone: (j) => (j === 2 ? 'keep' : j === 3 ? 'a' : '') }),
      plane({ x: [0, 5], y: [0, 4], unit: 40, title: 'a + b on the plane',
        arrows: [
          { to: [3, 1], label: 'a', side: 'below' },
          { from: [3, 1], to: [4, 3], label: 'b', at: [3.5, 2], tone: 'a', dash: true },
          { to: [4, 3], label: 'a + b', tone: 'keep', side: 'above' },
        ] }),
      col(
        codeBox(PY_ADD, 'python', 'add.py'),
        output(OUT_ADD, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'keep' : i === 1 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Length',
    title: 'The length of a vector',
    kind: 'Concept',
    body: [
      'Read <code>v</code> as an arrow from the origin to the point (3, 1, 2). Its <strong>length</strong>, called the <strong>norm</strong> and written ‖v‖, comes from Pythagoras: square each entry, add the squares, take the square root.',
      'Divide a vector by its own length and you get a <strong>unit vector</strong>: same direction, length exactly 1. This is called <strong>normalising</strong>. Each entry shrinks by the same factor, 3.74 here.',
    ],
    example: { steps: [
      'Squares: 3² = 9, 1² = 1, 2² = 4.',
      'Sum: 9 + 1 + 4 = 14.',
      '‖v‖ = √14 ≈ <strong>3.74</strong>.',
      'Unit vector: [3 / 3.74, 1 / 3.74, 2 / 3.74] ≈ <strong>[0.8, 0.27, 0.53]</strong>, and its length is 1.0.',
    ] },
    note: { title: 'Why unit vectors', text: 'Embeddings are usually normalised to length 1, so comparing them compares only direction (meaning), not size.' },
    plain: [
      { term: 'norm ‖v‖', means: 'The length of a vector: square each entry, add them, take the square root. ‖v‖ is read “norm of v”.', everyday: 'v = [3, 1, 2]: 9 + 1 + 4 = 14, and √14 ≈ 3.74.', ai: 'Used to check how big a model’s updates are, and to cut them down if too big.' },
      { term: 'square root (√) / Pythagoras', means: '√x is the number that times itself gives x. Pythagoras: a diagonal’s length is √(a² + b²).', everyday: 'Walk 3 m east and 4 m north: you are √(9 + 16) = 5 m from the start.', ai: 'The distance between two embeddings is worked out the same way.' },
      { term: 'origin', means: 'The point where every axis is 0, like (0, 0) or (0, 0, 0); every arrow starts there.', everyday: 'The corner of a room you measure everything from.', ai: 'An all-zero vector sits at the origin and has no direction.' },
      { term: 'unit vector / normalising', means: 'A vector of length exactly 1. Normalising means dividing a vector by its length to get one.', everyday: '[3, 1, 2] / 3.74 ≈ [0.8, 0.27, 0.53]: same direction, length 1.', ai: 'Embeddings are normalised so comparing them compares only meaning.' },
    ],
    lines: span(code, 'np.linalg.norm(v)', 'v / np.linalg.norm'),
    facts: [
      { label: 'v', value: '[3, 1, 2]' },
      { label: '‖v‖', value: '3.74', hint: '√14', hot: true },
      { label: 'v / ‖v‖', value: '[0.8, 0.27, 0.53]' },
      { label: 'Its length', value: '1.0' },
    ],
    view: () => row(
      col(
        table({ title: 'norm, step by step', cols: ['v', 'v²', 'v / ‖v‖'], lead: (i) => `[${i}]`, wave: true,
          rows: v.map((x) => [x, x * x, (x / Math.hypot(...v)).toFixed(2)]), colTone: (j) => (j === 1 ? 'hot' : j === 2 ? 'keep' : '') }),
        callout('9 + 1 + 4 = 14 → ‖v‖ = √14 ≈ <strong>3.74</strong>'),
      ),
      col(
        codeBox(PY_NORM, 'python', 'norm.py'),
        output(OUT_NORM, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Similarity',
    title: 'Dot product: how alike are two vectors?',
    kind: 'Concept',
    body: [
      'The <strong>dot product</strong> <code>a @ b</code> multiplies matching entries and adds them up. It is large when the two vectors point the same way.',
      'Divide it by both lengths and you get the <strong>cosine similarity</strong>: the cosine of the angle between the arrows. <strong>1</strong> means same direction, <strong>0</strong> means at right angles (unrelated), <strong>−1</strong> means opposite.',
      'On the plane, king and queen point almost the same way: 0.98. Apple points somewhere else: 0.21. These are toy 2-number “embeddings”, but real ones are compared exactly like this.',
    ],
    example: { steps: [
      'king · queen = 0.9·0.8 + 0.4·0.55 = 0.72 + 0.22 = <strong>0.94</strong> (Python prints 0.9400000000000002: a tiny rounding error in floats).',
      '‖king‖ = √(0.81 + 0.16) ≈ 0.985, ‖queen‖ = √(0.64 + 0.3025) ≈ 0.971.',
      'cos = 0.94 / (0.985 · 0.971) ≈ <strong>0.98</strong>.',
    ] },
    note: { title: 'In AI', text: 'Semantic search, recommendations and RAG all rank results by cosine similarity between embedding vectors.' },
    plain: [
      { term: 'dot product (a · b, a @ b)', means: 'Multiply matching entries, then add the results into one number.', everyday: '[0.9, 0.4] · [0.8, 0.55] = 0.72 + 0.22 = 0.94.', ai: 'Attention in transformers scores words with dot products.' },
      { term: 'cosine similarity', means: 'Dot product divided by both lengths: 1 = same direction, 0 = right angle, −1 = opposite.', everyday: 'Two arrows both pointing north-east score 1; one north and one east score 0.', ai: 'Search and recommendations rank results by cosine similarity.' },
      { term: 'semantic search / RAG', means: 'Finding text by meaning, not exact words. RAG feeds the found text to a chatbot before it answers.', everyday: 'Asking a librarian for “sad dog stories” and getting books that never use those words.', ai: 'Lets a chatbot answer from your own documents.' },
      { term: 'float rounding error', means: 'Computers store decimals in binary, so tiny errors appear, like 0.9400000000000002.', everyday: '1/3 written as 0.333 is never exactly a third.', ai: 'Models often use less exact numbers on purpose, trading tiny errors for speed.' },
    ],
    lines: span(code, 'def cos_sim', 'cos_sim(king'),
    facts: [
      { label: 'king · queen', value: '0.94' },
      { label: 'cos(king, queen)', value: '0.98', hot: true },
      { label: 'cos(king, apple)', value: '0.21' },
      { label: 'Range', value: '−1 … 1' },
    ],
    view: () => row(
      plane({ x: [-0.5, 1.5], y: [0, 1], unit: 180, step: 0.5, title: 'three word vectors',
        arrows: words.map(([w, x, y, tone]) => ({ to: [x, y] as [number, number], label: w === 'king' ? 'king' : `${w} · cos ${w === 'queen' ? '0.98' : '0.21'}`, tone, side: w === 'apple' ? 'above' as const : 'right' as const })) }),
      col(
        codeBox(PY_COS, 'python', 'similar.py'),
        output(OUT_COS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Matrices',
    title: 'A matrix is a grid of numbers',
    kind: 'Concept',
    body: [
      'A <strong>matrix</strong> is a grid: rows and columns. <code>M</code> below has 3 rows and 3 columns, so its <strong>shape</strong> is <code>(3, 3)</code>, always rows first. You can also read it as 3 row vectors stacked on top of each other.',
      'One number is found by its row and column: <code>M[2, 0]</code> is row 2, column 0 → 2. <code>M[0]</code> is a whole row, and <code>M[:, 2]</code> is a whole column (the <code>:</code> means “every row”).',
      'A matrix is a machine: it takes a vector in and gives a vector out. The next three steps show how.',
    ],
    example: { steps: [
      '<code>M.shape</code> → (3, 3): 3 rows, 3 columns, 9 numbers.',
      '<code>M[0]</code> → the top row, [1, 0, 2].',
      '<code>M[:, 2]</code> → column 2 from every row: 2, 1, 0.',
      '<code>M[2, 0]</code> → row 2, column 0 → <strong>2</strong>.',
    ] },
    note: { title: 'In AI', text: 'A dataset is a matrix: one row per example, one column per feature. A model’s weights are matrices too.' },
    plain: [
      { term: 'matrix', means: 'A grid of numbers in rows and columns.', everyday: 'A spreadsheet: one row per house, one column per fact.', ai: 'A dataset and a model’s weights are both matrices.' },
      { term: 'shape (rows, cols)', means: 'The size of a grid, rows first: (3, 3) means 3 rows and 3 columns, 9 numbers.', everyday: 'A cinema block with 2 rows of 5 seats has shape (2, 5).', ai: 'A (4096, 4096) weight matrix holds about 16.8 million numbers.' },
      { term: 'M[i, j] and M[:, j]', means: 'M[i, j] is the number at row i, column j. The colon : means “every row”, so M[:, 2] is column 2.', everyday: 'Ticket “row 2, seat 0” is one seat; “seat 2 in every row” is a whole column.', ai: 'X[:, j] picks one feature from every example in a dataset.' },
      { term: 'feature / weights', means: 'A feature is one measured fact (one column). Weights are the numbers a model learns.', everyday: 'Features: rooms, size, age. Weights: how much each one counts toward the price.', ai: 'Training a model means finding good weights.' },
    ],
    lines: span(code, 'M = np.array', '[2, 1, 0]])'),
    facts: [
      { label: 'Shape', value: '(3, 3)', hint: 'rows, cols', hot: true },
      { label: 'M[0]', value: '[1, 0, 2]' },
      { label: 'M[:, 2]', value: '[2, 1, 0]' },
      { label: 'M[2, 0]', value: '2' },
    ],
    view: () => row(
      table({ title: 'M', sub: 'shape (3, 3)', cols: ['col 0', 'col 1', 'col 2'], lead: rowName, rows: M, wave: true,
        cellTone: (i, j) => (i === 2 && j === 0 ? 'a' : i === 0 ? 'hot' : j === 2 ? 'keep' : ''),
        caption: 'Blue: <code>M[0]</code>. Green: <code>M[:, 2]</code>. Amber: <code>M[2, 0]</code>.' }),
      col(
        codeBox(PY_MAT, 'python', 'matrix.py'),
        output(OUT_MAT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : i === 3 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Row · v',
    title: 'One row times the vector',
    kind: 'Step',
    body: [
      'Multiplying a matrix by a vector is done <strong>one row at a time</strong>. Take row 0 of <code>M</code> and line it up with <code>v</code>: index 0 with index 0, and so on.',
      'Multiply each pair, then add the products. That is the <strong>dot product</strong> from the similarity step, between row 0 and <code>v</code>. The answer, 7, becomes entry 0 of the result.',
      'This only works when the row and the vector have the same length. Otherwise the pairs do not line up and NumPy raises an error.',
    ],
    example: { steps: [
      'Pair 0: 1 · 3 = 3.',
      'Pair 1: 0 · 1 = 0.',
      'Pair 2: 2 · 2 = 4.',
      'Add: 3 + 0 + 4 = <strong>7</strong>.',
    ] },
    note: { title: 'Notice', text: 'A 0 in the row means that entry of v is ignored. The matrix decides how much of each input goes into each output.' },
    plain: [
      { term: 'product / sum', means: 'A product is the answer to a multiplication; a sum is the answer to an addition.', everyday: 'On a bill, price × quantity per item gives products; the total is their sum.', ai: 'A neuron’s output starts as a sum of products of inputs and weights.' },
      { term: 'row · vector', means: 'The dot product of one row of a matrix with the vector; it gives one number.', everyday: 'Buy [1, 0, 2] items at prices [3, 1, 2]: 3 + 0 + 4 = 7 to pay.', ai: 'One row of a weight matrix is one neuron scoring the input.' },
      { term: 'same length rule', means: 'Both lists need the same number of entries, so every pair lines up.', everyday: 'You cannot pair 3 dancers with only 2 partners.', ai: 'A “shapes not aligned” error in NumPy means this rule was broken.' },
    ],
    lines: span(code, '# one row', 'r0 = M[0]'),
    facts: [
      { label: 'M[0]', value: '[1, 0, 2]' },
      { label: 'v', value: '[3, 1, 2]' },
      { label: 'Products', value: '[3, 0, 4]' },
      { label: 'Sum', value: '7', hot: true },
    ],
    view: () => col(
      row(
        table({ title: 'M[0] paired with v', cols: ['M[0]', 'v', 'product'], lead: (j) => `[${j}]`, wave: true,
          rows: v.map((x, j) => [M[0][j], x, M[0][j] * x]), colTone: (j) => (j === 2 ? 'hot' : '') }),
        arrow('add them up'),
        callout('3 + 0 + 4 = <strong>7</strong>', 'keep'),
        arrow('entry 0'),
        cells({ title: 'M @ v', sub: 'so far', items: ['7', '·', '·'], tone: (i) => (i === 0 ? 'keep' : 'drop') }),
      ),
      row(
        codeBox(PY_ROW, 'python', 'row.py'),
        output(OUT_ROW, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'hot') }),
      ),
    ),
  },
  {
    label: 'M @ v',
    title: 'Every row: the matrix-vector product',
    kind: 'Step',
    body: [
      'Do the same for every row: row 0 · v, row 1 · v, row 2 · v. Each row gives <strong>one number</strong> of the answer, so a matrix with 3 rows gives a vector with 3 entries.',
      '<code>M @ v</code> does all the rows at once (the <code>@</code> sign means matrix multiplication). The list comprehension in the code does it row by row, to show that the answers are the same.',
      'The shapes must fit: <code>(3, 3) @ (3,) → (3,)</code>. The inner numbers (columns of M, length of v) must match; the outer one (rows of M) is the size of the answer.',
    ],
    example: { steps: [
      'Row 0: 1·3 + 0·1 + 2·2 = <strong>7</strong>.',
      'Row 1: 0·3 + 1·1 + 1·2 = <strong>3</strong>.',
      'Row 2: 2·3 + 1·1 + 0·2 = <strong>7</strong>.',
      'M @ v = [7, 3, 7]: 9 multiplications in total (3 rows × 3 columns).',
    ] },
    note: { title: 'In AI', text: 'This one operation, repeated billions of times, is most of the work a neural network does.' },
    plain: [
      { term: '@ (matrix multiplication)', means: 'Python’s sign for matrix multiplication: M @ v does every row · v at once.', everyday: 'Working out 3 shop bills in one go instead of one by one.', ai: 'Model code is full of @ or its twin, matmul.' },
      { term: 'matrix-vector product', means: 'A matrix times a vector: one dot product per row, so one number per row.', everyday: 'A 3-row matrix times [3, 1, 2] gives 3 numbers: [7, 3, 7].', ai: 'Most of the work a neural network does.' },
      { term: 'inner / outer sizes', means: 'In (3, 3) @ (3,), the touching (inner) sizes must match; the outer one is the answer’s size.', everyday: '(3 rows, 3 cols) @ (3 numbers) → 3 numbers out.', ai: 'Reading shapes this way tells you a layer’s output size before running it.' },
      { term: 'list comprehension', means: 'Python’s one-line loop that builds a list, like [f(i) for i in range(3)].', everyday: '“For each of the 3 rows, write down row · v” in one line.', ai: 'Common in data-prep code before the data becomes arrays.' },
    ],
    lines: span(code, '# every row', 'Mv = M @ v'),
    facts: [
      { label: 'Shapes', value: '(3, 3) @ (3,)' },
      { label: 'Result', value: '[7, 3, 7]', hot: true },
      { label: 'Multiplications', value: '9', hint: '3 × 3' },
    ],
    view: () => col(
      row(
        table({ title: 'M', cols: ['col 0', 'col 1', 'col 2'], lead: rowName, rows: M, wave: true,
          check: { head: 'row · v', cell: (i) => `${rowTerms(M[i])} = <b>${Mv[i]}</b>`, tone: () => 'keep' } }),
        arrow('one number per row'),
        cells({ title: 'M @ v', items: Mv, tone: () => 'keep' }),
      ),
      row(
        codeBox(PY_MV, 'python', 'matvec.py'),
        output(OUT_MV, { title: 'Output', tone: () => 'keep' }),
      ),
      callout(`v = [${v.join(', ')}] · shapes: (3, 3) @ (3,) → (3,)`),
    ),
  },
  {
    label: 'M @ M',
    title: 'Matrix times matrix',
    kind: 'Step',
    body: [
      'To multiply two matrices, use the same rule for every cell of the answer: <strong>cell [i, j] = row i of A · column j of B</strong>. Each cell is one dot product.',
      'The shapes must fit: A is <code>(2, 3)</code> and B is <code>(3, 2)</code>. The inner 3s match (a row of A and a column of B both have 3 numbers). The outer numbers give the shape of the answer: <code>(2, 2)</code>.',
      'Order matters: <code>A @ B</code> is usually not the same as <code>B @ A</code> (here that would even be a different shape, 3 × 3).',
    ],
    example: { steps: [
      '[0, 0]: row 0 of A [1, 2, 0] · column 0 of B [1, 2, 0] = 1 + 4 + 0 = <strong>5</strong>.',
      '[0, 1]: [1, 2, 0] · [0, 1, 4] = 0 + 2 + 0 = <strong>2</strong>.',
      '[1, 0]: [0, 1, 3] · [1, 2, 0] = 0 + 2 + 0 = <strong>2</strong>.',
      '[1, 1]: [0, 1, 3] · [0, 1, 4] = 0 + 1 + 12 = <strong>13</strong>.',
    ] },
    note: { title: 'In AI', text: 'A batch of inputs is a matrix (one row per example), so a whole batch goes through a layer as one matrix × matrix product: that is why GPUs are so fast at it.' },
    plain: [
      { term: 'cell [i, j] = row i · column j', means: 'Each cell of A @ B is the dot product of row i of A with column j of B.', everyday: 'Cell [1, 1]: [0, 1, 3] · [0, 1, 4] = 0 + 1 + 12 = 13.', ai: 'Attention compares every word with every other word in one matrix product.' },
      { term: 'order matters', means: 'A @ B is usually not the same as B @ A, and may not even have the same shape.', everyday: 'Socks then shoes is not the same as shoes then socks.', ai: 'A network’s layers must run in the right order, input first.' },
      { term: 'batch', means: 'A group of examples processed together, stacked as rows of a matrix.', everyday: 'Baking 12 cookies on one tray instead of one at a time.', ai: 'Models often train on batches of 32 or more examples at once.' },
      { term: 'GPU', means: 'A chip with thousands of small cores that do many multiplications at the same time.', everyday: 'A thousand cashiers each scanning one item, instead of one cashier scanning all.', ai: 'GPUs make training large models possible.' },
    ],
    lines: span(code, '# matrix × matrix', 'A @ B'),
    facts: [
      { label: 'A', value: '(2, 3)' },
      { label: 'B', value: '(3, 2)' },
      { label: 'A @ B', value: '(2, 2)', hot: true },
      { label: 'Cell [1, 1]', value: '13' },
    ],
    view: () => col(
      row(
        table({ title: 'A', sub: '(2, 3)', cols: ['0', '1', '2'], lead: rowName, rows: A, rowTone: (i) => (i === 1 ? 'hot' : '') }),
        table({ title: 'B', sub: '(3, 2)', cols: ['col 0', 'col 1'], rows: B, colTone: (j) => (j === 1 ? 'hot' : '') }),
        arrow('row · column'),
        table({ title: 'A @ B', sub: '(2, 2)', cols: ['col 0', 'col 1'], lead: rowName, rows: AB,
          cellTone: (i, j) => (i === 1 && j === 1 ? 'hot' : 'keep') }),
        callout('[1, 1] = [0, 1, 3] · [0, 1, 4]<br>= 0 + 1 + 12 = <strong>13</strong>'),
      ),
      row(
        codeBox(PY_MM, 'python', 'matmul.py'),
        output(OUT_MM, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 1 || i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Transform',
    title: 'A matrix moves points',
    kind: 'Concept',
    body: [
      'A 2 × 2 matrix times a 2-number vector gives another 2-number vector: a new point. So a matrix is a way to <strong>move every point of the plane</strong> at once. This is called a <strong>linear transformation</strong>. The plane shows what happens to the unit square: its corner (1, 0) goes to [2, 0], (0, 1) goes to [1, 1], and (1, 1) goes to [3, 1].',
      '<code>T = [[2, 1], [0, 1]]</code> doubles x and adds y to it, and leaves y as it is. Every grey point moves to its blue copy. The square grid gets stretched and slanted (a <em>shear</em>), but straight lines stay straight and the origin never moves. The point (−1, 1) happens to stay where it is: the next step explains why.',
    ],
    example: { steps: [
      'T @ [x, y] = [2x + y, y].',
      '(1, 0) → [2·1 + 0, 0] = <strong>[2, 0]</strong>.',
      '(1, 1) → [2·1 + 1, 1] = <strong>[3, 1]</strong>.',
      '(−1, 1) → [−2 + 1, 1] = <strong>[−1, 1]</strong>: this one did not move.',
    ] },
    note: { title: 'In AI', text: 'Each layer of a neural network moves its input points like this, so that by the last layer the classes are easy to separate.' },
    plain: [
      { term: 'linear transformation', means: 'Moving every point with a matrix: straight lines stay straight and the origin stays put.', everyday: 'Stretching a drawing on a rubber sheet pinned at one corner.', ai: 'Each layer’s W @ x is a linear transformation of its input.' },
      { term: 'unit square', means: 'The square with corners (0, 0), (1, 0), (1, 1), (0, 1); watching it shows what a matrix does.', everyday: 'A 1 × 1 floor tile you trace before and after the move.', ai: 'Pictures of what a layer does often show how a square grid gets bent.' },
      { term: 'shear', means: 'A slant: points slide sideways by an amount that depends on their height.', everyday: 'Pushing the top of a deck of cards sideways.', ai: 'Image training data is sometimes sheared so a model learns to ignore slant.' },
      { term: 'classes / separate', means: 'Classes are the groups to tell apart; separating them means a straight line can split them.', everyday: 'Red and blue marbles on a table that a ruler can divide.', ai: 'Layers move points until, say, cats and dogs can be split by one line.' },
    ],
    lines: span(code, '# a matrix moves points', 'T @ np.array'),
    facts: [
      { label: 'T', value: '[[2, 1], [0, 1]]' },
      { label: '(1, 0) →', value: '[2, 0]' },
      { label: '(1, 1) →', value: '[3, 1]', hot: true },
      { label: 'Origin', value: 'stays' },
    ],
    view: () => transformView(PTS),
  },
  {
    label: 'Eigenvectors',
    title: 'Eigenvectors: directions a matrix only stretches',
    kind: 'Result',
    body: [
      'Most points turn when <code>T</code> moves them: (0, 1) goes to [1, 1], a different direction. But points on two special lines stay on their line. Along <strong>[1, 0]</strong> everything is stretched <strong>×2</strong>; along <strong>[1, −1]</strong> nothing changes (<strong>×1</strong>).',
      'Those directions are the <strong>eigenvectors</strong> of T, and the stretch factors 2 and 1 are the <strong>eigenvalues</strong>. In symbols: <code>T v = λ v</code>, “T only scales v by λ”.',
      '<code>np.linalg.eig</code> finds them. It returns each eigenvector scaled to length 1, so [1, −1] comes out as [−0.707, 0.707]: the same line.',
    ],
    example: { steps: [
      'T @ [1, 0] = [2, 0] = <strong>2</strong> × [1, 0] → eigenvector, λ = 2.',
      'T @ [1, −1] = [1, −1] = <strong>1</strong> × [1, −1] → eigenvector, λ = 1.',
      'T @ [0, 1] = [1, 1]: not a multiple of [0, 1] → not an eigenvector.',
    ] },
    note: { title: 'In AI', text: 'PCA keeps the eigenvectors with the largest eigenvalues to shrink data to fewer dimensions while keeping most of its spread.' },
    plain: [
      { term: 'eigenvector', means: 'A direction a matrix only stretches or shrinks, never turns.', everyday: 'With T, [1, 0] becomes [2, 0]: same line, twice as long.', ai: 'PCA finds the main directions in data as eigenvectors.' },
      { term: 'eigenvalue (λ)', means: 'The stretch factor of an eigenvector. λ is the Greek letter lambda.', everyday: 'λ = 2 doubles the arrow; λ = 1 leaves it as it is.', ai: 'A large eigenvalue marks a direction where the data spreads a lot.' },
      { term: 'T v = λ v', means: 'Multiplying v by the matrix T gives the same result as multiplying v by the plain number λ.', everyday: 'T @ [1, −1] = [1, −1] = 1 × [1, −1].', ai: 'np.linalg.eig solves this to find every λ and its v.' },
      { term: 'PCA / dimensions', means: 'Dimensions = how many entries each vector has. PCA cuts them down, keeping the main directions.', everyday: 'Height and shoe size move together, so one number can stand in for both.', ai: 'Squeezes 768-number embeddings down to 2 so they can be plotted.' },
    ],
    lines: span(code, '# eigenvectors', 'vals, vecs'),
    facts: [
      { label: 'λ₁', value: '2', hint: 'along [1, 0]', hot: true },
      { label: 'λ₂', value: '1', hint: 'along [1, −1]' },
      { label: 'Rule', value: 'T v = λ v' },
      { label: '[0, 1]', value: 'turns', hint: 'not one' },
    ],
    view: () => row(
      plane({ x: [-2, 3], y: [-2, 2], unit: 44, title: 'T on three vectors',
        lines: [{ dir: [1, 0], tone: 'keep' }, { dir: [1, -1], tone: 'a' }],
        arrows: [
          { to: [2, 0], label: 'T[1, 0] = [2, 0]', at: [1.2, -0.45], tone: 'keep' },
          { to: [1, 0], tone: 'b' },
          { to: [1, -1], label: '[1, −1] stays', tone: 'a', side: 'right' },
          { to: [0, 1], tone: 'b', label: '[0, 1]', side: 'left' },
          { to: [1, 1], label: '→ [1, 1] turned', tone: 'drop', dash: true },
        ] }),
      col(
        table({ title: 'is T v a multiple of v?', cols: ['v', 'T @ v', 'λ'], wave: true,
          rows: [['[1, 0]', '[2, 0]', '2'], ['[1, -1]', '[1, -1]', '1'], ['[0, 1]', '[1, 1]', 'none']],
          rowTone: (i) => (i === 0 ? 'keep' : i === 1 ? 'a' : 'drop') }),
        codeBox(PY_EIG, 'python', 'eig.py'),
        output(OUT_EIG, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 3 ? 'keep' : i === 4 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Transpose + inverse',
    title: 'Transpose, identity, inverse, and a whole batch at once',
    kind: 'Step',
    body: [
      'The <strong>transpose</strong> <code>A.T</code> turns rows into columns: A is <code>(2, 3)</code>, so A.T is <code>(3, 2)</code>. You use it all the time to make shapes fit: <code>A @ A.T</code> is (2, 2) and <code>A.T @ A</code> is (3, 3).',
      'The <strong>identity</strong> matrix <code>I</code> (<code>np.eye</code>) has 1s on the diagonal and 0s elsewhere: <code>I @ v = v</code>, like multiplying by 1. The <strong>inverse</strong> <code>T⁻¹</code> undoes T: T moved (1, 1) to [3, 1], and T⁻¹ moves [3, 1] back to [1, 1]. <code>np.linalg.solve(T, b)</code> uses the same idea to find x with <code>T @ x = b</code>: here x = [1, 3] for b = [5, 3].',
      'Not every matrix has an inverse. In S = [[1, 2], [2, 4]] row 1 is just 2 × row 0, so S squashes the plane onto a line and the lost direction cannot come back. Its <strong>determinant</strong> (how much it scales area) is 0 and its <strong>rank</strong> (how many independent directions it keeps) is 1. T has determinant 2: it doubles areas.',
      'A <strong>batch</strong>: stack 4 inputs as the rows of X, shape (4, 2). Then <code>X @ W.T + b</code> runs all 4 through a 3-neuron layer at once, giving (4, 3). The bias b has shape (3,) and NumPy adds it to every row by itself; that is called <strong>broadcasting</strong>.',
    ],
    example: { title: 'Check the inverse by hand', steps: [
      'T⁻¹ = [[0.5, −0.5], [0, 1]].',
      'Row 0 · [3, 1] = 0.5·3 − 0.5·1 = <strong>1</strong>. Row 1 · [3, 1] = 0·3 + 1·1 = <strong>1</strong>. Back to [1, 1].',
      'solve(T, [5, 3]) = [1, 3]. Check: T @ [1, 3] = [2·1 + 1·3, 0·1 + 1·3] = [5, 3].',
      'Batch shapes: (4, 2) @ (2, 3) = (4, 3), then + (3,) on every row.',
    ] },
    note: { title: 'In AI', text: 'Code that trains models is full of .T and batch shapes; most bugs are shape bugs. Linear regression has an exact answer, w = (XᵀX)⁻¹ Xᵀ y, and in practice it is computed with solve or least squares, never by forming the inverse, because that is slower and less accurate.' },
    plain: [
      { term: 'transpose (A.T)', means: 'The same numbers with rows and columns swapped: shape (2, 3) becomes (3, 2).', everyday: 'Turning a timetable so days run down instead of across.', ai: 'Fits shapes together, as in X @ W.T for a whole batch.' },
      { term: 'identity and inverse', means: 'I leaves every vector as it is. T⁻¹ undoes T, so T⁻¹ @ T = I.', everyday: 'Walking 3 steps forward, then 3 steps back.', ai: 'Behind exact solutions such as linear regression’s formula.' },
      { term: 'determinant / singular', means: 'The determinant says how much a matrix scales area; 0 means it flattens space and has no inverse (singular).', everyday: 'A shadow on a wall: you cannot rebuild the 3D shape from it.', ai: 'Two copies of one feature make XᵀX singular, so regression has no single answer.' },
      { term: 'rank', means: 'How many independent directions a matrix keeps. S has rank 1: every output lies on one line.', everyday: 'Price in euros and price in dollars are really one column of information.', ai: 'LoRA fine-tunes LLMs with low-rank updates: small matrices that change few directions.' },
    ],
    lines: span(code, '# transpose, identity, inverse', 'X @ W.T + b'),
    facts: [
      { label: 'A.T', value: '(3, 2)' },
      { label: 'T⁻¹ @ [3, 1]', value: '[1, 1]', hot: true },
      { label: 'det(T), det(S)', value: '2, 0' },
      { label: 'Batch out', value: '(4, 3)' },
    ],
    view: () => col(
      row(
        table({ title: 'T', sub: 'moves (1, 1) → [3, 1]', cols: ['0', '1'], lead: rowName, rows: T }),
        arrow('inverse'),
        table({ title: 'T⁻¹', sub: 'moves [3, 1] → [1, 1]', cols: ['0', '1'], lead: rowName, rows: [[0.5, -0.5], [0, 1]], cellTone: () => 'keep' }),
        table({ title: 'S', sub: 'det 0 · rank 1', cols: ['0', '1'], lead: rowName, rows: [[1, 2], [2, 4]], rowTone: (i) => (i === 1 ? 'drop' : '') }),
        callout('row 1 of S = 2 × row 0<br>→ no inverse'),
      ),
      row(
        codeBox(PY_INV, 'python', 'inverse.py'),
        output(OUT_INV, { title: 'Output', tone: (i) => (i === 4 || i === 7 ? 'keep' : i === 6 ? 'drop' : i === 8 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'A layer',
    title: 'A neural-network layer is the same maths',
    kind: 'Why it matters',
    body: [
      'One layer of a neural network is exactly this lesson: <code>W @ x + b</code>. <code>x</code> is the input vector, <code>W</code> is a matrix of learned <strong>weights</strong> (one row per neuron), and <code>b</code> is a learned <strong>bias</strong> vector added at the end.',
      'Then a simple function is applied to each entry. <strong>ReLU</strong>, <code>max(0, z)</code>, turns negatives into 0 and keeps the rest. Without it, stacking layers would just be one big matrix.',
      'Training a network means adjusting the numbers in <code>W</code> and <code>b</code>. Sections 06 and 08 build on exactly this.',
    ],
    example: { steps: [
      'Neuron 0: 0.5·1 + (−1)·2 + 0.5 = 0.5 − 2 + 0.5 = <strong>−1</strong> → ReLU → 0.',
      'Neuron 1: 1·1 + 0.5·2 + 0 = <strong>2</strong> → ReLU → 2.',
      'Neuron 2: −0.5·1 + 0.25·2 + 0 = <strong>0</strong> → ReLU → 0.',
      'Output h = [0, 2, 0]: one number per neuron.',
    ] },
    note: { title: 'Scale', text: 'A large language model does this with matrices of thousands of rows, billions of times per answer.' },
    plain: [
      { term: 'layer (W @ x + b)', means: 'One step of a network: multiply input x by weights W, then add bias b. Each row of W is one neuron.', everyday: '3 judges each score the same 2 facts, each with their own weights.', ai: 'Large language models stack dozens of these layers.' },
      { term: 'bias (b)', means: 'A learned number added to a neuron’s score, shifting it up or down.', everyday: 'Neuron 0 scores 0.5 − 2 = −1.5, then its bias adds 0.5 → −1.', ai: 'Lets a neuron give a non-zero answer even when every input is 0.' },
      { term: 'ReLU, max(0, z)', means: 'max(0, z) means the bigger of 0 and z: positives stay, negatives become 0.', everyday: '[−1, 2, 0] → [0, 2, 0], like a jar that can never hold less than nothing.', ai: 'The most common activation function in deep networks.' },
      { term: 'activation function', means: 'A simple function applied to each entry after W @ x + b, so layers can bend, not just stretch.', everyday: 'Without it, 10 stacked layers act like one single matrix.', ai: 'ReLU, GELU and sigmoid are the usual choices.' },
    ],
    lines: span(code, '# a neural-network layer', 'h = np.maximum'),
    facts: [
      { label: 'x', value: '[1, 2]', hint: '2 inputs' },
      { label: 'W', value: '(3, 2)', hint: '3 neurons' },
      { label: 'z = Wx + b', value: '[−1, 2, 0]' },
      { label: 'h = ReLU(z)', value: '[0, 2, 0]', hot: true },
    ],
    view: () => {
      const W = [[0.5, -1], [1, 0.5], [-0.5, 0.25]];
      const b = [0.5, 0, 0];
      const z = [-1, 2, 0];
      return col(
        row(
          table({ title: 'one layer, neuron by neuron', cols: ['W row', '· x', '+ b', 'z', 'ReLU → h'], lead: (i) => `neuron ${i}`, wave: true,
            rows: W.map((w, i) => [`[${w.join(', ')}]`, `${w[0] * 1 + w[1] * 2}`, b[i], z[i], Math.max(0, z[i])]),
            cellTone: (i, j) => (j === 4 ? (z[i] > 0 ? 'keep' : 'drop') : j === 3 ? 'hot' : '') }),
          arrow('x = [1, 2]'),
          cells({ title: 'h', items: [0, 2, 0], tone: (i) => (i === 1 ? 'keep' : '') }),
        ),
        row(
          codeBox(PY_LAYER, 'python', 'layer.py'),
          output(OUT_LAYER, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'hot') }),
        ),
      );
    },
  },
  {
    label: 'Projection',
    title: 'Projection, orthogonality, rank and a basis',
    kind: 'Concept',
    body: [
      'The <strong>projection</strong> of a onto a direction d is the part of a that points along d: (a·d / d·d) d. For a = [3, 4] and d = [1, 1] it is [3.5, 3.5], and what is left, [−0.5, 0.5], is <strong>orthogonal</strong> to d: their dot product is 0. Removing a projection is how you take one direction out of embeddings, such as a known bias direction.',
      'Don’t mix up <code>x * y</code> (element-wise, the Hadamard product: [4, 10, 18]) and <code>x @ y</code> (dot product: 32). The <strong>rank</strong> of a matrix is how many of its columns are truly independent: a matrix whose second column is twice the first has rank 1, the 3 × 3 identity has rank 3.',
      'A <strong>basis</strong> is a set of independent directions that can build every vector in the space; an <strong>orthonormal</strong> basis has unit-length, mutually orthogonal directions, so Qᵀ Q = I. QR finds one from any independent columns.',
    ],
    example: { title: 'Projection of [3, 4] on [1, 1]', steps: [
      'a·d = 3 + 4 = 7; d·d = 2.',
      'Projection = 7 / 2 × [1, 1] = [3.5, 3.5].',
      'Rest = [3, 4] − [3.5, 3.5] = [−0.5, 0.5].',
      'Check: [−0.5, 0.5]·[1, 1] = 0, so the rest is orthogonal.',
    ] },
    note: { title: 'In AI', text: 'Low rank is why LoRA works (the change a fine-tune needs has few independent directions), attention outputs are weighted mixes of value vectors, and orthogonal initialisation keeps signals from shrinking or exploding in deep networks.' },
    plain: [
      { term: 'projection', means: 'The part of a vector along a chosen direction.', everyday: 'Your shadow on the ground at noon.', ai: 'Removing a direction from embeddings.' },
      { term: 'orthogonal', means: 'At right angles: dot product 0.', everyday: 'North and east: moving one way does not move you the other.', ai: 'Independent features.' },
      { term: 'rank', means: 'How many independent directions a matrix really has.', everyday: 'How many truly different ingredients a recipe list has.', ai: 'Low-rank adapters (LoRA).' },
    ],
    lines: span(code, '# projection and orthogonality', '(clean @ bias)'),
    facts: [
      { label: 'Projection', value: '[3.5, 3.5]' },
      { label: 'Rest · d', value: '0', hot: true },
      { label: 'x * y vs x @ y', value: '[4 10 18] vs 32' },
      { label: 'Rank of [c, 2c]', value: '1' },
    ],
    view: () => row(
      table({ title: 'a = [3, 4], d = [1, 1]', cols: ['vector'], lead: (i) => ['a', 'projection on d', 'rest (a − projection)', 'rest · d'][i],
        rows: [['[3, 4]'], ['[3.5, 3.5]'], ['[−0.5, 0.5]'], ['0']], rowTone: (i) => (i === 3 ? 'keep' : i === 1 ? 'hot' : '') }),
      col(codeBox(PY_PROJ, 'python', 'projection.py'), output(OUT_PROJ, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'SVD & PCA',
    title: 'Covariance, PCA and SVD: the main directions in data',
    kind: 'Concept',
    body: [
      'Two features that move together (the second is about half the first) have a <strong>covariance matrix</strong> C = Xᶜᵀ Xᶜ / (n − 1) after centring. It is symmetric with eigenvalues that are never negative (here 1.1563 and 0.0084): it is positive semi-definite.',
      '<strong>PCA</strong> takes the eigenvector with the largest eigenvalue as the first principal component: [−0.895, −0.445], which explains 99.3 percent of the variance. So 2 features carry about 1 feature’s worth of information. The sign of a component can flip between tools; only the direction matters.',
      '<strong>SVD</strong> writes any matrix as U · diag(s) · Vᵀ. On the centred data it gives the same direction and the same variances (s² / (n − 1)), without forming C, which is how libraries compute PCA. Keeping only the top component rebuilt the data with an 8.5 percent error. LoRA uses the same idea: a rank-8 update to a 4,096 × 4,096 matrix needs 0.39 percent of the numbers.',
    ],
    example: { title: 'PCA in four moves', steps: [
      'Centre each feature (and usually scale it).',
      'SVD of the centred data, or eigen of the covariance.',
      'Sort directions by variance; keep the top k.',
      'Project: X_k = X · V_k; check the variance kept.',
    ] },
    note: { title: 'In AI', text: 'PCA shrinks features and plots embeddings in 2D, SVD powers recommender matrix factorisation and compression, and the singular values of a weight matrix show how much of it really matters (03 NumPy toolkit, 04 Unsupervised Learning).' },
    plain: [
      { term: 'covariance matrix', means: 'How every pair of features varies together.', everyday: 'A table of which habits go together.', ai: 'Input to PCA.' },
      { term: 'principal component', means: 'A direction of greatest spread in the data.', everyday: 'The long axis of a cigar-shaped cloud.', ai: '99.3 percent here.' },
      { term: 'SVD', means: 'Any matrix = rotation × stretch × rotation.', everyday: 'Describing a squashed ball as turn, stretch, turn.', ai: 'PCA, low-rank, LoRA.' },
    ],
    lines: span(code, '# covariance, PCA and SVD', "'LoRA on a 4096"),
    facts: [
      { label: 'Eigenvalues', value: '1.1563, 0.0084' },
      { label: 'PC1 explains', value: '99.3 percent', hot: true },
      { label: 'Rank-1 error', value: '8.5 percent' },
      { label: 'LoRA rank 8', value: '0.39 percent of numbers' },
    ],
    view: () => row(
      table({ title: 'eigen of C vs SVD of X', cols: ['direction', 'variance'], lead: (i) => ['eigh, top', 'SVD, top'][i],
        rows: [['[−0.895, −0.445]', '1.1563'], ['[−0.895, −0.445]', '1.1563']], rowTone: () => 'keep' }),
      col(codeBox(PY_SVD, 'python', 'pca_svd.py'), output(OUT_SVD, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Thirteen questions interviewers ask about linear algebra for AI',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'For AI engineering jobs the most asked are 3 (cosine similarity, because every embedding search uses it), 5 (shapes in a matrix product) and 9 (a layer as W @ x + b). Expect to work one small example on a whiteboard.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Say the shapes out loud whenever you multiply: “(32, 784) times (784, 128) gives (32, 128)”. Interviewers listen for it, and it is how you catch your own bugs.' },
    view: () => row(col(...LA_QA.slice(0, 7)), col(...LA_QA.slice(7))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (the last part of the code panel); they run on their own.',
      'Exercise 5 is a tiny version of what a vector database does: score every stored vector against the query with cosine similarity and return the best. Here king and queen are close (0.994 and 0.998), so the small difference decides.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one number and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Store 1,000 random vectors of length 384 in one matrix E, normalise each row to length 1, and find the 3 nearest to a query with one line: E @ q, then argsort. Why does normalising first turn the dot product into cosine similarity?' },
    lines: span(code, '# practice', 'print("P8"'),
    view: () => row(
      col(...LA_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 2 ? 'drop' : i === 4 || i === 6 ? 'keep' : '') })),
    ),
  },
  ],
};

function transformView(pts: [number, number][]): string {
  return row(
    plane({ x: [-2, 4], y: [-1, 2], unit: 50, title: 'unit square (grey) → after T (blue)',
      polys: [{ pts: [[0, 0], [1, 0], [1, 1], [0, 1]], ghost: true }, { pts: [[0, 0], [2, 0], [3, 1], [1, 1]] }],
      arrows: [
        { to: [2, 0], label: '(1, 0) → [2, 0]', at: [1.1, -0.45], tone: 'hot' },
        { to: [1, 1], label: '(0, 1) → [1, 1]', at: [0.6, 1.5], side: 'right' },
      ],
      points: [{ at: [3, 1], label: '[3, 1]', side: 'right' }, { at: [-1, 1], tone: 'a', label: '(−1, 1) stays', side: 'below' }, { at: [0, 0], tone: 'a' }] }),
    col(
      table({ title: 'T @ point', cols: ['point', 'T @ point'], wave: true, rows: pts.map((p) => [`(${p.join(', ')})`, `[${move(p).join(', ')}]`]),
        rowTone: (i) => (move(pts[i]).join() === pts[i].join() ? 'a' : '') }),
      codeBox(PY_T, 'python', 'transform.py'),
      output(OUT_T, { title: 'Output', tone: (i) => (i === 3 ? 'a' : '') }),
    ),
  );
}
