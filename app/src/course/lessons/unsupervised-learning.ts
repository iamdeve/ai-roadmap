// 05 · Unsupervised Learning: learning with no labels. The families
// (clustering, dimensionality reduction, anomaly detection, density,
// association rules, nearest neighbours), PCA in depth (variance, components,
// iris in 2D, explained variance on digits), t-SNE, IsolationForest,
// KernelDensity, support / confidence / lift, cosine search for RAG, and
// self-supervised learning as how LLMs pretrain. Also: what supervised and
// unsupervised learning each aim at (no right answer, inertia, arbitrary group
// numbers), ten interview questions with model answers, and five practice
// exercises with checked answers.
//
// Drawn as flat 2D diagrams: the real table, the points on a plane, the
// t-SNE map as a real matplotlib image. Every output below was printed by
// Python 3.11 with NumPy 1.25 and scikit-learn 1.3.0 (run, not typed); parts 12
// and 13 were added later and printed by Python 3.13 with NumPy 2.5.5 and
// scikit-learn 1.10.0, each run on its own.

import type { Lesson } from '../types';
import { bar, code as codeBox, col, fn, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- data
/** 8 shop customers: visits per month, average spend ($). No label column. */
const CUST: [number, number][] = [[2, 20], [3, 25], [1, 15], [2, 30], [9, 80], [10, 95], [8, 85], [11, 90]];
/** km.labels_ from KMeans(n_clusters=2, n_init=10, random_state=0). */
const KM_LABELS = [1, 1, 1, 1, 0, 0, 0, 0];
const KM_CENTRES: [number, number][] = [[9.5, 87.5], [2, 22.5]];
const kmTone = (lab: number): Tone => (lab === 1 ? 'a' : 'keep');

/** Maths and physics marks of 6 students (step 4). */
const MARKS: [number, number][] = [[40, 45], [50, 55], [60, 60], [70, 70], [80, 75], [90, 85]];
const PC1: [number, number] = [0.79, 0.61];
const PC2: [number, number] = [0.61, -0.79];

/** Card payments: amount ($), hour of day. The last one is odd. */
const PAY: [number, number][] = [[12, 9], [15, 12], [9, 13], [14, 18], [11, 10], [13, 19], [10, 12], [16, 17], [12, 14], [95, 3]];
const NORMAL_HOURS = PAY.slice(0, 9).map((p) => p[1]);
/** The same sum of bell curves KernelDensity(bandwidth=2) computes (checked: 0.0953 at hour 13). */
const kde = (x: number) => NORMAL_HOURS.reduce((s, h) => s + Math.exp(-((x - h) ** 2) / 8), 0) / NORMAL_HOURS.length / (2 * Math.sqrt(2 * Math.PI));

const BASKETS: string[][] = [['bread', 'milk'], ['bread', 'butter'], ['bread', 'milk', 'butter'], ['milk', 'eggs'], ['bread', 'milk', 'eggs'], ['bread', 'butter', 'eggs']];
const ITEMS = ['bread', 'milk', 'butter', 'eggs'];

const DOCS: [string, [number, number, number], number][] = [
  ['refund policy', [0.9, 0.1, 0.0], 0.074], ['money back', [0.8, 0.2, 0.1], 0.022], ['track my order', [0.1, 0.9, 0.1], 0.498],
  ['shipping times', [0.2, 0.8, 0.3], 0.363], ['store hours', [0.1, 0.3, 0.9], 0.547], ['reset password', [0.0, 0.1, 0.8], 0.701],
];
const NN_RANK: Record<string, number> = { 'money back': 1, 'refund policy': 2, 'shipping times': 3 };

/** Cumulative explained variance of PCA on digits (64 pixels), from the step-5 output. */
const CUM: [number, number][] = [[1, 0.149], [2, 0.285], [5, 0.545], [10, 0.738], [20, 0.894], [30, 0.959], [40, 0.988], [64, 1.0]];

/** Iris after StandardScaler + PCA(2): [PC1, PC2, species] (species only colours the dots). */
const IRIS: [number, number, number][] = [[-2.26, 0.48, 0], [-2.08, -0.67, 0], [-2.36, -0.34, 0], [-2.3, -0.6, 0], [-2.39, 0.65, 0], [-2.08, 1.49, 0], [-2.44, 0.05, 0], [-2.23, 0.22, 0], [-2.33, -1.12, 0], [-2.18, -0.47, 0], [-2.17, 1.04, 0], [-2.33, 0.13, 0], [-2.22, -0.73, 0], [-2.63, -0.96, 0], [-2.2, 1.86, 0], [-2.26, 2.69, 0], [-2.21, 1.48, 0], [-2.19, 0.49, 0], [-1.9, 1.41, 0], [-2.34, 1.13, 0], [-1.91, 0.41, 0], [-2.21, 0.92, 0], [-2.77, 0.46, 0], [-1.82, 0.09, 0], [-2.23, 0.14, 0], [-1.95, -0.63, 0], [-2.05, 0.24, 0], [-2.17, 0.53, 0], [-2.14, 0.31, 0], [-2.27, -0.34, 0], [-2.14, -0.5, 0], [-1.83, 0.42, 0], [-2.61, 1.79, 0], [-2.45, 2.15, 0], [-2.11, -0.46, 0], [-2.21, -0.21, 0], [-2.05, 0.66, 0], [-2.53, 0.59, 0], [-2.43, -0.9, 0], [-2.17, 0.27, 0], [-2.29, 0.44, 0], [-1.86, -2.34, 0], [-2.55, -0.48, 0], [-1.96, 0.47, 0], [-2.14, 1.14, 0], [-2.07, -0.71, 0], [-2.38, 1.12, 0], [-2.39, -0.39, 0], [-2.23, 1, 0], [-2.2, 0.01, 0], [1.1, 0.86, 1], [0.73, 0.59, 1], [1.24, 0.62, 1], [0.41, -1.75, 1], [1.08, -0.21, 1], [0.39, -0.59, 1], [0.75, 0.77, 1], [-0.49, -1.85, 1], [0.93, 0.03, 1], [0.01, -1.03, 1], [-0.11, -2.65, 1], [0.44, -0.06, 1], [0.56, -1.76, 1], [0.72, -0.19, 1], [-0.03, -0.44, 1], [0.88, 0.51, 1], [0.35, -0.2, 1], [0.16, -0.79, 1], [1.23, -1.62, 1], [0.16, -1.3, 1], [0.74, 0.4, 1], [0.48, -0.42, 1], [1.23, -0.93, 1], [0.63, -0.42, 1], [0.7, -0.06, 1], [0.87, 0.25, 1], [1.26, -0.08, 1], [1.36, 0.33, 1], [0.66, -0.23, 1], [-0.04, -1.06, 1], [0.13, -1.56, 1], [0.02, -1.57, 1], [0.24, -0.78, 1], [1.06, -0.63, 1], [0.22, -0.29, 1], [0.43, 0.85, 1], [1.05, 0.52, 1], [1.04, -1.38, 1], [0.07, -0.22, 1], [0.28, -1.33, 1], [0.28, -1.12, 1], [0.62, 0.02, 1], [0.34, -0.99, 1], [-0.36, -2.02, 1], [0.29, -0.86, 1], [0.09, -0.18, 1], [0.23, -0.38, 1], [0.58, -0.15, 1], [-0.45, -1.54, 1], [0.26, -0.6, 1], [1.84, 0.87, 2], [1.16, -0.7, 2], [2.21, 0.56, 2], [1.44, -0.05, 2], [1.87, 0.3, 2], [2.75, 0.8, 2], [0.37, -1.56, 2], [2.3, 0.42, 2], [2.01, -0.71, 2], [2.26, 1.92, 2], [1.36, 0.69, 2], [1.6, -0.42, 2], [1.88, 0.42, 2], [1.26, -1.16, 2], [1.47, -0.44, 2], [1.59, 0.68, 2], [1.47, 0.26, 2], [2.43, 2.56, 2], [3.31, 0.02, 2], [1.26, -1.71, 2], [2.04, 0.91, 2], [0.98, -0.57, 2], [2.9, 0.41, 2], [1.33, -0.48, 2], [1.7, 1.01, 2], [1.95, 1.01, 2], [1.18, -0.32, 2], [1.02, 0.06, 2], [1.79, -0.19, 2], [1.86, 0.56, 2], [2.44, 0.26, 2], [2.3, 2.63, 2], [1.86, -0.18, 2], [1.11, -0.29, 2], [1.2, -0.81, 2], [2.8, 0.86, 2], [1.58, 1.07, 2], [1.35, 0.42, 2], [0.92, 0.02, 2], [1.85, 0.68, 2], [2.01, 0.61, 2], [1.9, 0.69, 2], [1.16, -0.7, 2], [2.04, 0.87, 2], [2, 1.05, 2], [1.87, 0.39, 2], [1.56, -0.9, 2], [1.52, 0.27, 2], [1.37, 1.01, 2], [0.96, -0.02, 2]];

// ---------------------------------------------------------------- code panel (each part ran, in this order)
const parts: [key: string, head: string, src: string][] = [
  ['data', '# 1. data with no label column', `import numpy as np
# visits per month, average spend ($)
X = np.array([[2, 20], [3, 25], [1, 15], [2, 30],
              [9, 80], [10, 95], [8, 85], [11, 90]])
print(X.shape)`],
  ['km', '# 2. clustering: let groups form', `from sklearn.cluster import KMeans
km = KMeans(n_clusters=2, n_init=10, random_state=0)
km.fit(X)                    # X only: no y
print(km.labels_)
print(km.cluster_centers_.round(1))
print(km.predict([[3, 22], [9, 88]]))`],
  ['pca', '# 3. PCA: the direction of most spread', `from sklearn.decomposition import PCA
# maths, physics marks of 6 students
M = np.array([[40, 45], [50, 55], [60, 60],
              [70, 70], [80, 75], [90, 85]])
print(M.mean(axis=0))
print(M.var(axis=0, ddof=1))
pca = PCA(n_components=2).fit(M)
print(pca.components_.round(2))
print(pca.explained_variance_.round(1))
print(pca.explained_variance_ratio_.round(3))
z = PCA(n_components=1).fit_transform(M)
print(z.ravel().round(1))`],
  ['iris', '# 4. PCA on iris: 4 numbers -> 2', `from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
X = load_iris().data              # 150 x 4
Xs = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
Z = pca.fit_transform(Xs)
print(X.shape, '->', Z.shape)
print(pca.components_.round(2))
print(pca.explained_variance_ratio_.round(3))
print(Z[[0, 50, 100]].round(2))`],
  ['digits', '# 5. how many components to keep?', `from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)   # 8x8 images
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
for k in [1, 2, 5, 10, 20, 30, 40, 64]:
    print(k, round(cum[k - 1], 3))
p90 = PCA(n_components=0.90).fit(X)
print(p90.n_components_)
p95 = PCA(n_components=0.95).fit(X)
print(p95.n_components_)`],
  ['tsne', '# 6. t-SNE: a map that keeps neighbours', `from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
Zp = PCA(n_components=2).fit_transform(X)
tsne = TSNE(n_components=2, random_state=0)
Zt = tsne.fit_transform(X)
print(X.shape, '->', Zt.shape)
knn = KNeighborsClassifier(n_neighbors=5)
for name, Z in [('PCA', Zp), ('t-SNE', Zt)]:
    acc = cross_val_score(knn, Z, y, cv=5).mean()
    print(name, acc.round(3))`],
  ['iso', '# 7. anomalies: what does not fit?', `from sklearn.ensemble import IsolationForest
# card payments: amount ($), hour of day
P = np.array([[12, 9], [15, 12], [9, 13], [14, 18],
              [11, 10], [13, 19], [10, 12], [16, 17],
              [12, 14], [95, 3]])
amt = P[:, 0]
print(((amt - amt.mean()) / amt.std()).round(1))
iso = IsolationForest(contamination=0.1,
                      random_state=0).fit(P)
print(iso.predict(P))
print(iso.predict([[14, 13], [13, 3]]))`],
  ['kde', '# 8. density: how common is a value?', `from sklearn.neighbors import KernelDensity
hours = P[:9, 1].reshape(-1, 1)   # 9 normal ones
kde = KernelDensity(bandwidth=2).fit(hours)
for h in [3, 13, 22]:
    d = np.exp(kde.score_samples([[h]]))[0]
    print(h, round(d, 4))`],
  ['basket', '# 9. association rules: bought together', `baskets = [{"bread", "milk"}, {"bread", "butter"},
           {"bread", "milk", "butter"},
           {"milk", "eggs"}, {"bread", "milk", "eggs"},
           {"bread", "butter", "eggs"}]

def support(items):   # share with all items
    hits = sum(items <= b for b in baskets)
    return hits / len(baskets)

for other in ["milk", "butter"]:
    both = support({"bread", other})
    conf = both / support({"bread"})
    lift = conf / support({other})
    print("bread ->", other, round(both, 2),
          round(conf, 2), round(lift, 2))`],
  ['nn', '# 10. nearest neighbours: search by meaning', `from sklearn.neighbors import NearestNeighbors
docs = ["refund policy", "money back", "track my order",
        "shipping times", "store hours", "reset password"]
E = np.array([[0.9, 0.1, 0.0], [0.8, 0.2, 0.1],
              [0.1, 0.9, 0.1], [0.2, 0.8, 0.3],
              [0.1, 0.3, 0.9], [0.0, 0.1, 0.8]])
nn = NearestNeighbors(n_neighbors=3, metric="cosine")
nn.fit(E)
q = [[0.7, 0.3, 0.2]]           # "can I get a refund?"
dist, idx = nn.kneighbors(q)
for d, i in zip(dist[0], idx[0]):
    print(docs[i], round(d, 3))`],
  ['self', '# 11. self-supervised: labels from the text', `text = "the cat sat on the mat"
words = text.split()
pairs = [(words[:i], words[i])
         for i in range(1, len(words))]
for ctx, target in pairs:
    print(" ".join(ctx), "->", target)
print(len(pairs), "training pairs, 0 labels typed")`],
  ['compare', '# 12. supervised vs unsupervised, same customers', `import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
C = np.array([[2, 20], [3, 25], [1, 15], [2, 30],
              [9, 80], [10, 95], [8, 85], [11, 90]])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # came back? a label
clf = LogisticRegression().fit(C, y)     # X and y
print("supervised: accuracy vs y =", clf.score(C, y))
for seed in [0, 1, 2, 3]:              # X only, no y
    km = KMeans(n_clusters=2, n_init=1, random_state=seed).fit(C)
    print("seed", seed, km.labels_, "inertia", round(km.inertia_, 1))
for k in [1, 2, 3, 4, 8]:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(C)
    print("k =", k, "inertia", round(km.inertia_, 1))`],
  ['practice', '# 13. practice: solutions', `# P1. inertia by hand: one group
import numpy as np
from sklearn.cluster import KMeans
g1 = np.array([[2, 20], [3, 25], [1, 15], [2, 30]])
centre = g1.mean(axis=0)
print("P1 centre", centre, "inertia", ((g1 - centre) ** 2).sum())

# P2. scaling changes the groups
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(0)
age = np.r_[rng.normal(25, 3, 50), rng.normal(55, 3, 50)]
salary = rng.normal(60_000, 15_000, 100)      # not linked to age
A = np.c_[age, salary]
young = age < 40
for name, data in [("raw   ", A), ("scaled", StandardScaler().fit_transform(A))]:
    lab = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(data)
    match = max((lab == young).mean(), (lab != young).mean())
    print("P2", name, "groups follow age:", round(float(match), 2))

# P3. pick k with the silhouette score
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
B, _ = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=3)
for k in [2, 3, 4, 5, 6]:
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(B)
    print("P3 k =", k, "silhouette", round(float(silhouette_score(B, lab)), 3))

# P4. how many components keep 95%?
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
Xc = StandardScaler().fit_transform(load_breast_cancer().data)
p = PCA(n_components=0.95).fit(Xc)
print("P4", Xc.shape[1], "columns ->", p.n_components_, "components")

# P5. score new payments
from sklearn.ensemble import IsolationForest
P = np.array([[12, 9], [15, 12], [9, 13], [14, 18], [11, 10],
              [13, 19], [10, 12], [16, 17], [12, 14], [95, 3]])
iso = IsolationForest(contamination=0.1, random_state=0).fit(P)
print("P5", iso.predict([[13, 11], [100, 14], [11, 4]]))`],
];
const code = parts.map(([, h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of one part (its header and its code). */
const linesOf = (key: string): number[] => {
  let at = 1;
  for (const [k, , s] of parts) {
    const n = s.split('\n').length + 1;
    if (k === key) return Array.from({ length: n }, (_, i) => at + i);
    at += n + 1;
  }
  throw new Error(`No part ${key}`);
};
const src = (key: string) => parts.find(([k]) => k === key)![2];

// ---------------------------------------------------------------- outputs (real)
const OUT_DATA = '(8, 2)';
const OUT_KM = `[1 1 1 1 0 0 0 0]
[[ 9.5 87.5]
 [ 2.  22.5]]
[1 0]`;
const OUT_PCA = `[65. 65.]
[350. 210.]
[[ 0.79  0.61]
 [ 0.61 -0.79]]
[558.9   1.1]
[0.998 0.002]
[-32. -18.  -7.   7.  18.  32.]`;
const OUT_IRIS = `(150, 4) -> (150, 2)
[[ 0.52 -0.27  0.58  0.56]
 [ 0.38  0.92  0.02  0.07]]
[0.73  0.229]
[[-2.26  0.48]
 [ 1.1   0.86]
 [ 1.84  0.87]]`;
const OUT_DIGITS = `1 0.149
2 0.285
5 0.545
10 0.738
20 0.894
30 0.959
40 0.988
64 1.0
21
29`;
const OUT_TSNE = `(1797, 64) -> (1797, 2)
PCA 0.603
t-SNE 0.976`;
const OUT_ISO = `[-0.4 -0.2 -0.5 -0.3 -0.4 -0.3 -0.4 -0.2 -0.4  3. ]
[ 1  1  1  1  1  1  1  1  1 -1]
[ 1 -1]`;
const OUT_KDE = `3 0.0003
13 0.0953
22 0.0112`;
const OUT_BASKET = `bread -> milk 0.5 0.6 0.9
bread -> butter 0.5 0.6 1.2`;
const OUT_NN = `money back 0.022
refund policy 0.074
shipping times 0.363`;
const OUT_SELF = `the -> cat
the cat -> sat
the cat sat -> on
the cat sat on -> the
the cat sat on the -> mat
5 training pairs, 0 labels typed`;

const OUT_CMP = `supervised: accuracy vs y = 1.0
seed 0 [1 1 1 1 0 0 0 0] inertia 257.0
seed 1 [0 0 0 0 1 1 1 1] inertia 257.0
seed 2 [0 0 0 0 1 1 1 1] inertia 257.0
seed 3 [1 1 1 1 0 0 0 0] inertia 257.0
k = 1 inertia 8819.5
k = 2 inertia 257.0
k = 3 inertia 153.0
k = 4 inertia 52.0
k = 8 inertia 0.0`;
const OUT_PRACTICE = `P1 centre [ 2.  22.5] inertia 127.0
P2 raw    groups follow age: 0.52
P2 scaled groups follow age: 1.0
P3 k = 2 silhouette 0.627
P3 k = 3 silhouette 0.621
P3 k = 4 silhouette 0.725
P3 k = 5 silhouette 0.628
P3 k = 6 silhouette 0.515
P4 30 columns -> 10 components
P5 [ 1 -1 -1]`;

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const UL_QA = [
  card('1. Supervised, unsupervised, self-supervised, semi-supervised?', 'Supervised learns from X with labels y. Unsupervised gets only X and finds structure. Self-supervised makes labels from the data itself (next word, step 12). Semi-supervised uses a few labels plus many unlabelled rows. Reinforcement learns from rewards.'),
  card('2. What does KMeans do, and what does it minimise?', 'Place k centres, give each row to its nearest centre, move each centre to the mean of its rows, repeat until nothing changes. It minimises inertia, the squared distance from rows to their centres (257.0 for the customers, step 3).'),
  card('3. How do you choose k?', 'Inertia always falls as k grows (0.0 at k = 8), so look for the elbow where it stops dropping fast, or take the k with the best silhouette score, then check the groups make sense for the business. Practice 3: silhouette peaks at 0.725 for k = 4.'),
  card('4. Why scale features before KMeans or PCA?', 'Both use distances or variance, so a column in big units wins. Practice 2: with salary in dollars, KMeans ignored age (52% match); after StandardScaler it found the age groups (100%).'),
  card('5. How do you evaluate a clustering with no labels?', 'Internal scores (inertia, silhouette), stability across seeds and samples, a human reading examples from each group, and whether the groups help the real task (better targeting, faster triage). Accuracy only if you have labels to compare.'),
  card('6. When does KMeans fail, and what else can you use?', 'It assumes round, similar-sized groups, needs k, and is pulled by outliers and by its starting centres (hence n_init). For odd shapes and noise use DBSCAN; for a tree of groups, hierarchical clustering; for soft membership, a Gaussian mixture.'),
  card('7. What does PCA do? What is explained variance?', 'It finds new axes along which the data spreads most, ordered by spread, and keeps the first few. Explained variance ratio is the share of total spread each axis keeps: 0.998 for the marks (step 4); 21 of 64 axes keep 90% of digits (step 6).'),
  card('8. PCA or t-SNE / UMAP?', 'PCA is linear, fast, keeps the big picture and can transform new rows, so it is fine as model input. t-SNE and UMAP bend space to keep neighbours together: good for a picture (0.976 vs 0.603 kNN score, step 7), but sizes and gaps between islands mean little.'),
  card('9. How do you find anomalies without labelled fraud?', 'Model what normal looks like and flag what does not fit: z-scores for one column, IsolationForest (odd points are isolated by fewer random splits), or low density. contamination sets the share you expect to flag (0.1, step 8).'),
  card('10. Where does unsupervised learning show up in LLM apps?', 'RAG retrieval is embeddings plus nearest neighbours, no labels (step 11). Clustering groups user questions or tickets into topics and removes near-duplicates. LLM pretraining is self-supervised next-token prediction.'),
];

const UL_PRACTICE = [
  card('1. Inertia by hand', 'Rows (2, 20), (3, 25), (1, 15), (2, 30) form one group. Find the centre and the group’s inertia without code.'),
  card('2. Does scaling matter?', '100 people: age in two clear groups (25 and 55), salary random around $60,000. Run KMeans(k=2) on the raw columns and on scaled columns. How often do the groups follow age?'),
  card('3. Pick k with the silhouette', 'make_blobs with 400 points and 4 centres (random_state 3). Compute the silhouette score for k = 2 to 6. Which k wins?'),
  card('4. How many components?', 'Breast cancer data (30 columns), scaled. How many PCA components keep 95% of the variance?'),
  card('5. Score new payments', 'Fit IsolationForest on the 10 payments of step 8. Are ($13, 11 am), ($100, 2 pm) and ($11, 4 am) normal (1) or odd (−1)? Why might the third one be flagged?'),
  card('6. Say it out loud', 'Explain to a friend, with the shop customers, why a clustering has no accuracy score, and what you check instead.', 'keep'),
];

// ---------------------------------------------------------------- views
/** A real chart image made by matplotlib, on a white card so it reads in both themes. */
const chart = (file: string, alt: string, w: number, caption?: string) => `<figure class="plane" style="margin:0;max-width:100%">
  <img src="/lessons/unsupervised-learning/${file}" alt="${alt}" width="${w}" style="display:block;max-width:100%;height:auto;background:#fff;border:1px solid var(--line-2);border-radius:10px;padding:4px">
  ${caption ? `<p class="cap">${caption}</p>` : ''}</figure>`;

const custTable = (o: Partial<Parameters<typeof table>[0]> = {}) =>
  table({ title: 'X: customers', sub: '8 rows, no label', cols: ['visits / month', 'avg spend $'], rows: CUST, lead: (i) => String(i), ...o });

type XY = [number, number];
const add = (p: XY, q: XY, k = 1): XY => [p[0] + k * q[0], p[1] + k * q[1]];
const IRIS_TONE: Tone[] = ['a', 'keep', ''];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '05-unsupervised-learning',
  code,
  lang: 'python',
  factsTitle: 'The structure found',
  factsFoot: 'No labels: the model finds groups, directions, odd points and neighbours on its own; you decide what they mean.',
  steps: [
  {
    label: 'No labels',
    title: 'Learning with no labels: find the structure',
    kind: 'Concept',
    body: [
      'Supervised learning learns from pairs: an input <code>X</code> and the right answer <code>y</code> (the <strong>label</strong>). <strong>Unsupervised learning</strong> gets only <code>X</code>. Nobody says what is right; the model looks for <strong>structure</strong>: groups, main directions, odd points, things that go together.',
      'Here are 8 shop customers: visits per month and average spend. No column says “loyal” or “casual”. In scikit-learn you still call <code>fit</code>, but as <code>fit(X)</code>, never <code>fit(X, y)</code>.',
      'The table on the right lists the families of unsupervised methods this lesson walks through, each with the question it answers.',
    ],
    example: { title: 'Read the data', steps: [
      'Row 0: 2 visits, $20. Row 5: 10 visits, $95.',
      'By eye you can already see two kinds of customer: rows 0–3 (few visits, low spend) and rows 4–7 (many visits, high spend).',
      'Unsupervised methods do this for 1,000,000 rows and 500 columns, where no eye can.',
    ] },
    note: { title: 'In AI', text: 'Most real data has no labels, and labels cost money: people are paid per item to write them. Unsupervised methods let you explore and use the data first.' },
    plain: [
      { term: 'label (y)', means: 'The right answer stored with each example, the thing a supervised model learns to predict.', everyday: 'The answer key at the back of a workbook.', ai: 'Spam / not spam on an email; most raw data has none.' },
      { term: 'unsupervised learning', means: 'Learning from inputs only, with no labels, to find patterns in them.', everyday: 'Sorting a box of mixed buttons into piles with nobody telling you the piles.', ai: 'Grouping support tickets, finding fraud, searching documents by meaning.' },
      { term: 'structure', means: 'Any pattern in the data: groups, directions it spreads along, rare points, items that co-occur.', everyday: 'Noticing that tall people in a class also tend to have big feet.', ai: 'The structure found becomes features, segments or alerts in a product.' },
      { term: 'fit(X)', means: 'scikit-learn’s training call with only the features X and no y.', everyday: 'Studying the photos without the names written under them.', ai: 'Every unsupervised model in sklearn learns with fit(X).' },
    ],
    lines: linesOf('data'),
    facts: [
      { label: 'Rows', value: '8', hint: 'customers' },
      { label: 'Features', value: 'visits, spend' },
      { label: 'Labels', value: 'none', hot: true },
      { label: 'X.shape', value: '(8, 2)' },
    ],
    view: () => row(
      col(custTable({ wave: true }), output(OUT_DATA, { title: 'Output' })),
      table({ title: 'the families', sub: 'what each one asks of X', cols: ['family', 'question', 'sklearn tool'], rows: [
        ['clustering', 'which groups are there?', 'KMeans'],
        ['dimensionality reduction', 'can fewer numbers say it?', 'PCA, TSNE'],
        ['anomaly detection', 'what does not fit?', 'IsolationForest'],
        ['density estimation', 'how common is this value?', 'KernelDensity'],
        ['association rules', 'what goes together?', 'counting'],
        ['nearest neighbours', 'what is most similar?', 'NearestNeighbors'],
      ], colTone: (j) => (j === 0 ? 'hot' : ''), wave: true, caption: 'Self-supervised learning (step 12) makes its own labels from unlabelled data; LLMs pretrain that way.' }),
    ),
  },
  {
    label: 'Clustering',
    title: 'Clustering: let the data form groups',
    kind: 'Step',
    body: [
      '<strong>Clustering</strong> puts similar rows in the same group. <code>KMeans(n_clusters=2)</code> places 2 centres, gives each customer to its nearest centre, moves each centre to the mean of its customers, and repeats until nothing changes.',
      '<code>km.labels_</code> holds one group number per row. The numbers are only names: group 1 here is the casual customers, but nothing says 1 is better than 0. <strong>You</strong> decide what a group means by looking at it.',
      'This lesson gives clustering one step. The next lesson, <em>Clustering</em>, covers k-means in full, DBSCAN, hierarchical clustering and how to pick the number of groups.',
    ],
    example: { title: 'Check centre 1 by hand', steps: [
      'Group 1 = rows 0–3. Mean visits: (2 + 3 + 1 + 2) / 4 = <strong>2</strong>.',
      'Mean spend: (20 + 25 + 15 + 30) / 4 = <strong>22.5</strong> → centre (2, 22.5), as printed.',
      'New customer (3, 22) is nearest centre 1 → group 1; (9, 88) is nearest (9.5, 87.5) → group 0.',
    ] },
    note: { title: 'In AI', text: 'Clustering splits users into segments, groups thousands of support tickets by topic, and removes near-duplicate examples before training.' },
    plain: [
      { term: 'cluster', means: 'A group of rows that are closer to each other than to the rest.', everyday: 'Friends standing in little circles at a party.', ai: 'A topic of support tickets, a type of customer.' },
      { term: 'centre (centroid)', means: 'The mean point of a cluster: the average of each column over its rows.', everyday: 'The middle of the circle of friends.', ai: 'A cluster centre can stand in for its group, e.g. a typical ticket.' },
      { term: 'n_clusters (k)', means: 'How many groups you ask KMeans to find; you choose it.', everyday: 'Deciding to sort the buttons into 2 piles, not 5.', ai: 'Picking k is a real decision, covered in the Clustering lesson.' },
      { term: 'labels_', means: 'The group number KMeans gave each training row, in row order.', everyday: 'A sticker with a pile number on each button.', ai: 'Becomes a new feature (“segment”) for later models.' },
    ],
    lines: linesOf('km'),
    facts: [
      { label: 'Groups', value: '2' },
      { label: 'Group 1', value: 'rows 0–3', hint: 'centre (2, 22.5)' },
      { label: 'Group 0', value: 'rows 4–7', hint: 'centre (9.5, 87.5)' },
      { label: 'Labels used', value: '0', hot: true },
    ],
    view: () => row(
      plane({ x: [0, 12], y: [0, 100], unit: 26, unitY: 2.6, step: 2, stepY: 20, padL: 30, title: 'visits (→) vs spend (↑), coloured by labels_',
        points: [
          ...CUST.map((p, i) => ({ at: p, tone: kmTone(KM_LABELS[i]) })),
          { at: KM_CENTRES[1], label: 'centre 1', tone: 'hot' as Tone, side: 'right' as const, lift: -14 },
          { at: KM_CENTRES[0], label: 'centre 0', tone: 'hot' as Tone, side: 'left' as const, lift: 14 },
        ],
        caption: 'Amber = group 1, green = group 0. The algorithm never saw a colour.' }),
      col(codeBox(src('km'), 'python', 'cluster.py'), output(OUT_KM, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'No right answer',
    title: 'Supervised vs unsupervised: what is each one aiming at?',
    kind: 'Concept',
    body: [
      'A common mix-up: unsupervised learning is <em>not</em> tuning a model toward a correct answer. There is no answer to aim at. A supervised model is scored against <code>y</code>: give the same 8 customers a “came back next month?” label and logistic regression gets accuracy <strong>1.0</strong> against it. KMeans never sees <code>y</code>. What it makes as small as it can is <strong>inertia</strong>: the sum of squared distances from each row to its own centre (<strong>257.0</strong> here).',
      'So the result has no “right” numbering. Run KMeans with four different seeds and the same two groups come out, but called <code>[1 1 1 1 0 0 0 0]</code> in one run and <code>[0 0 0 0 1 1 1 1]</code> in another. Group numbers are only names.',
      'And inertia alone cannot choose the number of groups: it always falls as k grows, down to <strong>0.0</strong> at k = 8, one customer per group. Choosing k needs another tool (the elbow, the silhouette score, or what the business can use), covered in the Clustering lesson.',
    ],
    example: { title: 'Check the inertia by hand', steps: [
      'Group of rows 0–3, centre (2, 22.5). Squared distances: (0 + 6.25), (1 + 6.25), (1 + 56.25), (0 + 56.25) = 6.25 + 7.25 + 57.25 + 56.25 = <strong>127</strong>.',
      'Group of rows 4–7, centre (9.5, 87.5): 56.5 + 56.5 + 8.5 + 8.5 = <strong>130</strong>.',
      'Total 127 + 130 = <strong>257</strong>, as printed. KMeans moved the centres until no other split made this smaller.',
    ] },
    note: { title: 'Interview', text: 'Asked “how accurate is your clustering?”, say: there is no accuracy without labels. You check how tight and well separated the groups are (inertia, silhouette), whether they stay the same across seeds, and whether they help the real task.' },
    plain: [
      { term: 'objective', means: 'The number a training run tries to make as small (or large) as it can.', everyday: 'The score a game counts, which tells you what “winning” means.', ai: 'Supervised: error against y. KMeans: inertia. LLM pretraining: next-token loss.' },
      { term: 'inertia', means: 'Sum of squared distances from each row to its cluster’s centre.', everyday: 'How far, in total, everyone stands from the middle of their circle.', ai: 'km.inertia_; smaller = tighter groups, but k = n gives 0.' },
      { term: 'ground truth', means: 'The real, correct answer for an example, when one exists.', everyday: 'The answer key.', ai: 'Supervised data has it; unsupervised data does not.' },
    ],
    lines: linesOf('compare'),
    facts: [
      { label: 'Supervised', value: 'accuracy 1.0', hint: 'scored against y' },
      { label: 'KMeans sees y', value: 'never', hot: true },
      { label: 'Inertia, k = 2', value: '257.0' },
      { label: 'Inertia, k = 8', value: '0.0', hint: 'one row per group' },
    ],
    view: () => row(
      table({ title: 'same 8 customers, two ways', cols: ['supervised', 'unsupervised'], rows: [
        ['X and y', 'X only'], ['fit(X, y)', 'fit(X)'], ['error against y', 'inertia (spread in groups)'],
        ['accuracy vs y: 1.0', 'no score against a truth'], ['yes: the label', 'no: you judge the groups'],
      ], lead: (i) => ['gets', 'call', 'makes small', 'scored by', 'right answer?'][i], colTone: (j) => (j === 0 ? 'a' : 'keep') }),
      col(codeBox(src('compare'), 'python', 'two_ways.py'), output(OUT_CMP, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 1 || i === 2 ? 'hot' : i === 9 ? 'drop' : '') })),
    ),
  },
  {
    label: 'PCA idea',
    title: 'PCA: find the direction of most spread',
    kind: 'Concept',
    body: [
      '<strong>Variance</strong> measures spread: the average squared distance from the mean. The maths marks have variance 350, physics 210, so the total spread is 560.',
      'The two marks rise together, so the points lie near one slanted line. <strong>PCA</strong> (principal component analysis) finds it: the first <strong>principal component</strong>, PC1, is the direction where the data spreads most. PC2 is at a right angle to it and gets what is left.',
      'Of the 560, PC1 carries 558.9 and PC2 only 1.1: 99.8% of the spread lies along one line. So one number per student, the position along PC1, keeps almost everything. That is <strong>dimensionality reduction</strong>: 2 numbers → 1.',
    ],
    example: { title: 'Project student 0 by hand', steps: [
      'Student 0 is (40, 45). Minus the mean (65, 65): (−25, −20).',
      'PC1 = [0.79, 0.61], a direction of length 1.',
      'Position on PC1 = −25 × 0.79 + −20 × 0.61 = −19.75 − 12.2 = −31.95 ≈ <strong>−32</strong>, the first number printed.',
      'The dashed lines on the plane show each point dropped onto the PC1 line.',
    ] },
    note: { title: 'Already met', text: 'The Linear Algebra lesson showed that these directions are eigenvectors (of the data’s covariance matrix). Here you only need what they mean: main directions of spread.' },
    plain: [
      { term: 'variance (ddof=1)', means: 'Average squared distance from the mean; ddof=1 divides by n − 1 (here 5), the usual sample formula.', everyday: 'Marks 60 and 70 around a mean of 65 spread little; 40 and 90 spread a lot.', ai: 'A feature with almost no variance tells a model almost nothing.' },
      { term: 'principal component (PC1, PC2)', means: 'A direction in feature space; PC1 has the most spread, each next one the most of what is left, at right angles.', everyday: 'The long axis of a cigar-shaped cloud of points.', ai: 'Squeezes long embeddings into a few numbers that keep most of the spread.' },
      { term: 'explained_variance_ratio_', means: 'The share of the total spread each component carries; they add up to 1.', everyday: '558.9 / 560 = 0.998: almost all the story is in one line.', ai: 'Tells you how much you lose by keeping fewer components.' },
      { term: 'project / transform', means: 'Turn each row into its positions along the kept components.', everyday: 'The shadow of a stick on the ground: 3D thing, 2D shadow.', ai: 'PCA(...).transform(X) gives the smaller input for a model or plot.' },
    ],
    lines: linesOf('pca'),
    facts: [
      { label: 'Total variance', value: '560', hint: '350 + 210' },
      { label: 'PC1', value: '[0.79, 0.61]' },
      { label: 'Kept by PC1', value: '99.8%', hot: true },
      { label: 'Numbers per row', value: '2 → 1' },
    ],
    view: () => {
      const m: XY = [65, 65];
      const proj = (p: XY): XY => { const z = (p[0] - m[0]) * PC1[0] + (p[1] - m[1]) * PC1[1]; return add(m, PC1, z); };
      return row(
        plane({ x: [30, 100], y: [30, 100], unit: 3.0, step: 10, padL: 26, title: 'maths (→) vs physics (↑)',
          paths: [
            { pts: [add(m, PC1, -42), add(m, PC1, 42)], tone: 'b', thin: true },
            ...MARKS.map((p) => ({ pts: [p, proj(p)], tone: 'b' as Tone, dash: true, thin: true })),
          ],
          points: [...MARKS.map((p) => ({ at: p, tone: 'a' as Tone })), { at: m, label: 'mean', tone: 'hot', side: 'left' }],
          arrows: [
            { from: m, to: add(m, PC1, 26), label: 'PC1: 99.8%', tone: 'keep', side: 'left' },
            { from: m, to: add(m, PC2, 12), label: 'PC2: 0.2%', tone: 'drop', side: 'right' },
          ] }),
        codeBox(src('pca'), 'python', 'pca.py'),
        output(OUT_PCA, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 6 ? 'keep' : '') }),
      );
    },
  },
  {
    label: 'PCA on iris',
    title: 'PCA on a real dataset: 4 measurements → 2',
    kind: 'Step',
    body: [
      '<strong>Iris</strong> ships with scikit-learn: 150 flowers, 4 measurements each in cm (sepal and petal, length and width). 4 numbers per flower cannot be drawn on a page; PCA with <code>n_components=2</code> can.',
      'Scale first: <code>StandardScaler</code> gives every column mean 0 and spread 1, so a column measured in bigger numbers does not take over PCA.',
      'PCA never saw the species; the colours were added afterwards. Still, setosa sits alone on the left. PC1 (73.0%) + PC2 (22.9%) = <strong>95.8%</strong> of the spread kept in 2 numbers.',
    ],
    example: { title: 'Read the components', steps: [
      'PC1 = 0.52·sepal length − 0.27·sepal width + 0.58·petal length + 0.56·petal width: mostly “how big the petals are”.',
      'PC2 = 0.92·sepal width + small rest: mostly “how wide the sepal is”.',
      'Flower 0 (setosa) lands at (−2.26, 0.48); flower 100 (virginica) at (1.84, 0.87): big petals push it right.',
    ] },
    note: { title: 'In AI', text: 'PCA is the quick first look at embeddings: 768 numbers per text → 2 → a plot. It is also a speed trick: fewer input numbers make training faster.' },
    plain: [
      { term: 'dimension', means: 'One number per row, i.e. one column; iris has 4 dimensions.', everyday: 'Length, width and height: a box has 3.', ai: 'Text embeddings often have 384 to 3072 dimensions.' },
      { term: 'StandardScaler', means: 'Shifts and scales each column to mean 0 and standard deviation 1.', everyday: 'Turning marks out of 10 and out of 100 into the same scale before comparing.', ai: 'Always scale before PCA, or the widest-range column wins.' },
      { term: 'components_ (loadings)', means: 'The weight of each original column inside each component.', everyday: 'A smoothie recipe: 0.58 petal length, 0.56 petal width, …', ai: 'Shows which input features a component mostly stands for.' },
      { term: '2D projection', means: 'Each row drawn at its (PC1, PC2) position.', everyday: 'A map: a round world drawn flat, some detail lost.', ai: 'Lets you see if classes already separate before you train anything.' },
    ],
    lines: linesOf('iris'),
    facts: [
      { label: 'Flowers', value: '150' },
      { label: 'Numbers', value: '4 → 2' },
      { label: 'PC1 + PC2', value: '95.8%', hot: true },
      { label: 'Species used', value: 'only for colour' },
    ],
    view: () => row(
      plane({ x: [-3, 4], y: [-3, 3], unit: 42, padL: 22, title: 'iris after PCA: PC1 (→) vs PC2 (↑)',
        points: IRIS.map(([a, b, s], i) => ({ at: [a, b] as XY, tone: IRIS_TONE[s], label: i % 50 === 0 ? `#${i}` : undefined, side: (i === 100 ? 'right' : 'left') as 'left' | 'right', lift: 12 })),
        caption: 'Amber = setosa, green = versicolor, blue = virginica. Colours added after PCA.' }),
      col(codeBox(src('iris'), 'python', 'iris_pca.py'), output(OUT_IRIS, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'How many?',
    title: 'Explained variance: how many components to keep',
    kind: 'Step',
    body: [
      'The <strong>digits</strong> dataset has 1797 small images of handwritten digits, 8 × 8 pixels = 64 numbers each. Fit PCA with all 64 components and add up <code>explained_variance_ratio_</code> in order: a <strong>cumulative</strong> (running) total.',
      '2 components keep only 28.5%. 21 keep 90%, 29 keep 95%. The last 24 components together add just 1.2%: mostly tiny pixel noise.',
      '<code>PCA(n_components=0.90)</code> picks the number for you: the smallest count that keeps at least 90% of the spread.',
    ],
    example: { title: 'Read the curve', steps: [
      '10 components keep 0.738 = 73.8%.',
      '64 → 21 numbers per image: about 3× smaller, 90% of the spread kept.',
      'Going from 30 to 64 components (34 more) adds only 1.0 − 0.959 = 4.1%.',
    ] },
    note: { title: 'Rule of thumb', text: 'Keep 90–95% when the result feeds a model; keep 2 only for a picture. Then check that the model still scores well on the smaller input (Model Evaluation lesson).' },
    plain: [
      { term: 'cumulative', means: 'A running total: each value adds the one before it.', everyday: 'Your bank balance after each payment, not the payments themselves.', ai: 'Cumulative explained variance shows where adding components stops paying off.' },
      { term: 'n_components=0.90', means: 'A number between 0 and 1 asks PCA for the fewest components that keep that share of variance.', everyday: '“Pack enough boxes to hold 90% of my things.”', ai: 'Shrinks features without you guessing a count.' },
      { term: 'noise', means: 'Small random variation that carries no useful pattern.', everyday: 'Hiss on a radio under the music.', ai: 'Dropping low-variance components often removes noise, too.' },
    ],
    lines: linesOf('digits'),
    facts: [
      { label: 'Images', value: '1797', hint: '64 pixels each' },
      { label: '2 components', value: '28.5%' },
      { label: 'For 90%', value: '21 components', hot: true },
      { label: 'For 95%', value: '29 components' },
    ],
    view: () => row(
      table({ title: 'PCA on digits', sub: 'first k kept', cols: ['k'], rows: CUM.map(([k]) => [k]),
        check: { head: 'cumulative share', cell: (i) => bar(CUM[i][1], CUM[i][1].toFixed(3), CUM[i][1] >= 0.9 ? 'keep' : CUM[i][0] === 2 ? 'a' : '') },
        rowTone: (i) => (CUM[i][0] === 20 ? 'hot' : '') }),
      codeBox(src('digits'), 'python', 'digits_pca.py'),
      output(OUT_DIGITS, { title: 'Output', tone: (i) => (i === 1 ? 'a' : i >= 8 ? 'keep' : '') }),
    ),
  },
  {
    label: 't-SNE',
    title: 't-SNE: a map that keeps neighbours together',
    kind: 'Concept',
    body: [
      'PCA only uses straight directions. On digits its 2 components keep 28.5% and the digits pile on top of each other. <strong>t-SNE</strong> works differently: it tries to keep each image’s nearest neighbours near it on the 2D map, bending the space to do so.',
      'Result: 10 clean islands, one per digit, and t-SNE never saw a label. A check with the labels: a 5-nearest-neighbour classifier on the 2D points is right 60.3% of the time with PCA, 97.6% with t-SNE.',
      'Limits: slow on big data; the distances between islands and the island sizes mean nothing; and it has no <code>transform</code> for new points. Use it to look, not as model input. <strong>UMAP</strong> (package umap-learn, not installed here) has the same goal, is faster, and can place new points.',
    ],
    example: { title: 'Read the two maps', steps: [
      'Left (PCA): 0, 6 and 4 stand apart; 5, 8, 2, 1 and 7 overlap in the middle.',
      'Right (t-SNE): every digit has its own island; a few 1s and 9s land near other islands.',
      '5-NN accuracy in 2D: 0.603 (PCA) vs 0.976 (t-SNE): t-SNE kept the neighbours.',
    ] },
    note: { title: 'In AI', text: 'A t-SNE or UMAP plot of embeddings shows if a model separates your classes, and finds mislabelled examples: a dot sitting on the wrong island.' },
    plain: [
      { term: 't-SNE', means: 't-distributed stochastic neighbour embedding: a method that draws high-dimensional points in 2D so close points stay close.', everyday: 'Seating wedding guests so each sits near the people they know best.', ai: 'The classic picture of embeddings or a network’s hidden layer.' },
      { term: 'neighbour', means: 'A point that is close to another one in the original space.', everyday: 'Your nearest houses on the street.', ai: 'Two images of a 3 should be neighbours in a good embedding.' },
      { term: '5-NN accuracy', means: 'How often the majority label of a point’s 5 nearest neighbours is its own label.', everyday: 'Guessing someone’s team from the 5 people standing next to them.', ai: 'A quick score for how well a 2D map keeps the classes apart.' },
      { term: 'UMAP', means: 'Uniform Manifold Approximation and Projection: a newer, faster method with the same aim as t-SNE.', everyday: 'The same seating plan, made faster.', ai: 'Common in embedding dashboards; can map new points too.' },
    ],
    lines: linesOf('tsne'),
    facts: [
      { label: 'Images', value: '1797' },
      { label: 'Numbers', value: '64 → 2' },
      { label: '5-NN, PCA', value: '0.603' },
      { label: '5-NN, t-SNE', value: '0.976', hot: true },
    ],
    view: () => row(
      chart('tsne.png', 'Digits drawn in 2D: PCA on the left, t-SNE on the right', 500, 'Colours = the true digit, added after; t-SNE never saw them.'),
      col(codeBox(src('tsne'), 'python', 'tsne.py'), output(OUT_TSNE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Anomalies',
    title: 'Anomaly detection: find what does not fit',
    kind: 'Step',
    body: [
      'The simplest test is <strong>distance from the mean</strong>, counted in standard deviations (the <strong>z-score</strong>). The $95 payment has z = 3.0; the others sit near −0.4. Far from the mean = suspicious.',
      'But one column at a time misses odd <em>combinations</em>. A $13 payment at 3 am has a normal amount, so its z-score is normal too.',
      '<code>IsolationForest</code> looks at all columns together. It cuts the data with random splits; an odd point gets cut off alone in few splits. <code>predict</code> gives <code>1</code> for normal and <code>−1</code> for an anomaly, and it flags the $13 at 3 am.',
    ],
    example: { title: 'z-score by hand', steps: [
      'Mean amount: 207 / 10 = 20.7. Standard deviation: 24.9.',
      'z for $95 = (95 − 20.7) / 24.9 = 2.98 ≈ <strong>3.0</strong>.',
      'The one big payment pulls the mean from 12.4 (the 9 normal ones) up to 20.7: outliers distort the very test that looks for them.',
      'New (14, 13) → 1, normal. New (13, 3) → <strong>−1</strong>: the hour gives it away.',
    ] },
    note: { title: 'In AI', text: 'Fraud alerts, broken sensors, bad rows in a training set, and abuse of an LLM API (a user sending 500 requests at 4 am) are all found this way, without labelled examples of every attack.' },
    plain: [
      { term: 'anomaly (outlier)', means: 'A row very unlike the rest of the data.', everyday: 'One adult in a photo of a kindergarten class.', ai: 'A fraudulent payment, a corrupted training example.' },
      { term: 'z-score', means: '(value − mean) / standard deviation: how many spreads away from the mean a value is.', everyday: 'z = 3: far taller than almost everyone in the room.', ai: 'A quick one-column outlier check during data cleaning.' },
      { term: 'IsolationForest', means: 'Many random trees that split the data; points isolated after few splits are anomalies.', everyday: 'Guess Who: the odd character is found in 1 or 2 questions.', ai: 'Fraud and abuse detection over many columns at once.' },
      { term: 'contamination', means: 'The share of anomalies you expect; it sets where “normal” ends.', everyday: '“About 1 in 10 of these coins is fake.”', ai: 'Set from what you know about your data, then tune it.' },
    ],
    lines: linesOf('iso'),
    facts: [
      { label: 'Payments', value: '10' },
      { label: 'z for $95', value: '3.0' },
      { label: 'Flagged', value: '$95 at 3 am' },
      { label: '$13 at 3 am', value: '−1, anomaly', hot: true },
    ],
    view: () => row(
      plane({ x: [0, 100], y: [0, 24], unit: 3.2, unitY: 10, step: 20, stepY: 6, padL: 26, title: 'amount $ (→) vs hour of day (↑)',
        points: [
          ...PAY.map((p, i) => ({ at: p, tone: (i === 9 ? 'drop' : 'keep') as Tone, label: i === 9 ? '$95 at 3 am: −1' : undefined, side: 'left' as const })),
          { at: [13, 3] as XY, tone: 'hot' as Tone, label: 'new $13 at 3 am: −1', side: 'right' as const },
        ],
        caption: 'Green = normal (1), rose = anomaly (−1). The new point is normal in amount, odd in hour.' }),
      col(codeBox(src('iso'), 'python', 'anomaly.py'), output(OUT_ISO, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Density',
    title: 'Density estimation: how common is a value?',
    kind: 'Step',
    body: [
      '<strong>Density estimation</strong> learns the shape of the data: where values are common and where they are rare. <code>KernelDensity</code> puts a small bell curve (a <strong>kernel</strong>) on each data point and adds them up; <code>bandwidth=2</code> makes each bell about 2 hours wide.',
      '<code>score_samples</code> returns the <strong>log</strong> of the density, so <code>np.exp</code> turns it back. Hour 13 → 0.0953; hour 22 → 0.0112; hour 3 → 0.0003, about 300× rarer than 13.',
      'Low density = unusual, so density is a second way to spot anomalies. It is also the idea behind generative models: learn how the data is spread, then draw new samples from it.',
    ],
    example: { title: 'Read the curve', steps: [
      'The 9 normal payment hours: 9, 10, 12, 12, 13, 14, 17, 18, 19 (dots on the bottom axis).',
      'Around 12–13 several bells overlap → the curve is highest.',
      'At 3 am no bell reaches → density 0.0003, almost zero.',
    ] },
    note: { title: 'In AI', text: 'Generative models are density estimators at a huge scale: an LLM gives a probability to every possible next token, and generating text is sampling from it.' },
    plain: [
      { term: 'density', means: 'How crowded the data is around a value; the area under the whole curve is 1.', everyday: 'How busy a shop is at each hour of the day.', ai: 'Rare (low-density) inputs are where models make most mistakes.' },
      { term: 'kernel', means: 'A small bump, here a bell curve, placed on each data point.', everyday: 'A spoonful of sand dropped on each point; the piles add up.', ai: 'Kernels also appear in SVMs and attention; the idea of “local bump” is shared.' },
      { term: 'bandwidth', means: 'The width of each kernel: small = spiky curve, large = smooth curve.', everyday: 'A wide or narrow spoon of sand.', ai: 'Too small overfits each point; too large blurs real patterns.' },
      { term: 'log density', means: 'The natural log of the density; exp() undoes it.', everyday: 'Writing 0.0003 as about −8.1 so tiny numbers stay easy to handle.', ai: 'Models work with log-probabilities for the same reason.' },
    ],
    lines: linesOf('kde'),
    facts: [
      { label: 'Hour 13', value: '0.0953' },
      { label: 'Hour 22', value: '0.0112' },
      { label: 'Hour 3', value: '0.0003', hot: true },
      { label: 'Bandwidth', value: '2 hours' },
    ],
    view: () => row(
      plane({ x: [0, 24], y: [0, 0.1], unit: 13, unitY: 2100, step: 3, stepY: 0.02, padL: 34, title: 'KernelDensity of payment hours',
        paths: [{ pts: fn(kde, 0, 24, 96), tone: 'keep' }],
        points: [
          ...NORMAL_HOURS.map((h) => ({ at: [h, 0] as XY, ghost: true })),
          { at: [13, kde(13)] as XY, tone: 'keep' as Tone, label: '13: 0.0953', side: 'right' as const, lift: 4 },
          { at: [22, kde(22)] as XY, tone: 'a' as Tone, label: '22: 0.0112', side: 'above' as const },
          { at: [3, kde(3)] as XY, tone: 'drop' as Tone, label: '3: 0.0003', side: 'above' as const },
        ],
        caption: 'Hour (→) vs density (↑). Grey dots: the 9 normal payment hours.' }),
      col(codeBox(src('kde'), 'python', 'density.py'), output(OUT_KDE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Basket rules',
    title: 'Association rules: what is bought together?',
    kind: 'Step',
    body: [
      '<strong>Support</strong> of a set of items = the share of baskets that hold all of them. A rule “bread → butter” asks: of the baskets with bread, how many also hold butter? That is the <strong>confidence</strong> = support(bread and butter) / support(bread).',
      'Confidence alone misleads when an item is common anyway. <strong>Lift</strong> = confidence / support(butter): above 1, bread makes butter more likely than usual; 1, no link; below 1, less likely.',
      'Both rules here have confidence 0.6. But milk is in 4 of 6 baskets anyway, so bread → milk has lift 0.9: no real link. Butter is in 3 of 6, so bread → butter has lift 1.2: a real one.',
    ],
    example: { title: 'Count by hand', steps: [
      'Bread is in 5 of 6 baskets → support 0.83.',
      'Bread and butter together: baskets 1, 2, 5 → 3 of 6 → support 0.5.',
      'Confidence = 0.5 / 0.83 = 0.6. Lift = 0.6 / 0.5 (butter in 3 of 6) = <strong>1.2</strong>.',
      'Milk is in 4 of 6 (0.67): lift bread → milk = 0.6 / 0.67 = <strong>0.9</strong>.',
    ] },
    note: { title: 'At scale', text: 'With thousands of items you cannot count every pair. The Apriori algorithm (in the mlxtend package, not installed here) skips item sets that are already rare. In AI products this feeds “bought together” suggestions and is a baseline before a learned recommender.' },
    plain: [
      { term: 'support', means: 'The share of all baskets that hold every item in the set.', everyday: 'Bread in 5 of 6 shopping bags: support 0.83.', ai: 'Filters out rare item pairs before building rules.' },
      { term: 'confidence', means: 'Of the baskets with A, the share that also hold B.', everyday: '3 of the 5 bread buyers also took butter: 0.6.', ai: 'A rough P(B given A), the core of “customers also bought”.' },
      { term: 'lift', means: 'Confidence divided by how common B is anyway; above 1 means A really raises the chance of B.', everyday: 'Umbrellas sell with rain far more than on an average day: lift above 1.', ai: 'Stops a recommender from always suggesting the most popular item.' },
      { term: 'A → B (rule)', means: '“If a basket holds A, it tends to hold B.” The arrow is a reading direction, not a cause.', everyday: '“Bread → butter”: bread buyers often take butter.', ai: 'Rules are easy to explain to a shop owner, unlike a neural network.' },
    ],
    lines: linesOf('basket'),
    facts: [
      { label: 'Baskets', value: '6' },
      { label: 'Confidence', value: '0.6 · 0.6' },
      { label: 'Lift → milk', value: '0.9', hint: 'no link' },
      { label: 'Lift → butter', value: '1.2', hint: 'real link', hot: true },
    ],
    view: () => row(
      table({ title: 'baskets', sub: '✓ = in the basket', cols: ITEMS, rows: BASKETS.map((b) => ITEMS.map((it) => (b.includes(it) ? '✓' : ''))), lead: (i) => String(i),
        cellTone: (i, j) => (j === 0 && BASKETS[i].includes('bread') && BASKETS[i].includes('butter') ? 'keep' : j === 2 && BASKETS[i].includes('butter') && BASKETS[i].includes('bread') ? 'keep' : ''),
        check: { head: 'bread & butter?', cell: (i) => (BASKETS[i].includes('bread') && BASKETS[i].includes('butter') ? '✓' : '✗'), tone: (i) => (BASKETS[i].includes('bread') && BASKETS[i].includes('butter') ? 'keep' : 'drop') },
        caption: 'Count down a column for support. Bread 5 / 6, milk 4 / 6, butter 3 / 6, bread with butter 3 / 6.' }),
      col(codeBox(src('basket'), 'python', 'basket.py'), output(OUT_BASKET, { title: 'Output: support, confidence, lift', tone: (i) => (i === 1 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Neighbours',
    title: 'Nearest neighbours: search by meaning',
    kind: 'Why it matters',
    body: [
      'An <strong>embedding</strong> is a list of numbers a model gives a text, so that texts with similar meaning point in similar directions. Real ones have 384 to 3072 numbers; these have 3 so you can read them.',
      '<code>NearestNeighbors</code> just stores the vectors, with no labels, and answers “which k are closest?” <strong>Cosine distance</strong> compares directions: 0 = same direction, 1 = unrelated.',
      'The question “can I get a refund?” finds “money back” and “refund policy” first. That is the retrieval step of <strong>RAG</strong>: vector databases (FAISS, Chroma, pgvector) do the same over millions of vectors, with indexes that skip most of the comparing.',
    ],
    example: { title: 'Cosine distance to “money back” by hand', steps: [
      'q · e = 0.7×0.8 + 0.3×0.2 + 0.2×0.1 = 0.56 + 0.06 + 0.02 = 0.64.',
      '|q| = √(0.49 + 0.09 + 0.04) = 0.787; |e| = √(0.64 + 0.04 + 0.01) = 0.831.',
      'cos = 0.64 / (0.787 × 0.831) = 0.978 → distance 1 − 0.978 = <strong>0.022</strong>, as printed.',
    ] },
    note: { title: 'In AI', text: 'Most RAG apps are unsupervised at their core: an embedding model plus nearest-neighbour search. No labels are needed to find the right document.' },
    plain: [
      { term: 'embedding', means: 'A list of numbers that stands for the meaning of a text, image or user.', everyday: 'A flavour profile: (sweet, sour, salty) for every dish.', ai: 'Documents and questions become embeddings so they can be compared.' },
      { term: 'cosine distance', means: '1 − cos of the angle between two vectors; cos = (q · e) / (|q| × |e|), where q · e multiplies and adds entry by entry and |q| is the length.', everyday: 'Two arrows pointing the same way: distance 0, whatever their length.', ai: 'The usual distance for text embeddings.' },
      { term: 'k nearest neighbours', means: 'The k stored rows closest to a query.', everyday: 'The 3 nearest cafés on your phone map.', ai: 'The k chunks handed to the LLM in RAG.' },
      { term: 'vector database', means: 'A store built to find nearest neighbours among millions of vectors fast.', everyday: 'A library index sorted by topic instead of by title.', ai: 'FAISS, Chroma, pgvector, Pinecone hold RAG documents.' },
    ],
    lines: linesOf('nn'),
    facts: [
      { label: 'Documents', value: '6' },
      { label: 'Metric', value: 'cosine' },
      { label: '1st', value: 'money back · 0.022', hot: true },
      { label: '2nd', value: 'refund policy · 0.074' },
    ],
    view: () => row(
      table({ title: 'E: one embedding per document', sub: 'query q = [0.7, 0.3, 0.2]', cols: ['document', 'embedding'], rows: DOCS.map(([d, e]) => [d, `[${e.map((v) => v.toFixed(1)).join(', ')}]`]),
        lead: (i) => String(i), rowTone: (i) => (NN_RANK[DOCS[i][0]] ? (NN_RANK[DOCS[i][0]] < 3 ? 'keep' : 'hot') : ''),
        check: { head: 'cosine dist', cell: (i) => `${DOCS[i][2].toFixed(3)}${NN_RANK[DOCS[i][0]] ? ` · #${NN_RANK[DOCS[i][0]]}` : ''}`, tone: (i) => (NN_RANK[DOCS[i][0]] ? 'keep' : '') },
        caption: 'All 6 distances (from cosine_distances); kneighbors returns the 3 smallest, in order.' }),
      col(codeBox(src('nn'), 'python', 'search.py'), output(OUT_NN, { title: 'Output', tone: (i) => (i < 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Self-supervised',
    title: 'Self-supervised learning, and when to go unsupervised',
    kind: 'In AI',
    body: [
      'LLMs pretrain on trillions of words that nobody labelled. The trick: hide part of the data and train the model to predict it. The next word <em>is</em> the label, taken from the text itself. That is <strong>self-supervised learning</strong>: supervised training, with labels made automatically from unlabelled data.',
      'One sentence of 6 words already gives 5 training pairs, with 0 labels typed. Models like BERT hide a word in the middle instead of the next one; the idea is the same.',
      'The table shows when to reach for each unsupervised tool in a real AI project.',
    ],
    example: { title: 'From text to training pairs', steps: [
      'Take the words: the, cat, sat, on, the, mat.',
      'Pair 1: input “the” → target “cat”. Pair 5: input “the cat sat on the” → target “mat”.',
      'A web-scale corpus gives trillions of such pairs, free. The model you pretrain this way is then fine-tuned on a few labelled examples.',
    ] },
    note: { title: 'Next', text: 'The next lessons: Reinforcement Learning (learning from rewards), then Regression & Classification, Clustering in depth, Model Evaluation and Hyperparameter Tuning.' },
    plain: [
      { term: 'self-supervised learning', means: 'Training where the labels are cut out of the data itself, e.g. the next word.', everyday: 'Covering the last word of each line of a poem and guessing it.', ai: 'How GPT-style and BERT-style models learn language before any labels.' },
      { term: 'pretraining', means: 'The first, huge training run on raw data, before any task-specific training.', everyday: 'Years of reading before you learn to write reports at work.', ai: 'Gives an LLM its general knowledge of language.' },
      { term: 'next-token prediction', means: 'Given the text so far, give a probability to each possible next token (word piece).', everyday: 'Finishing a friend’s sentence.', ai: 'The single training task behind GPT-style LLMs.' },
      { term: 'fine-tuning', means: 'A second, small training run on labelled examples for one task.', everyday: 'A good general reader learning one company’s style guide.', ai: 'Turns a pretrained model into a support bot or a classifier.' },
    ],
    lines: linesOf('self'),
    facts: [
      { label: 'Words', value: '6' },
      { label: 'Pairs made', value: '5' },
      { label: 'Labels typed', value: '0', hot: true },
    ],
    view: () => row(
      col(codeBox(src('self'), 'python', 'next_word.py'), output(OUT_SELF, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') })),
      table({ title: 'when to go unsupervised', sub: 'in an AI project', cols: ['you want to…', 'reach for'], rows: [
        ['take a first look at new data', 'PCA / t-SNE plot'],
        ['split users or tickets into groups', 'clustering'],
        ['flag fraud, bad rows, odd traffic', 'IsolationForest, density'],
        ['shrink too many features', 'PCA'],
        ['search documents by meaning (RAG)', 'embeddings + neighbours'],
        ['suggest items bought together', 'association rules'],
        ['learn from raw text with no labels', 'self-supervised'],
      ], colTone: (j) => (j === 1 ? 'hot' : ''), wave: true }),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about unsupervised learning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'Questions 1, 3 and 5 test the idea from step 3: with no labels there is no correct answer to tune toward, so you need other ways to judge the result.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Never say a clustering “got 90% accuracy” unless you had labels to compare with, and then say so. Interviewers listen for whether you know where the labels came from.' },
    view: () => row(col(...UL_QA.slice(0, 5)), col(...UL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (part 13 of the code panel); they run on their own.',
      'Exercise 2 is the one to remember: on raw numbers, salary (tens of thousands) drowns out age, and KMeans’ groups match the two age groups only 52% of the time, a coin flip. After scaling they match 100%.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output lines for that exercise (they start P1 … P5).',
      'Change one thing (k, the seed, the scaler) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Run DBSCAN on sklearn’s make_moons and compare with KMeans(k=2): which one follows the two moons, and why? Then embed 20 short sentences with any embedding model and cluster them into topics.' },
    lines: linesOf('practice'),
    view: () => row(
      col(...UL_PRACTICE),
      col(codeBox(src('practice'), 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 1 ? 'drop' : i === 2 || i === 5 ? 'keep' : '') })),
    ),
  },
  ],
};
